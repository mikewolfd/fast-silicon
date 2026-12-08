"""CPU contract, MSL unmask-invariant, l5_io round-trip, and Metal/NAX parity tests for `fs-esam`.

Covers the locked Arm C (`w3[15]`) zero-byte overlapping-MSB companded dual-grid ABI for
`L5-R4` (`3.000 bpw`, `c_z1 in {5.5, 7.0}`) and `L5-R5` (`4.000 bpw`, `c_z2 in {16.0, 13.5}`).

Honors `FAST_SILICON_CPU_ONLY=1` / `MLX_DEFAULT_DEVICE=cpu` strictly so local M4 Pro runs
never touch Metal GPU, while M5 Metal runs execute the full GPU parity matrix automatically.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16
from fast_shared.l5_io import (
    L5_MANIFEST_FILENAME,
    build_l5_bucketed_linear_group,
    concat_compatible_l5_linears,
    discover_l5_layer_files,
    install_l5_adapters_from_dir,
    l5_linear_spec_key,
    load_l5_layer_tensors,
    load_l5_linear,
    save_l5_layer_safetensors,
    save_l5_model_dir,
    split_l5_q_proj_to_q_gate,
    write_l5_manifest,
)
from fast_shared.l5_lattice import (
    DEFAULT_L5_ALPHA_GRID_R5,
    L5_DUAL_GRID_MODES,
    L5_DUAL_GRID_VALID_BOX_BITS,
    L5_FUSED_WORDS_PER_G64,
    L5_SUBGAIN_LUT,
    dequantize_l5_fused_g64_np,
    extract_l5_dual_grid_modes,
    fwht64_np,
    l5_dual_grid_plane_params,
    pack_l5_fused_g64,
    quantize_l5_fused_g64_np,
    unpack_l5_fused_g64,
)
from fast_shared.l5_metal import (
    FastL5SwitchGLUAdapter,
    L5ExpertProjection,
    L5Linear,
    _build_l5_nax_mpp_source,
    _build_l5_naxtile_source,
    _build_mma_header,
    _build_nax_header,
    _emit_b_sep_half,
    _emit_l5_nax_weight_loader,
    gather_qmm_l5,
    gather_qmm_l5_grouped,
    qmm_l5,
    quantize_l5_layer_weights,
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal_gpu() -> bool:
    if _cpu_only_requested():
        return False
    return bool(mx.metal.is_available())


def _has_metal_nax() -> bool:
    if _cpu_only_requested():
        return False
    return bool(mx.metal.is_available() and supports_apple10_nax() and supports_metal4_bf16())


@pytest.fixture(autouse=True)
def _honor_cpu_only_env() -> Iterator[None]:
    """Force `mx.cpu` whenever `FAST_SILICON_CPU_ONLY=1` or `MLX_DEFAULT_DEVICE=cpu`."""
    if _cpu_only_requested():
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            yield
        finally:
            mx.set_default_device(prev)
    else:
        yield


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = ref64 - approx.astype(np.float64)
    return float(10.0 * np.log10(np.sum(ref64 * ref64) / max(float(np.sum(err64 * err64)), 1e-30)))


def _rel_vs_cast(got_mx: mx.array, ref_f32: np.ndarray, dtype: mx.Dtype) -> float:
    ref_cast = np.asarray(
        mx.array(ref_f32, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
    )
    got_f32 = np.asarray(got_mx.astype(mx.float32))  # guard: allow-fp32
    mx.eval(got_mx)  # guard: allow-eval
    denom = float(np.linalg.norm(ref_cast)) + 1e-12
    return float(np.linalg.norm(got_f32 - ref_cast) / denom)


def _u16_bits(arr: mx.array) -> np.ndarray:
    bf = arr.astype(mx.bfloat16)
    mx.eval(bf)  # guard: allow-eval
    return np.asarray(bf.view(mx.uint16))


# ---------------------------------------------------------------------------
# 1. Locked Arm C ABI Constants & Fail-Closed Validation (Pure CPU)
# ---------------------------------------------------------------------------


def test_esam_locked_abi_constants_and_dyadic_exactness() -> None:
    assert L5_DUAL_GRID_VALID_BOX_BITS == (4, 5)
    assert L5_DUAL_GRID_MODES[4] == ((5.5, 0.0), (7.0, 0.0))
    assert L5_DUAL_GRID_MODES[5] == ((8.0, 16.0), (8.0, 13.5))

    p4 = l5_dual_grid_plane_params(4)
    assert p4 == ((5.5, 0.0, -6.25), (7.0, 0.0, -7.0))
    p5 = l5_dual_grid_plane_params(5)
    assert p5 == ((8.0, 16.0, -15.5), (8.0, 13.5, -14.25))

    # Every plane constant and shift (both h=0 and h=1) is an exact FP16 dyadic rational.
    for r in (4, 5):
        for cz1, cz2, sh0 in l5_dual_grid_plane_params(r):
            for val in (cz1, cz2, sh0, sh0 + 1.0):
                assert float(np.float16(val)) == val


def test_esam_fail_closed_invalid_box_bits_and_symmetric() -> None:
    with pytest.raises(ValueError, match="dual_grid"):
        l5_dual_grid_plane_params(3)

    w = np.zeros((2, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="dual_grid"):
        quantize_l5_fused_g64_np(w, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="symmetric"):
        quantize_l5_fused_g64_np(w, box_bits=4, symmetric=False, dual_grid=True)

    dummy_r3 = np.zeros((2, L5_FUSED_WORDS_PER_G64[3]), dtype=np.uint32)
    dummy_r4 = np.zeros((2, L5_FUSED_WORDS_PER_G64[4]), dtype=np.uint32)
    with pytest.raises(ValueError, match="dual_grid"):
        dequantize_l5_fused_g64_np(dummy_r3, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="symmetric"):
        dequantize_l5_fused_g64_np(dummy_r4, box_bits=4, symmetric=False, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        unpack_l5_fused_g64(dummy_r3, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        extract_l5_dual_grid_modes(dummy_r3, box_bits=3)

    # Non-bool dual_grid rejected strictly
    with pytest.raises(ValueError, match="boolean"):
        quantize_l5_fused_g64_np(w, box_bits=4, dual_grid=1)  # type: ignore[arg-type]

    # Negative scale rejected by pack_l5_fused_g64(dual_grid=True)
    z = np.zeros((1, 2, 32), dtype=np.uint8)
    h = np.zeros((1, 2), dtype=np.uint8)
    m = np.zeros((1, 2), dtype=np.uint8)
    a = np.zeros((1, 2), dtype=np.uint16)
    with pytest.raises(ValueError, match="Negative scale"):
        pack_l5_fused_g64(
            z,
            h,
            m,
            a,
            np.array([[-0.5]], dtype=np.float16),
            box_bits=4,
            dual_grid=True,
            mode_bits=np.array([[1]], dtype=np.uint8),
        )

    # Metal public entry points also fail closed
    w_mx = mx.zeros((4, 64), dtype=mx.bfloat16)
    f3_mx = mx.zeros((4, L5_FUSED_WORDS_PER_G64[3]), dtype=mx.uint32)
    f4_mx = mx.zeros((4, L5_FUSED_WORDS_PER_G64[4]), dtype=mx.uint32)
    x_mx = mx.zeros((2, 64), dtype=mx.bfloat16)
    rhs_mx = mx.zeros((2,), dtype=mx.uint32)

    with pytest.raises(ValueError, match="dual_grid"):
        quantize_l5_layer_weights(w_mx, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="symmetric"):
        quantize_l5_layer_weights(w_mx, box_bits=4, symmetric=False, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        qmm_l5(x_mx, f3_mx, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="symmetric"):
        qmm_l5(x_mx, f4_mx, box_bits=4, symmetric=False, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        gather_qmm_l5(x_mx, f3_mx, rhs_mx, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        gather_qmm_l5_grouped(x_mx, f3_mx[None, :, :], None, rhs_mx, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        L5Linear(f3_mx, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        L5ExpertProjection(f3_mx[None, :, :], box_bits=3, dual_grid=True)


# ---------------------------------------------------------------------------
# 2. Bit-Exact Pack/Unpack, 0x8000 Edge Case, Legacy Parity & SQNR Lift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [4, 5])
def test_esam_pack_unpack_bit_exact_and_subgain_6bit_preserved(box_bits: int) -> None:
    rng = np.random.default_rng(100 + box_bits)
    # Quantize real random vectors to obtain valid L5 lattice codewords (z, h, m, a)
    w_src = fwht64_np(rng.standard_normal((6, 128)).astype(np.float32))
    f_init = quantize_l5_fused_g64_np(w_src, box_bits=box_bits, fwht_block=0, dual_grid=True)
    _, z, h, m, a, _, _ = unpack_l5_fused_g64(f_init, box_bits=box_bits, dual_grid=True)
    scales = rng.uniform(0.01, 2.0, size=(6, 2)).astype(np.float16)
    # Exercise full untouched 6-bit sub-gain range [-32, 31]
    sub_q = np.array(
        [[-32, 31], [-17, 16], [-1, 0], [1, -16], [15, -31], [31, -32]],
        dtype=np.int8,
    )
    modes = np.array([[0, 1], [1, 0], [1, 1], [0, 0], [0, 1], [1, 0]], dtype=np.uint8)

    fused = pack_l5_fused_g64(
        z, h, m, a, scales, box_bits=box_bits, subgain_q=sub_q, dual_grid=True, mode_bits=modes
    )
    assert fused.shape == (6, 2 * L5_FUSED_WORDS_PER_G64[box_bits])
    assert fused.dtype == np.uint32

    # Verify w3[15] carries mode bit and w3[26..31] carries untouched 6-bit subgain_q
    w3 = fused.reshape(6, 2, L5_FUSED_WORDS_PER_G64[box_bits])[:, :, 3]
    assert np.array_equal((w3 >> np.uint32(15)) & np.uint32(1), modes.astype(np.uint32))
    assert np.array_equal((w3 >> np.uint32(26)) & np.uint32(63), sub_q.astype(np.int32) & 0x3F)
    assert np.array_equal(extract_l5_dual_grid_modes(fused, box_bits=box_bits), modes)

    _, z_u, h_u, m_u, a_u, s_u, q_u = unpack_l5_fused_g64(
        fused, box_bits=box_bits, dual_grid=True
    )
    assert np.array_equal(z_u, z)
    assert np.array_equal(h_u, h)
    assert np.array_equal(m_u, m)
    assert np.array_equal(a_u, a)
    assert np.array_equal(s_u.view(np.uint16), scales.view(np.uint16))
    assert np.array_equal(q_u, sub_q)
    # Unpack also guarantees 6-bit subgain LUT has full 64 entries
    assert L5_SUBGAIN_LUT.shape == (64,)


@pytest.mark.parametrize("box_bits", [4, 5])
def test_esam_zero_scale_0x8000_edge_case_cpu(box_bits: int) -> None:
    """Explicit `0x8000` (`s_0 == 0.0 / -0.0, mode_bit == 1`) edge case must stay `+0.0`."""
    z = np.ones((2, 2, 32), dtype=np.uint8)
    h = np.ones((2, 2), dtype=np.uint8)
    m = np.zeros((2, 2), dtype=np.uint8)
    a = np.zeros((2, 2), dtype=np.uint16)
    scales = np.array([[0.0], [-0.0]], dtype=np.float16)
    modes = np.array([[1], [1]], dtype=np.uint8)

    fused = pack_l5_fused_g64(
        z, h, m, a, scales, box_bits=box_bits, subgain_q=None, dual_grid=True, mode_bits=modes
    )
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    w3 = fused[:, 3]
    # Exact 0x8000 in lower 16 bits: s_0=+0.0h masked with mode_bit=1 at bit 15
    assert np.all((w3 & np.uint32(0xFFFF)) == np.uint32(0x8000))

    _, _, _, _, _, s_out, q_out = unpack_l5_fused_g64(fused, box_bits=box_bits, dual_grid=True)
    m_out = extract_l5_dual_grid_modes(fused, box_bits=box_bits)
    assert np.all(s_out.view(np.uint16) == np.uint16(0x0000))
    assert np.all(q_out == 0)
    assert np.all(m_out == 1)

    deq = dequantize_l5_fused_g64_np(fused, box_bits=box_bits, dual_grid=True)
    assert np.all(np.isfinite(deq))
    assert np.all(deq == 0.0)

    # Also test an all-zero weight row through quantize + qmm_l5 on CPU
    w_zero = np.zeros((4, 64), dtype=np.float32)
    f_zero = quantize_l5_fused_g64_np(w_zero, box_bits=box_bits, dual_grid=True)
    assert np.all(dequantize_l5_fused_g64_np(f_zero, box_bits=box_bits, dual_grid=True) == 0.0)

    x_mx = mx.ones((3, 64), dtype=mx.bfloat16)
    y_mx = qmm_l5(x_mx, mx.array(fused.reshape(2, wpg), dtype=mx.uint32), box_bits=box_bits, dual_grid=True)
    mx.eval(y_mx)  # guard: allow-eval
    assert np.all(np.asarray(y_mx.astype(mx.float32)) == 0.0)  # guard: allow-fp32


@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("use_subgain", [True, False])
def test_esam_sqnr_lift_and_fast_vs_exact_warped_parity(
    box_bits: int, use_subgain: bool
) -> None:
    rng = np.random.default_rng(777 + box_bits * 10 + int(use_subgain))
    w = rng.standard_normal((16, 256)).astype(np.float32)
    w_rot = fwht64_np(w)

    f_std = quantize_l5_fused_g64_np(
        w_rot, box_bits=box_bits, fwht_block=0, use_subgain=use_subgain, dual_grid=False
    )
    f_dg_fast = quantize_l5_fused_g64_np(
        w_rot,
        box_bits=box_bits,
        fwht_block=0,
        use_subgain=use_subgain,
        mode="fast",
        dual_grid=True,
    )
    d_std = dequantize_l5_fused_g64_np(
        f_std, box_bits=box_bits, use_subgain=use_subgain, dual_grid=False
    )
    d_dg = dequantize_l5_fused_g64_np(
        f_dg_fast, box_bits=box_bits, use_subgain=use_subgain, dual_grid=True
    )
    sq_std = _sqnr_db(w_rot, d_std)
    sq_dg = _sqnr_db(w_rot, d_dg)
    assert sq_dg > sq_std + 0.12, f"R{box_bits} sub={use_subgain}: {sq_std:.3f} -> {sq_dg:.3f} dB"

    modes = extract_l5_dual_grid_modes(f_dg_fast, box_bits=box_bits)
    m1_frac = float(np.mean(modes))
    assert 0.05 < m1_frac < 0.95, f"Expected both modes used, got mode1_frac={m1_frac:.3f}"

    # Verify fast vs exact warped CVP parity on a small slice
    w_small = w_rot[:2, :128]
    f_fast_s = quantize_l5_fused_g64_np(
        w_small, box_bits=box_bits, fwht_block=0, use_subgain=use_subgain, mode="fast", dual_grid=True
    )
    f_exact_s = quantize_l5_fused_g64_np(
        w_small, box_bits=box_bits, fwht_block=0, use_subgain=use_subgain, mode="exact", dual_grid=True
    )
    sq_f = _sqnr_db(
        w_small, dequantize_l5_fused_g64_np(f_fast_s, box_bits=box_bits, use_subgain=use_subgain, dual_grid=True)
    )
    sq_e = _sqnr_db(
        w_small, dequantize_l5_fused_g64_np(f_exact_s, box_bits=box_bits, use_subgain=use_subgain, dual_grid=True)
    )
    assert abs(sq_e - sq_f) <= 0.05, f"fast={sq_f:.4f} vs exact={sq_e:.4f} dB"


def test_esam_r5_explicit_alpha_grid_and_box_gauge_both_work() -> None:
    """R5 dual_grid composes cleanly with both default box-gauge (`dbe94b5`) and explicit alpha_grid."""
    rng = np.random.default_rng(2026)
    w = fwht64_np(rng.standard_normal((8, 128)).astype(np.float32))

    # Default box-gauge (`alpha_grid=None`)
    f_g0 = quantize_l5_fused_g64_np(w, box_bits=5, fwht_block=0, dual_grid=False)
    f_g1 = quantize_l5_fused_g64_np(w, box_bits=5, fwht_block=0, dual_grid=True)
    assert _sqnr_db(w, dequantize_l5_fused_g64_np(f_g1, box_bits=5, dual_grid=True)) > _sqnr_db(
        w, dequantize_l5_fused_g64_np(f_g0, box_bits=5, dual_grid=False)
    )

    # Explicit fixed alpha_grid (`DEFAULT_L5_ALPHA_GRID_R5`)
    f_a0 = quantize_l5_fused_g64_np(
        w, box_bits=5, fwht_block=0, alpha_grid=DEFAULT_L5_ALPHA_GRID_R5, dual_grid=False
    )
    f_a1 = quantize_l5_fused_g64_np(
        w, box_bits=5, fwht_block=0, alpha_grid=DEFAULT_L5_ALPHA_GRID_R5, dual_grid=True
    )
    assert _sqnr_db(w, dequantize_l5_fused_g64_np(f_a1, box_bits=5, dual_grid=True)) > _sqnr_db(
        w, dequantize_l5_fused_g64_np(f_a0, box_bits=5, dual_grid=False)
    )


# ---------------------------------------------------------------------------
# 3. MSL Static Unmask Invariant Across EVERY Kernel Path (Pure CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_esam_msl_unmask_invariant_all_nax_and_bsep_paths(
    box_bits: int, dtype: mx.Dtype
) -> None:
    """Every dual_grid=True MSL source MUST unmask `w3 & 0x7FFFu`; dual_grid=False MUST NOT."""
    nax_hdr = _build_nax_header()
    assert f"decode_l5_32d_r{box_bits}_dg_tg" in nax_hdr
    mma_hdr = _build_mma_header()
    assert f"decode_l5_16d_r{box_bits}_dg_f32" in mma_hdr

    # 1. MPP direct-device (`BM=8`, `BM=32`)
    for bm, bn, sgs in ((8, 32, 2), (32, 64, 4)):
        src_dg, _, k_dg = _build_l5_nax_mpp_source(
            bm=bm, bn=bn, num_sgs=sgs, box_bits=box_bits, symmetric=True, use_subgain=True,
            dtype=dtype, dual_grid=True,
        )
        assert "_dg1_" in k_dg
        assert "ushort(w3 & 0x7FFFu)" in src_dg
        assert "ushort(w3)" not in src_dg
        assert f"decode_l5_32d_r{box_bits}_dg_tg" in src_dg

        src_std, _, k_std = _build_l5_nax_mpp_source(
            bm=bm, bn=bn, num_sgs=sgs, box_bits=box_bits, symmetric=True, use_subgain=True,
            dtype=dtype, dual_grid=False,
        )
        assert "_dg0_" in k_std
        assert "0x7FFFu" not in src_std
        assert "ushort(w3)" in src_std

    # 2. NAXTile dense (`BM=16/32/64/128`) & grouped (`BM=16 1x2`, `BM=32 2x2`) — covers BOTH tpr=1 and tpr=2!
    tile_configs = (
        ("dense", 16, 32, 1, 1, False),   # tpr=1
        ("dense", 32, 64, 2, 2, False),   # tpr=2
        ("dense", 64, 64, 2, 2, False),   # tpr=2
        ("dense", 128, 64, 4, 1, False),  # tpr=2
        ("grouped", 16, 64, 1, 2, True),  # tpr=1
        ("grouped", 32, 64, 2, 2, False), # tpr=2
    )
    for mk, bm, bn, wm, wn, exp_lhs in tile_configs:
        src_dg, _, k_dg = _build_l5_naxtile_source(
            mode_kind=mk, bm=bm, bn=bn, wm=wm, wn=wn, sk=32, box_bits=box_bits,
            symmetric=True, use_subgain=True, dtype=dtype, use_explicit_lhs=exp_lhs, dual_grid=True,
        )
        assert "_dg1_" in k_dg
        assert "ushort(w3 & 0x7FFFu)" in src_dg
        assert "ushort(w3)" not in src_dg
        assert f"decode_l5_32d_r{box_bits}_dg_tg" in src_dg

        src_std, _, k_std = _build_l5_naxtile_source(
            mode_kind=mk, bm=bm, bn=bn, wm=wm, wn=wn, sk=32, box_bits=box_bits,
            symmetric=True, use_subgain=True, dtype=dtype, use_explicit_lhs=exp_lhs, dual_grid=False,
        )
        assert "_dg0_" in k_std
        assert "0x7FFFu" not in src_std

    # 3. Loader helper directly (`tpr=1` and `tpr=2`)
    for tpr in (1, 2):
        _, _, body_dg = _emit_l5_nax_weight_loader(
            box_bits=box_bits, use_subgain=True, threads_per_row=tpr, bk_padded=72,
            op_t="bfloat", use_exp_offset=False, dual_grid=True,
        )
        assert "ushort(w3 & 0x7FFFu)" in body_dg
        assert "ushort(w3)" not in body_dg

    # 4. B_sep half helper directly
    bsep_dg = _emit_b_sep_half(box_bits, 0, 2, True, dual_grid=True)
    assert "(w3_0 & 0x8000u)" in bsep_dg
    assert f"M1_CZ{box_bits - 3}" in bsep_dg
    bsep_std = _emit_b_sep_half(box_bits, 0, 2, True, dual_grid=False)
    assert "0x8000u" not in bsep_std


# ---------------------------------------------------------------------------
# 4. Modules, Spec-Key Isolation & `l5_io` Persistence Round-Trip (Pure CPU)
# ---------------------------------------------------------------------------


def test_esam_modules_spec_key_isolation_and_split_q_gate_cpu() -> None:
    rng = np.random.default_rng(314)
    lin_a = nn.Linear(64, 16, bias=True)
    lin_a.weight = mx.array(rng.standard_normal((16, 64)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    lin_a.bias = mx.array(rng.standard_normal((16,)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32

    lin_b = nn.Linear(64, 16, bias=True)
    lin_b.weight = mx.array(rng.standard_normal((16, 64)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32
    lin_b.bias = mx.array(rng.standard_normal((16,)).astype(np.float32)).astype(mx.bfloat16)  # guard: allow-fp32

    l5_dg = L5Linear.from_linear(lin_a, box_bits=4, dual_grid=True)
    l5_std = L5Linear.from_linear(lin_b, box_bits=4, dual_grid=False)
    assert l5_dg.dual_grid is True and l5_dg.spec["dual_grid"] is True
    assert l5_std.dual_grid is False and l5_std.spec["dual_grid"] is False

    # Spec key MUST separate dual_grid=True from dual_grid=False so they never fuse into one bucket!
    assert l5_linear_spec_key(l5_dg) != l5_linear_spec_key(l5_std)
    with pytest.raises(ValueError, match="mismatched specs"):
        concat_compatible_l5_linears([l5_dg, l5_std])

    grp = build_l5_bucketed_linear_group([("a", l5_dg), ("b", l5_std)], enable_fusion=True)
    assert len(grp.buckets) == 2

    # Compatible dual_grid=True linears DO fuse and preserve dual_grid=True
    l5_dg2 = L5Linear.from_linear(lin_b, box_bits=4, dual_grid=True)
    cat = concat_compatible_l5_linears([l5_dg, l5_dg2])
    assert cat.dual_grid is True

    # split_l5_q_proj_to_q_gate preserves dual_grid=True
    q_only, g_only = split_l5_q_proj_to_q_gate(l5_dg, num_q_heads=2, head_dim=4)
    assert q_only.dual_grid is True and g_only.dual_grid is True


class _ToyDenseLayer(nn.Module):
    def __init__(self, d_in: int = 64, d_out: int = 16, *, seed: int = 0) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)

        def _mk(n_out: int, n_in: int) -> nn.Linear:
            m = nn.Linear(n_in, n_out, bias=False)
            m.weight = mx.array(rng.standard_normal((n_out, n_in)).astype(np.float32)).astype(  # guard: allow-fp32
                mx.bfloat16
            )
            return m

        class _Attn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = _mk(d_out, d_in)
                self.k_proj = _mk(d_out, d_in)
                self.v_proj = _mk(d_out, d_in)
                self.o_proj = _mk(d_in, d_in)

        class _MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = _mk(d_out, d_in)
                self.up_proj = _mk(d_out, d_in)
                self.down_proj = _mk(d_in, d_in)

        self.self_attn = _Attn()
        self.mlp = _MLP()


class _ToySwitchLayer(nn.Module):
    def __init__(self, e_dim: int = 4, d_h: int = 64, d_ff: int = 64, *, seed: int = 1) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)

        class _W(nn.Module):
            def __init__(self, shape: tuple[int, ...]) -> None:
                super().__init__()
                self.weight = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(  # guard: allow-fp32
                    mx.bfloat16
                )

        class _Sw(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = _W((e_dim, 2 * d_ff, d_h))
                self.down_proj = _W((e_dim, d_h, d_ff))

        class _MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.switch_mlp = _Sw()

        self.mlp = _MLP()


class _ToyModel(nn.Module):
    def __init__(self, layers: list[nn.Module]) -> None:
        super().__init__()
        self.layers = layers


def test_esam_l5_io_save_reload_roundtrip_and_fail_closed_manifest(tmp_path: Path) -> None:
    # 1. Mixed dense + MoE model with dual_grid=True default + per-projection dual_grid=False override
    m_src = _ToyModel([_ToyDenseLayer(seed=11), _ToySwitchLayer(seed=22)])
    m_dst = _ToyModel([_ToyDenseLayer(seed=99), _ToySwitchLayer(seed=88)])

    out_dir = tmp_path / "l5_esam_mixed"
    manifest = save_l5_model_dir(
        m_src,
        out_dir,
        box_bits=4,
        dual_grid=True,
        in_place=True,
        projection_specs={
            "layers.0.self_attn.k_proj": {"dual_grid": False},
            "layers.0.mlp.down_proj": {"box_bits": 5, "dual_grid": True},
            "layers.1.mlp.switch_mlp.down_proj": {"dual_grid": False},
        },
    )
    assert manifest.dual_grid is True
    assert manifest.resolve_projection_spec("layers.0.self_attn.q_proj")["dual_grid"] is True
    assert manifest.resolve_projection_spec("layers.0.self_attn.k_proj")["dual_grid"] is False
    assert manifest.resolve_projection_spec("layers.0.mlp.down_proj")["box_bits"] == 5
    assert manifest.resolve_projection_spec("layers.0.mlp.down_proj")["dual_grid"] is True
    assert manifest.resolve_projection_spec("layers.1.mlp.switch_mlp.gate_up_proj")["dual_grid"] is True
    assert manifest.resolve_projection_spec("layers.1.mlp.switch_mlp.down_proj")["dual_grid"] is False

    installed = install_l5_adapters_from_dir(m_dst, out_dir)
    assert installed == [0, 1]

    # Verify exact dual_grid restoration and 0.0 ULP forward parity
    assert isinstance(m_dst.layers[0].self_attn.q_proj, L5Linear)
    assert m_dst.layers[0].self_attn.q_proj.dual_grid is True
    assert m_dst.layers[0].self_attn.k_proj.dual_grid is False
    assert m_dst.layers[0].mlp.down_proj.box_bits == 5
    assert m_dst.layers[0].mlp.down_proj.dual_grid is True
    assert isinstance(m_dst.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
    assert m_dst.layers[1].mlp.switch_mlp.gate_up_proj.dual_grid is True
    assert m_dst.layers[1].mlp.switch_mlp.down_proj.dual_grid is False

    x = mx.array(np.random.default_rng(7).standard_normal((3, 64)).astype(np.float32)).astype(  # guard: allow-fp32
        mx.bfloat16
    )
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        y_src = getattr(m_src.layers[0].self_attn, attr)(x)
        y_dst = getattr(m_dst.layers[0].self_attn, attr)(x)
        assert np.array_equal(_u16_bits(y_src), _u16_bits(y_dst))

    y_dn_src = m_src.layers[0].mlp.down_proj(x)
    y_dn_dst = m_dst.layers[0].mlp.down_proj(x)
    assert np.array_equal(_u16_bits(y_dn_src), _u16_bits(y_dn_dst))

    experts = mx.array([[0, 2], [1, 3], [2, 0]], dtype=mx.uint32)
    y_moe_src = m_src.layers[1].mlp.switch_mlp(x, experts)
    y_moe_dst = m_dst.layers[1].mlp.switch_mlp(x, experts)
    assert np.array_equal(_u16_bits(y_moe_src), _u16_bits(y_moe_dst))

    # 2. Legacy manifest missing "dual_grid" defaults safely to False
    legacy_dir = tmp_path / "l5_legacy"
    rel = save_l5_layer_safetensors(
        legacy_dir, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    (legacy_dir / L5_MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": 1, "kind": "dense", "box_bits": 4, "layer_files": {"0": rel}}),
        encoding="utf-8",
    )
    leg_m = discover_l5_layer_files(legacy_dir)
    assert leg_m.dual_grid is False
    leg_t = load_l5_layer_tensors(legacy_dir, 0, rel)
    leg_lin = load_l5_linear(leg_t, "layers.0.mlp.down_proj", manifest=leg_m)
    assert leg_lin.dual_grid is False

    # 3. Corrupt manifests fail closed
    bad_dir = tmp_path / "l5_bad"
    rel_b = save_l5_layer_safetensors(
        bad_dir, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    bad_payloads: list[dict[str, Any]] = [
        {"format_version": 1, "box_bits": 4, "dual_grid": 1, "layer_files": {"0": rel_b}},
        {"format_version": 1, "box_bits": 4, "dual_grid": "true", "layer_files": {"0": rel_b}},
        {"format_version": 1, "box_bits": 3, "dual_grid": True, "layer_files": {"0": rel_b}},
        {
            "format_version": 1,
            "box_bits": 4,
            "symmetric": False,
            "dual_grid": True,
            "layer_files": {"0": rel_b},
        },
        # Inherited box_bits=3 + override dual_grid=True
        {
            "format_version": 1,
            "box_bits": 3,
            "dual_grid": False,
            "layer_files": {"0": rel_b},
            "projection_specs": {"layers.0.mlp.down_proj": {"dual_grid": True}},
        },
        # Inherited dual_grid=True + override box_bits=3 without turning off dual_grid
        {
            "format_version": 1,
            "box_bits": 4,
            "dual_grid": True,
            "layer_files": {"0": rel_b},
            "projection_specs": {"layers.0.mlp.down_proj": {"box_bits": 3}},
        },
    ]
    for payload in bad_payloads:
        (bad_dir / L5_MANIFEST_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            discover_l5_layer_files(bad_dir)

    # write_l5_manifest and save_l5_model_dir also fail closed
    with pytest.raises(ValueError, match="dual_grid"):
        write_l5_manifest(bad_dir, kind="dense", layer_files={0: rel_b}, box_bits=3, dual_grid=True)
    with pytest.raises(ValueError, match="dual_grid"):
        save_l5_model_dir(_ToyModel([_ToyDenseLayer(seed=5)]), tmp_path / "fail_save", box_bits=3, dual_grid=True)


# ---------------------------------------------------------------------------
# 5. Metal / Apple10 NAX Full Parity Matrix (Runs on M5, Skipped in CPU-Only Mode)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_metal_gpu(), reason="Requires Metal GPU (skipped in CPU-only mode)")
@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("encoder_mode", ["fast", "exact"])
@pytest.mark.parametrize("use_subgain", [True, False])
def test_esam_gpu_vs_cpu_encoder_parity_metal(
    box_bits: int, encoder_mode: str, use_subgain: bool
) -> None:
    rng = np.random.default_rng(4242 + box_bits * 10 + int(use_subgain))
    w = rng.standard_normal((16, 128)).astype(np.float32)
    w_rot = fwht64_np(w)

    fused_gpu_mx, stats = quantize_l5_layer_weights(
        mx.array(w, dtype=mx.float32),  # guard: allow-fp32
        box_bits=box_bits,
        encoder_mode=encoder_mode,
        input_transform="fwht64",
        use_subgain=use_subgain,
        dual_grid=True,
        return_stats=True,
    )
    assert isinstance(fused_gpu_mx, mx.array)
    mx.eval(fused_gpu_mx)  # guard: allow-eval
    fused_gpu_np = np.asarray(fused_gpu_mx, dtype=np.uint32)
    deq_gpu = dequantize_l5_fused_g64_np(
        fused_gpu_np, box_bits=box_bits, use_subgain=use_subgain, dual_grid=True
    )
    sq_gpu = _sqnr_db(w_rot, deq_gpu)

    fused_cpu_np = quantize_l5_fused_g64_np(
        w_rot,
        box_bits=box_bits,
        fwht_block=0,
        use_subgain=use_subgain,
        mode=encoder_mode,
        dual_grid=True,
    )
    deq_cpu = dequantize_l5_fused_g64_np(
        fused_cpu_np, box_bits=box_bits, use_subgain=use_subgain, dual_grid=True
    )
    sq_cpu = _sqnr_db(w_rot, deq_cpu)
    assert abs(sq_gpu - sq_cpu) <= 0.05, f"GPU={sq_gpu:.4f} vs CPU={sq_cpu:.4f} dB"
    assert abs(stats.sqnr_db - sq_gpu) <= 0.05


@pytest.mark.skipif(not _has_metal_gpu(), reason="Requires Metal GPU (skipped in CPU-only mode)")
@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_dim,k_dim", [(128, 128), (133, 192)])
def test_esam_dense_and_0x8000_parity_all_m_metal(
    box_bits: int, dtype: mx.Dtype, n_dim: int, k_dim: int
) -> None:
    """Verify B_sep, B_sep_mt, NAXTile (BM=16/32/64/128), MPP (BM=32), and MMA across M=1..256."""
    rng = np.random.default_rng(900 + box_bits * 100 + n_dim)
    w = rng.standard_normal((n_dim, k_dim)).astype(np.float32) * 0.25
    fused_mx = quantize_l5_layer_weights(
        mx.array(w, dtype=mx.float32),  # guard: allow-fp32
        box_bits=box_bits,
        input_transform="fwht64",
        use_subgain=True,
        dual_grid=True,
    )
    assert isinstance(fused_mx, mx.array)
    mx.eval(fused_mx)  # guard: allow-eval
    fused_np = np.asarray(fused_mx, dtype=np.uint32).copy()

    # Inject explicit 0x8000 (`s_0 = +0.0h, mode_bit = 1`) on row 0, all groups!
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    n_grps = k_dim // 64
    f_view = fused_np.reshape(n_dim, n_grps, wpg)
    f_view[0, :, 3] = (f_view[0, :, 3] & np.uint32(0xFFFF0000)) | np.uint32(0x8000)
    fused_edge_mx = mx.array(fused_np, dtype=mx.uint32)
    mx.eval(fused_edge_mx)  # guard: allow-eval

    w_deq = dequantize_l5_fused_g64_np(
        fused_np, box_bits=box_bits, use_subgain=True, dual_grid=True
    )
    assert np.all(w_deq[0] == 0.0)

    tol = 6e-3 if dtype == mx.bfloat16 else 1.5e-3
    for m_tok in (1, 2, 4, 8, 16, 32, 64, 256):
        x_f32 = rng.standard_normal((m_tok, k_dim)).astype(np.float32) * 0.5
        x_mx = mx.array(x_f32, dtype=mx.float32).astype(dtype)  # guard: allow-fp32
        mx.eval(x_mx)  # guard: allow-eval
        x_cast = np.asarray(x_mx.astype(mx.float32))  # guard: allow-fp32
        ref = x_cast @ w_deq.T

        y_auto = qmm_l5(x_mx, fused_edge_mx, box_bits=box_bits, use_subgain=True, dual_grid=True)
        rel = _rel_vs_cast(y_auto, ref, dtype)
        assert rel <= tol, f"R{box_bits} {dtype} ({n_dim}x{k_dim}) M={m_tok} auto rel={rel:.5f}"
        y_auto_np = np.asarray(y_auto.astype(mx.float32))  # guard: allow-fp32
        assert np.all(y_auto_np[:, 0] == 0.0), f"0x8000 row leaked non-zero at M={m_tok}"

        # Also explicitly check simdgroup MMA fallback at M in {4, 32}
        if m_tok in (4, 32):
            y_mma = qmm_l5(
                x_mx,
                fused_edge_mx,
                box_bits=box_bits,
                use_subgain=True,
                dual_grid=True,
                backend="simdgroup",
            )
            rel_mma = _rel_vs_cast(y_mma, ref, dtype)
            assert rel_mma <= tol, f"R{box_bits} {dtype} M={m_tok} MMA rel={rel_mma:.5f}"
            assert np.all(np.asarray(y_mma.astype(mx.float32))[:, 0] == 0.0)  # guard: allow-fp32


@pytest.mark.skipif(not _has_metal_gpu(), reason="Requires Metal GPU (skipped in CPU-only mode)")
@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("explicit_lhs", [False, True])
def test_esam_grouped_moe_parity_sparse_and_nax_metal(
    box_bits: int, dtype: mx.Dtype, explicit_lhs: bool
) -> None:
    """Verify grouped MoE sparse B_sep (`b_tile=4`) and NAXTile/MMA (`M=32`, `lhs=True/False`)."""
    rng = np.random.default_rng(700 + box_bits * 10 + int(explicit_lhs))
    e_dim, n_dim, k_dim = 8, 133, 128
    w = rng.standard_normal((e_dim, n_dim, k_dim)).astype(np.float32) * 0.25
    fused_mx = quantize_l5_layer_weights(
        mx.array(w, dtype=mx.float32),  # guard: allow-fp32
        box_bits=box_bits,
        input_transform="fwht64",
        use_subgain=True,
        dual_grid=True,
    )
    assert isinstance(fused_mx, mx.array)
    mx.eval(fused_mx)  # guard: allow-eval
    fused_np = np.asarray(fused_mx, dtype=np.uint32)
    w_deq = dequantize_l5_fused_g64_np(
        fused_np, box_bits=box_bits, use_subgain=True, dual_grid=True
    )

    m_tok, top_k = 32, 2
    m_tasks = m_tok * top_k
    x_rows = m_tok if explicit_lhs else m_tasks
    x_f32 = rng.standard_normal((x_rows, k_dim)).astype(np.float32) * 0.5
    x_mx = mx.array(x_f32, dtype=mx.float32).astype(dtype)  # guard: allow-fp32
    rhs_np = np.sort(rng.integers(0, e_dim, size=(m_tasks,), dtype=np.uint32))
    lhs_np = (
        rng.integers(0, m_tok, size=(m_tasks,), dtype=np.uint32)
        if explicit_lhs
        else np.arange(m_tasks, dtype=np.uint32)
    )
    rhs_mx = mx.array(rhs_np, dtype=mx.uint32)
    lhs_mx = mx.array(lhs_np, dtype=mx.uint32) if explicit_lhs else None
    mx.eval(x_mx, rhs_mx)  # guard: allow-eval

    x_cast = np.asarray(x_mx.astype(mx.float32))  # guard: allow-fp32
    ref = np.einsum("mk,mnk->mn", x_cast[lhs_np], w_deq[rhs_np], optimize=True)
    tol = 6e-3 if dtype == mx.bfloat16 else 1.5e-3

    # Test sparse B_sep (`b_tile=4`), auto (NAXTile on M5), and explicit MMA fallback
    for bt, bk in ((4, "auto"), (16, "auto"), (16, "simdgroup")):
        y = gather_qmm_l5_grouped(
            x_mx,
            fused_mx,
            lhs_mx,
            rhs_mx,
            box_bits=box_bits,
            use_subgain=True,
            dual_grid=True,
            sorted_indices=True,
            b_tile=bt,
            backend=bk,
        )
        rel = _rel_vs_cast(y, ref, dtype)
        assert rel <= tol, f"MoE R{box_bits} {dtype} lhs={explicit_lhs} bt={bt} bk={bk} rel={rel:.5f}"
