"""Unit & parity tests for E8-2b WC1_C zero-byte sign-bit companding (fs-pstv)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.e8_lattice import (
    DEFAULT_E8_CL1152_MIN_K,
    E8_2B_WC1_C_CB1,
    E8_2B_WC1_C_SHIFT0,
    E8_2B_WC1_C_SHIFT_OFFSET,
    E8_DIM,
    E8_GROUP_SIZE,
    E8ExpertProjection,
    E8LayerManifest,
    FastE8SwitchGLUAdapter,
    VALID_E8_COMPAND_MODES,
    dequantize_e8_2b_cl1152_np,
    dequantize_e8_np,
    discover_e8_layer_files,
    fwht64_metal,
    gather_qmm_e8,
    gather_qmm_e8_cl1152,
    gather_qmm_e8_cl1152_grouped,
    gather_qmm_e8_grouped,
    install_e8_adapters_from_dir,
    load_e8_switch_glu_adapter,
    nearest_e8_bounded,
    pack_e8_2b_cl1152,
    pack_e8_2b_cl1152_mx,
    pack_e8_codes,
    quantize_e8_block,
    quantize_e8_layer_weights,
)
from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    if _cpu_only_requested():
        return False
    return mx.metal.is_available()


@pytest.fixture(autouse=True)
def _honor_cpu_only_env():
    """Force mx.cpu for every test when FAST_SILICON_CPU_ONLY=1 or MLX_DEFAULT_DEVICE=cpu."""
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
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30))


def _rel_vs_cast(got_mx: mx.array, ref_f32: np.ndarray, dtype: mx.Dtype) -> float:
    ref_cast = np.asarray(mx.array(ref_f32, dtype=mx.float32).astype(dtype).astype(mx.float32))
    got_f32 = np.asarray(got_mx.astype(mx.float32))
    denom = float(np.linalg.norm(ref_cast)) + 1e-12
    return float(np.linalg.norm(got_f32 - ref_cast) / denom)


# ---------------------------------------------------------------------------
# 1. Validation Guards & Invalid Mode Rejection
# ---------------------------------------------------------------------------


def test_e8_wc1_c_validation_guards() -> None:
    assert VALID_E8_COMPAND_MODES == ("none", "wc1_c")
    assert E8_2B_WC1_C_CB1 == 1.75
    assert E8_2B_WC1_C_SHIFT_OFFSET == 0.15625
    assert E8_2B_WC1_C_SHIFT0 == -1.78125

    v = np.zeros((4, E8_DIM), dtype=np.float64)
    w = np.zeros((1, 4, E8_GROUP_SIZE), dtype=np.float32)
    c2 = mx.zeros((1, 4, 4), dtype=mx.uint32)
    s2 = mx.zeros((1, 4, 1), dtype=mx.float16)
    c3 = mx.zeros((1, 4, 6), dtype=mx.uint32)
    s3 = mx.zeros((1, 4, 1), dtype=mx.float16)
    cl2 = pack_e8_2b_cl1152_mx(c2, s2)
    x = mx.zeros((1, E8_GROUP_SIZE), dtype=mx.float16)
    rhs_empty = mx.zeros((0,), dtype=mx.uint32)
    rhs_one = mx.zeros((1,), dtype=mx.uint32)

    # bits=3 MUST reject wc1_c everywhere
    with pytest.raises(ValueError, match="bits=2"):
        nearest_e8_bounded(v, bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        dequantize_e8_np(np.zeros((1, 4, 6), dtype=np.uint32), np.zeros((1, 4, 1), dtype=np.float16), bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        quantize_e8_block(w, bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        quantize_e8_layer_weights(w, bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        gather_qmm_e8(x, c3, s3, rhs_empty, bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        gather_qmm_e8_grouped(x, c3, s3, None, rhs_empty, bits=3, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="bits=2"):
        E8ExpertProjection(c3, s3, bits=3, compand_mode="wc1_c")

    # symmetric=False MUST reject wc1_c everywhere
    with pytest.raises(ValueError, match="symmetric=True"):
        nearest_e8_bounded(v, bits=2, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        dequantize_e8_np(np.zeros((1, 4, 4), dtype=np.uint32), np.zeros((1, 4, 1), dtype=np.float16), bits=2, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        dequantize_e8_2b_cl1152_np(np.asarray(cl2), n_dim=4, k_dim=E8_GROUP_SIZE, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        quantize_e8_block(w, bits=2, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        gather_qmm_e8(x, c2, s2, rhs_one, bits=2, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        gather_qmm_e8_cl1152(x, cl2, rhs_empty, n_dim=4, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        gather_qmm_e8_cl1152_grouped(x, cl2, None, rhs_empty, n_dim=4, symmetric=False, compand_mode="wc1_c")
    with pytest.raises(ValueError, match="symmetric=True"):
        E8ExpertProjection(c2, s2, bits=2, symmetric=False, compand_mode="wc1_c")

    # Unknown compand_mode MUST reject loudly even on empty batches
    for bad in ("arm_a", "wc1", "invalid"):
        with pytest.raises(ValueError, match="Unsupported compand_mode"):
            gather_qmm_e8(x, c2, s2, rhs_empty, bits=2, compand_mode=bad)
        with pytest.raises(ValueError, match="Unsupported compand_mode"):
            gather_qmm_e8_cl1152(x, cl2, rhs_empty, n_dim=4, compand_mode=bad)


# ---------------------------------------------------------------------------
# 2. Exact Brute-Force Global Optimality & Signed-Scale Symmetry Identity
# ---------------------------------------------------------------------------


def test_wc1_c_nearest_e8_brute_force_global_optimality() -> None:
    """Verify exact nearest_e8_bounded(..., compand_mode='wc1_c') against all 65,536 codewords."""
    rng = np.random.default_rng(20261208)
    v = rng.standard_normal((24, E8_DIM)) * 1.35

    y_fast, u_fast, c_fast = nearest_e8_bounded(v, bits=2, symmetric=True, compand_mode="wc1_c")
    assert np.all((np.sum(u_fast, axis=-1) & 1) == 0), "D8 bit-0 parity violated"

    # Exhaustively enumerate all 2 * 4^8 / 2 = 65,536 valid even-parity E8-2b WC1_C points
    l0 = np.array(
        [
            E8_2B_WC1_C_SHIFT0,
            E8_2B_WC1_C_SHIFT0 + 1.0,
            E8_2B_WC1_C_SHIFT0 + E8_2B_WC1_C_CB1,
            E8_2B_WC1_C_SHIFT0 + 1.0 + E8_2B_WC1_C_CB1,
        ],
        dtype=np.float64,
    )
    l1 = l0 + 0.5
    grid = np.indices((4,) * E8_DIM, dtype=np.uint8).reshape(E8_DIM, -1).T  # (65536, 8)
    even_u = grid[(np.sum(grid, axis=-1) & 1) == 0]  # (32768, 8)
    all_pts = np.concatenate([l0[even_u], l1[even_u]], axis=0)  # (65536, 8)

    for i in range(v.shape[0]):
        d_bf = float(np.min(np.sum((all_pts - v[i]) ** 2, axis=-1)))
        d_got = float(np.sum((y_fast[i] - v[i]) ** 2))
        assert abs(d_got - d_bf) < 1e-12, f"vec {i}: got {d_got}, bf {d_bf}"

    # Verify exact central-negation identity: -L0[::-1] == L1_pos and -L1[::-1] == L0_pos
    l0_pos = l0 + 2.0 * E8_2B_WC1_C_SHIFT_OFFSET
    l1_pos = l1 + 2.0 * E8_2B_WC1_C_SHIFT_OFFSET
    np.testing.assert_allclose(-l0[::-1], l1_pos, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(-l1[::-1], l0_pos, atol=1e-15, rtol=0.0)


def test_wc1_c_encoder_sqnr_gain_signed_scales_and_legacy_bit_exactness() -> None:
    """Verify WC1_C beats stock E8-2b on Gaussian weights, emits both signs, and preserves stock."""
    rng = np.random.default_rng(777)
    w = (rng.standard_normal((2, 32, 512)) * 0.05).astype(np.float32)

    # Raw headerless encode/decode symmetry: quantize_e8_block defaults to compand_mode='none'
    # (matching dequantize_e8_np default), while explicit compand_mode='auto' selects 'wc1_c' for
    # symmetric 2-bit and 'none' for 3-bit (Row 70 fence).
    c_def, s_def = quantize_e8_block(w, bits=2, symmetric=True)
    c_none, s_none = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="none")
    c_auto, s_auto = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="auto")
    c_wc_exp, s_wc_exp = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="wc1_c")
    c_3b_auto, s_3b_auto = quantize_e8_block(w[:, :4, :128], bits=3, symmetric=True, compand_mode="auto")
    c_3b_none, s_3b_none = quantize_e8_block(w[:, :4, :128], bits=3, symmetric=True, compand_mode="none")
    mx.eval(c_def, s_def, c_none, s_none, c_auto, s_auto, c_wc_exp, s_wc_exp, c_3b_auto, s_3b_auto, c_3b_none, s_3b_none)
    np.testing.assert_array_equal(np.asarray(c_def), np.asarray(c_none))
    np.testing.assert_array_equal(np.asarray(s_def).view(np.uint16), np.asarray(s_none).view(np.uint16))
    deq_def = dequantize_e8_np(np.asarray(c_def), np.asarray(s_def), bits=2, symmetric=True)
    assert _sqnr_db(w, deq_def) > 9.5, f"Default raw E8-2b encode/decode SQNR regressed: {_sqnr_db(w, deq_def):.2f} dB"
    np.testing.assert_array_equal(np.asarray(c_auto), np.asarray(c_wc_exp))
    np.testing.assert_array_equal(np.asarray(s_auto).view(np.uint16), np.asarray(s_wc_exp).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(c_3b_auto), np.asarray(c_3b_none))
    np.testing.assert_array_equal(np.asarray(s_3b_auto).view(np.uint16), np.asarray(s_3b_none).view(np.uint16))

    # WC1_C encoder uses both positive and negative FP16 scales and improves SQNR > +0.20 dB
    c_wc, s_wc, st_wc = quantize_e8_layer_weights(
        w, bits=2, apply_fwht=True, symmetric=True, compand_mode="wc1_c", return_stats=True
    )
    c_st, s_st, st_st = quantize_e8_layer_weights(
        w, bits=2, apply_fwht=True, symmetric=True, compand_mode="none", return_stats=True
    )
    mx.eval(c_wc, s_wc, c_st, s_st)
    s_wc_np = np.asarray(s_wc, dtype=np.float16)
    neg_frac = float(np.mean(s_wc_np < 0))
    assert 0.35 < neg_frac < 0.65, f"Expected balanced +-scale split, got neg_frac={neg_frac:.3f}"
    assert st_wc.sqnr_db - st_st.sqnr_db > 0.18, (
        f"Expected WC1_C gain > +0.18 dB over stock E8-2b, got {st_wc.sqnr_db:.4f} vs {st_st.sqnr_db:.4f}"
    )

    # Verify return_stats SQNR matches manual dequantize_e8_np exactly
    w_rot = fwht64_metal(mx.array(w), out_dtype=mx.float32)
    mx.eval(w_rot)
    deq_wc = dequantize_e8_np(
        np.asarray(c_wc), np.asarray(s_wc), bits=2, symmetric=True, compand_mode="wc1_c"
    )
    manual_sqnr = _sqnr_db(np.asarray(w_rot), deq_wc)
    assert abs(manual_sqnr - st_wc.sqnr_db) < 1e-4

    # All-zero groups encode cleanly to +0.0 scale without NaN/Inf
    w_zero = np.zeros((1, 4, 128), dtype=np.float32)
    cz, sz = quantize_e8_block(w_zero, bits=2, symmetric=True, compand_mode="wc1_c")
    mx.eval(cz, sz)
    sz_u16 = np.asarray(sz, dtype=np.float16).view(np.uint16)
    assert np.all(sz_u16 == 0), "All-zero group must produce +0.0 FP16 scale"
    deq_z = dequantize_e8_np(np.asarray(cz), np.asarray(sz), bits=2, symmetric=True, compand_mode="wc1_c")
    assert np.all(deq_z == 0.0)


# ---------------------------------------------------------------------------
# 3. Edge Cases: s == +0.0 / -0.0 (0x8000), N=1, Non-Aligned Shapes, FP16/BF16
# ---------------------------------------------------------------------------


def test_wc1_c_edge_cases_signed_zero_n1_and_non_aligned() -> None:
    """Verify +0.0/-0.0 (0x8000) scales, N=1, and non-aligned (E=3, N=133, K=192) across CPU & Metal."""
    rng = np.random.default_rng(20261209)
    prev_dev = mx.default_device()
    devices = [mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]
    try:
        for dev in devices:
            mx.set_default_device(dev)
            for e_dim, n_dim, k_dim in [(2, 1, 128), (3, 133, 192)]:
                w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.08).astype(np.float32)
                c_mx, s_mx = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="wc1_c")
                mx.eval(c_mx, s_mx)
                s_u16 = np.asarray(s_mx, dtype=np.float16).view(np.uint16).copy()
                # Inject explicit +0.0 (0x0000) and -0.0 (0x8000) scales!
                s_u16[0, 0, 0] = np.uint16(0x0000)
                s_u16[0, 0, -1] = np.uint16(0x8000)
                if n_dim > 1:
                    s_u16[-1, -1, 0] = np.uint16(0x8000)
                s_edge_np = s_u16.view(np.float16)
                s_edge_mx = mx.array(s_edge_np, dtype=mx.float16)
                cl_np = pack_e8_2b_cl1152(np.asarray(c_mx), s_edge_np)
                cl_mx = pack_e8_2b_cl1152_mx(c_mx, s_edge_mx)
                mx.eval(s_edge_mx, cl_mx)
                np.testing.assert_array_equal(cl_np, np.asarray(cl_mx))

                w_ref = dequantize_e8_np(
                    np.asarray(c_mx), s_edge_np, bits=2, symmetric=True, compand_mode="wc1_c"
                )
                w_ref_cl = dequantize_e8_2b_cl1152_np(
                    cl_np, n_dim=n_dim, k_dim=k_dim, symmetric=True, compand_mode="wc1_c"
                )
                np.testing.assert_array_equal(w_ref, w_ref_cl)
                assert np.all(np.isfinite(w_ref))
                assert np.all(w_ref[0, 0, :E8_GROUP_SIZE] == 0.0)
                assert np.all(w_ref[0, 0, -E8_GROUP_SIZE:] == 0.0)

                for dtype, tol in [(mx.float16, 1e-4), (mx.bfloat16, 5e-3)]:
                    x_mx = mx.array((rng.standard_normal((2, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
                    x_f32 = np.asarray(x_mx.astype(mx.float32))
                    rhs_np = np.array([[0, e_dim - 1], [e_dim - 1, 0]], dtype=np.uint32)
                    rhs_mx = mx.array(rhs_np)
                    ref = np.stack(
                        [
                            np.stack([x_f32[b] @ w_ref[rhs_np[b, j]].T for j in range(2)], axis=0)
                            for b in range(2)
                        ],
                        axis=0,
                    )

                    y_plain = gather_qmm_e8(
                        x_mx, c_mx, s_edge_mx, rhs_mx, bits=2, symmetric=True, compand_mode="wc1_c"
                    )
                    y_cl = gather_qmm_e8_cl1152(
                        x_mx, cl_mx, rhs_mx, n_dim=n_dim, symmetric=True, compand_mode="wc1_c"
                    )
                    y_grp = gather_qmm_e8_grouped(
                        x_mx, c_mx, s_edge_mx, None, rhs_mx, bits=2, symmetric=True, compand_mode="wc1_c", sorted_indices=False
                    )
                    y_cl_grp = gather_qmm_e8_cl1152_grouped(
                        x_mx, cl_mx, None, rhs_mx, n_dim=n_dim, symmetric=True, compand_mode="wc1_c", sorted_indices=False
                    )
                    mx.eval(y_plain, y_cl, y_grp, y_cl_grp)
                    for name, got in [
                        ("plain", y_plain),
                        ("cl1152", y_cl),
                        ("grouped", y_grp),
                        ("cl1152_grouped", y_cl_grp),
                    ]:
                        rv = _rel_vs_cast(got, ref, dtype)
                        assert rv < tol, f"{dev} ({e_dim},{n_dim},{k_dim}) {dtype} {name}: rel={rv:.2e}"
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 4. Full Grouped Backends Parity (Sparse, MMA simdgroup, Apple10 NAX)
# ---------------------------------------------------------------------------


def test_wc1_c_grouped_all_backends_and_tiles_parity() -> None:
    """Verify sparse (BT=4), MMA (BT=16/32), and NAX (BT=16/64) for plain & cl1152 WC1_C."""
    rng = np.random.default_rng(20261210)
    prev_dev = mx.default_device()
    devices = [mx.cpu, mx.gpu] if _has_metal() else [mx.cpu]
    e_dim, n_dim, k_dim = 4, 72, 256
    w = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.08).astype(np.float32)
    c_mx, s_mx = quantize_e8_block(w, bits=2, symmetric=True, compand_mode="wc1_c")
    cl_mx = pack_e8_2b_cl1152_mx(c_mx, s_mx)
    mx.eval(c_mx, s_mx, cl_mx)
    w_ref = dequantize_e8_np(
        np.asarray(c_mx), np.asarray(s_mx), bits=2, symmetric=True, compand_mode="wc1_c"
    )

    try:
        for dev in devices:
            mx.set_default_device(dev)
            b_tok, top_k = (20, 2) if dev == mx.gpu else (6, 2)
            # Sorted expert dispatch covering M=1 and multi-token tiles
            rhs_raw = rng.integers(0, e_dim, size=(b_tok * top_k,), dtype=np.uint32)
            order = np.argsort(rhs_raw, kind="stable")
            rhs_sorted = rhs_raw[order].astype(np.uint32)
            lhs_sorted = (order // top_k).astype(np.uint32)

            dtypes = (mx.float16, mx.bfloat16)
            for dtype in dtypes:
                x_mx = mx.array((rng.standard_normal((b_tok, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
                x_f32 = np.asarray(x_mx.astype(mx.float32))
                ref = np.stack([x_f32[lhs_sorted[i]] @ w_ref[rhs_sorted[i]].T for i in range(len(rhs_sorted))], axis=0)
                w_ref_mt = np.asarray(mx.array(w_ref, dtype=mx.float32).astype(dtype).astype(mx.float32))
                ref_mt = np.stack([x_f32[lhs_sorted[i]] @ w_ref_mt[rhs_sorted[i]].T for i in range(len(rhs_sorted))], axis=0)
                lhs_mx = mx.array(lhs_sorted)
                rhs_mx = mx.array(rhs_sorted)

                configs: list[tuple[str, int | None]] = [("simdgroup", 4), ("simdgroup", 16)]
                if dev == mx.gpu:
                    configs.append(("simdgroup", 32))
                    if supports_apple10_nax() and supports_metal4_bf16():
                        configs.extend([("nax", 16), ("nax", 64)])
                for backend, bt in configs:
                    y_p = gather_qmm_e8_grouped(
                        x_mx, c_mx, s_mx, lhs_mx, rhs_mx,
                        bits=2, symmetric=True, compand_mode="wc1_c",
                        sorted_indices=True, b_tile=bt, backend=backend,
                    )
                    y_cl = gather_qmm_e8_cl1152_grouped(
                        x_mx, cl_mx, lhs_mx, rhs_mx,
                        n_dim=n_dim, symmetric=True, compand_mode="wc1_c",
                        sorted_indices=True, b_tile=bt, backend=backend,
                    )
                    mx.eval(y_p, y_cl)
                    # NAX MPP::matmul2d casts dequantized weights to MT (half/bfloat) in threadgroup SRAM,
                    # so compare against exact MT-weight ref (<1e-4 FP16) and FP32-weight ref (<1e-3 FP16 / <5e-3 BF16).
                    tol_f32 = (1e-3 if backend == "nax" else 1e-4) if dtype == mx.float16 else 5e-3
                    assert _rel_vs_cast(y_p, ref, dtype) < tol_f32, f"plain {dev} {dtype} {backend} bt={bt}"
                    assert _rel_vs_cast(y_cl, ref, dtype) < tol_f32, f"cl1152 {dev} {dtype} {backend} bt={bt}"
                    if backend == "nax":
                        tol_mt = 1e-4 if dtype == mx.float16 else 5e-3
                        assert _rel_vs_cast(y_p, ref_mt, dtype) < tol_mt, f"plain_mt {dev} {dtype} {backend} bt={bt}"
                        assert _rel_vs_cast(y_cl, ref_mt, dtype) < tol_mt, f"cl1152_mt {dev} {dtype} {backend} bt={bt}"
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 5. Manifest Discovery, Adapter Plumbing & Legacy Compatibility
# ---------------------------------------------------------------------------


def test_wc1_c_manifest_adapter_and_legacy_default(tmp_path: Path) -> None:
    """Verify e8_manifest.json compand_mode round-trip, legacy default='none', and invalid rejection."""
    rng = np.random.default_rng(20261211)
    e_dim, h_dim, i_dim = 4, 128, 64

    w_gu = (rng.standard_normal((e_dim, 2 * i_dim, h_dim)) * 0.08).astype(np.float32)
    w_dn = (rng.standard_normal((e_dim, h_dim, i_dim)) * 0.08).astype(np.float32)

    gu_c, gu_s = quantize_e8_layer_weights(w_gu, bits=2, apply_fwht=True, compand_mode="wc1_c")
    dn_c, dn_s = quantize_e8_layer_weights(w_dn, bits=2, apply_fwht=True, compand_mode="wc1_c")
    mx.eval(gu_c, gu_s, dn_c, dn_s)

    layer_file = "layer_00.safetensors"
    mx.save_safetensors(
        str(tmp_path / layer_file),
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.codes": gu_c,
            "layers.0.mlp.switch_mlp.gate_up_proj.scales": gu_s,
            "layers.0.mlp.switch_mlp.down_proj.codes": dn_c,
            "layers.0.mlp.switch_mlp.down_proj.scales": dn_s,
        },
    )

    # 1. Legacy manifest without 'compand_mode' defaults cleanly to 'none'
    (tmp_path / "e8_manifest.json").write_text(
        json.dumps({"bits": 2, "symmetric": True, "layer_files": {"0": layer_file}}),
        encoding="utf-8",
    )
    m_legacy = discover_e8_layer_files(tmp_path)
    assert m_legacy == E8LayerManifest(
        root=tmp_path.resolve(), bits=2, symmetric=True, layer_files={0: layer_file}, compand_mode="none"
    )

    # 2. Invalid manifest (bits=3 with wc1_c) fails loudly on discovery
    (tmp_path / "e8_manifest.json").write_text(
        json.dumps({"bits": 3, "symmetric": True, "compand_mode": "wc1_c", "layer_files": {"0": layer_file}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bits=2"):
        discover_e8_layer_files(tmp_path)

    # 3. Valid WC1_C manifest propagates through load_e8_switch_glu_adapter & install_e8_adapters_from_dir
    (tmp_path / "e8_manifest.json").write_text(
        json.dumps({"bits": 2, "symmetric": True, "compand_mode": "wc1_c", "layer_files": {"0": layer_file}}),
        encoding="utf-8",
    )
    m_wc = discover_e8_layer_files(tmp_path)
    assert m_wc.compand_mode == "wc1_c"

    adapter = load_e8_switch_glu_adapter(
        m_wc.root, 0, m_wc.layer_files[0],
        bits=m_wc.bits, symmetric=m_wc.symmetric, compand_mode=m_wc.compand_mode,
        grouped_min_tokens=4, backend="simdgroup",
    )
    assert adapter.gate_up_proj.compand_mode == "wc1_c"
    assert adapter.down_proj.compand_mode == "wc1_c"
    assert adapter.gate_up_proj.spec["compand_mode"] == "wc1_c"
    assert adapter.down_proj.spec["compand_mode"] == "wc1_c"

    # Compare adapter decode (M=1) and grouped prefill (M=6) against manual WC1_C reference
    w_gu_deq = dequantize_e8_np(np.asarray(gu_c), np.asarray(gu_s), bits=2, symmetric=True, compand_mode="wc1_c")
    w_dn_deq = dequantize_e8_np(np.asarray(dn_c), np.asarray(dn_s), bits=2, symmetric=True, compand_mode="wc1_c")

    for m_tok in (1, 6):
        x_mx = mx.array((rng.standard_normal((m_tok, h_dim)) * 0.2).astype(np.float32), dtype=mx.float16)
        exp_np = rng.integers(0, e_dim, size=(m_tok, 2), dtype=np.uint32)
        exp_mx = mx.array(exp_np)
        out = adapter(x_mx, exp_mx)
        mx.eval(out)

        # Reference in FP32
        x_rot = np.asarray(fwht64_metal(x_mx, out_dtype=mx.float32))
        gu_ref = np.stack(
            [np.stack([x_rot[b] @ w_gu_deq[exp_np[b, j]].T for j in range(2)], axis=0) for b in range(m_tok)],
            axis=0,
        )
        gate, up = np.split(gu_ref, 2, axis=-1)
        mid = (gate / (1.0 + np.exp(-gate))) * up
        mid_rot = np.asarray(fwht64_metal(mx.array(mid, dtype=mx.float32), out_dtype=mx.float32))
        dn_ref = np.stack(
            [np.stack([mid_rot[b, j] @ w_dn_deq[exp_np[b, j]].T for j in range(2)], axis=0) for b in range(m_tok)],
            axis=0,
        )
        rv = _rel_vs_cast(out, dn_ref, mx.float16)
        assert rv < 2e-3, f"Adapter WC1_C mismatch M={m_tok}: rel={rv:.2e}"

    # Verify install_e8_adapters_from_dir preserves compand_mode='wc1_c'
    class _DummyMLP:
        switch_mlp = None

    class _DummyLayer:
        def __init__(self) -> None:
            self.mlp = _DummyMLP()

    class _DummyModel:
        def __init__(self) -> None:
            self.layers = [_DummyLayer()]

    dummy = _DummyModel()
    installed = install_e8_adapters_from_dir(dummy, tmp_path, backend="simdgroup")
    assert installed == [0]
    sw = dummy.layers[0].mlp.switch_mlp
    assert isinstance(sw, FastE8SwitchGLUAdapter)
    assert sw.gate_up_proj.compand_mode == "wc1_c"
    assert sw.down_proj.compand_mode == "wc1_c"

    # Verify E8ExpertProjection.from_cl1152 preserves compand_mode='wc1_c'
    cl_gu = pack_e8_2b_cl1152_mx(gu_c, gu_s)
    proj_cl = E8ExpertProjection.from_cl1152(
        cl_gu, out_dim=2 * i_dim, in_dim=h_dim, symmetric=True, compand_mode="wc1_c"
    )
    assert proj_cl.compand_mode == "wc1_c"
    assert proj_cl.spec["compand_mode"] == "wc1_c"
    x1 = mx.array((rng.standard_normal((1, h_dim)) * 0.2).astype(np.float32), dtype=mx.float16)
    e1 = mx.array([[0, 2]], dtype=mx.uint32)
    y_from_cl = proj_cl(x1, None, e1, sorted_indices=False)
    y_from_sep = adapter.gate_up_proj(x1, None, e1, sorted_indices=False)
    mx.eval(y_from_cl, y_from_sep)
    np.testing.assert_allclose(
        np.asarray(y_from_cl.astype(mx.float32)),
        np.asarray(y_from_sep.astype(mx.float32)),
        atol=1e-3,
        rtol=1e-3,
    )


def test_qwen4_direct_load_propagates_wc1_c_compand_mode(tmp_path: Path) -> None:
    """Verify fast_qwen4._checkpoint.load_qwen4_model propagates e8_manifest.compand_mode='wc1_c'."""
    fast_qwen4 = pytest.importorskip("fast_qwen4")
    from dataclasses import asdict
    from mlx.utils import tree_flatten

    cfg = fast_qwen4.Qwen4Config(
        hidden_size=64,
        vocab_size=96,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    base_dir = tmp_path / "base"
    e8_dir = tmp_path / "e8"
    base_dir.mkdir(parents=True, exist_ok=True)
    e8_dir.mkdir(parents=True, exist_ok=True)

    mx.random.seed(91)
    model = fast_qwen4.Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.random.normal(w.shape, dtype=mx.bfloat16) * 0.08
        if w.dtype == mx.float32
        else w
    )
    params = dict(tree_flatten(model.parameters()))
    gu = params.pop("layers.0.mlp.switch_mlp.gate_up_proj.weight")
    dn = params.pop("layers.0.mlp.switch_mlp.down_proj.weight")
    gu_c, gu_s = quantize_e8_layer_weights(
        gu, bits=2, apply_fwht=True, symmetric=True, compand_mode="wc1_c"
    )
    dn_c, dn_s = quantize_e8_layer_weights(
        dn, bits=2, apply_fwht=True, symmetric=True, compand_mode="wc1_c"
    )
    mx.save_safetensors(
        str(e8_dir / "e8_layer_00.safetensors"),
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.codes": gu_c,
            "layers.0.mlp.switch_mlp.gate_up_proj.scales": gu_s,
            "layers.0.mlp.switch_mlp.down_proj.codes": dn_c,
            "layers.0.mlp.switch_mlp.down_proj.scales": dn_s,
        },
    )
    (e8_dir / "e8_manifest.json").write_text(
        json.dumps(
            {
                "bits": 2,
                "symmetric": True,
                "compand_mode": "wc1_c",
                "layer_files": {"0": "e8_layer_00.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    quant = {"group_size": 32, "bits": 4}
    shard: dict[str, mx.array] = {
        f"language_model.model.{k}": arr for k, arr in sorted(params.items())
    }
    gate, up = mx.split(gu, 2, axis=-2)
    for proj_name, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
        qw, qs, qb = mx.quantize(tensor, group_size=32, bits=4)
        base_k = f"language_model.model.layers.0.mlp.switch_mlp.{proj_name}"
        shard[f"{base_k}.weight"] = qw
        shard[f"{base_k}.scales"] = qs
        shard[f"{base_k}.biases"] = qb

    shard_name = "model-00001-of-00001.safetensors"
    mx.save_safetensors(str(base_dir / shard_name), shard)
    data = asdict(cfg)
    data["quantization"] = quant
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant}),
        encoding="utf-8",
    )
    (base_dir / "tiktoken.model").write_text("", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: shard_name for k in shard}}),
        encoding="utf-8",
    )

    direct = fast_qwen4.load_qwen4_model(
        base_dir, e8_dir=e8_dir, e8_backend="simdgroup", cold_expert_offload_ratio=0.0
    )
    ref = fast_qwen4.load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
    try:
        sw = direct.layers[0].mlp.switch_mlp
        assert isinstance(sw, FastE8SwitchGLUAdapter)
        assert sw.gate_up_proj.compand_mode == "wc1_c"
        assert sw.down_proj.compand_mode == "wc1_c"

        install_e8_adapters_from_dir(ref, e8_dir, backend="simdgroup")
        toks = mx.array([[3, 11, 29, 7]], dtype=mx.int32)
        out_dir = direct(toks, cache=direct.make_cache(16, batch_size=1))
        out_ref = ref(toks, cache=ref.make_cache(16, batch_size=1))
        mx.eval(out_dir, out_ref)
        np.testing.assert_array_equal(
            np.asarray(out_dir.astype(mx.bfloat16).view(mx.uint16)),
            np.asarray(out_ref.astype(mx.bfloat16).view(mx.uint16)),
        )
    finally:
        direct.close()
        ref.close()
