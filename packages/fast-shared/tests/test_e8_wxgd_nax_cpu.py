"""CPU contract, dispatch routing, MSL invariant, and Metal NAX parity tests for E8 fs-wxgd."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.e8_lattice as e8_mod
from fast_shared.e8_lattice import (
    E8_2B_WC1_C_CB1,
    E8_2B_WC1_C_SHIFT0,
    E8_GROUP_SIZE,
    E8_NAX_BK_PADDED,
    _NAX_HEADER,
    _build_e8_nax_mpp_source,
    _build_e8_naxtile_source,
    _select_e8_grouped_tile_mode,
    _select_e8_nax_dense_plan,
    _select_e8_nax_grouped_plan,
    dequantize_e8_np,
    gather_qmm_e8_cl1152_grouped,
    gather_qmm_e8_grouped,
    pack_e8_2b_cl1152_mx,
    qmm_e8,
    qmm_e8_cl1152,
    quantize_e8_block,
    resolve_e8_grouped_backend,
)
from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal_nax() -> bool:
    if _cpu_only_requested():
        return False
    return bool(mx.metal.is_available() and supports_apple10_nax() and supports_metal4_bf16())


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


def _rel_vs_cast(got_mx: mx.array, ref_f32: np.ndarray, dtype: mx.Dtype) -> float:
    ref_cast = np.asarray(
        mx.array(ref_f32, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
    )
    got_f32 = np.asarray(got_mx.astype(mx.float32))  # guard: allow-fp32
    denom = float(np.linalg.norm(ref_cast)) + 1e-12
    return float(np.linalg.norm(got_f32 - ref_cast) / denom)


# ---------------------------------------------------------------------------
# 1. Dispatch Routing & Tile Policy Contracts (Pure CPU)
# ---------------------------------------------------------------------------


def test_e8_wxgd_dense_plan_thresholds_and_sram_budget() -> None:
    """Verify dense routing, <=9.0 KiB SRAM budget, and zero-OOB MPP alignment invariant."""
    assert E8_NAX_BK_PADDED == 72

    for dtype in (mx.bfloat16, mx.float16):
        # Exact-aligned M=8 and M=32 use Arm 1 zero-tg_x MPP (never OOB!)
        p8 = _select_e8_nax_dense_plan(8, dtype)
        assert p8.kind == "mpp" and p8.bm == 8 and p8.bn == 32 and p8.num_sgs == 2
        assert p8.relaxed is True and p8.bk_padded == 72
        assert p8.bn * p8.bk_padded * 2 == 4608  # 4.5 KiB TG SRAM

        p32 = _select_e8_nax_dense_plan(32, dtype)
        assert p32.kind == "mpp" and p32.bm == 32 and p32.bn == 64 and p32.num_sgs == 4
        assert p32.relaxed is True and p32.bk_padded == 72
        assert p32.bn * p32.bk_padded * 2 == 9216  # 9.0 KiB TG SRAM

        # Unaligned small M (2..7, 9..16) use 1-SG 4.5 KiB NAXTile (no Metal 4 OOB cliff!)
        for m in (2, 3, 4, 7, 9, 13, 16):
            p = _select_e8_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (16, 32, 1, 1, 32)
            assert p.num_sgs == 1 and p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 4608

        # Unaligned 17..31 use 4-SG 9.0 KiB NAXTile BM=32
        for m in (17, 24, 31):
            p = _select_e8_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (32, 64, 2, 2, 32)
            assert p.num_sgs == 4 and p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 9216

        # Hard invariant across ALL M in 2..1024: MPP is ONLY dispatched when M % BM == 0!
        for m in range(2, 1025):
            p = _select_e8_nax_dense_plan(m, dtype)
            if p.kind == "mpp":
                assert m % p.bm == 0, f"MPP direct-device tX must be aligned (M={m}, BM={p.bm})"

        for m in (33, 64, 96):
            p = _select_e8_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (64, 64, 2, 2, 32)
            assert p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 9216

        for m in (97, 128, 256, 384):
            p = _select_e8_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (128, 64, 4, 1, 32)
            assert p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 9216

        for m in (385, 512, 1024):
            p = _select_e8_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (128, 64, 2, 2, 32)
            assert p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 9216

    # Explicit backend='nax' with FP32 routes cleanly to zero-tg_x NAXTile (never MPP device cast)
    p_f32_16 = _select_e8_nax_dense_plan(16, mx.float32)  # guard: allow-fp32
    assert p_f32_16.kind == "naxtile" and (p_f32_16.bm, p_f32_16.bn, p_f32_16.wm, p_f32_16.wn) == (
        16,
        32,
        1,
        1,
    )
    p_f32_32 = _select_e8_nax_dense_plan(32, mx.float32)  # guard: allow-fp32
    assert p_f32_32.kind == "naxtile" and (p_f32_32.bm, p_f32_32.bn, p_f32_32.wm, p_f32_32.wn) == (
        32,
        64,
        2,
        2,
    )


def test_e8_wxgd_grouped_plan_and_tile_mode_routing() -> None:
    """Verify MoE128 1x2 (64t, 9.0 KiB) & grouped tile thresholds on NAX vs simdgroup."""
    p16 = _select_e8_nax_grouped_plan(16)
    assert (p16.kind, p16.bm, p16.bn, p16.num_sgs, p16.wm, p16.wn, p16.sk) == (
        "naxtile",
        16,
        64,
        2,
        1,
        2,
        32,
    )
    assert p16.relaxed is True and p16.bk_padded == 72

    p32 = _select_e8_nax_grouped_plan(32)
    assert (p32.bm, p32.bn, p32.num_sgs, p32.wm, p32.wn) == (32, 64, 4, 2, 2)

    p64 = _select_e8_nax_grouped_plan(64)
    assert (p64.bm, p64.bn, p64.num_sgs, p64.wm, p64.wn) == (64, 64, 4, 2, 2)

    p128 = _select_e8_nax_grouped_plan(128)
    assert (p128.bm, p128.bn, p128.num_sgs, p128.wm, p128.wn) == (128, 64, 4, 4, 1)

    # Automatic grouped thresholds
    assert _select_e8_grouped_tile_mode(avg_per_exp=1.5, b_tile=None, eff_backend="nax") == (
        "sparse",
        4,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=2.0, b_tile=None, eff_backend="nax") == (
        "mma",
        16,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=32.0, b_tile=None, eff_backend="nax") == (
        "mma",
        32,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=64.0, b_tile=None, eff_backend="nax") == (
        "mma",
        64,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=128.0, b_tile=None, eff_backend="nax") == (
        "mma",
        128,
    )
    # Apple9 / simdgroup caps at BM=32
    assert _select_e8_grouped_tile_mode(avg_per_exp=128.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        32,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=2.0, b_tile=64, eff_backend="simdgroup") == (
        "mma",
        32,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=2.0, b_tile=64, eff_backend="nax") == (
        "mma",
        64,
    )


def test_e8_wxgd_apple9_fallback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Apple9 (no Apple10 NAX) auto-selects simdgroup and never compiles NAX."""
    monkeypatch.setattr(e8_mod, "_APPLE10_NAX", False)
    monkeypatch.setattr(e8_mod, "_METAL4_BF16", False)
    assert resolve_e8_grouped_backend("auto", mx.bfloat16) == "simdgroup"
    assert resolve_e8_grouped_backend("auto", mx.float16) == "simdgroup"
    with pytest.raises(RuntimeError, match="Metal 4 MPP BF16"):
        resolve_e8_grouped_backend("nax", mx.bfloat16)


# ---------------------------------------------------------------------------
# 2. Generated MSL Invariants (Zero tg_x, Pad-72, Relaxed, Scalar Unroll, WC1_C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bits,cl1152,compand_mode",
    [
        (3, False, "none"),
        (2, False, "none"),
        (2, False, "wc1_c"),
        (2, True, "none"),
        (2, True, "wc1_c"),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_e8_wxgd_generated_msl_invariants(
    bits: int,
    cl1152: bool,
    compand_mode: str,
    dtype: mx.Dtype,
) -> None:
    """Audit Arm 1 & Arm 2 MSL sources on CPU for every permanent fs-wxgd invariant."""
    assert "tg_x" not in _NAX_HEADER
    assert "decode_e8_16b_wc1_c_scaled_tg_vec" in _NAX_HEADER
    assert "decode_e8_16b_scaled_tg_vec" in _NAX_HEADER
    assert "decode_e8_24b_scaled_tg_vec" in _NAX_HEADER
    assert "nax_mma_16x32x16" in _NAX_HEADER

    # Arm 1 (M<=8 & M<=32)
    for bm, bn, sgs in ((8, 32, 2), (32, 64, 4)):
        src, inputs, kname = _build_e8_nax_mpp_source(
            bm=bm,
            bn=bn,
            num_sgs=sgs,
            bits=bits,
            symmetric=True,
            dtype=dtype,
            cl1152=cl1152,
            compand_mode=compand_mode,
        )
        assert "tg_x" not in src, f"Arm 1 {kname} must not allocate tg_x"
        assert "const device half* sc_exp" not in src, f"Arm 1 {kname} must tolerate MLX constant small-buffer binding"
        assert "Ws[BN * 72]" in src
        assert "array<int, 2>{1, 72}" in src
        assert "tX_dev.slice<64, BM>" in src
        assert "auto tX_k = tX_dev.slice<64, BM>" in src
        assert "mm.run(tX_k, tW, cF)" in src
        assert "BM, BN, 64, false, true, true," in src  # relaxed=true
        assert inputs == (["x", "cl_fused", "params"] if cl1152 else ["x", "codes", "scales", "params"])
        if compand_mode == "wc1_c":
            assert "decode_e8_16b_wc1_c_scaled_tg_vec" in src
            assert f"{E8_2B_WC1_C_SHIFT0:.8f}f" in src
            assert f"{E8_2B_WC1_C_CB1:.8f}f" in src
        elif bits == 2:
            assert "decode_e8_16b_scaled_tg_vec" in src
            assert "decode_e8_16b_wc1_c_scaled_tg_vec" not in src
        else:
            assert "decode_e8_24b_scaled_tg_vec" in src

    # Arm 2 Dense (BM=16 1x1, BM=32 2x2, BM=64 2x2, BM=128 4x1, BM=128 2x2) & Grouped (BM=16 1x2, BM=32 2x2)
    arm2_cases = [
        ("dense", 16, 32, 1, 1, False),
        ("dense", 32, 64, 2, 2, False),
        ("dense", 64, 64, 2, 2, False),
        ("dense", 128, 64, 4, 1, False),
        ("dense", 128, 64, 2, 2, False),
        ("grouped", 16, 64, 1, 2, True),
        ("grouped", 16, 64, 1, 2, False),
        ("grouped", 32, 64, 2, 2, True),
    ]
    for mode_kind, bm, bn, wm, wn, use_lhs in arm2_cases:
        src, inputs, kname = _build_e8_naxtile_source(
            mode_kind=mode_kind,
            bm=bm,
            bn=bn,
            wm=wm,
            wn=wn,
            sk=32,
            bits=bits,
            symmetric=True,
            dtype=dtype,
            use_explicit_lhs=use_lhs,
            cl1152=cl1152,
            compand_mode=compand_mode,
        )
        assert "tg_x" not in src, f"Arm 2 {kname} must not allocate tg_x"
        assert "const device half* sc_exp" not in src, f"Arm 2 {kname} must tolerate MLX constant small-buffer binding"
        assert "constexpr int BK_PAD = 72;" in src
        assert "Ws[BN * BK_PAD]" in src
        assert "Dtile[" not in src and "Atile[" not in src and "Btile[" not in src
        assert "metal::vec<float, 8> d_0_0 = metal::vec<float, 8>(0.0f);" in src
        assert f"nax_mma_16x32x16<{'half' if dtype == mx.float16 else 'bfloat'}, {'half' if dtype == mx.float16 else 'bfloat'}, true>" in src
        if use_lhs:
            assert "threadgroup uint tg_toks[BM];" in src
            assert "nax_frag_load_dev_gathered" in src
        else:
            # Threadgroup-uniform fast path MUST be hoisted outside K-loop
            idx_guard = src.index("const bool tgp_aligned = (t_len == (uint)BM) && (n_base + (uint)BN <= N);")
            idx_loop = src.index("for (uint g = 0u; g < num_groups; ++g)")
            assert idx_guard < idx_loop
        if compand_mode == "wc1_c":
            assert "decode_e8_16b_wc1_c_scaled_tg_vec" in src
            assert f"{E8_2B_WC1_C_SHIFT0:.8f}f" in src
        elif bits == 2:
            assert "decode_e8_16b_scaled_tg_vec" in src
        else:
            assert "decode_e8_24b_scaled_tg_vec" in src
        if mode_kind == "dense":
            assert "tile_meta" not in inputs
        else:
            assert "tile_meta" in inputs and "tile_count" in inputs and "lhs_indices" in inputs


# ---------------------------------------------------------------------------
# 3. Zero-[0]-Slicing & Zero-Tile-Builder Dispatch Contracts (Mocked on CPU)
# ---------------------------------------------------------------------------


def test_e8_wxgd_dense_zero_copy_and_no_tile_builder_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify qmm_e8 / gather_qmm_e8_grouped (E=1) pass weights directly without [0] slicing or tile builder."""
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(e8_mod, "resolve_e8_grouped_backend", lambda _b, _dt: "nax")

    def _forbid_tile_builder(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("e8_build_sorted_tiles must NOT be called for dense E=1 NAX!")

    monkeypatch.setattr(e8_mod, "e8_build_sorted_tiles", _forbid_tile_builder)

    seen_calls: list[dict[str, Any]] = []

    def _spy_dense(
        x_2d: mx.array,
        w_inputs: list[mx.array],
        *,
        n_dim: int,
        k_dim: int,
        bits: int,
        symmetric: bool,
        cl1152: bool = False,
        compand_mode: str = "none",
    ) -> mx.array:
        seen_calls.append(
            {
                "m": int(x_2d.shape[0]),
                "w_inputs": w_inputs,
                "n_dim": n_dim,
                "k_dim": k_dim,
                "bits": bits,
                "cl1152": cl1152,
                "compand_mode": compand_mode,
            }
        )
        return mx.zeros((int(x_2d.shape[0]), n_dim), dtype=x_2d.dtype)

    monkeypatch.setattr(e8_mod, "_run_e8_nax_dense", _spy_dense)

    qmv_calls: list[int] = []

    def _spy_qmv(x_2d: mx.array, codes: mx.array, scales: mx.array, *_a: Any, **_kw: Any) -> mx.array:
        qmv_calls.append(int(x_2d.shape[0]))
        return mx.zeros((int(x_2d.shape[0]), int(codes.shape[1])), dtype=x_2d.dtype)

    monkeypatch.setattr(e8_mod, "gather_qmm_e8", _spy_qmv)

    c3 = mx.zeros((1, 64, 12), dtype=mx.uint32)
    s3 = mx.ones((1, 64, 2), dtype=mx.float16)
    c2_2d = mx.zeros((64, 8), dtype=mx.uint32)
    s2_2d = mx.ones((64, 2), dtype=mx.float16)
    cl2 = pack_e8_2b_cl1152_mx(c2_2d.reshape(1, 64, 8), s2_2d.reshape(1, 64, 2))

    # M=1 preserves exact QMV path untouched!
    y1 = qmm_e8(mx.zeros((1, 128), dtype=mx.bfloat16), c3, s3, bits=3)
    assert y1.shape == (1, 64) and qmv_calls == [1] and seen_calls == []

    # M=8, 32, 256 via qmm_e8 (3D weights): EXACT same mx.array objects passed (NO [0] slice!)
    for m in (8, 32, 256):
        y = qmm_e8(mx.zeros((1, m, 128), dtype=mx.bfloat16), c3, s3, bits=3)
        assert y.shape == (1, m, 64)
        rec = seen_calls[-1]
        assert rec["m"] == m and rec["bits"] == 3 and rec["cl1152"] is False
        assert rec["w_inputs"][0] is c3 and rec["w_inputs"][1] is s3

    # 2D weights passed directly without reshape/slice
    y2 = qmm_e8(
        mx.zeros((16, 128), dtype=mx.bfloat16), c2_2d, s2_2d, bits=2, compand_mode="wc1_c"
    )
    assert y2.shape == (16, 64)
    assert seen_calls[-1]["w_inputs"][0] is c2_2d
    assert seen_calls[-1]["w_inputs"][1] is s2_2d
    assert seen_calls[-1]["compand_mode"] == "wc1_c"

    # gather_qmm_e8_grouped with E=1, lhs=None, b_tile=None automatically bypasses tile builder!
    y_grp = gather_qmm_e8_grouped(
        mx.zeros((64, 128), dtype=mx.bfloat16),
        c3,
        s3,
        None,
        mx.zeros((64,), dtype=mx.uint32),
        bits=3,
    )
    assert y_grp.shape == (64, 64)
    assert seen_calls[-1]["m"] == 64 and seen_calls[-1]["w_inputs"][0] is c3

    # cl1152 dense zero-unpack bypass
    y_cl = qmm_e8_cl1152(
        mx.zeros((32, 128), dtype=mx.bfloat16), cl2, n_dim=64, compand_mode="wc1_c"
    )
    assert y_cl.shape == (32, 64)
    assert seen_calls[-1]["cl1152"] is True and seen_calls[-1]["w_inputs"][0] is cl2


# ---------------------------------------------------------------------------
# 4. CPU Fallback Parity & Validation for `qmm_e8` & `qmm_e8_cl1152`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bits,compand_mode,use_cl1152",
    [
        (3, "none", False),
        (2, "none", False),
        (2, "wc1_c", False),
        (2, "none", True),
        (2, "wc1_c", True),
    ],
)
def test_qmm_e8_cpu_fallback_non_aligned_parity(
    bits: int, compand_mode: str, use_cl1152: bool
) -> None:
    """Verify qmm_e8 & qmm_e8_cl1152 CPU fallback on non-aligned (N=133, K=192) & 2D/3D shapes."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(20261230 + bits * 7 + int(compand_mode == "wc1_c"))
        n_dim, k_dim = 133, 192
        w_np = (rng.standard_normal((1, n_dim, k_dim)) * 0.12).astype(np.float32)
        c3, s3 = quantize_e8_block(
            w_np,
            bits=bits,
            symmetric=True,
            alpha_grid=(1.75,) if bits == 3 else (1.0,),
            compand_mode=compand_mode,
        )
        mx.eval(c3, s3)  # guard: allow-eval
        w_ref = dequantize_e8_np(
            np.asarray(c3), np.asarray(s3), bits=bits, symmetric=True, compand_mode=compand_mode
        )[0]
        cl3 = pack_e8_2b_cl1152_mx(c3, s3) if use_cl1152 else None
        if cl3 is not None:
            mx.eval(cl3)  # guard: allow-eval

        for dtype, tol in ((mx.float16, 1e-4), (mx.bfloat16, 4e-3)):
            for shape in ((0, k_dim), (1, k_dim), (2, 4, k_dim), (17, k_dim)):
                x_np = (rng.standard_normal(shape) * 0.25).astype(np.float32)
                x_mx = mx.array(x_np, dtype=dtype)
                mx.eval(x_mx)  # guard: allow-eval
                if use_cl1152:
                    assert cl3 is not None
                    y = qmm_e8_cl1152(x_mx, cl3, n_dim=n_dim, compand_mode=compand_mode)
                else:
                    # Exercise both 3D (1, N, *) and 2D (N, *) inputs
                    if shape[0] == 17:
                        y = qmm_e8(x_mx, c3[0], s3[0], bits=bits, compand_mode=compand_mode)
                    else:
                        y = qmm_e8(x_mx, c3, s3, bits=bits, compand_mode=compand_mode)
                mx.eval(y)  # guard: allow-eval
                assert y.shape == (*shape[:-1], n_dim) and y.dtype == dtype
                if int(x_mx.size) > 0:
                    x_f32 = np.asarray(x_mx.astype(mx.float32))  # guard: allow-fp32
                    ref = x_f32 @ w_ref.T
                    assert _rel_vs_cast(y, ref, dtype) < tol

        # Invalid arguments must reject loudly
        with pytest.raises(ValueError, match="Unsupported backend"):
            qmm_e8(
                mx.zeros((0, k_dim), dtype=mx.bfloat16),
                c3,
                s3,
                bits=bits,
                compand_mode=compand_mode,
                backend="bogus",
            )
        if bits == 3:
            with pytest.raises(ValueError, match="bits=2"):
                qmm_e8(
                    mx.zeros((4, k_dim), dtype=mx.bfloat16),
                    c3,
                    s3,
                    bits=3,
                    compand_mode="wc1_c",
                )
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 5. Live Apple10 Metal 4 NAX Parity Gate (Runs on M5+, Skipped on M4 Pro / CPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_metal_nax(), reason="Apple10 NAX + Metal 4 BF16 required")
@pytest.mark.parametrize(
    "bits,compand_mode,use_cl1152",
    [
        (3, "none", False),
        (2, "none", False),
        (2, "wc1_c", False),
        (2, "none", True),
        (2, "wc1_c", True),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_e8_wxgd_nax_boundary_and_grouped_parity_metal(
    bits: int,
    compand_mode: str,
    use_cl1152: bool,
    dtype: mx.Dtype,
) -> None:
    """Verify full boundary Dense M sweep and Grouped MoE parity on Apple10 NAX."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(20261231 + bits * 13 + int(use_cl1152) * 3)
        n_dim, k_dim = 133, 192
        w_np = (rng.standard_normal((1, n_dim, k_dim)) * 0.12).astype(np.float32)
        c3, s3 = quantize_e8_block(
            w_np,
            bits=bits,
            symmetric=True,
            alpha_grid=(1.75,) if bits == 3 else (1.0,),
            compand_mode=compand_mode,
        )
        mx.eval(c3, s3)  # guard: allow-eval
        cl3 = pack_e8_2b_cl1152_mx(c3, s3) if use_cl1152 else None
        if cl3 is not None:
            mx.eval(cl3)  # guard: allow-eval
        w_ref = dequantize_e8_np(
            np.asarray(c3), np.asarray(s3), bits=bits, symmetric=True, compand_mode=compand_mode
        )[0]
        w_mt = np.asarray(
            mx.array(w_ref, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
        )

        # Full 13-value boundary M sweep exercising M=1 QMV, Arm 1 (BM=8, 32), Arm 2 (BM=64, 128)
        for m in (1, 3, 4, 7, 8, 15, 17, 32, 63, 64, 65, 255, 256):
            x_mx = mx.array((rng.standard_normal((m, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
            mx.eval(x_mx)  # guard: allow-eval
            if use_cl1152:
                assert cl3 is not None
                y = qmm_e8_cl1152(x_mx, cl3, n_dim=n_dim, compand_mode=compand_mode, backend="nax")
            else:
                y = qmm_e8(x_mx, c3, s3, bits=bits, compand_mode=compand_mode, backend="nax")
            mx.eval(y)  # guard: allow-eval
            x_f32 = np.asarray(x_mx.astype(mx.float32))  # guard: allow-fp32
            ref_mt = x_f32 @ w_mt.T
            tol = (5e-4 if m < 4 else 4e-4) if dtype == mx.float16 else (3.8e-3 if m < 4 else 3e-3)
            rv = _rel_vs_cast(y, ref_mt, dtype)
            assert rv <= tol, f"Dense NAX mismatch bits={bits} cmp={compand_mode} cl={use_cl1152} {dtype} M={m}: rel={rv:.2e}"

        # Also verify tiny constant-bound buffer edge case (N=1, K=64) compiles & matches
        w_tiny = (rng.standard_normal((1, 1, E8_GROUP_SIZE)) * 0.12).astype(np.float32)
        ct, st = quantize_e8_block(
            w_tiny,
            bits=bits,
            symmetric=True,
            alpha_grid=(1.75,) if bits == 3 else (1.0,),
            compand_mode=compand_mode,
        )
        mx.eval(ct, st)  # guard: allow-eval
        wt_ref = dequantize_e8_np(
            np.asarray(ct), np.asarray(st), bits=bits, symmetric=True, compand_mode=compand_mode
        )[0]
        wt_mt = np.asarray(
            mx.array(wt_ref, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
        )
        xt = mx.array((rng.standard_normal((8, E8_GROUP_SIZE)) * 0.25).astype(np.float32), dtype=dtype)
        mx.eval(xt)  # guard: allow-eval
        if use_cl1152:
            clt = pack_e8_2b_cl1152_mx(ct, st)
            mx.eval(clt)  # guard: allow-eval
            yt = qmm_e8_cl1152(xt, clt, n_dim=1, compand_mode=compand_mode, backend="nax")
        else:
            yt = qmm_e8(xt, ct, st, bits=bits, compand_mode=compand_mode, backend="nax")
        mx.eval(yt)  # guard: allow-eval
        ref_t = np.asarray(xt.astype(mx.float32)) @ wt_mt.T  # guard: allow-fp32
        assert _rel_vs_cast(yt, ref_t, dtype) <= (5e-4 if dtype == mx.float16 else 4e-3)

        # Grouped MoE with explicit lhs_indices (N=133, K=192, E=4, M=32, k=2 -> avg=16 -> BM=16 1x2)
        e_dim = 4
        w_moe = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.12).astype(np.float32)
        cm, sm = quantize_e8_block(
            w_moe,
            bits=bits,
            symmetric=True,
            alpha_grid=(1.75,) if bits == 3 else (1.0,),
            compand_mode=compand_mode,
        )
        mx.eval(cm, sm)  # guard: allow-eval
        clm = pack_e8_2b_cl1152_mx(cm, sm) if use_cl1152 else None
        if clm is not None:
            mx.eval(clm)  # guard: allow-eval
        wm_mt = np.asarray(
            mx.array(
                dequantize_e8_np(
                    np.asarray(cm),
                    np.asarray(sm),
                    bits=bits,
                    symmetric=True,
                    compand_mode=compand_mode,
                ),
                dtype=mx.float32,  # guard: allow-fp32
            )
            .astype(dtype)
            .astype(mx.float32)  # guard: allow-fp32
        )

        x_m = mx.array((rng.standard_normal((32, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
        rhs_raw = rng.integers(0, e_dim, size=(64,), dtype=np.uint32)
        order = np.argsort(rhs_raw, kind="stable")
        rhs_s = rhs_raw[order].astype(np.uint32)
        lhs_s = (order // 2).astype(np.uint32)
        lhs_mx, rhs_mx = mx.array(lhs_s), mx.array(rhs_s)
        mx.eval(x_m, lhs_mx, rhs_mx)  # guard: allow-eval
        xm_f32 = np.asarray(x_m.astype(mx.float32))  # guard: allow-fp32
        ref_moe = np.stack([xm_f32[lhs_s[i]] @ wm_mt[rhs_s[i]].T for i in range(64)], axis=0)

        for bt in (16, 32, 64):
            if use_cl1152:
                assert clm is not None
                y_g = gather_qmm_e8_cl1152_grouped(
                    x_m,
                    clm,
                    lhs_mx,
                    rhs_mx,
                    n_dim=n_dim,
                    compand_mode=compand_mode,
                    sorted_indices=True,
                    b_tile=bt,
                    backend="nax",
                )
            else:
                y_g = gather_qmm_e8_grouped(
                    x_m,
                    cm,
                    sm,
                    lhs_mx,
                    rhs_mx,
                    bits=bits,
                    compand_mode=compand_mode,
                    sorted_indices=True,
                    b_tile=bt,
                    backend="nax",
                )
            mx.eval(y_g)  # guard: allow-eval
            tol_g = 4e-4 if dtype == mx.float16 else 3e-3
            rv_g = _rel_vs_cast(y_g, ref_moe, dtype)
            assert rv_g <= tol_g, f"Grouped NAX mismatch bt={bt} {dtype}: rel={rv_g:.2e}"
    finally:
        mx.set_default_device(prev_dev)
