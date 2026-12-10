"""CPU contract, dispatch routing, MSL invariant, and Metal NAX parity tests for L5 fs-wxgd."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16
from fast_shared.l5_lattice import (
    L5_FUSED_WORDS_PER_G64,
    dequantize_l5_fused_g64_np,
)
import fast_shared.l5_metal as l5_mod
from fast_shared.l5_metal import (
    L5_NAX_BK_PADDED,
    _build_l5_nax_mpp_source,
    _build_l5_naxtile_source,
    _build_nax_header,
    _get_l5_nax_mpp_kernel,
    _get_l5_naxtile_kernel,
    _select_l5_grouped_tile_mode,
    _select_l5_nax_dense_plan,
    _select_l5_nax_grouped_plan,
    gather_qmm_l5_grouped,
    qmm_l5,
    quantize_l5_layer_weights,
    resolve_l5_grouped_backend,
)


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
# 1. Dispatch Routing, SRAM Budget, & Zero-OOB MPP Invariant (Pure CPU)
# ---------------------------------------------------------------------------


def test_l5_wxgd_dense_plan_thresholds_sram_and_zero_oob_invariant() -> None:
    """Verify dense L5 routing, <=9.0 KiB SRAM budget, M>384 BM=64 winner, and MPP alignment."""
    assert L5_NAX_BK_PADDED == 72

    for dtype in (mx.bfloat16, mx.float16):
        # Exact-aligned M=32 uses Arm 1 zero-tg_x MPP (never OOB!)
        p32 = _select_l5_nax_dense_plan(32, dtype)
        assert p32.kind == "mpp" and (p32.bm, p32.bn, p32.num_sgs) == (32, 64, 4)
        assert p32.relaxed is True and p32.bk_padded == 72
        assert p32.bn * p32.bk_padded * 2 == 9216  # 9.0 KiB TG SRAM

        # Small M (2..16, incl. M=4, 8, 16) route to 1-SG 4.5 KiB NAXTile (1.45-1.48x & zero OOB cliff!)
        for m in (2, 3, 4, 7, 8, 9, 13, 15, 16):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (16, 32, 1, 1, 32)
            assert p.num_sgs == 1 and p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 4608

        # Unaligned 17..31 route to 4-SG 9.0 KiB NAXTile BM=32
        for m in (17, 24, 31):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (32, 64, 2, 2, 32)
            assert p.num_sgs == 4 and p.relaxed is True and p.bk_padded == 72
            assert p.bn * p.bk_padded * 2 == 9216

        # Hard invariant across ALL M in 2..1024: MPP direct-device tX is ONLY used when M % BM == 0!
        for m in range(2, 1025):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.bn * p.bk_padded * 2 <= 9216
            if p.kind == "mpp":
                assert m % p.bm == 0, f"MPP direct-device tX must be aligned (M={m}, BM={p.bm})"

        # Prefill tiers: 33..96 -> BM=64 (2x2), 97..384 -> BM=128 (4x1), >384 -> BM=64 (2x2)
        for m in (33, 64, 96):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (64, 64, 2, 2, 32)
            assert p.bn * p.bk_padded * 2 == 9216

        for m in (97, 128, 256, 384):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (128, 64, 4, 1, 32)
            assert p.bn * p.bk_padded * 2 == 9216

        for m in (385, 512, 1024):
            p = _select_l5_nax_dense_plan(m, dtype)
            assert p.kind == "naxtile" and (p.bm, p.bn, p.wm, p.wn, p.sk) == (64, 64, 2, 2, 32)
            assert p.bn * p.bk_padded * 2 == 9216

    # Explicit dense_bm overrides (preserving zero-OOB guard for unaligned M)
    assert _select_l5_nax_dense_plan(16, mx.bfloat16, dense_bm=8).kind == "mpp"
    assert _select_l5_nax_dense_plan(4, mx.bfloat16, dense_bm=8).kind == "naxtile"
    assert _select_l5_nax_dense_plan(64, mx.bfloat16, dense_bm=32).kind == "mpp"
    assert _select_l5_nax_dense_plan(24, mx.bfloat16, dense_bm=32).kind == "naxtile"
    assert _select_l5_nax_dense_plan(64, mx.bfloat16, dense_bm=128).bm == 128
    with pytest.raises(ValueError, match="Unsupported dense_bm"):
        _select_l5_nax_dense_plan(64, mx.bfloat16, dense_bm=48)

    # Explicit backend='nax' with FP32 routes cleanly to zero-tg_x NAXTile (never MPP)
    for m, exp_bm in ((4, 16), (8, 16), (16, 16), (32, 32), (64, 64), (256, 128), (512, 64)):
        pf = _select_l5_nax_dense_plan(m, mx.float32)  # guard: allow-fp32
        assert pf.kind == "naxtile" and pf.bm == exp_bm


def test_l5_wxgd_grouped_plan_and_tile_mode_thresholds() -> None:
    """Verify grouped MoE NAXTile plans (incl. 64-thread 1x2 MoE128 winner) and tile selection."""
    p16 = _select_l5_nax_grouped_plan(16)
    assert p16.kind == "naxtile" and (p16.bm, p16.bn, p16.num_sgs, p16.wm, p16.wn) == (
        16,
        64,
        2,
        1,
        2,
    )
    assert p16.bn * p16.bk_padded * 2 == 9216

    p32 = _select_l5_nax_grouped_plan(32)
    assert (p32.bm, p32.bn, p32.num_sgs, p32.wm, p32.wn) == (32, 64, 4, 2, 2)
    p64 = _select_l5_nax_grouped_plan(64)
    assert (p64.bm, p64.bn, p64.num_sgs, p64.wm, p64.wn) == (64, 64, 4, 2, 2)
    p128 = _select_l5_nax_grouped_plan(128)
    assert (p128.bm, p128.bn, p128.num_sgs, p128.wm, p128.wn) == (128, 64, 4, 4, 1)

    assert _select_l5_grouped_tile_mode(b_tile=None, avg_per_exp=1.5, eff_backend="nax") == (
        "sparse",
        4,
    )
    assert _select_l5_grouped_tile_mode(b_tile=None, avg_per_exp=2.0, eff_backend="nax") == (
        "mma",
        16,
    )
    assert _select_l5_grouped_tile_mode(b_tile=None, avg_per_exp=32.0, eff_backend="nax") == (
        "mma",
        32,
    )
    assert _select_l5_grouped_tile_mode(b_tile=64, avg_per_exp=8.0, eff_backend="nax") == (
        "mma",
        64,
    )
    assert _select_l5_grouped_tile_mode(b_tile=128, avg_per_exp=8.0, eff_backend="nax") == (
        "mma",
        128,
    )
    assert _select_l5_grouped_tile_mode(b_tile=64, avg_per_exp=8.0, eff_backend="simdgroup") == (
        "mma",
        32,
    )


def test_l5_backend_resolution_apple9_and_fp32_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apple9 and FP32 must NEVER route to NAX in auto mode; explicit nax requires Metal 4."""
    monkeypatch.setattr(l5_mod, "_APPLE10_NAX", False)
    monkeypatch.setattr(l5_mod, "_METAL4_BF16", False)
    assert resolve_l5_grouped_backend("auto", mx.bfloat16) == "simdgroup"
    assert resolve_l5_grouped_backend("auto", mx.float16) == "simdgroup"
    assert resolve_l5_grouped_backend("auto", mx.float32) == "simdgroup"  # guard: allow-fp32
    with pytest.raises(RuntimeError, match="Metal 4 MPP BF16"):
        resolve_l5_grouped_backend("nax", mx.bfloat16)

    monkeypatch.setattr(l5_mod, "_APPLE10_NAX", True)
    monkeypatch.setattr(l5_mod, "_METAL4_BF16", True)
    assert resolve_l5_grouped_backend("auto", mx.bfloat16) == "nax"
    assert resolve_l5_grouped_backend("auto", mx.float16) == "nax"
    assert resolve_l5_grouped_backend("auto", mx.float32) == "simdgroup"  # guard: allow-fp32
    assert resolve_l5_grouped_backend("simdgroup", mx.bfloat16) == "simdgroup"
    assert resolve_l5_grouped_backend("nax", mx.float32) == "nax"  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 2. Generated MSL Structural & Codegen Invariants (Pure CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("use_subgain", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_l5_wxgd_generated_msl_invariants(
    box_bits: int, use_subgain: bool, dtype: mx.Dtype
) -> None:
    """Verify zero-tg_x, pad72, relaxed=true, u2_u1, scalar NAXTile, constant-safe loads, no fs-esam."""
    hdr = _build_nax_header()
    assert "l5_nax_load_u2(const constant uint* p)" in hdr
    assert "l5_nax_load_u4(const constant uint* p)" in hdr
    assert "l5_nax_load4(const constant OpT* p)" in hdr
    assert "l5_nax_mma_16x32x16" in hdr

    # Arm 1: MPP::matmul2d (aligned M=8 & M=32)
    for bm, bn, sgs in ((8, 32, 2), (32, 64, 4)):
        src, inputs, kname = _build_l5_nax_mpp_source(
            bm=bm,
            bn=bn,
            num_sgs=sgs,
            box_bits=box_bits,
            symmetric=True,
            use_subgain=use_subgain,
            dtype=dtype,
        )
        assert "tg_x" not in src, f"Arm 1 {kname} must not allocate tg_x"
        assert "const device uint* wp" not in src, f"Arm 1 {kname} must tolerate constant small buffers"
        assert "Ws[BN * 72]" in src
        assert "array<int, 2>{1, 72}" in src
        assert "BM, BN, 64, false, true, true," in src
        assert "auto tX_k = tX_dev.slice<64, BM>(k_off, int(t_start));" in src
        assert inputs == ["x", "fused", "params"]
        assert "0x7FFFu" not in src, "fs-esam must NOT be mixed into fs-wxgd Part B"
        if use_subgain:
            assert "SUBGAIN_LUT[w3 >> 26]" in src
        else:
            assert "SUBGAIN_LUT" not in src
        if box_bits == 4:
            # Proven coalesced u2_u1 load (1x uint2 + 1x uint + 2x simd_shuffle_xor)
            assert "l5_nax_load_u2(wp + (half_idx << 2))" in src
            assert "wp[2u + half_idx]" in src
            assert src.count("simd_shuffle_xor(") == 2

    # Arm 2: NAXTile (Dense small/mid/large + Grouped MoE128)
    arm2_cases = [
        ("dense", 16, 32, 1, 1, False),
        ("dense", 32, 64, 2, 2, False),
        ("dense", 64, 64, 2, 2, False),
        ("dense", 128, 64, 4, 1, False),
        ("grouped", 16, 64, 1, 2, True),
        ("grouped", 16, 64, 1, 2, False),
        ("grouped", 32, 64, 2, 2, True),
    ]
    op_t = "half" if dtype == mx.float16 else "bfloat"
    for mode_kind, bm, bn, wm, wn, use_lhs in arm2_cases:
        src, inputs, kname = _build_l5_naxtile_source(
            mode_kind=mode_kind,
            bm=bm,
            bn=bn,
            wm=wm,
            wn=wn,
            sk=32,
            box_bits=box_bits,
            symmetric=True,
            use_subgain=use_subgain,
            dtype=dtype,
            use_explicit_lhs=use_lhs,
        )
        assert "tg_x" not in src, f"Arm 2 {kname} must not allocate tg_x"
        assert "const device uint* wp" not in src, f"Arm 2 {kname} must tolerate constant small buffers"
        assert "constexpr int BK_PAD = 72;" in src
        assert "Ws[BN * BK_PAD]" in src
        assert "Dtile[" not in src and "Atile[" not in src and "Btile[" not in src
        assert "metal::vec<float, 8> d_0_0 = metal::vec<float, 8>(0.0f);" in src
        assert f"l5_nax_mma_16x32x16<{op_t}, {op_t}, true>" in src
        assert "0x7FFFu" not in src
        if use_lhs:
            assert "threadgroup uint tg_toks[BM];" in src
            assert "l5_nax_frag_load_dev_gathered" in src
        else:
            idx_guard = src.index(
                "const bool tgp_aligned = (t_len == (uint)BM) && (n_base + (uint)BN <= N);"
            )
            idx_loop = src.index("for (uint g = 0u; g < num_groups; ++g)")
            assert idx_guard < idx_loop
        if mode_kind == "dense":
            assert inputs == ["x", "fused", "params"]
        else:
            assert inputs == ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]
        if use_subgain:
            assert "SUBGAIN_LUT[w3 >> 26]" in src
        else:
            assert "SUBGAIN_LUT" not in src
        if bm >= 64:
            assert "L5_NAX_NO_UNROLL" in src
            assert "volatile int compiler_barrier;" not in src
            assert "for (int kk1 = 0; kk1 < 64; kk1 += 32)" in src
        if box_bits == 4 and (wm * wn * 32) // bn == 2:
            assert "l5_nax_load_u2(wp + (half_idx << 2))" in src
            expected_shuffles = 2 if use_lhs else 4  # 2 per K-loop copy (aligned + tail)
            assert src.count("simd_shuffle_xor(") == expected_shuffles


# ---------------------------------------------------------------------------
# 3. Zero-[0]-Slicing & Zero-Tile-Builder Dispatch Contracts (Mocked on CPU)
# ---------------------------------------------------------------------------


def test_l5_wxgd_dense_zero_copy_and_no_tile_builder_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify qmm_l5 & gather_qmm_l5_grouped (E=1) pass fused directly without [0] slicing or tile builder."""
    monkeypatch.setattr(l5_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "nax")

    def _forbid_tile_builder(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("e8_build_sorted_tiles must NOT be called for dense E=1 NAX!")

    monkeypatch.setattr(l5_mod, "e8_build_sorted_tiles", _forbid_tile_builder)

    dense_calls: list[dict[str, Any]] = []

    def _spy_dense(
        x_2d: mx.array,
        fused: mx.array,
        *,
        n_dim: int,
        k_dim: int,
        box_bits: int,
        symmetric: bool,
        use_subgain: bool,
        dense_bm: int | None = None,
    ) -> mx.array:
        dense_calls.append(
            {
                "m": int(x_2d.shape[0]),
                "fused": fused,
                "n_dim": n_dim,
                "k_dim": k_dim,
                "box_bits": box_bits,
                "symmetric": symmetric,
                "use_subgain": use_subgain,
                "dense_bm": dense_bm,
            }
        )
        return mx.zeros((int(x_2d.shape[0]), n_dim), dtype=x_2d.dtype)

    monkeypatch.setattr(l5_mod, "_run_l5_nax_dense", _spy_dense)

    qmv_calls: list[tuple[int, mx.array]] = []

    def _spy_qmv(x_2d: mx.array, fused: mx.array, *_a: Any, **_kw: Any) -> mx.array:
        qmv_calls.append((int(x_2d.shape[0]), fused))
        n_out = int(fused.shape[-2])
        return mx.zeros((int(x_2d.shape[0]), n_out), dtype=x_2d.dtype)

    monkeypatch.setattr(l5_mod, "gather_qmm_l5", _spy_qmv)

    mt_calls: list[mx.array] = []

    def _spy_mt_kern(**_kw: Any) -> Any:
        def _run(inputs: list[mx.array], **_rkw: Any) -> tuple[mx.array]:
            mt_calls.append(inputs[1])
            return (mx.zeros((int(inputs[0].shape[0]), 64), dtype=inputs[0].dtype),)

        return _run

    monkeypatch.setattr(l5_mod, "_get_l5_b_sep_mt_kernel", _spy_mt_kern)

    f4_3d = mx.zeros((1, 64, 12), dtype=mx.uint32)
    f4_2d = mx.zeros((64, 12), dtype=mx.uint32)
    f5_3d = mx.zeros((1, 64, 16), dtype=mx.uint32)

    # M=1 preserves B_sep QMV untouched AND passes fused without [0] slicing!
    y1 = qmm_l5(mx.zeros((1, 128), dtype=mx.bfloat16), f4_3d, box_bits=4)
    assert y1.shape == (1, 64) and len(qmv_calls) == 1 and qmv_calls[0][0] == 1
    assert qmv_calls[0][1] is f4_3d
    assert dense_calls == []

    # M=2, R=4, auto preserves B_sep_mt untouched AND passes fused without [0] slicing!
    y2 = qmm_l5(mx.zeros((2, 128), dtype=mx.bfloat16), f4_3d, box_bits=4)
    assert y2.shape == (2, 64) and len(mt_calls) == 1 and mt_calls[0] is f4_3d
    assert dense_calls == []

    # M=4, 8, 16, 32, 256, 512 via qmm_l5 (3D weights): EXACT mx.array object passed (zero [0] slice!)
    for m in (4, 8, 16, 32, 256, 512):
        y = qmm_l5(mx.zeros((1, m, 128), dtype=mx.bfloat16), f4_3d, box_bits=4)
        assert y.shape == (1, m, 64)
        assert dense_calls[-1]["m"] == m and dense_calls[-1]["fused"] is f4_3d

    # 2D weights passed directly without reshape/slice
    y2d = qmm_l5(mx.zeros((16, 128), dtype=mx.bfloat16), f4_2d, box_bits=4)
    assert y2d.shape == (16, 64) and dense_calls[-1]["fused"] is f4_2d

    # R=5 M=2 routes cleanly to dense NAX without [0] slice
    y5_2 = qmm_l5(mx.zeros((2, 128), dtype=mx.bfloat16), f5_3d, box_bits=5)
    assert y5_2.shape == (2, 64) and dense_calls[-1]["fused"] is f5_3d and dense_calls[-1]["box_bits"] == 5

    # gather_qmm_l5_grouped with E=1, lhs=None, b_tile=None bypasses tile builder & [0] slicing!
    y_grp = gather_qmm_l5_grouped(
        mx.zeros((64, 128), dtype=mx.bfloat16),
        f4_3d,
        None,
        mx.zeros((64,), dtype=mx.uint32),
        box_bits=4,
    )
    assert y_grp.shape == (64, 64)
    assert dense_calls[-1]["m"] == 64 and dense_calls[-1]["fused"] is f4_3d


# ---------------------------------------------------------------------------
# 4. CPU Fallback Parity Across R=3, 4, 5 & Edge Shapes (Pure CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("use_subgain", [True, False])
def test_qmm_l5_cpu_fallback_all_rungs_and_n1_edge(box_bits: int, use_subgain: bool) -> None:
    """Verify CPU fallback matches FP32 reference across R=3/4/5, N=1 small buffer, and 3D (1,N,Kw)."""
    rng = np.random.default_rng(700 + box_bits * 10 + int(use_subgain))
    alpha = {3: (2.20,), 4: (3.50,), 5: (6.20,)}[box_bits]
    for n_dim, k_dim in ((1, 64), (19, 128)):
        w_np = (rng.standard_normal((1, n_dim, k_dim)) * 0.12).astype(np.float32)
        fused = quantize_l5_layer_weights(
            w_np,
            box_bits=box_bits,
            encoder_mode="fast",
            input_transform="none",
            use_subgain=use_subgain,
            alpha_grid=alpha,
        )
        assert isinstance(fused, mx.array)
        mx.eval(fused)  # guard: allow-eval
        assert fused.shape == (1, n_dim, (k_dim // 64) * L5_FUSED_WORDS_PER_G64[box_bits])
        w_deq = dequantize_l5_fused_g64_np(
            np.asarray(fused), box_bits=box_bits, use_subgain=use_subgain
        )[0]
        x_mx = mx.array((rng.standard_normal((5, k_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(x_mx)  # guard: allow-eval
        y_mx = qmm_l5(x_mx, fused, box_bits=box_bits, use_subgain=use_subgain)
        mx.eval(y_mx)  # guard: allow-eval
        ref = np.asarray(x_mx.astype(mx.float32)) @ w_deq.T  # guard: allow-fp32
        assert _rel_vs_cast(y_mx, ref, mx.bfloat16) <= 1e-2


# ---------------------------------------------------------------------------
# 5. Live Apple10 Metal/NAX Parity Suite (Runs on M5; Skipped on M4 Pro / CPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_metal_nax(), reason="Requires live Apple10 Metal 4 NAX GPU (M5+)")
@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("use_subgain", [True, False])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_l5_wxgd_nax_boundary_and_grouped_parity_metal(
    box_bits: int, use_subgain: bool, dtype: mx.Dtype
) -> None:
    """Full Apple10 NAX parity across R=3/4/5, subgain, aligned/tail N=133, N=1 constant, & MoE128."""
    rng = np.random.default_rng(1200 + box_bits * 31 + int(use_subgain) * 7)
    alpha = {3: (2.20,), 4: (3.50,), 5: (6.20,)}[box_bits]
    tol = 3e-3 if dtype == mx.bfloat16 else 4e-4

    # 1. Non-aligned N=133, K=192 across full M boundary sweep (all Arm 1 & Arm 2 plans!)
    n_dim, k_dim = 133, 192
    w_np = (rng.standard_normal((1, n_dim, k_dim)) * 0.12).astype(np.float32)
    fused_3d = quantize_l5_layer_weights(
        w_np,
        box_bits=box_bits,
        encoder_mode="fast",
        input_transform="none",
        use_subgain=use_subgain,
        alpha_grid=alpha,
    )
    assert isinstance(fused_3d, mx.array)
    mx.eval(fused_3d)  # guard: allow-eval
    w_deq = dequantize_l5_fused_g64_np(
        np.asarray(fused_3d), box_bits=box_bits, use_subgain=use_subgain
    )[0]
    w_mt = np.asarray(
        mx.array(w_deq, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
    )

    m_sweep = (1, 2, 3, 4, 7, 8, 15, 16, 17, 32, 63, 64, 65, 255, 256, 512)
    for m_rows in m_sweep:
        x = mx.array((rng.standard_normal((m_rows, k_dim)) * 0.25).astype(np.float32), dtype=dtype)
        mx.eval(x)  # guard: allow-eval
        ref = np.asarray(x.astype(mx.float32)) @ w_mt.T  # guard: allow-fp32
        y = qmm_l5(x, fused_3d, box_bits=box_bits, use_subgain=use_subgain, backend="nax")
        mx.eval(y)  # guard: allow-eval
        assert y.shape == (m_rows, n_dim) and y.dtype == dtype
        rv = _rel_vs_cast(y, ref, dtype)
        tol_m = (3.8e-3 if m_rows < 4 else 3e-3) if dtype == mx.bfloat16 else (5e-4 if m_rows < 4 else 4e-4)
        assert rv <= tol_m, f"Dense R={box_bits} sub={use_subgain} {dtype} M={m_rows}: rel={rv:.2e}"

    # 2. Tiny constant-buffer edge case: N=1, K=64 (16-32B fused -> MLX binds `constant uint*`)
    w1 = (rng.standard_normal((1, 1, 64)) * 0.15).astype(np.float32)
    f1 = quantize_l5_layer_weights(
        w1, box_bits=box_bits, input_transform="none", use_subgain=use_subgain, alpha_grid=alpha
    )
    assert isinstance(f1, mx.array)
    mx.eval(f1)  # guard: allow-eval
    w1_deq = dequantize_l5_fused_g64_np(
        np.asarray(f1), box_bits=box_bits, use_subgain=use_subgain
    )[0]
    w1_mt = np.asarray(
        mx.array(w1_deq, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
    )
    tol_tiny = 5e-3 if dtype == mx.bfloat16 else 1.5e-3
    for m_tiny in (4, 8, 32, 64):
        xt = mx.array((rng.standard_normal((m_tiny, 64)) * 0.25).astype(np.float32), dtype=dtype)
        mx.eval(xt)  # guard: allow-eval
        yt = qmm_l5(xt, f1, box_bits=box_bits, use_subgain=use_subgain, backend="nax")
        mx.eval(yt)  # guard: allow-eval
        ref_t = np.asarray(xt.astype(mx.float32)) @ w1_mt.T  # guard: allow-fp32
        assert _rel_vs_cast(yt, ref_t, dtype) <= tol_tiny

    # 3. Grouped MoE (explicit lhs_indices AND implicit lhs=None)
    e_dim, n_m, k_m, m_tok, top_k = 8, 133, 192, 16, 4
    wm_np = (rng.standard_normal((e_dim, n_m, k_m)) * 0.12).astype(np.float32)
    fm = quantize_l5_layer_weights(
        wm_np, box_bits=box_bits, input_transform="none", use_subgain=use_subgain, alpha_grid=alpha
    )
    assert isinstance(fm, mx.array)
    mx.eval(fm)  # guard: allow-eval
    wm_deq = dequantize_l5_fused_g64_np(
        np.asarray(fm), box_bits=box_bits, use_subgain=use_subgain
    )
    wm_mt = np.asarray(
        mx.array(wm_deq, dtype=mx.float32).astype(dtype).astype(mx.float32)  # guard: allow-fp32
    )
    xm = mx.array((rng.standard_normal((m_tok, k_m)) * 0.25).astype(np.float32), dtype=dtype)
    experts = mx.array(rng.integers(0, e_dim, size=(m_tok, top_k), dtype=np.uint32))
    order = mx.argsort(experts.reshape(-1))
    rhs_s = experts.reshape(-1)[order].astype(mx.uint32)
    lhs_s = (order // top_k).astype(mx.uint32)
    mx.eval(xm, rhs_s, lhs_s)  # guard: allow-eval
    xm_f32 = np.asarray(xm.astype(mx.float32))  # guard: allow-fp32
    rhs_np = np.asarray(rhs_s)
    lhs_np = np.asarray(lhs_s)
    ref_g = np.stack([xm_f32[lhs_np[i]] @ wm_mt[rhs_np[i]].T for i in range(m_tok * top_k)], axis=0)

    yg = gather_qmm_l5_grouped(
        xm,
        fm,
        lhs_s,
        rhs_s,
        box_bits=box_bits,
        use_subgain=use_subgain,
        sorted_indices=True,
        backend="nax",
    )
    mx.eval(yg)  # guard: allow-eval
    assert _rel_vs_cast(yg, ref_g, dtype) <= tol

    # Implicit lhs=None (e.g. MoE down_proj where x is already sorted per task)
    xm_sorted = xm[lhs_s]
    mx.eval(xm_sorted)  # guard: allow-eval
    yg_nolhs = gather_qmm_l5_grouped(
        xm_sorted,
        fm,
        None,
        rhs_s,
        box_bits=box_bits,
        use_subgain=use_subgain,
        sorted_indices=True,
        backend="nax",
    )
    mx.eval(yg_nolhs)  # guard: allow-eval
    assert _rel_vs_cast(yg_nolhs, ref_g, dtype) <= tol


@pytest.mark.skipif(not _has_metal_nax(), reason="Requires live Apple10 Metal 4 NAX GPU (M5+)")
def test_l5_wxgd_nax_fp32_explicit_and_relaxed_zero_drift_metal() -> None:
    """Verify explicit backend='nax' FP32 parity and exact 0.0 drift for relaxed=true vs false."""
    rng = np.random.default_rng(2026)
    n_dim, k_dim = 133, 192
    w_np = (rng.standard_normal((1, n_dim, k_dim)) * 0.12).astype(np.float32)
    fused = quantize_l5_layer_weights(
        w_np, box_bits=4, input_transform="none", use_subgain=True, alpha_grid=(3.50,)
    )
    assert isinstance(fused, mx.array)
    mx.eval(fused)  # guard: allow-eval
    w_deq = dequantize_l5_fused_g64_np(np.asarray(fused), box_bits=4, use_subgain=True)[0]

    # 1. Explicit backend='nax' with FP32 across small & large M
    for m_rows in (4, 8, 32, 64):
        xf = mx.array((rng.standard_normal((m_rows, k_dim)) * 0.25).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
        mx.eval(xf)  # guard: allow-eval
        yf = qmm_l5(xf, fused, box_bits=4, use_subgain=True, backend="nax")
        mx.eval(yf)  # guard: allow-eval
        ref = np.asarray(xf) @ w_deq.T
        assert _rel_vs_cast(yf, ref, mx.bfloat16) <= 1e-2

    # 2. Exact 0.0 drift between relaxed=true and relaxed=false (both MPP & NAXTile)
    x_bf = mx.array((rng.standard_normal((256, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    x8_bf = x_bf[:8]
    mx.eval(x_bf, x8_bf)  # guard: allow-eval
    p256 = l5_mod._get_u32_params(n_dim, k_dim, 256)
    p8 = l5_mod._get_u32_params(n_dim, k_dim, 8)
    k_nt_t = _get_l5_naxtile_kernel(
        mode_kind="dense", bm=128, bn=64, wm=4, wn=1, sk=32, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, relaxed=True
    )
    k_nt_f = _get_l5_naxtile_kernel(
        mode_kind="dense", bm=128, bn=64, wm=4, wn=1, sk=32, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, relaxed=False
    )
    (yt_nt,) = k_nt_t(
        inputs=[x_bf, fused, p256],
        grid=(((n_dim + 63) // 64) * 128, 2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(256, n_dim)],
        output_dtypes=[mx.bfloat16],
    )
    (yf_nt,) = k_nt_f(
        inputs=[x_bf, fused, p256],
        grid=(((n_dim + 63) // 64) * 128, 2, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(256, n_dim)],
        output_dtypes=[mx.bfloat16],
    )
    k_mpp_t = _get_l5_nax_mpp_kernel(
        bm=8, bn=32, num_sgs=2, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, relaxed=True
    )
    k_mpp_f = _get_l5_nax_mpp_kernel(
        bm=8, bn=32, num_sgs=2, box_bits=4, symmetric=True, use_subgain=True, dtype=mx.bfloat16, relaxed=False
    )
    (yt_mpp,) = k_mpp_t(
        inputs=[x8_bf, fused, p8],
        grid=(((n_dim + 31) // 32) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(8, n_dim)],
        output_dtypes=[mx.bfloat16],
    )
    (yf_mpp,) = k_mpp_f(
        inputs=[x8_bf, fused, p8],
        grid=(((n_dim + 31) // 32) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(8, n_dim)],
        output_dtypes=[mx.bfloat16],
    )
    mx.eval(yt_nt, yf_nt, yt_mpp, yf_mpp)  # guard: allow-eval
    assert float(np.max(np.abs(np.asarray(yt_nt.astype(mx.float32)) - np.asarray(yf_nt.astype(mx.float32))))) == 0.0  # guard: allow-fp32
    assert float(np.max(np.abs(np.asarray(yt_mpp.astype(mx.float32)) - np.asarray(yf_mpp.astype(mx.float32))))) == 0.0  # guard: allow-fp32
