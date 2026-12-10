"""Strictly CPU-only regression tests (+ guarded GPU parity) for fs-82ev:
L5 zero-spill B_sep, 8.5 KiB integer MT-LUT & scalar sparse grouped MoE,
Track-4 avg_per_exp dispatch thresholds, and zero wasted mx.argsort calls.
"""

from __future__ import annotations

import os
from typing import Any, Iterator

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.l5_metal as l5_mod
from fast_shared.l5_lattice import dequantize_l5_fused_g64_np
from fast_shared.l5_metal import (
    DEFAULT_L5_DIRECT_BYPASS_MAX_AVG,
    DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG,
    DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG,
    FastL5SwitchGLUAdapter,
    L5ExpertProjection,
    _build_l5_sparse_grouped_lut_source,
    _build_l5_sparse_grouped_source,
    _emit_b_sep_half,
    _select_l5_grouped_tile_mode,
    _should_l5_direct_bypass,
    _should_use_l5_sparse_grouped_lut,
    gather_qmm_l5,
    gather_qmm_l5_grouped,
    quantize_l5_layer_weights,
)


def _gpu_parity_enabled() -> bool:
    if os.environ.get("FAST_SILICON_CPU_ONLY") == "1":
        return False
    if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
        return False
    return (
        os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        or os.environ.get("FAST_SILICON_RUN_METAL_PARITY") == "1"
    ) and mx.metal.is_available()


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Dispatch & Tile-Mode Routing Contracts
# ---------------------------------------------------------------------------


def test_l5_direct_bypass_and_tile_mode_thresholds() -> None:
    """Verify calibrated direct bypass (<0.5 LUT / <2.0 scalar) & Apple9 simdgroup thresholds."""
    assert DEFAULT_L5_DIRECT_BYPASS_MAX_AVG == 2.0
    assert DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG == 0.5
    assert DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG == 5.0

    # Non-LUT / FP32 scalar bypass mirrors e8_lattice.py (`avg < 2.0`)
    for b in (1, 4, 8, 12, 16, 24, 31, 32, 48, 63):
        assert _should_l5_direct_bypass(
            e_dim=256, m_tasks=b * 8, b_tile=None, backend="auto", box_bits=4, dtype=mx.float32  # guard: allow-fp32
        ), f"Expected FP32 direct bypass for E=256, B={b}"
    assert not _should_l5_direct_bypass(
        e_dim=256, m_tasks=64 * 8, b_tile=None, backend="auto", box_bits=4, dtype=mx.float32  # guard: allow-fp32
    )
    for b in (1, 4, 8, 12, 15, 16, 24, 31):
        assert _should_l5_direct_bypass(
            e_dim=128, m_tasks=b * 8, b_tile=None, backend="auto"
        ), f"Expected default direct bypass for E=128, B={b}"
    assert not _should_l5_direct_bypass(e_dim=128, m_tasks=32 * 8, b_tile=None, backend="auto")

    # LUT-eligible BF16/FP16 bypasses strictly below 0.5 (MT-LUT sparse grouped beats direct at >= 0.5)
    for dt in (mx.bfloat16, mx.float16):
        for b in (1, 4, 8, 12, 15):
            assert _should_l5_direct_bypass(
                e_dim=256, m_tasks=b * 8, b_tile=None, backend="auto", box_bits=4, dtype=dt
            )
        assert not _should_l5_direct_bypass(
            e_dim=256, m_tasks=16 * 8, b_tile=None, backend="auto", box_bits=4, dtype=dt
        )
        for b in (1, 4, 7):
            assert _should_l5_direct_bypass(
                e_dim=128, m_tasks=b * 8, b_tile=None, backend="auto", box_bits=4, dtype=dt
            )
        assert not _should_l5_direct_bypass(
            e_dim=128, m_tasks=8 * 8, b_tile=None, backend="auto", box_bits=4, dtype=dt
        )

    # Explicit overrides and dense E=1 stay respected
    assert not _should_l5_direct_bypass(e_dim=256, m_tasks=64, b_tile=4, backend="auto")
    assert not _should_l5_direct_bypass(e_dim=256, m_tasks=64, b_tile=None, backend="simdgroup")
    assert not _should_l5_direct_bypass(e_dim=256, m_tasks=64, b_tile=None, backend="nax")
    assert not _should_l5_direct_bypass(e_dim=1, m_tasks=1, b_tile=None, backend="auto")

    # Apple9 / simdgroup: scalar uses sparse b_tile=2 below 5.0; MT-LUT uses bt=2 for <1.5 & bt=4 for [1.5, 5.0)
    for avg in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.99):
        assert _select_l5_grouped_tile_mode(
            avg_per_exp=avg, b_tile=None, eff_backend="simdgroup", use_sparse_lut=False
        ) == ("sparse", 2)
    for avg in (0.5, 0.75, 1.0, 1.49):
        assert _select_l5_grouped_tile_mode(
            avg_per_exp=avg, b_tile=None, eff_backend="simdgroup", use_sparse_lut=True
        ) == ("sparse", 2)
    for avg in (1.5, 2.0, 3.0, 4.0, 4.99):
        assert _select_l5_grouped_tile_mode(
            avg_per_exp=avg, b_tile=None, eff_backend="simdgroup", use_sparse_lut=True
        ) == ("sparse", 4)
    assert _select_l5_grouped_tile_mode(avg_per_exp=5.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        16,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=28.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        32,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=128.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        32,
    )

    # Apple10 NAX thresholds remain intact
    assert _select_l5_grouped_tile_mode(avg_per_exp=1.5, b_tile=None, eff_backend="nax") == (
        "sparse",
        4,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=2.0, b_tile=None, eff_backend="nax") == (
        "mma",
        16,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=28.0, b_tile=None, eff_backend="nax") == (
        "mma",
        32,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=8.0, b_tile=64, eff_backend="nax") == (
        "mma",
        64,
    )
    assert _select_l5_grouped_tile_mode(avg_per_exp=8.0, b_tile=128, eff_backend="nax") == (
        "mma",
        128,
    )

    # Sparse grouped LUT dispatch: BF16/FP16 on R3/R4/R5, exact scalar FP32 preserved
    for bb in (3, 4, 5):
        assert _should_use_l5_sparse_grouped_lut(bb, mx.bfloat16) is True
        assert _should_use_l5_sparse_grouped_lut(bb, mx.float16) is True
        assert _should_use_l5_sparse_grouped_lut(bb, mx.float32) is False  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 2. Zero-Spill MSL Invariants (`B_sep`, Scalar Sparse Grouped & MT-LUT Sparse Grouped)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits,dg", [(3, False), (4, False), (4, True), (5, False), (5, True)])
def test_l5_bsep_half_disables_ch_unroll(box_bits: int, dg: bool) -> None:
    """Verify `_emit_b_sep_half` eliminates the 528-848 B `#pragma unroll` ch=0..7 spill."""
    for half_idx in (0, 1):
        src = _emit_b_sep_half(box_bits, half_idx, 2 if box_bits <= 4 else 1, True, dual_grid=dg)
        assert "#pragma unroll" not in src
        assert "#pragma clang loop unroll(disable)" in src


@pytest.mark.parametrize("box_bits,dg", [(3, False), (4, False), (4, True), (5, False), (5, True)])
@pytest.mark.parametrize("b_tile", [1, 2, 3, 4])
@pytest.mark.parametrize("use_explicit_lhs", [False, True])
def test_l5_sparse_grouped_scalar_and_lut_msl_zero_stack_arrays(
    box_bits: int,
    dg: bool,
    b_tile: int,
    use_explicit_lhs: bool,
) -> None:
    """Audit both scalar and MT-LUT sparse grouped MSL across all codecs and b_tile=1..4."""
    # A) Zero-spill scalar kernel
    rn = 4 if box_bits == 3 else (2 if box_bits == 4 else 1)
    src_reg, in_reg, _hdr_reg, kname_reg = _build_l5_sparse_grouped_source(
        b_tile=b_tile,
        box_bits=box_bits,
        k_lanes=8,
        rn=rn,
        symmetric=True,
        use_subgain=True,
        use_explicit_lhs=use_explicit_lhs,
        dual_grid=dg,
    )
    assert kname_reg.startswith(f"l5_grp_reg_bt{b_tile}_r{box_bits}_")
    assert in_reg == ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]
    for forbidden in ("toks[", "a0[", "a1[", "a2[", "a3[", "m < t_len", "#pragma unroll"):
        assert forbidden not in src_reg, f"Spill construct {forbidden!r} found in {kname_reg}"
    assert "if (t_len == 0u) return;" in src_reg
    assert "const device" not in src_reg
    if b_tile == 1:
        assert "tok_1" not in src_reg and "acc_0_1" not in src_reg
    elif b_tile == 2:
        assert "uint tok_0 =" in src_reg and "uint tok_1 =" in src_reg
        assert "t_len > 2u" not in src_reg
    else:
        assert "if (t_len == 2u)" in src_reg
        assert f"t_len > {b_tile - 1}u" in src_reg

    # B) Zero-spill 4.25-8.5 KiB 15-bit integer MT-LUT kernel
    src_lut, in_lut, _hdr_lut, kname_lut = _build_l5_sparse_grouped_lut_source(
        b_tile=b_tile,
        box_bits=box_bits,
        symmetric=True,
        use_subgain=True,
        use_explicit_lhs=use_explicit_lhs,
        dual_grid=dg,
    )
    assert kname_lut.startswith(f"l5_grp_lut_bt{b_tile}_r{box_bits}_")
    assert in_lut == ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]
    for forbidden in ("toks[", "a0[", "a1[", "dot4_select_f4", "m < t_len", "if (row0 >= N) return;"):
        assert forbidden not in src_lut, f"Forbidden construct {forbidden!r} in {kname_lut}"
    assert "bool row_active = (row0 < N);" in src_lut
    assert "if (t_len == 0u) return;" in src_lut
    assert "const device" not in src_lut
    assert "l5_is_nan4(xv)" in src_lut
    assert "m >= 1.0e-34f" in src_lut
    assert "0x7FC00000u" in src_lut

    if b_tile == 1:
        assert "threadgroup short tg_lut[2 * 1056];" in src_lut
        assert src_lut.count("threadgroup_barrier") == 1
    elif b_tile == 2:
        assert "threadgroup short2 tg_lut[2 * 1056];" in src_lut
        assert "dot_mask_lut16_i16_int2" in src_lut
        assert src_lut.count("threadgroup_barrier") == 2  # 1 in t_len==1 + 1 in t_len==2
    else:
        assert "threadgroup short4 tg_lut[1056];" in src_lut
        assert "if (t_len == 2u)" in src_lut
        assert ("dot_mask_lut16_i16_int3" if b_tile == 3 else "dot_mask_lut16_i16_int4") in src_lut
        assert "bool tok_valid = (tok_b < t_len);" in src_lut


def test_l5_sparse_grouped_validation_guards() -> None:
    with pytest.raises(ValueError, match="Unsupported b_tile"):
        _build_l5_sparse_grouped_source(0, 4, 8, 2, True, True, True)
    with pytest.raises(ValueError, match="Unsupported b_tile"):
        _build_l5_sparse_grouped_source(5, 4, 8, 2, True, True, True)
    with pytest.raises(ValueError, match="Unsupported box_bits"):
        _build_l5_sparse_grouped_source(2, 2, 8, 2, True, True, True)
    with pytest.raises(ValueError, match="Unsupported box_bits"):
        _build_l5_sparse_grouped_source(2, 6, 8, 2, True, True, True)
    with pytest.raises(ValueError, match="Unsupported b_tile"):
        _build_l5_sparse_grouped_lut_source(0, 4, True, True, True)
    with pytest.raises(ValueError, match="Unsupported b_tile"):
        _build_l5_sparse_grouped_lut_source(5, 4, True, True, True)
    with pytest.raises(ValueError, match="dual_grid"):
        _build_l5_sparse_grouped_lut_source(2, 3, True, True, True, dual_grid=True)

    # K-dim mismatch validation in gather_qmm_l5 and gather_qmm_l5_grouped (before reshape)
    f4_k64 = mx.zeros((2, 8, 6), dtype=mx.uint32)
    rhs = mx.zeros((2,), dtype=mx.uint32)
    with pytest.raises(ValueError, match="!= weight K=64"):
        gather_qmm_l5(mx.zeros((2, 128), dtype=mx.bfloat16), f4_k64, rhs, box_bits=4)
    with pytest.raises(ValueError, match="!= weight K=64"):
        gather_qmm_l5(mx.zeros((2, 1, 128), dtype=mx.bfloat16), f4_k64, rhs, box_bits=4)
    with pytest.raises(ValueError, match="!= weight K=64"):
        gather_qmm_l5_grouped(mx.zeros((2, 128), dtype=mx.bfloat16), f4_k64, None, rhs, box_bits=4)
    with pytest.raises(ValueError, match="!= weight K=64"):
        gather_qmm_l5_grouped(mx.zeros((2, 1, 128), dtype=mx.bfloat16), f4_k64, None, rhs, box_bits=4)

    # All LUT kernels (b_sep_lut, b_sep_mt_lut, sparse_grouped_lut) carry NaN & tiny-normal guards
    import inspect

    hdr = l5_mod._build_decode_header()
    assert "inline uint l5_is_nan4(float4 xv)" in hdr
    for fn in (l5_mod._get_l5_b_sep_lut_kernel, l5_mod._get_l5_b_sep_mt_lut_kernel):
        py_src = inspect.getsource(fn)
        assert "l5_is_nan4(xv)" in py_src
        assert "m >= 1.0e-34f" in py_src
        assert "0x7FC00000u" in py_src


# ---------------------------------------------------------------------------
# 3. Zero Wasted `mx.argsort` Calls on All Bypass Sites
# ---------------------------------------------------------------------------


def test_zero_wasted_argsort_in_l5_grouped_and_adapter_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0 mx.argsort & 0 tile-builder calls on CPU, dense E=1, and sparse MoE bypasses."""
    real_argsort = mx.argsort
    argsort_calls: list[int] = []

    def _counting_argsort(arr: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        argsort_calls.append(int(arr.size))
        return real_argsort(arr, *args, **kwargs)

    monkeypatch.setattr(mx, "argsort", _counting_argsort)

    # A) Real CPU path: gather_qmm_l5_grouped & FastL5SwitchGLUAdapter
    rng = np.random.default_rng(20261210)
    e_dim, n_dim, k_dim, top_k = 16, 64, 64, 4
    w_gu = (rng.standard_normal((e_dim, 2 * n_dim, k_dim)) * 0.1).astype(np.float32)
    w_dn = (rng.standard_normal((e_dim, k_dim, n_dim)) * 0.1).astype(np.float32)
    f_gu = quantize_l5_layer_weights(
        w_gu, box_bits=4, encoder_mode="fast", input_transform="none", dual_grid=True, alpha_grid=(3.50,)
    )
    f_dn = quantize_l5_layer_weights(
        w_dn, box_bits=4, encoder_mode="fast", input_transform="none", dual_grid=True, alpha_grid=(3.50,)
    )
    assert isinstance(f_gu, mx.array) and isinstance(f_dn, mx.array)

    x_b8 = mx.array((rng.standard_normal((8, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    exp_b8 = mx.array(
        np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(8)], axis=0),
        dtype=mx.uint32,
    )
    mx.eval(f_gu, f_dn, x_b8, exp_b8)  # guard: allow-eval

    argsort_calls.clear()
    y_grp = gather_qmm_l5_grouped(
        x_b8, f_gu, None, exp_b8, box_bits=4, dual_grid=True, sorted_indices=False
    )
    y_ref = gather_qmm_l5(x_b8, f_gu, exp_b8, box_bits=4, dual_grid=True)
    mx.eval(y_grp, y_ref)  # guard: allow-eval
    assert argsort_calls == [], f"Unexpected CPU argsorts in gather_qmm_l5_grouped: {argsort_calls}"
    assert np.array_equal(np.asarray(y_grp.view(mx.uint16)), np.asarray(y_ref.view(mx.uint16)))

    adapter = FastL5SwitchGLUAdapter(
        L5ExpertProjection(f_gu, box_bits=4, dual_grid=True, input_transform="none", backend="auto"),
        L5ExpertProjection(f_dn, box_bits=4, dual_grid=True, input_transform="none", backend="auto"),
    )
    for b in (4, 8):
        xb = x_b8[:b]
        eb = exp_b8[:b]
        argsort_calls.clear()
        down_s, inv_s = adapter.forward_sorted(xb, eb)
        y_call = adapter(xb, eb)
        y_exact = adapter(xb, eb, exact=True)
        mx.eval(down_s, inv_s, y_call, y_exact)  # guard: allow-eval
        assert argsort_calls == [], f"Unexpected CPU argsorts in adapter B={b}: {argsort_calls}"
        assert down_s.shape == (b * top_k, 1, k_dim)
        assert inv_s.dtype == mx.uint32 and np.array_equal(
            np.asarray(inv_s), np.arange(b * top_k, dtype=np.uint32)
        )
        y_from_sorted = down_s[inv_s].reshape(b, top_k, k_dim)
        mx.eval(y_from_sorted)  # guard: allow-eval
        assert np.array_equal(np.asarray(y_from_sorted.view(mx.uint16)), np.asarray(y_exact.view(mx.uint16)))
        assert np.array_equal(np.asarray(y_call.view(mx.uint16)), np.asarray(y_exact.view(mx.uint16)))

    # B) Mocked GPU Metal path: dense E=1 + sparse E=128/256 MUST execute 0 argsorts & 0 tile builds!
    monkeypatch.setattr(l5_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "simdgroup")

    def _forbid_tile_builder(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("e8_build_sorted_tiles must NOT be called on direct/dense bypass!")

    monkeypatch.setattr(l5_mod, "e8_build_sorted_tiles", _forbid_tile_builder)

    direct_calls: list[int] = []
    mt_lut_calls: list[int] = []

    def _spy_gather(x_in: mx.array, fused_in: mx.array, rhs_in: mx.array, **_kw: Any) -> mx.array:
        direct_calls.append(int(rhs_in.size))
        n_out = int(fused_in.shape[-2])
        return mx.zeros((*rhs_in.shape, n_out), dtype=x_in.dtype)

    def _spy_mt_lut(x_in: mx.array, _fused: mx.array, *, n_dim: int, m_rows: int, **_kw: Any) -> mx.array:
        mt_lut_calls.append(int(m_rows))
        return mx.zeros((m_rows, n_dim), dtype=x_in.dtype)

    monkeypatch.setattr(l5_mod, "gather_qmm_l5", _spy_gather)
    monkeypatch.setattr(l5_mod, "_run_l5_b_sep_mt_lut", _spy_mt_lut)

    # Dense E=1 with sorted_indices=False must bypass argsorts and hit MT-LUT directly
    f_e1 = mx.zeros((1, 64, 6), dtype=mx.uint32)
    for m_e1 in (2, 3, 4):
        argsort_calls.clear()
        y_e1 = gather_qmm_l5_grouped(
            mx.zeros((m_e1, 64), dtype=mx.bfloat16),
            f_e1,
            None,
            mx.zeros((m_e1,), dtype=mx.uint32),
            box_bits=4,
            sorted_indices=False,
        )
        assert argsort_calls == []
        assert y_e1.shape == (m_e1, 64)
        assert mt_lut_calls[-1] == m_e1

    # Dense E=1 NAX with sorted_indices=False must also bypass argsorts
    nax_calls: list[int] = []
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "nax")
    monkeypatch.setattr(
        l5_mod,
        "_run_l5_nax_dense",
        lambda x_in, _f, *, n_dim, **_kw: (nax_calls.append(int(x_in.shape[0])), mx.zeros((int(x_in.shape[0]), n_dim), dtype=x_in.dtype))[1],
    )
    argsort_calls.clear()
    y_nax = gather_qmm_l5_grouped(
        mx.zeros((4, 64), dtype=mx.bfloat16),
        f_e1,
        None,
        mx.zeros((4,), dtype=mx.uint32),
        box_bits=4,
        sorted_indices=False,
    )
    assert argsort_calls == [] and nax_calls == [4] and y_nax.shape == (4, 64)

    # Sparse MoE bypass on Apple9 simdgroup: 0 argsorts, 0 tiles
    # - BF16/FP16 LUT bypasses below avg=0.5 (E=256 B=1..15, E=128 B=1..7)
    # - FP32 scalar bypasses below avg=2.0 (E=256 B=8..63, E=128 B=8..31)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "simdgroup")
    bypass_matrix = [
        (256, mx.bfloat16, (1, 4, 8, 12, 15)),
        (128, mx.bfloat16, (1, 4, 7)),
        (256, mx.float32, (8, 16, 32, 48, 63)),  # guard: allow-fp32
        (128, mx.float32, (8, 16, 24, 31)),  # guard: allow-fp32
    ]
    for e_cnt, dt, batches in bypass_matrix:
        f_gu_e = mx.zeros((e_cnt, 128, 6), dtype=mx.uint32)
        f_dn_e = mx.zeros((e_cnt, 64, 6), dtype=mx.uint32)
        ad_e = FastL5SwitchGLUAdapter(
            L5ExpertProjection(f_gu_e, box_bits=4, input_transform="none", backend="auto"),
            L5ExpertProjection(f_dn_e, box_bits=4, input_transform="none", backend="auto"),
        )
        for b in batches:
            x_in = mx.zeros((b, 64), dtype=dt)
            rhs_in = mx.zeros((b, 8), dtype=mx.uint32)
            argsort_calls.clear()
            direct_calls.clear()

            y_g = gather_qmm_l5_grouped(x_in, f_dn_e, None, rhs_in, box_bits=4, sorted_indices=False)
            ds, inv = ad_e.forward_sorted(x_in, rhs_in)
            y_ad = ad_e(x_in, rhs_in)

            assert argsort_calls == [], f"Wasted argsorts on GPU bypass E={e_cnt}, dt={dt}, B={b}: {argsort_calls}"
            assert y_g.shape == (b, 8, 64) and ds.shape == (b * 8, 1, 64) and y_ad.shape == (b, 8, 64)
            assert inv.shape == (b * 8,) and inv.dtype == mx.uint32
            assert len(direct_calls) == 5  # 1 grouped + 2 forward_sorted + 2 __call__


def test_l5_sorted_path_sorts_and_dispatches_lut_vs_scalar_and_mma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify grouped routing boundaries: LUT bt=2 [0.5, 1.5), LUT bt=4 [1.5, 5.0), scalar bt=2 [2.0, 5.0), MMA >= 5.0."""
    real_argsort = mx.argsort
    argsort_calls: list[int] = []

    def _counting_argsort(arr: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        argsort_calls.append(int(arr.size))
        return real_argsort(arr, *args, **kwargs)

    monkeypatch.setattr(mx, "argsort", _counting_argsort)
    monkeypatch.setattr(l5_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "simdgroup")

    tile_calls: list[int] = []
    dispatched: list[str] = []

    def _spy_tiles(rhs_flat: mx.array, *, num_experts: int, b_tile: int):
        tile_calls.append(int(b_tile))
        return mx.zeros((1, 3), dtype=mx.uint32), mx.ones((1,), dtype=mx.uint32), 1

    def _make_dummy(tag: str):
        def _getter(*_a: Any, **_kw: Any):
            dispatched.append(tag)
            def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_k: Any):
                return (mx.zeros(output_shapes[0], dtype=output_dtypes[0]),)
            return _run
        return _getter

    monkeypatch.setattr(l5_mod, "e8_build_sorted_tiles", _spy_tiles)
    monkeypatch.setattr(l5_mod, "_get_l5_sparse_grouped_lut_kernel", _make_dummy("sparse_lut"))
    monkeypatch.setattr(l5_mod, "_get_l5_sparse_grouped_kernel", _make_dummy("sparse_reg"))
    monkeypatch.setattr(l5_mod, "_get_l5_mma_kernel", _make_dummy("mma"))

    f4 = mx.zeros((128, 64, 6), dtype=mx.uint32)
    # 1. avg=1.0 BF16 -> 2 argsorts, b_tile=2, sparse_lut
    rhs16 = mx.zeros((16, 8), dtype=mx.uint32)
    y_bf16 = gather_qmm_l5_grouped(mx.zeros((16, 64), dtype=mx.bfloat16), f4, None, rhs16, box_bits=4, sorted_indices=False)
    assert y_bf16.shape == (16, 8, 64)
    assert argsort_calls == [128, 128]
    assert tile_calls[-1] == 2
    assert dispatched[-1] == "sparse_lut"

    # 2. avg=2.0 BF16 -> 2 argsorts, b_tile=4, sparse_lut
    argsort_calls.clear()
    rhs32 = mx.zeros((32, 8), dtype=mx.uint32)
    y_bf32 = gather_qmm_l5_grouped(mx.zeros((32, 64), dtype=mx.bfloat16), f4, None, rhs32, box_bits=4, sorted_indices=False)
    assert y_bf32.shape == (32, 8, 64)
    assert argsort_calls == [256, 256]
    assert tile_calls[-1] == 4
    assert dispatched[-1] == "sparse_lut"

    # 3. avg=2.0 FP32 -> 2 argsorts, b_tile=2, exact sparse_reg (never 15-bit LUT)
    argsort_calls.clear()
    y_f32 = gather_qmm_l5_grouped(mx.zeros((32, 64), dtype=mx.float32), f4, None, rhs32, box_bits=4, sorted_indices=False)  # guard: allow-fp32
    assert y_f32.shape == (32, 8, 64)
    assert argsort_calls == [256, 256]
    assert tile_calls[-1] == 2
    assert dispatched[-1] == "sparse_reg"

    # 4. avg=5.0 BF16 -> b_tile=16, mma
    argsort_calls.clear()
    rhs80 = mx.zeros((80, 8), dtype=mx.uint32)
    y_mma = gather_qmm_l5_grouped(mx.zeros((80, 64), dtype=mx.bfloat16), f4, None, rhs80, box_bits=4, sorted_indices=False)
    assert y_mma.shape == (80, 8, 64)
    assert argsort_calls == [640, 640]
    assert tile_calls[-1] == 16
    assert dispatched[-1] == "mma"


# ---------------------------------------------------------------------------
# 4. Guarded Metal GPU Parity Across All Codecs, b_tile=1..4, lhs={None, explicit}
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _gpu_parity_enabled(),
    reason="Metal GPU parity runs only when GPU lock or FAST_SILICON_RUN_METAL_PARITY=1 is active",
)
def test_l5_sparse_grouped_lut_and_scalar_parity_gpu() -> None:
    """Verify live Metal GPU parity across multi-iteration K={192, 576, 1024}, ragged cnt=1..7, and b_tile=1..4."""
    rng = np.random.default_rng(20261214)
    edge_counts = [1, 2, 3, 4, 5, 6, 7]
    e_dim, n_dim = len(edge_counts), 133
    rhs_list: list[int] = []
    for eid, cnt in enumerate(edge_counts):
        rhs_list.extend([eid] * cnt)
    m_tasks = len(rhs_list)

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rhs_sorted = mx.array(rhs_list, dtype=mx.uint32)
        lhs_exp = mx.array(rng.integers(0, 8, size=m_tasks, dtype=np.uint32), dtype=mx.uint32)
        mx.eval(rhs_sorted, lhs_exp)  # guard: allow-eval

        # k_dim=192 (3 groups < 4), k_dim=576 (9 groups -> buf=0,1,0 + partial tail),
        # k_dim=1024 (16 groups -> buf=0,1,0,1 & scalar k_lanes=16).
        cases = [
            (192, 3, True, True, False, mx.bfloat16),
            (192, 3, False, False, False, mx.float16),
            (576, 3, True, True, False, mx.bfloat16),
            (576, 3, True, True, False, mx.float16),
            (576, 4, True, True, False, mx.bfloat16),
            (576, 4, True, True, True, mx.bfloat16),
            (576, 4, True, True, True, mx.float16),
            (576, 4, True, True, True, mx.float32),  # guard: allow-fp32
            (576, 5, True, True, False, mx.bfloat16),
            (576, 5, True, True, True, mx.bfloat16),
            (576, 5, True, False, True, mx.float16),
            (576, 5, True, True, True, mx.float32),  # guard: allow-fp32
            (1024, 3, True, True, False, mx.float16),
            (1024, 4, True, True, True, mx.bfloat16),
            (1024, 4, True, True, True, mx.float16),
            (1024, 4, True, True, True, mx.float32),  # guard: allow-fp32
            (1024, 5, True, True, True, mx.bfloat16),
            (1024, 5, True, True, True, mx.float32),  # guard: allow-fp32
        ]
        for k_dim, bb, sym, sub, dg, dt in cases:
            w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.03).astype(np.float32)
            fused = quantize_l5_layer_weights(
                mx.array(w_np, dtype=mx.float32),  # guard: allow-fp32
                box_bits=bb,
                encoder_mode="fast",
                input_transform="none",
                use_subgain=sub,
                symmetric=sym,
                dual_grid=dg,
            )
            assert isinstance(fused, mx.array)
            x_full = mx.array((rng.standard_normal((m_tasks, k_dim)) * 0.15).astype(np.float32), dtype=dt)
            mx.eval(fused, x_full)  # guard: allow-eval
            w_deq = dequantize_l5_fused_g64_np(
                np.asarray(fused), box_bits=bb, symmetric=sym, use_subgain=sub, dual_grid=dg
            ).astype(np.float64)
            tol = 2e-2 if dt == mx.bfloat16 else (1e-3 if dt == mx.float16 else 1e-5)

            for lhs_in in (None, lhs_exp):
                x_in = x_full if lhs_in is None else x_full[:8]
                lhs_np = (
                    np.arange(m_tasks, dtype=np.int64)
                    if lhs_in is None
                    else np.asarray(lhs_in, dtype=np.int64)
                )
                x_f64 = np.asarray(x_in.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
                y_ref = np.asarray(
                    mx.array(
                        np.einsum("mk,mnk->mn", x_f64[lhs_np], w_deq[np.asarray(rhs_list)], optimize=True).astype(np.float32),
                        dtype=dt,
                    ).astype(mx.float32)  # guard: allow-fp32
                )

                # Direct gather_qmm_l5 parity across R3/R4/R5 x BF16/FP16/FP32 & multi-iter K
                y_dir = gather_qmm_l5(
                    x_in,
                    fused,
                    rhs_sorted,
                    box_bits=bb,
                    symmetric=sym,
                    use_subgain=sub,
                    dual_grid=dg,
                    lhs_indices=lhs_in,
                )
                mx.eval(y_dir)  # guard: allow-eval
                y_dir_np = np.asarray(y_dir.astype(mx.float32))  # guard: allow-fp32
                assert int(np.sum(~np.isfinite(y_dir_np))) == 0
                assert float(np.max(np.abs(y_dir_np - y_ref))) <= tol

                for bt in (1, 2, 3, 4):
                    y_got = gather_qmm_l5_grouped(
                        x_in,
                        fused,
                        lhs_in,
                        rhs_sorted,
                        box_bits=bb,
                        symmetric=sym,
                        use_subgain=sub,
                        dual_grid=dg,
                        sorted_indices=True,
                        b_tile=bt,
                    )
                    mx.eval(y_got)  # guard: allow-eval
                    y_np = np.asarray(y_got.astype(mx.float32))  # guard: allow-fp32
                    assert int(np.sum(~np.isfinite(y_np))) == 0
                    assert float(np.max(np.abs(y_np - y_ref))) <= tol
    finally:
        mx.set_default_device(prev)


@pytest.mark.skipif(
    not _gpu_parity_enabled(),
    reason="Metal GPU parity runs only when GPU lock or FAST_SILICON_RUN_METAL_PARITY=1 is active",
)
def test_l5_lut_nan_tiny_normal_and_extreme_edge_cases_gpu() -> None:
    """Verify N==1, all-zero, large FP16/BF16, tiny normal BF16 (2^-120), and NaN propagation on GPU."""
    from fast_shared.l5_metal import qmm_l5

    rng = np.random.default_rng(20261215)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. N==1 & multi-iteration K=576 across gather_qmm_l5 & sparse grouped bt=1..4
        k_dim = 576
        w_n1 = (rng.standard_normal((2, 1, k_dim)) * 0.05).astype(np.float32)
        f_n1 = quantize_l5_layer_weights(
            mx.array(w_n1, dtype=mx.float32), box_bits=4, dual_grid=True, input_transform="none"  # guard: allow-fp32
        )
        assert isinstance(f_n1, mx.array)
        rhs_n1 = mx.array([0, 0, 0, 1, 1, 1, 1], dtype=mx.uint32)
        x_n1 = mx.array((rng.standard_normal((7, k_dim)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(f_n1, rhs_n1, x_n1)  # guard: allow-eval
        w_n1_deq = dequantize_l5_fused_g64_np(np.asarray(f_n1), box_bits=4, dual_grid=True).astype(np.float64)
        x_n1_f64 = np.asarray(x_n1.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
        y_n1_ref = np.asarray(
            mx.array(
                np.einsum("mk,mnk->mn", x_n1_f64, w_n1_deq[np.asarray(rhs_n1)], optimize=True).astype(np.float32),
                dtype=mx.bfloat16,
            ).astype(mx.float32)  # guard: allow-fp32
        )
        for bt in (1, 2, 3, 4):
            y_g = gather_qmm_l5_grouped(x_n1, f_n1, None, rhs_n1, box_bits=4, dual_grid=True, sorted_indices=True, b_tile=bt)
            mx.eval(y_g)  # guard: allow-eval
            assert float(np.max(np.abs(np.asarray(y_g.astype(mx.float32)) - y_n1_ref))) <= 2e-2  # guard: allow-fp32

        # Shared E=2, N=37, K=576 weights for edge-value tests
        n_dim = 37
        w_e = (rng.standard_normal((2, n_dim, k_dim)) * 0.02).astype(np.float32)
        f4_e = quantize_l5_layer_weights(
            mx.array(w_e, dtype=mx.float32), box_bits=4, dual_grid=True, input_transform="none"  # guard: allow-fp32
        )
        assert isinstance(f4_e, mx.array)
        mx.eval(f4_e)  # guard: allow-eval
        w_e_deq = dequantize_l5_fused_g64_np(np.asarray(f4_e), box_bits=4, dual_grid=True).astype(np.float64)
        rhs_e = mx.array([0, 0, 0, 0, 1, 1], dtype=mx.uint32)
        mx.eval(rhs_e)  # guard: allow-eval

        # 2. All-zero input -> exact 0.0 across gather_qmm_l5, qmm_l5 M=2..4, and sparse grouped bt=1..4
        for dt in (mx.bfloat16, mx.float16):
            xz = mx.zeros((6, k_dim), dtype=dt)
            y_dir = gather_qmm_l5(xz, f4_e, rhs_e, box_bits=4, dual_grid=True)
            mx.eval(y_dir)  # guard: allow-eval
            assert np.all(np.asarray(y_dir.astype(mx.float32)) == 0.0)  # guard: allow-fp32
            for bt in (1, 2, 3, 4):
                yg = gather_qmm_l5_grouped(xz, f4_e, None, rhs_e, box_bits=4, dual_grid=True, sorted_indices=True, b_tile=bt)
                mx.eval(yg)  # guard: allow-eval
                assert np.all(np.asarray(yg.astype(mx.float32)) == 0.0)  # guard: allow-fp32

        # 3. Large FP16 (65504.0 outlier) and large BF16 (5000.0) -> finite & accurate
        x_fp16_big = np.zeros((6, k_dim), dtype=np.float32)
        x_fp16_big[:, 0] = 65504.0
        x_fp16_big[:, 32] = -32768.0
        x_fp16_mx = mx.array(x_fp16_big, dtype=mx.float16)
        x_bf16_big = mx.array((rng.standard_normal((6, k_dim)) * 5000.0).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(x_fp16_mx, x_bf16_big)  # guard: allow-eval
        for x_big, dt in ((x_fp16_mx, mx.float16), (x_bf16_big, mx.bfloat16)):
            xb_f64 = np.asarray(x_big.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
            y_ref_b = np.asarray(
                mx.array(
                    np.einsum("mk,mnk->mn", xb_f64, w_e_deq[np.asarray(rhs_e)], optimize=True).astype(np.float32),
                    dtype=dt,
                ).astype(mx.float32)  # guard: allow-fp32
            )
            scale_ref = max(float(np.max(np.abs(y_ref_b))), 1e-6)
            for bt in (1, 2, 3, 4):
                yg = gather_qmm_l5_grouped(x_big, f4_e, None, rhs_e, box_bits=4, dual_grid=True, sorted_indices=True, b_tile=bt)
                mx.eval(yg)  # guard: allow-eval
                yg_np = np.asarray(yg.astype(mx.float32))  # guard: allow-fp32
                assert int(np.sum(~np.isfinite(yg_np))) == 0
                assert float(np.max(np.abs(yg_np - y_ref_b))) / scale_ref <= 2e-2

        # 4. Tiny normal BF16 (2^-120 ~= 7.52e-37 < 2.407e-35): zero +Inf/short(-1) wraparound!
        tiny_val = float(2.0**-120)
        x_tiny_np = np.full((6, k_dim), tiny_val, dtype=np.float32)
        x_tiny_np[:, 1::2] = -tiny_val
        x_tiny = mx.array(x_tiny_np, dtype=mx.bfloat16)
        mx.eval(x_tiny)  # guard: allow-eval
        for y_tiny in (
            gather_qmm_l5(x_tiny, f4_e, rhs_e, box_bits=4, dual_grid=True),
            qmm_l5(x_tiny[:2], f4_e[0], box_bits=4, dual_grid=True),
            qmm_l5(x_tiny[:3], f4_e[0], box_bits=4, dual_grid=True),
            qmm_l5(x_tiny[:4], f4_e[0], box_bits=4, dual_grid=True),
            *[
                gather_qmm_l5_grouped(x_tiny, f4_e, None, rhs_e, box_bits=4, dual_grid=True, sorted_indices=True, b_tile=bt)
                for bt in (1, 2, 3, 4)
            ],
        ):
            mx.eval(y_tiny)  # guard: allow-eval
            yt_np = np.asarray(y_tiny.astype(mx.float32))  # guard: allow-fp32
            assert int(np.sum(~np.isfinite(yt_np))) == 0, "Tiny normal BF16 produced non-finite output!"
            assert float(np.max(np.abs(yt_np))) <= 1e-30, f"Tiny normal BF16 overflowed: max={float(np.max(np.abs(yt_np)))}"

        # 5. NaN propagation (single NaN & all-NaN half-group) without contaminating sibling tokens
        for dt in (mx.bfloat16, mx.float16):
            x_nan_np = (rng.standard_normal((6, k_dim)) * 0.2).astype(np.float32)
            x_nan_np[0, 35] = np.nan        # single NaN in finite half-group (expert 0, slot 0)
            x_nan_np[2, 256:288] = np.nan   # all-NaN half-group in buf=1 (expert 0, slot 2)
            x_nan_np[4, 515] = np.nan       # single NaN in last partial group (expert 1, slot 0)
            x_nan = mx.array(x_nan_np, dtype=dt)
            mx.eval(x_nan)  # guard: allow-eval

            # gather_qmm_l5
            y_dir_n = gather_qmm_l5(x_nan, f4_e, rhs_e, box_bits=4, dual_grid=True)
            mx.eval(y_dir_n)  # guard: allow-eval
            yd_np = np.asarray(y_dir_n.astype(mx.float32))  # guard: allow-fp32
            for bad_i in (0, 2, 4):
                assert bool(np.all(np.isnan(yd_np[bad_i]))), f"gather_qmm_l5 dropped NaN at row {bad_i} ({dt})"
            for ok_i in (1, 3, 5):
                assert bool(np.all(np.isfinite(yd_np[ok_i]))), f"gather_qmm_l5 corrupted clean row {ok_i} ({dt})"

            # gather_qmm_l5_grouped across b_tile=1..4
            for bt in (1, 2, 3, 4):
                yg_n = gather_qmm_l5_grouped(
                    x_nan, f4_e, None, rhs_e, box_bits=4, dual_grid=True, sorted_indices=True, b_tile=bt
                )
                mx.eval(yg_n)  # guard: allow-eval
                yn_np = np.asarray(yg_n.astype(mx.float32))  # guard: allow-fp32
                for bad_i in (0, 2, 4):
                    assert bool(np.all(np.isnan(yn_np[bad_i]))), f"sparse_lut bt={bt} dropped NaN at row {bad_i} ({dt})"
                for ok_i in (1, 3, 5):
                    assert bool(np.all(np.isfinite(yn_np[ok_i]))), f"sparse_lut bt={bt} corrupted clean row {ok_i} ({dt})"

            # qmm_l5 M=2, 3, 4 MT-LUT (BF16)
            if dt == mx.bfloat16:
                for m_mt in (2, 3, 4):
                    ym = qmm_l5(x_nan[:m_mt], f4_e[0], box_bits=4, dual_grid=True)
                    mx.eval(ym)  # guard: allow-eval
                    ym_np = np.asarray(ym.astype(mx.float32))  # guard: allow-fp32
                    assert bool(np.all(np.isnan(ym_np[0]))), f"qmm_l5 M={m_mt} dropped single NaN"
                    assert bool(np.all(np.isfinite(ym_np[1]))), f"qmm_l5 M={m_mt} corrupted clean row 1"
                    if m_mt >= 3:
                        assert bool(np.all(np.isnan(ym_np[2]))), f"qmm_l5 M={m_mt} dropped all-NaN half-group"
                    if m_mt == 4:
                        assert bool(np.all(np.isfinite(ym_np[3]))), f"qmm_l5 M={m_mt} corrupted clean row 3"
    finally:
        mx.set_default_device(prev)
