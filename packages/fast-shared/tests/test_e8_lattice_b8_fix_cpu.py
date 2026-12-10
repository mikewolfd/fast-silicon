"""Strictly CPU-only regression tests for fs-n7gy: E8 B=8..31 sparse-spill fix & zero wasted argsorts."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.e8_lattice as e8_mod
from fast_shared.e8_lattice import (
    DEFAULT_E8_DIRECT_BYPASS_MAX_AVG,
    DEFAULT_E8_SIMDGROUP_MMA_MIN_AVG,
    E8ExpertProjection,
    FastE8SwitchGLUAdapter,
    _build_sparse_grouped_source,
    _select_e8_grouped_tile_mode,
    _should_e8_direct_bypass,
    gather_qmm_e8,
    gather_qmm_e8_cl1152,
    gather_qmm_e8_cl1152_grouped,
    gather_qmm_e8_grouped,
    pack_e8_2b_cl1152_mx,
    quantize_e8_block,
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    return (not _cpu_only_requested()) and mx.metal.is_available()


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Dispatch & Tile-Mode Routing Contracts
# ---------------------------------------------------------------------------


def test_e8_direct_bypass_and_tile_mode_thresholds() -> None:
    """Verify B=8..31 (E=128) & B=8..63 (E=256) take direct bypass and Apple9 avoids premature MMA16."""
    assert DEFAULT_E8_DIRECT_BYPASS_MAX_AVG == 2.0
    assert DEFAULT_E8_SIMDGROUP_MMA_MIN_AVG == 5.0

    # E=256, top_k=8 (Qwen4-35B-A3B): B=8..63 -> avg_per_exp = 0.25..1.97 < 2.0 -> direct bypass
    for b in (1, 4, 8, 12, 16, 24, 31, 32, 48, 63):
        assert _should_e8_direct_bypass(
            e_dim=256, m_tasks=b * 8, b_tile=None, backend="auto"
        ), f"Expected direct bypass for E=256, B={b}"
    assert not _should_e8_direct_bypass(e_dim=256, m_tasks=64 * 8, b_tile=None, backend="auto")

    # E=128, top_k=8 (Gemma4-26B-A4B): B=8..31 -> avg_per_exp = 0.50..1.94 < 2.0 -> direct bypass
    for b in (1, 4, 8, 12, 15, 16, 24, 31):
        assert _should_e8_direct_bypass(
            e_dim=128, m_tasks=b * 8, b_tile=None, backend="auto"
        ), f"Expected direct bypass for E=128, B={b}"
    assert not _should_e8_direct_bypass(e_dim=128, m_tasks=32 * 8, b_tile=None, backend="auto")

    # Explicit overrides and dense E=1 stay respected
    assert not _should_e8_direct_bypass(e_dim=256, m_tasks=64, b_tile=4, backend="auto")
    assert not _should_e8_direct_bypass(e_dim=256, m_tasks=64, b_tile=None, backend="simdgroup")
    assert not _should_e8_direct_bypass(e_dim=256, m_tasks=64, b_tile=None, backend="nax")
    assert not _should_e8_direct_bypass(e_dim=1, m_tasks=1, b_tile=None, backend="auto")

    # Apple9 / simdgroup uses zero-spill sparse b_tile=2 below 5.0 (no b_tile=4 spill, no 2.3x MMA16 cliff)
    for avg in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.99):
        assert _select_e8_grouped_tile_mode(
            avg_per_exp=avg, b_tile=None, eff_backend="simdgroup"
        ) == ("sparse", 2)
    assert _select_e8_grouped_tile_mode(avg_per_exp=5.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        16,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=28.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        32,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=128.0, b_tile=None, eff_backend="simdgroup") == (
        "mma",
        32,
    )

    # Apple10 NAX thresholds remain intact
    assert _select_e8_grouped_tile_mode(avg_per_exp=1.5, b_tile=None, eff_backend="nax") == (
        "sparse",
        4,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=2.0, b_tile=None, eff_backend="nax") == (
        "mma",
        16,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=64.0, b_tile=None, eff_backend="nax") == (
        "mma",
        64,
    )
    assert _select_e8_grouped_tile_mode(avg_per_exp=128.0, b_tile=None, eff_backend="nax") == (
        "mma",
        128,
    )


# ---------------------------------------------------------------------------
# 2. Zero-Spill Sparse Grouped MSL Invariants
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
@pytest.mark.parametrize("b_tile", [1, 2, 3, 4])
@pytest.mark.parametrize("use_explicit_lhs", [False, True])
def test_e8_sparse_grouped_msl_has_zero_stack_arrays(
    bits: int,
    cl1152: bool,
    compand_mode: str,
    b_tile: int,
    use_explicit_lhs: bool,
) -> None:
    """Audit generated sparse grouped MSL across all 5 codecs and b_tile=1..4 for zero stack spills."""
    src, input_names, _hdr, kname = _build_sparse_grouped_source(
        b_tile=b_tile,
        bits=bits,
        k_lanes=16,
        symmetric=True,
        use_explicit_lhs=use_explicit_lhs,
        cl1152=cl1152,
        compand_mode=compand_mode,
    )
    assert kname.startswith("e8_grp_reg_")
    assert ("cl_fused" in input_names) == cl1152

    # Forbidden C-array locals and dynamic t_len indexing that caused Apple GPU stack spills
    for forbidden in ("toks[", "a0[", "a1[", "a2[", "a3[", "g0[", "g1[", "g2[", "g3[", "m < t_len"):
        assert forbidden not in src, f"Stack-spilling construct {forbidden!r} found in {kname}"

    if b_tile == 1:
        assert "tok_1" not in src and "a0_1" not in src
    elif b_tile == 2:
        assert "uint tok_0 =" in src and "uint tok_1 =" in src
        assert "float a0_0 = 0.0f" in src and "float a0_1 = 0.0f" in src
        assert "t_len > 2u" not in src
    else:
        assert "if (t_len == 2u)" in src
        assert f"float a0_{b_tile - 1} = 0.0f" in src
        assert f"if (t_len > {b_tile - 1}u)" in src


# ---------------------------------------------------------------------------
# 3. Zero Wasted `mx.argsort` Calls on All 3 Bypass Sites
# ---------------------------------------------------------------------------


def test_zero_wasted_argsort_in_grouped_and_adapter_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 0 mx.argsort & 0 tile-builder calls on all 3 bypass sites (mocked GPU + real CPU)."""
    real_argsort = mx.argsort
    argsort_calls: list[int] = []

    def _counting_argsort(arr: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        argsort_calls.append(int(arr.size))
        return real_argsort(arr, *args, **kwargs)

    monkeypatch.setattr(mx, "argsort", _counting_argsort)

    # A) Real CPU path: gather_qmm_e8_grouped, gather_qmm_e8_cl1152_grouped, FastE8SwitchGLUAdapter
    rng = np.random.default_rng(20261210)
    e_dim, n_dim, k_dim, top_k = 16, 64, 64, 4
    w_gu = (rng.standard_normal((e_dim, 2 * n_dim, k_dim)) * 0.1).astype(np.float32)
    w_dn = (rng.standard_normal((e_dim, k_dim, n_dim)) * 0.1).astype(np.float32)
    gu_c3, gu_s3 = quantize_e8_block(w_gu, bits=3, symmetric=True, alpha_grid=(1.75,))
    dn_c3, dn_s3 = quantize_e8_block(w_dn, bits=3, symmetric=True, alpha_grid=(1.75,))
    gu_c2, gu_s2 = quantize_e8_block(w_gu, bits=2, symmetric=True, alpha_grid=(1.0,))
    gu_cl2 = pack_e8_2b_cl1152_mx(gu_c2, gu_s2)
    mx.eval(gu_c3, gu_s3, dn_c3, dn_s3, gu_c2, gu_s2, gu_cl2)

    x_b8 = mx.array((rng.standard_normal((8, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
    exp_b8 = mx.array(
        np.stack([rng.choice(e_dim, size=top_k, replace=False) for _ in range(8)], axis=0),
        dtype=mx.uint32,
    )
    mx.eval(x_b8, exp_b8)

    argsort_calls.clear()
    y3_grp = gather_qmm_e8_grouped(x_b8, gu_c3, gu_s3, None, exp_b8, bits=3, sorted_indices=False)
    y3_ref = gather_qmm_e8(x_b8, gu_c3, gu_s3, exp_b8, bits=3)
    y2_grp = gather_qmm_e8_cl1152_grouped(
        x_b8, gu_cl2, None, exp_b8, n_dim=2 * n_dim, sorted_indices=False
    )
    y2_ref = gather_qmm_e8_cl1152(x_b8, gu_cl2, exp_b8, n_dim=2 * n_dim)
    mx.eval(y3_grp, y3_ref, y2_grp, y2_ref)
    assert argsort_calls == [], f"Unexpected CPU argsorts in grouped bypass: {argsort_calls}"
    assert np.array_equal(np.asarray(y3_grp.view(mx.uint16)), np.asarray(y3_ref.view(mx.uint16)))
    assert np.array_equal(np.asarray(y2_grp.view(mx.uint16)), np.asarray(y2_ref.view(mx.uint16)))

    adapter = FastE8SwitchGLUAdapter(
        E8ExpertProjection(gu_c3, gu_s3, bits=3, symmetric=True, backend="auto"),
        E8ExpertProjection(dn_c3, dn_s3, bits=3, symmetric=True, backend="auto"),
    )
    for b in (4, 8):
        xb = x_b8[:b]
        eb = exp_b8[:b]
        argsort_calls.clear()
        down_s, inv_s = adapter.forward_sorted(xb, eb)
        y_call = adapter(xb, eb)
        y_exact = adapter(xb, eb, exact=True)
        mx.eval(down_s, inv_s, y_call, y_exact)
        assert argsort_calls == [], f"Unexpected CPU argsorts in adapter B={b}: {argsort_calls}"
        assert down_s.shape == (b * top_k, 1, k_dim)
        assert inv_s.dtype == mx.uint32 and np.array_equal(np.asarray(inv_s), np.arange(b * top_k, dtype=np.uint32))
        y_from_sorted = down_s[inv_s].reshape(b, top_k, k_dim)
        mx.eval(y_from_sorted)
        assert np.array_equal(np.asarray(y_from_sorted.view(mx.uint16)), np.asarray(y_exact.view(mx.uint16)))
        assert np.array_equal(np.asarray(y_call.view(mx.uint16)), np.asarray(y_exact.view(mx.uint16)))

    # B) Mocked GPU Metal path: E=256, B=8..63 & E=128, B=8..31 MUST run 0 argsorts & 0 tile-builder calls!
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(e8_mod, "resolve_e8_grouped_backend", lambda _b, _dt: "simdgroup")

    def _forbid_tile_builder(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("e8_build_sorted_tiles must NOT be called on direct sparse bypass!")

    monkeypatch.setattr(e8_mod, "e8_build_sorted_tiles", _forbid_tile_builder)

    direct_3b_calls: list[int] = []
    direct_cl_calls: list[int] = []

    def _spy_qmm_e8(x_in: mx.array, codes_in: mx.array, _scales: mx.array, rhs_in: mx.array, **_kw: Any) -> mx.array:
        direct_3b_calls.append(int(rhs_in.size))
        return mx.zeros((*rhs_in.shape, int(codes_in.shape[1])), dtype=x_in.dtype)

    def _spy_qmm_cl(x_in: mx.array, _cl: mx.array, rhs_in: mx.array, *, n_dim: int, **_kw: Any) -> mx.array:
        direct_cl_calls.append(int(rhs_in.size))
        return mx.zeros((*rhs_in.shape, int(n_dim)), dtype=x_in.dtype)

    monkeypatch.setattr(e8_mod, "gather_qmm_e8", _spy_qmm_e8)
    monkeypatch.setattr(e8_mod, "gather_qmm_e8_cl1152", _spy_qmm_cl)

    for e_cnt, batches in ((256, (8, 16, 31, 32, 48, 63)), (128, (8, 12, 15, 16, 24, 31))):
        c3_e = mx.zeros((e_cnt, 64, 6), dtype=mx.uint32)
        s3_e = mx.ones((e_cnt, 64, 1), dtype=mx.float16)
        c2_e = mx.zeros((e_cnt, 64, 4), dtype=mx.uint32)
        s2_e = mx.ones((e_cnt, 64, 1), dtype=mx.float16)
        cl2_e = pack_e8_2b_cl1152_mx(c2_e, s2_e)
        ad_e = FastE8SwitchGLUAdapter(
            E8ExpertProjection(c3_e, s3_e, bits=3, symmetric=True, input_transform="none", backend="auto"),
            E8ExpertProjection(c3_e, s3_e, bits=3, symmetric=True, input_transform="none", backend="auto"),
        )
        for b in batches:
            x_in = mx.zeros((b, 64), dtype=mx.bfloat16)
            rhs_in = mx.zeros((b, 8), dtype=mx.uint32)
            argsort_calls.clear()
            direct_3b_calls.clear()
            direct_cl_calls.clear()

            y3 = gather_qmm_e8_grouped(x_in, c3_e, s3_e, None, rhs_in, bits=3, sorted_indices=False)
            ycl = gather_qmm_e8_cl1152_grouped(
                x_in, cl2_e, None, rhs_in, n_dim=64, sorted_indices=False
            )
            ds, inv = ad_e.forward_sorted(x_in, rhs_in)
            y_ad = ad_e(x_in, rhs_in)

            assert argsort_calls == [], f"Wasted argsorts on GPU bypass E={e_cnt}, B={b}: {argsort_calls}"
            assert y3.shape == (b, 8, 64) and ycl.shape == (b, 8, 64)
            assert ds.shape == (b * 8, 1, 64) and y_ad.shape == (b, 8, 64)
            assert inv.shape == (b * 8,) and inv.dtype == mx.uint32
            assert len(direct_3b_calls) >= 5  # 1 grouped + 2 forward_sorted + 2 __call__
            assert direct_cl_calls == [b * 8]


def test_sorted_path_still_sorts_when_avg_per_exp_reaches_grouped_regime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When avg_per_exp >= 2.0 on GPU, unsorted grouped calls DO sort and invoke tile builder."""
    real_argsort = mx.argsort
    argsort_calls: list[int] = []

    def _counting_argsort(arr: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        argsort_calls.append(int(arr.size))
        return real_argsort(arr, *args, **kwargs)

    monkeypatch.setattr(mx, "argsort", _counting_argsort)
    monkeypatch.setattr(e8_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(e8_mod, "resolve_e8_grouped_backend", lambda _b, _dt: "simdgroup")

    tile_calls: list[int] = []

    def _spy_tiles(rhs_flat: mx.array, *, num_experts: int, b_tile: int):
        tile_calls.append(int(b_tile))
        return mx.zeros((1, 3), dtype=mx.uint32), mx.ones((1,), dtype=mx.uint32), 1

    def _dummy_kernel(*_a: Any, **_kw: Any):
        def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], **_k: Any):
            return (mx.zeros(output_shapes[0], dtype=output_dtypes[0]),)
        return _run

    monkeypatch.setattr(e8_mod, "e8_build_sorted_tiles", _spy_tiles)
    monkeypatch.setattr(e8_mod, "_get_sparse_grouped_kernel", _dummy_kernel)
    monkeypatch.setattr(e8_mod, "_get_mma_grouped_kernel", _dummy_kernel)

    # E=128, B=32, top_k=8 -> m_tasks=256 -> avg_per_exp = 2.0 -> sparse b_tile=2 on simdgroup, 2 argsorts
    c3 = mx.zeros((128, 64, 6), dtype=mx.uint32)
    s3 = mx.ones((128, 64, 1), dtype=mx.float16)
    x = mx.zeros((32, 64), dtype=mx.bfloat16)
    rhs = mx.zeros((32, 8), dtype=mx.uint32)
    y = gather_qmm_e8_grouped(x, c3, s3, None, rhs, bits=3, sorted_indices=False)
    assert y.shape == (32, 8, 64)
    assert tile_calls == [2]
    assert argsort_calls == [256, 256]


# ---------------------------------------------------------------------------
# 4. Guarded Metal GPU Parity (`b_tile=4` with `cnt % 4 == 2` -> `t_len == 2u` fast path)
# ---------------------------------------------------------------------------


def test_e8_sparse_grouped_bt4_tlen2_fastpath_gpu() -> None:
    """Verify b_tile=4 sparse grouped GPU parity with edge_counts containing cnt % 4 == 2 (2 and 6)."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20261212)
    edge_counts = [1, 2, 3, 4, 5, 6, 7]  # cnt=2 & cnt=6 (4+2) exercise `if (t_len == 2u)` in b_tile=4
    e_dim, n_dim, k_dim = len(edge_counts), 133, 192
    rhs_list: list[int] = []
    for eid, cnt in enumerate(edge_counts):
        rhs_list.extend([eid] * cnt)
    m_tasks = len(rhs_list)

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.15).astype(np.float32)
        c3, s3 = quantize_e8_block(w_np, bits=3, symmetric=True, alpha_grid=(1.75,))
        c2_n, s2_n = quantize_e8_block(w_np, bits=2, symmetric=True, alpha_grid=(1.0,))
        cl2_n = pack_e8_2b_cl1152_mx(c2_n, s2_n)
        c2_w, s2_w = quantize_e8_block(w_np, bits=2, symmetric=True, compand_mode="wc1_c", alpha_grid=(0.95,))
        cl2_w = pack_e8_2b_cl1152_mx(c2_w, s2_w)

        rhs_sorted = mx.array(rhs_list, dtype=mx.uint32)
        lhs_exp = mx.array(rng.integers(0, 8, size=m_tasks, dtype=np.uint32), dtype=mx.uint32)
        x_bf = mx.array((rng.standard_normal((m_tasks, k_dim)) * 0.25).astype(np.float32), dtype=mx.bfloat16)
        mx.eval(c3, s3, c2_n, s2_n, cl2_n, c2_w, s2_w, cl2_w, rhs_sorted, lhs_exp, x_bf)

        codecs = [
            ("3b_none", 3, False, "none", (c3, s3)),
            ("2b_none", 2, False, "none", (c2_n, s2_n)),
            ("2b_wc1c", 2, False, "wc1_c", (c2_w, s2_w)),
            ("cl1152_none", 2, True, "none", (cl2_n,)),
            ("cl1152_wc1c", 2, True, "wc1_c", (cl2_w,)),
        ]
        for cname, bits, is_cl, cmode, w_args in codecs:
            for lhs_in in (None, lhs_exp):
                x_in = x_bf if lhs_in is None else x_bf[:8]
                if is_cl:
                    ref = gather_qmm_e8_cl1152(
                        x_in, w_args[0], rhs_sorted, n_dim=n_dim, symmetric=True, compand_mode=cmode, lhs_indices=lhs_in
                    )
                    got = gather_qmm_e8_cl1152_grouped(
                        x_in, w_args[0], lhs_in, rhs_sorted, n_dim=n_dim, symmetric=True,
                        compand_mode=cmode, sorted_indices=True, b_tile=4,
                    )
                else:
                    ref = gather_qmm_e8(
                        x_in, w_args[0], w_args[1], rhs_sorted, bits=bits, symmetric=True, compand_mode=cmode, lhs_indices=lhs_in
                    )
                    got = gather_qmm_e8_grouped(
                        x_in, w_args[0], w_args[1], lhs_in, rhs_sorted, bits=bits, symmetric=True,
                        compand_mode=cmode, sorted_indices=True, b_tile=4,
                    )
                mx.eval(ref, got)
                assert np.array_equal(
                    np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
                ), f"0-ULP mismatch for {cname} b_tile=4 lhs={lhs_in is not None}"
    finally:
        mx.set_default_device(prev)
