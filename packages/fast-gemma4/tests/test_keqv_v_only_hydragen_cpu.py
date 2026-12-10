"""Strictly CPU-only MSL & routing regression tests for fs-6mte VarA_v3c_T8 TILE_T=8 v_sys & adaptive splits."""

from __future__ import annotations

import pytest

from fast_gemma4.kernels import (
    _build_keqv_v_only_v3c_source,
    _resolve_keqv_v_only_splits,
)


def test_resolve_keqv_v_only_splits_adaptive_cap() -> None:
    """Verify split-K cap engages only when rows*n_kv >= 64 (B=32 n_kv=2 or B=16 n_kv=4)."""
    # Low-batch / single-row keeps full split-K parallelism
    assert _resolve_keqv_v_only_splits(8, rows=1, n_kv=2) == 8
    assert _resolve_keqv_v_only_splits(32, rows=1, n_kv=2) == 32
    assert _resolve_keqv_v_only_splits(8, rows=8, n_kv=2) == 8
    assert _resolve_keqv_v_only_splits(8, rows=16, n_kv=2) == 8
    assert _resolve_keqv_v_only_splits(1, rows=1, n_kv=2) == 1

    # High-batch B=32 (n_kv=2) or B=16 (n_kv=4) caps splits at 4 to cut o_part scratch 2x
    assert _resolve_keqv_v_only_splits(8, rows=32, n_kv=2) == 4
    assert _resolve_keqv_v_only_splits(16, rows=32, n_kv=2) == 4
    assert _resolve_keqv_v_only_splits(8, rows=16, n_kv=4) == 4
    # Smaller requested split counts are never inflated
    assert _resolve_keqv_v_only_splits(1, rows=32, n_kv=2) == 1
    assert _resolve_keqv_v_only_splits(2, rows=32, n_kv=2) == 2
    assert _resolve_keqv_v_only_splits(4, rows=32, n_kv=2) == 4


@pytest.mark.parametrize("kv_i8", [False, True])
@pytest.mark.parametrize("single_pass", [False, True])
@pytest.mark.parametrize("override_n_splits", [0, 4])
def test_keqv_v3c_t8_sys_tiling_and_hoist_msl_invariants(
    kv_i8: bool,
    single_pass: bool,
    override_n_splits: int,
) -> None:
    """Audit VarA_v3c_T8 MSL for TILE_T=8 TG-staged v_sys, hoisted w_kn/inv_freq, and tail barrier."""
    src, gqa = _build_keqv_v_only_v3c_source(
        head_dim=512,
        n_q=16,
        n_kv=2,
        rotary_dims=128,
        kv_i8=kv_i8,
        single_pass=single_pass,
        override_n_splits=override_n_splits,
    )
    assert gqa == 8
    # Old untiled v_sys per-SG loop MUST be gone
    assert "float4 vv_r[DV];" not in src
    # Cooperative TILE_T=8 v_sys staging present
    assert "for (; t0 + TILE_T <= sys_end; t0 += TILE_T)" in src
    assert "int n_tile = sys_end - t0;" in src
    # Hoisted loop-invariant inv_freq & rotary w_kn loaded once before loops
    assert src.count("*(const device float4*)(inv_freq + lane * 4)") == 1
    assert src.count("float4 w0_rot") == 1
    assert src.count("float4 w2_rot") == 1
    # Safe first-tile a_w guard present in both sys & doc loops
    assert "(l > 0.0f) ? metal::fast::exp(m - nm) : 0.0f" in src
    # Mandatory barrier after v_sys tail before v_doc reuses tg_v/tg_k0/tg_k2
    sys_tail_idx = src.index("int n_tile = sys_end - t0;")
    doc_idx = src.index("int doc_lo = max(s0, L_sys);")
    assert src.count("threadgroup_barrier(mem_flags::mem_threadgroup);", sys_tail_idx, doc_idx) >= 2

    if override_n_splits > 0:
        assert f"constexpr int n_splits = {override_n_splits};" in src
        assert "int n_splits = meta[4];" not in src
    else:
        assert "int n_splits = meta[4];" in src
