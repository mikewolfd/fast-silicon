"""MSL, routing, and guarded GPU parity regression tests for fs-6mte VarA_v3c_T8 TILE_T=8 v_sys & adaptive splits."""

from __future__ import annotations

import os

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4.kernels import (
    _build_keqv_v_only_v3c_source,
    _resolve_keqv_v_only_splits,
    mqa8_sdpa_prefix_ragged_slot,
    mqa_sdpa_keqv_v_only_slot,
    reconstruct_k_from_v_norm,
    scatter_kv_i8_slot_precomputed,
    scatter_kv_slot_precomputed,
    scatter_v_only_i8_slot_precomputed,
    scatter_v_only_slot_precomputed,
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    return (not _cpu_only_requested()) and mx.metal.is_available()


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


@pytest.mark.parametrize("kv_i8", [False, True])
def test_mqa_sdpa_keqv_v_only_slot_high_batch_adaptive_splits_and_meta_immutability_gpu(
    kv_i8: bool,
) -> None:
    """GPU parity for B=32, n_kv=2, n_splits=8 (rows*n_kv=64 -> adaptive eff_splits=4) + meta immutability."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20261213 + int(kv_i8))
    B, n_q, n_kv, D = 32, 16, 2, 512
    l_sys, l_doc, cap, n_splits = 23, 29, 64, 8  # non-multiples of TILE_T=8; rows*n_kv=64 -> eff_splits=4
    assert _resolve_keqv_v_only_splits(n_splits, rows=B, n_kv=n_kv) == 4

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        inv_freq = mx.array(
            np.concatenate(
                [1.0 / (1_000_000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0)), np.zeros(192)],
                axis=0,
            ).astype(np.float32)
        )
        w_kn = mx.array((0.4 + rng.uniform(0.0, 2.5, size=(D,))).astype(np.float32), dtype=mx.bfloat16)
        v_sys = mx.array(rng.standard_normal((l_sys, n_kv, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
        k_sys = reconstruct_k_from_v_norm(
            v_sys.transpose(1, 0, 2)[None], w_kn, inv_freq, pos_start=0, rotary_dims=128
        )[0].transpose(1, 0, 2)

        v_raw = mx.array(rng.standard_normal((B, l_doc, n_kv, D)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
        k_raw = reconstruct_k_from_v_norm(
            v_raw.transpose(0, 2, 1, 3), w_kn, inv_freq, pos_start=l_sys, rotary_dims=128
        ).transpose(0, 2, 1, 3)

        slot_idx = mx.array(rng.permutation(B).astype(np.int32), dtype=mx.int32)
        pos = mx.broadcast_to(mx.arange(l_doc, dtype=mx.int32)[None, :], (B, l_doc))
        if kv_i8:
            k_doc = mx.zeros((B, cap, n_kv, D), dtype=mx.int8)
            k_s_doc = mx.ones((B, cap, n_kv), dtype=mx.float16)
            v_doc_2b = mx.zeros((B, cap, n_kv, D), dtype=mx.int8)
            v_s_doc_2b = mx.ones((B, cap, n_kv), dtype=mx.float16)
            v_doc_1b = mx.zeros((B, cap, n_kv, D), dtype=mx.int8)
            v_s_doc_1b = mx.ones((B, cap, n_kv), dtype=mx.float16)
            scatter_kv_i8_slot_precomputed(k_doc, k_s_doc, v_doc_2b, v_s_doc_2b, k_raw, v_raw, slot_idx, pos)
            scatter_v_only_i8_slot_precomputed(v_doc_1b, v_s_doc_1b, v_raw, slot_idx, pos)
        else:
            k_doc = mx.zeros((B, cap, n_kv, D), dtype=mx.bfloat16)
            v_doc_2b = mx.zeros((B, cap, n_kv, D), dtype=mx.bfloat16)
            v_doc_1b = mx.zeros((B, cap, n_kv, D), dtype=mx.bfloat16)
            k_s_doc = v_s_doc_2b = v_s_doc_1b = None
            scatter_kv_slot_precomputed(k_doc, v_doc_2b, k_raw, v_raw, slot_idx, pos)
            scatter_v_only_slot_precomputed(v_doc_1b, v_raw, slot_idx, pos)

        q = mx.array(rng.standard_normal((B, 1, n_q, D)).astype(np.float32) * 0.3, dtype=mx.bfloat16)
        off_b = mx.array([l_sys + l_doc - 1] * B, dtype=mx.int32)
        meta = mx.array([l_sys, cap, 0, 0, n_splits, -1], dtype=mx.int32)
        mx.eval(inv_freq, w_kn, v_sys, k_sys, k_doc, v_doc_2b, v_doc_1b, q, off_b, slot_idx, meta)
        if kv_i8:
            assert k_s_doc is not None and v_s_doc_2b is not None and v_s_doc_1b is not None
            mx.eval(k_s_doc, v_s_doc_2b, v_s_doc_1b)

        meta_before = np.array(meta, copy=True)

        out_stock = mqa8_sdpa_prefix_ragged_slot(
            q, k_sys, v_sys, k_doc, v_doc_2b, off_b, slot_idx, n_splits, meta,
            k_s_doc=k_s_doc, v_s_doc=v_s_doc_2b, vec4_reduce=True,
        )
        out_vonly = mqa_sdpa_keqv_v_only_slot(
            q, v_sys, v_doc_1b, w_kn, inv_freq, off_b, slot_idx, n_splits, meta,
            v_s_doc=v_s_doc_1b, rotary_dims=128, vec4_reduce=True,
        )
        mx.eval(out_stock, out_vonly, meta)

        # Caller's meta buffer must remain strictly immutable (meta[4] == 8 untouched!)
        assert np.array_equal(np.asarray(meta), meta_before)
        assert int(np.asarray(meta)[4]) == n_splits
        assert out_vonly.shape == (B, 1, n_q * D) and out_vonly.dtype == mx.bfloat16

        a = np.asarray(out_stock.astype(mx.float32)).ravel()
        b_out = np.asarray(out_vonly.astype(mx.float32)).ravel()
        cos = float(np.dot(a, b_out) / (np.linalg.norm(a) * np.linalg.norm(b_out) + 1e-12))
        min_cos = 0.9995 if kv_i8 else 0.99995
        assert cos >= min_cos, f"B=32 adaptive-splits parity fail kv_i8={kv_i8}: cos={cos}"
    finally:
        mx.set_default_device(prev)
