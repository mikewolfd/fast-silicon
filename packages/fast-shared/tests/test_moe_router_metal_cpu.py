"""Pure-CPU deterministic tests for `fast_shared.moe_router_metal` (`fs-n9uj`)."""

from __future__ import annotations

import re

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.moe_router_metal import (
    METAL_HEADER,
    moe_gate_logits_fp32,
    render_moe_gate_logits_fp32_source,
)


def test_moe_router_metal_source_invariants_cpu() -> None:
    """Verify dynamic (M, H, E), zero device pointer casts, reassociate(off), and barrier-safe tails."""
    assert "<metal_simdgroup_matrix>" in METAL_HEADER
    for with_bias in (False, True):
        src = render_moe_gate_logits_fp32_source(with_bias=with_bias)
        # Dynamic M, H, E (no 2048/256 hardcodes)
        assert "uint(x_shape[0])" in src
        assert "uint(gate_w_shape[1])" in src
        assert "uint(gate_w_shape[0])" in src
        assert "2048" not in src
        # Zero device/const-device pointer bindings or casts (safe for <= 4 KiB MLX constant promotion)
        assert not re.search(r"\b(?:const\s+)?device\b", src), f"Unexpected device pointer in source (bias={with_bias})"
        # Strict FP32 non-reassociation on final reduction (+ bias)
        assert "#pragma clang fp reassociate(off)" in src
        # Barrier safety: only TG-level row0 >= M early return; never early-return on e >= E
        returns = re.findall(r"if\s*\([^)]*\)\s*return\s*;", src)
        assert returns == ["if (row0 >= M) return;"], f"Unexpected early returns: {returns}"
        if with_bias:
            assert "float(bias[e0 + c])" in src
        else:
            assert "bias[" not in src


@pytest.mark.parametrize(
    ("h", "e", "x_dtype", "w_dtype", "with_bias"),
    [
        (64, 16, mx.bfloat16, mx.bfloat16, False),
        (96, 13, mx.float32, mx.bfloat16, False),
        (131, 32, mx.float32, mx.float32, True),  # non-multiple-of-64 tail + bias
        (73, 5, mx.float16, mx.float16, True),    # non-multiple-of-8 H and E + bias
    ],
)
def test_moe_gate_logits_fp32_cpu_fallback_batch_invariance_and_fp64_parity(
    h: int,
    e: int,
    x_dtype: mx.Dtype,
    w_dtype: mx.Dtype,
    with_bias: bool,
) -> None:
    """CPU fallback matches B=1 to 0.0 ULP across B=1,4,16, zero peers, 1D/2D/3D shapes, and FP64 truth."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(100 + h + e)
        x_np = rng.normal(0.0, 0.5, size=(16, h)).astype(np.float32)
        w_np = rng.normal(0.0, 0.1, size=(e, h)).astype(np.float32)
        x_mx = mx.array(x_np, dtype=x_dtype)
        w_mx = mx.array(w_np, dtype=w_dtype)
        b_mx = mx.array(rng.normal(0.0, 0.1, size=(e,)).astype(np.float32), dtype=w_dtype) if with_bias else None

        # Row-by-row B=1 reference
        b1_rows = []
        for i in range(16):
            li = moe_gate_logits_fp32(x_mx[i : i + 1], w_mx, bias=b_mx)
            mx.eval(li)
            assert li.dtype == mx.float32
            assert li.shape == (1, e)
            b1_rows.append(np.asarray(li[0]))
        l_b1 = np.stack(b1_rows, axis=0)

        # Batched B=4, B=16, 3D (2, 8, H), 1D (H,), and zero-valued peer rows -> 0.0 ULP bit-identical!
        for batch in (4, 16):
            lb = moe_gate_logits_fp32(x_mx[:batch], w_mx, bias=b_mx)
            mx.eval(lb)
            assert lb.dtype == mx.float32
            assert lb.shape == (batch, e)
            assert np.array_equal(np.asarray(lb).view(np.uint32), l_b1[:batch].view(np.uint32))

        l3d = moe_gate_logits_fp32(x_mx.reshape(2, 8, h), w_mx, bias=b_mx)
        mx.eval(l3d)
        assert l3d.shape == (2, 8, e)
        assert np.array_equal(np.asarray(l3d).reshape(16, e).view(np.uint32), l_b1.view(np.uint32))

        l1d = moe_gate_logits_fp32(x_mx[3], w_mx, bias=b_mx)
        mx.eval(l1d)
        assert l1d.shape == (e,)
        assert np.array_equal(np.asarray(l1d).view(np.uint32), l_b1[3].view(np.uint32))

        x_zero = mx.zeros_like(x_mx[:8])
        x_zero[0] = x_mx[0]
        x_zero[5] = x_mx[5]
        lz = moe_gate_logits_fp32(x_zero, w_mx, bias=b_mx)
        mx.eval(lz)
        for idx in (0, 5):
            assert np.array_equal(np.asarray(lz[idx]).view(np.uint32), l_b1[idx].view(np.uint32))

        # FP64 ground truth check
        ref64 = (
            np.asarray(x_mx.astype(mx.float32), dtype=np.float64)
            @ np.asarray(w_mx.astype(mx.float32), dtype=np.float64).T
        )
        if b_mx is not None:
            ref64 = ref64 + np.asarray(b_mx.astype(mx.float32), dtype=np.float64)
        assert float(np.max(np.abs(l_b1.astype(np.float64) - ref64))) < 1e-5
    finally:
        mx.set_default_device(prev_dev)


def test_moe_gate_logits_fp32_near_tie_zero_flips_and_validation_cpu() -> None:
    """Verify 0/64 flips on 1e-5 near-ties plus empty-dim and validation guards on CPU."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        h, e, top_k = 64, 16, 4
        rng = np.random.default_rng(77)
        w_np = np.zeros((e, h), dtype=np.float32)
        for i in range(top_k - 1):
            w_np[i, i] = 4.0
        shared = rng.normal(0.0, 0.05, size=(h,)).astype(np.float32)
        shared[: top_k + 2] = 0.0
        w_np[top_k - 1] = shared.copy()
        w_np[top_k] = shared.copy()
        w_np[top_k - 1, top_k - 1] = 1.0
        w_np[top_k, top_k] = 1.0
        w_mx = mx.array(w_np, dtype=mx.bfloat16)

        x_np = rng.normal(0.0, 0.25, size=(64, h)).astype(np.float32)
        x_np[:, : top_k - 1] = 1.0
        for r in range(64):
            x_np[r, top_k - 1] = 0.5 + (1e-5 if r % 2 == 0 else 0.0)
            x_np[r, top_k] = 0.5 + (0.0 if r % 2 == 0 else 1e-5)
        x_mx = mx.array(x_np, dtype=mx.float32)

        b1_sets = []
        for r in range(64):
            lr = moe_gate_logits_fp32(x_mx[r : r + 1], w_mx)
            mx.eval(lr)
            b1_sets.append(set(np.argsort(np.asarray(lr[0]))[-top_k:].tolist()))

        lb = moe_gate_logits_fp32(x_mx, w_mx)
        mx.eval(lb)
        lb_np = np.asarray(lb)
        flips = sum(1 for r in range(64) if set(np.argsort(lb_np[r])[-top_k:].tolist()) != b1_sets[r])
        assert flips == 0

        # Empty M=0 and H=0 edge cases
        out_m0 = moe_gate_logits_fp32(mx.zeros((0, h), dtype=mx.bfloat16), w_mx)
        mx.eval(out_m0)
        assert out_m0.shape == (0, e) and out_m0.dtype == mx.float32

        b_only = mx.array(np.arange(e, dtype=np.float32))
        out_h0 = moe_gate_logits_fp32(mx.zeros((2, 0), dtype=mx.float32), mx.zeros((e, 0), dtype=mx.float32), bias=b_only)
        mx.eval(out_h0)
        assert out_h0.shape == (2, e)
        np.testing.assert_array_equal(np.asarray(out_h0[0]), np.arange(e, dtype=np.float32))

        # Validation errors
        with pytest.raises(ValueError, match="Hidden dim mismatch"):
            moe_gate_logits_fp32(mx.zeros((2, h + 1), dtype=mx.float32), w_mx)
        with pytest.raises(ValueError, match="bias must have shape"):
            moe_gate_logits_fp32(mx.zeros((2, h), dtype=mx.float32), w_mx, bias=mx.zeros((e + 1,), dtype=mx.float32))
        with pytest.raises(TypeError, match="x.dtype"):
            moe_gate_logits_fp32(mx.zeros((2, h), dtype=mx.int32), w_mx)
    finally:
        mx.set_default_device(prev_dev)
