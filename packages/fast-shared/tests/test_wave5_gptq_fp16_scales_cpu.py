"""CPU unit tests for Wave-5 `fs-t5vl`: guarded FP16 group scales/biases in `gptq_mlx_packer`."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.gptq_mlx_packer import (
    FP16_SCALE_MAX_ABS,
    _round_act_dtype,
    _round_to_act_dtype,
    pack_gptq_layer,
    pack_q_int_u32,
    quantize_gptq_linear,
    unpack_q_int_u32,
)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("group_size", [32, 64])
def test_pack_unpack_u32_all_bits_exact_cpu(bits: int, group_size: int) -> None:
    """Bit-pack/unpack round-trips exactly for `bits in {2, 3, 4, 6, 8}`."""
    rng = np.random.default_rng(700 + bits * 13 + group_size)
    out_f, in_f = 16, 128
    maxq = (1 << bits) - 1
    q_int = rng.integers(0, maxq + 1, size=(out_f, in_f), dtype=np.uint32)
    packed = pack_q_int_u32(q_int, bits=bits)
    unpacked = unpack_q_int_u32(packed, bits=bits)
    assert np.array_equal(q_int, unpacked)


@pytest.mark.parametrize("bits", [3, 4, 6, 8])
@pytest.mark.parametrize("use_gptq", [False, True])
def test_pack_gptq_layer_fp16_zero_repack_err_and_dequant_dtype_cpu(bits: int, use_gptq: bool) -> None:
    """`pack_gptq_layer(..., scale_dtype='float16')` gives `repack_max_err == 0.0` vs `mx.dequantize` on 3/4/6/8-bit."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(5000 + bits * 17 + int(use_gptq))
        out_f, in_f = 24, 128
        w = rng.uniform(-1.5, 1.5, size=(out_f, in_f)).astype(np.float32)
        w[0, :64] = 0.25  # zero-span constant group
        x_cal = rng.normal(0.0, 1.0, size=(128, in_f)).astype(np.float32) if use_gptq else None

        ql, stats = pack_gptq_layer(w, x_cal, bits=bits, group_size=64, scale_dtype="float16")
        assert stats["repack_max_err"] == 0.0
        assert stats["scale_dtype"] == "float16"
        assert stats["scale_dtype_fallback"] is False
        assert ql.scales.dtype == mx.float16
        assert ql.biases.dtype == mx.float16

        # Native mx.dequantize with FP16 scales/biases emits float16 (zero silent FP32 upcast)
        deq_f16 = mx.dequantize(
            ql.weight,
            ql.scales,
            ql.biases,
            group_size=64,
            bits=bits,
            mode="affine",
        )
        deq_f32 = mx.dequantize(
            ql.weight,
            ql.scales.astype(mx.float32),
            ql.biases.astype(mx.float32),
            group_size=64,
            bits=bits,
            mode="affine",
            dtype=mx.float32,
        )
        mx.eval(deq_f16, deq_f32)
        assert deq_f16.dtype == mx.float16
        deq_np = np.asarray(deq_f32, dtype=np.float32)
        assert np.isfinite(deq_np).all()
        assert np.allclose(deq_np[0, :64], 0.25, atol=1e-3)

        # Verify "F16" and "fp16" aliases produce identical packed outputs
        ql_alias, st_alias = pack_gptq_layer(w, x_cal, bits=bits, group_size=64, scale_dtype="F16")
        assert st_alias["repack_max_err"] == 0.0
        assert ql_alias.scales.dtype == mx.float16
        assert np.array_equal(np.asarray(ql.weight), np.asarray(ql_alias.weight))
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("bits", [6, 8])
def test_pack_gptq_layer_fp16_beats_bf16_mse_on_6bit_and_8bit_cpu(bits: int) -> None:
    """FP16 scales (10-bit mantissa) achieve strictly lower MSE than BF16 (7-bit) on `bits in {6, 8}` in `[-1.5, 1.5]`."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(6800 + bits)
        out_f, in_f = 64, 256
        w = rng.uniform(-1.5, 1.5, size=(out_f, in_f)).astype(np.float32)
        x_cal = rng.normal(0.0, 1.0, size=(256, in_f)).astype(np.float32)

        # RTN comparison (embedding / PLE regime): strictly lower FP32-dequant MSE AND much lower runtime dequant MSE
        ql_bf16, st_bf16 = pack_gptq_layer(w, None, bits=bits, group_size=64, scale_dtype="bfloat16")
        ql_fp16, st_fp16 = pack_gptq_layer(w, None, bits=bits, group_size=64, scale_dtype="float16")
        assert st_bf16["repack_max_err"] == 0.0
        assert st_fp16["repack_max_err"] == 0.0
        assert ql_bf16.scales.dtype == mx.bfloat16
        assert ql_fp16.scales.dtype == mx.float16
        assert st_fp16["weight_mse"] < st_bf16["weight_mse"]

        # Runtime mx.dequantize (what nn.QuantizedEmbedding emits: float16 vs bfloat16)
        rt_bf16 = mx.dequantize(ql_bf16.weight, ql_bf16.scales, ql_bf16.biases, group_size=64, bits=bits, mode="affine")
        rt_fp16 = mx.dequantize(ql_fp16.weight, ql_fp16.scales, ql_fp16.biases, group_size=64, bits=bits, mode="affine")
        mx.eval(rt_bf16, rt_fp16)
        assert rt_bf16.dtype == mx.bfloat16 and rt_fp16.dtype == mx.float16
        rt_mse_bf16 = float(np.mean((np.asarray(rt_bf16.astype(mx.float32)) - w) ** 2))
        rt_mse_fp16 = float(np.mean((np.asarray(rt_fp16.astype(mx.float32)) - w) ** 2))
        assert rt_mse_fp16 < rt_mse_bf16 * (0.85 if bits == 8 else 0.99)

        # GPTQ comparison: check zero repack error AND lower runtime mx.dequantize output MSE
        ql_g_bf16, st_gptq_bf16 = pack_gptq_layer(w, x_cal, bits=bits, group_size=64, scale_dtype="bfloat16")
        ql_g_fp16, st_gptq_fp16 = pack_gptq_layer(w, x_cal, bits=bits, group_size=64, scale_dtype="float16")
        assert st_gptq_bf16["repack_max_err"] == 0.0
        assert st_gptq_fp16["repack_max_err"] == 0.0
        g_rt_bf16 = mx.dequantize(
            ql_g_bf16.weight, ql_g_bf16.scales, ql_g_bf16.biases, group_size=64, bits=bits, mode="affine"
        )
        g_rt_fp16 = mx.dequantize(
            ql_g_fp16.weight, ql_g_fp16.scales, ql_g_fp16.biases, group_size=64, bits=bits, mode="affine"
        )
        mx.eval(g_rt_bf16, g_rt_fp16)
        g_cal_bf16 = float(np.mean((x_cal @ (w - np.asarray(g_rt_bf16.astype(mx.float32))).T) ** 2))
        g_cal_fp16 = float(np.mean((x_cal @ (w - np.asarray(g_rt_fp16.astype(mx.float32))).T) ** 2))
        assert g_cal_fp16 < g_cal_bf16
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("bits", [3, 4, 6, 8])
def test_pack_gptq_layer_fp16_overflow_auto_fallback_to_bf16_cpu(bits: int) -> None:
    """`max(|w|) > 32768.0` automatically falls back from FP16 to BF16 with zero inf/nan and 0.0 repack error."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(9100 + bits)
        w = rng.uniform(-1.0, 1.0, size=(16, 128)).astype(np.float32)
        w[3, 77] = 50000.0  # > 32768.0 -> must trigger automatic BF16 fallback
        w[7, 12] = -45000.0

        ql, stats = pack_gptq_layer(w, None, bits=bits, group_size=64, scale_dtype="float16")
        assert stats["scale_dtype"] == "bfloat16"
        assert stats["scale_dtype_fallback"] is True
        assert stats["repack_max_err"] == 0.0
        assert ql.scales.dtype == mx.bfloat16
        assert ql.biases.dtype == mx.bfloat16

        deq = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=bits, mode="affine")
        mx.eval(deq)
        deq_np = np.asarray(deq.astype(mx.float32), dtype=np.float32)
        assert np.isfinite(deq_np).all()
        assert np.isfinite(np.asarray(ql.scales.astype(mx.float32))).all()
        assert np.isfinite(np.asarray(ql.biases.astype(mx.float32))).all()
    finally:
        mx.set_default_device(prev_dev)


def test_pack_gptq_layer_default_bf16_prevents_qmm_fp32_promotion_and_boundary_guard_cpu() -> None:
    """Default `scale_dtype='bfloat16'` keeps linear `qmm` outputs in `bfloat16`; exact `32768.0` boundary stays FP16."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        rng = np.random.default_rng(4242)
        w = rng.uniform(-1.0, 1.0, size=(16, 128)).astype(np.float32)
        x = mx.array(rng.normal(0.0, 0.2, size=(2, 128)).astype(np.float32), dtype=mx.bfloat16)

        # Default pack_gptq_layer and quantize_gptq_linear MUST stay bfloat16 (zero silent FP32 qmm upcast)
        ql_def, st_def = pack_gptq_layer(w, bits=4, group_size=64)
        ql_lin, st_lin = quantize_gptq_linear(w, np.asarray(x.astype(mx.float32)), bits=4, group_size=64)
        y_def = ql_def(x)
        y_lin = ql_lin(x)
        mx.eval(y_def, y_lin)
        assert st_def["scale_dtype"] == "bfloat16"
        assert st_lin["scale_dtype"] == "bfloat16"
        assert ql_def.scales.dtype == mx.bfloat16 and ql_lin.scales.dtype == mx.bfloat16
        assert y_def.dtype == mx.bfloat16 and y_lin.dtype == mx.bfloat16

        # Exact boundary max(|w|) == 32768.0 stays float16; 32768.5 falls back to bfloat16
        w_eq = w.copy()
        w_eq[0, 0] = FP16_SCALE_MAX_ABS
        ql_eq, st_eq = pack_gptq_layer(w_eq, bits=8, group_size=64, scale_dtype="float16")
        assert st_eq["scale_dtype"] == "float16"
        assert st_eq["scale_dtype_fallback"] is False
        assert ql_eq.scales.dtype == mx.float16
        assert st_eq["repack_max_err"] == 0.0

        w_gt = w.copy()
        w_gt[0, 0] = FP16_SCALE_MAX_ABS + 1.0
        ql_gt, st_gt = pack_gptq_layer(w_gt, bits=8, group_size=64, scale_dtype="float16")
        assert st_gt["scale_dtype"] == "bfloat16"
        assert st_gt["scale_dtype_fallback"] is True
        assert ql_gt.scales.dtype == mx.bfloat16

        # _round_act_dtype / _round_to_act_dtype accepts string scale_dtype
        vals = np.array([0.1234567, -1.3333334], dtype=np.float32)
        assert np.array_equal(_round_act_dtype(vals, "float16"), _round_to_act_dtype(vals, mx.float16))
        assert np.array_equal(_round_act_dtype(vals, "BF16"), _round_to_act_dtype(vals, mx.bfloat16))
        with pytest.raises(ValueError, match="Unsupported scale_dtype"):
            pack_gptq_layer(w, bits=4, group_size=64, scale_dtype="int8")
    finally:
        mx.set_default_device(prev_dev)
