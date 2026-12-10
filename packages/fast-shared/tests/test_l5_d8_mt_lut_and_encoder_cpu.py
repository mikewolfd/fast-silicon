"""Pure-CPU (+ guarded GPU parity) tests for `fs-6l9l`:
  1. Metal GPU `Q_D8` encoder (`quantize_l5_d8_g128_metal` & `quantize_l5_d8_layer_weights`)
     MSL audit, CPU fallback parity, chunking, and fail-closed validation.
  2. Fail-closed `backend='nax'` guard (never silently falls back to Apple9 `simdgroup_matrix`)
     plus `0-D` / `K`-dim / `bpw` / `dense_bm` validation.
  3. Zero-spill `M=2..4` `4.25/8.50 KiB` 15-bit integer MT-LUT MSL safety guards (bitwise NaN,
     `1e-34f` tiny-normal, `m_fin` non-finite, zero `const device`, 64-bit `size_t`) and
     `DEFAULT_L5_D8_TILED_MIN_TOKENS == 5` routing (including `l5_io` `tiled_min_tokens=2`).
  4. All-3 CLI (`fast-qwen3`, `fast-qwen4`, `fast-gemma4`) `--l5-codec` parser & dispatch wiring.
"""

from __future__ import annotations

from collections.abc import Iterator
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.l5_d8 as d8
from fast_shared.l5_d8 import (
    DEFAULT_L5_D8_TILED_MIN_TOKENS,
    L5_BOX_CODEC_G64,
    L5_D8_CODEC_3BPW,
    L5_D8_CODEC_4BPW,
    L5D8Linear,
    dequantize_l5_d8_g128_np,
    l5_d8_qmm,
    quantize_l5_d8_g128_metal,
    quantize_l5_d8_g128_np,
    quantize_l5_d8_layer_weights,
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


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30))


# ---------------------------------------------------------------------------
# 1. Part A1: Metal Q_D8 Encoder MSL Audit, CPU Fallback & Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("encoder_mode", ["fast", "exact"])
@pytest.mark.parametrize("fwht_mode", ["none", "fwht64", "fwht128"])
@pytest.mark.parametrize("enable_coarse_bit", [True, False])
def test_l5_d8_encoder_msl_guards_and_zero_const_device(
    bpw: int,
    encoder_mode: str,
    fwht_mode: str,
    enable_coarse_bit: bool,
) -> None:
    hdr = d8._build_d8_enc_header()
    src, tag = d8._build_l5_d8_enc_source(
        bpw=bpw,
        encoder_mode=encoder_mode,
        fwht_mode=fwht_mode,
        enable_coarse_bit=enable_coarse_bit,
    )
    assert tag.startswith(f"l5_d8_enc_{bpw}bpw_{encoder_mode}_{fwht_mode}_")
    assert "const device" not in hdr
    assert "const device" not in src
    assert "d8_minkowski_gauge_simd" in hdr and "d8_minkowski_gauge_simd" in src
    assert "SUBGAIN4_LUT[32]" in hdr
    assert "c_mask_to_rm_msg" in hdr and "c_mask_to_rm_msg" in src
    # Unbounded L_5 CVP (never box-clamped like l5_box_g64; float clamp only on sub-gain log2 ratio)
    assert "clamp(metal::rint(u" not in src
    assert "int(clamp(metal::rint(log2_r * step_inv), -8.0f, 7.0f))" in src
    assert "(size_t)g * 128u" in src
    assert f"(size_t)g * {d8.L5_D8_WORDS_PER_G128[bpw]}u" in src
    assert "(size_t)g * 4u" in src
    if fwht_mode == "fwht64":
        assert "fwht64_simd_inreg(w0, w1, lane);" in src
        assert "fwht64_simd_inreg(w2, w3, lane);" in src
    elif fwht_mode == "fwht128":
        assert "INV_SQRT2" in src
    else:
        assert "fwht64_simd_inreg" not in src
    assert ("coarse < 2u" if enable_coarse_bit else "coarse < 1u") in src


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("input_transform", ["fwht64", "fwht128", "none"])
def test_quantize_l5_d8_g128_metal_cpu_fallback_and_validation(
    bpw: int,
    input_transform: str,
) -> None:
    rng = np.random.default_rng(100 + bpw * 17 + len(input_transform))
    w_np = (rng.standard_normal((8, 256)) * 0.05).astype(np.float32)
    w_mx = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32

    fused_m, st_m = quantize_l5_d8_g128_metal(
        w_mx, bpw=bpw, input_transform=input_transform, return_stats=True
    )
    fused_l, st_l = quantize_l5_d8_layer_weights(
        w_mx, bpw=bpw, input_transform=input_transform, return_stats=True
    )
    fw_blk = 64 if input_transform == "fwht64" else (128 if input_transform == "fwht128" else 0)
    ref_np = quantize_l5_d8_g128_np(w_np, bpw=bpw, fwht_block=fw_blk)
    mx.eval(fused_m, fused_l)  # guard: allow-eval

    assert np.array_equal(np.asarray(fused_m), ref_np)
    assert np.array_equal(np.asarray(fused_l), ref_np)
    assert abs(st_m.sqnr_db - st_l.sqnr_db) <= 1e-6
    assert st_m.codec == d8.l5_d8_codec_for_bpw(bpw)

    # Empty N=0 rows
    empty, st_e = quantize_l5_d8_g128_metal(
        mx.zeros((0, 256), dtype=mx.bfloat16), bpw=bpw, return_stats=True
    )
    assert empty.shape == (0, 2 * d8.L5_D8_WORDS_PER_G128[bpw])
    assert st_e.sqnr_db == 0.0

    # Fail-closed validation guards
    with pytest.raises(ValueError, match="2D"):
        quantize_l5_d8_g128_metal(mx.array(1.0, dtype=mx.bfloat16), bpw=bpw)
    with pytest.raises(ValueError, match="2D"):
        quantize_l5_d8_g128_metal(mx.zeros((256,), dtype=mx.bfloat16), bpw=bpw)
    with pytest.raises(ValueError, match="divisible by 128"):
        quantize_l5_d8_g128_metal(mx.zeros((2, 704), dtype=mx.bfloat16), bpw=bpw)
    with pytest.raises(ValueError, match="encoder_mode"):
        quantize_l5_d8_g128_metal(w_mx, bpw=bpw, encoder_mode="bogus")
    with pytest.raises(ValueError, match="non-empty"):
        quantize_l5_d8_g128_metal(w_mx, bpw=bpw, schedule=())
    with pytest.raises(ValueError, match="positive"):
        quantize_l5_d8_g128_metal(w_mx, bpw=bpw, schedule=((-1.0, 0.9),))
    with pytest.raises(ValueError, match="bpw"):
        quantize_l5_d8_g128_metal(w_mx, bpw=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="chunk_rows"):
        quantize_l5_d8_g128_metal(w_mx, bpw=bpw, chunk_rows=True)  # type: ignore[arg-type]
    for bad_rht in (0, -128, True):
        with pytest.raises(ValueError, match="rht_block_size"):
            quantize_l5_d8_g128_metal(w_mx, bpw=bpw, input_transform="rht4096", rht_block_size=bad_rht)  # type: ignore[arg-type]


def test_l5_d8_cpu_only_env_and_rht_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """FAST_SILICON_CPU_ONLY=1 must force _metal_active()==False and avoid Metal even on GPU device."""
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    monkeypatch.setattr(d8, "_METAL_AVAILABLE", True)
    monkeypatch.setattr(d8.mx, "default_device", lambda: d8.mx.gpu)
    assert d8._cpu_only_env() is True
    assert d8._metal_active() is False

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Metal path must not be invoked when FAST_SILICON_CPU_ONLY=1")

    def _forbid_hw_probe(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Hardware/Metal probe must not run under FAST_SILICON_CPU_ONLY=1 for backend='auto'")

    import fast_shared.hw_check as hw_check

    monkeypatch.setattr(d8, "_quantize_l5_d8_gpu_chunk", _forbid)
    monkeypatch.setattr(d8, "_run_l5_d8_mt_lut", _forbid)
    monkeypatch.setattr(d8, "_run_l5_d8_nax", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_lut_qmv_kernel", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_mma_kernel", _forbid)
    monkeypatch.setattr(d8, "_is_apple10_nax", _forbid_hw_probe)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", _forbid_hw_probe)
    monkeypatch.setattr(hw_check, "probe_host_hardware", _forbid_hw_probe)
    import fast_shared.l5_metal as l5_metal

    monkeypatch.setattr(l5_metal, "rht4096_metal", _forbid)

    rng = np.random.default_rng(20261218)
    w_mx = mx.array((rng.standard_normal((4, 256)) * 0.05).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
    fused, st = quantize_l5_d8_layer_weights(
        w_mx,
        bpw=4,
        input_transform="rht4096",
        rht_block_size=128,
        return_stats=True,
    )
    mx.eval(fused)  # guard: allow-eval
    assert fused.shape == (4, 32)
    assert st.sqnr_db > 18.0

    x_mx = mx.array((rng.standard_normal((3, 256)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    y_cpu = l5_d8_qmm(x_mx, fused, bpw=4)
    mx.eval(y_cpu)  # guard: allow-eval
    assert y_cpu.shape == (3, 4)

    # Also verify L5D8Linear with rht4096 + fwht128 never touches Metal under FAST_SILICON_CPU_ONLY=1
    lin = L5D8Linear(fused, bpw=4, input_transform="rht4096", rht_block_size=128)
    y_lin = lin(x_mx)
    mx.eval(y_lin)  # guard: allow-eval
    assert y_lin.shape == (3, 4)


def test_l5_d8_qmm_empty_n_dim_zero_no_metal_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty N==0 weights must return empty output without dispatching grid=(0, ...) to Metal."""
    monkeypatch.setattr(d8, "_metal_active", lambda: True)

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Kernel must not be dispatched when N == 0")

    monkeypatch.setattr(d8, "_run_l5_d8_mt_lut", _forbid)
    monkeypatch.setattr(d8, "_run_l5_d8_nax", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_lut_qmv_kernel", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_f32_qmv_kernel", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_mma_kernel", _forbid)

    for bpw in (3, 4):
        wpg = d8.L5_D8_WORDS_PER_G128[bpw]
        f_empty = mx.zeros((0, wpg), dtype=mx.uint32)
        for x_shape in ((128,), (1, 128), (3, 128), (2, 4, 128)):
            for dt in (mx.bfloat16, mx.float16, mx.float32):
                x = mx.zeros(x_shape, dtype=dt)
                y = l5_d8_qmm(x, f_empty, bpw=bpw)
                assert y.shape == (*x_shape[:-1], 0)
                assert y.dtype == dt


def test_l5_d8_linear_validation_and_params_cache_cap() -> None:
    fused = mx.zeros((4, 16), dtype=mx.uint32)
    with pytest.raises(ValueError, match="tiled_min_tokens"):
        L5D8Linear(fused, bpw=4, tiled_min_tokens=True)  # type: ignore[arg-type]
    for bad_rht in (0, -64, True):
        with pytest.raises(ValueError, match="rht_block_size"):
            L5D8Linear(fused, bpw=4, input_transform="rht4096", rht_block_size=bad_rht)  # type: ignore[arg-type]

    # Verify _PARAMS_CACHE is bounded at 512 entries
    saved = dict(d8._PARAMS_CACHE)
    try:
        d8._PARAMS_CACHE.clear()
        for idx in range(530):
            _ = d8._get_u32_params(idx, 128, 1)
        assert len(d8._PARAMS_CACHE) == 512
    finally:
        d8._PARAMS_CACHE.clear()
        d8._PARAMS_CACHE.update(saved)


def test_quantize_l5_d8_g128_metal_gpu_chunking_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d8, "_metal_active", lambda: True)
    seen_chunks: list[tuple[int, int]] = []

    def _fake_chunk(w_2d: Any, *, bpw: int, **_kw: Any):
        nr, kd = int(w_2d.shape[0]), int(w_2d.shape[1])
        seen_chunks.append((nr, kd))
        ng = nr * (kd // 128)
        wpg = d8.L5_D8_WORDS_PER_G128[bpw]
        return mx.zeros((nr, (kd // 128) * wpg), dtype=mx.uint32), float(ng * 10.0), float(ng * 0.1), float(ng * 0.25), float(ng * 0.5), ng

    monkeypatch.setattr(d8, "_quantize_l5_d8_gpu_chunk", _fake_chunk)
    fused, st = quantize_l5_d8_g128_metal(
        mx.zeros((10, 256), dtype=mx.bfloat16), bpw=4, chunk_rows=4, return_stats=True
    )
    assert seen_chunks == [(4, 256), (4, 256), (2, 256)]
    assert fused.shape == (10, 32)
    assert abs(st.sqnr_db - 20.0) < 1e-6
    assert abs(st.wrap_rate - 0.25) < 1e-6
    assert abs(st.coarse_frac - 0.5) < 1e-6


# ---------------------------------------------------------------------------
# 2. Part A2: Fail-Closed `backend='nax'` & `0-D` / Shape / `dense_bm` Guards
# ---------------------------------------------------------------------------


def test_l5_d8_fail_closed_nax_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fused = mx.zeros((8, 16), dtype=mx.uint32)
    x_m1 = mx.zeros((1, 128), dtype=mx.bfloat16)
    x_m4 = mx.zeros((4, 128), dtype=mx.bfloat16)
    x_m16 = mx.zeros((16, 128), dtype=mx.bfloat16)

    # Non-Apple10 host: backend='nax' MUST raise RuntimeError across all M & dtypes (never silent fallback!)
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: False)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: False)
    for x_in in (x_m1, x_m4, x_m16, mx.zeros((4, 128), dtype=mx.float16)):
        with pytest.raises(RuntimeError, match="Apple10 NAX"):
            l5_d8_qmm(x_in, fused, bpw=4, backend="nax")

    # On mocked Apple10 host (with CPU device forced by fixture): backend='nax' resolves cleanly
    # and respects the CPU fallback path without raising RuntimeError.
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: True)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: True)
    y_nax_cpu = l5_d8_qmm(x_m16, fused, bpw=4, backend="nax")
    assert y_nax_cpu.shape == (16, 8)

    # 0-D, K-mismatch, bpw, dense_bm, tiled_min_tokens, backend fail-closed guards
    with pytest.raises(ValueError, match="at least 1 dim"):
        l5_d8_qmm(mx.array(1.0, dtype=mx.bfloat16), fused, bpw=4)
    with pytest.raises(ValueError, match="!= weight K=128"):
        l5_d8_qmm(mx.zeros((2, 256), dtype=mx.bfloat16), fused, bpw=4)
    with pytest.raises(ValueError, match="bpw"):
        l5_d8_qmm(x_m1, fused, bpw=2)
    with pytest.raises(ValueError, match="bpw"):
        l5_d8_qmm(x_m1, fused, bpw=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dense_bm"):
        l5_d8_qmm(x_m4, fused, bpw=4, dense_bm=8)
    with pytest.raises(ValueError, match="dense_bm"):
        l5_d8_qmm(x_m4, fused, bpw=4, dense_bm=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tiled_min_tokens"):
        l5_d8_qmm(x_m4, fused, bpw=4, tiled_min_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported backend"):
        l5_d8_qmm(x_m4, fused, bpw=4, backend="bogus")


# ---------------------------------------------------------------------------
# 3. Part B: Zero-Spill M=2..4 MT-LUT MSL Guards & Dispatch Routing
# ---------------------------------------------------------------------------


def test_l5_d8_default_tiled_min_tokens_and_mt_lut_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_L5_D8_TILED_MIN_TOKENS == 5

    monkeypatch.setattr(d8, "_metal_active", lambda: True)
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: False)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: False)
    dispatched: list[tuple[str, Any]] = []

    def _spy_mt_lut(x_2d: Any, _f: Any, *, bpw: int, n_dim: int, m_rows: int, **_kw: Any) -> Any:
        dispatched.append(("mt_lut", (bpw, m_rows)))
        return mx.zeros((m_rows, n_dim), dtype=x_2d.dtype)

    def _make_kern_spy(tag: str):
        def _getter(*args: Any, **kwargs: Any):
            dispatched.append((tag, (args, kwargs)))

            def _run(*, output_shapes: list[tuple[int, ...]], output_dtypes: list[Any], **_k: Any):
                return (mx.zeros(output_shapes[0], dtype=output_dtypes[0]),)

            return _run

        return _getter

    monkeypatch.setattr(d8, "_run_l5_d8_mt_lut", _spy_mt_lut)
    monkeypatch.setattr(d8, "_get_l5_d8_lut_qmv_kernel", _make_kern_spy("lut_qmv"))
    monkeypatch.setattr(d8, "_get_l5_d8_f32_qmv_kernel", _make_kern_spy("f32_qmv"))
    monkeypatch.setattr(d8, "_get_l5_d8_mma_kernel", _make_kern_spy("mma"))

    f4 = mx.zeros((64, 16), dtype=mx.uint32)
    f3 = mx.zeros((64, 12), dtype=mx.uint32)

    # M=1 BF16/FP16 -> M=1 LUT QMV (untouched)
    for dt in (mx.bfloat16, mx.float16):
        dispatched.clear()
        y = l5_d8_qmm(mx.zeros((1, 128), dtype=dt), f4, bpw=4)
        assert y.shape == (1, 64)
        assert dispatched == [("lut_qmv", ((4,), {"multi_row": False}))]

    # M in {2, 3, 4} BF16/FP16 -> MT-LUT across 3bpw & 4bpw, EVEN with legacy tiled_min_tokens=2 from l5_io!
    for bpw, f_w in ((3, f3), (4, f4)):
        for dt in (mx.bfloat16, mx.float16):
            for m_r in (2, 3, 4):
                for tmin in (2, 5):
                    dispatched.clear()
                    y = l5_d8_qmm(mx.zeros((m_r, 128), dtype=dt), f_w, bpw=bpw, tiled_min_tokens=tmin)
                    assert y.shape == (m_r, 64)
                    assert dispatched == [("mt_lut", (bpw, m_r))]

    # M in {2, 3, 4} FP32 -> exact FP32 QMV (never 15-bit LUT)
    dispatched.clear()
    y_f32 = l5_d8_qmm(mx.zeros((3, 128), dtype=mx.float32), f4, bpw=4)  # guard: allow-fp32
    assert y_f32.shape == (3, 64)
    assert dispatched[0][0] == "f32_qmv"

    # Explicit dense_bm=16 forces MMA at M=2..4 (paired ABBA seam)
    dispatched.clear()
    y_bm16 = l5_d8_qmm(mx.zeros((3, 128), dtype=mx.bfloat16), f4, bpw=4, dense_bm=16)
    assert y_bm16.shape == (3, 64)
    assert dispatched[0][0] == "mma" and dispatched[0][1][0][:2] == (4, 16)

    # Explicit backend='qmv' forces per-row QMV at M=2..4
    dispatched.clear()
    y_qmv = l5_d8_qmm(mx.zeros((3, 128), dtype=mx.bfloat16), f4, bpw=4, backend="qmv")
    assert y_qmv.shape == (3, 64)
    assert dispatched == [("lut_qmv", ((4,), {"multi_row": True}))]

    # M=5 & M=16 -> BM=16 MMA; M=17 -> BM=32 MMA (untouched)
    for m_r, exp_bm in ((5, 16), (16, 16), (17, 32)):
        dispatched.clear()
        y_m = l5_d8_qmm(mx.zeros((m_r, 128), dtype=mx.bfloat16), f4, bpw=4)
        assert y_m.shape == (m_r, 64)
        assert dispatched[0][0] == "mma" and dispatched[0][1][0][:2] == (4, exp_bm)


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("bm", [2, 3, 4])
def test_l5_d8_mt_lut_and_m1_lut_msl_safety_guards(bpw: int, bm: int) -> None:
    hdr = d8._build_lut_qmv_header()
    assert "inline uint d8_is_nan4(float4 xv)" in hdr
    assert "fill_lut16_i16_strided" in hdr
    assert "fill_lut16_i16_strided_half" not in hdr
    assert f"dot_d8_32d_{bpw}bpw_lut_int{bm}" in hdr
    # No signed negative left-shift UB in MT-LUT int{2,3,4} dot helpers
    assert "dot_mask_lut16_i16_int2(b_mask,  t) * 2" in hdr
    assert "dot_mask_lut16_i16_int4(w_s,     t) * 16" in hdr
    assert "dflip * 32" in hdr
    assert "dflip * 16" in hdr
    assert "(dflip << " not in hdr

    # Encoder MSL hardening: float clamp before int cast & no divergent simd_min
    enc_src, _ = d8._build_l5_d8_enc_source(
        bpw=bpw, encoder_mode="fast", fwht_mode="fwht64", enable_coarse_bit=True
    )
    assert "int(clamp(metal::rint(log2_r * step_inv), -8.0f, 7.0f))" in enc_src
    assert "h == 0u && l1 == 0u && l2 == 0u" not in enc_src

    # M=1 LUT QMV also carries bitwise NaN + 1e-34f + m_fin guards
    m1_py_src = inspect.getsource(d8._get_l5_d8_lut_qmv_kernel)
    assert "d8_is_nan4(xv)" in m1_py_src
    assert "m >= 1.0e-34f" in m1_py_src
    assert "0x7FC00000u" in m1_py_src
    assert "float4 qv = m_valid ? xv : float4(0.0f);" in m1_py_src

    src, kname = d8._build_l5_d8_mt_lut_source(bpw, bm)
    assert kname == f"l5_d8_{bpw}bpw_mt_lut_bm{bm}"
    assert "const device" not in src
    assert "d8_is_nan4(xv)" in src
    assert "m >= 1.0e-34f" in src
    assert "(as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u" in src
    assert "0x7FC00000u" in src
    assert "float4 qv = m_valid ? xv : float4(0.0f);" in src
    assert "(size_t)" in src
    if bm == 2:
        assert "threadgroup short2 tg_lut[4 * 264];" in src
        assert "threadgroup float tg_hscale[8 * 2];" in src
        assert src.count("threadgroup_barrier") == 2
    else:
        assert "threadgroup short4 tg_lut[2][2 * 264];" in src
        assert "threadgroup float tg_hscale[2][4 * 4];" in src
        assert src.count("threadgroup_barrier") == 1

    # Fail-closed bm / bpw validation
    for bad_bm in (0, 1, 5, True):
        with pytest.raises(ValueError, match="Unsupported bm"):
            d8._build_l5_d8_mt_lut_source(bpw, bad_bm)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Part A3: All-3 CLI `--l5-codec` Wiring & Pure-CPU Packager Isolation
# ---------------------------------------------------------------------------


def test_all_three_clis_l5_codec_parser_and_pack_lattice_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import fast_gemma4.cli as g4_cli
    import fast_qwen3.cli as q3_cli
    import fast_qwen4.cli as q4_cli
    import fast_shared.l5_io as l5_io_mod

    # 1. Parser contract across all 3 CLIs
    for name, parser_fn in (
        ("fast-qwen3", q3_cli.build_parser),
        ("fast-qwen4", q4_cli.build_parser),
        ("fast-gemma4", g4_cli.build_parser),
    ):
        a_def = parser_fn().parse_args(["pack-lattice", "--output", str(tmp_path / "o0")])
        assert a_def.l5_codec == L5_BOX_CODEC_G64, f"{name} default codec mismatch"

        for codec in (L5_BOX_CODEC_G64, L5_D8_CODEC_4BPW, L5_D8_CODEC_3BPW):
            a_c = parser_fn().parse_args(
                [
                    "pack-lattice",
                    "--format",
                    "l5",
                    "--l5-codec",
                    codec,
                    "--input-transform",
                    "fwht128",
                    "--output",
                    str(tmp_path / "o1"),
                ]
            )
            assert a_c.l5_codec == codec
            assert a_c.input_transform == "fwht128"

        with pytest.raises(SystemExit):
            parser_fn().parse_args(
                ["pack-lattice", "--l5-codec", "l5_invalid_codec", "--output", str(tmp_path / "o2")]
            )

    # 2. Dispatch contract: `--l5-codec` threads into `save_l5_model_dir(..., codec=...)` on all 3 CLIs
    class _StubEngine:
        def __init__(self) -> None:
            self.model = object()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    recorded: list[tuple[str, dict[str, Any]]] = []

    def _spy_save_l5(_model: Any, out_dir: Path, **kw: Any) -> Any:
        recorded.append((str(out_dir), dict(kw)))
        return types.SimpleNamespace(
            root=out_dir,
            codec=str(kw.get("codec", L5_BOX_CODEC_G64)),
            box_bits=int(kw["box_bits"]),
            dual_grid=False,
            input_transform=str(kw["input_transform"]),
            layer_files={0: "l5_layer_00.safetensors"},
        )

    monkeypatch.setattr(l5_io_mod, "save_l5_model_dir", _spy_save_l5)
    monkeypatch.setattr(q3_cli, "_make_engine", lambda *_a, **_kw: _StubEngine())
    monkeypatch.setattr(q4_cli, "_make_engine", lambda *_a, **_kw: _StubEngine())
    monkeypatch.setattr(g4_cli, "_make_engine", lambda *_a, **_kw: _StubEngine())

    for cli_mod, extra_args, codec in (
        (q3_cli, [], L5_D8_CODEC_4BPW),
        (q4_cli, ["--min-free-mem-gib", "0"], L5_D8_CODEC_3BPW),
        (g4_cli, [], L5_D8_CODEC_4BPW),
    ):
        out_dir = tmp_path / f"out_{cli_mod.__name__.replace('.', '_')}"
        recorded.clear()
        rc = cli_mod.main(
            [
                "pack-lattice",
                "--format",
                "l5",
                "--l5-codec",
                codec,
                "--input-transform",
                "fwht128",
                "--output",
                str(out_dir),
                *extra_args,
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["format"] == "l5"
        assert payload["codec"] == codec
        assert len(recorded) == 1
        assert recorded[0][1]["codec"] == codec
        assert recorded[0][1]["input_transform"] == "fwht128"


def test_save_and_install_moe_l5_d8_fwht128_fallback_roundtrip(tmp_path: Path) -> None:
    """Unmocked MoE save_l5_model_dir + reload with l5_d8_g128_3bpw + fwht128 downgrades experts to fwht64."""
    import mlx.nn as nn
    from fast_shared.l5_io import install_l5_adapters_from_dir, save_l5_model_dir
    from fast_shared.l5_metal import FastL5SwitchGLUAdapter

    class _ToyDenseLayer(nn.Module):
        def __init__(self, h: int, rng: np.random.Generator) -> None:
            super().__init__()
            self.mlp = nn.Module()
            for nm in ("gate_proj", "up_proj", "down_proj"):
                lin = nn.Linear(h, h, bias=False)
                lin.weight = mx.array(rng.standard_normal((h, h)) * 0.05, dtype=mx.bfloat16)
                setattr(self.mlp, nm, lin)

    class _ToySwitchProj:
        def __init__(self, w: mx.array) -> None:
            self.weight = w

    class _ToySwitchGLU:
        def __init__(self, e: int, h: int, i_d: int, rng: np.random.Generator) -> None:
            self.gate_up_proj = _ToySwitchProj(
                mx.array(rng.standard_normal((e, 2 * i_d, h)) * 0.05, dtype=mx.bfloat16)
            )
            self.down_proj = _ToySwitchProj(
                mx.array(rng.standard_normal((e, h, i_d)) * 0.05, dtype=mx.bfloat16)
            )

    class _ToyMoeLayer(nn.Module):
        def __init__(self, e: int, h: int, i_d: int, rng: np.random.Generator) -> None:
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.switch_mlp = _ToySwitchGLU(e, h, i_d, rng)

    class _ToyModel(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            rng = np.random.default_rng(seed)
            self.layers = [_ToyDenseLayer(128, rng), _ToyMoeLayer(2, 128, 128, rng)]

    m_src = _ToyModel(4242)
    m_dst = _ToyModel(4242)
    out_dir = tmp_path / "moe_d8_3bpw_fwht128"
    man = save_l5_model_dir(
        m_src,
        out_dir,
        codec="l5_d8_g128_3bpw",
        input_transform="fwht128",
        alpha_grid=(3.50,),
        in_place=True,
    )
    assert man.codec == "l5_d8_g128_3bpw"
    assert man.input_transform == "fwht128"
    assert man.kind == "mixed"
    assert isinstance(m_src.layers[0].mlp.down_proj, L5D8Linear)
    assert m_src.layers[0].mlp.down_proj.input_transform == "fwht128"
    assert isinstance(m_src.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
    assert m_src.layers[1].mlp.switch_mlp.gate_up_proj.input_transform == "fwht64"
    assert m_src.layers[1].mlp.switch_mlp.down_proj.input_transform == "fwht64"
    assert man.projection_specs["layers.1.mlp.switch_mlp.gate_up_proj"]["codec"] == "l5_box_g64"
    assert man.projection_specs["layers.1.mlp.switch_mlp.gate_up_proj"]["input_transform"] == "fwht64"

    installed = install_l5_adapters_from_dir(m_dst, out_dir, backend="simdgroup")
    assert installed == [0, 1]
    assert isinstance(m_dst.layers[0].mlp.down_proj, L5D8Linear)
    assert m_dst.layers[0].mlp.down_proj.input_transform == "fwht128"
    assert isinstance(m_dst.layers[1].mlp.switch_mlp, FastL5SwitchGLUAdapter)
    assert m_dst.layers[1].mlp.switch_mlp.gate_up_proj.input_transform == "fwht64"
    assert m_dst.layers[1].mlp.switch_mlp.down_proj.input_transform == "fwht64"

    x = mx.array(np.random.default_rng(77).standard_normal((2, 128)) * 0.2, dtype=mx.bfloat16)
    y_src = m_src.layers[0].mlp.down_proj(x)
    y_dst = m_dst.layers[0].mlp.down_proj(x)
    mx.eval(y_src, y_dst)  # guard: allow-eval
    assert np.array_equal(np.asarray(y_src.view(mx.uint16)), np.asarray(y_dst.view(mx.uint16)))


def test_l5_d8_and_gemma4_packager_zero_mlx_import_regression() -> None:
    """Verify neither `fast_shared.l5_d8` CPU codec nor `fast_gemma4.packager` eagerly imports MLX."""
    code = (
        "import sys\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "sys.modules['mlx.nn'] = None\n"
        "import fast_shared.l5_d8 as d8\n"
        "import fast_gemma4.packager as g4_pkg\n"
        "assert d8.DEFAULT_L5_D8_TILED_MIN_TOKENS == 5\n"
        "assert hasattr(g4_pkg, '__file__')\n"
        "assert 'mlx.core' not in sys.modules or sys.modules['mlx.core'] is None\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 5. Guarded Live Metal GPU Parity & Edge-Case Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _gpu_parity_enabled(),
    reason="Metal GPU parity runs only when GPU lock or FAST_SILICON_RUN_METAL_PARITY=1 is active",
)
def test_l5_d8_gpu_encoder_mt_lut_and_edge_cases() -> None:
    rng = np.random.default_rng(20261216)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        for bpw in (3, 4):
            # Tiny <= 4 KiB + non-aligned N=131 encoder & MT-LUT parity
            for n_d, k_d in ((1, 128), (131, 384)):
                w_np = (rng.standard_normal((n_d, k_d)) * 0.05).astype(np.float32)
                w_mx = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
                f_gpu, st_gpu = quantize_l5_d8_g128_metal(
                    w_mx, bpw=bpw, input_transform="fwht64", return_stats=True
                )
                mx.eval(f_gpu)  # guard: allow-eval
                f_cpu = quantize_l5_d8_g128_np(w_np, bpw=bpw, fwht_block=64)
                sq_gpu = _sqnr_db(w_np, dequantize_l5_d8_g128_np(np.asarray(f_gpu), bpw=bpw, fwht_block=64))
                sq_cpu = _sqnr_db(w_np, dequantize_l5_d8_g128_np(f_cpu, bpw=bpw, fwht_block=64))
                assert abs(sq_gpu - sq_cpu) <= 0.01

                w_deq = dequantize_l5_d8_g128_np(np.asarray(f_gpu), bpw=bpw).astype(np.float64)
                for dt in (mx.bfloat16, mx.float16):
                    tol = 2e-2 if dt == mx.bfloat16 else 2e-3
                    for m_r in (1, 2, 3, 4, 6):
                        x_mx = mx.array((rng.standard_normal((m_r, k_d)) * 0.2).astype(np.float32), dtype=dt)
                        mx.eval(x_mx)  # guard: allow-eval
                        y_ref = np.asarray(
                            mx.array(
                                (np.asarray(x_mx.astype(mx.float32), dtype=np.float64) @ w_deq.T).astype(np.float32),  # guard: allow-fp32
                                dtype=dt,
                            ).astype(mx.float32)  # guard: allow-fp32
                        )
                        # M=6 with tiled_min_tokens=8 exercises tiled bm=4 MT-LUT (m_tgs=2)
                        tmin = 8 if m_r == 6 else d8.DEFAULT_L5_D8_TILED_MIN_TOKENS
                        y_gpu = l5_d8_qmm(x_mx, f_gpu, bpw=bpw, tiled_min_tokens=tmin)
                        mx.eval(y_gpu)  # guard: allow-eval
                        y_np = np.asarray(y_gpu.astype(mx.float32))  # guard: allow-fp32
                        assert int(np.sum(~np.isfinite(y_np))) == 0
                        assert float(np.max(np.abs(y_np - y_ref))) <= tol

            # Encoder exact mode, fwht128, rht4096, and enable_coarse_bit=False on live GPU
            w_ex_np = (rng.standard_normal((16, 256)) * 0.05).astype(np.float32)
            w_ex_mx = mx.array(w_ex_np, dtype=mx.float32)  # guard: allow-fp32
            for in_tf, emode, coarse, fw_blk in (
                ("fwht64", "exact", True, 64),
                ("fwht128", "fast", True, 128),
                ("none", "fast", False, 0),
            ):
                fg = quantize_l5_d8_g128_metal(
                    w_ex_mx, bpw=bpw, input_transform=in_tf, encoder_mode=emode, enable_coarse_bit=coarse
                )
                mx.eval(fg)  # guard: allow-eval
                fc = quantize_l5_d8_g128_np(
                    w_ex_np, bpw=bpw, fwht_block=fw_blk, mode=emode, enable_coarse_bit=coarse
                )
                sq_g = _sqnr_db(w_ex_np, dequantize_l5_d8_g128_np(np.asarray(fg), bpw=bpw, fwht_block=fw_blk))
                sq_c = _sqnr_db(w_ex_np, dequantize_l5_d8_g128_np(fc, bpw=bpw, fwht_block=fw_blk))
                assert abs(sq_g - sq_c) <= 0.01

            f_rht, st_rht = quantize_l5_d8_g128_metal(
                w_ex_mx, bpw=bpw, input_transform="rht4096", rht_block_size=128, return_stats=True
            )
            mx.eval(f_rht)  # guard: allow-eval
            assert st_rht.sqnr_db > (14.0 if bpw == 3 else 20.0)

            # Empty N == 0 weights on live GPU must return empty output without Metal error
            f_zero_n = mx.zeros((0, d8.L5_D8_WORDS_PER_G128[bpw]), dtype=mx.uint32)
            y_zero_n = l5_d8_qmm(mx.zeros((3, 128), dtype=mx.bfloat16), f_zero_n, bpw=bpw)
            mx.eval(y_zero_n)  # guard: allow-eval
            assert y_zero_n.shape == (3, 0)

            # Tiny normal BF16 (2^-120), NaN isolation, and +-Inf isolation
            f_edge = quantize_l5_d8_g128_metal(
                mx.array((rng.standard_normal((37, 256)) * 0.03).astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
                bpw=bpw,
                input_transform="none",
            )
            mx.eval(f_edge)  # guard: allow-eval

            tiny = float(2.0**-120)
            xt = mx.array(np.full((4, 256), tiny, dtype=np.float32), dtype=mx.bfloat16)
            for m_r in (1, 2, 3, 4):
                yt = l5_d8_qmm(xt[:m_r], f_edge, bpw=bpw)
                mx.eval(yt)  # guard: allow-eval
                yt_np = np.asarray(yt.astype(mx.float32))  # guard: allow-fp32
                assert int(np.sum(~np.isfinite(yt_np))) == 0
                assert float(np.max(np.abs(yt_np))) <= 1e-30

            xn_np = (rng.standard_normal((4, 256)) * 0.2).astype(np.float32)
            xn_np[0, 17] = np.nan
            xn_np[2, 128:160] = np.nan
            xn = mx.array(xn_np, dtype=mx.bfloat16)
            for m_r in (2, 3, 4):
                yn = l5_d8_qmm(xn[:m_r], f_edge, bpw=bpw)
                mx.eval(yn)  # guard: allow-eval
                yn_np = np.asarray(yn.astype(mx.float32))  # guard: allow-fp32
                assert bool(np.all(np.isnan(yn_np[0])))
                assert bool(np.all(np.isfinite(yn_np[1])))
                if m_r >= 3:
                    assert bool(np.all(np.isnan(yn_np[2])))
                if m_r == 4:
                    assert bool(np.all(np.isfinite(yn_np[3])))

            xi_np = (rng.standard_normal((4, 256)) * 0.2).astype(np.float32)
            xi_np[0, 3] = np.inf
            xi = mx.array(xi_np, dtype=mx.bfloat16)
            yi = l5_d8_qmm(xi, f_edge, bpw=bpw)
            mx.eval(yi)  # guard: allow-eval
            yi_np = np.asarray(yi.astype(mx.float32))  # guard: allow-fp32
            assert bool(np.all(~np.isfinite(yi_np[0])))
            assert bool(np.all(np.isfinite(yi_np[1:])))
    finally:
        mx.set_default_device(prev)
