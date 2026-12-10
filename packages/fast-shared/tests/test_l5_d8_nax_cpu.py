"""Pure-CPU (+ guarded Apple10 GPU parity) tests for `fs-4x3t` (Apple10 NAXTile for `l5_d8_g128`).

Covers:
  1. Fail-closed `backend='nax'` guard on non-Apple10 hosts (never silently falls back to
     Apple9 `simdgroup_matrix`), and direct `_run_l5_d8_nax` dispatch on mocked Apple10.
  2. `backend='auto'` routing on mocked Apple10 vs Apple9: preserves `M=1` QMV, `M=2..4`
     `fs-6l9l` MT-LUT, exact `FP32` paths, `FAST_SILICON_CPU_ONLY=1`, `M == 0` / `N == 0`
     short-circuits, and routes `M >= DEFAULT_L5_D8_NAX_MIN_TOKENS` (`5`) to `NAXTile`
     (`BM in {16, 32, 64, 128}`).
  3. Zero-`tg_x` `BK=64` `Ws[BNx72]` MSL hygiene across all tile plans, bitrates (`3, 4`), and
     dtypes (`bf16, f16, f32`): valid Metal 4 MPP header guards, zero `const device` bindings in
     kernel source, `constant` address-space load overloads, zero `volatile` / `Dtile[]` stack
     allocations, zero signed left-shift UB, and 64-bit `(size_t)` addressing.
  4. Guarded live Base M5 (Apple10) parity + NaN/Inf/tiny-normal isolation test.
"""

from __future__ import annotations

from collections.abc import Iterator
import os
import re
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.l5_d8 as d8
from fast_shared.l5_d8 import (
    DEFAULT_L5_D8_NAX_MIN_TOKENS,
    DEFAULT_L5_D8_TILED_MIN_TOKENS,
    L5_D8_NAX_BK_PADDED,
    L5D8Linear,
    l5_d8_qmm,
)


def _apple10_gpu_parity_enabled() -> bool:
    if os.environ.get("FAST_SILICON_CPU_ONLY") == "1":
        return False
    if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
        return False
    if not (
        os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1"
        or os.environ.get("FAST_SILICON_RUN_METAL_PARITY") == "1"
    ):
        return False
    if not mx.metal.is_available():
        return False
    from fast_shared.hw_check import supports_apple10_nax, supports_metal4_bf16

    return bool(supports_apple10_nax() and supports_metal4_bf16())


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. Fail-Closed `backend='nax'` & Apple10 vs Apple9 Dispatch Routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_nax,has_m4", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("bpw", [3, 4])
def test_l5_d8_nax_fail_closed_on_non_apple10(
    monkeypatch: pytest.MonkeyPatch,
    has_nax: bool,
    has_m4: bool,
    bpw: int,
) -> None:
    """`backend='nax'` MUST raise RuntimeError whenever Apple10 NAX or Metal 4 BF16 is absent."""
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: has_nax)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: has_m4)
    wpg = d8.L5_D8_WORDS_PER_G128[bpw]
    fused = mx.zeros((8, wpg), dtype=mx.uint32)

    for dt in (mx.bfloat16, mx.float16, mx.float32):
        for m_r in (0, 1, 4, 16, 64):
            x = mx.zeros((m_r, 128), dtype=dt)
            with pytest.raises(RuntimeError, match="Apple10 NAX"):
                l5_d8_qmm(x, fused, bpw=bpw, backend="nax")


def test_l5_d8_nax_dispatch_on_mocked_apple10_and_apple9(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `backend='nax'` & `backend='auto'` routing on mocked Apple10 vs Apple9."""
    assert DEFAULT_L5_D8_NAX_MIN_TOKENS == DEFAULT_L5_D8_TILED_MIN_TOKENS == 5

    dispatched: list[tuple[str, Any]] = []

    def _spy_nax(
        x_2d: Any,
        _f: Any,
        *,
        bpw: int,
        n_dim: int,
        m_rows: int,
        dense_bm: int | None = None,
        **_kw: Any,
    ) -> Any:
        plan = d8._select_l5_d8_nax_plan(m_rows, dense_bm=dense_bm)
        dispatched.append(("nax", (bpw, m_rows, plan.bm, plan.bn, plan.wm, plan.wn)))
        return mx.zeros((m_rows, n_dim), dtype=x_2d.dtype)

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

    monkeypatch.setattr(d8, "_metal_active", lambda: True)
    monkeypatch.setattr(d8, "_run_l5_d8_nax", _spy_nax)
    monkeypatch.setattr(d8, "_run_l5_d8_mt_lut", _spy_mt_lut)
    monkeypatch.setattr(d8, "_get_l5_d8_lut_qmv_kernel", _make_kern_spy("lut_qmv"))
    monkeypatch.setattr(d8, "_get_l5_d8_f32_qmv_kernel", _make_kern_spy("f32_qmv"))
    monkeypatch.setattr(d8, "_get_l5_d8_mma_kernel", _make_kern_spy("mma"))

    f4 = mx.zeros((64, 16), dtype=mx.uint32)
    f3 = mx.zeros((64, 12), dtype=mx.uint32)

    # --- Mocked Apple10 (has_nax=True, metal4_bf16=True) ---
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: True)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: True)

    # 1. backend='auto': M=1 -> QMV; M=2..4 -> fs-6l9l MT-LUT (even with tiled_min_tokens=2)
    for bpw, f_w in ((3, f3), (4, f4)):
        for dt in (mx.bfloat16, mx.float16):
            dispatched.clear()
            y1 = l5_d8_qmm(mx.zeros((1, 128), dtype=dt), f_w, bpw=bpw, backend="auto")
            assert y1.shape == (1, 64)
            assert dispatched == [("lut_qmv", ((bpw,), {"multi_row": False}))]

            for m_r in (2, 3, 4):
                for tmin in (2, 5):
                    dispatched.clear()
                    ym = l5_d8_qmm(
                        mx.zeros((m_r, 128), dtype=dt),
                        f_w,
                        bpw=bpw,
                        backend="auto",
                        tiled_min_tokens=tmin,
                    )
                    assert ym.shape == (m_r, 64)
                    assert dispatched == [("mt_lut", (bpw, m_r))]

    # 2. backend='auto': M >= 5 (BF16/FP16) -> NAXTile with calibrated BM schedule
    expected_plans = [
        (5, 16, 32, 1, 1),
        (16, 16, 32, 1, 1),
        (17, 32, 64, 2, 2),
        (32, 32, 64, 2, 2),
        (33, 64, 64, 2, 2),
        (64, 64, 64, 2, 2),
        (65, 128, 64, 4, 2),
        (128, 128, 64, 4, 2),
        (256, 128, 64, 4, 2),
        (512, 128, 64, 4, 2),
        (513, 64, 64, 2, 2),
        (1024, 64, 64, 2, 2),
    ]
    for bpw, f_w in ((3, f3), (4, f4)):
        for dt in (mx.bfloat16, mx.float16):
            for m_r, bm, bn, wm, wn in expected_plans:
                dispatched.clear()
                y = l5_d8_qmm(mx.zeros((m_r, 128), dtype=dt), f_w, bpw=bpw, backend="auto")
                assert y.shape == (m_r, 64)
                assert dispatched == [("nax", (bpw, m_r, bm, bn, wm, wn))]

    # 3. backend='nax': ALWAYS dispatches NAXTile (including M=1..4 and explicit dense_bm=64/128)
    for m_r, exp_bm in ((1, 16), (3, 16), (17, 32), (65, 128)):
        dispatched.clear()
        y = l5_d8_qmm(mx.zeros((m_r, 128), dtype=mx.bfloat16), f4, bpw=4, backend="nax")
        assert y.shape == (m_r, 64)
        assert dispatched[0][0] == "nax" and dispatched[0][1][2] == exp_bm

    for dbm in (16, 32, 64, 128):
        dispatched.clear()
        y = l5_d8_qmm(mx.zeros((17, 128), dtype=mx.bfloat16), f4, bpw=4, backend="nax", dense_bm=dbm)
        assert y.shape == (17, 64)
        assert dispatched[0][0] == "nax" and dispatched[0][1][2] == dbm

    # 4. FP32 with backend='auto' NEVER routes to NAXTile (stays exact FP32 QMV / MMA)
    dispatched.clear()
    _ = l5_d8_qmm(mx.zeros((3, 128), dtype=mx.float32), f4, bpw=4, backend="auto")  # guard: allow-fp32
    assert dispatched[0][0] == "f32_qmv"
    dispatched.clear()
    _ = l5_d8_qmm(mx.zeros((32, 128), dtype=mx.float32), f4, bpw=4, backend="auto")  # guard: allow-fp32
    assert dispatched[0][0] == "mma"

    # 5. Explicit backend='simdgroup' / 'qmv' on Apple10 NEVER selects NAXTile
    dispatched.clear()
    _ = l5_d8_qmm(mx.zeros((64, 128), dtype=mx.bfloat16), f4, bpw=4, backend="simdgroup")
    assert dispatched[0][0] == "mma"
    with pytest.raises(ValueError, match="dense_bm"):
        l5_d8_qmm(mx.zeros((64, 128), dtype=mx.bfloat16), f4, bpw=4, backend="simdgroup", dense_bm=64)
    dispatched.clear()
    _ = l5_d8_qmm(mx.zeros((16, 128), dtype=mx.bfloat16), f4, bpw=4, backend="qmv")
    assert dispatched[0][0] == "lut_qmv"

    # 6. M == 0 and N == 0 short-circuits NEVER dispatch Metal even with backend='nax'
    dispatched.clear()
    y_m0 = l5_d8_qmm(mx.zeros((0, 128), dtype=mx.bfloat16), f4, bpw=4, backend="nax")
    y_n0 = l5_d8_qmm(mx.zeros((16, 128), dtype=mx.bfloat16), mx.zeros((0, 16), dtype=mx.uint32), bpw=4, backend="nax")
    assert y_m0.shape == (0, 64) and y_n0.shape == (16, 0)
    assert dispatched == []

    # 7. Explicit tiled_min_tokens <= 1 at M=1 on Apple10 backend='auto' hits NAXTile (never Apple9 MMA)
    dispatched.clear()
    y_t1 = l5_d8_qmm(mx.zeros((1, 128), dtype=mx.bfloat16), f4, bpw=4, backend="auto", tiled_min_tokens=1)
    assert y_t1.shape == (1, 64) and dispatched == [("nax", (4, 1, 16, 32, 1, 1))]

    # 8. 1D & 3D shapes preserve prefix under NAXTile
    dispatched.clear()
    y_1d = l5_d8_qmm(mx.zeros((128,), dtype=mx.bfloat16), f4, bpw=4, backend="nax")
    assert y_1d.shape == (64,) and dispatched[0][0] == "nax"
    dispatched.clear()
    y_3d = l5_d8_qmm(mx.zeros((2, 9, 128), dtype=mx.bfloat16), f4, bpw=4, backend="auto")
    assert y_3d.shape == (2, 9, 64) and dispatched[0][0] == "nax" and dispatched[0][1][2] == 32

    # --- Mocked Apple9 (has_nax=False): backend='auto' NEVER selects NAXTile ---
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: False)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: False)
    for m_r in (5, 16, 32, 64, 256):
        dispatched.clear()
        _ = l5_d8_qmm(mx.zeros((m_r, 128), dtype=mx.bfloat16), f4, bpw=4, backend="auto")
        assert dispatched[0][0] == "mma"
    with pytest.raises(ValueError, match="dense_bm"):
        l5_d8_qmm(mx.zeros((64, 128), dtype=mx.bfloat16), f4, bpw=4, backend="auto", dense_bm=64)


def test_l5_d8_nax_respects_cpu_only_env_on_mocked_apple10(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`FAST_SILICON_CPU_ONLY=1` must prevent NAXTile dispatch and defer hardware probing on `auto`."""
    import fast_shared.hw_check as hw_check

    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    monkeypatch.setattr(d8, "_METAL_AVAILABLE", True)
    monkeypatch.setattr(d8.mx, "default_device", lambda: d8.mx.gpu)

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("NAXTile must not be invoked when FAST_SILICON_CPU_ONLY=1")

    def _forbid_probe(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Hardware/Metal probe must not run under FAST_SILICON_CPU_ONLY=1 for backend='auto'")

    monkeypatch.setattr(d8, "_run_l5_d8_nax", _forbid)
    monkeypatch.setattr(d8, "_run_l5_d8_mt_lut", _forbid)
    monkeypatch.setattr(d8, "_get_l5_d8_mma_kernel", _forbid)

    rng = np.random.default_rng(42)
    w_np = (rng.standard_normal((12, 128)) * 0.05).astype(np.float32)
    fused = mx.array(d8.quantize_l5_d8_g128_np(w_np, bpw=4, fwht_block=0), dtype=mx.uint32)
    x_mx = mx.array((rng.standard_normal((16, 128)) * 0.2).astype(np.float32), dtype=mx.bfloat16)

    # backend='auto' under FAST_SILICON_CPU_ONLY=1 must NEVER touch Metal or probe_host_hardware()
    monkeypatch.setattr(d8, "_is_apple10_nax", _forbid_probe)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", _forbid_probe)
    monkeypatch.setattr(hw_check, "probe_host_hardware", _forbid_probe)
    for dbm in (None, 16, 32):
        y_auto = l5_d8_qmm(x_mx, fused, bpw=4, backend="auto", dense_bm=dbm)
        mx.eval(y_auto)  # guard: allow-eval
        assert y_auto.shape == (16, 12)
    y_empty = l5_d8_qmm(mx.zeros((0, 128), dtype=mx.bfloat16), fused, bpw=4, backend="auto")
    assert y_empty.shape == (0, 12)

    # Explicit backend='nax' on mocked Apple10 still honors FAST_SILICON_CPU_ONLY=1 CPU fallback
    monkeypatch.setattr(d8, "_is_apple10_nax", lambda: True)
    monkeypatch.setattr(d8, "_is_metal4_bf16_supported", lambda: True)
    y_nax = l5_d8_qmm(x_mx, fused, bpw=4, backend="nax")
    mx.eval(y_nax)  # guard: allow-eval
    assert y_nax.shape == (16, 12)

    lin = L5D8Linear(fused, bpw=4, input_transform="none", backend="nax")
    y_lin = lin(x_mx)
    mx.eval(y_lin)  # guard: allow-eval
    assert y_lin.shape == (16, 12)


# ---------------------------------------------------------------------------
# 2. MSL Source Hygiene & Zero-`const device` / Zero-Spill Static Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bpw", [3, 4])
@pytest.mark.parametrize("dense_bm", [16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_l5_d8_naxtile_msl_hygiene_and_metal4_guards(
    bpw: int,
    dense_bm: int,
    dtype: mx.Dtype,
) -> None:
    hdr = d8._build_d8_nax_header()
    plan = d8._select_l5_d8_nax_plan(dense_bm, dense_bm=dense_bm)
    src, kname = d8._build_l5_d8_naxtile_source(
        bpw=bpw,
        bm=plan.bm,
        bn=plan.bn,
        wm=plan.wm,
        wn=plan.wn,
        sk=plan.sk,
        dtype=dtype,
        unroll_mma=plan.unroll_mma,
        relaxed=plan.relaxed,
        bk_padded=plan.bk_padded,
    )

    assert kname.startswith(f"l5_d8_{bpw}bpw_naxtile_bm{plan.bm}_bn{plan.bn}_w{plan.wm}x{plan.wn}_")

    # Valid Metal 4 MPP header guards & constant address-space load overloads
    assert "#include <metal_stdlib>" in hdr
    assert "#include <metal_simdgroup>" in hdr
    assert "#include <metal_tensor>" in hdr
    assert "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>" in hdr
    assert "using namespace mpp::tensor_ops;" in hdr
    assert "matmul2d_descriptor" in hdr
    assert "execution_simdgroup" in hdr
    assert "d8_nax_load4(const constant OpT*" in hdr
    assert "d8_nax_load4(const constant float*" in hdr
    assert "d8_load_u2(const constant uint*" in hdr
    assert "d8_load_u4(const constant uint*" in hdr
    assert "SUBGAIN4_LUT[32]" in hdr

    # Zero `const device` bindings in kernel body (safe for <= 4 KiB constant-buffer promotion)
    assert "const device" not in src
    # Zero `volatile` stack slot allocations & zero C-array `Dtile[` spills
    assert "volatile" not in src
    assert "volatile" not in hdr
    assert "Dtile[" not in src
    # Zero `tg_x` threadgroup buffer (single-buffered bank-padded Ws[BN * 72] only)
    assert "tg_x" not in src
    assert f"constexpr int BK_PAD = {L5_D8_NAX_BK_PADDED};" in src
    assert "threadgroup " in src and " Ws[BN * BK_PAD];" in src
    assert "uint num_halves = K >> 6u;" in src
    assert "(size_t)" in src

    # Zero signed negative left-shift UB in header or source
    neg_shift_re = re.compile(r"-\s*\d+\s*<<")
    assert neg_shift_re.search(hdr) is None
    assert neg_shift_re.search(src) is None

    # Correct operand & output types with explicit 16-byte alignment on Ws
    expected_op = "half" if dtype == mx.float16 else "bfloat"
    expected_out = "half" if dtype == mx.float16 else ("bfloat" if dtype == mx.bfloat16 else "float")
    assert f"alignas(16) threadgroup {expected_op} Ws[BN * BK_PAD];" in src
    assert f"using OutT = {expected_out};" in src


def test_l5_d8_nax_plan_and_source_fail_closed_validation() -> None:
    for bad_bm in (0, 8, 24, 256, True, np.bool_(True)):
        with pytest.raises(ValueError, match="dense_bm"):
            d8._select_l5_d8_nax_plan(16, dense_bm=bad_bm)  # type: ignore[arg-type]
    # Zero / negative / bool / misaligned bk_padded guards
    for kw in (
        {"bm": 0, "bn": 64, "wm": 2, "wn": 2, "sk": 32},
        {"bm": 64, "bn": 0, "wm": 2, "wn": 2, "sk": 32},
        {"bm": 64, "bn": 64, "wm": 0, "wn": 2, "sk": 32},
        {"bm": 64, "bn": 64, "wm": 2, "wn": 0, "sk": 32},
        {"bm": -64, "bn": 64, "wm": 2, "wn": 2, "sk": 32},
        {"bm": True, "bn": 64, "wm": 2, "wn": 2, "sk": 32},
        {"bm": 64, "bn": np.bool_(True), "wm": 2, "wn": 2, "sk": 32},
        {"bm": 64, "bn": 64, "wm": 2, "wn": 2, "sk": 32, "bk_padded": 66},
        {"bm": 64, "bn": 64, "wm": 2, "wn": 2, "sk": 32, "bk_padded": 56},
        {"bm": 64, "bn": 64, "wm": 2, "wn": 2, "sk": 32, "bk_padded": True},
    ):
        with pytest.raises(ValueError):
            d8._build_l5_d8_naxtile_source(bpw=4, dtype=mx.bfloat16, **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid NAXTile"):
        d8._build_l5_d8_naxtile_source(bpw=4, bm=24, bn=64, wm=2, wn=2, sk=32, dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="Unsupported sk"):
        d8._build_l5_d8_naxtile_source(bpw=4, bm=64, bn=64, wm=2, wn=2, sk=8, dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="even TN"):
        d8._build_l5_d8_naxtile_source(bpw=4, bm=32, bn=32, wm=2, wn=2, sk=32, dtype=mx.bfloat16)

    # Non-64 BN parameterized active_w_threads = 2 * bn (never hardcoded 128u!)
    # 1) bn=32, wm=4, wn=1 -> threads=128, tpr=4, active_w_threads=64 (SIMD-uniform 2 SGs)
    src_bn32, _ = d8._build_l5_d8_naxtile_source(
        bpw=4, bm=64, bn=32, wm=4, wn=1, sk=32, dtype=mx.bfloat16
    )
    assert "if (tid < 64u)" in src_bn32
    assert "(tid < 64u) ? (tid >> 1u) : 0u" in src_bn32
    assert "tid < 128u" not in src_bn32

    # 2) bn=128, wm=4, wn=2 -> threads=256, tpr=2 (all 256 threads active, zero 128u clamp!)
    src_bn128, _ = d8._build_l5_d8_naxtile_source(
        bpw=4, bm=64, bn=128, wm=4, wn=2, sk=32, dtype=mx.bfloat16
    )
    assert "tid < 128u" not in src_bn128
    assert "uint rn = tid >> 1u;" in src_bn128
    assert "bool row_valid = (row_g < N);" in src_bn128


# ---------------------------------------------------------------------------
# 3. Guarded Live Apple10 NAX GPU Parity & Edge-Case Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _apple10_gpu_parity_enabled(),
    reason="Apple10 NAX GPU parity runs only on Apple10 hosts with GPU lock or FAST_SILICON_RUN_METAL_PARITY=1",
)
def test_l5_d8_nax_live_apple10_parity_and_edge_cases() -> None:
    rng = np.random.default_rng(20261219)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        for bpw in (3, 4):
            wpg = d8.L5_D8_WORDS_PER_G128[bpw]
            # N == 0 short-circuit
            y_n0 = l5_d8_qmm(
                mx.zeros((17, 128), dtype=mx.bfloat16),
                mx.zeros((0, wpg), dtype=mx.uint32),
                bpw=bpw,
                backend="nax",
            )
            mx.eval(y_n0)  # guard: allow-eval
            assert y_n0.shape == (17, 0)

            for n_d, k_d in ((1, 128), (64, 128), (65, 384), (131, 384)):
                w_np = (rng.standard_normal((n_d, k_d)) * 0.05).astype(np.float32)
                fused = d8.quantize_l5_d8_g128_metal(
                    mx.array(w_np, dtype=mx.float32), bpw=bpw, input_transform="none"  # guard: allow-fp32
                )
                mx.eval(fused)  # guard: allow-eval
                for dt in (mx.bfloat16, mx.float16):
                    tol = 1e-2 if dt == mx.bfloat16 else 2e-3
                    # Includes M=64 & M=128 on N=64/131 so BM=64 & BM=128 tgp_aligned==true execute live
                    for m_r in (1, 17, 64, 65, 128):
                        x_mx = mx.array((rng.standard_normal((m_r, k_d)) * 0.2).astype(np.float32), dtype=dt)
                        mx.eval(x_mx)  # guard: allow-eval
                        y_cpu = d8._l5_d8_qmm_cpu(x_mx, fused, bpw=bpw)
                        y_nax = l5_d8_qmm(x_mx, fused, bpw=bpw, backend="nax")
                        mx.eval(y_cpu, y_nax)  # guard: allow-eval
                        y_ref = np.asarray(y_cpu.astype(mx.float32))  # guard: allow-fp32
                        y_np = np.asarray(y_nax.astype(mx.float32))  # guard: allow-fp32
                        assert int(np.sum(~np.isfinite(y_np))) == 0
                        assert float(np.max(np.abs(y_np - y_ref))) <= tol

            # Explicit backend='nax' on FP32 inputs (BF16 NAX compute -> FP32 output)
            w_f32 = (rng.standard_normal((64, 256)) * 0.05).astype(np.float32)
            f_f32 = d8.quantize_l5_d8_g128_metal(
                mx.array(w_f32, dtype=mx.float32), bpw=bpw, input_transform="none"  # guard: allow-fp32
            )
            x_f32 = mx.array((rng.standard_normal((64, 256)) * 0.2).astype(np.float32), dtype=mx.float32)  # guard: allow-fp32
            y_f32_cpu = d8._l5_d8_qmm_cpu(x_f32, f_f32, bpw=bpw)
            y_f32_nax = l5_d8_qmm(x_f32, f_f32, bpw=bpw, backend="nax")
            mx.eval(y_f32_cpu, y_f32_nax)  # guard: allow-eval
            assert y_f32_nax.dtype == mx.float32  # guard: allow-fp32
            y_f32_np = np.asarray(y_f32_nax)
            assert int(np.sum(~np.isfinite(y_f32_np))) == 0
            assert float(np.max(np.abs(y_f32_np - np.asarray(y_f32_cpu)))) <= 1e-2

            # NaN / Inf / tiny-normal isolation
            f_edge = d8.quantize_l5_d8_g128_metal(
                mx.array((rng.standard_normal((67, 256)) * 0.04).astype(np.float32), dtype=mx.float32),  # guard: allow-fp32
                bpw=bpw,
                input_transform="none",
            )
            mx.eval(f_edge)  # guard: allow-eval
            xn_np = (rng.standard_normal((67, 256)) * 0.2).astype(np.float32)
            xn_np[0, 17] = np.nan
            xn_np[33, 200] = np.inf
            xn_np[66, :] = float(2.0**-120)
            yn = l5_d8_qmm(mx.array(xn_np, dtype=mx.bfloat16), f_edge, bpw=bpw, backend="nax")
            mx.eval(yn)  # guard: allow-eval
            yn_np = np.asarray(yn.astype(mx.float32))  # guard: allow-fp32
            assert bool(np.all(np.isnan(yn_np[0])))
            assert bool(np.all(np.isfinite(yn_np[1:33])))
            assert bool(np.all(~np.isfinite(yn_np[33])))
            assert bool(np.all(np.isfinite(yn_np[34:])))
            assert float(np.max(np.abs(yn_np[66]))) <= 1e-30
    finally:
        mx.set_default_device(prev)
