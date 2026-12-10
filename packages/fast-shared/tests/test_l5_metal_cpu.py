"""100% CPU-only unit tests for `fast_shared.l5_metal` (fallback, RHT-4096, adapters & guards).

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is NEVER touched.
All Metal kernel parity, paired-ABBA throughput, and real-model E2E gates run separately on M5.
"""

from __future__ import annotations

import math
import os
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.l5_lattice import (
    L5_FUSED_BPW,
    L5_FUSED_WORDS_PER_G64,
    dequantize_l5_fused_g64_np,
    fwht64_np,
    is_in_l5_int,
    unpack_l5_fused_g64,
)
from fast_shared.l5_metal import (
    DEFAULT_L5_BOX_BITS,
    FastL5SwitchGLUAdapter,
    L5ExpertProjection,
    L5Linear,
    gather_qmm_l5,
    gather_qmm_l5_grouped,
    make_rht_sign_bits,
    qmm_l5,
    quantize_l5_layer_weights,
    resolve_l5_grouped_backend,
    rht4096_metal,
)


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    """Ensure every test in this module executes strictly on CPU (never touching M4 Pro GPU)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.mean(ref.astype(np.float64) ** 2))
    err = float(np.mean((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-30))


# ---------------------------------------------------------------------------
# 1. RHT-4096 Sign Table & CPU Butterfly Orthogonality / Dot-Product Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block_size", [64, 256, 4096])
def test_rht4096_cpu_orthogonality_inverse_and_dot_invariance(block_size: int) -> None:
    sb = make_rht_sign_bits(block_size, seed=1000)
    assert sb.dtype == mx.uint32
    assert sb.shape == (block_size // 32,)
    if block_size == 4096:
        assert sb.nbytes == 512
    # Deterministic caching
    sb2 = make_rht_sign_bits(block_size, seed=1000)
    assert np.array_equal(np.asarray(sb), np.asarray(sb2))

    rng = np.random.default_rng(4096 + block_size)
    k_dim = block_size * (2 if block_size <= 256 else 1)
    x_np = rng.standard_normal((3, k_dim)).astype(np.float32)
    w_np = rng.standard_normal((5, k_dim)).astype(np.float32)

    x_mx = mx.array(x_np, dtype=mx.float32)  # guard: allow-fp32
    w_mx = mx.array(w_np, dtype=mx.float32)  # guard: allow-fp32
    x_rot = rht4096_metal(x_mx, sb, block_size=block_size)
    w_rot = rht4096_metal(w_mx, sb, block_size=block_size)
    x_rt = rht4096_metal(x_rot, sb, block_size=block_size, inverse=True)
    mx.eval(x_rot, w_rot, x_rt)  # guard: allow-eval

    assert x_rot.shape == x_mx.shape and x_rot.dtype == mx.float32
    assert float(np.max(np.abs(np.asarray(x_rt) - x_np))) < 1e-4

    # Exact dot-product invariance: <RHT(x), RHT(w)> == <x, w>
    dot_orig = x_np @ w_np.T
    dot_rot = np.asarray(x_rot) @ np.asarray(w_rot).T
    assert float(np.max(np.abs(dot_orig - dot_rot))) < 1e-3

    # BF16 / FP16 dtype preservation & empty input
    x_bf = mx.array(x_np, dtype=mx.bfloat16)
    y_bf = rht4096_metal(x_bf, sb, block_size=block_size)
    mx.eval(y_bf)  # guard: allow-eval
    assert y_bf.dtype == mx.bfloat16 and y_bf.shape == x_bf.shape

    x_empty = mx.zeros((0, k_dim), dtype=mx.float16)
    y_empty = rht4096_metal(x_empty, sb, block_size=block_size)
    assert y_empty.shape == (0, k_dim) and y_empty.dtype == mx.float16


# ---------------------------------------------------------------------------
# 2. CPU Fallback Quantizer (`quantize_l5_layer_weights`) Parity & Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [3, 4, 5])
@pytest.mark.parametrize("use_subgain", [True, False])
def test_quantize_l5_layer_weights_cpu_fallback_and_stats(box_bits: int, use_subgain: bool) -> None:
    rng = np.random.default_rng(100 + box_bits * 10 + int(use_subgain))
    w_np = (rng.standard_normal((6, 128)) * 0.15).astype(np.float32)
    w_mx = mx.array(w_np, dtype=mx.bfloat16)

    fused, stats = quantize_l5_layer_weights(
        w_mx,
        box_bits=box_bits,
        encoder_mode="fast",
        input_transform="fwht64",
        use_subgain=use_subgain,
        return_stats=True,
    )
    mx.eval(fused)  # guard: allow-eval
    assert fused.dtype == mx.uint32
    assert fused.shape == (6, (128 // 64) * L5_FUSED_WORDS_PER_G64[box_bits])
    assert stats.effective_bpw == L5_FUSED_BPW[box_bits]
    min_sqnr = {3: 8.0, 4: 13.5, 5: 19.0}[box_bits]
    assert stats.sqnr_db >= min_sqnr

    # Every unpacked point must be a valid L_5 lattice point
    p_int, _, _, _, _, _, q_sg = unpack_l5_fused_g64(np.asarray(fused), box_bits=box_bits)
    assert bool(np.all(is_in_l5_int(p_int, k_level=5)))
    if not use_subgain:
        assert np.all(q_sg == 0)

    # Exact mode & RHT-4096 transform check (using block_size=64 on CPU for speed)
    if box_bits == 4 and use_subgain:
        f_exact = quantize_l5_layer_weights(
            w_mx[:2],
            box_bits=4,
            encoder_mode="exact",
            input_transform="rht4096",
            rht_block_size=64,
            rht_seed=42,
            use_subgain=True,
        )
        assert isinstance(f_exact, mx.array)
        mx.eval(f_exact)  # guard: allow-eval
        assert f_exact.shape == (2, (128 // 64) * 6)

    # Empty tensor check
    f_empty, st_empty = quantize_l5_layer_weights(
        mx.zeros((0, 128), dtype=mx.float16), box_bits=box_bits, return_stats=True
    )
    assert f_empty.shape == (0, (128 // 64) * L5_FUSED_WORDS_PER_G64[box_bits])
    assert st_empty.effective_bpw == L5_FUSED_BPW[box_bits]


# ---------------------------------------------------------------------------
# 3. `gather_qmm_l5`, `gather_qmm_l5_grouped`, and `qmm_l5` CPU Fallback Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("box_bits", [4, 5])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_qmm_l5_and_gather_qmm_l5_cpu_parity_including_non_aligned_n(
    box_bits: int, dtype: mx.Dtype
) -> None:
    rng = np.random.default_rng(500 + box_bits)
    # Non-aligned N=133, K=192 exercises tail handling!
    n_dim, k_dim = 133, 192
    w_np = (rng.standard_normal((n_dim, k_dim)) * 0.1).astype(np.float32)
    fused = quantize_l5_layer_weights(
        w_np,
        box_bits=box_bits,
        encoder_mode="fast",
        input_transform="none",
        use_subgain=True,
        alpha_grid=(3.50,) if box_bits == 4 else (6.20,),
    )
    assert isinstance(fused, mx.array)
    mx.eval(fused)  # guard: allow-eval
    w_deq = dequantize_l5_fused_g64_np(np.asarray(fused), box_bits=box_bits, use_subgain=True)

    for m_tok in (1, 2, 4, 8):
        x_np = (rng.standard_normal((m_tok, k_dim)) * 0.2).astype(np.float32)
        x_mx = mx.array(x_np, dtype=dtype)
        x_ref = np.asarray(x_mx.astype(mx.float32))  # guard: allow-fp32
        y_mx = qmm_l5(x_mx, fused, box_bits=box_bits, use_subgain=True)
        mx.eval(y_mx)  # guard: allow-eval
        assert y_mx.shape == (m_tok, n_dim) and y_mx.dtype == dtype

        y_ref = (x_ref @ w_deq.T).astype(np.float32)
        y_ref_cast = np.asarray(mx.array(y_ref, dtype=dtype).astype(mx.float32))  # guard: allow-fp32
        y_got = np.asarray(y_mx.astype(mx.float32))  # guard: allow-fp32
        tol = 1e-5 if dtype == mx.float32 else (5e-3 if dtype == mx.float16 else 2e-2)
        assert float(np.max(np.abs(y_got - y_ref_cast))) <= tol

    # Empty batch check
    y_empty = qmm_l5(mx.zeros((0, k_dim), dtype=dtype), fused, box_bits=box_bits)
    assert y_empty.shape == (0, n_dim) and y_empty.dtype == dtype


def test_gather_qmm_l5_and_grouped_cpu_sorted_and_unsorted() -> None:
    rng = np.random.default_rng(777)
    e_dim, n_dim, k_dim, b_dim, top_k = 6, 37, 128, 3, 2
    w_np = (rng.standard_normal((e_dim, n_dim, k_dim)) * 0.1).astype(np.float32)
    fused = quantize_l5_layer_weights(
        w_np, box_bits=4, encoder_mode="fast", input_transform="none", alpha_grid=(3.50,)
    )
    assert isinstance(fused, mx.array)
    x_mx = mx.array(rng.standard_normal((b_dim, k_dim)).astype(np.float32), dtype=mx.float16)
    rhs_np = np.array([[4, 1], [2, 4], [0, 2]], dtype=np.uint32)
    rhs_mx = mx.array(rhs_np)
    mx.eval(fused, x_mx, rhs_mx)  # guard: allow-eval

    y_direct = gather_qmm_l5(x_mx, fused, rhs_mx, box_bits=4)
    y_grp_unsorted = gather_qmm_l5_grouped(
        x_mx, fused, None, rhs_mx, box_bits=4, sorted_indices=False
    )
    # Explicit sorted indices check
    order = mx.argsort(rhs_mx.reshape(-1))
    rhs_s = rhs_mx.reshape(-1)[order].astype(mx.uint32)
    lhs_s = (order // top_k).astype(mx.uint32)
    inv = mx.argsort(order).astype(mx.uint32)
    y_grp_sorted = gather_qmm_l5_grouped(
        x_mx, fused, lhs_s, rhs_s, box_bits=4, sorted_indices=True
    )[inv].reshape(b_dim, top_k, n_dim)

    mx.eval(y_direct, y_grp_unsorted, y_grp_sorted)  # guard: allow-eval
    assert np.array_equal(np.asarray(y_direct), np.asarray(y_grp_unsorted))
    assert np.array_equal(np.asarray(y_direct), np.asarray(y_grp_sorted))

    # Empty rhs check
    y0 = gather_qmm_l5(x_mx, fused, mx.zeros((0,), dtype=mx.uint32), box_bits=4)
    y0g = gather_qmm_l5_grouped(x_mx, fused, None, mx.zeros((0,), dtype=mx.uint32), box_bits=4)
    assert y0.shape == (0, n_dim) and y0g.shape == (0, n_dim)


# ---------------------------------------------------------------------------
# 4. Drop-In Adapters: `L5Linear`, `L5ExpertProjection`, `FastL5SwitchGLUAdapter`
# ---------------------------------------------------------------------------


def test_l5_linear_from_linear_and_quantized_linear_with_bias_and_rht() -> None:
    rng = np.random.default_rng(2026)
    lin = nn.Linear(128, 64, bias=True)
    w_np = (rng.standard_normal((64, 128)) * 0.1).astype(np.float32)
    b_np = (rng.standard_normal((64,)) * 0.05).astype(np.float32)
    lin.weight = mx.array(w_np, dtype=mx.float16)
    lin.bias = mx.array(b_np, dtype=mx.float16)
    mx.eval(lin.weight, lin.bias)  # guard: allow-eval

    x = mx.array(rng.standard_normal((2, 3, 128)).astype(np.float32), dtype=mx.float16)
    y_ref = lin(x)
    mx.eval(y_ref)  # guard: allow-eval

    for in_tf in ("fwht64", "rht4096", "none"):
        l5_lin = L5Linear.from_linear(
            lin,
            box_bits=4,
            input_transform=in_tf,
            encoder_mode="fast",
            rht_block_size=64,
            rht_seed=1000,
        )
        assert l5_lin.in_features == 128 and l5_lin.out_features == 64
        assert l5_lin.spec["bpw"] == 3.0
        assert l5_lin.spec["use_subgain"] is True
        y_l5 = l5_lin(x)
        mx.eval(y_l5)  # guard: allow-eval
        assert y_l5.shape == (2, 3, 64) and y_l5.dtype == mx.float16
        sqnr = _sqnr_db(
            np.asarray(y_ref.astype(mx.float32)),  # guard: allow-fp32
            np.asarray(y_l5.astype(mx.float32)),  # guard: allow-fp32
        )
        assert sqnr >= 12.5, f"L5Linear ({in_tf}) output SQNR too low: {sqnr:.2f} dB"

    # Also test `from_linear` on an `nn.QuantizedLinear`
    qlin = lin.to_quantized(group_size=64, bits=4)
    l5_from_q = L5Linear.from_linear(qlin, box_bits=4, input_transform="fwht64")
    y_q = l5_from_q(x)
    mx.eval(y_q)  # guard: allow-eval
    assert y_q.shape == (2, 3, 64)


def test_fast_l5_switch_glu_adapter_fused_and_split_from_switch_glu() -> None:
    rng = np.random.default_rng(31415)
    e_dim, h_dim, i_dim = 4, 64, 64

    class _DummyProj:
        def __init__(self, w: mx.array) -> None:
            self.weight = w

    class _DummySplitSwitchGLU:
        def __init__(self) -> None:
            self.gate_proj = _DummyProj(mx.array(rng.standard_normal((e_dim, i_dim, h_dim)) * 0.1, dtype=mx.float16))
            self.up_proj = _DummyProj(mx.array(rng.standard_normal((e_dim, i_dim, h_dim)) * 0.1, dtype=mx.float16))
            self.down_proj = _DummyProj(mx.array(rng.standard_normal((e_dim, h_dim, i_dim)) * 0.1, dtype=mx.float16))

    sw = _DummySplitSwitchGLU()
    adapter = FastL5SwitchGLUAdapter.from_switch_glu(
        sw,
        box_bits=DEFAULT_L5_BOX_BITS,
        encoder_mode="fast",
        grouped_min_tokens=4,
        fused_swiglu_min_rows=2,
        alpha_grid=(3.50,),
    )
    assert isinstance(adapter.gate_up_proj, L5ExpertProjection)
    assert isinstance(adapter.down_proj, L5ExpertProjection)
    assert adapter.gate_up_proj.out_dim == 2 * i_dim
    assert adapter.down_proj.out_dim == h_dim

    # Decode path (M < grouped_min_tokens) and grouped path (M >= grouped_min_tokens) match exact=True
    for m_tok in (1, 5):
        x = mx.array(rng.standard_normal((m_tok, h_dim)) * 0.25, dtype=mx.float16)
        experts = mx.array(rng.integers(0, e_dim, size=(m_tok, 2), dtype=np.uint32))
        y_auto = adapter(x, experts, exact=False)
        y_exact = adapter(x, experts, exact=True)
        mx.eval(y_auto, y_exact)  # guard: allow-eval
        assert y_auto.shape == (m_tok, 2, h_dim) and y_auto.dtype == mx.float16
        assert float(np.max(np.abs(np.asarray(y_auto.astype(mx.float32)) - np.asarray(y_exact.astype(mx.float32))))) < 1e-2  # guard: allow-fp32

        down_s, inv_order = adapter.forward_sorted(x, experts)
        mx.eval(down_s, inv_order)  # guard: allow-eval
        assert down_s.shape == (m_tok * 2, 1, h_dim)
        y_from_sorted = down_s[inv_order].reshape(m_tok, 2, h_dim)
        assert float(np.max(np.abs(np.asarray(y_from_sorted.astype(mx.float32)) - np.asarray(y_exact.astype(mx.float32))))) < 1e-2  # guard: allow-fp32


# ---------------------------------------------------------------------------
# 5. API Validation & Guard Error Paths
# ---------------------------------------------------------------------------


def test_l5_metal_api_validation_guards() -> None:
    assert resolve_l5_grouped_backend("simdgroup", mx.float16) == "simdgroup"
    assert resolve_l5_grouped_backend("auto", mx.float32) == "simdgroup"
    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_l5_grouped_backend("bogus", mx.float16)

    with pytest.raises(ValueError, match="Unsupported box_bits"):
        quantize_l5_layer_weights(mx.zeros((2, 64)), box_bits=2)
    with pytest.raises(ValueError, match="Unsupported encoder_mode"):
        quantize_l5_layer_weights(mx.zeros((2, 64)), encoder_mode="turbo")
    with pytest.raises(ValueError, match="Unsupported input_transform"):
        quantize_l5_layer_weights(mx.zeros((2, 64)), input_transform="dct")
    with pytest.raises(ValueError, match="divisible by 64"):
        quantize_l5_layer_weights(mx.zeros((2, 48)))
    with pytest.raises(ValueError, match="divisible by rht_block_size"):
        quantize_l5_layer_weights(mx.zeros((2, 128)), input_transform="rht4096", rht_block_size=256)
    with pytest.raises(ValueError, match="Unsupported RHT block_size"):
        make_rht_sign_bits(96)
    with pytest.raises(ValueError, match="Unsupported backend"):
        qmm_l5(mx.zeros((2, 64)), mx.zeros((4, 6), dtype=mx.uint32), backend="bad")

    # Verify FWHT-64 CPU reference agreement with l5_lattice.fwht64_np
    rng = np.random.default_rng(99)
    w_raw = rng.standard_normal((2, 64)).astype(np.float32)
    f_auto = quantize_l5_layer_weights(w_raw, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,))
    f_manual = quantize_l5_layer_weights(
        fwht64_np(w_raw).astype(np.float32), box_bits=4, input_transform="none", alpha_grid=(3.50,)
    )
    assert isinstance(f_auto, mx.array) and isinstance(f_manual, mx.array)
    mx.eval(f_auto, f_manual)  # guard: allow-eval
    assert np.array_equal(np.asarray(f_auto), np.asarray(f_manual))


def test_select_k_lanes_exact_divisors() -> None:
    """Verify B_sep k_lanes eliminates SIMD tail waste on non-power-of-2 K (e.g. Qwen3.5 K=2560, 9216)."""
    from fast_shared.l5_metal import _bsep_config, _select_k_lanes

    # Exact power-of-2 divisors >= 4 eliminate idle SIMD lanes on the final g64 loop iteration
    assert _select_k_lanes(4096, 32) == 32  # 64 groups = 2 * 32
    assert _select_k_lanes(2048, 32) == 32  # 32 groups = 1 * 32
    assert _select_k_lanes(9216, 32) == 16  # 144 groups = 9 * 16 (down_proj)
    assert _select_k_lanes(2560, 32) == 8   # 40 groups = 5 * 8 (Qwen3.5 gate/up/qkv)
    assert _select_k_lanes(3584, 32) == 8   # 56 groups = 7 * 8
    assert _select_k_lanes(1536, 32) == 8   # 24 groups = 3 * 8
    assert _select_k_lanes(1280, 32) == 4   # 20 groups = 5 * 4
    assert _select_k_lanes(192, 32) == 1    # 3 groups = 3 * 1 (100% util)
    assert _select_k_lanes(64, 32) == 1
    # Verify B_sep config preserves RN=2 for R=4, RN=1 for R=5 while choosing k_lanes=8 on K=2560
    assert _bsep_config(4, 2560) == (8, 2, 4)
    assert _bsep_config(5, 2560) == (8, 1, 4)
    assert _bsep_config(4, 9216) == (16, 2, 4)
    assert _bsep_config(5, 9216) == (16, 1, 4)


def test_quantize_l5_layer_weights_r5_gauge_adaptive_cpu_parity_and_override() -> None:
    """quantize_l5_layer_weights uses R5 box-gauge default when alpha_grid=None and honors overrides."""
    from fast_shared.l5_lattice import DEFAULT_L5_ALPHA_GRID_R5, quantize_l5_fused_g64_np

    rng = np.random.default_rng(5150)
    w_ht = (rng.standard_t(df=3.0, size=(8, 128)) * 0.1).astype(np.float32)

    f_layer = quantize_l5_layer_weights(w_ht, box_bits=5, input_transform="none", use_subgain=True)
    f_ref = quantize_l5_fused_g64_np(w_ht, box_bits=5, fwht_block=0, use_subgain=True, mode="fast")
    assert isinstance(f_layer, mx.array)
    mx.eval(f_layer)  # guard: allow-eval
    assert np.array_equal(np.asarray(f_layer), f_ref)

    f_override = quantize_l5_layer_weights(
        w_ht, box_bits=5, input_transform="none", use_subgain=True, alpha_grid=DEFAULT_L5_ALPHA_GRID_R5
    )
    f_override_ref = quantize_l5_fused_g64_np(
        w_ht,
        box_bits=5,
        fwht_block=0,
        use_subgain=True,
        mode="fast",
        alpha_grid=DEFAULT_L5_ALPHA_GRID_R5,
    )
    assert isinstance(f_override, mx.array)
    mx.eval(f_override)  # guard: allow-eval
    assert np.array_equal(np.asarray(f_override), f_override_ref)
    assert not np.array_equal(np.asarray(f_layer), np.asarray(f_override))


def test_rht_metal_kronecker_zero_div_source_guard() -> None:
    """Guard (`fs-ecqs`): `_get_rht_kernel` uses Kronecker `simd_shuffle_xor`, zero runtime `pair_id / h` division."""
    import inspect
    from fast_shared.l5_metal import _get_rht_kernel, _rht_fwht32_reg_snippet, _rht_fwht_small_reg_snippet

    src = inspect.getsource(_get_rht_kernel)
    code_only = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    assert "pair_id / h" not in code_only
    assert "_rht_fwht32_reg_snippet" in src
    assert "_rht_fwht_small_reg_snippet" in src
    assert "simd_shuffle_xor" in _rht_fwht32_reg_snippet("v0", "")
    assert "v0" in _rht_fwht_small_reg_snippet(8, "v", "")


def test_bsep_lut_decoder_dispatch_and_constant_addrspace_guards() -> None:
    """Guard (`fs-twyp`): R4/R5 BF16 dispatches to double-buffered 15-bit integer LUT; <=4KiB constant safe."""
    import inspect
    from fast_shared.l5_metal import (
        _build_decode_header,
        _emit_load_g64,
        _get_l5_b_sep_lut_kernel,
        _should_use_bsep_lut,
    )

    # Dispatch policy: R4/R5 BF16 -> LUT; R3, R4/R5 FP16, and FP32 -> scalar zero-TG-SRAM B_sep
    assert _should_use_bsep_lut(4, mx.bfloat16) is True
    assert _should_use_bsep_lut(5, mx.bfloat16) is True
    assert _should_use_bsep_lut(3, mx.bfloat16) is False
    assert _should_use_bsep_lut(4, mx.float16) is False
    assert _should_use_bsep_lut(5, mx.float16) is False
    assert _should_use_bsep_lut(4, mx.float32) is False
    assert _should_use_bsep_lut(5, mx.float32) is False

    # Header provides both device and constant overloads for <=4 KiB MLX buffers + 15-bit LUT helpers
    hdr = _build_decode_header()
    assert "load_x4(const constant bfloat16_t*" in hdr
    assert "load_x4(const constant half*" in hdr
    assert "load_x4(const constant float*" in hdr
    assert "l5_load_u2(const constant uint*" in hdr
    assert "l5_load_u4(const constant uint*" in hdr
    assert "fill_lut16_i16_fast_half" in hdr
    assert "dot_mask_lut16_i16_int" in hdr

    # _emit_load_g64 uses address-space-safe l5_load_u2/l5_load_u4 (no hardcoded const device cast)
    for bb in (3, 4, 5):
        ld = _emit_load_g64(bb, 0, "w_exp")
        assert "const device" not in ld
        assert ("l5_load_u2" in ld) or ("l5_load_u4" in ld)

    # LUT kernel uses double-buffered 4.25 KiB TG-SRAM with 1 barrier per 4 groups and builder tg_xsum
    lut_src = inspect.getsource(_get_l5_b_sep_lut_kernel)
    assert "tg_lut[2][4 * 264]" in lut_src
    assert "tg_xsum[2][8]" in lut_src
    assert "fill_lut16_i16_fast_half" in lut_src
    assert "dot_mask_lut16_i16_int" in lut_src
    assert lut_src.count("threadgroup_barrier") == 1


def test_bsep_mt_unroll_removed_and_mt_lut_source_guards() -> None:
    """Guard (`fs-3gia`): `_get_l5_b_sep_mt_kernel` drops spill-prone ch-unroll; MT-LUT covers M=2..4 R4/R5 BF16."""
    import inspect
    import fast_shared.l5_metal as l5_mod
    from fast_shared.l5_metal import (
        _build_decode_header,
        _get_l5_b_sep_mt_kernel,
        _get_l5_b_sep_mt_lut_kernel,
        _should_use_bsep_mt_lut,
    )

    # 1. `_get_l5_b_sep_mt_kernel` no longer emits `#pragma unroll` over ch=0..7
    mt_py_src = inspect.getsource(_get_l5_b_sep_mt_kernel)
    assert "#pragma unroll" not in mt_py_src

    # 2. Decode header exposes strided 16-entry builder and vectorized short2/short4 dot helpers
    hdr = _build_decode_header()
    assert "fill_lut16_i16_strided" in hdr
    assert "dot_mask_lut16_i16_int2" in hdr
    assert "dot_mask_lut16_i16_int3" in hdr
    assert "dot_mask_lut16_i16_int4" in hdr

    # 3. Dispatch matrix preserves NAX, R3, FP16/FP32, explicit dense_bm, non-auto backend, and M not in 2..4
    for m in (2, 3, 4):
        for r in (4, 5):
            assert _should_use_bsep_mt_lut(m, r, mx.bfloat16, eff_backend="simdgroup", backend="auto", dense_bm=None)
            assert not _should_use_bsep_mt_lut(m, r, mx.bfloat16, eff_backend="nax", backend="auto", dense_bm=None)
            assert not _should_use_bsep_mt_lut(m, r, mx.bfloat16, eff_backend="simdgroup", backend="simdgroup", dense_bm=None)
            assert not _should_use_bsep_mt_lut(m, r, mx.bfloat16, eff_backend="simdgroup", backend="auto", dense_bm=16)
            assert not _should_use_bsep_mt_lut(m, r, mx.float16, eff_backend="simdgroup", backend="auto", dense_bm=None)
            assert not _should_use_bsep_mt_lut(m, r, mx.float32, eff_backend="simdgroup", backend="auto", dense_bm=None)
        assert not _should_use_bsep_mt_lut(m, 3, mx.bfloat16, eff_backend="simdgroup", backend="auto", dense_bm=None)
    for m in (1, 5, 6, 8):
        assert not _should_use_bsep_mt_lut(m, 4, mx.bfloat16, eff_backend="simdgroup", backend="auto", dense_bm=None)

    # 4. Validation & generated Metal source structure for bm in (2, 3, 4)
    with pytest.raises(ValueError, match="Unsupported bm"):
        _get_l5_b_sep_mt_lut_kernel(bm=5, box_bits=4, symmetric=True, use_subgain=True)
    with pytest.raises(ValueError, match="Unsupported box_bits"):
        _get_l5_b_sep_mt_lut_kernel(bm=2, box_bits=3, symmetric=True, use_subgain=True)

    captured: dict[int, str] = {}
    orig_mk = l5_mod.mx.fast.metal_kernel

    def _capture(**kw: Any) -> Any:
        captured[len(captured)] = str(kw["source"])
        return object()

    l5_mod._BSEP_MT_LUT_KERNELS.clear()
    l5_mod.mx.fast.metal_kernel = _capture  # type: ignore[assignment]
    try:
        _get_l5_b_sep_mt_lut_kernel(bm=2, box_bits=4, symmetric=True, use_subgain=True, dual_grid=True)
        _get_l5_b_sep_mt_lut_kernel(bm=3, box_bits=4, symmetric=True, use_subgain=True, dual_grid=True)
        _get_l5_b_sep_mt_lut_kernel(bm=4, box_bits=5, symmetric=True, use_subgain=True, dual_grid=True)
    finally:
        l5_mod.mx.fast.metal_kernel = orig_mk
        l5_mod._BSEP_MT_LUT_KERNELS.clear()

    assert "threadgroup short2 tg_lut[2][4 * 264];" in captured[0]
    assert captured[0].count("threadgroup_barrier") == 1
    assert "dot_mask_lut16_i16_int2" in captured[0]
    assert "threadgroup short4 tg_lut[1][4 * 264];" in captured[1]
    assert "dot_mask_lut16_i16_int3" in captured[1]
    assert "threadgroup short4 tg_lut[1][4 * 264];" in captured[2]
    assert "dot_mask_lut16_i16_int4" in captured[2]


def test_qmm_l5_and_grouped_e1_mt_lut_dispatch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Apple9 `qmm_l5` and `E=1` `gather_qmm_l5_grouped` route M=2..4 R4/R5 BF16 to MT-LUT cleanly."""
    import fast_shared.l5_metal as l5_mod

    monkeypatch.setattr(l5_mod, "_metal_active", lambda: True)
    monkeypatch.setattr(l5_mod, "resolve_l5_grouped_backend", lambda _b, _dt: "simdgroup")

    def _forbid_tiles(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("e8_build_sorted_tiles must NOT run on E=1 M=2..4 MT-LUT bypass!")

    monkeypatch.setattr(l5_mod, "e8_build_sorted_tiles", _forbid_tiles)

    mt_lut_calls: list[tuple[int, int, mx.array]] = []
    mt_scalar_calls: list[tuple[int, mx.Dtype]] = []
    mma_calls: list[tuple[int, int]] = []

    def _spy_mt_lut(
        x_2d: mx.array,
        fused: mx.array,
        *,
        n_dim: int,
        m_rows: int,
        box_bits: int,
        **_kw: Any,
    ) -> mx.array:
        mt_lut_calls.append((m_rows, box_bits, fused))
        return mx.zeros((m_rows, n_dim), dtype=x_2d.dtype)

    def _spy_mt_scalar(**kw: Any) -> Any:
        def _run(inputs: list[mx.array], **_rkw: Any) -> tuple[mx.array]:
            mt_scalar_calls.append((int(kw["box_bits"]), inputs[0].dtype))
            return (mx.zeros((int(inputs[0].shape[0]), 64), dtype=inputs[0].dtype),)

        return _run

    def _spy_mma(_mode: str, bm: int, _bn: int, box_bits: int, *_a: Any, **_kw: Any) -> Any:
        def _run(inputs: list[mx.array], **_rkw: Any) -> tuple[mx.array]:
            mma_calls.append((int(inputs[0].shape[0]), int(box_bits)))
            return (mx.zeros((int(inputs[0].shape[0]), 64), dtype=inputs[0].dtype),)

        return _run

    monkeypatch.setattr(l5_mod, "_run_l5_b_sep_mt_lut", _spy_mt_lut)
    monkeypatch.setattr(l5_mod, "_get_l5_b_sep_mt_kernel", _spy_mt_scalar)
    monkeypatch.setattr(l5_mod, "_get_l5_mma_kernel", _spy_mma)

    f3_2d = mx.zeros((64, 8), dtype=mx.uint32)
    f4_2d = mx.zeros((64, 12), dtype=mx.uint32)
    f4_3d = mx.zeros((1, 64, 12), dtype=mx.uint32)
    f5_3d = mx.zeros((1, 64, 16), dtype=mx.uint32)

    # M in {2, 3, 4} x {R4, R5} BF16 -> MT-LUT (zero [0] slice on 3D weights)
    for m in (2, 3, 4):
        y4 = qmm_l5(mx.zeros((m, 128), dtype=mx.bfloat16), f4_3d, box_bits=4)
        assert y4.shape == (m, 64) and mt_lut_calls[-1] == (m, 4, f4_3d)
        y5 = qmm_l5(mx.zeros((m, 128), dtype=mx.bfloat16), f5_3d, box_bits=5)
        assert y5.shape == (m, 64) and mt_lut_calls[-1] == (m, 5, f5_3d)
        y2d = qmm_l5(mx.zeros((m, 128), dtype=mx.bfloat16), f4_2d, box_bits=4)
        assert y2d.shape == (m, 64) and mt_lut_calls[-1] == (m, 4, f4_2d)

    # gather_qmm_l5_grouped E=1 M=2..4 bypasses tile builder and hits MT-LUT directly
    for m in (2, 3, 4):
        yg = gather_qmm_l5_grouped(
            mx.zeros((m, 128), dtype=mx.bfloat16),
            f4_3d,
            None,
            mx.zeros((m,), dtype=mx.uint32),
            box_bits=4,
        )
        assert yg.shape == (m, 64) and mt_lut_calls[-1] == (m, 4, f4_3d)

    # M=2 R3 BF16 and R4 FP16/FP32 stay on scalar B_sep_mt
    qmm_l5(mx.zeros((2, 128), dtype=mx.bfloat16), f3_2d, box_bits=3)
    assert mt_scalar_calls[-1] == (3, mx.bfloat16)
    qmm_l5(mx.zeros((2, 128), dtype=mx.float16), f4_2d, box_bits=4)
    assert mt_scalar_calls[-1] == (4, mx.float16)
    qmm_l5(mx.zeros((2, 128), dtype=mx.float32), f4_2d, box_bits=4)  # guard: allow-fp32
    assert mt_scalar_calls[-1] == (4, mx.float32)  # guard: allow-fp32

    # M=5, M=8, explicit dense_bm, and explicit backend="simdgroup" route to MMA
    qmm_l5(mx.zeros((5, 128), dtype=mx.bfloat16), f4_2d, box_bits=4)
    assert mma_calls[-1] == (5, 4)
    qmm_l5(mx.zeros((8, 128), dtype=mx.bfloat16), f5_3d, box_bits=5)
    assert mma_calls[-1] == (8, 5)
    qmm_l5(mx.zeros((4, 128), dtype=mx.bfloat16), f4_2d, box_bits=4, dense_bm=16)
    assert mma_calls[-1] == (4, 4)
    qmm_l5(mx.zeros((2, 128), dtype=mx.bfloat16), f4_2d, box_bits=4, backend="simdgroup")
    assert mma_calls[-1] == (2, 4)


@pytest.mark.skipif(
    not (
        (os.environ.get("FAST_SILICON_GPU_LOCK_HELD") == "1" or os.environ.get("FAST_SILICON_RUN_METAL_PARITY") == "1")
        and mx.metal.is_available()
    ),
    reason="Metal GPU parity runs only when GPU lock or FAST_SILICON_RUN_METAL_PARITY=1 is active",
)
def test_bsep_mt_lut_metal_gpu_parity() -> None:
    """Verify live Metal GPU parity of MT-LUT (`M=2..4`) and unroll-fixed `B_sep_mt` vs CPU FP64 oracle."""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(3614)
        cases = [
            (1, 64, 2, 4, True, True, True, mx.bfloat16, 0.05, 0.1),
            (1, 64, 4, 5, True, True, True, mx.bfloat16, 0.05, 0.1),
            (133, 192, 2, 4, True, True, False, mx.bfloat16, 0.03, 0.1),
            (133, 192, 2, 4, True, True, True, mx.bfloat16, 0.03, 0.1),
            (133, 192, 2, 5, True, False, True, mx.bfloat16, 0.03, 0.1),
            (133, 192, 3, 4, True, True, True, mx.bfloat16, 0.03, 0.1),
            (133, 192, 3, 5, False, False, False, mx.bfloat16, 0.03, 0.1),
            (133, 192, 4, 4, True, True, True, mx.bfloat16, 0.03, 0.1),
            (133, 192, 4, 5, True, True, True, mx.bfloat16, 0.03, 0.1),
            (133, 192, 2, 3, True, True, False, mx.bfloat16, 0.03, 0.1),
            (133, 192, 2, 4, True, True, False, mx.float16, 0.03, 0.1),
            (133, 192, 2, 4, True, True, False, mx.float32, 0.03, 0.1),  # guard: allow-fp32
            (128, 256, 4, 4, True, True, True, mx.bfloat16, 0.05, 5000.0),
        ]
        for n, k, m_rows, r, sym, sub, dg, dt, ws, xs in cases:
            w_np = (rng.standard_normal((n, k)) * ws).astype(np.float32)
            fused = quantize_l5_layer_weights(
                mx.array(w_np, dtype=mx.float32),  # guard: allow-fp32
                box_bits=r,
                encoder_mode="fast",
                input_transform="none",
                use_subgain=sub,
                symmetric=sym,
                dual_grid=dg,
            )
            assert isinstance(fused, mx.array)
            x_mx = mx.array((rng.standard_normal((m_rows, k)) * xs).astype(np.float32), dtype=dt)
            mx.eval(fused, x_mx)  # guard: allow-eval
            y_mx = qmm_l5(x_mx, fused, box_bits=r, symmetric=sym, use_subgain=sub, dual_grid=dg)
            mx.eval(y_mx)  # guard: allow-eval
            x_f64 = np.asarray(x_mx.astype(mx.float32), dtype=np.float64)  # guard: allow-fp32
            w_deq = dequantize_l5_fused_g64_np(
                np.asarray(fused), box_bits=r, symmetric=sym, use_subgain=sub, dual_grid=dg
            ).astype(np.float64)
            y_ref = np.asarray(
                mx.array((x_f64 @ w_deq.T).astype(np.float32), dtype=dt).astype(mx.float32)  # guard: allow-fp32
            )
            y_got = np.asarray(y_mx.astype(mx.float32))  # guard: allow-fp32
            assert int(np.sum(~np.isfinite(y_got))) == 0
            diff = float(np.max(np.abs(y_got - y_ref)))
            if xs > 100.0:
                assert diff / max(float(np.max(np.abs(y_ref))), 1e-6) <= 2e-2
            elif dt == mx.float32:  # guard: allow-fp32
                assert diff <= 1e-5
            else:
                assert diff <= 1e-3
    finally:
        mx.set_default_device(prev)



