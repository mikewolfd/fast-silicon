"""Production Apple Silicon Metal Kernels, GPU Encoder, RHT-4096 & MLX Adapters for L_5.

Implements the promoted Stage-2 production stack for bit-planed fused-g64 ``L_5`` weights
(``R=4`` ``192b = 3.000 bpw`` and ``R=5`` ``256b = 4.000 bpw``, with ``R=3`` ``128b = 2.000 bpw``
supported for low-level codec symmetry, and mandatory 6-bit relative sub-gain enabled by default):

  1. Single-pass GPU fused-g64 ``L_5`` encoder (`quantize_l5_layer_weights`) supporting:
       - ``encoder_mode="fast"`` (default): 2-level Plotkin-Dumer ``B2_4x2`` (``L=8``) across all 32
         ``eBCH`` cosets in lockstep (32 SIMD lanes) with fused in-register ``FWHT-64``, optimal
         6-bit log-ratio sub-gain search, and direct ``simd_or`` bit-planed fused-g64 packing.
       - ``encoder_mode="exact"``: 100%-exact CVP via decoupled 8x8 quarter-FHT with FP16 screening
         and exact FP32 refinement (``A2_exact_8x8qfht_f16``).
       - Optional ``input_transform="rht4096"`` with deterministic 512-byte bit-packed sign mask.
       - Clean pure-CPU fallback via `fast_shared.l5_lattice` when Metal is unavailable or on CPU.
  2. Online post-gate Randomized Hadamard Transform (`make_rht_sign_bits`, `rht4096_metal`):
       - Single-threadgroup 512-thread ``FWHT-4096`` + bit-packed sign flip in 16 KiB SRAM
         (generalized to power-of-2 block sizes ``64..4096`` and multi-block ``K % block_size == 0``),
         with exact CPU fallback.
  3. Production quantized matmul kernels (`gather_qmm_l5`, `gather_qmm_l5_grouped`, `qmm_l5`):
       - ``M_tok = 1`` Dense & sparse MoE (``M_tok <= 4``): zero-TG-SRAM pure-FP32 ``B_sep`` QMV
         (``RN=2`` for ``R=4``, ``RN=1`` for ``R=5``, ``RN=4`` for ``R=3``, 2 KB constant RM LUT,
         vectorized ``uint2`` BF16 ``load_x4``, inline FP16 scale + 6-bit ``SUBGAIN_LUT``).
       - Batched Dense (``M_tok >= 2``) & Grouped MoE (``M_tok >= 8``): Apple10 NAX Metal 4
         ``MPP::matmul2d`` (``BK = 64 == L5_GROUP_SIZE``, lane-pair ``simd_shuffle_xor`` zero-dup
         weight load, FP32 cooperative accumulator) with ``simdgroup_matrix<float, 8, 8>`` fallback
         for Apple9 / FP32 and zero-SRAM sparse grouped ``B_sep`` for low expert reuse.
  4. Drop-in MLX modules (`L5Linear`, `L5ExpertProjection`, `FastL5SwitchGLUAdapter`), reusing
     `fwht64_metal`, `fused_swiglu_fwht64`, and `e8_build_sorted_tiles` from `fast_shared.e8_lattice`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ._codec_trace import trace_dispatch
from .e8_lattice import (
    e8_build_sorted_tiles,
    fused_swiglu_fwht64,
    fwht64_metal,
)
from .hw_check import supports_apple10_nax, supports_metal4_bf16
from .l5_lattice import (
    DEFAULT_L5_ALPHA_GRID_R3,
    DEFAULT_L5_ALPHA_GRID_R4,
    DEFAULT_L5_ALPHA_GRID_R5,
    DEFAULT_L5_GAUGE_MULTS_R5,
    L5_DIM,
    L5_DUAL_GRID_MODES,
    L5_DUAL_GRID_VALID_BOX_BITS,
    L5_FUSED_BPW,
    L5_FUSED_BYTES_PER_G64,
    L5_FUSED_WORDS_PER_G64,
    L5_GROUP_SIZE,
    L5_MAX_LEVEL,
    L5_SUBGAIN_LUT,
    L5_VALID_BOX_BITS,
    _resolve_dual_grid,
    _validate_dual_grid,
    dequantize_l5_fused_g64_np,
    l5_coset_table,
    l5_dual_grid_plane_params,
    l5_fused_constant_tables,
    quantize_l5_fused_g64_np,
    rm25_generator_matrix,
)

VALID_L5_BACKENDS: tuple[str, ...] = ("auto", "nax", "simdgroup")
VALID_L5_ENCODER_MODES: tuple[str, ...] = ("fast", "exact")
VALID_L5_INPUT_TRANSFORMS: tuple[str, ...] = ("fwht64", "rht4096", "none")
VALID_RHT_BLOCK_SIZES: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048, 4096)

DEFAULT_L5_BOX_BITS: int = 4
DEFAULT_L5_DENSE_TILED_MIN_TOKENS: int = 2
DEFAULT_L5_GROUPED_MIN_TOKENS: int = 8
DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS: int = 256
DEFAULT_L5_DIRECT_BYPASS_MAX_AVG: float = 2.0
DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG: float = 0.5
DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG: float = 5.0
DEFAULT_L5_RHT_BLOCK_SIZE: int = 4096
DEFAULT_L5_RHT_SEED: int = 1000
L5_NAX_BK_PADDED: int = 72


# ---------------------------------------------------------------------------
# Hardware Capability & Device Constant Caches
# ---------------------------------------------------------------------------

_APPLE10_NAX: bool | None = None
_METAL4_BF16: bool | None = None

_PARAMS_U32_CACHE: dict[tuple[int, ...], mx.array] = {}
_DUMMY_U32: mx.array | None = None
_LHS_REPEAT_CACHE: dict[tuple[int, int], mx.array] = {}
_ALPHA_CACHE: dict[tuple[float, ...], mx.array] = {}
_RHT_SIGN_BITS_CACHE: dict[tuple[int, int], mx.array] = {}

_DECODE_HEADER_CACHE: str | None = None
_NAX_HEADER_CACHE: str | None = None
_MMA_HEADER_CACHE: str | None = None
_ENC_HEADER_CACHE: str | None = None

_RHT_KERNELS: dict[tuple[int, str, str, bool], Any] = {}
_ENC_KERNELS: dict[tuple[Any, ...], Any] = {}
_BSEP_KERNELS: dict[tuple[Any, ...], Any] = {}
_BSEP_LUT_KERNELS: dict[tuple[Any, ...], Any] = {}
_BSEP_MT_KERNELS: dict[tuple[Any, ...], Any] = {}
_BSEP_MT_LUT_KERNELS: dict[tuple[Any, ...], Any] = {}
_SPARSE_GRP_KERNELS: dict[tuple[Any, ...], Any] = {}
_SPARSE_GRP_LUT_KERNELS: dict[tuple[Any, ...], Any] = {}
_NAX_MPP_KERNELS: dict[tuple[Any, ...], Any] = {}
_NAX_TILE_KERNELS: dict[tuple[Any, ...], Any] = {}
_MMA_KERNELS: dict[tuple[Any, ...], Any] = {}


def _metal_active() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _is_apple10_nax() -> bool:
    global _APPLE10_NAX
    if _APPLE10_NAX is None:
        _APPLE10_NAX = bool(supports_apple10_nax())
    return _APPLE10_NAX


def _is_metal4_bf16_supported() -> bool:
    global _METAL4_BF16
    if _METAL4_BF16 is None:
        _METAL4_BF16 = bool(supports_metal4_bf16())
    return _METAL4_BF16


def _get_u32_params(*vals: int) -> mx.array:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_U32_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
        if len(_PARAMS_U32_CACHE) < 512:
            _PARAMS_U32_CACHE[key] = arr
    return arr


def _get_dummy_u32() -> mx.array:
    global _DUMMY_U32
    if _DUMMY_U32 is None:
        _DUMMY_U32 = mx.zeros((1,), dtype=mx.uint32)
        mx.eval(_DUMMY_U32)  # guard: allow-eval
    return _DUMMY_U32


def _get_lhs_repeat(b_dim: int, top_k: int) -> mx.array:
    key = (int(b_dim), int(top_k))
    arr = _LHS_REPEAT_CACHE.get(key)
    if arr is None:
        arr = mx.repeat(mx.arange(b_dim, dtype=mx.uint32), top_k)
        mx.eval(arr)  # guard: allow-eval
        if len(_LHS_REPEAT_CACHE) < 128:
            _LHS_REPEAT_CACHE[key] = arr
    return arr


def _get_alphas_mx(alpha_grid: tuple[float, ...]) -> mx.array:
    arr = _ALPHA_CACHE.get(alpha_grid)
    if arr is None:
        arr = mx.array(list(alpha_grid), dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        if len(_ALPHA_CACHE) < 64:
            _ALPHA_CACHE[alpha_grid] = arr
    return arr


def _dtype_tag(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _metal_type_name(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat16_t"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _mpp_type_name(dtype: mx.Dtype) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}; expected float16, bfloat16, or float32")


def _shift_constants(box_bits: int, symmetric: bool) -> tuple[float, float]:
    s0 = -0.5 * float((1 << box_bits) - 1) if symmetric else 0.0
    return s0, s0 + 1.0


def _dual_grid_metal_consts(box_bits: int, dual_grid: bool, symmetric: bool) -> str:
    """Emit MSL `constexpr` shift / companding constants for standard or Arm C dual-grid kernels."""
    if not dual_grid:
        shift0, shift1 = _shift_constants(box_bits, symmetric)
        return (
            f"    constexpr float SHIFT0 = {shift0:.6f}f;\n"
            f"    constexpr float SHIFT1 = {shift1:.6f}f;"
        )
    (cz1_0, cz2_0, sh0_0), (cz1_1, cz2_1, sh0_1) = l5_dual_grid_plane_params(box_bits)
    return (
        f"    constexpr float M0_CZ1 = {cz1_0:.7f}f, M1_CZ1 = {cz1_1:.7f}f;\n"
        f"    constexpr float M0_CZ2 = {cz2_0:.7f}f, M1_CZ2 = {cz2_1:.7f}f;\n"
        f"    constexpr float M0_SH0 = {sh0_0:.7f}f, M1_SH0 = {sh0_1:.7f}f;\n"
        f"    (void)M0_CZ1; (void)M1_CZ1; (void)M0_CZ2; (void)M1_CZ2; (void)M0_SH0; (void)M1_SH0;"
    )


def _default_alpha_grid(box_bits: int) -> tuple[float, ...]:
    if box_bits == 3:
        return DEFAULT_L5_ALPHA_GRID_R3
    if box_bits == 4:
        return DEFAULT_L5_ALPHA_GRID_R4
    if box_bits == 5:
        return DEFAULT_L5_ALPHA_GRID_R5
    raise ValueError(f"Unsupported box_bits={box_bits}; expected one of {L5_VALID_BOX_BITS}")


def _validate_box_bits(box_bits: int) -> int:
    r = int(box_bits)
    if r not in L5_VALID_BOX_BITS:
        raise ValueError(f"Unsupported box_bits={box_bits}; expected one of {L5_VALID_BOX_BITS}")
    return r


def _validate_input_transform(input_transform: str) -> str:
    if input_transform not in VALID_L5_INPUT_TRANSFORMS:
        raise ValueError(
            f"Unsupported input_transform={input_transform!r}; expected one of {VALID_L5_INPUT_TRANSFORMS}"
        )
    return input_transform


def _validate_encoder_mode(encoder_mode: str) -> str:
    if encoder_mode not in VALID_L5_ENCODER_MODES:
        raise ValueError(
            f"Unsupported encoder_mode={encoder_mode!r}; expected one of {VALID_L5_ENCODER_MODES}"
        )
    return encoder_mode


def _select_k_lanes(k_dim: int, max_k_lanes: int = 32) -> int:
    """Pick the largest power-of-2 lane count ``<= max_k_lanes`` that avoids SIMD tail waste.

    When ``num_groups = K // 64`` has a power-of-2 divisor ``>= 4`` (for example,
    ``K = 2560 -> 40 groups -> k_lanes = 8``, ``K = 9216 -> 144 groups -> k_lanes = 16``,
    ``K = 4096 -> 64 groups -> k_lanes = 32``), select that exact divisor so **zero SIMD lanes**
    sit idle on the final loop iteration. Otherwise choose the power-of-2 ``<= min(max_k_lanes, num_groups)``
    maximizing SIMD lane utilization (tie-breaking toward larger ``k_lanes``).
    """
    num_groups = k_dim // L5_GROUP_SIZE
    cap = min(max_k_lanes, num_groups)
    if cap <= 1:
        return 1
    exact_pow2 = num_groups & -num_groups
    exact_kl = min(exact_pow2, cap)
    if exact_kl >= 4:
        return exact_kl
    best_kl = 1
    best_util = 0.0
    kl = 1
    while kl <= cap:
        iters = (num_groups + kl - 1) // kl
        util = float(num_groups) / float(iters * kl)
        if util > best_util + 1e-9 or (abs(util - best_util) <= 1e-9 and kl > best_kl):
            best_util = util
            best_kl = kl
        kl <<= 1
    return best_kl


def _infer_l5_fused_shape(fused: mx.array, box_bits: int) -> tuple[int, int, int, bool]:
    """Return ``(E, N, K, is_2d)`` for 2D ``(N, K_words)`` or 3D ``(E, N, K_words)`` fused weights."""
    r = _validate_box_bits(box_bits)
    wpg = L5_FUSED_WORDS_PER_G64[r]
    if fused.ndim == 2:
        n_dim, k_words = int(fused.shape[0]), int(fused.shape[1])
        e_dim = 1
        is_2d = True
    elif fused.ndim == 3:
        e_dim, n_dim, k_words = int(fused.shape[0]), int(fused.shape[1]), int(fused.shape[2])
        is_2d = False
    else:
        raise ValueError(f"Expected 2D (N, K_words) or 3D (E, N, K_words) fused array, got {fused.shape}")
    if k_words == 0 or k_words % wpg != 0:
        raise ValueError(
            f"Fused last dim {k_words} must be a positive multiple of {wpg} for box_bits={r}"
        )
    k_dim = (k_words // wpg) * L5_GROUP_SIZE
    return e_dim, n_dim, k_dim, is_2d


def resolve_l5_grouped_backend(backend: str, dtype: mx.Dtype) -> str:
    """Resolve ``backend in {'auto', 'nax', 'simdgroup'}`` to ``'nax'`` or ``'simdgroup'``."""
    if backend == "simdgroup":
        return "simdgroup"
    if backend == "nax":
        if not _is_metal4_bf16_supported():
            raise RuntimeError(
                "backend='nax' requested, but Metal 4 MPP BF16 is not supported on this host."
            )
        return "nax"
    if backend == "auto":
        if (
            _is_apple10_nax()
            and _is_metal4_bf16_supported()
            and dtype in (mx.bfloat16, mx.float16)
        ):
            return "nax"
        return "simdgroup"
    raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")


def _fmt_u32_array(arr: np.ndarray, per_line: int = 8) -> str:
    vals = [f"0x{int(v):08x}u" for v in arr.reshape(-1)]
    lines = [", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    return ",\n    ".join(lines)


def _fmt_f32_array(arr: np.ndarray, per_line: int = 8) -> str:
    vals = [f"{float(v):.9e}f" for v in arr.reshape(-1)]
    lines = [", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    return ",\n    ".join(lines)


def _l5_const_tables_metal_snippet() -> str:
    """Shared constant-memory RM_LO/RM_HI (2 KB), U_TAB (128 B), P_MASK, and SUBGAIN_LUT (256 B)."""
    tables = l5_fused_constant_tables()
    rm_lo_s = _fmt_u32_array(tables["rm_lo"])  # type: ignore[arg-type]
    rm_hi_s = _fmt_u32_array(tables["rm_hi"])  # type: ignore[arg-type]
    u_tab_s = _fmt_u32_array(tables["u_tab"])  # type: ignore[arg-type]
    subgain_s = _fmt_f32_array(tables["subgain_lut"])  # type: ignore[arg-type]
    p_mask_hex = f"0x{int(tables['p_mask']):08x}u"  # type: ignore[arg-type]
    return f"""
constant uint RM_LO[256] = {{
    {rm_lo_s}
}};

constant uint RM_HI[256] = {{
    {rm_hi_s}
}};

constant uint U_TAB[32] = {{
    {u_tab_s}
}};

constant float SUBGAIN_LUT[64] = {{
    {subgain_s}
}};

constant uint L5_P_MASK = {p_mask_hex};

inline void recover_l5_const(
    uint a,
    uint m,
    uint z_lsb_31,
    thread uint& b_mask_out,
    thread uint& z_lsb_out
) {{
    uint c_mask = RM_LO[a & 0xFFu] ^ RM_HI[(a >> 8) & 0xFFu];
    uint u_m = U_TAB[m];
    b_mask_out = c_mask ^ u_m;
    uint z31 = (popcount(z_lsb_31) ^ popcount(c_mask & u_m) ^ (L5_P_MASK >> m)) & 1u;
    z_lsb_out = z_lsb_31 | (z31 << 31);
}}
"""


# ---------------------------------------------------------------------------
# 1. Online Post-Gate Randomized Hadamard Transform (`rht4096_metal`)
# ---------------------------------------------------------------------------

_RHT_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
"""


def make_rht_sign_bits(
    block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
    *,
    seed: int = DEFAULT_L5_RHT_SEED,
) -> mx.array:
    """Create a deterministic bit-packed ``uint32`` sign table (``block_size // 32`` words).

    Bit ``i`` equals ``1`` for sign ``-1.0`` and ``0`` for sign ``+1.0`` (``512 B`` for ``4096``).
    """
    b = int(block_size)
    if b not in VALID_RHT_BLOCK_SIZES:
        raise ValueError(f"Unsupported RHT block_size={block_size}; expected one of {VALID_RHT_BLOCK_SIZES}")
    key = (b, int(seed))
    cached = _RHT_SIGN_BITS_CACHE.get(key)
    if cached is not None:
        return cached
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=b)
    neg = (signs < 0).astype(np.uint32).reshape(b // 32, 32)
    shifts = np.arange(32, dtype=np.uint32)
    bits_u32 = np.sum(neg << shifts[None, :], axis=-1, dtype=np.uint32)
    arr = mx.array(bits_u32, dtype=mx.uint32)
    mx.eval(arr)  # guard: allow-eval
    if len(_RHT_SIGN_BITS_CACHE) < 128:
        _RHT_SIGN_BITS_CACHE[key] = arr
    return arr


def _unpack_sign_bits_np(sign_bits: mx.array, block_size: int) -> np.ndarray:
    mx.eval(sign_bits)  # guard: allow-eval
    u32 = np.asarray(sign_bits, dtype=np.uint32).reshape(-1)
    if u32.size != block_size // 32:
        raise ValueError(f"Expected sign_bits of length {block_size // 32}, got {u32.size}")
    bits = ((u32[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & np.uint32(1)).reshape(block_size)
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


def _rht_fwht32_reg_snippet(v_var: str, indent: str) -> str:
    """Emit 5-stage (`h=1,2,4,8,16`) in-register FWHT across 32 SIMD lanes via `simd_shuffle_xor`."""
    lines: list[str] = []
    for h in (1, 2, 4, 8, 16):
        lines.append(
            f"{indent}{{ float _p = simd_shuffle_xor({v_var}, {h}u); "
            f"{v_var} = ((lane & {h}u) != 0u) ? (_p - {v_var}) : ({v_var} + _p); }}"
        )
    return "\n".join(lines)


def _rht_fwht_small_reg_snippet(n: int, prefix: str, indent: str) -> str:
    """Emit in-register FWHT across scalar registers `{prefix}0..{prefix}{n-1}` (`n in {1,2,4,8}`)."""
    lines: list[str] = []
    step = 1
    while step < n:
        for base in range(0, n, 2 * step):
            for off in range(step):
                a = f"{prefix}{base + off}"
                b = f"{prefix}{base + off + step}"
                lines.append(f"{indent}{{ float _a = {a}, _b = {b}; {a} = _a + _b; {b} = _a - _b; }}")
        step <<= 1
    return "\n".join(lines)


def _get_rht_kernel(
    block_size: int,
    in_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
    inverse: bool,
) -> Any:
    key = (block_size, _dtype_tag(in_dtype), _dtype_tag(out_dtype), inverse)
    kern = _RHT_KERNELS.get(key)
    if kern is not None:
        return kern

    in_t = _metal_type_name(in_dtype)
    out_t = _metal_type_name(out_dtype)
    tg = min(512, block_size // 2)
    elems_per_t = block_size // tg
    n_sg = tg // 32
    log2_nsg = int(round(math.log2(n_sg)))
    scale = 1.0 / math.sqrt(float(block_size))

    # Kronecker 3-factor FWHT (`fs-ecqs`): eliminates runtime 32-bit `pair_id / h` division and
    # collapses 13 TG barriers at block_size=4096 down to 3 (0 barriers / 0 TG-SRAM at block_size=64):
    #   1) bits 0..4 (`FWHT_32`): 5x `simd_shuffle_xor` in registers on coalesced loads
    #   2) top bits (`FWHT_{elems_per_t}`): pure-register butterfly across `v0..v{elems_per_t-1}`
    #   3) middle bits (`FWHT_{n_sg}`): 0-bank-conflict XOR-swizzled TG transpose + `simd_shuffle_xor`
    load_regs: list[str] = []
    for k in range(elems_per_t):
        idx_expr = f"l + {k * tg}u"
        if not inverse:
            load_regs.append(
                f"    float v{k}; {{ uint idx = {idx_expr}; "
                f"uint bit = (sign_bits[idx >> 5u] >> (idx & 31u)) & 1u; "
                f"v{k} = float(xp[idx]) * (bit ? -1.0f : 1.0f); }}"
            )
        else:
            load_regs.append(f"    float v{k} = float(xp[{idx_expr}]);")
        load_regs.append(_rht_fwht32_reg_snippet(f"v{k}", "    "))
    load_code = "\n".join(load_regs)
    top_fwht = _rht_fwht_small_reg_snippet(elems_per_t, "v", "    ")

    if n_sg == 1:
        store_regs: list[str] = []
        for k in range(elems_per_t):
            idx_expr = f"l + {k * tg}u"
            if not inverse:
                store_regs.append(f"    op[{idx_expr}] = {out_t}(v{k} * {scale:.9f}f);")
            else:
                store_regs.append(
                    f"    {{ uint idx = {idx_expr}; "
                    f"uint bit = (sign_bits[idx >> 5u] >> (idx & 31u)) & 1u; "
                    f"op[idx] = {out_t}(v{k} * ({scale:.9f}f * (bit ? -1.0f : 1.0f))); }}"
                )
        src = f"""
    uint blk_id = threadgroup_position_in_grid.x;
    uint n_blk = params[0];
    if (blk_id >= n_blk) return;
    uint l = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    const device {in_t}* xp = x_in + (size_t)blk_id * {block_size}u;
    device {out_t}* op = x_out + (size_t)blk_id * {block_size}u;
{load_code}
{top_fwht}
{chr(10).join(store_regs)}
"""
    else:
        s_shift = 5 - log2_nsg
        nsg_mask = n_sg - 1
        sh_write_1 = "\n".join(f"    sh[{k * tg}u + w_off] = v{k};" for k in range(elems_per_t))
        sh_read_1 = "\n".join(f"    float u{k} = sh[{k * tg}u + r_off];" for k in range(elems_per_t))
        mid_fwht_lines: list[str] = []
        for k in range(elems_per_t):
            for s_i in range(log2_nsg):
                h = 1 << s_i
                mid_fwht_lines.append(
                    f"    {{ float _p = simd_shuffle_xor(u{k}, {h}u); "
                    f"u{k} = ((b_sg & {h}u) != 0u) ? (_p - u{k}) : (u{k} + _p); }}"
                )
        mid_fwht = "\n".join(mid_fwht_lines)
        sh_write_2 = "\n".join(f"    sh[{k * tg}u + r_off] = u{k};" for k in range(elems_per_t))
        store_coal: list[str] = []
        for k in range(elems_per_t):
            idx_expr = f"l + {k * tg}u"
            if not inverse:
                store_coal.append(f"    op[{idx_expr}] = {out_t}(sh[{k * tg}u + w_off] * {scale:.9f}f);")
            else:
                store_coal.append(
                    f"    {{ uint idx = {idx_expr}; "
                    f"uint bit = (sign_bits[idx >> 5u] >> (idx & 31u)) & 1u; "
                    f"op[idx] = {out_t}(sh[{k * tg}u + w_off] * ({scale:.9f}f * (bit ? -1.0f : 1.0f))); }}"
                )
        src = f"""
    threadgroup float sh[{block_size}];
    uint blk_id = threadgroup_position_in_grid.x;
    uint n_blk = params[0];
    if (blk_id >= n_blk) return;
    uint l = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const device {in_t}* xp = x_in + (size_t)blk_id * {block_size}u;
    device {out_t}* op = x_out + (size_t)blk_id * {block_size}u;
{load_code}
{top_fwht}
    const uint w_off = (lane << {log2_nsg}u) + (sg ^ (lane >> {s_shift}u));
{sh_write_1}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b_sg = l & {nsg_mask}u;
    const uint b_lane = l >> {log2_nsg}u;
    const uint r_off = (b_lane << {log2_nsg}u) + (b_sg ^ (b_lane >> {s_shift}u));
{sh_read_1}
{mid_fwht}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{sh_write_2}
    threadgroup_barrier(mem_flags::mem_threadgroup);
{chr(10).join(store_coal)}
"""
    inv_tag = "inv" if inverse else "fwd"
    kern = mx.fast.metal_kernel(
        name=f"l5_rht{block_size}_{inv_tag}_{key[1]}_{key[2]}",
        input_names=["x_in", "sign_bits", "params"],
        output_names=["x_out"],
        source=src,
        header=_RHT_HEADER,
        ensure_row_contiguous=True,
    )
    _RHT_KERNELS[key] = kern
    return kern


def _rht_cpu(
    x: mx.array,
    sign_bits: mx.array,
    *,
    block_size: int,
    inverse: bool,
    out_dtype: mx.Dtype,
) -> mx.array:
    x_f32 = x.astype(mx.float32)  # guard: allow-fp32
    mx.eval(x_f32)  # guard: allow-eval
    arr = np.asarray(x_f32, dtype=np.float32).reshape(-1, block_size).copy()
    signs = _unpack_sign_bits_np(sign_bits, block_size)
    if not inverse:
        arr *= signs[None, :]
    h = 1
    while h < block_size:
        view = arr.reshape(-1, block_size // (2 * h), 2, h)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :].copy()
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        h *= 2
    arr *= np.float32(1.0 / math.sqrt(float(block_size)))
    if inverse:
        arr *= signs[None, :]
    return mx.array(arr.reshape(x.shape), dtype=mx.float32).astype(out_dtype)  # guard: allow-fp32


def rht4096_metal(
    x: mx.array,
    sign_bits: mx.array | None = None,
    *,
    seed: int = DEFAULT_L5_RHT_SEED,
    block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
    inverse: bool = False,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply orthogonal block-``block_size`` Randomized Hadamard Transform (default ``4096``).

    Forward (``inverse=False``): ``y = FWHT_B(s * x)`` (applied identically to both weights and
    activations so ``<RHT(x), RHT(w)> == <x, w>``). Inverse (``inverse=True``): ``x = s * FWHT_B(y)``.
    Uses a single-TG 512-thread 16 KiB SRAM Metal kernel on GPU and exact butterfly fallback on CPU.
    """
    b = int(block_size)
    if b not in VALID_RHT_BLOCK_SIZES:
        raise ValueError(f"Unsupported block_size={block_size}; expected one of {VALID_RHT_BLOCK_SIZES}")
    if int(x.shape[-1]) % b != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by block_size={b}")
    out_dt = x.dtype if out_dtype is None else out_dtype
    if int(x.size) == 0:
        return mx.zeros(x.shape, dtype=out_dt)

    sb = make_rht_sign_bits(b, seed=seed) if sign_bits is None else sign_bits
    if int(sb.size) != b // 32 or sb.dtype != mx.uint32:
        raise ValueError(f"Expected uint32 sign_bits of length {b // 32}, got shape={sb.shape} dtype={sb.dtype}")

    if not _metal_active():
        return _rht_cpu(x, sb, block_size=b, inverse=inverse, out_dtype=out_dt)

    x_2d = mx.contiguous(x).reshape(-1, b)
    n_blk = int(x_2d.shape[0])
    tg = min(512, b // 2)
    params = _get_u32_params(n_blk)
    kern = _get_rht_kernel(b, x.dtype, out_dt, inverse)
    (out_2d,) = kern(
        inputs=[x_2d, sb.reshape(-1), params],
        grid=(n_blk * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_blk, b)],
        output_dtypes=[out_dt],
    )
    return out_2d.reshape(x.shape)


# ---------------------------------------------------------------------------
# 2. Fast GPU Fused-g64 L_5 Encoder (`quantize_l5_layer_weights`)
# ---------------------------------------------------------------------------


def _build_enc_metal_header() -> str:
    global _ENC_HEADER_CACHE
    if _ENC_HEADER_CACHE is not None:
        return _ENC_HEADER_CACHE

    g25 = rm25_generator_matrix()
    _, u_masks, _, p_bits = l5_coset_table(L5_MAX_LEVEL)
    idx32 = np.arange(32, dtype=np.uint32)
    idx16 = np.arange(16, dtype=np.uint32)
    idx8 = np.arange(8, dtype=np.uint32)

    p_bits_mask = int(np.sum(p_bits.astype(np.uint32) << idx32))
    u_masks_str = ", ".join(f"0x{int(x):08x}u" for x in u_masks)
    subgain_s = _fmt_f32_array(L5_SUBGAIN_LUT)

    q_top_rows = (6, 7, 10)
    q_top_m8: list[int] = []
    for qt in range(8):
        m8 = 0
        for b_i, r_id in enumerate(q_top_rows):
            if (qt >> b_i) & 1:
                m8 ^= int(np.sum(g25[r_id, :8].astype(np.uint32) << idx8))
        q_top_m8.append(m8)
    q_top_str = ", ".join(f"0x{x:02x}u" for x in q_top_m8)

    q_x3_rows = (8, 11, 13)
    q_x3_m16: list[int] = []
    for qx in range(8):
        m16 = 0
        for b_i, r_id in enumerate(q_x3_rows):
            if (qx >> b_i) & 1:
                m16 ^= int(np.sum(g25[r_id, :16].astype(np.uint32) << idx16))
        q_x3_m16.append(m16)
    q_x3_str = ", ".join(f"0x{x:04x}u" for x in q_x3_m16)

    lin16 = [int(np.sum(((idx16 >> b) & 1) << idx16)) for b in range(4)]
    rm14: list[int] = []
    for idx in range(32):
        a0 = idx & 1
        k = idx >> 1
        m16 = 0xFFFF if a0 else 0
        for b in range(4):
            if (k >> b) & 1:
                m16 ^= lin16[b]
        rm14.append(m16)
    rm14_str = ", ".join(f"0x{x:04x}u" for x in rm14)

    lin8 = [int(np.sum(((idx8 >> b) & 1) << idx8)) for b in range(3)]
    rm13: list[int] = []
    for idx in range(16):
        a0 = idx & 1
        k = idx >> 1
        m8 = 0xFF if a0 else 0
        for b in range(3):
            if (k >> b) & 1:
                m8 ^= lin8[b]
        rm13.append(m8)
    rm13_str = ", ".join(f"0x{x:02x}u" for x in rm13)

    _ENC_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;

constant uint U_MASKS[32] = {{ {u_masks_str} }};
constant uint P_BITS_MASK = 0x{p_bits_mask:08x}u;
constant uchar Q_TOP_MASK8[8] = {{ {q_top_str} }};
constant ushort Q_X3_MASK16[8] = {{ {q_x3_str} }};
constant ushort RM14_MASK16[32] = {{ {rm14_str} }};
constant uchar RM13_MASK8[16] = {{ {rm13_str} }};
constant float SUBGAIN_LUT[64] = {{
    {subgain_s}
}};

inline uint c_mask_to_rm_msg(uint c_mask) {{
    uint anf = c_mask;
    anf ^= (anf & 0x55555555u) << 1;
    anf ^= (anf & 0x33333333u) << 2;
    anf ^= (anf & 0x0F0F0F0Fu) << 4;
    anf ^= (anf & 0x00FF00FFu) << 8;
    anf ^= (anf & 0x0000FFFFu) << 16;
    uint msg = 0u;
    msg |= ((anf >>  0u) & 1u) <<  0u;
    msg |= ((anf >>  1u) & 1u) <<  1u;
    msg |= ((anf >>  2u) & 1u) <<  2u;
    msg |= ((anf >>  4u) & 1u) <<  3u;
    msg |= ((anf >>  8u) & 1u) <<  4u;
    msg |= ((anf >> 16u) & 1u) <<  5u;
    msg |= ((anf >>  3u) & 1u) <<  6u;
    msg |= ((anf >>  5u) & 1u) <<  7u;
    msg |= ((anf >>  9u) & 1u) <<  8u;
    msg |= ((anf >> 17u) & 1u) <<  9u;
    msg |= ((anf >>  6u) & 1u) << 10u;
    msg |= ((anf >> 10u) & 1u) << 11u;
    msg |= ((anf >> 18u) & 1u) << 12u;
    msg |= ((anf >> 12u) & 1u) << 13u;
    msg |= ((anf >> 20u) & 1u) << 14u;
    msg |= ((anf >> 24u) & 1u) << 15u;
    return msg;
}}

inline void fht8_f32(thread float a[8]) {{
    float t0, t1;
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {{ t0 = a[i]; t1 = a[i+1u]; a[i] = t0 + t1; a[i+1u] = t0 - t1; }}
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {{
        t0 = a[i]; t1 = a[i+2u]; a[i] = t0 + t1; a[i+2u] = t0 - t1;
        t0 = a[i+1u]; t1 = a[i+3u]; a[i+1u] = t0 + t1; a[i+3u] = t0 - t1;
    }}
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {{ t0 = a[i]; t1 = a[i+4u]; a[i] = t0 + t1; a[i+4u] = t0 - t1; }}
}}

inline void fht8_f16(thread half a[8]) {{
    half t0, t1;
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 2u) {{ t0 = a[i]; t1 = a[i+1u]; a[i] = t0 + t1; a[i+1u] = t0 - t1; }}
    #pragma unroll
    for (uint i = 0u; i < 8u; i += 4u) {{
        t0 = a[i]; t1 = a[i+2u]; a[i] = t0 + t1; a[i+2u] = t0 - t1;
        t0 = a[i+1u]; t1 = a[i+3u]; a[i+1u] = t0 + t1; a[i+3u] = t0 - t1;
    }}
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {{ t0 = a[i]; t1 = a[i+4u]; a[i] = t0 + t1; a[i+4u] = t0 - t1; }}
}}

inline void fht16_f32(thread float a[16]) {{
    float t0, t1;
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 2u) {{ t0 = a[i]; t1 = a[i+1u]; a[i] = t0 + t1; a[i+1u] = t0 - t1; }}
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 4u) {{
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {{ t0 = a[i+j]; t1 = a[i+j+2u]; a[i+j] = t0 + t1; a[i+j+2u] = t0 - t1; }}
    }}
    #pragma unroll
    for (uint i = 0u; i < 16u; i += 8u) {{
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {{ t0 = a[i+j]; t1 = a[i+j+4u]; a[i+j] = t0 + t1; a[i+j+4u] = t0 - t1; }}
    }}
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {{ t0 = a[j]; t1 = a[j+8u]; a[j] = t0 + t1; a[j+8u] = t0 - t1; }}
}}

inline float compute_dmin_tg(
    uint b_mask,
    const threadgroup float* d0_tg,
    const threadgroup float* d1_tg,
    thread int& flip_idx_out
) {{
    float dmin = INFINITY;
    int fidx = 0;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        float dv = ((b_mask >> i) & 1u) ? d1_tg[i] : d0_tg[i];
        if (dv < dmin) {{
            dmin = dv;
            fidx = int(i);
        }}
    }}
    flip_idx_out = fidx;
    return dmin;
}}

inline float compute_exact_e_tg(
    uint b_mask,
    const threadgroup float* e0_tg,
    const threadgroup float* e1_tg
) {{
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        s += ((b_mask >> i) & 1u) ? e1_tg[i] : e0_tg[i];
    }}
    return s;
}}

inline float minsum_comb(float a, float b) {{
    float s = (a * b < 0.0f) ? -1.0f : 1.0f;
    return s * min(fabs(a), fabs(b));
}}

inline void fwht64_simd_inreg(thread float& x0, thread float& x1, uint lane) {{
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {{
        float o0 = simd_shuffle_xor(x0, s);
        float o1 = simd_shuffle_xor(x1, s);
        bool hi = (lane & s) != 0u;
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
    }}
    float a = x0 + x1;
    float b = x0 - x1;
    x0 = a * 0.125f;
    x1 = b * 0.125f;
}}

inline void plotkin_l1_warmup(
    const threadgroup float* diff_tg,
    const threadgroup float* e0_tg,
    const threadgroup float* e1_tg,
    const threadgroup float* d0_tg,
    const threadgroup float* d1_tg,
    uint um, uint mu, uint pi_m,
    thread float& best_err,
    thread uint& best_h,
    thread uint& best_cmask,
    thread int& best_fidx,
    uint h
) {{
    float xd[32];
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        xd[i] = ((um >> i) & 1u) ? -diff_tg[i] : diff_tg[i];
    }}
    float dv[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        dv[i] = minsum_comb(xd[i], xd[i + 16u]);
    }}
    fht16_f32(dv);
    float bv = -1.0f;
    uint bid = 0u;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {{
        float av = fabs(dv[k]);
        if (av > bv) {{ bv = av; bid = (k << 1u) | (dv[k] < 0.0f ? 1u : 0u); }}
    }}
    uint vm16 = uint(RM14_MASK16[bid]);
    float du[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        du[i] = xd[i] + (((vm16 >> i) & 1u) ? -xd[i + 16u] : xd[i + 16u]);
    }}
    float dv2[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        dv2[i] = minsum_comb(du[i], du[i + 8u]);
    }}
    fht8_f32(dv2);
    float bv2 = -1.0f;
    uint bid2 = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {{
        float av = fabs(dv2[k]);
        if (av > bv2) {{ bv2 = av; bid2 = (k << 1u) | (dv2[k] < 0.0f ? 1u : 0u); }}
    }}
    uint vm8 = uint(RM13_MASK8[bid2]);
    uint u8 = 0u;
    float min_a = INFINITY;
    uint min_i = 0u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {{
        float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
        if (val < 0.0f) u8 |= (1u << i);
        float av = fabs(val);
        if (av < min_a) {{ min_a = av; min_i = i; }}
    }}
    if (popcount(u8) & 1u) u8 ^= (1u << min_i);
    uint cL = u8 | ((u8 ^ vm8) << 8u);
    uint cR = cL ^ vm16;
    uint c_mask = cL | (cR << 16u);
    uint b_mask = c_mask ^ um;
    float e = compute_exact_e_tg(b_mask, e0_tg, e1_tg);
    uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
    int fidx = -1;
    if (nf != 0u) {{
        e += compute_dmin_tg(b_mask, d0_tg, d1_tg, fidx);
    }}
    if (e < best_err) {{
        best_err = e;
        best_h = h;
        best_cmask = c_mask;
        best_fidx = fidx;
    }}
}}
"""
    return _ENC_HEADER_CACHE


_ENC_B2_4X2_BODY = r"""
            float shared_best = simd_min(best_err);
            float eps = max(2e-3f, 2e-4f * base);
            uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

            float xd[32];
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                xd[i] = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
            }

            float dv[16];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                dv[i] = minsum_comb(xd[i], xd[i + 16u]);
            }
            fht16_f32(dv);

            uint picked1 = 0u;
            for (uint l1 = 0u; l1 < 4u; ++l1) {
                float bv = -1.0f;
                uint bk = 0u;
                uint ba0 = 0u;
                #pragma unroll
                for (uint k = 0u; k < 16u; ++k) {
                    if ((picked1 & (1u << k)) == 0u) {
                        float av = fabs(dv[k]);
                        if (av > bv) { bv = av; bk = k; ba0 = (dv[k] < 0.0f) ? 1u : 0u; }
                    }
                }
                picked1 |= (1u << bk);
                uint vm16 = uint(RM14_MASK16[(bk << 1u) | ba0]);
                float du[16];
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    du[i] = xd[i] + (((vm16 >> i) & 1u) ? -xd[i + 16u] : xd[i + 16u]);
                }

                float dv2[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dv2[i] = minsum_comb(du[i], du[i + 8u]);
                }
                fht8_f32(dv2);

                uint picked2 = 0u;
                for (uint l2 = 0u; l2 < 2u; ++l2) {
                    float bv2 = -1.0f;
                    uint bk2 = 0u;
                    uint ba2 = 0u;
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        if ((picked2 & (1u << k)) == 0u) {
                            float av = fabs(dv2[k]);
                            if (av > bv2) { bv2 = av; bk2 = k; ba2 = (dv2[k] < 0.0f) ? 1u : 0u; }
                        }
                    }
                    picked2 |= (1u << bk2);
                    uint vm8 = uint(RM13_MASK8[(bk2 << 1u) | ba2]);

                    float du2[8];
                    uint u8 = 0u;
                    float min_a = INFINITY;
                    uint min_i = 0u;
                    float corr = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
                        du2[i] = val;
                        if (val < 0.0f) u8 |= (1u << i);
                        float av = fabs(val);
                        corr += av;
                        if (av < min_a) { min_a = av; min_i = i; }
                    }
                    if (popcount(u8) & 1u) {
                        u8 ^= (1u << min_i);
                        corr -= 2.0f * min_a;
                    }
                    float e_unc = base - corr;
                    if (e_unc >= shared_best + eps) continue;

                    uint cL = u8 | ((u8 ^ vm8) << 8u);
                    uint c_mask = cL | ((cL ^ vm16) << 16u);
                    uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                    if (nf == 0u) {
                        float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                        if (e < best_err) {
                            best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                            if (e < shared_best) shared_best = e;
                        }
                    } else {
                        if (e_unc + d_lo < shared_best + eps) {
                            uint b_mask = c_mask ^ um;
                            int fidx = -1;
                            float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                    + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                            if (e < best_err) {
                                best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                                if (e < shared_best) shared_best = e;
                            }
                        }
                        if (par_toggle != 0u && par_toggle != 0xFFu) {
                            float c1 = INFINITY, c0 = INFINITY;
                            uint i1 = 0u, i0 = 0u;
                            #pragma unroll
                            for (uint i = 0u; i < 8u; ++i) {
                                float cf = 2.0f * (((u8 >> i) & 1u) ? -du2[i] : du2[i]);
                                if ((par_toggle >> i) & 1u) { if (cf < c1) { c1 = cf; i1 = i; } }
                                else                        { if (cf < c0) { c0 = cf; i0 = i; } }
                            }
                            float e_alt = e_unc + c1 + c0;
                            if (e_alt < shared_best + eps) {
                                uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                                uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                                uint cMa = cLa | ((cLa ^ vm16) << 16u);
                                float ea = compute_exact_e_tg(cMa ^ um, tg_e0[sg], tg_e1[sg]);
                                if (ea < best_err) {
                                    best_err = ea; best_h = h; best_cmask = cMa; best_fidx = -1;
                                    if (ea < shared_best) shared_best = ea;
                                }
                            }
                        }
                    }
                }
                shared_best = simd_min(best_err);
            }
"""

_ENC_A2_EXACT_F16_BODY = r"""
            plotkin_l1_warmup(tg_diff[sg], tg_e0[sg], tg_e1[sg], tg_d0[sg], tg_d1[sg],
                              um, mu, pi_m, best_err, best_h, best_cmask, best_fidx, h);
            float shared_best = simd_min(best_err);
            float eps = max(2e-3f, 2e-4f * base);
            float eps16 = max(0.05f, 0.015f * base);
            half thresh16 = half(clamp(base - shared_best - eps16, -60000.0f, 60000.0f));

            uint mu_L = mu & 0xFFFFu;
            uint mu_R = (mu >> 16u) & 0xFFFFu;
            uint lam_L0 = popcount(mu_L) & 1u;
            uint lam_Lk = ((popcount(mu_L & 0xAAAAu) & 1u) << 0u)
                        | ((popcount(mu_L & 0xCCCCu) & 1u) << 1u)
                        | ((popcount(mu_L & 0xF0F0u) & 1u) << 2u)
                        | ((popcount(mu_L & 0xFF00u) & 1u) << 3u);
            uint lam_R0 = popcount(mu_R) & 1u;
            uint lam_Rj = ((popcount(mu_R & 0xAAAAu) & 1u) << 0u)
                        | ((popcount(mu_R & 0xCCCCu) & 1u) << 1u)
                        | ((popcount(mu_R & 0xF0F0u) & 1u) << 2u)
                        | ((popcount(mu_R & 0xFF00u) & 1u) << 3u);

            half xdh[32];
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                xdh[i] = half(((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i]);
            }

            for (uint qt = 0u; qt < 8u; ++qt) {
                uint qm8 = uint(Q_TOP_MASK8[qt]);
                half A0h[8], A1h[8], A2h[8], A3h[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    half s = ((qm8 >> i) & 1u) ? half(-1.0h) : half(1.0h);
                    A0h[i] = s * xdh[i];
                    A1h[i] = s * xdh[i + 8u];
                    A2h[i] = s * xdh[i + 16u];
                    A3h[i] = s * xdh[i + 24u];
                }
                fht8_f16(A0h); fht8_f16(A1h); fht8_f16(A2h); fht8_f16(A3h);

                half abs0[8], abs1[8], abs2[8], abs3[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    abs0[i] = fabs(A0h[i]);
                    abs1[i] = fabs(A1h[i]);
                    abs2[i] = fabs(A2h[i]);
                    abs3[i] = fabs(A3h[i]);
                }

                uint pass_mask = 0u;
                #pragma unroll
                for (uint qx = 0u; qx < 8u; ++qx) {
                    half L_ub = half(-60000.0h);
                    half R_ub = half(-60000.0h);
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        uint rp = r ^ qx;
                        L_ub = max(L_ub, abs0[r] + abs1[rp]);
                        R_ub = max(R_ub, abs2[r] + abs3[rp]);
                    }
                    if (L_ub + R_ub > thresh16) {
                        pass_mask |= (1u << qx);
                    }
                }

                if (pass_mask != 0u) {
                    float A0[8], A1[8], A2[8], A3[8];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        float s = ((qm8 >> i) & 1u) ? -1.0f : 1.0f;
                        A0[i] = s * (((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i]);
                        A1[i] = s * (((um >> (i + 8u)) & 1u) ? -tg_diff[sg][i + 8u] : tg_diff[sg][i + 8u]);
                        A2[i] = s * (((um >> (i + 16u)) & 1u) ? -tg_diff[sg][i + 16u] : tg_diff[sg][i + 16u]);
                        A3[i] = s * (((um >> (i + 24u)) & 1u) ? -tg_diff[sg][i + 24u] : tg_diff[sg][i + 24u]);
                    }
                    fht8_f32(A0); fht8_f32(A1); fht8_f32(A2); fht8_f32(A3);

                    while (pass_mask != 0u) {
                        uint qx = ctz(pass_mask);
                        pass_mask &= (pass_mask - 1u);

                        float FL[16], FR[16];
                        float L_ub = -INFINITY, R_ub = -INFINITY;
                        #pragma unroll
                        for (uint r = 0u; r < 8u; ++r) {
                            uint rp = r ^ qx;
                            FL[r]      = A0[r] + A1[rp];
                            FL[r + 8u] = A0[r] - A1[rp];
                            FR[r]      = A2[r] + A3[rp];
                            FR[r + 8u] = A2[r] - A3[rp];
                            L_ub = max(L_ub, max(fabs(FL[r]), fabs(FL[r + 8u])));
                            R_ub = max(R_ub, max(fabs(FR[r]), fabs(FR[r + 8u])));
                        }
                        if (L_ub + R_ub <= base - shared_best - eps) continue;

                        uint q_base16 = (qm8 | (qm8 << 8u)) ^ uint(Q_X3_MASK16[qx]);
                        uint pi_mq = pi_m ^ ((popcount(q_base16 & mu_L) ^ popcount(q_base16 & mu_R)) & 1u);

                        float bL0 = -INFINITY, bL1 = -INFINITY;
                        uint idxL0 = 0u, idxL1 = 0u;
                        #pragma unroll
                        for (uint k = 0u; k < 16u; ++k) {
                            uint pk0 = popcount(k & lam_Lk) & 1u;
                            uint pk1 = pk0 ^ lam_L0;
                            float v0 = FL[k], v1 = -v0;
                            if (pk0 == 0u) { if (v0 > bL0) { bL0 = v0; idxL0 = (k << 1u); } }
                            else           { if (v0 > bL1) { bL1 = v0; idxL1 = (k << 1u); } }
                            if (pk1 == 0u) { if (v1 > bL0) { bL0 = v1; idxL0 = (k << 1u) | 1u; } }
                            else           { if (v1 > bL1) { bL1 = v1; idxL1 = (k << 1u) | 1u; } }
                        }
                        float bR0 = -INFINITY, bR1 = -INFINITY;
                        uint idxR0 = 0u, idxR1 = 0u;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            uint pj0 = popcount(j & lam_Rj) & 1u;
                            uint pj1 = pj0 ^ lam_R0;
                            float v0 = FR[j], v1 = -v0;
                            if (pj0 == 0u) { if (v0 > bR0) { bR0 = v0; idxR0 = (j << 1u); } }
                            else           { if (v0 > bR1) { bR1 = v0; idxR1 = (j << 1u); } }
                            if (pj1 == 0u) { if (v1 > bR0) { bR0 = v1; idxR0 = (j << 1u) | 1u; } }
                            else           { if (v1 > bR1) { bR1 = v1; idxR1 = (j << 1u) | 1u; } }
                        }

                        float zf0 = base - (bL0 + (pi_mq ? bR1 : bR0));
                        if (zf0 < shared_best + eps) {
                            uint cL = q_base16 ^ uint(RM14_MASK16[idxL0]);
                            uint cR = q_base16 ^ uint(RM14_MASK16[pi_mq ? idxR1 : idxR0]);
                            uint c_mask = cL | (cR << 16u);
                            float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                            if (e < best_err) {
                                best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                                if (e < shared_best) {
                                    shared_best = e;
                                    thresh16 = half(clamp(base - shared_best - eps16, -60000.0f, 60000.0f));
                                }
                            }
                        }
                        float zf1 = base - (bL1 + (pi_mq ? bR0 : bR1));
                        if (zf1 < shared_best + eps) {
                            uint cL = q_base16 ^ uint(RM14_MASK16[idxL1]);
                            uint cR = q_base16 ^ uint(RM14_MASK16[pi_mq ? idxR0 : idxR1]);
                            uint c_mask = cL | (cR << 16u);
                            float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                            if (e < best_err) {
                                best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                                if (e < shared_best) {
                                    shared_best = e;
                                    thresh16 = half(clamp(base - shared_best - eps16, -60000.0f, 60000.0f));
                                }
                            }
                        }

                        float one_ub = max(bL0 + (pi_mq ? bR0 : bR1), bL1 + (pi_mq ? bR1 : bR0));
                        if (base - one_ub + d_lo < shared_best + eps) {
                            float cut_L = base + d_lo - shared_best - R_ub - eps;
                            float cut_R = base + d_lo - shared_best - L_ub - eps;
                            uint fL_idx[32], fR_idx[32];
                            float fL_val[32], fR_val[32];
                            uchar fL_par[32], fR_par[32];
                            uint nL = 0u, nR = 0u;
                            for (uint k = 0u; k < 16u; ++k) {
                                uint pk0 = popcount(k & lam_Lk) & 1u;
                                float v0 = FL[k];
                                if (v0 > cut_L) { fL_val[nL] = v0; fL_idx[nL] = (k << 1u); fL_par[nL] = uchar(pk0); ++nL; }
                                if (-v0 > cut_L) { fL_val[nL] = -v0; fL_idx[nL] = (k << 1u) | 1u; fL_par[nL] = uchar(pk0 ^ lam_L0); ++nL; }
                            }
                            for (uint j = 0u; j < 16u; ++j) {
                                uint pj0 = popcount(j & lam_Rj) & 1u;
                                float v0 = FR[j];
                                if (v0 > cut_R) { fR_val[nR] = v0; fR_idx[nR] = (j << 1u); fR_par[nR] = uchar(pj0); ++nR; }
                                if (-v0 > cut_R) { fR_val[nR] = -v0; fR_idx[nR] = (j << 1u) | 1u; fR_par[nR] = uchar(pj0 ^ lam_R0); ++nR; }
                            }
                            for (uint a = 0u; a < nL; ++a) {
                                for (uint b = 0u; b < nR; ++b) {
                                    if ((uint(fL_par[a]) ^ uint(fR_par[b])) == pi_mq) continue;
                                    if (base - (fL_val[a] + fR_val[b]) + d_lo >= shared_best + eps) continue;
                                    uint cL = q_base16 ^ uint(RM14_MASK16[fL_idx[a]]);
                                    uint cR = q_base16 ^ uint(RM14_MASK16[fR_idx[b]]);
                                    uint c_mask = cL | (cR << 16u);
                                    uint b_mask = c_mask ^ um;
                                    int fidx = -1;
                                    float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                            + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                                    if (e < best_err) {
                                        best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                                        if (e < shared_best) {
                                            shared_best = e;
                                            thresh16 = half(clamp(base - shared_best - eps16, -60000.0f, 60000.0f));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                shared_best = simd_min(best_err);
                thresh16 = half(clamp(base - shared_best - eps16, -60000.0f, 60000.0f));
            }
"""


def _emit_cvp_32d_block(body_code: str, *, warped: bool = False) -> str:
    """Emit the inner 32D bounded L_5 CVP search for scalar per-lane ``v_my``."""
    if not warped:
        return f"""
        uchar z0_h[2], z1_h[2];
        char s0_h[2], s1_h[2];
        float best_err = INFINITY;
        uint best_h = 0u;
        uint best_cmask = 0u;
        int best_fidx = -1;

        for (uint h = 0u; h < 2u; ++h) {{
            float y = v_my - float(h);
            float u0 = 0.25f * y;
            float u1 = u0 - 0.5f;
            float z0f = clamp(metal::rint(u0), 0.0f, z_hi);
            float z1f = clamp(metal::rint(u1), 0.0f, z_hi);
            float res0 = 4.0f * z0f - y;
            float res1 = (2.0f + 4.0f * z1f) - y;
            float e0_my = res0 * res0;
            float e1_my = res1 * res1;

            float c0_p = (z0f + 1.0f <= z_hi) ? (16.0f + 8.0f * res0) : INFINITY;
            float c0_m = (z0f - 1.0f >= 0.0f) ? (16.0f - 8.0f * res0) : INFINITY;
            bool u0_p = (c0_p <= c0_m);
            float d0_my = u0_p ? c0_p : c0_m;

            float c1_p = (z1f + 1.0f <= z_hi) ? (16.0f + 8.0f * res1) : INFINITY;
            float c1_m = (z1f - 1.0f >= 0.0f) ? (16.0f - 8.0f * res1) : INFINITY;
            bool u1_p = (c1_p <= c1_m);
            float d1_my = u1_p ? c1_p : c1_m;

            uchar z0i = uchar(int(z0f));
            uchar z1i = uchar(int(z1f));
            z0_h[h] = z0i;
            z1_h[h] = z1i;
            s0_h[h] = u0_p ? char(1) : char(-1);
            s1_h[h] = u1_p ? char(1) : char(-1);

            tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
            tg_e0[sg][lane] = e0_my;
            tg_e1[sg][lane] = e1_my;
            tg_d0[sg][lane] = d0_my;
            tg_d1[sg][lane] = d1_my;

            float base = simd_sum(0.5f * (e0_my + e1_my));
            float d_lo = simd_min(min(d0_my, d1_my));
            uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
            uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint dp_mask = p0_mask ^ p1_mask;
            uint mu = dp_mask ^ um;
            uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body_code}
        }}

        float g_min_err = simd_min(best_err);
        uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint wh = simd_shuffle(best_h, win_lane);
        uint wcm = simd_shuffle(best_cmask, win_lane);
        int wfidx = simd_shuffle(best_fidx, win_lane);

        uint wbm = wcm ^ U_MASKS[win_lane];
        uint my_b = (wbm >> lane) & 1u;
        int my_z = int(my_b ? z1_h[wh] : z0_h[wh]);
        if (int(lane) == wfidx) {{
            my_z += int(my_b ? s1_h[wh] : s0_h[wh]);
        }}
        float cur_y = float(int(wh) + 2 * int(my_b) + 4 * my_z) + shift_base;
"""
    return f"""
        uchar z0_h[2], z1_h[2], z0_alt_h[2], z1_alt_h[2];
        float best_err = INFINITY;
        uint best_h = 0u;
        uint best_cmask = 0u;
        int best_fidx = -1;

        for (uint h = 0u; h < 2u; ++h) {{
            float y = v_my - float(h);
            float e0_ev = INFINITY, e0_od = INFINITY;
            uchar z0_ev = 0u, z0_od = 1u;
            float e1_ev = INFINITY, e1_od = INFINITY;
            uchar z1_ev = 0u, z1_od = 1u;

            for (uint z = 0u; z <= z_max_u; ++z) {{
                float vz = float(z & 1u) * 4.0f
                         + float((z >> 1u) & 1u) * m_cz1
                         + float((z >> 2u) & 1u) * m_cz2;
                float r0 = vz - y;
                float e0 = r0 * r0;
                float r1 = (vz + 2.0f) - y;
                float e1 = r1 * r1;
                if ((z & 1u) == 0u) {{
                    if (e0 < e0_ev) {{ e0_ev = e0; z0_ev = uchar(z); }}
                    if (e1 < e1_ev) {{ e1_ev = e1; z1_ev = uchar(z); }}
                }} else {{
                    if (e0 < e0_od) {{ e0_od = e0; z0_od = uchar(z); }}
                    if (e1 < e1_od) {{ e1_od = e1; z1_od = uchar(z); }}
                }}
            }}

            float e0_my, d0_my, e1_my, d1_my;
            uchar z0i, z1i;
            if (e0_ev <= e0_od) {{
                e0_my = e0_ev; z0i = z0_ev; d0_my = e0_od - e0_ev; z0_alt_h[h] = z0_od;
            }} else {{
                e0_my = e0_od; z0i = z0_od; d0_my = e0_ev - e0_od; z0_alt_h[h] = z0_ev;
            }}
            if (e1_ev <= e1_od) {{
                e1_my = e1_ev; z1i = z1_ev; d1_my = e1_od - e1_ev; z1_alt_h[h] = z1_od;
            }} else {{
                e1_my = e1_od; z1i = z1_od; d1_my = e1_ev - e1_od; z1_alt_h[h] = z1_ev;
            }}
            z0_h[h] = z0i;
            z1_h[h] = z1i;

            tg_diff[sg][lane] = 0.5f * (e1_my - e0_my);
            tg_e0[sg][lane] = e0_my;
            tg_e1[sg][lane] = e1_my;
            tg_d0[sg][lane] = d0_my;
            tg_d1[sg][lane] = d1_my;

            float base = simd_sum(0.5f * (e0_my + e1_my));
            float d_lo = simd_min(min(d0_my, d1_my));
            uint p0_mask = simd_or((z0i & 1u) ? (1u << lane) : 0u);
            uint p1_mask = simd_or((z1i & 1u) ? (1u << lane) : 0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint dp_mask = p0_mask ^ p1_mask;
            uint mu = dp_mask ^ um;
            uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body_code}
        }}

        float g_min_err = simd_min(best_err);
        uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
        uint win_lane = ctz(win_mask);
        uint wh = simd_shuffle(best_h, win_lane);
        uint wcm = simd_shuffle(best_cmask, win_lane);
        int wfidx = simd_shuffle(best_fidx, win_lane);

        uint wbm = wcm ^ U_MASKS[win_lane];
        uint my_b = (wbm >> lane) & 1u;
        uchar my_zu = my_b ? z1_h[wh] : z0_h[wh];
        if (int(lane) == wfidx) {{
            my_zu = my_b ? z1_alt_h[wh] : z0_alt_h[wh];
        }}
        int my_z = int(my_zu);
        float cur_y = m_sh0 + float(wh) + 2.0f * float(my_b)
                    + 4.0f * float(my_z & 1)
                    + m_cz1 * float((my_z >> 1) & 1)
                    + m_cz2 * float((my_z >> 2) & 1);
"""


def _get_l5_fused_enc_kernel(
    *,
    encoder_mode: str,
    box_bits: int,
    apply_fwht64: bool,
    use_subgain: bool,
    num_sg: int = 4,
    gauge_adaptive: bool = False,
    dual_grid: bool = False,
) -> Any:
    key = (encoder_mode, box_bits, apply_fwht64, use_subgain, num_sg, gauge_adaptive, dual_grid)
    kern = _ENC_KERNELS.get(key)
    if kern is not None:
        return kern

    body = _ENC_B2_4X2_BODY if encoder_mode == "fast" else _ENC_A2_EXACT_F16_BODY
    cvp_blk = _emit_cvp_32d_block(body, warped=dual_grid)
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    fwht_stmt = "fwht64_simd_inreg(w0, w1, lane);" if apply_fwht64 else ""

    if dual_grid:
        (cz1_0, cz2_0, sh0_0), (cz1_1, cz2_1, sh0_1) = l5_dual_grid_plane_params(box_bits)
        std_half_span = 0.5 * float((1 << box_bits) - 1)
        sr0 = (-sh0_0) / std_half_span
        sr1 = (-sh0_1) / std_half_span
        dg_consts = f"""
    constexpr float M0_CZ1 = {cz1_0:.7f}f, M1_CZ1 = {cz1_1:.7f}f;
    constexpr float M0_CZ2 = {cz2_0:.7f}f, M1_CZ2 = {cz2_1:.7f}f;
    constexpr float M0_SH0 = {sh0_0:.7f}f, M1_SH0 = {sh0_1:.7f}f;
    constexpr float M0_SR = {sr0:.9f}f, M1_SR = {sr1:.9f}f;
    (void)M0_SR; (void)M1_SR;
"""
        if use_subgain:
            search_blk = f"""
{dg_consts}
    float best_g_err = INFINITY;
    uchar win_z[2] = {{ 0u, 0u }};
    uint win_h[2] = {{ 0u, 0u }};
    uint win_m[2] = {{ 0u, 0u }};
    uint win_a[2] = {{ 0u, 0u }};
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    uint win_mode = 0u;

    for (uint mi = 0u; mi < 2u; ++mi) {{
        float m_cz1 = (mi == 0u) ? M0_CZ1 : M1_CZ1;
        float m_cz2 = (mi == 0u) ? M0_CZ2 : M1_CZ2;
        float m_sh0 = (mi == 0u) ? M0_SH0 : M1_SH0;
        float m_sr  = (mi == 0u) ? M0_SR  : M1_SR;
        (void)m_sr;

        uchar mz[2];
        uint mh[2], mm[2], ma[2];
        float mwy[2], myy[2], msid[2];

        for (uint vi = 0u; vi < 2u; ++vi) {{
            float wv = (vi == 0u) ? w0 : w1;
            float v_ss = simd_sum(wv * wv);
            float v_rms = metal::sqrt(v_ss * (1.0f / 32.0f)) + 1e-12f;
            float wn = wv / v_rms;
            {"float v_linf = simd_max(metal::fabs(wn)); float a_scale = (v_linf > 1e-6f) ? ((-m_sh0) / v_linf) : 1.0f;" if gauge_adaptive else ""}

            float best_v_err = INFINITY;
            uchar bz = 0u;
            uint bh = 0u, bm = 0u, bcm = 0u;
            float bwy = 0.0f, byy = 0.0f, bsid = 0.0f;

            for (uint ai = 0u; ai < n_alphas; ++ai) {{
                float alpha = {"alphas[ai] * a_scale" if gauge_adaptive else "alphas[ai] * m_sr"};
                float v_my = wn * alpha - m_sh0;
{cvp_blk}
                float wy = simd_sum(wv * cur_y);
                float yy = simd_sum(cur_y * cur_y);
                float s_opt = (yy > 1e-12f) ? (wy / yy) : 0.0f;
                float s_h = float(half(clamp(s_opt, 0.0f, 65504.0f)));
                float diff_v = wv - s_h * cur_y;
                float err_v = simd_sum(diff_v * diff_v);
                if (err_v < best_v_err) {{
                    best_v_err = err_v;
                    bz = uchar(my_z);
                    bh = wh;
                    bm = win_lane;
                    bcm = wcm;
                    bwy = wy;
                    byy = yy;
                    bsid = s_opt;
                }}
            }}
            mz[vi] = bz;
            mh[vi] = bh;
            mm[vi] = bm;
            ma[vi] = (lane == 0u) ? c_mask_to_rm_msg(bcm) : 0u;
            mwy[vi] = bwy;
            myy[vi] = byy;
            msid[vi] = bsid;
        }}

        float mode_err = INFINITY;
        half mode_s0 = half(0.0h);
        uint mode_qu = 0u;
        if (lane == 0u) {{
            int qc_base = 0;
            if (msid[0] > 1e-12f && msid[1] > 1e-12f) {{
                float lr = metal::log2(msid[1] / msid[0]);
                qc_base = clamp(int(metal::rint(lr * 16.0f)), -32, 31);
            }} else if (msid[0] <= 1e-12f && msid[1] > 1e-12f) {{
                qc_base = 31;
            }} else if (msid[0] > 1e-12f && msid[1] <= 1e-12f) {{
                qc_base = -32;
            }}
            int cands[4] = {{
                clamp(qc_base - 1, -32, 31),
                qc_base,
                clamp(qc_base + 1, -32, 31),
                0
            }};
            for (uint ci = 0u; ci < 4u; ++ci) {{
                uint qu = uint(cands[ci] & 63);
                float r = SUBGAIN_LUT[qu];
                float num = mwy[0] + r * mwy[1];
                float den = myy[0] + (r * r) * myy[1];
                float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
                half s0_h = half(clamp(s0_opt, 0.0f, 65504.0f));
                float s0_f = float(s0_h);
                float err_g = max(0.0f, ww_tot - 2.0f * s0_f * num + (s0_f * s0_f) * den);
                if (err_g < mode_err) {{
                    mode_err = err_g;
                    mode_s0 = s0_h;
                    mode_qu = qu;
                }}
            }}
        }}
        float mode_err_all = simd_broadcast(mode_err, 0u);
        if (mode_err_all < best_g_err) {{
            best_g_err = mode_err_all;
            win_z[0] = mz[0]; win_z[1] = mz[1];
            win_h[0] = mh[0]; win_h[1] = mh[1];
            win_m[0] = mm[0]; win_m[1] = mm[1];
            win_a[0] = ma[0]; win_a[1] = ma[1];
            win_s0 = mode_s0;
            win_qu = mode_qu;
            win_mode = mi;
        }}
    }}
"""
        else:
            search_blk = f"""
{dg_consts}
    float g_rms = metal::sqrt(ww_tot * (1.0f / 64.0f)) + 1e-12f;
    float wn0 = w0 / g_rms;
    float wn1 = w1 / g_rms;
    {"float g_linf = simd_max(metal::max(metal::fabs(wn0), metal::fabs(wn1)));" if gauge_adaptive else ""}

    float best_g_err = INFINITY;
    uchar win_z[2] = {{ 0u, 0u }};
    uint win_h[2] = {{ 0u, 0u }};
    uint win_m[2] = {{ 0u, 0u }};
    uint win_cm[2] = {{ 0u, 0u }};
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    uint win_mode = 0u;

    for (uint mi = 0u; mi < 2u; ++mi) {{
        float m_cz1 = (mi == 0u) ? M0_CZ1 : M1_CZ1;
        float m_cz2 = (mi == 0u) ? M0_CZ2 : M1_CZ2;
        float m_sh0 = (mi == 0u) ? M0_SH0 : M1_SH0;
        float m_sr  = (mi == 0u) ? M0_SR  : M1_SR;
        (void)m_sr;
        {"float a_scale = (g_linf > 1e-6f) ? ((-m_sh0) / g_linf) : 1.0f;" if gauge_adaptive else ""}

        for (uint ai = 0u; ai < n_alphas; ++ai) {{
            float alpha = {"alphas[ai] * a_scale" if gauge_adaptive else "alphas[ai] * m_sr"};
            uchar cz[2];
            uint ch[2], cm[2], ccm[2];
            float cy[2];

            for (uint vi = 0u; vi < 2u; ++vi) {{
                float v_my = ((vi == 0u) ? wn0 : wn1) * alpha - m_sh0;
{cvp_blk}
                cz[vi] = uchar(my_z);
                ch[vi] = wh;
                cm[vi] = win_lane;
                ccm[vi] = wcm;
                cy[vi] = cur_y;
            }}
            float num = simd_sum(w0 * cy[0] + w1 * cy[1]);
            float den = simd_sum(cy[0] * cy[0] + cy[1] * cy[1]);
            float s_opt = (den > 1e-12f) ? (num / den) : 0.0f;
            half s_f16 = half(clamp(s_opt, 0.0f, 65504.0f));
            float sf = float(s_f16);
            float d0e = w0 - sf * cy[0];
            float d1e = w1 - sf * cy[1];
            float g_err = simd_sum(d0e * d0e + d1e * d1e);
            if (g_err < best_g_err) {{
                best_g_err = g_err;
                win_z[0] = cz[0]; win_z[1] = cz[1];
                win_h[0] = ch[0]; win_h[1] = ch[1];
                win_m[0] = cm[0]; win_m[1] = cm[1];
                win_cm[0] = ccm[0]; win_cm[1] = ccm[1];
                win_s0 = s_f16;
                win_mode = mi;
            }}
        }}
    }}
    uint win_a[2];
    win_a[0] = (lane == 0u) ? c_mask_to_rm_msg(win_cm[0]) : 0u;
    win_a[1] = (lane == 0u) ? c_mask_to_rm_msg(win_cm[1]) : 0u;
"""
    elif use_subgain:
        search_blk = f"""
    uchar win_z[2];
    uint win_h[2], win_m[2], win_a[2];
    float win_wy[2], win_yy[2], win_sid[2];

    for (uint vi = 0u; vi < 2u; ++vi) {{
        float wv = (vi == 0u) ? w0 : w1;
        float v_ss = simd_sum(wv * wv);
        float v_rms = metal::sqrt(v_ss * (1.0f / 32.0f)) + 1e-12f;
        float wn = wv / v_rms;
        {"float v_linf = simd_max(metal::fabs(wn)); float a_scale = (v_linf > 1e-6f) ? ((-shift_base) / v_linf) : 1.0f;" if gauge_adaptive else ""}

        float best_v_err = INFINITY;
        uchar bz = 0u;
        uint bh = 0u, bm = 0u, bcm = 0u;
        float bwy = 0.0f, byy = 0.0f, bsid = 0.0f;

        for (uint ai = 0u; ai < n_alphas; ++ai) {{
            float alpha = {"alphas[ai] * a_scale" if gauge_adaptive else "alphas[ai]"};
            float v_my = wn * alpha - shift_base;
{cvp_blk}
            float wy = simd_sum(wv * cur_y);
            float yy = simd_sum(cur_y * cur_y);
            float s_opt = (yy > 1e-12f) ? (wy / yy) : 0.0f;
            float s_h = float(half(clamp(s_opt, -65504.0f, 65504.0f)));
            float diff_v = wv - s_h * cur_y;
            float err_v = simd_sum(diff_v * diff_v);
            if (err_v < best_v_err) {{
                best_v_err = err_v;
                bz = uchar(my_z);
                bh = wh;
                bm = win_lane;
                bcm = wcm;
                bwy = wy;
                byy = yy;
                bsid = s_opt;
            }}
        }}
        win_z[vi] = bz;
        win_h[vi] = bh;
        win_m[vi] = bm;
        win_a[vi] = (lane == 0u) ? c_mask_to_rm_msg(bcm) : 0u;
        win_wy[vi] = bwy;
        win_yy[vi] = byy;
        win_sid[vi] = bsid;
    }}

    float best_g_err = INFINITY;
    half win_s0 = half(0.0h);
    uint win_qu = 0u;
    if (lane == 0u) {{
        int qc_base = 0;
        if (win_sid[0] > 1e-12f && win_sid[1] > 1e-12f) {{
            float lr = metal::log2(win_sid[1] / win_sid[0]);
            qc_base = clamp(int(metal::rint(lr * 16.0f)), -32, 31);
        }} else if (win_sid[0] <= 1e-12f && win_sid[1] > 1e-12f) {{
            qc_base = 31;
        }} else if (win_sid[0] > 1e-12f && win_sid[1] <= 1e-12f) {{
            qc_base = -32;
        }}
        int cands[4] = {{
            clamp(qc_base - 1, -32, 31),
            qc_base,
            clamp(qc_base + 1, -32, 31),
            0
        }};
        for (uint ci = 0u; ci < 4u; ++ci) {{
            uint qu = uint(cands[ci] & 63);
            float r = SUBGAIN_LUT[qu];
            float num = win_wy[0] + r * win_wy[1];
            float den = win_yy[0] + (r * r) * win_yy[1];
            float s0_opt = (den > 1e-12f) ? (num / den) : 0.0f;
            half s0_h = half(clamp(s0_opt, -65504.0f, 65504.0f));
            float s0_f = float(s0_h);
            float err_g = max(0.0f, ww_tot - 2.0f * s0_f * num + (s0_f * s0_f) * den);
            if (err_g < best_g_err) {{
                best_g_err = err_g;
                win_s0 = s0_h;
                win_qu = qu;
            }}
        }}
    }}
"""
    else:
        search_blk = f"""
    float g_rms = metal::sqrt(ww_tot * (1.0f / 64.0f)) + 1e-12f;
    float wn0 = w0 / g_rms;
    float wn1 = w1 / g_rms;
    {"float g_linf = simd_max(metal::max(metal::fabs(wn0), metal::fabs(wn1))); float a_scale = (g_linf > 1e-6f) ? ((-shift_base) / g_linf) : 1.0f;" if gauge_adaptive else ""}

    float best_g_err = INFINITY;
    uchar win_z[2] = {{ 0u, 0u }};
    uint win_h[2] = {{ 0u, 0u }};
    uint win_m[2] = {{ 0u, 0u }};
    uint win_cm[2] = {{ 0u, 0u }};
    half win_s0 = half(0.0h);
    uint win_qu = 0u;

    for (uint ai = 0u; ai < n_alphas; ++ai) {{
        float alpha = {"alphas[ai] * a_scale" if gauge_adaptive else "alphas[ai]"};
        uchar cz[2];
        uint ch[2], cm[2], ccm[2];
        float cy[2];

        for (uint vi = 0u; vi < 2u; ++vi) {{
            float v_my = ((vi == 0u) ? wn0 : wn1) * alpha - shift_base;
{cvp_blk}
            cz[vi] = uchar(my_z);
            ch[vi] = wh;
            cm[vi] = win_lane;
            ccm[vi] = wcm;
            cy[vi] = cur_y;
        }}
        float num = simd_sum(w0 * cy[0] + w1 * cy[1]);
        float den = simd_sum(cy[0] * cy[0] + cy[1] * cy[1]);
        float s_opt = (den > 1e-12f) ? (num / den) : 0.0f;
        half s_f16 = half(clamp(s_opt, -65504.0f, 65504.0f));
        float sf = float(s_f16);
        float d0e = w0 - sf * cy[0];
        float d1e = w1 - sf * cy[1];
        float g_err = simd_sum(d0e * d0e + d1e * d1e);
        if (g_err < best_g_err) {{
            best_g_err = g_err;
            win_z[0] = cz[0]; win_z[1] = cz[1];
            win_h[0] = ch[0]; win_h[1] = ch[1];
            win_m[0] = cm[0]; win_m[1] = cm[1];
            win_cm[0] = ccm[0]; win_cm[1] = ccm[1];
            win_s0 = s_f16;
        }}
    }}
    uint win_a[2];
    win_a[0] = (lane == 0u) ? c_mask_to_rm_msg(win_cm[0]) : 0u;
    win_a[1] = (lane == 0u) ? c_mask_to_rm_msg(win_cm[1]) : 0u;
"""

    if box_bits == 3:
        extra_planes = ""
        extra_writes = ""
    elif box_bits == 4:
        extra_planes = """
    uint z0_msb = simd_or(((z0_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z1_msb = simd_or(((z1_val & 2u) != 0u) ? (1u << lane) : 0u);
"""
        extra_writes = """
        out_fused[off + 4u] = z0_msb;
        out_fused[off + 5u] = z1_msb;
"""
    else:
        extra_planes = """
    uint z0_mid = simd_or(((z0_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z1_mid = simd_or(((z1_val & 2u) != 0u) ? (1u << lane) : 0u);
    uint z0_msb = simd_or(((z0_val & 4u) != 0u) ? (1u << lane) : 0u);
    uint z1_msb = simd_or(((z1_val & 4u) != 0u) ? (1u << lane) : 0u);
"""
        extra_writes = """
        out_fused[off + 4u] = z0_mid;
        out_fused[off + 5u] = z1_mid;
        out_fused[off + 6u] = z0_msb;
        out_fused[off + 7u] = z1_msb;
"""

    w3_s0_expr = (
        "((uint(as_type<ushort>(win_s0)) & 0x7FFFu) | ((win_mode & 1u) << 15u))"
        if dual_grid
        else "uint(as_type<ushort>(win_s0))"
    )
    src = f"""
    constexpr uint NUM_SG = {num_sg}u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_groups = params[0];
    uint z_max_u = params[1];
    float z_hi = float(z_max_u);
    float shift_base = as_type<float>(params[2]);
    uint n_alphas = params[3];
    (void)z_max_u; (void)z_hi; (void)shift_base;

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (g >= n_groups) return;

    float w0 = float(w_in[(size_t)g * 64u + lane]);
    float w1 = float(w_in[(size_t)g * 64u + 32u + lane]);
    {fwht_stmt}
    float ww_tot = simd_sum(w0 * w0 + w1 * w1);

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;
{search_blk}

    uint z0_val = uint(win_z[0]);
    uint z1_val = uint(win_z[1]);
    uint z0_lsb_31 = simd_or(((z0_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
    uint z1_lsb_31 = simd_or(((z1_val & 1u) != 0u && lane < 31u) ? (1u << lane) : 0u);
{extra_planes}
    if (lane == 0u) {{
        uint w0_o = z0_lsb_31 | ((win_h[0] & 1u) << 31u);
        uint w1_o = z1_lsb_31 | ((win_h[1] & 1u) << 31u);
        uint w2_o = (win_a[0] & 0xFFFFu) | ((win_a[1] & 0xFFFFu) << 16u);
        uint w3_o = {w3_s0_expr}
                  | ((win_m[0] & 31u) << 16u)
                  | ((win_m[1] & 31u) << 21u)
                  | ((win_qu & 63u) << 26u);
        size_t off = (size_t)g * {wpg}u;
        out_fused[off + 0u] = w0_o;
        out_fused[off + 1u] = w1_o;
        out_fused[off + 2u] = w2_o;
        out_fused[off + 3u] = w3_o;
{extra_writes}
        stats[(size_t)g * 2u + 0u] = ww_tot;
        stats[(size_t)g * 2u + 1u] = best_g_err;
    }}
"""
    tag = (
        f"l5_enc_{encoder_mode}_r{box_bits}_fwht{int(apply_fwht64)}"
        f"_sub{int(use_subgain)}_sg{num_sg}_ga{int(gauge_adaptive)}_dg{int(dual_grid)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["w_in", "alphas", "params"],
        output_names=["out_fused", "stats"],
        source=src,
        header=_build_enc_metal_header(),
        ensure_row_contiguous=True,
    )
    _ENC_KERNELS[key] = kern
    return kern


@dataclass(frozen=True)
class L5QuantLayerStats:
    """Quantization distortion, bitrate, and timing metrics for a fused-g64 ``L_5`` layer."""

    sig_sq: float
    err_sq: float
    sqnr_db: float
    effective_bpw: float
    transform_sec: float
    quant_sec: float


def _quantize_l5_gpu_chunk(
    w_2d: mx.array,
    *,
    box_bits: int,
    encoder_mode: str,
    input_transform: str,
    rht_sign_bits: mx.array | None,
    rht_seed: int,
    rht_block_size: int,
    use_subgain: bool,
    symmetric: bool,
    alpha_grid: tuple[float, ...],
    gauge_adaptive: bool = False,
    dual_grid: bool = False,
    return_stats: bool,
) -> tuple[mx.array, float, float, float, float]:
    n_rows, k_dim = int(w_2d.shape[0]), int(w_2d.shape[1])
    num_groups_per_row = k_dim // L5_GROUP_SIZE
    total_groups = n_rows * num_groups_per_row
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]

    t0 = time.perf_counter()
    if input_transform == "rht4096":
        w_in = rht4096_metal(
            w_2d,
            sign_bits=rht_sign_bits,
            seed=rht_seed,
            block_size=rht_block_size,
            out_dtype=mx.float32,  # guard: allow-fp32
        )
        apply_fwht64 = False
    elif input_transform == "fwht64":
        w_in = w_2d
        apply_fwht64 = True
    else:
        w_in = w_2d
        apply_fwht64 = False
    t1 = time.perf_counter()

    z_max = (1 << (box_bits - 2)) - 1
    shift0, _ = _shift_constants(box_bits, symmetric)
    shift_bits = struct.unpack("I", struct.pack("f", float(shift0)))[0]
    alphas_mx = _get_alphas_mx(alpha_grid)
    params_mx = _get_u32_params(total_groups, z_max, shift_bits, len(alpha_grid))

    num_sg = 4
    tg = num_sg * 32
    grid_x = ((total_groups * 32 + tg - 1) // tg) * tg
    kern = _get_l5_fused_enc_kernel(
        encoder_mode=encoder_mode,
        box_bits=box_bits,
        apply_fwht64=apply_fwht64,
        use_subgain=use_subgain,
        num_sg=num_sg,
        gauge_adaptive=gauge_adaptive,
        dual_grid=dual_grid,
    )
    out_fused, stats = kern(  # guard: allow-fp32
        inputs=[w_in.reshape(total_groups, L5_GROUP_SIZE), alphas_mx, params_mx],
        template=[("T", w_in.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_rows, num_groups_per_row * wpg), (total_groups, 2)],
        output_dtypes=[mx.uint32, mx.float32],  # guard: allow-fp32
    )
    if not return_stats:
        mx.eval(out_fused)  # guard: allow-eval
        t2 = time.perf_counter()
        return out_fused, 0.0, 0.0, t1 - t0, t2 - t1

    sig_sum = mx.sum(stats[:, 0])
    err_sum = mx.sum(stats[:, 1])
    mx.eval(out_fused, sig_sum, err_sum)  # guard: allow-eval
    t2 = time.perf_counter()
    return out_fused, float(sig_sum.item()), float(err_sum.item()), t1 - t0, t2 - t1


def _resolve_l5_input_transform(input_transform: str, *, h_diag: Any | None = None) -> str:
    """Resolve ``input_transform='auto'`` to ``'none'`` when ``h_diag`` is supplied, else ``'fwht64'``."""
    if input_transform == "auto":
        return "none" if h_diag is not None else "fwht64"
    return _validate_input_transform(input_transform)


def quantize_l5_layer_weights(
    w: mx.array | np.ndarray,
    *,
    box_bits: int = DEFAULT_L5_BOX_BITS,
    encoder_mode: str = "fast",
    input_transform: str = "auto",
    rht_sign_bits: mx.array | None = None,
    rht_seed: int = DEFAULT_L5_RHT_SEED,
    rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
    use_subgain: bool = True,
    symmetric: bool = True,
    dual_grid: bool | str = False,
    alpha_grid: tuple[float, ...] | None = None,
    chunk_rows: int = 8192,
    return_stats: bool = False,
    h_diag: Any | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> mx.array | tuple[mx.array, L5QuantLayerStats]:
    """Quantize 2D ``(N, K)`` or 3D ``(E, N, K)`` weights into headerless bit-planed fused-g64 ``L_5`` ``uint32``.

    Defaults to exact raw-buffer symmetry with headerless decoders (`qmm_l5`, `gather_qmm_l5*`,
    `dequantize_l5_fused_g64_np`, `write_l5_manifest`):
      - ``box_bits=4`` (``3.000 bpw`` exact; ``box_bits=5`` gives ``4.000 bpw`` exact),
      - ``encoder_mode="fast"`` (``B2_4x2`` Plotkin-Dumer ``L=8``, ``<= 0.0001 dB`` loss vs exact CVP),
      - ``use_subgain=True`` (mandatory zero-byte 6-bit relative log-ratio sub-gain),
      - ``dual_grid=False`` (accepts ``True`` or ``"auto"`` -> ``True`` for symmetric ``box_bits in {4, 5}``;
        self-describing factories `L5Linear.from_linear`, `L5ExpertProjection.from_weight`,
        `FastL5SwitchGLUAdapter.from_switch_glu`, and `save_l5_model_dir` default to ``dual_grid="auto"``),
      - ``input_transform="auto"`` (resolves to ``"none"`` when ``h_diag`` is provided, else ``"fwht64"``;
        explicit ``input_transform="fwht64"`` alongside ``h_diag`` still fails closed with ``ValueError``).
    """
    r = _validate_box_bits(box_bits)
    dg = _resolve_dual_grid(r, dual_grid, symmetric=symmetric)
    enc_mode = _validate_encoder_mode(encoder_mode)
    in_tf = _resolve_l5_input_transform(input_transform, h_diag=h_diag)

    w_mx = w if isinstance(w, mx.array) else mx.array(w)
    if w_mx.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (N, K) or 3D (E, N, K) weight tensor, got shape {w_mx.shape}")
    orig_prefix = tuple(int(d) for d in w_mx.shape[:-1])
    k_dim = int(w_mx.shape[-1])
    if k_dim % L5_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {L5_GROUP_SIZE}")
    if in_tf == "rht4096" and k_dim % int(rht_block_size) != 0:
        raise ValueError(f"K={k_dim} must be divisible by rht_block_size={rht_block_size}")
    if h_diag is not None:
        if r not in (4, 5) or in_tf != "none":
            raise ValueError(
                "Weighted CVP (h_diag) in quantize_l5_layer_weights requires "
                f"box_bits in {{4, 5}} and input_transform='none'; got box_bits={r}, dual_grid={dg}, input_transform={in_tf!r}"
            )
        t0 = time.perf_counter()
        if r == 4 and not dg:
            from .weighted_cvp import quantize_l5_r4_weighted_cvp

            fused_mx = quantize_l5_r4_weighted_cvp(
                w_mx,
                h_diag,
                symmetric=symmetric,
                alpha_grid=alpha_grid,
                use_subgain=use_subgain,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                return_mlx=True,
            )
        else:
            from .weighted_cvp import quantize_l5_weighted_cvp_stacked

            fused_mx = quantize_l5_weighted_cvp_stacked(
                w_mx,
                h_diag,
                box_bits=r,
                dual_grid=dg,
                symmetric=symmetric,
                use_subgain=use_subgain,
                gauge_mode="rms",
                alpha_grid=alpha_grid,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                return_mlx=True,
            )
        mx.eval(fused_mx)  # guard: allow-eval
        t1 = time.perf_counter()
        if not return_stats:
            return fused_mx
        w_f32 = w_mx.astype(mx.float32)  # guard: allow-fp32
        mx.eval(w_f32)  # guard: allow-eval
        w_np = np.asarray(w_f32, dtype=np.float32)
        deq = dequantize_l5_fused_g64_np(
            np.asarray(fused_mx), box_bits=r, symmetric=symmetric, use_subgain=use_subgain, dual_grid=dg
        )
        sig_val = float(np.sum(w_np.astype(np.float64) ** 2))
        err_val = float(np.sum((w_np.astype(np.float64) - deq.astype(np.float64)) ** 2))
        sqnr = 10.0 * math.log10(sig_val / max(err_val, 1e-30))
        return fused_mx, L5QuantLayerStats(
            sig_sq=sig_val,
            err_sq=err_val,
            sqnr_db=sqnr,
            effective_bpw=L5_FUSED_BPW[r],
            transform_sec=0.0,
            quant_sec=t1 - t0,
        )

    use_gauge_r5 = alpha_grid is None and r == 5 and symmetric
    eff_grid = (
        DEFAULT_L5_GAUGE_MULTS_R5
        if use_gauge_r5
        else (_default_alpha_grid(r) if alpha_grid is None else tuple(float(a) for a in alpha_grid))
    )
    wpg = L5_FUSED_WORDS_PER_G64[r]
    out_words = (k_dim // L5_GROUP_SIZE) * wpg
    out_shape = (*orig_prefix, out_words)
    n_rows = int(math.prod(orig_prefix))
    if n_rows == 0:
        empty = mx.zeros(out_shape, dtype=mx.uint32)
        if not return_stats:
            return empty
        return empty, L5QuantLayerStats(0.0, 0.0, 0.0, L5_FUSED_BPW[r], 0.0, 0.0)

    w_2d = w_mx.reshape(n_rows, k_dim)
    eff_sb = (
        make_rht_sign_bits(rht_block_size, seed=rht_seed)
        if (in_tf == "rht4096" and rht_sign_bits is None)
        else rht_sign_bits
    )

    if _metal_active():
        if chunk_rows <= 0 or chunk_rows >= n_rows:
            fused_2d, sig_v, err_v, tf_s, q_s = _quantize_l5_gpu_chunk(
                w_2d,
                box_bits=r,
                encoder_mode=enc_mode,
                input_transform=in_tf,
                rht_sign_bits=eff_sb,
                rht_seed=rht_seed,
                rht_block_size=rht_block_size,
                use_subgain=use_subgain,
                symmetric=symmetric,
                alpha_grid=eff_grid,
                gauge_adaptive=use_gauge_r5,
                dual_grid=dg,
                return_stats=return_stats,
            )
            fused = fused_2d.reshape(out_shape)
        else:
            parts: list[mx.array] = []
            sig_v = 0.0
            err_v = 0.0
            tf_s = 0.0
            q_s = 0.0
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(n_rows, r0 + chunk_rows)
                f_p, s_p, e_p, t_p, q_p = _quantize_l5_gpu_chunk(
                    w_2d[r0:r1],
                    box_bits=r,
                    encoder_mode=enc_mode,
                    input_transform=in_tf,
                    rht_sign_bits=eff_sb,
                    rht_seed=rht_seed,
                    rht_block_size=rht_block_size,
                    use_subgain=use_subgain,
                    symmetric=symmetric,
                    alpha_grid=eff_grid,
                    gauge_adaptive=use_gauge_r5,
                    dual_grid=dg,
                    return_stats=return_stats,
                )
                parts.append(f_p)
                sig_v += s_p
                err_v += e_p
                tf_s += t_p
                q_s += q_p
            fused = mx.concatenate(parts, axis=0).reshape(out_shape)
            mx.eval(fused)  # guard: allow-eval

        if not return_stats:
            return fused
        sqnr = 10.0 * math.log10(sig_v / max(err_v, 1e-30))
        return fused, L5QuantLayerStats(
            sig_sq=sig_v,
            err_sq=err_v,
            sqnr_db=sqnr,
            effective_bpw=L5_FUSED_BPW[r],
            transform_sec=tf_s,
            quant_sec=q_s,
        )

    # Pure-CPU fallback (zero Metal GPU execution)
    t0 = time.perf_counter()
    if in_tf == "fwht64":
        w_rot = fwht64_metal(w_2d, out_dtype=mx.float32)  # guard: allow-fp32
        mx.eval(w_rot)  # guard: allow-eval
        w_np = np.asarray(w_rot, dtype=np.float32)
    elif in_tf == "rht4096":
        w_rot = rht4096_metal(
            w_2d,
            sign_bits=eff_sb,
            seed=rht_seed,
            block_size=rht_block_size,
            out_dtype=mx.float32,  # guard: allow-fp32
        )
        mx.eval(w_rot)  # guard: allow-eval
        w_np = np.asarray(w_rot, dtype=np.float32)
    else:
        w_f32 = w_2d.astype(mx.float32)  # guard: allow-fp32
        mx.eval(w_f32)  # guard: allow-eval
        w_np = np.asarray(w_f32, dtype=np.float32)
    t1 = time.perf_counter()

    fused_np = quantize_l5_fused_g64_np(
        w_np,
        box_bits=r,
        symmetric=symmetric,
        alpha_grid=None if alpha_grid is None else tuple(float(a) for a in alpha_grid),
        fwht_block=0,
        use_subgain=use_subgain,
        mode=enc_mode,
        dual_grid=dg,
    )
    fused_mx = mx.array(fused_np, dtype=mx.uint32).reshape(out_shape)
    mx.eval(fused_mx)  # guard: allow-eval
    t2 = time.perf_counter()
    if not return_stats:
        return fused_mx

    deq = dequantize_l5_fused_g64_np(
        fused_np, box_bits=r, symmetric=symmetric, use_subgain=use_subgain, dual_grid=dg
    )
    sig_val = float(np.sum(w_np.astype(np.float64) ** 2))
    err_val = float(np.sum((w_np.astype(np.float64) - deq.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig_val / max(err_val, 1e-30))
    return fused_mx, L5QuantLayerStats(
        sig_sq=sig_val,
        err_sq=err_val,
        sqnr_db=sqnr,
        effective_bpw=L5_FUSED_BPW[r],
        transform_sec=t1 - t0,
        quant_sec=t2 - t1,
    )


# ---------------------------------------------------------------------------
# 3. Zero-TG-SRAM Pure-FP32 `B_sep` QMV Decode Kernel (`gather_qmm_l5`)
# ---------------------------------------------------------------------------


def _build_decode_header() -> str:
    global _DECODE_HEADER_CACHE
    if _DECODE_HEADER_CACHE is not None:
        return _DECODE_HEADER_CACHE
    const_tables = _l5_const_tables_metal_snippet()
    _DECODE_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;
{const_tables}

inline float4 load_x4(const device half* p) {{
    return float4(*reinterpret_cast<const device half4*>(p));
}}

inline float4 load_x4(const constant half* p) {{
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}}

inline float4 load_x4(const device bfloat16_t* p) {{
    uint2 raw = *reinterpret_cast<const device uint2*>(p);
    return float4(
        as_type<float>(raw.x << 16),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}}

inline float4 load_x4(const constant bfloat16_t* p) {{
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}}

inline float4 load_x4(const device float* p) {{
    return *reinterpret_cast<const device float4*>(p);
}}

inline float4 load_x4(const constant float* p) {{
    return float4(p[0], p[1], p[2], p[3]);
}}

inline uint2 l5_load_u2(const device uint* p) {{
    return *reinterpret_cast<const device uint2*>(p);
}}

inline uint2 l5_load_u2(const constant uint* p) {{
    return uint2(p[0], p[1]);
}}

inline uint4 l5_load_u4(const device uint* p) {{
    return *reinterpret_cast<const device uint4*>(p);
}}

inline uint4 l5_load_u4(const constant uint* p) {{
    return uint4(p[0], p[1], p[2], p[3]);
}}

inline float dot4_select_f4(uint nib, float4 xv) {{
    float a = ((nib & 1u) ? xv.x : 0.0f) + ((nib & 2u) ? xv.y : 0.0f);
    float b = ((nib & 4u) ? xv.z : 0.0f) + ((nib & 8u) ? xv.w : 0.0f);
    return a + b;
}}

// Bitwise IEEE-754 NaN detector (safe even under Metal fast-math where `isnan`/`fmaxnm` may drop NaNs).
inline uint l5_is_nan4(float4 xv) {{
    return (((as_type<uint>(xv.x) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.y) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.z) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.w) & 0x7FFFFFFFu) > 0x7F800000u)) ? 1u : 0u;
}}

// Per-half max-scaled 15-bit integer-exact nibble LUT builder (2 threads/chunk: hi=0..1).
// Quantizes only (q0..q3) in [-8191, +8191] so every 4-term subset sum fits losslessly in short.
inline int fill_lut16_i16_fast_half(float4 xv, float inv_s, uint hi, threadgroup short* dst) {{
    int q0 = int(rint(xv.x * inv_s));
    int q1 = int(rint(xv.y * inv_s));
    int q2 = int(rint(xv.z * inv_s));
    int q01 = q0 + q1;
    if (hi == 0u) {{
        dst[0] = short(0);        dst[1] = short(q0);
        dst[2] = short(q1);       dst[3] = short(q01);
        dst[4] = short(q2);       dst[5] = short(q0 + q2);
        dst[6] = short(q1 + q2);  dst[7] = short(q01 + q2);
        return 0;
    }}
    int q3 = int(rint(xv.w * inv_s));
    int q23 = q2 + q3;
    dst[ 8] = short(q3);       dst[ 9] = short(q0 + q3);
    dst[10] = short(q1 + q3);  dst[11] = short(q01 + q3);
    dst[12] = short(q23);      dst[13] = short(q0 + q23);
    dst[14] = short(q1 + q23); dst[15] = short(q01 + q23);
    return q01 + q23;
}}

inline int dot_mask_lut16_i16_int(uint mask, const threadgroup short* t) {{
    int s0 = int(t[  0u + ((mask      ) & 0xFu)]) + int(t[ 16u + ((mask >>  4u) & 0xFu)]);
    int s1 = int(t[ 32u + ((mask >>  8u) & 0xFu)]) + int(t[ 48u + ((mask >> 12u) & 0xFu)]);
    int s2 = int(t[ 64u + ((mask >> 16u) & 0xFu)]) + int(t[ 80u + ((mask >> 20u) & 0xFu)]);
    int s3 = int(t[ 96u + ((mask >> 24u) & 0xFu)]) + int(t[112u + ((mask >> 28u)       )]);
    return (s0 + s1) + (s2 + s3);
}}

// Strided 15-bit integer-exact 16-entry LUT builder for token-interleaved short2/short4 MT-LUTs.
template <uint STRIDE>
inline int fill_lut16_i16_strided(float4 xv, float inv_s, threadgroup short* dst) {{
    int q0 = int(rint(xv.x * inv_s));
    int q1 = int(rint(xv.y * inv_s));
    int q2 = int(rint(xv.z * inv_s));
    int q3 = int(rint(xv.w * inv_s));
    int q01 = q0 + q1;
    int q23 = q2 + q3;
    dst[ 0u * STRIDE] = short(0);        dst[ 1u * STRIDE] = short(q0);
    dst[ 2u * STRIDE] = short(q1);       dst[ 3u * STRIDE] = short(q01);
    dst[ 4u * STRIDE] = short(q2);       dst[ 5u * STRIDE] = short(q0 + q2);
    dst[ 6u * STRIDE] = short(q1 + q2);  dst[ 7u * STRIDE] = short(q01 + q2);
    dst[ 8u * STRIDE] = short(q3);       dst[ 9u * STRIDE] = short(q0 + q3);
    dst[10u * STRIDE] = short(q1 + q3);  dst[11u * STRIDE] = short(q01 + q3);
    dst[12u * STRIDE] = short(q23);      dst[13u * STRIDE] = short(q0 + q23);
    dst[14u * STRIDE] = short(q1 + q23); dst[15u * STRIDE] = short(q01 + q23);
    return q01 + q23;
}}

inline int2 dot_mask_lut16_i16_int2(uint mask, const threadgroup short2* t) {{
    int2 s0 = int2(t[  0u + ((mask      ) & 0xFu)]) + int2(t[ 16u + ((mask >>  4u) & 0xFu)]);
    int2 s1 = int2(t[ 32u + ((mask >>  8u) & 0xFu)]) + int2(t[ 48u + ((mask >> 12u) & 0xFu)]);
    int2 s2 = int2(t[ 64u + ((mask >> 16u) & 0xFu)]) + int2(t[ 80u + ((mask >> 20u) & 0xFu)]);
    int2 s3 = int2(t[ 96u + ((mask >> 24u) & 0xFu)]) + int2(t[112u + ((mask >> 28u)       )]);
    return (s0 + s1) + (s2 + s3);
}}

inline int3 dot_mask_lut16_i16_int3(uint mask, const threadgroup short4* t) {{
    int3 s0 = int3(t[  0u + ((mask      ) & 0xFu)].xyz) + int3(t[ 16u + ((mask >>  4u) & 0xFu)].xyz);
    int3 s1 = int3(t[ 32u + ((mask >>  8u) & 0xFu)].xyz) + int3(t[ 48u + ((mask >> 12u) & 0xFu)].xyz);
    int3 s2 = int3(t[ 64u + ((mask >> 16u) & 0xFu)].xyz) + int3(t[ 80u + ((mask >> 20u) & 0xFu)].xyz);
    int3 s3 = int3(t[ 96u + ((mask >> 24u) & 0xFu)].xyz) + int3(t[112u + ((mask >> 28u)       )].xyz);
    return (s0 + s1) + (s2 + s3);
}}

inline int4 dot_mask_lut16_i16_int4(uint mask, const threadgroup short4* t) {{
    int4 s0 = int4(t[  0u + ((mask      ) & 0xFu)]) + int4(t[ 16u + ((mask >>  4u) & 0xFu)]);
    int4 s1 = int4(t[ 32u + ((mask >>  8u) & 0xFu)]) + int4(t[ 48u + ((mask >> 12u) & 0xFu)]);
    int4 s2 = int4(t[ 64u + ((mask >> 16u) & 0xFu)]) + int4(t[ 80u + ((mask >> 20u) & 0xFu)]);
    int4 s3 = int4(t[ 96u + ((mask >> 24u) & 0xFu)]) + int4(t[112u + ((mask >> 28u)       )]);
    return (s0 + s1) + (s2 + s3);
}}
"""
    return _DECODE_HEADER_CACHE


def _emit_load_g64(box_bits: int, r: int, ptr_expr: str, indent: str = "        ") -> str:
    if box_bits == 3:
        return (
            f"{indent}uint4 q_{r} = l5_load_u4({ptr_expr});\n"
            f"{indent}uint w0_{r} = q_{r}.x, w1_{r} = q_{r}.y, w2_{r} = q_{r}.z, w3_{r} = q_{r}.w;\n"
        )
    if box_bits == 4:
        return (
            f"{indent}auto p2_{r} = ({ptr_expr});\n"
            f"{indent}uint2 qa_{r} = l5_load_u2(p2_{r}), qb_{r} = l5_load_u2(p2_{r} + 2u), qc_{r} = l5_load_u2(p2_{r} + 4u);\n"
            f"{indent}uint w0_{r} = qa_{r}.x, w1_{r} = qa_{r}.y, w2_{r} = qb_{r}.x, w3_{r} = qb_{r}.y;\n"
            f"{indent}uint z0m_{r} = qc_{r}.x, z1m_{r} = qc_{r}.y;\n"
        )
    return (
        f"{indent}auto p4_{r} = ({ptr_expr});\n"
        f"{indent}uint4 qa_{r} = l5_load_u4(p4_{r}), qb_{r} = l5_load_u4(p4_{r} + 4u);\n"
        f"{indent}uint w0_{r} = qa_{r}.x, w1_{r} = qa_{r}.y, w2_{r} = qa_{r}.z, w3_{r} = qa_{r}.w;\n"
        f"{indent}uint z0mid_{r} = qb_{r}.x, z1mid_{r} = qb_{r}.y, z0m_{r} = qb_{r}.z, z1m_{r} = qb_{r}.w;\n"
    )


def _emit_reduce_klanes(k_lanes: int, rn: int, prefix: str = "acc") -> str:
    if k_lanes == 1:
        return ""
    if k_lanes == 32:
        return "\n".join(f"    {prefix}{r} = simd_sum({prefix}{r});" for r in range(rn))
    lines: list[str] = []
    step = k_lanes >> 1
    while step >= 1:
        for r in range(rn):
            lines.append(f"    {prefix}{r} += simd_shuffle_xor({prefix}{r}, {step});")
        step >>= 1
    return "\n".join(lines)


def _emit_b_sep_half(
    box_bits: int,
    half_idx: int,
    rn: int,
    use_subgain: bool,
    dual_grid: bool = False,
) -> str:
    lines = [f"        {{ // half {half_idx}"]
    for r in range(rn):
        w0 = f"w{half_idx}_{r}"
        w2 = f"w2_{r}"
        w3 = f"w3_{r}"
        a_expr = f"({w2} & 0xFFFFu)" if half_idx == 0 else f"({w2} >> 16)"
        m_expr = f"(({w3} >> 16) & 31u)" if half_idx == 0 else f"(({w3} >> 21) & 31u)"
        lines.append(f"            uint b_{r}, z0_{r};")
        lines.append(f"            recover_l5_const({a_expr}, {m_expr}, ({w0} & 0x7FFFFFFFu), b_{r}, z0_{r});")
        lines.append(f"            float db_{r} = 0.0f, dz0_{r} = 0.0f;")
        if box_bits == 4:
            lines.append(f"            float dz1_{r} = 0.0f;")
        elif box_bits == 5:
            lines.append(f"            float dz1_{r} = 0.0f, dz2_{r} = 0.0f;")

    lines.append("            float xsum = 0.0f;")
    lines.append(f"            auto x_half = x_grp + {half_idx * 32}u;")
    lines.append("            #pragma clang loop unroll(disable)")
    lines.append("            for (uint ch = 0u; ch < 8u; ++ch) {")
    lines.append("                float4 xv = load_x4(x_half + (ch << 2));")
    lines.append("                xsum += (xv.x + xv.y) + (xv.z + xv.w);")
    lines.append("                uint sh = ch << 2;")
    for r in range(rn):
        lines.append(f"                db_{r}  += dot4_select_f4(b_{r} >> sh, xv);")
        lines.append(f"                dz0_{r} += dot4_select_f4(z0_{r} >> sh, xv);")
        if box_bits == 4:
            lines.append(f"                dz1_{r} += dot4_select_f4(z{half_idx}m_{r} >> sh, xv);")
        elif box_bits == 5:
            lines.append(f"                dz1_{r} += dot4_select_f4(z{half_idx}mid_{r} >> sh, xv);")
            lines.append(f"                dz2_{r} += dot4_select_f4(z{half_idx}m_{r} >> sh, xv);")
    lines.append("            }")

    for r in range(rn):
        h_var = f"(w{half_idx}_{r} >> 31)"
        if dual_grid:
            if box_bits == 4:
                lines.append(
                    f"            float dv_{r} = fma({h_var} ? -2.5f : -3.5f, xsum, "
                    f"fma(2.0f, db_{r}, 4.0f * dz0_{r}));"
                )
                lines.append(
                    f"            dv_{r} = fma((w3_{r} & 0x8000u) ? M1_CZ1 : M0_CZ1, "
                    f"fma(-0.5f, xsum, dz1_{r}), dv_{r});"
                )
            elif box_bits == 5:
                lines.append(
                    f"            float dv_{r} = fma({h_var} ? -6.5f : -7.5f, xsum, "
                    f"fma(2.0f, db_{r}, 4.0f * dz0_{r}));"
                )
                lines.append(
                    f"            dv_{r} = fma(8.0f, dz1_{r}, "
                    f"fma((w3_{r} & 0x8000u) ? M1_CZ2 : M0_CZ2, fma(-0.5f, xsum, dz2_{r}), dv_{r}));"
                )
        else:
            lines.append(f"            float dv_{r} = fma({h_var} ? SHIFT1 : SHIFT0, xsum, fma(2.0f, db_{r}, 4.0f * dz0_{r}));")
            if box_bits == 4:
                lines.append(f"            dv_{r} = fma(8.0f, dz1_{r}, dv_{r});")
            elif box_bits == 5:
                lines.append(f"            dv_{r} = fma(8.0f, dz1_{r}, fma(16.0f, dz2_{r}, dv_{r}));")
        if half_idx == 0 or not use_subgain:
            lines.append(f"            acc{r} = fma(dv_{r}, sc_{r}, acc{r});")
        else:
            lines.append(f"            acc{r} = fma(dv_{r}, sc_{r} * SUBGAIN_LUT[w3_{r} >> 26], acc{r});")
    lines.append("        }")
    return "\n".join(lines)


def _bsep_config(box_bits: int, k_dim: int) -> tuple[int, int, int]:
    """Return optimal ``(k_lanes, rn, tg_simds)`` for Apple Silicon zero-spill ``B_sep`` QMV."""
    if box_bits == 3:
        return _select_k_lanes(k_dim, max_k_lanes=16), 4, 4
    if box_bits == 4:
        return _select_k_lanes(k_dim, max_k_lanes=32), 2, 4
    return _select_k_lanes(k_dim, max_k_lanes=32), 1, 4


def _get_l5_b_sep_kernel(
    *,
    box_bits: int,
    k_lanes: int,
    rn: int,
    tg_simds: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool = False,
) -> Any:
    key = (box_bits, k_lanes, rn, tg_simds, symmetric, use_subgain, dual_grid)
    kern = _BSEP_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    shift_consts = _dual_grid_metal_consts(box_bits, dual_grid, symmetric)

    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "    float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"
    load_lines = "\n".join(
        _emit_load_g64(box_bits, r, f"w_exp + ((size_t)r{r}_idx * num_groups + g_clamped) * {wpg}u")
        for r in range(rn)
    )
    sc_mask = " & 0x7FFFu" if dual_grid else ""
    sc_decls = "\n".join(
        f"        float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask}))) * g_mask;"
        for r in range(rn)
    )
    reduce_code = _emit_reduce_klanes(k_lanes, rn)
    store_lines = "\n".join(
        f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];

    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    if (row0 >= N) return;
{row_decls}

    uint tok = lhs_indices[task_idx];
    uint exp = rhs_indices[task_idx];
    uint num_groups = K >> 6;

    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);
    auto x_ptr = x + (size_t)tok * K;
{acc_decls}

    for (uint g_base = 0u; g_base < num_groups; g_base += K_LANES) {{
        uint g = g_base + lane_k;
        bool g_valid = (g < num_groups);
        uint g_clamped = g_valid ? g : 0u;
        float g_mask = g_valid ? 1.0f : 0.0f;
        auto x_grp = x_ptr + (size_t)g_clamped * 64u;
{load_lines}
{sc_decls}
{_emit_b_sep_half(box_bits, 0, rn, use_subgain, dual_grid)}
{_emit_b_sep_half(box_bits, 1, rn, use_subgain, dual_grid)}
    }}

{reduce_code}

    if (lane_k == 0u) {{
        device T* y_ptr = out + (size_t)task_idx * N;
{store_lines}
    }}
"""
    tag = (
        f"l5_bsep_r{box_bits}_kl{k_lanes}_rn{rn}_sg{tg_simds}"
        f"_sym{int(symmetric)}_sub{int(use_subgain)}_dg{int(dual_grid)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["x", "fused", "lhs_indices", "rhs_indices", "params"],
        output_names=["out"],
        source=src,
        header=_build_decode_header(),
        ensure_row_contiguous=True,
    )
    _BSEP_KERNELS[key] = kern
    return kern


def _should_use_bsep_lut(box_bits: int, dtype: mx.Dtype) -> bool:
    """Dispatch `L5-R3`/`R4`/`R5` BF16 & FP16 QMV to the zero-spill 15-bit integer-LUT kernel.

    Leaves exact FP32 reference calls on the zero-spill scalar `B_sep` kernel (`<= 1.5e-7` err).
    """
    return box_bits in (3, 4, 5) and dtype in (mx.bfloat16, mx.float16)


def _get_l5_b_sep_lut_kernel(
    *,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool = False,
) -> Any:
    """Double-buffered 4.25 KiB 15-bit activation-LUT `B_sep` QMV kernel (`kl=4, rn=2, sg=4`).

    Breaks the `R4`/`R5` BF16 register-spill + ALU wall (`21-29 GB/s -> 91-137 GB/s`,
    `4.46x` Core-12 geomean on M4 Pro) with zero weight-format changes, 1 barrier per 4 groups,
    builder-reduced `tg_xsum`, dual-row weight preload MLP, and 1-cycle integer accumulation.
    """
    key = (box_bits, symmetric, use_subgain, dual_grid)
    kern = _BSEP_LUT_KERNELS.get(key)
    if kern is not None:
        return kern

    k_lanes = 4
    subs_per_simd = 8
    rn = 2
    tg_simds = 4
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    shift_consts = _dual_grid_metal_consts(box_bits, dual_grid, symmetric)
    sc_mask = " & 0x7FFFu" if dual_grid else ""

    def _emit_dot(half_idx: int, r_var: int, t_ptr: str) -> str:
        lines = [
            f"                    int db_0  = dot_mask_lut16_i16_int(b_0, {t_ptr});",
            f"                    int dz0_0 = dot_mask_lut16_i16_int(z0_0, {t_ptr});",
        ]
        if box_bits == 4:
            lines.append(f"                    int dz1_0 = dot_mask_lut16_i16_int(z{half_idx}m_{r_var}, {t_ptr});")
        elif box_bits == 5:
            lines.append(f"                    int dz1_0 = dot_mask_lut16_i16_int(z{half_idx}mid_{r_var}, {t_ptr});")
            lines.append(f"                    int dz2_0 = dot_mask_lut16_i16_int(z{half_idx}m_{r_var}, {t_ptr});")
        return "\n".join(lines)

    def _emit_int_comb(half_idx: int, r_idx: int, xsum_var: str, hsc_var: str) -> str:
        w0 = f"w{half_idx}_{r_idx}"
        w3 = f"w3_{r_idx}"
        h_var = f"({w0} >> 31)"
        sc_eff = (
            f"(sc_{r_idx} * {hsc_var})"
            if (half_idx == 0 or not use_subgain)
            else f"(sc_{r_idx} * {hsc_var} * SUBGAIN_LUT[{w3} >> 26])"
        )
        if dual_grid:
            if box_bits == 4:
                return (
                    f"                    int dv2 = ({h_var} ? -5 : -7) * {xsum_var} + (db_0 << 2) + (dz0_0 << 3);\n"
                    f"                    float dv = fma(0.5f, float(dv2), "
                    f"(({w3} & 0x8000u) ? M1_CZ1 : M0_CZ1) * fma(-0.5f, float({xsum_var}), float(dz1_0)));\n"
                    f"                    acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
                )
            return (
                f"                    int dv2 = ({h_var} ? -13 : -15) * {xsum_var} + (db_0 << 2) + (dz0_0 << 3) + (dz1_0 << 4);\n"
                f"                    float dv = fma(0.5f, float(dv2), "
                f"(({w3} & 0x8000u) ? M1_CZ2 : M0_CZ2) * fma(-0.5f, float({xsum_var}), float(dz2_0)));\n"
                f"                    acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
            )
        if symmetric:
            s0_2 = -((1 << box_bits) - 1)
            s1_2 = s0_2 + 2
            extra = (
                " + (dz1_0 << 4)"
                if box_bits == 4
                else (" + (dz1_0 << 4) + (dz2_0 << 5)" if box_bits == 5 else "")
            )
            return (
                f"                    int dv2 = ({h_var} ? {s1_2} : {s0_2}) * {xsum_var} + (db_0 << 2) + (dz0_0 << 3){extra};\n"
                f"                    acc{r_idx} = fma(float(dv2), 0.5f * {sc_eff}, acc{r_idx});"
            )
        extra = (
            " + (dz1_0 << 3)"
            if box_bits == 4
            else (" + (dz1_0 << 3) + (dz2_0 << 4)" if box_bits == 5 else "")
        )
        return (
            f"                    int dv_i = ({h_var} ? {xsum_var} : 0) + (db_0 << 1) + (dz0_0 << 2){extra};\n"
            f"                    acc{r_idx} = fma(float(dv_i), {sc_eff}, acc{r_idx});"
        )

    preload_lines = "\n".join(
        _emit_load_g64(
            box_bits,
            r,
            f"w_exp + ((size_t)min(row0 + {r}u, N - 1u) * num_groups + g) * {wpg}u",
            indent="            ",
        )
        for r in range(rn)
    )
    row_blocks: list[str] = []
    for r in range(rn):
        row_blocks.append(f"""            {{ // preloaded row {r}
                float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask})));
                {{
                    uint b_0, z0_0;
                    recover_l5_const((w2_{r} & 0xFFFFu), ((w3_{r} >> 16) & 31u), (w0_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_dot(0, r, "t0")}
{_emit_int_comb(0, r, "xsum0_i", "hsc0")}
                }}
                {{
                    uint b_0, z0_0;
                    recover_l5_const((w2_{r} >> 16), ((w3_{r} >> 21) & 31u), (w1_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_dot(1, r, "t1")}
{_emit_int_comb(1, r, "xsum1_i", "hsc1")}
                }}
            }}""")
    reduce_code = _emit_reduce_klanes(k_lanes, rn)
    store_lines = "\n".join(
        f"        if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint M_tasks = params[2];

    uint task_idx = threadgroup_position_in_grid.y;
    if (task_idx >= M_tasks) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 3u;
    uint sub_in_simd = lane >> 2u;

    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    bool row_active = (row0 < N);

    uint tok = lhs_indices[task_idx];
    uint exp = rhs_indices[task_idx];
    uint num_groups = K >> 6;

    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);
    auto x_ptr = x + (size_t)tok * K;

    threadgroup short tg_lut[2][4 * 264];
    threadgroup float tg_hscale[2][8];
    threadgroup int tg_xsum[2][8];

    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint g_base = 0u; g_base < num_groups; g_base += K_LANES) {{
        uint buf = (g_base >> 2u) & 1u;
        {{
            uint cid = tid_in_tg >> 1u;
            uint hi = tid_in_tg & 1u;
            uint g_off = cid >> 4u;
            uint hf = (cid >> 3u) & 1u;
            uint ch = cid & 7u;
            uint g_b = g_base + g_off;
            float4 xv = (g_b < num_groups)
                ? load_x4(x_ptr + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                : float4(0.0f);
            uint bad_nan = l5_is_nan4(xv);
            bad_nan |= simd_shuffle_xor(bad_nan, 2u);
            bad_nan |= simd_shuffle_xor(bad_nan, 4u);
            bad_nan |= simd_shuffle_xor(bad_nan, 8u);
            float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
            m = max(m, simd_shuffle_xor(m, 2u));
            m = max(m, simd_shuffle_xor(m, 4u));
            m = max(m, simd_shuffle_xor(m, 8u));
            bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
            bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
            float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
            float inv_s = m_valid ? (8191.0f / m) : 0.0f;
            float4 qv = m_valid ? xv : float4(0.0f);
            int qs = fill_lut16_i16_fast_half(qv, inv_s, hi, tg_lut[buf] + g_off * 264u + (hf << 7u) + (ch << 4u));
            qs += simd_shuffle_xor(qs, 2u);
            qs += simd_shuffle_xor(qs, 4u);
            qs += simd_shuffle_xor(qs, 8u);
            if (ch == 0u && hi == 1u) {{
                tg_hscale[buf][g_off * 2u + hf] = h_sc;
                tg_xsum[buf][g_off * 2u + hf] = qs;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = g_base + lane_k;
        if (row_active && g < num_groups) {{
            const threadgroup short* t0 = tg_lut[buf] + lane_k * 264u;
            const threadgroup short* t1 = t0 + 128u;
            float hsc0 = tg_hscale[buf][lane_k * 2u];
            float hsc1 = tg_hscale[buf][lane_k * 2u + 1u];
            int xsum0_i = tg_xsum[buf][lane_k * 2u];
            int xsum1_i = tg_xsum[buf][lane_k * 2u + 1u];
{preload_lines}
{chr(10).join(row_blocks)}
        }}
    }}

{reduce_code}

    if (row_active && lane_k == 0u) {{
        device T* y_ptr = out + (size_t)task_idx * N;
{store_lines}
    }}
"""
    tag = (
        f"l5_bsep_lut_r{box_bits}_kl{k_lanes}_rn{rn}_sg{tg_simds}"
        f"_sym{int(symmetric)}_sub{int(use_subgain)}_dg{int(dual_grid)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["x", "fused", "lhs_indices", "rhs_indices", "params"],
        output_names=["out"],
        source=src,
        header=_build_decode_header(),
        ensure_row_contiguous=True,
    )
    _BSEP_LUT_KERNELS[key] = kern
    return kern


def _get_l5_b_sep_mt_kernel(
    *,
    bm: int,
    box_bits: int,
    k_lanes: int,
    rn: int,
    tg_simds: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool = False,
) -> Any:
    """Zero-TG-SRAM multi-token register-tiled ``B_sep`` kernel for small-batch dense (``M=2``)."""
    key = (bm, box_bits, k_lanes, rn, tg_simds, symmetric, use_subgain, dual_grid)
    kern = _BSEP_MT_KERNELS.get(key)
    if kern is not None:
        return kern

    subs_per_simd = 32 // k_lanes
    k_lanes_shift = int(math.log2(k_lanes))
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    shift_consts = _dual_grid_metal_consts(box_bits, dual_grid, symmetric)

    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "\n".join(
        "    float " + ", ".join(f"acc_{r}_{m} = 0.0f" for m in range(bm)) + ";"
        for r in range(rn)
    )
    xptr_decls = "\n".join(
        f"    auto xp_{m} = x + (size_t)min(t_start + {m}u, M - 1u) * K;"
        for m in range(bm)
    )
    load_lines = "\n".join(
        _emit_load_g64(box_bits, r, f"fused + ((size_t)r{r}_idx * num_groups + g_clamped) * {wpg}u")
        for r in range(rn)
    )
    sc_mask = " & 0x7FFFu" if dual_grid else ""
    sc_decls = "\n".join(
        f"        float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask}))) * g_mask;"
        for r in range(rn)
    )

    def _emit_mt_half(half_idx: int) -> str:
        lines = [f"        {{ // mt half {half_idx}"]
        for r in range(rn):
            w0 = f"w{half_idx}_{r}"
            a_expr = f"(w2_{r} & 0xFFFFu)" if half_idx == 0 else f"(w2_{r} >> 16)"
            m_expr = f"((w3_{r} >> 16) & 31u)" if half_idx == 0 else f"((w3_{r} >> 21) & 31u)"
            lines.append(f"            uint b_{r}, z0_{r};")
            lines.append(f"            recover_l5_const({a_expr}, {m_expr}, ({w0} & 0x7FFFFFFFu), b_{r}, z0_{r});")
            if half_idx == 1 and use_subgain:
                lines.append(f"            float sce_{r} = sc_{r} * SUBGAIN_LUT[w3_{r} >> 26];")
            else:
                lines.append(f"            float sce_{r} = sc_{r};")
            if dual_grid:
                lines.append(f"            bool m1_{r} = (w3_{r} & 0x8000u) != 0u;")
                lines.append(
                    f"            float base_{r} = ((m1_{r} ? M1_SH0 : M0_SH0) + (({w0} >> 31) ? 1.0f : 0.0f)) * sce_{r};"
                )
                lines.append(f"            float s2_{r} = 2.0f * sce_{r}, s4_{r} = 4.0f * sce_{r};")
                if box_bits >= 4:
                    lines.append(f"            float s8_{r} = (m1_{r} ? M1_CZ1 : M0_CZ1) * sce_{r};")
                if box_bits == 5:
                    lines.append(f"            float s16_{r} = (m1_{r} ? M1_CZ2 : M0_CZ2) * sce_{r};")
            else:
                lines.append(f"            float base_{r} = (({w0} >> 31) ? SHIFT1 : SHIFT0) * sce_{r};")
                lines.append(f"            float s2_{r} = 2.0f * sce_{r}, s4_{r} = 4.0f * sce_{r};")
                if box_bits >= 4:
                    lines.append(f"            float s8_{r} = 8.0f * sce_{r};")
                if box_bits == 5:
                    lines.append(f"            float s16_{r} = 16.0f * sce_{r};")
        lines.append("            for (uint ch = 0u; ch < 8u; ++ch) {")
        lines.append("                uint sh = ch << 2;")
        for r in range(rn):
            lines.append(f"                uint b4_{r} = b_{r} >> sh, z04_{r} = z0_{r} >> sh;")
            lines.append(f"                float4 w4_{r} = float4(base_{r});")
            lines.append(
                f"                w4_{r} += select(float4(0.0f), float4(s2_{r}), "
                f"bool4(b4_{r} & 1u, b4_{r} & 2u, b4_{r} & 4u, b4_{r} & 8u));"
            )
            lines.append(
                f"                w4_{r} += select(float4(0.0f), float4(s4_{r}), "
                f"bool4(z04_{r} & 1u, z04_{r} & 2u, z04_{r} & 4u, z04_{r} & 8u));"
            )
            if box_bits == 4:
                lines.append(f"                uint z14_{r} = z{half_idx}m_{r} >> sh;")
                lines.append(
                    f"                w4_{r} += select(float4(0.0f), float4(s8_{r}), "
                    f"bool4(z14_{r} & 1u, z14_{r} & 2u, z14_{r} & 4u, z14_{r} & 8u));"
                )
            elif box_bits == 5:
                lines.append(f"                uint z14_{r} = z{half_idx}mid_{r} >> sh, z24_{r} = z{half_idx}m_{r} >> sh;")
                lines.append(
                    f"                w4_{r} += select(float4(0.0f), float4(s8_{r}), "
                    f"bool4(z14_{r} & 1u, z14_{r} & 2u, z14_{r} & 4u, z14_{r} & 8u));"
                )
                lines.append(
                    f"                w4_{r} += select(float4(0.0f), float4(s16_{r}), "
                    f"bool4(z24_{r} & 1u, z24_{r} & 2u, z24_{r} & 4u, z24_{r} & 8u));"
                )
        for m in range(bm):
            lines.append(f"                if ({m}u < t_len) {{")
            lines.append(f"                    float4 xv = load_x4(xp_{m} + (size_t)g_clamped * 64u + {half_idx * 32}u + sh);")
            for r in range(rn):
                lines.append(f"                    acc_{r}_{m} += dot(w4_{r}, xv);")
            lines.append("                }")
        lines.append("            }")
        lines.append("        }")
        return "\n".join(lines)

    reduce_lines: list[str] = []
    if k_lanes == 32:
        for r in range(rn):
            for m in range(bm):
                reduce_lines.append(f"    acc_{r}_{m} = simd_sum(acc_{r}_{m});")
    elif k_lanes > 1:
        step = k_lanes >> 1
        while step >= 1:
            for r in range(rn):
                for m in range(bm):
                    reduce_lines.append(f"    acc_{r}_{m} += simd_shuffle_xor(acc_{r}_{m}, {step});")
            step >>= 1

    store_lines: list[str] = []
    for m in range(bm):
        store_lines.append(f"        if ({m}u < t_len) {{")
        store_lines.append(f"            device T* y_ptr = out + (size_t)(t_start + {m}u) * N;")
        for r in range(rn):
            store_lines.append(f"            if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc_{r}_{m});")
        store_lines.append("        }")

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;
    constexpr uint BM = {bm}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];

    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_lanes_shift}u;

    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    if (row0 >= N) return;
{row_decls}

    uint num_groups = K >> 6;
{xptr_decls}
{acc_decls}

    for (uint g_base = 0u; g_base < num_groups; g_base += K_LANES) {{
        uint g = g_base + lane_k;
        bool g_valid = (g < num_groups);
        uint g_clamped = g_valid ? g : 0u;
        float g_mask = g_valid ? 1.0f : 0.0f;
{load_lines}
{sc_decls}
{_emit_mt_half(0)}
{_emit_mt_half(1)}
    }}

{chr(10).join(reduce_lines)}

    if (lane_k == 0u) {{
{chr(10).join(store_lines)}
    }}
"""
    tag = (
        f"l5_bsep_mt_bm{bm}_r{box_bits}_kl{k_lanes}_rn{rn}_sg{tg_simds}"
        f"_sym{int(symmetric)}_sub{int(use_subgain)}_dg{int(dual_grid)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_decode_header(),
        ensure_row_contiguous=True,
    )
    _BSEP_MT_KERNELS[key] = kern
    return kern


def _should_use_bsep_mt_lut(
    m_rows: int,
    box_bits: int,
    dtype: mx.Dtype,
    *,
    eff_backend: str,
    backend: str,
    dense_bm: int | None,
) -> bool:
    """Dispatch small-batch (``M in {2, 3, 4}``) Apple9 ``L5-R4``/``R5`` BF16 matmuls to MT-LUT.

    Preserves Apple10 NAX (``eff_backend == "nax"``), ``R3``, ``FP16``/``FP32``, explicit
    ``dense_bm``, non-``"auto"`` backend overrides, and ``M >= 5`` MMA cleanly.
    """
    return (
        eff_backend != "nax"
        and backend == "auto"
        and dense_bm is None
        and m_rows in (2, 3, 4)
        and box_bits in (4, 5)
        and dtype == mx.bfloat16
    )


def _bsep_mt_lut_rn(bm: int) -> int:
    return 2 if bm == 2 else 1


def _get_l5_b_sep_mt_lut_kernel(
    *,
    bm: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool = False,
) -> Any:
    """Zero-spill 8.5 KiB 15-bit integer activation-LUT multi-token ``B_sep`` kernel (``bm in {2, 3, 4}``).

    Token-interleaved ``short2`` (``bm=2``, double-buffered, ``rn=2`` preload) and ``short4``
    (``bm=3, 4``, single-buffered, ``rn=1``) 16-entry LUTs amortize weight DRAM reads and RM(2,5)
    decoding across ``M in {2, 3, 4}`` tokens at ``8,704 B`` TG-SRAM, ``0 B`` Mach-O spill, and
    ``maxTotalThreadsPerThreadgroup = 1024``.
    """
    if bm not in (2, 3, 4):
        raise ValueError(f"Unsupported bm={bm} for _get_l5_b_sep_mt_lut_kernel; expected one of (2, 3, 4)")
    if box_bits not in (4, 5):
        raise ValueError(f"Unsupported box_bits={box_bits} for _get_l5_b_sep_mt_lut_kernel; expected one of (4, 5)")
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    key = (bm, box_bits, symmetric, use_subgain, dg)
    kern = _BSEP_MT_LUT_KERNELS.get(key)
    if kern is not None:
        return kern

    k_lanes = 4
    subs_per_simd = 8
    tg_simds = 4
    rn = _bsep_mt_lut_rn(bm)
    double_buf = bm == 2
    preload = bm == 2
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    shift_consts = _dual_grid_metal_consts(box_bits, dg, symmetric)
    sc_mask = " & 0x7FFFu" if dg else ""

    half_entries = 128
    grp_stride = 264
    n_bufs = 2 if double_buf else 1
    buf_idx = "buf" if double_buf else "0u"

    if bm == 2:
        vec_s, vec_i, vec_f, store_w = "short2", "int2", "float2", 2
        dot_fn = "dot_mask_lut16_i16_int2"
        builder_code = f"""        {{
            uint g_off = simd_id;
            uint tok_b = (lane >> 4u) & 1u;
            uint hf    = (lane >> 3u) & 1u;
            uint ch    = lane & 7u;
            uint g_b   = g_base + g_off;
            float4 xv = (g_b < num_groups && tok_b < t_len)
                ? load_x4(x + (size_t)(t_start + tok_b) * K + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                : float4(0.0f);
            uint bad_nan = l5_is_nan4(xv);
            bad_nan |= simd_shuffle_xor(bad_nan, 1u);
            bad_nan |= simd_shuffle_xor(bad_nan, 2u);
            bad_nan |= simd_shuffle_xor(bad_nan, 4u);
            float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
            m = max(m, simd_shuffle_xor(m, 1u));
            m = max(m, simd_shuffle_xor(m, 2u));
            m = max(m, simd_shuffle_xor(m, 4u));
            bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
            bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
            float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
            float inv_s = m_valid ? (8191.0f / m) : 0.0f;
            float4 qv = m_valid ? xv : float4(0.0f);
            threadgroup short* dst = reinterpret_cast<threadgroup short*>(
                tg_lut[{buf_idx}] + g_off * {grp_stride}u + (hf << 7u) + (ch << 4u)
            ) + tok_b;
            int qs = fill_lut16_i16_strided<2u>(qv, inv_s, dst);
            qs += simd_shuffle_xor(qs, 1u);
            qs += simd_shuffle_xor(qs, 2u);
            qs += simd_shuffle_xor(qs, 4u);
            if (ch == 0u) {{
                uint hs_idx = (g_off * 2u + hf) * 2u + tok_b;
                tg_hscale[{buf_idx}][hs_idx] = h_sc;
                tg_xsum[{buf_idx}][hs_idx] = qs;
            }}
        }}"""
    else:
        vec_s, vec_i, vec_f, store_w = (
            ("short4", "int3", "float3", 4) if bm == 3 else ("short4", "int4", "float4", 4)
        )
        dot_fn = "dot_mask_lut16_i16_int3" if bm == 3 else "dot_mask_lut16_i16_int4"
        builder_code = f"""        {{
            uint g_off = simd_id;
            uint tok_b = (lane >> 3u) & 3u;
            uint ch    = lane & 7u;
            uint g_b   = g_base + g_off;
            bool tok_ok = (tok_b < t_len) && (g_b < num_groups);
            #pragma unroll
            for (uint hf = 0u; hf < 2u; ++hf) {{
                float4 xv = tok_ok
                    ? load_x4(x + (size_t)(t_start + tok_b) * K + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                    : float4(0.0f);
                uint bad_nan = l5_is_nan4(xv);
                bad_nan |= simd_shuffle_xor(bad_nan, 1u);
                bad_nan |= simd_shuffle_xor(bad_nan, 2u);
                bad_nan |= simd_shuffle_xor(bad_nan, 4u);
                float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
                m = max(m, simd_shuffle_xor(m, 1u));
                m = max(m, simd_shuffle_xor(m, 2u));
                m = max(m, simd_shuffle_xor(m, 4u));
                bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
                bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
                float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
                float inv_s = m_valid ? (8191.0f / m) : 0.0f;
                float4 qv = m_valid ? xv : float4(0.0f);
                threadgroup short* dst = reinterpret_cast<threadgroup short*>(
                    tg_lut[{buf_idx}] + g_off * {grp_stride}u + (hf << 7u) + (ch << 4u)
                ) + tok_b;
                int qs = fill_lut16_i16_strided<4u>(qv, inv_s, dst);
                qs += simd_shuffle_xor(qs, 1u);
                qs += simd_shuffle_xor(qs, 2u);
                qs += simd_shuffle_xor(qs, 4u);
                if (ch == 0u) {{
                    uint hs_idx = (g_off * 2u + hf) * 4u + tok_b;
                    tg_hscale[{buf_idx}][hs_idx] = h_sc;
                    tg_xsum[{buf_idx}][hs_idx] = qs;
                }}
            }}
        }}"""

    def _emit_meta_load(half_idx: int) -> str:
        hs_arr = f"tg_hscale[{buf_idx}]"
        xs_arr = f"tg_xsum[{buf_idx}]"
        if bm == 2:
            off = half_idx * 2
            return (
                f"                    uint hsb = lane_k * 4u + {off}u;\n"
                f"                    float2 hsc = float2({hs_arr}[hsb], {hs_arr}[hsb + 1u]);\n"
                f"                    int2 xsum_i = int2({xs_arr}[hsb], {xs_arr}[hsb + 1u]);"
            )
        off = half_idx * 4
        if bm == 3:
            return (
                f"                    uint hsb = lane_k * 8u + {off}u;\n"
                f"                    float3 hsc = float3({hs_arr}[hsb], {hs_arr}[hsb + 1u], {hs_arr}[hsb + 2u]);\n"
                f"                    int3 xsum_i = int3({xs_arr}[hsb], {xs_arr}[hsb + 1u], {xs_arr}[hsb + 2u]);"
            )
        return (
            f"                    uint hsb = lane_k * 8u + {off}u;\n"
            f"                    float4 hsc = float4({hs_arr}[hsb], {hs_arr}[hsb + 1u], {hs_arr}[hsb + 2u], {hs_arr}[hsb + 3u]);\n"
            f"                    int4 xsum_i = int4({xs_arr}[hsb], {xs_arr}[hsb + 1u], {xs_arr}[hsb + 2u], {xs_arr}[hsb + 3u]);"
        )

    def _emit_int_comb(half_idx: int, r_idx: int, t_ptr: str) -> str:
        w0 = f"w{half_idx}_{r_idx}"
        w3 = f"w3_{r_idx}"
        h_var = f"({w0} >> 31)"
        sc_base = (
            f"sc_{r_idx}"
            if (half_idx == 0 or not use_subgain)
            else f"(sc_{r_idx} * SUBGAIN_LUT[{w3} >> 26])"
        )
        sc_eff = f"({sc_base} * hsc)"
        if dg:
            if box_bits == 4:
                return (
                    f"                    {vec_i} dv2 = ({h_var} ? -5 : -7) * xsum_i;\n"
                    f"                    dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);\n"
                    f"                    dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);\n"
                    f"                    {vec_i} dz1 = {dot_fn}(z{half_idx}m_{r_idx}, {t_ptr});\n"
                    f"                    {vec_f} dv = fma(0.5f, {vec_f}(dv2), "
                    f"(({w3} & 0x8000u) ? M1_CZ1 : M0_CZ1) * fma(-0.5f, {vec_f}(xsum_i), {vec_f}(dz1)));\n"
                    f"                    acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
                )
            return (
                f"                    {vec_i} dv2 = ({h_var} ? -13 : -15) * xsum_i;\n"
                f"                    dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);\n"
                f"                    dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);\n"
                f"                    dv2 += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 4);\n"
                f"                    {vec_i} dz2 = {dot_fn}(z{half_idx}m_{r_idx}, {t_ptr});\n"
                f"                    {vec_f} dv = fma(0.5f, {vec_f}(dv2), "
                f"(({w3} & 0x8000u) ? M1_CZ2 : M0_CZ2) * fma(-0.5f, {vec_f}(xsum_i), {vec_f}(dz2)));\n"
                f"                    acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
            )
        if symmetric:
            s0_2 = -((1 << box_bits) - 1)
            s1_2 = s0_2 + 2
            lines = [
                f"                    {vec_i} dv2 = ({h_var} ? {s1_2} : {s0_2}) * xsum_i;",
                f"                    dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);",
                f"                    dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);",
            ]
            if box_bits == 4:
                lines.append(f"                    dv2 += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 4);")
            else:
                lines.append(f"                    dv2 += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 4);")
                lines.append(f"                    dv2 += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 5);")
            lines.append(f"                    acc{r_idx} = fma({vec_f}(dv2), 0.5f * {sc_eff}, acc{r_idx});")
            return "\n".join(lines)
        lines = [
            f"                    {vec_i} dv_i = ({h_var} ? xsum_i : {vec_i}(0));",
            f"                    dv_i += ({dot_fn}(b_0, {t_ptr}) << 1);",
            f"                    dv_i += ({dot_fn}(z0_0, {t_ptr}) << 2);",
        ]
        if box_bits == 4:
            lines.append(f"                    dv_i += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 3);")
        else:
            lines.append(f"                    dv_i += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 3);")
            lines.append(f"                    dv_i += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 4);")
        lines.append(f"                    acc{r_idx} = fma({vec_f}(dv_i), {sc_eff}, acc{r_idx});")
        return "\n".join(lines)

    preload_lines = (
        "\n".join(
            _emit_load_g64(
                box_bits,
                r,
                f"fused + ((size_t)min(row0 + {r}u, N - 1u) * num_groups + g) * {wpg}u",
                indent="            ",
            )
            for r in range(rn)
        )
        if preload
        else ""
    )
    acc_decls = "\n".join(f"    {vec_f} acc{r} = {vec_f}(0.0f);" for r in range(rn))
    row_blocks: list[str] = []
    for r in range(rn):
        row_ld = (
            ""
            if preload
            else _emit_load_g64(
                box_bits,
                r,
                f"fused + ((size_t)min(row0 + {r}u, N - 1u) * num_groups + g) * {wpg}u",
                indent="                ",
            )
        )
        row_blocks.append(f"""            {{ // row {r}
{row_ld}                float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask})));
                {{
{_emit_meta_load(0)}
                    uint b_0, z0_0;
                    recover_l5_const((w2_{r} & 0xFFFFu), ((w3_{r} >> 16) & 31u), (w0_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_int_comb(0, r, "t0")}
                }}
                {{
{_emit_meta_load(1)}
                    uint b_0, z0_0;
                    recover_l5_const((w2_{r} >> 16), ((w3_{r} >> 21) & 31u), (w1_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_int_comb(1, r, "t1")}
                }}
            }}""")

    reduce_lines = [
        f"    acc{r} += simd_shuffle_xor(acc{r}, {step});"
        for step in (2, 1)
        for r in range(rn)
    ]
    comps = ("x", "y", "z", "w")[:bm]
    store_lines: list[str] = []
    for m, comp in enumerate(comps):
        store_lines.append(f"        if ({m}u < t_len) {{")
        store_lines.append(f"            device T* y_ptr = out + (size_t)(t_start + {m}u) * N;")
        for r in range(rn):
            store_lines.append(f"            if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r}.{comp});")
        store_lines.append("        }")

    buf_decl = "        uint buf = (g_base >> 2u) & 1u;\n" if double_buf else ""
    end_barrier = "" if double_buf else "\n        threadgroup_barrier(mem_flags::mem_threadgroup);"

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;
    constexpr uint BM = {bm}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];

    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 3u;
    uint sub_in_simd = lane >> 2u;

    uint row_block = (threadgroup_position_in_grid.x * {tg_simds}u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    bool row_active = (row0 < N);

    uint num_groups = K >> 6;

    threadgroup {vec_s} tg_lut[{n_bufs}][4 * {grp_stride}];
    threadgroup float tg_hscale[{n_bufs}][8 * {store_w}];
    threadgroup int tg_xsum[{n_bufs}][8 * {store_w}];

{acc_decls}

    for (uint g_base = 0u; g_base < num_groups; g_base += K_LANES) {{
{buf_decl}{builder_code}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = g_base + lane_k;
        if (row_active && g < num_groups) {{
            const threadgroup {vec_s}* t0 = tg_lut[{buf_idx}] + lane_k * {grp_stride}u;
            const threadgroup {vec_s}* t1 = t0 + {half_entries}u;
{preload_lines}
{chr(10).join(row_blocks)}
        }}{end_barrier}
    }}

{chr(10).join(reduce_lines)}

    if (row_active && lane_k == 0u) {{
{chr(10).join(store_lines)}
    }}
"""
    tag = (
        f"l5_bsep_mt_lut_bm{bm}_r{box_bits}_rn{rn}_db{int(double_buf)}"
        f"_sym{int(symmetric)}_sub{int(use_subgain)}_dg{int(dg)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_decode_header(),
        ensure_row_contiguous=True,
    )
    _BSEP_MT_LUT_KERNELS[key] = kern
    return kern


def _run_l5_b_sep_mt_lut(
    x_2d: mx.array,
    fused: mx.array,
    *,
    n_dim: int,
    k_dim: int,
    m_rows: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool,
) -> mx.array:
    """Execute small-batch (``M in {2, 3, 4}``) MT-LUT dense matmul without ``[0]`` weight slicing."""
    bm = m_rows
    rn = _bsep_mt_lut_rn(bm)
    tg_simds = 4
    tg_threads = tg_simds * 32
    rows_per_tg = tg_simds * 8 * rn
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
    m_tgs = (m_rows + bm - 1) // bm
    params = _get_u32_params(n_dim, k_dim, m_rows)
    kern = _get_l5_b_sep_mt_lut_kernel(
        bm=bm,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dual_grid=dual_grid,
    )
    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * tg_threads, m_tgs, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


def _gather_qmm_l5_cpu(
    x_2d: mx.array,
    fused: mx.array,
    lhs_flat: mx.array | None,
    rhs_flat: mx.array,
    *,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dual_grid: bool = False,
) -> mx.array:
    x_f32 = x_2d.astype(mx.float32)  # guard: allow-fp32
    mx.eval(x_f32, fused, rhs_flat)  # guard: allow-eval
    x_np = np.asarray(x_f32, dtype=np.float32)
    rhs_np = np.asarray(rhs_flat, dtype=np.int64)
    if lhs_flat is not None:
        mx.eval(lhs_flat)  # guard: allow-eval
        lhs_np = np.asarray(lhs_flat, dtype=np.int64)
    else:
        lhs_np = np.arange(rhs_np.shape[0], dtype=np.int64)
    f_np = np.asarray(fused, dtype=np.uint32)
    if f_np.ndim == 2:
        f_np = f_np[None, :, :]
    w_deq = dequantize_l5_fused_g64_np(
        f_np,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dual_grid=dual_grid,
    )
    out = np.einsum("mk,mnk->mn", x_np[lhs_np], w_deq[rhs_np], optimize=True)
    return mx.array(out, dtype=mx.float32).astype(x_2d.dtype)  # guard: allow-fp32


def gather_qmm_l5(
    x: mx.array,
    fused: mx.array,
    rhs_indices: mx.array,
    *,
    box_bits: int = DEFAULT_L5_BOX_BITS,
    symmetric: bool = True,
    use_subgain: bool = True,
    dual_grid: bool = False,
    lhs_indices: mx.array | None = None,
) -> mx.array:
    """Zero-TG-SRAM pure-FP32 ``B_sep`` gathered quantized matmul for bit-planed fused-g64 ``L_5``.

    Optimal for single-token dense decode (``M_tok = 1``) and sparse MoE decode (``M_tok <= 4``).
    Falls back cleanly on CPU devices.
    """
    _, n_dim, k_dim, is_2d = _infer_l5_fused_shape(fused, box_bits)
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    if x.ndim == 0 or int(x.shape[-1]) != k_dim:
        raise ValueError(f"x last dim {x.shape[-1] if x.ndim > 0 else 'scalar'} != weight K={k_dim}")
    fused_3d = fused[None, :, :] if is_2d else fused
    x_2d = x if x.ndim == 2 else x.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if rhs_indices.ndim == 2:
            b_dim, top_k = int(rhs_indices.shape[0]), int(rhs_indices.shape[1])
            if int(x_2d.shape[0]) != b_dim:
                raise ValueError(f"x rows ({x_2d.shape[0]}) != rhs_indices batch ({b_dim})")
            lhs_flat: mx.array | None = _get_lhs_repeat(b_dim, top_k)
        elif rhs_indices.ndim == 1:
            if int(x_2d.shape[0]) == 1:
                lhs_flat = _get_lhs_repeat(1, m_tasks)
            elif int(x_2d.shape[0]) == m_tasks:
                lhs_flat = _get_lhs_repeat(m_tasks, 1)
            else:
                raise ValueError(
                    f"Ambiguous lhs_indices for x.shape={x.shape} and rhs_indices.shape={rhs_indices.shape}"
                )
        else:
            raise ValueError(f"Unsupported rhs_indices.ndim={rhs_indices.ndim}")
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        trace_dispatch(fused, "l5", "cpu", "gather")
        out_flat = _gather_qmm_l5_cpu(
            x_2d,
            fused_3d,
            lhs_flat,
            rhs_flat,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    if _should_use_bsep_lut(box_bits, x_2d.dtype):
        k_lanes, rn, tg_simds = 4, 2, 4
        kern = _get_l5_b_sep_lut_kernel(
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
    else:
        k_lanes, rn, tg_simds = _bsep_config(box_bits, k_dim)
        kern = _get_l5_b_sep_kernel(
            box_bits=box_bits,
            k_lanes=k_lanes,
            rn=rn,
            tg_simds=tg_simds,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
    tg_threads = tg_simds * 32
    subs_per_simd = 32 // k_lanes
    rows_per_tg = tg_simds * subs_per_simd * rn
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg

    params = _get_u32_params(n_dim, k_dim, m_tasks)
    trace_dispatch(fused, "l5", "metal", "direct")
    (out_flat,) = kern(
        inputs=[x_2d, fused_3d, lhs_flat, rhs_flat, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * tg_threads, m_tasks, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_tasks, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 4A. Apple10 NAX Zero-`tg_x` (`MPP::matmul2d` & `NAXTile`, `BK = 64`) L_5 Kernels
# ---------------------------------------------------------------------------


def _build_nax_header() -> str:
    global _NAX_HEADER_CACHE
    if _NAX_HEADER_CACHE is not None:
        return _NAX_HEADER_CACHE
    const_tables = _l5_const_tables_metal_snippet()
    _NAX_HEADER_CACHE = f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define L5_NAX_UNROLL _Pragma("clang loop unroll(full)")
#define L5_NAX_NO_UNROLL _Pragma("clang loop unroll(disable)")
{const_tables}

inline void decode_l5_32d_r3_tg(
    uint b_mask, uint z0_mask, float shift_val, float sc, threadgroup half* dst
) {{
    half4 sh_h = half4(half(shift_val));
    half4 sc_h = half4(half(sc));
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh;
        half4 v = sh_h;
        v += select(half4(0.0h), half4(2.0h), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(half4(0.0h), half4(4.0h), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        d4[ch] = v * sc_h;
    }}
}}

inline void decode_l5_32d_r3_tg(
    uint b_mask, uint z0_mask, float shift_val, float sc, threadgroup bfloat* dst
) {{
    float4 sh_f = float4(shift_val);
    float4 sc_f = float4(sc);
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh;
        float4 v = sh_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        d4[ch] = bfloat4(v * sc_f);
    }}
}}

inline void decode_l5_32d_r4_tg(
    uint b_mask, uint z0_mask, uint z1_mask, float shift_val, float sc, threadgroup half* dst
) {{
    half4 sh_h = half4(half(shift_val));
    half4 sc_h = half4(half(sc));
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh;
        half4 v = sh_h;
        v += select(half4(0.0h), half4(2.0h), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(half4(0.0h), half4(4.0h), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(half4(0.0h), half4(8.0h), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        d4[ch] = v * sc_h;
    }}
}}

inline void decode_l5_32d_r4_tg(
    uint b_mask, uint z0_mask, uint z1_mask, float shift_val, float sc, threadgroup bfloat* dst
) {{
    float4 sh_f = float4(shift_val);
    float4 sc_f = float4(sc);
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh;
        float4 v = sh_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(float4(0.0f), float4(8.0f), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        d4[ch] = bfloat4(v * sc_f);
    }}
}}

inline void decode_l5_32d_r5_tg(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask, float shift_val, float sc, threadgroup half* dst
) {{
    half4 sh_h = half4(half(shift_val));
    half4 sc_h = half4(half(sc));
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh, z24 = z2_mask >> sh;
        half4 v = sh_h;
        v += select(half4(0.0h), half4(2.0h), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(half4(0.0h), half4(4.0h), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(half4(0.0h), half4(8.0h), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        v += select(half4(0.0h), half4(16.0h), bool4(z24 & 1u, z24 & 2u, z24 & 4u, z24 & 8u));
        d4[ch] = v * sc_h;
    }}
}}

inline void decode_l5_32d_r5_tg(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask, float shift_val, float sc, threadgroup bfloat* dst
) {{
    float4 sh_f = float4(shift_val);
    float4 sc_f = float4(sc);
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh, z24 = z2_mask >> sh;
        float4 v = sh_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(float4(0.0f), float4(8.0f), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        v += select(float4(0.0f), float4(16.0f), bool4(z24 & 1u, z24 & 2u, z24 & 4u, z24 & 8u));
        d4[ch] = bfloat4(v * sc_f);
    }}
}}

inline void decode_l5_32d_r4_dg_tg(
    uint b_mask, uint z0_mask, uint z1_mask, float shift_val, float cz1_val, float sc, threadgroup half* dst
) {{
    half4 sh_h = half4(half(shift_val));
    half4 sc_h = half4(half(sc));
    half cz1_s = half(cz1_val);
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh;
        half4 v = sh_h;
        v += select(half4(0.0h), half4(2.0h), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(half4(0.0h), half4(4.0h), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(half4(0.0h), half4(cz1_s), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        d4[ch] = v * sc_h;
    }}
}}

inline void decode_l5_32d_r4_dg_tg(
    uint b_mask, uint z0_mask, uint z1_mask, float shift_val, float cz1_val, float sc, threadgroup bfloat* dst
) {{
    float4 sh_f = float4(shift_val);
    float4 sc_f = float4(sc);
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh;
        float4 v = sh_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(float4(0.0f), float4(cz1_val), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        d4[ch] = bfloat4(v * sc_f);
    }}
}}

inline void decode_l5_32d_r5_dg_tg(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask,
    float shift_val, float cz2_val, float sc, threadgroup half* dst
) {{
    half4 sh_h = half4(half(shift_val));
    half4 sc_h = half4(half(sc));
    half cz2_s = half(cz2_val);
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh, z24 = z2_mask >> sh;
        half4 v = sh_h;
        v += select(half4(0.0h), half4(2.0h), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(half4(0.0h), half4(4.0h), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(half4(0.0h), half4(8.0h), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        v += select(half4(0.0h), half4(cz2_s), bool4(z24 & 1u, z24 & 2u, z24 & 4u, z24 & 8u));
        d4[ch] = v * sc_h;
    }}
}}

inline void decode_l5_32d_r5_dg_tg(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask,
    float shift_val, float cz2_val, float sc, threadgroup bfloat* dst
) {{
    float4 sh_f = float4(shift_val);
    float4 sc_f = float4(sc);
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    L5_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh, z24 = z2_mask >> sh;
        float4 v = sh_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(float4(0.0f), float4(8.0f), bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        v += select(float4(0.0f), float4(cz2_val), bool4(z24 & 1u, z24 & 2u, z24 & 4u, z24 & 8u));
        d4[ch] = bfloat4(v * sc_f);
    }}
}}

inline uint2 l5_nax_load_u2(const device uint* p) {{
    return *reinterpret_cast<const device uint2*>(p);
}}

inline uint2 l5_nax_load_u2(const constant uint* p) {{
    return uint2(p[0], p[1]);
}}

inline uint4 l5_nax_load_u4(const device uint* p) {{
    return *reinterpret_cast<const device uint4*>(p);
}}

inline uint4 l5_nax_load_u4(const constant uint* p) {{
    return uint4(p[0], p[1], p[2], p[3]);
}}

inline short2 l5_nax_get_coord(ushort simd_lid) {{
    const short qid = short(simd_lid >> 2);
    const short fm = ((qid & 4) | (short(simd_lid >> 1) & 3));
    const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    return short2(fn, fm);
}}

template <typename OpT>
inline metal::vec<OpT, 4> l5_nax_load4(const device OpT* p) {{
    return *reinterpret_cast<const device metal::vec<OpT, 4>*>(p);
}}

template <typename OpT>
inline metal::vec<OpT, 4> l5_nax_load4(const constant OpT* p) {{
    return metal::vec<OpT, 4>(p[0], p[1], p[2], p[3]);
}}

template <typename OpT>
inline metal::vec<OpT, 4> l5_nax_load4(const device float* p) {{
    const float4 v = *reinterpret_cast<const device float4*>(p);
    return metal::vec<OpT, 4>(OpT(v.x), OpT(v.y), OpT(v.z), OpT(v.w));
}}

template <typename OpT>
inline metal::vec<OpT, 4> l5_nax_load4(const constant float* p) {{
    return metal::vec<OpT, 4>(OpT(p[0]), OpT(p[1]), OpT(p[2]), OpT(p[3]));
}}

template <typename OpT, typename InPtr>
inline void l5_nax_frag_load_dev_aligned(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c
) {{
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = l5_nax_load4<OpT>(src + (size_t)r0 * ld + c);
    const metal::vec<OpT, 4> v1 = l5_nax_load4<OpT>(src + (size_t)r1 * ld + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}}

template <typename OpT, typename InPtr>
inline void l5_nax_frag_load_dev_rows(
    thread metal::vec<OpT, 8>& dst,
    InPtr src,
    int ld,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {{
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {{
        const metal::vec<OpT, 4> v0 = l5_nax_load4<OpT>(src + (size_t)r0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    }} else {{
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }}
    if (r1 < lim_r) {{
        const metal::vec<OpT, 4> v1 = l5_nax_load4<OpT>(src + (size_t)r1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    }} else {{
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }}
}}

template <typename OpT, typename InPtr>
inline void l5_nax_frag_load_dev_gathered(
    thread metal::vec<OpT, 8>& dst,
    InPtr src_base,
    int ld,
    const threadgroup uint* toks_sg,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r
) {{
    const int c = int(sc.x + off_c);
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {{
        const size_t tok0 = size_t(toks_sg[r0]);
        const metal::vec<OpT, 4> v0 = l5_nax_load4<OpT>(src_base + tok0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    }} else {{
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }}
    if (r1 < lim_r) {{
        const size_t tok1 = size_t(toks_sg[r1]);
        const metal::vec<OpT, 4> v1 = l5_nax_load4<OpT>(src_base + tok1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    }} else {{
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }}
}}

template <typename OpT, int LD>
inline void l5_nax_frag_load_tg(
    thread metal::vec<OpT, 8>& dst,
    const threadgroup OpT* src,
    short2 sc,
    short off_r,
    short off_c
) {{
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    const metal::vec<OpT, 4> v0 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r0 * LD + c);
    const metal::vec<OpT, 4> v1 = *reinterpret_cast<const threadgroup metal::vec<OpT, 4>*>(src + r1 * LD + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}}

template <typename OutT>
inline void l5_nax_frag_store_dev_aligned(
    const thread metal::vec<float, 8>& src,
    device OutT* dst,
    int ld,
    short2 sc,
    short off_r,
    short off_c
) {{
    const int c = int(sc.x + off_c);
    const int r0 = int(sc.y + off_r);
    const int r1 = r0 + 8;
    device OutT* p0 = dst + (size_t)r0 * ld + c;
    device OutT* p1 = dst + (size_t)r1 * ld + c;
    L5_NAX_UNROLL
    for (short j = 0; j < 4; ++j) {{
        p0[j] = static_cast<OutT>(src[j]);
        p1[j] = static_cast<OutT>(src[4 + j]);
    }}
}}

template <typename OutT>
inline void l5_nax_frag_store_dev_safe(
    const thread metal::vec<float, 8>& src,
    device OutT* dst,
    int ld,
    short2 sc,
    short off_r,
    short off_c,
    short lim_r,
    short lim_c
) {{
    const short c0 = sc.x + off_c;
    const short r0 = sc.y + off_r;
    const short r1 = r0 + 8;
    if (r0 < lim_r) {{
        device OutT* p0 = dst + (size_t)r0 * ld + c0;
        L5_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {{
            if (c0 + j < lim_c) p0[j] = static_cast<OutT>(src[j]);
        }}
    }}
    if (r1 < lim_r) {{
        device OutT* p1 = dst + (size_t)r1 * ld + c0;
        L5_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {{
            if (c0 + j < lim_c) p1[j] = static_cast<OutT>(src[4 + j]);
        }}
    }}
}}

template <typename AType, typename BType, bool RELAXED = true>
inline void l5_nax_mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<AType, 8>& A,
    const thread metal::vec<BType, 8>& Bn0,
    const thread metal::vec<BType, 8>& Bn1
) {{
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, RELAXED,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<AType, BType, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<AType, BType, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    L5_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_a[i] = A[i];
    }}
    L5_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
    }}
    L5_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }}
    gemm_op.run(ct_a, ct_b, ct_c);
    L5_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }}
}}
"""
    return _NAX_HEADER_CACHE


@dataclass(frozen=True)
class _L5NaxPlan:
    """Tile and execution plan for Apple10 NAX zero-``tg_x`` L5 kernels."""

    kind: str  # "mpp" (Arm 1) or "naxtile" (Arm 2)
    bm: int
    bn: int
    num_sgs: int
    wm: int = 0
    wn: int = 0
    sk: int = 32
    relaxed: bool = True
    bk_padded: int = L5_NAX_BK_PADDED


def _select_l5_nax_dense_plan(
    m_rows: int,
    dtype: mx.Dtype,
    *,
    dense_bm: int | None = None,
) -> _L5NaxPlan:
    """Select the promoted Apple10 zero-``tg_x`` NAX plan for dense ``E == 1`` (`M >= 2`).

    Metal 4 ``MPP::matmul2d`` with direct-device ``tX_dev.slice<64, BM>`` is only dispatched
    when ``M % BM == 0`` (exact ``M == 32`` in BF16/FP16, or explicit aligned ``dense_bm``) so
    ``tX`` never hits partial-row OOB bounds clamping inside ``mm.run``. Small batches
    (``2 <= M <= 16``, incl. ``M == 4/8`` MTP verify & ``M == 16``) use 1-SG ``4.5 KiB``
    ``NAXTile`` (``1.45x-1.48x`` vs HEAD with zero OOB cliff), ``17..31`` use ``BM = 32 (2x2)``,
    ``33..96`` use ``BM = 64 (2x2)``, ``97..384`` use ``BM = 128 (4x1)``, and ``> 384`` use
    ``BM = 64 (2x2)`` (winning on ``L5-R4``/``L5-R5`` at ``M = 512``).
    """
    if dense_bm is not None:
        bm = int(dense_bm)
        if bm == 8:
            if dtype in (mx.bfloat16, mx.float16) and m_rows % 8 == 0:
                return _L5NaxPlan(kind="mpp", bm=8, bn=32, num_sgs=2)
            return _L5NaxPlan(kind="naxtile", bm=16, bn=32, num_sgs=1, wm=1, wn=1, sk=32)
        if bm == 16:
            return _L5NaxPlan(kind="naxtile", bm=16, bn=32, num_sgs=1, wm=1, wn=1, sk=32)
        if bm == 32:
            if dtype in (mx.bfloat16, mx.float16) and m_rows % 32 == 0:
                return _L5NaxPlan(kind="mpp", bm=32, bn=64, num_sgs=4)
            return _L5NaxPlan(kind="naxtile", bm=32, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
        if bm == 64:
            return _L5NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
        if bm == 128:
            return _L5NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=4, wn=1, sk=32)
        raise ValueError(f"Unsupported dense_bm={bm}; expected one of (8, 16, 32, 64, 128)")

    if dtype in (mx.bfloat16, mx.float16) and m_rows == 32:
        return _L5NaxPlan(kind="mpp", bm=32, bn=64, num_sgs=4)

    if m_rows <= 16:
        return _L5NaxPlan(kind="naxtile", bm=16, bn=32, num_sgs=1, wm=1, wn=1, sk=32)
    if m_rows <= 32:
        return _L5NaxPlan(kind="naxtile", bm=32, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if m_rows <= 96:
        return _L5NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if m_rows <= 384:
        return _L5NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=4, wn=1, sk=32)
    return _L5NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)


def _select_l5_nax_grouped_plan(b_tile: int) -> _L5NaxPlan:
    """Select the promoted Apple10 zero-``tg_x`` ``NAXTile`` plan for grouped MoE tiles."""
    if b_tile <= 16:
        return _L5NaxPlan(kind="naxtile", bm=16, bn=64, num_sgs=2, wm=1, wn=2, sk=32)
    if b_tile <= 32:
        return _L5NaxPlan(kind="naxtile", bm=32, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    if b_tile <= 64:
        return _L5NaxPlan(kind="naxtile", bm=64, bn=64, num_sgs=4, wm=2, wn=2, sk=32)
    return _L5NaxPlan(kind="naxtile", bm=128, bn=64, num_sgs=4, wm=4, wn=1, sk=32)


def _should_l5_direct_bypass(
    *,
    e_dim: int,
    m_tasks: int,
    b_tile: int | None,
    backend: str,
    box_bits: int | None = None,
    dtype: mx.Dtype | None = None,
) -> bool:
    """Return True when sparse MoE dispatch should bypass sorting, tile-building, and grouped kernels.

    Direct `gather_qmm_l5` eliminates 2x `mx.argsort` + `e8_build_sorted_tiles` + `inv_order`
    gather overhead. Empirically calibrated on M4 Pro (`fs-82ev`):
      - For LUT-eligible BF16/FP16 (`_should_use_l5_sparse_grouped_lut`), the zero-spill
        8.5 KiB `short2`/`short4` MT-LUT sparse grouped kernel coalesces multi-token experts
        and beats direct QMV starting at `avg_per_exp >= 0.5` (`1.12x-1.59x` over direct),
        so direct bypass applies strictly below `DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG` (`0.5`).
      - For scalar / FP32 (or callers without dtype), direct bypass mirrors `e8_lattice.py`
        up to `DEFAULT_L5_DIRECT_BYPASS_MAX_AVG` (`2.0`).
    """
    if b_tile is not None or backend != "auto":
        return False
    if e_dim <= 1:
        return False
    use_lut = (
        box_bits is not None
        and dtype is not None
        and _should_use_l5_sparse_grouped_lut(box_bits, dtype)
    )
    max_avg = DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG if use_lut else DEFAULT_L5_DIRECT_BYPASS_MAX_AVG
    return (float(m_tasks) / float(e_dim)) < max_avg


def _select_l5_grouped_tile_mode(
    *,
    b_tile: int | None,
    avg_per_exp: float,
    eff_backend: str,
    use_sparse_lut: bool = False,
) -> tuple[str, int]:
    """Select ``(mode, eff_bt)`` for grouped L5 execution."""
    if b_tile is not None:
        if b_tile <= 4:
            return "sparse", int(b_tile)
        if b_tile <= 16:
            return "mma", 16
        if b_tile <= 32 or eff_backend != "nax":
            return "mma", 32
        if b_tile <= 64:
            return "mma", 64
        return "mma", 128
    if eff_backend != "nax":
        if avg_per_exp < DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG:
            if use_sparse_lut and avg_per_exp >= 1.5:
                return "sparse", 4
            return "sparse", 2
        if avg_per_exp < 28.0:
            return "mma", 16
        return "mma", 32
    if avg_per_exp < 2.0:
        return "sparse", 4
    if avg_per_exp < 28.0:
        return "mma", 16
    return "mma", 32


def _emit_l5_nax_weight_loader(
    *,
    box_bits: int,
    use_subgain: bool,
    threads_per_row: int,
    bk_padded: int,
    op_t: str,
    use_exp_offset: bool,
    dual_grid: bool = False,
) -> tuple[str, str, str]:
    """Emit coalesced L5 fused-g64 weight-unpack MSL for ``Ws[BN * bk_padded]`` (`1` or `2` t/row)."""
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid, symmetric=True)
    if threads_per_row not in (1, 2):
        raise ValueError(f"Unsupported threads_per_row={threads_per_row}; expected 1 or 2")
    wpg = L5_FUSED_WORDS_PER_G64[r]

    if use_exp_offset:
        w_ptr_decl = f"    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);\n"
    else:
        w_ptr_decl = "    auto w_exp = fused;\n"

    if threads_per_row == 2:
        sub_stmt = "if (half_idx != 0u) sc *= SUBGAIN_LUT[w3 >> 26];" if use_subgain else ""
        setup = f"""
    uint rn = tid >> 1;
    uint half_idx = tid & 1u;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_padded}u + half_idx * 32u;
"""
        if r == 3:
            body = f"""        auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
        uint2 qw = row_valid ? l5_nax_load_u2(wp + (half_idx << 1)) : uint2(0u);
        uint o_x = simd_shuffle_xor(qw.x, 1);
        uint o_y = simd_shuffle_xor(qw.y, 1);
        if (row_valid) {{
            uint w_h = (half_idx == 0u) ? qw.x : o_y;
            uint w2  = (half_idx == 0u) ? o_x  : qw.x;
            uint w3  = (half_idx == 0u) ? o_y  : qw.y;
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float shift_val = (w_h >> 31) ? SHIFT1 : SHIFT0;
            decode_l5_32d_r3_tg(b_mask, z0_mask, shift_val, sc, dst_w);
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
        }}"""
        elif r == 4:
            # Coalesced `u2_u1` lane-pair load (1x uint2 + 1x uint + 2x simd_shuffle_xor)
            if dg:
                r4_dec = f"""            float sc = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            bool m1 = (w3 & 0x8000u) != 0u;
            {sub_stmt}
            float shift_val = (m1 ? M1_SH0 : M0_SH0) + ((w_h >> 31) ? 1.0f : 0.0f);
            float cz1_val = m1 ? M1_CZ1 : M0_CZ1;
            decode_l5_32d_r4_dg_tg(b_mask, z0_mask, z1_m, shift_val, cz1_val, sc, dst_w);"""
            else:
                r4_dec = f"""            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float shift_val = (w_h >> 31) ? SHIFT1 : SHIFT0;
            decode_l5_32d_r4_tg(b_mask, z0_mask, z1_m, shift_val, sc, dst_w);"""
            body = f"""        auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
        uint2 a_pair = row_valid ? l5_nax_load_u2(wp + (half_idx << 2)) : uint2(0u);
        uint b_word = row_valid ? wp[2u + half_idx] : 0u;
        uint send_a = (half_idx == 0u) ? a_pair.y : a_pair.x;
        uint recv_a = simd_shuffle_xor(send_a, 1);
        uint recv_b = simd_shuffle_xor(b_word, 1);
        if (row_valid) {{
            uint w_h  = (half_idx == 0u) ? a_pair.x : recv_a;
            uint w2   = (half_idx == 0u) ? b_word   : recv_b;
            uint w3   = (half_idx == 0u) ? recv_b   : b_word;
            uint z1_m = (half_idx == 0u) ? recv_a   : a_pair.y;
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
{r4_dec}
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
        }}"""
        else:
            if dg:
                r5_dec = f"""            float sc = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            bool m1 = (w3 & 0x8000u) != 0u;
            {sub_stmt}
            float shift_val = (m1 ? M1_SH0 : M0_SH0) + ((w_h >> 31) ? 1.0f : 0.0f);
            float cz2_val = m1 ? M1_CZ2 : M0_CZ2;
            decode_l5_32d_r5_dg_tg(b_mask, z0_mask, z1_mid, z2_msb, shift_val, cz2_val, sc, dst_w);"""
            else:
                r5_dec = f"""            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float shift_val = (w_h >> 31) ? SHIFT1 : SHIFT0;
            decode_l5_32d_r5_tg(b_mask, z0_mask, z1_mid, z2_msb, shift_val, sc, dst_w);"""
            body = f"""        auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
        uint4 q = row_valid ? l5_nax_load_u4(wp + (half_idx << 2)) : uint4(0u);
        uint ox = simd_shuffle_xor(q.x, 1);
        uint oy = simd_shuffle_xor(q.y, 1);
        uint oz = simd_shuffle_xor(q.z, 1);
        uint ow = simd_shuffle_xor(q.w, 1);
        if (row_valid) {{
            uint w_h    = (half_idx == 0u) ? q.x : oy;
            uint w2     = (half_idx == 0u) ? q.z : oz;
            uint w3     = (half_idx == 0u) ? q.w : ow;
            uint z1_mid = (half_idx == 0u) ? ox  : q.y;
            uint z2_msb = (half_idx == 0u) ? oz  : q.w;
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
{r5_dec}
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
        }}"""
        return w_ptr_decl, setup, body

    # threads_per_row == 1: 64 weights/thread (32t BN=32 dense small-M, 64t BN=64 MoE128)
    sub1 = "float sc1 = sc0 * SUBGAIN_LUT[w3 >> 26];" if use_subgain else "float sc1 = sc0;"
    setup = f"""
    uint rn = tid;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_padded}u;
"""
    if r == 3:
        body = f"""        if (row_valid) {{
            auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
            uint4 q = l5_nax_load_u4(wp);
            uint w_h0 = q.x, w_h1 = q.y, w2 = q.z, w3 = q.w;
            float sc0 = float(as_type<half>(ushort(w3)));
            {sub1}
            uint b0, z00, b1, z01;
            recover_l5_const(w2 & 0xFFFFu, (w3 >> 16) & 31u, (w_h0 & 0x7FFFFFFFu), b0, z00);
            decode_l5_32d_r3_tg(b0, z00, (w_h0 >> 31) ? SHIFT1 : SHIFT0, sc0, dst_w);
            recover_l5_const(w2 >> 16, (w3 >> 21) & 31u, (w_h1 & 0x7FFFFFFFu), b1, z01);
            decode_l5_32d_r3_tg(b1, z01, (w_h1 >> 31) ? SHIFT1 : SHIFT0, sc1, dst_w + 32u);
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            L5_NAX_UNROLL
            for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
        }}"""
    elif r == 4:
        if dg:
            r4_1t = f"""            float sc0 = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            {sub1}
            uint b0, z00, b1, z01;
            recover_l5_const(w2 & 0xFFFFu, (w3 >> 16) & 31u, (w_h0 & 0x7FFFFFFFu), b0, z00);
            decode_l5_32d_r4_dg_tg(b0, z00, z1_0, ((w3 & 0x8000u) ? M1_SH0 : M0_SH0) + ((w_h0 >> 31) ? 1.0f : 0.0f), (w3 & 0x8000u) ? M1_CZ1 : M0_CZ1, sc0, dst_w);
            recover_l5_const(w2 >> 16, (w3 >> 21) & 31u, (w_h1 & 0x7FFFFFFFu), b1, z01);
            decode_l5_32d_r4_dg_tg(b1, z01, z1_1, ((w3 & 0x8000u) ? M1_SH0 : M0_SH0) + ((w_h1 >> 31) ? 1.0f : 0.0f), (w3 & 0x8000u) ? M1_CZ1 : M0_CZ1, sc1, dst_w + 32u);"""
        else:
            r4_1t = f"""            float sc0 = float(as_type<half>(ushort(w3)));
            {sub1}
            uint b0, z00, b1, z01;
            recover_l5_const(w2 & 0xFFFFu, (w3 >> 16) & 31u, (w_h0 & 0x7FFFFFFFu), b0, z00);
            decode_l5_32d_r4_tg(b0, z00, z1_0, (w_h0 >> 31) ? SHIFT1 : SHIFT0, sc0, dst_w);
            recover_l5_const(w2 >> 16, (w3 >> 21) & 31u, (w_h1 & 0x7FFFFFFFu), b1, z01);
            decode_l5_32d_r4_tg(b1, z01, z1_1, (w_h1 >> 31) ? SHIFT1 : SHIFT0, sc1, dst_w + 32u);"""
        body = f"""        if (row_valid) {{
            auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
            uint2 p0 = l5_nax_load_u2(wp + 0u);
            uint2 p1 = l5_nax_load_u2(wp + 2u);
            uint2 p2 = l5_nax_load_u2(wp + 4u);
            uint w_h0 = p0.x, w_h1 = p0.y, w2 = p1.x, w3 = p1.y, z1_0 = p2.x, z1_1 = p2.y;
{r4_1t}
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            L5_NAX_UNROLL
            for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
        }}"""
    else:
        if dg:
            r5_1t = f"""            float sc0 = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            {sub1}
            uint b0, z00, b1, z01;
            recover_l5_const(w2 & 0xFFFFu, (w3 >> 16) & 31u, (w_h0 & 0x7FFFFFFFu), b0, z00);
            decode_l5_32d_r5_dg_tg(b0, z00, q1.x, q1.z, ((w3 & 0x8000u) ? M1_SH0 : M0_SH0) + ((w_h0 >> 31) ? 1.0f : 0.0f), (w3 & 0x8000u) ? M1_CZ2 : M0_CZ2, sc0, dst_w);
            recover_l5_const(w2 >> 16, (w3 >> 21) & 31u, (w_h1 & 0x7FFFFFFFu), b1, z01);
            decode_l5_32d_r5_dg_tg(b1, z01, q1.y, q1.w, ((w3 & 0x8000u) ? M1_SH0 : M0_SH0) + ((w_h1 >> 31) ? 1.0f : 0.0f), (w3 & 0x8000u) ? M1_CZ2 : M0_CZ2, sc1, dst_w + 32u);"""
        else:
            r5_1t = f"""            float sc0 = float(as_type<half>(ushort(w3)));
            {sub1}
            uint b0, z00, b1, z01;
            recover_l5_const(w2 & 0xFFFFu, (w3 >> 16) & 31u, (w_h0 & 0x7FFFFFFFu), b0, z00);
            decode_l5_32d_r5_tg(b0, z00, q1.x, q1.z, (w_h0 >> 31) ? SHIFT1 : SHIFT0, sc0, dst_w);
            recover_l5_const(w2 >> 16, (w3 >> 21) & 31u, (w_h1 & 0x7FFFFFFFu), b1, z01);
            decode_l5_32d_r5_tg(b1, z01, q1.y, q1.w, (w_h1 >> 31) ? SHIFT1 : SHIFT0, sc1, dst_w + 32u);"""
        body = f"""        if (row_valid) {{
            auto wp = w_exp + ((size_t)row_clamped * num_groups + g) * {wpg}u;
            uint4 q0 = l5_nax_load_u4(wp + 0u);
            uint4 q1 = l5_nax_load_u4(wp + 4u);
            uint w_h0 = q0.x, w_h1 = q0.y, w2 = q0.z, w3 = q0.w;
{r5_1t}
        }} else {{
            threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
            L5_NAX_UNROLL
            for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
        }}"""
    return w_ptr_decl, setup, body


def _build_l5_nax_mpp_source(
    *,
    bm: int,
    bn: int,
    num_sgs: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dtype: mx.Dtype,
    relaxed: bool = True,
    bk_padded: int = L5_NAX_BK_PADDED,
    dual_grid: bool = False,
) -> tuple[str, list[str], str]:
    """Build Arm 1 zero-``tg_x`` direct-device ``MPP::matmul2d`` MSL source for dense L5."""
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid, symmetric=symmetric)
    if dtype not in (mx.bfloat16, mx.float16):
        raise ValueError(f"Zero-tg_x MPP::matmul2d requires BF16 or FP16, got {dtype}")
    threads = num_sgs * 32
    if threads % bn != 0:
        raise ValueError(f"threads={threads} must be divisible by bn={bn}")
    tpr = threads // bn
    op_t = "half" if dtype == mx.float16 else "bfloat"
    out_t = _mpp_type_name(dtype)
    rel_str = "true" if relaxed else "false"
    shift_consts = _dual_grid_metal_consts(r, dg, symmetric)

    w_ptr_decl, w_setup, w_body = _emit_l5_nax_weight_loader(
        box_bits=r,
        use_subgain=use_subgain,
        threads_per_row=tpr,
        bk_padded=bk_padded,
        op_t=op_t,
        use_exp_offset=False,
        dual_grid=dg,
    )
    input_names = ["x", "fused", "params"]
    dtag = _dtype_tag(dtype)
    kname = (
        f"l5_nax_mpp_bm{bm}_bn{bn}_sg{num_sgs}_r{r}_sym{int(symmetric)}"
        f"_sub{int(use_subgain)}_dg{int(dg)}_rel{int(relaxed)}_pad{bk_padded}_{dtag}"
    )

    src = f"""
    constexpr int BM = {bm};
    constexpr int BN = {bn};
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * (uint)BM;
    if (t_start >= M) return;
    uint t_len = min((uint)BM, M - t_start);
    uint n_base = threadgroup_position_in_grid.x * (uint)BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint num_groups = K >> 6;
{w_ptr_decl}
    threadgroup {op_t} Ws[BN * {bk_padded}];

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, {rel_str}, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<{num_sgs}>> mm;

    auto tX_dev = tensor<device {op_t}, dextents<int, 2>, tensor_inline>(
        const_cast<device {op_t}*>(x), dextents<int, 2>{{int(K), int(M)}}, array<int, 2>{{1, int(K)}}
    );
    auto tX_sample = tX_dev.slice<64, BM>(0, int(t_start));
    auto tW = tensor<threadgroup {op_t}, dextents<int, 2>, tensor_inline>(
        Ws, dextents<int, 2>{{64, BN}}, array<int, 2>{{1, {bk_padded}}}
    );

    auto cF = mm.get_destination_cooperative_tensor<decltype(tX_sample), decltype(tW), float>();
    const uint16_t CAP = cF.get_capacity();
    L5_NAX_UNROLL
    for (uint16_t i = 0; i < CAP; ++i) {{
        if (cF.is_valid_element(i)) cF[i] = 0.0f;
    }}
{w_setup}
    for (uint g = 0u; g < num_groups; ++g) {{
        int k_off = int(g << 6);
{w_body}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tX_k = tX_dev.slice<64, BM>(k_off, int(t_start));
        mm.run(tX_k, tW, cF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    L5_NAX_UNROLL
    for (uint16_t i = 0; i < CAP; ++i) {{
        if (cF.is_valid_element(i)) {{
            auto idx = cF.get_multidimensional_index(i);
            uint c = uint(idx[0]);
            uint r = uint(idx[1]);
            uint col = n_base + c;
            if (r < t_len && col < N) {{
                out[(size_t)(t_start + r) * N + col] = static_cast<{out_t}>(cF[i]);
            }}
        }}
    }}
"""
    return src, input_names, kname


def _get_l5_nax_mpp_kernel(
    *,
    bm: int,
    bn: int,
    num_sgs: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dtype: mx.Dtype,
    relaxed: bool = True,
    bk_padded: int = L5_NAX_BK_PADDED,
    dual_grid: bool = False,
) -> Any:
    key = (
        bm,
        bn,
        num_sgs,
        int(box_bits),
        bool(symmetric),
        bool(use_subgain),
        bool(dual_grid),
        _dtype_tag(dtype),
        bool(relaxed),
        int(bk_padded),
    )
    kern = _NAX_MPP_KERNELS.get(key)
    if kern is not None:
        return kern
    src, input_names, kname = _build_l5_nax_mpp_source(
        bm=bm,
        bn=bn,
        num_sgs=num_sgs,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dtype=dtype,
        relaxed=relaxed,
        bk_padded=bk_padded,
        dual_grid=dual_grid,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_build_nax_header(),
        ensure_row_contiguous=True,
    )
    _NAX_MPP_KERNELS[key] = kern
    return kern


def _build_l5_naxtile_source(
    *,
    mode_kind: str,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool = False,
    relaxed: bool = True,
    bk_padded: int = L5_NAX_BK_PADDED,
    dual_grid: bool = False,
) -> tuple[str, list[str], str]:
    """Build Arm 2 zero-``tg_x`` scalar-register unrolled ``NAXTile`` MSL source for L5."""
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid, symmetric=symmetric)
    if mode_kind not in ("dense", "grouped"):
        raise ValueError(f"Unsupported mode_kind={mode_kind!r}; expected 'dense' or 'grouped'")
    if bm % (wm * 16) != 0 or bn % (wn * 16) != 0:
        raise ValueError(f"Invalid NAXTile ({bm}, {bn}) for WM={wm}, WN={wn}")
    if sk not in (16, 32):
        raise ValueError(f"Unsupported sk={sk}; expected 16 or 32")

    sm = bm // wm
    sn = bn // wn
    tm = sm // 16
    tn = sn // 16
    tk = sk // 16
    if tn % 2 != 0:
        raise ValueError(f"NAXTile 16x32x16 requires even TN=SN/16, got SN={sn} (TN={tn})")
    threads = wm * wn * 32
    if threads % bn != 0:
        raise ValueError(f"threads={threads} must be divisible by bn={bn}")
    tpr = threads // bn

    op_t = "half" if dtype == mx.float16 else "bfloat"
    out_t = _mpp_type_name(dtype)
    rel_str = "true" if relaxed else "false"
    shift_consts = _dual_grid_metal_consts(r, dg, symmetric)

    if mode_kind == "dense":
        tile_header = """
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * (uint)BM;
    if (t_start >= M) return;
    uint t_len = min((uint)BM, M - t_start);
"""
        tok_decl = ""
        use_gather = False
        extra_inputs: list[str] = []
        use_exp_offset = False
    else:
        tile_header = """
    uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    uint ti = tile_idx * 3u;
    uint exp = tile_meta[ti + 0u];
    uint t_start = tile_meta[ti + 1u];
    uint t_len = tile_meta[ti + 2u];
"""
        if use_explicit_lhs:
            tok_decl = f"""
    threadgroup uint tg_toks[BM];
    for (uint ti_x = tid; ti_x < (uint)BM; ti_x += {threads}u) {{
        tg_toks[ti_x] = (ti_x < t_len) ? lhs_indices[t_start + ti_x] : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            use_gather = True
        else:
            tok_decl = ""
            use_gather = False
        extra_inputs = ["lhs_indices", "tile_meta", "tile_count"]
        use_exp_offset = True

    w_ptr_decl, w_setup, w_body = _emit_l5_nax_weight_loader(
        box_bits=r,
        use_subgain=use_subgain,
        threads_per_row=tpr,
        bk_padded=bk_padded,
        op_t=op_t,
        use_exp_offset=use_exp_offset,
        dual_grid=dg,
    )
    input_names = ["x", "fused", *extra_inputs, "params"]
    dtag = _dtype_tag(dtype)
    kname = (
        f"l5_{mode_kind}_nt_bm{bm}_bn{bn}_w{wm}x{wn}_sk{sk}_r{r}_sym{int(symmetric)}"
        f"_sub{int(use_subgain)}_dg{int(dg)}_rel{int(relaxed)}_pad{bk_padded}_{dtag}_lhs{int(use_explicit_lhs)}"
    )

    # Python-unrolled named scalar registers (ZERO C-array Dtile[] stack spills!).
    # For large tiles (`tm * tn >= 4`, e.g. BM=64 2x2 / BM=128 4x1), keep the non-unrolled
    # `kk1` sub-loop (`L5_NAX_NO_UNROLL`) without a `volatile int` stack-slot barrier so AGX
    # allocates 0 B stack frame on Apple10 (`16 B -> 0 B`) while preventing LLVM from
    # overlapping both SK=32 halves.
    # For small tiles (`tm * tn <= 2`, e.g. BM=16 1x1 / MoE128 1x2 / BM=32 2x2), register pressure
    # is tiny so unrolling `ks in (0, 32)` lets M5 pipeline loads cleanly (`1.45-1.48x` M=4..16).
    d_decls = "\n".join(
        f"    metal::vec<float, 8> d_{mm}_{nn} = metal::vec<float, 8>(0.0f);"
        for mm in range(tm)
        for nn in range(tn)
    )
    use_kk1_loop = (tm * tn) >= 4

    def _emit_mma_body(aligned_x: bool, gathered_x: bool) -> str:
        if use_kk1_loop:
            lines: list[str] = [
                "            L5_NAX_NO_UNROLL",
                f"            for (int kk1 = 0; kk1 < 64; kk1 += {sk}) {{",
            ]
            for mm in range(tm):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> a_{mm}_{kk};")
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> b_{nn}_{kk};")
            for mm in range(tm):
                for kk in range(tk):
                    if gathered_x:
                        lines.append(
                            f"                l5_nax_frag_load_dev_gathered<{op_t}>("
                            f"a_{mm}_{kk}, x + (size_t)(k_off + uint(kk1)), int(K), tg_toks + tm, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
                    elif aligned_x:
                        lines.append(
                            f"                l5_nax_frag_load_dev_aligned<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                l5_nax_frag_load_dev_rows<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(
                        f"                l5_nax_frag_load_tg<{op_t}, BK_PAD>("
                        f"b_{nn}_{kk}, Ws + (int(tn) * BK_PAD) + kk1, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(tk):
                        lines.append(
                            f"                l5_nax_mma_16x32x16<{op_t}, {op_t}, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
            return "\n".join(lines)

        lines = []
        for ks in range(0, 64, sk):
            lines.append("            {")
            for mm in range(tm):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> a_{mm}_{kk};")
                    if gathered_x:
                        lines.append(
                            f"                l5_nax_frag_load_dev_gathered<{op_t}>("
                            f"a_{mm}_{kk}, x + (size_t)(k_off + {ks}), int(K), tg_toks + tm, "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
                    elif aligned_x:
                        lines.append(
                            f"                l5_nax_frag_load_dev_aligned<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                l5_nax_frag_load_dev_rows<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> b_{nn}_{kk};")
                    lines.append(
                        f"                l5_nax_frag_load_tg<{op_t}, BK_PAD>("
                        f"b_{nn}_{kk}, Ws + (int(tn) * BK_PAD) + {ks}, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(tk):
                        lines.append(
                            f"                l5_nax_mma_16x32x16<{op_t}, {op_t}, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
        return "\n".join(lines)

    if use_gather:
        mma_gather = _emit_mma_body(aligned_x=False, gathered_x=True)
        k_loop_dispatch = f"""
    L5_NAX_NO_UNROLL
    for (uint g = 0u; g < num_groups; ++g) {{
        uint k_off = g << 6;
{w_body}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {{
{mma_gather}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""
    else:
        mma_aligned = _emit_mma_body(aligned_x=True, gathered_x=False)
        mma_tail = _emit_mma_body(aligned_x=False, gathered_x=False)
        # Threadgroup-uniform branch hoisted outside K-loop (never diverges across barriers)
        k_loop_dispatch = f"""
    const bool tgp_aligned = (t_len == (uint)BM) && (n_base + (uint)BN <= N);
    if (tgp_aligned) {{
        L5_NAX_NO_UNROLL
        for (uint g = 0u; g < num_groups; ++g) {{
            uint k_off = g << 6;
{w_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_aligned}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        L5_NAX_NO_UNROLL
        for (uint g = 0u; g < num_groups; ++g) {{
            uint k_off = g << 6;
{w_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {{
{mma_tail}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
"""

    store_aligned = "\n".join(
        f"            l5_nax_frag_store_dev_aligned<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, short({mm * 16}), short({nn * 16}));"
        for mm in range(tm)
        for nn in range(tn)
    )
    store_safe = "\n".join(
        f"            l5_nax_frag_store_dev_safe<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, short({mm * 16}), short({nn * 16}), sgp_sm, sgp_sn);"
        for mm in range(tm)
        for nn in range(tn)
    )

    src = f"""
    constexpr int BM = {bm};
    constexpr int BN = {bn};
    constexpr int BK_PAD = {bk_padded};
    constexpr short SM = {sm};
    constexpr short SN = {sn};
{shift_consts}
    using OutT = {out_t};

    uint N = params[0];
    uint K = params[1];
{tile_header}
    uint n_base = threadgroup_position_in_grid.x * (uint)BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    ushort simd_lid = thread_index_in_simdgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint num_groups = K >> 6;
{w_ptr_decl}
    threadgroup {op_t} Ws[BN * BK_PAD];
{tok_decl}
    const short tm = SM * short(simd_gid / {wn}u);
    const short tn = SN * short(simd_gid % {wn}u);
    const short sgp_sm = short(clamp(int(t_len) - int(tm), 0, int(SM)));
    const short sgp_sn = short(clamp(int(N) - int(n_base + uint(tn)), 0, int(SN)));
    const bool sg_active = (sgp_sm > 0) && (sgp_sn > 0);
    const bool sg_aligned_m = (sgp_sm == SM);
    const bool sg_aligned_n = (sgp_sn == SN);
    const short2 sc_coord = l5_nax_get_coord(simd_lid);

    auto x_sg = x + (size_t)(t_start + uint(tm)) * K;
    (void)x_sg;

{d_decls}
{w_setup}
{k_loop_dispatch}

    if (sg_active) {{
        device OutT* y_sg = out + (size_t)(t_start + uint(tm)) * N + (n_base + uint(tn));
        if (sg_aligned_m && sg_aligned_n) {{
{store_aligned}
        }} else {{
{store_safe}
        }}
    }}
"""
    return src, input_names, kname


def _get_l5_naxtile_kernel(
    *,
    mode_kind: str,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool = False,
    relaxed: bool = True,
    bk_padded: int = L5_NAX_BK_PADDED,
    dual_grid: bool = False,
) -> Any:
    key = (
        mode_kind,
        int(bm),
        int(bn),
        int(wm),
        int(wn),
        int(sk),
        int(box_bits),
        bool(symmetric),
        bool(use_subgain),
        bool(dual_grid),
        _dtype_tag(dtype),
        bool(use_explicit_lhs),
        bool(relaxed),
        int(bk_padded),
    )
    kern = _NAX_TILE_KERNELS.get(key)
    if kern is not None:
        return kern
    src, input_names, kname = _build_l5_naxtile_source(
        mode_kind=mode_kind,
        bm=bm,
        bn=bn,
        wm=wm,
        wn=wn,
        sk=sk,
        box_bits=box_bits,
        symmetric=symmetric,
        use_subgain=use_subgain,
        dtype=dtype,
        use_explicit_lhs=use_explicit_lhs,
        relaxed=relaxed,
        bk_padded=bk_padded,
        dual_grid=dual_grid,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_build_nax_header(),
        ensure_row_contiguous=True,
    )
    _NAX_TILE_KERNELS[key] = kern
    return kern


def _run_l5_nax_dense(
    x_2d: mx.array,
    fused: mx.array,
    *,
    n_dim: int,
    k_dim: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dense_bm: int | None = None,
    dual_grid: bool = False,
) -> mx.array:
    """Execute dense ``E == 1`` Apple10 zero-``tg_x`` NAX matmul without ``[0]`` weight slicing."""
    m_rows = int(x_2d.shape[0])
    plan = _select_l5_nax_dense_plan(m_rows, x_2d.dtype, dense_bm=dense_bm)
    params = _get_u32_params(n_dim, k_dim, m_rows)
    n_tgs = (n_dim + plan.bn - 1) // plan.bn
    m_tgs = (m_rows + plan.bm - 1) // plan.bm
    threads = plan.num_sgs * 32

    if plan.kind == "mpp":
        kern = _get_l5_nax_mpp_kernel(
            bm=plan.bm,
            bn=plan.bn,
            num_sgs=plan.num_sgs,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dtype=x_2d.dtype,
            relaxed=plan.relaxed,
            bk_padded=plan.bk_padded,
            dual_grid=dual_grid,
        )
    else:
        kern = _get_l5_naxtile_kernel(
            mode_kind="dense",
            bm=plan.bm,
            bn=plan.bn,
            wm=plan.wm,
            wn=plan.wn,
            sk=plan.sk,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dtype=x_2d.dtype,
            use_explicit_lhs=False,
            relaxed=plan.relaxed,
            bk_padded=plan.bk_padded,
            dual_grid=dual_grid,
        )

    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        grid=(n_tgs * threads, m_tgs, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


# ---------------------------------------------------------------------------
# 4B. Legacy `simdgroup_matrix<float, 8, 8>` Fallback Tiled Kernel (`BK=32`)
# ---------------------------------------------------------------------------


def _build_mma_header() -> str:
    global _MMA_HEADER_CACHE
    if _MMA_HEADER_CACHE is not None:
        return _MMA_HEADER_CACHE
    const_tables = _l5_const_tables_metal_snippet()
    _MMA_HEADER_CACHE = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
{const_tables}

inline void decode_l5_16d_r3_f32(
    uint b_mask, uint z0_mask, uint bit_off, float base, float s2, threadgroup float* dst
) {{
    uint bm = b_mask >> bit_off;
    uint z0 = z0_mask >> bit_off;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        uint q = ((bm >> i) & 1u) | (((z0 >> i) & 1u) << 1u);
        dst[i] = fma(float(q), s2, base);
    }}
}}

inline void decode_l5_16d_r4_f32(
    uint b_mask, uint z0_mask, uint z1_mask, uint bit_off, float base, float s2, threadgroup float* dst
) {{
    uint bm = b_mask >> bit_off;
    uint z0 = z0_mask >> bit_off;
    uint z1 = z1_mask >> bit_off;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        uint q = ((bm >> i) & 1u) | (((z0 >> i) & 1u) << 1u) | (((z1 >> i) & 1u) << 2u);
        dst[i] = fma(float(q), s2, base);
    }}
}}

inline void decode_l5_16d_r5_f32(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask, uint bit_off, float base, float s2, threadgroup float* dst
) {{
    uint bm = b_mask >> bit_off;
    uint z0 = z0_mask >> bit_off;
    uint z1 = z1_mask >> bit_off;
    uint z2 = z2_mask >> bit_off;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        uint q = ((bm >> i) & 1u) | (((z0 >> i) & 1u) << 1u)
               | (((z1 >> i) & 1u) << 2u) | (((z2 >> i) & 1u) << 3u);
        dst[i] = fma(float(q), s2, base);
    }}
}}

inline void decode_l5_16d_r4_dg_f32(
    uint b_mask, uint z0_mask, uint z1_mask, uint bit_off,
    float shift_val, float cz1_val, float sc, threadgroup float* dst
) {{
    uint bm = b_mask >> bit_off;
    uint z0 = z0_mask >> bit_off;
    uint z1 = z1_mask >> bit_off;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        float v = shift_val
                + (((bm >> i) & 1u) ? 2.0f : 0.0f)
                + (((z0 >> i) & 1u) ? 4.0f : 0.0f)
                + (((z1 >> i) & 1u) ? cz1_val : 0.0f);
        dst[i] = v * sc;
    }}
}}

inline void decode_l5_16d_r5_dg_f32(
    uint b_mask, uint z0_mask, uint z1_mask, uint z2_mask, uint bit_off,
    float shift_val, float cz1_val, float cz2_val, float sc, threadgroup float* dst
) {{
    uint bm = b_mask >> bit_off;
    uint z0 = z0_mask >> bit_off;
    uint z1 = z1_mask >> bit_off;
    uint z2 = z2_mask >> bit_off;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {{
        float v = shift_val
                + (((bm >> i) & 1u) ? 2.0f : 0.0f)
                + (((z0 >> i) & 1u) ? 4.0f : 0.0f)
                + (((z1 >> i) & 1u) ? cz1_val : 0.0f)
                + (((z2 >> i) & 1u) ? cz2_val : 0.0f);
        dst[i] = v * sc;
    }}
}}
"""
    return _MMA_HEADER_CACHE


def _get_l5_mma_kernel(
    mode_kind: str,  # "dense" or "grouped"
    bm: int,
    bn: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    dtype: mx.Dtype,
    use_explicit_lhs: bool,
    dual_grid: bool = False,
) -> Any:
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    dtag = _dtype_tag(dtype)
    key = (mode_kind, bm, bn, box_bits, symmetric, use_subgain, dtag, use_explicit_lhs, dg)
    kern = _MMA_KERNELS.get(key)
    if kern is not None:
        return kern

    if bm not in (16, 32) or bn != 64:
        raise ValueError(f"Unsupported MMA tile ({bm}, {bn}); expected BM in (16,32), BN=64")

    n_threads = 128
    sgs_m, sgs_n = 2, 2
    sg_mt = (bm // sgs_m) // 8
    sg_nt = (bn // sgs_n) // 8
    stride = 36
    shift_consts = _dual_grid_metal_consts(box_bits, dg, symmetric)
    t_metal = _metal_type_name(dtype)
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]

    x_t_per_row = 4 if bm == 32 else 8
    x_chunk = 32 // x_t_per_row
    x_rows_per_pass = n_threads // x_t_per_row

    if mode_kind == "dense":
        tile_header = """
    uint M = params[2];
    uint exp = 0u;
    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);
"""
        tok_load_expr = "(t_start + tid)"
        input_names = ["x", "fused", "params"]
    else:
        tile_header = """
    uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;
    uint ti = tile_idx * 3u;
    uint exp = tile_meta[ti + 0u];
    uint t_start = tile_meta[ti + 1u];
    uint t_len = tile_meta[ti + 2u];
"""
        tok_load_expr = "lhs_indices[t_start + tid]" if use_explicit_lhs else "(t_start + tid)"
        input_names = ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]

    if dtype in (mx.float16, mx.bfloat16):
        if x_chunk == 8:
            x_load_body = f"""
                const device uint4* xq = reinterpret_cast<const device uint4*>(xp);
                uint4 raw = xq[0];
                const thread {t_metal}* vx = reinterpret_cast<const thread {t_metal}*>(&raw);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = float(vx[0]); dx[1] = float(vx[1]); dx[2] = float(vx[2]); dx[3] = float(vx[3]);
                dx[4] = float(vx[4]); dx[5] = float(vx[5]); dx[6] = float(vx[6]); dx[7] = float(vx[7]);
"""
        else:
            x_load_body = f"""
                const device uint2* xq = reinterpret_cast<const device uint2*>(xp);
                uint2 raw = xq[0];
                const thread {t_metal}* vx = reinterpret_cast<const thread {t_metal}*>(&raw);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = float(vx[0]); dx[1] = float(vx[1]); dx[2] = float(vx[2]); dx[3] = float(vx[3]);
"""
    else:
        if x_chunk == 8:
            x_load_body = """
                const device float4* xq = reinterpret_cast<const device float4*>(xp);
                float4 v0 = xq[0], v1 = xq[1];
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = v0.x; dx[1] = v0.y; dx[2] = v0.z; dx[3] = v0.w;
                dx[4] = v1.x; dx[5] = v1.y; dx[6] = v1.z; dx[7] = v1.w;
"""
        else:
            x_load_body = """
                const device float4* xq = reinterpret_cast<const device float4*>(xp);
                float4 v0 = xq[0];
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = v0.x; dx[1] = v0.y; dx[2] = v0.z; dx[3] = v0.w;
"""

    sub_stmt = "if (half_idx != 0u) sc *= SUBGAIN_LUT[w3 >> 26];" if use_subgain else ""
    if box_bits == 3:
        w_decode_body = f"""
            auto wp = w_exp + ((size_t)row_g * num_groups + g) * {wpg}u;
            uint w_h = wp[half_idx];
            uint w2 = wp[2];
            uint w3 = wp[3];
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float base = ((w_h >> 31) ? SHIFT1 : SHIFT0) * sc;
            decode_l5_16d_r3_f32(b_mask, z0_mask, w_lane * 16u, base, 2.0f * sc, &sh.mat.w[rn][w_lane * 16u]);
"""
    elif box_bits == 4:
        if dg:
            r4_mma = f"""            float sc = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            bool m1 = (w3 & 0x8000u) != 0u;
            {sub_stmt}
            float shift_val = (m1 ? M1_SH0 : M0_SH0) + ((w_h >> 31) ? 1.0f : 0.0f);
            float cz1_val = m1 ? M1_CZ1 : M0_CZ1;
            decode_l5_16d_r4_dg_f32(b_mask, z0_mask, z1_m, w_lane * 16u, shift_val, cz1_val, sc, &sh.mat.w[rn][w_lane * 16u]);"""
        else:
            r4_mma = f"""            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float base = ((w_h >> 31) ? SHIFT1 : SHIFT0) * sc;
            decode_l5_16d_r4_f32(b_mask, z0_mask, z1_m, w_lane * 16u, base, 2.0f * sc, &sh.mat.w[rn][w_lane * 16u]);"""
        w_decode_body = f"""
            auto wp = w_exp + ((size_t)row_g * num_groups + g) * {wpg}u;
            uint w_h = wp[half_idx];
            uint w2 = wp[2];
            uint w3 = wp[3];
            uint z1_m = wp[4u + half_idx];
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
{r4_mma}
"""
    else:
        if dg:
            r5_mma = f"""            float sc = float(as_type<half>(ushort(w3 & 0x7FFFu)));
            bool m1 = (w3 & 0x8000u) != 0u;
            {sub_stmt}
            float shift_val = (m1 ? M1_SH0 : M0_SH0) + ((w_h >> 31) ? 1.0f : 0.0f);
            float cz1_val = m1 ? M1_CZ1 : M0_CZ1;
            float cz2_val = m1 ? M1_CZ2 : M0_CZ2;
            decode_l5_16d_r5_dg_f32(b_mask, z0_mask, z1_mid, z2_msb, w_lane * 16u, shift_val, cz1_val, cz2_val, sc, &sh.mat.w[rn][w_lane * 16u]);"""
        else:
            r5_mma = f"""            float sc = float(as_type<half>(ushort(w3)));
            {sub_stmt}
            float base = ((w_h >> 31) ? SHIFT1 : SHIFT0) * sc;
            decode_l5_16d_r5_f32(b_mask, z0_mask, z1_mid, z2_msb, w_lane * 16u, base, 2.0f * sc, &sh.mat.w[rn][w_lane * 16u]);"""
        w_decode_body = f"""
            auto wp = w_exp + ((size_t)row_g * num_groups + g) * {wpg}u;
            uint w_h = wp[half_idx];
            uint w2 = wp[2];
            uint w3 = wp[3];
            uint z1_mid = wp[4u + half_idx];
            uint z2_msb = wp[6u + half_idx];
            uint a_msg = (half_idx == 0u) ? (w2 & 0xFFFFu) : (w2 >> 16);
            uint m_idx = (half_idx == 0u) ? ((w3 >> 16) & 31u) : ((w3 >> 21) & 31u);
            uint b_mask, z0_mask;
            recover_l5_const(a_msg, m_idx, (w_h & 0x7FFFFFFFu), b_mask, z0_mask);
{r5_mma}
"""

    src = f"""
    constexpr uint BM = {bm}u;
    constexpr uint BN = {bn}u;
    constexpr uint STRIDE = {stride}u;
    constexpr uint SG_MT = {sg_mt}u;
    constexpr uint SG_NT = {sg_nt}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
{tile_header}
    uint n_base = threadgroup_position_in_grid.x * BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;

    uint num_groups = K >> 6;
    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);

    union TGShared {{
        struct {{
            float x[BM][STRIDE];
            float w[BN][STRIDE];
        }} mat;
        float out[BM][BN];
    }};
    threadgroup TGShared sh;
    threadgroup uint tg_toks[BM];

    if (tid < BM) {{
        tg_toks[tid] = (tid < t_len) ? {tok_load_expr} : 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[SG_MT][SG_NT];
    #pragma unroll
    for (uint im = 0u; im < SG_MT; ++im) {{
        #pragma unroll
        for (uint in = 0u; in < SG_NT; ++in) {{
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }}
    }}

    uint x_lane = tid & ({x_t_per_row}u - 1u);
    uint x_row0 = tid / {x_t_per_row}u;
    uint x_col0 = x_lane * {x_chunk}u;

    uint w_lane = tid & 1u;
    uint rn = tid >> 1;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);

    for (uint g = 0u; g < num_groups; ++g) {{
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {{
            uint k_off = (g << 6) + (half_idx << 5);
            for (uint m = x_row0; m < BM; m += {x_rows_per_pass}u) {{
                if (m < t_len) {{
                    const device {t_metal}* xp = x + (size_t)tg_toks[m] * K + k_off + x_col0;
{x_load_body}
                }} else {{
                    #pragma unroll
                    for (uint j = 0u; j < {x_chunk}u; ++j) {{
                        sh.mat.x[m][x_col0 + j] = 0.0f;
                    }}
                }}
            }}
            if (row_valid) {{
{w_decode_body}
            }} else {{
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {{
                    sh.mat.w[rn][w_lane * 16u + j] = 0.0f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {{
                simdgroup_matrix<float, 8, 8> ma[SG_MT];
                simdgroup_matrix<float, 8, 8> mb[SG_NT];
                #pragma unroll
                for (uint im = 0u; im < SG_MT; ++im) {{
                    uint rm = sg_m * (SG_MT * 8u) + im * 8u;
                    simdgroup_load(ma[im], &sh.mat.x[rm][kk], STRIDE);
                }}
                #pragma unroll
                for (uint in = 0u; in < SG_NT; ++in) {{
                    uint rn_t = sg_n * (SG_NT * 8u) + in * 8u;
                    simdgroup_load(mb[in], &sh.mat.w[rn_t][kk], STRIDE, ulong2(0, 0), true);
                }}
                #pragma unroll
                for (uint im = 0u; im < SG_MT; ++im) {{
                    #pragma unroll
                    for (uint in = 0u; in < SG_NT; ++in) {{
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    #pragma unroll
    for (uint im = 0u; im < SG_MT; ++im) {{
        uint rm = sg_m * (SG_MT * 8u) + im * 8u;
        #pragma unroll
        for (uint in = 0u; in < SG_NT; ++in) {{
            uint rn_t = sg_n * (SG_NT * 8u) + in * 8u;
            simdgroup_store(acc[im][in], &sh.out[rm][rn_t], BN);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < t_len * BN; idx += 128u) {{
        uint m = idx / BN;
        uint col_in_tg = idx - m * BN;
        uint col = n_base + col_in_tg;
        if (col < N) {{
            out[(size_t)(t_start + m) * N + col] = {t_metal}(sh.out[m][col_in_tg]);
        }}
    }}
"""
    tag = (
        f"l5_{mode_kind}_mma_bm{bm}_bn{bn}_r{box_bits}_sym{int(symmetric)}"
        f"_sub{int(use_subgain)}_dg{int(dg)}_{dtag}_lhs{int(use_explicit_lhs)}"
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=_build_mma_header(),
        ensure_row_contiguous=True,
    )
    _MMA_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 4C. Zero-Spill Sparse Grouped Kernels (`B_tile <= 4`: Scalar & 8.5 KiB MT-LUT)
# ---------------------------------------------------------------------------


def _should_use_l5_sparse_grouped_lut(box_bits: int, dtype: mx.Dtype) -> bool:
    """Dispatch BF16/FP16 sparse grouped L5 tiles (`B_tile <= 4`) to the 15-bit integer MT-LUT kernel.

    Keeps FP32 on the exact IEEE-754 FP32 zero-spill scalar register sparse grouped kernel.
    """
    return box_bits in (3, 4, 5) and dtype in (mx.bfloat16, mx.float16)


def _l5_sparse_lut_rn(b_tile: int) -> int:
    """Return rows/sub-simd for `_get_l5_sparse_grouped_lut_kernel` (0 B Mach-O spill)."""
    return 2 if b_tile <= 2 else 1


def _emit_l5_sparse_scalar_mt_block(
    b_count: int,
    *,
    box_bits: int,
    k_lanes: int,
    rn: int,
    use_subgain: bool,
    use_explicit_lhs: bool,
    dg: bool,
    exact_len: bool,
) -> str:
    """Emit zero-spill scalar-register MSL for `t_len >= 2` (zero C-array locals, zero ch-unroll)."""
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    sc_mask = " & 0x7FFFu" if dg else ""
    tok_lines: list[str] = []
    acc_lines: list[str] = []
    for m in range(b_count):
        if m == 0:
            tok_expr = "lhs_indices[t_start]" if use_explicit_lhs else "t_start"
            tok_lines.append(f"    uint tok_0 = {tok_expr};")
        elif exact_len or m == 1:
            tok_expr = f"lhs_indices[t_start + {m}u]" if use_explicit_lhs else f"(t_start + {m}u)"
            tok_lines.append(f"    uint tok_{m} = {tok_expr};")
        else:
            tok_expr = f"lhs_indices[t_start + {m}u]" if use_explicit_lhs else f"(t_start + {m}u)"
            tok_lines.append(f"    uint tok_{m} = (t_len > {m}u) ? ({tok_expr}) : tok_0;")
    for r in range(rn):
        acc_lines.append(
            "    float " + ", ".join(f"acc_{r}_{m} = 0.0f" for m in range(b_count)) + ";"
        )

    row_blocks: list[str] = []
    for r in range(rn):
        ld = _emit_load_g64(
            box_bits,
            0,
            f"w_exp + ((size_t)r{r}_idx * num_groups + g) * {wpg}u",
            indent="            ",
        )
        half_blocks: list[str] = []
        for half_idx in (0, 1):
            w_h = f"w{half_idx}_0"
            a_expr = "(w2_0 & 0xFFFFu)" if half_idx == 0 else "(w2_0 >> 16)"
            m_expr = "((w3_0 >> 16) & 31u)" if half_idx == 0 else "((w3_0 >> 21) & 31u)"
            sce_line = (
                "float sce = sc_0 * SUBGAIN_LUT[w3_0 >> 26];"
                if (half_idx == 1 and use_subgain)
                else "float sce = sc_0;"
            )
            if dg:
                scale_setup = [
                    "                bool m1 = (w3_0 & 0x8000u) != 0u;",
                    f"                float base = ((m1 ? M1_SH0 : M0_SH0) + (({w_h} >> 31) ? 1.0f : 0.0f)) * sce;",
                    "                float s2 = 2.0f * sce, s4 = 4.0f * sce;",
                ]
                if box_bits >= 4:
                    scale_setup.append("                float s8 = (m1 ? M1_CZ1 : M0_CZ1) * sce;")
                if box_bits == 5:
                    scale_setup.append("                float s16 = (m1 ? M1_CZ2 : M0_CZ2) * sce;")
            else:
                scale_setup = [
                    f"                float base = (({w_h} >> 31) ? SHIFT1 : SHIFT0) * sce;",
                    "                float s2 = 2.0f * sce, s4 = 4.0f * sce;",
                ]
                if box_bits >= 4:
                    scale_setup.append("                float s8 = 8.0f * sce;")
                if box_bits == 5:
                    scale_setup.append("                float s16 = 16.0f * sce;")

            z_selects: list[str] = []
            if box_bits == 4:
                z_selects.append(f"                    uint z14 = z{half_idx}m_0 >> sh;")
                z_selects.append(
                    "                    w4 += select(float4(0.0f), float4(s8), "
                    "bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));"
                )
            elif box_bits == 5:
                z_selects.append(f"                    uint z14 = z{half_idx}mid_0 >> sh, z24 = z{half_idx}m_0 >> sh;")
                z_selects.append(
                    "                    w4 += select(float4(0.0f), float4(s8), "
                    "bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));"
                )
                z_selects.append(
                    "                    w4 += select(float4(0.0f), float4(s16), "
                    "bool4(z24 & 1u, z24 & 2u, z24 & 4u, z24 & 8u));"
                )

            dot_lines: list[str] = []
            for m in range(b_count):
                x_addr = f"x + (size_t)tok_{m} * K + (size_t)g * 64u + {half_idx * 32}u + sh"
                if exact_len or m < 2:
                    dot_lines.append(f"                    acc_{r}_{m} += dot(w4, load_x4({x_addr}));")
                else:
                    dot_lines.append(
                        f"                    if (t_len > {m}u) acc_{r}_{m} += dot(w4, load_x4({x_addr}));"
                    )

            half_blocks.append(
                f"""            {{ // half {half_idx}
                uint b_m, z0_m;
                recover_l5_const({a_expr}, {m_expr}, ({w_h} & 0x7FFFFFFFu), b_m, z0_m);
                {sce_line}
{chr(10).join(scale_setup)}
                #pragma clang loop unroll(disable)
                for (uint ch = 0u; ch < 8u; ++ch) {{
                    uint sh = ch << 2;
                    uint b4 = b_m >> sh, z04 = z0_m >> sh;
                    float4 w4 = float4(base);
                    w4 += select(float4(0.0f), float4(s2), bool4(b4 & 1u, b4 & 2u, b4 & 4u, b4 & 8u));
                    w4 += select(float4(0.0f), float4(s4), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
{chr(10).join(z_selects)}
{chr(10).join(dot_lines)}
                }}
            }}"""
            )
        row_blocks.append(
            f"""        {{ // row {r}
{ld}            float sc_0 = float(as_type<half>(ushort(w3_0{sc_mask})));
{chr(10).join(half_blocks)}
        }}"""
        )

    reduce_code = _emit_reduce_klanes(k_lanes, rn)
    store_m1 = "\n".join(
        f"            if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )
    epi_blocks: list[str] = []
    for m in range(b_count):
        copy_line = " ".join(f"float acc{r} = acc_{r}_{m};" for r in range(rn))
        body = f"""        {copy_line}
{reduce_code}
        if (lane_k == 0u) {{
            device T* y_ptr = out + (size_t)(t_start + {m}u) * N;
{store_m1}
        }}"""
        if exact_len or m < 2:
            epi_blocks.append(f"    {{\n{body}\n    }}")
        else:
            epi_blocks.append(f"    if (t_len > {m}u) {{\n{body}\n    }}")

    return (
        "\n".join(tok_lines)
        + "\n"
        + "\n".join(acc_lines)
        + "\n    for (uint g = lane_k; g < num_groups; g += K_LANES) {\n"
        + "\n".join(row_blocks)
        + "\n    }\n"
        + "\n".join(epi_blocks)
    )


def _build_l5_sparse_grouped_source(
    b_tile: int,
    box_bits: int,
    k_lanes: int,
    rn: int,
    symmetric: bool,
    use_subgain: bool,
    use_explicit_lhs: bool,
    dual_grid: bool = False,
) -> tuple[str, list[str], str, str]:
    """Build zero-spill scalar-register MSL for sparse grouped L5 (`b_tile in 1..4`)."""
    if b_tile not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported b_tile={b_tile}; expected one of (1, 2, 3, 4)")
    box_bits = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    subs_per_simd = 32 // k_lanes
    k_shift = int(math.log2(k_lanes))
    wpg = L5_FUSED_WORDS_PER_G64[box_bits]
    shift_consts = _dual_grid_metal_consts(box_bits, dg, symmetric)

    tok_m1_expr = "lhs_indices[t_start]" if use_explicit_lhs else "t_start"
    row_decls = "\n".join(f"    uint r{r}_idx = min(row0 + {r}u, N - 1u);" for r in range(rn))
    acc_decls = "        float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"
    load_lines = "\n".join(
        _emit_load_g64(box_bits, r, f"w_exp + ((size_t)r{r}_idx * num_groups + g) * {wpg}u", indent="            ")
        for r in range(rn)
    )
    sc_mask = " & 0x7FFFu" if dg else ""
    sc_decls = "\n".join(
        f"            float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask})));"
        for r in range(rn)
    )
    reduce_code = _emit_reduce_klanes(k_lanes, rn)
    store_m1 = "\n".join(
        f"            if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )

    if b_tile == 1:
        multi_section = ""
    elif b_tile == 2:
        multi_section = _emit_l5_sparse_scalar_mt_block(
            2,
            box_bits=box_bits,
            k_lanes=k_lanes,
            rn=rn,
            use_subgain=use_subgain,
            use_explicit_lhs=use_explicit_lhs,
            dg=dg,
            exact_len=True,
        )
    else:
        b2_fast = _emit_l5_sparse_scalar_mt_block(
            2,
            box_bits=box_bits,
            k_lanes=k_lanes,
            rn=rn,
            use_subgain=use_subgain,
            use_explicit_lhs=use_explicit_lhs,
            dg=dg,
            exact_len=True,
        )
        bn_full = _emit_l5_sparse_scalar_mt_block(
            b_tile,
            box_bits=box_bits,
            k_lanes=k_lanes,
            rn=rn,
            use_subgain=use_subgain,
            use_explicit_lhs=use_explicit_lhs,
            dg=dg,
            exact_len=False,
        )
        multi_section = f"    if (t_len == 2u) {{\n{b2_fast}\n        return;\n    }}\n{bn_full}"

    src = f"""
    constexpr uint K_LANES = {k_lanes}u;
    constexpr uint SUBS_PER_SIMD = {subs_per_simd}u;
    constexpr uint RN = {rn}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;

    uint ti = tile_idx * 3u;
    uint exp = tile_meta[ti + 0u];
    uint t_start = tile_meta[ti + 1u];
    uint t_len = tile_meta[ti + 2u];
    if (t_len == 0u) return;

    uint tid = thread_position_in_threadgroup.x;
    uint simd_id = tid >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & (K_LANES - 1u);
    uint sub_in_simd = lane >> {k_shift}u;

    uint row_block = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    uint row0 = row_block * RN;
    if (row0 >= N) return;
{row_decls}

    uint num_groups = K >> 6;
    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);

    if (t_len == 1u) {{
        uint tok = {tok_m1_expr};
        auto x_ptr = x + (size_t)tok * K;
{acc_decls}
        for (uint g = lane_k; g < num_groups; g += K_LANES) {{
            auto x_grp = x_ptr + (size_t)g * 64u;
{load_lines}
{sc_decls}
{_emit_b_sep_half(box_bits, 0, rn, use_subgain, dg)}
{_emit_b_sep_half(box_bits, 1, rn, use_subgain, dg)}
        }}
{reduce_code}
        if (lane_k == 0u) {{
            device T* y_ptr = out + (size_t)t_start * N;
{store_m1}
        }}
        return;
    }}
{multi_section}
"""
    tag = (
        f"l5_grp_reg_bt{b_tile}_r{box_bits}_kl{k_lanes}_rn{rn}_sym{int(symmetric)}"
        f"_sub{int(use_subgain)}_dg{int(dg)}_lhs{int(use_explicit_lhs)}"
    )
    input_names = ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]
    return src, input_names, _build_decode_header(), tag


def _get_l5_sparse_grouped_kernel(
    b_tile: int,
    box_bits: int,
    k_lanes: int,
    rn: int,
    symmetric: bool,
    use_subgain: bool,
    use_explicit_lhs: bool,
    dual_grid: bool = False,
) -> Any:
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    key = (b_tile, box_bits, k_lanes, rn, symmetric, use_subgain, use_explicit_lhs, dg)
    kern = _SPARSE_GRP_KERNELS.get(key)
    if kern is not None:
        return kern

    src, input_names, hdr, tag = _build_l5_sparse_grouped_source(
        b_tile,
        box_bits,
        k_lanes,
        rn,
        symmetric,
        use_subgain,
        use_explicit_lhs,
        dual_grid=dg,
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=hdr,
        ensure_row_contiguous=True,
    )
    _SPARSE_GRP_KERNELS[key] = kern
    return kern


def _build_l5_sparse_grouped_lut_source(
    b_tile: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    use_explicit_lhs: bool,
    dual_grid: bool = False,
) -> tuple[str, list[str], str, str]:
    """Build zero-spill 4.25-8.5 KiB 15-bit integer MT-LUT MSL for sparse grouped L5 (`b_tile in 1..4`).

    Uses `K_LANES=4, SUBS_PER_SIMD=8, TG_SIMDS=4` (128 threads/TG) and aliases `threadgroup`
    storage across mutually exclusive threadgroup-uniform `t_len` paths:
      - `t_len == 1`: double-buffered `short` LUT (`4,352 B`, 1 barrier / 4 groups)
      - `t_len == 2`: double-buffered `short2` LUT (`8,704 B`, 1 barrier / 4 groups)
      - `t_len in {3, 4}`: single-buffered `short4` LUT (`8,704 B`, 2 barriers / 4 groups)
    """
    if b_tile not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported b_tile={b_tile}; expected one of (1, 2, 3, 4)")
    r_bits = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r_bits, dual_grid, symmetric=symmetric)
    rn = _l5_sparse_lut_rn(b_tile)
    wpg = L5_FUSED_WORDS_PER_G64[r_bits]
    shift_consts = _dual_grid_metal_consts(r_bits, dg, symmetric)
    sc_mask = " & 0x7FFFu" if dg else ""
    grp_stride = 264
    buf_stride = 4 * grp_stride

    def _emit_int_comb_vec(
        half_idx: int,
        r_idx: int,
        t_ptr: str,
        vec_i: str,
        vec_f: str,
        dot_fn: str,
        hsc_var: str,
        xsum_var: str,
    ) -> str:
        w0 = f"w{half_idx}_{r_idx}"
        w3 = f"w3_{r_idx}"
        h_var = f"({w0} >> 31)"
        sc_base = (
            f"sc_{r_idx}"
            if (half_idx == 0 or not use_subgain)
            else f"(sc_{r_idx} * SUBGAIN_LUT[{w3} >> 26])"
        )
        sc_eff = f"({sc_base} * {hsc_var})"
        if dg:
            if r_bits == 4:
                return (
                    f"                        {vec_i} dv2 = ({h_var} ? -5 : -7) * {xsum_var};\n"
                    f"                        dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);\n"
                    f"                        dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);\n"
                    f"                        {vec_i} dz1 = {dot_fn}(z{half_idx}m_{r_idx}, {t_ptr});\n"
                    f"                        {vec_f} dv = fma(0.5f, {vec_f}(dv2), "
                    f"(({w3} & 0x8000u) ? M1_CZ1 : M0_CZ1) * fma(-0.5f, {vec_f}({xsum_var}), {vec_f}(dz1)));\n"
                    f"                        acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
                )
            return (
                f"                        {vec_i} dv2 = ({h_var} ? -13 : -15) * {xsum_var};\n"
                f"                        dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);\n"
                f"                        dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);\n"
                f"                        dv2 += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 4);\n"
                f"                        {vec_i} dz2 = {dot_fn}(z{half_idx}m_{r_idx}, {t_ptr});\n"
                f"                        {vec_f} dv = fma(0.5f, {vec_f}(dv2), "
                f"(({w3} & 0x8000u) ? M1_CZ2 : M0_CZ2) * fma(-0.5f, {vec_f}({xsum_var}), {vec_f}(dz2)));\n"
                f"                        acc{r_idx} = fma(dv, {sc_eff}, acc{r_idx});"
            )
        if symmetric:
            s0_2 = -((1 << r_bits) - 1)
            s1_2 = s0_2 + 2
            lines = [
                f"                        {vec_i} dv2 = ({h_var} ? {s1_2} : {s0_2}) * {xsum_var};",
                f"                        dv2 += ({dot_fn}(b_0, {t_ptr}) << 2);",
                f"                        dv2 += ({dot_fn}(z0_0, {t_ptr}) << 3);",
            ]
            if r_bits == 4:
                lines.append(f"                        dv2 += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 4);")
            elif r_bits == 5:
                lines.append(f"                        dv2 += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 4);")
                lines.append(f"                        dv2 += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 5);")
            lines.append(f"                        acc{r_idx} = fma({vec_f}(dv2), 0.5f * {sc_eff}, acc{r_idx});")
            return "\n".join(lines)
        lines = [
            f"                        {vec_i} dv_i = ({h_var} ? {xsum_var} : {vec_i}(0));",
            f"                        dv_i += ({dot_fn}(b_0, {t_ptr}) << 1);",
            f"                        dv_i += ({dot_fn}(z0_0, {t_ptr}) << 2);",
        ]
        if r_bits == 4:
            lines.append(f"                        dv_i += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 3);")
        elif r_bits == 5:
            lines.append(f"                        dv_i += ({dot_fn}(z{half_idx}mid_{r_idx}, {t_ptr}) << 3);")
            lines.append(f"                        dv_i += ({dot_fn}(z{half_idx}m_{r_idx}, {t_ptr}) << 4);")
        lines.append(f"                        acc{r_idx} = fma({vec_f}(dv_i), {sc_eff}, acc{r_idx});")
        return "\n".join(lines)

    def _emit_lut_rows(
        *,
        preload: bool,
        vec_i: str,
        vec_f: str,
        dot_fn: str,
        meta0: str,
        meta1: str,
        hsc0_v: str,
        xsum0_v: str,
        hsc1_v: str,
        xsum1_v: str,
    ) -> str:
        pre = (
            "\n".join(
                _emit_load_g64(
                    r_bits,
                    r,
                    f"w_exp + ((size_t)min(row0 + {r}u, N - 1u) * num_groups + g) * {wpg}u",
                    indent="                ",
                )
                for r in range(rn)
            )
            if preload
            else ""
        )
        blocks: list[str] = []
        for r in range(rn):
            r_ld = (
                ""
                if preload
                else _emit_load_g64(
                    r_bits,
                    r,
                    f"w_exp + ((size_t)min(row0 + {r}u, N - 1u) * num_groups + g) * {wpg}u",
                    indent="                    ",
                )
            )
            blocks.append(
                f"""                {{ // row {r}
{r_ld}                    float sc_{r} = float(as_type<half>(ushort(w3_{r}{sc_mask})));
                    {{
{meta0}
                        uint b_0, z0_0;
                        recover_l5_const((w2_{r} & 0xFFFFu), ((w3_{r} >> 16) & 31u), (w0_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_int_comb_vec(0, r, "t0", vec_i, vec_f, dot_fn, hsc0_v, xsum0_v)}
                    }}
                    {{
{meta1}
                        uint b_0, z0_0;
                        recover_l5_const((w2_{r} >> 16), ((w3_{r} >> 21) & 31u), (w1_{r} & 0x7FFFFFFFu), b_0, z0_0);
{_emit_int_comb_vec(1, r, "t1", vec_i, vec_f, dot_fn, hsc1_v, xsum1_v)}
                    }}
                }}"""
            )
        return (pre + "\n" if pre else "") + "\n".join(blocks)

    if b_tile == 1:
        tg_decls = (
            f"    threadgroup short tg_lut[2 * {buf_stride}];\n"
            f"    threadgroup float tg_hscale[16];\n"
            f"    threadgroup int tg_xsum[16];"
        )
    elif b_tile == 2:
        tg_decls = (
            f"    threadgroup short2 tg_lut[2 * {buf_stride}];\n"
            f"    threadgroup float tg_hscale[32];\n"
            f"    threadgroup int tg_xsum[32];"
        )
    else:
        tg_decls = (
            f"    threadgroup short4 tg_lut[{buf_stride}];\n"
            f"    threadgroup float tg_hscale[32];\n"
            f"    threadgroup int tg_xsum[32];"
        )

    tok_m1_expr = "lhs_indices[t_start]" if use_explicit_lhs else "t_start"
    acc1_decls = "        float " + ", ".join(f"acc{r} = 0.0f" for r in range(rn)) + ";"
    red1_lines = "\n".join(
        f"        acc{r} += simd_shuffle_xor(acc{r}, {step});"
        for step in (2, 1)
        for r in range(rn)
    )
    store1_lines = "\n".join(
        f"            if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r});"
        for r in range(rn)
    )
    m1_rows = _emit_lut_rows(
        preload=(rn == 2),
        vec_i="int",
        vec_f="float",
        dot_fn="dot_mask_lut16_i16_int",
        meta0="",
        meta1="",
        hsc0_v="hsc0",
        xsum0_v="xsum0_i",
        hsc1_v="hsc1",
        xsum1_v="xsum1_i",
    )

    m1_branch = f"""    if (t_len == 1u) {{
        threadgroup short* lut1 = reinterpret_cast<threadgroup short*>(tg_lut);
        uint tok = {tok_m1_expr};
        auto x_ptr = x + (size_t)tok * K;
{acc1_decls}
        for (uint g_base = 0u; g_base < num_groups; g_base += 4u) {{
            uint buf = (g_base >> 2u) & 1u;
            {{
                uint cid = tid_in_tg >> 1u;
                uint hi = tid_in_tg & 1u;
                uint g_off = cid >> 4u;
                uint hf = (cid >> 3u) & 1u;
                uint ch = cid & 7u;
                uint g_b = g_base + g_off;
                float4 xv = (g_b < num_groups)
                    ? load_x4(x_ptr + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                    : float4(0.0f);
                uint bad_nan = l5_is_nan4(xv);
                bad_nan |= simd_shuffle_xor(bad_nan, 2u);
                bad_nan |= simd_shuffle_xor(bad_nan, 4u);
                bad_nan |= simd_shuffle_xor(bad_nan, 8u);
                float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
                m = max(m, simd_shuffle_xor(m, 2u));
                m = max(m, simd_shuffle_xor(m, 4u));
                m = max(m, simd_shuffle_xor(m, 8u));
                bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
                bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
                float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
                float inv_s = m_valid ? (8191.0f / m) : 0.0f;
                float4 qv = m_valid ? xv : float4(0.0f);
                int qs = fill_lut16_i16_fast_half(
                    qv, inv_s, hi, lut1 + buf * {buf_stride}u + g_off * {grp_stride}u + (hf << 7u) + (ch << 4u)
                );
                qs += simd_shuffle_xor(qs, 2u);
                qs += simd_shuffle_xor(qs, 4u);
                qs += simd_shuffle_xor(qs, 8u);
                if (ch == 0u && hi == 1u) {{
                    tg_hscale[buf * 8u + g_off * 2u + hf] = h_sc;
                    tg_xsum[buf * 8u + g_off * 2u + hf] = qs;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = g_base + lane_k;
            if (row_active && g < num_groups) {{
                const threadgroup short* t0 = lut1 + buf * {buf_stride}u + lane_k * {grp_stride}u;
                const threadgroup short* t1 = t0 + 128u;
                float hsc0 = tg_hscale[buf * 8u + lane_k * 2u];
                float hsc1 = tg_hscale[buf * 8u + lane_k * 2u + 1u];
                int xsum0_i = tg_xsum[buf * 8u + lane_k * 2u];
                int xsum1_i = tg_xsum[buf * 8u + lane_k * 2u + 1u];
{m1_rows}
            }}
        }}
{red1_lines}
        if (row_active && lane_k == 0u) {{
            device T* y_ptr = out + (size_t)t_start * N;
{store1_lines}
        }}
        return;
    }}"""

    m2_branch = ""
    if b_tile >= 2:
        tok2_expr = "lhs_indices[t_start + tok_b]" if use_explicit_lhs else "(t_start + tok_b)"
        acc2_decls = "        float2 " + ", ".join(f"acc{r} = float2(0.0f)" for r in range(rn)) + ";"
        store2_lines: list[str] = []
        for m, comp in ((0, "x"), (1, "y")):
            store2_lines.append(f"            {{ device T* y_ptr = out + (size_t)(t_start + {m}u) * N;")
            for r in range(rn):
                store2_lines.append(
                    f"              if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r}.{comp});"
                )
            store2_lines.append("            }")
        meta2_0 = (
            "                        uint hsb = buf * 16u + lane_k * 4u;\n"
            "                        float2 hsc = float2(tg_hscale[hsb], tg_hscale[hsb + 1u]);\n"
            "                        int2 xsum_i = int2(tg_xsum[hsb], tg_xsum[hsb + 1u]);"
        )
        meta2_1 = (
            "                        uint hsb = buf * 16u + lane_k * 4u + 2u;\n"
            "                        float2 hsc = float2(tg_hscale[hsb], tg_hscale[hsb + 1u]);\n"
            "                        int2 xsum_i = int2(tg_xsum[hsb], tg_xsum[hsb + 1u]);"
        )
        m2_rows = _emit_lut_rows(
            preload=(rn == 2),
            vec_i="int2",
            vec_f="float2",
            dot_fn="dot_mask_lut16_i16_int2",
            meta0=meta2_0,
            meta1=meta2_1,
            hsc0_v="hsc",
            xsum0_v="xsum_i",
            hsc1_v="hsc",
            xsum1_v="xsum_i",
        )
        m2_hdr = "    if (t_len == 2u) {" if b_tile > 2 else "    {"
        m2_branch = f"""
{m2_hdr}
        threadgroup short2* lut2 = reinterpret_cast<threadgroup short2*>(tg_lut);
        uint tok_b = (lane >> 4u) & 1u;
        uint tok_id = {tok2_expr};
        auto x_tok = x + (size_t)tok_id * K;
        uint hf = (lane >> 3u) & 1u;
        uint ch = lane & 7u;
{acc2_decls}
        for (uint g_base = 0u; g_base < num_groups; g_base += 4u) {{
            uint buf = (g_base >> 2u) & 1u;
            {{
                uint g_b = g_base + simd_id;
                float4 xv = (g_b < num_groups)
                    ? load_x4(x_tok + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                    : float4(0.0f);
                uint bad_nan = l5_is_nan4(xv);
                bad_nan |= simd_shuffle_xor(bad_nan, 1u);
                bad_nan |= simd_shuffle_xor(bad_nan, 2u);
                bad_nan |= simd_shuffle_xor(bad_nan, 4u);
                float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
                m = max(m, simd_shuffle_xor(m, 1u));
                m = max(m, simd_shuffle_xor(m, 2u));
                m = max(m, simd_shuffle_xor(m, 4u));
                bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
                bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
                float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
                float inv_s = m_valid ? (8191.0f / m) : 0.0f;
                float4 qv = m_valid ? xv : float4(0.0f);
                threadgroup short* dst = reinterpret_cast<threadgroup short*>(
                    lut2 + buf * {buf_stride}u + simd_id * {grp_stride}u + (hf << 7u) + (ch << 4u)
                ) + tok_b;
                int qs = fill_lut16_i16_strided<2u>(qv, inv_s, dst);
                qs += simd_shuffle_xor(qs, 1u);
                qs += simd_shuffle_xor(qs, 2u);
                qs += simd_shuffle_xor(qs, 4u);
                if (ch == 0u) {{
                    uint hs_idx = buf * 16u + (simd_id * 2u + hf) * 2u + tok_b;
                    tg_hscale[hs_idx] = h_sc;
                    tg_xsum[hs_idx] = qs;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = g_base + lane_k;
            if (row_active && g < num_groups) {{
                const threadgroup short2* t0 = lut2 + buf * {buf_stride}u + lane_k * {grp_stride}u;
                const threadgroup short2* t1 = t0 + 128u;
{m2_rows}
            }}
        }}
{red1_lines}
        if (row_active && lane_k == 0u) {{
{chr(10).join(store2_lines)}
        }}
        return;
    }}"""

    m4_branch = ""
    if b_tile >= 3:
        vec_i, vec_f, dot_fn = (
            ("int3", "float3", "dot_mask_lut16_i16_int3")
            if b_tile == 3
            else ("int4", "float4", "dot_mask_lut16_i16_int4")
        )
        tok4_expr = "lhs_indices[t_start + tok_b]" if use_explicit_lhs else "(t_start + tok_b)"
        acc4_decls = f"        {vec_f} " + ", ".join(f"acc{r} = {vec_f}(0.0f)" for r in range(rn)) + ";"
        if b_tile == 3:
            meta4_0 = (
                "                        uint hsb = lane_k * 8u;\n"
                "                        float3 hsc = float3(tg_hscale[hsb], tg_hscale[hsb + 1u], tg_hscale[hsb + 2u]);\n"
                "                        int3 xsum_i = int3(tg_xsum[hsb], tg_xsum[hsb + 1u], tg_xsum[hsb + 2u]);"
            )
            meta4_1 = (
                "                        uint hsb = lane_k * 8u + 4u;\n"
                "                        float3 hsc = float3(tg_hscale[hsb], tg_hscale[hsb + 1u], tg_hscale[hsb + 2u]);\n"
                "                        int3 xsum_i = int3(tg_xsum[hsb], tg_xsum[hsb + 1u], tg_xsum[hsb + 2u]);"
            )
        else:
            meta4_0 = (
                "                        uint hsb = lane_k * 8u;\n"
                "                        float4 hsc = float4(tg_hscale[hsb], tg_hscale[hsb + 1u], tg_hscale[hsb + 2u], tg_hscale[hsb + 3u]);\n"
                "                        int4 xsum_i = int4(tg_xsum[hsb], tg_xsum[hsb + 1u], tg_xsum[hsb + 2u], tg_xsum[hsb + 3u]);"
            )
            meta4_1 = (
                "                        uint hsb = lane_k * 8u + 4u;\n"
                "                        float4 hsc = float4(tg_hscale[hsb], tg_hscale[hsb + 1u], tg_hscale[hsb + 2u], tg_hscale[hsb + 3u]);\n"
                "                        int4 xsum_i = int4(tg_xsum[hsb], tg_xsum[hsb + 1u], tg_xsum[hsb + 2u], tg_xsum[hsb + 3u]);"
            )
        m4_rows = _emit_lut_rows(
            preload=False,
            vec_i=vec_i,
            vec_f=vec_f,
            dot_fn=dot_fn,
            meta0=meta4_0,
            meta1=meta4_1,
            hsc0_v="hsc",
            xsum0_v="xsum_i",
            hsc1_v="hsc",
            xsum1_v="xsum_i",
        )
        comps = ("x", "y", "z", "w")[:b_tile]
        store4_lines: list[str] = []
        for m, comp in enumerate(comps):
            if m < 3:
                store4_lines.append(f"            {{ device T* y_ptr = out + (size_t)(t_start + {m}u) * N;")
            else:
                store4_lines.append(f"            if (3u < t_len) {{ device T* y_ptr = out + (size_t)(t_start + 3u) * N;")
            for r in range(rn):
                store4_lines.append(
                    f"              if (row0 + {r}u < N) y_ptr[row0 + {r}u] = static_cast<T>(acc{r}.{comp});"
                )
            store4_lines.append("            }")
        m4_branch = f"""
    {{
        uint tok_b = (lane >> 3u) & 3u;
        bool tok_valid = (tok_b < t_len);
        uint tok_id = tok_valid ? {tok4_expr} : 0u;
        auto x_tok = x + (size_t)tok_id * K;
        uint ch = lane & 7u;
{acc4_decls}
        for (uint g_base = 0u; g_base < num_groups; g_base += 4u) {{
            {{
                uint g_b = g_base + simd_id;
                bool tok_ok = tok_valid && (g_b < num_groups);
                #pragma unroll
                for (uint hf = 0u; hf < 2u; ++hf) {{
                    float4 xv = tok_ok
                        ? load_x4(x_tok + (size_t)g_b * 64u + (hf << 5u) + (ch << 2u))
                        : float4(0.0f);
                    uint bad_nan = l5_is_nan4(xv);
                    bad_nan |= simd_shuffle_xor(bad_nan, 1u);
                    bad_nan |= simd_shuffle_xor(bad_nan, 2u);
                    bad_nan |= simd_shuffle_xor(bad_nan, 4u);
                    float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
                    m = max(m, simd_shuffle_xor(m, 1u));
                    m = max(m, simd_shuffle_xor(m, 2u));
                    m = max(m, simd_shuffle_xor(m, 4u));
                    bool m_fin = (as_type<uint>(m) & 0x7FFFFFFFu) < 0x7F800000u;
                    bool m_valid = (bad_nan == 0u) && (m >= 1.0e-34f) && m_fin;
                    float h_sc = (bad_nan != 0u) ? as_type<float>(0x7FC00000u) : (m_valid ? (m * (1.0f / 8191.0f)) : (m_fin ? 1.0f : m));
                    float inv_s = m_valid ? (8191.0f / m) : 0.0f;
                    float4 qv = m_valid ? xv : float4(0.0f);
                    threadgroup short* dst = reinterpret_cast<threadgroup short*>(
                        tg_lut + simd_id * {grp_stride}u + (hf << 7u) + (ch << 4u)
                    ) + tok_b;
                    int qs = fill_lut16_i16_strided<4u>(qv, inv_s, dst);
                    qs += simd_shuffle_xor(qs, 1u);
                    qs += simd_shuffle_xor(qs, 2u);
                    qs += simd_shuffle_xor(qs, 4u);
                    if (ch == 0u) {{
                        uint hs_idx = (simd_id * 2u + hf) * 4u + tok_b;
                        tg_hscale[hs_idx] = h_sc;
                        tg_xsum[hs_idx] = qs;
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = g_base + lane_k;
            if (row_active && g < num_groups) {{
                const threadgroup short4* t0 = tg_lut + lane_k * {grp_stride}u;
                const threadgroup short4* t1 = t0 + 128u;
{m4_rows}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
{red1_lines}
        if (row_active && lane_k == 0u) {{
{chr(10).join(store4_lines)}
        }}
    }}"""

    src = f"""
    constexpr uint RN = {rn}u;
{shift_consts}

    uint N = params[0];
    uint K = params[1];
    uint tile_idx = threadgroup_position_in_grid.y;
    if (tile_idx >= tile_count[0]) return;

    uint ti = tile_idx * 3u;
    uint exp = tile_meta[ti + 0u];
    uint t_start = tile_meta[ti + 1u];
    uint t_len = tile_meta[ti + 2u];
    if (t_len == 0u) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 3u;
    uint sub_in_simd = lane >> 2u;

    uint row_block = (threadgroup_position_in_grid.x * 4u + simd_id) * 8u + sub_in_simd;
    uint row0 = row_block * RN;
    bool row_active = (row0 < N);

    uint num_groups = K >> 6;
    auto w_exp = fused + (size_t)exp * ((size_t)N * num_groups * {wpg}u);

{tg_decls}

{m1_branch}{m2_branch}{m4_branch}
"""
    tag = (
        f"l5_grp_lut_bt{b_tile}_r{r_bits}_rn{rn}_sym{int(symmetric)}"
        f"_sub{int(use_subgain)}_dg{int(dg)}_lhs{int(use_explicit_lhs)}"
    )
    input_names = ["x", "fused", "lhs_indices", "tile_meta", "tile_count", "params"]
    return src, input_names, _build_decode_header(), tag


def _get_l5_sparse_grouped_lut_kernel(
    b_tile: int,
    box_bits: int,
    symmetric: bool,
    use_subgain: bool,
    use_explicit_lhs: bool,
    dual_grid: bool = False,
) -> Any:
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    key = (b_tile, box_bits, symmetric, use_subgain, use_explicit_lhs, dg)
    kern = _SPARSE_GRP_LUT_KERNELS.get(key)
    if kern is not None:
        return kern

    src, input_names, hdr, tag = _build_l5_sparse_grouped_lut_source(
        b_tile,
        box_bits,
        symmetric,
        use_subgain,
        use_explicit_lhs,
        dual_grid=dg,
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=input_names,
        output_names=["out"],
        source=src,
        header=hdr,
        ensure_row_contiguous=True,
    )
    _SPARSE_GRP_LUT_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 5. Public Grouped & Dense Matmul Dispatch (`gather_qmm_l5_grouped`, `qmm_l5`)
# ---------------------------------------------------------------------------


def gather_qmm_l5_grouped(
    x_rot: mx.array,
    fused: mx.array,
    lhs_indices: mx.array | None,
    rhs_indices: mx.array,
    *,
    box_bits: int = DEFAULT_L5_BOX_BITS,
    symmetric: bool = True,
    use_subgain: bool = True,
    dual_grid: bool = False,
    sorted_indices: bool = True,
    b_tile: int | None = None,
    backend: str = "auto",
) -> mx.array:
    """Grouped-expert tiled fused-g64 ``L_5`` quantized matmul (zero host sync).

    Uses direct zero-argsort bypass (`gather_qmm_l5`) when `avg_per_exp < 0.5` for BF16/FP16
    LUT codecs (or `< 2.0` for exact FP32), zero-spill `4.25-8.5 KiB` 15-bit integer MT-LUT
    sparse grouped (`B_tile=2` for `[0.5, 1.5)`, `B_tile=4` for `[1.5, 5.0)` on Apple9
    `simdgroup`), Apple10 NAX ``NAXTile`` (``BK=64 == L5_GROUP_SIZE``) when available on M5+,
    and ``simdgroup_matrix<float, 8, 8>`` fallback on Apple9 / FP32 (`avg_per_exp >= 5.0`).
    """
    e_dim, n_dim, k_dim, is_2d = _infer_l5_fused_shape(fused, box_bits)
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    if x_rot.ndim == 0 or int(x_rot.shape[-1]) != k_dim:
        raise ValueError(
            f"x_rot last dim {x_rot.shape[-1] if x_rot.ndim > 0 else 'scalar'} != weight K={k_dim}"
        )
    fused_3d = fused[None, :, :] if is_2d else fused
    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, k_dim)
    out_prefix = rhs_indices.shape
    rhs_flat = (
        rhs_indices
        if (rhs_indices.ndim == 1 and rhs_indices.dtype == mx.uint32)
        else rhs_indices.reshape(-1).astype(mx.uint32)
    )
    m_tasks = int(rhs_flat.size)
    if m_tasks == 0:
        if backend not in VALID_L5_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")
        return mx.zeros((*out_prefix, n_dim), dtype=x_2d.dtype)

    if lhs_indices is None:
        if int(x_2d.shape[0]) == m_tasks:
            lhs_flat: mx.array | None = None
        elif rhs_indices.ndim == 2 and int(x_2d.shape[0]) == int(rhs_indices.shape[0]):
            lhs_flat = _get_lhs_repeat(int(rhs_indices.shape[0]), int(rhs_indices.shape[1]))
        elif int(x_2d.shape[0]) == 1:
            lhs_flat = _get_lhs_repeat(1, m_tasks)
        else:
            raise ValueError(
                f"Ambiguous lhs_indices=None for x_rot.shape={x_rot.shape} and rhs_indices.shape={rhs_indices.shape}"
            )
    else:
        lhs_flat = (
            lhs_indices
            if (lhs_indices.ndim == 1 and lhs_indices.dtype == mx.uint32)
            else lhs_indices.reshape(-1).astype(mx.uint32)
        )

    if not _metal_active():
        if backend not in VALID_L5_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")
        trace_dispatch(fused, "l5", "cpu", "gather")
        out_flat = _gather_qmm_l5_cpu(
            x_2d,
            fused_3d,
            lhs_flat,
            rhs_flat,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    eff_backend = resolve_l5_grouped_backend(backend, x_2d.dtype)

    if e_dim == 1 and lhs_flat is None and b_tile is None and eff_backend == "nax":
        # Direct dense bypass: skips argsorts and `e8_build_sorted_tiles`, passing `fused` directly.
        if m_tasks == 1:
            out_flat = gather_qmm_l5(
                x_2d,
                fused,
                rhs_flat,
                box_bits=box_bits,
                symmetric=symmetric,
                use_subgain=use_subgain,
                dual_grid=dg,
                lhs_indices=_get_dummy_u32(),
            )
        else:
            dg_kw = {"dual_grid": True} if dg else {}
            out_flat = _run_l5_nax_dense(
                x_2d,
                fused,
                n_dim=n_dim,
                k_dim=k_dim,
                box_bits=box_bits,
                symmetric=symmetric,
                use_subgain=use_subgain,
                **dg_kw,
            )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    if (
        e_dim == 1
        and lhs_flat is None
        and b_tile is None
        and _should_use_bsep_mt_lut(
            m_tasks,
            box_bits,
            x_2d.dtype,
            eff_backend=eff_backend,
            backend=backend,
            dense_bm=None,
        )
    ):
        out_flat = _run_l5_b_sep_mt_lut(
            x_2d,
            fused,
            n_dim=n_dim,
            k_dim=k_dim,
            m_rows=m_tasks,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    if _should_l5_direct_bypass(
        e_dim=e_dim,
        m_tasks=m_tasks,
        b_tile=b_tile,
        backend=backend,
        box_bits=box_bits,
        dtype=x_2d.dtype,
    ):
        # Ultra-sparse MoE dispatch (`avg_per_exp < 0.5` for LUT BF16/FP16, `< 2.0` for FP32):
        # bypass mx.argsort pairs, tile-builder, and grouped kernels completely (`fs-82ev`).
        out_flat = gather_qmm_l5(
            x_2d,
            fused_3d,
            rhs_flat,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
            lhs_indices=lhs_flat if lhs_flat is not None else _get_lhs_repeat(m_tasks, 1),
        )
        return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)

    inv_order: mx.array | None = None
    if not sorted_indices:
        order = mx.argsort(rhs_flat)
        rhs_flat = rhs_flat[order].astype(mx.uint32)
        if lhs_flat is None:
            lhs_flat = order.astype(mx.uint32)
        else:
            lhs_flat = lhs_flat[order].astype(mx.uint32)
        inv_order = mx.argsort(order).astype(mx.uint32)

    use_explicit_lhs = lhs_flat is not None
    lhs_in = lhs_flat if use_explicit_lhs else _get_dummy_u32()
    avg_per_exp = float(m_tasks) / float(max(e_dim, 1))
    use_sparse_lut = _should_use_l5_sparse_grouped_lut(box_bits, x_2d.dtype)

    mode, eff_bt = _select_l5_grouped_tile_mode(
        b_tile=b_tile,
        avg_per_exp=avg_per_exp,
        eff_backend=eff_backend,
        use_sparse_lut=use_sparse_lut,
    )

    tile_meta, tile_count, max_tiles = e8_build_sorted_tiles(
        rhs_flat, num_experts=e_dim, b_tile=eff_bt
    )
    params = _get_u32_params(n_dim, k_dim, m_tasks)

    if mode == "sparse":
        trace_dispatch(fused, "l5", "metal", "sparse")
        if use_sparse_lut:
            rn = _l5_sparse_lut_rn(eff_bt)
            rows_per_tg = 4 * 8 * rn
            n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
            kern = _get_l5_sparse_grouped_lut_kernel(
                eff_bt, box_bits, symmetric, use_subgain, use_explicit_lhs, dual_grid=dg
            )
        else:
            k_lanes, rn, _ = _bsep_config(box_bits, k_dim)
            subs_per_simd = 32 // k_lanes
            rows_per_tg = 4 * subs_per_simd * rn
            n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
            kern = _get_l5_sparse_grouped_kernel(
                eff_bt, box_bits, k_lanes, rn, symmetric, use_subgain, use_explicit_lhs, dual_grid=dg
            )
        (out_flat,) = kern(
            inputs=[x_2d, fused_3d, lhs_in, tile_meta, tile_count, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    elif eff_backend == "nax":
        trace_dispatch(fused, "l5", "nax", "grouped")
        plan = _select_l5_nax_grouped_plan(eff_bt)
        threads = plan.num_sgs * 32
        n_tgs = (n_dim + plan.bn - 1) // plan.bn
        kern = _get_l5_naxtile_kernel(
            mode_kind="grouped",
            bm=plan.bm,
            bn=plan.bn,
            wm=plan.wm,
            wn=plan.wn,
            sk=plan.sk,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dtype=x_2d.dtype,
            use_explicit_lhs=use_explicit_lhs,
            relaxed=plan.relaxed,
            bk_padded=plan.bk_padded,
            dual_grid=dg,
        )
        (out_flat,) = kern(
            inputs=[x_2d, fused_3d, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * threads, max_tiles, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
    else:
        trace_dispatch(fused, "l5", "simdgroup", "grouped")
        bn = 64
        n_tgs = (n_dim + bn - 1) // bn
        kern = _get_l5_mma_kernel(
            "grouped", eff_bt, bn, box_bits, symmetric, use_subgain, x_2d.dtype, use_explicit_lhs, dual_grid=dg
        )
        (out_flat,) = kern(
            inputs=[x_2d, fused_3d, lhs_in, tile_meta, tile_count, params],
            grid=(n_tgs * 128, max_tiles, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m_tasks, n_dim)],
            output_dtypes=[x_2d.dtype],
        )

    if inv_order is not None:
        out_flat = out_flat[inv_order]
    return out_flat if len(out_prefix) == 1 else out_flat.reshape(*out_prefix, n_dim)


def qmm_l5(
    x_rot: mx.array,
    fused: mx.array,
    *,
    box_bits: int = DEFAULT_L5_BOX_BITS,
    symmetric: bool = True,
    use_subgain: bool = True,
    dual_grid: bool = False,
    backend: str = "auto",
    tiled_min_tokens: int = DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
    dense_bm: int | None = None,
) -> mx.array:
    """Dense fused-g64 ``L_5`` quantized matrix multiply ``x_rot @ W_L5^T``.

    Dispatch policy:
      - ``M_tok < tiled_min_tokens`` (default ``M_tok == 1``): zero-TG-SRAM ``B_sep`` QMV.
      - ``M_tok >= tiled_min_tokens`` (default ``M_tok >= 2``, MTP verify & prefill):
        direct zero-tile-builder Apple10 NAX ``MPP::matmul2d`` (``BK=64``) on M5+ FP16/BF16,
        or ``simdgroup_matrix<float, 8, 8>`` on Apple9 / FP32.
      - CPU devices: exact NumPy FP32 dequantize + matmul fallback.
    """
    e_dim, n_dim, k_dim, is_2d = _infer_l5_fused_shape(fused, box_bits)
    dg = _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)
    if e_dim != 1:
        raise ValueError(f"qmm_l5 expects 2D (N, K_words) or (1, N, K_words) weights, got {fused.shape}")
    if int(x_rot.shape[-1]) != k_dim:
        raise ValueError(f"x_rot last dim {x_rot.shape[-1]} != weight K={k_dim}")
    if backend not in VALID_L5_BACKENDS:
        raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")

    out_prefix = tuple(int(d) for d in x_rot.shape[:-1])
    m_rows = int(math.prod(out_prefix)) if out_prefix else 1
    if m_rows == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_rot.dtype)

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(m_rows, k_dim)

    if not _metal_active():
        rhs0 = mx.zeros((m_rows,), dtype=mx.uint32)
        fused_cpu = fused[None, :, :] if is_2d else fused
        out_2d = _gather_qmm_l5_cpu(
            x_2d,
            fused_cpu,
            None,
            rhs0,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        return out_2d.reshape(*out_prefix, n_dim)

    if m_rows < max(1, int(tiled_min_tokens)):
        rhs0 = _get_dummy_u32() if m_rows == 1 else mx.zeros((m_rows,), dtype=mx.uint32)
        lhs0 = _get_dummy_u32() if m_rows == 1 else _get_lhs_repeat(m_rows, 1)
        out_2d = gather_qmm_l5(
            x_2d,
            fused,
            rhs0,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
            lhs_indices=lhs0,
        )
        return out_2d.reshape(*out_prefix, n_dim)

    eff_backend = resolve_l5_grouped_backend(backend, x_2d.dtype)
    if _should_use_bsep_mt_lut(
        m_rows,
        box_bits,
        x_2d.dtype,
        eff_backend=eff_backend,
        backend=backend,
        dense_bm=dense_bm,
    ):
        out_2d = _run_l5_b_sep_mt_lut(
            x_2d,
            fused,
            n_dim=n_dim,
            k_dim=k_dim,
            m_rows=m_rows,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        return out_2d.reshape(*out_prefix, n_dim)

    if m_rows == 2 and box_bits <= 4 and dense_bm is None and backend == "auto":
        # Zero-TG-SRAM 2-token register-tiled `B_sep` (R3, R4 FP16/FP32, and Apple10 NAX M=2).
        k_lanes = _select_k_lanes(k_dim, max_k_lanes=32)
        rn = 2 if box_bits <= 4 else 1
        tg_simds = 4
        tg_threads = tg_simds * 32
        subs_per_simd = 32 // k_lanes
        rows_per_tg = tg_simds * subs_per_simd * rn
        n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
        params = _get_u32_params(n_dim, k_dim, m_rows)
        kern = _get_l5_b_sep_mt_kernel(
            bm=2,
            box_bits=box_bits,
            k_lanes=k_lanes,
            rn=rn,
            tg_simds=tg_simds,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=dg,
        )
        (out_2d,) = kern(
            inputs=[x_2d, fused, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * tg_threads, 1, 1),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
        return out_2d.reshape(*out_prefix, n_dim)

    if eff_backend == "nax":
        # Pass `fused` directly (2D or 3D `E=1`) without `[0]` slicing so MLX never copies weights.
        dg_kw = {"dual_grid": True} if dg else {}
        out_2d = _run_l5_nax_dense(
            x_2d,
            fused,
            n_dim=n_dim,
            k_dim=k_dim,
            box_bits=box_bits,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dense_bm=dense_bm,
            **dg_kw,
        )
        return out_2d.reshape(*out_prefix, n_dim)

    bn = 64
    n_tgs = (n_dim + bn - 1) // bn
    params = _get_u32_params(n_dim, k_dim, m_rows)
    bm = 16 if (dense_bm == 16 or (dense_bm is None and m_rows <= 16)) else 32
    m_tgs = (m_rows + bm - 1) // bm
    kern = _get_l5_mma_kernel(
        "dense", bm, bn, box_bits, symmetric, use_subgain, x_2d.dtype, False, dual_grid=dg
    )
    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        grid=(n_tgs * 128, m_tgs, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 6. Drop-In MLX Modules (`L5Linear`, `L5ExpertProjection`, `FastL5SwitchGLUAdapter`)
# ---------------------------------------------------------------------------


def _extract_module_weight_and_bias(mod: Any) -> tuple[mx.array, mx.array | None]:
    """Extract dense FP/BF16 weight (dequantizing if ``QuantizedLinear``) and optional bias."""
    if hasattr(mod, "scales") and hasattr(mod, "bits") and hasattr(mod, "group_size"):
        w = mx.dequantize(
            mod.weight,
            mod.scales,
            getattr(mod, "biases", None),
            group_size=int(mod.group_size),
            bits=int(mod.bits),
        )
    else:
        w = mod.weight
    bias = getattr(mod, "bias", None)
    return w, bias


class L5Linear(nn.Module):
    """Drop-in ``nn.Linear`` replacement backed by bit-planed fused-g64 ``L_5`` weights.

    Supports ``box_bits in {4, 5}`` (``3.000 / 4.000 bpw`` exact; ``3`` allowed for codec tests),
    ``input_transform in {"fwht64", "rht4096", "none"}``, mandatory 6-bit sub-gain by default,
    and optional zero-byte ``w3[15]`` overlapping-MSB companded ``dual_grid`` (``box_bits in {4, 5}``).
    """

    def __init__(
        self,
        fused: mx.array,
        bias: mx.array | None = None,
        *,
        box_bits: int = DEFAULT_L5_BOX_BITS,
        symmetric: bool = True,
        use_subgain: bool = True,
        dual_grid: bool = False,
        input_transform: str = "fwht64",
        rht_sign_bits: mx.array | None = None,
        rht_seed: int = DEFAULT_L5_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
        backend: str = "auto",
        tiled_min_tokens: int = DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
    ) -> None:
        super().__init__()
        r = _validate_box_bits(box_bits)
        dg = _validate_dual_grid(r, dual_grid, symmetric=symmetric)
        in_tf = _validate_input_transform(input_transform)
        if backend not in VALID_L5_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")
        e_dim, n_dim, k_dim, is_2d = _infer_l5_fused_shape(fused, r)
        if e_dim != 1:
            raise ValueError(f"L5Linear requires 2D (N, K_words) fused weights, got {fused.shape}")
        if in_tf == "rht4096" and k_dim % int(rht_block_size) != 0:
            raise ValueError(f"in_features={k_dim} must be divisible by rht_block_size={rht_block_size}")

        self.fused = fused if is_2d else fused[0]
        if bias is not None:
            self.bias: mx.array | None = bias
        else:
            self.bias = None
        if in_tf == "rht4096":
            self.rht_sign_bits: mx.array | None = (
                make_rht_sign_bits(rht_block_size, seed=rht_seed)
                if rht_sign_bits is None
                else rht_sign_bits
            )
        else:
            self.rht_sign_bits = None

        self.box_bits = r
        self.symmetric = bool(symmetric)
        self.use_subgain = bool(use_subgain)
        self.dual_grid = dg
        self.input_transform = in_tf
        self.rht_seed = int(rht_seed)
        self.rht_block_size = int(rht_block_size)
        self.backend = str(backend)
        self.tiled_min_tokens = int(tiled_min_tokens)
        self.out_features = n_dim
        self.in_features = k_dim
        self.spec = {
            "mode": "l5_fused_g64",
            "box_bits": self.box_bits,
            "bpw": L5_FUSED_BPW[self.box_bits],
            "group_size": L5_GROUP_SIZE,
            "symmetric": self.symmetric,
            "use_subgain": self.use_subgain,
            "dual_grid": self.dual_grid,
            "input_transform": self.input_transform,
            "rht_block_size": self.rht_block_size if in_tf == "rht4096" else 0,
            "backend": self.backend,
        }

    def transform_input(self, x: mx.array) -> mx.array:
        if self.input_transform == "fwht64":
            return fwht64_metal(x)
        if self.input_transform == "rht4096":
            return rht4096_metal(
                x,
                sign_bits=self.rht_sign_bits,
                seed=self.rht_seed,
                block_size=self.rht_block_size,
            )
        return x

    def forward_rotated(self, x_rot: mx.array) -> mx.array:
        y = qmm_l5(
            x_rot,
            self.fused,
            box_bits=self.box_bits,
            symmetric=self.symmetric,
            use_subgain=self.use_subgain,
            dual_grid=self.dual_grid,
            backend=self.backend,
            tiled_min_tokens=self.tiled_min_tokens,
        )
        if self.bias is not None:
            y = y + self.bias
        return y

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_rotated(self.transform_input(x))

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        box_bits: int = DEFAULT_L5_BOX_BITS,
        input_transform: str = "auto",
        encoder_mode: str = "fast",
        use_subgain: bool = True,
        symmetric: bool = True,
        dual_grid: bool | str = "auto",
        rht_sign_bits: mx.array | None = None,
        rht_seed: int = DEFAULT_L5_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
        backend: str = "auto",
        tiled_min_tokens: int = DEFAULT_L5_DENSE_TILED_MIN_TOKENS,
        alpha_grid: tuple[float, ...] | None = None,
        h_diag: Any | None = None,
        use_esg: bool = False,
        damp_ratio: float = 0.0,
    ) -> L5Linear:
        """Convert an ``nn.Linear`` (or ``nn.QuantizedLinear``) into a fused-g64 ``L5Linear``."""
        r = _validate_box_bits(box_bits)
        eff_dg = _resolve_dual_grid(r, dual_grid, symmetric=symmetric)
        eff_tf = _resolve_l5_input_transform(input_transform, h_diag=h_diag)
        w, bias = _extract_module_weight_and_bias(linear)
        eff_sb = (
            make_rht_sign_bits(rht_block_size, seed=rht_seed)
            if (eff_tf == "rht4096" and rht_sign_bits is None)
            else rht_sign_bits
        )
        fused = quantize_l5_layer_weights(
            w,
            box_bits=r,
            encoder_mode=encoder_mode,
            input_transform=eff_tf,
            rht_sign_bits=eff_sb,
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
            use_subgain=use_subgain,
            symmetric=symmetric,
            dual_grid=eff_dg,
            alpha_grid=alpha_grid,
            return_stats=False,
            h_diag=h_diag,
            use_esg=use_esg,
            damp_ratio=damp_ratio,
        )
        assert isinstance(fused, mx.array)
        return cls(
            fused,
            bias=bias,
            box_bits=r,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=eff_dg,
            input_transform=eff_tf,
            rht_sign_bits=eff_sb,
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
            backend=backend,
            tiled_min_tokens=tiled_min_tokens,
        )


class L5ExpertProjection(nn.Module):
    """Bit-planed fused-g64 ``L_5`` expert projection with QMV decode + grouped NAX/MMA prefill."""

    def __init__(
        self,
        fused: mx.array,
        *,
        box_bits: int = DEFAULT_L5_BOX_BITS,
        symmetric: bool = True,
        use_subgain: bool = True,
        dual_grid: bool = False,
        input_transform: str = "fwht64",
        rht_sign_bits: mx.array | None = None,
        rht_seed: int = DEFAULT_L5_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        r = _validate_box_bits(box_bits)
        dg = _validate_dual_grid(r, dual_grid, symmetric=symmetric)
        in_tf = _validate_input_transform(input_transform)
        if backend not in VALID_L5_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")
        if fused.ndim != 3:
            raise ValueError(f"Expected 3D fused codes (E, N, K_words), got {fused.shape}")
        e_dim, n_dim, k_dim, _ = _infer_l5_fused_shape(fused, r)
        if in_tf == "rht4096" and k_dim % int(rht_block_size) != 0:
            raise ValueError(f"in_dim={k_dim} must be divisible by rht_block_size={rht_block_size}")

        self.fused = fused
        if in_tf == "rht4096":
            self.rht_sign_bits: mx.array | None = (
                make_rht_sign_bits(rht_block_size, seed=rht_seed)
                if rht_sign_bits is None
                else rht_sign_bits
            )
        else:
            self.rht_sign_bits = None

        self.box_bits = r
        self.symmetric = bool(symmetric)
        self.use_subgain = bool(use_subgain)
        self.dual_grid = dg
        self.input_transform = in_tf
        self.rht_seed = int(rht_seed)
        self.rht_block_size = int(rht_block_size)
        self.backend = str(backend)
        self.num_experts = e_dim
        self.out_dim = n_dim
        self.in_dim = k_dim
        self.spec = {
            "mode": "l5_fused_g64",
            "box_bits": self.box_bits,
            "bpw": L5_FUSED_BPW[self.box_bits],
            "group_size": L5_GROUP_SIZE,
            "symmetric": self.symmetric,
            "use_subgain": self.use_subgain,
            "dual_grid": self.dual_grid,
            "input_transform": self.input_transform,
            "backend": self.backend,
        }

    def transform_input(self, x: mx.array) -> mx.array:
        if self.input_transform == "fwht64":
            return fwht64_metal(x)
        if self.input_transform == "rht4096":
            return rht4096_metal(
                x,
                sign_bits=self.rht_sign_bits,
                seed=self.rht_seed,
                block_size=self.rht_block_size,
            )
        return x

    def forward_rotated(
        self,
        x_rot: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
    ) -> mx.array:
        """Execute un-grouped pure-register `gather_qmm_l5` (optimal for ``M_tok <= 4``)."""
        return gather_qmm_l5(
            x_rot,
            self.fused,
            rhs,
            box_bits=self.box_bits,
            symmetric=self.symmetric,
            use_subgain=self.use_subgain,
            dual_grid=self.dual_grid,
            lhs_indices=lhs,
        )

    def forward_rotated_grouped(
        self,
        x_rot: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
        *,
        sorted_indices: bool = True,
        backend: str | None = None,
    ) -> mx.array:
        """Execute grouped-expert tiled `gather_qmm_l5_grouped` (Apple10 NAX or simdgroup)."""
        return gather_qmm_l5_grouped(
            x_rot,
            self.fused,
            lhs,
            rhs,
            box_bits=self.box_bits,
            symmetric=self.symmetric,
            use_subgain=self.use_subgain,
            dual_grid=self.dual_grid,
            sorted_indices=sorted_indices,
            backend=self.backend if backend is None else backend,
        )

    def __call__(
        self,
        x: mx.array,
        lhs: mx.array | None,
        rhs: mx.array,
        *,
        sorted_indices: bool = True,
    ) -> mx.array:
        x_rot = self.transform_input(x)
        if sorted_indices and int(rhs.size) >= 64:
            return self.forward_rotated_grouped(x_rot, lhs, rhs, sorted_indices=True)
        return self.forward_rotated(x_rot, lhs, rhs)

    @classmethod
    def from_weight(
        cls,
        weight: mx.array | np.ndarray,
        *,
        box_bits: int = DEFAULT_L5_BOX_BITS,
        input_transform: str = "auto",
        encoder_mode: str = "fast",
        use_subgain: bool = True,
        symmetric: bool = True,
        dual_grid: bool | str = "auto",
        rht_sign_bits: mx.array | None = None,
        rht_seed: int = DEFAULT_L5_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_RHT_BLOCK_SIZE,
        backend: str = "auto",
        alpha_grid: tuple[float, ...] | None = None,
        chunk_rows: int = 8192,
        h_diag: Any | None = None,
        use_esg: bool = False,
        damp_ratio: float = 0.0,
    ) -> L5ExpertProjection:
        """Quantize a 3D ``(E, N, K)`` expert weight tensor into an ``L5ExpertProjection``."""
        r = _validate_box_bits(box_bits)
        eff_dg = _resolve_dual_grid(r, dual_grid, symmetric=symmetric)
        eff_tf = _resolve_l5_input_transform(input_transform, h_diag=h_diag)
        eff_sb = (
            make_rht_sign_bits(rht_block_size, seed=rht_seed)
            if (eff_tf == "rht4096" and rht_sign_bits is None)
            else rht_sign_bits
        )
        fused = quantize_l5_layer_weights(
            weight,
            box_bits=r,
            encoder_mode=encoder_mode,
            input_transform=eff_tf,
            rht_sign_bits=eff_sb,
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
            use_subgain=use_subgain,
            symmetric=symmetric,
            dual_grid=eff_dg,
            alpha_grid=alpha_grid,
            chunk_rows=chunk_rows,
            return_stats=False,
            h_diag=h_diag,
            use_esg=use_esg,
            damp_ratio=damp_ratio,
        )
        assert isinstance(fused, mx.array)
        return cls(
            fused,
            box_bits=r,
            symmetric=symmetric,
            use_subgain=use_subgain,
            dual_grid=eff_dg,
            input_transform=eff_tf,
            rht_sign_bits=eff_sb,
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
            backend=backend,
        )


def _normalize_l5_glu_act(act: str) -> str:
    norm = str(act).strip().lower()
    if norm in ("swiglu", "silu"):
        return "swiglu"
    if norm in ("geglu", "gelu", "gelu_approx"):
        return "geglu"
    raise ValueError(f"Unsupported FastL5SwitchGLUAdapter act={act!r}; expected 'swiglu' or 'geglu'")


class FastL5SwitchGLUAdapter(nn.Module):
    """Drop-in ``_SwitchGLU`` / ``Gemma4SwitchGLU`` replacement combining fused-g64 ``L_5`` decode + grouped NAX/MMA prefill.

    Matches `FastE8SwitchGLUAdapter` ergonomics and reuses `fwht64_metal` + `fused_swiglu_fwht64`
    from `fast_shared.e8_lattice`. Supports both Qwen4 SwiGLU (``act='swiglu'``) and Gemma-4
    GeGLU (``act='geglu'`` with ``(h, top_k_idx, top_k_w, singleton=...)`` calling convention).
    """

    def __init__(
        self,
        gate_up_proj: L5ExpertProjection,
        down_proj: L5ExpertProjection,
        *,
        grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
        fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
        backend: str = "auto",
        fwht_fn: Any = None,
        act: str = "swiglu",
    ) -> None:
        super().__init__()
        if grouped_min_tokens < 1:
            raise ValueError(f"grouped_min_tokens must be >= 1, got {grouped_min_tokens}")
        if fused_swiglu_min_rows < 0:
            raise ValueError(f"fused_swiglu_min_rows must be >= 0, got {fused_swiglu_min_rows}")
        if backend not in VALID_L5_BACKENDS:
            raise ValueError(f"Unsupported backend={backend!r}; expected one of {VALID_L5_BACKENDS}")
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self._offload = None
        self.grouped_min_tokens = int(grouped_min_tokens)
        self.fused_swiglu_min_rows = int(fused_swiglu_min_rows)
        self.backend = str(backend)
        self.act = _normalize_l5_glu_act(act)
        object.__setattr__(
            self, "_fwht_fn", fwht64_metal if fwht_fn is None else fwht_fn
        )

    def _transform_gu_input(self, x: mx.array) -> mx.array:
        if self.gate_up_proj.input_transform == "fwht64":
            return self._fwht_fn(x)
        return self.gate_up_proj.transform_input(x)

    def _swiglu_rot(self, gu: mx.array) -> mx.array:
        n_rows = int(gu.size) // int(gu.shape[-1])
        if self.act == "swiglu":
            if (
                self.down_proj.input_transform == "fwht64"
                and n_rows >= self.fused_swiglu_min_rows
            ):
                return fused_swiglu_fwht64(gu)
            from .gdn_kernels import fused_swiglu

            gate, up = mx.split(gu, 2, axis=-1)
            act = fused_swiglu(gate, up)
        else:
            gate, up = mx.split(gu, 2, axis=-1)
            act = (
                nn.gelu_approx(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
            ).astype(gu.dtype)
        if self.down_proj.input_transform == "fwht64":
            return self._fwht_fn(act)
        return self.down_proj.transform_input(act)

    def _use_grouped_dispatch(
        self, m_tok: int, m_tasks: int, *, dtype: mx.Dtype | None = None
    ) -> bool:
        """Return True iff sorted grouped dispatch should execute instead of direct bypass (`fs-82ev`)."""
        if m_tok < self.grouped_min_tokens:
            return False
        if not _metal_active():
            return False
        e_gu = int(getattr(self.gate_up_proj, "num_experts", 0))
        e_dn = int(getattr(self.down_proj, "num_experts", 0))
        if e_gu > 1 and _should_l5_direct_bypass(
            e_dim=e_gu,
            m_tasks=m_tasks,
            b_tile=None,
            backend=self.backend,
            box_bits=getattr(self.gate_up_proj, "box_bits", None),
            dtype=dtype,
        ):
            return False
        if e_dn > 1 and _should_l5_direct_bypass(
            e_dim=e_dn,
            m_tasks=m_tasks,
            b_tile=None,
            backend=self.backend,
            box_bits=getattr(self.down_proj, "box_bits", None),
            dtype=dtype,
        ):
            return False
        return True

    def forward_sorted(
        self, x: mx.array, experts: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Exact drop-in for ``_SwitchGLU.forward_sorted(x, experts)`` -> ``(down [M, 1, H], inv_order)``."""
        m_tasks = int(experts.size)
        if m_tasks == 0:
            return (
                mx.zeros((0, 1, self.down_proj.out_dim), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )
        x_2d = x if x.ndim == 2 else x.reshape(-1, int(x.shape[-1]))
        m_tok = int(x_2d.shape[0])
        top_k = int(experts.shape[-1])
        x_rot = self._transform_gu_input(x_2d)

        if not self._use_grouped_dispatch(m_tok, m_tasks, dtype=x_rot.dtype):
            rhs = experts.reshape(-1).astype(mx.uint32)
            lhs = (
                _get_lhs_repeat(m_tok, top_k)
                if m_tok * top_k == m_tasks
                else (mx.arange(m_tasks, dtype=mx.uint32) // top_k).astype(mx.uint32)
            )
            gu = self.gate_up_proj.forward_rotated(x_rot, lhs, rhs)
            h_rot = self._swiglu_rot(gu)
            down_2d = self.down_proj.forward_rotated(h_rot, None, rhs)
            inv_order = _get_lhs_repeat(m_tasks, 1)
            return down_2d[:, None, :], inv_order

        flat_exp = experts.reshape(-1)
        order = mx.argsort(flat_exp)
        rhs = flat_exp[order].astype(mx.uint32)
        lhs = (order // top_k).astype(mx.uint32)
        gu = self.gate_up_proj.forward_rotated_grouped(
            x_rot, lhs, rhs, sorted_indices=True, backend=self.backend
        )
        h_rot = self._swiglu_rot(gu)
        down_2d = self.down_proj.forward_rotated_grouped(
            h_rot, None, rhs, sorted_indices=True, backend=self.backend
        )
        inv_order = mx.argsort(order).astype(mx.uint32)
        return down_2d[:, None, :], inv_order

    def __call__(
        self,
        x: mx.array,
        experts: mx.array,
        top_k_weights: mx.array | None = None,
        *,
        exact: bool = False,
        singleton: bool = False,
    ) -> mx.array:
        """Drop-in for ``_SwitchGLU(x, experts, exact=...)`` and ``Gemma4SwitchGLU(h, idx, w, singleton=...)``."""
        if singleton and x.ndim == 3 and int(x.shape[1]) > 1:
            cols = [
                self(
                    x[:, t : t + 1],
                    experts[:, t : t + 1],
                    None if top_k_weights is None else top_k_weights[:, t : t + 1],
                    exact=True,
                    singleton=False,
                )
                for t in range(int(x.shape[1]))
            ]
            return mx.concatenate(cols, axis=1)

        h_dim = int(x.shape[-1])
        m_tasks = int(experts.size)
        if m_tasks == 0:
            y = mx.zeros((*experts.shape, self.down_proj.out_dim), dtype=x.dtype)
        else:
            x_2d = x if x.ndim == 2 else x.reshape(-1, h_dim)
            m_tok = int(x_2d.shape[0])
            k_top = int(experts.shape[-1])
            exp_2d = experts if experts.ndim == 2 else experts.reshape(m_tok, k_top)
            if exact or singleton or not self._use_grouped_dispatch(m_tok, m_tasks, dtype=x_2d.dtype):
                x_rot = self._transform_gu_input(x_2d)
                gu = self.gate_up_proj.forward_rotated(x_rot, None, exp_2d)
                h_rot = self._swiglu_rot(gu)
                h_rot_2d = h_rot.reshape(-1, int(h_rot.shape[-1]))
                rhs_1d = exp_2d.reshape(-1).astype(mx.uint32)
                down_2d = self.down_proj.forward_rotated(h_rot_2d, None, rhs_1d)
                y = down_2d.reshape(*experts.shape, self.down_proj.out_dim)
            else:
                down, inv_order = self.forward_sorted(x_2d, exp_2d)
                y = down[inv_order].reshape(*experts.shape, self.down_proj.out_dim)

        if top_k_weights is not None:
            return (
                mx.expand_dims(top_k_weights.astype(mx.float32), -1) * y.astype(mx.float32)  # guard: allow-fp32
            ).sum(axis=-2).astype(y.dtype)
        return y

    @classmethod
    def from_switch_glu(
        cls,
        switch_glu: Any,
        *,
        box_bits: int = DEFAULT_L5_BOX_BITS,
        encoder_mode: str = "fast",
        use_subgain: bool = True,
        symmetric: bool = True,
        dual_grid: bool | str = "auto",
        input_transform: str = "fwht64",
        grouped_min_tokens: int = DEFAULT_L5_GROUPED_MIN_TOKENS,
        fused_swiglu_min_rows: int = DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS,
        backend: str = "auto",
        alpha_grid: tuple[float, ...] | None = None,
        chunk_rows: int = 8192,
        act: str = "swiglu",
    ) -> FastL5SwitchGLUAdapter:
        """Convert a ``SwitchGLU`` / ``_SwitchGLU`` / ``Gemma4SwitchGLU`` module into a ``FastL5SwitchGLUAdapter``."""
        r = _validate_box_bits(box_bits)
        eff_dg = _resolve_dual_grid(r, dual_grid, symmetric=symmetric)
        if hasattr(switch_glu, "gate_up_proj"):
            w_gu, _ = _extract_module_weight_and_bias(switch_glu.gate_up_proj)
        elif hasattr(switch_glu, "gate_proj") and hasattr(switch_glu, "up_proj"):
            w_g, _ = _extract_module_weight_and_bias(switch_glu.gate_proj)
            w_u, _ = _extract_module_weight_and_bias(switch_glu.up_proj)
            w_gu = mx.concatenate([w_g, w_u], axis=1)
        else:
            raise ValueError(
                "Expected switch_glu with either 'gate_up_proj' or ('gate_proj', 'up_proj')"
            )
        w_dn, _ = _extract_module_weight_and_bias(switch_glu.down_proj)

        gu_proj = L5ExpertProjection.from_weight(
            w_gu,
            box_bits=r,
            input_transform=input_transform,
            encoder_mode=encoder_mode,
            use_subgain=use_subgain,
            symmetric=symmetric,
            dual_grid=eff_dg,
            backend=backend,
            alpha_grid=alpha_grid,
            chunk_rows=chunk_rows,
        )
        dn_proj = L5ExpertProjection.from_weight(
            w_dn,
            box_bits=r,
            input_transform=input_transform,
            encoder_mode=encoder_mode,
            use_subgain=use_subgain,
            symmetric=symmetric,
            dual_grid=eff_dg,
            backend=backend,
            alpha_grid=alpha_grid,
            chunk_rows=chunk_rows,
        )
        return cls(
            gu_proj,
            dn_proj,
            grouped_min_tokens=grouped_min_tokens,
            fused_swiglu_min_rows=fused_swiglu_min_rows,
            backend=backend,
            act=act,
        )


__all__ = [
    "DEFAULT_L5_BOX_BITS",
    "DEFAULT_L5_DENSE_TILED_MIN_TOKENS",
    "DEFAULT_L5_DIRECT_BYPASS_MAX_AVG",
    "DEFAULT_L5_FUSED_SWIGLU_MIN_ROWS",
    "DEFAULT_L5_GROUPED_MIN_TOKENS",
    "DEFAULT_L5_LUT_DIRECT_BYPASS_MAX_AVG",
    "DEFAULT_L5_RHT_BLOCK_SIZE",
    "DEFAULT_L5_RHT_SEED",
    "DEFAULT_L5_SIMDGROUP_MMA_MIN_AVG",
    "FastL5SwitchGLUAdapter",
    "L5ExpertProjection",
    "L5Linear",
    "L5QuantLayerStats",
    "L5_NAX_BK_PADDED",
    "VALID_L5_BACKENDS",
    "VALID_L5_ENCODER_MODES",
    "VALID_L5_INPUT_TRANSFORMS",
    "VALID_RHT_BLOCK_SIZES",
    "gather_qmm_l5",
    "gather_qmm_l5_grouped",
    "make_rht_sign_bits",
    "qmm_l5",
    "quantize_l5_layer_weights",
    "resolve_l5_grouped_backend",
    "rht4096_metal",
]
