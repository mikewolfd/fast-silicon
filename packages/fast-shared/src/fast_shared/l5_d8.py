"""Half-Major v2 ``L_5 / d D_8^4`` Quantized Codec, Integer-LUT QMV & Tiled MMA (`fs-9jse`).

Self-contained production module for Voronoi-shaped ``L_5`` over ``g128`` groups
(4 x 32D ``L_5`` vectors = 2 x 64-weight halves = 128 weights):

  1. ``l5_d8_g128_4bpw`` (``L_5 / 32 D_8^4``, ``64 B / 128w = 16 x uint32 = 2 x 32 B`` halves):
       - Half 0: ``q0 = (z0_0, z0_1, z1_0, z1_1)``, ``q1 = (s_0, s_1, a01, w_scf)``
       - Half 1: ``q2 = (z0_2, z0_3, z1_2, z1_3)``, ``q3 = (s_2, s_3, a23, w_mq)``
       - ``w_scf`` (`w7`): ``[14:0]=scale_f16_pos``, ``[15]=coarse``, ``[31:16]=flip0..flip3``.
       - ``w_mq`` (`w15`): ``[19:0]=m0..m3``, ``[31:20]=q1..q3`` (4-bit signed sub-gains).
  2. ``l5_d8_g128_3bpw`` (``L_5 / 16 D_8^4``, ``48 B / 128w = 12 x uint32 = 2 x 24 B`` halves):
       - Half 0: ``(z0_0, z0_1, s_0, s_1, a01, w_scf)`` (`w_scf = w5`)
       - Half 1: ``(z0_2, z0_3, s_2, s_3, a23, w_mq)``  (`w_mq  = w11`)

Execution paths:
  - Pure-CPU NumPy wire codec (zero MLX required on CPU-only / Linux hosts): bit-exact
    bijective pack/unpack, independent geometric Voronoi reference decoder, and Metal-exact
    bit-parallel single-coset ``D_8`` decoder.
  - ``M=1`` (and ``M < tiled_min_tokens``) BF16/FP16 Metal QMV: double-buffered ``4.25 KiB``
    15-bit integer activation-LUT half-streamed kernel (`K_LANES=2, RN=1`, 9 live weight regs,
    ``0 B`` AGX Mach-O stack spill, `maxTotalThreadsPerThreadgroup=1024`, zero-`ctz` one-hot
    `tg_lut` flip lookup) delivering ``152-169 GB/s`` on Apple9 M4 Pro.
  - Exact FP32 ``M < tiled_min_tokens`` half-streamed ``B_sep`` Metal QMV (`<= 1e-5` parity).
  - ``M >= tiled_min_tokens``:
      * Apple10 NAX (`has_nax=True`, BF16/FP16): zero-``tg_x`` ``BK=64`` ``NAXTile``
        (``MPP::matmul2d`` cooperative ``16x32x16``, ``4.5/9.0 KiB`` ``Ws[BNx72]`` TG-SRAM
        decode, ``0 B`` Mach-O stack spill, `BM in {16, 32, 64, 128}`, `2.37x-4.41x` vs Apple9 MMA).
      * Apple9 / ``backend="simdgroup"`` / FP32: ``simdgroup_matrix<float, 8, 8>`` ``BK=32``
        ``2t/row`` tiled GEMM (`BM in {16, 32}`, `BN=64`).
  - Drop-in ``L5D8Linear`` (`nn.Module`) and ``l5_d8_qmm`` with ``K % 128 == 0`` eligibility
    helper (`resolve_l5_codec_for_k` auto-falls back to ``l5_box_g64`` on ``K=704`` shapes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time
from typing import Any

import numpy as np

from .l5_lattice import (
    L5_DIM,
    _bitmask_parity_u32,
    fwht32_np,
    fwht64_np,
    l5_fused_constant_tables,
    nearest_l5,
)

try:
    import mlx.core as mx
    import mlx.nn as nn

    _HAS_MLX = True
    _NNModuleBase: Any = nn.Module
except ImportError:
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_MLX = False
    _NNModuleBase = object


# ---------------------------------------------------------------------------
# 1. Canonical Half-Major v2 ABI Constants & Codec Validation
# ---------------------------------------------------------------------------

L5_BOX_CODEC_G64: str = "l5_box_g64"
L5_D8_CODEC_4BPW: str = "l5_d8_g128_4bpw"
L5_D8_CODEC_3BPW: str = "l5_d8_g128_3bpw"
VALID_L5_CODECS: tuple[str, ...] = (L5_BOX_CODEC_G64, L5_D8_CODEC_4BPW, L5_D8_CODEC_3BPW)
L5_D8_CODECS: tuple[str, ...] = (L5_D8_CODEC_4BPW, L5_D8_CODEC_3BPW)

L5_D8_GROUP_SIZE: int = 128
L5_D8_VECS_PER_GROUP: int = 4
L5_D8_VALID_BPW: tuple[int, ...] = (3, 4)
L5_D8_LAYOUT_VERSION: str = "half_major_v2"
L5_D8_WORDS_PER_G128: dict[int, int] = {3: 12, 4: 16}
L5_D8_HALF_WORDS: dict[int, int] = {3: 6, 4: 8}
L5_D8_BYTES_PER_G128: dict[int, int] = {3: 48, 4: 64}
L5_D8_BITS_PER_VEC: dict[int, int] = {3: 89, 4: 121}
L5_D8_DENOM: dict[int, int] = {3: 16, 4: 32}
L5_D8_SCF_WORD_INDEX: dict[int, int] = {3: 5, 4: 7}
L5_D8_MQ_WORD_INDEX: dict[int, int] = {3: 11, 4: 15}

DEFAULT_L5_D8_BPW: int = 4
DEFAULT_L5_D8_TILED_MIN_TOKENS: int = 5
DEFAULT_L5_D8_NAX_MIN_TOKENS: int = DEFAULT_L5_D8_TILED_MIN_TOKENS
L5_D8_NAX_BK_PADDED: int = 72
DEFAULT_L5_D8_RHT_SEED: int = 1000
DEFAULT_L5_D8_RHT_BLOCK_SIZE: int = 4096
VALID_L5_D8_INPUT_TRANSFORMS: tuple[str, ...] = ("fwht64", "fwht128", "rht4096", "none")
VALID_L5_D8_BACKENDS: tuple[str, ...] = ("auto", "simdgroup", "nax", "qmv")
_VALID_L5_D8_ENCODER_MODES: tuple[str, ...] = ("fast", "exact")

# 128 B shared fine+coarse FP32 sub-gain LUT indexed by (coarse_bit << 4) | (q & 0xF):
#   - [0..15]:  fine   mode (w_scf[15] == 0): 2^(q / 8), q in [-8, +7] -> [0.500000, 1.834008]
#   - [16..31]: coarse mode (w_scf[15] == 1): 2^(q / 4), q in [-8, +7] -> [0.250000, 3.363586]
L5_D8_SUBGAIN4_FINE_STEP: float = 1.0 / 8.0
L5_D8_SUBGAIN4_COARSE_STEP: float = 1.0 / 4.0
L5_D8_SUBGAIN4_LUT: np.ndarray = np.array(
    [
        np.float32(2.0 ** ((q_u if q_u < 8 else q_u - 16) * L5_D8_SUBGAIN4_FINE_STEP))
        for q_u in range(16)
    ]
    + [
        np.float32(2.0 ** ((q_u if q_u < 8 else q_u - 16) * L5_D8_SUBGAIN4_COARSE_STEP))
        for q_u in range(16)
    ],
    dtype=np.float32,
)
L5_D8_SUBGAIN4_LUT.setflags(write=False)

DEFAULT_L5_D8_SCHEDULE_3BPW: tuple[tuple[float, float], ...] = (
    (3.20, 0.78),
    (3.60, 0.84),
    (4.00, 0.88),
    (4.40, 0.92),
    (4.80, 0.95),
    (5.20, 0.97),
)
DEFAULT_L5_D8_SCHEDULE_4BPW: tuple[tuple[float, float], ...] = (
    (6.40, 0.78),
    (7.20, 0.84),
    (8.00, 0.88),
    (8.80, 0.92),
    (9.60, 0.95),
    (10.40, 0.97),
)

_IDX32_U32: np.ndarray = np.arange(L5_DIM, dtype=np.uint32)
_IDX31_U32: np.ndarray = np.arange(31, dtype=np.uint32)
_CTZ8_LUT: np.ndarray = np.array(
    [int((i & -i).bit_length() - 1) if i else 0 for i in range(256)], dtype=np.uint8
)
_CTZ8_LUT.setflags(write=False)


def _validate_bpw(bpw: int) -> int:
    if isinstance(bpw, bool) or not isinstance(bpw, (int, np.integer)):
        raise ValueError(f"Expected integer bpw in {L5_D8_VALID_BPW}, got {bpw!r}")
    b = int(bpw)
    if b not in L5_D8_VALID_BPW:
        raise ValueError(f"Expected bpw in {L5_D8_VALID_BPW}, got {bpw!r}")
    return b


def l5_d8_codec_for_bpw(bpw: int) -> str:
    """Return canonical codec name (`l5_d8_g128_3bpw` or `l5_d8_g128_4bpw`) for `bpw`."""
    b = _validate_bpw(bpw)
    return L5_D8_CODEC_4BPW if b == 4 else L5_D8_CODEC_3BPW


def l5_d8_bpw_for_codec(codec: str) -> int:
    """Return integer bpw (`3` or `4`) for an `l5_d8_g128_*` codec string."""
    if codec == L5_D8_CODEC_4BPW:
        return 4
    if codec == L5_D8_CODEC_3BPW:
        return 3
    raise ValueError(f"Unsupported D_8 codec={codec!r}; expected one of {L5_D8_CODECS}")


def is_l5_d8_eligible_k(k_dim: int) -> bool:
    """Return True iff `k_dim` supports `l5_d8_g128_*` (`K >= 128` and `K % 128 == 0`)."""
    k = int(k_dim)
    return k >= L5_D8_GROUP_SIZE and (k % L5_D8_GROUP_SIZE == 0)


def resolve_l5_codec_for_k(codec: str, k_dim: int, *, fallback_box_bits: int | None = None) -> tuple[str, int]:
    """Resolve effective `(codec, box_bits)` for input dimension `k_dim`.

    Automatically falls back to `l5_box_g64` when an `l5_d8_g128_*` codec is requested on a
    shape with `K % 128 != 0` and `K % 64 == 0` (such as Gemma-4-26B-A4B `K = 704 = 11 x 64`).
    """
    if codec not in VALID_L5_CODECS:
        raise ValueError(f"Unsupported L5 codec={codec!r}; expected one of {VALID_L5_CODECS}")
    k = int(k_dim)
    if codec == L5_BOX_CODEC_G64:
        if k < 64 or (k % 64 != 0):
            raise ValueError(f"K={k} must be a positive multiple of 64 for {L5_BOX_CODEC_G64}")
        return L5_BOX_CODEC_G64, (5 if fallback_box_bits is None else int(fallback_box_bits))
    bpw = l5_d8_bpw_for_codec(codec)
    if is_l5_d8_eligible_k(k):
        return codec, bpw + 1
    if k >= 64 and (k % 64 == 0):
        return L5_BOX_CODEC_G64, (bpw + 1 if fallback_box_bits is None else int(fallback_box_bits))
    raise ValueError(
        f"K={k} is not divisible by 128 (for {codec}) or 64 (for {L5_BOX_CODEC_G64} fallback)"
    )


def _validate_d8_input_transform(val: str) -> str:
    if not isinstance(val, str) or val not in VALID_L5_D8_INPUT_TRANSFORMS:
        raise ValueError(
            f"Unsupported input_transform={val!r}; expected one of {VALID_L5_D8_INPUT_TRANSFORMS}"
        )
    return val


def _validate_d8_backend(val: str) -> str:
    if not isinstance(val, str) or val not in VALID_L5_D8_BACKENDS:
        raise ValueError(f"Unsupported backend={val!r}; expected one of {VALID_L5_D8_BACKENDS}")
    return val


def _validate_d8_encoder_mode(val: str) -> str:
    if not isinstance(val, str) or val not in _VALID_L5_D8_ENCODER_MODES:
        raise ValueError(
            f"Unsupported encoder_mode={val!r}; expected one of {_VALID_L5_D8_ENCODER_MODES}"
        )
    return val


def _validate_d8_int_not_bool(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Expected integer for {name}, got {val!r}")
    return int(val)


def _validate_d8_rht_block_size(val: Any) -> int:
    b = _validate_d8_int_not_bool(val, "rht_block_size")
    if b <= 0:
        raise ValueError(f"Expected positive rht_block_size, got {val!r}")
    return b


_APPLE10_NAX_D8: bool | None = None
_METAL4_BF16_D8: bool | None = None


def _is_apple10_nax() -> bool:
    global _APPLE10_NAX_D8
    if _APPLE10_NAX_D8 is None:
        from .hw_check import supports_apple10_nax

        _APPLE10_NAX_D8 = bool(supports_apple10_nax())
    return _APPLE10_NAX_D8


def _is_metal4_bf16_supported() -> bool:
    global _METAL4_BF16_D8
    if _METAL4_BF16_D8 is None:
        from .hw_check import supports_metal4_bf16

        _METAL4_BF16_D8 = bool(supports_metal4_bf16())
    return _METAL4_BF16_D8


def _resolve_d8_backend(val: str) -> str:
    """Validate backend and fail closed when ``backend='nax'`` is requested on non-Apple10 hosts.

    Never silently falls back to Apple9 ``simdgroup_matrix`` when ``backend='nax'`` is
    requested on hosts without Apple10 NAX / Metal 4 MPP BF16 support.
    """
    b = _validate_d8_backend(val)
    if b == "nax":
        if not (_is_apple10_nax() and _is_metal4_bf16_supported()):
            raise RuntimeError(
                "backend='nax' requested for l5_d8_qmm, but Apple10 NAX / Metal 4 MPP BF16 "
                "is not supported on this host."
            )
        return "nax"
    return b


# ---------------------------------------------------------------------------
# 2. Pure-CPU Half-Major v2 Wire Codec & Single-Coset D_8 Algebra (Zero MLX)
# ---------------------------------------------------------------------------


def fwht128_np(x: np.ndarray) -> np.ndarray:
    """Normalized orthogonal block-128 Fast Walsh-Hadamard Transform (self-inverse)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % 128 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by 128")
    orig = arr.shape
    a = arr.reshape(-1, 128).copy()
    h = 1
    while h < 128:
        a = a.reshape(-1, 128 // (2 * h), 2, h)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        h <<= 1
    a *= 1.0 / math.sqrt(128.0)
    return a.reshape(orig)


def _apply_fwht_np(x: np.ndarray, fwht_block: int) -> np.ndarray:
    if fwht_block == 0:
        return x
    if fwht_block == 32:
        return fwht32_np(x)
    if fwht_block == 64:
        return fwht64_np(x)
    if fwht_block == 128:
        return fwht128_np(x)
    raise ValueError(f"Expected fwht_block in {{0, 32, 64, 128}}, got {fwht_block!r}")


def q_d8_exact_scaled_np(n_int: np.ndarray, denom: int = 32) -> np.ndarray:
    """Exact single-coset integer CVP in ``D_8`` for ``u = n_int / denom``.

    Universal tie-break matching the bit-parallel Metal decoder identically across all of ``Z^8``
    (including boundary coset ``v^(0) = 0, flip = 1`` -> ``(-denom, 0..0)``):
      - ``k = (n + denom // 2) // denom`` so ``rem = n - denom * k in [-denom//2, denom//2 - 1]``.
      - When ``sum(k)`` is odd, select lowest index ``j* = argmax_j |rem_j|`` and step
        ``k[j*] += +1`` if ``rem[j*] >= 0`` else ``-1``.
    """
    d = int(denom)
    if d <= 0 or (d & 1) != 0:
        raise ValueError(f"denom must be a positive even integer, got {denom!r}")
    n = np.asarray(n_int, dtype=np.int64)
    if n.shape[-1] != 8:
        raise ValueError(f"Expected last dim 8, got {n.shape}")
    orig = n.shape
    n2 = n.reshape(-1, 8)
    k = (n2 + (d // 2)) // d
    rem = n2 - d * k
    odd = (np.sum(k, axis=1) & 1) != 0
    if np.any(odd):
        idx = np.nonzero(odd)[0]
        j = np.argmax(np.abs(rem[idx]), axis=1)
        step = np.where(rem[idx, j] >= 0, 1, -1)
        k[idx, j] += step
    return k.reshape(orig)


def voronoi_mod_d8_exact_np(p_int: np.ndarray, *, bpw: int = 4) -> np.ndarray:
    """Exact Voronoi reduction ``v = p - d * Q_{D_8^4}(p / d)`` (``d=16`` 3bpw, ``d=32`` 4bpw)."""
    b = _validate_bpw(bpw)
    d = L5_D8_DENOM[b]
    arr = np.asarray(p_int, dtype=np.int64)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    p4 = arr.reshape(-1, 4, 8)
    q = q_d8_exact_scaled_np(p4, denom=d)
    return (p4 - d * q).reshape(arr.shape)


def d8_minkowski_gauge_32d(v_32: np.ndarray, *, bpw: int = 4) -> np.ndarray:
    """Exact Minkowski gauge of ``V(d * D_8)^4``: ``max_{blk} (top1(|v_b|) + top2(|v_b|)) / d``."""
    b = _validate_bpw(bpw)
    d = float(L5_D8_DENOM[b])
    arr = np.asarray(v_32, dtype=np.float64)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    av = np.abs(arr.reshape(*arr.shape[:-1], 4, 8))
    part = np.partition(av, -2, axis=-1)
    return np.max((part[..., -1] + part[..., -2]) / d, axis=-1)


def encode_d8_shaping_fields_np(
    z_int: np.ndarray,
    *,
    bpw: int = 4,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Extract canonical ``D_8^4`` shaping bitplanes from integer ``z = (p - h - 2*b) // 4``."""
    b = _validate_bpw(bpw)
    z = np.asarray(z_int, dtype=np.int64)
    if z.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {z.shape}")
    orig = z.shape[:-1]
    z4 = z.reshape(-1, 4, 8)
    t = (z4 - (z4 & 1)) >> 1

    if b == 3:
        z1_u32: np.ndarray | None = None
        s = (t & 1).astype(np.uint32)
        u = (t - s.astype(np.int64)) >> 1
    else:
        z1 = (t & 1).astype(np.uint32)
        t2 = (t - z1.astype(np.int64)) >> 1
        s = (t2 & 1).astype(np.uint32)
        u = (t2 - s.astype(np.int64)) >> 1
        z1_u32 = np.sum(
            z1.reshape(-1, L5_DIM) << _IDX32_U32[None, :], axis=-1, dtype=np.uint32
        ).reshape(orig)

    s_par = (np.sum(s, axis=-1) & 1).astype(np.uint8)
    u_par = (np.sum(u, axis=-1) & 1).astype(np.uint8)
    flip_blk = (s_par ^ u_par).astype(np.uint8)
    flip4 = (
        flip_blk[:, 0]
        | (flip_blk[:, 1] << np.uint8(1))
        | (flip_blk[:, 2] << np.uint8(2))
        | (flip_blk[:, 3] << np.uint8(3))
    )
    s_u32 = np.sum(
        s.reshape(-1, L5_DIM) << _IDX32_U32[None, :], axis=-1, dtype=np.uint32
    ).reshape(orig)
    return z1_u32, s_u32, flip4.reshape(orig)


def decode_d8_reference_from_fields_np(
    h_bit: np.ndarray,
    b_mask: np.ndarray,
    z0_mask: np.ndarray,
    s_mask: np.ndarray,
    flip4: np.ndarray,
    *,
    bpw: int = 4,
    z1_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Independent reference geometric Voronoi decoder ``p - d * Q_{D_8^4}(p / d)``."""
    b_val = _validate_bpw(bpw)
    if b_val == 4 and z1_mask is None:
        raise ValueError("z1_mask is required for bpw=4")

    h = np.asarray(h_bit, dtype=np.uint32).reshape(-1)
    bm = np.asarray(b_mask, dtype=np.uint32).reshape(-1)
    z0 = np.asarray(z0_mask, dtype=np.uint32).reshape(-1)
    s = np.asarray(s_mask, dtype=np.uint32).reshape(-1)
    f4 = np.asarray(flip4, dtype=np.uint32).reshape(-1)
    orig = np.asarray(h_bit).shape
    n = h.shape[0]

    sh = _IDX32_U32[None, :]
    b_bits = ((bm[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    z0_bits = ((z0[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    s_bits = ((s[:, None] >> sh) & np.uint32(1)).astype(np.int64)

    if b_val == 3:
        p = h.astype(np.int64)[:, None] + 2 * b_bits + 4 * z0_bits + 8 * s_bits
        d = 16
    else:
        assert z1_mask is not None
        z1 = np.asarray(z1_mask, dtype=np.uint32).reshape(-1)
        z1_bits = ((z1[:, None] >> sh) & np.uint32(1)).astype(np.int64)
        p = h.astype(np.int64)[:, None] + 2 * b_bits + 4 * z0_bits + 8 * z1_bits + 16 * s_bits
        d = 32

    s4 = s_bits.reshape(n, 4, 8)
    s_par = np.sum(s4, axis=2) & 1
    for blk in range(4):
        f_blk = ((f4 >> np.uint32(blk)) & np.uint32(1)).astype(np.int64)
        u0 = s_par[:, blk] ^ f_blk
        p[:, blk * 8] += d * u0

    v = voronoi_mod_d8_exact_np(p, bpw=b_val)
    return v.reshape(*orig, L5_DIM)


def decode_16d8_bitparallel_np(
    h_bit: np.ndarray,
    b_mask: np.ndarray,
    z0_mask: np.ndarray,
    s_mask: np.ndarray,
    flip4: np.ndarray,
) -> np.ndarray:
    """Bit-parallel Metal-exact single-coset ``Q_{16 D_8}^4`` decoder (``3.0000 bpw``)."""
    h = np.asarray(h_bit, dtype=np.uint32).reshape(-1)
    b = np.asarray(b_mask, dtype=np.uint32).reshape(-1)
    z0 = np.asarray(z0_mask, dtype=np.uint32).reshape(-1)
    s = np.asarray(s_mask, dtype=np.uint32).reshape(-1)
    f4 = np.asarray(flip4, dtype=np.uint32).reshape(-1)
    orig = np.asarray(h_bit).shape
    n = h.shape[0]

    sh = _IDX32_U32[None, :]
    b_bits = ((b[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    z0_bits = ((z0[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    s_bits = ((s[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    v = h.astype(np.int64)[:, None] + 2 * b_bits + 4 * z0_bits - 8 * s_bits

    hm = np.where(h != np.uint32(0), np.uint32(0xFFFFFFFF), np.uint32(0))
    hb = hm | b
    a3_all = s & (~(hb | z0))
    a2_all = z0 ^ (s & hb)
    a1_all = b ^ (s & hm)

    ar = np.arange(n, dtype=np.intp)
    for blk in range(4):
        bsh = np.uint32(blk * 8)
        do_flip = ((f4 >> np.uint32(blk)) & np.uint32(1)) != np.uint32(0)
        if not np.any(do_flip):
            continue
        idx = ar[do_flip]
        a3 = (a3_all[idx] >> bsh) & np.uint32(0xFF)
        a2 = (a2_all[idx] >> bsh) & np.uint32(0xFF)
        a1 = (a1_all[idx] >> bsh) & np.uint32(0xFF)
        m = np.where(a2 != np.uint32(0), a2, np.uint32(0xFF))
        m1 = m & a1
        m = np.where(m1 != np.uint32(0), m1, m)
        m = np.where(a3 != np.uint32(0), a3, m)
        j = _CTZ8_LUT[m].astype(np.intp)
        col = blk * 8 + j
        sj = (s[idx] >> col.astype(np.uint32)) & np.uint32(1)
        v[idx, col] += np.where(sj != np.uint32(0), 16, -16)

    return v.reshape(*orig, L5_DIM)


def decode_32d8_bitparallel_np(
    h_bit: np.ndarray,
    b_mask: np.ndarray,
    z0_mask: np.ndarray,
    z1_mask: np.ndarray,
    s_mask: np.ndarray,
    flip4: np.ndarray,
) -> np.ndarray:
    """Bit-parallel Metal-exact single-coset ``Q_{32 D_8}^4`` decoder (``4.0000 bpw``)."""
    h = np.asarray(h_bit, dtype=np.uint32).reshape(-1)
    b = np.asarray(b_mask, dtype=np.uint32).reshape(-1)
    z0 = np.asarray(z0_mask, dtype=np.uint32).reshape(-1)
    z1 = np.asarray(z1_mask, dtype=np.uint32).reshape(-1)
    s = np.asarray(s_mask, dtype=np.uint32).reshape(-1)
    f4 = np.asarray(flip4, dtype=np.uint32).reshape(-1)
    orig = np.asarray(h_bit).shape
    n = h.shape[0]

    sh = _IDX32_U32[None, :]
    b_bits = ((b[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    z0_bits = ((z0[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    z1_bits = ((z1[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    s_bits = ((s[:, None] >> sh) & np.uint32(1)).astype(np.int64)
    v = h.astype(np.int64)[:, None] + 2 * b_bits + 4 * z0_bits + 8 * z1_bits - 16 * s_bits

    hm = np.where(h != np.uint32(0), np.uint32(0xFFFFFFFF), np.uint32(0))
    hb = hm | b
    hbz0 = hb | z0
    a4_all = s & (~(hbz0 | z1))
    a3_all = z1 ^ (s & hbz0)
    a2_all = z0 ^ (s & hb)
    a1_all = b ^ (s & hm)

    ar = np.arange(n, dtype=np.intp)
    for blk in range(4):
        bsh = np.uint32(blk * 8)
        do_flip = ((f4 >> np.uint32(blk)) & np.uint32(1)) != np.uint32(0)
        if not np.any(do_flip):
            continue
        idx = ar[do_flip]
        a4 = (a4_all[idx] >> bsh) & np.uint32(0xFF)
        a3 = (a3_all[idx] >> bsh) & np.uint32(0xFF)
        a2 = (a2_all[idx] >> bsh) & np.uint32(0xFF)
        a1 = (a1_all[idx] >> bsh) & np.uint32(0xFF)
        m = np.where(a3 != np.uint32(0), a3, np.uint32(0xFF))
        m2 = m & a2
        m = np.where(m2 != np.uint32(0), m2, m)
        m1 = m & a1
        m = np.where(m1 != np.uint32(0), m1, m)
        m = np.where(a4 != np.uint32(0), a4, m)
        j = _CTZ8_LUT[m].astype(np.intp)
        col = blk * 8 + j
        sj = (s[idx] >> col.astype(np.uint32)) & np.uint32(1)
        v[idx, col] += np.where(sj != np.uint32(0), 32, -32)

    return v.reshape(*orig, L5_DIM)


def decode_d8_bitparallel_np(
    h_bit: np.ndarray,
    b_mask: np.ndarray,
    z0_mask: np.ndarray,
    s_mask: np.ndarray,
    flip4: np.ndarray,
    *,
    bpw: int = 4,
    z1_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Unified entry point for bit-parallel ``Q_{16 D_8}^4`` (3bpw) and ``Q_{32 D_8}^4`` (4bpw)."""
    b_val = _validate_bpw(bpw)
    if b_val == 3:
        return decode_16d8_bitparallel_np(h_bit, b_mask, z0_mask, s_mask, flip4)
    if z1_mask is None:
        raise ValueError("z1_mask is required for bpw=4")
    return decode_32d8_bitparallel_np(h_bit, b_mask, z0_mask, z1_mask, s_mask, flip4)


def pack_l5_d8_g128_np(
    z_int: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    scales_f16: np.ndarray,
    subgain4_q: np.ndarray | None = None,
    subgain_coarse: np.ndarray | None = None,
    *,
    bpw: int = 4,
    validate_l5: bool = True,
) -> np.ndarray:
    """Bit-exact zero-cross-word little-endian Half-Major v2 wire packer for ``l5_d8_g128_{3,4}bpw``."""
    b_val = _validate_bpw(bpw)
    z = np.asarray(z_int, dtype=np.int64)
    if z.ndim < 2 or z.shape[-1] != L5_DIM:
        raise ValueError(f"Expected z_int shape (*prefix, num_vecs, 32), got {z.shape}")
    prefix = z.shape[:-2]
    num_vecs = int(z.shape[-2])
    if num_vecs % L5_D8_VECS_PER_GROUP != 0:
        raise ValueError(f"num_vecs={num_vecs} must be a multiple of 4 (4 vectors per g128 group)")
    num_g128 = num_vecs // L5_D8_VECS_PER_GROUP

    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    sc = np.ascontiguousarray(scales_f16, dtype=np.float16)

    if h.shape != (*prefix, num_vecs) or m.shape != (*prefix, num_vecs) or a.shape != (*prefix, num_vecs):
        raise ValueError("Mismatched vector metadata shapes")
    if sc.shape != (*prefix, num_g128):
        raise ValueError(f"Expected scales_f16 shape {(*prefix, num_g128)}, got {sc.shape}")
    if np.any(h > np.uint32(1)) or np.any(m >= np.uint32(32)) or np.any(a >= np.uint32(65536)):
        raise ValueError("Metadata values out of range (h in 0..1, m in 0..31, a in 0..65535)")
    if not bool(np.all(np.isfinite(sc))):
        raise ValueError("Non-finite scale passed to pack_l5_d8_g128_np")
    if bool(np.any(sc < np.float16(0.0))):
        raise ValueError(
            "Negative scale passed to pack_l5_d8_g128_np (sign bit is reserved for subgain_coarse)"
        )

    if subgain4_q is None:
        q_u = np.zeros((*prefix, num_g128, 3), dtype=np.uint32)
    else:
        q_i = np.asarray(subgain4_q, dtype=np.int32)
        if q_i.shape != (*prefix, num_g128, 3):
            raise ValueError(f"Expected subgain4_q shape {(*prefix, num_g128, 3)}, got {q_i.shape}")
        if bool(np.any((q_i < -8) | (q_i > 7))):
            raise ValueError("subgain4_q out of signed 4-bit range [-8, 7]")
        q_u = (q_i & np.int32(0xF)).astype(np.uint32)

    if subgain_coarse is None:
        c_u = np.zeros((*prefix, num_g128), dtype=np.uint32)
    else:
        c_i = np.asarray(subgain_coarse, dtype=np.int32)
        if c_i.shape != (*prefix, num_g128):
            raise ValueError(f"Expected subgain_coarse shape {(*prefix, num_g128)}, got {c_i.shape}")
        if bool(np.any((c_i < 0) | (c_i > 1))):
            raise ValueError("subgain_coarse values must be in {0, 1}")
        c_u = c_i.astype(np.uint32)

    if validate_l5:
        tabs = l5_fused_constant_tables()
        rm_lo, rm_hi, u_tab = tabs["rm_lo"], tabs["rm_hi"], tabs["u_tab"]
        p_mask = np.uint32(int(tabs["p_mask"]))
        c_masks = rm_lo[a & np.uint32(0xFF)] ^ rm_hi[(a >> np.uint32(8)) & np.uint32(0xFF)]
        u_m = u_tab[m]
        t_par = ((p_mask >> m) & np.uint32(1)) ^ _bitmask_parity_u32(c_masks & u_m).astype(np.uint32)
        cur_par = (np.sum(z & 1, axis=-1) & 1).astype(np.uint32)
        if not bool(np.all(cur_par == t_par)):
            raise ValueError("Parity mismatch: non-L_5 vector passed to pack_l5_d8_g128_np")

    z_g = z.reshape(*prefix, num_g128, 4, L5_DIM)
    h_g = h.reshape(*prefix, num_g128, 4)
    m_g = m.reshape(*prefix, num_g128, 4)
    a_g = a.reshape(*prefix, num_g128, 4)

    sc_u15 = sc.view(np.uint16).astype(np.uint32) & np.uint32(0x7FFF)
    z0_lsb31 = np.sum(
        ((z_g[..., :31] & 1).astype(np.uint32)) << _IDX31_U32, axis=-1, dtype=np.uint32
    )
    w_z0 = [z0_lsb31[..., k] | (h_g[..., k] << np.uint32(31)) for k in range(4)]
    z1_all, s_all, flip_all = encode_d8_shaping_fields_np(z_g, bpw=b_val)
    w_s = [s_all[..., k] for k in range(4)]

    w_a01 = (a_g[..., 0] & np.uint32(0xFFFF)) | ((a_g[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))
    w_a23 = (a_g[..., 2] & np.uint32(0xFFFF)) | ((a_g[..., 3] & np.uint32(0xFFFF)) << np.uint32(16))
    w_mq = (
        (m_g[..., 0] & np.uint32(31))
        | ((m_g[..., 1] & np.uint32(31)) << np.uint32(5))
        | ((m_g[..., 2] & np.uint32(31)) << np.uint32(10))
        | ((m_g[..., 3] & np.uint32(31)) << np.uint32(15))
        | ((q_u[..., 0] & np.uint32(15)) << np.uint32(20))
        | ((q_u[..., 1] & np.uint32(15)) << np.uint32(24))
        | ((q_u[..., 2] & np.uint32(15)) << np.uint32(28))
    )
    f_u = flip_all.astype(np.uint32)
    w_scf = (
        sc_u15
        | ((c_u & np.uint32(1)) << np.uint32(15))
        | ((f_u[..., 0] & np.uint32(15)) << np.uint32(16))
        | ((f_u[..., 1] & np.uint32(15)) << np.uint32(20))
        | ((f_u[..., 2] & np.uint32(15)) << np.uint32(24))
        | ((f_u[..., 3] & np.uint32(15)) << np.uint32(28))
    )

    if b_val == 3:
        word_list = [
            w_z0[0], w_z0[1], w_s[0], w_s[1], w_a01, w_scf,
            w_z0[2], w_z0[3], w_s[2], w_s[3], w_a23, w_mq,
        ]
    else:
        assert z1_all is not None
        w_z1 = [z1_all[..., k] for k in range(4)]
        word_list = [
            w_z0[0], w_z0[1], w_z1[0], w_z1[1], w_s[0], w_s[1], w_a01, w_scf,
            w_z0[2], w_z0[3], w_z1[2], w_z1[3], w_s[2], w_s[3], w_a23, w_mq,
        ]

    wpg = L5_D8_WORDS_PER_G128[b_val]
    words = np.stack(word_list, axis=-1)
    return np.ascontiguousarray(words.reshape(*prefix, num_g128 * wpg), dtype=np.uint32)


def extract_l5_d8_subgain_coarse(packed_u32: np.ndarray, *, bpw: int = 4) -> np.ndarray:
    """Extract per-g128 1-bit fine/coarse sub-gain mode toggle (``w_scf[15]``)."""
    b_val = _validate_bpw(bpw)
    wpg = L5_D8_WORDS_PER_G128[b_val]
    scf_idx = L5_D8_SCF_WORD_INDEX[b_val]
    w = np.asarray(packed_u32, dtype=np.uint32)
    if w.ndim < 1 or w.shape[-1] % wpg != 0:
        raise ValueError(f"Last dim {w.shape[-1] if w.ndim else 0} not divisible by {wpg} for bpw={b_val}")
    prefix = w.shape[:-1]
    num_g128 = w.shape[-1] // wpg
    wg = w.reshape(*prefix, num_g128, wpg)
    return ((wg[..., scf_idx] >> np.uint32(15)) & np.uint32(1)).astype(np.uint8)


def unpack_l5_d8_g128_np(
    packed_u32: np.ndarray,
    *,
    bpw: int = 4,
    decoder: str = "bitparallel",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact algebraic inverse of ``pack_l5_d8_g128_np``."""
    b_val = _validate_bpw(bpw)
    if decoder not in ("bitparallel", "reference"):
        raise ValueError(f"Expected decoder in ('bitparallel', 'reference'), got {decoder!r}")
    wpg = L5_D8_WORDS_PER_G128[b_val]
    w = np.asarray(packed_u32, dtype=np.uint32)
    if w.ndim < 1 or w.shape[-1] % wpg != 0:
        raise ValueError(f"Last dim {w.shape[-1] if w.ndim else 0} not divisible by {wpg} for bpw={b_val}")
    prefix = w.shape[:-1]
    num_g128 = w.shape[-1] // wpg
    wg = w.reshape(*prefix, num_g128, wpg)

    if b_val == 3:
        w_z0 = [wg[..., 0], wg[..., 1], wg[..., 6], wg[..., 7]]
        w_z1: list[np.ndarray | None] = [None, None, None, None]
        w_s = [wg[..., 2], wg[..., 3], wg[..., 8], wg[..., 9]]
        w_a01, w_scf = wg[..., 4], wg[..., 5]
        w_a23, w_mq = wg[..., 10], wg[..., 11]
    else:
        w_z0 = [wg[..., 0], wg[..., 1], wg[..., 8], wg[..., 9]]
        w_z1 = [wg[..., 2], wg[..., 3], wg[..., 10], wg[..., 11]]
        w_s = [wg[..., 4], wg[..., 5], wg[..., 12], wg[..., 13]]
        w_a01, w_scf = wg[..., 6], wg[..., 7]
        w_a23, w_mq = wg[..., 14], wg[..., 15]

    hs = [((wk >> np.uint32(31)) & np.uint32(1)) for wk in w_z0]
    z31s = [(wk & np.uint32(0x7FFFFFFF)) for wk in w_z0]
    as_ = [
        w_a01 & np.uint32(0xFFFF),
        (w_a01 >> np.uint32(16)) & np.uint32(0xFFFF),
        w_a23 & np.uint32(0xFFFF),
        (w_a23 >> np.uint32(16)) & np.uint32(0xFFFF),
    ]
    ms = [
        w_mq & np.uint32(31),
        (w_mq >> np.uint32(5)) & np.uint32(31),
        (w_mq >> np.uint32(10)) & np.uint32(31),
        (w_mq >> np.uint32(15)) & np.uint32(31),
    ]
    qs_u = np.stack(
        [
            (w_mq >> np.uint32(20)) & np.uint32(15),
            (w_mq >> np.uint32(24)) & np.uint32(15),
            (w_mq >> np.uint32(28)) & np.uint32(15),
        ],
        axis=-1,
    )
    q_signed = np.where(qs_u < 8, qs_u.astype(np.int32), qs_u.astype(np.int32) - 16).astype(np.int8)
    scales_f16 = (w_scf & np.uint32(0x7FFF)).astype(np.uint16).view(np.float16)
    subgain_coarse = ((w_scf >> np.uint32(15)) & np.uint32(1)).astype(np.uint8)
    flips = [
        (w_scf >> np.uint32(16)) & np.uint32(15),
        (w_scf >> np.uint32(20)) & np.uint32(15),
        (w_scf >> np.uint32(24)) & np.uint32(15),
        (w_scf >> np.uint32(28)) & np.uint32(15),
    ]

    tabs = l5_fused_constant_tables()
    rm_lo, rm_hi, u_tab = tabs["rm_lo"], tabs["rm_hi"], tabs["u_tab"]
    p_mask = np.uint32(int(tabs["p_mask"]))

    v_list: list[np.ndarray] = []
    dec_fn = decode_d8_bitparallel_np if decoder == "bitparallel" else decode_d8_reference_from_fields_np
    for k in range(4):
        ck = rm_lo[as_[k] & np.uint32(0xFF)] ^ rm_hi[(as_[k] >> np.uint32(8)) & np.uint32(0xFF)]
        uk = u_tab[ms[k]]
        bk = ck ^ uk
        tpar = ((p_mask >> ms[k]) & np.uint32(1)) ^ _bitmask_parity_u32(ck & uk).astype(np.uint32)
        z31_bit = tpar ^ _bitmask_parity_u32(z31s[k]).astype(np.uint32)
        z0k = z31s[k] | (z31_bit << np.uint32(31))
        vk = dec_fn(hs[k], bk, z0k, w_s[k], flips[k], bpw=b_val, z1_mask=w_z1[k])
        v_list.append(vk)

    num_vecs = num_g128 * 4
    v_all = np.stack(v_list, axis=-2).reshape(*prefix, num_vecs, L5_DIM)
    h_all = np.stack(hs, axis=-1).reshape(*prefix, num_vecs).astype(np.uint8)
    m_all = np.stack(ms, axis=-1).reshape(*prefix, num_vecs).astype(np.uint8)
    a_all = np.stack(as_, axis=-1).reshape(*prefix, num_vecs).astype(np.uint16)
    return v_all, h_all, m_all, a_all, scales_f16, q_signed, subgain_coarse


def dequantize_l5_d8_g128_np(
    packed_u32: np.ndarray,
    *,
    bpw: int = 4,
    fwht_block: int = 0,
    decoder: str = "bitparallel",
) -> np.ndarray:
    """Exact IEEE-754 FP32 wire dequantizer matching Metal bit-for-bit."""
    b_val = _validate_bpw(bpw)
    if fwht_block not in (0, 32, 64, 128):
        raise ValueError(f"Expected fwht_block in {{0, 32, 64, 128}}, got {fwht_block!r}")
    v_int, _, _, _, scales_f16, q_signed, subgain_coarse = unpack_l5_d8_g128_np(
        packed_u32, bpw=b_val, decoder=decoder
    )
    prefix = scales_f16.shape[:-1]
    num_g128 = scales_f16.shape[-1]
    v_g = v_int.reshape(*prefix, num_g128, 4, L5_DIM).astype(np.float32)

    sc0 = scales_f16.astype(np.float32)
    lut_base = subgain_coarse.astype(np.uint32) << np.uint32(4)
    q_u = (q_signed.astype(np.int32) & 0xF).astype(np.uint32)

    out = np.empty((*prefix, num_g128, 4, L5_DIM), dtype=np.float32)
    out[..., 0, :] = v_g[..., 0, :] * sc0[..., None]
    for k in range(3):
        sc_k = sc0 * L5_D8_SUBGAIN4_LUT[lut_base | q_u[..., k]]
        out[..., k + 1, :] = v_g[..., k + 1, :] * sc_k[..., None]

    res = out.reshape(*prefix, num_g128 * L5_D8_GROUP_SIZE)
    if fwht_block != 0:
        res = _apply_fwht_np(res, fwht_block).astype(np.float32)
    return np.ascontiguousarray(res, dtype=np.float32)


def _fit_g128_subgain_mode(
    wg: np.ndarray,
    y4: np.ndarray,
    s4: np.ndarray,
    wy: np.ndarray,
    yy: np.ndarray,
    *,
    coarse: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g_tot = wg.shape[0]
    step_val = L5_D8_SUBGAIN4_COARSE_STEP if coarse else L5_D8_SUBGAIN4_FINE_STEP
    lut_f32 = L5_D8_SUBGAIN4_LUT[16:32] if coarse else L5_D8_SUBGAIN4_LUT[0:16]
    lut_f64 = lut_f32.astype(np.float64)

    s0_pos = s4[:, 0] > 1e-12
    other_pos = s4[:, 1:4] > 1e-12
    other_cnt = np.sum(other_pos, axis=1)
    log_sum = np.sum(np.where(other_pos, np.log2(np.maximum(s4[:, 1:4], 1e-30)), 0.0), axis=1)
    geo_other = np.where(other_cnt > 0, np.power(2.0, log_sum / np.maximum(other_cnt, 1)), 1e-12)
    s0_ref = np.maximum(np.where(s0_pos, s4[:, 0], geo_other), 1e-30)

    q_u = np.zeros((g_tot, 4), dtype=np.int32)
    ratios = np.ones((g_tot, 4), dtype=np.float64)
    for j in (1, 2, 3):
        log2_r = np.log2(np.maximum(s4[:, j], 1e-30) / s0_ref)
        q_s = np.clip(np.rint(log2_r / step_val), -8.0, 7.0).astype(np.int32)
        q_u[:, j] = q_s & 0xF
        ratios[:, j] = lut_f64[q_u[:, j]]

    for _ in range(2):
        num = np.sum(wy * ratios, axis=1)
        den = np.sum(yy * (ratios * ratios), axis=1)
        s0_h = np.clip(
            np.where(den > 1e-30, num / np.maximum(den, 1e-30), 0.0), 0.0, 65504.0
        ).astype(np.float16)
        s0_f32 = s0_h.astype(np.float32)
        for j in (1, 2, 3):
            cand_s = (s0_f32[:, None] * lut_f32[None, :]).astype(np.float64)
            err_j = -2.0 * cand_s * wy[:, j : j + 1] + (cand_s * cand_s) * yy[:, j : j + 1]
            best_u = np.argmin(err_j, axis=1).astype(np.int32)
            q_u[:, j] = best_u
            ratios[:, j] = lut_f64[best_u]

    num = np.sum(wy * ratios, axis=1)
    den = np.sum(yy * (ratios * ratios), axis=1)
    s0_h = np.clip(
        np.where(den > 1e-30, num / np.maximum(den, 1e-30), 0.0), 0.0, 65504.0
    ).astype(np.float16)
    s0_f32 = s0_h.astype(np.float32)

    y4_f32 = y4.astype(np.float32)
    hat = np.empty((g_tot, 4, L5_DIM), dtype=np.float32)
    hat[:, 0, :] = y4_f32[:, 0, :] * s0_f32[:, None]
    for j in (1, 2, 3):
        sc_j = s0_f32 * lut_f32[q_u[:, j]]
        hat[:, j, :] = y4_f32[:, j, :] * sc_j[:, None]

    diff = wg - hat.astype(np.float64)
    err = np.sum(diff * diff, axis=(1, 2))
    q_signed = np.where(q_u[:, 1:4] < 8, q_u[:, 1:4], q_u[:, 1:4] - 16).astype(np.int8)
    return hat, err, s0_h, q_signed


def quantize_l5_d8_g128_np(
    w: np.ndarray,
    *,
    bpw: int = 4,
    fwht_block: int = 0,
    mode: str = "fast",
    enable_coarse_bit: bool = True,
    schedule: tuple[tuple[float, float], ...] | None = None,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Pure-CPU radial-clamped quantizer emitting bit-exact Half-Major v2 ``uint32``."""
    b_val = _validate_bpw(bpw)
    if fwht_block not in (0, 32, 64, 128):
        raise ValueError(f"Expected fwht_block in {{0, 32, 64, 128}}, got {fwht_block!r}")

    w_f64 = np.asarray(w, dtype=np.float64)
    if w_f64.ndim < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_f64.shape}")
    orig_shape = w_f64.shape
    k_dim = int(orig_shape[-1])
    if k_dim % L5_D8_GROUP_SIZE != 0:
        raise ValueError(
            f"K={k_dim} must be divisible by {L5_D8_GROUP_SIZE} for {l5_d8_codec_for_bpw(b_val)} "
            f"(fall back to {L5_BOX_CODEC_G64} when K % 128 != 0)"
        )
    if fwht_block > 0 and k_dim % fwht_block != 0:
        raise ValueError(f"K={k_dim} must be divisible by fwht_block={fwht_block}")

    w_proc = _apply_fwht_np(w_f64, fwht_block)
    row_prefix = orig_shape[:-1]
    num_g128 = k_dim // L5_D8_GROUP_SIZE
    num_vecs = num_g128 * 4
    wpg = L5_D8_WORDS_PER_G128[b_val]
    n_rows = int(math.prod(row_prefix))
    g_tot = n_rows * num_g128
    if g_tot == 0:
        empty = np.zeros((*row_prefix, num_g128 * wpg), dtype=np.uint32)
        return (empty, {"wrap_rate": 0.0, "coarse_frac": 0.0}) if return_stats else empty

    eff_sched = (
        schedule
        if schedule is not None
        else (DEFAULT_L5_D8_SCHEDULE_4BPW if b_val == 4 else DEFAULT_L5_D8_SCHEDULE_3BPW)
    )

    wg = w_proc.reshape(g_tot, 4, L5_DIM)
    wv = wg.reshape(g_tot * 4, L5_DIM)
    v_tot = wv.shape[0]

    v_rms = np.sqrt(np.mean(wv * wv, axis=1, keepdims=True))
    wn = np.where(v_rms > 0.0, wv / np.maximum(v_rms, 1e-38), 0.0)
    g_wn = d8_minkowski_gauge_32d(wn, bpw=b_val)

    tabs = l5_fused_constant_tables()
    rm_lo, rm_hi, u_tab = tabs["rm_lo"], tabs["rm_hi"], tabs["u_tab"]
    sh32 = _IDX32_U32[None, :]

    best_err = np.full((v_tot,), np.inf, dtype=np.float64)
    best_v = np.zeros((v_tot, L5_DIM), dtype=np.int64)
    best_z = np.zeros((v_tot, L5_DIM), dtype=np.int64)
    best_h = np.zeros((v_tot,), dtype=np.uint8)
    best_m = np.zeros((v_tot,), dtype=np.uint8)
    best_a = np.zeros((v_tot,), dtype=np.uint16)
    best_s = np.zeros((v_tot,), dtype=np.float64)
    best_wrapped = np.zeros((v_tot,), dtype=bool)

    for alpha, cap in eff_sched:
        eff_alpha = np.minimum(float(alpha), float(cap) / np.maximum(g_wn, 1e-12))
        scaled = wn * eff_alpha[:, None]
        p_f64, h_bit, m_idx, a_msg = nearest_l5(scaled, k_level=5, mode=mode)
        p_int = np.rint(p_f64).astype(np.int64)

        c_masks = rm_lo[a_msg & 0xFF] ^ rm_hi[(a_msg >> 8) & 0xFF]
        b_masks = c_masks ^ u_tab[m_idx]
        b_bits = ((b_masks[:, None] >> sh32) & np.uint32(1)).astype(np.int64)
        z_int = (p_int - h_bit.astype(np.int64)[:, None] - 2 * b_bits) >> 2
        z0_masks = np.sum(((z_int & 1).astype(np.uint32)) << sh32, axis=-1, dtype=np.uint32)
        z1_masks, s_masks, flip4 = encode_d8_shaping_fields_np(z_int, bpw=b_val)

        v_dec = decode_d8_bitparallel_np(
            h_bit, b_masks, z0_masks, s_masks, flip4, bpw=b_val, z1_mask=z1_masks
        )
        vf = v_dec.astype(np.float64)
        den = np.sum(vf * vf, axis=1)
        s_opt = np.where(den > 1e-12, np.sum(wv * vf, axis=1) / np.maximum(den, 1e-12), 0.0)
        s_f16 = np.clip(s_opt, 0.0, 65504.0).astype(np.float16).astype(np.float64)
        err = np.sum((wv - vf * s_f16[:, None]) ** 2, axis=1)
        wrapped = np.any(v_dec != p_int, axis=1)

        imp = err < best_err
        if np.any(imp):
            best_err = np.where(imp, err, best_err)
            best_v[imp] = v_dec[imp]
            best_z[imp] = z_int[imp]
            best_h[imp] = h_bit[imp]
            best_m[imp] = m_idx[imp]
            best_a[imp] = a_msg[imp]
            best_s[imp] = np.maximum(s_opt[imp], 0.0)
            best_wrapped[imp] = wrapped[imp]

    y4 = best_v.reshape(g_tot, 4, L5_DIM).astype(np.float64)
    s4 = best_s.reshape(g_tot, 4)
    wy = np.sum(wg * y4, axis=2)
    yy = np.sum(y4 * y4, axis=2)

    _, err_fine, s0_fine, q_fine = _fit_g128_subgain_mode(wg, y4, s4, wy, yy, coarse=0)
    if enable_coarse_bit:
        _, err_coarse, s0_coarse, q_coarse = _fit_g128_subgain_mode(wg, y4, s4, wy, yy, coarse=1)
        use_coarse = err_coarse < err_fine
        s0_fin = np.where(use_coarse, s0_coarse, s0_fine)
        q_fin = np.where(use_coarse[:, None], q_coarse, q_fine)
        coarse_bits = use_coarse.astype(np.uint8)
    else:
        s0_fin = s0_fine
        q_fin = q_fine
        coarse_bits = np.zeros((g_tot,), dtype=np.uint8)

    packed = pack_l5_d8_g128_np(
        best_z.reshape(*row_prefix, num_vecs, L5_DIM),
        best_h.reshape(*row_prefix, num_vecs),
        best_m.reshape(*row_prefix, num_vecs),
        best_a.reshape(*row_prefix, num_vecs),
        s0_fin.reshape(*row_prefix, num_g128),
        q_fin.reshape(*row_prefix, num_g128, 3),
        coarse_bits.reshape(*row_prefix, num_g128),
        bpw=b_val,
        validate_l5=True,
    )
    if not return_stats:
        return packed
    return packed, {
        "bpw": float(b_val),
        "bytes_per_128w": int(L5_D8_BYTES_PER_G128[b_val]),
        "wrap_rate": float(np.mean(best_wrapped)),
        "coarse_frac": float(np.mean(coarse_bits)),
        "n_g128_groups": int(g_tot),
    }


# ---------------------------------------------------------------------------
# 3. MLX / Metal Kernels (Zero-Spill Integer-LUT M=1 QMV + Exact FP32 + MMA)
# ---------------------------------------------------------------------------


def _require_mlx() -> None:
    if not _HAS_MLX:
        raise ImportError("fast_shared.l5_d8 MLX/Metal runtime requires the 'mlx' package.")


_METAL_AVAILABLE: bool = bool(mx.metal.is_available()) if _HAS_MLX else False


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    if not val:
        return False
    return val.strip().lower() in ("1", "true", "yes", "on")


def _metal_active() -> bool:
    if _cpu_only_env():
        return False
    return _METAL_AVAILABLE and (mx.default_device() == mx.gpu)


def _fmt_u32_array(arr: np.ndarray, per_line: int = 8) -> str:
    vals = [f"0x{int(v):08x}u" for v in arr.reshape(-1)]
    return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))


def _fmt_f32_array(arr: np.ndarray, per_line: int = 8) -> str:
    vals = [f"{float(v):.9e}f" for v in arr.reshape(-1)]
    return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))


def _d8_const_tables_msl() -> str:
    tabs = l5_fused_constant_tables()
    rm_lo_s = _fmt_u32_array(tabs["rm_lo"])  # type: ignore[arg-type]
    rm_hi_s = _fmt_u32_array(tabs["rm_hi"])  # type: ignore[arg-type]
    u_tab_s = _fmt_u32_array(tabs["u_tab"])  # type: ignore[arg-type]
    sub4_s = _fmt_f32_array(L5_D8_SUBGAIN4_LUT)
    p_mask_hex = f"0x{int(tabs['p_mask']):08x}u"  # type: ignore[arg-type]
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

constant float SUBGAIN4_LUT[32] = {{
    {sub4_s}
}};

constant uint L5_P_MASK = {p_mask_hex};

inline void recover_l5_const(
    uint a,
    uint m,
    uint z_lsb_31,
    thread uint& b_mask_out,
    thread uint& z_lsb_out
) {{
    uint c_mask = RM_LO[a & 0xFFu] ^ RM_HI[(a >> 8u) & 0xFFu];
    uint u_m = U_TAB[m];
    b_mask_out = c_mask ^ u_m;
    uint z31 = (popcount(z_lsb_31) ^ popcount(c_mask & u_m) ^ (L5_P_MASK >> m)) & 1u;
    z_lsb_out = z_lsb_31 | (z31 << 31u);
}}
"""


def _d8_load_helpers_msl() -> str:
    """Overloaded device + constant address-space helpers (safe for <= 4 KiB MLX buffers)."""
    return """
inline float4 load_x4(const device half* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 load_x4(const constant half* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 load_x4(const device bfloat16_t* p) {
    uint2 raw = *reinterpret_cast<const device uint2*>(p);
    return float4(
        as_type<float>(raw.x << 16u),
        as_type<float>(raw.x & 0xFFFF0000u),
        as_type<float>(raw.y << 16u),
        as_type<float>(raw.y & 0xFFFF0000u)
    );
}
inline float4 load_x4(const constant bfloat16_t* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 load_x4(const device float* p) {
    return *reinterpret_cast<const device float4*>(p);
}
inline float4 load_x4(const constant float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}
inline uint2 d8_load_u2(const device uint* p) {
    return *reinterpret_cast<const device uint2*>(p);
}
inline uint2 d8_load_u2(const constant uint* p) {
    return uint2(p[0], p[1]);
}
inline uint4 d8_load_u4(const device uint* p) {
    return *reinterpret_cast<const device uint4*>(p);
}
inline uint4 d8_load_u4(const constant uint* p) {
    return uint4(p[0], p[1], p[2], p[3]);
}
"""


_LUT_QMV_HEADER_CACHE: str | None = None
_F32_QMV_HEADER_CACHE: str | None = None
_MMA_HEADER_CACHE: str | None = None
_NAX_HEADER_CACHE: str | None = None
_ENC_HEADER_CACHE: str | None = None
_LUT_QMV_KERNELS: dict[tuple[int, bool], Any] = {}
_MT_LUT_KERNELS: dict[tuple[int, int], Any] = {}
_F32_QMV_KERNELS: dict[int, Any] = {}
_MMA_KERNELS: dict[tuple[int, int, str], Any] = {}
_NAX_TILE_KERNELS: dict[tuple[Any, ...], Any] = {}
_ENC_KERNELS: dict[tuple[Any, ...], Any] = {}
_SCHED_CACHE: dict[tuple[tuple[float, float], ...], Any] = {}
_PARAMS_CACHE: dict[tuple[int, ...], Any] = {}


def _get_u32_params(*vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
        if len(_PARAMS_CACHE) < 512:
            _PARAMS_CACHE[key] = arr
    return arr


def _build_lut_qmv_header() -> str:
    global _LUT_QMV_HEADER_CACHE
    if _LUT_QMV_HEADER_CACHE is not None:
        return _LUT_QMV_HEADER_CACHE
    _LUT_QMV_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;
{_d8_const_tables_msl()}
{_d8_load_helpers_msl()}

// Bitwise IEEE-754 NaN detector (immune to Metal fast-math `isnan`/`fmaxnm` NaN drops).
inline uint d8_is_nan4(float4 xv) {{
    return (((as_type<uint>(xv.x) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.y) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.z) & 0x7FFFFFFFu) > 0x7F800000u) ||
            ((as_type<uint>(xv.w) & 0x7FFFFFFFu) > 0x7F800000u)) ? 1u : 0u;
}}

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

inline int dot_mask_lut16_i16_int(uint mask, const threadgroup short* t) {{
    int s0 = int(t[  0u + ((mask      ) & 0xFu)]) + int(t[ 16u + ((mask >>  4u) & 0xFu)]);
    int s1 = int(t[ 32u + ((mask >>  8u) & 0xFu)]) + int(t[ 48u + ((mask >> 12u) & 0xFu)]);
    int s2 = int(t[ 64u + ((mask >> 16u) & 0xFu)]) + int(t[ 80u + ((mask >> 20u) & 0xFu)]);
    int s3 = int(t[ 96u + ((mask >> 24u) & 0xFu)]) + int(t[112u + ((mask >> 28u)       )]);
    return (s0 + s1) + (s2 + s3);
}}

inline int2 dot_mask_lut16_i16_int2(uint mask, const threadgroup short2* t) {{
    int2 acc = int2(t[  0u + ((mask      ) & 0xFu)]) + int2(t[ 16u + ((mask >>  4u) & 0xFu)]);
    acc     += int2(t[ 32u + ((mask >>  8u) & 0xFu)]) + int2(t[ 48u + ((mask >> 12u) & 0xFu)]);
    acc     += int2(t[ 64u + ((mask >> 16u) & 0xFu)]) + int2(t[ 80u + ((mask >> 20u) & 0xFu)]);
    acc     += int2(t[ 96u + ((mask >> 24u) & 0xFu)]) + int2(t[112u + ((mask >> 28u)       )]);
    return acc;
}}

inline int3 dot_mask_lut16_i16_int3(uint mask, const threadgroup short4* t) {{
    int3 acc = int3(t[  0u + ((mask      ) & 0xFu)].xyz) + int3(t[ 16u + ((mask >>  4u) & 0xFu)].xyz);
    acc     += int3(t[ 32u + ((mask >>  8u) & 0xFu)].xyz) + int3(t[ 48u + ((mask >> 12u) & 0xFu)].xyz);
    acc     += int3(t[ 64u + ((mask >> 16u) & 0xFu)].xyz) + int3(t[ 80u + ((mask >> 20u) & 0xFu)].xyz);
    acc     += int3(t[ 96u + ((mask >> 24u) & 0xFu)].xyz) + int3(t[112u + ((mask >> 28u)       )].xyz);
    return acc;
}}

inline int4 dot_mask_lut16_i16_int4(uint mask, const threadgroup short4* t) {{
    int4 acc = int4(t[  0u + ((mask      ) & 0xFu)]) + int4(t[ 16u + ((mask >>  4u) & 0xFu)]);
    acc     += int4(t[ 32u + ((mask >>  8u) & 0xFu)]) + int4(t[ 48u + ((mask >> 12u) & 0xFu)]);
    acc     += int4(t[ 64u + ((mask >> 16u) & 0xFu)]) + int4(t[ 80u + ((mask >> 20u) & 0xFu)]);
    acc     += int4(t[ 96u + ((mask >> 24u) & 0xFu)]) + int4(t[112u + ((mask >> 28u)       )]);
    return acc;
}}

// Zero-ctz one-hot tg_lut D_8 flip correction (4bpw: Q_{{32 D_8}}^4)
inline int dot_d8_32d_4bpw_lut(
    uint w_z0, uint w_z1, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short* t, int xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int dv_i = (h_bit ? xsum_i : 0)
             + dot_mask_lut16_i16_int(b_mask,  t) * 2
             + dot_mask_lut16_i16_int(z0_mask, t) * 4
             + dot_mask_lut16_i16_int(w_z1,    t) * 8
             - dot_mask_lut16_i16_int(w_s,     t) * 16;

    if (flip4 != 0u) {{
        uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb   = hm | b_mask;
        uint hbz0 = hb | z0_mask;
        uint A4   = w_s & ~(hbz0 | w_z1);
        uint A3   = w_z1 ^ (w_s & hbz0);
        uint A2   = z0_mask ^ (w_s & hb);
        uint A1   = b_mask ^ (w_s & hm);
        int dflip = 0;
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a4 = (A4 >> sh) & 0xFFu;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a3 != 0u) ? a3 : 0xFFu;
                uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a4 != 0u) ? a4 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int qj = int(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 32;
    }}
    return dv_i;
}}

// Zero-ctz one-hot tg_lut D_8 flip correction (3bpw: Q_{{16 D_8}}^4)
inline int dot_d8_32d_3bpw_lut(
    uint w_z0, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short* t, int xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int dv_i = (h_bit ? xsum_i : 0)
             + dot_mask_lut16_i16_int(b_mask,  t) * 2
             + dot_mask_lut16_i16_int(z0_mask, t) * 4
             - dot_mask_lut16_i16_int(w_s,     t) * 8;

    if (flip4 != 0u) {{
        uint hm = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb = hm | b_mask;
        uint A3 = w_s & ~(hb | z0_mask);
        uint A2 = z0_mask ^ (w_s & hb);
        uint A1 = b_mask ^ (w_s & hm);
        int dflip = 0;
        #pragma unroll
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a2 != 0u) ? a2 : 0xFFu;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a3 != 0u) ? a3 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int qj = int(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 16;
    }}
    return dv_i;
}}

// Token-interleaved MT-LUT 4bpw / 3bpw helpers (`bm in {{2, 3, 4}}`, zero-ctz one-hot flip)
inline int2 dot_d8_32d_4bpw_lut_int2(
    uint w_z0, uint w_z1, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short2* t, int2 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int2 dv_i = (h_bit ? xsum_i : int2(0));
    dv_i += dot_mask_lut16_i16_int2(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int2(z0_mask, t) * 4;
    dv_i += dot_mask_lut16_i16_int2(w_z1,    t) * 8;
    dv_i -= dot_mask_lut16_i16_int2(w_s,     t) * 16;

    if (flip4 != 0u) {{
        uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb   = hm | b_mask;
        uint hbz0 = hb | z0_mask;
        uint A4   = w_s & ~(hbz0 | w_z1);
        uint A3   = w_z1 ^ (w_s & hbz0);
        uint A2   = z0_mask ^ (w_s & hb);
        uint A1   = b_mask ^ (w_s & hm);
        int2 dflip = int2(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a4 = (A4 >> sh) & 0xFFu;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a3 != 0u) ? a3 : 0xFFu;
                uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a4 != 0u) ? a4 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int2 qj = int2(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 32;
    }}
    return dv_i;
}}

inline int3 dot_d8_32d_4bpw_lut_int3(
    uint w_z0, uint w_z1, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short4* t, int3 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int3 dv_i = (h_bit ? xsum_i : int3(0));
    dv_i += dot_mask_lut16_i16_int3(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int3(z0_mask, t) * 4;
    dv_i += dot_mask_lut16_i16_int3(w_z1,    t) * 8;
    dv_i -= dot_mask_lut16_i16_int3(w_s,     t) * 16;

    if (flip4 != 0u) {{
        uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb   = hm | b_mask;
        uint hbz0 = hb | z0_mask;
        uint A4   = w_s & ~(hbz0 | w_z1);
        uint A3   = w_z1 ^ (w_s & hbz0);
        uint A2   = z0_mask ^ (w_s & hb);
        uint A1   = b_mask ^ (w_s & hm);
        int3 dflip = int3(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a4 = (A4 >> sh) & 0xFFu;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a3 != 0u) ? a3 : 0xFFu;
                uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a4 != 0u) ? a4 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int3 qj = int3(t[idx].xyz);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 32;
    }}
    return dv_i;
}}

inline int4 dot_d8_32d_4bpw_lut_int4(
    uint w_z0, uint w_z1, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short4* t, int4 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int4 dv_i = (h_bit ? xsum_i : int4(0));
    dv_i += dot_mask_lut16_i16_int4(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int4(z0_mask, t) * 4;
    dv_i += dot_mask_lut16_i16_int4(w_z1,    t) * 8;
    dv_i -= dot_mask_lut16_i16_int4(w_s,     t) * 16;

    if (flip4 != 0u) {{
        uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb   = hm | b_mask;
        uint hbz0 = hb | z0_mask;
        uint A4   = w_s & ~(hbz0 | w_z1);
        uint A3   = w_z1 ^ (w_s & hbz0);
        uint A2   = z0_mask ^ (w_s & hb);
        uint A1   = b_mask ^ (w_s & hm);
        int4 dflip = int4(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a4 = (A4 >> sh) & 0xFFu;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a3 != 0u) ? a3 : 0xFFu;
                uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a4 != 0u) ? a4 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int4 qj = int4(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 32;
    }}
    return dv_i;
}}

inline int2 dot_d8_32d_3bpw_lut_int2(
    uint w_z0, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short2* t, int2 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int2 dv_i = (h_bit ? xsum_i : int2(0));
    dv_i += dot_mask_lut16_i16_int2(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int2(z0_mask, t) * 4;
    dv_i -= dot_mask_lut16_i16_int2(w_s,     t) * 8;

    if (flip4 != 0u) {{
        uint hm = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb = hm | b_mask;
        uint A3 = w_s & ~(hb | z0_mask);
        uint A2 = z0_mask ^ (w_s & hb);
        uint A1 = b_mask ^ (w_s & hm);
        int2 dflip = int2(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a2 != 0u) ? a2 : 0xFFu;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a3 != 0u) ? a3 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int2 qj = int2(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 16;
    }}
    return dv_i;
}}

inline int3 dot_d8_32d_3bpw_lut_int3(
    uint w_z0, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short4* t, int3 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int3 dv_i = (h_bit ? xsum_i : int3(0));
    dv_i += dot_mask_lut16_i16_int3(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int3(z0_mask, t) * 4;
    dv_i -= dot_mask_lut16_i16_int3(w_s,     t) * 8;

    if (flip4 != 0u) {{
        uint hm = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb = hm | b_mask;
        uint A3 = w_s & ~(hb | z0_mask);
        uint A2 = z0_mask ^ (w_s & hb);
        uint A1 = b_mask ^ (w_s & hm);
        int3 dflip = int3(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a2 != 0u) ? a2 : 0xFFu;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a3 != 0u) ? a3 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int3 qj = int3(t[idx].xyz);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 16;
    }}
    return dv_i;
}}

inline int4 dot_d8_32d_3bpw_lut_int4(
    uint w_z0, uint w_s, uint a_msg, uint m_idx, uint flip4,
    const threadgroup short4* t, int4 xsum_i
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    int4 dv_i = (h_bit ? xsum_i : int4(0));
    dv_i += dot_mask_lut16_i16_int4(b_mask,  t) * 2;
    dv_i += dot_mask_lut16_i16_int4(z0_mask, t) * 4;
    dv_i -= dot_mask_lut16_i16_int4(w_s,     t) * 8;

    if (flip4 != 0u) {{
        uint hm = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb = hm | b_mask;
        uint A3 = w_s & ~(hb | z0_mask);
        uint A2 = z0_mask ^ (w_s & hb);
        uint A1 = b_mask ^ (w_s & hm);
        int4 dflip = int4(0);
        #pragma clang loop unroll(disable)
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a2 != 0u) ? a2 : 0xFFu;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a3 != 0u) ? a3 : mm;
                uint lowbit = mm & (0u - mm);
                uint lo4 = lowbit & 0xFu;
                uint idx = (blk << 5u) + (lo4 ? lo4 : (16u + (lowbit >> 4u)));
                int4 qj = int4(t[idx]);
                dflip += (((w_s >> sh) & lowbit) != 0u) ? qj : -qj;
            }}
        }}
        dv_i += dflip * 16;
    }}
    return dv_i;
}}
"""
    return _LUT_QMV_HEADER_CACHE


def _get_l5_d8_lut_qmv_kernel(bpw: int, *, multi_row: bool = False) -> Any:
    """Double-buffered 4.25 KiB 15-bit integer-LUT half-streamed QMV (`kl2_rn1_stream`, 0 B spill).

    Uses a dedicated zero-`tok`, zero-`x_ptr` specialization for `M == 1` (`multi_row=False`)
    so Apple9 stays in the peak register-occupancy bucket and keeps `<= 4 KiB` constant-buffer
    loads (`K <= 2048`) on the hardware constant preloader.
    """
    b_val = _validate_bpw(bpw)
    key = (b_val, bool(multi_row))
    kern = _LUT_QMV_KERNELS.get(key)
    if kern is not None:
        return kern

    if b_val == 4:
        compute_body = """
            auto wp = fused + ((size_t)row0 * num_groups + g) * 16u;
            uint w_mq = wp[15];
            uint flip23, lut_base;
            float sc0;
            { // Half 0 (9 live weight registers: q0, q1, w_mq)
                const threadgroup short* t0 = tg_lut[buf] + h0_slot * 264u;
                const threadgroup short* t1 = t0 + 128u;
                uint4 q0 = d8_load_u4(wp);
                uint4 q1 = d8_load_u4(wp + 4u);
                uint w_scf = q1.w;
                lut_base = (w_scf >> 11u) & 16u;
                sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                flip23 = w_scf >> 24u;
                int dv0 = dot_d8_32d_4bpw_lut(q0.x, q0.z, q1.x, q1.z & 0xFFFFu, w_mq & 31u,         (w_scf >> 16u) & 15u, t0, tg_xsum[buf][h0_slot * 2u]);
                acc0 = fma(float(dv0), sc0 * tg_hscale[buf][h0_slot * 2u], acc0);
                int dv1 = dot_d8_32d_4bpw_lut(q0.y, q0.w, q1.y, q1.z >> 16u,    (w_mq >> 5u) & 31u,  (w_scf >> 20u) & 15u, t1, tg_xsum[buf][h0_slot * 2u + 1u]);
                acc0 = fma(float(dv1), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 20u) & 15u)] * tg_hscale[buf][h0_slot * 2u + 1u], acc0);
            }
            { // Half 1 (9 live weight registers: q2, s23, a23, flip23, w_mq)
                const threadgroup short* t2 = tg_lut[buf] + h1_slot * 264u;
                const threadgroup short* t3 = t2 + 128u;
                uint4 q2 = d8_load_u4(wp + 8u);
                uint2 s23 = d8_load_u2(wp + 12u);
                uint a23 = wp[14];
                int dv2 = dot_d8_32d_4bpw_lut(q2.x, q2.z, s23.x, a23 & 0xFFFFu, (w_mq >> 10u) & 31u, flip23 & 15u, t2, tg_xsum[buf][h1_slot * 2u]);
                acc0 = fma(float(dv2), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 24u) & 15u)] * tg_hscale[buf][h1_slot * 2u], acc0);
                int dv3 = dot_d8_32d_4bpw_lut(q2.y, q2.w, s23.y, a23 >> 16u,    (w_mq >> 15u) & 31u, flip23 >> 4u, t3, tg_xsum[buf][h1_slot * 2u + 1u]);
                acc0 = fma(float(dv3), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 28u) & 15u)] * tg_hscale[buf][h1_slot * 2u + 1u], acc0);
            }
"""
    else:
        compute_body = """
            auto wp = fused + ((size_t)row0 * num_groups + g) * 12u;
            uint w_mq = wp[11];
            uint flip23, lut_base;
            float sc0;
            { // Half 0 (7 live weight registers: z0_01, s01, am0, w_mq)
                const threadgroup short* t0 = tg_lut[buf] + h0_slot * 264u;
                const threadgroup short* t1 = t0 + 128u;
                uint2 z01 = d8_load_u2(wp);
                uint2 s01 = d8_load_u2(wp + 2u);
                uint2 am0 = d8_load_u2(wp + 4u);
                uint w_scf = am0.y;
                lut_base = (w_scf >> 11u) & 16u;
                sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                flip23 = w_scf >> 24u;
                int dv0 = dot_d8_32d_3bpw_lut(z01.x, s01.x, am0.x & 0xFFFFu, w_mq & 31u,         (w_scf >> 16u) & 15u, t0, tg_xsum[buf][h0_slot * 2u]);
                acc0 = fma(float(dv0), sc0 * tg_hscale[buf][h0_slot * 2u], acc0);
                int dv1 = dot_d8_32d_3bpw_lut(z01.y, s01.y, am0.x >> 16u,    (w_mq >> 5u) & 31u,  (w_scf >> 20u) & 15u, t1, tg_xsum[buf][h0_slot * 2u + 1u]);
                acc0 = fma(float(dv1), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 20u) & 15u)] * tg_hscale[buf][h0_slot * 2u + 1u], acc0);
            }
            { // Half 1 (7 live weight registers: z23, s23, a23, flip23, w_mq)
                const threadgroup short* t2 = tg_lut[buf] + h1_slot * 264u;
                const threadgroup short* t3 = t2 + 128u;
                uint2 z23 = d8_load_u2(wp + 6u);
                uint2 s23 = d8_load_u2(wp + 8u);
                uint a23 = wp[10];
                int dv2 = dot_d8_32d_3bpw_lut(z23.x, s23.x, a23 & 0xFFFFu, (w_mq >> 10u) & 31u, flip23 & 15u, t2, tg_xsum[buf][h1_slot * 2u]);
                acc0 = fma(float(dv2), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 24u) & 15u)] * tg_hscale[buf][h1_slot * 2u], acc0);
                int dv3 = dot_d8_32d_3bpw_lut(z23.y, s23.y, a23 >> 16u,    (w_mq >> 15u) & 31u, flip23 >> 4u, t3, tg_xsum[buf][h1_slot * 2u + 1u]);
                acc0 = fma(float(dv3), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 28u) & 15u)] * tg_hscale[buf][h1_slot * 2u + 1u], acc0);
            }
"""

    if multi_row:
        tok_header = (
            "    uint M = params[2];\n"
            "    uint tok = threadgroup_position_in_grid.y;\n"
            "    if (tok >= M) return;\n"
        )
        x_ptr_decl = "    auto x_ptr = x + (size_t)tok * K;\n"
        x_base = "x_ptr"
        out_store = "        out[(size_t)tok * N + row0] = static_cast<T>(acc0);"
        k_suffix = "_mt"
    else:
        tok_header = ""
        x_ptr_decl = ""
        x_base = "x"
        out_store = "        out[row0] = static_cast<T>(acc0);"
        k_suffix = ""

    src = f"""
    constexpr uint SUBS_PER_SIMD = 16u;
    uint N = params[0];
    uint K = params[1];
{tok_header}
    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5u;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 1u;
    uint sub_in_simd = lane >> 1u;

    uint row0 = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    bool row_active = (row0 < N);
    uint num_groups = K >> 7u;
{x_ptr_decl}
    threadgroup short tg_lut[2][4 * 264];
    threadgroup float tg_hscale[2][8];
    threadgroup int tg_xsum[2][8];

    float acc0 = 0.0f;

    for (uint g_base = 0u; g_base < num_groups; g_base += 2u) {{
        uint buf = (g_base >> 1u) & 1u;
        {{
            uint cid = tid_in_tg >> 1u;
            uint hi = tid_in_tg & 1u;
            uint h_slot = cid >> 4u;
            uint vf = (cid >> 3u) & 1u;
            uint ch = cid & 7u;
            uint g_b = g_base + (h_slot >> 1u);
            float4 xv = (g_b < num_groups)
                ? load_x4({x_base} + (size_t)g_b * 128u + ((h_slot & 1u) << 6u) + (vf << 5u) + (ch << 2u))
                : float4(0.0f);
            uint bad_nan = d8_is_nan4(xv);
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
            int qs = fill_lut16_i16_fast_half(qv, inv_s, hi, tg_lut[buf] + h_slot * 264u + (vf << 7u) + (ch << 4u));
            qs += simd_shuffle_xor(qs, 2u);
            qs += simd_shuffle_xor(qs, 4u);
            qs += simd_shuffle_xor(qs, 8u);
            if (ch == 0u && hi == 1u) {{
                tg_hscale[buf][h_slot * 2u + vf] = h_sc;
                tg_xsum[buf][h_slot * 2u + vf] = qs;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = g_base + lane_k;
        if (row_active && g < num_groups) {{
            uint h0_slot = lane_k << 1u;
            uint h1_slot = h0_slot | 1u;
{compute_body}
        }}
    }}

    acc0 += simd_shuffle_xor(acc0, 1u);
    if (row_active && lane_k == 0u) {{
{out_store}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"l5_d8_{b_val}bpw_lut_qmv_kl2_rn1{k_suffix}",
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_lut_qmv_header(),
        ensure_row_contiguous=True,
    )
    _LUT_QMV_KERNELS[key] = kern
    return kern


def _build_l5_d8_mt_lut_source(bpw: int, bm: int) -> tuple[str, str]:
    """Build zero-spill ``4.25 / 8.50 KiB`` 15-bit integer MT-LUT MSL for ``bm in {2, 3, 4}``.

    Memory, coalescing & occupancy (all variants ``0 B`` Mach-O spill, ``max_tg = 1024``):
      - ``bm == 2`` (`short2`): ``K_LANES = 2``, ``128`` threads / TG (``64`` rows / TG),
        single-buffered ``tg_lut[4 * 264]`` + meta = ``4,352 B`` (``4.25 KiB`` -> 7 TGs / core,
        896 resident threads / core on Apple9 32 KiB TG-SRAM), 128 B contiguous lane-pair reads,
        compact non-unrolled ``vi = 0..3`` vector loop.
      - ``bm in {3, 4}`` (`short4`): ``K_VEC_LANES = 4``, ``128`` threads / TG (``32`` rows / TG,
        1 32-dim vector per lane with zero inner ``vi`` loop and zero ``vf`` builder loop —
        128 threads build 4 vecs x 4 toks x 8 chunks = 128 chunks in 1 pass), double-buffered
        ``tg_lut[2][2 * 264]`` + meta = ``8,704 B`` (``8.50 KiB``), 1 barrier per ``g128`` group.
    """
    b_val = _validate_bpw(bpw)
    if isinstance(bm, bool) or not isinstance(bm, (int, np.integer)) or int(bm) not in (2, 3, 4):
        raise ValueError(f"Unsupported bm={bm!r} for _get_l5_d8_mt_lut_kernel; expected one of (2, 3, 4)")
    bm_i = int(bm)

    wpg = L5_D8_WORDS_PER_G128[b_val]
    scf_idx = L5_D8_SCF_WORD_INDEX[b_val]
    mq_idx = L5_D8_MQ_WORD_INDEX[b_val]
    half_words = L5_D8_HALF_WORDS[b_val]
    comps = ("x", "y", "z", "w")[:bm_i]
    store_lines = [
        f"        if ({m}u < t_len) out[(size_t)(t_start + {m}u) * N + row0] = static_cast<T>(acc0.{c});"
        for m, c in enumerate(comps)
    ]

    if bm_i == 2:
        dot_fn = f"dot_d8_32d_{b_val}bpw_lut_int2"
        if b_val == 4:
            vec_load_and_dot = f"""                uint w_z0 = wp[h_off + sub];
                uint w_z1 = wp[h_off + 2u + sub];
                uint w_s  = wp[h_off + 4u + sub];
                uint w_a  = wp[h_off + 6u];
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                int2 dv = {dot_fn}(w_z0, w_z1, w_s, a_msg, m_idx, flip4, tv, xsum_i);"""
        else:
            vec_load_and_dot = f"""                uint w_z0 = wp[h_off + sub];
                uint w_s  = wp[h_off + 2u + sub];
                uint w_a  = wp[h_off + 4u];
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                int2 dv = {dot_fn}(w_z0, w_s, a_msg, m_idx, flip4, tv, xsum_i);"""

        src = f"""
    constexpr uint BM = 2u;
    constexpr uint SUBS_PER_SIMD = 16u;
    uint N = params[0];
    uint K = params[1];
    uint M = params[2];

    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5u;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 1u;
    uint sub_in_simd = lane >> 1u;

    uint row0 = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    bool row_active = (row0 < N);
    uint num_groups = K >> 7u;

    threadgroup short2 tg_lut[4 * 264];
    threadgroup float tg_hscale[8 * 2];
    threadgroup int tg_xsum[8 * 2];

    float2 acc0 = float2(0.0f);

    for (uint g_base = 0u; g_base < num_groups; g_base += 2u) {{
        {{
            uint h_slot = simd_id;
            uint tok_b = (lane >> 4u) & 1u;
            uint vf = (lane >> 3u) & 1u;
            uint ch = lane & 7u;
            uint g_b = g_base + (h_slot >> 1u);
            float4 xv = (g_b < num_groups && tok_b < t_len)
                ? load_x4(x + (size_t)(t_start + tok_b) * K + (size_t)g_b * 128u + ((h_slot & 1u) << 6u) + (vf << 5u) + (ch << 2u))
                : float4(0.0f);
            uint bad_nan = d8_is_nan4(xv);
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
                tg_lut + h_slot * 264u + (vf << 7u) + (ch << 4u)
            ) + tok_b;
            int qs = fill_lut16_i16_strided<2u>(qv, inv_s, dst);
            qs += simd_shuffle_xor(qs, 1u);
            qs += simd_shuffle_xor(qs, 2u);
            qs += simd_shuffle_xor(qs, 4u);
            if (ch == 0u) {{
                uint hs_idx = (h_slot * 2u + vf) * 2u + tok_b;
                tg_hscale[hs_idx] = h_sc;
                tg_xsum[hs_idx] = qs;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g = g_base + lane_k;
        if (row_active && g < num_groups) {{
            auto wp = fused + ((size_t)row0 * num_groups + g) * {wpg}u;
            uint w_scf = wp[{scf_idx}u];
            uint w_mq  = wp[{mq_idx}u];
            uint lut_base = (w_scf >> 11u) & 16u;
            float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
            #pragma clang loop unroll(disable)
            for (uint vi = 0u; vi < 4u; ++vi) {{
                uint h_off = (vi >> 1u) * {half_words}u;
                uint sub = vi & 1u;
                uint h_slot = (lane_k << 1u) | (vi >> 1u);
                uint m_idx = (w_mq >> (vi * 5u)) & 31u;
                uint flip4 = (w_scf >> (16u + (vi << 2u))) & 15u;
                const threadgroup short2* tv = tg_lut + h_slot * 264u + (sub << 7u);
                uint hs_base = (h_slot * 2u + sub) * 2u;
                int2 xsum_i = int2(tg_xsum[hs_base], tg_xsum[hs_base + 1u]);
                float2 hsc = float2(tg_hscale[hs_base], tg_hscale[hs_base + 1u]);
{vec_load_and_dot}
                float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi << 2u))) & 15u)]);
                acc0 = fma(float2(dv), sc * hsc, acc0);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    acc0 += simd_shuffle_xor(acc0, 1u);
    if (row_active && lane_k == 0u) {{
{chr(10).join(store_lines)}
    }}
"""
        return src, f"l5_d8_{b_val}bpw_mt_lut_bm2"

    # bm in {3, 4}: K_VEC_LANES = 4 (32 rows/TG, 1 vector/lane, double-buffered 8.50 KiB, 1 barrier/group)
    vec_i, vec_f = ("int3", "float3") if bm_i == 3 else ("int4", "float4")
    dot_fn = f"dot_d8_32d_{b_val}bpw_lut_int{bm_i}"
    if bm_i == 3:
        hs_load = "float3(tg_hscale[buf][hs_base], tg_hscale[buf][hs_base + 1u], tg_hscale[buf][hs_base + 2u])"
        xs_load = "int3(tg_xsum[buf][hs_base], tg_xsum[buf][hs_base + 1u], tg_xsum[buf][hs_base + 2u])"
    else:
        hs_load = (
            "float4(tg_hscale[buf][hs_base], tg_hscale[buf][hs_base + 1u], "
            "tg_hscale[buf][hs_base + 2u], tg_hscale[buf][hs_base + 3u])"
        )
        xs_load = (
            "int4(tg_xsum[buf][hs_base], tg_xsum[buf][hs_base + 1u], "
            "tg_xsum[buf][hs_base + 2u], tg_xsum[buf][hs_base + 3u])"
        )

    if b_val == 4:
        vec_load_and_dot = f"""            uint w_z0 = wp[h_off + sub];
            uint w_z1 = wp[h_off + 2u + sub];
            uint w_s  = wp[h_off + 4u + sub];
            uint w_a  = wp[h_off + 6u];
            uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
            {vec_i} dv = {dot_fn}(w_z0, w_z1, w_s, a_msg, m_idx, flip4, tv, xsum_i);"""
    else:
        vec_load_and_dot = f"""            uint w_z0 = wp[h_off + sub];
            uint w_s  = wp[h_off + 2u + sub];
            uint w_a  = wp[h_off + 4u];
            uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
            {vec_i} dv = {dot_fn}(w_z0, w_s, a_msg, m_idx, flip4, tv, xsum_i);"""

    src = f"""
    constexpr uint BM = {bm_i}u;
    constexpr uint SUBS_PER_SIMD = 8u;
    uint N = params[0];
    uint K = params[1];
    uint M = params[2];

    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5u;
    uint lane = thread_index_in_simdgroup;
    uint vi = lane & 3u;
    uint sub_in_simd = lane >> 2u;

    uint row0 = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    bool row_active = (row0 < N);
    uint num_groups = K >> 7u;
    uint h_off = (vi >> 1u) * {half_words}u;
    uint sub = vi & 1u;
    uint lut_off = (vi >> 1u) * 264u + (sub << 7u);
    uint hs_base = vi * 4u;

    threadgroup short4 tg_lut[2][2 * 264];
    threadgroup float tg_hscale[2][4 * 4];
    threadgroup int tg_xsum[2][4 * 4];

    {vec_f} acc0 = {vec_f}(0.0f);

    for (uint g = 0u; g < num_groups; ++g) {{
        uint buf = g & 1u;
        {{
            uint vi_b = simd_id;
            uint tok_b = (lane >> 3u) & 3u;
            uint ch = lane & 7u;
            float4 xv = (tok_b < t_len)
                ? load_x4(x + (size_t)(t_start + tok_b) * K + (size_t)g * 128u + (vi_b << 5u) + (ch << 2u))
                : float4(0.0f);
            uint bad_nan = d8_is_nan4(xv);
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
                tg_lut[buf] + (vi_b >> 1u) * 264u + ((vi_b & 1u) << 7u) + (ch << 4u)
            ) + tok_b;
            int qs = fill_lut16_i16_strided<4u>(qv, inv_s, dst);
            qs += simd_shuffle_xor(qs, 1u);
            qs += simd_shuffle_xor(qs, 2u);
            qs += simd_shuffle_xor(qs, 4u);
            if (ch == 0u) {{
                uint hs_idx = vi_b * 4u + tok_b;
                tg_hscale[buf][hs_idx] = h_sc;
                tg_xsum[buf][hs_idx] = qs;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_active) {{
            auto wp = fused + ((size_t)row0 * num_groups + g) * {wpg}u;
            uint w_scf = wp[{scf_idx}u];
            uint w_mq  = wp[{mq_idx}u];
            uint lut_base = (w_scf >> 11u) & 16u;
            float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
            uint m_idx = (w_mq >> (vi * 5u)) & 31u;
            uint flip4 = (w_scf >> (16u + (vi << 2u))) & 15u;
            const threadgroup short4* tv = tg_lut[buf] + lut_off;
            {vec_i} xsum_i = {xs_load};
            {vec_f} hsc = {hs_load};
{vec_load_and_dot}
            float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi << 2u))) & 15u)]);
            acc0 = fma({vec_f}(dv), sc * hsc, acc0);
        }}
    }}

    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (row_active && vi == 0u) {{
{chr(10).join(store_lines)}
    }}
"""
    return src, f"l5_d8_{b_val}bpw_mt_lut_bm{bm_i}"


def _get_l5_d8_mt_lut_kernel(bpw: int, bm: int) -> Any:
    """Zero-spill ``4.25/8.50 KiB`` 15-bit integer MT-LUT kernel (``bm in {2, 3, 4}``)."""
    b_val = _validate_bpw(bpw)
    if isinstance(bm, bool) or not isinstance(bm, (int, np.integer)) or int(bm) not in (2, 3, 4):
        raise ValueError(f"Unsupported bm={bm!r} for _get_l5_d8_mt_lut_kernel; expected one of (2, 3, 4)")
    bm_i = int(bm)
    key = (b_val, bm_i)
    kern = _MT_LUT_KERNELS.get(key)
    if kern is not None:
        return kern
    src, name = _build_l5_d8_mt_lut_source(b_val, bm_i)
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_lut_qmv_header(),
        ensure_row_contiguous=True,
    )
    _MT_LUT_KERNELS[key] = kern
    return kern


def _should_use_l5_d8_mt_lut(
    m_rows: int,
    dtype: Any,
    *,
    eff_backend: str,
    tiled_min_tokens: int,
    dense_bm: int | None,
) -> bool:
    """Dispatch small-batch (``M in {2, 3, 4}``) BF16/FP16 matmuls to zero-spill MT-LUT.

    Preserves ``M == 1`` QMV, exact ``FP32`` paths, explicit ``dense_bm`` MMA overrides,
    explicit ``backend='qmv'`` overrides, and ``M >= 5`` MMA cleanly (including when
    ``l5_io.load_l5_linear`` passes legacy ``tiled_min_tokens=2``).
    """
    if dense_bm is not None or eff_backend not in ("auto", "simdgroup"):
        return False
    if dtype not in (mx.bfloat16, mx.float16):
        return False
    if m_rows in (2, 3, 4):
        return True
    return m_rows > 4 and m_rows < max(1, int(tiled_min_tokens))


def _run_l5_d8_mt_lut(
    x_2d: Any,
    fused: Any,
    *,
    bpw: int,
    n_dim: int,
    k_dim: int,
    m_rows: int,
) -> Any:
    """Execute small-batch (``M in {2, 3, 4}`` or tiled ``bm=4``) zero-spill MT-LUT matmul."""
    bm = m_rows if m_rows in (2, 3, 4) else 4
    tg_threads = 128
    rows_per_tg = 64 if bm == 2 else 32  # bm=2: K_LANES=2 (64 rows/TG); bm=3,4: K_VEC_LANES=4 (32 rows/TG)
    n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
    m_tgs = (m_rows + bm - 1) // bm
    params = _get_u32_params(n_dim, k_dim, m_rows)
    kern = _get_l5_d8_mt_lut_kernel(bpw, bm)
    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        template=[("T", x_2d.dtype)],
        grid=(n_tgs * tg_threads, m_tgs, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


def _build_f32_qmv_header() -> str:
    global _F32_QMV_HEADER_CACHE
    if _F32_QMV_HEADER_CACHE is not None:
        return _F32_QMV_HEADER_CACHE
    _F32_QMV_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;
{_d8_const_tables_msl()}
{_d8_load_helpers_msl()}

inline float dot4_select_f4(uint nib, float4 xv) {{
    float a = ((nib & 1u) ? xv.x : 0.0f) + ((nib & 2u) ? xv.y : 0.0f);
    float b = ((nib & 4u) ? xv.z : 0.0f) + ((nib & 8u) ? xv.w : 0.0f);
    return a + b;
}}

template <typename PtrT>
inline float dot_d8_32d_4bpw_exact_f32(
    uint w_z0, uint w_z1, uint w_s, uint a_msg, uint m_idx, uint flip4, PtrT x_vec
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
    uint hb   = hm | b_mask;
    uint hbz0 = hb | z0_mask;
    uint A4   = w_s & ~(hbz0 | w_z1);
    uint A3   = w_z1 ^ (w_s & hbz0);
    uint A2   = z0_mask ^ (w_s & hb);
    uint A1   = b_mask ^ (w_s & hm);

    float xsum = 0.0f, db = 0.0f, dz0 = 0.0f, dz1 = 0.0f, ds = 0.0f, dflip = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint blk = 0u; blk < 4u; ++blk) {{
        uint sh0 = blk << 3u;
        uint sh1 = sh0 + 4u;
        float4 xv0 = load_x4(x_vec + sh0);
        float4 xv1 = load_x4(x_vec + sh1);
        xsum += ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
        db   += dot4_select_f4(b_mask  >> sh0, xv0) + dot4_select_f4(b_mask  >> sh1, xv1);
        dz0  += dot4_select_f4(z0_mask >> sh0, xv0) + dot4_select_f4(z0_mask >> sh1, xv1);
        dz1  += dot4_select_f4(w_z1    >> sh0, xv0) + dot4_select_f4(w_z1    >> sh1, xv1);
        ds   += dot4_select_f4(w_s     >> sh0, xv0) + dot4_select_f4(w_s     >> sh1, xv1);
        if ((flip4 >> blk) & 1u) {{
            uint a4 = (A4 >> sh0) & 0xFFu;
            uint a3 = (A3 >> sh0) & 0xFFu;
            uint a2 = (A2 >> sh0) & 0xFFu;
            uint a1 = (A1 >> sh0) & 0xFFu;
            uint mm = (a3 != 0u) ? a3 : 0xFFu;
            uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
            uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
            mm      = (a4 != 0u) ? a4 : mm;
            uint j  = ctz(mm);
            float4 xsel4 = (j & 4u) ? xv1 : xv0;
            float2 xsel2 = (j & 2u) ? xsel4.zw : xsel4.xy;
            float  xj    = (j & 1u) ? xsel2.y  : xsel2.x;
            dflip += ((w_s >> (sh0 + j)) & 1u) ? xj : -xj;
        }}
    }}
    float dv = (h_bit ? xsum : 0.0f) + fma(2.0f, db, fma(4.0f, dz0, fma(8.0f, dz1, -16.0f * ds)));
    return fma(32.0f, dflip, dv);
}}

template <typename PtrT>
inline float dot_d8_32d_3bpw_exact_f32(
    uint w_z0, uint w_s, uint a_msg, uint m_idx, uint flip4, PtrT x_vec
) {{
    uint h_bit = w_z0 >> 31u;
    uint b_mask, z0_mask;
    recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);

    uint hm = h_bit ? 0xFFFFFFFFu : 0u;
    uint hb = hm | b_mask;
    uint A3 = w_s & ~(hb | z0_mask);
    uint A2 = z0_mask ^ (w_s & hb);
    uint A1 = b_mask ^ (w_s & hm);

    float xsum = 0.0f, db = 0.0f, dz0 = 0.0f, ds = 0.0f, dflip = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint blk = 0u; blk < 4u; ++blk) {{
        uint sh0 = blk << 3u;
        uint sh1 = sh0 + 4u;
        float4 xv0 = load_x4(x_vec + sh0);
        float4 xv1 = load_x4(x_vec + sh1);
        xsum += ((xv0.x + xv0.y) + (xv0.z + xv0.w)) + ((xv1.x + xv1.y) + (xv1.z + xv1.w));
        db   += dot4_select_f4(b_mask  >> sh0, xv0) + dot4_select_f4(b_mask  >> sh1, xv1);
        dz0  += dot4_select_f4(z0_mask >> sh0, xv0) + dot4_select_f4(z0_mask >> sh1, xv1);
        ds   += dot4_select_f4(w_s     >> sh0, xv0) + dot4_select_f4(w_s     >> sh1, xv1);
        if ((flip4 >> blk) & 1u) {{
            uint a3 = (A3 >> sh0) & 0xFFu;
            uint a2 = (A2 >> sh0) & 0xFFu;
            uint a1 = (A1 >> sh0) & 0xFFu;
            uint mm = (a2 != 0u) ? a2 : 0xFFu;
            uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
            mm      = (a3 != 0u) ? a3 : mm;
            uint j  = ctz(mm);
            float4 xsel4 = (j & 4u) ? xv1 : xv0;
            float2 xsel2 = (j & 2u) ? xsel4.zw : xsel4.xy;
            float  xj    = (j & 1u) ? xsel2.y  : xsel2.x;
            dflip += ((w_s >> (sh0 + j)) & 1u) ? xj : -xj;
        }}
    }}
    float dv = (h_bit ? xsum : 0.0f) + fma(2.0f, db, fma(4.0f, dz0, -8.0f * ds));
    return fma(16.0f, dflip, dv);
}}
"""
    return _F32_QMV_HEADER_CACHE


def _get_l5_d8_f32_qmv_kernel(bpw: int) -> Any:
    """Exact FP32 half-streamed QMV fallback (`<= 1e-5` parity for FP32 inputs)."""
    b_val = _validate_bpw(bpw)
    kern = _F32_QMV_KERNELS.get(b_val)
    if kern is not None:
        return kern

    if b_val == 4:
        body = """
            auto wp = fused + ((size_t)row0 * num_groups + g) * 16u;
            uint w_mq = wp[15];
            uint flip23, lut_base;
            float sc0;
            {
                uint4 q0 = d8_load_u4(wp);
                uint4 q1 = d8_load_u4(wp + 4u);
                uint w_scf = q1.w;
                lut_base = (w_scf >> 11u) & 16u;
                sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                flip23 = w_scf >> 24u;
                acc0 = fma(dot_d8_32d_4bpw_exact_f32(q0.x, q0.z, q1.x, q1.z & 0xFFFFu, w_mq & 31u,         (w_scf >> 16u) & 15u, x_grp +  0u), sc0, acc0);
                acc0 = fma(dot_d8_32d_4bpw_exact_f32(q0.y, q0.w, q1.y, q1.z >> 16u,    (w_mq >> 5u) & 31u,  (w_scf >> 20u) & 15u, x_grp + 32u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 20u) & 15u)], acc0);
            }
            {
                uint4 q2 = d8_load_u4(wp + 8u);
                uint2 s23 = d8_load_u2(wp + 12u);
                uint a23 = wp[14];
                acc0 = fma(dot_d8_32d_4bpw_exact_f32(q2.x, q2.z, s23.x, a23 & 0xFFFFu, (w_mq >> 10u) & 31u, flip23 & 15u, x_grp + 64u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 24u) & 15u)], acc0);
                acc0 = fma(dot_d8_32d_4bpw_exact_f32(q2.y, q2.w, s23.y, a23 >> 16u,    (w_mq >> 15u) & 31u, flip23 >> 4u, x_grp + 96u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 28u) & 15u)], acc0);
            }
"""
    else:
        body = """
            auto wp = fused + ((size_t)row0 * num_groups + g) * 12u;
            uint w_mq = wp[11];
            uint flip23, lut_base;
            float sc0;
            {
                uint2 z01 = d8_load_u2(wp);
                uint2 s01 = d8_load_u2(wp + 2u);
                uint2 am0 = d8_load_u2(wp + 4u);
                uint w_scf = am0.y;
                lut_base = (w_scf >> 11u) & 16u;
                sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                flip23 = w_scf >> 24u;
                acc0 = fma(dot_d8_32d_3bpw_exact_f32(z01.x, s01.x, am0.x & 0xFFFFu, w_mq & 31u,         (w_scf >> 16u) & 15u, x_grp +  0u), sc0, acc0);
                acc0 = fma(dot_d8_32d_3bpw_exact_f32(z01.y, s01.y, am0.x >> 16u,    (w_mq >> 5u) & 31u,  (w_scf >> 20u) & 15u, x_grp + 32u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 20u) & 15u)], acc0);
            }
            {
                uint2 z23 = d8_load_u2(wp + 6u);
                uint2 s23 = d8_load_u2(wp + 8u);
                uint a23 = wp[10];
                acc0 = fma(dot_d8_32d_3bpw_exact_f32(z23.x, s23.x, a23 & 0xFFFFu, (w_mq >> 10u) & 31u, flip23 & 15u, x_grp + 64u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 24u) & 15u)], acc0);
                acc0 = fma(dot_d8_32d_3bpw_exact_f32(z23.y, s23.y, a23 >> 16u,    (w_mq >> 15u) & 31u, flip23 >> 4u, x_grp + 96u), sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> 28u) & 15u)], acc0);
            }
"""

    src = f"""
    constexpr uint K_LANES = 4u;
    constexpr uint SUBS_PER_SIMD = 8u;
    uint N = params[0];
    uint K = params[1];
    uint M = params[2];

    uint tok = threadgroup_position_in_grid.y;
    if (tok >= M) return;

    uint tid_in_tg = thread_position_in_threadgroup.x;
    uint simd_id = tid_in_tg >> 5u;
    uint lane = thread_index_in_simdgroup;
    uint lane_k = lane & 3u;
    uint sub_in_simd = lane >> 2u;

    uint row0 = (threadgroup_position_in_grid.x * 4u + simd_id) * SUBS_PER_SIMD + sub_in_simd;
    if (row0 >= N) return;
    uint num_groups = K >> 7u;
    auto x_ptr = x + (size_t)tok * K;

    float acc0 = 0.0f;
    for (uint g = lane_k; g < num_groups; g += K_LANES) {{
        auto x_grp = x_ptr + (size_t)g * 128u;
{body}
    }}
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (lane_k == 0u) {{
        out[(size_t)tok * N + row0] = static_cast<T>(acc0);
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"l5_d8_{b_val}bpw_exact_f32_qmv",
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_f32_qmv_header(),
        ensure_row_contiguous=True,
    )
    _F32_QMV_KERNELS[b_val] = kern
    return kern


def _build_mma_header() -> str:
    global _MMA_HEADER_CACHE
    if _MMA_HEADER_CACHE is not None:
        return _MMA_HEADER_CACHE
    _MMA_HEADER_CACHE = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
{_d8_const_tables_msl()}
{_d8_load_helpers_msl()}

inline void decode_l5_16d_d8_4bpw_f32(
    uint h_bit, uint b_mask, uint z0_mask, uint z1_mask, uint s_mask,
    uint flip4, uint w_lane, float sc, threadgroup float* dst
) {{
    uint shift16 = w_lane << 4u;
    uint bm = b_mask  >> shift16;
    uint z0 = z0_mask >> shift16;
    uint z1 = z1_mask >> shift16;
    uint sm = s_mask  >> shift16;

    uint hm   = h_bit ? 0xFFFFu : 0u;
    uint hb   = hm | bm;
    uint hbz0 = hb | z0;
    uint A4   = sm & ~(hbz0 | z1);
    uint A3   = z1 ^ (sm & hbz0);
    uint A2   = z0 ^ (sm & hb);
    uint A1   = bm ^ (sm & hm);

    float hf = h_bit ? 1.0f : 0.0f;
    #pragma unroll
    for (uint lb = 0u; lb < 2u; ++lb) {{
        uint bsh = lb << 3u;
        uint blk = (w_lane << 1u) | lb;
        uint a4 = (A4 >> bsh) & 0xFFu;
        uint a3 = (A3 >> bsh) & 0xFFu;
        uint a2 = (A2 >> bsh) & 0xFFu;
        uint a1 = (A1 >> bsh) & 0xFFu;
        uint mm = (a3 != 0u) ? a3 : 0xFFu;
        uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
        uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
        mm      = (a4 != 0u) ? a4 : mm;
        uint j_star = ctz(mm);
        uint do_flip = (flip4 >> blk) & 1u;

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            uint bit = bsh + i;
            float v = hf
                    + (((bm >> bit) & 1u) ? 2.0f : 0.0f)
                    + (((z0 >> bit) & 1u) ? 4.0f : 0.0f)
                    + (((z1 >> bit) & 1u) ? 8.0f : 0.0f)
                    - (((sm >> bit) & 1u) ? 16.0f : 0.0f);
            if (do_flip && (i == j_star)) {{
                v += ((sm >> bit) & 1u) ? 32.0f : -32.0f;
            }}
            dst[bit] = v * sc;
        }}
    }}
}}

inline void decode_l5_16d_d8_3bpw_f32(
    uint h_bit, uint b_mask, uint z0_mask, uint s_mask,
    uint flip4, uint w_lane, float sc, threadgroup float* dst
) {{
    uint shift16 = w_lane << 4u;
    uint bm = b_mask  >> shift16;
    uint z0 = z0_mask >> shift16;
    uint sm = s_mask  >> shift16;

    uint hm = h_bit ? 0xFFFFu : 0u;
    uint hb = hm | bm;
    uint A3 = sm & ~(hb | z0);
    uint A2 = z0 ^ (sm & hb);
    uint A1 = bm ^ (sm & hm);

    float hf = h_bit ? 1.0f : 0.0f;
    #pragma unroll
    for (uint lb = 0u; lb < 2u; ++lb) {{
        uint bsh = lb << 3u;
        uint blk = (w_lane << 1u) | lb;
        uint a3 = (A3 >> bsh) & 0xFFu;
        uint a2 = (A2 >> bsh) & 0xFFu;
        uint a1 = (A1 >> bsh) & 0xFFu;
        uint mm = (a2 != 0u) ? a2 : 0xFFu;
        uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
        mm      = (a3 != 0u) ? a3 : mm;
        uint j_star = ctz(mm);
        uint do_flip = (flip4 >> blk) & 1u;

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {{
            uint bit = bsh + i;
            float v = hf
                    + (((bm >> bit) & 1u) ? 2.0f : 0.0f)
                    + (((z0 >> bit) & 1u) ? 4.0f : 0.0f)
                    - (((sm >> bit) & 1u) ? 8.0f : 0.0f);
            if (do_flip && (i == j_star)) {{
                v += ((sm >> bit) & 1u) ? 16.0f : -16.0f;
            }}
            dst[bit] = v * sc;
        }}
    }}
}}
"""
    return _MMA_HEADER_CACHE


def _metal_type_name(dtype: Any) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat16_t"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}")


def _dtype_tag(dtype: Any) -> str:
    if dtype == mx.float16:
        return "f16"
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float32:
        return "f32"
    raise ValueError(f"Unsupported dtype {dtype}")


def _get_l5_d8_mma_kernel(bpw: int, bm: int, dtype: Any) -> Any:
    """Apple9 ``simdgroup_matrix<float, 8, 8>`` ``BK=32`` ``2t/row`` kernel (`BM in {16, 32}`, `BN=64`)."""
    b_val = _validate_bpw(bpw)
    if bm not in (16, 32):
        raise ValueError(f"Expected bm in (16, 32), got {bm}")
    dtag = _dtype_tag(dtype)
    key = (b_val, bm, dtag)
    kern = _MMA_KERNELS.get(key)
    if kern is not None:
        return kern

    bn = 64
    n_threads = 128
    sg_mt = (bm // 2) // 8
    sg_nt = (bn // 2) // 8
    stride = 36
    t_metal = _metal_type_name(dtype)
    x_t_per_row = 4 if bm == 32 else 8
    x_chunk = 32 // x_t_per_row
    x_rows_per_pass = n_threads // x_t_per_row
    wpg = L5_D8_WORDS_PER_G128[b_val]
    scf_idx = L5_D8_SCF_WORD_INDEX[b_val]
    mq_idx = L5_D8_MQ_WORD_INDEX[b_val]

    if x_chunk == 8:
        x_load_body = """
                float4 xv0 = load_x4(xp);
                float4 xv1 = load_x4(xp + 4u);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = xv0.x; dx[1] = xv0.y; dx[2] = xv0.z; dx[3] = xv0.w;
                dx[4] = xv1.x; dx[5] = xv1.y; dx[6] = xv1.z; dx[7] = xv1.w;
"""
    else:
        x_load_body = """
                float4 xv0 = load_x4(xp);
                threadgroup float* dx = &sh.mat.x[m][x_col0];
                dx[0] = xv0.x; dx[1] = xv0.y; dx[2] = xv0.z; dx[3] = xv0.w;
"""

    if b_val == 4:
        w_decode_body = """
                uint h_off = (vi >> 1u) << 3u;
                uint sub   = vi & 1u;
                uint w_z0  = wp[h_off + sub];
                uint w_z1  = wp[h_off + 2u + sub];
                uint w_s   = wp[h_off + 4u + sub];
                uint w_a   = wp[h_off + 6u];
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                uint m_idx = (w_mq >> (vi * 5u)) & 31u;
                uint flip4 = (w_scf >> (16u + vi * 4u)) & 15u;
                uint b_mask, z0_mask;
                recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);
                float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + vi * 4u)) & 15u)]);
                decode_l5_16d_d8_4bpw_f32(
                    w_z0 >> 31u, b_mask, z0_mask, w_z1, w_s, flip4, w_lane, sc, &sh.mat.w[rn][w_lane * 16u]
                );
"""
    else:
        w_decode_body = """
                uint h_off = (vi >> 1u) * 6u;
                uint sub   = vi & 1u;
                uint w_z0  = wp[h_off + sub];
                uint w_s   = wp[h_off + 2u + sub];
                uint w_a   = wp[h_off + 4u];
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                uint m_idx = (w_mq >> (vi * 5u)) & 31u;
                uint flip4 = (w_scf >> (16u + vi * 4u)) & 15u;
                uint b_mask, z0_mask;
                recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);
                float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + vi * 4u)) & 15u)]);
                decode_l5_16d_d8_3bpw_f32(
                    w_z0 >> 31u, b_mask, z0_mask, w_s, flip4, w_lane, sc, &sh.mat.w[rn][w_lane * 16u]
                );
"""

    src = f"""
    constexpr uint BM = {bm}u;
    constexpr uint BN = {bn}u;
    constexpr uint STRIDE = {stride}u;
    constexpr uint SG_MT = {sg_mt}u;
    constexpr uint SG_NT = {sg_nt}u;

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * BM;
    if (t_start >= M) return;
    uint t_len = min(BM, M - t_start);
    uint n_base = threadgroup_position_in_grid.x * BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_m = sg >> 1u;
    uint sg_n = sg & 1u;
    uint num_groups = K >> 7u;

    union TGShared {{
        struct {{
            float x[BM][STRIDE];
            float w[BN][STRIDE];
        }} mat;
        float out[BM][BN];
    }};
    threadgroup TGShared sh;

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
    uint rn = tid >> 1u;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);

    for (uint g = 0u; g < num_groups; ++g) {{
        auto wp = fused + ((size_t)(row_valid ? row_g : 0u) * num_groups + g) * {wpg}u;
        uint w_scf = row_valid ? wp[{scf_idx}] : 0u;
        uint w_mq  = row_valid ? wp[{mq_idx}]  : 0u;
        uint lut_base = (w_scf >> 11u) & 16u;
        float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));

        #pragma unroll
        for (uint vi = 0u; vi < 4u; ++vi) {{
            uint k_off = (g << 7u) + (vi << 5u);
            for (uint m = x_row0; m < BM; m += {x_rows_per_pass}u) {{
                if (m < t_len) {{
                    auto xp = x + (size_t)(t_start + m) * K + k_off + x_col0;
{x_load_body}
                }} else {{
                    #pragma unroll
                    for (uint j = 0u; j < {x_chunk}u; ++j) sh.mat.x[m][x_col0 + j] = 0.0f;
                }}
            }}
            if (row_valid) {{
{w_decode_body}
            }} else {{
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) sh.mat.w[rn][w_lane * 16u + j] = 0.0f;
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
    kern = mx.fast.metal_kernel(
        name=f"l5_d8_{b_val}bpw_hm_mma_bm{bm}_{dtag}",
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_mma_header(),
        ensure_row_contiguous=True,
    )
    _MMA_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# 3B. Apple10 NAX Zero-`tg_x` BK=64 `NAXTile` (`Ws[BNx72]`, 0 B Spill, `fs-4x3t`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _L5D8NaxPlan:
    """Tile and execution plan for Apple10 NAX zero-``tg_x`` ``l5_d8_g128`` ``NAXTile`` kernels."""

    bm: int
    bn: int
    wm: int
    wn: int
    sk: int = 32
    unroll_mma: bool = False
    relaxed: bool = True
    bk_padded: int = L5_D8_NAX_BK_PADDED


def _select_l5_d8_nax_plan(m_rows: int, *, dense_bm: int | None = None) -> _L5D8NaxPlan:
    """Select empirically calibrated 0 B-spill Apple10 ``NAXTile`` plan for ``m_rows``.

    Calibrated on Base M5 (Apple10 NAX, `0 B` Mach-O field-14 stack spill, `max_t=1024`,
    `0` `const device` violations across `3bpw`/`4bpw` and `BF16`/`FP16`):
      - ``M <= 16`` (or ``dense_bm == 16``): ``BM=16, BN=32, 1x1 (32t, 4.5 KiB Ws)`` (`2.37x-2.64x`).
      - ``17..32``  (or ``dense_bm == 32``): ``BM=32, BN=64, 2x2 (128t, 9.0 KiB Ws)`` (`2.67x-2.92x`).
      - ``33..64``  (or ``dense_bm == 64``): ``BM=64, BN=64, 2x2 (128t, 9.0 KiB Ws)`` (`3.43x-3.80x`).
      - ``65..512`` (or ``dense_bm == 128``): ``BM=128, BN=64, 4x2 (256t, 9.0 KiB Ws)`` (`3.52x-4.41x`).
      - ``M > 512``: ``BM=64, BN=64, 2x2 (128t, 9.0 KiB Ws)`` (`4.07x-4.25x`, optimal TG packing).
    """
    if dense_bm is not None:
        bm = _validate_d8_int_not_bool(dense_bm, "dense_bm")
        if bm == 16:
            return _L5D8NaxPlan(bm=16, bn=32, wm=1, wn=1, sk=32, unroll_mma=True)
        if bm == 32:
            return _L5D8NaxPlan(bm=32, bn=64, wm=2, wn=2, sk=32, unroll_mma=True)
        if bm == 64:
            return _L5D8NaxPlan(bm=64, bn=64, wm=2, wn=2, sk=32, unroll_mma=False)
        if bm == 128:
            return _L5D8NaxPlan(bm=128, bn=64, wm=4, wn=2, sk=32, unroll_mma=False)
        raise ValueError(f"Unsupported dense_bm={bm} for NAXTile; expected one of (16, 32, 64, 128)")

    if m_rows <= 16:
        return _L5D8NaxPlan(bm=16, bn=32, wm=1, wn=1, sk=32, unroll_mma=True)
    if m_rows <= 32:
        return _L5D8NaxPlan(bm=32, bn=64, wm=2, wn=2, sk=32, unroll_mma=True)
    if m_rows <= 64:
        return _L5D8NaxPlan(bm=64, bn=64, wm=2, wn=2, sk=32, unroll_mma=False)
    if m_rows <= 512:
        return _L5D8NaxPlan(bm=128, bn=64, wm=4, wn=2, sk=32, unroll_mma=False)
    return _L5D8NaxPlan(bm=64, bn=64, wm=2, wn=2, sk=32, unroll_mma=False)


def _mpp_type_name(dtype: Any) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported dtype {dtype}")


def _build_d8_nax_header() -> str:
    """Build Metal 4 MPP header for Apple10 zero-``tg_x`` ``l5_d8_g128_{3,4}bpw`` ``NAXTile``."""
    global _NAX_HEADER_CACHE
    if _NAX_HEADER_CACHE is not None:
        return _NAX_HEADER_CACHE
    _NAX_HEADER_CACHE = f"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define D8_NAX_UNROLL _Pragma("clang loop unroll(full)")
#define D8_NAX_NO_UNROLL _Pragma("clang loop unroll(disable)")
{_d8_const_tables_msl()}
{_d8_load_helpers_msl()}

template <typename OpT>
inline void decode_d8_32d_4bpw_tg(
    uint h_bit,
    uint b_mask,
    uint z0_mask,
    uint z1_mask,
    uint s_mask,
    uint flip4,
    float sc,
    threadgroup OpT* dst
) {{
    float4 h_f = float4(h_bit ? 1.0f : 0.0f);
    float4 sc_f = float4(sc);
    threadgroup metal::vec<OpT, 4>* d4 = reinterpret_cast<threadgroup metal::vec<OpT, 4>*>(dst);
    D8_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2u;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, z14 = z1_mask >> sh, s4 = s_mask >> sh;
        float4 v = h_f;
        v += select(float4(0.0f), float4(2.0f),  bool4(b4  & 1u, b4  & 2u, b4  & 4u, b4  & 8u));
        v += select(float4(0.0f), float4(4.0f),  bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v += select(float4(0.0f), float4(8.0f),  bool4(z14 & 1u, z14 & 2u, z14 & 4u, z14 & 8u));
        v -= select(float4(0.0f), float4(16.0f), bool4(s4  & 1u, s4  & 2u, s4  & 4u, s4  & 8u));
        d4[ch] = metal::vec<OpT, 4>(v * sc_f);
    }}
    if (flip4 != 0u) {{
        uint hm   = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb   = hm | b_mask;
        uint hbz0 = hb | z0_mask;
        uint A4   = s_mask & ~(hbz0 | z1_mask);
        uint A3   = z1_mask ^ (s_mask & hbz0);
        uint A2   = z0_mask ^ (s_mask & hb);
        uint A1   = b_mask ^ (s_mask & hm);
        float hf  = h_bit ? 1.0f : 0.0f;
        D8_NAX_NO_UNROLL
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a4 = (A4 >> sh) & 0xFFu;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a3 != 0u) ? a3 : 0xFFu;
                uint m2 = mm & a2; mm = (m2 != 0u) ? m2 : mm;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a4 != 0u) ? a4 : mm;
                uint col = sh + ctz(mm);
                uint s_bit = (s_mask >> col) & 1u;
                float v = hf
                        + (((b_mask  >> col) & 1u) ? 2.0f : 0.0f)
                        + (((z0_mask >> col) & 1u) ? 4.0f : 0.0f)
                        + (((z1_mask >> col) & 1u) ? 8.0f : 0.0f)
                        + (s_bit ? 16.0f : -32.0f);
                dst[col] = static_cast<OpT>(v * sc);
            }}
        }}
    }}
}}

template <typename OpT>
inline void decode_d8_32d_3bpw_tg(
    uint h_bit,
    uint b_mask,
    uint z0_mask,
    uint s_mask,
    uint flip4,
    float sc,
    threadgroup OpT* dst
) {{
    float4 h_f = float4(h_bit ? 1.0f : 0.0f);
    float4 sc_f = float4(sc);
    threadgroup metal::vec<OpT, 4>* d4 = reinterpret_cast<threadgroup metal::vec<OpT, 4>*>(dst);
    D8_NAX_UNROLL
    for (uint ch = 0u; ch < 8u; ++ch) {{
        uint sh = ch << 2u;
        uint b4 = b_mask >> sh, z04 = z0_mask >> sh, s4 = s_mask >> sh;
        float4 v = h_f;
        v += select(float4(0.0f), float4(2.0f), bool4(b4  & 1u, b4  & 2u, b4  & 4u, b4  & 8u));
        v += select(float4(0.0f), float4(4.0f), bool4(z04 & 1u, z04 & 2u, z04 & 4u, z04 & 8u));
        v -= select(float4(0.0f), float4(8.0f), bool4(s4  & 1u, s4  & 2u, s4  & 4u, s4  & 8u));
        d4[ch] = metal::vec<OpT, 4>(v * sc_f);
    }}
    if (flip4 != 0u) {{
        uint hm = h_bit ? 0xFFFFFFFFu : 0u;
        uint hb = hm | b_mask;
        uint A3 = s_mask & ~(hb | z0_mask);
        uint A2 = z0_mask ^ (s_mask & hb);
        uint A1 = b_mask ^ (s_mask & hm);
        float hf = h_bit ? 1.0f : 0.0f;
        D8_NAX_NO_UNROLL
        for (uint blk = 0u; blk < 4u; ++blk) {{
            if ((flip4 >> blk) & 1u) {{
                uint sh = blk << 3u;
                uint a3 = (A3 >> sh) & 0xFFu;
                uint a2 = (A2 >> sh) & 0xFFu;
                uint a1 = (A1 >> sh) & 0xFFu;
                uint mm = (a2 != 0u) ? a2 : 0xFFu;
                uint m1 = mm & a1; mm = (m1 != 0u) ? m1 : mm;
                mm      = (a3 != 0u) ? a3 : mm;
                uint col = sh + ctz(mm);
                uint s_bit = (s_mask >> col) & 1u;
                float v = hf
                        + (((b_mask  >> col) & 1u) ? 2.0f : 0.0f)
                        + (((z0_mask >> col) & 1u) ? 4.0f : 0.0f)
                        + (s_bit ? 8.0f : -16.0f);
                dst[col] = static_cast<OpT>(v * sc);
            }}
        }}
    }}
}}

inline short2 d8_nax_get_coord(ushort simd_lid) {{
    const short qid = short(simd_lid >> 2u);
    const short fm = ((qid & 4) | (short(simd_lid >> 1u) & 3));
    const short fn = ((qid & 2) | (short(simd_lid) & 1)) * 4;
    return short2(fn, fm);
}}

template <typename OpT>
inline metal::vec<OpT, 4> d8_nax_load4(const device OpT* p) {{
    return *reinterpret_cast<const device metal::vec<OpT, 4>*>(p);
}}

template <typename OpT>
inline metal::vec<OpT, 4> d8_nax_load4(const constant OpT* p) {{
    return metal::vec<OpT, 4>(p[0], p[1], p[2], p[3]);
}}

template <typename OpT>
inline metal::vec<OpT, 4> d8_nax_load4(const device float* p) {{
    const float4 v = *reinterpret_cast<const device float4*>(p);
    return metal::vec<OpT, 4>(OpT(v.x), OpT(v.y), OpT(v.z), OpT(v.w));
}}

template <typename OpT>
inline metal::vec<OpT, 4> d8_nax_load4(const constant float* p) {{
    return metal::vec<OpT, 4>(OpT(p[0]), OpT(p[1]), OpT(p[2]), OpT(p[3]));
}}

template <typename OpT, typename InPtr>
inline void d8_nax_frag_load_dev_aligned(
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
    const metal::vec<OpT, 4> v0 = d8_nax_load4<OpT>(src + (size_t)r0 * ld + c);
    const metal::vec<OpT, 4> v1 = d8_nax_load4<OpT>(src + (size_t)r1 * ld + c);
    dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}}

template <typename OpT, typename InPtr>
inline void d8_nax_frag_load_dev_rows(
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
        const metal::vec<OpT, 4> v0 = d8_nax_load4<OpT>(src + (size_t)r0 * ld + c);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
    }} else {{
        dst[0] = OpT(0); dst[1] = OpT(0); dst[2] = OpT(0); dst[3] = OpT(0);
    }}
    if (r1 < lim_r) {{
        const metal::vec<OpT, 4> v1 = d8_nax_load4<OpT>(src + (size_t)r1 * ld + c);
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    }} else {{
        dst[4] = OpT(0); dst[5] = OpT(0); dst[6] = OpT(0); dst[7] = OpT(0);
    }}
}}

template <typename OpT, int LD>
inline void d8_nax_frag_load_tg(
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
inline void d8_nax_frag_store_dev_aligned(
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
    D8_NAX_UNROLL
    for (short j = 0; j < 4; ++j) {{
        p0[j] = static_cast<OutT>(src[j]);
        p1[j] = static_cast<OutT>(src[4 + j]);
    }}
}}

template <typename OutT>
inline void d8_nax_frag_store_dev_safe(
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
        D8_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {{
            if (c0 + j < lim_c) p0[j] = static_cast<OutT>(src[j]);
        }}
    }}
    if (r1 < lim_r) {{
        device OutT* p1 = dst + (size_t)r1 * ld + c0;
        D8_NAX_UNROLL
        for (short j = 0; j < 4; ++j) {{
            if (c0 + j < lim_c) p1[j] = static_cast<OutT>(src[4 + j]);
        }}
    }}
}}

template <typename AType, typename BType, bool RELAXED = true>
inline void d8_nax_mma_16x32x16(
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
    D8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_a[i] = A[i];
    }}
    D8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
    }}
    D8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }}
    gemm_op.run(ct_a, ct_b, ct_c);
    D8_NAX_UNROLL
    for (short i = 0; i < 8; ++i) {{
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }}
}}
"""
    return _NAX_HEADER_CACHE


def _build_l5_d8_naxtile_source(
    *,
    bpw: int,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    dtype: Any,
    unroll_mma: bool = False,
    relaxed: bool = True,
    bk_padded: int = L5_D8_NAX_BK_PADDED,
) -> tuple[str, str]:
    """Build zero-``tg_x`` ``BK=64`` scalar-register ``NAXTile`` MSL for ``l5_d8_g128_{3,4}bpw``.

    Zero ``const device`` bindings on read-only inputs (safe for ``<= 4 KiB`` MLX constant-buffer
    promotion), zero ``volatile`` stack slots (``0 B`` Mach-O Field-14 spill across all tile plans),
    zero signed left-shift UB, and exact row-isolated NaN/Inf/tiny-normal IEEE-754 semantics.
    """
    b_val = _validate_bpw(bpw)
    bm_i = _validate_d8_int_not_bool(bm, "bm")
    bn_i = _validate_d8_int_not_bool(bn, "bn")
    wm_i = _validate_d8_int_not_bool(wm, "wm")
    wn_i = _validate_d8_int_not_bool(wn, "wn")
    sk_i = _validate_d8_int_not_bool(sk, "sk")
    bk_pad_i = _validate_d8_int_not_bool(bk_padded, "bk_padded")

    if bm_i <= 0 or bn_i <= 0 or wm_i <= 0 or wn_i <= 0:
        raise ValueError(
            f"NAXTile dimensions must be positive, got bm={bm_i}, bn={bn_i}, wm={wm_i}, wn={wn_i}"
        )
    if bk_pad_i < 64 or (bk_pad_i % 8) != 0:
        raise ValueError(
            f"bk_padded must be >= 64 and divisible by 8 (16 B row alignment), got {bk_pad_i}"
        )
    if bm_i % (wm_i * 16) != 0 or bn_i % (wn_i * 16) != 0:
        raise ValueError(f"Invalid NAXTile ({bm_i}, {bn_i}) for WM={wm_i}, WN={wn_i}")
    if sk_i not in (16, 32):
        raise ValueError(f"Unsupported sk={sk_i}; expected 16 or 32")

    sm = bm_i // wm_i
    sn = bn_i // wn_i
    tm = sm // 16
    tn = sn // 16
    tk = sk_i // 16
    if tn % 2 != 0:
        raise ValueError(f"NAXTile 16x32x16 requires even TN=SN/16, got SN={sn} (TN={tn})")
    threads = wm_i * wn_i * 32
    if threads % bn_i != 0:
        raise ValueError(f"threads={threads} must be divisible by bn={bn_i}")
    tpr = threads // bn_i
    if tpr not in (1, 2, 4):
        raise ValueError(f"Unsupported threads_per_row={tpr}; expected 1, 2, or 4")

    op_t = "half" if dtype == mx.float16 else "bfloat"
    out_t = _mpp_type_name(dtype)
    rel_str = "true" if relaxed else "false"
    dtag = _dtype_tag(dtype)

    if tpr in (2, 4):
        active_w_threads = bn_i * 2
        if tpr == 4:
            if (active_w_threads % 32) != 0:
                raise ValueError(
                    f"tpr=4 requires active_w_threads=2*bn ({active_w_threads}) to be a multiple of 32 "
                    "for SIMD-uniform simd_shuffle_xor"
                )
            w_guard_open = f"            if (tid < {active_w_threads}u) {{\n"
            w_guard_close = "\n            }"
            rn_expr = f"(tid < {active_w_threads}u) ? (tid >> 1u) : 0u"
            rv_expr = f"(tid < {active_w_threads}u) && (row_g < N)"
        else:
            w_guard_open = ""
            w_guard_close = ""
            rn_expr = "tid >> 1u"
            rv_expr = "(row_g < N)"
        w_setup = f"""
    uint rn = {rn_expr};
    uint sub = tid & 1u;
    uint row_g = n_base + rn;
    bool row_valid = {rv_expr};
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_pad_i}u + (sub << 5u);
"""
        if b_val == 4:
            w_body = f"""{w_guard_open}            auto wp = fused + ((size_t)row_clamped * num_groups + g) * 16u;
            uint h_off = half_g << 3u;
            uint4 q = row_valid ? d8_load_u4(wp + h_off + (sub << 2u)) : uint4(0u);
            uint sh0 = simd_shuffle_xor((sub == 0u) ? q.y : q.x, 1u);
            uint sh1 = simd_shuffle_xor((sub == 0u) ? q.w : q.z, 1u);
            if (row_valid) {{
                uint w_scf = wp[7u];
                uint w_mq  = wp[15u];
                uint w_z0 = (sub == 0u) ? q.x : sh0;
                uint w_z1 = (sub == 0u) ? q.z : sh1;
                uint w_s  = (sub == 0u) ? sh0 : q.y;
                uint w_a  = (sub == 0u) ? sh1 : q.z;
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                uint vi = (half_g << 1u) | sub;
                uint m_idx = (w_mq >> (vi * 5u)) & 31u;
                uint flip4 = (w_scf >> (16u + (vi << 2u))) & 15u;
                uint b_mask, z0_mask;
                recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);
                float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                uint lut_base = (w_scf >> 11u) & 16u;
                float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi << 2u))) & 15u)]);
                decode_d8_32d_4bpw_tg<{op_t}>(w_z0 >> 31u, b_mask, z0_mask, w_z1, w_s, flip4, sc, dst_w);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
            }}{w_guard_close}"""
        else:
            w_body = f"""{w_guard_open}            auto wp = fused + ((size_t)row_clamped * num_groups + g) * 12u;
            uint h_off = half_g * 6u;
            uint2 a_pair = row_valid ? d8_load_u2(wp + h_off + (sub << 2u)) : uint2(0u);
            uint b_word = row_valid ? wp[h_off + 2u + sub] : 0u;
            uint recv_a = simd_shuffle_xor((sub == 0u) ? a_pair.y : a_pair.x, 1u);
            if (row_valid) {{
                uint w_scf = wp[5u];
                uint w_mq  = wp[11u];
                uint w_z0 = (sub == 0u) ? a_pair.x : recv_a;
                uint w_s  = b_word;
                uint w_a  = (sub == 0u) ? recv_a : a_pair.x;
                uint a_msg = (sub == 0u) ? (w_a & 0xFFFFu) : (w_a >> 16u);
                uint vi = (half_g << 1u) | sub;
                uint m_idx = (w_mq >> (vi * 5u)) & 31u;
                uint flip4 = (w_scf >> (16u + (vi << 2u))) & 15u;
                uint b_mask, z0_mask;
                recover_l5_const(a_msg, m_idx, (w_z0 & 0x7FFFFFFFu), b_mask, z0_mask);
                float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                uint lut_base = (w_scf >> 11u) & 16u;
                float sc = (vi == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi << 2u))) & 15u)]);
                decode_d8_32d_3bpw_tg<{op_t}>(w_z0 >> 31u, b_mask, z0_mask, w_s, flip4, sc, dst_w);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                wd4[0] = uint4(0u); wd4[1] = uint4(0u); wd4[2] = uint4(0u); wd4[3] = uint4(0u);
            }}{w_guard_close}"""
    else:
        w_setup = f"""
    uint rn = tid;
    uint row_g = n_base + rn;
    bool row_valid = (row_g < N);
    uint row_clamped = row_valid ? row_g : 0u;
    threadgroup {op_t}* dst_w = Ws + rn * {bk_pad_i}u;
"""
        if b_val == 4:
            w_body = f"""            if (row_valid) {{
                auto wp = fused + ((size_t)row_clamped * num_groups + g) * 16u;
                uint h_off = half_g << 3u;
                uint4 q0 = d8_load_u4(wp + h_off + 0u);
                uint4 q1 = d8_load_u4(wp + h_off + 4u);
                uint w_scf = (half_g == 0u) ? q1.w : wp[7u];
                uint w_mq  = (half_g == 0u) ? wp[15u] : q1.w;
                float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                uint lut_base = (w_scf >> 11u) & 16u;
                uint vi0 = half_g << 1u;
                uint vi1 = vi0 | 1u;
                uint b0, z00, b1, z01;
                recover_l5_const(q1.z & 0xFFFFu, (w_mq >> (vi0 * 5u)) & 31u, (q0.x & 0x7FFFFFFFu), b0, z00);
                float s_v0 = (vi0 == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi0 << 2u))) & 15u)]);
                decode_d8_32d_4bpw_tg<{op_t}>(q0.x >> 31u, b0, z00, q0.z, q1.x, (w_scf >> (16u + (vi0 << 2u))) & 15u, s_v0, dst_w);
                recover_l5_const(q1.z >> 16u, (w_mq >> (vi1 * 5u)) & 31u, (q0.y & 0x7FFFFFFFu), b1, z01);
                float s_v1 = sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi1 << 2u))) & 15u)];
                decode_d8_32d_4bpw_tg<{op_t}>(q0.y >> 31u, b1, z01, q0.w, q1.y, (w_scf >> (16u + (vi1 << 2u))) & 15u, s_v1, dst_w + 32u);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                D8_NAX_UNROLL
                for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
            }}"""
        else:
            w_body = f"""            if (row_valid) {{
                auto wp = fused + ((size_t)row_clamped * num_groups + g) * 12u;
                uint h_off = half_g * 6u;
                uint2 z_ab = d8_load_u2(wp + h_off + 0u);
                uint2 s_ab = d8_load_u2(wp + h_off + 2u);
                uint2 am   = d8_load_u2(wp + h_off + 4u);
                uint w_scf = (half_g == 0u) ? am.y : wp[5u];
                uint w_mq  = (half_g == 0u) ? wp[11u] : am.y;
                float sc0 = float(as_type<half>(ushort(w_scf & 0x7FFFu)));
                uint lut_base = (w_scf >> 11u) & 16u;
                uint vi0 = half_g << 1u;
                uint vi1 = vi0 | 1u;
                uint b0, z00, b1, z01;
                recover_l5_const(am.x & 0xFFFFu, (w_mq >> (vi0 * 5u)) & 31u, (z_ab.x & 0x7FFFFFFFu), b0, z00);
                float s_v0 = (vi0 == 0u) ? sc0 : (sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi0 << 2u))) & 15u)]);
                decode_d8_32d_3bpw_tg<{op_t}>(z_ab.x >> 31u, b0, z00, s_ab.x, (w_scf >> (16u + (vi0 << 2u))) & 15u, s_v0, dst_w);
                recover_l5_const(am.x >> 16u, (w_mq >> (vi1 * 5u)) & 31u, (z_ab.y & 0x7FFFFFFFu), b1, z01);
                float s_v1 = sc0 * SUBGAIN4_LUT[lut_base | ((w_mq >> (16u + (vi1 << 2u))) & 15u)];
                decode_d8_32d_3bpw_tg<{op_t}>(z_ab.y >> 31u, b1, z01, s_ab.y, (w_scf >> (16u + (vi1 << 2u))) & 15u, s_v1, dst_w + 32u);
            }} else {{
                threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst_w);
                D8_NAX_UNROLL
                for (uint z = 0u; z < 8u; ++z) wd4[z] = uint4(0u);
            }}"""

    # Python-unrolled named scalar registers (ZERO C-array Dtile[] stack spills and ZERO volatile stack slots!).
    d_decls = "\n".join(
        f"    metal::vec<float, 8> d_{mm}_{nn} = metal::vec<float, 8>(0.0f);"
        for mm in range(tm)
        for nn in range(tn)
    )

    def _emit_mma_body(aligned_x: bool) -> str:
        if not unroll_mma:
            lines: list[str] = [
                "            D8_NAX_NO_UNROLL",
                f"            for (int kk1 = 0; kk1 < 64; kk1 += {sk_i}) {{",
            ]
            for mm in range(tm):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> a_{mm}_{kk};")
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> b_{nn}_{kk};")
            for mm in range(tm):
                for kk in range(tk):
                    if aligned_x:
                        lines.append(
                            f"                d8_nax_frag_load_dev_aligned<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                d8_nax_frag_load_dev_rows<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + uint(kk1)), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(
                        f"                d8_nax_frag_load_tg<{op_t}, BK_PAD>("
                        f"b_{nn}_{kk}, Ws + (int(tn) * BK_PAD) + kk1, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(tk):
                        lines.append(
                            f"                d8_nax_mma_16x32x16<{op_t}, {op_t}, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
            return "\n".join(lines)

        lines = []
        for ks in range(0, 64, sk_i):
            lines.append("            {")
            for mm in range(tm):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> a_{mm}_{kk};")
                    if aligned_x:
                        lines.append(
                            f"                d8_nax_frag_load_dev_aligned<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}u), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}));"
                        )
                    else:
                        lines.append(
                            f"                d8_nax_frag_load_dev_rows<{op_t}>("
                            f"a_{mm}_{kk}, x_sg + (size_t)(k_off + {ks}u), int(K), "
                            f"sc_coord, short({mm * 16}), short({kk * 16}), sgp_sm);"
                        )
            for nn in range(tn):
                for kk in range(tk):
                    lines.append(f"                metal::vec<{op_t}, 8> b_{nn}_{kk};")
                    lines.append(
                        f"                d8_nax_frag_load_tg<{op_t}, BK_PAD>("
                        f"b_{nn}_{kk}, Ws + (int(tn) * BK_PAD) + {ks}, "
                        f"sc_coord, short({nn * 16}), short({kk * 16}));"
                    )
            for mm in range(tm):
                for nn in range(0, tn, 2):
                    for kk in range(tk):
                        lines.append(
                            f"                d8_nax_mma_16x32x16<{op_t}, {op_t}, {rel_str}>("
                            f"d_{mm}_{nn}, d_{mm}_{nn + 1}, a_{mm}_{kk}, b_{nn}_{kk}, b_{nn + 1}_{kk});"
                        )
            lines.append("            }")
        return "\n".join(lines)

    mma_aligned = _emit_mma_body(aligned_x=True)
    mma_tail = _emit_mma_body(aligned_x=False)
    store_aligned = "\n".join(
        f"            d8_nax_frag_store_dev_aligned<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, short({mm * 16}), short({nn * 16}));"
        for mm in range(tm)
        for nn in range(tn)
    )
    store_safe = "\n".join(
        f"            d8_nax_frag_store_dev_safe<OutT>(d_{mm}_{nn}, y_sg, int(N), sc_coord, short({mm * 16}), short({nn * 16}), sgp_sm, sgp_sn);"
        for mm in range(tm)
        for nn in range(tn)
    )

    src = f"""
    constexpr int BM = {bm_i};
    constexpr int BN = {bn_i};
    constexpr int BK_PAD = {bk_pad_i};
    constexpr short SM = {sm};
    constexpr short SN = {sn};
    using OutT = {out_t};

    uint N = params[0];
    uint K = params[1];
    uint M = params[2];
    uint t_start = threadgroup_position_in_grid.y * (uint)BM;
    if (t_start >= M) return;
    uint t_len = min((uint)BM, M - t_start);
    uint n_base = threadgroup_position_in_grid.x * (uint)BN;
    if (n_base >= N) return;

    uint tid = thread_index_in_threadgroup;
    ushort simd_lid = thread_index_in_simdgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint num_groups = K >> 7u;
    uint num_halves = K >> 6u;

    alignas(16) threadgroup {op_t} Ws[BN * BK_PAD];

    const short tm = SM * short(simd_gid / {wn_i}u);
    const short tn = SN * short(simd_gid % {wn_i}u);
    const short sgp_sm = short(clamp(int(t_len) - int(tm), 0, int(SM)));
    const short sgp_sn = short(clamp(int(N) - int(n_base + uint(tn)), 0, int(SN)));
    const bool sg_active = (sgp_sm > 0) && (sgp_sn > 0);
    const bool sg_aligned_m = (sgp_sm == SM);
    const bool sg_aligned_n = (sgp_sn == SN);
    const short2 sc_coord = d8_nax_get_coord(simd_lid);

    auto x_sg = x + (size_t)(t_start + uint(tm)) * K;

{d_decls}
{w_setup}
    const bool tgp_aligned = (t_len == (uint)BM) && (n_base + (uint)BN <= N);
    if (tgp_aligned) {{
        D8_NAX_NO_UNROLL
        for (uint h = 0u; h < num_halves; ++h) {{
            uint g = h >> 1u;
            uint half_g = h & 1u;
            uint k_off = h << 6u;
{w_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
{mma_aligned}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }} else {{
        D8_NAX_NO_UNROLL
        for (uint h = 0u; h < num_halves; ++h) {{
            uint g = h >> 1u;
            uint half_g = h & 1u;
            uint k_off = h << 6u;
{w_body}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {{
{mma_tail}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}

    if (sg_active) {{
        device OutT* y_sg = out + (size_t)(t_start + uint(tm)) * N + (n_base + uint(tn));
        if (sg_aligned_m && sg_aligned_n) {{
{store_aligned}
        }} else {{
{store_safe}
        }}
    }}
"""
    kname = (
        f"l5_d8_{b_val}bpw_naxtile_bm{bm_i}_bn{bn_i}_w{wm_i}x{wn_i}_sk{sk_i}"
        f"_u{int(unroll_mma)}_rel{int(relaxed)}_pad{bk_pad_i}_{dtag}"
    )
    return src, kname


def _get_l5_d8_naxtile_kernel(
    *,
    bpw: int,
    bm: int,
    bn: int,
    wm: int,
    wn: int,
    sk: int,
    dtype: Any,
    unroll_mma: bool = False,
    relaxed: bool = True,
    bk_padded: int = L5_D8_NAX_BK_PADDED,
) -> Any:
    b_val = _validate_bpw(bpw)
    dtag = _dtype_tag(dtype)
    key = (b_val, int(bm), int(bn), int(wm), int(wn), int(sk), dtag, bool(unroll_mma), bool(relaxed), int(bk_padded))
    kern = _NAX_TILE_KERNELS.get(key)
    if kern is not None:
        return kern
    src, kname = _build_l5_d8_naxtile_source(
        bpw=b_val,
        bm=bm,
        bn=bn,
        wm=wm,
        wn=wn,
        sk=sk,
        dtype=dtype,
        unroll_mma=unroll_mma,
        relaxed=relaxed,
        bk_padded=bk_padded,
    )
    kern = mx.fast.metal_kernel(
        name=kname,
        input_names=["x", "fused", "params"],
        output_names=["out"],
        source=src,
        header=_build_d8_nax_header(),
        ensure_row_contiguous=True,
    )
    _NAX_TILE_KERNELS[key] = kern
    return kern


def _run_l5_d8_nax(
    x_2d: Any,
    fused: Any,
    *,
    bpw: int,
    n_dim: int,
    k_dim: int,
    m_rows: int,
    dense_bm: int | None = None,
) -> Any:
    """Execute zero-``tg_x`` ``BK=64`` Apple10 ``NAXTile`` matmul for ``l5_d8_g128_{3,4}bpw``."""
    plan = _select_l5_d8_nax_plan(m_rows, dense_bm=dense_bm)
    threads = plan.wm * plan.wn * 32
    n_tgs = (n_dim + plan.bn - 1) // plan.bn
    m_tgs = (m_rows + plan.bm - 1) // plan.bm
    params = _get_u32_params(n_dim, k_dim, m_rows)
    kern = _get_l5_d8_naxtile_kernel(
        bpw=bpw,
        bm=plan.bm,
        bn=plan.bn,
        wm=plan.wm,
        wn=plan.wn,
        sk=plan.sk,
        dtype=x_2d.dtype,
        unroll_mma=plan.unroll_mma,
        relaxed=plan.relaxed,
        bk_padded=plan.bk_padded,
    )
    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        grid=(n_tgs * threads, m_tgs, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d


def _infer_l5_d8_fused_shape(fused: Any, bpw: int) -> tuple[int, int]:
    b_val = _validate_bpw(bpw)
    if fused.dtype != mx.uint32:
        raise ValueError(f"Expected uint32 fused weights, got {fused.dtype}")
    if fused.ndim != 2:
        raise ValueError(f"Expected 2D (N, K_words) fused weights, got shape {fused.shape}")
    wpg = L5_D8_WORDS_PER_G128[b_val]
    n_dim, k_words = int(fused.shape[0]), int(fused.shape[1])
    if k_words == 0 or (k_words % wpg != 0):
        raise ValueError(
            f"fused.shape[1]={k_words} must be a positive multiple of {wpg} for {l5_d8_codec_for_bpw(b_val)}"
        )
    return n_dim, (k_words // wpg) * L5_D8_GROUP_SIZE


def fwht128_mlx(x: Any) -> Any:
    """Orthogonal block-128 FWHT on MLX arrays (reuses `fwht64_metal` + pair butterfly)."""
    _require_mlx()
    from .e8_lattice import fwht64_metal

    orig_shape = x.shape
    k_dim = int(orig_shape[-1])
    if k_dim % 128 != 0:
        raise ValueError(f"fwht128_mlx requires last dim divisible by 128, got {k_dim}")
    if k_dim == 0 or x.size == 0:
        return x
    if not _metal_active():
        x_f32 = x.astype(mx.float32)  # guard: allow-fp32
        mx.eval(x_f32)  # guard: allow-eval
        return mx.array(fwht128_np(np.asarray(x_f32, dtype=np.float32)), dtype=mx.float32).astype(x.dtype)  # guard: allow-fp32
    y64 = fwht64_metal(x)
    y_pair = y64.reshape(*orig_shape[:-1], k_dim // 128, 2, 64)
    scale = mx.array(1.0 / math.sqrt(2.0), dtype=y64.dtype)
    lo = (y_pair[..., 0, :] + y_pair[..., 1, :]) * scale
    hi = (y_pair[..., 0, :] - y_pair[..., 1, :]) * scale
    return mx.stack([lo, hi], axis=-2).reshape(orig_shape)


def _l5_d8_qmm_cpu(x_2d: Any, fused: Any, *, bpw: int) -> Any:
    x_f32 = x_2d.astype(mx.float32)  # guard: allow-fp32
    mx.eval(x_f32, fused)  # guard: allow-eval
    w_deq = dequantize_l5_d8_g128_np(np.asarray(fused, dtype=np.uint32), bpw=bpw, decoder="bitparallel")
    y_np = np.asarray(x_f32, dtype=np.float32) @ w_deq.T
    return mx.array(y_np, dtype=mx.float32).astype(x_2d.dtype)  # guard: allow-fp32


def l5_d8_qmm(
    x_rot: Any,
    fused: Any,
    *,
    bpw: int = DEFAULT_L5_D8_BPW,
    backend: str = "auto",
    tiled_min_tokens: int = DEFAULT_L5_D8_TILED_MIN_TOKENS,
    dense_bm: int | None = None,
) -> Any:
    """Dense Half-Major v2 ``l5_d8_g128_{3,4}bpw`` quantized matrix multiply ``x_rot @ W_D8^T``.

    Dispatch policy:
      - Fail-closed validation: ``backend='nax'`` raises ``RuntimeError`` on non-Apple10 hosts
        (never silently falls back to Apple9 ``simdgroup_matrix``).
      - CPU default device / ``FAST_SILICON_CPU_ONLY=1``: exact pure-CPU NumPy dequantize + FP32
        matmul fallback.
      - Explicit ``backend == "nax"`` on Apple10: dispatches zero-``tg_x`` ``BK=64`` ``NAXTile``
        (``Ws[BNx72] <= 9.0 KiB``, ``0 B`` Mach-O stack spill) for all ``M >= 1``. Note that
        passing ``FP32`` inputs with explicit ``backend == "nax"`` casts NAX matmul operands to
        ``BF16`` (accumulating and writing ``FP32``), whereas ``backend == "auto"`` keeps ``FP32``
        on the exact FP32 QMV / MMA paths (``<= 1e-5`` parity).
      - ``M == 1`` (or explicit ``backend == "qmv"``):
          * ``BF16 / FP16``: zero-spill double-buffered ``4.25 KiB`` 15-bit integer-LUT QMV
            (`kl2_rn1_stream`, `152-169 GB/s` on M4 Pro).
          * ``FP32``: exact FP32 half-streamed ``B_sep`` QMV (`<= 1e-5` parity).
      - ``M in {2, 3, 4}`` (``BF16 / FP16``, ``dense_bm is None``, ``backend in {'auto', 'simdgroup'}``):
          * Zero-spill double-buffered ``4.25/8.50 KiB`` 15-bit integer MT-LUT kernel.
      - ``M >= 5`` (default ``DEFAULT_L5_D8_TILED_MIN_TOKENS = 5``) or explicit ``dense_bm``:
          * On Apple10 ``backend == "auto"`` (``BF16 / FP16``): zero-``tg_x`` ``BK=64`` ``NAXTile``
            (`BM=16/32/64/128`, `2.37x-4.41x` vs Apple9 ``simdgroup_matrix``).
          * On Apple9, ``backend == "simdgroup"``, or ``FP32``: Apple9
            ``simdgroup_matrix<float, 8, 8>`` ``BK=32`` ``2t/row`` (`BM=16` for ``M <= 16``,
            `BM=32` for ``M > 16``).
    """
    _require_mlx()
    b_val = _validate_bpw(bpw)
    eff_backend = _resolve_d8_backend(backend)
    tmin_i = _validate_d8_int_not_bool(tiled_min_tokens, "tiled_min_tokens")
    if x_rot.ndim < 1:
        raise ValueError(f"Expected x_rot with at least 1 dim (..., K), got shape {x_rot.shape}")
    _dtype_tag(x_rot.dtype)

    def _is_nax_auto_eligible() -> bool:
        return (
            eff_backend == "auto"
            and x_rot.dtype in (mx.bfloat16, mx.float16)
            and _is_apple10_nax()
            and _is_metal4_bf16_supported()
        )

    if dense_bm is not None:
        if isinstance(dense_bm, (bool, np.bool_)) or not isinstance(dense_bm, (int, np.integer)):
            raise ValueError(f"Expected integer dense_bm, got {dense_bm!r}")
        dbm_i = int(dense_bm)
        if dbm_i in (16, 32):
            dense_bm = dbm_i
        elif dbm_i in (64, 128) and (eff_backend == "nax" or _is_nax_auto_eligible()):
            dense_bm = dbm_i
        else:
            valid_str = "16, 32, 64, 128" if eff_backend == "nax" else "16, 32"
            raise ValueError(f"Expected dense_bm in (None, {valid_str}), got {dense_bm!r}")
    n_dim, k_dim = _infer_l5_d8_fused_shape(fused, b_val)
    if int(x_rot.shape[-1]) != k_dim:
        raise ValueError(f"x_rot last dim {x_rot.shape[-1]} != weight K={k_dim}")

    out_prefix = tuple(int(d) for d in x_rot.shape[:-1])
    m_rows = int(math.prod(out_prefix)) if out_prefix else 1
    if m_rows == 0 or n_dim == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_rot.dtype)

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(m_rows, k_dim)
    if not _metal_active():
        out_2d = _l5_d8_qmm_cpu(x_2d, fused, bpw=b_val)
        return out_2d.reshape(*out_prefix, n_dim)

    if _should_use_l5_d8_mt_lut(
        m_rows,
        x_2d.dtype,
        eff_backend=eff_backend,
        tiled_min_tokens=tmin_i,
        dense_bm=dense_bm,
    ):
        out_2d = _run_l5_d8_mt_lut(
            x_2d,
            fused,
            bpw=b_val,
            n_dim=n_dim,
            k_dim=k_dim,
            m_rows=m_rows,
        )
        return out_2d if out_prefix == (m_rows,) else out_2d.reshape(*out_prefix, n_dim)

    use_qmv = eff_backend == "qmv" or (
        eff_backend != "nax" and m_rows < max(1, tmin_i) and dense_bm is None
    )
    if use_qmv:
        if x_2d.dtype in (mx.bfloat16, mx.float16):
            tg_threads = 128
            rows_per_tg = 64  # 4 simds * 16 subs * RN=1
            n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
            multi = m_rows > 1
            params = _get_u32_params(n_dim, k_dim, m_rows) if multi else _get_u32_params(n_dim, k_dim)
            kern = _get_l5_d8_lut_qmv_kernel(b_val, multi_row=multi)
            x_in = x_2d if multi else x_2d.reshape(-1)
        else:
            tg_threads = 128
            rows_per_tg = 32  # 4 simds * 8 subs * RN=1
            n_tgs = (n_dim + rows_per_tg - 1) // rows_per_tg
            params = _get_u32_params(n_dim, k_dim, m_rows)
            kern = _get_l5_d8_f32_qmv_kernel(b_val)
            x_in = x_2d
        (out_2d,) = kern(
            inputs=[x_in, fused, params],
            template=[("T", x_2d.dtype)],
            grid=(n_tgs * tg_threads, m_rows, 1),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[x_2d.dtype],
        )
        return out_2d if out_prefix == (m_rows,) else out_2d.reshape(*out_prefix, n_dim)

    if eff_backend == "nax" or _is_nax_auto_eligible():
        out_2d = _run_l5_d8_nax(
            x_2d,
            fused,
            bpw=b_val,
            n_dim=n_dim,
            k_dim=k_dim,
            m_rows=m_rows,
            dense_bm=dense_bm,
        )
        return out_2d if out_prefix == (m_rows,) else out_2d.reshape(*out_prefix, n_dim)

    bn = 64
    bm = 16 if (dense_bm == 16 or (dense_bm is None and m_rows <= 16)) else 32
    n_tgs = (n_dim + bn - 1) // bn
    m_tgs = (m_rows + bm - 1) // bm
    params = _get_u32_params(n_dim, k_dim, m_rows)
    kern = _get_l5_d8_mma_kernel(b_val, bm, x_2d.dtype)
    (out_2d,) = kern(
        inputs=[x_2d, fused, params],
        grid=(n_tgs * 128, m_tgs, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[x_2d.dtype],
    )
    return out_2d.reshape(*out_prefix, n_dim)


# ---------------------------------------------------------------------------
# 4. Metal GPU Single-Pass Q_D8 Encoder (`quantize_l5_d8_g128_metal`)
# ---------------------------------------------------------------------------


def _get_sched_mx(schedule: tuple[tuple[float, float], ...]) -> Any:
    arr = _SCHED_CACHE.get(schedule)
    if arr is None:
        flat: list[float] = []
        for alpha, cap in schedule:
            flat.append(float(alpha))
            flat.append(float(cap))
        arr = mx.array(flat, dtype=mx.float32)  # guard: allow-fp32
        mx.eval(arr)  # guard: allow-eval
        if len(_SCHED_CACHE) < 64:
            _SCHED_CACHE[schedule] = arr
    return arr


def _normalize_d8_schedule(
    schedule: tuple[tuple[float, float], ...] | None, bpw: int
) -> tuple[tuple[float, float], ...]:
    if schedule is None:
        return DEFAULT_L5_D8_SCHEDULE_4BPW if bpw == 4 else DEFAULT_L5_D8_SCHEDULE_3BPW
    if not schedule:
        raise ValueError("schedule must be a non-empty sequence of (alpha, cap) pairs")
    out: list[tuple[float, float]] = []
    for pair in schedule:
        if len(pair) != 2:
            raise ValueError(f"Each schedule entry must be (alpha, cap), got {pair!r}")
        a, c = float(pair[0]), float(pair[1])
        if not (math.isfinite(a) and math.isfinite(c) and a > 0.0 and c > 0.0):
            raise ValueError(f"Schedule entries must be finite positive floats, got ({a}, {c})")
        out.append((a, c))
    return tuple(out)


def _build_d8_enc_header() -> str:
    global _ENC_HEADER_CACHE
    if _ENC_HEADER_CACHE is not None:
        return _ENC_HEADER_CACHE

    from .l5_lattice import L5_MAX_LEVEL, l5_coset_table, rm25_generator_matrix

    g25 = rm25_generator_matrix()
    _, u_masks, _, p_bits = l5_coset_table(L5_MAX_LEVEL)
    idx32 = np.arange(32, dtype=np.uint32)
    idx16 = np.arange(16, dtype=np.uint32)
    idx8 = np.arange(8, dtype=np.uint32)

    p_bits_mask = int(np.sum(p_bits.astype(np.uint32) << idx32))
    u_masks_str = ", ".join(f"0x{int(x):08x}u" for x in u_masks)
    sub4_s = _fmt_f32_array(L5_D8_SUBGAIN4_LUT)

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
constant float SUBGAIN4_LUT[32] = {{
    {sub4_s}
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

// Exact Minkowski gauge max_{{blk in 0..3}} (top1(|wn_b|) + top2(|wn_b|)) / d in 32-lane SIMD registers
inline float d8_minkowski_gauge_simd(float wn, float inv_denom) {{
    float m1 = metal::fabs(wn);
    float m2 = 0.0f;
    #pragma unroll
    for (uint s = 1u; s <= 4u; s <<= 1u) {{
        float o1 = simd_shuffle_xor(m1, s);
        float o2 = simd_shuffle_xor(m2, s);
        if (o1 > m1) {{
            m2 = max(m1, o2);
            m1 = o1;
        }} else {{
            m2 = max(m2, o1);
        }}
    }}
    return simd_max((m1 + m2) * inv_denom);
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


_D8_ENC_B2_4X2_BODY = r"""
            float shared_best = simd_min(best_err);
            float eps = max(2e-3f, 2e-4f * base);
            if (base - diff_l1 >= shared_best + eps) continue;
            uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

            float dv[16];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                float xlo = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
                float xhi = ((um >> (i + 16u)) & 1u) ? -tg_diff[sg][i + 16u] : tg_diff[sg][i + 16u];
                dv[i] = minsum_comb(xlo, xhi);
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
                float du_l1 = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    float xlo = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
                    float xhi = ((um >> (i + 16u)) & 1u) ? -tg_diff[sg][i + 16u] : tg_diff[sg][i + 16u];
                    float v_du = xlo + (((vm16 >> i) & 1u) ? -xhi : xhi);
                    du[i] = v_du;
                    du_l1 += fabs(v_du);
                }
                if (base - du_l1 < shared_best + eps) {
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
                        if (e_unc < shared_best + eps) {
                            uint cL = u8 | ((u8 ^ vm8) << 8u);
                            uint c_mask = cL | ((cL ^ vm16) << 16u);
                            uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                            if (nf == 0u) {
                                if (e_unc < best_err) {
                                    best_err = e_unc; best_h = h; best_cmask = c_mask; best_fidx = -1;
                                    if (e_unc < shared_best) shared_best = e_unc;
                                }
                            } else {
                                if (e_unc + d_lo < shared_best + eps) {
                                    uint b_mask = c_mask ^ um;
                                    int fidx = -1;
                                    float e = e_unc + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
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
                                    if (e_alt < best_err) {
                                        uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                                        uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                                        uint cMa = cLa | ((cLa ^ vm16) << 16u);
                                        best_err = e_alt; best_h = h; best_cmask = cMa; best_fidx = -1;
                                        if (e_alt < shared_best) shared_best = e_alt;
                                    }
                                }
                            }
                        }
                    }
                }
                shared_best = simd_min(best_err);
            }
"""


_D8_ENC_A2_EXACT_F16_BODY = r"""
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


def _build_l5_d8_enc_source(
    *,
    bpw: int,
    encoder_mode: str,
    fwht_mode: str,
    enable_coarse_bit: bool,
    num_sg: int = 4,
) -> tuple[str, str]:
    """Build single-pass Metal GPU ``Q_D8`` radial-clamped encoder MSL (Half-Major v2)."""
    b_val = _validate_bpw(bpw)
    enc_mode = _validate_d8_encoder_mode(encoder_mode)
    if fwht_mode not in ("none", "fwht64", "fwht128"):
        raise ValueError(f"Unsupported fwht_mode={fwht_mode!r}")

    body = _D8_ENC_B2_4X2_BODY if enc_mode == "fast" else _D8_ENC_A2_EXACT_F16_BODY
    denom = L5_D8_DENOM[b_val]
    inv_denom = 1.0 / float(denom)
    wpg = L5_D8_WORDS_PER_G128[b_val]

    if fwht_mode == "fwht64":
        fwht_code = """    fwht64_simd_inreg(w0, w1, lane);
    fwht64_simd_inreg(w2, w3, lane);"""
    elif fwht_mode == "fwht128":
        fwht_code = """    fwht64_simd_inreg(w0, w1, lane);
    fwht64_simd_inreg(w2, w3, lane);
    {
        constexpr float INV_SQRT2 = 0.7071067811865475f;
        float a0 = (w0 + w2) * INV_SQRT2, b0 = (w0 - w2) * INV_SQRT2;
        float a1 = (w1 + w3) * INV_SQRT2, b1 = (w1 - w3) * INV_SQRT2;
        w0 = a0; w2 = b0; w1 = a1; w3 = b1;
    }"""
    else:
        fwht_code = ""

    if b_val == 4:
        d8_shape_decode = """
            uint z0_bit = uint(my_z) & 1u;
            int t1 = (my_z - int(z0_bit)) / 2;
            uint z1_bit = uint(t1) & 1u;
            int t2 = (t1 - int(z1_bit)) / 2;
            uint s_bit = uint(t2) & 1u;
            int u_val = (t2 - int(s_bit)) / 2;
            uint f_bit = s_bit ^ (uint(u_val) & 1u);
            f_bit ^= simd_shuffle_xor(f_bit, 1u);
            f_bit ^= simd_shuffle_xor(f_bit, 2u);
            f_bit ^= simd_shuffle_xor(f_bit, 4u);
            uint flip4 = simd_or((((lane & 7u) == 0u) && (f_bit != 0u)) ? (1u << (lane >> 3u)) : 0u);
            int p_int = int(wh) + 2 * int(my_b) + 4 * my_z;
            int v_dec = int(wh) + 2 * int(my_b) + 4 * int(z0_bit) + 8 * int(z1_bit) - 16 * int(s_bit);
            uint abs_v = uint(v_dec < 0 ? -v_dec : v_dec);
            uint key = (abs_v << 3u) | (7u - (lane & 7u));
            key = max(key, simd_shuffle_xor(key, 1u));
            key = max(key, simd_shuffle_xor(key, 2u));
            key = max(key, simd_shuffle_xor(key, 4u));
            if (f_bit != 0u && (lane & 7u) == (7u - (key & 7u))) {
                v_dec += (s_bit != 0u) ? 32 : -32;
            }
            uint is_wrap = simd_or((v_dec != p_int) ? 1u : 0u);
"""
        z1_save_decl = "        uint bz1 = 0u;"
        z1_save_stmt = "                bz1 = z1_bit;"
        z1_pack_stmt = "        uint z1_u32 = simd_or((bz1 != 0u) ? (1u << lane) : 0u);"
        z1_arr_decl = "    threadgroup uint tg_z1[NUM_SG][4];"
        z1_arr_store = "            tg_z1[sg][vi] = z1_u32;"
        write_words = """        out_fused[off +  0u] = tg_z0[sg][0];
        out_fused[off +  1u] = tg_z0[sg][1];
        out_fused[off +  2u] = tg_z1[sg][0];
        out_fused[off +  3u] = tg_z1[sg][1];
        out_fused[off +  4u] = tg_s[sg][0];
        out_fused[off +  5u] = tg_s[sg][1];
        out_fused[off +  6u] = w_a01;
        out_fused[off +  7u] = w_scf;
        out_fused[off +  8u] = tg_z0[sg][2];
        out_fused[off +  9u] = tg_z0[sg][3];
        out_fused[off + 10u] = tg_z1[sg][2];
        out_fused[off + 11u] = tg_z1[sg][3];
        out_fused[off + 12u] = tg_s[sg][2];
        out_fused[off + 13u] = tg_s[sg][3];
        out_fused[off + 14u] = w_a23;
        out_fused[off + 15u] = w_mq;"""
    else:
        d8_shape_decode = """
            uint z0_bit = uint(my_z) & 1u;
            int t1 = (my_z - int(z0_bit)) / 2;
            uint s_bit = uint(t1) & 1u;
            int u_val = (t1 - int(s_bit)) / 2;
            uint f_bit = s_bit ^ (uint(u_val) & 1u);
            f_bit ^= simd_shuffle_xor(f_bit, 1u);
            f_bit ^= simd_shuffle_xor(f_bit, 2u);
            f_bit ^= simd_shuffle_xor(f_bit, 4u);
            uint flip4 = simd_or((((lane & 7u) == 0u) && (f_bit != 0u)) ? (1u << (lane >> 3u)) : 0u);
            int p_int = int(wh) + 2 * int(my_b) + 4 * my_z;
            int v_dec = int(wh) + 2 * int(my_b) + 4 * int(z0_bit) - 8 * int(s_bit);
            uint abs_v = uint(v_dec < 0 ? -v_dec : v_dec);
            uint key = (abs_v << 3u) | (7u - (lane & 7u));
            key = max(key, simd_shuffle_xor(key, 1u));
            key = max(key, simd_shuffle_xor(key, 2u));
            key = max(key, simd_shuffle_xor(key, 4u));
            if (f_bit != 0u && (lane & 7u) == (7u - (key & 7u))) {
                v_dec += (s_bit != 0u) ? 16 : -16;
            }
            uint is_wrap = simd_or((v_dec != p_int) ? 1u : 0u);
"""
        z1_save_decl = ""
        z1_save_stmt = ""
        z1_pack_stmt = ""
        z1_arr_decl = ""
        z1_arr_store = ""
        write_words = """        out_fused[off +  0u] = tg_z0[sg][0];
        out_fused[off +  1u] = tg_z0[sg][1];
        out_fused[off +  2u] = tg_s[sg][0];
        out_fused[off +  3u] = tg_s[sg][1];
        out_fused[off +  4u] = w_a01;
        out_fused[off +  5u] = w_scf;
        out_fused[off +  6u] = tg_z0[sg][2];
        out_fused[off +  7u] = tg_z0[sg][3];
        out_fused[off +  8u] = tg_s[sg][2];
        out_fused[off +  9u] = tg_s[sg][3];
        out_fused[off + 10u] = w_a23;
        out_fused[off + 11u] = w_mq;"""

    coarse_limit = "2u" if enable_coarse_bit else "1u"
    exact_e_decls = (
        "    threadgroup float tg_e0[NUM_SG][32];\n    threadgroup float tg_e1[NUM_SG][32];\n"
        if enc_mode == "exact"
        else ""
    )
    exact_e_stores = (
        "                tg_e0[sg][lane] = e0_my;\n                tg_e1[sg][lane] = e1_my;\n"
        if enc_mode == "exact"
        else ""
    )

    src = f"""
    constexpr uint NUM_SG = {num_sg}u;
    threadgroup float tg_diff[NUM_SG][32];
{exact_e_decls}    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];
    threadgroup float tg_w[NUM_SG][4][32];
    threadgroup uint tg_z0[NUM_SG][4];
    threadgroup uint tg_s[NUM_SG][4];
    threadgroup uint tg_a[NUM_SG][4];
    threadgroup uint tg_m[NUM_SG][4];
    threadgroup uint tg_flip[NUM_SG][4];
    threadgroup float tg_wy[NUM_SG][4];
    threadgroup float tg_yy[NUM_SG][4];
    threadgroup float tg_s4[NUM_SG][4];
{z1_arr_decl}

    uint n_groups = params[0];
    uint n_sched = params[1];

    uint tid = thread_position_in_grid.x;
    uint g = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (g >= n_groups) return;

    float ww_tot;
    {{
        size_t base_w = (size_t)g * 128u + lane;
        float w0 = float(w_in[base_w]);
        float w1 = float(w_in[base_w + 32u]);
        float w2 = float(w_in[base_w + 64u]);
        float w3 = float(w_in[base_w + 96u]);
{fwht_code}
        ww_tot = simd_sum(w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3);
        tg_w[sg][0][lane] = w0;
        tg_w[sg][1][lane] = w1;
        tg_w[sg][2][lane] = w2;
        tg_w[sg][3][lane] = w3;
    }}

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;
    uint wrap_cnt = 0u;

    for (uint vi = 0u; vi < 4u; ++vi) {{
        float wv = tg_w[sg][vi][lane];
        float v_ss = simd_sum(wv * wv);
        float v_rms = metal::sqrt(v_ss * (1.0f / 32.0f));
        float wn = (v_rms > 0.0f) ? (wv / max(v_rms, 1e-38f)) : 0.0f;
        float g_wn = d8_minkowski_gauge_simd(wn, {inv_denom:.9f}f);

        float best_v_err = INFINITY;
        uint bz0 = 0u;
{z1_save_decl}
        uint bs = 0u, bh = 0u, bm = 0u, bcm = 0u, bflip4 = 0u, bwrap = 0u;
        float bwy = 0.0f, byy = 0.0f, bsopt = 0.0f;

        for (uint si = 0u; si < n_sched; ++si) {{
            float alpha = sched[si * 2u];
            float cap = sched[si * 2u + 1u];
            float eff_alpha = min(alpha, cap / max(g_wn, 1e-12f));
            float v_my = wn * eff_alpha;

            int z0_h0 = 0, z0_h1 = 0, z1_h0 = 0, z1_h1 = 0;
            char s0_h0 = 1, s0_h1 = 1, s1_h0 = 1, s1_h1 = 1;
            float best_err = INFINITY;
            uint best_h = 0u;
            uint best_cmask = 0u;
            int best_fidx = -1;

            for (uint h = 0u; h < 2u; ++h) {{
                float y = v_my - float(h);
                float u0 = 0.25f * y;
                float u1 = u0 - 0.5f;
                float z0f = metal::rint(u0);
                float z1f = metal::rint(u1);
                float res0 = 4.0f * z0f - y;
                float res1 = (2.0f + 4.0f * z1f) - y;
                float e0_my = res0 * res0;
                float e1_my = res1 * res1;

                float c0_p = 16.0f + 8.0f * res0;
                float c0_m = 16.0f - 8.0f * res0;
                bool u0_p = (c0_p <= c0_m);
                float d0_my = u0_p ? c0_p : c0_m;

                float c1_p = 16.0f + 8.0f * res1;
                float c1_m = 16.0f - 8.0f * res1;
                bool u1_p = (c1_p <= c1_m);
                float d1_my = u1_p ? c1_p : c1_m;

                int z0i = int(z0f);
                int z1i = int(z1f);
                if (h == 0u) {{
                    z0_h0 = z0i; z1_h0 = z1i;
                    s0_h0 = u0_p ? char(1) : char(-1);
                    s1_h0 = u1_p ? char(1) : char(-1);
                }} else {{
                    z0_h1 = z0i; z1_h1 = z1i;
                    s0_h1 = u0_p ? char(1) : char(-1);
                    s1_h1 = u1_p ? char(1) : char(-1);
                }}

                float diff_my = 0.5f * (e1_my - e0_my);
                tg_diff[sg][lane] = diff_my;
{exact_e_stores}                tg_d0[sg][lane] = d0_my;
                tg_d1[sg][lane] = d1_my;

                float base = simd_sum(0.5f * (e0_my + e1_my));
                float diff_l1 = simd_sum(fabs(diff_my));
                (void)diff_l1;
                float d_lo = simd_min(min(d0_my, d1_my));
                uint p0_mask = simd_or(((uint(z0i) & 1u) != 0u) ? (1u << lane) : 0u);
                uint p1_mask = simd_or(((uint(z1i) & 1u) != 0u) ? (1u << lane) : 0u);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                uint dp_mask = p0_mask ^ p1_mask;
                uint mu = dp_mask ^ um;
                uint pi_m = ((popcount(p0_mask) ^ pm_bit ^ popcount(um & dp_mask)) & 1u);
{body}
            }}

            float g_min_err = simd_min(best_err);
            uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
            uint win_lane = ctz(win_mask);
            uint wh = simd_shuffle(best_h, win_lane);
            uint wcm = simd_shuffle(best_cmask, win_lane);
            int wfidx = simd_shuffle(best_fidx, win_lane);

            uint wbm = wcm ^ U_MASKS[win_lane];
            uint my_b = (wbm >> lane) & 1u;
            int my_z = (wh == 0u) ? (my_b ? z1_h0 : z0_h0) : (my_b ? z1_h1 : z0_h1);
            if (int(lane) == wfidx) {{
                my_z += int((wh == 0u) ? (my_b ? s1_h0 : s0_h0) : (my_b ? s1_h1 : s0_h1));
            }}
{d8_shape_decode}
            float vf = float(v_dec);
            float wy = simd_sum(wv * vf);
            float yy = simd_sum(vf * vf);
            float s_opt = (yy > 1e-12f) ? (wy / yy) : 0.0f;
            float s_f16 = float(half(clamp(s_opt, 0.0f, 65504.0f)));
            float diff_v = wv - vf * s_f16;
            float err_v = simd_sum(diff_v * diff_v);
            if (err_v < best_v_err) {{
                best_v_err = err_v;
                bz0 = z0_bit;
{z1_save_stmt}
                bs = s_bit;
                bh = wh;
                bm = win_lane;
                bcm = wcm;
                bflip4 = flip4;
                bwrap = is_wrap;
                bwy = wy;
                byy = yy;
                bsopt = max(s_opt, 0.0f);
            }}
        }}

        uint z0_lsb31 = simd_or(((bz0 != 0u) && (lane < 31u)) ? (1u << lane) : 0u);
{z1_pack_stmt}
        uint s_u32 = simd_or((bs != 0u) ? (1u << lane) : 0u);
        if (lane == 0u) {{
            tg_z0[sg][vi] = z0_lsb31 | ((bh & 1u) << 31u);
{z1_arr_store}
            tg_s[sg][vi] = s_u32;
            tg_a[sg][vi] = c_mask_to_rm_msg(bcm);
            tg_m[sg][vi] = bm;
            tg_flip[sg][vi] = bflip4;
            tg_wy[sg][vi] = bwy;
            tg_yy[sg][vi] = byy;
            tg_s4[sg][vi] = bsopt;
            wrap_cnt += bwrap;
        }}
    }}

    if (lane == 0u) {{
        float g_wy0 = tg_wy[sg][0], g_wy1 = tg_wy[sg][1], g_wy2 = tg_wy[sg][2], g_wy3 = tg_wy[sg][3];
        float g_yy0 = tg_yy[sg][0], g_yy1 = tg_yy[sg][1], g_yy2 = tg_yy[sg][2], g_yy3 = tg_yy[sg][3];
        float g_s4_0 = tg_s4[sg][0], g_s4_1 = tg_s4[sg][1], g_s4_2 = tg_s4[sg][2], g_s4_3 = tg_s4[sg][3];
        float g_wy[4] = {{ g_wy0, g_wy1, g_wy2, g_wy3 }};
        float g_yy[4] = {{ g_yy0, g_yy1, g_yy2, g_yy3 }};
        float g_s4[4] = {{ g_s4_0, g_s4_1, g_s4_2, g_s4_3 }};

        float s0_ref;
        if (g_s4[0] > 1e-12f) {{
            s0_ref = g_s4[0];
        }} else {{
            float log_sum = 0.0f;
            uint cnt = 0u;
            for (uint j = 1u; j < 4u; ++j) {{
                if (g_s4[j] > 1e-12f) {{
                    log_sum += metal::log2(max(g_s4[j], 1e-30f));
                    cnt += 1u;
                }}
            }}
            s0_ref = (cnt > 0u) ? metal::exp2(log_sum / float(cnt)) : 1e-12f;
        }}
        s0_ref = max(s0_ref, 1e-30f);

        float best_d_err = INFINITY;
        half best_s0 = half(0.0h);
        uint best_q1 = 0u, best_q2 = 0u, best_q3 = 0u;
        uint best_coarse = 0u;

        for (uint coarse = 0u; coarse < {coarse_limit}; ++coarse) {{
            float step_inv = (coarse != 0u) ? 4.0f : 8.0f;
            uint lut_base = coarse << 4u;
            uint q_u[4];
            float ratios[4];
            q_u[0] = 0u;
            ratios[0] = 1.0f;
            for (uint j = 1u; j < 4u; ++j) {{
                float log2_r = metal::log2(max(g_s4[j], 1e-30f) / s0_ref);
                int q_s = int(clamp(metal::rint(log2_r * step_inv), -8.0f, 7.0f));
                q_u[j] = uint(q_s & 15);
                ratios[j] = SUBGAIN4_LUT[lut_base | q_u[j]];
            }}
            for (uint it = 0u; it < 2u; ++it) {{
                float num = g_wy[0] + g_wy[1] * ratios[1] + g_wy[2] * ratios[2] + g_wy[3] * ratios[3];
                float den = g_yy[0]
                          + g_yy[1] * (ratios[1] * ratios[1])
                          + g_yy[2] * (ratios[2] * ratios[2])
                          + g_yy[3] * (ratios[3] * ratios[3]);
                half s0_h = half(clamp((den > 1e-30f) ? (num / den) : 0.0f, 0.0f, 65504.0f));
                float s0_f = float(s0_h);
                for (uint j = 1u; j < 4u; ++j) {{
                    uint best_u = 0u;
                    float best_ej = INFINITY;
                    for (uint u = 0u; u < 16u; ++u) {{
                        float cs = s0_f * SUBGAIN4_LUT[lut_base | u];
                        float ej = cs * (cs * g_yy[j] - 2.0f * g_wy[j]);
                        if (ej < best_ej) {{ best_ej = ej; best_u = u; }}
                    }}
                    q_u[j] = best_u;
                    ratios[j] = SUBGAIN4_LUT[lut_base | best_u];
                }}
            }}
            float num = g_wy[0] + g_wy[1] * ratios[1] + g_wy[2] * ratios[2] + g_wy[3] * ratios[3];
            float den = g_yy[0]
                      + g_yy[1] * (ratios[1] * ratios[1])
                      + g_yy[2] * (ratios[2] * ratios[2])
                      + g_yy[3] * (ratios[3] * ratios[3]);
            half s0_h = half(clamp((den > 1e-30f) ? (num / den) : 0.0f, 0.0f, 65504.0f));
            float s0_f = float(s0_h);
            float d_err = s0_f * (s0_f * g_yy[0] - 2.0f * g_wy[0]);
            for (uint j = 1u; j < 4u; ++j) {{
                float cs = s0_f * SUBGAIN4_LUT[lut_base | q_u[j]];
                d_err += cs * (cs * g_yy[j] - 2.0f * g_wy[j]);
            }}
            if (d_err < best_d_err) {{
                best_d_err = d_err;
                best_s0 = s0_h;
                best_q1 = q_u[1];
                best_q2 = q_u[2];
                best_q3 = q_u[3];
                best_coarse = coarse;
            }}
        }}

        uint sc_u15 = uint(as_type<ushort>(best_s0)) & 0x7FFFu;
        uint w_scf = sc_u15
                   | ((best_coarse & 1u) << 15u)
                   | ((tg_flip[sg][0] & 15u) << 16u)
                   | ((tg_flip[sg][1] & 15u) << 20u)
                   | ((tg_flip[sg][2] & 15u) << 24u)
                   | ((tg_flip[sg][3] & 15u) << 28u);
        uint w_a01 = (tg_a[sg][0] & 0xFFFFu) | ((tg_a[sg][1] & 0xFFFFu) << 16u);
        uint w_a23 = (tg_a[sg][2] & 0xFFFFu) | ((tg_a[sg][3] & 0xFFFFu) << 16u);
        uint w_mq  = (tg_m[sg][0] & 31u)
                   | ((tg_m[sg][1] & 31u) << 5u)
                   | ((tg_m[sg][2] & 31u) << 10u)
                   | ((tg_m[sg][3] & 31u) << 15u)
                   | ((best_q1 & 15u) << 20u)
                   | ((best_q2 & 15u) << 24u)
                   | ((best_q3 & 15u) << 28u);

        size_t off = (size_t)g * {wpg}u;
{write_words}
        size_t soff = (size_t)g * 4u;
        stats[soff + 0u] = ww_tot;
        stats[soff + 1u] = max(0.0f, ww_tot + best_d_err);
        stats[soff + 2u] = float(wrap_cnt) * 0.25f;
        stats[soff + 3u] = float(best_coarse);
    }}
"""
    tag = f"l5_d8_enc_{b_val}bpw_{enc_mode}_{fwht_mode}_c{int(enable_coarse_bit)}_sg{num_sg}"
    return src, tag


def _get_l5_d8_enc_kernel(
    *,
    bpw: int,
    encoder_mode: str,
    fwht_mode: str,
    enable_coarse_bit: bool,
    num_sg: int = 4,
) -> Any:
    key = (bpw, encoder_mode, fwht_mode, bool(enable_coarse_bit), int(num_sg))
    kern = _ENC_KERNELS.get(key)
    if kern is not None:
        return kern
    src, tag = _build_l5_d8_enc_source(
        bpw=bpw,
        encoder_mode=encoder_mode,
        fwht_mode=fwht_mode,
        enable_coarse_bit=enable_coarse_bit,
        num_sg=num_sg,
    )
    kern = mx.fast.metal_kernel(
        name=tag,
        input_names=["w_in", "sched", "params"],
        output_names=["out_fused", "stats"],
        source=src,
        header=_build_d8_enc_header(),
        ensure_row_contiguous=True,
    )
    _ENC_KERNELS[key] = kern
    return kern


def _quantize_l5_d8_gpu_chunk(
    w_2d: Any,
    *,
    bpw: int,
    input_transform: str,
    encoder_mode: str,
    enable_coarse_bit: bool,
    rht_sign_bits: Any | None,
    rht_seed: int,
    rht_block_size: int,
    schedule: tuple[tuple[float, float], ...],
    return_stats: bool,
) -> tuple[Any, float, float, float, float, int]:
    n_rows, k_dim = int(w_2d.shape[0]), int(w_2d.shape[1])
    num_g128_per_row = k_dim // L5_D8_GROUP_SIZE
    total_groups = n_rows * num_g128_per_row
    wpg = L5_D8_WORDS_PER_G128[bpw]

    if input_transform == "rht4096":
        from .l5_metal import make_rht_sign_bits, rht4096_metal

        eff_sb = (
            make_rht_sign_bits(rht_block_size, seed=rht_seed)
            if rht_sign_bits is None
            else rht_sign_bits
        )
        w_in = rht4096_metal(
            w_2d,
            sign_bits=eff_sb,
            seed=rht_seed,
            block_size=rht_block_size,
            out_dtype=mx.float32,  # guard: allow-fp32
        )
        fwht_mode = "none"
    else:
        w_in = w_2d
        fwht_mode = input_transform

    if w_in.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        w_in = w_in.astype(mx.float32)  # guard: allow-fp32

    sched_mx = _get_sched_mx(schedule)
    params_mx = _get_u32_params(total_groups, len(schedule))

    num_sg = 4
    tg = num_sg * 32
    grid_x = ((total_groups * 32 + tg - 1) // tg) * tg
    kern = _get_l5_d8_enc_kernel(
        bpw=bpw,
        encoder_mode=encoder_mode,
        fwht_mode=fwht_mode,
        enable_coarse_bit=enable_coarse_bit,
        num_sg=num_sg,
    )
    out_fused, stats = kern(  # guard: allow-fp32
        inputs=[w_in.reshape(total_groups, L5_D8_GROUP_SIZE), sched_mx, params_mx],
        template=[("T", w_in.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_rows, num_g128_per_row * wpg), (total_groups, 4)],
        output_dtypes=[mx.uint32, mx.float32],  # guard: allow-fp32
    )
    if not return_stats:
        mx.eval(out_fused)  # guard: allow-eval
        return out_fused, 0.0, 0.0, 0.0, 0.0, total_groups

    sig_sum = mx.sum(stats[:, 0])
    err_sum = mx.sum(stats[:, 1])
    wrap_sum = mx.sum(stats[:, 2])
    coarse_sum = mx.sum(stats[:, 3])
    mx.eval(out_fused, sig_sum, err_sum, wrap_sum, coarse_sum)  # guard: allow-eval
    return (
        out_fused,
        float(sig_sum.item()),
        float(err_sum.item()),
        float(wrap_sum.item()),
        float(coarse_sum.item()),
        total_groups,
    )


@dataclass(frozen=True)
class L5D8QuantStats:
    """Quantization quality and bitrate summary for an ``l5_d8_g128_{3,4}bpw`` weight matrix."""

    codec: str
    bpw: float
    sig_sq: float
    err_sq: float
    sqnr_db: float
    wrap_rate: float
    coarse_frac: float
    quant_sec: float


def quantize_l5_d8_g128_metal(
    w: Any,
    *,
    bpw: int = DEFAULT_L5_D8_BPW,
    input_transform: str = "fwht64",
    encoder_mode: str = "fast",
    enable_coarse_bit: bool = True,
    rht_sign_bits: Any | None = None,
    rht_seed: int = DEFAULT_L5_D8_RHT_SEED,
    rht_block_size: int = DEFAULT_L5_D8_RHT_BLOCK_SIZE,
    schedule: tuple[tuple[float, float], ...] | None = None,
    chunk_rows: int = 8192,
    return_stats: bool = False,
) -> Any:
    """Single-pass Metal GPU ``Q_D8`` encoder for Half-Major v2 ``l5_d8_g128_{3,4}bpw`` weights.

    Runs the 32-lane SIMDgroup Plotkin-Dumer ``B2_4x2`` (``encoder_mode='fast'``) or exact
    quarter-FHT (``encoder_mode='exact'``) unbounded ``L_5`` CVP + ``Q_{d D_8}^4`` Voronoi shaping
    + fine/coarse ``w_scf[15]`` sub-gain search directly on Metal GPU when active, with clean
    pure-CPU fallback via ``quantize_l5_d8_g128_np`` when default device is CPU.
    """
    _require_mlx()
    b_val = _validate_bpw(bpw)
    in_tf = _validate_d8_input_transform(input_transform)
    enc_mode = _validate_d8_encoder_mode(encoder_mode)
    eff_sched = _normalize_d8_schedule(schedule, b_val)
    rht_blk = _validate_d8_rht_block_size(rht_block_size)
    rht_s = _validate_d8_int_not_bool(rht_seed, "rht_seed")
    chunk_r = _validate_d8_int_not_bool(chunk_rows, "chunk_rows")

    w_mx = w if isinstance(w, mx.array) else mx.array(w)
    if w_mx.ndim != 2:
        raise ValueError(f"Expected 2D (N, K) weight tensor, got shape {w_mx.shape}")
    n_rows, k_dim = int(w_mx.shape[0]), int(w_mx.shape[1])
    if not is_l5_d8_eligible_k(k_dim):
        raise ValueError(
            f"K={k_dim} must be >= 128 and divisible by 128 for {l5_d8_codec_for_bpw(b_val)}"
        )
    if in_tf == "rht4096" and k_dim % rht_blk != 0:
        raise ValueError(f"K={k_dim} must be divisible by rht_block_size={rht_blk}")

    wpg = L5_D8_WORDS_PER_G128[b_val]
    out_words = (k_dim // L5_D8_GROUP_SIZE) * wpg
    if n_rows == 0:
        empty = mx.zeros((0, out_words), dtype=mx.uint32)
        if not return_stats:
            return empty
        return empty, L5D8QuantStats(
            codec=l5_d8_codec_for_bpw(b_val),
            bpw=float(b_val),
            sig_sq=0.0,
            err_sq=0.0,
            sqnr_db=0.0,
            wrap_rate=0.0,
            coarse_frac=0.0,
            quant_sec=0.0,
        )

    t0 = time.perf_counter()
    if _metal_active():
        eff_sb = rht_sign_bits
        if in_tf == "rht4096" and eff_sb is None:
            from .l5_metal import make_rht_sign_bits

            eff_sb = make_rht_sign_bits(rht_blk, seed=rht_s)
        if chunk_r <= 0 or chunk_r >= n_rows:
            fused_mx, sig_v, err_v, wrap_s, coarse_s, g_tot = _quantize_l5_d8_gpu_chunk(
                w_mx,
                bpw=b_val,
                input_transform=in_tf,
                encoder_mode=enc_mode,
                enable_coarse_bit=enable_coarse_bit,
                rht_sign_bits=eff_sb,
                rht_seed=rht_s,
                rht_block_size=rht_blk,
                schedule=eff_sched,
                return_stats=return_stats,
            )
        else:
            parts: list[Any] = []
            sig_v = 0.0
            err_v = 0.0
            wrap_s = 0.0
            coarse_s = 0.0
            g_tot = 0
            for r0 in range(0, n_rows, chunk_r):
                r1 = min(n_rows, r0 + chunk_r)
                f_p, s_p, e_p, w_p, c_p, g_p = _quantize_l5_d8_gpu_chunk(
                    w_mx[r0:r1],
                    bpw=b_val,
                    input_transform=in_tf,
                    encoder_mode=enc_mode,
                    enable_coarse_bit=enable_coarse_bit,
                    rht_sign_bits=eff_sb,
                    rht_seed=rht_s,
                    rht_block_size=rht_blk,
                    schedule=eff_sched,
                    return_stats=return_stats,
                )
                parts.append(f_p)
                sig_v += s_p
                err_v += e_p
                wrap_s += w_p
                coarse_s += c_p
                g_tot += g_p
            fused_mx = mx.concatenate(parts, axis=0)
            mx.eval(fused_mx)  # guard: allow-eval
        t1 = time.perf_counter()
        if not return_stats:
            return fused_mx
        sqnr = 10.0 * math.log10(sig_v / max(err_v, 1e-30)) if sig_v > 0.0 else 0.0
        return fused_mx, L5D8QuantStats(
            codec=l5_d8_codec_for_bpw(b_val),
            bpw=float(b_val),
            sig_sq=sig_v,
            err_sq=err_v,
            sqnr_db=sqnr,
            wrap_rate=wrap_s / max(g_tot, 1),
            coarse_frac=coarse_s / max(g_tot, 1),
            quant_sec=t1 - t0,
        )

    # Pure-CPU fallback via quantize_l5_d8_g128_np (never touches Metal under FAST_SILICON_CPU_ONLY=1)
    if in_tf == "rht4096":
        from .l5_metal import _rht_cpu, make_rht_sign_bits

        eff_sb = (
            make_rht_sign_bits(rht_blk, seed=rht_s)
            if rht_sign_bits is None
            else rht_sign_bits
        )
        w_rot = _rht_cpu(
            w_mx,
            eff_sb,
            block_size=rht_blk,
            inverse=False,
            out_dtype=mx.float32,  # guard: allow-fp32
        )
        mx.eval(w_rot)  # guard: allow-eval
        w_np = np.asarray(w_rot, dtype=np.float32)
        fwht_block = 0
    else:
        w_f32 = w_mx.astype(mx.float32)  # guard: allow-fp32
        mx.eval(w_f32)  # guard: allow-eval
        w_np = np.asarray(w_f32, dtype=np.float32)
        fwht_block = 64 if in_tf == "fwht64" else (128 if in_tf == "fwht128" else 0)

    packed_np, qstats = quantize_l5_d8_g128_np(
        w_np,
        bpw=b_val,
        fwht_block=fwht_block,
        mode=enc_mode,
        enable_coarse_bit=enable_coarse_bit,
        schedule=eff_sched,
        return_stats=True,
    )
    fused_mx = mx.array(packed_np, dtype=mx.uint32)
    mx.eval(fused_mx)  # guard: allow-eval
    t1 = time.perf_counter()

    if not return_stats:
        return fused_mx

    deq = dequantize_l5_d8_g128_np(packed_np, bpw=b_val, fwht_block=fwht_block, decoder="bitparallel")
    sig_v = float(np.sum(w_np.astype(np.float64) ** 2))
    err_v = float(np.sum((w_np.astype(np.float64) - deq.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10(sig_v / max(err_v, 1e-30)) if sig_v > 0.0 else 0.0
    return fused_mx, L5D8QuantStats(
        codec=l5_d8_codec_for_bpw(b_val),
        bpw=float(b_val),
        sig_sq=sig_v,
        err_sq=err_v,
        sqnr_db=sqnr,
        wrap_rate=float(qstats["wrap_rate"]),
        coarse_frac=float(qstats["coarse_frac"]),
        quant_sec=t1 - t0,
    )


def quantize_l5_d8_layer_weights(
    w: Any,
    *,
    bpw: int = DEFAULT_L5_D8_BPW,
    input_transform: str = "fwht64",
    encoder_mode: str = "fast",
    enable_coarse_bit: bool = True,
    rht_sign_bits: Any | None = None,
    rht_seed: int = DEFAULT_L5_D8_RHT_SEED,
    rht_block_size: int = DEFAULT_L5_D8_RHT_BLOCK_SIZE,
    schedule: tuple[tuple[float, float], ...] | None = None,
    chunk_rows: int = 8192,
    return_stats: bool = False,
) -> Any:
    """Quantize a 2D ``(N, K)`` weight matrix into Half-Major v2 ``l5_d8_g128_{3,4}bpw`` ``uint32``."""
    return quantize_l5_d8_g128_metal(
        w,
        bpw=bpw,
        input_transform=input_transform,
        encoder_mode=encoder_mode,
        enable_coarse_bit=enable_coarse_bit,
        rht_sign_bits=rht_sign_bits,
        rht_seed=rht_seed,
        rht_block_size=rht_block_size,
        schedule=schedule,
        chunk_rows=chunk_rows,
        return_stats=return_stats,
    )


def _extract_linear_weight_and_bias(mod: Any) -> tuple[Any, Any | None]:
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
    return w, getattr(mod, "bias", None)


class L5D8Linear(_NNModuleBase):
    """Drop-in ``nn.Linear`` replacement backed by Half-Major v2 ``l5_d8_g128_{3,4}bpw`` weights.

    Exposes ``codec`` (``"l5_d8_g128_4bpw"`` or ``"l5_d8_g128_3bpw"``) so ``l5_io`` manifest v2
    and ``l5_linear_spec_key`` keep ``L5D8Linear`` strictly separated from ``L5Linear`` (`l5_box_g64`).
    """

    def __init__(
        self,
        fused: Any,
        bias: Any | None = None,
        *,
        bpw: int = DEFAULT_L5_D8_BPW,
        input_transform: str = "fwht64",
        enable_coarse_bit: bool = True,
        rht_sign_bits: Any | None = None,
        rht_seed: int = DEFAULT_L5_D8_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_D8_RHT_BLOCK_SIZE,
        backend: str = "auto",
        tiled_min_tokens: int = DEFAULT_L5_D8_TILED_MIN_TOKENS,
    ) -> None:
        _require_mlx()
        super().__init__()
        b_val = _validate_bpw(bpw)
        in_tf = _validate_d8_input_transform(input_transform)
        eff_backend = _validate_d8_backend(backend)
        rht_blk = _validate_d8_rht_block_size(rht_block_size)
        rht_s = _validate_d8_int_not_bool(rht_seed, "rht_seed")
        tmin = _validate_d8_int_not_bool(tiled_min_tokens, "tiled_min_tokens")
        n_dim, k_dim = _infer_l5_d8_fused_shape(fused, b_val)
        if in_tf == "rht4096" and k_dim % rht_blk != 0:
            raise ValueError(f"in_features={k_dim} must be divisible by rht_block_size={rht_blk}")

        self.fused = fused
        self.bias = bias
        if in_tf == "rht4096":
            if rht_sign_bits is None:
                from .l5_metal import make_rht_sign_bits

                self.rht_sign_bits = make_rht_sign_bits(rht_blk, seed=rht_s)
            else:
                self.rht_sign_bits = rht_sign_bits
        else:
            self.rht_sign_bits = None

        self.bpw = b_val
        self.codec = l5_d8_codec_for_bpw(b_val)
        self.box_bits = b_val + 1
        self.symmetric = True
        self.use_subgain = True
        self.dual_grid = False
        self.enable_coarse_bit = bool(enable_coarse_bit)
        self.input_transform = in_tf
        self.rht_seed = rht_s
        self.rht_block_size = rht_blk
        self.backend = eff_backend
        self.tiled_min_tokens = tmin
        self.out_features = n_dim
        self.in_features = k_dim
        self.spec = {
            "mode": self.codec,
            "codec": self.codec,
            "layout_version": L5_D8_LAYOUT_VERSION,
            "bpw": float(self.bpw),
            "group_size": L5_D8_GROUP_SIZE,
            "enable_coarse_bit": self.enable_coarse_bit,
            "input_transform": self.input_transform,
            "rht_block_size": self.rht_block_size if in_tf == "rht4096" else 0,
            "backend": self.backend,
        }

    def transform_input(self, x: Any) -> Any:
        if self.input_transform == "fwht64":
            if not _metal_active():
                x_f32 = x.astype(mx.float32)  # guard: allow-fp32
                mx.eval(x_f32)  # guard: allow-eval
                return mx.array(fwht64_np(np.asarray(x_f32, dtype=np.float32)), dtype=mx.float32).astype(x.dtype)  # guard: allow-fp32
            from .e8_lattice import fwht64_metal

            return fwht64_metal(x)
        if self.input_transform == "fwht128":
            return fwht128_mlx(x)
        if self.input_transform == "rht4096":
            if not _metal_active():
                from .l5_metal import _rht_cpu

                return _rht_cpu(
                    x,
                    self.rht_sign_bits,
                    block_size=self.rht_block_size,
                    inverse=False,
                    out_dtype=x.dtype,
                )
            from .l5_metal import rht4096_metal

            return rht4096_metal(
                x,
                sign_bits=self.rht_sign_bits,
                seed=self.rht_seed,
                block_size=self.rht_block_size,
            )
        return x

    def forward_rotated(self, x_rot: Any) -> Any:
        y = l5_d8_qmm(
            x_rot,
            self.fused,
            bpw=self.bpw,
            backend=self.backend,
            tiled_min_tokens=self.tiled_min_tokens,
        )
        if self.bias is not None:
            y = y + self.bias
        return y

    def __call__(self, x: Any) -> Any:
        return self.forward_rotated(self.transform_input(x))

    @classmethod
    def from_linear(
        cls,
        linear: Any,
        *,
        bpw: int = DEFAULT_L5_D8_BPW,
        input_transform: str = "fwht64",
        encoder_mode: str = "fast",
        enable_coarse_bit: bool = True,
        rht_sign_bits: Any | None = None,
        rht_seed: int = DEFAULT_L5_D8_RHT_SEED,
        rht_block_size: int = DEFAULT_L5_D8_RHT_BLOCK_SIZE,
        backend: str = "auto",
        tiled_min_tokens: int = DEFAULT_L5_D8_TILED_MIN_TOKENS,
        schedule: tuple[tuple[float, float], ...] | None = None,
    ) -> L5D8Linear:
        """Convert an ``nn.Linear`` (or ``nn.QuantizedLinear``) into an ``L5D8Linear``."""
        _require_mlx()
        b_val = _validate_bpw(bpw)
        in_tf = _validate_d8_input_transform(input_transform)
        rht_blk = _validate_d8_rht_block_size(rht_block_size)
        rht_s = _validate_d8_int_not_bool(rht_seed, "rht_seed")
        tmin = _validate_d8_int_not_bool(tiled_min_tokens, "tiled_min_tokens")
        w, bias = _extract_linear_weight_and_bias(linear)
        eff_sb = rht_sign_bits
        if in_tf == "rht4096" and eff_sb is None:
            from .l5_metal import make_rht_sign_bits

            eff_sb = make_rht_sign_bits(rht_blk, seed=rht_s)
        fused = quantize_l5_d8_layer_weights(
            w,
            bpw=b_val,
            input_transform=in_tf,
            encoder_mode=encoder_mode,
            enable_coarse_bit=enable_coarse_bit,
            rht_sign_bits=eff_sb,
            rht_seed=rht_s,
            rht_block_size=rht_blk,
            schedule=schedule,
            return_stats=False,
        )
        return cls(
            fused,
            bias=bias,
            bpw=b_val,
            input_transform=in_tf,
            enable_coarse_bit=enable_coarse_bit,
            rht_sign_bits=eff_sb,
            rht_seed=rht_s,
            rht_block_size=rht_blk,
            backend=backend,
            tiled_min_tokens=tmin,
        )


__all__ = [
    "DEFAULT_L5_D8_BPW",
    "DEFAULT_L5_D8_NAX_MIN_TOKENS",
    "DEFAULT_L5_D8_RHT_BLOCK_SIZE",
    "DEFAULT_L5_D8_RHT_SEED",
    "DEFAULT_L5_D8_SCHEDULE_3BPW",
    "DEFAULT_L5_D8_SCHEDULE_4BPW",
    "DEFAULT_L5_D8_TILED_MIN_TOKENS",
    "L5D8Linear",
    "L5D8QuantStats",
    "L5_BOX_CODEC_G64",
    "L5_D8_BITS_PER_VEC",
    "L5_D8_BYTES_PER_G128",
    "L5_D8_CODECS",
    "L5_D8_CODEC_3BPW",
    "L5_D8_CODEC_4BPW",
    "L5_D8_DENOM",
    "L5_D8_GROUP_SIZE",
    "L5_D8_HALF_WORDS",
    "L5_D8_LAYOUT_VERSION",
    "L5_D8_MQ_WORD_INDEX",
    "L5_D8_NAX_BK_PADDED",
    "L5_D8_SCF_WORD_INDEX",
    "L5_D8_SUBGAIN4_COARSE_STEP",
    "L5_D8_SUBGAIN4_FINE_STEP",
    "L5_D8_SUBGAIN4_LUT",
    "L5_D8_VALID_BPW",
    "L5_D8_VECS_PER_GROUP",
    "L5_D8_WORDS_PER_G128",
    "VALID_L5_CODECS",
    "VALID_L5_D8_BACKENDS",
    "VALID_L5_D8_INPUT_TRANSFORMS",
    "d8_minkowski_gauge_32d",
    "decode_16d8_bitparallel_np",
    "decode_32d8_bitparallel_np",
    "decode_d8_bitparallel_np",
    "decode_d8_reference_from_fields_np",
    "dequantize_l5_d8_g128_np",
    "encode_d8_shaping_fields_np",
    "extract_l5_d8_subgain_coarse",
    "fwht128_mlx",
    "fwht128_np",
    "is_l5_d8_eligible_k",
    "l5_d8_bpw_for_codec",
    "l5_d8_codec_for_bpw",
    "l5_d8_qmm",
    "pack_l5_d8_g128_np",
    "q_d8_exact_scaled_np",
    "quantize_l5_d8_g128_metal",
    "quantize_l5_d8_g128_np",
    "quantize_l5_d8_layer_weights",
    "resolve_l5_codec_for_k",
    "unpack_l5_d8_g128_np",
    "voronoi_mod_d8_exact_np",
]
