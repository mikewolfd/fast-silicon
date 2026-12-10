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
  - ``M >= tiled_min_tokens`` Apple9 ``simdgroup_matrix<float, 8, 8>`` ``BK=32`` ``2t/row``
    tiled GEMM (`BM in {16, 32}`, `BN=64`).
  - Drop-in ``L5D8Linear`` (`nn.Module`) and ``l5_d8_qmm`` with ``K % 128 == 0`` eligibility
    helper (`resolve_l5_codec_for_k` auto-falls back to ``l5_box_g64`` on ``K=704`` shapes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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
DEFAULT_L5_D8_TILED_MIN_TOKENS: int = 2
DEFAULT_L5_D8_RHT_SEED: int = 1000
DEFAULT_L5_D8_RHT_BLOCK_SIZE: int = 4096
VALID_L5_D8_INPUT_TRANSFORMS: tuple[str, ...] = ("fwht64", "fwht128", "rht4096", "none")
VALID_L5_D8_BACKENDS: tuple[str, ...] = ("auto", "simdgroup", "nax", "qmv")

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


def _metal_active() -> bool:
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
_LUT_QMV_KERNELS: dict[tuple[int, bool], Any] = {}
_F32_QMV_KERNELS: dict[int, Any] = {}
_MMA_KERNELS: dict[tuple[int, int, str], Any] = {}
_PARAMS_CACHE: dict[tuple[int, ...], Any] = {}


def _get_u32_params(*vals: int) -> Any:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)  # guard: allow-eval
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
            float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
            m = max(m, simd_shuffle_xor(m, 2u));
            m = max(m, simd_shuffle_xor(m, 4u));
            m = max(m, simd_shuffle_xor(m, 8u));
            bool ok_m = isfinite(m) && (m > 1e-34f);
            float h_sc = ok_m ? (m * (1.0f / 8191.0f)) : ((m == 0.0f) ? 1.0f : m);
            float inv_s = ok_m ? (8191.0f / m) : 0.0f;
            int qs = fill_lut16_i16_fast_half(xv, inv_s, hi, tg_lut[buf] + h_slot * 264u + (vf << 7u) + (ch << 4u));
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
      - CPU default device: exact pure-CPU NumPy dequantize + FP32 matmul fallback.
      - ``M < tiled_min_tokens`` (default ``M == 1``) or ``backend == "qmv"``:
          * ``BF16 / FP16``: zero-spill double-buffered ``4.25 KiB`` 15-bit integer-LUT QMV
            (`kl2_rn1_stream`, `152-169 GB/s` on M4 Pro).
          * ``FP32``: exact FP32 half-streamed ``B_sep`` QMV (`<= 1e-5` parity).
      - ``M >= tiled_min_tokens``: Apple9 ``simdgroup_matrix<float, 8, 8>`` ``BK=32`` ``2t/row``
        (`BM=16` for ``M <= 16``, `BM=32` for ``M > 16``).
    """
    _require_mlx()
    b_val = _validate_bpw(bpw)
    eff_backend = _validate_d8_backend(backend)
    n_dim, k_dim = _infer_l5_d8_fused_shape(fused, b_val)
    if int(x_rot.shape[-1]) != k_dim:
        raise ValueError(f"x_rot last dim {x_rot.shape[-1]} != weight K={k_dim}")

    out_prefix = tuple(int(d) for d in x_rot.shape[:-1])
    m_rows = int(math.prod(out_prefix)) if out_prefix else 1
    if m_rows == 0:
        return mx.zeros((*out_prefix, n_dim), dtype=x_rot.dtype)

    x_2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(m_rows, k_dim)
    if not _metal_active():
        out_2d = _l5_d8_qmm_cpu(x_2d, fused, bpw=b_val)
        return out_2d.reshape(*out_prefix, n_dim)

    use_qmv = eff_backend == "qmv" or (m_rows < max(1, int(tiled_min_tokens)) and dense_bm is None)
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
    return_stats: bool = False,
) -> Any:
    """Quantize a 2D ``(N, K)`` weight matrix into Half-Major v2 ``l5_d8_g128_{3,4}bpw`` ``uint32``."""
    _require_mlx()
    b_val = _validate_bpw(bpw)
    in_tf = _validate_d8_input_transform(input_transform)

    w_mx = w if isinstance(w, mx.array) else mx.array(w)
    if w_mx.ndim != 2:
        raise ValueError(f"Expected 2D (N, K) weight tensor, got shape {w_mx.shape}")
    k_dim = int(w_mx.shape[1])
    if not is_l5_d8_eligible_k(k_dim):
        raise ValueError(
            f"K={k_dim} must be >= 128 and divisible by 128 for {l5_d8_codec_for_bpw(b_val)}"
        )

    t0 = time.perf_counter()
    if in_tf == "rht4096":
        from .l5_metal import make_rht_sign_bits, rht4096_metal

        if k_dim % int(rht_block_size) != 0:
            raise ValueError(f"K={k_dim} must be divisible by rht_block_size={rht_block_size}")
        eff_sb = (
            make_rht_sign_bits(rht_block_size, seed=rht_seed)
            if rht_sign_bits is None
            else rht_sign_bits
        )
        w_rot = rht4096_metal(
            w_mx,
            sign_bits=eff_sb,
            seed=rht_seed,
            block_size=rht_block_size,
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
        mode=encoder_mode,
        enable_coarse_bit=enable_coarse_bit,
        schedule=schedule,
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
    sqnr = 10.0 * math.log10(sig_v / max(err_v, 1e-30))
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
        n_dim, k_dim = _infer_l5_d8_fused_shape(fused, b_val)
        if in_tf == "rht4096" and k_dim % int(rht_block_size) != 0:
            raise ValueError(f"in_features={k_dim} must be divisible by rht_block_size={rht_block_size}")

        self.fused = fused
        self.bias = bias
        if in_tf == "rht4096":
            if rht_sign_bits is None:
                from .l5_metal import make_rht_sign_bits

                self.rht_sign_bits = make_rht_sign_bits(rht_block_size, seed=rht_seed)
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
        self.rht_seed = int(rht_seed)
        self.rht_block_size = int(rht_block_size)
        self.backend = eff_backend
        self.tiled_min_tokens = int(tiled_min_tokens)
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
            from .e8_lattice import fwht64_metal

            return fwht64_metal(x)
        if self.input_transform == "fwht128":
            return fwht128_mlx(x)
        if self.input_transform == "rht4096":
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
        w, bias = _extract_linear_weight_and_bias(linear)
        eff_sb = rht_sign_bits
        if in_tf == "rht4096" and eff_sb is None:
            from .l5_metal import make_rht_sign_bits

            eff_sb = make_rht_sign_bits(rht_block_size, seed=rht_seed)
        fused = quantize_l5_d8_layer_weights(
            w,
            bpw=b_val,
            input_transform=in_tf,
            encoder_mode=encoder_mode,
            enable_coarse_bit=enable_coarse_bit,
            rht_sign_bits=eff_sb,
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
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
            rht_seed=rht_seed,
            rht_block_size=rht_block_size,
            backend=backend,
            tiled_min_tokens=tiled_min_tokens,
        )


__all__ = [
    "DEFAULT_L5_D8_BPW",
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
    "quantize_l5_d8_g128_np",
    "quantize_l5_d8_layer_weights",
    "resolve_l5_codec_for_k",
    "unpack_l5_d8_g128_np",
    "voronoi_mod_d8_exact_np",
]
