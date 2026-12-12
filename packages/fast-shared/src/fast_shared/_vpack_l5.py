"""L5 lattice encoding, bit packing, companding and dense scoring for vpack."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Any, Literal

import numpy as np

from . import cpu_kernels as _cpu_kernels
from ._vpack_common import (
    VPackV3Codec,
    _resolve_use_metal,
    validate_v3_dim,
)
from .cpu_kernels import CpuBackendMode, l5_r4_score_dense_fastscan
from .retrieval_index import L5_R4_DEFAULT_COMPAND_MODE

VALID_L5_R4_COMPAND_MODES: frozenset[str] = frozenset({"none", "dg_55_75", "dg_65_75"})
L5R4CompandMode = Literal["none", "dg_55_75", "dg_65_75"]
VALID_L5_R4_ALPHA_MODES: frozenset[str] = frozenset({"1a", "4a"})
L5R4AlphaMode = Literal["1a", "4a"]
L5_DIM: int = 32
L5_R4_WORDS_PER_128D: int = 11
L5_R4_DEFAULT_ALPHA: float = 3.65
L5_R4_DEFAULT_ALPHA_MODE: L5R4AlphaMode = "1a"


# ---------------------------------------------------------------------------
# 2b. `l5_r4` 32D L_5 Lattice Codec (`l5_r4_p128_sub6`: 11 u32 / 128D + FP16 scale/bias)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class L5R4CompandSpec:
    """Zero-byte `l5_r4` bitplane companding profile (`fs-mlla`).

    - `"none"`: legacy uniform `c_z1 = 8.0` with 6-bit per-64D `subgain_q6` (`step = 1/24`).
    - `"dg_55_75"`: 1-bit per-64D Dual-Grid `c_z1 in {5.5, 7.5}` (primary full-scan winner).
    - `"dg_65_75"`: 1-bit per-64D Dual-Grid `c_z1 in {6.5, 7.5}` (`fs-l4w5`-safe progressive 1-bit `z_msb`).
    """

    mode: L5R4CompandMode
    dual_grid: bool
    c_z1_mode0: float
    c_z1_mode1: float
    alpha_mode0_1a: float
    alpha_mode1_1a: float
    alphas_mode0_4a: tuple[float, ...]
    alphas_mode1_4a: tuple[float, ...]
    scale_mode0: float
    scale_mode1: float
    subgain_step: float = 1.0 / 24.0


_L5_R4_COMPAND_SPECS: dict[L5R4CompandMode, L5R4CompandSpec] = {
    "none": L5R4CompandSpec(
        mode="none",
        dual_grid=False,
        c_z1_mode0=8.0,
        c_z1_mode1=8.0,
        alpha_mode0_1a=L5_R4_DEFAULT_ALPHA,
        alpha_mode1_1a=L5_R4_DEFAULT_ALPHA,
        alphas_mode0_4a=(3.00, 3.43, 3.86, 4.30),
        alphas_mode1_4a=(3.00, 3.43, 3.86, 4.30),
        scale_mode0=1.0,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
    "dg_55_75": L5R4CompandSpec(
        mode="dg_55_75",
        dual_grid=True,
        c_z1_mode0=5.5,
        c_z1_mode1=7.5,
        alpha_mode0_1a=2.92,
        alpha_mode1_1a=3.53,
        alphas_mode0_4a=(2.40, 2.75, 3.10, 3.45),
        alphas_mode1_4a=(2.90, 3.31, 3.74, 4.16),
        scale_mode0=3.53 / 2.92,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
    "dg_65_75": L5R4CompandSpec(
        mode="dg_65_75",
        dual_grid=True,
        c_z1_mode0=6.5,
        c_z1_mode1=7.5,
        alpha_mode0_1a=3.29,
        alpha_mode1_1a=3.53,
        alphas_mode0_4a=(2.70, 3.09, 3.49, 3.88),
        alphas_mode1_4a=(2.90, 3.31, 3.74, 4.16),
        scale_mode0=3.53 / 3.29,
        scale_mode1=1.0,
        subgain_step=1.0 / 24.0,
    ),
}


def validate_l5_r4_compand_mode(compand_mode: str) -> L5R4CompandMode:
    if not isinstance(compand_mode, str) or compand_mode not in VALID_L5_R4_COMPAND_MODES:
        raise ValueError(
            f"Unsupported l5_r4 compand_mode {compand_mode!r}; expected one of {sorted(VALID_L5_R4_COMPAND_MODES)}"
        )
    return str(compand_mode)  # type: ignore[return-value]


def _resolve_l5_compand_mode_for_codec(
    raw_codec: VPackV3Codec,
    l5_compand_mode: str | None,
) -> L5R4CompandMode:
    """Resolve `l5_compand_mode` for `raw_codec` (`None` -> `L5_R4_DEFAULT_COMPAND_MODE` for `l5_r4`, `'none'` otherwise)."""
    if l5_compand_mode is None:
        return L5_R4_DEFAULT_COMPAND_MODE if raw_codec == "l5_r4" else "none"
    eff = validate_l5_r4_compand_mode(l5_compand_mode)
    if raw_codec != "l5_r4" and eff != "none":
        raise ValueError(
            f"l5_compand_mode={eff!r} is only valid for codec='l5_r4', got codec={raw_codec!r}"
        )
    return eff


def validate_l5_r4_alpha_mode(alpha_mode: str) -> L5R4AlphaMode:
    if not isinstance(alpha_mode, str) or alpha_mode not in VALID_L5_R4_ALPHA_MODES:
        raise ValueError(
            f"Unsupported l5_r4 alpha_mode {alpha_mode!r}; expected one of {sorted(VALID_L5_R4_ALPHA_MODES)}"
        )
    return alpha_mode  # type: ignore[return-value]


def l5_r4_compand_spec(compand_mode: L5R4CompandMode = "none") -> L5R4CompandSpec:
    """Return the immutable `L5R4CompandSpec` for `compand_mode`."""
    return _L5_R4_COMPAND_SPECS[validate_l5_r4_compand_mode(compand_mode)]


@lru_cache(maxsize=4)
def l5_r4_subgain_lut(compand_mode: L5R4CompandMode = "none") -> np.ndarray:
    """Return read-only 64-entry float32 per-64D sub-gain LUT indexed by `sg6` (`m4w` bits 20..25 / 26..31).

    For `"none"`, `sg6` is 6-bit `q6 in 0..63` (`2^((q6 - 32)/24.0)`).
    For dual-grid modes (`"dg_55_75"`, `"dg_65_75"`), `sg6 = (mode << 5) | q5` (`q5 in 0..31`),
    absorbing the nominal `alpha_hi / alpha_lo` mode-scale offset directly in `LUT[0..31]` vs `LUT[32..63]`
    at zero extra decode instructions.
    """
    spec = l5_r4_compand_spec(compand_mode)
    if not spec.dual_grid:
        return _l5_vpack_tables()["subgain6_lut"]
    q = np.arange(32, dtype=np.float64) - 16.0
    g = np.exp2(q * float(spec.subgain_step))
    g[16] = 1.0
    lut = np.empty((64,), dtype=np.float32)
    lut[:32] = (g * float(spec.scale_mode0)).astype(np.float32)
    lut[32:] = (g * float(spec.scale_mode1)).astype(np.float32)
    lut.setflags(write=False)
    return lut


def l5_r4_shift_base(symmetric: bool = True, *, c_z1: float = 8.0) -> float:
    """Return `L_5` `R=4` box shift (`-0.5 * (7 + c_z1)` symmetric, `-7.5` at `c_z1=8.0`; `0.0` asymmetric)."""
    return -0.5 * (7.0 + float(c_z1)) if symmetric else 0.0


def l5_r4_words_per_vec(dim: int) -> int:
    """Return `uint32` code words per vector for `l5_r4` (`11` words / `128D` = `2.75 bpw`)."""
    d = validate_v3_dim(dim)
    return (d // 128) * L5_R4_WORDS_PER_128D


def _l5_gf32_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101  # irreducible polynomial t^5 + t^2 + 1
        b >>= 1
    return res


def _l5_gf32_pow(a: int, exp: int) -> int:
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = _l5_gf32_mul(res, base)
        base = _l5_gf32_mul(base, base)
        exp >>= 1
    return res


def _l5_gf32_trace(a: int) -> int:
    t = a
    acc = a
    for _ in range(4):
        t = _l5_gf32_mul(t, t)
        acc ^= t
    return acc & 1


def _l5_popcount_u32(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.uint32)
    x = x - ((x >> np.uint32(1)) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> np.uint32(2)) & np.uint32(0x33333333))
    x = (x + (x >> np.uint32(4))) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.uint32)


@lru_cache(maxsize=1)
def _l5_vpack_tables() -> dict[str, Any]:
    """Build exact canonical RM(2,5), eBCH[32,21,6] coset, Plotkin, and 6-bit sub-gain tables."""
    idx32 = np.arange(L5_DIM, dtype=np.uint32)
    vs = np.array([(idx32 >> bit) & 1 for bit in range(5)], dtype=np.uint8)
    g_rows = [np.ones(L5_DIM, dtype=np.uint8)]
    for deg in (1, 2):
        for comb in combinations(range(5), deg):
            v = np.ones(L5_DIM, dtype=np.uint8)
            for bit in comb:
                v &= vs[bit]
            g_rows.append(v)
    g25 = np.array(g_rows, dtype=np.uint8)
    g_masks = np.sum(g25.astype(np.uint32) << idx32[None, :], axis=-1, dtype=np.uint32)

    rm_lo = np.zeros((256,), dtype=np.uint32)
    rm_hi = np.zeros((256,), dtype=np.uint32)
    for b in range(256):
        mlo = np.uint32(0)
        mhi = np.uint32(0)
        for bit in range(8):
            if (b >> bit) & 1:
                mlo ^= g_masks[bit]
                mhi ^= g_masks[bit + 8]
        rm_lo[b] = mlo
        rm_hi[b] = mhi

    u_gens = np.array(
        [
            [_l5_gf32_trace(_l5_gf32_mul(1 << bit, _l5_gf32_pow(x, 11))) for x in range(L5_DIM)]
            for bit in range(5)
        ],
        dtype=np.int64,
    )
    shifts = np.zeros((32, L5_DIM), dtype=np.int64)
    for m in range(32):
        acc = np.zeros(L5_DIM, dtype=np.int64)
        for bit in range(5):
            if (m >> bit) & 1:
                acc += 2 * u_gens[bit]
        shifts[m] = acc
    u_bin = ((shifts >> 1) & 1).astype(np.uint8)
    u_tab = np.sum(u_bin.astype(np.uint32) << idx32[None, :], axis=-1, dtype=np.uint32)
    p_bits = (np.sum(shifts >> 2, axis=1) & 1).astype(np.uint8)
    p_mask = int(np.sum(p_bits.astype(np.uint32) << idx32))

    # Plotkin-Dumer RM(1,4) and RM(1,3) masks
    idx16 = np.arange(16, dtype=np.uint32)
    lin16 = [int(np.sum(((idx16 >> b) & 1) << idx16)) for b in range(4)]
    rm14_mask = np.zeros((32,), dtype=np.uint32)
    for idx in range(32):
        m16 = 0xFFFF if (idx & 1) else 0
        k = idx >> 1
        for b in range(4):
            if (k >> b) & 1:
                m16 ^= lin16[b]
        rm14_mask[idx] = np.uint32(m16)
    rm14_bin = ((rm14_mask[:, None] >> idx16[None, :]) & np.uint32(1)).astype(np.uint8)

    idx8 = np.arange(8, dtype=np.uint32)
    lin8 = [int(np.sum(((idx8 >> b) & 1) << idx8)) for b in range(3)]
    rm13_mask = np.zeros((16,), dtype=np.uint32)
    for idx in range(16):
        m8 = 0xFF if (idx & 1) else 0
        k = idx >> 1
        for b in range(3):
            if (k >> b) & 1:
                m8 ^= lin8[b]
        rm13_mask[idx] = np.uint32(m8)
    rm13_bin = ((rm13_mask[:, None] >> idx8[None, :]) & np.uint32(1)).astype(np.uint8)

    # 6-bit per-64D log-ratio sub-gain LUT: q in 0..63 -> 2^((q - 32) / 24.0), q=32 -> 1.0f exact
    subgain6_lut = np.array([2.0 ** ((q - 32) / 24.0) for q in range(64)], dtype=np.float32)
    subgain6_lut[32] = np.float32(1.0)

    for arr in (rm_lo, rm_hi, u_bin, u_tab, p_bits, rm14_mask, rm14_bin, rm13_mask, rm13_bin, subgain6_lut):
        arr.setflags(write=False)

    return {
        "rm_lo": rm_lo,
        "rm_hi": rm_hi,
        "u_bin": u_bin,
        "u_tab": u_tab,
        "p_bits": p_bits,
        "p_mask": p_mask,
        "rm14_mask": rm14_mask,
        "rm14_bin": rm14_bin,
        "rm13_mask": rm13_mask,
        "rm13_bin": rm13_bin,
        "subgain6_lut": subgain6_lut,
    }


def _c_mask_to_rm_msg_np(c_mask: np.ndarray) -> np.ndarray:
    """Canonical 16-bit RM(2,5) message extraction via 5-stage bitwise Mobius (ANF) transform."""
    anf = np.asarray(c_mask, dtype=np.uint32).copy()
    anf ^= (anf & np.uint32(0x55555555)) << np.uint32(1)
    anf ^= (anf & np.uint32(0x33333333)) << np.uint32(2)
    anf ^= (anf & np.uint32(0x0F0F0F0F)) << np.uint32(4)
    anf ^= (anf & np.uint32(0x00FF00FF)) << np.uint32(8)
    anf ^= (anf & np.uint32(0x0000FFFF)) << np.uint32(16)
    bit_pos = (0, 1, 2, 4, 8, 16, 3, 5, 9, 17, 6, 10, 18, 12, 20, 24)
    msg = np.zeros_like(anf, dtype=np.uint32)
    for out_bit, in_bit in enumerate(bit_pos):
        msg |= ((anf >> np.uint32(in_bit)) & np.uint32(1)) << np.uint32(out_bit)
    return msg


def pack_l5_r4_codes_np(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    subgain_q6: np.ndarray | None = None,
    *,
    compand_mode_bits: np.ndarray | None = None,
) -> np.ndarray:
    """Pack `L_5` `R=4` codes into zero-cross-word SoA `11 uint32 / 128D` layout (`l5_r4_p128_sub6`).

    Inputs:
      z_tilde:           `[N, B, 32]` uint8/uint32 in `0..3` (`B = D // 32`, `B % 4 == 0`)
      half_bit:          `[N, B]` in `{0, 1}`
      coset_idx:         `[N, B]` in `0..31`
      rm_msg:            `[N, B]` in `0..65535`
      subgain_q6:        optional `[N, B // 2]` in `0..63` (`32 -> 1.0f` exact for `"none"`;
                         or `q5 in 0..31` when `compand_mode_bits` is passed)
      compand_mode_bits: optional `[N, B // 2]` in `{0, 1}` packed into `m4w` bits `25` & `31`
                         alongside 5-bit `subgain_q5` in bits `20..24` & `26..30` (`fs-mlla`)

    Returns:
      `codes_u32`: `[N, 11 * (D // 128)]` contiguous uint32.
    """
    z = np.asarray(z_tilde, dtype=np.uint32)
    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    if z.ndim != 3 or z.shape[2] != L5_DIM or z.shape[1] % 4 != 0:
        raise ValueError(f"Expected z_tilde shape [N, B, 32] with B % 4 == 0, got {z.shape}")
    n_vecs, b = int(z.shape[0]), int(z.shape[1])
    c = b // 4
    if n_vecs == 0:
        return np.empty((0, c * L5_R4_WORDS_PER_128D), dtype=np.uint32)
    if h.shape != (n_vecs, b) or m.shape != (n_vecs, b) or a.shape != (n_vecs, b):
        raise ValueError("Mismatched L_5 metadata shapes")

    shifts31 = np.arange(31, dtype=np.uint32)
    shifts32 = np.arange(32, dtype=np.uint32)
    z_lsb_31 = np.sum((z[:, :, :31] & np.uint32(1)) << shifts31, axis=-1, dtype=np.uint32)
    w0 = z_lsb_31 | ((h & np.uint32(1)) << np.uint32(31))
    w2 = np.sum(((z >> np.uint32(1)) & np.uint32(1)) << shifts32, axis=-1, dtype=np.uint32)
    a16 = a & np.uint32(0xFFFF)
    a_pair = a16[:, 0::2] | (a16[:, 1::2] << np.uint32(16))

    m4 = (m & np.uint32(31)).reshape(n_vecs, c, 4)
    if compand_mode_bits is not None:
        mb_raw = np.asarray(compand_mode_bits)
        if mb_raw.shape != (n_vecs, b // 2):
            raise ValueError(f"Expected compand_mode_bits shape {(n_vecs, b // 2)}, got {mb_raw.shape}")
        if bool(np.any((mb_raw < 0) | (mb_raw > 1))):
            raise ValueError("compand_mode_bits values must be in {0, 1}")
        mb = mb_raw.astype(np.uint32, copy=False)
        if subgain_q6 is None:
            q5 = np.full((n_vecs, b // 2), 16, dtype=np.uint32)
        else:
            q_raw = np.asarray(subgain_q6)
            if q_raw.shape != (n_vecs, b // 2):
                raise ValueError(f"Expected subgain_q6 shape {(n_vecs, b // 2)}, got {q_raw.shape}")
            if bool(np.any((q_raw < 0) | (q_raw > 31))):
                raise ValueError("subgain_q6 values must be in [0, 31] when compand_mode_bits is set")
            q5 = q_raw.astype(np.uint32, copy=False)
        q64 = ((mb << np.uint32(5)) | q5).reshape(n_vecs, c, 2)
    elif subgain_q6 is None:
        q64 = np.full((n_vecs, c, 2), 32, dtype=np.uint32)
    else:
        q_arr = np.asarray(subgain_q6, dtype=np.uint32)
        if q_arr.shape != (n_vecs, b // 2):
            raise ValueError(f"Expected subgain_q6 shape {(n_vecs, b // 2)}, got {q_arr.shape}")
        q64 = (q_arr & np.uint32(0x3F)).reshape(n_vecs, c, 2)

    m4_sub = (
        m4[:, :, 0]
        | (m4[:, :, 1] << np.uint32(5))
        | (m4[:, :, 2] << np.uint32(10))
        | (m4[:, :, 3] << np.uint32(15))
        | (q64[:, :, 0] << np.uint32(20))
        | (q64[:, :, 1] << np.uint32(26))
    )
    return np.ascontiguousarray(np.concatenate([w0, w2, a_pair, m4_sub], axis=1), dtype=np.uint32)


def unpack_l5_r4_codes_np(
    packed: np.ndarray,
    dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy algebraic inverse of `pack_l5_r4_codes_np`.

    Returns `(p_int [N, B, 32] int16, z_tilde [N, B, 32] uint8, half_bit [N, B] uint8,
    coset_idx [N, B] uint8, rm_msg [N, B] uint16, subgain_q6 [N, B // 2] uint8)`.
    """
    w = np.asarray(packed, dtype=np.uint32)
    if w.ndim != 2 or int(w.shape[1]) % L5_R4_WORDS_PER_128D != 0:
        raise ValueError(f"Expected packed shape [N, 11*(D//128)], got {w.shape}")
    n_vecs, n_words = int(w.shape[0]), int(w.shape[1])
    inferred_dim = (n_words // L5_R4_WORDS_PER_128D) * 128
    d = validate_v3_dim(inferred_dim if dim is None else dim)
    if d != inferred_dim:
        raise ValueError(f"packed words {n_words} implies dim={inferred_dim}, got dim={d}")
    b = d // L5_DIM
    c = b // 4
    if n_vecs == 0:
        return (
            np.empty((0, b, L5_DIM), dtype=np.int16),
            np.empty((0, b, L5_DIM), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint8),
            np.empty((0, b), dtype=np.uint16),
            np.empty((0, b // 2), dtype=np.uint8),
        )

    tables = _l5_vpack_tables()
    w0 = w[:, 0:b]
    w2 = w[:, b : 2 * b]
    a_pair = w[:, 2 * b : 2 * b + b // 2]
    m4_sub = w[:, 2 * b + b // 2 : 2 * b + b // 2 + c]

    h = (w0 >> np.uint32(31)) & np.uint32(1)
    z_lsb_31 = w0 & np.uint32(0x7FFFFFFF)
    a = np.stack([a_pair & np.uint32(0xFFFF), (a_pair >> np.uint32(16)) & np.uint32(0xFFFF)], axis=-1).reshape(
        n_vecs, b
    )
    m = np.stack(
        [
            m4_sub & np.uint32(31),
            (m4_sub >> np.uint32(5)) & np.uint32(31),
            (m4_sub >> np.uint32(10)) & np.uint32(31),
            (m4_sub >> np.uint32(15)) & np.uint32(31),
        ],
        axis=-1,
    ).reshape(n_vecs, b)
    q6 = np.stack(
        [(m4_sub >> np.uint32(20)) & np.uint32(0x3F), (m4_sub >> np.uint32(26)) & np.uint32(0x3F)],
        axis=-1,
    ).reshape(n_vecs, b // 2)

    c_mask = tables["rm_lo"][a & np.uint32(0xFF)] ^ tables["rm_hi"][(a >> np.uint32(8)) & np.uint32(0xFF)]
    u_m = tables["u_tab"][m]
    b_mask = c_mask ^ u_m
    p_mask = np.uint32(tables["p_mask"])
    t_par = ((p_mask >> m) & np.uint32(1)) ^ (_l5_popcount_u32(c_mask & u_m) & np.uint32(1))
    z31_bit = (_l5_popcount_u32(z_lsb_31) & np.uint32(1)) ^ t_par
    z_lsb = z_lsb_31 | (z31_bit << np.uint32(31))

    shifts = np.arange(L5_DIM, dtype=np.uint32)
    b_bits = ((b_mask[..., None] >> shifts) & np.uint32(1)).astype(np.int16)
    z_bits = ((z_lsb[..., None] >> shifts) & np.uint32(1)).astype(np.uint8)
    z_bits |= (((w2[..., None] >> shifts) & np.uint32(1)).astype(np.uint8) << np.uint8(1))
    p_int = h.astype(np.int16)[..., None] + np.int16(2) * b_bits + np.int16(4) * z_bits.astype(np.int16)
    return (
        p_int,
        z_bits,
        h.astype(np.uint8),
        m.astype(np.uint8),
        a.astype(np.uint16),
        q6.astype(np.uint8),
    )


def dequantize_l5_r4(
    packed: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    dim: int | None = None,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize `.vpack v3` `l5_r4` codes -> `(d_hat [N, D] f32, bias_f32 [N])`."""
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    n_vecs = int(packed.shape[0])
    inferred_dim = (int(packed.shape[1]) // L5_R4_WORDS_PER_128D) * 128
    d = validate_v3_dim(inferred_dim if dim is None else dim)
    if n_vecs == 0:
        return np.empty((0, d), dtype=np.float32), np.empty((0,), dtype=np.float32)

    p_int, z_bits, _, _, _, sg6 = unpack_l5_r4_codes_np(packed, dim=d)
    lut = l5_r4_subgain_lut(spec.mode)
    g64 = lut[sg6]  # [N, B // 2]
    g_blk = np.repeat(g64, 2, axis=-1)  # [N, B]
    if not spec.dual_grid:
        sh0 = np.float32(l5_r4_shift_base(symmetric))
        y_blk = p_int.astype(np.float32) + sh0  # [N, B, 32]
    else:
        m1_blk = np.repeat(((sg6 >> np.uint8(5)) & np.uint8(1)) != 0, 2, axis=-1)
        cz1_blk = np.where(m1_blk, np.float32(spec.c_z1_mode1), np.float32(spec.c_z1_mode0))
        sh0_blk = np.where(
            m1_blk,
            np.float32(l5_r4_shift_base(True, c_z1=spec.c_z1_mode1)),
            np.float32(l5_r4_shift_base(True, c_z1=spec.c_z1_mode0)),
        )
        z1_bits = ((z_bits >> np.uint8(1)) & np.uint8(1)).astype(np.float32)
        # Exact algebraic identity: h + 2*b + 4*z0 + cz1*z1 == p_int + (cz1 - 8)*z1
        y_blk = sh0_blk[..., None] + p_int.astype(np.float32) + (cz1_blk[..., None] - np.float32(8.0)) * z1_bits
    y_scaled = (y_blk * g_blk[..., None]).reshape(n_vecs, d)
    scales = scale_bias_f16[:, 0].astype(np.float32)
    biases = scale_bias_f16[:, 1].astype(np.float32)
    return np.ascontiguousarray(y_scaled * scales[:, None], dtype=np.float32), np.ascontiguousarray(
        biases, dtype=np.float32
    )


def _fht_last_axis_np(a: np.ndarray) -> np.ndarray:
    """In-place-style exact unnormalized Fast Hadamard Transform along last axis (power-of-2)."""
    h = np.array(a, dtype=np.float32, copy=True)
    n = int(h.shape[-1])
    step = 1
    while step < n:
        h = h.reshape(*h.shape[:-1], n // (2 * step), 2, step)
        u = h[..., 0, :]
        v = h[..., 1, :]
        h = np.stack([u + v, u - v], axis=-2).reshape(*a.shape)
        step *= 2
    return h


def _encode_l5_r4_blocks_cpu(
    v_scaled: np.ndarray,
    x_raw: np.ndarray,
    *,
    l1: int = 4,
    l2: int = 2,
    symmetric: bool = True,
    c_z1: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-NumPy 2-level Plotkin-Dumer L_5 R=4 block encoder (100% certified L_5 parity).

    Supports both uniform `c_z1=8.0` and warped overlapping-MSB bitplane weights (`c_z1 in {5.5, 6.5, 7.5}`).
    Returns `(z_tilde [M,32] u8, h [M] u8, m [M] u8, rm_msg [M] u16, xy [M] f32, yy [M] f32)`.
    """
    m_total = int(v_scaled.shape[0])
    tables = _l5_vpack_tables()
    u_bin = tables["u_bin"]  # (32, 32)
    u_masks = tables["u_tab"]  # (32,)
    p_bits = tables["p_bits"].astype(np.uint32)  # (32,)
    rm14_mask = tables["rm14_mask"]  # (32,)
    rm14_bin = tables["rm14_bin"]  # (32, 16)
    rm13_mask = tables["rm13_mask"]  # (16,)
    rm13_bin = tables["rm13_bin"]  # (16, 8)

    cz1_f = np.float32(c_z1)
    is_warped = float(c_z1) != 8.0
    sh_base = np.float32(l5_r4_shift_base(symmetric, c_z1=c_z1))
    z_hi = np.float32(3.0)
    inf = np.float32(1e30)
    shifts32 = np.arange(32, dtype=np.uint32)
    shifts8 = np.arange(8, dtype=np.uint32)

    out_z = np.empty((m_total, 32), dtype=np.uint8)
    out_h = np.empty((m_total,), dtype=np.uint8)
    out_m = np.empty((m_total,), dtype=np.uint8)
    out_a = np.empty((m_total,), dtype=np.uint16)
    out_xy = np.empty((m_total,), dtype=np.float32)
    out_yy = np.empty((m_total,), dtype=np.float32)

    chunk_m = 256
    for st in range(0, m_total, chunk_m):
        ed = min(st + chunk_m, m_total)
        mc = ed - st
        v_my = v_scaled[st:ed].astype(np.float32, copy=False) - sh_base
        xr = x_raw[st:ed].astype(np.float32, copy=False)

        best_err = np.full((mc, 32), inf, dtype=np.float32)
        best_h = np.zeros((mc, 32), dtype=np.uint8)
        best_cmask = np.zeros((mc, 32), dtype=np.uint32)
        best_fidx = np.full((mc, 32), -1, dtype=np.int32)

        z0_arr = np.empty((2, mc, 32), dtype=np.int32)
        z1_arr = np.empty((2, mc, 32), dtype=np.int32)
        s0_arr = np.empty((2, mc, 32), dtype=np.int32)
        s1_arr = np.empty((2, mc, 32), dtype=np.int32)

        for h in (0, 1):
            y = v_my - np.float32(h)
            if not is_warped:
                u0 = np.float32(0.25) * y
                u1 = u0 - np.float32(0.5)
                z0f = np.clip(np.rint(u0), np.float32(0.0), z_hi)
                z1f = np.clip(np.rint(u1), np.float32(0.0), z_hi)
                res0 = np.float32(4.0) * z0f - y
                res1 = (np.float32(2.0) + np.float32(4.0) * z1f) - y
                e0 = res0 * res0
                e1 = res1 * res1

                c0_p = np.where(z0f + np.float32(1.0) <= z_hi, np.float32(16.0) + np.float32(8.0) * res0, inf)
                c0_m = np.where(z0f - np.float32(1.0) >= np.float32(0.0), np.float32(16.0) - np.float32(8.0) * res0, inf)
                u0_p = c0_p <= c0_m
                d0 = np.where(u0_p, c0_p, c0_m)

                c1_p = np.where(z1f + np.float32(1.0) <= z_hi, np.float32(16.0) + np.float32(8.0) * res1, inf)
                c1_m = np.where(z1f - np.float32(1.0) >= np.float32(0.0), np.float32(16.0) - np.float32(8.0) * res1, inf)
                u1_p = c1_p <= c1_m
                d1 = np.where(u1_p, c1_p, c1_m)

                z0i = z0f.astype(np.int32)
                z1i = z1f.astype(np.int32)
                z0_arr[h] = z0i
                z1_arr[h] = z1i
                s0_arr[h] = np.where(u0_p, np.int32(1), np.int32(-1))
                s1_arr[h] = np.where(u1_p, np.int32(1), np.int32(-1))
            else:
                cz1_p4 = np.float32(4.0) + cz1_f
                # b = 0: z in {0, 1, 2, 3} -> values {0, 4, cz1, 4 + cz1}
                e00 = y * y
                e02 = (cz1_f - y) ** 2
                e01 = (np.float32(4.0) - y) ** 2
                e03 = (cz1_p4 - y) ** 2
                ev0 = np.minimum(e00, e02)
                zev0 = np.where(e00 <= e02, np.int32(0), np.int32(2))
                od0 = np.minimum(e01, e03)
                zod0 = np.where(e01 <= e03, np.int32(1), np.int32(3))
                pick_ev0 = ev0 <= od0
                e0 = np.where(pick_ev0, ev0, od0)
                d0 = np.abs(od0 - ev0)
                z0i = np.where(pick_ev0, zev0, zod0)
                z0_alt = np.where(pick_ev0, zod0, zev0)

                # b = 1: y1 = y - 2.0
                y1 = y - np.float32(2.0)
                e10 = y1 * y1
                e12 = (cz1_f - y1) ** 2
                e11 = (np.float32(4.0) - y1) ** 2
                e13 = (cz1_p4 - y1) ** 2
                ev1 = np.minimum(e10, e12)
                zev1 = np.where(e10 <= e12, np.int32(0), np.int32(2))
                od1 = np.minimum(e11, e13)
                zod1 = np.where(e11 <= e13, np.int32(1), np.int32(3))
                pick_ev1 = ev1 <= od1
                e1 = np.where(pick_ev1, ev1, od1)
                d1 = np.abs(od1 - ev1)
                z1i = np.where(pick_ev1, zev1, zod1)
                z1_alt = np.where(pick_ev1, zod1, zev1)

                z0_arr[h] = z0i
                z1_arr[h] = z1i
                # Store exact alternate z directly in s0_arr/s1_arr when warped
                s0_arr[h] = z0_alt
                s1_arr[h] = z1_alt

            diff = np.float32(0.5) * (e1 - e0)
            p0_mask = np.sum((z0i.astype(np.uint32) & np.uint32(1)) << shifts32[None, :], axis=-1, dtype=np.uint32)
            p1_mask = np.sum((z1i.astype(np.uint32) & np.uint32(1)) << shifts32[None, :], axis=-1, dtype=np.uint32)
            dp_mask = p0_mask ^ p1_mask

            mu = dp_mask[:, None] ^ u_masks[None, :]
            pi_m = (
                _l5_popcount_u32(p0_mask)[:, None]
                ^ p_bits[None, :]
                ^ _l5_popcount_u32(u_masks[None, :] & dp_mask[:, None])
            ) & np.uint32(1)

            xd = np.where(u_bin[None, :, :] == 1, -diff[:, None, :], diff[:, None, :])  # (mc, 32, 32)
            a1 = xd[:, :, :16]
            b1 = xd[:, :, 16:]
            dv = np.where(a1 * b1 < np.float32(0.0), np.float32(-1.0), np.float32(1.0)) * np.minimum(
                np.abs(a1), np.abs(b1)
            )
            dv_fht = _fht_last_axis_np(dv)
            abs_dv = np.abs(dv_fht)
            if l1 == 1:
                k1_all = np.argmax(abs_dv, axis=-1, keepdims=True)
            else:
                k1_all = np.argpartition(-abs_dv, l1 - 1, axis=-1)[:, :, :l1]

            for i1 in range(l1):
                bk = k1_all[:, :, i1].astype(np.uint32)
                v1 = np.take_along_axis(dv_fht, bk[..., None], axis=-1)[..., 0]
                ba0 = (v1 < np.float32(0.0)).astype(np.uint32)
                idx1 = (bk << np.uint32(1)) | ba0
                vm16 = rm14_mask[idx1]
                vm16_b = rm14_bin[idx1]
                du = a1 + np.where(vm16_b == 1, -b1, b1)

                a2 = du[:, :, :8]
                b2 = du[:, :, 8:]
                dv2 = np.where(a2 * b2 < np.float32(0.0), np.float32(-1.0), np.float32(1.0)) * np.minimum(
                    np.abs(a2), np.abs(b2)
                )
                dv2_fht = _fht_last_axis_np(dv2)
                abs_dv2 = np.abs(dv2_fht)
                if l2 == 1:
                    k2_all = np.argmax(abs_dv2, axis=-1, keepdims=True)
                else:
                    k2_all = np.argpartition(-abs_dv2, l2 - 1, axis=-1)[:, :, :l2]

                for i2 in range(l2):
                    bk2 = k2_all[:, :, i2].astype(np.uint32)
                    v2 = np.take_along_axis(dv2_fht, bk2[..., None], axis=-1)[..., 0]
                    ba2 = (v2 < np.float32(0.0)).astype(np.uint32)
                    idx2 = (bk2 << np.uint32(1)) | ba2
                    vm8 = rm13_mask[idx2]
                    vm8_b = rm13_bin[idx2]
                    du2 = a2 + np.where(vm8_b == 1, -b2, b2)

                    u8_bits = (du2 < np.float32(0.0)).astype(np.uint32)
                    odd = (np.sum(u8_bits, axis=-1) & np.uint32(1)) != 0
                    min_i = np.argmin(np.abs(du2), axis=-1)
                    u8 = np.sum(u8_bits << shifts8[None, None, :], axis=-1, dtype=np.uint32)
                    u8 = np.where(odd, u8 ^ (np.uint32(1) << min_i.astype(np.uint32)), u8)

                    c_left = u8 | ((u8 ^ vm8) << np.uint32(8))
                    c_mask = c_left | ((c_left ^ vm16) << np.uint32(16))
                    b_mask = c_mask ^ u_masks[None, :]
                    b_bits = (b_mask[..., None] >> shifts32[None, None, :]) & np.uint32(1)
                    e_cand = np.sum(np.where(b_bits == 1, e1[:, None, :], e0[:, None, :]), axis=-1)
                    nf = pi_m ^ (_l5_popcount_u32(c_mask & mu) & np.uint32(1))

                    d_cand = np.where(b_bits == 1, d1[:, None, :], d0[:, None, :])
                    fidx_raw = np.argmin(d_cand, axis=-1).astype(np.int32)
                    d_min = np.take_along_axis(d_cand, fidx_raw[..., None], axis=-1)[..., 0]
                    e_tot = np.where(nf != 0, e_cand + d_min, e_cand)
                    fidx_tot = np.where(nf != 0, fidx_raw, np.int32(-1))

                    better = e_tot < best_err
                    best_err = np.where(better, e_tot, best_err)
                    best_h = np.where(better, np.uint8(h), best_h)
                    best_cmask = np.where(better, c_mask, best_cmask)
                    best_fidx = np.where(better, fidx_tot, best_fidx)

        win_m = np.argmin(best_err, axis=-1)
        row_ar = np.arange(mc)
        win_h = best_h[row_ar, win_m]
        win_cm = best_cmask[row_ar, win_m]
        win_fi = best_fidx[row_ar, win_m]
        win_bm = win_cm ^ u_masks[win_m]
        win_b = ((win_bm[:, None] >> shifts32[None, :]) & np.uint32(1)).astype(np.int32)

        z0_sel = z0_arr[win_h, row_ar]
        z1_sel = z1_arr[win_h, row_ar]
        s0_sel = s0_arr[win_h, row_ar]
        s1_sel = s1_arr[win_h, row_ar]
        my_z = np.where(win_b == 1, z1_sel, z0_sel)
        has_flip = win_fi >= 0
        if bool(np.any(has_flip)):
            fi_rows = row_ar[has_flip]
            fi_cols = win_fi[has_flip]
            step_or_alt = np.where(
                win_b[fi_rows, fi_cols] == 1, s1_sel[fi_rows, fi_cols], s0_sel[fi_rows, fi_cols]
            )
            if not is_warped:
                my_z[fi_rows, fi_cols] += step_or_alt
            else:
                my_z[fi_rows, fi_cols] = step_or_alt

        if not is_warped:
            my_y = (
                win_h.astype(np.float32)[:, None]
                + np.float32(2.0) * win_b.astype(np.float32)
                + np.float32(4.0) * my_z.astype(np.float32)
            ) + sh_base
        else:
            my_y = (
                sh_base
                + win_h.astype(np.float32)[:, None]
                + np.float32(2.0) * win_b.astype(np.float32)
                + np.float32(4.0) * (my_z & np.int32(1)).astype(np.float32)
                + cz1_f * ((my_z >> np.int32(1)) & np.int32(1)).astype(np.float32)
            )
        out_z[st:ed] = my_z.astype(np.uint8)
        out_h[st:ed] = win_h.astype(np.uint8)
        out_m[st:ed] = win_m.astype(np.uint8)
        out_a[st:ed] = _c_mask_to_rm_msg_np(win_cm).astype(np.uint16)
        out_xy[st:ed] = np.sum(xr * my_y, axis=-1, dtype=np.float32)
        out_yy[st:ed] = np.sum(my_y * my_y, axis=-1, dtype=np.float32)

    return out_z, out_h, out_m, out_a, out_xy, out_yy


_L5_METAL_ENC_HEADER_CACHE: str | None = None


def _build_l5_r4_encoder_header() -> str:
    global _L5_METAL_ENC_HEADER_CACHE
    if _L5_METAL_ENC_HEADER_CACHE is not None:
        return _L5_METAL_ENC_HEADER_CACHE

    tables = _l5_vpack_tables()
    u_masks_str = ", ".join(f"0x{int(x):08x}u" for x in tables["u_tab"])
    rm14_str = ", ".join(f"0x{int(x):04x}u" for x in tables["rm14_mask"])
    rm13_str = ", ".join(f"0x{int(x):02x}u" for x in tables["rm13_mask"])
    p_bits_mask = int(tables["p_mask"])

    _L5_METAL_ENC_HEADER_CACHE = f"""
#include <metal_stdlib>
using namespace metal;

constant uint U_MASKS[32] = {{ {u_masks_str} }};
constant uint P_BITS_MASK = 0x{p_bits_mask:08x}u;
constant ushort RM14_MASK16[32] = {{ {rm14_str} }};
constant uchar RM13_MASK8[16] = {{ {rm13_str} }};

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

inline float minsum_comb(float a, float b) {{
    float s = (a * b < 0.0f) ? -1.0f : 1.0f;
    return s * min(fabs(a), fabs(b));
}}

inline float compute_dmin_tg(
    uint b_mask, const threadgroup float* d0_tg, const threadgroup float* d1_tg, thread int& flip_idx_out
) {{
    float dmin = INFINITY;
    int fidx = 0;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        float dv = ((b_mask >> i) & 1u) ? d1_tg[i] : d0_tg[i];
        if (dv < dmin) {{ dmin = dv; fidx = int(i); }}
    }}
    flip_idx_out = fidx;
    return dmin;
}}

inline float compute_exact_e_tg(
    uint b_mask, const threadgroup float* e0_tg, const threadgroup float* e1_tg
) {{
    float s = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {{
        s += ((b_mask >> i) & 1u) ? e1_tg[i] : e0_tg[i];
    }}
    return s;
}}
"""
    return _L5_METAL_ENC_HEADER_CACHE


@lru_cache(maxsize=8)
def _build_l5_r4_block_encoder_kernel(l1: int = 4, l2: int = 2) -> Any:
    """Fused 32D L_5 R=4 Plotkin-Dumer Metal block encoder (`B2_4x2` / `B2_1x1`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = f"""
    constexpr uint NUM_SG = 4u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_blks_total = params[0];
    uint blks_per_norm = params[1];
    float z_hi = float(params[2]);
    float shift_base = as_type<float>(params[3]);
    float alpha = as_type<float>(params[4]);

    uint tid = thread_position_in_grid.x;
    uint blk_id = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (blk_id >= n_blks_total) return;

    float x_raw = x_in[(size_t)blk_id * 32u + lane];
    uint norm_id = blk_id / blks_per_norm;
    float scale_in = alpha * inv_rms[norm_id];
    float v_my = x_raw * scale_in - shift_base;

    uchar z0_h[2], z1_h[2];
    char s0_h[2], s1_h[2];

    float best_err = INFINITY;
    uint best_h = 0u;
    uint best_cmask = 0u;
    int best_fidx = -1;

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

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

        float shared_best = simd_min(best_err);
        float eps = max(2e-3f, 2e-4f * base);
        uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

        float xd[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {{
            xd[i] = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
        }}

        float dv[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {{
            dv[i] = minsum_comb(xd[i], xd[i + 16u]);
        }}
        fht16_f32(dv);

        uint picked1 = 0u;
        for (uint l1_i = 0u; l1_i < {l1}u; ++l1_i) {{
            float bv = -1.0f;
            uint bk = 0u;
            uint ba0 = 0u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {{
                if ((picked1 & (1u << k)) == 0u) {{
                    float av = fabs(dv[k]);
                    if (av > bv) {{ bv = av; bk = k; ba0 = (dv[k] < 0.0f) ? 1u : 0u; }}
                }}
            }}
            picked1 |= (1u << bk);
            uint vm16 = uint(RM14_MASK16[(bk << 1u) | ba0]);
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

            uint picked2 = 0u;
            for (uint l2_i = 0u; l2_i < {l2}u; ++l2_i) {{
                float bv2 = -1.0f;
                uint bk2 = 0u;
                uint ba2 = 0u;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {{
                    if ((picked2 & (1u << k)) == 0u) {{
                        float av = fabs(dv2[k]);
                        if (av > bv2) {{ bv2 = av; bk2 = k; ba2 = (dv2[k] < 0.0f) ? 1u : 0u; }}
                    }}
                }}
                picked2 |= (1u << bk2);
                uint vm8 = uint(RM13_MASK8[(bk2 << 1u) | ba2]);

                float du2[8];
                uint u8 = 0u;
                float min_a = INFINITY;
                uint min_i = 0u;
                float corr = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {{
                    float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
                    du2[i] = val;
                    if (val < 0.0f) u8 |= (1u << i);
                    float av = fabs(val);
                    corr += av;
                    if (av < min_a) {{ min_a = av; min_i = i; }}
                }}
                if (popcount(u8) & 1u) {{
                    u8 ^= (1u << min_i);
                    corr -= 2.0f * min_a;
                }}
                float e_unc = base - corr;
                if (e_unc >= shared_best + eps) continue;

                uint cL = u8 | ((u8 ^ vm8) << 8u);
                uint c_mask = cL | ((cL ^ vm16) << 16u);
                uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                if (nf == 0u) {{
                    float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                    if (e < best_err) {{
                        best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                        if (e < shared_best) shared_best = e;
                    }}
                }} else {{
                    if (e_unc + d_lo < shared_best + eps) {{
                        uint b_mask = c_mask ^ um;
                        int fidx = -1;
                        float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                        if (e < best_err) {{
                            best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                            if (e < shared_best) shared_best = e;
                        }}
                    }}
                    if (par_toggle != 0u && par_toggle != 0xFFu) {{
                        float c1 = INFINITY, c0 = INFINITY;
                        uint i1 = 0u, i0 = 0u;
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {{
                            float cf = 2.0f * (((u8 >> i) & 1u) ? -du2[i] : du2[i]);
                            if ((par_toggle >> i) & 1u) {{ if (cf < c1) {{ c1 = cf; i1 = i; }} }}
                            else                        {{ if (cf < c0) {{ c0 = cf; i0 = i; }} }}
                        }}
                        float e_alt = e_unc + c1 + c0;
                        if (e_alt < shared_best + eps) {{
                            uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                            uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                            uint cMa = cLa | ((cLa ^ vm16) << 16u);
                            float ea = compute_exact_e_tg(cMa ^ um, tg_e0[sg], tg_e1[sg]);
                            if (ea < best_err) {{
                                best_err = ea; best_h = h; best_cmask = cMa; best_fidx = -1;
                                if (ea < shared_best) shared_best = ea;
                            }}
                        }}
                    }}
                }}
            }}
            if ({l1}u >= 4u) {{
                shared_best = simd_min(best_err);
            }}
        }}
    }}

    float g_min_err = simd_min(best_err);
    uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);

    uint win_h = simd_shuffle(best_h, win_lane);
    uint win_cmask = simd_shuffle(best_cmask, win_lane);
    int win_fidx = simd_shuffle(best_fidx, win_lane);

    uint win_bmask = win_cmask ^ U_MASKS[win_lane];
    uint my_b = (win_bmask >> lane) & 1u;
    int my_z = int(my_b ? z1_h[win_h] : z0_h[win_h]);
    if (int(lane) == win_fidx) {{
        my_z += int(my_b ? s1_h[win_h] : s0_h[win_h]);
    }}

    float my_y = float(int(win_h) + 2 * int(my_b) + 4 * my_z) + shift_base;
    float xy_blk = simd_sum(x_raw * my_y);
    float yy_blk = simd_sum(my_y * my_y);

    uint z_lsb_31 = simd_or((((uint(my_z) & 1u) != 0u) && (lane < 31u)) ? (1u << lane) : 0u);
    uint z_msb_32 = simd_or((((uint(my_z) >> 1u) & 1u) != 0u) ? (1u << lane) : 0u);

    if (lane == 0u) {{
        uint rm_msg = c_mask_to_rm_msg(win_cmask);
        out_w0[blk_id] = z_lsb_31 | ((win_h & 1u) << 31u);
        out_w1[blk_id] = (rm_msg & 0xFFFFu) | ((win_lane & 31u) << 16u);
        out_w2[blk_id] = z_msb_32;
        out_stats[(size_t)blk_id * 2u] = xy_blk;
        out_stats[(size_t)blk_id * 2u + 1u] = yy_blk;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_blkenc_b2_{l1}x{l2}",
        input_names=["x_in", "inv_rms", "params"],
        output_names=["out_w0", "out_w1", "out_w2", "out_stats"],
        source=src,
        header=_build_l5_r4_encoder_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=16)
def _build_l5_r4_pack_finalize_kernel(dim: int) -> Any:
    """Single-launch GPU finalizer: per-64D 6-bit sub-gain + FP16 (scale, bias) + 11 u32/128D pack."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    g = b // 2
    c = b // 4
    out_words = c * L5_R4_WORDS_PER_128D
    src = f"""
    uint N = params[0];
    uint n = thread_position_in_grid.x;
    if (n >= N) return;
    auto w0_row = w0_in + (size_t)n * {b}u;
    auto w1_row = w1_in + (size_t)n * {b}u;
    auto w2_row = w2_in + (size_t)n * {b}u;
    auto st = stats_in + (size_t)n * {2 * b}u;

    float log_sum = 0.0f;
    float s_g[{g}];
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float xy = st[(gi * 2u) * 2u] + st[(gi * 2u + 1u) * 2u];
        float yy = st[(gi * 2u) * 2u + 1u] + st[(gi * 2u + 1u) * 2u + 1u];
        float sgv = (yy > 1e-12f && xy > 0.0f) ? (xy / yy) : 1e-6f;
        s_g[gi] = sgv;
        log_sum += log2(max(sgv, 1e-7f));
    }}
    float log_ref = log_sum / float({g}u);
    float sum_gxy = 0.0f, sum_g2yy = 0.0f;
    uint q_g[{g}];
    #pragma unroll
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float lrat = log2(max(s_g[gi], 1e-7f)) - log_ref;
        int qi = clamp(int(metal::rint(32.0f + 24.0f * lrat)), 0, 63);
        q_g[gi] = uint(qi);
        float gf = exp2(float(qi - 32) / 24.0f);
        float xy = st[(gi * 2u) * 2u] + st[(gi * 2u + 1u) * 2u];
        float yy = st[(gi * 2u) * 2u + 1u] + st[(gi * 2u + 1u) * 2u + 1u];
        sum_gxy += gf * xy;
        sum_g2yy += (gf * gf) * yy;
    }}
    float s_opt = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 0.0f;
    half s_h = half(s_opt);
    float sf = float(s_h);
    half b_h = half(-0.5f * sf * sf * sum_g2yy);

    device uint* row = codes_out + (size_t)n * {out_words}u;
    #pragma unroll
    for (uint bi = 0u; bi < {b}u; ++bi) {{
        row[bi] = w0_row[bi];
        row[{b}u + bi] = w2_row[bi];
    }}
    #pragma unroll
    for (uint pi = 0u; pi < {b // 2}u; ++pi) {{
        uint a0 = w1_row[pi * 2u] & 0xFFFFu;
        uint a1 = w1_row[pi * 2u + 1u] & 0xFFFFu;
        row[{2 * b}u + pi] = a0 | (a1 << 16u);
    }}
    #pragma unroll
    for (uint ci = 0u; ci < {c}u; ++ci) {{
        uint m0 = (w1_row[ci * 4u + 0u] >> 16u) & 31u;
        uint m1 = (w1_row[ci * 4u + 1u] >> 16u) & 31u;
        uint m2 = (w1_row[ci * 4u + 2u] >> 16u) & 31u;
        uint m3 = (w1_row[ci * 4u + 3u] >> 16u) & 31u;
        row[{2 * b + b // 2}u + ci] =
            m0 | (m1 << 5u) | (m2 << 10u) | (m3 << 15u) | (q_g[ci * 2u] << 20u) | (q_g[ci * 2u + 1u] << 26u);
    }}
    sb_out[(size_t)n * 2u] = s_h;
    sb_out[(size_t)n * 2u + 1u] = b_h;
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_packfin_d{d}",
        input_names=["w0_in", "w1_in", "w2_in", "stats_in", "params"],
        output_names=["codes_out", "sb_out"],
        source=src,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _build_l5_r4_warped_block_encoder_kernel(l1: int = 4, l2: int = 2) -> Any:
    """Fused 32D warped-`c_z1` L_5 R=4 Plotkin-Dumer Metal block encoder (`fs-mlla`)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    src = f"""
    constexpr uint NUM_SG = 4u;
    threadgroup float tg_diff[NUM_SG][32];
    threadgroup float tg_e0[NUM_SG][32];
    threadgroup float tg_e1[NUM_SG][32];
    threadgroup float tg_d0[NUM_SG][32];
    threadgroup float tg_d1[NUM_SG][32];

    uint n_blks_total = params[0];
    uint blks_per_norm = params[1];
    float shift_base = as_type<float>(params[2]);
    float alpha = as_type<float>(params[3]);
    float cz1 = as_type<float>(params[4]);
    float cz1_p4 = 4.0f + cz1;

    uint tid = thread_position_in_grid.x;
    uint blk_id = tid >> 5u;
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint sg = thread_position_in_threadgroup.x >> 5u;
    if (blk_id >= n_blks_total) return;

    float x_raw = x_in[(size_t)blk_id * 32u + lane];
    uint norm_id = blk_id / blks_per_norm;
    float scale_in = alpha * inv_rms[norm_id];
    float v_my = x_raw * scale_in - shift_base;

    uchar z0_h[2], z1_h[2], z0_alt_h[2], z1_alt_h[2];

    float best_err = INFINITY;
    uint best_h = 0u;
    uint best_cmask = 0u;
    int best_fidx = -1;

    uint um = U_MASKS[lane];
    uint pm_bit = (P_BITS_MASK >> lane) & 1u;

    for (uint h = 0u; h < 2u; ++h) {{
        float y0 = v_my - float(h);
        float r00 = 0.0f - y0,   e00 = r00 * r00;
        float r02 = cz1 - y0,    e02 = r02 * r02;
        float r01 = 4.0f - y0,   e01 = r01 * r01;
        float r03 = cz1_p4 - y0, e03 = r03 * r03;
        float ev0 = (e00 <= e02) ? e00 : e02;
        uchar zev0 = (e00 <= e02) ? uchar(0) : uchar(2);
        float od0 = (e01 <= e03) ? e01 : e03;
        uchar zod0 = (e01 <= e03) ? uchar(1) : uchar(3);
        bool pick_ev0 = (ev0 <= od0);
        float e0_my = pick_ev0 ? ev0 : od0;
        float d0_my = pick_ev0 ? (od0 - ev0) : (ev0 - od0);
        uchar z0i = pick_ev0 ? zev0 : zod0;
        uchar z0a = pick_ev0 ? zod0 : zev0;

        float y1 = y0 - 2.0f;
        float r10 = 0.0f - y1,   e10 = r10 * r10;
        float r12 = cz1 - y1,    e12 = r12 * r12;
        float r11 = 4.0f - y1,   e11 = r11 * r11;
        float r13 = cz1_p4 - y1, e13 = r13 * r13;
        float ev1 = (e10 <= e12) ? e10 : e12;
        uchar zev1 = (e10 <= e12) ? uchar(0) : uchar(2);
        float od1 = (e11 <= e13) ? e11 : e13;
        uchar zod1 = (e11 <= e13) ? uchar(1) : uchar(3);
        bool pick_ev1 = (ev1 <= od1);
        float e1_my = pick_ev1 ? ev1 : od1;
        float d1_my = pick_ev1 ? (od1 - ev1) : (ev1 - od1);
        uchar z1i = pick_ev1 ? zev1 : zod1;
        uchar z1a = pick_ev1 ? zod1 : zev1;

        z0_h[h] = z0i; z1_h[h] = z1i;
        z0_alt_h[h] = z0a; z1_alt_h[h] = z1a;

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

        float shared_best = simd_min(best_err);
        float eps = max(2e-3f, 2e-4f * base);
        uint par_toggle = (mu ^ (mu >> 8u) ^ (mu >> 16u) ^ (mu >> 24u)) & 0xFFu;

        float xd[32];
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {{
            xd[i] = ((um >> i) & 1u) ? -tg_diff[sg][i] : tg_diff[sg][i];
        }}
        float dv[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) dv[i] = minsum_comb(xd[i], xd[i + 16u]);
        fht16_f32(dv);

        uint picked1 = 0u;
        for (uint l1_i = 0u; l1_i < {l1}u; ++l1_i) {{
            float bv = -1.0f; uint bk = 0u; uint ba0 = 0u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {{
                if ((picked1 & (1u << k)) == 0u) {{
                    float av = fabs(dv[k]);
                    if (av > bv) {{ bv = av; bk = k; ba0 = (dv[k] < 0.0f) ? 1u : 0u; }}
                }}
            }}
            picked1 |= (1u << bk);
            uint vm16 = uint(RM14_MASK16[(bk << 1u) | ba0]);
            float du[16];
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) du[i] = xd[i] + (((vm16 >> i) & 1u) ? -xd[i + 16u] : xd[i + 16u]);

            float dv2[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) dv2[i] = minsum_comb(du[i], du[i + 8u]);
            fht8_f32(dv2);

            uint picked2 = 0u;
            for (uint l2_i = 0u; l2_i < {l2}u; ++l2_i) {{
                float bv2 = -1.0f; uint bk2 = 0u; uint ba2 = 0u;
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {{
                    if ((picked2 & (1u << k)) == 0u) {{
                        float av = fabs(dv2[k]);
                        if (av > bv2) {{ bv2 = av; bk2 = k; ba2 = (dv2[k] < 0.0f) ? 1u : 0u; }}
                    }}
                }}
                picked2 |= (1u << bk2);
                uint vm8 = uint(RM13_MASK8[(bk2 << 1u) | ba2]);

                float du2[8]; uint u8 = 0u; float min_a = INFINITY; uint min_i = 0u; float corr = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {{
                    float val = du[i] + (((vm8 >> i) & 1u) ? -du[i + 8u] : du[i + 8u]);
                    du2[i] = val;
                    if (val < 0.0f) u8 |= (1u << i);
                    float av = fabs(val);
                    corr += av;
                    if (av < min_a) {{ min_a = av; min_i = i; }}
                }}
                if (popcount(u8) & 1u) {{ u8 ^= (1u << min_i); corr -= 2.0f * min_a; }}
                float e_unc = base - corr;
                if (e_unc >= shared_best + eps) continue;

                uint cL = u8 | ((u8 ^ vm8) << 8u);
                uint c_mask = cL | ((cL ^ vm16) << 16u);
                uint nf = pi_m ^ (popcount(c_mask & mu) & 1u);
                if (nf == 0u) {{
                    float e = compute_exact_e_tg(c_mask ^ um, tg_e0[sg], tg_e1[sg]);
                    if (e < best_err) {{
                        best_err = e; best_h = h; best_cmask = c_mask; best_fidx = -1;
                        if (e < shared_best) shared_best = e;
                    }}
                }} else {{
                    if (e_unc + d_lo < shared_best + eps) {{
                        uint b_mask = c_mask ^ um;
                        int fidx = -1;
                        float e = compute_exact_e_tg(b_mask, tg_e0[sg], tg_e1[sg])
                                + compute_dmin_tg(b_mask, tg_d0[sg], tg_d1[sg], fidx);
                        if (e < best_err) {{
                            best_err = e; best_h = h; best_cmask = c_mask; best_fidx = fidx;
                            if (e < shared_best) shared_best = e;
                        }}
                    }}
                    if (par_toggle != 0u && par_toggle != 0xFFu) {{
                        float c1 = INFINITY, c0 = INFINITY; uint i1 = 0u, i0 = 0u;
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {{
                            float cf = 2.0f * (((u8 >> i) & 1u) ? -du2[i] : du2[i]);
                            if ((par_toggle >> i) & 1u) {{ if (cf < c1) {{ c1 = cf; i1 = i; }} }}
                            else                        {{ if (cf < c0) {{ c0 = cf; i0 = i; }} }}
                        }}
                        float e_alt = e_unc + c1 + c0;
                        if (e_alt < shared_best + eps) {{
                            uint u8_alt = u8 ^ (1u << i1) ^ (1u << i0);
                            uint cLa = u8_alt | ((u8_alt ^ vm8) << 8u);
                            uint cMa = cLa | ((cLa ^ vm16) << 16u);
                            float ea = compute_exact_e_tg(cMa ^ um, tg_e0[sg], tg_e1[sg]);
                            if (ea < best_err) {{
                                best_err = ea; best_h = h; best_cmask = cMa; best_fidx = -1;
                                if (ea < shared_best) shared_best = ea;
                            }}
                        }}
                    }}
                }}
            }}
            if ({l1}u >= 4u) shared_best = simd_min(best_err);
        }}
    }}

    float g_min_err = simd_min(best_err);
    uint win_mask = simd_or((best_err == g_min_err) ? (1u << lane) : 0u);
    uint win_lane = ctz(win_mask);

    uint win_h = simd_shuffle(best_h, win_lane);
    uint win_cmask = simd_shuffle(best_cmask, win_lane);
    int win_fidx = simd_shuffle(best_fidx, win_lane);

    uint win_bmask = win_cmask ^ U_MASKS[win_lane];
    uint my_b = (win_bmask >> lane) & 1u;
    uint my_z = uint(my_b ? z1_h[win_h] : z0_h[win_h]);
    if (int(lane) == win_fidx) {{
        my_z = uint(my_b ? z1_alt_h[win_h] : z0_alt_h[win_h]);
    }}

    float my_y = shift_base + float(win_h) + (my_b ? 2.0f : 0.0f)
               + ((my_z & 1u) ? 4.0f : 0.0f) + (((my_z >> 1u) & 1u) ? cz1 : 0.0f);
    float xy_blk = simd_sum(x_raw * my_y);
    float yy_blk = simd_sum(my_y * my_y);

    uint z_lsb_31 = simd_or((((my_z & 1u) != 0u) && (lane < 31u)) ? (1u << lane) : 0u);
    uint z_msb_32 = simd_or((((my_z >> 1u) & 1u) != 0u) ? (1u << lane) : 0u);

    if (lane == 0u) {{
        uint rm_msg = c_mask_to_rm_msg(win_cmask);
        out_w0[blk_id] = z_lsb_31 | ((win_h & 1u) << 31u);
        out_w1[blk_id] = (rm_msg & 0xFFFFu) | ((win_lane & 31u) << 16u);
        out_w2[blk_id] = z_msb_32;
        out_stats[(size_t)blk_id * 2u] = xy_blk;
        out_stats[(size_t)blk_id * 2u + 1u] = yy_blk;
    }}
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_warped_blkenc_b2_{l1}x{l2}",
        input_names=["x_in", "inv_rms", "params"],
        output_names=["out_w0", "out_w1", "out_w2", "out_stats"],
        source=src,
        header=_build_l5_r4_encoder_header(),
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=32)
def _build_l5_r4_dual_pack_finalize_kernel(dim: int, compand_mode: L5R4CompandMode) -> Any:
    """Single-launch GPU finalizer for 1-bit Per-64D Dual-Grid (`m4w` bits 20..24+25, 26..30+31)."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if not spec.dual_grid:
        raise ValueError(f"Expected dual-grid compand_mode, got {compand_mode!r}")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    g = b // 2
    c = b // 4
    out_words = c * L5_R4_WORDS_PER_128D
    lut64 = l5_r4_subgain_lut(spec.mode)
    lut_str = ",\n    ".join(
        ", ".join(f"{float(v):.9e}f" for v in lut64[i : i + 8]) for i in range(0, 64, 8)
    )
    hdr = f"""
#include <metal_stdlib>
using namespace metal;
constant float DUAL_LUT[64] = {{
    {lut_str}
}};
"""
    src = f"""
    uint N = params[0];
    uint n = thread_position_in_grid.x;
    if (n >= N) return;

    auto w0_0 = w0_a + (size_t)n * {b}u;
    auto w1_0 = w1_a + (size_t)n * {b}u;
    auto w2_0 = w2_a + (size_t)n * {b}u;
    auto st_0 = stats_a + (size_t)n * {2 * b}u;

    auto w0_1 = w0_b + (size_t)n * {b}u;
    auto w1_1 = w1_b + (size_t)n * {b}u;
    auto w2_1 = w2_b + (size_t)n * {b}u;
    auto st_1 = stats_b + (size_t)n * {2 * b}u;

    constexpr float NOM0 = {spec.scale_mode0:.9e}f;
    constexpr float NOM1 = {spec.scale_mode1:.9e}f;
    constexpr float INV_STEP = {1.0 / float(spec.subgain_step):.9e}f;

    // Pass 1: geometric-mean reference log scale (re-read L1-hot stats to avoid 5*g register spill at D>=1024)
    float log_sum = 0.0f;
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float xy0 = st_0[(gi * 2u) * 2u] + st_0[(gi * 2u + 1u) * 2u];
        float yy0 = st_0[(gi * 2u) * 2u + 1u] + st_0[(gi * 2u + 1u) * 2u + 1u];
        float xy1 = st_1[(gi * 2u) * 2u] + st_1[(gi * 2u + 1u) * 2u];
        float yy1 = st_1[(gi * 2u) * 2u + 1u] + st_1[(gi * 2u + 1u) * 2u + 1u];

        float obj0 = (yy0 > 1e-12f && xy0 > 0.0f) ? (xy0 * xy0 / yy0) : -1.0f;
        float obj1 = (yy1 > 1e-12f && xy1 > 0.0f) ? (xy1 * xy1 / yy1) : -1.0f;
        uint p1 = (obj1 > obj0) ? 1u : 0u;

        float xy = p1 ? xy1 : xy0;
        float yy = p1 ? yy1 : yy0;
        float sgv = (yy > 1e-12f && xy > 0.0f) ? (xy / yy) : 1e-6f;
        float sr = sgv / (p1 ? NOM1 : NOM0);
        log_sum += log2(max(sr, 1e-7f));
    }}
    float log_ref = log_sum / float({g}u);

    // Pass 2: initial global scale s_glob
    float sum_gxy = 0.0f, sum_g2yy = 0.0f;
    for (uint gi = 0u; gi < {g}u; ++gi) {{
        float xy0 = st_0[(gi * 2u) * 2u] + st_0[(gi * 2u + 1u) * 2u];
        float yy0 = st_0[(gi * 2u) * 2u + 1u] + st_0[(gi * 2u + 1u) * 2u + 1u];
        float xy1 = st_1[(gi * 2u) * 2u] + st_1[(gi * 2u + 1u) * 2u];
        float yy1 = st_1[(gi * 2u) * 2u + 1u] + st_1[(gi * 2u + 1u) * 2u + 1u];

        float obj0 = (yy0 > 1e-12f && xy0 > 0.0f) ? (xy0 * xy0 / yy0) : -1.0f;
        float obj1 = (yy1 > 1e-12f && xy1 > 0.0f) ? (xy1 * xy1 / yy1) : -1.0f;
        uint p1 = (obj1 > obj0) ? 1u : 0u;

        float xy = p1 ? xy1 : xy0;
        float yy = p1 ? yy1 : yy0;
        float sgv = (yy > 1e-12f && xy > 0.0f) ? (xy / yy) : 1e-6f;
        float sr = sgv / (p1 ? NOM1 : NOM0);
        float lrat = log2(max(sr, 1e-7f)) - log_ref;
        int qi = clamp(int(metal::rint(16.0f + 24.0f * lrat)), 0, 31);
        uint sg6 = (p1 << 5u) | uint(qi);
        float gf = DUAL_LUT[sg6];
        sum_gxy += gf * xy;
        sum_g2yy += (gf * gf) * yy;
    }}

    // Pass 3: 1-pass joint (mode, q5) refinement at fixed global s_opt using O(1) log2 bracket
    float s_glob = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 1e-6f;
    sum_gxy = 0.0f;
    sum_g2yy = 0.0f;
    device uint* row = codes_out + (size_t)n * {out_words}u;
    for (uint ci = 0u; ci < {c}u; ++ci) {{
        uint sg6_pair[2];
        uint pk_pair[2];
        for (uint half_g = 0u; half_g < 2u; ++half_g) {{
            uint gi = ci * 2u + half_g;
            const float xy0 = st_0[(gi * 2u) * 2u] + st_0[(gi * 2u + 1u) * 2u];
            const float yy0 = st_0[(gi * 2u) * 2u + 1u] + st_0[(gi * 2u + 1u) * 2u + 1u];
            const float xy1 = st_1[(gi * 2u) * 2u] + st_1[(gi * 2u + 1u) * 2u];
            const float yy1 = st_1[(gi * 2u) * 2u + 1u] + st_1[(gi * 2u + 1u) * 2u + 1u];

            float best_l = INFINITY;
            uint best_sg6 = 0u;

            int q0_c;
            if (yy0 > 0.0f && s_glob != 0.0f) {{
                float g_star0 = (xy0 / yy0) / s_glob;
                if (g_star0 > 0.0f) {{
                    float qf0 = clamp(16.0f + INV_STEP * log2(clamp(g_star0 / NOM0, 1e-30f, 1e30f)), 0.0f, 31.0f);
                    q0_c = int(metal::rint(qf0));
                }} else {{
                    q0_c = 0;
                }}
            }} else {{
                q0_c = ((s_glob * xy0) > 0.0f) ? 31 : 0;
            }}
            uint i0_a = uint(max(q0_c - 1, 0));
            uint i0_b = uint(q0_c);
            uint i0_c = uint(min(q0_c + 1, 31));
            {{
                float sg_v = s_glob * DUAL_LUT[i0_a];
                float lv = (sg_v * sg_v) * yy0 - 2.0f * sg_v * xy0;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i0_a; }}
            }}
            {{
                float sg_v = s_glob * DUAL_LUT[i0_b];
                float lv = (sg_v * sg_v) * yy0 - 2.0f * sg_v * xy0;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i0_b; }}
            }}
            {{
                float sg_v = s_glob * DUAL_LUT[i0_c];
                float lv = (sg_v * sg_v) * yy0 - 2.0f * sg_v * xy0;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i0_c; }}
            }}

            int q1_c;
            if (yy1 > 0.0f && s_glob != 0.0f) {{
                float g_star1 = (xy1 / yy1) / s_glob;
                if (g_star1 > 0.0f) {{
                    float qf1 = clamp(16.0f + INV_STEP * log2(clamp(g_star1 / NOM1, 1e-30f, 1e30f)), 0.0f, 31.0f);
                    q1_c = int(metal::rint(qf1));
                }} else {{
                    q1_c = 0;
                }}
            }} else {{
                q1_c = ((s_glob * xy1) > 0.0f) ? 31 : 0;
            }}
            uint i1_a = 32u + uint(max(q1_c - 1, 0));
            uint i1_b = 32u + uint(q1_c);
            uint i1_c = 32u + uint(min(q1_c + 1, 31));
            {{
                float sg_v = s_glob * DUAL_LUT[i1_a];
                float lv = (sg_v * sg_v) * yy1 - 2.0f * sg_v * xy1;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i1_a; }}
            }}
            {{
                float sg_v = s_glob * DUAL_LUT[i1_b];
                float lv = (sg_v * sg_v) * yy1 - 2.0f * sg_v * xy1;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i1_b; }}
            }}
            {{
                float sg_v = s_glob * DUAL_LUT[i1_c];
                float lv = (sg_v * sg_v) * yy1 - 2.0f * sg_v * xy1;
                if (lv < best_l) {{ best_l = lv; best_sg6 = i1_c; }}
            }}

            uint p1 = (best_sg6 >> 5u) & 1u;
            sg6_pair[half_g] = best_sg6;
            pk_pair[half_g] = p1;
            float gf = DUAL_LUT[best_sg6];
            float xy = p1 ? xy1 : xy0;
            float yy = p1 ? yy1 : yy0;
            sum_gxy += gf * xy;
            sum_g2yy += (gf * gf) * yy;

            uint b0 = gi * 2u;
            uint b1 = b0 + 1u;
            row[b0] = p1 ? w0_1[b0] : w0_0[b0];
            row[b1] = p1 ? w0_1[b1] : w0_0[b1];
            row[{b}u + b0] = p1 ? w2_1[b0] : w2_0[b0];
            row[{b}u + b1] = p1 ? w2_1[b1] : w2_0[b1];
            uint a0 = (p1 ? w1_1[b0] : w1_0[b0]) & 0xFFFFu;
            uint a1 = (p1 ? w1_1[b1] : w1_0[b1]) & 0xFFFFu;
            row[{2 * b}u + gi] = a0 | (a1 << 16u);
        }}
        uint p0 = pk_pair[0];
        uint p1 = pk_pair[1];
        uint m0 = ((p0 ? w1_1[ci * 4u + 0u] : w1_0[ci * 4u + 0u]) >> 16u) & 31u;
        uint m1 = ((p0 ? w1_1[ci * 4u + 1u] : w1_0[ci * 4u + 1u]) >> 16u) & 31u;
        uint m2 = ((p1 ? w1_1[ci * 4u + 2u] : w1_0[ci * 4u + 2u]) >> 16u) & 31u;
        uint m3 = ((p1 ? w1_1[ci * 4u + 3u] : w1_0[ci * 4u + 3u]) >> 16u) & 31u;
        row[{2 * b + b // 2}u + ci] =
            m0 | (m1 << 5u) | (m2 << 10u) | (m3 << 15u) | (sg6_pair[0] << 20u) | (sg6_pair[1] << 26u);
    }}

    float s_opt = (sum_g2yy > 1e-12f) ? (sum_gxy / sum_g2yy) : 0.0f;
    half s_h = half(s_opt);
    float sf = float(s_h);
    half b_h = half(-0.5f * sf * sf * sum_g2yy);
    sb_out[(size_t)n * 2u] = s_h;
    sb_out[(size_t)n * 2u + 1u] = b_h;
"""
    return mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_dg_packfin_{spec.mode}_d{d}",
        input_names=["w0_a", "w1_a", "w2_a", "stats_a", "w0_b", "w1_b", "w2_b", "stats_b", "params"],
        output_names=["codes_out", "sb_out"],
        source=src,
        header=hdr,
        ensure_row_contiguous=True,
    )


def _encode_l5_r4_warped_blocks_metal(
    mx: Any,
    enc_kern: Any,
    x_mx: Any,
    inv_rms: Any,
    *,
    c_z1: float,
    alphas: tuple[float, ...],
    symmetric: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """Run 1-alpha or multi-alpha per-64D warped Metal block encoder, keeping max `xy_g^2 / yy_g`."""
    c_n, dim = int(x_mx.shape[0]), int(x_mx.shape[1])
    b = dim // L5_DIM
    g = b // 2
    n_blks = c_n * b
    grid_enc = ((n_blks * 32 + 127) // 128) * 128
    sh_bits = struct.unpack("I", struct.pack("f", float(l5_r4_shift_base(symmetric, c_z1=c_z1))))[0]
    cz_bits = struct.unpack("I", struct.pack("f", float(c_z1)))[0]

    best: tuple[Any, Any, Any, Any] | None = None
    best_obj: Any = None
    for al in alphas:
        al_bits = struct.unpack("I", struct.pack("f", float(al)))[0]
        params = mx.array([n_blks, 2, sh_bits, al_bits, cz_bits], dtype=mx.uint32)
        w0, w1, w2, st = enc_kern(  # guard: allow-fp32
            inputs=[x_mx, inv_rms, params],
            grid=(grid_enc, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(c_n, b), (c_n, b), (c_n, b), (c_n, b, 2)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
        )
        if len(alphas) == 1:
            return w0, w1, w2, st
        st_g = st.reshape(c_n, g, 2, 2).sum(axis=2)
        xy = st_g[:, :, 0]
        yy = st_g[:, :, 1]
        obj = mx.where((yy > 1e-12) & (xy > 0.0), (xy * xy) / mx.maximum(yy, 1e-12), -1.0)
        if best is None:
            best = (w0, w1, w2, st)
            best_obj = obj
        else:
            better = obj > best_obj
            best_obj = mx.where(better, obj, best_obj)
            bb = mx.repeat(better, 2, axis=1)
            best = (
                mx.where(bb, w0, best[0]),
                mx.where(bb, w1, best[1]),
                mx.where(bb, w2, best[2]),
                mx.where(bb[:, :, None], st, best[3]),
            )
    assert best is not None
    return best


def _encode_l5_r4_blocks_multialpha_cpu(
    arr: np.ndarray,
    inv_rms_g64: np.ndarray,
    *,
    c_z1: float,
    alphas: tuple[float, ...],
    l1: int,
    l2: int,
    symmetric: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 1-alpha or multi-alpha per-64D CPU block encoder, returning `[N, B, ...]` arrays."""
    n_vecs, dim = int(arr.shape[0]), int(arr.shape[1])
    b = dim // L5_DIM
    g = b // 2
    x_g64 = arr.reshape(n_vecs, g, 64)
    x_blks = arr.reshape(n_vecs * b, L5_DIM)

    best: list[np.ndarray] | None = None
    best_obj: np.ndarray | None = None
    for al in alphas:
        v_scaled = (x_g64 * inv_rms_g64 * np.float32(al)).reshape(n_vecs * b, L5_DIM)
        z_f, h_f, m_f, a_f, xy_f, yy_f = _encode_l5_r4_blocks_cpu(
            v_scaled, x_blks, l1=l1, l2=l2, symmetric=symmetric, c_z1=c_z1
        )
        cand = [
            z_f.reshape(n_vecs, b, L5_DIM),
            h_f.reshape(n_vecs, b),
            m_f.reshape(n_vecs, b),
            a_f.reshape(n_vecs, b),
            xy_f.reshape(n_vecs, b),
            yy_f.reshape(n_vecs, b),
        ]
        if len(alphas) == 1:
            return tuple(cand)  # type: ignore[return-value]
        xy_g = cand[4].reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        yy_g = cand[5].reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        obj = np.where((yy_g > 1e-12) & (xy_g > 0.0), (xy_g * xy_g) / np.maximum(yy_g, 1e-12), -1.0)
        if best is None:
            best = cand
            best_obj = obj
        else:
            assert best_obj is not None
            better = obj > best_obj
            if bool(np.any(better)):
                best_obj = np.where(better, obj, best_obj)
                bb = np.repeat(better, 2, axis=-1)
                best[0] = np.where(bb[..., None], cand[0], best[0])
                for k in range(1, 6):
                    best[k] = np.where(bb, cand[k], best[k])
    assert best is not None
    return tuple(best)  # type: ignore[return-value]


def _finalize_l5_r4_dual_cpu(
    cand0: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    cand1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    spec: L5R4CompandSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Finalize 1-bit per-64D Dual-Grid (`m4w` bits 20..24+25, 26..30+31) with 1-pass joint refinement."""
    z0, h0, m0, a0, xy0, yy0 = cand0
    z1, h1, m1, a1, xy1, yy1 = cand1
    n_vecs, b = int(h0.shape[0]), int(h0.shape[1])
    g = b // 2

    xy0_g = xy0.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    yy0_g = yy0.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    xy1_g = xy1.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
    yy1_g = yy1.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)

    obj0 = np.where((yy0_g > 1e-12) & (xy0_g > 0.0), (xy0_g * xy0_g) / np.maximum(yy0_g, 1e-12), -1.0)
    obj1 = np.where((yy1_g > 1e-12) & (xy1_g > 0.0), (xy1_g * xy1_g) / np.maximum(yy1_g, 1e-12), -1.0)
    pick1 = obj1 > obj0

    lut = l5_r4_subgain_lut(spec.mode).astype(np.float64)
    nom_m = np.where(pick1, float(spec.scale_mode1), float(spec.scale_mode0))
    xy_g = np.where(pick1, xy1_g, xy0_g)
    yy_g = np.where(pick1, yy1_g, yy0_g)
    s_g = np.where((yy_g > 1e-12) & (xy_g > 0.0), xy_g / np.maximum(yy_g, 1e-12), 1e-6)
    log_s = np.log2(np.maximum(s_g / nom_m, 1e-7))
    log_ref = np.mean(log_s, axis=-1, keepdims=True)
    q5 = np.clip(np.rint(16.0 + (log_s - log_ref) / float(spec.subgain_step)), 0.0, 31.0).astype(np.uint32)

    sg6_init = (pick1.astype(np.uint32) << np.uint32(5)) | q5
    gf = lut[sg6_init]
    sum_gxy_init = np.sum(gf * xy_g, axis=-1, keepdims=True)
    sum_g2yy_init = np.sum((gf * gf) * yy_g, axis=-1, keepdims=True)
    s_glob = np.where(sum_g2yy_init > 1e-12, sum_gxy_init / np.maximum(sum_g2yy_init, 1e-12), 1e-6)

    # 1-pass joint (mode, q5) refinement at fixed global s_glob (matches GPU finalizer identically)
    sg0 = s_glob[:, :, None] * lut[:32][None, None, :]
    sg1 = s_glob[:, :, None] * lut[32:][None, None, :]
    loss0 = (sg0 * sg0) * yy0_g[:, :, None] - 2.0 * sg0 * xy0_g[:, :, None]
    loss1 = (sg1 * sg1) * yy1_g[:, :, None] - 2.0 * sg1 * xy1_g[:, :, None]
    q5_0 = np.argmin(loss0, axis=-1).astype(np.uint32)
    q5_1 = np.argmin(loss1, axis=-1).astype(np.uint32)
    pick1 = np.min(loss1, axis=-1) < np.min(loss0, axis=-1)
    q5 = np.where(pick1, q5_1, q5_0)
    xy_g = np.where(pick1, xy1_g, xy0_g)
    yy_g = np.where(pick1, yy1_g, yy0_g)

    sg6 = (pick1.astype(np.uint32) << np.uint32(5)) | q5
    gf = lut[sg6]
    sum_gxy = np.sum(gf * xy_g, axis=-1)
    sum_g2yy = np.sum((gf * gf) * yy_g, axis=-1)
    s_opt = np.where(sum_g2yy > 1e-12, sum_gxy / np.maximum(sum_g2yy, 1e-12), 0.0)
    s_f16 = s_opt.astype(np.float16)
    sf64 = s_f16.astype(np.float64)
    b_f16 = (-0.5 * (sf64 * sf64) * sum_g2yy).astype(np.float16)

    pick1_blk = np.repeat(pick1, 2, axis=-1)
    z_win = np.where(pick1_blk[..., None], z1, z0)
    h_win = np.where(pick1_blk, h1, h0)
    m_win = np.where(pick1_blk, m1, m0)
    a_win = np.where(pick1_blk, a1, a0)

    codes_out = pack_l5_r4_codes_np(
        z_win, h_win, m_win, a_win, subgain_q6=q5, compand_mode_bits=pick1.astype(np.uint32)
    )
    sb_out = np.ascontiguousarray(np.stack([s_f16, b_f16], axis=-1), dtype=np.float16)
    return codes_out, sb_out


def encode_l5_r4(
    d_centered_rot: np.ndarray,
    *,
    symmetric: bool = True,
    alpha: float = L5_R4_DEFAULT_ALPHA,
    encoder: Literal["B2_4x2", "B2_1x1"] = "B2_4x2",
    compand_mode: L5R4CompandMode = "none",
    alpha_mode: L5R4AlphaMode = "1a",
    use_metal: bool | Literal["auto"] | None = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N, D)` centered-rotated vectors into `.vpack v3` `l5_r4` (`11 u32/128D` + FP16 `(scale, bias)`).

    Uses fused 32-coset SIMDgroup Plotkin-Dumer Metal encoding (`B2_4x2` default, `B2_1x1` fast
    mode) when Metal GPU is active, with an exact vectorized pure-NumPy Plotkin-Dumer fallback on
    CPU-only hosts.

    Companding profiles (`fs-mlla`, zero extra bytes):
      - `compand_mode="none"`: legacy uniform `c_z1=8.0` + 6-bit per-64D `subgain_q6`.
      - `compand_mode="dg_55_75"`: 1-bit per-64D Dual-Grid `c_z1 in {5.5, 7.5}` (primary full-scan winner).
      - `compand_mode="dg_65_75"`: 1-bit per-64D Dual-Grid `c_z1 in {6.5, 7.5}` (`fs-l4w5`-safe 1-bit `z_msb`).
      - `alpha_mode="1a"` (fast single-alpha) or `"4a"` (encode-only 4-alpha per-64D Sabin-Gray HQ).
    """
    if encoder not in ("B2_4x2", "B2_1x1"):
        raise ValueError(f"encoder must be 'B2_4x2' or 'B2_1x1', got {encoder!r}")
    spec = l5_r4_compand_spec(compand_mode)
    eff_am = validate_l5_r4_alpha_mode(alpha_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    arr = np.asarray(d_centered_rot, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got shape {arr.shape}")
    n_vecs, dim = int(arr.shape[0]), validate_v3_dim(int(arr.shape[1]))
    n_words = l5_r4_words_per_vec(dim)
    if n_vecs == 0:
        return np.empty((0, n_words), dtype=np.uint32), np.empty((0, 2), dtype=np.float16)

    l1, l2 = (4, 2) if encoder == "B2_4x2" else (1, 1)
    b = dim // L5_DIM
    g = b // 2
    mx = _resolve_use_metal(use_metal)

    if not spec.dual_grid:
        if eff_am == "1a":
            alphas0: tuple[float, ...] = (float(alpha),)
        else:
            ratio = float(alpha) / float(L5_R4_DEFAULT_ALPHA)
            alphas0 = tuple(float(a) * ratio for a in spec.alphas_mode0_4a)

        if mx is not None:
            chunk_vecs = min(n_vecs, 16384)
            codes_out = np.empty((n_vecs, n_words), dtype=np.uint32)
            sb_out = np.empty((n_vecs, 2), dtype=np.float16)
            fin_kern = _build_l5_r4_pack_finalize_kernel(dim)
            if eff_am == "1a":
                enc_kern = _build_l5_r4_block_encoder_kernel(l1=l1, l2=l2)
                shift_bits = struct.unpack("I", struct.pack("f", float(l5_r4_shift_base(symmetric))))[0]
                alpha_bits = struct.unpack("I", struct.pack("f", float(alpha)))[0]
                for st in range(0, n_vecs, chunk_vecs):
                    ed = min(st + chunk_vecs, n_vecs)
                    c_n = ed - st
                    x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                    inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
                    n_blks = c_n * b
                    grid_enc = ((n_blks * 32 + 127) // 128) * 128
                    params_enc = mx.array([n_blks, 2, 3, shift_bits, alpha_bits], dtype=mx.uint32)
                    w0, w1, w2, stats = enc_kern(  # guard: allow-fp32
                        inputs=[x_mx, inv_rms, params_enc],
                        grid=(grid_enc, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, b), (c_n, b), (c_n, b), (c_n, b, 2)],
                        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.float32],
                    )
                    grid_fin = ((c_n + 127) // 128) * 128
                    params_fin = mx.array([c_n], dtype=mx.uint32)
                    c_mx, sb_mx = fin_kern(
                        inputs=[w0, w1, w2, stats, params_fin],
                        grid=(grid_fin, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, n_words), (c_n, 2)],
                        output_dtypes=[mx.uint32, mx.float16],
                    )
                    mx.eval(c_mx, sb_mx)  # guard: allow-eval
                    codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
                    sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
            else:
                warped_enc = _build_l5_r4_warped_block_encoder_kernel(l1=l1, l2=l2)
                for st in range(0, n_vecs, chunk_vecs):
                    ed = min(st + chunk_vecs, n_vecs)
                    c_n = ed - st
                    x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
                    inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
                    w0, w1, w2, stats = _encode_l5_r4_warped_blocks_metal(
                        mx, warped_enc, x_mx, inv_rms, c_z1=8.0, alphas=alphas0, symmetric=symmetric
                    )
                    grid_fin = ((c_n + 127) // 128) * 128
                    params_fin = mx.array([c_n], dtype=mx.uint32)
                    c_mx, sb_mx = fin_kern(
                        inputs=[w0, w1, w2, stats, params_fin],
                        grid=(grid_fin, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(c_n, n_words), (c_n, 2)],
                        output_dtypes=[mx.uint32, mx.float16],
                    )
                    mx.eval(c_mx, sb_mx)  # guard: allow-eval
                    codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
                    sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
            return codes_out, sb_out

        # Pure-NumPy CPU path (per-64D RMS norm + Plotkin-Dumer + 6-bit sub-gain finalizer)
        x_g64 = arr.reshape(n_vecs, g, 64)
        inv_rms_g64 = np.float32(1.0) / np.sqrt(
            np.mean(x_g64 * x_g64, axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-24)
        )
        z_b, h_b, m_b, a_b, xy_b, yy_b = _encode_l5_r4_blocks_multialpha_cpu(
            arr, inv_rms_g64, c_z1=8.0, alphas=alphas0, l1=l1, l2=l2, symmetric=symmetric
        )
        xy_g = xy_b.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        yy_g = yy_b.reshape(n_vecs, g, 2).sum(axis=-1, dtype=np.float64)
        s_g = np.where((yy_g > 1e-12) & (xy_g > 0.0), xy_g / np.maximum(yy_g, 1e-12), 1e-6)
        log_s = np.log2(np.maximum(s_g, 1e-7))
        log_ref = np.mean(log_s, axis=-1, keepdims=True)
        q_g = np.clip(np.rint(32.0 + 24.0 * (log_s - log_ref)), 0.0, 63.0).astype(np.uint32)
        gf = _l5_vpack_tables()["subgain6_lut"][q_g].astype(np.float64)
        sum_gxy = np.sum(gf * xy_g, axis=-1)
        sum_g2yy = np.sum((gf * gf) * yy_g, axis=-1)
        s_opt = np.where(sum_g2yy > 1e-12, sum_gxy / np.maximum(sum_g2yy, 1e-12), 0.0)
        s_f16 = s_opt.astype(np.float16)
        sf64 = s_f16.astype(np.float64)
        b_f16 = (-0.5 * (sf64 * sf64) * sum_g2yy).astype(np.float16)

        codes_out = pack_l5_r4_codes_np(z_b, h_b, m_b, a_b, subgain_q6=q_g)
        sb_out = np.ascontiguousarray(np.stack([s_f16, b_f16], axis=-1), dtype=np.float16)
        return codes_out, sb_out

    # Dual-Grid 1-bit per-64D companding path (`dg_55_75`, `dg_65_75`)
    alphas0 = (spec.alpha_mode0_1a,) if eff_am == "1a" else spec.alphas_mode0_4a
    alphas1 = (spec.alpha_mode1_1a,) if eff_am == "1a" else spec.alphas_mode1_4a

    if mx is not None:
        warped_enc = _build_l5_r4_warped_block_encoder_kernel(l1=l1, l2=l2)
        fin_dg = _build_l5_r4_dual_pack_finalize_kernel(dim, spec.mode)
        chunk_vecs = min(n_vecs, 16384)
        codes_out = np.empty((n_vecs, n_words), dtype=np.uint32)
        sb_out = np.empty((n_vecs, 2), dtype=np.float16)
        for st in range(0, n_vecs, chunk_vecs):
            ed = min(st + chunk_vecs, n_vecs)
            c_n = ed - st
            x_mx = mx.array(np.ascontiguousarray(arr[st:ed], dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
            inv_rms = mx.rsqrt(mx.mean(x_mx.reshape(-1, 64) ** 2, axis=-1) + 1e-24)
            w0_a, w1_a, w2_a, st_a = _encode_l5_r4_warped_blocks_metal(
                mx, warped_enc, x_mx, inv_rms, c_z1=spec.c_z1_mode0, alphas=alphas0, symmetric=True
            )
            w0_b, w1_b, w2_b, st_b = _encode_l5_r4_warped_blocks_metal(
                mx, warped_enc, x_mx, inv_rms, c_z1=spec.c_z1_mode1, alphas=alphas1, symmetric=True
            )
            grid_fin = ((c_n + 127) // 128) * 128
            params_fin = mx.array([c_n], dtype=mx.uint32)
            c_mx, sb_mx = fin_dg(
                inputs=[w0_a, w1_a, w2_a, st_a, w0_b, w1_b, w2_b, st_b, params_fin],
                grid=(grid_fin, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(c_n, n_words), (c_n, 2)],
                output_dtypes=[mx.uint32, mx.float16],
            )
            mx.eval(c_mx, sb_mx)  # guard: allow-eval
            codes_out[st:ed] = np.array(c_mx, dtype=np.uint32)
            sb_out[st:ed] = np.array(sb_mx, dtype=np.float16)
        return codes_out, sb_out

    x_g64 = arr.reshape(n_vecs, g, 64)
    inv_rms_g64 = np.float32(1.0) / np.sqrt(
        np.mean(x_g64 * x_g64, axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-24)
    )
    cand0 = _encode_l5_r4_blocks_multialpha_cpu(
        arr, inv_rms_g64, c_z1=spec.c_z1_mode0, alphas=alphas0, l1=l1, l2=l2, symmetric=True
    )
    cand1 = _encode_l5_r4_blocks_multialpha_cpu(
        arr, inv_rms_g64, c_z1=spec.c_z1_mode1, alphas=alphas1, l1=l1, l2=l2, symmetric=True
    )
    return _finalize_l5_r4_dual_cpu(cand0, cand1, spec=spec)


def l5_r4_score_dense_cpu(
    q_c_rot: np.ndarray,
    q_const: np.ndarray,
    codes_u32: np.ndarray,
    scale_bias_f16: np.ndarray,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
    allow_bitset: np.ndarray | None = None,
    use_fastscan: bool = True,
    cpu_backend: CpuBackendMode = "auto",
    max_threads: int = 0,
) -> np.ndarray:
    """CPU scorer for `.vpack v3` `l5_r4` (`[Q, N]` or `[N]` float32) via C++17 SIMD FastScan (`fs-p7wq`)."""
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    qr = np.asarray(q_c_rot, dtype=np.float32)
    was_1d = qr.ndim == 1
    if was_1d:
        qr = qr[None, :]
    if qr.ndim != 2:
        raise ValueError(f"q_c_rot must be 1D or 2D, got shape {qr.shape}")
    q_n, dim = int(qr.shape[0]), int(qr.shape[1])
    qc = np.asarray(np.atleast_1d(q_const), dtype=np.float32)
    if qc.size != q_n:
        raise ValueError(f"q_const size {qc.size} != Q={q_n}")
    n_docs = int(codes_u32.shape[0])
    if q_n == 0 or n_docs == 0:
        empty = np.empty((q_n, n_docs), dtype=np.float32)
        return empty[0] if was_1d else empty
    if use_fastscan and dim > 0 and (dim % 128) == 0:
        out = l5_r4_score_dense_fastscan(
            qr,
            qc,
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            compand_mode=spec.mode,
            allow_bitset=allow_bitset,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
        return out[0] if was_1d else out
    d_hat, biases = dequantize_l5_r4(
        codes_u32,
        scale_bias_f16,
        dim=dim,
        symmetric=symmetric,
        compand_mode=spec.mode,
    )
    out = np.ascontiguousarray(
        qc[:, None] + biases[None, :].astype(np.float32) + (qr @ d_hat.T),
        dtype=np.float32,
    )
    zero_m = biases > np.float32(0.0)
    if np.any(zero_m):
        q_bad = (~np.all(np.isfinite(qr), axis=-1)) | np.isnan(qc)
        out[:, zero_m] = np.where(q_bad[:, None], np.float32(np.nan), np.float32(0.0))
    if allow_bitset is not None:
        allowed_mask = _cpu_kernels._unpack_allow_bitset_mask(allow_bitset, n_docs)
        if allowed_mask is not None:
            out[:, ~allowed_mask] = np.float32(-1e30)
    return out[0] if was_1d else out


@lru_cache(maxsize=4)
def _build_l5_r4_query_header(compand_mode: L5R4CompandMode = "none") -> str:
    eff_cm = validate_l5_r4_compand_mode(compand_mode)
    tables = _l5_vpack_tables()
    lut64 = l5_r4_subgain_lut(eff_cm)

    def _fmt_u32(arr: np.ndarray, per_line: int = 8) -> str:
        vals = [f"0x{int(v):08x}u" for v in arr.reshape(-1)]
        return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))

    def _fmt_f32(arr: np.ndarray, per_line: int = 8) -> str:
        vals = [f"{float(v):.9e}f" for v in arr.reshape(-1)]
        return ",\n    ".join(", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))

    return f"""
#include <metal_stdlib>
using namespace metal;

constant uint RM_LO[256] = {{
    {_fmt_u32(tables['rm_lo'])}
}};

constant uint RM_HI[256] = {{
    {_fmt_u32(tables['rm_hi'])}
}};

constant uint U_TAB[32] = {{
    {_fmt_u32(tables['u_tab'])}
}};

constant float SUBGAIN6_LUT[64] = {{
    {_fmt_f32(lut64)}
}};

constant uint L5_P_MASK = 0x{int(tables['p_mask']):08x}u;

template <uint LANES>
inline float subwarp_sum_f32(float v) {{
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}}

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

inline float dot4_select_f4(uint nib, float4 xv) {{
    float a = ((nib & 1u) ? xv.x : 0.0f) + ((nib & 2u) ? xv.y : 0.0f);
    float b = ((nib & 4u) ? xv.z : 0.0f) + ((nib & 8u) ? xv.w : 0.0f);
    return a + b;
}}

inline float dot_l5_r4_bsep_reg(
    uint w0, uint z_msb, uint a, uint m,
    float4 q0, float4 q1, float4 q2, float4 q3,
    float4 q4, float4 q5, float4 q6, float4 q7,
    float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db  = dot4_select_f4(b_mask,        q0) + dot4_select_f4(b_mask  >>  4u, q1)
              + dot4_select_f4(b_mask  >>  8u, q2) + dot4_select_f4(b_mask  >> 12u, q3)
              + dot4_select_f4(b_mask  >> 16u, q4) + dot4_select_f4(b_mask  >> 20u, q5)
              + dot4_select_f4(b_mask  >> 24u, q6) + dot4_select_f4(b_mask  >> 28u, q7);
    float dz0 = dot4_select_f4(z0_mask,       q0) + dot4_select_f4(z0_mask >>  4u, q1)
              + dot4_select_f4(z0_mask >>  8u, q2) + dot4_select_f4(z0_mask >> 12u, q3)
              + dot4_select_f4(z0_mask >> 16u, q4) + dot4_select_f4(z0_mask >> 20u, q5)
              + dot4_select_f4(z0_mask >> 24u, q6) + dot4_select_f4(z0_mask >> 28u, q7);
    float dz1 = dot4_select_f4(z_msb,         q0) + dot4_select_f4(z_msb   >>  4u, q1)
              + dot4_select_f4(z_msb   >>  8u, q2) + dot4_select_f4(z_msb   >> 12u, q3)
              + dot4_select_f4(z_msb   >> 16u, q4) + dot4_select_f4(z_msb   >> 20u, q5)
              + dot4_select_f4(z_msb   >> 24u, q6) + dot4_select_f4(z_msb   >> 28u, q7);
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}

inline float dot_l5_r4_bsep_tg(
    uint w0, uint z_msb, uint a, uint m,
    const threadgroup float4* q4, float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db = 0.0f, dz0 = 0.0f, dz1 = 0.0f;
    #pragma unroll
    for (uint ch = 0u; ch < 8u; ++ch) {{
        float4 xv = q4[ch];
        uint sh = ch << 2u;
        db  += dot4_select_f4(b_mask  >> sh, xv);
        dz0 += dot4_select_f4(z0_mask >> sh, xv);
        dz1 += dot4_select_f4(z_msb   >> sh, xv);
    }}
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}

inline void fill_nibble_lut16(float x0, float x1, float x2, float x3, threadgroup float* dst) {{
    float s01 = x0 + x1;
    float s23 = x2 + x3;
    dst[ 0] = 0.0f;      dst[ 1] = x0;        dst[ 2] = x1;        dst[ 3] = s01;
    dst[ 4] = x2;        dst[ 5] = x0 + x2;   dst[ 6] = x1 + x2;   dst[ 7] = s01 + x2;
    dst[ 8] = x3;        dst[ 9] = x0 + x3;   dst[10] = x1 + x3;   dst[11] = s01 + x3;
    dst[12] = s23;       dst[13] = x0 + s23;  dst[14] = x1 + s23;  dst[15] = s01 + s23;
}}

inline float dot_mask_tg_lut(uint mask, const threadgroup float* t_base) {{
    float s0 = t_base[  0u + ((mask      ) & 0xFu)] + t_base[ 16u + ((mask >>  4u) & 0xFu)];
    float s1 = t_base[ 32u + ((mask >>  8u) & 0xFu)] + t_base[ 48u + ((mask >> 12u) & 0xFu)];
    float s2 = t_base[ 64u + ((mask >> 16u) & 0xFu)] + t_base[ 80u + ((mask >> 20u) & 0xFu)];
    float s3 = t_base[ 96u + ((mask >> 24u) & 0xFu)] + t_base[112u + ((mask >> 28u)       )];
    return (s0 + s1) + (s2 + s3);
}}

inline float dot_l5_r4_lut(
    uint w0, uint z_msb, uint a, uint m,
    const threadgroup float* t_base, float qsum, float shift0, float shift1, float cz1 = 8.0f
) {{
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float db = dot_mask_tg_lut(b_mask, t_base);
    float dz0 = dot_mask_tg_lut(z0_mask, t_base);
    float dz1 = dot_mask_tg_lut(z_msb, t_base);
    return fma((w0 >> 31u) ? shift1 : shift0, qsum, fma(2.0f, db, fma(4.0f, dz0, cz1 * dz1)));
}}
"""


@lru_cache(maxsize=32)
def _build_l5_r4_dense_kernel(
    dim: int,
    symmetric: bool = True,
    batch_iters: int = 16,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[Any, int, int]:
    """Build zero-barrier-in-N-loop Metal Dense scorer for `.vpack v3` `l5_r4` (`fs-y0ei`, `fs-mlla`).

    Dispatch policy:
      - `D in {512, 1024}` (`B in {16, 32}`): pure-register `B_sep(reg)` (0 B TG SRAM, 0 barriers,
        8 `float4` query registers pinned per lane; `tg_simds=4` at 512D, `8` at 1024D).
      - `D <= 1536` (`B <= 48`, e.g. `128, 256, 384, 768`): one-time prologue Four-Russians 4-bit
        Nibble LUT `A_once(tg)` (`lanes=4`, `lut_stride=132`, 0 idle lanes, 0 barriers in N loop).
      - `D > 1536` (e.g. `2048`): TG-resident `B_sep(tg)` (`D <= 4096`) or direct scalar `B_sep`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    n_words = l5_r4_words_per_vec(d)
    dual = spec.dual_grid
    sh0_0 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode0)
    sh1_0 = sh0_0 + 1.0
    sh0_1 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode1)
    sh1_1 = sh0_1 + 1.0

    if b in (16, 32):
        mode = "bsep_reg"
        lanes = b
        tg_simds = 8 if b == 32 else 4
        tg_threads = tg_simds * 32
        vecs_per_sg = 32 // lanes
        vecs_per_tg_iter = tg_simds * vecs_per_sg
        prologue = """
    const uint q_base = lane_k * 32u;
    float4 rq0 = float4(q_c_rot[q_base +  0u], q_c_rot[q_base +  1u], q_c_rot[q_base +  2u], q_c_rot[q_base +  3u]);
    float4 rq1 = float4(q_c_rot[q_base +  4u], q_c_rot[q_base +  5u], q_c_rot[q_base +  6u], q_c_rot[q_base +  7u]);
    float4 rq2 = float4(q_c_rot[q_base +  8u], q_c_rot[q_base +  9u], q_c_rot[q_base + 10u], q_c_rot[q_base + 11u]);
    float4 rq3 = float4(q_c_rot[q_base + 12u], q_c_rot[q_base + 13u], q_c_rot[q_base + 14u], q_c_rot[q_base + 15u]);
    float4 rq4 = float4(q_c_rot[q_base + 16u], q_c_rot[q_base + 17u], q_c_rot[q_base + 18u], q_c_rot[q_base + 19u]);
    float4 rq5 = float4(q_c_rot[q_base + 20u], q_c_rot[q_base + 21u], q_c_rot[q_base + 22u], q_c_rot[q_base + 23u]);
    float4 rq6 = float4(q_c_rot[q_base + 24u], q_c_rot[q_base + 25u], q_c_rot[q_base + 26u], q_c_rot[q_base + 27u]);
    float4 rq7 = float4(q_c_rot[q_base + 28u], q_c_rot[q_base + 29u], q_c_rot[q_base + 30u], q_c_rot[q_base + 31u]);
    float4 s01 = (rq0 + rq1) + (rq2 + rq3);
    float4 s23 = (rq4 + rq5) + (rq6 + rq7);
    float4 st = s01 + s23;
    float my_qsum = (st.x + st.y) + (st.z + st.w);
    const uint m_shift = (lane_k & 3u) * 5u;
    const uint sg_shift = 20u + (((lane_k >> 1u) & 1u) * 6u);
"""
        if dual:
            body_sel = """
            uint sg6 = (m4w >> sg_shift) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_bsep_reg(
                w0, z_msb, a, m, rq0, rq1, rq2, rq3, rq4, rq5, rq6, rq7, my_qsum,
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
        else:
            body_sel = """
            float sub_m = SUBGAIN6_LUT[(m4w >> sg_shift) & 0x3Fu];
            float dv = dot_l5_r4_bsep_reg(
                w0, z_msb, a, m, rq0, rq1, rq2, rq3, rq4, rq5, rq6, rq7, my_qsum, SH0_0, SH1_0
            );"""
        inner_loop = f"""
        {{
            uint w0 = row[lane_k];
            uint z_msb = row[{b}u + lane_k];
            uint ap = row[{2 * b}u + (lane_k >> 1u)];
            uint a = ((lane_k & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (lane_k >> 2u)];
            uint m = (m4w >> m_shift) & 31u;{body_sel}
            acc = dv * sub_m;
        }}"""
    elif b <= 48:
        mode = "aonce_tg"
        lanes = 4
        tg_simds = 4
        tg_threads = 128
        vecs_per_sg = 8
        vecs_per_tg_iter = 32
        iters_b = b // lanes
        lut_stride = 132
        prologue = f"""
    threadgroup float tg_lut[{b * lut_stride}];
    threadgroup float qsum_sh[{b}];
    for (uint nb = tid; nb < {b * 8}u; nb += {tg_threads}u) {{
        uint bi = nb >> 3u;
        uint nib = nb & 7u;
        uint q_off = (bi * 8u + nib) * 4u;
        fill_nibble_lut16(
            q_c_rot[q_off + 0u],
            q_c_rot[q_off + 1u],
            q_c_rot[q_off + 2u],
            q_c_rot[q_off + 3u],
            tg_lut + bi * {lut_stride}u + (nib << 4u)
        );
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        const threadgroup float* t = tg_lut + bi * {lut_stride}u;
        qsum_sh[bi] = ((t[15] + t[31]) + (t[47] + t[63])) + ((t[79] + t[95]) + (t[111] + t[127]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
        if dual:
            body_sel = f"""
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_lut(
                w0, z_msb, a, m, tg_lut + bi * {lut_stride}u, qsum_sh[bi],
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
        else:
            body_sel = f"""
            float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
            float dv = dot_l5_r4_lut(
                w0, z_msb, a, m, tg_lut + bi * {lut_stride}u, qsum_sh[bi], SH0_0, SH1_0
            );"""
        inner_loop = f"""
        #pragma unroll
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{body_sel}
            acc = fma(dv, sub_m, acc);
        }}"""
    else:
        mode = "bsep_tg" if d <= 4096 else "bsep_direct"
        lanes = 16 if (b % 16 == 0) else (8 if (b % 8 == 0) else 4)
        tg_simds = 4
        tg_threads = 128
        vecs_per_sg = 32 // lanes
        vecs_per_tg_iter = tg_simds * vecs_per_sg
        iters_b = b // lanes
        if d <= 4096:
            prologue = f"""
    threadgroup float4 q_sh[{d // 4}];
    threadgroup float qsum_sh[{b}];
    for (uint i = tid; i < {d // 4}u; i += {tg_threads}u) {{
        uint q_off = i * 4u;
        q_sh[i] = float4(q_c_rot[q_off + 0u], q_c_rot[q_off + 1u], q_c_rot[q_off + 2u], q_c_rot[q_off + 3u]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        float s = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {{
            float4 v = q_sh[bi * 8u + ch];
            s += (v.x + v.y) + (v.z + v.w);
        }}
        qsum_sh[bi] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if dual:
                body_sel = """
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float dv = dot_l5_r4_bsep_tg(
                w0, z_msb, a, m, q_sh + bi * 8u, qsum_sh[bi],
                is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
            );"""
            else:
                body_sel = """
            float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
            float dv = dot_l5_r4_bsep_tg(
                w0, z_msb, a, m, q_sh + bi * 8u, qsum_sh[bi], SH0_0, SH1_0
            );"""
            inner_loop = f"""
        #pragma unroll
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{body_sel}
            acc = fma(dv, sub_m, acc);
        }}"""
        else:
            prologue = f"""
    threadgroup float qsum_sh[{b}];
    for (uint bi = tid; bi < {b}u; bi += {tg_threads}u) {{
        float s = 0.0f;
        uint q_base = bi * 32u;
        #pragma unroll
        for (uint k = 0u; k < 32u; ++k) s += q_c_rot[q_base + k];
        qsum_sh[bi] = s;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
            if dual:
                dv_tail = """
            bool is_m1 = (sg6 & 0x20u) != 0u;
            float sh0_b = is_m1 ? SH0_1 : SH0_0;
            float sh1_b = is_m1 ? SH1_1 : SH1_0;
            float cz1_b = is_m1 ? CZ1_1 : CZ1_0;
            float dv = fma((w0 >> 31u) ? sh1_b : sh0_b, qsum_sh[bi], fma(2.0f, db, fma(4.0f, dz0, cz1_b * dz1)));"""
            else:
                dv_tail = """
            float dv = fma((w0 >> 31u) ? SH1_0 : SH0_0, qsum_sh[bi], fma(2.0f, db, fma(4.0f, dz0, 8.0f * dz1)));"""
            inner_loop = f"""
        for (uint it = 0u; it < {iters_b}u; ++it) {{
            uint bi = lane_k + it * {lanes}u;
            uint w0 = row[bi];
            uint z_msb = row[{b}u + bi];
            uint ap = row[{2 * b}u + (bi >> 1u)];
            uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
            uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
            uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;
            uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
            float sub_m = SUBGAIN6_LUT[sg6];
            uint b_mask, z0_mask;
            recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
            float db = 0.0f, dz0 = 0.0f, dz1 = 0.0f;
            uint q_base = bi * 32u;
            #pragma unroll
            for (uint ch = 0u; ch < 8u; ++ch) {{
                uint off = q_base + ch * 4u;
                float4 xv = float4(q_c_rot[off], q_c_rot[off + 1u], q_c_rot[off + 2u], q_c_rot[off + 3u]);
                uint sh = ch << 2u;
                db  += dot4_select_f4(b_mask  >> sh, xv);
                dz0 += dot4_select_f4(z0_mask >> sh, xv);
                dz1 += dot4_select_f4(z_msb   >> sh, xv);
            }}{dv_tail}
            acc = fma(dv, sub_m, acc);
        }}"""

    src = f"""
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint LANES = {lanes}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SH0_0 = {sh0_0:.6f}f;
    constexpr float SH1_0 = {sh1_0:.6f}f;
    constexpr float CZ1_0 = {spec.c_z1_mode0:.6f}f;
    constexpr float SH0_1 = {sh0_1:.6f}f;
    constexpr float SH1_1 = {sh1_1:.6f}f;
    constexpr float CZ1_1 = {spec.c_z1_mode1:.6f}f;

    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;
{prologue}
    const float q_c = q_const[0];
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);

    for (uint bi_it = 0u; bi_it < BATCH_ITERS; ++bi_it) {{
        const uint n = tg_base + bi_it * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;

        auto row = codes + (size_t)n * N_WORDS;
        float acc = 0.0f;
{inner_loop}
        acc = subwarp_sum_f32<LANES>(acc);
        if (lane_k == 0u) {{
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            scores[n] = (bi_v > 0.0f) ? ((isnan(q_c) || isnan(acc)) ? NAN : 0.0f) : (q_c + fma(acc, sc, bi_v));
        }}
    }}
"""
    kern = mx.fast.metal_kernel(
        name=f"vpack_v3_l5_r4_dense_{mode}_{spec.mode}_d{d}_s{int(symmetric)}_b{batch_iters}",
        input_names=["q_c_rot", "q_const", "codes", "scale_bias"],
        output_names=["scores"],
        header=_build_l5_r4_query_header(spec.mode),
        source=src,
        ensure_row_contiguous=True,
    )
    return kern, vecs_per_tg_iter * batch_iters, tg_threads


def l5_r4_dense_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> Any:
    """Metal `l5_r4` (`11 u32/128D`, 0 B codebook, optional Dual-Grid companding) Dense scorer -> `[N]` float32."""
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    n_vecs = int(codes_u32.shape[0])
    if n_vecs == 0:
        return mx.zeros((0,), dtype=mx.float32)  # guard: allow-fp32
    dim = validate_v3_dim(int(q_c_rot.shape[-1]))
    kern, vecs_per_tg, tg_threads = _build_l5_r4_dense_kernel(
        dim, symmetric=symmetric, compand_mode=spec.mode
    )
    n_tg = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    (scores,) = kern(  # guard: allow-fp32
        inputs=[q_c_rot.reshape(-1), q_const.reshape(-1), codes_u32, scale_bias_f16],
        output_shapes=[(n_vecs,)],
        output_dtypes=[mx.float32],
        grid=(n_tg * tg_threads, 1, 1),
        threadgroup=(tg_threads, 1, 1),
    )
    return scores


_L5_R4_QTILED_MAX_TG_SRAM_BYTES = 24 * 1024

# Apple10-tuned exact-FP32 Four-Russians Q_TILE=4 dispatch policy (fs-7hvx):
# (chunk_b, lanes, tg_simds, batch_iters), each strictly <= 24 KiB TG SRAM
# with 0-byte XOR nibble bank-swizzle (2.69x-3.05x vs Q-loop, err <= 1.13e-6, 1.0000 Top-10).
_L5_R4_QTILED_DISPATCH_BY_DIM: dict[int, tuple[int, int, int, int]] = {
    384: (12, 4, 8, 16),
    512: (8, 2, 4, 8),
    768: (12, 4, 8, 16),
    1024: (8, 2, 4, 8),
}

_L5_R4_QTILED_F4_HEADER = r"""
template <uint LANES>
inline float4 subwarp_sum_f4(float4 v) {
    if (LANES == 32u) return simd_sum(v);
    if (LANES >= 16u) v += simd_shuffle_xor(v, 8);
    if (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
    if (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
    if (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
    return v;
}

inline void fill_nibble_lut16_f4(
    float4 x0, float4 x1, float4 x2, float4 x3,
    uint swz,
    threadgroup float4* dst
) {
    float4 s01 = x0 + x1;
    float4 s23 = x2 + x3;
    dst[ 0u ^ swz] = float4(0.0f);
    dst[ 1u ^ swz] = x0;
    dst[ 2u ^ swz] = x1;
    dst[ 3u ^ swz] = s01;
    dst[ 4u ^ swz] = x2;
    dst[ 5u ^ swz] = x0 + x2;
    dst[ 6u ^ swz] = x1 + x2;
    dst[ 7u ^ swz] = s01 + x2;
    dst[ 8u ^ swz] = x3;
    dst[ 9u ^ swz] = x0 + x3;
    dst[10u ^ swz] = x1 + x3;
    dst[11u ^ swz] = s01 + x3;
    dst[12u ^ swz] = s23;
    dst[13u ^ swz] = x0 + s23;
    dst[14u ^ swz] = x1 + s23;
    dst[15u ^ swz] = s01 + s23;
}

inline float4 dot_mask_tg_lut_f4(uint mask, const threadgroup float4* t_base) {
    float4 s0 = t_base[  0u + ((mask      ) & 0xFu)] + t_base[ 16u + ((mask >>  4u) & 0xFu)];
    float4 s1 = t_base[ 32u + ((mask >>  8u) & 0xFu)] + t_base[ 48u + ((mask >> 12u) & 0xFu)];
    float4 s2 = t_base[ 64u + ((mask >> 16u) & 0xFu)] + t_base[ 80u + ((mask >> 20u) & 0xFu)];
    float4 s3 = t_base[ 96u + ((mask >> 24u) & 0xFu)] + t_base[112u + ((mask >> 28u)       )];
    return (s0 + s1) + (s2 + s3);
}

inline float4 dot_l5_r4_lut_f4(
    uint w0, uint z_msb, uint a, uint m, uint swz32,
    const threadgroup float4* t_base, float4 qsum,
    float shift0, float shift1, float cz1 = 8.0f
) {
    uint b_mask, z0_mask;
    recover_l5_const(a, m, (w0 & 0x7FFFFFFFu), b_mask, z0_mask);
    float4 dz1 = dot_mask_tg_lut_f4(z_msb ^ swz32, t_base);
    float4 db  = dot_mask_tg_lut_f4(b_mask ^ swz32, t_base);
    float4 dz0 = dot_mask_tg_lut_f4(z0_mask ^ swz32, t_base);
    float sh = (w0 >> 31u) ? shift1 : shift0;
    return fma(float4(sh), qsum, fma(float4(2.0f), db, fma(float4(4.0f), dz0, float4(cz1) * dz1)));
}
"""


def _l5_r4_qtiled_dispatch(dim: int) -> tuple[int, int, int, int]:
    """Return `(chunk_b, lanes, tg_simds, batch_iters)` for `Q_TILE=4` `float4` `l5_r4` (`<= 24 KiB` TG SRAM)."""
    d = validate_v3_dim(dim)
    if d in _L5_R4_QTILED_DISPATCH_BY_DIM:
        return _L5_R4_QTILED_DISPATCH_BY_DIM[d]
    b = d // L5_DIM
    if b % 12 == 0:
        return (12, 4, 8, 16)
    if b % 8 == 0:
        return (8, 2, 4, 8)
    return (4, 2, 4, 8)


@lru_cache(maxsize=4)
def _build_l5_r4_qtiled_header(compand_mode: L5R4CompandMode = "none") -> str:
    return _build_l5_r4_query_header(compand_mode) + "\n" + _L5_R4_QTILED_F4_HEADER


@lru_cache(maxsize=64)
def _build_l5_r4_dense_qtiled_kernel(
    dim: int,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
) -> tuple[tuple[Any, ...], int, int, int]:
    """Build exact-FP32 `float4` Four-Russians `Q_TILE=4` Metal kernel tuple for `l5_r4` (`fs-7hvx`).

    Uses single-pass execution when `chunk_b == B` (`D in {128, 256, 384}`) and multi-pass Split-K
    (`K = B // chunk_b`) otherwise (`D in {512, 768, 1024, ...}`), keeping TG SRAM strictly `<= 24 KiB`,
    zero `const device T*` casts (safe at `N=1`/`Q=1`), and `#pragma unroll <= 4`.
    Returns `(pass_kernels, vecs_per_tg, tg_threads, tg_sram_bytes)`.
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    d = validate_v3_dim(dim)
    b = d // L5_DIM
    n_words = l5_r4_words_per_vec(d)
    chunk_b, lanes, tg_simds, batch_iters = _l5_r4_qtiled_dispatch(d)
    tg_sram_bytes = chunk_b * 128 * 16  # chunk_b * 128 * sizeof(float4)
    if tg_sram_bytes > _L5_R4_QTILED_MAX_TG_SRAM_BYTES:
        raise ValueError(f"l5_r4 qtiled TG SRAM {tg_sram_bytes} B > {_L5_R4_QTILED_MAX_TG_SRAM_BYTES} B")

    n_chunks = b // chunk_b
    iters_c = chunk_b // lanes
    tg_threads = tg_simds * 32
    vecs_per_sg = 32 // lanes
    vecs_per_tg_iter = tg_simds * vecs_per_sg
    vecs_per_tg = vecs_per_tg_iter * batch_iters
    n_nibs = chunk_b * 8
    dual = spec.dual_grid
    sh0_0 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode0)
    sh1_0 = sh0_0 + 1.0
    sh0_1 = l5_r4_shift_base(symmetric, c_z1=spec.c_z1_mode1)
    sh1_1 = sh0_1 + 1.0
    unroll_c = f"#pragma unroll({min(iters_c, 4)})" if iters_c > 1 else ""

    def _make_pass(pass_idx: int) -> Any:
        is_first = pass_idx == 0
        is_last = pass_idx == (n_chunks - 1)
        bi_base = f"{pass_idx * chunk_b}u"
        bi_expr = f"{bi_base} + lane_k" if iters_c == 1 else f"{bi_base} + lane_k + it * {lanes}u"
        lbi_expr = "lane_k" if iters_c == 1 else f"lane_k + it * {lanes}u"
        qsum_idx = "0" if iters_c == 1 else "it"
        swz32_expr = f"((({lbi_expr}) & 0xFu) * 0x11111111u)"

        if dual:
            dot_call = f"""
                uint sg6 = (m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu;
                float sub_m = SUBGAIN6_LUT[sg6];
                bool is_m1 = (sg6 & 0x20u) != 0u;
                float4 dv = dot_l5_r4_lut_f4(
                    w0, z_msb, a, m, {swz32_expr}, tg_lut + ({lbi_expr}) * 128u, my_qsum[{qsum_idx}],
                    is_m1 ? SH0_1 : SH0_0, is_m1 ? SH1_1 : SH1_0, is_m1 ? CZ1_1 : CZ1_0
                );"""
        else:
            dot_call = f"""
                float sub_m = SUBGAIN6_LUT[(m4w >> (20u + ((bi >> 1u) & 1u) * 6u)) & 0x3Fu];
                float4 dv = dot_l5_r4_lut_f4(
                    w0, z_msb, a, m, {swz32_expr}, tg_lut + ({lbi_expr}) * 128u, my_qsum[{qsum_idx}], SH0_0, SH1_0
                );"""

        blk_eval = f"""
                uint bi = {bi_expr};
                uint w0 = row[bi];
                uint z_msb = row[{b}u + bi];
                uint ap = row[{2 * b}u + (bi >> 1u)];
                uint a = ((bi & 1u) ? (ap >> 16u) : ap) & 0xFFFFu;
                uint m4w = row[{2 * b + b // 2}u + (bi >> 2u)];
                uint m = (m4w >> ((bi & 3u) * 5u)) & 31u;{dot_call}
                acc = fma(dv, float4(sub_m), acc);"""

        blk_loop = (
            blk_eval
            if iters_c == 1
            else f"""
        {unroll_c}
        for (uint it = 0u; it < {iters_c}u; ++it) {{{blk_eval}
        }}"""
        )

        if is_first and is_last:
            inp_names = ["q_c_rot", "q_const", "codes", "scale_bias"]
            out_names = ["scores"]
            qc_init = """
    float4 q_c = float4(
        (0u < q_cnt) ? float(q_const[q_base + 0u]) : 0.0f,
        (1u < q_cnt) ? float(q_const[q_base + 1u]) : 0.0f,
        (2u < q_cnt) ? float(q_const[q_base + 2u]) : 0.0f,
        (3u < q_cnt) ? float(q_const[q_base + 3u]) : 0.0f
    );"""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            float4 out = (bi_v > 0.0f) ? select(float4(0.0f), float4(NAN), isnan(q_c) || isnan(red)) : (q_c + fma(red, float4(sc), float4(bi_v)));
            if (0u < q_cnt) scores[(size_t)(q_base + 0u) * N + n] = out.x;
            if (1u < q_cnt) scores[(size_t)(q_base + 1u) * N + n] = out.y;
            if (2u < q_cnt) scores[(size_t)(q_base + 2u) * N + n] = out.z;
            if (3u < q_cnt) scores[(size_t)(q_base + 3u) * N + n] = out.w;
        }"""
        elif is_first:
            inp_names = ["q_c_rot", "q_const", "codes"]
            out_names = ["partial_out"]
            qc_init = ""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            if (0u < q_cnt) partial_out[(size_t)(q_base + 0u) * N + n] = red.x;
            if (1u < q_cnt) partial_out[(size_t)(q_base + 1u) * N + n] = red.y;
            if (2u < q_cnt) partial_out[(size_t)(q_base + 2u) * N + n] = red.z;
            if (3u < q_cnt) partial_out[(size_t)(q_base + 3u) * N + n] = red.w;
        }"""
        elif not is_last:
            inp_names = ["q_c_rot", "q_const", "codes", "partial_in"]
            out_names = ["partial_out"]
            qc_init = ""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float4 prev = float4(
                (0u < q_cnt) ? partial_in[(size_t)(q_base + 0u) * N + n] : 0.0f,
                (1u < q_cnt) ? partial_in[(size_t)(q_base + 1u) * N + n] : 0.0f,
                (2u < q_cnt) ? partial_in[(size_t)(q_base + 2u) * N + n] : 0.0f,
                (3u < q_cnt) ? partial_in[(size_t)(q_base + 3u) * N + n] : 0.0f
            );
            float4 tot = prev + red;
            if (0u < q_cnt) partial_out[(size_t)(q_base + 0u) * N + n] = tot.x;
            if (1u < q_cnt) partial_out[(size_t)(q_base + 1u) * N + n] = tot.y;
            if (2u < q_cnt) partial_out[(size_t)(q_base + 2u) * N + n] = tot.z;
            if (3u < q_cnt) partial_out[(size_t)(q_base + 3u) * N + n] = tot.w;
        }"""
        else:
            inp_names = ["q_c_rot", "q_const", "codes", "scale_bias", "partial_in"]
            out_names = ["scores"]
            qc_init = """
    float4 q_c = float4(
        (0u < q_cnt) ? float(q_const[q_base + 0u]) : 0.0f,
        (1u < q_cnt) ? float(q_const[q_base + 1u]) : 0.0f,
        (2u < q_cnt) ? float(q_const[q_base + 2u]) : 0.0f,
        (3u < q_cnt) ? float(q_const[q_base + 3u]) : 0.0f
    );"""
            wb = """
        float4 red = subwarp_sum_f4<LANES>(acc);
        if (lane_k == 0u) {
            float4 prev = float4(
                (0u < q_cnt) ? partial_in[(size_t)(q_base + 0u) * N + n] : 0.0f,
                (1u < q_cnt) ? partial_in[(size_t)(q_base + 1u) * N + n] : 0.0f,
                (2u < q_cnt) ? partial_in[(size_t)(q_base + 2u) * N + n] : 0.0f,
                (3u < q_cnt) ? partial_in[(size_t)(q_base + 3u) * N + n] : 0.0f
            );
            float sc = float(scale_bias[(size_t)n * 2u]);
            float bi_v = float(scale_bias[(size_t)n * 2u + 1u]);
            float4 tot = prev + red;
            float4 out = (bi_v > 0.0f) ? select(float4(0.0f), float4(NAN), isnan(q_c) || isnan(tot)) : (q_c + fma(tot, float4(sc), float4(bi_v)));
            if (0u < q_cnt) scores[(size_t)(q_base + 0u) * N + n] = out.x;
            if (1u < q_cnt) scores[(size_t)(q_base + 1u) * N + n] = out.y;
            if (2u < q_cnt) scores[(size_t)(q_base + 2u) * N + n] = out.z;
            if (3u < q_cnt) scores[(size_t)(q_base + 3u) * N + n] = out.w;
        }"""

        src = f"""
    constexpr uint D = {d}u;
    constexpr uint N_WORDS = {n_words}u;
    constexpr uint Q_TILE = 4u;
    constexpr uint LANES = {lanes}u;
    constexpr uint VECS_PER_SG = {vecs_per_sg}u;
    constexpr uint VECS_PER_TG_ITER = {vecs_per_tg_iter}u;
    constexpr uint BATCH_ITERS = {batch_iters}u;
    constexpr float SH0_0 = {sh0_0:.6f}f;
    constexpr float SH1_0 = {sh1_0:.6f}f;
    constexpr float CZ1_0 = {spec.c_z1_mode0:.6f}f;
    constexpr float SH0_1 = {sh0_1:.6f}f;
    constexpr float SH1_1 = {sh1_1:.6f}f;
    constexpr float CZ1_1 = {spec.c_z1_mode1:.6f}f;

    const uint Q_TOT = (uint)q_const_shape[0];
    const uint N = (uint)codes_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_v = lane / LANES;
    const uint lane_k = lane % LANES;

    const uint q_base = threadgroup_position_in_grid.y * Q_TILE;
    if (q_base >= Q_TOT) return;
    const uint q_cnt = min(Q_TILE, Q_TOT - q_base);

    threadgroup float4 tg_lut[{chunk_b * 128}];
    for (uint nb = tid; nb < {n_nibs}u; nb += {tg_threads}u) {{
        uint lbi = nb >> 3u;
        uint bi = {bi_base} + lbi;
        uint nib = nb & 7u;
        uint d_off = bi * 32u + (nib << 2u);
        size_t base0 = (size_t)q_base * D + d_off;
        float4 q0v = (0u < q_cnt) ? float4(float(q_c_rot[base0]), float(q_c_rot[base0 + 1u]), float(q_c_rot[base0 + 2u]), float(q_c_rot[base0 + 3u])) : float4(0.0f);
        float4 q1v = (1u < q_cnt) ? float4(float(q_c_rot[base0 + D]), float(q_c_rot[base0 + D + 1u]), float(q_c_rot[base0 + D + 2u]), float(q_c_rot[base0 + D + 3u])) : float4(0.0f);
        float4 q2v = (2u < q_cnt) ? float4(float(q_c_rot[base0 + 2u * D]), float(q_c_rot[base0 + 2u * D + 1u]), float(q_c_rot[base0 + 2u * D + 2u]), float(q_c_rot[base0 + 2u * D + 3u])) : float4(0.0f);
        float4 q3v = (3u < q_cnt) ? float4(float(q_c_rot[base0 + 3u * D]), float(q_c_rot[base0 + 3u * D + 1u]), float(q_c_rot[base0 + 3u * D + 2u]), float(q_c_rot[base0 + 3u * D + 3u])) : float4(0.0f);
        fill_nibble_lut16_f4(
            float4(q0v.x, q1v.x, q2v.x, q3v.x),
            float4(q0v.y, q1v.y, q2v.y, q3v.y),
            float4(q0v.z, q1v.z, q2v.z, q3v.z),
            float4(q0v.w, q1v.w, q2v.w, q3v.w),
            (lbi & 0xFu),
            tg_lut + lbi * 128u + (nib << 4u)
        );
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 my_qsum[{iters_c}];
    {unroll_c}
    for (uint it = 0u; it < {iters_c}u; ++it) {{
        uint lbi = lane_k + it * {lanes}u;
        uint s15 = 15u ^ (lbi & 0xFu);
        const threadgroup float4* t = tg_lut + lbi * 128u;
        my_qsum[it] = ((t[  0u + s15] + t[ 16u + s15]) + (t[ 32u + s15] + t[ 48u + s15]))
                    + ((t[ 64u + s15] + t[ 80u + s15]) + (t[ 96u + s15] + t[112u + s15]));
    }}{qc_init}
    const uint tg_base = threadgroup_position_in_grid.x * (VECS_PER_TG_ITER * BATCH_ITERS);
    for (uint bi_it = 0u; bi_it < BATCH_ITERS; ++bi_it) {{
        const uint n = tg_base + bi_it * VECS_PER_TG_ITER + sg * VECS_PER_SG + sub_v;
        if (n >= N) break;
        auto row = codes + (size_t)n * N_WORDS;
        float4 acc = float4(0.0f);{blk_loop}{wb}
    }}
"""
        return mx.fast.metal_kernel(
            name=f"vpack_l5_r4_f4_sk{n_chunks}p{pass_idx}_c{chunk_b}_l{lanes}_s{tg_simds}_b{batch_iters}_{spec.mode}_d{d}_sym{int(symmetric)}",
            input_names=inp_names,
            output_names=out_names,
            header=_build_l5_r4_qtiled_header(spec.mode),
            source=src,
            ensure_row_contiguous=True,
        )

    return tuple(_make_pass(p) for p in range(n_chunks)), vecs_per_tg, tg_threads, tg_sram_bytes


def l5_r4_dense_batch_score_metal(
    q_c_rot: Any,
    q_const: Any,
    codes_u32: Any,
    scale_bias_f16: Any,
    *,
    symmetric: bool = True,
    compand_mode: L5R4CompandMode = "none",
    force_batched_q1: bool = False,
) -> Any:
    """Exact-FP32 `float4` Four-Russians `Q_TILE=4` batched Metal `l5_r4` scorer -> `[Q, N]` float32 (`fs-7hvx`).

    Delegates `Q == 1` directly to `l5_r4_dense_score_metal` (zero `Q=1` regression) unless
    `force_batched_q1=True` (used for testing small-buffer Metal paths).
    """
    mx = _resolve_use_metal(True)
    assert mx is not None
    spec = l5_r4_compand_spec(compand_mode)
    if spec.dual_grid and not symmetric:
        raise ValueError(f"l5_r4 dual-grid compand_mode={spec.mode!r} requires symmetric=True")
    q_rot_2d = q_c_rot[None, :] if q_c_rot.ndim == 1 else q_c_rot
    q_const_1d = q_const.reshape(-1)
    n_q = int(q_const_1d.shape[0])
    n_vecs = int(codes_u32.shape[0])
    if n_q == 0 or n_vecs == 0:
        return mx.zeros((n_q, n_vecs), dtype=mx.float32)  # guard: allow-fp32
    if n_q == 1 and not force_batched_q1:
        return l5_r4_dense_score_metal(
            q_rot_2d[0:1],
            q_const_1d[0:1],
            codes_u32,
            scale_bias_f16,
            symmetric=symmetric,
            compand_mode=spec.mode,
        )[None, :]

    dim = validate_v3_dim(int(q_rot_2d.shape[-1]))
    pass_kerns, vecs_per_tg, tg_threads, _sram = _build_l5_r4_dense_qtiled_kernel(
        dim, symmetric=symmetric, compand_mode=spec.mode
    )
    n_tg_x = (n_vecs + vecs_per_tg - 1) // vecs_per_tg
    n_tg_y = (n_q + 3) // 4

    if len(pass_kerns) == 1:
        (scores,) = pass_kerns[0](  # guard: allow-fp32
            inputs=[q_rot_2d, q_const_1d, codes_u32, scale_bias_f16],
            output_shapes=[(n_q, n_vecs)],
            output_dtypes=[mx.float32],
            grid=(n_tg_x * tg_threads, n_tg_y, 1),
            threadgroup=(tg_threads, 1, 1),
        )
        return scores

    (partial,) = pass_kerns[0](  # guard: allow-fp32
        inputs=[q_rot_2d, q_const_1d, codes_u32],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * tg_threads, n_tg_y, 1),
        threadgroup=(tg_threads, 1, 1),
    )
    for mid_k in pass_kerns[1:-1]:
        (partial,) = mid_k(  # guard: allow-fp32
            inputs=[q_rot_2d, q_const_1d, codes_u32, partial],
            output_shapes=[(n_q, n_vecs)],
            output_dtypes=[mx.float32],
            grid=(n_tg_x * tg_threads, n_tg_y, 1),
            threadgroup=(tg_threads, 1, 1),
        )
    (scores,) = pass_kerns[-1](  # guard: allow-fp32
        inputs=[q_rot_2d, q_const_1d, codes_u32, scale_bias_f16, partial],
        output_shapes=[(n_q, n_vecs)],
        output_dtypes=[mx.float32],
        grid=(n_tg_x * tg_threads, n_tg_y, 1),
        threadgroup=(tg_threads, 1, 1),
    )
    return scores
