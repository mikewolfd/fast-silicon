"""Algebraic 32D Non-Unimodular Lattice Quantizer ``L_5 = L_0 + sum_{j=0}^{4} Z*(2*u_j)``.

Implements the Zador-breaking 32D non-unimodular lattice tower ``L_0 subset L_1 ... subset L_5``
discovered in Track [H1] (``fs-n899`` / Paper #4 ``research/04-where-optimal-lattices-break/``):

  - ``L_0 = (2*RM(2,5) + 4*D_32) U (1 + 2*RM(2,5) + 4*D_32)`` (integer scaling of ``BW_32``,
    ``det(L_0) = 2^48``),
  - ``L_k = L_0 + sum_{j=0}^{k-1} Z * (2*u_j)`` for ``k in {0, 1, 2, 3, 4, 5}`` (``det(L_k) = 2^{48-k}``,
    exact index ``2^k`` over ``BW_32``), where ``u_j(x) = Tr_{GF(32)/GF(2)}(t^j * x^{11})`` over
    ``GF(32) = F_2[t]/(t^5 + t^2 + 1)`` extends ``RM(2,5)`` to the extremal ``eBCH[32,21,6]`` code.
  - At ``k = 5``, ``L_5 / sqrt(8) = Lambda_{B+}(eBCH[32,21,6]^perp)^*`` (Gold-``x^3`` dual-BCH ``[32,11,12]``) achieves normalized second moment
    ``G(L_5) = 0.0652919 +/- 0.0000158`` (``-10.16 sigma`` below Zador's 32D bound ``0.06545243``
    and ``-12.30 sigma`` below ``BW_32``).

Key components (100% pure-NumPy at import time; zero MLX import on CPU):
  1. Exact ``GF(32)`` generator matrices, coset tables, and integer membership predicate
     (``rm25_generator_matrix``, ``ebch_coset_generators``, ``l5_coset_table``, ``is_in_l5_int``).
  2. Zero-65k-table pure-NumPy CPU CVP decoders for both unbounded ``L_k`` (``nearest_l5``,
     ``nearest_bw32``) and box-bounded ``L_k cap [0, 2^R)^32`` (``nearest_l5_bounded``,
     ``R in {3, 4, 5}``):
       - Default ``mode="exact"``: 100%-certified exact CVP via the decoupled 8x8 quarter-FHT
         ``RM(2,5)`` decomposition (8 quartets of 8-pt FHTs + XOR-permutation bounds + exact
         ``D_32`` parity-aware float64 refinement).
       - Optional ``mode="fast"``: exact-bound-pruned 2-level Plotkin-Dumer ``B2_4x2`` (``L=8``)
         soft decoder across all ``2^k`` cosets with exact ``D_32`` parity and ``<= 0.0001 dB``
         SQNR loss.
  3. Zero-SRAM lossless algebraic bit-packing & unpacking (``pack_l5_codes``, ``unpack_l5_codes``)
     via the exact bijection ``p_i = h + 2*(c ^ u_m)_i + 4*z_i`` with 1-bit parity recovery:
       - ``R = 3``: ``53`` bits/32D vec = ``1.65625`` bpw (``48`` bits = ``1.500`` bpw for ``BW_32``)
       - ``R = 4``: ``85`` bits/32D vec = ``2.65625`` bpw (``80`` bits = ``2.500`` bpw for ``BW_32``)
       - ``R = 5``: ``117`` bits/32D vec = ``3.65625`` bpw (``112`` bits = ``3.500`` bpw for ``BW_32``)
  4. Orthogonal ``FWHT-32`` / ``FWHT-64`` transforms and Sabin-Gray radial gain-shape block
     quantization/dequantization (``quantize_l5_block``, ``dequantize_l5_np``, ``l5_quant_stats``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

L5_DIM: int = 32
L5_GROUP_SIZE: int = 64
L5_MAX_LEVEL: int = 5
L5_VALID_BOX_BITS: tuple[int, ...] = (3, 4, 5)
_L5_VALID_MODES: tuple[str, ...] = ("exact", "fast")

# Empirically calibrated Sabin-Gray radial alpha grids for unit-RMS Gaussian / post-FWHT weights.
DEFAULT_L5_ALPHA_GRID_R3: tuple[float, ...] = (1.60, 1.85, 2.10, 2.35, 2.60, 2.85)
DEFAULT_L5_ALPHA_GRID_R4: tuple[float, ...] = (2.80, 3.15, 3.50, 3.85, 4.20, 4.60)
DEFAULT_L5_ALPHA_GRID_R5: tuple[float, ...] = (5.00, 5.60, 6.20, 7.00, 7.80, 8.80)
# Per-block L_inf box Minkowski gauge multipliers for symmetric L5-R5 (box_bits=5):
# alpha_k = (15.5 / max(|wn|)) * mult_k (zero extra bytes/decode ops; +0.09..+0.11 dB LDLQ32, +0.14..+0.42 dB RTN).
DEFAULT_L5_GAUGE_MULTS_R5: tuple[float, ...] = (0.90, 0.98, 1.06, 1.16, 1.28, 1.44)

# Bit-planed fused-g64 layout constants (exact 2.000 / 3.000 / 4.000 bpw, zero cross-word fields).
L5_FUSED_WORDS_PER_G64: dict[int, int] = {3: 4, 4: 6, 5: 8}
L5_FUSED_BYTES_PER_G64: dict[int, int] = {3: 16, 4: 24, 5: 32}
L5_FUSED_BPW: dict[int, float] = {3: 2.0, 4: 3.0, 5: 4.0}
L5_SUBGAIN_STEP: float = 1.0 / 16.0

# 6-bit signed two's-complement relative sub-gain LUT: q_u in 0..63 -> q in [-32, 31], q=0 -> 1.0f exact.
L5_SUBGAIN_LUT: np.ndarray = np.array(
    [np.float32(2.0 ** ((q_u if q_u < 32 else q_u - 64) * L5_SUBGAIN_STEP)) for q_u in range(64)],
    dtype=np.float32,
)
L5_SUBGAIN_LUT.setflags(write=False)

# Locked fs-rbq6 Arm C 1-bit w3[15] overlapping-MSB companded dual-grid constants.
# Lower planes (c_h=1, c_b=2, c_z0=4) remain exact; only unconstrained upper plane z1 (R4) or z2 (R5) warps.
L5_DUAL_GRID_VALID_BOX_BITS: tuple[int, ...] = (4, 5)
L5_DUAL_GRID_MODES: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {
    4: ((5.5, 0.0), (7.0, 0.0)),
    5: ((8.0, 16.0), (8.0, 13.5)),
}


# ---------------------------------------------------------------------------
# 1. Exact GF(32) Algebra, RM(2,5) & eBCH[32,21,6] Codebook Tables
# ---------------------------------------------------------------------------

_RM25_G_CACHE: np.ndarray | None = None
_RM25_G_MASKS_CACHE: np.ndarray | None = None
_RM25_CW_BIN_CACHE: np.ndarray | None = None
_RM25_CW_PM_F32_CACHE: np.ndarray | None = None
_RM25_CW_MASKS_CACHE: np.ndarray | None = None
_EBCH_U_GENS_CACHE: np.ndarray | None = None
_COSET_TABLE_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_H32_NP_CACHE: np.ndarray | None = None
_H64_NP_CACHE: np.ndarray | None = None
_ALGEBRA_TABLES_CACHE: dict[str, np.ndarray] | None = None
_FUSED_CONSTANT_TABLES_CACHE: dict[str, object] | None = None
_ANF_SYNDROME_TABLES_CACHE: tuple[np.ndarray, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray] | None = None
_POPCOUNT_LUT8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_IDX32_U32: np.ndarray = np.arange(L5_DIM, dtype=np.uint32)
_ANF_BIT_POS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 3, 5, 9, 17, 6, 10, 18, 12, 20, 24)
_DEG_GE3_ANF_MASK: np.uint32 = np.uint32(
    sum(1 << u for u in range(L5_DIM) if u.bit_count() >= 3)
)  # 0xFEE8E880 (all 16 degree >= 3 ANF monomials)


def _gf32_mul(a: int, b: int) -> int:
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


def _gf32_pow(a: int, exp: int) -> int:
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = _gf32_mul(res, base)
        base = _gf32_mul(base, base)
        exp >>= 1
    return res


def _gf32_trace(a: int) -> int:
    t = a
    acc = a
    for _ in range(4):
        t = _gf32_mul(t, t)
        acc ^= t
    return acc & 1


def _validate_k_level(k_level: int) -> int:
    k = int(k_level)
    if k < 0 or k > L5_MAX_LEVEL:
        raise ValueError(f"Expected k_level in 0..{L5_MAX_LEVEL}, got {k_level}")
    return k


def _validate_box_bits(box_bits: int) -> int:
    r = int(box_bits)
    if r not in L5_VALID_BOX_BITS:
        raise ValueError(f"Expected box_bits in {L5_VALID_BOX_BITS}, got {box_bits}")
    return r


def _validate_mode(mode: str) -> str:
    if mode not in _L5_VALID_MODES:
        raise ValueError(f"Expected mode in {_L5_VALID_MODES}, got {mode!r}")
    return mode


def _validate_dual_grid(box_bits: int, dual_grid: bool, *, symmetric: bool = True) -> bool:
    if not isinstance(dual_grid, bool):
        raise ValueError(f"Expected boolean for dual_grid, got {dual_grid!r}")
    if dual_grid:
        if int(box_bits) not in L5_DUAL_GRID_VALID_BOX_BITS:
            raise ValueError(
                f"dual_grid=True requires box_bits in {L5_DUAL_GRID_VALID_BOX_BITS}, got box_bits={box_bits}"
            )
        if not symmetric:
            raise ValueError("dual_grid=True requires symmetric=True (positive-scale w3[15] invariant)")
    return dual_grid


def _resolve_dual_grid(
    box_bits: int,
    dual_grid: bool | str,
    *,
    symmetric: bool = True,
) -> bool:
    """Resolve ``dual_grid`` (``'auto'`` -> ``True`` for symmetric R4/R5, ``False`` otherwise)."""
    if isinstance(dual_grid, str) and dual_grid == "auto":
        return bool(symmetric and int(box_bits) in L5_DUAL_GRID_VALID_BOX_BITS)
    return _validate_dual_grid(box_bits, dual_grid, symmetric=symmetric)


def l5_dual_grid_plane_params(
    box_bits: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return ``((m0_cz1, m0_cz2, m0_sh0), (m1_cz1, m1_cz2, m1_sh0))`` for locked Arm C dual-grid."""
    r = _validate_box_bits(box_bits)
    if r not in L5_DUAL_GRID_MODES:
        raise ValueError(
            f"dual_grid requires box_bits in {L5_DUAL_GRID_VALID_BOX_BITS}, got box_bits={box_bits}"
        )
    (cz1_0, cz2_0), (cz1_1, cz2_1) = L5_DUAL_GRID_MODES[r]
    sh0_0 = -0.5 * (7.0 + cz1_0 + cz2_0)
    sh0_1 = -0.5 * (7.0 + cz1_1 + cz2_1)
    return (cz1_0, cz2_0, sh0_0), (cz1_1, cz2_1, sh0_1)


def _warped_z_coords_f64(z_max: int | None, c_z1: float, c_z2: float) -> np.ndarray | None:
    if z_max is None:
        return None
    if c_z1 == 8.0 and (z_max < 4 or c_z2 == 16.0):
        return None
    zv = np.arange(z_max + 1, dtype=np.int64)
    return (
        4.0 * (zv & 1).astype(np.float64)
        + float(c_z1) * ((zv >> 1) & 1).astype(np.float64)
        + float(c_z2) * ((zv >> 2) & 1).astype(np.float64)
    )


def _half_coords_f64(
    b_bits: np.ndarray,
    z_sel: np.ndarray,
    z_coords: np.ndarray | None,
) -> np.ndarray:
    if z_coords is None:
        return (2 * b_bits + 4 * z_sel).astype(np.float64)
    return 2.0 * b_bits.astype(np.float64) + z_coords[z_sel]


def _bitmask_parity_u32(mask: np.ndarray) -> np.ndarray:
    """Vectorized popcount(mask) & 1 for arbitrary-shape uint32 arrays."""
    m = np.asarray(mask, dtype=np.uint32)
    pc = (
        _POPCOUNT_LUT8[m & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(8)) & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(16)) & np.uint32(0xFF)]
        + _POPCOUNT_LUT8[(m >> np.uint32(24)) & np.uint32(0xFF)]
    )
    return (pc & np.uint8(1)).astype(np.uint8)


def _anf_u32(mask: np.ndarray) -> np.ndarray:
    """5-stage bitwise Mobius (Algebraic Normal Form) transform over F_2^5."""
    anf = np.asarray(mask, dtype=np.uint32).copy()
    anf ^= (anf & np.uint32(0x55555555)) << np.uint32(1)
    anf ^= (anf & np.uint32(0x33333333)) << np.uint32(2)
    anf ^= (anf & np.uint32(0x0F0F0F0F)) << np.uint32(4)
    anf ^= (anf & np.uint32(0x00FF00FF)) << np.uint32(8)
    anf ^= (anf & np.uint32(0x0000FFFF)) << np.uint32(16)
    return anf


def _u32_masks_to_bits_u8(masks: np.ndarray) -> np.ndarray:
    """Unpack arbitrary-shape ``uint32`` bitmasks into ``(..., 32)`` ``uint8`` bits (LSB-first)."""
    arr = np.asarray(masks, dtype="<u4", order="C")
    return np.unpackbits(arr[..., None].view(np.uint8), axis=-1, bitorder="little")


def _packbits_u32_le(bits_u8: np.ndarray) -> np.ndarray:
    """Pack ``(..., 32)`` binary/nonzero ``uint8`` values into ``(...)`` ``uint32`` masks (F-order safe)."""
    packed = np.ascontiguousarray(np.packbits(bits_u8, axis=-1, bitorder="little"))
    return packed.view("<u4")[..., 0].astype(np.uint32, copy=False)


def _rows_to_u32_masks(rows_bin: np.ndarray) -> np.ndarray:
    """Pack ``(..., 32)`` binary rows into ``uint32`` bitmasks (bit i = col i)."""
    arr = np.asarray(rows_bin)
    if arr.shape[-1] == L5_DIM:
        u8 = arr.astype(np.uint8, copy=False)
        return _packbits_u32_le(u8)
    shifts = np.arange(arr.shape[-1], dtype=np.uint32)
    return np.sum(arr.astype(np.uint32) << shifts, axis=-1, dtype=np.uint32)


def rm25_generator_matrix() -> np.ndarray:
    """Return the canonical ``(16, 32)`` uint8 generator matrix of Reed-Muller ``RM(2, 5)``."""
    global _RM25_G_CACHE
    if _RM25_G_CACHE is None:
        idx = np.arange(L5_DIM, dtype=np.uint32)
        vs = np.array([(idx >> bit) & 1 for bit in range(5)], dtype=np.uint8)
        rows = [np.ones(L5_DIM, dtype=np.uint8)]
        for deg in (1, 2):
            for comb in combinations(range(5), deg):
                v = np.ones(L5_DIM, dtype=np.uint8)
                for bit in comb:
                    v &= vs[bit]
                rows.append(v)
        arr = np.array(rows, dtype=np.uint8)
        arr.setflags(write=False)
        _RM25_G_CACHE = arr
    return _RM25_G_CACHE


def _rm25_gen_masks_u32() -> np.ndarray:
    global _RM25_G_MASKS_CACHE
    if _RM25_G_MASKS_CACHE is None:
        arr = _rows_to_u32_masks(rm25_generator_matrix())
        arr.setflags(write=False)
        _RM25_G_MASKS_CACHE = arr
    return _RM25_G_MASKS_CACHE


def _rm25_codebooks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(CW_bin (65536,32) uint8, CW_pm (65536,32) f32, CW_masks (65536,) u32)``."""
    global _RM25_CW_BIN_CACHE, _RM25_CW_PM_F32_CACHE, _RM25_CW_MASKS_CACHE
    if _RM25_CW_BIN_CACHE is None:
        g25 = rm25_generator_matrix()
        msgs = (
            (np.arange(65536, dtype=np.uint32)[:, None] >> np.arange(16, dtype=np.uint32))
            & np.uint32(1)
        ).astype(np.uint8)
        cw_bin = ((msgs @ g25) & 1).astype(np.uint8)
        cw_pm = (2.0 * cw_bin.astype(np.float32) - 1.0).astype(np.float32)
        cw_masks = _rows_to_u32_masks(cw_bin)
        cw_bin.setflags(write=False)
        cw_pm.setflags(write=False)
        cw_masks.setflags(write=False)
        _RM25_CW_BIN_CACHE = cw_bin
        _RM25_CW_PM_F32_CACHE = cw_pm
        _RM25_CW_MASKS_CACHE = cw_masks
    assert _RM25_CW_PM_F32_CACHE is not None and _RM25_CW_MASKS_CACHE is not None
    return _RM25_CW_BIN_CACHE, _RM25_CW_PM_F32_CACHE, _RM25_CW_MASKS_CACHE


def ebch_coset_generators() -> np.ndarray:
    """Return the five ``(5, 32)`` uint8 GF(32) trace coset generators ``Tr(t^j * x^{11})``.

    Together with ``RM(2, 5)``, these span the extremal ``[32, 21, 6]`` extended BCH code
    with all 31 nonzero cosets at exact Hamming distance ``d_H = 6`` (``A_6 = 32``).
    """
    global _EBCH_U_GENS_CACHE
    if _EBCH_U_GENS_CACHE is None:
        rows = [
            [
                _gf32_trace(_gf32_mul(1 << bit, _gf32_pow(x, 11)))
                for x in range(L5_DIM)
            ]
            for bit in range(5)
        ]
        arr = np.array(rows, dtype=np.uint8)
        arr.setflags(write=False)
        _EBCH_U_GENS_CACHE = arr
    return _EBCH_U_GENS_CACHE


def l5_coset_table(k_level: int = L5_MAX_LEVEL) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u_bin, u_masks_u32, shifts_i64, parity_bits_u8)`` for all ``2^k_level`` cosets.

    For coset index ``m in 0..2^k-1``:
      ``s_m = sum_{j: (m>>j)&1} 2*u_j = 2*u_m + 4*q_m``,
      ``u_bin[m] = u_m in {0,1}^32``,
      ``u_masks_u32[m] = bitmask(u_m)``,
      ``shifts_i64[m] = s_m``,
      ``parity_bits_u8[m] = sum(q_m) mod 2``.
    """
    k = _validate_k_level(k_level)
    cached = _COSET_TABLE_CACHE.get(k)
    if cached is not None:
        return cached
    u_gens = ebch_coset_generators()[:k].astype(np.int64)
    num_cosets = 1 << k
    shifts = np.zeros((num_cosets, L5_DIM), dtype=np.int64)
    for m in range(num_cosets):
        acc = np.zeros(L5_DIM, dtype=np.int64)
        for bit in range(k):
            if (m >> bit) & 1:
                acc += 2 * u_gens[bit]
        shifts[m] = acc
    u_bin = ((shifts >> 1) & 1).astype(np.uint8)
    u_masks = _rows_to_u32_masks(u_bin)
    q_m = shifts >> 2
    p_bits = (np.sum(q_m, axis=1) & 1).astype(np.uint8)
    for arr in (u_bin, u_masks, shifts, p_bits):
        arr.setflags(write=False)
    _COSET_TABLE_CACHE[k] = (u_bin, u_masks, shifts, p_bits)
    return _COSET_TABLE_CACHE[k]


def l5_unit_covolume_scale(k_level: int = L5_MAX_LEVEL) -> float:
    """Return ``det(L_k)^{-1/32} = 2^{-(48 - k_level) / 32}`` scaling integer ``L_k`` to ``det = 1``."""
    k = _validate_k_level(k_level)
    return float(2.0 ** (-(48 - k) / 32.0))


def l5_bits_per_vector(*, box_bits: int = 4, k_level: int = L5_MAX_LEVEL) -> int:
    """Exact algebraic information bits per 32D vector in ``L_k cap [0, 2^box_bits)^32``.

    Equals ``32 * box_bits - 48 + k_level`` (53/85/117 bits for ``L_5``; 48/80/112 for ``BW_32``).
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    return 32 * r - 48 + k


def l5_effective_bpw(
    *,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
    group_size: int = L5_GROUP_SIZE,
    scale_bits: int = 16,
) -> float:
    """Total bits per weight including per-group FP16 gain overhead."""
    if group_size <= 0 or group_size % L5_DIM != 0:
        raise ValueError(f"group_size={group_size} must be a positive multiple of {L5_DIM}")
    return (l5_bits_per_vector(box_bits=box_bits, k_level=k_level) / float(L5_DIM)) + (
        float(scale_bits) / float(group_size)
    )


def _box_shift_base(box_bits: int, symmetric: bool) -> float:
    return -0.5 * float((1 << box_bits) - 1) if symmetric else 0.0


def _get_anf_syndrome_tables() -> tuple[np.ndarray, tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Lazily cache compact (160-byte) degree>=3 ANF syndrome & 5-pivot coset LUT for ``is_in_l5_int``."""
    global _ANF_SYNDROME_TABLES_CACHE
    if _ANF_SYNDROME_TABLES_CACHE is not None:
        return _ANF_SYNDROME_TABLES_CACHE

    _, u_masks, _, p_bits = l5_coset_table(L5_MAX_LEVEL)
    syn_u32 = (_anf_u32(u_masks) & _DEG_GE3_ANF_MASK).astype(np.uint32)

    # Select 5 linearly independent degree>=3 ANF pivot bits over GF(2) spanning all 32 coset syndromes.
    gen_syn = [int(syn_u32[1 << j]) for j in range(L5_MAX_LEVEL)]
    pivots: list[int] = []
    basis: list[int] = []
    for bit in range(L5_DIM):
        if bit.bit_count() < 3:
            continue
        col = sum(((gen_syn[j] >> bit) & 1) << j for j in range(L5_MAX_LEVEL))
        v = col
        for r_val in basis:
            v = min(v, v ^ r_val)
        if v != 0:
            pivots.append(bit)
            basis.append(v)
            basis.sort(reverse=True)
            if len(pivots) == L5_MAX_LEVEL:
                break
    assert len(pivots) == L5_MAX_LEVEL

    pivot5_to_m = np.zeros((1 << L5_MAX_LEVEL,), dtype=np.uint8)
    for m in range(1 << L5_MAX_LEVEL):
        s_val = int(syn_u32[m])
        p5 = sum(((s_val >> bit) & 1) << i for i, bit in enumerate(pivots))
        pivot5_to_m[p5] = m

    syn_u32.setflags(write=False)
    pivot5_to_m.setflags(write=False)
    _ANF_SYNDROME_TABLES_CACHE = (syn_u32, tuple(pivots), pivot5_to_m, u_masks, p_bits)
    return _ANF_SYNDROME_TABLES_CACHE


def is_in_l5_int(pts: np.ndarray, *, k_level: int = L5_MAX_LEVEL) -> np.ndarray:
    """Exact integer lattice membership test for ``L_k = L_0 + sum_{j=0}^{k-1} Z*(2*u_j)``.

    Uses the 5-stage bitwise ANF (Mobius) degree>=3 syndrome and O(1) 5-pivot coset
    recovery (zero 32-coset matrix-multiply loop, zero 65k LUT).
    """
    k = _validate_k_level(k_level)
    arr = np.asarray(pts)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    orig_prefix = arr.shape[:-1]
    p2 = arr.reshape(-1, L5_DIM)
    if p2.shape[0] == 0:
        return np.zeros(orig_prefix, dtype=bool)

    if np.issubdtype(p2.dtype, np.floating):
        p_rint = np.rint(p2)
        with np.errstate(invalid="ignore"):
            int_ok: np.ndarray | None = np.all(np.abs(p2 - p_rint) <= 1e-9, axis=-1)
            # Exact mod-8 residue in {0..7} using exact power-of-2 scale 0.125 (avoids int64 overflow warnings).
            low3 = (p_rint - 8.0 * np.floor(p_rint * 0.125)).astype(np.uint8)
    elif np.issubdtype(p2.dtype, np.integer):
        int_ok = None
        # Narrow directly to uint8: C/NumPy modulo-256 truncation preserves the exact two's-complement low 3 bits.
        low3 = p2.astype(np.uint8, copy=False)
    else:
        int_ok = None
        low3 = p2.astype(np.int64).astype(np.uint8)

    # 1. All 32 coordinates must share LSB parity h in {0, 1}; extract b = (p>>1)&1 and z_lsb = (p>>2)&1.
    lsb_m = _packbits_u32_le(low3 & np.uint8(1))
    same_lsb = (lsb_m == np.uint32(0)) | (lsb_m == np.uint32(0xFFFFFFFF))
    b_masks = _packbits_u32_le(low3 & np.uint8(2))
    z_masks = _packbits_u32_le(low3 & np.uint8(4))
    z_par = _bitmask_parity_u32(z_masks)

    # 2. b in RM(2,5) (+) <u_0..u_{k-1}> <=> deg>=3 ANF syndrome of b matches unique coset syndrome syn(u_m).
    syn_u32, (p0, p1, p2_b, p3, p4), pivot5_to_m, u_masks_5, p_bits_5 = _get_anf_syndrome_tables()
    syn_b = _anf_u32(b_masks) & _DEG_GE3_ANF_MASK
    p5 = (
        ((syn_b >> np.uint32(p0)) & np.uint32(1))
        | (((syn_b >> np.uint32(p1)) & np.uint32(1)) << np.uint32(1))
        | (((syn_b >> np.uint32(p2_b)) & np.uint32(1)) << np.uint32(2))
        | (((syn_b >> np.uint32(p3)) & np.uint32(1)) << np.uint32(3))
        | (((syn_b >> np.uint32(p4)) & np.uint32(1)) << np.uint32(4))
    )
    m_cand = pivot5_to_m[p5]
    in_ebch = (m_cand < np.uint8(1 << k)) & (syn_b == syn_u32[m_cand])
    u_m = u_masks_5[m_cand]
    c_masks = b_masks ^ u_m
    t_par = p_bits_5[m_cand] ^ _bitmask_parity_u32(c_masks & u_m)
    ok = same_lsb & in_ebch & (z_par == t_par)
    if int_ok is not None:
        ok &= int_ok
    return ok.reshape(orig_prefix)


# ---------------------------------------------------------------------------
# 2. Zero-65k-LUT Pure-NumPy CVP Core (Exact 8x8 Quarter-FHT & Fast B2_4x2)
# ---------------------------------------------------------------------------


def _build_sylvester_hadamard(n: int, dtype: np.dtype | type) -> np.ndarray:
    h = np.array([[1.0]], dtype=dtype)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _get_algebra_tables() -> dict[str, np.ndarray]:
    """Lazily construct tiny (< 16 KB total) algebraic tables for 8x8 QFHT & Plotkin-Dumer.

    Avoids allocating the 10+ MB 65,536-row ``RM(2,5)`` codebook table on all hot paths.
    """
    global _ALGEBRA_TABLES_CACHE
    if _ALGEBRA_TABLES_CACHE is not None:
        return _ALGEBRA_TABLES_CACHE

    g25 = rm25_generator_matrix()
    idx16 = np.arange(16, dtype=np.uint32)
    idx8 = np.arange(8, dtype=np.uint32)
    perm8 = (idx8[:, None] ^ idx8[None, :]).astype(np.intp)

    lin16 = np.array([int(np.sum(((idx16 >> b) & 1) << idx16)) for b in range(4)], dtype=np.uint32)
    lin8 = np.array([int(np.sum(((idx8 >> b) & 1) << idx8)) for b in range(3)], dtype=np.uint32)

    # RM(1,4) masks: interleaved idx = (k << 1) | a0 (Plotkin) and contiguous a0*16 + k (8x8 QFHT)
    rm14_mask_inter = np.zeros(32, dtype=np.uint32)
    for idx in range(32):
        a0 = idx & 1
        k = idx >> 1
        m16 = 0xFFFF if a0 else 0
        for b in range(4):
            if (k >> b) & 1:
                m16 ^= int(lin16[b])
        rm14_mask_inter[idx] = m16

    rm14_mask_contig = np.zeros(32, dtype=np.uint32)
    for a0 in range(2):
        for k in range(16):
            rm14_mask_contig[a0 * 16 + k] = rm14_mask_inter[(k << 1) | a0]

    # RM(1,3) masks: interleaved idx = (k << 1) | a0
    rm13_mask = np.zeros(16, dtype=np.uint8)
    for idx in range(16):
        a0 = idx & 1
        k = idx >> 1
        m8 = 0xFF if a0 else 0
        for b in range(3):
            if (k >> b) & 1:
                m8 ^= int(lin8[b])
        rm13_mask[idx] = m8

    # Quadratic decomposition: q_top = rows (6, 7, 10) on 8 coords, q_x3 = rows (8, 11, 13) on 16 coords
    q_top_mask8 = np.zeros(8, dtype=np.uint32)
    q_top_sgn8_f64 = np.ones((8, 8), dtype=np.float64)
    for qt in range(8):
        m8 = 0
        for b_i, r_id in enumerate((6, 7, 10)):
            if (qt >> b_i) & 1:
                m8 ^= int(np.sum(g25[r_id, :8].astype(np.uint32) << idx8))
        q_top_mask8[qt] = m8
        q_top_sgn8_f64[qt] = np.where(((m8 >> idx8) & 1) == 1, -1.0, 1.0)
    q_top_sgn8_f32 = q_top_sgn8_f64.astype(np.float32)

    q_x3_mask16 = np.zeros(8, dtype=np.uint32)
    for qx in range(8):
        m16 = 0
        for b_i, r_id in enumerate((8, 11, 13)):
            if (qx >> b_i) & 1:
                m16 ^= int(np.sum(g25[r_id, :16].astype(np.uint32) << idx16))
        q_x3_mask16[qx] = m16

    q_base16 = (
        (q_top_mask8[:, None] | (q_top_mask8[:, None] << np.uint32(8))) ^ q_x3_mask16[None, :]
    ).astype(np.uint32)

    h8_f32 = _build_sylvester_hadamard(8, np.float32)
    h8_f64 = _build_sylvester_hadamard(8, np.float64)
    h16_f32 = _build_sylvester_hadamard(16, np.float32)

    # Fused (64, 8) SoA transform: (T_SOA @ X(8, 4*BM)).reshape(8_r, 8_qt, 4_q, BM)
    t_soa_f32 = np.ascontiguousarray(
        (h8_f32[:, None, :] * q_top_sgn8_f32[None, :, :]).reshape(64, 8)
    )
    t_soa_f64 = np.ascontiguousarray(
        (h8_f64[:, None, :] * q_top_sgn8_f64[None, :, :]).reshape(64, 8)
    )

    # Tiny 256-byte LUTs mapping 16-bit mu_half -> 5-bit linear parity mask lam5 = (lam_k << 1) | lam_0
    mu_lo8_to_lam5 = np.zeros(256, dtype=np.uint8)
    mu_hi8_to_lam5 = np.zeros(256, dtype=np.uint8)
    for val in range(256):
        l0 = val.bit_count() & 1
        lk_lo = (
            (((val & 0xAA).bit_count() & 1) << 0)
            | (((val & 0xCC).bit_count() & 1) << 1)
            | (((val & 0xF0).bit_count() & 1) << 2)
        )
        mu_lo8_to_lam5[val] = (lk_lo << 1) | l0
        mu_hi8_to_lam5[val] = ((lk_lo | (l0 << 3)) << 1) | l0

    # (32, 32) uint8 parity LUT for contiguous RM(1,4) indexing (a0*16 + k)
    rm14_par_lut = np.zeros((32, 32), dtype=np.uint8)
    for lam5 in range(32):
        lam0 = lam5 & 1
        lam_k = lam5 >> 1
        for a0 in range(2):
            for k in range(16):
                rm14_par_lut[lam5, a0 * 16 + k] = ((k & lam_k).bit_count() ^ (a0 & lam0)) & 1

    u_bin_5, _, _, _ = l5_coset_table(L5_MAX_LEVEL)
    u_sgn_f64 = np.ascontiguousarray(np.where(u_bin_5 == 1, -1.0, 1.0).astype(np.float64))
    u_sgn_t_f64 = np.ascontiguousarray(u_sgn_f64.T)
    u_sgn_t_f32 = np.ascontiguousarray(u_sgn_t_f64.astype(np.float32))

    tables: dict[str, np.ndarray] = {
        "perm8": perm8,
        "rm14_mask_inter": rm14_mask_inter,
        "rm14_mask_contig": rm14_mask_contig,
        "rm13_mask": rm13_mask,
        "q_top_sgn8_f64": q_top_sgn8_f64,
        "q_base16": q_base16,
        "h8_f32": h8_f32,
        "h8_f64": h8_f64,
        "h16_f32": h16_f32,
        "t_soa_f32": t_soa_f32,
        "t_soa_f64": t_soa_f64,
        "mu_lo8_to_lam5": mu_lo8_to_lam5,
        "mu_hi8_to_lam5": mu_hi8_to_lam5,
        "rm14_par_lut": rm14_par_lut,
        "u_sgn_f64": u_sgn_f64,
        "u_sgn_t_f64": u_sgn_t_f64,
        "u_sgn_t_f32": u_sgn_t_f32,
    }
    for arr in tables.values():
        arr.setflags(write=False)
    _ALGEBRA_TABLES_CACHE = tables
    return tables


def _c_mask_to_rm_msg(c_mask: np.ndarray) -> np.ndarray:
    """Canonical 16-bit ``RM(2,5)`` message extraction via 5-stage bitwise Mobius (ANF) transform."""
    anf = _anf_u32(c_mask)
    msg = np.zeros_like(anf, dtype=np.uint32)
    for out_bit, anf_bit in enumerate(_ANF_BIT_POS):
        msg |= ((anf >> np.uint32(anf_bit)) & np.uint32(1)) << np.uint32(out_bit)
    return msg.astype(np.uint16)


def _minsum_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Plotkin min-sum combiner: ``sign(a * b) * min(|a|, |b|)``."""
    return np.copysign(np.minimum(np.abs(a), np.abs(b)), a * b)


def _top1_8_u8(af: np.ndarray) -> np.ndarray:
    """Vectorized 3-stage binary tournament argmax along axis 0 for shape ``(8, N)``."""
    a0, a1, a2, a3, a4, a5, a6, a7 = af
    c01 = a1 > a0
    w01 = np.where(c01, a1, a0)
    i01 = np.where(c01, np.uint8(1), np.uint8(0))
    c23 = a3 > a2
    w23 = np.where(c23, a3, a2)
    i23 = np.where(c23, np.uint8(3), np.uint8(2))
    c45 = a5 > a4
    w45 = np.where(c45, a5, a4)
    i45 = np.where(c45, np.uint8(5), np.uint8(4))
    c67 = a7 > a6
    w67 = np.where(c67, a7, a6)
    i67 = np.where(c67, np.uint8(7), np.uint8(6))
    c03 = w23 > w01
    w03 = np.where(c03, w23, w01)
    i03 = np.where(c03, i23, i01)
    c47 = w67 > w45
    w47 = np.where(c47, w67, w45)
    i47 = np.where(c47, i67, i45)
    return np.where(w47 > w03, i47, i03)


def _top2_8_u8(af: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3-stage binary tournament top-2 indices along axis 0 for shape ``(8, N)``."""
    a0, a1, a2, a3, a4, a5, a6, a7 = af
    c01 = a1 > a0
    w01 = np.where(c01, a1, a0)
    l01 = np.where(c01, a0, a1)
    iw01 = np.where(c01, np.uint8(1), np.uint8(0))
    il01 = np.where(c01, np.uint8(0), np.uint8(1))
    c23 = a3 > a2
    w23 = np.where(c23, a3, a2)
    l23 = np.where(c23, a2, a3)
    iw23 = np.where(c23, np.uint8(3), np.uint8(2))
    il23 = np.where(c23, np.uint8(2), np.uint8(3))
    c45 = a5 > a4
    w45 = np.where(c45, a5, a4)
    l45 = np.where(c45, a4, a5)
    iw45 = np.where(c45, np.uint8(5), np.uint8(4))
    il45 = np.where(c45, np.uint8(4), np.uint8(5))
    c67 = a7 > a6
    w67 = np.where(c67, a7, a6)
    l67 = np.where(c67, a6, a7)
    iw67 = np.where(c67, np.uint8(7), np.uint8(6))
    il67 = np.where(c67, np.uint8(6), np.uint8(7))

    c03 = w23 > w01
    w03 = np.where(c03, w23, w01)
    iw03 = np.where(c03, iw23, iw01)
    c1 = np.where(c03, w01, w23)
    ic1 = np.where(c03, iw01, iw23)
    c2 = np.where(c03, l23, l01)
    ic2 = np.where(c03, il23, il01)
    cb = c2 > c1
    s03 = np.where(cb, c2, c1)
    is03 = np.where(cb, ic2, ic1)

    c47 = w67 > w45
    w47 = np.where(c47, w67, w45)
    iw47 = np.where(c47, iw67, iw45)
    c1 = np.where(c47, w45, w67)
    ic1 = np.where(c47, iw45, iw67)
    c2 = np.where(c47, l67, l45)
    ic2 = np.where(c47, il67, il45)
    cb = c2 > c1
    s47 = np.where(cb, c2, c1)
    is47 = np.where(cb, ic2, ic1)

    c07 = w47 > w03
    k0 = np.where(c07, iw47, iw03)
    c1 = np.where(c07, w03, w47)
    ic1 = np.where(c07, iw03, iw47)
    c2 = np.where(c07, s47, s03)
    ic2 = np.where(c07, is47, is03)
    k1 = np.where(c2 > c1, ic2, ic1)
    return k0, k1


def _top1_16_u8(af: np.ndarray) -> np.ndarray:
    """Vectorized 4-stage binary tournament argmax along axis 0 for shape ``(16, N)``."""
    c = af[1::2] > af[0::2]
    w = np.where(c, af[1::2], af[0::2])
    idx_hi = _top1_8_u8(w)
    ar = np.arange(af.shape[1])
    lsb = c[idx_hi, ar].astype(np.uint8)
    return (idx_hi << np.uint8(1)) | lsb


def _fold_l1_xor(dL: np.ndarray, dR: np.ndarray, vid1: np.ndarray) -> np.ndarray:
    """Direct-bit IEEE-754 sign-XOR Plotkin L1 fold ``dL + RM(1,4)_sgn(vid1) * dR``."""
    v = vid1.astype(np.uint32)
    p0 = (v & np.uint32(1)) << np.uint32(31)
    sk0 = ((v >> np.uint32(1)) & np.uint32(1)) << np.uint32(31)
    sk1 = ((v >> np.uint32(2)) & np.uint32(1)) << np.uint32(31)
    sk2 = ((v >> np.uint32(3)) & np.uint32(1)) << np.uint32(31)
    sk3 = ((v >> np.uint32(4)) & np.uint32(1)) << np.uint32(31)

    p1 = p0 ^ sk0
    p2 = p0 ^ sk1
    p3 = p1 ^ sk1
    p4 = p0 ^ sk2
    p5 = p1 ^ sk2
    p6 = p2 ^ sk2
    p7 = p3 ^ sk2

    ub = np.ascontiguousarray(dR).view(np.uint32)
    out = np.empty_like(dL)
    ps_lo = (p0, p1, p2, p3, p4, p5, p6, p7)
    for idx in range(8):
        pi = ps_lo[idx]
        out[idx] = dL[idx] + (ub[idx] ^ pi).view(np.float32)
        out[idx + 8] = dL[idx + 8] + (ub[idx + 8] ^ pi ^ sk3).view(np.float32)
    return out


def _fold_l2_xor(duL: np.ndarray, duR: np.ndarray, vid2: np.ndarray) -> np.ndarray:
    """Direct-bit IEEE-754 sign-XOR Plotkin L2 fold ``duL + RM(1,3)_sgn(vid2) * duR``."""
    v = vid2.astype(np.uint32)
    p0 = (v & np.uint32(1)) << np.uint32(31)
    sk0 = ((v >> np.uint32(1)) & np.uint32(1)) << np.uint32(31)
    sk1 = ((v >> np.uint32(2)) & np.uint32(1)) << np.uint32(31)
    sk2 = ((v >> np.uint32(3)) & np.uint32(1)) << np.uint32(31)

    p1 = p0 ^ sk0
    p2 = p0 ^ sk1
    p3 = p1 ^ sk1

    ub = np.ascontiguousarray(duR).view(np.uint32)
    out = np.empty_like(duL)
    ps = (p0, p1, p2, p3)
    for idx in range(4):
        pi = ps[idx]
        out[idx] = duL[idx] + (ub[idx] ^ pi).view(np.float32)
        out[idx + 4] = duL[idx + 4] + (ub[idx + 4] ^ pi ^ sk2).view(np.float32)
    return out


def _prep_half(
    y_half: np.ndarray,
    z_max: int | None,
    *,
    c_z1: float = 8.0,
    c_z2: float = 16.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Exact float64 per-coordinate preparation for half ``h in {0, 1}``."""
    z_coords = _warped_z_coords_f64(z_max, c_z1, c_z2)
    if z_coords is not None:
        assert z_max is not None
        even_z = np.arange(0, z_max + 1, 2, dtype=np.int64)
        odd_z = np.arange(1, z_max + 1, 2, dtype=np.int64)
        ev_c = z_coords[even_z]
        od_c = z_coords[odd_z]

        err_e0 = (ev_c[None, None, :] - y_half[:, :, None]) ** 2
        ie0 = np.argmin(err_e0, axis=2)
        ee0 = np.take_along_axis(err_e0, ie0[:, :, None], axis=2)[:, :, 0]
        ze0 = even_z[ie0]

        err_o0 = (od_c[None, None, :] - y_half[:, :, None]) ** 2
        io0 = np.argmin(err_o0, axis=2)
        eo0 = np.take_along_axis(err_o0, io0[:, :, None], axis=2)[:, :, 0]
        zo0 = odd_z[io0]

        use_e0 = ee0 <= eo0
        z0_i = np.where(use_e0, ze0, zo0)
        e0 = np.where(use_e0, ee0, eo0)
        d0 = np.maximum(0.0, np.where(use_e0, eo0 - ee0, ee0 - eo0))
        step0 = np.where(use_e0, zo0 - ze0, ze0 - zo0)

        y1 = y_half - 2.0
        err_e1 = (ev_c[None, None, :] - y1[:, :, None]) ** 2
        ie1 = np.argmin(err_e1, axis=2)
        ee1 = np.take_along_axis(err_e1, ie1[:, :, None], axis=2)[:, :, 0]
        ze1 = even_z[ie1]

        err_o1 = (od_c[None, None, :] - y1[:, :, None]) ** 2
        io1 = np.argmin(err_o1, axis=2)
        eo1 = np.take_along_axis(err_o1, io1[:, :, None], axis=2)[:, :, 0]
        zo1 = odd_z[io1]

        use_e1 = ee1 <= eo1
        z1_i = np.where(use_e1, ze1, zo1)
        e1 = np.where(use_e1, ee1, eo1)
        d1 = np.maximum(0.0, np.where(use_e1, eo1 - ee1, ee1 - eo1))
        step1 = np.where(use_e1, zo1 - ze1, ze1 - zo1)
    elif z_max is None:
        u0 = 0.25 * y_half
        u1 = u0 - 0.5
        z0 = np.rint(u0)
        z1 = np.rint(u1)
        r0 = u0 - z0
        r1 = u1 - z1
        e0 = 16.0 * (r0 * r0)
        e1 = 16.0 * (r1 * r1)
        d0 = np.maximum(0.0, 16.0 * (1.0 - 2.0 * np.abs(r0)))
        d1 = np.maximum(0.0, 16.0 * (1.0 - 2.0 * np.abs(r1)))
        step0 = np.where(r0 >= 0.0, 1, -1).astype(np.int64)
        step1 = np.where(r1 >= 0.0, 1, -1).astype(np.int64)
        z0_i = z0.astype(np.int64)
        z1_i = z1.astype(np.int64)
    else:
        u0 = 0.25 * y_half
        u1 = u0 - 0.5
        z_hi = float(z_max)
        z0 = np.clip(np.rint(u0), 0.0, z_hi)
        z1 = np.clip(np.rint(u1), 0.0, z_hi)
        res0 = 4.0 * z0 - y_half
        res1 = (2.0 + 4.0 * z1) - y_half
        e0 = res0 * res0
        e1 = res1 * res1
        c0_p = np.where(z0 + 1.0 <= z_hi, 16.0 + 8.0 * res0, np.inf)
        c0_m = np.where(z0 - 1.0 >= 0.0, 16.0 - 8.0 * res0, np.inf)
        use0_p = c0_p <= c0_m
        d0 = np.maximum(0.0, np.minimum(c0_p, c0_m))
        step0 = np.where(use0_p, 1, -1).astype(np.int64)

        c1_p = np.where(z1 + 1.0 <= z_hi, 16.0 + 8.0 * res1, np.inf)
        c1_m = np.where(z1 - 1.0 >= 0.0, 16.0 - 8.0 * res1, np.inf)
        use1_p = c1_p <= c1_m
        d1 = np.maximum(0.0, np.minimum(c1_p, c1_m))
        step1 = np.where(use1_p, 1, -1).astype(np.int64)
        z0_i = z0.astype(np.int64)
        z1_i = z1.astype(np.int64)

    p0_mask = _packbits_u32_le(z0_i.astype(np.uint8) & np.uint8(1))
    p1_mask = _packbits_u32_le(z1_i.astype(np.uint8) & np.uint8(1))
    dp_mask = p0_mask ^ p1_mask
    p0_par = _bitmask_parity_u32(p0_mask)
    base_f64 = 0.5 * np.sum(e0 + e1, axis=1)
    diff_f64 = 0.5 * (e1 - e0)
    d_lo = np.min(np.minimum(d0, d1), axis=1)
    sum_abs_diff = np.sum(np.abs(diff_f64), axis=1)
    return (
        y_half,
        z0_i,
        z1_i,
        e0,
        e1,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        diff_f64,
        d_lo,
        sum_abs_diff,
        z_coords,
    )


def _prep_l1_fht(
    prep: tuple[np.ndarray | None, ...],
    k_level: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute SoA coset-signed ``xd``, Level-1 ``RM(1,4)`` FHT ``fv``, and exact bound ``m_base``."""
    alg = _get_algebra_tables()
    diff_f64 = prep[12]
    assert diff_f64 is not None
    b_dim = diff_f64.shape[0]
    m_cnt = 1 << k_level
    bm_cnt = b_dim * m_cnt
    u_sgn_t = alg["u_sgn_t_f32"][:, :m_cnt]

    row_max = np.max(np.abs(diff_f64), axis=1)
    if float(np.max(row_max)) > 1e15:
        scale_1d: np.ndarray | None = np.maximum(row_max, 1e-30)
        diff_t = np.ascontiguousarray((diff_f64 / scale_1d[:, None]).T, dtype=np.float32)
    else:
        scale_1d = None
        diff_t = np.ascontiguousarray(diff_f64.T, dtype=np.float32)

    # Exact identity: sum_j |dL_j + (-1)^{v_j} dR_j| == m_base + |fv[k]| (independent of coset m!)
    m_base = np.sum(np.maximum(np.abs(diff_t[:16]), np.abs(diff_t[16:])), axis=0)
    xd = (diff_t[:, :, None] * u_sgn_t[:, None, :]).reshape(L5_DIM, bm_cnt)
    dL = xd[:16]
    dR = xd[16:]
    dv = _minsum_f32(dL, dR)
    fv = alg["h16_f32"] @ dv
    abs_fv = np.abs(fv)
    return xd, dL, dR, fv, abs_fv, m_base, scale_1d


def _eval_plotkin_branches(
    prep: tuple[np.ndarray, ...],
    *,
    half_val: int,
    k_level: int,
    vi: np.ndarray,
    vm: np.ndarray,
    vid1: np.ndarray,
    dL: np.ndarray,
    dR: np.ndarray,
    scale_1d: np.ndarray | None,
    l2_width: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    leaf_alt: bool,
) -> None:
    """Evaluate sparse surviving Level-1 Plotkin branches through L2 + exact ``RM(2,3)`` leaf."""
    s_cnt = len(vi)
    if s_cnt == 0:
        return

    (
        y_half,
        z0_i,
        z1_i,
        _e0,
        _e1,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        _diff_f64,
        d_lo,
        sum_abs_diff,
        z_coords,
    ) = prep

    alg = _get_algebra_tables()
    m_cnt = 1 << k_level
    _, u_masks, _, p_bits = l5_coset_table(k_level)
    rm13_mask = alg["rm13_mask"]
    rm14_mask = alg["rm14_mask_inter"]

    sbm = vi * m_cnt + vm
    du = _fold_l1_xor(dL[:, sbm], dR[:, sbm], vid1)
    duL = du[:8]
    duR = du[8:]

    # Exact Level-2 upper bound: sum_j |duL_j + (-1)^{v2_j} duR_j| == m2 + |fv2[k2]|
    m2 = np.sum(np.maximum(np.abs(duL), np.abs(duR)), axis=0)
    dv2 = _minsum_f32(duL, duR)
    fv2 = alg["h8_f32"] @ dv2
    abs_fv2 = np.abs(fv2)

    ar_s = np.arange(s_cnt)
    if l2_width == 1:
        k2 = _top1_8_u8(abs_fv2)[None, :]
        fv2_sel = fv2[k2[0], ar_s][None, :]
        af2_sel = abs_fv2[k2[0], ar_s][None, :]
    else:
        k2_0, k2_1 = _top2_8_u8(abs_fv2)
        k2 = np.stack((k2_0, k2_1), axis=0)
        fv2_sel = fv2[k2, ar_s[None, :]]
        af2_sel = abs_fv2[k2, ar_s[None, :]]

    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
    thresh_f64 = base_f64 - cur_best_d2 - cush
    thresh_s = (
        (thresh_f64[vi] / scale_1d[vi]).astype(np.float32)
        if scale_1d is not None
        else thresh_f64[vi].astype(np.float32)
    )
    keep_l2, keep_s = np.nonzero((m2[None, :] + af2_sel) > thresh_s[None, :])
    if len(keep_s) == 0:
        return

    vi_f = vi[keep_s]
    vm_f = vm[keep_s]
    vid1_f = vid1[keep_s]
    vid2_f = (k2[keep_l2, keep_s] << np.uint8(1)) | (fv2_sel[keep_l2, keep_s] < 0.0).astype(np.uint8)
    du2 = _fold_l2_xor(duL[:, keep_s], duR[:, keep_s], vid2_f)

    # Exact RM(2,3) even-parity 8-bit leaf via contiguous plane ops
    a0, a1, a2, a3, a4, a5, a6, a7 = np.abs(du2)
    corr = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
    b0, b1, b2, b3, b4, b5, b6, b7 = du2 < 0.0
    odd = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7
    u8 = (
        b0.astype(np.uint8)
        | (b1.astype(np.uint8) << np.uint8(1))
        | (b2.astype(np.uint8) << np.uint8(2))
        | (b3.astype(np.uint8) << np.uint8(3))
        | (b4.astype(np.uint8) << np.uint8(4))
        | (b5.astype(np.uint8) << np.uint8(5))
        | (b6.astype(np.uint8) << np.uint8(6))
        | (b7.astype(np.uint8) << np.uint8(7))
    )

    c01 = a1 < a0
    m01 = np.where(c01, a1, a0)
    i01 = np.where(c01, np.uint8(2), np.uint8(1))
    c23 = a3 < a2
    m23 = np.where(c23, a3, a2)
    i23 = np.where(c23, np.uint8(8), np.uint8(4))
    c45 = a5 < a4
    m45 = np.where(c45, a5, a4)
    i45 = np.where(c45, np.uint8(32), np.uint8(16))
    c67 = a7 < a6
    m67 = np.where(c67, a7, a6)
    i67 = np.where(c67, np.uint8(128), np.uint8(64))
    c03 = m23 < m01
    m03 = np.where(c03, m23, m01)
    i03 = np.where(c03, i23, i01)
    c47 = m67 < m45
    m47 = np.where(c47, m67, m45)
    i47 = np.where(c47, i67, i45)
    c07 = m47 < m03
    min_a = np.where(c07, m47, m03)
    min_bit = np.where(c07, i47, i03)

    corr = np.where(odd, corr - 2.0 * min_a, corr)
    u8 = np.where(odd, u8 ^ min_bit, u8)

    thresh_f = (
        (thresh_f64[vi_f] / scale_1d[vi_f]).astype(np.float32)
        if scale_1d is not None
        else thresh_f64[vi_f].astype(np.float32)
    )
    surv = np.nonzero(corr > thresh_f)[0]
    if len(surv) == 0:
        return

    vi_w = vi_f[surv]
    vm_w = vm_f[surv].astype(np.uint8)
    u8_w = u8[surv].astype(np.uint32)
    vm8_w = rm13_mask[vid2_f[surv]].astype(np.uint32)
    vm16_w = rm14_mask[vid1_f[surv]]
    cL_w = u8_w | ((u8_w ^ vm8_w) << np.uint32(8))
    cm_w = cL_w | ((cL_w ^ vm16_w) << np.uint32(16))

    um_w = u_masks[vm_w]
    dp_w = dp_mask[vi_w]
    mu_w = dp_w ^ um_w
    pi_m_w = (p0_par[vi_w] ^ p_bits[vm_w] ^ _bitmask_parity_u32(um_w & dp_w)).astype(np.uint8)
    nf_w = pi_m_w ^ _bitmask_parity_u32(cm_w & mu_w)

    # 1. Zero-flip exact float64 evaluation
    zf_pos = np.nonzero(nf_w == 0)[0]
    if len(zf_pos) > 0:
        vi_z = vi_w[zf_pos]
        vm_z = vm_w[zf_pos]
        cm_z = cm_w[zf_pos]
        bm_z = cm_z ^ um_w[zf_pos]
        b_bits = _u32_masks_to_bits_u8(bm_z).astype(np.int64)
        z_sel = np.where(b_bits == 1, z1_i[vi_z], z0_i[vi_z])
        diff_ex = y_half[vi_z] - _half_coords_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(diff_ex * diff_ex, axis=1)
        imp = d2_ex < cur_best_d2[vi_z]
        if np.any(imp):
            for pos in np.nonzero(imp)[0]:
                v_i = int(vi_z[pos])
                d2_v = float(d2_ex[pos])
                if d2_v < float(cur_best_d2[v_i]):
                    cur_best_d2[v_i] = d2_v
                    cur_best_z[v_i] = z_sel[pos]
                    cur_best_h[v_i] = half_val
                    cur_best_m[v_i] = vm_z[pos]
                    cur_best_cmask[v_i] = cm_z[pos]

    # 2. One-flip exact float64 evaluation (+ optional 2-bit leaf_alt parity toggle)
    of_cand = np.nonzero(nf_w == 1)[0]
    if len(of_cand) == 0:
        return

    vi_o = vi_w[of_cand]
    corr_o = corr[surv[of_cand]].astype(np.float64)
    if scale_1d is not None:
        corr_o = corr_o * scale_1d[vi_o]
    keep_o = np.nonzero((base_f64[vi_o] - corr_o + d_lo[vi_o]) < (cur_best_d2[vi_o] + cush[vi_o]))[0]
    if len(keep_o) > 0:
        oc = of_cand[keep_o]
        vi_k = vi_w[oc]
        vm_k = vm_w[oc]
        cm_k = cm_w[oc]
        bm_k = cm_k ^ um_w[oc]
        b_bits = _u32_masks_to_bits_u8(bm_k).astype(np.int64)
        d_sel = np.where(b_bits == 1, d1[vi_k], d0[vi_k])
        s_sel = np.where(b_bits == 1, step1[vi_k], step0[vi_k])
        fidx = np.argmin(d_sel, axis=1)
        z_sel = np.where(b_bits == 1, z1_i[vi_k], z0_i[vi_k]).copy()
        ar_k = np.arange(len(oc))
        z_sel[ar_k, fidx] += s_sel[ar_k, fidx]
        diff_ex = y_half[vi_k] - _half_coords_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(diff_ex * diff_ex, axis=1)
        imp = d2_ex < cur_best_d2[vi_k]
        if np.any(imp):
            for pos in np.nonzero(imp)[0]:
                v_i = int(vi_k[pos])
                d2_v = float(d2_ex[pos])
                if d2_v < float(cur_best_d2[v_i]):
                    cur_best_d2[v_i] = d2_v
                    cur_best_z[v_i] = z_sel[pos]
                    cur_best_h[v_i] = half_val
                    cur_best_m[v_i] = vm_k[pos]
                    cur_best_cmask[v_i] = cm_k[pos]

    if leaf_alt:
        mu_o = mu_w[of_cand]
        par_tog = (
            (mu_o ^ (mu_o >> np.uint32(8)) ^ (mu_o >> np.uint32(16)) ^ (mu_o >> np.uint32(24)))
            & np.uint32(0xFF)
        ).astype(np.uint8)
        ok_alt = np.nonzero((par_tog != 0) & (par_tog != 255))[0]
        if len(ok_alt) > 0:
            oa = of_cand[ok_alt]
            du2_a = du2[:, surv[oa]]
            u8_a = u8[surv[oa]]
            pt_a = par_tog[ok_alt]
            shifts8 = np.arange(8, dtype=np.uint8)[:, None]
            bit_is_1 = ((u8_a[None, :] >> shifts8) & np.uint8(1)) == 1
            cost = np.where(bit_is_1, -2.0 * du2_a, 2.0 * du2_a)
            tog_1 = ((pt_a[None, :] >> shifts8) & np.uint8(1)) == 1
            c1 = np.where(tog_1, cost, np.inf)
            c0 = np.where(~tog_1, cost, np.inf)
            i1 = np.argmin(c1, axis=0)
            i0 = np.argmin(c0, axis=0)
            ar_a = np.arange(len(oa))
            new_corr = corr[surv[oa]] - (c1[i1, ar_a] + c0[i0, ar_a])
            vi_a = vi_w[oa]
            new_corr_f64 = new_corr.astype(np.float64) * (scale_1d[vi_a] if scale_1d is not None else 1.0)
            keep_a = np.nonzero((base_f64[vi_a] - new_corr_f64) < (cur_best_d2[vi_a] + cush[vi_a]))[0]
            if len(keep_a) > 0:
                oa2 = oa[keep_a]
                vi_k = vi_w[oa2]
                vm_k = vm_w[oa2]
                u8_new = (
                    u8_a[keep_a].astype(np.uint32)
                    ^ (np.uint32(1) << i1[keep_a].astype(np.uint32))
                    ^ (np.uint32(1) << i0[keep_a].astype(np.uint32))
                )
                vm8_k = rm13_mask[vid2_f[surv[oa2]]].astype(np.uint32)
                vm16_k = rm14_mask[vid1_f[surv[oa2]]]
                cL_k = u8_new | ((u8_new ^ vm8_k) << np.uint32(8))
                cm_k = cL_k | ((cL_k ^ vm16_k) << np.uint32(16))
                bm_k = cm_k ^ u_masks[vm_k]
                b_bits = _u32_masks_to_bits_u8(bm_k).astype(np.int64)
                z_sel = np.where(b_bits == 1, z1_i[vi_k], z0_i[vi_k])
                diff_ex = y_half[vi_k] - _half_coords_f64(b_bits, z_sel, z_coords)
                d2_ex = np.sum(diff_ex * diff_ex, axis=1)
                imp = d2_ex < cur_best_d2[vi_k]
                if np.any(imp):
                    for pos in np.nonzero(imp)[0]:
                        v_i = int(vi_k[pos])
                        d2_v = float(d2_ex[pos])
                        if d2_v < float(cur_best_d2[v_i]):
                            cur_best_d2[v_i] = d2_v
                            cur_best_z[v_i] = z_sel[pos]
                            cur_best_h[v_i] = half_val
                            cur_best_m[v_i] = vm_k[pos]
                            cur_best_cmask[v_i] = cm_k[pos]


def _l0_half_lb_both(
    yb: np.ndarray,
    z_max: int | None,
    z_coords: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact unconstrained ``L_0`` lower bounds ``sum_j min(e0_j, e1_j)`` for both halves ``h in {0, 1}``."""
    yb1 = yb - 1.0
    if z_coords is not None:
        g_all = np.concatenate([z_coords, 2.0 + z_coords])
        l0_0 = np.sum(np.min((yb[:, :, None] - g_all[None, None, :]) ** 2, axis=2), axis=1)
        l0_1 = np.sum(np.min((yb1[:, :, None] - g_all[None, None, :]) ** 2, axis=2), axis=1)
        return l0_0, l0_1
    if z_max is None:
        d0 = yb - 2.0 * np.rint(0.5 * yb)
        d1 = yb1 - 2.0 * np.rint(0.5 * yb1)
    else:
        hi_e = float(2 * z_max + 1)
        d0 = yb - 2.0 * np.clip(np.rint(0.5 * yb), 0.0, hi_e)
        d1 = yb1 - 2.0 * np.clip(np.rint(0.5 * yb1), 0.0, hi_e)
    return np.sum(d0 * d0, axis=1), np.sum(d1 * d1, axis=1)


def _seed_plotkin_cosets_1x1(
    prep: tuple[np.ndarray, ...],
    l1_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    *,
    half_val: int,
    k_level: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    k_seed: int = 32,
    prune_by_best: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-Python-loop vectorized ``L1=1, L2=1`` Plotkin warmup across up to ``k_seed`` cosets.

    When ``k_seed >= 2^k`` and ``prune_by_best=False``, runs on the contiguous ``(16, B * 2^k)``
    layout with zero gather overhead and finds the true global optimum for >91% of vectors.
    When ``prune_by_best=True`` (secondary half), skips all vectors whose exact ``m_base + max(af_0)``
    upper bound already loses to ``cur_best_d2``.
    """
    (
        y_half,
        z0_i,
        z1_i,
        _e0,
        _e1,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        _diff_f64,
        d_lo,
        sum_abs_diff,
        z_coords,
    ) = prep
    _xd, dL, dR, fv, abs_fv, m_base, scale_1d = l1_data
    alg = _get_algebra_tables()
    b_dim = y_half.shape[0]
    m_cnt = 1 << k_level
    bm_cnt = b_dim * m_cnt
    _, u_masks, _, p_bits = l5_coset_table(k_level)
    ar_bm = np.arange(bm_cnt)

    k1_0 = _top1_16_u8(abs_fv)
    fv_0 = fv[k1_0, ar_bm]
    af_0 = abs_fv[k1_0, ar_bm].reshape(b_dim, m_cnt)

    ks = min(k_seed, m_cnt)
    if prune_by_best:
        cush_all = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
        thresh_f64 = base_f64 - cur_best_d2 - cush_all
        thresh_b = (
            (thresh_f64 / scale_1d).astype(np.float32)
            if scale_1d is not None
            else thresh_f64.astype(np.float32)
        )
        need_af = thresh_b - m_base
        active_v: np.ndarray | None = np.nonzero(np.max(af_0, axis=1) > need_af)[0]
        if len(active_v) == 0:
            return k1_0, fv_0, af_0
    else:
        active_v = None

    if active_v is None and ks == m_cnt:
        v_idx = np.arange(b_dim, dtype=np.intp)
        n_act = b_dim
        top_m: np.ndarray | None = None
        vid1 = (k1_0 << np.uint8(1)) | (fv_0 < 0.0).astype(np.uint8)
        du = _fold_l1_xor(dL, dR, vid1)
        n_cols = bm_cnt
    else:
        v_idx = np.arange(b_dim, dtype=np.intp) if active_v is None else active_v
        n_act = len(v_idx)
        af_act = af_0 if active_v is None else af_0[active_v]
        if ks == m_cnt:
            top_m = np.broadcast_to(np.arange(m_cnt, dtype=np.intp)[None, :], (n_act, m_cnt))
        else:
            top_m = np.argpartition(af_act, -ks, axis=1)[:, -ks:]
        sbm = (v_idx[:, None] * m_cnt + top_m).reshape(-1)
        vid1 = (k1_0[sbm] << np.uint8(1)) | (fv_0[sbm] < 0.0).astype(np.uint8)
        du = _fold_l1_xor(dL[:, sbm], dR[:, sbm], vid1)
        n_cols = len(sbm)

    duL = du[:8]
    duR = du[8:]

    # Level 2 (L2 = 1)
    dv2 = _minsum_f32(duL, duR)
    fv2 = alg["h8_f32"] @ dv2
    k2 = _top1_8_u8(np.abs(fv2))
    fv2_sel = fv2[k2, np.arange(n_cols)]
    vid2 = (k2 << np.uint8(1)) | (fv2_sel < 0.0).astype(np.uint8)
    du2 = _fold_l2_xor(duL, duR, vid2)

    # Exact RM(2,3) even-parity 8-bit leaf
    a0, a1, a2, a3, a4, a5, a6, a7 = np.abs(du2)
    corr = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7
    b0, b1, b2, b3, b4, b5, b6, b7 = du2 < 0.0
    odd = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7
    u8 = (
        b0.astype(np.uint8)
        | (b1.astype(np.uint8) << np.uint8(1))
        | (b2.astype(np.uint8) << np.uint8(2))
        | (b3.astype(np.uint8) << np.uint8(3))
        | (b4.astype(np.uint8) << np.uint8(4))
        | (b5.astype(np.uint8) << np.uint8(5))
        | (b6.astype(np.uint8) << np.uint8(6))
        | (b7.astype(np.uint8) << np.uint8(7))
    )
    c01 = a1 < a0
    m01 = np.where(c01, a1, a0)
    i01 = np.where(c01, np.uint8(2), np.uint8(1))
    c23 = a3 < a2
    m23 = np.where(c23, a3, a2)
    i23 = np.where(c23, np.uint8(8), np.uint8(4))
    c45 = a5 < a4
    m45 = np.where(c45, a5, a4)
    i45 = np.where(c45, np.uint8(32), np.uint8(16))
    c67 = a7 < a6
    m67 = np.where(c67, a7, a6)
    i67 = np.where(c67, np.uint8(128), np.uint8(64))
    c03 = m23 < m01
    m03 = np.where(c03, m23, m01)
    i03 = np.where(c03, i23, i01)
    c47 = m67 < m45
    m47 = np.where(c47, m67, m45)
    i47 = np.where(c47, i67, i45)
    c07 = m47 < m03
    min_a = np.where(c07, m47, m03)
    min_bit = np.where(c07, i47, i03)
    corr_bm = np.where(odd, corr - 2.0 * min_a, corr).reshape(n_act, ks)
    u8_32 = np.where(odd, u8 ^ min_bit, u8).astype(np.uint32)

    vm8 = alg["rm13_mask"][vid2].astype(np.uint32)
    vm16 = alg["rm14_mask_inter"][vid1]
    c_l = u8_32 | ((u8_32 ^ vm8) << np.uint32(8))
    c_mask = (c_l | ((c_l ^ vm16) << np.uint32(16))).reshape(n_act, ks)

    if top_m is None:
        um = u_masks[None, :]
        pb_m = p_bits[None, :]
    else:
        um = u_masks[top_m]
        pb_m = p_bits[top_m]
    dp_a = dp_mask[v_idx][:, None]
    mu = dp_a ^ um
    pi_m = (p0_par[v_idx][:, None] ^ pb_m ^ _bitmask_parity_u32(um & dp_a)).astype(np.uint8)
    nf = pi_m ^ _bitmask_parity_u32(c_mask & mu)

    base_a = base_f64[v_idx]
    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff[v_idx] + 1e-11 * np.abs(base_a))
    sc_a = scale_1d[v_idx] if scale_1d is not None else None
    row_idx = np.arange(n_act)

    # Best zero-flip coset per active vector
    corr_zf = np.where(nf == 0, corr_bm, -np.inf)
    j_zf = np.argmax(corr_zf, axis=1)
    best_c_zf = corr_zf[row_idx, j_zf].astype(np.float64)
    if sc_a is not None:
        best_c_zf = best_c_zf * sc_a
    imp_zf = (base_a - best_c_zf) < (cur_best_d2[v_idx] + cush)
    if np.any(imp_zf):
        ri = np.nonzero(imp_zf)[0]
        vi = v_idx[ri]
        jj = j_zf[ri]
        mm = (jj if top_m is None else top_m[ri, jj]).astype(np.uint8)
        cm = c_mask[ri, jj]
        bm = cm ^ u_masks[mm]
        b_bits = _u32_masks_to_bits_u8(bm).astype(np.int64)
        z_sel = np.where(b_bits == 1, z1_i[vi], z0_i[vi])
        diff_ex = y_half[vi] - _half_coords_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(diff_ex * diff_ex, axis=1)
        better = d2_ex < cur_best_d2[vi]
        if np.any(better):
            bi = vi[better]
            cur_best_d2[bi] = d2_ex[better]
            cur_best_z[bi] = z_sel[better]
            cur_best_h[bi] = half_val
            cur_best_m[bi] = mm[better]
            cur_best_cmask[bi] = cm[better]

    # Best one-flip coset per active vector if its lower bound beats cur_best_d2
    corr_of = np.where(nf == 1, corr_bm, -np.inf)
    j_of = np.argmax(corr_of, axis=1)
    best_c_of = corr_of[row_idx, j_of].astype(np.float64)
    if sc_a is not None:
        best_c_of = best_c_of * sc_a
    need_of = (base_a - best_c_of + d_lo[v_idx]) < (cur_best_d2[v_idx] + cush)
    if np.any(need_of):
        ri = np.nonzero(need_of)[0]
        vi = v_idx[ri]
        jj = j_of[ri]
        mm = (jj if top_m is None else top_m[ri, jj]).astype(np.uint8)
        cm = c_mask[ri, jj]
        bm = cm ^ u_masks[mm]
        b_bits = _u32_masks_to_bits_u8(bm).astype(np.int64)
        d_sel = np.where(b_bits == 1, d1[vi], d0[vi])
        s_sel = np.where(b_bits == 1, step1[vi], step0[vi])
        fidx = np.argmin(d_sel, axis=1)
        z_sel = np.where(b_bits == 1, z1_i[vi], z0_i[vi]).copy()
        ar_v = np.arange(len(vi))
        z_sel[ar_v, fidx] += s_sel[ar_v, fidx]
        diff_ex = y_half[vi] - _half_coords_f64(b_bits, z_sel, z_coords)
        d2_ex = np.sum(diff_ex * diff_ex, axis=1)
        better = d2_ex < cur_best_d2[vi]
        if np.any(better):
            bi = vi[better]
            cur_best_d2[bi] = d2_ex[better]
            cur_best_z[bi] = z_sel[better]
            cur_best_h[bi] = half_val
            cur_best_m[bi] = mm[better]
            cur_best_cmask[bi] = cm[better]

    return k1_0, fv_0, af_0


def _plotkin2_cascade_half(
    prep: tuple[np.ndarray, ...],
    l1_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None],
    k1_seed_info: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    half_val: int,
    k_level: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
) -> None:
    """Lossless exact-bound-pruned cascading ``B2_4x2`` (``L1=4, L2=2``) pass across all ``2^k`` cosets."""
    _xd, dL, dR, fv, abs_fv, m_base, scale_1d = l1_data
    k1_0, fv_0, af_0 = k1_seed_info
    base_f64 = prep[11]
    sum_abs_diff = prep[14]
    m_cnt = 1 << k_level

    cush = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
    thresh_f64 = base_f64 - cur_best_d2 - cush
    thresh_b = (
        (thresh_f64 / scale_1d).astype(np.float32)
        if scale_1d is not None
        else thresh_f64.astype(np.float32)
    )
    need_af = thresh_b - m_base

    # Rank-0 (k1_0 already computed in seed pass)
    pi_cur, pm_cur = np.nonzero(af_0 > need_af[:, None])
    if len(pi_cur) == 0:
        return
    pbm_cur = pi_cur * m_cnt + pm_cur
    k_cur = k1_0[pbm_cur]
    fv_cur = fv_0[pbm_cur]

    vi_parts = [pi_cur]
    vm_parts = [pm_cur]
    vid1_parts = [(k_cur << np.uint8(1)) | (fv_cur < 0.0).astype(np.uint8)]

    # Progressive L1=4 cascade: shrink active coset columns as |fv| descends below need_af
    abs_cur = abs_fv[:, pbm_cur]
    fv_mat = fv[:, pbm_cur]
    need_cur = need_af[pi_cur]
    for _rank in range(1, 4):
        ar_c = np.arange(len(pi_cur))
        abs_cur[k_cur, ar_c] = -1.0
        k_next = _top1_16_u8(abs_cur)
        af_next = abs_cur[k_next, ar_c]
        keep = np.nonzero(af_next > need_cur)[0]
        if len(keep) == 0:
            break
        pi_cur = pi_cur[keep]
        pm_cur = pm_cur[keep]
        k_cur = k_next[keep]
        abs_cur = abs_cur[:, keep]
        fv_mat = fv_mat[:, keep]
        need_cur = need_cur[keep]
        fv_next = fv_mat[k_cur, np.arange(len(keep))]
        vi_parts.append(pi_cur)
        vm_parts.append(pm_cur)
        vid1_parts.append((k_cur << np.uint8(1)) | (fv_next < 0.0).astype(np.uint8))

    _eval_plotkin_branches(
        prep,
        half_val=half_val,
        k_level=k_level,
        vi=np.concatenate(vi_parts),
        vm=np.concatenate(vm_parts),
        vid1=np.concatenate(vid1_parts),
        dL=dL,
        dR=dR,
        scale_1d=scale_1d,
        l2_width=2,
        cur_best_d2=cur_best_d2,
        cur_best_z=cur_best_z,
        cur_best_h=cur_best_h,
        cur_best_m=cur_best_m,
        cur_best_cmask=cur_best_cmask,
        leaf_alt=True,
    )


def _exact_qfht_half_certify(
    prep: tuple[np.ndarray, ...],
    *,
    half_val: int,
    k_level: int,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_h: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_cmask: np.ndarray,
    xd_f32: np.ndarray | None = None,
    af_0: np.ndarray | None = None,
    m_base: np.ndarray | None = None,
    scale_1d: np.ndarray | None = None,
) -> None:
    """100%-certified exact CVP via decoupled 8x8 quarter-FHT ``RM(2,5)`` for one half ``h in {0, 1}``."""
    (
        y_half,
        z0_i,
        z1_i,
        _e0,
        _e1,
        d0,
        d1,
        step0,
        step1,
        dp_mask,
        p0_par,
        base_f64,
        diff_f64,
        d_lo,
        sum_abs_diff,
        z_coords,
    ) = prep

    alg = _get_algebra_tables()
    b_dim = y_half.shape[0]
    m_cnt = 1 << k_level
    bm_cnt = b_dim * m_cnt
    _, u_masks, _, p_bits = l5_coset_table(k_level)
    perm8 = alg["perm8"]

    # Automatic float64 screening guard when sum(|diff|) > 1e15 prevents float32 overflow/precision loss
    use_f64 = bool(np.max(sum_abs_diff) > 1e15)
    if use_f64:
        diff_t = np.ascontiguousarray(diff_f64.T, dtype=np.float64)
        u_sgn_t = alg["u_sgn_t_f64"][:, :m_cnt]
        xd_4 = (diff_t[:, :, None] * u_sgn_t[:, None, :]).reshape(4, 8, bm_cnt)
        x_in = xd_4.transpose(1, 0, 2).reshape(8, 4 * bm_cnt)
        a_mat = (alg["t_soa_f64"] @ x_in).reshape(8, 8, 4, bm_cnt)
        abs_a = np.abs(a_mat)
        cush_screen = np.maximum(1e-9, 1e-11 * (sum_abs_diff + np.abs(base_f64)))
        thresh_scr = base_f64 - cur_best_d2 - cush_screen

        m4 = np.maximum(abs_a[0:4], abs_a[4:8])
        np.maximum(m4[0:2], m4[2:4], out=m4[0:2])
        np.maximum(m4[0], m4[1], out=m4[0])
        m1 = m4[0]
        qt_ub = (m1[:, 0] + m1[:, 1] + m1[:, 2] + m1[:, 3]).reshape(8, b_dim, m_cnt)
        sqt, si, sm = np.nonzero(qt_ub > thresh_scr[None, :, None])
        if len(si) == 0:
            return
        sk_col = si * m_cnt + sm
    else:
        cush_screen = np.maximum(1e-4, 2e-5 * sum_abs_diff + 1e-11 * np.abs(base_f64))
        thresh_scr = (base_f64 - cur_best_d2 - cush_screen).astype(np.float32)

        # Exact Level-0 Plotkin coset pre-filter: m_base + max_k |fv_k| >= max_{c in RM(2,5)} <c, x>.
        # Prunes ~70-85% of (i, m) coset pairs before the (64, 8) @ (8, 4*K) quarter-FHT GEMM!
        if xd_f32 is not None and af_0 is not None and m_base is not None and scale_1d is None:
            surv_i, surv_m = np.nonzero((m_base[:, None] + af_0) > thresh_scr[:, None])
            k0 = len(surv_i)
            if k0 == 0:
                return
            sbm0 = surv_i * m_cnt + surv_m
            xd_4 = xd_f32[:, sbm0].reshape(4, 8, k0)
            x_in = xd_4.transpose(1, 0, 2).reshape(8, 4 * k0)
            a_mat = (alg["t_soa_f32"] @ x_in).reshape(8, 8, 4, k0)
            np.abs(a_mat, out=a_mat)
            abs_a = a_mat

            m4 = np.maximum(abs_a[0:4], abs_a[4:8])
            np.maximum(m4[0:2], m4[2:4], out=m4[0:2])
            np.maximum(m4[0], m4[1], out=m4[0])
            m1 = m4[0]
            qt_ub = m1[:, 0] + m1[:, 1] + m1[:, 2] + m1[:, 3]
            sqt, sk_col = np.nonzero(qt_ub > thresh_scr[surv_i][None, :])
            if len(sk_col) == 0:
                return
            si = surv_i[sk_col]
            sm = surv_m[sk_col]
        else:
            if xd_f32 is None:
                diff_t = np.ascontiguousarray(diff_f64.T, dtype=np.float32)
                u_sgn_t = alg["u_sgn_t_f32"][:, :m_cnt]
                xd_4 = (diff_t[:, :, None] * u_sgn_t[:, None, :]).reshape(4, 8, bm_cnt)
            else:
                xd_4 = xd_f32.reshape(4, 8, bm_cnt)
            x_in = xd_4.transpose(1, 0, 2).reshape(8, 4 * bm_cnt)
            a_mat = (alg["t_soa_f32"] @ x_in).reshape(8, 8, 4, bm_cnt)
            np.abs(a_mat, out=a_mat)
            abs_a = a_mat

            m4 = np.maximum(abs_a[0:4], abs_a[4:8])
            np.maximum(m4[0:2], m4[2:4], out=m4[0:2])
            np.maximum(m4[0], m4[1], out=m4[0])
            m1 = m4[0]
            qt_ub = (m1[:, 0] + m1[:, 1] + m1[:, 2] + m1[:, 3]).reshape(8, b_dim, m_cnt)
            sqt, si, sm = np.nonzero(qt_ub > thresh_scr[None, :, None])
            if len(si) == 0:
                return
            sk_col = si * m_cnt + sm

    # Level-2 exact qx XOR-permutation bound on surviving (qt, i, m) triplets
    ab0 = abs_a[:, sqt, 0, sk_col].T
    ab1 = abs_a[:, sqt, 1, sk_col].T
    ab2 = abs_a[:, sqt, 2, sk_col].T
    ab3 = abs_a[:, sqt, 3, sk_col].T
    l_ub = np.max(ab0[:, None, :] + ab1[:, perm8], axis=-1)
    r_ub = np.max(ab2[:, None, :] + ab3[:, perm8], axis=-1)
    hit_s, hit_qx = np.nonzero((l_ub + r_ub) > thresh_scr[si, None])
    if len(hit_s) == 0:
        return

    vi = si[hit_s]
    vm = sm[hit_s]
    vqt = sqt[hit_s]
    vqx = hit_qx
    k_cnt = len(vi)

    # Exact float64 FL (K, 16) and FR (K, 16) for surviving blocks
    if use_f64:
        kbm = vi * m_cnt + vm
        a0 = a_mat[:, vqt, 0, kbm].T
        a1 = a_mat[:, vqt, 1, kbm].T
        a2 = a_mat[:, vqt, 2, kbm].T
        a3 = a_mat[:, vqt, 3, kbm].T
    else:
        xd_k = (diff_f64[vi] * alg["u_sgn_f64"][vm]).reshape(k_cnt, 4, 8)
        sgn_qt_k = alg["q_top_sgn8_f64"][vqt]
        a_k = (xd_k * sgn_qt_k[:, None, :]) @ alg["h8_f64"]
        a0, a1, a2, a3 = a_k[:, 0], a_k[:, 1], a_k[:, 2], a_k[:, 3]

    perm_k = perm8[vqx]
    ar_k = np.arange(k_cnt)[:, None]
    a1p = a1[ar_k, perm_k]
    a3p = a3[ar_k, perm_k]
    fl_mat = np.concatenate([a0 + a1p, a0 - a1p], axis=-1)
    fr_mat = np.concatenate([a2 + a3p, a2 - a3p], axis=-1)
    v_l = np.concatenate([fl_mat, -fl_mat], axis=-1)
    v_r = np.concatenate([fr_mat, -fr_mat], axis=-1)

    # Exact D_32 parity linearity: need_flip(c, m) = pi_mq ^ pL(cL) ^ pR(cR)
    um_k = u_masks[vm]
    dp_k = dp_mask[vi]
    mu_k = dp_k ^ um_k
    pi_m_k = (p0_par[vi] ^ p_bits[vm] ^ _bitmask_parity_u32(um_k & dp_k)).astype(np.uint8)
    mu_l = mu_k & np.uint32(0xFFFF)
    mu_r = (mu_k >> np.uint32(16)) & np.uint32(0xFFFF)
    q_base16_k = alg["q_base16"][vqt, vqx]
    pi_mq = (pi_m_k ^ _bitmask_parity_u32(q_base16_k & (mu_l ^ mu_r))).astype(np.uint8)

    lo_lut = alg["mu_lo8_to_lam5"]
    hi_lut = alg["mu_hi8_to_lam5"]
    lam_l5 = lo_lut[mu_l & np.uint32(0xFF)] ^ hi_lut[(mu_l >> np.uint32(8)) & np.uint32(0xFF)]
    lam_r5 = lo_lut[mu_r & np.uint32(0xFF)] ^ hi_lut[(mu_r >> np.uint32(8)) & np.uint32(0xFF)]
    par_lut = alg["rm14_par_lut"]
    p_l = par_lut[lam_l5]
    p_r = par_lut[lam_r5]

    ar_k1 = np.arange(k_cnt)
    vl0 = np.where(p_l == 0, v_l, -np.inf)
    vl1 = np.where(p_l == 1, v_l, -np.inf)
    il0 = np.argmax(vl0, axis=-1)
    il1 = np.argmax(vl1, axis=-1)
    bl0 = vl0[ar_k1, il0]
    bl1 = vl1[ar_k1, il1]

    vr0 = np.where(p_r == 0, v_r, -np.inf)
    vr1 = np.where(p_r == 1, v_r, -np.inf)
    ir0 = np.argmax(vr0, axis=-1)
    ir1 = np.argmax(vr1, axis=-1)
    br0 = vr0[ar_k1, ir0]
    br1 = vr1[ar_k1, ir1]

    base_k = base_f64[vi]
    eps_f64_k = np.maximum(1e-7, 1e-11 * (np.abs(base_k) + sum_abs_diff[vi]))
    rm14_c = alg["rm14_mask_contig"]

    # 1. Exact ZERO-FLIP candidates (pL ^ pR == pi_mq)
    zf0_sc = base_k - (bl0 + np.where(pi_mq == 1, br1, br0))
    zf1_sc = base_k - (bl1 + np.where(pi_mq == 1, br0, br1))
    for zf_sc, il_use, ir_use in (
        (zf0_sc, il0, np.where(pi_mq == 1, ir1, ir0)),
        (zf1_sc, il1, np.where(pi_mq == 1, ir0, ir1)),
    ):
        cand_idx = np.nonzero(zf_sc < cur_best_d2[vi] + eps_f64_k)[0]
        if len(cand_idx) > 0:
            v_c = vi[cand_idx]
            m_c = vm[cand_idx]
            qb_c = q_base16_k[cand_idx]
            c_l = qb_c ^ rm14_c[il_use[cand_idx]]
            c_r = qb_c ^ rm14_c[ir_use[cand_idx]]
            cm_c = c_l | (c_r << np.uint32(16))
            bm_c = cm_c ^ um_k[cand_idx]
            b_bits = _u32_masks_to_bits_u8(bm_c).astype(np.int64)
            z_sel = np.where(b_bits == 1, z1_i[v_c], z0_i[v_c])
            diff_ex = y_half[v_c] - _half_coords_f64(b_bits, z_sel, z_coords)
            d2_ex = np.sum(diff_ex * diff_ex, axis=1)
            imp = d2_ex < cur_best_d2[v_c]
            if np.any(imp):
                for pos in np.nonzero(imp)[0]:
                    v_i = int(v_c[pos])
                    d2_v = float(d2_ex[pos])
                    if d2_v < float(cur_best_d2[v_i]):
                        cur_best_d2[v_i] = d2_v
                        cur_best_z[v_i] = z_sel[pos]
                        cur_best_h[v_i] = half_val
                        cur_best_m[v_i] = m_c[pos]
                        cur_best_cmask[v_i] = cm_c[pos]

    # 2. Exact ONE-FLIP certified check (only blocks where base - one_ub + d_lo < cur_best_d2 + eps)
    one_ub = np.maximum(
        bl0 + np.where(pi_mq == 1, br0, br1),
        bl1 + np.where(pi_mq == 1, br1, br0),
    )
    d_lo_k = d_lo[vi]
    need_1f = np.nonzero((base_k - one_ub + d_lo_k) < (cur_best_d2[vi] + eps_f64_k))[0]
    if len(need_1f) == 0:
        return

    v_1 = vi[need_1f]
    m_1 = vm[need_1f]
    qb_1 = q_base16_k[need_1f]
    um_1 = um_k[need_1f]
    pi_1 = pi_mq[need_1f]
    vl_1 = v_l[need_1f]
    vr_1 = v_r[need_1f]
    pl_1 = p_l[need_1f]
    pr_1 = p_r[need_1f]
    base_1 = base_k[need_1f]
    dlo_1 = d_lo_k[need_1f]
    eps_1 = eps_f64_k[need_1f]

    pair_lb = base_1[:, None, None] - (vl_1[:, :, None] + vr_1[:, None, :]) + dlo_1[:, None, None]
    is_1f = (pl_1[:, :, None] ^ pr_1[:, None, :]) != pi_1[:, None, None]
    bt, il_p, ir_p = np.nonzero(is_1f & (pair_lb < (cur_best_d2[v_1, None, None] + eps_1[:, None, None])))
    if len(bt) == 0:
        return

    v_p = v_1[bt]
    m_p = m_1[bt]
    qb_p = qb_1[bt]
    cm_p = (qb_p ^ rm14_c[il_p]) | ((qb_p ^ rm14_c[ir_p]) << np.uint32(16))
    bm_p = cm_p ^ um_1[bt]
    b_bits = _u32_masks_to_bits_u8(bm_p).astype(np.int64)
    d_sel = np.where(b_bits == 1, d1[v_p], d0[v_p])
    s_sel = np.where(b_bits == 1, step1[v_p], step0[v_p])
    fidx = np.argmin(d_sel, axis=1)
    z_sel = np.where(b_bits == 1, z1_i[v_p], z0_i[v_p]).copy()
    ar_p = np.arange(len(bt))
    z_sel[ar_p, fidx] += s_sel[ar_p, fidx]
    diff_ex = y_half[v_p] - _half_coords_f64(b_bits, z_sel, z_coords)
    d2_ex = np.sum(diff_ex * diff_ex, axis=1)
    imp = d2_ex < cur_best_d2[v_p]
    if np.any(imp):
        for pos in np.nonzero(imp)[0]:
            v_i = int(v_p[pos])
            d2_v = float(d2_ex[pos])
            if d2_v < float(cur_best_d2[v_i]):
                cur_best_d2[v_i] = d2_v
                cur_best_z[v_i] = z_sel[pos]
                cur_best_h[v_i] = half_val
                cur_best_m[v_i] = m_p[pos]
                cur_best_cmask[v_i] = cm_p[pos]


def _decode_lk_batch(
    y: np.ndarray,
    *,
    k_level: int,
    z_max: int | None,
    mode: str = "exact",
    batch_size: int | None = None,
    c_z1: float = 8.0,
    c_z2: float = 16.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run ``L_k`` CVP on ``(N, 32)`` inputs in cache-friendly L0-half-ordered batches (zero 65k LUT).

    For ``k_level <= 3`` in ``mode="fast"``, dispatches to the exact 8x8 quarter-FHT decoder
    because small-coset Plotkin list depth leaves ``BW_32`` / low-``k`` deep holes uncovered
    (>0.001 dB loss) while exact 8x8 QFHT already achieves ~70k-90k vecs/s with 0.000 dB loss.
    """
    m_mode = _validate_mode(mode)
    use_exact = (m_mode == "exact") or (k_level <= 3)
    n_vecs = y.shape[0]
    best_d2 = np.full((n_vecs,), np.inf, dtype=np.float64)
    best_z = np.zeros((n_vecs, L5_DIM), dtype=np.int64)
    best_m = np.zeros((n_vecs,), dtype=np.uint8)
    best_cmask = np.zeros((n_vecs,), dtype=np.uint32)
    best_h = np.zeros((n_vecs,), dtype=np.uint8)

    if n_vecs == 0:
        return best_d2, best_z, best_h, best_m, np.zeros((0,), dtype=np.uint16)

    m_cnt = 1 << k_level
    if batch_size is None:
        if not use_exact:
            batch_size = min(2048, max(512, 16384 // m_cnt))
        else:
            batch_size = min(2048, max(256, 8192 // m_cnt))
    z_coords = _warped_z_coords_f64(z_max, c_z1, c_z2)
    ks_sec = 16 if use_exact else 8

    for start in range(0, n_vecs, batch_size):
        end = min(start + batch_size, n_vecs)
        yb = y[start:end]
        b_len = yb.shape[0]
        d2_b = best_d2[start:end]
        z_b = best_z[start:end]
        m_b = best_m[start:end]
        cm_b = best_cmask[start:end]
        h_b = best_h[start:end]

        # 1. Exact L0 half ordering: put each vector's lower-L0 half in Pass 1 (wins ~86% of vectors).
        l0_0, l0_1 = _l0_half_lb_both(yb, z_max, z_coords)
        h_pri = (l0_1 < l0_0).astype(np.uint8)
        l0_sec = np.where(h_pri == 0, l0_1, l0_0)
        h_sec = (np.uint8(1) - h_pri).astype(np.uint8)

        # 2. Primary half: contiguous full-coset vectorized 1x1 seed establishes tight d2_b.
        prep_pri = _prep_half(yb - h_pri.astype(np.float64)[:, None], z_max, c_z1=c_z1, c_z2=c_z2)
        l1_pri = _prep_l1_fht(prep_pri, k_level)
        h_tag = np.zeros((b_len,), dtype=np.uint8)
        k1_info_p = _seed_plotkin_cosets_1x1(
            prep_pri,
            l1_pri,
            half_val=1,
            k_level=k_level,
            cur_best_d2=d2_b,
            cur_best_z=z_b,
            cur_best_h=h_tag,
            cur_best_m=m_b,
            cur_best_cmask=cm_b,
            k_seed=m_cnt,
            prune_by_best=False,
        )
        imp_p0 = h_tag == 1
        if np.any(imp_p0):
            h_b[imp_p0] = h_pri[imp_p0]

        # 3. Secondary half: L0-prune (~39% eliminated before _prep_half & _prep_l1_fht), then cross-seed.
        eps_l0 = np.maximum(1e-9, 1e-11 * np.maximum(d2_b, 1.0))
        surv = np.nonzero(l0_sec <= d2_b + eps_l0)[0]
        prep_sec: tuple[np.ndarray, ...] | None = None
        l1_sec: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None
        k1_info_s: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        if len(surv) > 0:
            prep_sec = _prep_half(yb[surv] - h_sec[surv].astype(np.float64)[:, None], z_max, c_z1=c_z1, c_z2=c_z2)
            l1_sec = _prep_l1_fht(prep_sec, k_level)
            d2_s = d2_b[surv].copy()
            z_s = z_b[surv].copy()
            h_s = np.zeros((len(surv),), dtype=np.uint8)
            m_s = m_b[surv].copy()
            cm_s = cm_b[surv].copy()
            k1_info_s = _seed_plotkin_cosets_1x1(
                prep_sec,
                l1_sec,
                half_val=1,
                k_level=k_level,
                cur_best_d2=d2_s,
                cur_best_z=z_s,
                cur_best_h=h_s,
                cur_best_m=m_s,
                cur_best_cmask=cm_s,
                k_seed=ks_sec,
                prune_by_best=True,
            )
            imp_s0 = h_s == 1
            if np.any(imp_s0):
                idx_imp = surv[imp_s0]
                d2_b[idx_imp] = d2_s[imp_s0]
                z_b[idx_imp] = z_s[imp_s0]
                h_b[idx_imp] = h_sec[idx_imp]
                m_b[idx_imp] = m_s[imp_s0]
                cm_b[idx_imp] = cm_s[imp_s0]

        # 4. Certify/refine primary half using cross-half-tightened d2_b.
        h_tag.fill(0)
        if use_exact:
            xd_p = l1_pri[0] if l1_pri[6] is None else None
            _exact_qfht_half_certify(
                prep_pri,
                half_val=1,
                k_level=k_level,
                cur_best_d2=d2_b,
                cur_best_z=z_b,
                cur_best_h=h_tag,
                cur_best_m=m_b,
                cur_best_cmask=cm_b,
                xd_f32=xd_p,
                af_0=k1_info_p[2],
                m_base=l1_pri[5],
                scale_1d=l1_pri[6],
            )
        else:
            _plotkin2_cascade_half(
                prep_pri,
                l1_pri,
                k1_info_p,
                half_val=1,
                k_level=k_level,
                cur_best_d2=d2_b,
                cur_best_z=z_b,
                cur_best_h=h_tag,
                cur_best_m=m_b,
                cur_best_cmask=cm_b,
            )
        imp_p1 = h_tag == 1
        if np.any(imp_p1):
            h_b[imp_p1] = h_pri[imp_p1]

        # 5. Certify/refine surviving secondary half with final tightened d2_b.
        if len(surv) > 0:
            assert prep_sec is not None and l1_sec is not None and k1_info_s is not None
            d2_s = d2_b[surv].copy()
            z_s = z_b[surv].copy()
            h_s = np.zeros((len(surv),), dtype=np.uint8)
            m_s = m_b[surv].copy()
            cm_s = cm_b[surv].copy()
            if use_exact:
                xd_s = l1_sec[0] if l1_sec[6] is None else None
                _exact_qfht_half_certify(
                    prep_sec,
                    half_val=1,
                    k_level=k_level,
                    cur_best_d2=d2_s,
                    cur_best_z=z_s,
                    cur_best_h=h_s,
                    cur_best_m=m_s,
                    cur_best_cmask=cm_s,
                    xd_f32=xd_s,
                    af_0=k1_info_s[2],
                    m_base=l1_sec[5],
                    scale_1d=l1_sec[6],
                )
            else:
                _plotkin2_cascade_half(
                    prep_sec,
                    l1_sec,
                    k1_info_s,
                    half_val=1,
                    k_level=k_level,
                    cur_best_d2=d2_s,
                    cur_best_z=z_s,
                    cur_best_h=h_s,
                    cur_best_m=m_s,
                    cur_best_cmask=cm_s,
                )
            imp_s1 = h_s == 1
            if np.any(imp_s1):
                idx_imp = surv[imp_s1]
                d2_b[idx_imp] = d2_s[imp_s1]
                z_b[idx_imp] = z_s[imp_s1]
                h_b[idx_imp] = h_sec[idx_imp]
                m_b[idx_imp] = m_s[imp_s1]
                cm_b[idx_imp] = cm_s[imp_s1]

    best_a = _c_mask_to_rm_msg(best_cmask)
    return best_d2, best_z, best_h, best_m, best_a


def _reconstruct_int_points(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    *,
    k_level: int,
) -> np.ndarray:
    """Zero-SRAM exact integer lattice reconstruction ``p = h + 2*(c ^ u_m) + 4*z_tilde``."""
    _, u_masks, _, _ = l5_coset_table(k_level)
    c_masks = _rm25_encode_masks_zero_sram(rm_msg)
    b_masks = c_masks ^ u_masks[coset_idx.astype(np.int64)]
    b_bits = _u32_masks_to_bits_u8(b_masks).astype(np.int64)
    return half_bit.astype(np.int64)[..., None] + 2 * b_bits + 4 * z_tilde.astype(np.int64)


def nearest_l5(
    x: np.ndarray,
    *,
    k_level: int = L5_MAX_LEVEL,
    unit_covolume: bool = False,
    mode: str = "exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point in the 32D non-unimodular lattice ``L_k``.

    Parameters
    ----------
    x:
        Array of shape ``(..., 32)``.
    k_level:
        Superlattice tower level ``0..5`` (``0`` = ``L_0`` (scaled ``BW_32``), ``5`` = ``L_5 = L_0 + sum_{j=0}^{4} Z*(2*u_j)``).
    unit_covolume:
        If ``True``, interprets ``x`` and returns ``y`` in unit-covolume (``det = 1``) scaling;
        if ``False`` (default), operates in exact integer scaling ``L_k subset Z^32``
        (``det(L_k) = 2^{48 - k_level}``).
    mode:
        ``"exact"`` (default): 100%-certified exact CVP via decoupled 8x8 quarter-FHT ``RM(2,5)``.
        ``"fast"``: exact-bound-pruned 2-level Plotkin-Dumer ``B2_4x2`` (``L=8``) soft decoder
        with exact ``L_k`` membership & parity.

    Returns
    -------
    ``(y, half_bit, coset_idx, rm_msg)`` with shapes ``(..., 32)``, ``(...)``, ``(...)``, ``(...)``.
    """
    k = _validate_k_level(k_level)
    m_mode = _validate_mode(mode)
    v = np.asarray(x, dtype=np.float64)
    if v.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {v.shape}")
    orig_shape = v.shape
    scale = l5_unit_covolume_scale(k) if unit_covolume else 1.0
    v2 = v.reshape(-1, L5_DIM) / scale

    _, z_tilde, h_bit, m_idx, a_msg = _decode_lk_batch(v2, k_level=k, z_max=None, mode=m_mode)
    p_int = _reconstruct_int_points(z_tilde, h_bit, m_idx, a_msg, k_level=k)
    y = p_int.astype(np.float64) * scale
    return (
        y.reshape(orig_shape),
        h_bit.reshape(orig_shape[:-1]),
        m_idx.reshape(orig_shape[:-1]),
        a_msg.reshape(orig_shape[:-1]),
    )


def nearest_bw32(
    x: np.ndarray,
    *,
    unit_covolume: bool = False,
    mode: str = "exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point in ``BW_32 = L_0`` (returns ``(y, half_bit, rm_msg)``)."""
    y, h_bit, _, a_msg = nearest_l5(x, k_level=0, unit_covolume=unit_covolume, mode=mode)
    return y, h_bit, a_msg


def _nearest_l5_bounded_warped(
    v: np.ndarray,
    *,
    box_bits: int,
    k_level: int = L5_MAX_LEVEL,
    mode: str = "fast",
    c_z1: float = 8.0,
    c_z2: float = 16.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point in symmetric warped-MSB ``L_k`` codebook (used by Arm C ``dual_grid=True``)."""
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    m_mode = _validate_mode(mode)
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    orig_shape = arr.shape
    cz1_eff = float(c_z1) if r >= 4 else 0.0
    cz2_eff = float(c_z2) if r >= 5 else 0.0
    shift_base = -0.5 * (7.0 + cz1_eff + cz2_eff)
    z_max = (1 << (r - 2)) - 1
    v2 = arr.reshape(-1, L5_DIM) - shift_base

    _, z_tilde, h_bit, m_idx, a_msg = _decode_lk_batch(
        v2,
        k_level=k,
        z_max=z_max,
        mode=m_mode,
        c_z1=cz1_eff if r >= 4 else 8.0,
        c_z2=cz2_eff if r >= 5 else 16.0,
    )
    _, u_masks, _, _ = l5_coset_table(k)
    c_masks = _rm25_encode_masks_zero_sram(a_msg)
    b_masks = c_masks ^ u_masks[m_idx.astype(np.int64)]
    b_bits = _u32_masks_to_bits_u8(b_masks).astype(np.float64)
    z0_b = (z_tilde & 1).astype(np.float64)
    z1_b = ((z_tilde >> 1) & 1).astype(np.float64)
    y = shift_base + h_bit.astype(np.float64)[..., None] + 2.0 * b_bits + 4.0 * z0_b
    if r >= 4:
        y = y + cz1_eff * z1_b
    if r >= 5:
        z2_b = ((z_tilde >> 2) & 1).astype(np.float64)
        y = y + cz2_eff * z2_b
    return (
        y.reshape(orig_shape),
        z_tilde.astype(np.uint8).reshape(orig_shape),
        h_bit.reshape(orig_shape[:-1]),
        m_idx.reshape(orig_shape[:-1]),
        a_msg.reshape(orig_shape[:-1]),
    )


def nearest_l5_bounded(
    v: np.ndarray,
    *,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
    symmetric: bool = True,
    mode: str = "exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point in the algebraic bit-packed codebook ``L_k cap [0, 2^R)^32``.

    Codebook points satisfy ``y = (h + 2*(c ^ u_m) + 4*z_tilde) + shift_base`` with
    ``z_tilde in {0, ..., 2^{R-2} - 1}^32`` and exact parity
    ``sum(z_tilde) == p_m ^ parity(c & u_m) (mod 2)``.

    Parameters
    ----------
    mode:
        ``"exact"`` (default): 100%-certified exact CVP via decoupled 8x8 quarter-FHT ``RM(2,5)``.
        ``"fast"``: exact-bound-pruned 2-level Plotkin-Dumer ``B2_4x2`` (``L=8``) soft decoder
        (``<= 0.0001 dB`` SQNR loss at ``k=5``, 100% exact ``L_k`` membership & parity).

    Returns
    -------
    ``(y, z_tilde, half_bit, coset_idx, rm_msg)`` with ``z_tilde`` uint8 in ``0..2^{R-2}-1``.
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    m_mode = _validate_mode(mode)
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    orig_shape = arr.shape
    shift_base = _box_shift_base(r, symmetric)
    z_max = (1 << (r - 2)) - 1
    v2 = arr.reshape(-1, L5_DIM) - shift_base

    _, z_tilde, h_bit, m_idx, a_msg = _decode_lk_batch(v2, k_level=k, z_max=z_max, mode=m_mode)
    p_int = _reconstruct_int_points(z_tilde, h_bit, m_idx, a_msg, k_level=k)
    y = p_int.astype(np.float64) + shift_base
    return (
        y.reshape(orig_shape),
        z_tilde.astype(np.uint8).reshape(orig_shape),
        h_bit.reshape(orig_shape[:-1]),
        m_idx.reshape(orig_shape[:-1]),
        a_msg.reshape(orig_shape[:-1]),
    )


# ---------------------------------------------------------------------------
# 3. Zero-SRAM Exact Algebraic Bit-Packing & Unpacking
# ---------------------------------------------------------------------------


def _rm25_encode_masks_zero_sram(rm_msg: np.ndarray) -> np.ndarray:
    """Zero-65k-LUT Reed-Muller ``RM(2,5)`` encoder via 2x256-entry (2 KB) byte XOR tables."""
    tables = l5_fused_constant_tables()
    rm_lo = tables["rm_lo"]
    rm_hi = tables["rm_hi"]
    a = np.asarray(rm_msg, dtype=np.uint32)
    return rm_lo[a & np.uint32(0xFF)] ^ rm_hi[(a >> np.uint32(8)) & np.uint32(0xFF)]  # type: ignore[index]


def pack_l5_codes(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    *,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
) -> np.ndarray:
    """Losslessly pack bounded ``L_k`` codebook parameters into compact ``uint32`` words.

    Each 32D vector occupies exactly ``B = 32 * box_bits - 48 + k_level`` bits
    (``53 / 85 / 117`` bits for ``L_5``; ``48 / 80 / 112`` bits for ``BW_32``).
    For input shape ``(*prefix, num_vecs, 32)``, packs each row of ``num_vecs`` vectors
    tightly into ``ceil(num_vecs * B / 32)`` ``uint32`` words (zero padding whenever
    ``num_vecs % 32 == 0``, i.e. ``K % 1024 == 0``).
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    z_arr = np.asarray(z_tilde)
    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    if z_arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {z_arr.shape}")
    if z_arr.ndim < 2:
        raise ValueError(f"Expected z_tilde with at least 2 dims (num_vecs, 32), got {z_arr.shape}")
    vec_prefix = z_arr.shape[:-1]
    if h.shape != vec_prefix or m.shape != vec_prefix or a.shape != vec_prefix:
        raise ValueError("Mismatched shapes between z_tilde, half_bit, coset_idx, and rm_msg")

    z_bits = r - 2  # 1, 2, or 3 bits per coordinate
    z_lim = 1 << z_bits
    if not np.issubdtype(z_arr.dtype, np.unsignedinteger) and np.any(z_arr < 0):
        raise ValueError(f"z_tilde values out of range 0..{z_lim - 1} for box_bits={r}")
    if np.any(z_arr >= z_lim):
        raise ValueError(f"z_tilde values out of range 0..{z_lim - 1} for box_bits={r}")
    if np.any(h > np.uint32(1)):
        raise ValueError("half_bit must be in {0, 1}")
    if np.any(m >= np.uint32(1 << k)):
        raise ValueError(f"coset_idx out of range 0..{(1 << k) - 1} for k_level={k}")
    if np.any(a >= np.uint32(65536)):
        raise ValueError("rm_msg out of range 0..65535")

    z_u8 = z_arr.astype(np.uint8, copy=False)

    # Verify exact parity invariant before discarding z_tilde[..., 31] LSB!
    _, u_masks, _, p_bits = l5_coset_table(k)
    c_masks = _rm25_encode_masks_zero_sram(a)
    u_m = u_masks[m]
    t_par = p_bits[m] ^ _bitmask_parity_u32(c_masks & u_m)
    z_lsb_m = _packbits_u32_le(z_u8 & np.uint8(1))
    cur_par = _bitmask_parity_u32(z_lsb_m)
    if not np.all(cur_par == t_par):
        raise ValueError("Non-L_k vector passed to pack_l5_codes (parity mismatch)")

    row_prefix = vec_prefix[:-1]
    num_vecs = vec_prefix[-1]
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    bits_per_vec = l5_bits_per_vector(box_bits=r, k_level=k)
    num_words = (num_vecs * bits_per_vec + 31) // 32
    if num_vecs == 0 or n_rows == 0:
        return np.zeros((*row_prefix, num_words), dtype=np.uint32)

    z2 = z_u8.reshape(n_rows, num_vecs, L5_DIM)
    h2 = h.reshape(n_rows, num_vecs).astype(np.uint64)
    m2 = m.reshape(n_rows, num_vecs).astype(np.uint64)
    a2 = a.reshape(n_rows, num_vecs).astype(np.uint64)

    # Vectorized per-vector bit payload assembly into (lo64: bits 0..63, hi64: bits 64..127).
    lo = (
        (h2 & np.uint64(1))
        | ((m2 & np.uint64((1 << k) - 1)) << np.uint64(1))
        | ((a2 & np.uint64(0xFFFF)) << np.uint64(1 + k))
    )
    hi = np.zeros((n_rows, num_vecs), dtype=np.uint64)
    z_start = 17 + k  # in [17..22]

    if z_bits == 1:
        z31 = (z_lsb_m.reshape(n_rows, num_vecs) & np.uint32(0x7FFFFFFF)).astype(np.uint64)
        lo |= z31 << np.uint64(z_start)
    elif z_bits == 2:
        zb = np.empty((n_rows, num_vecs, 31, 2), dtype=np.uint8)
        z31_u8 = z2[:, :, :31]
        zb[..., 0] = z31_u8 & np.uint8(1)
        zb[..., 1] = z31_u8 & np.uint8(2)
        z62 = np.packbits(zb.reshape(n_rows, num_vecs, 62), axis=-1, bitorder="little").view("<u8")[..., 0]
        lo |= z62 << np.uint64(z_start)
        hi |= z62 >> np.uint64(64 - z_start)
        z31_hi = (z2[:, :, 31] >> np.uint8(1)).astype(np.uint64)
        hi |= z31_hi << np.uint64(z_start + 62 - 64)
    else:  # z_bits == 3
        zb = np.empty((n_rows, num_vecs, 31, 3), dtype=np.uint8)
        z31_u8 = z2[:, :, :31]
        zb[..., 0] = z31_u8 & np.uint8(1)
        zb[..., 1] = z31_u8 & np.uint8(2)
        zb[..., 2] = z31_u8 & np.uint8(4)
        pb = np.packbits(zb.reshape(n_rows, num_vecs, 93), axis=-1, bitorder="little")  # 12 bytes
        z_lo64 = np.ascontiguousarray(pb[..., :8]).view("<u8")[..., 0]
        z_hi32 = np.ascontiguousarray(pb[..., 8:12]).view("<u4")[..., 0].astype(np.uint64)
        lo |= z_lo64 << np.uint64(z_start)
        hi |= (z_lo64 >> np.uint64(64 - z_start)) | (z_hi32 << np.uint64(z_start))
        z31_hi = (z2[:, :, 31] >> np.uint8(1)).astype(np.uint64)
        hi |= z31_hi << np.uint64(z_start + 93 - 64)

    # Zero-collision vectorized word scatter: B >= 48 > 32 guarantees w0[v+1] >= w0[v] + 1,
    # so for each word offset s in 0..4 all destination indices w0 + s are strictly distinct.
    bit_off = np.arange(num_vecs, dtype=np.int64) * bits_per_vec
    w0 = bit_off >> 5
    rem = (bit_off & 31).astype(np.uint64)
    rem_nz = np.where(rem > 0, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0))
    rshift = np.uint64(63) - rem

    s0 = lo << rem
    packed_pad = np.zeros((n_rows, num_words + 4), dtype=np.uint32)
    packed_pad[:, w0] |= (s0 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    packed_pad[:, w0 + 1] |= (s0 >> np.uint64(32)).astype(np.uint32)

    carry_lo = ((lo >> np.uint64(1)) >> rshift) & rem_nz
    s1 = (hi << rem) | carry_lo
    packed_pad[:, w0 + 2] |= (s1 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    if bits_per_vec > 65:
        packed_pad[:, w0 + 3] |= (s1 >> np.uint64(32)).astype(np.uint32)
    if bits_per_vec > 97:
        c4 = (((hi >> np.uint64(1)) >> rshift) & rem_nz).astype(np.uint32)
        packed_pad[:, w0 + 4] |= c4

    return np.ascontiguousarray(packed_pad[:, :num_words]).reshape(*row_prefix, num_words)


def unpack_l5_codes(
    packed: np.ndarray,
    *,
    num_vecs: int,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-SRAM exact inverse of ``pack_l5_codes``.

    Recovers ``(p_int, z_tilde, half_bit, coset_idx, rm_msg)`` using vectorized padded
    word gathers, 2 KB byte-XOR ``RM(2,5)`` encoding, and popcount parity recovery
    (no 65,536-entry codebook lookup table).
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    if num_vecs < 0:
        raise ValueError(f"Expected non-negative num_vecs, got {num_vecs}")
    w = np.asarray(packed, dtype=np.uint32)
    if w.ndim < 1:
        raise ValueError(f"Expected packed with at least 1 dim, got {w.shape}")
    row_prefix = w.shape[:-1]
    num_words = w.shape[-1]
    bits_per_vec = l5_bits_per_vector(box_bits=r, k_level=k)
    exp_words = (num_vecs * bits_per_vec + 31) // 32
    if num_words != exp_words:
        raise ValueError(f"Expected packed last dim {exp_words} for num_vecs={num_vecs}, got {num_words}")

    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    out_vec_shape = (*row_prefix, num_vecs)
    if num_vecs == 0 or n_rows == 0:
        return (
            np.zeros((*out_vec_shape, L5_DIM), dtype=np.int16),
            np.zeros((*out_vec_shape, L5_DIM), dtype=np.uint8),
            np.zeros(out_vec_shape, dtype=np.uint8),
            np.zeros(out_vec_shape, dtype=np.uint8),
            np.zeros(out_vec_shape, dtype=np.uint16),
        )

    w2 = w.reshape(n_rows, num_words)
    w_pad = np.zeros((n_rows, num_words + 4), dtype=np.uint32)
    w_pad[:, :num_words] = w2

    bit_off = np.arange(num_vecs, dtype=np.int64) * bits_per_vec
    w0 = bit_off >> 5
    rem = (bit_off & 31).astype(np.uint64)
    rem_nz = np.where(rem > 0, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0))
    lshift = np.uint64(63) - rem

    q0 = w_pad[:, w0].astype(np.uint64) | (w_pad[:, w0 + 1].astype(np.uint64) << np.uint64(32))
    q1 = w_pad[:, w0 + 2].astype(np.uint64) | (w_pad[:, w0 + 3].astype(np.uint64) << np.uint64(32))
    lo = (q0 >> rem) | (((q1 << np.uint64(1)) << lshift) & rem_nz)
    if bits_per_vec > 64:
        if bits_per_vec > 97:
            u4 = w_pad[:, w0 + 4].astype(np.uint64)
            hi: np.ndarray | None = (q1 >> rem) | (((u4 << np.uint64(1)) << lshift) & rem_nz)
        else:
            hi = q1 >> rem
    else:
        hi = None

    h = (lo & np.uint64(1)).astype(np.uint8)
    m = (
        ((lo >> np.uint64(1)) & np.uint64((1 << k) - 1)).astype(np.uint8)
        if k > 0
        else np.zeros((n_rows, num_vecs), dtype=np.uint8)
    )
    a = ((lo >> np.uint64(1 + k)) & np.uint64(0xFFFF)).astype(np.uint16)

    z_bits = r - 2
    z_start = 17 + k
    z = np.empty((n_rows, num_vecs, L5_DIM), dtype=np.uint8)
    if z_bits == 1:
        z31_u32 = np.ascontiguousarray(((lo >> np.uint64(z_start)) & np.uint64(0x7FFFFFFF)).astype("<u4"))
        z[:, :, :31] = np.unpackbits(z31_u32[..., None].view(np.uint8), axis=-1, bitorder="little")[..., :31]
        par_31 = _bitmask_parity_u32(z31_u32)
        z31_hi: np.ndarray | np.uint8 = np.uint8(0)
    elif z_bits == 2:
        assert hi is not None
        z_u64 = np.ascontiguousarray(((lo >> np.uint64(z_start)) | (hi << np.uint64(64 - z_start))).astype("<u8"))
        bits = np.unpackbits(z_u64[..., None].view(np.uint8), axis=-1, bitorder="little")[..., :62].reshape(
            n_rows, num_vecs, 31, 2
        )
        z[:, :, :31] = bits[..., 0] | (bits[..., 1] << np.uint8(1))
        par_31 = (np.sum(bits[..., 0], axis=-1, dtype=np.uint8) & np.uint8(1)).astype(np.uint8)
        z31_hi = ((hi >> np.uint64(z_start + 62 - 64)) & np.uint64(1)).astype(np.uint8)
    else:  # z_bits == 3
        assert hi is not None
        z_lo64 = np.ascontiguousarray(((lo >> np.uint64(z_start)) | (hi << np.uint64(64 - z_start))).astype("<u8"))
        z_hi32 = np.ascontiguousarray(((hi >> np.uint64(z_start)) & np.uint64(0xFFFFFFFF)).astype("<u4"))
        raw12 = np.empty((n_rows, num_vecs, 12), dtype=np.uint8)
        raw12[..., :8] = z_lo64[..., None].view(np.uint8)
        raw12[..., 8:12] = z_hi32[..., None].view(np.uint8)
        bits = np.unpackbits(raw12, axis=-1, bitorder="little")[..., :93].reshape(n_rows, num_vecs, 31, 3)
        z[:, :, :31] = bits[..., 0] | (bits[..., 1] << np.uint8(1)) | (bits[..., 2] << np.uint8(2))
        par_31 = (np.sum(bits[..., 0], axis=-1, dtype=np.uint8) & np.uint8(1)).astype(np.uint8)
        z31_hi = ((hi >> np.uint64(z_start + 93 - 64)) & np.uint64(3)).astype(np.uint8)

    # Zero-65k-LUT reconstruction of c_mask, u_mask, b_mask, and z_31 LSB parity!
    _, u_masks, _, p_bits = l5_coset_table(k)
    c_masks = _rm25_encode_masks_zero_sram(a)
    u_m = u_masks[m]
    b_masks = c_masks ^ u_m
    t_par = p_bits[m] ^ _bitmask_parity_u32(c_masks & u_m)
    z31_lsb = par_31 ^ t_par
    z[:, :, 31] = ((z31_hi << np.uint8(1)) | z31_lsb).astype(np.uint8)

    b_bits = _u32_masks_to_bits_u8(b_masks)
    p_int = (
        h.astype(np.int16)[:, :, None]
        + (b_bits.astype(np.int16) << np.int16(1))
        + (z.astype(np.int16) << np.int16(2))
    )

    return (
        p_int.reshape(*out_vec_shape, L5_DIM),
        z.reshape(*out_vec_shape, L5_DIM),
        h.reshape(out_vec_shape),
        m.reshape(out_vec_shape),
        a.reshape(out_vec_shape),
    )


# ---------------------------------------------------------------------------
# 4. Orthogonal FWHT-32 / FWHT-64 & Sabin-Gray Gain-Shape Block Codec
# ---------------------------------------------------------------------------


def _get_h32_np() -> np.ndarray:
    global _H32_NP_CACHE
    if _H32_NP_CACHE is None:
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(5):
            h = np.block([[h, h], [h, -h]])
        arr = h * (1.0 / math.sqrt(32.0))
        arr.setflags(write=False)
        _H32_NP_CACHE = arr
    return _H32_NP_CACHE


def _get_h64_np() -> np.ndarray:
    global _H64_NP_CACHE
    if _H64_NP_CACHE is None:
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        arr = h * (1.0 / 8.0)
        arr.setflags(write=False)
        _H64_NP_CACHE = arr
    return _H64_NP_CACHE


def fwht32_np(x: np.ndarray) -> np.ndarray:
    """Orthogonal normalized block-32 Walsh-Hadamard transform (self-inverse)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % 32 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by 32")
    orig_shape = arr.shape
    y = arr.reshape(-1, 32) @ _get_h32_np()
    return y.reshape(orig_shape)


def fwht64_np(x: np.ndarray) -> np.ndarray:
    """Orthogonal normalized block-64 Walsh-Hadamard transform (self-inverse)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1] % 64 != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} must be divisible by 64")
    orig_shape = arr.shape
    y = arr.reshape(-1, 64) @ _get_h64_np()
    return y.reshape(orig_shape)


@dataclass(frozen=True)
class L5QuantizedTensor:
    """Bit-packed ``L_k`` quantized weight tensor with per-group FP16 gains."""

    codes: np.ndarray  # uint32, shape (*prefix, num_words)
    scales: np.ndarray  # float16, shape (*prefix, K // group_size)
    shape: tuple[int, ...]
    box_bits: int = 4
    k_level: int = L5_MAX_LEVEL
    group_size: int = L5_GROUP_SIZE
    symmetric: bool = True
    fwht_block: int = 0  # 0 (none), 32, or 64

    @property
    def num_vecs_per_row(self) -> int:
        return self.shape[-1] // L5_DIM

    @property
    def payload_bpw(self) -> float:
        return l5_bits_per_vector(box_bits=self.box_bits, k_level=self.k_level) / float(L5_DIM)

    @property
    def effective_bpw(self) -> float:
        return l5_effective_bpw(
            box_bits=self.box_bits,
            k_level=self.k_level,
            group_size=self.group_size,
            scale_bits=16,
        )

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes)


@dataclass(frozen=True)
class L5QuantStats:
    """Reconstruction quality and compression metrics for ``L5QuantizedTensor``."""

    sqnr_db: float
    mse: float
    max_abs_err: float
    payload_bpw: float
    effective_bpw: float
    compression_vs_fp16: float


def quantize_l5_block(
    w: np.ndarray,
    *,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
    group_size: int = L5_GROUP_SIZE,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    fwht_block: int = 0,
    mode: str = "exact",
) -> L5QuantizedTensor:
    """Quantize ``(..., K)`` weights into bit-packed algebraic ``L_k`` codes + FP16 group gains.

    For each group of ``group_size`` weights (default 64 = two 32D vectors, matching ``E8`` g64),
    searches the Sabin-Gray radial scaling factor ``alpha`` minimizing reconstruction MSE on the
    bounded ``L_k cap [0, 2^box_bits)^32`` codebook and stores the closed-form optimal
    least-squares FP16 gain ``s = <w, y> / <y, y>``.

    Set ``mode="fast"`` to opt into the exact-bound-pruned 2-level Plotkin-Dumer ``B2_4x2``
    decoder (``<= 0.0001 dB`` SQNR loss vs default ``mode="exact"``).
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    m_mode = _validate_mode(mode)
    if group_size <= 0 or group_size % L5_DIM != 0:
        raise ValueError(f"group_size={group_size} must be a positive multiple of {L5_DIM}")
    if fwht_block not in (0, 32, 64):
        raise ValueError(f"Expected fwht_block in {{0, 32, 64}}, got {fwht_block}")

    w_f64 = np.asarray(w, dtype=np.float64)
    if w_f64.ndim < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_f64.shape}")
    orig_shape = w_f64.shape
    k_dim = orig_shape[-1]
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} must be divisible by group_size={group_size}")
    if fwht_block > 0 and k_dim % fwht_block != 0:
        raise ValueError(f"K={k_dim} must be divisible by fwht_block={fwht_block}")

    if fwht_block == 32:
        w_proc = fwht32_np(w_f64)
    elif fwht_block == 64:
        w_proc = fwht64_np(w_f64)
    else:
        w_proc = w_f64

    vecs_per_group = group_size // L5_DIM
    num_groups = k_dim // group_size
    row_prefix = orig_shape[:-1]
    n_rows = int(math.prod(row_prefix))
    wg = w_proc.reshape(n_rows * num_groups, vecs_per_group, L5_DIM)
    g_tot = wg.shape[0]
    g_rms = np.sqrt(np.mean(wg * wg, axis=(1, 2), keepdims=True)) + 1e-12
    wn = wg / g_rms

    use_gauge_r5 = alpha_grid is None and r == 5 and symmetric
    if use_gauge_r5:
        half_span = -_box_shift_base(r, symmetric)
        g_linf = np.max(np.abs(wn), axis=(1, 2), keepdims=True)
        a_scale = np.where(g_linf > 1e-6, half_span / np.maximum(g_linf, 1e-6), 1.0)
        eff_grid: tuple[float, ...] = DEFAULT_L5_GAUGE_MULTS_R5
    elif alpha_grid is None:
        a_scale = None
        if r == 3:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R3
        elif r == 4:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R4
        else:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R5
    else:
        a_scale = None
        eff_grid = alpha_grid

    best_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_z = np.zeros((g_tot, vecs_per_group, L5_DIM), dtype=np.uint8)
    best_h = np.zeros((g_tot, vecs_per_group), dtype=np.uint8)
    best_m = np.zeros((g_tot, vecs_per_group), dtype=np.uint8)
    best_a = np.zeros((g_tot, vecs_per_group), dtype=np.uint16)
    best_s = np.zeros((g_tot,), dtype=np.float16)

    for alpha in eff_grid:
        scaled = (wn * (a_scale * float(alpha))) if a_scale is not None else (wn * float(alpha))
        y_flat, z_flat, h_flat, m_flat, a_flat = nearest_l5_bounded(
            scaled.reshape(-1, L5_DIM),
            box_bits=r,
            k_level=k,
            symmetric=symmetric,
            mode=m_mode,
        )
        yg = y_flat.reshape(g_tot, vecs_per_group, L5_DIM)
        denom = np.sum(yg * yg, axis=(1, 2))
        s_opt = np.where(
            denom > 1e-12,
            np.sum(wg * yg, axis=(1, 2)) / np.maximum(denom, 1e-12),
            0.0,
        )
        s_f16 = s_opt.astype(np.float16)
        xh = yg * s_f16.astype(np.float64)[:, None, None]
        err = np.sum((wg - xh) ** 2, axis=(1, 2))
        better = err < best_err
        if np.any(better):
            best_err = np.where(better, err, best_err)
            best_z[better] = z_flat.reshape(g_tot, vecs_per_group, L5_DIM)[better]
            best_h[better] = h_flat.reshape(g_tot, vecs_per_group)[better]
            best_m[better] = m_flat.reshape(g_tot, vecs_per_group)[better]
            best_a[better] = a_flat.reshape(g_tot, vecs_per_group)[better]
            best_s[better] = s_f16[better]

    num_vecs = k_dim // L5_DIM
    packed = pack_l5_codes(
        best_z.reshape(*row_prefix, num_vecs, L5_DIM),
        best_h.reshape(*row_prefix, num_vecs),
        best_m.reshape(*row_prefix, num_vecs),
        best_a.reshape(*row_prefix, num_vecs),
        box_bits=r,
        k_level=k,
    )
    scales = best_s.reshape(*row_prefix, num_groups)
    return L5QuantizedTensor(
        codes=packed,
        scales=scales,
        shape=orig_shape,
        box_bits=r,
        k_level=k,
        group_size=group_size,
        symmetric=symmetric,
        fwht_block=fwht_block,
    )


def dequantize_l5_np(qt: L5QuantizedTensor) -> np.ndarray:
    """Exact FP32 reference dequantizer for ``L5QuantizedTensor``."""
    num_vecs = qt.num_vecs_per_row
    p_int, _, _, _, _ = unpack_l5_codes(
        qt.codes,
        num_vecs=num_vecs,
        box_bits=qt.box_bits,
        k_level=qt.k_level,
    )
    shift_base = _box_shift_base(qt.box_bits, qt.symmetric)
    y = p_int.astype(np.float64) + shift_base
    k_dim = qt.shape[-1]
    row_prefix = qt.shape[:-1]
    num_groups = k_dim // qt.group_size
    yg = y.reshape(*row_prefix, num_groups, qt.group_size)
    sc = np.asarray(qt.scales, dtype=np.float16).astype(np.float64)
    w_hat = (yg * sc[..., None]).reshape(qt.shape)
    if qt.fwht_block == 32:
        w_hat = fwht32_np(w_hat)
    elif qt.fwht_block == 64:
        w_hat = fwht64_np(w_hat)
    return w_hat.astype(np.float32)


def l5_quant_stats(ref: np.ndarray, qt: L5QuantizedTensor) -> L5QuantStats:
    """Compute reconstruction SQNR (dB), MSE, max error, and effective bitrate."""
    ref_f64 = np.asarray(ref, dtype=np.float64)
    approx_f64 = dequantize_l5_np(qt).astype(np.float64)
    diff = ref_f64 - approx_f64
    sig = float(np.mean(ref_f64 * ref_f64))
    mse = float(np.mean(diff * diff))
    sqnr_db = 10.0 * math.log10(sig / max(mse, 1e-30))
    eff_bpw = qt.effective_bpw
    return L5QuantStats(
        sqnr_db=sqnr_db,
        mse=mse,
        max_abs_err=float(np.max(np.abs(diff))),
        payload_bpw=qt.payload_bpw,
        effective_bpw=eff_bpw,
        compression_vs_fp16=16.0 / eff_bpw,
    )


# ---------------------------------------------------------------------------
# 5. Bit-Planed Fused-g64 Codec (2.00 / 3.00 / 4.00 bpw) + 6-Bit Sub-Gain
# ---------------------------------------------------------------------------


def l5_fused_constant_tables() -> dict[str, object]:
    """Build and cache compact constant tables for fused-g64 ``L_5`` pack/unpack/Metal kernels.

    Uses only the 16-row ``RM(2,5)`` generator matrix and 32-entry ``eBCH`` coset table
    (never allocates the 65,536-row codebook LUT).
    """
    global _FUSED_CONSTANT_TABLES_CACHE
    if _FUSED_CONSTANT_TABLES_CACHE is not None:
        return _FUSED_CONSTANT_TABLES_CACHE

    g_masks = _rm25_gen_masks_u32()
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

    rm5: list[np.ndarray] = []
    for chunk in range(3):
        tbl = np.zeros((32,), dtype=np.uint32)
        for b in range(32):
            acc = np.uint32(0)
            for bit in range(5):
                if (b >> bit) & 1:
                    acc ^= g_masks[chunk * 5 + bit]
            tbl[b] = acc
        tbl.setflags(write=False)
        rm5.append(tbl)
    rm_g15 = int(g_masks[15])

    _, u_masks, _, p_bits = l5_coset_table(L5_MAX_LEVEL)
    u_tab = np.asarray(u_masks, dtype=np.uint32).copy()
    p_mask = 0
    for m in range(32):
        if int(p_bits[m]) & 1:
            p_mask |= 1 << m

    rm_lo.setflags(write=False)
    rm_hi.setflags(write=False)
    u_tab.setflags(write=False)

    _FUSED_CONSTANT_TABLES_CACHE = {
        "g_masks": g_masks,
        "rm_lo": rm_lo,
        "rm_hi": rm_hi,
        "rm5_0": rm5[0],
        "rm5_1": rm5[1],
        "rm5_2": rm5[2],
        "rm_g15": rm_g15,
        "u_tab": u_tab,
        "p_mask": p_mask,
        "subgain_lut": L5_SUBGAIN_LUT,
    }
    return _FUSED_CONSTANT_TABLES_CACHE


def pack_l5_fused_g64(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    scales: np.ndarray,
    *,
    box_bits: int = 4,
    subgain_q: np.ndarray | None = None,
    dual_grid: bool = False,
    mode_bits: np.ndarray | None = None,
) -> np.ndarray:
    """Pack bounded ``L_5`` vectors + inline FP16 scales + 6-bit sub-gain into fused g64 ``uint32`` words.

    Bit layout per g64 group (two 32D ``L_5`` vectors ``v0``, ``v1`` + inline FP16 scale + 6-bit sub-gain):
      - ``w0``: bits ``[0..30] = z0_lsb_31``, bit ``[31] = h0``
      - ``w1``: bits ``[0..30] = z1_lsb_31``, bit ``[31] = h1``
      - ``w2``: bits ``[0..15] = a0``, bits ``[16..31] = a1``
      - ``w3``: bits ``[0..15] = scale_f16`` (when ``dual_grid=True``: ``[0..14] = positive scale_f16``,
        ``[15] = mode_bit``), ``[16..20] = m0``, ``[21..25] = m1``, ``[26..31] = q & 0x3F``
      - ``box_bits == 3`` (4 words, 128b, 2.000 bpw): ``[w0, w1, w2, w3]``
      - ``box_bits == 4`` (6 words, 192b, 3.000 bpw): ``[w0, w1, w2, w3, z0_msb, z1_msb]``
      - ``box_bits == 5`` (8 words, 256b, 4.000 bpw): ``[w0, w1, w2, w3, z0_mid, z1_mid, z0_msb, z1_msb]``
    """
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid)
    if not dg and mode_bits is not None:
        raise ValueError("mode_bits cannot be supplied when dual_grid=False")
    z = np.asarray(z_tilde, dtype=np.uint32)
    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    sc = np.asarray(scales, dtype=np.float16)

    if z.ndim < 2 or z.shape[-1] != L5_DIM:
        raise ValueError(f"Expected z_tilde shape (*prefix, num_vecs, 32), got {z.shape}")
    prefix = z.shape[:-2]
    num_vecs = z.shape[-2]
    if num_vecs % 2 != 0:
        raise ValueError(f"num_vecs={num_vecs} must be even (2 vectors per g64 group)")
    num_groups = num_vecs // 2
    if h.shape != (*prefix, num_vecs) or m.shape != (*prefix, num_vecs) or a.shape != (*prefix, num_vecs):
        raise ValueError("Mismatched vector metadata shapes")
    if sc.shape != (*prefix, num_groups):
        raise ValueError(f"Expected scales shape {(*prefix, num_groups)}, got {sc.shape}")
    if dg:
        if np.any(sc < np.float16(0.0)):
            raise ValueError("Negative scale passed to pack_l5_fused_g64 with dual_grid=True")
        if mode_bits is None:
            mb_u32 = np.zeros((*prefix, num_groups), dtype=np.uint32)
        else:
            mb_arr = np.asarray(mode_bits, dtype=np.int32)
            if mb_arr.shape != (*prefix, num_groups):
                raise ValueError(f"Expected mode_bits shape {(*prefix, num_groups)}, got {mb_arr.shape}")
            if np.any((mb_arr < 0) | (mb_arr > 1)):
                raise ValueError("mode_bits values must be in {0, 1}")
            mb_u32 = mb_arr.astype(np.uint32)
    else:
        mb_u32 = None

    if subgain_q is None:
        q_u = np.zeros((*prefix, num_groups), dtype=np.uint32)
    else:
        q_i = np.asarray(subgain_q, dtype=np.int32)
        if q_i.shape != (*prefix, num_groups):
            raise ValueError(f"Expected subgain_q shape {(*prefix, num_groups)}, got {q_i.shape}")
        if np.any(q_i < -32) or np.any(q_i > 31):
            raise ValueError("subgain_q out of range [-32, 31]")
        q_u = (q_i & np.int32(0x3F)).astype(np.uint32)

    z_bits = r - 2
    z_lim = 1 << z_bits
    if np.any(z >= np.uint32(z_lim)):
        raise ValueError(f"z_tilde out of range 0..{z_lim - 1} for box_bits={r}")
    if np.any(h > np.uint32(1)) or np.any(m >= np.uint32(32)) or np.any(a >= np.uint32(65536)):
        raise ValueError("Metadata values out of valid range")

    tables = l5_fused_constant_tables()
    rm_lo = tables["rm_lo"]
    rm_hi = tables["rm_hi"]
    u_tab = tables["u_tab"]
    p_mask = np.uint32(tables["p_mask"])

    c_masks = rm_lo[a & np.uint32(0xFF)] ^ rm_hi[(a >> np.uint32(8)) & np.uint32(0xFF)]  # type: ignore[index]
    u_m = u_tab[m]  # type: ignore[index]
    p_m = (p_mask >> m) & np.uint32(1)
    t_par = p_m ^ _bitmask_parity_u32(c_masks & u_m).astype(np.uint32)
    z_u8 = z.astype(np.uint8)
    z_lsb_32 = _packbits_u32_le(z_u8 & np.uint8(1))
    cur_par = _bitmask_parity_u32(z_lsb_32).astype(np.uint32)
    if not np.all(cur_par == t_par):
        raise ValueError("Parity mismatch: non-L_5 vector passed to pack_l5_fused_g64")

    z_g_u8 = z_u8.reshape(*prefix, num_groups, 2, L5_DIM)
    z_lsb_g = z_lsb_32.reshape(*prefix, num_groups, 2)
    h_g = h.reshape(*prefix, num_groups, 2)
    m_g = m.reshape(*prefix, num_groups, 2)
    a_g = a.reshape(*prefix, num_groups, 2)

    z0_lsb_31 = z_lsb_g[..., 0] & np.uint32(0x7FFFFFFF)
    z1_lsb_31 = z_lsb_g[..., 1] & np.uint32(0x7FFFFFFF)

    w0 = z0_lsb_31 | (h_g[..., 0] << np.uint32(31))
    w1 = z1_lsb_31 | (h_g[..., 1] << np.uint32(31))
    w2 = (a_g[..., 0] & np.uint32(0xFFFF)) | ((a_g[..., 1] & np.uint32(0xFFFF)) << np.uint32(16))

    sc_u16 = sc.view(np.uint16).astype(np.uint32)
    if dg:
        assert mb_u32 is not None
        sc_field = (sc_u16 & np.uint32(0x7FFF)) | ((mb_u32 & np.uint32(1)) << np.uint32(15))
    else:
        sc_field = sc_u16
    w3 = (
        sc_field
        | ((m_g[..., 0] & np.uint32(31)) << np.uint32(16))
        | ((m_g[..., 1] & np.uint32(31)) << np.uint32(21))
        | ((q_u & np.uint32(63)) << np.uint32(26))
    )

    if r == 3:
        words = np.stack([w0, w1, w2, w3], axis=-1)
    elif r == 4:
        z_bit1 = _packbits_u32_le(z_g_u8 & np.uint8(2))
        words = np.stack([w0, w1, w2, w3, z_bit1[..., 0], z_bit1[..., 1]], axis=-1)
    else:
        z_bit1 = _packbits_u32_le(z_g_u8 & np.uint8(2))
        z_bit2 = _packbits_u32_le(z_g_u8 & np.uint8(4))
        words = np.stack(
            [w0, w1, w2, w3, z_bit1[..., 0], z_bit1[..., 1], z_bit2[..., 0], z_bit2[..., 1]],
            axis=-1,
        )

    wpg = L5_FUSED_WORDS_PER_G64[r]
    return np.ascontiguousarray(words.reshape(*prefix, num_groups * wpg), dtype=np.uint32)


def extract_l5_dual_grid_modes(
    fused: np.ndarray,
    *,
    box_bits: int = 4,
) -> np.ndarray:
    """Extract per-g64 1-bit dual-grid mode bits ``w3[15]`` (uint8 in ``{0, 1}``)."""
    r = _validate_box_bits(box_bits)
    _validate_dual_grid(r, True)
    w = np.asarray(fused, dtype=np.uint32)
    wpg = L5_FUSED_WORDS_PER_G64[r]
    if w.ndim < 1 or w.shape[-1] % wpg != 0:
        raise ValueError(f"Last dim {w.shape[-1] if w.ndim else 0} not divisible by {wpg} for box_bits={r}")
    prefix = w.shape[:-1]
    num_groups = w.shape[-1] // wpg
    wg = w.reshape(*prefix, num_groups, wpg)
    return ((wg[..., 3] >> np.uint32(15)) & np.uint32(1)).astype(np.uint8)


def unpack_l5_fused_g64(
    fused: np.ndarray,
    *,
    box_bits: int = 4,
    dual_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact algebraic inverse of ``pack_l5_fused_g64``.

    Returns ``(p_int, z_tilde, half_bit, coset_idx, rm_msg, scales_f16, subgain_q)`` where
    ``subgain_q`` is signed ``int8`` in ``[-32, 31]``. When ``dual_grid=True``, ``w3[15]`` is
    unmasked so ``scales_f16`` is the non-negative primary FP16 scale (use
    ``extract_l5_dual_grid_modes`` to read ``w3[15]``).
    """
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid)
    w = np.asarray(fused, dtype=np.uint32)
    wpg = L5_FUSED_WORDS_PER_G64[r]
    if w.ndim < 1 or w.shape[-1] % wpg != 0:
        raise ValueError(f"Last dim {w.shape[-1] if w.ndim else 0} not divisible by {wpg} for box_bits={r}")
    prefix = w.shape[:-1]
    num_groups = w.shape[-1] // wpg
    num_vecs = num_groups * 2
    wg = w.reshape(*prefix, num_groups, wpg)

    w01 = wg[..., 0:2]
    w2 = wg[..., 2]
    w3 = wg[..., 3]

    h_all = ((w01 >> np.uint32(31)) & np.uint32(1)).reshape(*prefix, num_vecs)
    z_lsb_31 = (w01 & np.uint32(0x7FFFFFFF)).reshape(*prefix, num_vecs)

    a_pair = np.empty((*prefix, num_groups, 2), dtype=np.uint32)
    a_pair[..., 0] = w2 & np.uint32(0xFFFF)
    a_pair[..., 1] = (w2 >> np.uint32(16)) & np.uint32(0xFFFF)
    a_flat = a_pair.reshape(*prefix, num_vecs)

    sc_mask = np.uint32(0x7FFF) if dg else np.uint32(0xFFFF)
    sc_f16 = (w3 & sc_mask).astype(np.uint16).view(np.float16)

    m_pair = np.empty((*prefix, num_groups, 2), dtype=np.uint32)
    m_pair[..., 0] = (w3 >> np.uint32(16)) & np.uint32(31)
    m_pair[..., 1] = (w3 >> np.uint32(21)) & np.uint32(31)
    m_flat = m_pair.reshape(*prefix, num_vecs)

    q_u = (w3 >> np.uint32(26)) & np.uint32(63)
    q_signed = np.where(q_u < 32, q_u.astype(np.int32), q_u.astype(np.int32) - 64).astype(np.int8)

    tables = l5_fused_constant_tables()
    rm_lo = tables["rm_lo"]
    rm_hi = tables["rm_hi"]
    u_tab = tables["u_tab"]
    p_mask = np.uint32(tables["p_mask"])

    c_mask = rm_lo[a_flat & np.uint32(0xFF)] ^ rm_hi[(a_flat >> np.uint32(8)) & np.uint32(0xFF)]  # type: ignore[index]
    u_m = u_tab[m_flat]  # type: ignore[index]
    b_mask = c_mask ^ u_m
    t_par = ((p_mask >> m_flat) & np.uint32(1)) ^ _bitmask_parity_u32(c_mask & u_m).astype(np.uint32)
    z31_bit = _bitmask_parity_u32(z_lsb_31).astype(np.uint32) ^ t_par
    z_lsb = z_lsb_31 | (z31_bit << np.uint32(31))

    b_bits = _u32_masks_to_bits_u8(b_mask)
    z_all = _u32_masks_to_bits_u8(z_lsb)
    if r == 4:
        z_msb = wg[..., 4:6].reshape(*prefix, num_vecs)
        z_all |= _u32_masks_to_bits_u8(z_msb) << np.uint8(1)
    elif r == 5:
        z_mid = wg[..., 4:6].reshape(*prefix, num_vecs)
        z_msb = wg[..., 6:8].reshape(*prefix, num_vecs)
        z_all |= (_u32_masks_to_bits_u8(z_mid) << np.uint8(1)) | (_u32_masks_to_bits_u8(z_msb) << np.uint8(2))

    p_all = (
        h_all.astype(np.int16)[..., None]
        + (b_bits.astype(np.int16) << np.int16(1))
        + (z_all.astype(np.int16) << np.int16(2))
    )
    return (
        p_all,
        z_all,
        h_all.astype(np.uint8),
        m_flat.astype(np.uint8),
        a_flat.astype(np.uint16),
        sc_f16,
        q_signed,
    )


def dequantize_l5_fused_g64_np(
    fused: np.ndarray,
    *,
    box_bits: int = 4,
    symmetric: bool = True,
    use_subgain: bool = True,
    fwht_block: int = 0,
    dual_grid: bool = False,
) -> np.ndarray:
    """Exact FP32 dequantizer for bit-planed fused-g64 ``L_5`` weights."""
    if fwht_block not in (0, 32, 64):
        raise ValueError(f"Expected fwht_block in {{0, 32, 64}}, got {fwht_block}")
    r = _validate_box_bits(box_bits)
    dg = _validate_dual_grid(r, dual_grid, symmetric=symmetric)
    p_int, z_tilde, h_bit, _, _, sc_f16, q_signed = unpack_l5_fused_g64(
        fused, box_bits=r, dual_grid=dg
    )
    prefix = np.asarray(fused).shape[:-1]
    num_groups = sc_f16.shape[-1]
    s0 = sc_f16.astype(np.float32).astype(np.float64)

    if use_subgain:
        q_u = q_signed.astype(np.int32) & 0x3F
        ratio = L5_SUBGAIN_LUT[q_u].astype(np.float64)
        s1 = s0 * ratio
    else:
        s1 = s0

    if not dg:
        shift_base = _box_shift_base(r, symmetric)
        y = p_int.astype(np.float64) + shift_base
        y_pair = y.reshape(*prefix, num_groups, 2, L5_DIM)
        out0 = y_pair[..., 0, :] * s0[..., None]
        out1 = y_pair[..., 1, :] * s1[..., None]
    else:
        modes = extract_l5_dual_grid_modes(fused, box_bits=r)
        (cz1_0, cz2_0, sh0_0), (cz1_1, cz2_1, sh0_1) = l5_dual_grid_plane_params(r)
        cz1_tbl = np.array([cz1_0, cz1_1], dtype=np.float64)
        cz2_tbl = np.array([cz2_0, cz2_1], dtype=np.float64)
        sh0_tbl = np.array([sh0_0, sh0_1], dtype=np.float64)

        b_bits = (
            (p_int.astype(np.int32) - h_bit[..., None].astype(np.int32) - 4 * z_tilde.astype(np.int32))
            // 2
        ).astype(np.float64)
        z0_b = (z_tilde & np.uint8(1)).astype(np.float64)
        z1_b = ((z_tilde >> np.uint8(1)) & np.uint8(1)).astype(np.float64)
        h_f = h_bit[..., None].astype(np.float64)

        b_p = b_bits.reshape(*prefix, num_groups, 2, L5_DIM)
        z0_p = z0_b.reshape(*prefix, num_groups, 2, L5_DIM)
        z1_p = z1_b.reshape(*prefix, num_groups, 2, L5_DIM)
        h_p = h_f.reshape(*prefix, num_groups, 2, 1)

        cz1 = cz1_tbl[modes][..., None, None]
        sh0 = sh0_tbl[modes][..., None, None]
        y_pair = sh0 + h_p + 2.0 * b_p + 4.0 * z0_p + cz1 * z1_p
        if r == 5:
            z2_p = (((z_tilde >> np.uint8(2)) & np.uint8(1)).astype(np.float64)).reshape(
                *prefix, num_groups, 2, L5_DIM
            )
            cz2 = cz2_tbl[modes][..., None, None]
            y_pair = y_pair + cz2 * z2_p
        out0 = y_pair[..., 0, :] * s0[..., None]
        out1 = y_pair[..., 1, :] * s1[..., None]

    out = np.concatenate([out0, out1], axis=-1).reshape(*prefix, num_groups * L5_GROUP_SIZE)
    if fwht_block == 32:
        out = fwht32_np(out)
    elif fwht_block == 64:
        out = fwht64_np(out)
    return out.astype(np.float32)


def quantize_l5_fused_g64_np(
    w: np.ndarray,
    *,
    box_bits: int = 4,
    symmetric: bool = True,
    alpha_grid: tuple[float, ...] | None = None,
    fwht_block: int = 0,
    use_subgain: bool = True,
    mode: str = "fast",
    dual_grid: bool | str = False,
    h_diag: Any | None = None,
    use_esg: bool = False,
    damp_ratio: float = 0.0,
) -> np.ndarray:
    """Pure-NumPy CPU quantizer emitting headerless bit-planed fused-g64 ``L_5`` ``uint32`` weights.

    Defaults to ``dual_grid=False`` to preserve exact encode/decode symmetry with raw headerless
    decoders (`dequantize_l5_fused_g64_np`, `unpack_l5_fused_g64`, `qmm_l5`, `gather_qmm_l5*`).
    Pass ``dual_grid=True`` or ``dual_grid="auto"`` (resolving to ``True`` for symmetric
    ``box_bits in {4, 5}`` and ``False`` otherwise) to enable zero-byte Arm C ``w3[15]``
    overlapping-MSB dual-grid; self-describing module/IO APIs (`L5Linear.from_linear`,
    `FastL5SwitchGLUAdapter.from_switch_glu`, `save_l5_model_dir`) default to ``dual_grid="auto"``.
    When ``h_diag`` is supplied (``fs-gsny`` / ``fs-qiq5`` / ``fs-kg14``, requires
    ``box_bits in {4, 5}``, ``fwht_block=0``), delegates directly to
    ``fast_shared.weighted_cvp.quantize_l5_r4_weighted_cvp`` (``box_bits=4, dual_grid=False``)
    or ``fast_shared.weighted_cvp.quantize_l5_weighted_cvp_stacked`` (``dual_grid=True`` or
    ``box_bits=5``).
    """
    r = _validate_box_bits(box_bits)
    dg = _resolve_dual_grid(r, dual_grid, symmetric=symmetric)
    m_mode = _validate_mode(mode)
    if fwht_block not in (0, 32, 64):
        raise ValueError(f"Expected fwht_block in {{0, 32, 64}}, got {fwht_block}")
    if h_diag is not None:
        if r not in (4, 5) or fwht_block != 0:
            raise ValueError(
                "Weighted CVP (h_diag) in quantize_l5_fused_g64_np requires "
                f"box_bits in {{4, 5}} and fwht_block=0; got box_bits={r}, dual_grid={dg}, fwht_block={fwht_block}"
            )
        if r == 4 and not dg:
            from .weighted_cvp import quantize_l5_r4_weighted_cvp

            return np.asarray(
                quantize_l5_r4_weighted_cvp(
                    w,
                    h_diag,
                    symmetric=symmetric,
                    alpha_grid=alpha_grid,
                    use_subgain=use_subgain,
                    use_esg=use_esg,
                    damp_ratio=damp_ratio,
                    use_gpu=False,
                    return_mlx=False,
                ),
                dtype=np.uint32,
            )
        from .weighted_cvp import quantize_l5_weighted_cvp_stacked

        return np.asarray(
            quantize_l5_weighted_cvp_stacked(
                w,
                h_diag,
                box_bits=r,
                dual_grid=dg,
                symmetric=symmetric,
                use_subgain=use_subgain,
                gauge_mode="rms",
                alpha_grid=alpha_grid,
                use_esg=use_esg,
                damp_ratio=damp_ratio,
                use_gpu=False,
                return_mlx=False,
            ),
            dtype=np.uint32,
        )

    w_f64 = np.asarray(w, dtype=np.float64)
    if w_f64.ndim < 2:
        raise ValueError(f"Expected weight tensor with at least 2 dims (..., K), got {w_f64.shape}")
    orig_shape = w_f64.shape
    k_dim = orig_shape[-1]
    if k_dim % L5_GROUP_SIZE != 0:
        raise ValueError(f"K={k_dim} must be divisible by {L5_GROUP_SIZE}")
    if fwht_block > 0 and k_dim % fwht_block != 0:
        raise ValueError(f"K={k_dim} must be divisible by fwht_block={fwht_block}")

    if fwht_block == 32:
        w_proc = fwht32_np(w_f64)
    elif fwht_block == 64:
        w_proc = fwht64_np(w_f64)
    else:
        w_proc = w_f64

    use_gauge_r5 = alpha_grid is None and r == 5 and symmetric
    half_span = -_box_shift_base(r, symmetric)
    if use_gauge_r5:
        eff_grid: tuple[float, ...] = DEFAULT_L5_GAUGE_MULTS_R5
    elif alpha_grid is None:
        if r == 3:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R3
        elif r == 4:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R4
        else:
            eff_grid = DEFAULT_L5_ALPHA_GRID_R5
    else:
        eff_grid = alpha_grid

    row_prefix = orig_shape[:-1]
    num_groups = k_dim // L5_GROUP_SIZE
    num_vecs = num_groups * 2
    n_rows = int(math.prod(row_prefix))
    wg = w_proc.reshape(n_rows * num_groups, 2, L5_DIM)
    g_tot = wg.shape[0]
    wpg = L5_FUSED_WORDS_PER_G64[r]
    if g_tot == 0:
        return np.zeros((*row_prefix, num_groups * wpg), dtype=np.uint32)

    if dg:
        mode_specs = l5_dual_grid_plane_params(r)
        best_tot_err = np.full((g_tot,), np.inf, dtype=np.float64)
        best_z_fin = np.zeros((g_tot, 2, L5_DIM), dtype=np.uint8)
        best_h_fin = np.zeros((g_tot, 2), dtype=np.uint8)
        best_m_fin = np.zeros((g_tot, 2), dtype=np.uint8)
        best_a_fin = np.zeros((g_tot, 2), dtype=np.uint16)
        best_s0_fin = np.zeros((g_tot,), dtype=np.float16)
        best_q_fin = np.zeros((g_tot,), dtype=np.int8)
        best_mode_fin = np.zeros((g_tot,), dtype=np.uint8)

        w0, w1 = wg[:, 0, :], wg[:, 1, :]
        ww_tot = np.sum(wg * wg, axis=(1, 2))
        lut_f64 = L5_SUBGAIN_LUT.astype(np.float64)

        if use_subgain:
            wv = wg.reshape(g_tot * 2, L5_DIM)
            v_tot = wv.shape[0]
            v_rms = np.sqrt(np.mean(wv * wv, axis=1, keepdims=True)) + 1e-12
            wn_v = wv / v_rms
            v_linf = np.max(np.abs(wn_v), axis=1, keepdims=True) if use_gauge_r5 else None
        else:
            g_rms = np.sqrt(np.mean(wg * wg, axis=(1, 2), keepdims=True)) + 1e-12
            wn_g = wg / g_rms
            g_linf = np.max(np.abs(wn_g), axis=(1, 2), keepdims=True) if use_gauge_r5 else None

        for mi, (cz1_m, cz2_m, sh0_m) in enumerate(mode_specs):
            half_span_m = -sh0_m
            span_ratio = half_span_m / half_span

            if use_subgain:
                v_scale = (
                    np.where(v_linf > 1e-6, half_span_m / np.maximum(v_linf, 1e-6), 1.0)
                    if v_linf is not None
                    else None
                )
                best_v_err = np.full((v_tot,), np.inf, dtype=np.float64)
                best_y = np.zeros((v_tot, L5_DIM), dtype=np.float64)
                best_z = np.zeros((v_tot, L5_DIM), dtype=np.uint8)
                best_h = np.zeros((v_tot,), dtype=np.uint8)
                best_m = np.zeros((v_tot,), dtype=np.uint8)
                best_a = np.zeros((v_tot,), dtype=np.uint16)
                best_s_id = np.zeros((v_tot,), dtype=np.float64)

                for alpha in eff_grid:
                    scaled_v = (
                        (wn_v * (v_scale * float(alpha)))
                        if v_scale is not None
                        else (wn_v * (float(alpha) * span_ratio))
                    )
                    y_v, z_v, h_v, m_v, a_v = _nearest_l5_bounded_warped(
                        scaled_v,
                        box_bits=r,
                        k_level=L5_MAX_LEVEL,
                        mode=m_mode,
                        c_z1=cz1_m,
                        c_z2=cz2_m,
                    )
                    den = np.sum(y_v * y_v, axis=1)
                    s_opt = np.where(den > 1e-12, np.sum(wv * y_v, axis=1) / np.maximum(den, 1e-12), 0.0)
                    s_f16 = np.clip(s_opt, 0.0, 65504.0).astype(np.float16).astype(np.float64)
                    err = np.sum((wv - y_v * s_f16[:, None]) ** 2, axis=1)
                    better = err < best_v_err
                    if np.any(better):
                        best_v_err = np.where(better, err, best_v_err)
                        best_y[better] = y_v[better]
                        best_z[better] = z_v[better]
                        best_h[better] = h_v[better]
                        best_m[better] = m_v[better]
                        best_a[better] = a_v[better]
                        best_s_id[better] = s_opt[better]

                y_pair = best_y.reshape(g_tot, 2, L5_DIM)
                y0, y1 = y_pair[:, 0, :], y_pair[:, 1, :]
                s_pair = best_s_id.reshape(g_tot, 2)
                s0_id, s1_id = s_pair[:, 0], s_pair[:, 1]
                wy0 = np.sum(w0 * y0, axis=1)
                wy1 = np.sum(w1 * y1, axis=1)
                yy0 = np.sum(y0 * y0, axis=1)
                yy1 = np.sum(y1 * y1, axis=1)

                both_pos = (s0_id > 1e-12) & (s1_id > 1e-12)
                log2_r = np.where(
                    both_pos,
                    np.log2(np.maximum(s1_id, 1e-30) / np.maximum(s0_id, 1e-30)),
                    0.0,
                )
                q_c = np.clip(np.rint(log2_r / L5_SUBGAIN_STEP), -32.0, 31.0).astype(np.int32)
                q_c = np.where((s0_id <= 1e-12) & (s1_id > 1e-12), 31, q_c)
                q_c = np.where((s0_id > 1e-12) & (s1_id <= 1e-12), -32, q_c)

                mode_err = np.full((g_tot,), np.inf, dtype=np.float64)
                mode_s0 = np.zeros((g_tot,), dtype=np.float16)
                mode_q = np.zeros((g_tot,), dtype=np.int8)
                for cand_q in (
                    np.clip(q_c - 1, -32, 31),
                    q_c,
                    np.clip(q_c + 1, -32, 31),
                    np.zeros((g_tot,), dtype=np.int32),
                ):
                    ratio = lut_f64[cand_q & 0x3F]
                    num = wy0 + ratio * wy1
                    den = yy0 + (ratio * ratio) * yy1
                    s0_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
                    s0_h = np.clip(s0_opt, 0.0, 65504.0).astype(np.float16)
                    s0_f = s0_h.astype(np.float64)
                    err = np.maximum(0.0, ww_tot - 2.0 * s0_f * num + (s0_f * s0_f) * den)
                    better = err < mode_err
                    if np.any(better):
                        mode_err = np.where(better, err, mode_err)
                        mode_s0 = np.where(better, s0_h, mode_s0)
                        mode_q = np.where(better, cand_q.astype(np.int8), mode_q)

                take = mode_err < best_tot_err
                if np.any(take):
                    best_tot_err = np.where(take, mode_err, best_tot_err)
                    best_z_fin[take] = best_z.reshape(g_tot, 2, L5_DIM)[take]
                    best_h_fin[take] = best_h.reshape(g_tot, 2)[take]
                    best_m_fin[take] = best_m.reshape(g_tot, 2)[take]
                    best_a_fin[take] = best_a.reshape(g_tot, 2)[take]
                    best_s0_fin[take] = mode_s0[take]
                    best_q_fin[take] = mode_q[take]
                    best_mode_fin[take] = np.uint8(mi)
            else:
                g_scale = (
                    np.where(g_linf > 1e-6, half_span_m / np.maximum(g_linf, 1e-6), 1.0)
                    if g_linf is not None
                    else None
                )
                for alpha in eff_grid:
                    scaled_g = (
                        (wn_g * (g_scale * float(alpha)))
                        if g_scale is not None
                        else (wn_g * (float(alpha) * span_ratio))
                    )
                    y_flat, z_flat, h_flat, m_flat, a_flat = _nearest_l5_bounded_warped(
                        scaled_g.reshape(-1, L5_DIM),
                        box_bits=r,
                        k_level=L5_MAX_LEVEL,
                        mode=m_mode,
                        c_z1=cz1_m,
                        c_z2=cz2_m,
                    )
                    yg = y_flat.reshape(g_tot, 2, L5_DIM)
                    denom = np.sum(yg * yg, axis=(1, 2))
                    s_opt = np.where(denom > 1e-12, np.sum(wg * yg, axis=(1, 2)) / np.maximum(denom, 1e-12), 0.0)
                    s_h = np.clip(s_opt, 0.0, 65504.0).astype(np.float16)
                    xh = yg * s_h.astype(np.float64)[:, None, None]
                    err = np.sum((wg - xh) ** 2, axis=(1, 2))
                    take = err < best_tot_err
                    if np.any(take):
                        best_tot_err = np.where(take, err, best_tot_err)
                        best_z_fin[take] = z_flat.reshape(g_tot, 2, L5_DIM)[take]
                        best_h_fin[take] = h_flat.reshape(g_tot, 2)[take]
                        best_m_fin[take] = m_flat.reshape(g_tot, 2)[take]
                        best_a_fin[take] = a_flat.reshape(g_tot, 2)[take]
                        best_s0_fin[take] = s_h[take]
                        best_mode_fin[take] = np.uint8(mi)

        return pack_l5_fused_g64(
            best_z_fin.reshape(*row_prefix, num_vecs, L5_DIM),
            best_h_fin.reshape(*row_prefix, num_vecs),
            best_m_fin.reshape(*row_prefix, num_vecs),
            best_a_fin.reshape(*row_prefix, num_vecs),
            best_s0_fin.reshape(*row_prefix, num_groups),
            box_bits=r,
            subgain_q=best_q_fin.reshape(*row_prefix, num_groups) if use_subgain else None,
            dual_grid=True,
            mode_bits=best_mode_fin.reshape(*row_prefix, num_groups),
        )

    if use_subgain:
        wv = wg.reshape(g_tot * 2, L5_DIM)
        v_tot = wv.shape[0]
        v_rms = np.sqrt(np.mean(wv * wv, axis=1, keepdims=True)) + 1e-12
        wn = wv / v_rms

        best_v_err = np.full((v_tot,), np.inf, dtype=np.float64)
        best_y = np.zeros((v_tot, L5_DIM), dtype=np.float64)
        best_z = np.zeros((v_tot, L5_DIM), dtype=np.uint8)
        best_h = np.zeros((v_tot,), dtype=np.uint8)
        best_m = np.zeros((v_tot,), dtype=np.uint8)
        best_a = np.zeros((v_tot,), dtype=np.uint16)
        best_s_id = np.zeros((v_tot,), dtype=np.float64)

        v_scale = (
            np.where(
                (v_linf := np.max(np.abs(wn), axis=1, keepdims=True)) > 1e-6,
                half_span / np.maximum(v_linf, 1e-6),
                1.0,
            )
            if use_gauge_r5
            else None
        )

        for alpha in eff_grid:
            scaled_v = (wn * (v_scale * float(alpha))) if v_scale is not None else (wn * float(alpha))
            y_v, z_v, h_v, m_v, a_v = nearest_l5_bounded(
                scaled_v,
                box_bits=r,
                k_level=L5_MAX_LEVEL,
                symmetric=symmetric,
                mode=m_mode,
            )
            den = np.sum(y_v * y_v, axis=1)
            s_opt = np.where(den > 1e-12, np.sum(wv * y_v, axis=1) / np.maximum(den, 1e-12), 0.0)
            s_f16 = np.clip(s_opt, -65504.0, 65504.0).astype(np.float16).astype(np.float64)
            err = np.sum((wv - y_v * s_f16[:, None]) ** 2, axis=1)
            better = err < best_v_err
            if np.any(better):
                best_v_err = np.where(better, err, best_v_err)
                best_y[better] = y_v[better]
                best_z[better] = z_v[better]
                best_h[better] = h_v[better]
                best_m[better] = m_v[better]
                best_a[better] = a_v[better]
                best_s_id[better] = s_opt[better]

        y_pair = best_y.reshape(g_tot, 2, L5_DIM)
        w0, w1 = wg[:, 0, :], wg[:, 1, :]
        y0, y1 = y_pair[:, 0, :], y_pair[:, 1, :]
        s_pair = best_s_id.reshape(g_tot, 2)
        s0_id, s1_id = s_pair[:, 0], s_pair[:, 1]

        wy0 = np.sum(w0 * y0, axis=1)
        wy1 = np.sum(w1 * y1, axis=1)
        yy0 = np.sum(y0 * y0, axis=1)
        yy1 = np.sum(y1 * y1, axis=1)
        ww_tot = np.sum(wg * wg, axis=(1, 2))

        both_pos = (s0_id > 1e-12) & (s1_id > 1e-12)
        log2_r = np.where(
            both_pos,
            np.log2(np.maximum(s1_id, 1e-30) / np.maximum(s0_id, 1e-30)),
            0.0,
        )
        q_c = np.clip(np.rint(log2_r / L5_SUBGAIN_STEP), -32.0, 31.0).astype(np.int32)
        q_c = np.where((s0_id <= 1e-12) & (s1_id > 1e-12), 31, q_c)
        q_c = np.where((s0_id > 1e-12) & (s1_id <= 1e-12), -32, q_c)

        best_g_err = np.full((g_tot,), np.inf, dtype=np.float64)
        best_s0 = np.zeros((g_tot,), dtype=np.float16)
        best_q = np.zeros((g_tot,), dtype=np.int8)

        lut_f64 = L5_SUBGAIN_LUT.astype(np.float64)
        for cand_q in (
            np.clip(q_c - 1, -32, 31),
            q_c,
            np.clip(q_c + 1, -32, 31),
            np.zeros((g_tot,), dtype=np.int32),
        ):
            ratio = lut_f64[cand_q & 0x3F]
            num = wy0 + ratio * wy1
            den = yy0 + (ratio * ratio) * yy1
            s0_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
            s0_h = np.clip(s0_opt, -65504.0, 65504.0).astype(np.float16)
            s0_f = s0_h.astype(np.float64)
            err = ww_tot - 2.0 * s0_f * num + (s0_f * s0_f) * den
            better = err < best_g_err
            if np.any(better):
                best_g_err = np.where(better, err, best_g_err)
                best_s0 = np.where(better, s0_h, best_s0)
                best_q = np.where(better, cand_q.astype(np.int8), best_q)

        return pack_l5_fused_g64(
            best_z.reshape(*row_prefix, num_vecs, L5_DIM),
            best_h.reshape(*row_prefix, num_vecs),
            best_m.reshape(*row_prefix, num_vecs),
            best_a.reshape(*row_prefix, num_vecs),
            best_s0.reshape(*row_prefix, num_groups),
            box_bits=r,
            subgain_q=best_q.reshape(*row_prefix, num_groups),
        )

    # Plain g64 (shared FP16 scale, subgain_q = 0)
    g_rms = np.sqrt(np.mean(wg * wg, axis=(1, 2), keepdims=True)) + 1e-12
    wn = wg / g_rms
    best_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_z_g = np.zeros((g_tot, 2, L5_DIM), dtype=np.uint8)
    best_h_g = np.zeros((g_tot, 2), dtype=np.uint8)
    best_m_g = np.zeros((g_tot, 2), dtype=np.uint8)
    best_a_g = np.zeros((g_tot, 2), dtype=np.uint16)
    best_s_g = np.zeros((g_tot,), dtype=np.float16)

    g_scale = (
        np.where(
            (g_linf := np.max(np.abs(wn), axis=(1, 2), keepdims=True)) > 1e-6,
            half_span / np.maximum(g_linf, 1e-6),
            1.0,
        )
        if use_gauge_r5
        else None
    )

    for alpha in eff_grid:
        scaled_g = (wn * (g_scale * float(alpha))) if g_scale is not None else (wn * float(alpha))
        y_flat, z_flat, h_flat, m_flat, a_flat = nearest_l5_bounded(
            scaled_g.reshape(-1, L5_DIM),
            box_bits=r,
            k_level=L5_MAX_LEVEL,
            symmetric=symmetric,
            mode=m_mode,
        )
        yg = y_flat.reshape(g_tot, 2, L5_DIM)
        denom = np.sum(yg * yg, axis=(1, 2))
        s_opt = np.where(denom > 1e-12, np.sum(wg * yg, axis=(1, 2)) / np.maximum(denom, 1e-12), 0.0)
        s_h = np.clip(s_opt, -65504.0, 65504.0).astype(np.float16)
        xh = yg * s_h.astype(np.float64)[:, None, None]
        err = np.sum((wg - xh) ** 2, axis=(1, 2))
        better = err < best_err
        if np.any(better):
            best_err = np.where(better, err, best_err)
            best_z_g[better] = z_flat.reshape(g_tot, 2, L5_DIM)[better]
            best_h_g[better] = h_flat.reshape(g_tot, 2)[better]
            best_m_g[better] = m_flat.reshape(g_tot, 2)[better]
            best_a_g[better] = a_flat.reshape(g_tot, 2)[better]
            best_s_g[better] = s_h[better]

    return pack_l5_fused_g64(
        best_z_g.reshape(*row_prefix, num_vecs, L5_DIM),
        best_h_g.reshape(*row_prefix, num_vecs),
        best_m_g.reshape(*row_prefix, num_vecs),
        best_a_g.reshape(*row_prefix, num_vecs),
        best_s_g.reshape(*row_prefix, num_groups),
        box_bits=r,
        subgain_q=None,
    )


__all__ = [
    "DEFAULT_L5_ALPHA_GRID_R3",
    "DEFAULT_L5_ALPHA_GRID_R4",
    "DEFAULT_L5_ALPHA_GRID_R5",
    "DEFAULT_L5_GAUGE_MULTS_R5",
    "L5_DIM",
    "L5_DUAL_GRID_MODES",
    "L5_DUAL_GRID_VALID_BOX_BITS",
    "L5_FUSED_BPW",
    "L5_FUSED_BYTES_PER_G64",
    "L5_FUSED_WORDS_PER_G64",
    "L5_GROUP_SIZE",
    "L5_MAX_LEVEL",
    "L5_SUBGAIN_LUT",
    "L5_SUBGAIN_STEP",
    "L5_VALID_BOX_BITS",
    "L5QuantStats",
    "L5QuantizedTensor",
    "dequantize_l5_fused_g64_np",
    "dequantize_l5_np",
    "ebch_coset_generators",
    "extract_l5_dual_grid_modes",
    "fwht32_np",
    "fwht64_np",
    "is_in_l5_int",
    "l5_bits_per_vector",
    "l5_coset_table",
    "l5_dual_grid_plane_params",
    "l5_effective_bpw",
    "l5_fused_constant_tables",
    "l5_quant_stats",
    "l5_unit_covolume_scale",
    "nearest_bw32",
    "nearest_l5",
    "nearest_l5_bounded",
    "pack_l5_codes",
    "pack_l5_fused_g64",
    "quantize_l5_block",
    "quantize_l5_fused_g64_np",
    "rm25_generator_matrix",
    "unpack_l5_codes",
    "unpack_l5_fused_g64",
]
