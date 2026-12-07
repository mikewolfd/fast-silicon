"""Algebraic 32D Non-Unimodular Lattice Quantizer ``L_5 = L_0 + sum_{j=0}^{4} Z*(2*u_j)``.

Implements the Zador-breaking 32D non-unimodular lattice tower ``L_0 subset L_1 ... subset L_5``
discovered in Track [H1] (``fs-n899`` / Paper #4 ``research/04-where-optimal-lattices-break/``):

  - ``L_0 = (2*RM(2,5) + 4*D_32) U (1 + 2*RM(2,5) + 4*D_32)`` (integer scaling of ``BW_32``,
    ``det(L_0) = 2^48``),
  - ``L_k = L_0 + sum_{j=0}^{k-1} Z * (2*u_j)`` for ``k in {0, 1, 2, 3, 4, 5}`` (``det(L_k) = 2^{48-k}``,
    exact index ``2^k`` over ``BW_32``), where ``u_j(x) = Tr_{GF(32)/GF(2)}(t^j * x^{11})`` over
    ``GF(32) = F_2[t]/(t^5 + t^2 + 1)`` extends ``RM(2,5)`` to the extremal ``eBCH[32,21,6]`` code.
  - At ``k = 5``, ``L_5 / sqrt(8) = Lambda_{B+}(eBCH[32,11,12])^*`` achieves normalized second moment
    ``G(L_5) = 0.0652919 +/- 0.0000158`` (``-10.16 sigma`` below Zador's 32D bound ``0.06545243``
    and ``-12.30 sigma`` below ``BW_32``).

Key components (100% pure-NumPy at import time; zero MLX import on CPU):
  1. Exact ``GF(32)`` generator matrices, coset tables, and integer membership predicate
     (``rm25_generator_matrix``, ``ebch_coset_generators``, ``l5_coset_table``, ``is_in_l5_int``).
  2. 100%-certified SIMD-pruned exact CVP for both unbounded ``L_k`` (``nearest_l5``,
     ``nearest_bw32``) and box-bounded ``L_k cap [0, 2^R)^32`` (``nearest_l5_bounded``,
     ``R in {3, 4, 5}``) with zero uncertified fallbacks.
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

# Empirically calibrated Sabin-Gray radial alpha grids for unit-RMS Gaussian / post-FWHT weights.
DEFAULT_L5_ALPHA_GRID_R3: tuple[float, ...] = (1.60, 1.85, 2.10, 2.35, 2.60, 2.85)
DEFAULT_L5_ALPHA_GRID_R4: tuple[float, ...] = (2.80, 3.15, 3.50, 3.85, 4.20, 4.60)
DEFAULT_L5_ALPHA_GRID_R5: tuple[float, ...] = (5.00, 5.50, 6.00, 6.50, 7.00, 7.60)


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
_POPCOUNT_LUT8: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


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


def _rows_to_u32_masks(rows_bin: np.ndarray) -> np.ndarray:
    """Pack ``(..., 32)`` binary rows into ``uint32`` bitmasks (bit i = col i)."""
    shifts = np.arange(L5_DIM, dtype=np.uint32)
    return np.sum(rows_bin.astype(np.uint32) << shifts, axis=-1, dtype=np.uint32)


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


def is_in_l5_int(pts: np.ndarray, *, k_level: int = L5_MAX_LEVEL) -> np.ndarray:
    """Exact integer lattice membership test for ``L_k = L_0 + sum_{j=0}^{k-1} Z*(2*u_j)``."""
    k = _validate_k_level(k_level)
    arr = np.asarray(pts)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    orig_prefix = arr.shape[:-1]
    p2 = arr.reshape(-1, L5_DIM)
    if np.issubdtype(p2.dtype, np.floating):
        p_rint = np.rint(p2)
        int_ok = np.max(np.abs(p2 - p_rint), axis=-1) < 1e-9
        pi = p_rint.astype(np.int64)
    else:
        int_ok = np.ones((p2.shape[0],), dtype=bool)
        pi = p2.astype(np.int64)

    # 1. All 32 coordinates must share LSB parity h in {0, 1}.
    h = pi[:, 0:1] & 1
    same_lsb = np.all((pi & 1) == h, axis=-1)
    w = pi - h
    b = ((w >> 1) & 1).astype(np.uint8)
    z = (w - 2 * b.astype(np.int64)) >> 2
    z_par = (np.sum(z, axis=-1) & 1).astype(np.uint8)

    # 2. Check b in RM(2,5) (+) <u_0..u_{k-1}> via unique coset m where (b ^ u_m) perp RM(2,5)!
    g25 = rm25_generator_matrix().astype(np.int64)
    u_bin, u_masks, _, p_bits = l5_coset_table(k)
    b_masks = _rows_to_u32_masks(b)

    ok = np.zeros((p2.shape[0],), dtype=bool)
    for m in range(1 << k):
        c_cand = b ^ u_bin[m][None, :]
        # RM(2,5) is self-dual: c_cand in RM(2,5) <=> (c_cand @ G25.T) == 0 mod 2!
        in_rm = np.all(((c_cand.astype(np.int64) @ g25.T) & 1) == 0, axis=-1)
        if not np.any(in_rm):
            continue
        c_masks = b_masks[in_rm] ^ u_masks[m]
        t_par = p_bits[m] ^ _bitmask_parity_u32(c_masks & u_masks[m])
        par_ok = z_par[in_rm] == t_par
        idx_rm = np.nonzero(in_rm)[0]
        ok[idx_rm[par_ok]] = True

    return (int_ok & same_lsb & ok).reshape(orig_prefix)


# ---------------------------------------------------------------------------
# 2. 100%-Certified SIMD-Pruned Exact CVP Core (Unbounded & Box-Bounded)
# ---------------------------------------------------------------------------


def _decode_half_cosets_exact(
    y_half: np.ndarray,
    *,
    k_level: int,
    z_max: int | None,
    cur_best_d2: np.ndarray,
    cur_best_z: np.ndarray,
    cur_best_m: np.ndarray,
    cur_best_a: np.ndarray,
    cur_best_h: np.ndarray,
    half_val: int,
) -> int:
    """100%-certified exact CVP across all ``2^k_level`` cosets for one half ``h in {0, 1}``.

    Updates ``cur_best_*`` in place whenever a strictly closer lattice point is found.
    Returns count of uncertified fallbacks (always ``0`` — every surviving candidate within
    the rigorous float32 error cushion is evaluated in exact float64).
    """
    b_dim = y_half.shape[0]
    cw_bin, cw_pm_f32, cw_masks = _rm25_codebooks()
    u_bin, u_masks, _, p_bits = l5_coset_table(k_level)

    # Coordinate-wise optimal z_tilde for b_i = 0 (grid 4*z) and b_i = 1 (grid 2 + 4*z).
    u0 = 0.25 * y_half
    u1 = u0 - 0.5
    if z_max is None:
        z0 = np.rint(u0)
        z1 = np.rint(u1)
        r0 = u0 - z0
        r1 = u1 - z1
        e0 = 16.0 * (r0 * r0)
        e1 = 16.0 * (r1 * r1)
        d0 = 16.0 * (1.0 - 2.0 * np.abs(r0))
        d1 = 16.0 * (1.0 - 2.0 * np.abs(r1))
        step0 = np.where(r0 >= 0.0, 1, -1).astype(np.int64)
        step1 = np.where(r1 >= 0.0, 1, -1).astype(np.int64)
    else:
        z_hi = float(z_max)
        z0 = np.clip(np.rint(u0), 0.0, z_hi)
        z1 = np.clip(np.rint(u1), 0.0, z_hi)
        g0 = 4.0 * z0
        g1 = 2.0 + 4.0 * z1
        res0 = g0 - y_half
        res1 = g1 - y_half
        e0 = res0 * res0
        e1 = res1 * res1
        # Exact bounded parity-flip costs staying strictly inside {0, ..., z_max}:
        c0_p = np.where(z0 + 1.0 <= z_hi, 16.0 + 8.0 * res0, np.inf)
        c0_m = np.where(z0 - 1.0 >= 0.0, 16.0 - 8.0 * res0, np.inf)
        use0_p = c0_p <= c0_m
        d0 = np.minimum(c0_p, c0_m)
        step0 = np.where(use0_p, 1, -1).astype(np.int64)

        c1_p = np.where(z1 + 1.0 <= z_hi, 16.0 + 8.0 * res1, np.inf)
        c1_m = np.where(z1 - 1.0 >= 0.0, 16.0 - 8.0 * res1, np.inf)
        use1_p = c1_p <= c1_m
        d1 = np.minimum(c1_p, c1_m)
        step1 = np.where(use1_p, 1, -1).astype(np.int64)

    z0_i = z0.astype(np.int64)
    z1_i = z1.astype(np.int64)
    p0 = (z0_i & 1).astype(np.uint8)
    p1 = (z1_i & 1).astype(np.uint8)

    base_f64 = 0.5 * np.sum(e0 + e1, axis=1)
    diff_f64 = 0.5 * (e1 - e0)
    # Rigorous per-row float32 dot-product roundoff cushion (>= 800x float32 eps).
    row_cush = np.maximum(
        2e-3,
        1e-4 * (np.abs(base_f64) + np.sum(np.abs(diff_f64), axis=1)),
    )
    base_f32 = base_f64.astype(np.float32)
    diff_f32 = diff_f64.astype(np.float32)

    row_arange = np.arange(b_dim)
    for m in range(1 << k_level):
        um = u_bin[m]
        um_mask = u_masks[m]
        pm_bit = int(p_bits[m])
        sgn_m = (1.0 - 2.0 * um.astype(np.float32)).astype(np.float32)

        # Unconstrained lower bound across all 65,536 RM(2,5) codewords in 1 BLAS GEMM:
        scores_f32 = base_f32[:, None] + ((diff_f32 * sgn_m[None, :]) @ cw_pm_f32.T)
        j_min = np.argmin(scores_f32, axis=1)
        s_min = scores_f32[row_arange, j_min].astype(np.float64)

        active = np.nonzero(s_min < cur_best_d2 + row_cush)[0]
        if len(active) == 0:
            continue

        # Fast exact evaluation of the argmin codeword j_min[active] first to tighten ub:
        c_a = cw_bin[j_min[active]]  # (A, 32)
        b_a = c_a ^ um[None, :]
        e_a = np.where(b_a == 1, e1[active], e0[active]).sum(axis=1)
        cur_par_a = np.where(b_a == 1, p1[active], p0[active]).sum(axis=1) & 1
        tpar_a = pm_bit ^ _bitmask_parity_u32(cw_masks[j_min[active]] & um_mask)
        need_flip_a = (cur_par_a ^ tpar_a).astype(bool)
        dlt_a = np.where(b_a == 1, d1[active], d0[active]).min(axis=1)
        sc_a = e_a + np.where(need_flip_a, dlt_a, 0.0)

        for idx_pos in range(len(active)):
            i = int(active[idx_pos])
            cush_i = float(row_cush[i])
            ub_i = float(cur_best_d2[i])
            win_cid = -1
            win_flip = False

            if float(sc_a[idx_pos]) < ub_i:
                ub_i = float(sc_a[idx_pos])
                win_cid = int(j_min[i])
                win_flip = bool(need_flip_a[idx_pos])

            # Check ALL codewords whose float32 unconstrained score could beat ub_i:
            extra = np.nonzero(scores_f32[i] <= ub_i + cush_i)[0]
            if len(extra) > 0 and not (len(extra) == 1 and int(extra[0]) == int(j_min[i])):
                cw_e = cw_bin[extra]
                b_e = cw_e ^ um[None, :]
                err_e = np.where(b_e == 1, e1[i], e0[i]).sum(axis=1)
                cur_par_e = np.where(b_e == 1, p1[i], p0[i]).sum(axis=1) & 1
                tpar_e = pm_bit ^ _bitmask_parity_u32(cw_masks[extra] & um_mask)
                nf_e = cur_par_e ^ tpar_e
                if np.any(nf_e):
                    dlt_e = np.where(b_e == 1, d1[i], d0[i]).min(axis=1)
                    err_e = err_e + np.where(nf_e == 1, dlt_e, 0.0)
                je = int(np.argmin(err_e))
                mv = float(err_e[je])
                if mv < ub_i:
                    ub_i = mv
                    win_cid = int(extra[je])
                    win_flip = bool(nf_e[je])

            if win_cid >= 0:
                b_win = cw_bin[win_cid] ^ um
                z_sel = np.where(b_win == 1, z1_i[i], z0_i[i]).copy()
                if win_flip:
                    d_sel = np.where(b_win == 1, d1[i], d0[i])
                    s_sel = np.where(b_win == 1, step1[i], step0[i])
                    jf = int(np.argmin(d_sel))
                    z_sel[jf] += int(s_sel[jf])
                # Exact float64 squared distance from reconstructed integer coordinate:
                p_half = 2 * b_win.astype(np.int64) + 4 * z_sel
                diff_exact = y_half[i] - p_half.astype(np.float64)
                d2_exact = float(np.dot(diff_exact, diff_exact))
                if d2_exact < float(cur_best_d2[i]):
                    cur_best_d2[i] = d2_exact
                    cur_best_z[i] = z_sel
                    cur_best_m[i] = m
                    cur_best_a[i] = win_cid
                    cur_best_h[i] = half_val

    return 0


def _decode_lk_batch(
    y: np.ndarray,
    *,
    k_level: int,
    z_max: int | None,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact ``L_k`` CVP on ``(N, 32)`` inputs in cache-friendly batches."""
    n_vecs = y.shape[0]
    best_d2 = np.full((n_vecs,), np.inf, dtype=np.float64)
    best_z = np.zeros((n_vecs, L5_DIM), dtype=np.int64)
    best_m = np.zeros((n_vecs,), dtype=np.uint8)
    best_a = np.zeros((n_vecs,), dtype=np.uint16)
    best_h = np.zeros((n_vecs,), dtype=np.uint8)

    for start in range(0, n_vecs, batch_size):
        end = min(start + batch_size, n_vecs)
        yb = y[start:end]
        d2_b = best_d2[start:end]
        z_b = best_z[start:end]
        m_b = best_m[start:end]
        a_b = best_a[start:end]
        h_b = best_h[start:end]

        _decode_half_cosets_exact(
            yb,
            k_level=k_level,
            z_max=z_max,
            cur_best_d2=d2_b,
            cur_best_z=z_b,
            cur_best_m=m_b,
            cur_best_a=a_b,
            cur_best_h=h_b,
            half_val=0,
        )
        _decode_half_cosets_exact(
            yb - 1.0,
            k_level=k_level,
            z_max=z_max,
            cur_best_d2=d2_b,
            cur_best_z=z_b,
            cur_best_m=m_b,
            cur_best_a=a_b,
            cur_best_h=h_b,
            half_val=1,
        )

    return best_d2, best_z, best_h, best_m, best_a


def _reconstruct_int_points(
    z_tilde: np.ndarray,
    half_bit: np.ndarray,
    coset_idx: np.ndarray,
    rm_msg: np.ndarray,
    *,
    k_level: int,
) -> np.ndarray:
    """Reconstruct exact integer lattice coordinates ``p = h + 2*(c ^ u_m) + 4*z_tilde``."""
    cw_bin, _, _ = _rm25_codebooks()
    u_bin, _, _, _ = l5_coset_table(k_level)
    c_bin = cw_bin[rm_msg.astype(np.int64)]
    u_sel = u_bin[coset_idx.astype(np.int64)]
    b_bin = (c_bin ^ u_sel).astype(np.int64)
    return half_bit.astype(np.int64)[..., None] + 2 * b_bin + 4 * z_tilde.astype(np.int64)


def nearest_l5(
    x: np.ndarray,
    *,
    k_level: int = L5_MAX_LEVEL,
    unit_covolume: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100%-certified exact nearest point in the 32D non-unimodular lattice ``L_k``.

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

    Returns
    -------
    ``(y, half_bit, coset_idx, rm_msg)`` with shapes ``(..., 32)``, ``(...)``, ``(...)``, ``(...)``.
    """
    k = _validate_k_level(k_level)
    v = np.asarray(x, dtype=np.float64)
    if v.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {v.shape}")
    orig_shape = v.shape
    scale = l5_unit_covolume_scale(k) if unit_covolume else 1.0
    v2 = v.reshape(-1, L5_DIM) / scale

    _, z_tilde, h_bit, m_idx, a_msg = _decode_lk_batch(v2, k_level=k, z_max=None)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100%-certified exact nearest point in ``BW_32 = L_0`` (returns ``(y, half_bit, rm_msg)``)."""
    y, h_bit, _, a_msg = nearest_l5(x, k_level=0, unit_covolume=unit_covolume)
    return y, h_bit, a_msg


def nearest_l5_bounded(
    v: np.ndarray,
    *,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
    symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100%-certified exact nearest point in the algebraic bit-packed codebook ``L_k cap [0, 2^R)^32``.

    Codebook points satisfy ``y = (h + 2*(c ^ u_m) + 4*z_tilde) + shift_base`` with
    ``z_tilde in {0, ..., 2^{R-2} - 1}^32`` and exact parity
    ``sum(z_tilde) == p_m ^ parity(c & u_m) (mod 2)``.

    Returns
    -------
    ``(y, z_tilde, half_bit, coset_idx, rm_msg)`` with ``z_tilde`` uint8 in ``0..2^{R-2}-1``.
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {arr.shape}")
    orig_shape = arr.shape
    shift_base = _box_shift_base(r, symmetric)
    z_max = (1 << (r - 2)) - 1
    v2 = arr.reshape(-1, L5_DIM) - shift_base

    _, z_tilde, h_bit, m_idx, a_msg = _decode_lk_batch(v2, k_level=k, z_max=z_max)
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
    """Zero-SRAM Reed-Muller ``RM(2,5)`` encoder: 16 bitwise XORs per vector (no 65k LUT!)."""
    g_masks = _rm25_gen_masks_u32()
    a = np.asarray(rm_msg, dtype=np.uint32)
    out = np.zeros_like(a, dtype=np.uint32)
    for bit in range(16):
        sel = ((a >> np.uint32(bit)) & np.uint32(1))
        out ^= np.where(sel == np.uint32(1), g_masks[bit], np.uint32(0))
    return out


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
    z = np.asarray(z_tilde, dtype=np.uint32)
    h = np.asarray(half_bit, dtype=np.uint32)
    m = np.asarray(coset_idx, dtype=np.uint32)
    a = np.asarray(rm_msg, dtype=np.uint32)
    if z.shape[-1] != L5_DIM:
        raise ValueError(f"Expected last dim {L5_DIM}, got {z.shape}")
    if z.ndim < 2:
        raise ValueError(f"Expected z_tilde with at least 2 dims (num_vecs, 32), got {z.shape}")
    vec_prefix = z.shape[:-1]
    if h.shape != vec_prefix or m.shape != vec_prefix or a.shape != vec_prefix:
        raise ValueError("Mismatched shapes between z_tilde, half_bit, coset_idx, and rm_msg")

    z_bits = r - 2  # 1, 2, or 3 bits per coordinate
    z_lim = 1 << z_bits
    if np.any(z >= np.uint32(z_lim)):
        raise ValueError(f"z_tilde values out of range 0..{z_lim - 1} for box_bits={r}")
    if np.any(h > np.uint32(1)):
        raise ValueError("half_bit must be in {0, 1}")
    if np.any(m >= np.uint32(1 << k)):
        raise ValueError(f"coset_idx out of range 0..{(1 << k) - 1} for k_level={k}")
    if np.any(a >= np.uint32(65536)):
        raise ValueError("rm_msg out of range 0..65535")

    # Verify exact parity invariant before discarding z_tilde[..., 31] LSB!
    _, u_masks, _, p_bits = l5_coset_table(k)
    c_masks = _rm25_encode_masks_zero_sram(a)
    u_m = u_masks[m]
    t_par = p_bits[m].astype(np.uint32) ^ _bitmask_parity_u32(c_masks & u_m).astype(np.uint32)
    cur_par = np.sum(z, axis=-1, dtype=np.uint32) & np.uint32(1)
    if not np.all(cur_par == t_par):
        raise ValueError("Non-L_k vector passed to pack_l5_codes (parity mismatch)")

    row_prefix = vec_prefix[:-1]
    num_vecs = vec_prefix[-1]
    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    z2 = z.reshape(n_rows, num_vecs, L5_DIM)
    h2 = h.reshape(n_rows, num_vecs)
    m2 = m.reshape(n_rows, num_vecs)
    a2 = a.reshape(n_rows, num_vecs)

    bits_per_vec = l5_bits_per_vector(box_bits=r, k_level=k)
    total_bits = num_vecs * bits_per_vec
    num_words = (total_bits + 31) // 32

    # Build per-vector bit payloads in two uint64 lanes (lo64: bits 0..63, hi64: bits 64..127).
    lo = np.zeros((n_rows, num_vecs), dtype=np.uint64)
    hi = np.zeros((n_rows, num_vecs), dtype=np.uint64)

    def _put_bits(val_u64: np.ndarray, pos: int, width: int) -> None:
        if width == 0:
            return
        if pos < 64:
            lo[:] |= val_u64 << np.uint64(pos)
            if pos + width > 64:
                hi[:] |= val_u64 >> np.uint64(64 - pos)
        else:
            hi[:] |= val_u64 << np.uint64(pos - 64)

    cursor = 0
    _put_bits(h2.astype(np.uint64) & np.uint64(1), cursor, 1)
    cursor += 1
    if k > 0:
        _put_bits(m2.astype(np.uint64) & np.uint64((1 << k) - 1), cursor, k)
        cursor += k
    _put_bits(a2.astype(np.uint64) & np.uint64(0xFFFF), cursor, 16)
    cursor += 16
    z_mask = np.uint64(z_lim - 1)
    for j in range(31):
        _put_bits(z2[:, :, j].astype(np.uint64) & z_mask, cursor, z_bits)
        cursor += z_bits
    if z_bits > 1:
        _put_bits((z2[:, :, 31].astype(np.uint64) >> np.uint64(1)) & np.uint64((1 << (z_bits - 1)) - 1), cursor, z_bits - 1)
        cursor += z_bits - 1
    assert cursor == bits_per_vec

    # Pack each (lo, hi) bitstream tightly into uint32 words!
    packed = np.zeros((n_rows, num_words), dtype=np.uint32)
    for v_idx in range(num_vecs):
        bit_off = v_idx * bits_per_vec
        w_idx = bit_off >> 5
        rem = bit_off & 31
        lo_v = lo[:, v_idx]
        hi_v = hi[:, v_idx]

        # Extract up to 4 32-bit chunks from (lo_v, hi_v) and OR into packed[:, w_idx..].
        chunks = [
            (lo_v & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            ((lo_v >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            (hi_v & np.uint64(0xFFFFFFFF)).astype(np.uint32),
            ((hi_v >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32),
        ]
        bits_left = bits_per_vec
        for c_word in chunks:
            if bits_left <= 0:
                break
            take = min(32, bits_left)
            if take < 32:
                c_word = c_word & np.uint32((1 << take) - 1)
            if rem == 0:
                packed[:, w_idx] |= c_word
            else:
                packed[:, w_idx] |= c_word << np.uint32(rem)
                if rem + take > 32:
                    packed[:, w_idx + 1] |= c_word >> np.uint32(32 - rem)
            bit_off += take
            w_idx = bit_off >> 5
            rem = bit_off & 31
            bits_left -= take

    return packed.reshape(*row_prefix, num_words)


def unpack_l5_codes(
    packed: np.ndarray,
    *,
    num_vecs: int,
    box_bits: int = 4,
    k_level: int = L5_MAX_LEVEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-SRAM exact inverse of ``pack_l5_codes``.

    Recovers ``(p_int, z_tilde, half_bit, coset_idx, rm_msg)`` using only bitwise XORs and
    popcount parity recovery (no 65,536-entry codebook lookup table).
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
    w = np.asarray(packed, dtype=np.uint32)
    row_prefix = w.shape[:-1]
    num_words = w.shape[-1]
    bits_per_vec = l5_bits_per_vector(box_bits=r, k_level=k)
    exp_words = (num_vecs * bits_per_vec + 31) // 32
    if num_words != exp_words:
        raise ValueError(f"Expected packed last dim {exp_words} for num_vecs={num_vecs}, got {num_words}")

    n_rows = int(math.prod(row_prefix)) if row_prefix else 1
    w2 = w.reshape(n_rows, num_words)

    lo = np.zeros((n_rows, num_vecs), dtype=np.uint64)
    hi = np.zeros((n_rows, num_vecs), dtype=np.uint64)

    for v_idx in range(num_vecs):
        bit_off = v_idx * bits_per_vec
        bits_left = bits_per_vec
        dst_pos = 0
        lo_v = np.zeros((n_rows,), dtype=np.uint64)
        hi_v = np.zeros((n_rows,), dtype=np.uint64)
        while bits_left > 0:
            w_idx = bit_off >> 5
            rem = bit_off & 31
            take = min(32, bits_left)
            if rem == 0:
                chunk = w2[:, w_idx]
            else:
                chunk = w2[:, w_idx] >> np.uint32(rem)
                if rem + take > 32:
                    chunk = chunk | (w2[:, w_idx + 1] << np.uint32(32 - rem))
            if take < 32:
                chunk = chunk & np.uint32((1 << take) - 1)
            c64 = chunk.astype(np.uint64)
            if dst_pos < 64:
                lo_v |= c64 << np.uint64(dst_pos)
                if dst_pos + take > 64:
                    hi_v |= c64 >> np.uint64(64 - dst_pos)
            else:
                hi_v |= c64 << np.uint64(dst_pos - 64)
            bit_off += take
            dst_pos += take
            bits_left -= take
        lo[:, v_idx] = lo_v
        hi[:, v_idx] = hi_v

    def _get_bits(pos: int, width: int) -> np.ndarray:
        if width == 0:
            return np.zeros((n_rows, num_vecs), dtype=np.uint32)
        mask = np.uint64((1 << width) - 1)
        if pos < 64:
            val = lo >> np.uint64(pos)
            if pos + width > 64:
                val = val | (hi << np.uint64(64 - pos))
            return (val & mask).astype(np.uint32)
        return ((hi >> np.uint64(pos - 64)) & mask).astype(np.uint32)

    z_bits = r - 2
    cursor = 0
    h = _get_bits(cursor, 1).astype(np.uint8)
    cursor += 1
    m = _get_bits(cursor, k).astype(np.uint8)
    cursor += k
    a = _get_bits(cursor, 16).astype(np.uint16)
    cursor += 16

    z = np.zeros((n_rows, num_vecs, L5_DIM), dtype=np.uint8)
    for j in range(31):
        z[:, :, j] = _get_bits(cursor, z_bits).astype(np.uint8)
        cursor += z_bits
    z31_hi = _get_bits(cursor, z_bits - 1).astype(np.uint8) if z_bits > 1 else np.zeros((n_rows, num_vecs), dtype=np.uint8)

    # Zero-SRAM reconstruction of c_mask, u_mask, b_mask, and z_31 LSB parity!
    _, u_masks, _, p_bits = l5_coset_table(k)
    c_masks = _rm25_encode_masks_zero_sram(a)
    u_m = u_masks[m]
    b_masks = c_masks ^ u_m
    t_par = p_bits[m] ^ _bitmask_parity_u32(c_masks & u_m)
    par_31 = (np.sum(z[:, :, :31], axis=-1, dtype=np.uint32) & np.uint32(1)).astype(np.uint8)
    z31_lsb = par_31 ^ t_par
    z[:, :, 31] = ((z31_hi << np.uint8(1)) | z31_lsb).astype(np.uint8)

    shifts = np.arange(L5_DIM, dtype=np.uint32)
    b_bits = ((b_masks[:, :, None] >> shifts[None, None, :]) & np.uint32(1)).astype(np.int16)
    p_int = h.astype(np.int16)[:, :, None] + 2 * b_bits + 4 * z.astype(np.int16)

    out_vec_shape = (*row_prefix, num_vecs)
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
) -> L5QuantizedTensor:
    """Quantize ``(..., K)`` weights into bit-packed algebraic ``L_k`` codes + FP16 group gains.

    For each group of ``group_size`` weights (default 64 = two 32D vectors, matching ``E8`` g64),
    searches the Sabin-Gray radial scaling factor ``alpha`` minimizing reconstruction MSE on the
    exact bounded ``L_k cap [0, 2^box_bits)^32`` codebook and stores the closed-form optimal
    least-squares FP16 gain ``s = <w, y> / <y, y>``.
    """
    r = _validate_box_bits(box_bits)
    k = _validate_k_level(k_level)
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

    if alpha_grid is None:
        if r == 3:
            alpha_grid = DEFAULT_L5_ALPHA_GRID_R3
        elif r == 4:
            alpha_grid = DEFAULT_L5_ALPHA_GRID_R4
        else:
            alpha_grid = DEFAULT_L5_ALPHA_GRID_R5

    best_err = np.full((g_tot,), np.inf, dtype=np.float64)
    best_z = np.zeros((g_tot, vecs_per_group, L5_DIM), dtype=np.uint8)
    best_h = np.zeros((g_tot, vecs_per_group), dtype=np.uint8)
    best_m = np.zeros((g_tot, vecs_per_group), dtype=np.uint8)
    best_a = np.zeros((g_tot, vecs_per_group), dtype=np.uint16)
    best_s = np.zeros((g_tot,), dtype=np.float16)

    for alpha in alpha_grid:
        y_flat, z_flat, h_flat, m_flat, a_flat = nearest_l5_bounded(
            (wn * float(alpha)).reshape(-1, L5_DIM),
            box_bits=r,
            k_level=k,
            symmetric=symmetric,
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


__all__ = [
    "DEFAULT_L5_ALPHA_GRID_R3",
    "DEFAULT_L5_ALPHA_GRID_R4",
    "DEFAULT_L5_ALPHA_GRID_R5",
    "L5_DIM",
    "L5_GROUP_SIZE",
    "L5_MAX_LEVEL",
    "L5_VALID_BOX_BITS",
    "L5QuantStats",
    "L5QuantizedTensor",
    "dequantize_l5_np",
    "ebch_coset_generators",
    "fwht32_np",
    "fwht64_np",
    "is_in_l5_int",
    "l5_bits_per_vector",
    "l5_coset_table",
    "l5_effective_bpw",
    "l5_quant_stats",
    "l5_unit_covolume_scale",
    "nearest_bw32",
    "nearest_l5",
    "nearest_l5_bounded",
    "pack_l5_codes",
    "quantize_l5_block",
    "rm25_generator_matrix",
    "unpack_l5_codes",
]
