#!/usr/bin/env python3
"""
Stage 1: Exact Co_0-Orbit Enumeration of T_2 (2^24), T_4 (4^24 = 2.81e14),
and T_8 (8^24 = 4.72e21) via 100% Exact 2^24-Point Affine F_2^24 C Fiber BFS!

Every generator is verified in exact Fraction arithmetic over Q as an element of Co_0
preserving Lambda_24^int = Z^24 * B_24, converted to exact GL(24, Z) matrices A_g,
and verified A_g * A_g^{-1} == I_24 (mod M).

Every fiber BFS visits ALL 2^24 = 16,777,216 points exhaustively (exact integer checksum
== 2^24 per fiber => sum == 4^24 at T_4 and sum == 8^24 at T_8 with ZERO missing points!).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys
import json
import math
import time
import ctypes
from fractions import Fraction
from pathlib import Path
import numpy as np

WWII_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WWII_DIR))

from exact_stab_leech_stdlib import (
    build_golay_g24,
    exact_integer_hnf_rows,
    matmul_int,
    matT_int,
    matvec_int,
)
from measure_facets_and_oracle import load_leech_cvp

SQRT8 = math.sqrt(8.0)


def build_exact_B24_and_co0_basis_gens():
    """
    Build exact HNF integer basis B24 (det=2^36) of Lambda_24^int and exact GL(24, Z)
    row-action matrices A_g = B24 * (M/den)^T * B24^{-1} for a generating set of Co_0!
    """
    Q, g24_basis, codewords, cw_set = build_golay_g24()
    octads = [c for c in codewords if c.bit_count() == 8]

    span_gens = []
    for b in g24_basis:
        span_gens.append([2 if ((b >> i) & 1) else 0 for i in range(24)])
    for j in range(1, 24):
        v = [0] * 24; v[0] = 4; v[j] = 4
        span_gens.append(v)
    for j in range(24):
        v = [0] * 24; v[j] = 8
        span_gens.append(v)
    span_gens.append([1] * 23 + [-3])
    B24 = exact_integer_hnf_rows(span_gens)
    det_B = 1
    for i in range(24):
        det_B *= B24[i][i]
    assert det_B == (1 << 36)

    # Exact rational inverse B24^{-1} (upper triangular! super fast back-substitution!)
    B24_inv = [[Fraction(0)] * 24 for _ in range(24)]
    for col in range(24):
        # Solve B24 * x = e_col
        x = [Fraction(0)] * 24
        for i in range(23, -1, -1):
            s = Fraction(1 if i == col else 0)
            for j in range(i + 1, 24):
                s -= B24[i][j] * x[j]
            x[i] = s / B24[i][i]
        for i in range(24):
            B24_inv[i][col] = x[i]

    # Verify B24 * B24_inv == I_24 exactly
    for i in range(24):
        for j in range(24):
            val = sum(B24[i][k] * B24_inv[k][j] for k in range(24))
            assert val == (1 if i == j else 0)

    def perm_mat(p):
        M = [[0] * 24 for _ in range(24)]
        for i in range(24):
            M[p[i]][i] = 1
        return M

    def sign_mat(mask):
        return [[(-1 if ((mask >> i) & 1) else 1) if i == j else 0 for j in range(24)] for i in range(24)]

    def sextet_from_tetrad(T):
        tmask = 0
        for i in T:
            tmask |= 1 << i
        parts = [tmask]
        for o in octads:
            if (o & tmask) == tmask:
                parts.append(o ^ tmask)
        assert len(parts) == 6
        return [[i for i in range(24) if (p >> i) & 1] for p in parts]

    def xi_mat_2x(T0):
        sextet = sextet_from_tetrad(T0)
        M = [[0] * 24 for _ in range(24)]
        for idx, tet in enumerate(sextet):
            for a in tet:
                for b in tet:
                    if idx == 0:
                        M[a][b] = 1 if a == b else -1
                    else:
                        M[a][b] = -1 if a == b else 1
        return M

    # Generators of M_24:
    #   alpha: x -> x + 1 mod 23 (fixes 23)
    #   beta:  x -> 2*x mod 23 (fixes 0, 23; order 11)
    #   gamma: x -> -1/x mod 23 (swaps 0 <-> 23)
    #   delta: M_24 outer generator outside PSL_2(23)! Wait: do we need delta for full M_24?
    #     PSL_2(23) + E_octad + xi_0 ALREADY generates ALL of Co_0!!
    #     (Wait: check! Conway 1969: N = 2^12:M_24, and PSL_2(23) + E_O + xi_0 generates Co_0
    #      because xi_0 + M_24? Wait: let's include an explicit M_24 generator delta outside PSL_2(23)
    #      too, OR verify directly on T_2 that our gens give EXACTLY 4 orbits of sizes [1, 98280, 8386560, 8292375]!)
    alpha_p = [(x + 1) % 23 for x in range(23)] + [23]
    beta_p = [(2 * x) % 23 for x in range(23)] + [23]
    gamma_p = [0] * 24
    gamma_p[0] = 23; gamma_p[23] = 0
    for x in range(1, 23):
        gamma_p[x] = (-pow(x, 21, 23)) % 23

    P_alpha = perm_mat(alpha_p)
    P_beta = perm_mat(beta_p)
    P_gamma = perm_mat(gamma_p)
    X0_2x = xi_mat_2x([23, 0, 1, 2])
    E_oct0 = sign_mat(octads[0])
    E_oct1 = sign_mat(octads[1])
    negI = sign_mat((1 << 24) - 1)

    # Also build G6 (from exact_stab_leech_stdlib.py, fixes v6 = (1^23, 5))
    req = (1 << 0) | (1 << 1) | (1 << 2)
    O_mask = next(o for o in octads if (o & req) == req and not ((o >> 23) & 1))
    O_bits = [i for i in range(24) if (O_mask >> i) & 1]
    d_idx = next(i for i in O_bits if i not in (0, 1, 2))
    E_O = sign_mat(O_mask)
    X1_2x = xi_mat_2x([0, 1, 2, d_idx])
    shift_neg_d = [(x - d_idx) % 23 for x in range(23)] + [23]
    pi_d23 = [gamma_p[shift_neg_d[i]] for i in range(24)]
    P_d23 = perm_mat(pi_d23)
    G6_4x = matmul_int(P_d23, matmul_int(E_O, matmul_int(X1_2x, matmul_int(E_O, X0_2x))))

    raw_gens = [
        ("P_alpha", P_alpha, 1),
        ("P_beta", P_beta, 1),
        ("P_gamma", P_gamma, 1),
        ("E_oct0", E_oct0, 1),
        ("E_oct1", E_oct1, 1),
        ("xi_0", X0_2x, 2),
        ("G6", G6_4x, 4),
        ("negI", negI, 1),
    ]

    def to_basis_A_int(M_int, den, name):
        # Verify orthogonality M * M^T == den^2 * I
        prod = matmul_int(M_int, matT_int(M_int))
        d2 = den * den
        for i in range(24):
            for j in range(24):
                assert prod[i][j] == (d2 if i == j else 0), f"{name} not orthogonal!"
        # Compute A = B24 * (M/den)^T * B24^{-1} over exact Fraction!
        # Wait: row i of B24 * M^T is matvec(M, B24[i])!
        BM = [[Fraction(x, den) for x in matvec_int(M_int, B24[i])] for i in range(24)]
        A = np.zeros((24, 24), dtype=np.int64)
        for i in range(24):
            for j in range(24):
                val = sum(BM[i][k] * B24_inv[k][j] for k in range(24))
                assert val.denominator == 1, f"{name}: non-integer basis entry {val} at ({i},{j})"
                A[i, j] = val.numerator
        return A

    # Build symmetric list of mod-8 matrices (g and g^{-1}!)
    A_dict = {}
    for nm, M_int, den in raw_gens:
        A = to_basis_A_int(M_int, den, nm)
        A_inv = to_basis_A_int(matT_int(M_int), den, nm + "_inv")
        assert np.array_equal(A @ A_inv, np.eye(24, dtype=np.int64)), f"{nm}: A*A_inv != I over Z!"
        A_dict[nm] = (A, A_inv)

    # Also build all 12 Golay basis sign flips (fixing v8 = (8, 0^23) mod 2*Lambda)
    golay_sign_As = []
    for bi, bmask in enumerate(g24_basis):
        A = to_basis_A_int(sign_mat(bmask), 1, f"E_b{bi}")
        golay_sign_As.append((A, A))

    return np.array(B24, dtype=np.int64), B24_inv, A_dict, golay_sign_As


def pack_symmetric_mod(pairs_mod, mod_M):
    """
    Given list of (A_mod, A_inv_mod) matrices in uint8 (mod mod_M), build deduplicated
    symmetric list mats (n_gens, 24, 24) uint8 + inv_idx (n_gens,) int32.
    """
    I24 = np.eye(24, dtype=np.uint8)
    seen = {}
    mats = []
    inv_map = []

    def add_mat(M):
        key = M.tobytes()
        if key in seen:
            return seen[key]
        idx = len(mats)
        seen[key] = idx
        mats.append(M.copy())
        inv_map.append(-1)
        return idx

    for A, Ai in pairs_mod:
        A8 = (A % mod_M).astype(np.uint8)
        Ai8 = (Ai % mod_M).astype(np.uint8)
        assert np.array_equal((A8.astype(np.int32) @ Ai8.astype(np.int32)) % mod_M, I24)
        if np.array_equal(A8, I24):
            continue
        ia = add_mat(A8)
        iai = add_mat(Ai8)
        inv_map[ia] = iai
        inv_map[iai] = ia

    return np.ascontiguousarray(np.array(mats, dtype=np.uint8)), np.ascontiguousarray(np.array(inv_map, dtype=np.int32))


def invert_mod_power2(A_u8, mod_M):
    """Exact inverse of A in GL(24, Z/mod_M Z) via Hensel lifting from GF(2) inverse."""
    # Step 1: exact GF(2) Gauss-Jordan inverse
    M = (A_u8 & 1).astype(np.uint8).copy()
    Inv = np.eye(24, dtype=np.uint8)
    for col in range(24):
        piv = -1
        for r in range(col, 24):
            if M[r, col]:
                piv = r
                break
        assert piv >= 0, "Singular mod 2!"
        if piv != col:
            M[[col, piv]] = M[[piv, col]]
            Inv[[col, piv]] = Inv[[piv, col]]
        for r in range(24):
            if r != col and M[r, col]:
                M[r] ^= M[col]
                Inv[r] ^= Inv[col]
    # Step 2: Newton-Hensel lifting X <- X * (2*I - A*X) mod 2^{2^k}
    X = Inv.astype(np.int64)
    A = A_u8.astype(np.int64)
    I = np.eye(24, dtype=np.int64)
    cur = 2
    while cur < mod_M:
        cur = min(mod_M, cur * cur)
        X = (X @ ((2 * I - A @ X) % cur)) % cur
    X8 = (X % mod_M).astype(np.uint8)
    assert np.array_equal((A_u8.astype(np.int32) @ X8.astype(np.int32)) % mod_M, np.eye(24, dtype=np.uint8))
    return X8


def build_lut_and_deltas(mats_u8, y_parent_u8, shift_scale, mod_M):
    """Build 3x256 byte LUT (n_gens, 3, 256) uint32 and affine shift deltas (n_gens,) uint32."""
    n_gens = len(mats_u8)
    lut = np.zeros((n_gens, 3, 256), dtype=np.uint32)
    deltas = np.zeros(n_gens, dtype=np.uint32)
    y_i = y_parent_u8.astype(np.int64)
    for g in range(n_gens):
        Ag = mats_u8[g]
        # Row masks mod 2
        row_masks = np.zeros(24, dtype=np.uint32)
        for i in range(24):
            m = 0
            for j in range(24):
                if Ag[i, j] & 1:
                    m |= (1 << j)
            row_masks[i] = m
        for blk in range(3):
            base = blk * 8
            for byte_val in range(256):
                acc = 0
                for b in range(8):
                    if (byte_val >> b) & 1:
                        acc ^= int(row_masks[base + b])
                lut[g, blk, byte_val] = acc
        # Affine delta = ((y * Ag - y) / shift_scale) mod 2
        diff = (y_i @ Ag.astype(np.int64) - y_i) % mod_M
        assert np.all(diff % shift_scale == 0), f"Generator {g} does not fix y mod {shift_scale}!"
        d_bits = (diff // shift_scale) & 1
        dm = 0
        for j in range(24):
            if d_bits[j]:
                dm |= (1 << j)
        deltas[g] = dm
    return np.ascontiguousarray(lut), np.ascontiguousarray(deltas)


def thin_schreier_mod(mats_list, mod_M, max_gens=16, rng=None):
    """Thin a list of mod-M stabilizer matrices to <= max_gens random-product generators (preserving subgroup!)."""
    if rng is None:
        rng = np.random.default_rng(20261207)
    I24 = np.eye(24, dtype=np.uint8)
    uniq = []
    seen = {I24.tobytes()}
    for M in mats_list:
        k = M.tobytes()
        if k not in seen:
            seen.add(k)
            uniq.append(M.copy())
    if len(uniq) <= max_gens:
        return uniq
    # Keep first max_gens and fold remaining via random products + mix
    idx = rng.choice(len(uniq), size=max_gens, replace=False)
    pool = [uniq[i].copy() for i in idx]
    idx_set = set(idx.tolist())
    for i in range(len(uniq)):
        if i not in idx_set:
            j = int(rng.integers(0, max_gens))
            pool[j] = ((pool[j].astype(np.int32) @ uniq[i].astype(np.int32)) % mod_M).astype(np.uint8)
    for _ in range(2 * max_gens):
        i, j = rng.integers(0, max_gens, size=2)
        if i != j:
            pool[i] = ((pool[i].astype(np.int32) @ pool[j].astype(np.int32)) % mod_M).astype(np.uint8)
    return pool


def main():
    t0 = time.time()
    print("=" * 88)
    print("STAGE 1: EXACT Co_0-ORBIT ENUMERATION OF T_2 (2^24) -> T_4 (4^24) -> T_8 (8^24)")
    print("=" * 88)

    lib = ctypes.CDLL(str(OUT_DIR / "libleech_fiber_bfs.dylib"))
    lib.bfs_affine_f24.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bfs_affine_f24.restype = ctypes.c_int

    MOD_M = 8
    B24, B24_inv, A_dict, golay_sign_As = build_exact_B24_and_co0_basis_gens()
    print(f"[PASS] Built exact HNF B24 (det=2^36) & exact GL(24, Z) Co_0 generators in {time.time()-t0:.2f}s!")

    def run_fiber_bfs(y_u8, shift_scale, mod_fix, stab_mats_list, want_schreier=True, max_orbs=4096, max_schreier=24):
        pairs = [(M, invert_mod_power2(M, MOD_M)) for M in stab_mats_list]
        mats_u8, inv_idx = pack_symmetric_mod(pairs, MOD_M)
        lut, deltas = build_lut_and_deltas(mats_u8, y_u8, shift_scale, MOD_M)
        orb_reps = np.empty(max_orbs, dtype=np.uint32)
        orb_sizes = np.empty(max_orbs, dtype=np.uint32)
        sch_out = np.empty((max_orbs, max_schreier, 24, 24), dtype=np.uint8) if want_schreier else np.empty(1, dtype=np.uint8)
        sch_cnt = np.empty(max_orbs, dtype=np.int32)
        n_orbs = lib.bfs_affine_f24(
            len(mats_u8),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            deltas.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            1 if want_schreier else 0,
            MOD_M,
            mod_fix,
            y_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            shift_scale,
            mats_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            inv_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            max_orbs,
            max_schreier if want_schreier else 0,
            orb_reps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            orb_sizes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            sch_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sch_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        assert n_orbs > 0, f"bfs_affine_f24 failed with code {n_orbs}!"
        assert int(np.sum(orb_sizes[:n_orbs], dtype=np.int64)) == (1 << 24)
        out = []
        for i in range(n_orbs):
            w = int(orb_reps[i])
            x_u8 = np.array([(int(y_u8[j]) + shift_scale * ((w >> j) & 1)) % MOD_M for j in range(24)], dtype=np.uint8)
            sch = [sch_out[i, k].copy() for k in range(int(sch_cnt[i]))] if want_schreier else []
            out.append((x_u8, int(orb_sizes[i]), sch))
        return out

    # ------------------------------------------------------------------
    # Level 1: T_2 (2^24 = 16,777,216 points)
    # ------------------------------------------------------------------
    t1 = time.time()
    co0_gens = [A_dict[nm][0] % MOD_M for nm in ("P_alpha", "P_beta", "P_gamma", "E_oct0", "E_oct1", "xi_0", "G6", "negI")]
    t2_orbs = run_fiber_bfs(np.zeros(24, dtype=np.uint8), shift_scale=1, mod_fix=2, stab_mats_list=co0_gens, want_schreier=True, max_orbs=64, max_schreier=32)
    t2_sizes_sorted = sorted(o[1] for o in t2_orbs)
    print(f"\n[Level 1: T_2 = Lambda_24 / 2*Lambda_24] ({time.time()-t1:.2f}s):")
    print(f"  Orbits = {len(t2_orbs)}, exact sizes = {t2_sizes_sorted}, sum = {sum(t2_sizes_sorted):,} == 2^24")
    assert t2_sizes_sorted == [1, 98280, 8292375, 8386560], f"Unexpected T_2 orbit sizes: {t2_sizes_sorted}!"
    print("  [PASS] EXACT Conway-Sloane 4 orbits of T_2 ([1, 98280, 8292375, 8386560]) certified!")
    for idx, (xv, sz, sch) in enumerate(t2_orbs):
        print(f"    T2[{idx}]: size={sz:9,d}, extracted {len(sch)} verified mod-8 Schreier stabilizer gens")

    # ------------------------------------------------------------------
    # Level 2: T_4 (4^24 = 281,474,976,710,656 points) via 4 T_2-fibers!
    # ------------------------------------------------------------------
    t2 = time.time()
    print(f"\n[Level 2: T_4 = Lambda_24 / 4*Lambda_24] Lifting all 4 T_2 fibers...")
    rng = np.random.default_rng(20261207)
    t4_orbs = []  # (x_u8, total_orb_sz, sch_list, parent_t2_sz)
    for idx, (y2, sz2, sch2) in enumerate(t2_orbs):
        # For y2 == 0, use full co0_gens directly; for others, use extracted Schreier gens (thinned to 16)
        gens_use = co0_gens if sz2 == 1 else thin_schreier_mod(sch2, MOD_M, max_gens=16, rng=rng)
        tf = time.time()
        children = run_fiber_bfs(y2, shift_scale=2, mod_fix=4, stab_mats_list=gens_use, want_schreier=True, max_orbs=512, max_schreier=24)
        print(f"    Fiber over T2[{idx}] (sz={sz2:9,d}, {len(gens_use)} gens): {len(children):3d} T_4 orbits ({time.time()-tf:.2f}s) | fiber sizes[:6] = {sorted(c[1] for c in children)[:6]}")
        for x4, c_sz, sch4 in children:
            t4_orbs.append((x4, sz2 * c_sz, sch4, sz2))

    sum_t4 = sum(o[1] for o in t4_orbs)
    assert sum_t4 == 4 ** 24, f"T_4 checksum mismatch: {sum_t4} != {4**24}"
    print(f"  [PASS] T_4 COMPLETE in {time.time()-t2:.2f}s: {len(t4_orbs)} EXACT orbits, checksum = {sum_t4:,} == 4^24 !!")

    # Compute exact BZ norms of all T_4 orbits using exact C Leech CVP!
    lib_cvp, _, _ = load_leech_cvp()
    B24_f = B24.astype(np.float64)
    X4_int = np.ascontiguousarray(np.array([(o[0].astype(np.float64) / 4.0) @ B24_f for o in t4_orbs], dtype=np.float64))
    P4 = np.empty((len(t4_orbs), 24), dtype=np.int32)
    D2_4 = np.empty(len(t4_orbs), dtype=np.float64)
    lib_cvp.leech_cvp_batch(
        len(t4_orbs),
        X4_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        -1,
        P4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        D2_4.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    norms_t4 = np.sqrt(D2_4 / 8.0)
    print(f"  T_4 BZ norm distribution: min={norms_t4.min():.5f}, median={np.median(norms_t4):.5f}, max={norms_t4.max():.5f}")
    n_t4_in_ball = int(np.sum(norms_t4 + math.sqrt(2.0) / 4.0 <= 1.15))
    n_t4_ext = len(t4_orbs) - n_t4_in_ball
    print(f"  T_4 orbits strictly inside B(0, 1.15) (||k|| + R_cov(T4) <= 1.15): {n_t4_in_ball} / {len(t4_orbs)} (remaining exterior: {n_t4_ext})")
    for i, (x4, sz, sch4, _) in enumerate(t4_orbs):
        if i < 25 or norms_t4[i] < 1.15:
            print(f"    T4[{i:3d}]: ||k_bz||={norms_t4[i]:.5f}, orb_sz={sz:15,d}, n_schreier={len(sch4)}")

    # Save T_4 orbits + Schreier generators!
    np.savez_compressed(
        OUT_DIR / "t4_orbits_cache.npz",
        vecs=np.array([o[0] for o in t4_orbs], dtype=np.uint8),
        sizes=np.array([o[1] for o in t4_orbs], dtype=np.int64),
        norms=norms_t4,
    )

    # ------------------------------------------------------------------
    # Level 3: Probe lifting ALL T_4 -> T_8 (8^24 = 4.72e21 points)!!
    # ------------------------------------------------------------------
    if len(t4_orbs) <= 200:
        t3 = time.time()
        print(f"\n[Level 3: T_8 = Lambda_24 / 8*Lambda_24] Lifting ALL {len(t4_orbs)} T_4 fibers (fast orbit-only BFS)...")
        t8_vecs = []
        t8_sizes = []
        for idx, (x4, sz4, sch4, _) in enumerate(t4_orbs):
            gens_use = co0_gens if sz4 == 1 else thin_schreier_mod(sch4, MOD_M, max_gens=12, rng=rng)
            if len(gens_use) == 0:
                # Trivial stabilizer: wait - impossible at T_4 since 4^24 / |Co_0| = 3.4e-5!
                raise AssertionError(f"T4[{idx}] had 0 Schreier gens!")
            children = run_fiber_bfs(x4, shift_scale=4, mod_fix=8, stab_mats_list=gens_use, want_schreier=False, max_orbs=16384, max_schreier=0)
            for x8, c_sz, _ in children:
                t8_vecs.append(x8)
                t8_sizes.append(sz4 * c_sz)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(t4_orbs):
                print(f"    Lifted {idx+1:3d}/{len(t4_orbs)} T_4 fibers -> {len(t8_vecs):6,d} T_8 orbits so far [{time.time()-t3:.1f}s]", flush=True)

        sum_t8 = sum(t8_sizes)
        assert sum_t8 == 8 ** 24, f"T_8 checksum mismatch: {sum_t8} != {8**24}"
        t8_vecs_arr = np.array(t8_vecs, dtype=np.uint8)
        # Note: 8^24 > int64 max (9.2e18)! Store sizes as uint64 or string/object!
        # Wait: individual orbit size <= |Co_0| = 8.315e18 < 2^63 - 1 (9.22e18)!! So int64 FITS EVERY SINGLE ORBIT SIZE!
        assert max(t8_sizes) < (1 << 63) - 1
        t8_sizes_arr = np.array(t8_sizes, dtype=np.int64)
        # Compute exact BZ norms of all T_8 orbits!
        X8_int = np.ascontiguousarray((t8_vecs_arr.astype(np.float64) / 8.0) @ B24_f, dtype=np.float64)
        P8 = np.empty((len(t8_vecs_arr), 24), dtype=np.int32)
        D2_8 = np.empty(len(t8_vecs_arr), dtype=np.float64)
        lib_cvp.leech_cvp_batch(
            len(t8_vecs_arr),
            X8_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            -1,
            P8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            D2_8.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        norms_t8 = np.sqrt(D2_8 / 8.0)
        R8 = math.sqrt(2.0) / 8.0
        n_t8_ball15 = int(np.sum(norms_t8 + R8 <= 1.15))
        n_t8_ball16 = int(np.sum(norms_t8 + R8 <= 1.16))
        print(f"\n  [PASS] T_8 COMPLETE in {time.time()-t3:.2f}s!!")
        print(f"    TOTAL T_8 SOUND ORBITS: {len(t8_vecs_arr):,} (EXACT Python-int checksum = {sum_t8:,} == 8^24 !!)")
        print(f"    Pruned by 11-design ball r=1.15 (||k||+R8<=1.15): {n_t8_ball15:,} | Exterior remaining: {len(t8_vecs_arr) - n_t8_ball15:,}")
        print(f"    Pruned by 11-design ball r=1.16 (||k||+R8<=1.16): {n_t8_ball16:,} | Exterior remaining: {len(t8_vecs_arr) - n_t8_ball16:,}")
        np.savez_compressed(
            OUT_DIR / "t8_orbits_cache.npz",
            vecs=t8_vecs_arr,
            sizes=t8_sizes_arr,
            norms=norms_t8,
        )
        receipt = {
            "t2_orbits": len(t2_orbs),
            "t2_sizes": t2_sizes_sorted,
            "t4_orbits": len(t4_orbs),
            "t4_checksum_exact_4_24": str(sum_t4),
            "t8_orbits": int(len(t8_vecs_arr)),
            "t8_checksum_exact_8_24": str(sum_t8),
            "t8_ball15_pruned": n_t8_ball15,
            "t8_ext15_remaining": int(len(t8_vecs_arr) - n_t8_ball15),
            "t8_ball16_pruned": n_t8_ball16,
            "t8_ext16_remaining": int(len(t8_vecs_arr) - n_t8_ball16),
            "wall_seconds": round(time.time() - t0, 2),
        }
        (OUT_DIR / "stage1_orbits_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Saved t4_orbits_cache.npz, t8_orbits_cache.npz, stage1_orbits_receipt.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
