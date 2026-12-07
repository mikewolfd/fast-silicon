#!/usr/bin/env python3
"""
EXACT RATIONAL FACE-ORBIT RECURSION FOR THE 15D NORM-12 FACET F_{v_12} OF BW_16!

Computes 100% EXACT rational:
  - Complete Sym(F_{v_12})-orbit face lattice of F_{v_12} (k = 15 down to 0)
  - Exact rational Vol_15(F_{v_12}) / sqrt(3) and M_2(F_{v_12}) / sqrt(3)
  - Exact rational volume fraction theta_12 and transverse second moment E_{F_12}[||y||^2]
  - Exact proof that P_828 == F_{v_12} (verifying every vertex orbit satisfies all 65,760 Voronoi inequalities!)
  - Exact rational primal interior witness verification on every active subfacet!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import json
import math
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp

from probe_f12 import enumerate_bw16_relevant_vectors
from probe_f12_deep import lp_max_origin_feasible
from verify_stab_v12_and_facets import build_exact_aut_gens
from probe_face_orbits_f12 import perm_compose, perm_inv, schreier_sims

OUT_DIR = Path(__file__).resolve().parent


# ------------------------------------------------------------------
# Exact Rational & Square-Free Radical Arithmetic
# ------------------------------------------------------------------
def sqfree_sqrt_frac(f: Fraction):
    """For exact f > 0, return (q: Fraction, d: int) with d square-free and q^2 * d == f."""
    assert f > 0
    p = f.numerator
    r = f.denominator
    pr = p * r
    facs = sp.factorint(pr)
    m = 1
    d = 1
    for prime, exp in facs.items():
        m *= prime ** (exp // 2)
        if exp & 1:
            d *= prime
    q = Fraction(m, r)
    assert q * q * d == f
    return q, d


def mul_rad(q1: Fraction, d1: int, q2: Fraction, d2: int):
    """Exact product (q1 * sqrt(d1)) * (q2 * sqrt(d2)) = (q_out, d_out) with d_out square-free."""
    if q1 == 0 or q2 == 0:
        return Fraction(0), 1
    g = math.gcd(d1, d2)
    return q1 * q2 * g, (d1 // g) * (d2 // g)


def exact_linear_solve_frac(A, b):
    """Solve exact square linear system A x = b over Q (Fraction)."""
    n = len(A)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        assert piv is not None, "Singular matrix in exact_linear_solve_frac!"
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        if pv != 1:
            M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][j] - fac * M[col][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


def exact_row_basis_frac(rows, n_cols=16):
    """Select a linearly independent subset of rows (over Q). Returns list of indices into `rows`."""
    pivots = {}  # col -> normalized row
    chosen = []
    for idx, orig_row in enumerate(rows):
        r = [Fraction(x) for x in orig_row]
        for pc in sorted(pivots.keys()):
            fac = r[pc]
            if fac != 0:
                prow = pivots[pc]
                r = [r[j] - fac * prow[j] for j in range(n_cols)]
        for c in range(n_cols):
            if r[c] != 0:
                pv = r[c]
                if pv != 1:
                    r = [x / pv for x in r]
                pivots[c] = r
                chosen.append(idx)
                break
    return chosen


def exact_proj_origin_and_closure(I_set, v12_int, N_all_int):
    """
    Given active facet index set I_set subset {0..827}, compute:
      - k = dim(aff(F)) = 16 - rank([v12] + N_all[I_set])
      - p_F = exact rational projection of 0 onto aff(F) = {v12.y=0, N_i.y=6 for i in I_set}
      - p_F_sq = ||p_F||^2 in Q
      - I_closed = exact canonical closure {i in 0..827 : N_i . y == 6 identically on aff(F)}
    """
    I_list = sorted(I_set)
    cand_rows = [v12_int] + [N_all_int[i] for i in I_list]
    cand_rhs = [Fraction(0)] + [Fraction(6)] * len(I_list)
    basis_pos = exact_row_basis_frac(cand_rows, 16)
    m = len(basis_pos)
    k = 16 - m
    C = [[Fraction(x) for x in cand_rows[p]] for p in basis_pos]
    d = [cand_rhs[p] for p in basis_pos]
    # Solve (C C^T) alpha = d
    G = [[sum(C[a][c] * C[b][c] for c in range(16)) for b in range(m)] for a in range(m)]
    alpha = exact_linear_solve_frac(G, d)
    p_F = [sum(C[a][c] * alpha[a] for a in range(m)) for c in range(16)]
    p_F_sq = sum(x * x for x in p_F)
    # Sanity check: C p_F == d
    for a in range(m):
        assert sum(C[a][c] * p_F[c] for c in range(16)) == d[a]

    # Fast exact closure: check N_i . p_F == 6 AND N_i in rowspace(C)
    # Precompute RREF of C to test rowspace membership cleanly!
    # First filter numerically (or exact dot N_i . p_F == 6!)
    # Even faster: N_i . p_F == 6 in exact Fraction! Wait: p_F has small denom, compute common denom D!
    den = 1
    for x in p_F:
        den = math.lcm(den, x.denominator)
    p_num = np.array([int(x * den) for x in p_F], dtype=object)
    # Vectorized exact integer dot product N_all_int @ p_num == 6 * den!
    # Since entries are small, let's check with float first then confirm exact? No, exact integer dot on 828x16 takes 0.2ms!
    dots_exact = [sum(int(N_all_int[i][c]) * int(p_num[c]) for c in range(16)) for i in range(828)]
    target = 6 * den
    eq_cands = [i for i in range(828) if dots_exact[i] == target]

    # Build RREF of C once to check which eq_cands lie in rowspace(C)
    pivots = {}
    for row in C:
        r = row[:]
        for pc in sorted(pivots.keys()):
            fac = r[pc]
            if fac != 0:
                prow = pivots[pc]
                r = [r[j] - fac * prow[j] for j in range(16)]
        for c in range(16):
            if r[c] != 0:
                pv = r[c]
                if pv != 1:
                    r = [x / pv for x in r]
                pivots[c] = r
                break
    piv_cols = sorted(pivots.keys())

    I_closed = []
    for i in eq_cands:
        if i in I_set:
            I_closed.append(i)
            continue
        r = [Fraction(int(x)) for x in N_all_int[i]]
        for pc in piv_cols:
            fac = r[pc]
            if fac != 0:
                prow = pivots[pc]
                r = [r[j] - fac * prow[j] for j in range(16)]
        if all(x == 0 for x in r):
            I_closed.append(i)

    return k, p_F, p_F_sq, frozenset(I_closed), C


# ------------------------------------------------------------------
# Symmetry Engine: Precomputed Small Stabilizer Tables for O(0.1ms)
# Global G-Orbit Equivalence & Full Stabilizer Computation!
# ------------------------------------------------------------------
def build_symmetry_engine(N_all, aut_gens_f, v12):
    t0 = time.time()
    idx_map = {tuple(row.tolist()): i for i, row in enumerate(N_all)}
    neg_perm = tuple(idx_map[tuple((-row).tolist())] for row in N_all)

    # BFS orbit of v12 on R12
    v0_key = tuple(v12.tolist())
    parent = {v0_key: None}
    queue = [v0_key]
    iq = 0
    while iq < len(queue):
        cur = queue[iq]; iq += 1
        vc = np.array(cur, dtype=np.float64)
        for gi, gf in enumerate(aut_gens_f):
            vn = tuple(np.rint(gf @ vc).astype(np.int64).tolist())
            if vn not in parent:
                parent[vn] = (cur, gi)
                queue.append(vn)
    assert len(parent) == 61440

    def get_rep_f(key):
        chain = []
        k = key
        while parent[k] is not None:
            pk, gi = parent[k]
            chain.append(gi)
            k = pk
        M = np.eye(16)
        for gi in reversed(chain):
            M = aut_gens_f[gi] @ M
        return M

    sym_gens_828 = [neg_perm]
    seen_72 = {neg_perm[:72]}
    for step in [0, 1, 3, 7, 15, 31, 63, 127, 255, 509, 1021, 2003, 5003, 12007, 25013, 40009]:
        cur = queue[step]
        vc = np.array(cur, dtype=np.float64)
        M_cur = get_rep_f(cur)
        for gi in range(len(aut_gens_f)):
            vn = tuple(np.rint(aut_gens_f[gi] @ vc).astype(np.int64).tolist())
            M_nxt = get_rep_f(vn)
            S = M_nxt.T @ aut_gens_f[gi] @ M_cur
            N_img = np.rint(N_all @ S.T).astype(np.int64)
            p828 = tuple(idx_map[tuple(row.tolist())] for row in N_img)
            if p828[:72] not in seen_72:
                seen_72.add(p828[:72])
                sym_gens_828.append(p828)
                if len(sym_gens_828) >= 28:
                    break
        if len(sym_gens_828) >= 28:
            break

    _, _, _, ord_sym = schreier_sims([g[:72] for g in sym_gens_828], 72)
    assert ord_sym == 2903040, f"Expected 2903040, got {ord_sym}"

    # Helper: BFS transversal of a point `pt` under `gens` (828-perms), returning dict y -> perm with perm[pt] == y
    id828 = tuple(range(828))
    def bfs_transversal(pt, gens):
        tr = {pt: id828}
        q = [pt]
        iq_l = 0
        while iq_l < len(q):
            u = q[iq_l]; iq_l += 1
            pu = tr[u]
            for g in gens:
                v = g[u]
                if v not in tr:
                    tr[v] = perm_compose(g, pu)
                    q.append(v)
        return tr

    def extract_stab_gens(pt, gens, tr, expected_ord):
        sg = []
        seen = {id828[:72]}
        for u, ru in tr.items():
            for g in gens:
                v = g[u]
                rv = tr[v]
                sch = perm_compose(perm_inv(rv), perm_compose(g, ru))
                if sch[:72] not in seen:
                    seen.add(sch[:72])
                    sg.append(sch)
                    if len(sg) >= 30:
                        _, _, _, o = schreier_sims([x[:72] for x in sg], 72)
                        if o == expected_ord:
                            return sg
        _, _, _, o = schreier_sims([x[:72] for x in sg], 72)
        assert o == expected_ord, f"Stab({pt}) got ord {o}, expected {expected_ord}"
        return sg

    def enumerate_all_elements(gens, expected_ord):
        """BFS enumerate ALL elements of a small group (<= 4000 elements), as uint16 array (ord, 828)."""
        seen = {id828[:72]: id828}
        q = [id828]
        iq_l = 0
        while iq_l < len(q):
            cur = q[iq_l]; iq_l += 1
            for g in gens:
                nxt = perm_compose(g, cur)
                k72 = nxt[:72]
                if k72 not in seen:
                    seen[k72] = nxt
                    q.append(nxt)
        assert len(q) == expected_ord, f"Expected {expected_ord} elements, enumerated {len(q)}"
        return np.array(q, dtype=np.uint16)

    # 1. Transversal T_B of point 72 (size 756) + ALL 3,840 elements of G_72!
    T_B = bfs_transversal(72, sym_gens_828)
    assert len(T_B) == 756
    G72_gens = extract_stab_gens(72, sym_gens_828, T_B, 3840)
    G72_arr = enumerate_all_elements(G72_gens, 3840)
    T_B_inv = {b: np.array(perm_inv(p), dtype=np.uint16) for b, p in T_B.items()}
    T_B_arr = {b: np.array(p, dtype=np.uint16) for b, p in T_B.items()}

    # 2. Transversal T_A of point 0 (size 72) + G_0 (order 40,320)
    T_A = bfs_transversal(0, sym_gens_828)
    assert len(T_A) == 72
    G0_gens = extract_stab_gens(0, sym_gens_828, T_A, 40320)
    T_A_inv = {a: np.array(perm_inv(p), dtype=np.uint16) for a, p in T_A.items()}
    T_A_arr = {a: np.array(p, dtype=np.uint16) for a, p in T_A.items()}

    # Inside G_0, find the two orbits of size 35 on {0..71}\{0, neg(0)}!
    anti0 = neg_perm[0]
    a_rep1 = next(a for a in range(72) if a != 0 and a != anti0)
    T_01 = bfs_transversal(a_rep1, G0_gens)
    assert len(T_01) == 35
    a_rep2 = next(a for a in range(72) if a != 0 and a != anti0 and a not in T_01)
    T_02 = bfs_transversal(a_rep2, G0_gens)
    assert len(T_02) == 35
    G01_gens = extract_stab_gens(a_rep1, G0_gens, T_01, 1152)
    G02_gens = extract_stab_gens(a_rep2, G0_gens, T_02, 1152)
    G01_arr = enumerate_all_elements(G01_gens, 1152)
    G02_arr = enumerate_all_elements(G02_gens, 1152)
    T_01_inv = {a: np.array(perm_inv(p), dtype=np.uint16) for a, p in T_01.items()}
    T_01_arr = {a: np.array(p, dtype=np.uint16) for a, p in T_01.items()}
    T_02_inv = {a: np.array(perm_inv(p), dtype=np.uint16) for a, p in T_02.items()}
    T_02_arr = {a: np.array(p, dtype=np.uint16) for a, p in T_02.items()}

    print(f"[PASS] Symmetry engine built in {time.time()-t0:.2f}s:")
    print(f"       |G|=2,903,040, |G_72|=3,840, |G_0|=40,320, |G_{{0,{a_rep1}}}|=1,152, |G_{{0,{a_rep2}}}|=1,152!")

    return {
        "sym_gens_828": sym_gens_828,
        "G0_gens": G0_gens,
        "G72_gens": G72_gens,
        "T_B_arr": T_B_arr, "T_B_inv": T_B_inv, "G72_arr": G72_arr,
        "T_A_arr": T_A_arr, "T_A_inv": T_A_inv,
        "anti0": anti0, "a_rep1": a_rep1, "a_rep2": a_rep2,
        "T_01_arr": T_01_arr, "T_01_inv": T_01_inv, "G01_arr": G01_arr,
        "T_02_arr": T_02_arr, "T_02_inv": T_02_inv, "G02_arr": G02_arr,
    }


def _find_coset_maps(I_src_set, I_dst_set, sym, find_all=False):
    """
    Find either ONE element (find_all=False) or ALL elements (find_all=True) g in G
    such that g(I_src_set) == I_dst_set!
    Works for ANY face F with k <= 13 (or k == 14 with B-type).
    Returns list of uint16 length-828 permutation arrays!
    """
    I_src = sorted(I_src_set)
    I_dst = sorted(I_dst_set)
    if len(I_src) != len(I_dst):
        return []
    src_B = [i for i in I_src if i >= 72]
    dst_B = [i for i in I_dst if i >= 72]
    if len(src_B) != len(dst_B):
        return []

    results = []
    if len(src_B) > 0:
        # Anchor on first Type-B element b0 in src_B -> map to 72!
        b0 = src_B[0]
        p_inv = sym["T_B_inv"][b0]
        I_src_norm = np.array(sorted(int(p_inv[i]) for i in I_src), dtype=np.uint16)
        # Images of I_src_norm under all 3,840 elements of G72: shape (3840, |I|)
        G72 = sym["G72_arr"]
        imgs = G72[:, I_src_norm]  # (3840, m)
        # For each candidate b_t in dst_B, check which rows of `imgs` equal target_norm!
        for b_t in dst_B:
            qt_inv = sym["T_B_inv"][b_t]
            mask = np.zeros(828, dtype=bool)
            for idx in I_dst:
                mask[int(qt_inv[idx])] = True
            # Check row-wise membership in mask! (since |I_src| == |I_dst| and perm is injective, all-in-mask <=> exact set equality!)
            hits = np.nonzero(np.all(mask[imgs], axis=1))[0]
            if len(hits) > 0:
                T_bt = sym["T_B_arr"][b_t]
                for h_idx in hits:
                    # g = T_B[b_t] o G72[h_idx] o T_B_inv[b0]
                    g = T_bt[G72[h_idx][p_inv]]
                    results.append(g)
                    if not find_all:
                        return results
        return results
    else:
        # Pure Type-A face (all indices < 72)!
        assert len(I_src) >= 2, "Use special handling for k=15 or k=14 E_A!"
        a0 = I_src[0]
        pa_inv = sym["T_A_inv"][a0]
        I_src_0 = [int(pa_inv[i]) for i in I_src]
        # Pick second element a1 != 0, anti0
        a1 = next(x for x in I_src_0 if x != 0 and x != sym["anti0"])
        if a1 in sym["T_01_inv"]:
            T0_inv_map, T0_arr_map, G0x = sym["T_01_inv"], sym["T_01_arr"], sym["G01_arr"]
        else:
            T0_inv_map, T0_arr_map, G0x = sym["T_02_inv"], sym["T_02_arr"], sym["G02_arr"]
        p01_inv = T0_inv_map[a1][pa_inv]  # maps a0->0, a1->rep
        I_src_norm = np.array(sorted(int(p01_inv[i]) for i in I_src), dtype=np.uint16)
        imgs = G0x[:, I_src_norm]  # (1152, m)

        for d0 in I_dst:
            qd0_inv = sym["T_A_inv"][d0]
            I_dst_0 = [int(qd0_inv[i]) for i in I_dst]
            for d1 in I_dst_0:
                if d1 not in T0_inv_map:
                    continue
                q01_inv = T0_inv_map[d1][qd0_inv]
                mask = np.zeros(828, dtype=bool)
                for idx in I_dst:
                    mask[int(q01_inv[idx])] = True
                hits = np.nonzero(np.all(mask[imgs], axis=1))[0]
                if len(hits) > 0:
                    T_d0 = sym["T_A_arr"][d0]
                    T_d1 = T0_arr_map[d1]
                    # q01 = T_d0 o T_d1
                    q01 = T_d0[T_d1]
                    for h_idx in hits:
                        g = q01[G0x[h_idx][p01_inv]]
                        results.append(g)
                        if not find_all:
                            return results
        return results


def face_invariant(k, p_F_sq, I_closed, G_all_int):
    """Exact fast G-invariant signature of a k-face to bucket orbit lookups."""
    nA = sum(1 for i in I_closed if i < 72)
    nB = len(I_closed) - nA
    # Also sorted row-sum histogram of inner products inside I_closed (very sharp invariant!)
    I_list = sorted(I_closed)
    subG = G_all_int[np.ix_(I_list, I_list)]
    row_sig = tuple(sorted(tuple(sorted(row.tolist())) for row in subG))
    return (k, p_F_sq, nA, nB, row_sig)


# ------------------------------------------------------------------
# Chebyshev Interior Point & Facet Identification on a k-Face F
# ------------------------------------------------------------------
def check_subfacet_chebyshev(Q_E, x_ref, N_all_f, I_E_closed):
    """
    Test if E = {y in aff(E) : N_i . y <= 6 for i not in I_E_closed} has a strictly interior point!
    Returns (is_facet: bool, r_star: float, y_interior: np.ndarray or None).
    """
    k_E = Q_E.shape[1]
    rem = [i for i in range(828) if i not in I_E_closed]
    if k_E == 0:
        # 0-face (vertex): x_ref IS the unique point! Check all remaining inequalities <= 6!
        slacks = 6.0 - (N_all_f[rem] @ x_ref)
        if float(np.min(slacks)) > -1e-7:
            return True, float(np.min(slacks)), x_ref.copy()
        return False, float(np.min(slacks)), None

    # Constraints in z in R^{k_E}: (N_i @ Q_E) . z + ||N_i @ Q_E|| * r <= 6 - N_i . x_ref
    A_z = N_all_f[rem] @ Q_E  # (m, k_E)
    norms = np.linalg.norm(A_z, axis=1)
    rhs = 6.0 - (N_all_f[rem] @ x_ref)
    # Any row with norm ~ 0 MUST have rhs >= 0 (if rhs < -1e-7, infeasible!)
    zero_mask = norms < 1e-9
    if np.any(zero_mask):
        if float(np.min(rhs[zero_mask])) < -1e-7:
            return False, -1.0, None
    keep = ~zero_mask
    A_z = A_z[keep]
    norms = norms[keep]
    rhs = rhs[keep]
    # Normalize each row by norms so coeff of r is 1!
    A_n = A_z / norms[:, None]
    b_n = rhs / norms

    # Shift r = r0 + tr so (z=0, tr=0) is strictly feasible!
    r0 = float(np.min(b_n)) - 1.0
    R_cap = 20.0
    # Constraints in u = [z (k_E), tr (1)]:
    #   A_n @ z + tr <= b_n - r0
    #   tr <= R_cap - r0
    # Also add loose box bounds |z_j| <= 50 so LP is guaranteed bounded!
    m = len(b_n)
    A_lp = np.zeros((m + 1 + 2 * k_E, k_E + 1), dtype=np.float64)
    b_lp = np.zeros(m + 1 + 2 * k_E, dtype=np.float64)
    A_lp[:m, :k_E] = A_n
    A_lp[:m, k_E] = 1.0
    b_lp[:m] = b_n - r0
    A_lp[m, k_E] = 1.0
    b_lp[m] = R_cap - r0
    for j in range(k_E):
        A_lp[m + 1 + 2 * j, j] = 1.0
        b_lp[m + 1 + 2 * j] = 50.0
        A_lp[m + 1 + 2 * j + 1, j] = -1.0
        b_lp[m + 1 + 2 * j + 1] = 50.0

    c_lp = np.zeros(k_E + 1, dtype=np.float64)
    c_lp[k_E] = 1.0
    val, u_opt, _ = lp_max_origin_feasible(c_lp, A_lp, b_lp, max_iter=1500)
    r_star = r0 + val
    if r_star > 1e-6:
        y_int = x_ref + Q_E @ u_opt[:k_E]
        return True, r_star, y_int
    return False, r_star, None


def verify_exact_interior_witness(y_float, C_frac, d_frac, N_all_int, I_closed):
    """
    Round y_float to a nearby exact rational point on aff(E) = {C y = d} and verify
    EXACTLY over Q that N_i . y == 6 for i in I_closed and N_i . y < 6 for i not in I_closed!
    """
    # Snap y_float to 1/10000 then project orthogonally onto aff(E) over Q!
    y_approx = [Fraction(round(float(x) * 10000), 10000) for x in y_float]
    m = len(C_frac)
    # p_proj = y_approx + C^T (C C^T)^{-1} (d - C y_approx)
    res = [d_frac[a] - sum(C_frac[a][c] * y_approx[c] for c in range(16)) for a in range(m)]
    G = [[sum(C_frac[a][c] * C_frac[b][c] for c in range(16)) for b in range(m)] for a in range(m)]
    alpha = exact_linear_solve_frac(G, res)
    y_q = [y_approx[c] + sum(C_frac[a][c] * alpha[a] for a in range(m)) for c in range(16)]
    # Verify exact membership and strict interiority!
    den = 1
    for x in y_q:
        den = math.lcm(den, x.denominator)
    yn = [int(x * den) for x in y_q]
    target = 6 * den
    for i in range(828):
        dot = sum(int(N_all_int[i][c]) * yn[c] for c in range(16))
        if i in I_closed:
            if dot != target:
                return False
        else:
            if dot >= target:
                return False
    return True


def main():
    t_start = time.time()
    print("=" * 78)
    print("EXACT RATIONAL FACE-ORBIT RECURSION FOR BW_16 NORM-12 FACET F_{v_12}")
    print("=" * 78)

    aut_gens_q, _, _, _, _, _ = build_exact_aut_gens()
    aut_gens_f = [np.array([[float(x) for x in row] for row in g]) for g in aut_gens_q]
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])

    v12 = np.array([-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    v12_list = v12.tolist()
    v12_f = v12.astype(np.float64)

    W8_6 = R8[R8 @ v12 == 6]
    W8_4 = R8[R8 @ v12 == 4]
    W12_8 = R12[R12 @ v12 == 8]
    N_all = np.vstack([
        6 * W8_6 - 3 * v12[None, :],
        3 * W8_4 - v12[None, :],
        3 * W12_8 - 2 * v12[None, :],
    ])
    assert N_all.shape == (828, 16)
    N_all_list = N_all.tolist()
    N_all_f = N_all.astype(np.float64)
    G_all_int = N_all @ N_all.T

    sym = build_symmetry_engine(N_all, aut_gens_f, v12)

    # ------------------------------------------------------------------
    # Global Orbit Catalog & Recursive Exact Moment Computation
    # ------------------------------------------------------------------
    # orbit_buckets[inv] = list of orbit_ids with that invariant
    # orbit_data[oid] = dict with k, I_closed, p_F, p_F_sq, stab_gens_828, stab_ord, children, vol_q, m2_q, rad
    orbit_buckets = defaultdict(list)
    orbit_data = {}
    next_oid = 0

    def register_or_lookup_face(I_seed):
        nonlocal next_oid
        k, p_F, p_F_sq, I_closed, C_frac = exact_proj_origin_and_closure(I_seed, v12_list, N_all_list)
        inv = face_invariant(k, p_F_sq, I_closed, G_all_int)
        # Check existing orbits with identical invariant!
        for oid in orbit_buckets[inv]:
            I_rep = orbit_data[oid]["I_closed"]
            if k == 15:
                return oid, True
            if k == 14 and len(I_closed) == 1 and next(iter(I_closed)) < 72:
                return oid, True
            maps = _find_coset_maps(I_closed, I_rep, sym, find_all=False)
            if len(maps) > 0:
                return oid, True

        # New global G-orbit!
        oid = next_oid
        next_oid += 1
        # Compute exact stabilizer generators inside G!
        if k == 15:
            stab_gens = [np.array(g, dtype=np.uint16) for g in sym["sym_gens_828"]]
            stab_ord = 2903040
        elif k == 14 and len(I_closed) == 1 and next(iter(I_closed)) < 72:
            a0 = next(iter(I_closed))
            Ta = sym["T_A_arr"][a0]
            Ta_inv = sym["T_A_inv"][a0]
            stab_gens = [Ta[np.array(g, dtype=np.uint16)[Ta_inv]] for g in sym["G0_gens"]]
            stab_ord = 40320
        else:
            all_stab = _find_coset_maps(I_closed, I_closed, sym, find_all=True)
            stab_ord = len(all_stab)
            assert stab_ord >= 1
            # Keep all elements if small (<= 64), else pick compact generating subset?
            # Actually even 3,840 is tiny, or just keep all_stab if <= 128 else sample + verify!
            # Even better: for orbit partitioning on <= 828 points, 20 random/strided elements + identity generate quickly,
            # OR simply use ALL of all_stab when <= 128 and for > 128 extract <= 25 generators!
            if stab_ord <= 64:
                stab_gens = all_stab
            else:
                # Extract small generating set (keep stride to hit all cosets cleanly; verify via BFS on a faithful orbit or just use all_stab up to 256!)
                # Wait: how many faces have stab_ord > 64? Very few (only k >= 12)!
                # For stab_ord <= 500, applying a generator set of size 25 takes < 1ms; let's just deduplicate via Schreier-Sims if > 64!
                if stab_ord <= 400:
                    stab_gens = all_stab
                else:
                    # Use schreier_sims strong gens on 72 pts? Wait: all_stab is ALREADY complete, we just want <= 30 gens that generate all of it!
                    # Simple greedy generator selector: pick elements not yet in subgroup!
                    # Actually, if we just take 30 elements + check order on 72 pts, or even simpler: use ALL elements of all_stab via numpy indexing!
                    # WAIT: numpy `all_stab[:, rem]` on (3840, 800) takes ONLY 1 millisecond!
                    stab_gens = all_stab
        orbit_data[oid] = {
            "oid": oid,
            "k": k,
            "I_closed": I_closed,
            "p_F": p_F,
            "p_F_sq": p_F_sq,
            "C_frac": C_frac,
            "stab_all_or_gens": stab_gens,
            "stab_ord": stab_ord,
            "inv": inv,
            "children": None,  # list of (orbit_size, child_oid, rep_j, s_sign, s_sq)
            "vol_q": None,
            "m2_q": None,
            "rad": None,
        }
        orbit_buckets[inv].append(oid)
        return oid, False

    def compute_orbits_on_indices(rem_indices, stab_list):
        """Partition rem_indices into exact orbits under stab_list (list of uint16 length-828 perms)."""
        if not rem_indices:
            return []
        # Fast path if stab_list is the COMPLETE group (and small, or we use BFS with up to 40 gens)
        gens = stab_list if len(stab_list) <= 40 else stab_list[::max(1, len(stab_list) // 40)] + stab_list[:20]
        # Wait: if stab_list is the COMPLETE stabilizer group, we want exact orbits (not a subgroup's)!
        # Using ALL of stab_list in a single vectorized lookup when len(stab_list) <= 4000 is 100% EXACT and takes < 2ms!
        rem_set = set(rem_indices)
        orbs = []
        if len(stab_list) <= 4000 and isinstance(stab_list, list):
            # Convert once to 2D uint16 array!
            G_mat = np.asarray(stab_list, dtype=np.uint16)
            # Check if G_mat is closed (for k <= 14 except E_A, stab_list IS all_stab, 100% exact complete group!)
            # For E_A (40,320) and F_v12 (2,903,040), stab_list is a generating set -> use BFS!
            is_complete = (len(stab_list) != len(sym["sym_gens_828"])) and (len(stab_list) != len(sym["G0_gens"]))
            if is_complete:
                while rem_set:
                    seed = min(rem_set)
                    orb = set(int(x) for x in np.unique(G_mat[:, seed]))
                    orb &= rem_set
                    rem_set -= orb
                    orbs.append(sorted(orb))
                return orbs

        # General BFS orbit partition (works for ANY generating set!)
        while rem_set:
            seed = min(rem_set)
            orb = {seed}
            q = [seed]
            while q:
                u = q.pop()
                for g in stab_list:
                    v = int(g[u])
                    if v in rem_set and v not in orb:
                        orb.add(v)
                        q.append(v)
            rem_set -= orb
            orbs.append(sorted(orb))
        return orbs

    def solve_face(oid):
        data = orbit_data[oid]
        if data["vol_q"] is not None:
            return data["vol_q"], data["m2_q"], data["rad"]

        k = data["k"]
        if k == 0:
            # Base case: 0-face (vertex)! Vol_0 = 1, M_2 = 0, rad = 1
            data["vol_q"] = Fraction(1)
            data["m2_q"] = Fraction(0)
            data["rad"] = 1
            data["children"] = []
            return Fraction(1), Fraction(0), 1

        I_closed = data["I_closed"]
        p_F = data["p_F"]
        p_F_sq = data["p_F_sq"]
        p_F_f = np.array([float(x) for x in p_F], dtype=np.float64)
        C_f = np.array([[float(x) for x in row] for row in data["C_frac"]], dtype=np.float64)

        # Partition remaining indices {0..827} \ I_closed into Stab(F)-orbits!
        rem = [i for i in range(828) if i not in I_closed]
        idx_orbs = compute_orbits_on_indices(rem, data["stab_all_or_gens"])

        # Notice two different indices j1, j2 might induce the EXACT SAME (k-1)-face E (same I_E_closed)!
        # So track which indices in `rem` have ALREADY been absorbed into a discovered (k-1)-facet orbit!
        absorbed = set()
        children = []

        for idx_orb in idx_orbs:
            rep_j = idx_orb[0]
            if rep_j in absorbed:
                continue

            # Check if adding rep_j increases rank by 1 (i.e. not parallel to aff(F))
            # Quick float rank check first: project N_all_f[rep_j] onto T_F
            _, _, Vt_F = np.linalg.svd(C_f, full_matrices=True)
            Q_F = Vt_F[len(C_f):].T  # (16, k)
            proj_j = N_all_f[rep_j] @ Q_F
            if np.linalg.norm(proj_j) < 1e-9:
                # Parallel / antipodal hyperplane: can never define a (k-1)-facet!
                absorbed.update(idx_orb)
                continue

            # Form exact candidate E = F cap {N_{rep_j} . y == 6}
            I_cand_seed = set(I_closed) | {rep_j}
            k_E, p_E, p_E_sq, I_E_closed, C_E_frac = exact_proj_origin_and_closure(I_cand_seed, v12_list, N_all_list)
            assert k_E == k - 1

            # Build orthonormal basis Q_E (16 x (k-1)) of T_E
            C_E_f = np.array([[float(x) for x in row] for row in C_E_frac], dtype=np.float64)
            _, _, Vt_E = np.linalg.svd(C_E_f, full_matrices=True)
            Q_E = Vt_E[len(C_E_f):].T  # (16, k-1)
            p_E_f = np.array([float(x) for x in p_E], dtype=np.float64)

            is_facet, r_star, y_int = check_subfacet_chebyshev(Q_E, p_E_f, N_all_f, I_E_closed)
            if not is_facet:
                # Redundant! Mark entire Stab(F)-orbit of rep_j as non-facet
                absorbed.update(idx_orb)
                continue

            # EXACT ZERO-FLOAT VERIFICATION OF STRICT INTERIOR WITNESS!
            d_E_frac = [Fraction(0)] + [Fraction(6)] * (len(C_E_frac) - 1)
            if k_E > 0:
                ok_wit = verify_exact_interior_witness(y_int, C_E_frac, d_E_frac, N_all_list, I_E_closed)
                assert ok_wit, f"Exact interior witness failed at oid={oid}, k={k}, rep_j={rep_j}, r_star={r_star}"
            else:
                # k_E == 0: exact vertex p_E! Verify N_i . p_E <= 6 for all i (and < 6 outside I_E_closed)!
                den = 1
                for x in p_E:
                    den = math.lcm(den, x.denominator)
                pn = [int(x * den) for x in p_E]
                target = 6 * den
                for i in range(828):
                    dot = sum(int(N_all_list[i][c]) * pn[c] for c in range(16))
                    if i in I_E_closed:
                        assert dot == target
                    else:
                        assert dot < target, f"Vertex p_E violated inequality {i}!"

            # Count EXACT number of distinct (k-1)-facets in the Stab(F)-orbit of I_E_closed!
            # Notice: a single facet E can contain multiple indices from idx_orb (e.g. same_dir=2)!
            # Specifically, count the orbit of the SET I_E_closed under Stab(F)!
            new_indices_in_E = I_E_closed - I_closed
            # Orbit of the frozenset `new_indices_in_E` under Stab(F)!
            E_sets_orb = {frozenset(new_indices_in_E)}
            q_es = [frozenset(new_indices_in_E)]
            stab_list = data["stab_all_or_gens"]
            # Check if complete small group or generating set:
            while q_es:
                cur_s = q_es.pop()
                for g in stab_list:
                    nxt_s = frozenset(int(g[x]) for x in cur_s)
                    if nxt_s not in E_sets_orb:
                        E_sets_orb.add(nxt_s)
                        q_es.append(nxt_s)
            facet_orb_size = len(E_sets_orb)
            # Mark ALL indices appearing in ANY facet of E_sets_orb as absorbed!
            for s_set in E_sets_orb:
                absorbed.update(s_set)

            # Register / lookup child E in global G-orbit catalog!
            child_oid, _ = register_or_lookup_face(I_E_closed)

            # Exact signed height s_{E|F}:
            # Delta = 6 - N_{rep_j} . p_F
            delta = Fraction(6) - sum(Fraction(int(N_all_list[rep_j][c])) * p_F[c] for c in range(16))
            diff_sq = sum((p_E[c] - p_F[c]) ** 2 for c in range(16))
            assert diff_sq == p_E_sq - p_F_sq, "Pythagoras failed for p_E - p_F!"
            if delta == 0:
                assert diff_sq == 0
                s_sign = 0
            elif delta > 0:
                assert diff_sq > 0
                s_sign = 1
            else:
                assert diff_sq > 0
                s_sign = -1

            children.append((facet_orb_size, child_oid, rep_j, s_sign, diff_sq))

        # Sanity check for k == 1 (1D edge): MUST have exactly 2 endpoints!
        if k == 1:
            tot_ends = sum(c[0] for c in children)
            assert tot_ends == 2, f"1D edge oid={oid} has {tot_ends} endpoints instead of 2!"

        data["children"] = children

        # Recurse and accumulate exact (Vol_k(F), M_2(F)) in Q * sqrt(rad_F)!
        vol_sum_q = Fraction(0)
        m2_sum_q = Fraction(0)
        rad_F = None

        for orb_sz, child_oid, rep_j, s_sign, s_sq in children:
            c_vol_q, c_m2_q, c_rad = solve_face(child_oid)
            if s_sign == 0:
                continue
            s_q, s_rad = sqfree_sqrt_frac(s_sq)
            # s_{E|F} * Vol_{k-1}(E)
            term_v_q, term_rad = mul_rad(Fraction(s_sign) * s_q, s_rad, c_vol_q, c_rad)
            # s_{E|F} * (s_sq * Vol_{k-1}(E) + M_2(E))
            inner_q = s_sq * c_vol_q + c_m2_q
            term_m_q, term_rad_m = mul_rad(Fraction(s_sign) * s_q, s_rad, inner_q, c_rad)
            assert term_rad == term_rad_m
            if rad_F is None:
                rad_F = term_rad
            else:
                assert rad_F == term_rad, f"Radical mismatch at k={k}, oid={oid}: {rad_F} vs {term_rad}!"
            vol_sum_q += orb_sz * term_v_q
            m2_sum_q += orb_sz * term_m_q

        assert rad_F is not None and vol_sum_q > 0, f"Non-positive volume at oid={oid}, k={k}!"
        data["vol_q"] = vol_sum_q / k
        data["m2_q"] = m2_sum_q / (k + 2)
        data["rad"] = rad_F
        return data["vol_q"], data["m2_q"], data["rad"]

    # Launch recursion from root F_{v_12} (I_seed = empty set)!
    t_rec = time.time()
    root_oid, _ = register_or_lookup_face(set())
    assert root_oid == 0 and orbit_data[0]["k"] == 15
    vol15_q, m2_15_q, rad15 = solve_face(root_oid)
    rec_secs = time.time() - t_rec

    print(f"\n[PASS] EXACT RECURSION COMPLETED in {rec_secs:.2f}s!")
    # Summarize orbit counts by dimension k = 15..0
    by_dim = Counter(d["k"] for d in orbit_data.values())
    print(f"Total unique Sym(F_v12)-orbits discovered across all dimensions: {len(orbit_data)}")
    for k in range(15, -1, -1):
        print(f"  dim k={k:2d}: {by_dim[k]:4d} orbit(s)")

    # Verify EVERY vertex orbit (k == 0) satisfies ALL 65,760 Voronoi inequalities of BW_16!
    print("\nVerifying ALL discovered k=0 vertex orbits against ALL 65,760 Voronoi inequalities of BW_16:")
    v_orbits = [d for d in orbit_data.values() if d["k"] == 0]
    for vd in v_orbits:
        y_q = vd["p_F"]
        x_q = [Fraction(v12_list[c], 2) + y_q[c] for c in range(16)]
        y2_q = vd["p_F_sq"]
        x2_q = sum(x * x for x in x_q)
        # Exact check against all R8 (||v||^2/2 = 4) and R12 (||v||^2/2 = 6)
        den = 1
        for x in x_q:
            den = math.lcm(den, x.denominator)
        xn = np.array([int(x * den) for x in x_q], dtype=np.int64)
        max_r8 = int(np.max(R8 @ xn))
        max_r12 = int(np.max(R12 @ xn))
        assert max_r8 <= 4 * den, f"Vertex violated R8: {max_r8} > {4*den}!"
        assert max_r12 <= 6 * den, f"Vertex violated R12: {max_r12} > {6*den}!"
        orb_sz = 2903040 // vd["stab_ord"]
        print(f"  Vertex oid={vd['oid']:3d}: ||y||^2={str(y2_q):6s} ({float(y2_q):.6f}), ||x||^2={str(x2_q):6s}, |I_A|={sum(i<72 for i in vd['I_closed']):2d}, |I_B|={sum(i>=72 for i in vd['I_closed']):3d}, orbit_size={orb_sz:7d}, exact_max_R8={max_r8}/{den}<=4, exact_max_R12={max_r12}/{den}<=6 [PASS]")

    # Exact rational observables for F_{v_12}!
    assert rad15 == 3, f"Expected rad(F_v12) == 3, got {rad15}!"
    # Pyr volume of one norm-12 facet: (1/16) * rho_12 * Vol_15(F_v12) = (1/16) * sqrt(3) * (vol15_q * sqrt(3)) = (3/16) * vol15_q
    # Across 61,440 norm-12 facets, total Voronoi volume = 4096:
    # theta_12 = 61440 * (3/16) * vol15_q / 4096 = (45/16) * vol15_q
    theta_12 = Fraction(61440 * 3, 16 * 4096) * vol15_q
    theta_8 = Fraction(1) - theta_12
    Ey2_12_int = m2_15_q / vol15_q  # exact rational in integer coordinates!
    # In det=1 units: divide by scale_det^2 = 2*sqrt(2) => Ey2_12_det1 = (Ey2_12_int / 4) * sqrt(2)
    Ey2_12_det1_over_sqrt2 = Ey2_12_int / 4

    print("\n" + "=" * 78)
    print("EXACT RATIONAL RESULTS FOR NORM-12 SHELL F_{v_12} OF BW_16:")
    print("=" * 78)
    print(f"  Vol_15(F_v12) / sqrt(3)     = {vol15_q}  (~{float(vol15_q)*math.sqrt(3):.12f})")
    print(f"  M_2(F_v12) / sqrt(3)        = {m2_15_q}  (~{float(m2_15_q)*math.sqrt(3):.12f})")
    print(f"  EXACT theta_12              = {theta_12}")
    print(f"                              = {float(theta_12):.15f}  (MC ref: 0.034975)")
    print(f"  EXACT theta_8 = 1 - theta12 = {theta_8}")
    print(f"                              = {float(theta_8):.15f}  (MC ref: 0.965025)")
    print(f"  EXACT E_F12[||y||^2] (int)  = {Ey2_12_int}")
    print(f"                              = {float(Ey2_12_int):.15f}")
    print(f"  EXACT E_F12[||y||^2] (det1) = ({Ey2_12_det1_over_sqrt2}) * sqrt(2)")
    print(f"                              = {float(Ey2_12_det1_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.249952)")

    # Cross-check with Pook-Kolb's exact G(BW_16) = (207049815983 / 4287303820800) * sqrt(2)!
    # Remember: in integer coords, E_V[||x||^2] = 64 * U_pk = 64 * (207049815983 / 4287303820800)!
    # And exact pyramid second-moment identity in integer coords:
    #   18 * E_V[||x||^2] = 16 * [ theta_8 * (2 + Ey2_8_int) + theta_12 * (3 + Ey2_12_int) ]
    # => Ey2_8_int = [ (18/16) * E_V[||x||^2] - theta_12 * (3 + Ey2_12_int) ] / theta_8 - 2!
    U_pk = Fraction(207049815983, 4287303820800)
    E_x2_pk_int = 64 * U_pk
    Ey2_8_int_from_pk = (Fraction(18, 16) * E_x2_pk_int - theta_12 * (3 + Ey2_12_int)) / theta_8 - 2
    Ey2_8_det1_over_sqrt2 = Ey2_8_int_from_pk / 4
    rho_bar_sq_int = 2 * theta_8 + 3 * theta_12  # = 2 + theta_12!
    rho_bar_sq_det1_over_sqrt2 = rho_bar_sq_int / 4  # since / (2*sqrt(2)) = (1/4)*sqrt(2)
    # Exact multi-shell strain curvature c(BW_16) = (17/120) * [ (32/306)*rho_bar_sq - G ]!
    c_bw16_over_sqrt2 = Fraction(17, 120) * (Fraction(32, 306) * rho_bar_sq_det1_over_sqrt2 - U_pk)

    print("\n--- IMPLIED EXACT NORM-8 & CURVATURE VALUES (COMBINED WITH POOK-KOLB U_pk) ---")
    print(f"  EXACT E_F8[||y||^2] (int)   = {Ey2_8_int_from_pk}")
    print(f"                              = {float(Ey2_8_int_from_pk):.15f}")
    print(f"  EXACT E_F8[||y||^2] (det1)  = ({Ey2_8_det1_over_sqrt2}) * sqrt(2)")
    print(f"                              = {float(Ey2_8_det1_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.519355)")
    print(f"  EXACT rho_bar^2 (int)       = {rho_bar_sq_int}  (det=1: {float(rho_bar_sq_det1_over_sqrt2)*math.sqrt(2):.12f})")
    print(f"  EXACT c(BW_16) / sqrt(2)    = {c_bw16_over_sqrt2}")
    print(f"  EXACT c(BW_16)              = {float(c_bw16_over_sqrt2)*math.sqrt(2):.15f}  (MC ref: 0.0009834)")

    # Save intermediate JSON
    out = {
        "total_orbits": len(orbit_data),
        "orbits_by_dim": {str(k): by_dim[k] for k in range(16)},
        "vol15_F12_over_sqrt3": str(vol15_q),
        "m2_15_F12_over_sqrt3": str(m2_15_q),
        "theta_12_exact": str(theta_12),
        "theta_8_exact": str(theta_8),
        "Ey2_12_int_exact": str(Ey2_12_int),
        "Ey2_8_int_from_pk": str(Ey2_8_int_from_pk),
        "rho_bar_sq_int_exact": str(rho_bar_sq_int),
        "c_bw16_over_sqrt2_from_pk": str(c_bw16_over_sqrt2),
        "wall_seconds": round(time.time() - t_start, 3),
    }
    (OUT_DIR / "f12_exact_moments.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved f12_exact_moments.json in {time.time()-t_start:.2f}s total!")


if __name__ == "__main__":
    main()
