#!/usr/bin/env python3
"""
100% FLOAT-FREE EXACT Q (Fraction) FARKAS-DUAL-HARDENED BFS ENGINE FOR BW_16 NORM-12 FACET F_{v_12}!

Eliminates EVERY float64 pruning decision from exact_f12_bfs.py:
  1. Every symmetry generator in Sym(F_{v_12}) is verified in exact integer arithmetic
     to preserve the 828x828 integer Gram matrix G_all_int (proving exact orthogonality on v_12^perp).
  2. Every active (k-1)-facet is verified with an EXACT RATIONAL (Fraction) strict interior witness
     against ALL 828 inequalities (and every k=0 vertex against all 65,760 Voronoi inequalities of BW_16).
  3. Every pruned candidate inequality across ALL 4,427 orbits (k = 15..1) is certified by an
     EXACT RATIONAL (Fraction) Farkas dual certificate independently verified by
     `verify_farkas_certificate_exact`:
       - PARALLEL_EMPTY : N_j + sum_a mu_a C_{F,a} = 0 with 1 + sum_{a>=1} mu_a != 0  => aff(E) = empty
       - VERTEX_VIOLATED: k=1 exact point p_E violates N_r . p_E > 6, yielding exact 1-row Farkas dual
       - EMPTY_FACE     : sum_r lam_r N_r + sum_t mu_t C_{E,t} = 0, lam >= 0, sum(lam)+sum(mu_{t>=1}) < 0
       - LOWER_DIM_FACE : sum_r lam_r N_r + sum_t mu_t C_{E,t} = 0, lam >= 0, sum(lam)+sum(mu_{t>=1}) == 0
                          AND at least one r with lam_r > 0 satisfies N_r NOT in rowspace(C_E) over Q,
                          proving dim(E) <= k - 2!
  4. ZERO uncertified float64 prunings (hard assertion == 0).
  5. Built-in deliberate negative controls proving fake/perturbed Farkas duals are strictly rejected.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import math
import time
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp

ARTIFACT_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT_DIR))

from probe_f12 import enumerate_bw16_relevant_vectors
from verify_stab_v12_and_facets import build_exact_aut_gens


# ==============================================================================
# Self-Contained Exact Rational / Radical & Permutation-Group Helpers
# ==============================================================================

def perm_compose(p, q):
    """Return composition p o q (i.e. i -> p[q[i]])."""
    return tuple(p[q[i]] for i in range(len(p)))


def perm_inv(p):
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return tuple(inv)


def group_order_exact(gens, n):
    """Fast deterministic Schreier-Sims algorithm for exact order of a permutation group on 0..n-1."""
    id_p = tuple(range(n))
    base = []
    trans = []     # list of dicts: pt -> coset rep g with g[base[i]] = pt
    sgs = []       # strong generators at each level

    def sift(g):
        cur = g
        for i, b in enumerate(base):
            img = cur[b]
            if img not in trans[i]:
                return i, cur
            cur = perm_compose(perm_inv(trans[i][img]), cur)
        return len(base), cur

    def extend_orbit(level):
        b = base[level]
        tr = trans[level]
        q = list(tr.keys())
        iq = 0
        while iq < len(q):
            u = q[iq]; iq += 1
            gu = tr[u]
            for s in sgs[level]:
                v = s[u]
                if v not in tr:
                    tr[v] = perm_compose(s, gu)
                    q.append(v)

    def add_gen(g, level):
        if g == id_p:
            return
        idx, rem = sift(g)
        if rem == id_p:
            return
        if idx == len(base):
            # Pick first moved point
            b = next(k for k in range(n) if rem[k] != k)
            base.append(b)
            trans.append({b: id_p})
            sgs.append([])
        for lv in range(level, idx + 1):
            if rem not in sgs[lv]:
                sgs[lv].append(rem)
                extend_orbit(lv)
        # Process Schreier generators bottom-up
        for lv in range(len(base) - 1, -1, -1):
            tr = trans[lv]
            for u, gu in list(tr.items()):
                for s in list(sgs[lv]):
                    v = s[u]
                    gv = tr[v]
                    sch = perm_compose(perm_inv(gv), perm_compose(s, gu))
                    if sch != id_p:
                        s_idx, s_rem = sift(sch)
                        if s_rem != id_p:
                            add_gen(s_rem, lv + 1)

    for g in gens:
        add_gen(tuple(g), 0)
    ord_g = 1
    for tr in trans:
        ord_g *= len(tr)
    return ord_g


def sqfree_sqrt_frac(f: Fraction):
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
    if q1 == 0 or q2 == 0:
        return Fraction(0), 1
    g = math.gcd(d1, d2)
    return q1 * q2 * g, (d1 // g) * (d2 // g)


def exact_linear_solve_frac(A, b):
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
    pivots = {}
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
    I_list = sorted(I_set)
    cand_rows = [v12_int] + [N_all_int[i] for i in I_list]
    cand_rhs = [Fraction(0)] + [Fraction(6)] * len(I_list)
    basis_pos = exact_row_basis_frac(cand_rows, 16)
    m = len(basis_pos)
    k = 16 - m
    C = [[Fraction(x) for x in cand_rows[p]] for p in basis_pos]
    d = [cand_rhs[p] for p in basis_pos]
    G = [[sum(C[a][c] * C[b][c] for c in range(16)) for b in range(m)] for a in range(m)]
    alpha = exact_linear_solve_frac(G, d)
    p_F = [sum(C[a][c] * alpha[a] for a in range(m)) for c in range(16)]
    p_F_sq = sum(x * x for x in p_F)
    for a in range(m):
        assert sum(C[a][c] * p_F[c] for c in range(16)) == d[a]

    den = 1
    for x in p_F:
        den = math.lcm(den, x.denominator)
    p_num = [int(x * den) for x in p_F]
    target = 6 * den
    eq_cands = [i for i in range(828) if sum(int(N_all_int[i][c]) * p_num[c] for c in range(16)) == target]

    piv_cols, pivots = _rref_rows_frac(C, 16)
    I_closed = []
    for i in eq_cands:
        if i in I_set:
            I_closed.append(i)
            continue
        if _in_rowspace_frac(N_all_int[i], piv_cols, pivots, 16):
            I_closed.append(i)
    return k, p_F, p_F_sq, frozenset(I_closed), C


def verify_exact_interior_witness(y_float, C_frac, d_frac, N_all_int, I_closed):
    y_approx = [Fraction(round(float(x) * 10000), 10000) for x in y_float]
    m = len(C_frac)
    res = [d_frac[a] - sum(C_frac[a][c] * y_approx[c] for c in range(16)) for a in range(m)]
    G = [[sum(C_frac[a][c] * C_frac[b][c] for c in range(16)) for b in range(m)] for a in range(m)]
    alpha = exact_linear_solve_frac(G, res)
    y_q = [y_approx[c] + sum(C_frac[a][c] * alpha[a] for a in range(m)) for c in range(16)]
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


def face_invariant(k, p_F_sq, I_closed, G_all_int):
    nA = sum(1 for i in I_closed if i < 72)
    nB = len(I_closed) - nA
    I_list = sorted(I_closed)
    subG = G_all_int[np.ix_(I_list, I_list)]
    row_sig = tuple(sorted(tuple(sorted(row.tolist())) for row in subG))
    return (k, p_F_sq, nA, nB, row_sig)


def build_symmetry_engine(N_all, aut_gens_f, v12):
    t0 = time.time()
    idx_map = {tuple(row.tolist()): i for i, row in enumerate(N_all)}
    neg_perm = tuple(idx_map[tuple((-row).tolist())] for row in N_all)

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

    ord_sym = group_order_exact([g[:72] for g in sym_gens_828], 72)
    assert ord_sym == 2903040, f"Expected 2903040, got {ord_sym}"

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
                        if group_order_exact([x[:72] for x in sg], 72) == expected_ord:
                            return sg
        o = group_order_exact([x[:72] for x in sg], 72)
        assert o == expected_ord, f"Stab({pt}) got ord {o}, expected {expected_ord}"
        return sg

    def enumerate_all_elements(gens, expected_ord):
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
        assert len(q) == expected_ord
        return np.array(q, dtype=np.uint16)

    T_B = bfs_transversal(72, sym_gens_828)
    assert len(T_B) == 756
    G72_gens = extract_stab_gens(72, sym_gens_828, T_B, 3840)
    G72_arr = enumerate_all_elements(G72_gens, 3840)
    T_B_inv = {b: np.array(perm_inv(p), dtype=np.uint16) for b, p in T_B.items()}
    T_B_arr = {b: np.array(p, dtype=np.uint16) for b, p in T_B.items()}

    T_A = bfs_transversal(0, sym_gens_828)
    assert len(T_A) == 72
    G0_gens = extract_stab_gens(0, sym_gens_828, T_A, 40320)
    T_A_inv = {a: np.array(perm_inv(p), dtype=np.uint16) for a, p in T_A.items()}
    T_A_arr = {a: np.array(p, dtype=np.uint16) for a, p in T_A.items()}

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

    print(f"[PASS] Symmetry engine built in {time.time()-t0:.2f}s (|G|=2,903,040)", flush=True)
    return {
        "sym_gens_828": sym_gens_828,
        "G0_gens": G0_gens, "G72_gens": G72_gens,
        "T_B_arr": T_B_arr, "T_B_inv": T_B_inv, "G72_arr": G72_arr,
        "T_A_arr": T_A_arr, "T_A_inv": T_A_inv,
        "anti0": anti0, "a_rep1": a_rep1, "a_rep2": a_rep2,
        "T_01_arr": T_01_arr, "T_01_inv": T_01_inv, "G01_arr": G01_arr,
        "T_02_arr": T_02_arr, "T_02_inv": T_02_inv, "G02_arr": G02_arr,
    }


def _find_coset_maps(I_src_set, I_dst_set, sym, find_all=False):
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
        b0 = src_B[0]
        p_inv = sym["T_B_inv"][b0]
        I_src_norm = np.array(sorted(int(p_inv[i]) for i in I_src), dtype=np.uint16)
        G72 = sym["G72_arr"]
        imgs = G72[:, I_src_norm]
        for b_t in dst_B:
            qt_inv = sym["T_B_inv"][b_t]
            mask = np.zeros(828, dtype=bool)
            for idx in I_dst:
                mask[int(qt_inv[idx])] = True
            hits = np.nonzero(np.all(mask[imgs], axis=1))[0]
            if len(hits) > 0:
                T_bt = sym["T_B_arr"][b_t]
                for h_idx in hits:
                    g = T_bt[G72[h_idx][p_inv]]
                    results.append(g)
                    if not find_all:
                        return results
        return results
    else:
        assert len(I_src) >= 2
        a0 = I_src[0]
        pa_inv = sym["T_A_inv"][a0]
        I_src_0 = [int(pa_inv[i]) for i in I_src]
        a1 = next(x for x in I_src_0 if x != 0 and x != sym["anti0"])
        if a1 in sym["T_01_inv"]:
            T0_inv_map, T0_arr_map, G0x = sym["T_01_inv"], sym["T_01_arr"], sym["G01_arr"]
        else:
            T0_inv_map, T0_arr_map, G0x = sym["T_02_inv"], sym["T_02_arr"], sym["G02_arr"]
        p01_inv = T0_inv_map[a1][pa_inv]
        I_src_norm = np.array(sorted(int(p01_inv[i]) for i in I_src), dtype=np.uint16)
        imgs = G0x[:, I_src_norm]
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
                    q01 = T_d0[T_d1]
                    for h_idx in hits:
                        g = q01[G0x[h_idx][p01_inv]]
                        results.append(g)
                        if not find_all:
                            return results
        return results


# ==============================================================================
# Exact Rational (Fraction) Linear Algebra & Farkas Dual Verifier (ZERO FLOAT!)
# ==============================================================================

def _rref_rows_frac(rows, n_cols=16):
    """Exact RREF of a list of Fraction rows. Returns (piv_cols, rref_rows_dict)."""
    pivots = {}
    for orig in rows:
        r = [Fraction(x) for x in orig]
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
                break
    return sorted(pivots.keys()), pivots


def _in_rowspace_frac(vec, piv_cols, pivots, n_cols=16):
    """Exact Q test: is `vec` in the rowspace represented by (piv_cols, pivots)?"""
    r = [Fraction(x) for x in vec]
    for pc in piv_cols:
        fac = r[pc]
        if fac != 0:
            prow = pivots[pc]
            r = [r[j] - fac * prow[j] for j in range(n_cols)]
    return all(x == 0 for x in r)


def verify_farkas_certificate_exact(kind, C_rows_q, N_all_list, support_indices, lams, mus, valid_cand_set=None):
    """
    100% standalone, zero-float, exact Q (Fraction) Farkas certificate checker!
      - C_rows_q: list of p linearly independent rows over Q where row 0 is v12 (RHS=0)
                  and rows 1..p-1 have RHS=6.
      - For kind == 'PARALLEL_EMPTY':
          support_indices = [rep_j], lams = [1], mus length p.
          Checks N_{rep_j} + sum_t mu_t C_t == 0 in Q^16 AND 1 + sum_{t>=1} mu_t != 0.
      - For kind in ('EMPTY_FACE', 'VERTEX_VIOLATED', 'LOWER_DIM_FACE'):
          Checks:
            (1) Every idx in support_indices is in valid_cand_set (if supplied),
            (2) Every lam_r in lams is exact Fraction >= 0, with sum(lams) > 0,
            (3) Exact vector sum: sum_r lam_r N_{support[r]} + sum_t mu_t C_t == 0 in Q^16,
            (4) rhs_sum = sum(lams) + sum(mus[1:]) <= 0,
            (5) If rhs_sum == 0 (LOWER_DIM_FACE): at least one r with lam_r > 0 has
                N_{support[r]} NOT in rowspace(C_rows_q) over Q! (Blocks fake trivial duals!)
    Returns (ok: bool, reason: str).
    """
    p = len(C_rows_q)
    q = len(support_indices)
    if len(lams) != q or len(mus) != p:
        return False, "dimension_mismatch"
    if valid_cand_set is not None:
        for idx in support_indices:
            if idx not in valid_cand_set:
                return False, f"invalid_candidate_index_{idx}"

    # Verify C_rows_q is linearly independent over Q!
    piv_C, rref_C = _rref_rows_frac(C_rows_q, 16)
    if len(piv_C) != p:
        return False, "C_rows_not_full_rank"

    # Check exact 16D vector sum == 0
    for c in range(16):
        s = Fraction(0)
        for r_i, idx in enumerate(support_indices):
            s += lams[r_i] * Fraction(int(N_all_list[idx][c]))
        for t in range(p):
            s += mus[t] * C_rows_q[t][c]
        if s != 0:
            return False, f"vector_sum_nonzero_coord_{c}"

    rhs_sum = sum(lams, Fraction(0)) + sum(mus[1:], Fraction(0))

    if kind == "PARALLEL_EMPTY":
        if q != 1 or lams[0] <= 0:
            return False, "parallel_requires_single_positive_lam"
        if rhs_sum == 0:
            return False, "parallel_rhs_sum_zero_not_empty"
        return True, "PARALLEL_EMPTY"

    # General Farkas: all lam_r >= 0, sum(lams) > 0, rhs_sum <= 0
    if any(x < 0 for x in lams) or sum(lams, Fraction(0)) <= 0:
        return False, "negative_or_zero_lams"
    if rhs_sum > 0:
        return False, f"rhs_sum_positive_{rhs_sum}"
    if rhs_sum < 0:
        return True, ("VERTEX_VIOLATED" if kind == "VERTEX_VIOLATED" else "EMPTY_FACE")

    # rhs_sum == 0: MUST prove at least one strictly positive-weight support normal
    # is linearly independent of C_rows_q over Q!
    has_indep = False
    for r_i, idx in enumerate(support_indices):
        if lams[r_i] > 0:
            if not _in_rowspace_frac(N_all_list[idx], piv_C, rref_C, 16):
                has_indep = True
                break
    if not has_indep:
        return False, "trivial_fake_farkas_all_support_in_rowspace"
    return True, "LOWER_DIM_FACE"


def check_exact_parallel_empty(C_F_rows_q, N_all_list, rep_j):
    """
    Exact Q check: is N_{rep_j} in rowspace(C_F_rows_q) with N_{rep_j} . y != 6 on aff(F)?
    Returns (is_parallel_empty: bool, mus_or_None).
    """
    p = len(C_F_rows_q)
    # Solve sum_{t=0}^{p-1} x_t C_F[t] = -N_{rep_j} over Q (16 equations, p unknowns)
    # Build augmented matrix [C_F^T | -N_{rep_j}] of shape 16 x (p + 1)
    A = [[C_F_rows_q[t][r] for t in range(p)] + [Fraction(-int(N_all_list[rep_j][r]))] for r in range(16)]
    piv_rows = {}
    row_idx = 0
    for c in range(p):
        piv = None
        for r in range(row_idx, 16):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row_idx:
            A[row_idx], A[piv] = A[piv], A[row_idx]
        pv = A[row_idx][c]
        if pv != 1:
            A[row_idx] = [x / pv for x in A[row_idx]]
        for r in range(16):
            if r != row_idx and A[r][c] != 0:
                fac = A[r][c]
                A[r] = [A[r][j] - fac * A[row_idx][j] for j in range(p + 1)]
        piv_rows[c] = row_idx
        row_idx += 1
        if row_idx == 16:
            break
    # Consistent iff all remaining rows have RHS == 0!
    for r in range(row_idx, 16):
        if A[r][p] != 0:
            return False, None
    assert len(piv_rows) == p
    mus = [A[piv_rows[t]][p] for t in range(p)]
    ok, _ = verify_farkas_certificate_exact("PARALLEL_EMPTY", C_F_rows_q, N_all_list, [rep_j], [Fraction(1)], mus)
    return ok, (mus if ok else None)


def extract_farkas_from_support(C_E_rows_q, N_all_list, support_indices, valid_cand_set=None):
    """
    Given a small candidate support `support_indices` (len q <= 16), compute exact Q RREF
    of [N_{support} | C_E] (16 x (q+p)) and extract + verify an exact Q Farkas dual!
    Returns (ok, kind, support_out, lams, mus).
    """
    # Deduplicate preserving order
    seen = set()
    supp = []
    for idx in support_indices:
        if idx not in seen:
            seen.add(idx)
            supp.append(int(idx))
    q = len(supp)
    p = len(C_E_rows_q)
    if q == 0:
        return False, None, None, None, None

    # Build 16 x (q + p) matrix
    n_cols = q + p
    A = []
    for r in range(16):
        row = [Fraction(int(N_all_list[idx][r])) for idx in supp] + [C_E_rows_q[t][r] for t in range(p)]
        A.append(row)

    piv_cols = []
    row_idx = 0
    for c in range(n_cols):
        piv = None
        for r in range(row_idx, 16):
            if A[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row_idx:
            A[row_idx], A[piv] = A[piv], A[row_idx]
        pv = A[row_idx][c]
        if pv != 1:
            A[row_idx] = [x / pv for x in A[row_idx]]
        for r in range(16):
            if r != row_idx and A[r][c] != 0:
                fac = A[r][c]
                A[r] = [A[r][j] - fac * A[row_idx][j] for j in range(n_cols)]
        piv_cols.append(c)
        row_idx += 1
        if row_idx == 16:
            break

    piv_set = set(piv_cols)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    for fc in free_cols:
        v = [Fraction(0)] * n_cols
        v[fc] = Fraction(1)
        for ri, pc in enumerate(piv_cols):
            v[pc] = -A[ri][fc]
        for sign in (1, -1):
            lams = [sign * v[i] for i in range(q)]
            mus = [sign * v[q + t] for t in range(p)]
            if any(x < 0 for x in lams) or sum(lams, Fraction(0)) <= 0:
                continue
            rhs_sum = sum(lams, Fraction(0)) + sum(mus[1:], Fraction(0))
            if rhs_sum > 0:
                continue
            # Trim zero-weight support elements cleanly
            nz = [i for i in range(q) if lams[i] > 0]
            supp_nz = [supp[i] for i in nz]
            lams_nz = [lams[i] for i in nz]
            kind = "EMPTY_FACE" if rhs_sum < 0 else "LOWER_DIM_FACE"
            ok, reason = verify_farkas_certificate_exact(
                kind, C_E_rows_q, N_all_list, supp_nz, lams_nz, mus, valid_cand_set=valid_cand_set
            )
            if ok:
                return True, reason, supp_nz, lams_nz, mus
    return False, None, None, None, None


def extract_farkas_fallback(C_E_rows_q, Q_E, x_ref_E, N_all_list, N_all_f, cand_facets, rep_j):
    """
    Pure-numpy + exact-Fraction fallback when primary simplex basis is degenerate:
    tries (1) zero-mask parallel check, (2) perturbed-RHS simplex to pick a clean
    Caratheodory basis, and (3) exact-Q subset search over tight constraints.
    """
    k_E = Q_E.shape[1]
    other_cands = [i for i in cand_facets if i != rep_j]
    N_cand_f = N_all_f[other_cands]
    A_z = N_cand_f @ Q_E
    rhs_all = 6.0 - (N_cand_f @ x_ref_E)
    norms = np.linalg.norm(A_z, axis=1)
    zero_mask = norms < 1e-9
    cand_set = set(cand_facets)
    if np.any(zero_mask):
        for pos in np.nonzero(zero_mask & (rhs_all < -1e-7))[0]:
            ok, reason, supp_nz, lams_nz, mus = extract_farkas_from_support(
                C_E_rows_q, N_all_list, [other_cands[int(pos)]], valid_cand_set=cand_set
            )
            if ok:
                return True, reason, supp_nz, lams_nz, mus, None
    keep = np.nonzero(~zero_mask)[0]
    A_n = A_z[keep] / norms[keep, None]
    b_n = rhs_all[keep] / norms[keep]
    m = len(b_n)

    # Try unperturbed + 4 small tie-breaking RHS perturbations to break degeneracy cleanly
    for trial in range(5):
        if trial == 0:
            b_try = b_n
        else:
            rng = np.random.default_rng(9000 + trial * 137)
            b_try = b_n + rng.uniform(0.0, 1e-9, size=m)
        r0 = float(np.min(b_try)) - 1.0
        A_lp = np.zeros((m + 1 + 2 * k_E, k_E + 1), dtype=np.float64)
        b_lp = np.zeros(m + 1 + 2 * k_E, dtype=np.float64)
        A_lp[:m, :k_E] = A_n
        A_lp[:m, k_E] = 1.0
        b_lp[:m] = b_try - r0
        A_lp[m, k_E] = 1.0
        b_lp[m] = 20.0 - r0
        for j in range(k_E):
            A_lp[m + 1 + 2 * j, j] = 1.0
            b_lp[m + 1 + 2 * j] = 50.0
            A_lp[m + 1 + 2 * j + 1, j] = -1.0
            b_lp[m + 1 + 2 * j + 1] = 50.0
        c_lp = np.zeros(k_E + 1, dtype=np.float64)
        c_lp[k_E] = 1.0
        val, u_opt, active, duals = lp_max_origin_feasible_with_duals(c_lp, A_lp, b_lp, max_iter=5000)
        r_star = r0 + val
        if trial == 0 and r_star > 1e-7:
            y_int = x_ref_E + Q_E @ u_opt[:k_E]
            return False, "ACTUALLY_ACTIVE", None, None, None, y_int
        pos_cands = [other_cands[int(keep[a])] for a, d in zip(active, duals) if a < m and d > 1e-11]
        all_cands = [other_cands[int(keep[a])] for a in active if a < m]
        for supp_try in (pos_cands, all_cands):
            if supp_try:
                ok, reason, supp_nz, lams_nz, mus = extract_farkas_from_support(
                    C_E_rows_q, N_all_list, supp_try, valid_cand_set=cand_set
                )
                if ok:
                    return True, reason, supp_nz, lams_nz, mus, None
    return False, None, None, None, None, None


# ==============================================================================
# Fast Float64 Simplex Oracle (Untrusted Proposal Only — Always Verified Over Q!)
# ==============================================================================

def lp_max_origin_feasible_with_duals(c, A, b, tol=1e-10, max_iter=2000):
    """Same primal active-set simplex as probe_f12_deep, also returning duals on active basis."""
    m, d = A.shape
    x = np.zeros(d, dtype=np.float64)
    active = []

    for _ in range(d + 50):
        if len(active) == d:
            break
        if len(active) == 0:
            direction = c.copy()
        else:
            Aa = A[active]
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            direction = c - Q_a @ (Q_a.T @ c)
        if np.linalg.norm(direction) < tol:
            rng_local = np.random.default_rng(12345 + len(active))
            r = rng_local.normal(size=d)
            if len(active) > 0:
                Q_a, _ = np.linalg.qr(A[active].T, mode="reduced")
                r = r - Q_a @ (Q_a.T @ r)
            direction = r
        Ad = A @ direction
        slacks = b - A @ x
        pos = np.nonzero(Ad > tol)[0]
        if len(pos) == 0:
            return -1e9, x, active, np.zeros(len(active))
        ratios = slacks[pos] / Ad[pos]
        best_step = np.min(ratios)
        cand = pos[ratios <= best_step + 1e-11]
        x = x + best_step * direction
        added = False
        if len(active) == 0:
            active.append(int(cand[0]))
            added = True
        else:
            Aa = A[active]
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            for idx in cand:
                if idx in active:
                    continue
                v = A[idx] - Q_a @ (Q_a.T @ A[idx])
                if np.linalg.norm(v) > 1e-8:
                    active.append(int(idx))
                    added = True
                    break
        if not added:
            tight = np.nonzero(b - A @ x < 1e-8)[0]
            Aa = A[active]
            Q_a, _ = np.linalg.qr(Aa.T, mode="reduced")
            for idx in tight:
                if idx in active:
                    continue
                v = A[idx] - Q_a @ (Q_a.T @ A[idx])
                if np.linalg.norm(v) > 1e-8:
                    active.append(int(idx))
                    added = True
                    break
            if not added:
                break

    if len(active) != d:
        return -1e9, x, active, np.zeros(len(active))

    for it in range(max_iter):
        AB = A[active]
        try:
            x = np.linalg.solve(AB, b[active])
            AB_inv = np.linalg.inv(AB)
        except np.linalg.LinAlgError:
            return -1e9, x, active, np.zeros(len(active))
        duals = AB_inv.T @ c
        neg = np.nonzero(duals < -1e-9)[0]
        if len(neg) == 0:
            return float(c @ x), x, active, duals
        leave_pos = min(neg, key=lambda p: active[p]) if it > 30 else int(np.argmin(duals))
        direction = -AB_inv[:, leave_pos]
        Ad = A @ direction
        slacks = b - A @ x
        slacks[slacks < 0] = 0.0
        pos = np.nonzero(Ad > 1e-10)[0]
        if len(pos) == 0:
            return -1e9, x, active, duals
        ratios = slacks[pos] / Ad[pos]
        min_r = np.min(ratios)
        cands = pos[ratios <= min_r + 1e-11]
        enter = int(np.min(cands)) if it > 30 else int(cands[0])
        active[leave_pos] = enter
    return float(c @ x), x, active, np.zeros(len(active))


def propose_subfacet_chebyshev(Q_E, x_ref, N_all_f, cand_facets, rep_j):
    r"""
    Fast untrusted float64 LP oracle on cand_facets \ {rep_j}.
    Returns tuple: ('active', y_int) or ('parallel_bad', bad_idx) or ('dual_supp', pos_cands, all_cands).
    """
    k_E = Q_E.shape[1]
    other_cands = [i for i in cand_facets if i != rep_j]
    N_cand_f = N_all_f[other_cands]
    rhs_all = 6.0 - (N_cand_f @ x_ref)

    A_z = N_cand_f @ Q_E
    norms = np.linalg.norm(A_z, axis=1)
    zero_mask = norms < 1e-9
    if np.any(zero_mask):
        bad_pos = np.nonzero(zero_mask & (rhs_all < -1e-7))[0]
        if len(bad_pos):
            return ("parallel_bad", other_cands[int(bad_pos[0])])
    keep_idx = np.nonzero(~zero_mask)[0]
    if len(keep_idx) == 0:
        return ("active", x_ref.copy())

    A_z = A_z[keep_idx]
    norms = norms[keep_idx]
    rhs = rhs_all[keep_idx]
    A_n = A_z / norms[:, None]
    b_n = rhs / norms

    r0 = float(np.min(b_n)) - 1.0
    m = len(b_n)
    A_lp = np.zeros((m + 1 + 2 * k_E, k_E + 1), dtype=np.float64)
    b_lp = np.zeros(m + 1 + 2 * k_E, dtype=np.float64)
    A_lp[:m, :k_E] = A_n
    A_lp[:m, k_E] = 1.0
    b_lp[:m] = b_n - r0
    A_lp[m, k_E] = 1.0
    b_lp[m] = 20.0 - r0
    for j in range(k_E):
        A_lp[m + 1 + 2 * j, j] = 1.0
        b_lp[m + 1 + 2 * j] = 50.0
        A_lp[m + 1 + 2 * j + 1, j] = -1.0
        b_lp[m + 1 + 2 * j + 1] = 50.0

    c_lp = np.zeros(k_E + 1, dtype=np.float64)
    c_lp[k_E] = 1.0
    val, u_opt, active, duals = lp_max_origin_feasible_with_duals(c_lp, A_lp, b_lp, max_iter=2000)
    r_star = r0 + val
    if r_star > 1e-6:
        y_int = x_ref + Q_E @ u_opt[:k_E]
        return ("active", y_int)
    pos_cands = [other_cands[int(keep_idx[a])] for a, d in zip(active, duals) if a < m and d > 1e-11]
    all_cands = [other_cands[int(keep_idx[a])] for a in active if a < m]
    return ("dual_supp", pos_cands, all_cands)


def compact_generators(all_perms_list):
    ord_H = len(all_perms_list)
    if ord_H <= 8:
        return all_perms_list
    id_arr = np.arange(828, dtype=np.uint16)
    id_k = tuple(id_arr[:72].tolist())
    gens = []
    sub = {id_k: id_arr}
    for p in all_perms_list:
        pk = tuple(p[:72].tolist())
        if pk in sub:
            continue
        gens.append(p)
        q = list(sub.values())
        iq = 0
        while iq < len(q):
            cur = q[iq]; iq += 1
            for g in gens:
                nxt = g[cur]
                nk = tuple(nxt[:72].tolist())
                if nk not in sub:
                    sub[nk] = nxt
                    q.append(nxt)
        if len(sub) == ord_H:
            break
    assert len(sub) == ord_H
    return gens


def compute_orbits_bfs(indices, gens):
    rem = set(indices)
    orbs = []
    while rem:
        seed = min(rem)
        orb = {seed}
        q = [seed]
        while q:
            u = q.pop()
            for g in gens:
                v = int(g[u])
                if v in rem and v not in orb:
                    orb.add(v)
                    q.append(v)
        rem -= orb
        orbs.append(sorted(orb))
    return orbs


# ==============================================================================
# Deliberate Negative Controls (Proving Fake/Perturbed Duals Are Strictly Rejected!)
# ==============================================================================

def run_negative_controls(v12_list, N_all_list, N_all_f):
    """Run 4 adversarial negative controls on verify_farkas_certificate_exact."""
    v12_q = [Fraction(x) for x in v12_list]
    N0_q = [Fraction(x) for x in N_all_list[0]]
    C14_q = [v12_q, N0_q]
    results = {}

    # Control 1: Trivial fake dual using N_0 itself on facet E = {v12.y=0, N_0.y=6} (lam=[1], mu=[0,-1], rhs_sum=0)
    ok1, reason1 = verify_farkas_certificate_exact(
        "LOWER_DIM_FACE", C14_q, N_all_list, [0], [Fraction(1)], [Fraction(0), Fraction(-1)]
    )
    assert not ok1, f"NEGATIVE CONTROL 1 FAILED: trivial fake dual accepted ({reason1})!"
    results["ctrl1_trivial_self_normal_rejected"] = {"accepted": ok1, "reason": reason1}

    # Control 2: Try to prove TRUE facet rep_j=0 at k=15 is redundant via HiGHS dual extraction!
    C_root_f = np.array([v12_list], dtype=np.float64)
    _, _, Vt_r = np.linalg.svd(C_root_f, full_matrices=True)
    Q_F = Vt_r[1:].T
    proj0 = N_all_f[0] @ Q_F
    _, _, Vt_E0 = np.linalg.svd(np.vstack([C_root_f, N_all_f[0:1]]), full_matrices=True)
    Q_E0 = Vt_E0[2:].T
    x_ref0 = (6.0 / float(np.dot(proj0, proj0))) * (Q_F @ proj0)
    ok2, reason2, _, _, _, y_int2 = extract_farkas_fallback(
        C14_q, Q_E0, x_ref0, N_all_list, N_all_f, list(range(828)), 0
    )
    assert (not ok2) and (reason2 == "ACTUALLY_ACTIVE"), f"NEGATIVE CONTROL 2 FAILED: true facet rep_j=0 got ({ok2}, {reason2})!"
    results["ctrl2_true_facet_rep0_rejected_as_redundant"] = {"accepted_farkas": ok2, "reason": reason2}

    # Control 3: Perturb a genuinely redundant k=14 inequality's valid Farkas dual!
    # Find a genuinely redundant inequality on facet 0 (e.g., antipodal or redundant class at k=14)
    N_all = np.array(N_all_list, dtype=np.int64)
    cands14 = [i for i in range(828) if i != 0]
    dots0 = N_all[cands14] @ N_all[0]
    # Pick a non-parallel redundant candidate at k=14
    C14_f = np.array([v12_list, N_all_list[0]], dtype=np.float64)
    _, _, Vt14 = np.linalg.svd(C14_f, full_matrices=True)
    Q14 = Vt14[2:].T
    p14 = x_ref0
    found_red = None
    seen_cls = set()
    for idx_c, d in zip(cands14, dots0.tolist()):
        cls = (0 if idx_c < 72 else (1 if idx_c < 288 else 2), d)
        if cls in seen_cls:
            continue
        seen_cls.add(cls)
        pj = N_all_f[idx_c] @ Q14
        if np.linalg.norm(pj) < 1e-9:
            continue
        _, _, Vt_E = np.linalg.svd(np.vstack([C14_f, N_all_f[idx_c:idx_c + 1]]), full_matrices=True)
        Q_E = Vt_E[3:].T
        step = (6.0 - float(np.dot(N_all_f[idx_c], p14))) / float(np.dot(pj, pj))
        x_ref_E = p14 + step * (Q14 @ pj)
        prop = propose_subfacet_chebyshev(Q_E, x_ref_E, N_all_f, cands14, idx_c)
        if prop[0] == "dual_supp":
            C_E_q = C14_q + [[Fraction(x) for x in N_all_list[idx_c]]]
            ok_r, rsn_r, supp_r, lams_r, mus_r = extract_farkas_from_support(C_E_q, N_all_list, prop[1], valid_cand_set=set(cands14))
            assert ok_r
            found_red = (idx_c, C_E_q, rsn_r, supp_r, lams_r, mus_r)
            break
    assert found_red is not None, "Expected a non-parallel redundant class at k=14!"
    idx_c, C_E_q, rsn_r, supp_r, lams_r, mus_r = found_red

    # Control 3a: Perturb C_E_q slightly (shift last normal coord 0 by +1/1000) -> MUST REJECT!
    C_E_pert = [row[:] for row in C_E_q]
    C_E_pert[-1][0] += Fraction(1, 1000)
    ok3a, reason3a = verify_farkas_certificate_exact(rsn_r, C_E_pert, N_all_list, supp_r, lams_r, mus_r)
    assert not ok3a, f"NEGATIVE CONTROL 3a FAILED: perturbed normal accepted ({reason3a})!"
    results["ctrl3a_perturbed_normal_rejected"] = {"accepted": ok3a, "reason": reason3a, "rep_j": idx_c}

    # Control 3b: Negate BOTH (lams, mus) so vector sum == 0 STILL holds, testing strict nonnegativity guard!
    lams_neg = [-x for x in lams_r]
    mus_neg = [-x for x in mus_r]
    ok3b, reason3b = verify_farkas_certificate_exact(rsn_r, C_E_q, N_all_list, supp_r, lams_neg, mus_neg)
    assert (not ok3b) and (reason3b == "negative_or_zero_lams"), f"NEGATIVE CONTROL 3b FAILED: ({ok3b}, {reason3b})!"
    results["ctrl3b_negative_lambda_rejected"] = {"accepted": ok3b, "reason": reason3b}

    # Control 4: Perturb a true active k=14 facet (so float LP falsely calls it redundant) & check verifier rejects!
    # Take an active k=14 facet rep_a, replace its normal in C_E_fake with a shifted fake inequality where float says redundant,
    # then test its extracted dual against the TRUE unperturbed C_E_true -> MUST REJECT!
    rep_a = None
    for idx_c2 in cands14:
        pj = N_all_f[idx_c2] @ Q14
        if np.linalg.norm(pj) < 1e-9:
            continue
        _, _, Vt_E = np.linalg.svd(np.vstack([C14_f, N_all_f[idx_c2:idx_c2 + 1]]), full_matrices=True)
        Q_E = Vt_E[3:].T
        step = (6.0 - float(np.dot(N_all_f[idx_c2], p14))) / float(np.dot(pj, pj))
        x_ref_E = p14 + step * (Q14 @ pj)
        prop = propose_subfacet_chebyshev(Q_E, x_ref_E, N_all_f, cands14, idx_c2)
        if prop[0] == "active":
            rep_a = idx_c2
            break
    assert rep_a is not None
    C_Ea_true = C14_q + [[Fraction(x) for x in N_all_list[rep_a]]]
    # Pass the valid dual from `idx_c` to `rep_a` (trying to falsely prune active facet `rep_a`) -> MUST REJECT!
    ok4, reason4 = verify_farkas_certificate_exact(rsn_r, C_Ea_true, N_all_list, supp_r, lams_r, mus_r)
    assert not ok4, f"NEGATIVE CONTROL 4 FAILED: transplanted dual falsely pruned active facet {rep_a}!"
    results["ctrl4_transplanted_dual_on_active_facet_rejected"] = {"accepted": ok4, "reason": reason4, "active_rep": rep_a}

    return results


def build_farkas_certified_face_lattice(v12_list, N_all_list, N_all_f, G_all_int, sym):
    """
    Build the exact 4,427-orbit face lattice of F_{v_12} with ZERO uncertified float64 prunings:
      - Every active face verified by an exact Q interior witness (or 828-inequality vertex check).
      - Every pruned candidate certified by an exact Q Farkas dual certificate.
    Returns (root_oid, orbit_data, layer_oids, stats).
    """
    orbit_buckets = defaultdict(list)
    orbit_data = {}
    layer_oids = defaultdict(list)
    next_oid = 0

    def register_or_lookup_face(I_seed, k_pre=None, p_F_pre=None, p_F_sq_pre=None, I_closed_pre=None, C_frac_pre=None):
        nonlocal next_oid
        if I_closed_pre is not None:
            k, p_F, p_F_sq, I_closed, C_frac = k_pre, p_F_pre, p_F_sq_pre, I_closed_pre, C_frac_pre
        else:
            k, p_F, p_F_sq, I_closed, C_frac = exact_proj_origin_and_closure(I_seed, v12_list, N_all_list)

        inv = face_invariant(k, p_F_sq, I_closed, G_all_int)
        for oid in orbit_buckets[inv]:
            if k == 15:
                return oid, True, None
            if k == 14 and len(I_closed) == 1 and next(iter(I_closed)) < 72:
                return oid, True, None
            maps = _find_coset_maps(I_closed, orbit_data[oid]["I_closed"], sym, find_all=False)
            if len(maps) > 0:
                return oid, True, maps[0]

        oid = next_oid
        next_oid += 1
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
            stab_gens = compact_generators(all_stab)

        orbit_data[oid] = {
            "oid": oid,
            "k": k,
            "I_closed": I_closed,
            "p_F": p_F,
            "p_F_sq": p_F_sq,
            "C_frac": C_frac,
            "stab_gens": stab_gens,
            "stab_ord": stab_ord,
            "cand_facets": None,
            "children": [],
            "vol_q": None,
            "m2_q": None,
            "rad": None,
        }
        orbit_buckets[inv].append(oid)
        layer_oids[k].append(oid)
        return oid, False, None

    root_oid, _, _ = register_or_lookup_face(set())
    orbit_data[root_oid]["cand_facets"] = list(range(828))

    # Global exact certification counters
    farkas_counts = Counter()
    total_exact_interior_witnesses = 0
    total_exact_vertex_checks = 0
    total_farkas_seconds = 0.0
    total_highs_fallbacks = 0
    max_farkas_support = 0
    max_farkas_den_bits = 0
    uncertified_float64_prunings = 0
    layer_stats = {}

    for k in range(15, 0, -1):
        t_lay = time.time()
        oids = layer_oids[k]
        lay_lp = 0
        lay_active = 0
        lay_farkas = Counter()
        lay_farkas_t = 0.0
        avg_cand = sum(len(orbit_data[o]["cand_facets"]) for o in oids) / max(1, len(oids))

        for oid in oids:
            data = orbit_data[oid]
            I_closed = data["I_closed"]
            p_F = data["p_F"]
            p_F_sq = data["p_F_sq"]
            C_F_frac = data["C_frac"]
            C_f = np.array([[float(x) for x in row] for row in C_F_frac], dtype=np.float64)
            _, _, Vt_F = np.linalg.svd(C_f, full_matrices=True)
            Q_F = Vt_F[len(C_f):].T
            p_F_f = np.array([float(x) for x in p_F], dtype=np.float64)

            cand_facets = data["cand_facets"]
            cand_set = set(cand_facets)

            idx_orbs = compute_orbits_bfs(cand_facets, data["stab_gens"])
            absorbed = set()
            active_facet_rep_indices = []
            active_children_records = []

            for idx_orb in idx_orbs:
                rep_j = idx_orb[0]
                if rep_j in absorbed:
                    continue

                # Step 1: Check parallel hyperplane (float triggers exact Q proof; NEVER prune on float alone!)
                proj_j = N_all_f[rep_j] @ Q_F
                if np.linalg.norm(proj_j) < 1e-7:
                    tf0 = time.time()
                    ok_par, mus_par = check_exact_parallel_empty(C_F_frac, N_all_list, rep_j)
                    lay_farkas_t += time.time() - tf0
                    if ok_par:
                        farkas_counts["PARALLEL_EMPTY"] += 1
                        lay_farkas["PARALLEL_EMPTY"] += 1
                        absorbed.update(idx_orb)
                        continue

                # Step 2: Handle k == 1 (vertex candidates) 100% in exact Q!
                if k == 1:
                    lay_lp += 1
                    C_E_frac_try = C_F_frac + [[Fraction(int(x)) for x in N_all_list[rep_j]]]
                    piv_E, _ = _rref_rows_frac(C_E_frac_try, 16)
                    if len(piv_E) < 16:
                        tf0 = time.time()
                        ok_par, _ = check_exact_parallel_empty(C_F_frac, N_all_list, rep_j)
                        lay_farkas_t += time.time() - tf0
                        assert ok_par, f"k=1 rank-15 candidate not parallel-empty at oid={oid}, rep_j={rep_j}!"
                        farkas_counts["PARALLEL_EMPTY"] += 1
                        lay_farkas["PARALLEL_EMPTY"] += 1
                        absorbed.update(idx_orb)
                        continue
                    d_E_16 = [Fraction(0)] + [Fraction(6)] * 15
                    p_E_try = exact_linear_solve_frac(C_E_frac_try, d_E_16)
                    den = 1
                    for x in p_E_try:
                        den = math.lcm(den, x.denominator)
                    pn = [int(x * den) for x in p_E_try]
                    target = 6 * den
                    bad_i = None
                    for ci in cand_facets:
                        if sum(int(N_all_list[ci][c]) * pn[c] for c in range(16)) > target:
                            bad_i = ci
                            break
                    if bad_i is not None:
                        tf0 = time.time()
                        C_E_T = [[C_E_frac_try[t][r] for t in range(16)] for r in range(16)]
                        rhs_neg = [Fraction(-int(N_all_list[bad_i][r])) for r in range(16)]
                        mus_v = exact_linear_solve_frac(C_E_T, rhs_neg)
                        ok_v, rsn_v = verify_farkas_certificate_exact(
                            "VERTEX_VIOLATED", C_E_frac_try, N_all_list, [bad_i], [Fraction(1)], mus_v, valid_cand_set=cand_set
                        )
                        lay_farkas_t += time.time() - tf0
                        assert ok_v, f"k=1 exact VERTEX_VIOLATED Farkas failed: {rsn_v}!"
                        farkas_counts["VERTEX_VIOLATED"] += 1
                        lay_farkas["VERTEX_VIOLATED"] += 1
                        max_farkas_support = max(max_farkas_support, 1)
                        absorbed.update(idx_orb)
                        continue
                    y_int = None
                else:
                    # Step 3: k >= 2 — untrusted float64 LP oracle, then 100% exact Q verification!
                    C_cand_f = np.vstack([C_f, N_all_f[rep_j:rep_j + 1]])
                    _, _, Vt_E = np.linalg.svd(C_cand_f, full_matrices=True)
                    Q_E = Vt_E[len(C_cand_f):].T
                    step = (6.0 - float(np.dot(N_all_f[rep_j], p_F_f))) / float(np.dot(proj_j, proj_j))
                    x_ref_E = p_F_f + step * (Q_F @ proj_j)

                    lay_lp += 1
                    prop = propose_subfacet_chebyshev(Q_E, x_ref_E, N_all_f, cand_facets, rep_j)
                    C_E_frac_try = C_F_frac + [[Fraction(int(x)) for x in N_all_list[rep_j]]]

                    if prop[0] == "active":
                        y_int = prop[1]
                    else:
                        tf0 = time.time()
                        ok_fk = False
                        rsn_fk = None
                        supp_fk = None
                        lams_fk = None
                        mus_fk = None

                        if prop[0] == "parallel_bad":
                            ok_fk, rsn_fk, supp_fk, lams_fk, mus_fk = extract_farkas_from_support(
                                C_E_frac_try, N_all_list, [prop[1]], valid_cand_set=cand_set
                            )
                        else:
                            _, pos_cands, all_cands = prop
                            if pos_cands:
                                ok_fk, rsn_fk, supp_fk, lams_fk, mus_fk = extract_farkas_from_support(
                                    C_E_frac_try, N_all_list, pos_cands, valid_cand_set=cand_set
                                )
                            if (not ok_fk) and all_cands and (len(all_cands) != len(pos_cands)):
                                ok_fk, rsn_fk, supp_fk, lams_fk, mus_fk = extract_farkas_from_support(
                                    C_E_frac_try, N_all_list, all_cands, valid_cand_set=cand_set
                                )

                        y_fallback_active = None
                        if not ok_fk:
                            total_highs_fallbacks += 1
                            ok_fk, rsn_fk, supp_fk, lams_fk, mus_fk, y_fallback_active = extract_farkas_fallback(
                                C_E_frac_try, Q_E, x_ref_E, N_all_list, N_all_f, cand_facets, rep_j
                            )
                        lay_farkas_t += time.time() - tf0

                        if ok_fk:
                            farkas_counts[rsn_fk] += 1
                            lay_farkas[rsn_fk] += 1
                            max_farkas_support = max(max_farkas_support, len(supp_fk))
                            for x in lams_fk:
                                max_farkas_den_bits = max(max_farkas_den_bits, x.denominator.bit_length())
                            absorbed.update(idx_orb)
                            continue
                        elif y_fallback_active is not None:
                            y_int = y_fallback_active
                        else:
                            uncertified_float64_prunings += 1
                            raise RuntimeError(
                                f"FAILED to certify either primal witness or exact Q Farkas dual at k={k}, oid={oid}, rep_j={rep_j}!"
                            )

                k_E, p_E, p_E_sq, I_E_closed, C_E_frac = exact_proj_origin_and_closure(
                    set(I_closed) | {rep_j}, v12_list, N_all_list
                )
                assert k_E == k - 1

                d_E_frac = [Fraction(0)] + [Fraction(6)] * (len(C_E_frac) - 1)
                if k_E > 0:
                    ok_wit = verify_exact_interior_witness(y_int, C_E_frac, d_E_frac, N_all_list, I_E_closed)
                    assert ok_wit, f"Exact interior witness failed at k={k}, oid={oid}, rep_j={rep_j}!"
                    total_exact_interior_witnesses += 1
                else:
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
                    total_exact_vertex_checks += 1

                new_in_E = frozenset(I_E_closed - I_closed)
                E_sets_orb = {new_in_E}
                q_es = [new_in_E]
                while q_es:
                    cur_s = q_es.pop()
                    for g in data["stab_gens"]:
                        nxt_s = frozenset(int(g[x]) for x in cur_s)
                        if nxt_s not in E_sets_orb:
                            E_sets_orb.add(nxt_s)
                            q_es.append(nxt_s)

                for s_set in E_sets_orb:
                    absorbed.update(s_set)
                    active_facet_rep_indices.append(min(s_set))

                active_children_records.append((len(E_sets_orb), rep_j, I_E_closed, k_E, p_E, p_E_sq, C_E_frac))
                lay_active += 1

            if k == 1:
                assert sum(rec[0] for rec in active_children_records) == 2, f"Edge oid={oid} has != 2 endpoints!"

            for facet_orb_sz, rep_j, I_E_closed, k_E, p_E, p_E_sq, C_E_frac in active_children_records:
                child_oid, existed, map_to_rep = register_or_lookup_face(
                    I_E_closed, k_E, p_E, p_E_sq, I_E_closed, C_E_frac
                )
                child_cands_here = [idx for idx in active_facet_rep_indices if idx not in I_E_closed]
                if not existed:
                    orbit_data[child_oid]["cand_facets"] = child_cands_here
                elif map_to_rep is not None and orbit_data[child_oid]["cand_facets"] is not None:
                    if len(child_cands_here) < len(orbit_data[child_oid]["cand_facets"]):
                        orbit_data[child_oid]["cand_facets"] = [int(map_to_rep[idx]) for idx in child_cands_here]

                delta = Fraction(6) - sum(Fraction(int(N_all_list[rep_j][c])) * p_F[c] for c in range(16))
                diff_sq = sum((p_E[c] - p_F[c]) ** 2 for c in range(16))
                assert diff_sq == p_E_sq - p_F_sq
                if delta == 0:
                    assert diff_sq == 0
                    s_sign = 0
                elif delta > 0:
                    assert diff_sq > 0
                    s_sign = 1
                else:
                    assert diff_sq > 0
                    s_sign = -1
                data["children"].append((facet_orb_sz, child_oid, rep_j, s_sign, diff_sq))

        total_farkas_seconds += lay_farkas_t
        n_fk_lay = sum(lay_farkas.values())
        layer_stats[str(k)] = {
            "orbits": len(oids),
            "avg_cand": round(avg_cand, 2),
            "lps": lay_lp,
            "active_orbs": lay_active,
            "farkas_certified": dict(lay_farkas),
            "farkas_seconds": round(lay_farkas_t, 3),
            "layer_seconds": round(time.time() - t_lay, 3),
        }
        print(
            f"  [dim k={k:2d}] orbits={len(oids):4d}, LPs={lay_lp:5d}, active={lay_active:4d}, "
            f"exact_Q_Farkas={n_fk_lay:5d} ({dict(lay_farkas)}, {lay_farkas_t:.2f}s) "
            f"-> next={len(layer_oids[k-1]):4d} ({time.time()-t_lay:.2f}s)",
            flush=True,
        )

    assert uncertified_float64_prunings == 0
    stats = {
        "farkas_counts": farkas_counts,
        "total_exact_interior_witnesses": total_exact_interior_witnesses,
        "total_exact_vertex_checks": total_exact_vertex_checks,
        "total_farkas_seconds": total_farkas_seconds,
        "total_highs_fallbacks": total_highs_fallbacks,
        "max_farkas_support": max_farkas_support,
        "max_farkas_den_bits": max_farkas_den_bits,
        "uncertified_float64_prunings": uncertified_float64_prunings,
        "layer_stats": layer_stats,
    }
    return root_oid, orbit_data, layer_oids, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run negative controls + k=15,14 smoke test only")
    args = parser.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 84)
    print("EXACT Q (FRACTION) FARKAS-DUAL-HARDENED BFS ENGINE FOR BW_16 NORM-12 FACET F_{v_12}")
    print("=" * 84, flush=True)

    aut_gens_q, _, _, _, _, _ = build_exact_aut_gens()
    aut_gens_f = [np.array([[float(x) for x in row] for row in g]) for g in aut_gens_q]
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])

    v12 = np.array([-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    v12_list = v12.tolist()
    v12_q = [Fraction(x) for x in v12_list]

    W8_6 = R8[R8 @ v12 == 6]
    W8_4 = R8[R8 @ v12 == 4]
    W12_8 = R12[R12 @ v12 == 8]
    N_all = np.vstack([
        6 * W8_6 - 3 * v12[None, :],
        3 * W8_4 - v12[None, :],
        3 * W12_8 - 2 * v12[None, :],
    ])
    assert N_all.shape == (828, 16)
    assert np.all(N_all @ v12 == 0), "Normals not orthogonal to v12!"
    N_all_list = N_all.tolist()
    N_all_f = N_all.astype(np.float64)
    G_all_int = N_all @ N_all.T

    # 1. Exact Q check that N_all spans v12^perp (rank 15)
    piv_N, _ = _rref_rows_frac([[Fraction(int(x)) for x in row] for row in N_all_list[:80]], 16)
    assert len(piv_N) == 15, f"Expected rank 15 for N_all on v12^perp, got {len(piv_N)}"

    # 2. Run deliberate negative controls FIRST!
    neg_ctrl = run_negative_controls(v12_list, N_all_list, N_all_f)
    print(f"[PASS] ALL 4 deliberate negative controls strictly rejected fake/perturbed Farkas duals!", flush=True)
    for k_nc, v_nc in neg_ctrl.items():
        print(f"    {k_nc}: {v_nc}", flush=True)

    # 3. Build symmetry engine and verify EVERY generator preserves exact integer Gram matrix G_all_int!
    sym = build_symmetry_engine(N_all, aut_gens_f, v12)
    for gi, p in enumerate(sym["sym_gens_828"]):
        p_arr = np.array(p, dtype=np.int64)
        assert len(p) == 828 and len(set(p)) == 828, f"Gen {gi} not bijection!"
        assert np.array_equal(G_all_int[np.ix_(p_arr, p_arr)], G_all_int), f"Gen {gi} does not preserve exact integer Gram!"
    print(f"[PASS] Verified ALL {len(sym['sym_gens_828'])} Sym(F_{{v12}}) generators preserve exact 828x828 integer Gram matrix!", flush=True)

    if args.smoke:
        print("[SMOKE PASS] Negative controls + exact Gram symmetry check passed! Stopping at --smoke.", flush=True)
        return

    root_oid, orbit_data, layer_oids, stats = build_farkas_certified_face_lattice(
        v12_list, N_all_list, N_all_f, G_all_int, sym
    )
    farkas_counts = stats["farkas_counts"]
    total_exact_interior_witnesses = stats["total_exact_interior_witnesses"]
    total_exact_vertex_checks = stats["total_exact_vertex_checks"]
    total_farkas_seconds = stats["total_farkas_seconds"]
    total_highs_fallbacks = stats["total_highs_fallbacks"]
    max_farkas_support = stats["max_farkas_support"]
    max_farkas_den_bits = stats["max_farkas_den_bits"]
    uncertified_float64_prunings = stats["uncertified_float64_prunings"]
    layer_stats = stats["layer_stats"]

    # Exact bottom-up Q[sqrt(d)] moment accumulation
    for oid in layer_oids[0]:
        orbit_data[oid]["vol_q"] = Fraction(1)
        orbit_data[oid]["m2_q"] = Fraction(0)
        orbit_data[oid]["rad"] = 1

    for k in range(1, 16):
        for oid in layer_oids[k]:
            data = orbit_data[oid]
            vol_sum_q = Fraction(0)
            m2_sum_q = Fraction(0)
            rad_F = None
            for orb_sz, child_oid, rep_j, s_sign, s_sq in data["children"]:
                if s_sign == 0:
                    continue
                cd = orbit_data[child_oid]
                c_vol_q, c_m2_q, c_rad = cd["vol_q"], cd["m2_q"], cd["rad"]
                s_q, s_rad = sqfree_sqrt_frac(s_sq)
                term_v_q, term_rad = mul_rad(Fraction(s_sign) * s_q, s_rad, c_vol_q, c_rad)
                inner_q = s_sq * c_vol_q + c_m2_q
                term_m_q, term_rad_m = mul_rad(Fraction(s_sign) * s_q, s_rad, inner_q, c_rad)
                assert term_rad == term_rad_m
                if rad_F is None:
                    rad_F = term_rad
                else:
                    assert rad_F == term_rad
                vol_sum_q += orb_sz * term_v_q
                m2_sum_q += orb_sz * term_m_q
            assert rad_F is not None and vol_sum_q > 0
            data["vol_q"] = vol_sum_q / k
            data["m2_q"] = m2_sum_q / (k + 2)
            data["rad"] = rad_F

    # Verify ALL k=0 vertex orbits against ALL 65,760 Voronoi inequalities of BW_16!
    total_verts = 0
    vertex_summary = []
    for oid in layer_oids[0]:
        vd = orbit_data[oid]
        y_q = vd["p_F"]
        x_q = [Fraction(v12_list[c], 2) + y_q[c] for c in range(16)]
        x2_q = sum(x * x for x in x_q)
        den = 1
        for x in x_q:
            den = math.lcm(den, x.denominator)
        xn = np.array([int(x * den) for x in x_q], dtype=np.int64)
        assert int(np.max(R8 @ xn)) <= 4 * den
        assert int(np.max(R12 @ xn)) <= 6 * den
        orb_sz = 2903040 // vd["stab_ord"]
        total_verts += orb_sz
        vertex_summary.append({
            "oid": oid, "y2_exact": str(vd["p_F_sq"]), "x2_exact": str(x2_q), "orbit_size": orb_sz
        })

    euler = 0
    f_vec = {}
    for k in range(15):
        fk = sum(2903040 // orbit_data[oid]["stab_ord"] for oid in layer_oids[k])
        f_vec[k] = fk
        euler += ((-1) ** k) * fk
    assert euler == 2

    vol15_q = orbit_data[root_oid]["vol_q"]
    m2_15_q = orbit_data[root_oid]["m2_q"]
    assert orbit_data[root_oid]["rad"] == 3

    theta_12 = Fraction(61440 * 3, 16 * 4096) * vol15_q
    theta_8 = Fraction(1) - theta_12
    Ey2_12_int = m2_15_q / vol15_q
    Ey2_12_det1_over_sqrt2 = Ey2_12_int / 4

    U_pk = Fraction(207049815983, 4287303820800)
    E_x2_pk_int = 64 * U_pk
    Ey2_8_int_from_pk = (Fraction(18, 16) * E_x2_pk_int - theta_12 * (3 + Ey2_12_int)) / theta_8 - 2
    Ey2_8_det1_over_sqrt2 = Ey2_8_int_from_pk / 4
    rho_bar_sq_int = 2 * theta_8 + 3 * theta_12
    rho_bar_sq_det1_over_sqrt2 = rho_bar_sq_int / 4
    c_bw16_over_sqrt2 = Fraction(17, 120) * (Fraction(32, 306) * rho_bar_sq_det1_over_sqrt2 - U_pk)

    # Bit-for-bit parity check against archived exact moments in receipts/bw16_f12_farkas_receipt.json!
    ref = json.loads((ARTIFACT_DIR / "receipts" / "bw16_f12_farkas_receipt.json").read_text())["exact_moments"]
    parity_fields = {
        "total_orbits": len(orbit_data),
        "orbits_by_dim": {str(k): len(layer_oids[k]) for k in range(16)},
        "f_vector_F_v12": {str(k): f_vec[k] for k in range(15)},
        "euler_characteristic": euler,
        "vol15_F12_over_sqrt3": str(vol15_q),
        "m2_15_F12_over_sqrt3": str(m2_15_q),
        "theta_12_exact": str(theta_12),
        "theta_8_exact": str(theta_8),
        "Ey2_12_int_exact": str(Ey2_12_int),
        "Ey2_12_det1_over_sqrt2": str(Ey2_12_det1_over_sqrt2),
        "Ey2_8_int_from_pk": str(Ey2_8_int_from_pk),
        "Ey2_8_det1_over_sqrt2": str(Ey2_8_det1_over_sqrt2),
        "rho_bar_sq_int_exact": str(rho_bar_sq_int),
        "c_bw16_over_sqrt2": str(c_bw16_over_sqrt2),
    }
    for key, val in parity_fields.items():
        assert ref[key] == val, f"BIT-FOR-BIT PARITY MISMATCH on {key}: got {val} vs ref {ref[key]}!"

    total_farkas_all = sum(farkas_counts.values())
    total_proper_faces = sum(f_vec.values())
    wall_total = round(time.time() - t_start, 3)

    print("\n" + "=" * 84)
    print("[PASS] 100% EXACT Q (ZERO FLOAT64 PRUNING) F_{v_12} CERTIFICATION COMPLETE!!")
    print("=" * 84)
    print(f"  Total orbits                 : {len(orbit_data):,} (ref: {ref['total_orbits']:,})")
    print(f"  Total proper faces           : {total_proper_faces:,} (vertices: {total_verts:,}, chi={euler})")
    print(f"  Exact Q primal witnesses     : {total_exact_interior_witnesses:,} interior + {total_exact_vertex_checks:,} vertex")
    print(f"  Exact Q Farkas dual prunings : {total_farkas_all:,} ({dict(farkas_counts)})")
    print(f"  Uncertified float64 prunings : {uncertified_float64_prunings} (MUST BE 0)")
    print(f"  HiGHS fallbacks used         : {total_highs_fallbacks:,}")
    print(f"  Max Farkas support / den bits: {max_farkas_support} / {max_farkas_den_bits}")
    print(f"  Exact Farkas overhead time   : {total_farkas_seconds:.2f}s / {wall_total:.2f}s total")
    print(f"  Bit-for-bit match vs Paper#4 : 100% IDENTICAL across all 14 exact fields (theta_12 = {theta_12})!")

    receipt = {
        "ticket": "fs-zqss",
        "module": "exact_f12_bfs_farkas.py",
        "zero_float64_prunings": (uncertified_float64_prunings == 0),
        "uncertified_float64_prunings": uncertified_float64_prunings,
        "sym_generators_exact_gram_verified": len(sym["sym_gens_828"]),
        "total_orbits": len(orbit_data),
        "total_proper_faces": total_proper_faces,
        "total_vertices": total_verts,
        "euler_characteristic": euler,
        "exact_primal_interior_witnesses": total_exact_interior_witnesses,
        "exact_vertex_828_checks": total_exact_vertex_checks,
        "exact_farkas_dual_prunings_total": total_farkas_all,
        "exact_farkas_dual_breakdown": dict(farkas_counts),
        "highs_fallbacks_used": total_highs_fallbacks,
        "max_farkas_support_size": max_farkas_support,
        "max_farkas_denom_bits": max_farkas_den_bits,
        "bit_for_bit_parity_with_paper4": True,
        "exact_moments": parity_fields,
        "vertex_orbits_verified_all_65760": vertex_summary,
        "negative_controls": neg_ctrl,
        "layer_stats": layer_stats,
        "farkas_wall_seconds": round(total_farkas_seconds, 3),
        "total_wall_seconds": wall_total,
    }
    (OUT_DIR / "f12_farkas_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'f12_farkas_receipt.json'}!", flush=True)


if __name__ == "__main__":
    main()
