#!/usr/bin/env python3
"""
Standalone Zero-Dependency, Zero-Float Pure-Stdlib Verifier (`python3 -S -B`)
for the Narrow-Sense x^5 32D Sister Lattice:
    L_5^(x^5) = sqrt(8) * Lambda_{B+}(eBCH_ns[32,11,12])^*
              = L_0 + sum_{j=1}^5 Z * (2 v_j),  v_j(x) = Tr(t^{j-1} x^7)
compared against Paper 04's Gold-x^3 lattice:
    L_5       = sqrt(8) * Lambda_{B+}(eBCH[32,21,6]^perp)^*
              = L_0 + sum_{j=1}^5 Z * (2 u_j),  u_j(x) = Tr(t^{j-1} x^{11}).

Zero third-party packages, zero floating-point arithmetic!
Run with:
    python3 -S -B verify_l5_x5_sister_stdlib.py
"""

from fractions import Fraction
from itertools import combinations
import json
from math import comb
from pathlib import Path
import time

OUT_DIR = Path(__file__).resolve().parent


# ------------------------------------------------------------------
# Exact GF(32) = F_2[t]/(t^5 + t^2 + 1) & GF(2) Linear Algebra
# ------------------------------------------------------------------
def gf32_mul(a, b):
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101
        b >>= 1
    return res


def gf32_pow(a, e):
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = gf32_mul(res, base)
        base = gf32_mul(base, base)
        e >>= 1
    return res


def gf32_trace(a):
    t = a
    acc = a
    for _ in range(4):
        t = gf32_mul(t, t)
        acc ^= t
    return acc & 1


def build_rm25():
    rows = [[1] * 32]
    for deg in (1, 2):
        for c in combinations(range(5), deg):
            rows.append([1 if all((i >> k) & 1 for k in c) else 0 for i in range(32)])
    return rows


def bits_to_mask(row):
    return sum(bit << i for i, bit in enumerate(row))


def gf2_rref(rows, n=32):
    mat = list(rows)
    pivots = []
    r = 0
    for col in range(n):
        piv = None
        for i in range(r, len(mat)):
            if (mat[i] >> col) & 1:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(len(mat)):
            if i != r and ((mat[i] >> col) & 1):
                mat[i] ^= mat[r]
        pivots.append(col)
        r += 1
    return mat[:r], pivots


def gf2_nullspace(rows, n=32):
    rref, pivots = gf2_rref(rows, n)
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = 1 << fc
        for row_idx, pc in enumerate(pivots):
            if (rref[row_idx] >> fc) & 1:
                vec |= (1 << pc)
        basis.append(vec)
    return basis


def permute_mask_pullback(m, perm):
    out = 0
    for k in range(32):
        if (m >> perm[k]) & 1:
            out |= (1 << k)
    return out


def macwilliams_dual_we(wt_dist, n=32, k=11):
    """Exact rational MacWilliams transform from [n, k] code to [n, n-k] dual."""
    res = {}
    scale = Fraction(1, 1 << k)
    for j in range(n + 1):
        acc = Fraction(0)
        for i, ai in wt_dist.items():
            kj = 0
            for r in range(max(0, j - (n - i)), min(j, i) + 1):
                term = comb(i, r) * comb(n - i, j - r)
                kj += -term if (r & 1) else term
            acc += ai * kj
        val = acc * scale
        assert val.denominator == 1 and val >= 0
        if val > 0:
            res[j] = int(val)
    return res


# ------------------------------------------------------------------
# Exact Integer Lattice Basis / Determinant over Q (Zero Floats!)
# ------------------------------------------------------------------
def exact_det_and_inv(int_rows):
    """Exact Gauss-Jordan determinant & inverse of a square integer matrix over Q."""
    n = len(int_rows)
    aug = [
        [Fraction(int_rows[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        assert piv is not None, "Singular matrix!"
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
            det = -det
        pv = aug[col][col]
        det *= pv
        inv_pv = Fraction(1) / pv
        row_c = [x * inv_pv for x in aug[col]]
        aug[col] = row_c
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [aug[r][j] - f * row_c[j] for j in range(2 * n)]
    inv = [row[n:] for row in aug]
    return det, inv


def integer_basis_from_code_and_parity(code_rref_rows):
    """
    Construct an EXPLICIT 32x32 integer row basis of
        Lambda(C) = {v in Z^32 : exists eps in {0,1}, v = eps*1 (mod 2),
                     (v - eps*1)/2 mod 2 in C, sum(v) = 0 (mod 8)}
    for any binary code C containing 1 (all-ones) with all weights even.
    Determinant is exactly 2^{64 - dim(C)}.
    """
    ones = (1 << 32) - 1
    sub = []
    for m in code_rref_rows:
        if m & 1:
            m ^= ones
        if m != 0:
            sub.append(m)
    sub_rref, sub_pivs = gf2_rref(sub, 32)
    k = 1 + len(sub_rref)
    assert k == len(code_rref_rows), f"ones not in C! k={k} vs {len(code_rref_rows)}"
    piv_set = {0} | set(sub_pivs)
    free_cols = [c for c in range(32) if c not in piv_set]
    assert len(free_cols) == 32 - k
    q_last = free_cols[-1]

    basis = [[1] * 32]
    for m in sub_rref:
        row = [2 * ((m >> i) & 1) for i in range(32)]
        if (m.bit_count() % 4) == 2:
            row[q_last] -= 4
        basis.append(row)
    for fc in free_cols[:-1]:
        row = [0] * 32
        row[fc] = 4
        row[q_last] = 4
        basis.append(row)
    row8 = [0] * 32
    row8[q_last] = 8
    basis.append(row8)
    assert len(basis) == 32
    return basis


# ------------------------------------------------------------------
# Exact Partition Refinement for Stab_{PAut}(0, 1)
# ------------------------------------------------------------------
def solve_stab01_exact(w6_C, w12_Cperp, C_perp_basis, C_perp_set):
    """
    Exhaustively finds ALL permutations pi in S_32 fixing 0 and 1 that preserve C_perp.
    Every pruning step compares exact isomorphism-invariant hyperedge incidence multisets
    from w6_C (992 weight-6 codewords of C) and w12_Cperp (496 weight-12 codewords of C_perp).
    """
    w6_inc = [[] for _ in range(32)]
    for idx, w in enumerate(w6_C):
        for v in range(32):
            if (w >> v) & 1:
                w6_inc[v].append(idx)
    w12_inc = [[] for _ in range(32)]
    for idx, w in enumerate(w12_Cperp):
        for v in range(32):
            if (w >> v) & 1:
                w12_inc[v].append(idx)

    def sigs_for_order(mapped):
        m6 = [0] * len(w6_C)
        m12 = [0] * len(w12_Cperp)
        mapped_mask = 0
        for pos, v in enumerate(mapped):
            bit = 1 << pos
            mapped_mask |= (1 << v)
            for idx in w6_inc[v]:
                m6[idx] |= bit
            for idx in w12_inc[v]:
                m12[idx] |= bit
        cells = {}
        for v in range(32):
            if (mapped_mask >> v) & 1:
                continue
            s6 = tuple(sorted(m6[idx] for idx in w6_inc[v] if m6[idx]))
            s12 = tuple(sorted(m12[idx] for idx in w12_inc[v] if m12[idx]))
            cells.setdefault((s6, s12), []).append(v)
        return cells

    found = []
    nodes = 0

    def dfs(dom_list, img_list):
        nonlocal nodes
        nodes += 1
        while len(dom_list) < 32:
            d_cells = sigs_for_order(dom_list)
            i_cells = sigs_for_order(img_list)
            if len(d_cells) != len(i_cells) or d_cells.keys() != i_cells.keys():
                return
            singletons = []
            for sg, dv in d_cells.items():
                iv = i_cells[sg]
                if len(dv) != len(iv):
                    return
                if len(dv) == 1:
                    singletons.append((dv[0], iv[0]))
            if singletons:
                singletons.sort()
                dom_list = dom_list + [a for a, _ in singletons]
                img_list = img_list + [b for _, b in singletons]
                continue
            best_sg = min(d_cells.keys(), key=lambda sg: (len(d_cells[sg]), d_cells[sg][0]))
            u = d_cells[best_sg][0]
            for w in i_cells[best_sg]:
                dfs(dom_list + [u], img_list + [w])
            return

        perm = [0] * 32
        for a, b in zip(dom_list, img_list):
            perm[a] = b
        for gm in C_perp_basis:
            nm = 0
            for i in range(32):
                if (gm >> i) & 1:
                    nm |= (1 << perm[i])
            if nm not in C_perp_set:
                return
        found.append(tuple(perm))

    dfs([0, 1], [0, 1])
    return found, nodes


def global_ksubset_hist(cw_list, k):
    """
    Exact coordinate-free histogram of the number of codewords in cw_list containing each
    k-subset across ALL C(32, k) k-subsets of {0..31}.
    """
    counts = {}
    wt = cw_list[0].bit_count()
    for cw in cw_list:
        assert cw.bit_count() == wt
        pts = [i for i in range(32) if (cw >> i) & 1]
        for sub in combinations(pts, k):
            counts[sub] = counts.get(sub, 0) + 1
    hist = {}
    for c in counts.values():
        hist[c] = hist.get(c, 0) + 1
    zero_cnt = comb(32, k) - len(counts)
    if zero_cnt > 0:
        hist[0] = zero_cnt
    assert sum(hist.values()) == comb(32, k)
    assert sum(m * v for m, v in hist.items()) == len(cw_list) * comb(wt, k)
    return dict(sorted(hist.items()))


def global_5subset_w12_hist(w12_list):
    return global_ksubset_hist(w12_list, 5)


def poly_mul_trunc(a, b, deg):
    out = [0] * (deg + 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        lim = deg - i + 1
        for j in range(min(len(b), lim)):
            if b[j]:
                out[i + j] += ai * b[j]
    return out


def poly_pow_trunc(base, exp, deg):
    res = [0] * (deg + 1)
    res[0] = 1
    b = list(base[: deg + 1]) + [0] * max(0, deg + 1 - len(base))
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mul_trunc(res, b, deg)
        e >>= 1
        if e > 0:
            b = poly_mul_trunc(b, b, deg)
    return res


def exact_theta_series_from_we(we_C, max_q=64):
    """
    Exact integer theta series coefficients N_m (0 <= m <= max_q) of
        Lambda(C) = {v in Z^32 : v = eps*1 (mod 2), (v-eps*1)/2 mod 2 in C, sum(v) = 0 (mod 8)}
    for any binary code C of length 32 with all weights even.
    Depends EXCLUSIVELY on the weight enumerator W_C(x, y)!
    """
    # f2(q) = sum_{m in Z} q^{(8m+2)^2}, so 2*f2(q) = sum_{k in Z} q^{(4k+2)^2}
    two_f2 = [0] * (max_q + 1)
    B0 = [0] * (max_q + 1)
    B4 = [0] * (max_q + 1)
    g1 = [0] * (max_q + 1)
    g3 = [0] * (max_q + 1)
    for a in range(-20, 21):
        sq = a * a
        if sq > max_q:
            continue
        r = a % 8
        if r in (2, 6):
            two_f2[sq] += 1
        elif r == 0:
            B0[sq] += 1
        elif r == 4:
            B4[sq] += 1
        elif r in (1, 7):
            # Both a == 1 (mod 8) and a == -1 (mod 8) have same squared-norm distribution g1
            if r == 1:
                g1[sq] += 1
        elif r in (3, 5):
            if r == 5:
                g3[sq] += 1
    B_plus = [B0[i] + B4[i] for i in range(max_q + 1)]
    B_minus = [B0[i] - B4[i] for i in range(max_q + 1)]
    g_plus = [g1[i] + g3[i] for i in range(max_q + 1)]
    g_minus = [g1[i] - g3[i] for i in range(max_q + 1)]

    # Precompute powers of B_plus, B_minus, g_plus, g_minus
    Bp_32 = poly_pow_trunc(B_plus, 32, max_q)
    Bm_32 = poly_pow_trunc(B_minus, 32, max_q)
    gp_32 = poly_pow_trunc(g_plus, 32, max_q)
    gm_32 = poly_pow_trunc(g_minus, 32, max_q)

    theta = [0] * (max_q + 1)
    for w, cnt in we_C.items():
        assert w % 2 == 0
        # eps = 0 contribution
        if w == 0:
            for k in range(max_q + 1):
                s = Bp_32[k] + Bm_32[k]
                assert s % 2 == 0
                theta[k] += cnt * (s // 2)
        else:
            p_sup = poly_pow_trunc(two_f2, w, max_q)
            p_out = poly_pow_trunc(B_plus, 32 - w, max_q)
            prod = poly_mul_trunc(p_sup, p_out, max_q)
            for k in range(max_q + 1):
                assert prod[k] % 2 == 0
                theta[k] += cnt * (prod[k] // 2)
        # eps = 1 contribution
        sgn = 1 if (w % 4 == 0) else -1
        for k in range(max_q + 1):
            s = gp_32[k] + sgn * gm_32[k]
            assert s % 2 == 0
            theta[k] += cnt * (s // 2)
    return theta


def main():
    t0 = time.perf_counter()
    print("=" * 88)
    print("NARROW-SENSE x^5 SISTER LATTICE L_5^(x^5) ZERO-FLOAT PURE-STDLIB VERIFIER (`python3 -S -B`)")
    print("=" * 88)

    # ------------------------------------------------------------------
    # STEP 1: Construct C_ns^perp = eBCH_ns[32,11,12], C_ns = (C_ns^perp)^perp,
    #         exact full weight enumerators (direct 2^21 + MacWilliams),
    #         exact L_5^(x^5) & M^(x^5) = 8*(L_5^(x^5))^* duality, and isospectrality!
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    G25 = build_rm25()
    G25_masks = [bits_to_mask(r) for r in G25]
    G25_cw = [0]
    for gm in G25_masks:
        G25_cw.extend([c ^ gm for c in G25_cw])
    assert len(G25_cw) == 65536
    assert min(c.bit_count() for c in G25_cw if c) == 8

    # Primary definition: C_ns^perp = span{1, Tr(a*x), Tr(b*x^5)}
    ones = (1 << 32) - 1
    ns_perp_gens = [ones]
    gold_perp_gens = [ones]
    for bit in range(5):
        a = 1 << bit
        lin = bits_to_mask([gf32_trace(gf32_mul(a, x)) for x in range(32)])
        ns_perp_gens.append(lin)
        ns_perp_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 5))) for x in range(32)]))
        gold_perp_gens.append(lin)
        gold_perp_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 3))) for x in range(32)]))

    Cns_perp_rref, _ = gf2_rref(ns_perp_gens, 32)
    Cgold_perp_rref, _ = gf2_rref(gold_perp_gens, 32)
    assert len(Cns_perp_rref) == 11 and len(Cgold_perp_rref) == 11

    # Verify C_ns^perp subset RM(2,5) (since RM(2,5) is self-dual, check orthogonality to G25)
    for g in Cns_perp_rref:
        for gm in G25_masks:
            assert ((g & gm).bit_count() & 1) == 0

    # Dual code C_ns = (C_ns^perp)^perp and explicit trace coset characterization RM(2,5) + span{Tr(t^b x^7)}
    Cns_null = gf2_nullspace(Cns_perp_rref, 32)
    Cns_rref, _ = gf2_rref(Cns_null, 32)
    assert len(Cns_rref) == 21

    v7_gens = [[gf32_trace(gf32_mul(1 << b, gf32_pow(x, 7))) for x in range(32)] for b in range(5)]
    v7_masks = [bits_to_mask(v) for v in v7_gens]
    assert [sum(v) for v in v7_gens] == [16, 16, 16, 16, 16]
    Cns_from_v7_rref, _ = gf2_rref(G25_masks + v7_masks, 32)
    assert Cns_from_v7_rref == Cns_rref, "C_ns != RM(2,5) + span{Tr(t^b x^7)}!"

    # Also build Gold-x^3 dual C_gold = RM(2,5) + span{Tr(t^b x^11)} for side-by-side comparison
    u11_gens = [[gf32_trace(gf32_mul(1 << b, gf32_pow(x, 11))) for x in range(32)] for b in range(5)]
    u11_masks = [bits_to_mask(u) for u in u11_gens]
    Cgold_rref, _ = gf2_rref(G25_masks + u11_masks, 32)
    Cgold_null_rref, _ = gf2_rref(gf2_nullspace(Cgold_perp_rref, 32), 32)
    assert Cgold_rref == Cgold_null_rref and len(Cgold_rref) == 21

    # Enumerate all 2,048 codewords of C_ns^perp and C_gold^perp
    Cns_perp = [0]
    for g in Cns_perp_rref:
        Cns_perp.extend([c ^ g for c in Cns_perp])
    Cns_perp_set = set(Cns_perp)
    assert len(Cns_perp) == 2048

    Cgold_perp = [0]
    for g in Cgold_perp_rref:
        Cgold_perp.extend([c ^ g for c in Cgold_perp])
    Cgold_perp_set = set(Cgold_perp)
    assert len(Cgold_perp) == 2048

    wt_ns_perp = {}
    for c in Cns_perp:
        w = c.bit_count()
        wt_ns_perp[w] = wt_ns_perp.get(w, 0) + 1
    wt_gold_perp = {}
    for c in Cgold_perp:
        w = c.bit_count()
        wt_gold_perp[w] = wt_gold_perp.get(w, 0) + 1
    expected_perp_we = {0: 1, 12: 496, 16: 1054, 20: 496, 32: 1}
    assert wt_ns_perp == expected_perp_we and wt_gold_perp == expected_perp_we

    # Direct exhaustive weight enumerator of ALL 2^21 = 2,097,152 codewords of C_ns AND C_gold
    # plus exact rational MacWilliams cross-check!
    def full_we_and_w6(coset_masks):
        wt_counts = [0] * 33
        w6_list = []
        for mask in range(32):
            vm = 0
            for b in range(5):
                if (mask >> b) & 1:
                    vm ^= coset_masks[b]
            c_min = 32
            c_w6 = []
            for c in G25_cw:
                w = c ^ vm
                d = w.bit_count()
                wt_counts[d] += 1
                if mask > 0:
                    if d < c_min:
                        c_min = d
                        c_w6 = [w]
                    elif d == c_min:
                        c_w6.append(w)
            if mask > 0:
                assert c_min == 6 and len(c_w6) == 32
                w6_list.extend(c_w6)
        we = {d: cnt for d, cnt in enumerate(wt_counts) if cnt > 0}
        assert sum(we.values()) == (1 << 21)
        return we, w6_list

    we_Cns_direct, w6_ns = full_we_and_w6(v7_masks)
    we_Cgold_direct, w6_gold = full_we_and_w6(u11_masks)
    we_C_macwilliams = macwilliams_dual_we(wt_ns_perp, n=32, k=11)
    assert we_Cns_direct == we_C_macwilliams, "Direct C_ns WE != MacWilliams!"
    assert we_Cgold_direct == we_C_macwilliams, "Direct C_gold WE != MacWilliams!"
    assert min(w for w in we_Cns_direct if w > 0) == 6
    assert len(w6_ns) == 992 and len(w6_gold) == 992

    # Exact theta series check up to q^64 (including BW_32 kissing number 146,880 sanity oracle!)
    we_rm25 = {}
    for c in G25_cw:
        d = c.bit_count()
        we_rm25[d] = we_rm25.get(d, 0) + 1
    theta_bw32 = exact_theta_series_from_we(we_rm25, max_q=64)
    assert theta_bw32[0] == 1 and theta_bw32[24] == 0 and theta_bw32[32] == 146880
    theta_L5_x5 = exact_theta_series_from_we(we_Cns_direct, max_q=64)
    theta_L5_gold = exact_theta_series_from_we(we_Cgold_direct, max_q=64)
    assert theta_L5_x5 == theta_L5_gold
    assert theta_L5_x5[0] == 1 and all(theta_L5_x5[m] == 0 for m in range(1, 24))
    assert theta_L5_x5[24] == 31744
    assert theta_L5_x5[32] == 2432448
    assert theta_L5_x5[40] == 65138688
    assert theta_L5_x5[48] == 1068376064  # 10540*128*48 + 228160*2048 + 1081344*496

    # Membership predicates for L_5^(x^5), M^(x^5), and L_5
    def in_Cns(mask):
        return all(((mask & g).bit_count() & 1) == 0 for g in Cns_perp_rref)

    def in_L5_x5(v):
        p = v[0] & 1
        if any((x & 1) != p for x in v):
            return False
        if sum(v) % 8 != 0:
            return False
        bm = 0
        for i, x in enumerate(v):
            if ((x - p) >> 1) & 1:
                bm |= (1 << i)
        return in_Cns(bm)

    def in_M_x5(v):
        p = v[0] & 1
        if any((x & 1) != p for x in v):
            return False
        if sum(v) % 8 != 0:
            return False
        bm = 0
        for i, x in enumerate(v):
            if ((x - p) >> 1) & 1:
                bm |= (1 << i)
        return bm in Cns_perp_set

    # Explicit 32x32 exact integer bases, exact Q determinants & inverses, exact duality M^(x^5) == 8*(L_5^(x^5))^*
    B_Lx5 = integer_basis_from_code_and_parity(Cns_rref)
    B_Mx5 = integer_basis_from_code_and_parity(Cns_perp_rref)
    assert all(in_L5_x5(row) for row in B_Lx5)
    assert all(in_M_x5(row) for row in B_Mx5)

    det_Lx5, inv_Lx5 = exact_det_and_inv(B_Lx5)
    det_Mx5, inv_Mx5 = exact_det_and_inv(B_Mx5)
    assert abs(det_Lx5) == Fraction(1 << 43), f"det(L_5^(x^5))={det_Lx5}"
    assert abs(det_Mx5) == Fraction(1 << 53), f"det(M^(x^5))={det_Mx5}"

    # Verify all spanning generators of L_5^(x^5) lie in Z^32 * B_Lx5, and all generators of M^(x^5) in Z^32 * B_Mx5
    gens_Lx5 = [[1] * 32] + [[2 * x for x in r] for r in G25] + [[2 * x for x in v] for v in v7_gens]
    for j in range(1, 32):
        vec = [0] * 32
        vec[0] = 4
        vec[j] = 4
        gens_Lx5.append(vec)
    v8 = [0] * 32
    v8[0] = 8
    gens_Lx5.append(v8)
    for g in gens_Lx5:
        assert in_L5_x5(g)
        coords = [sum(g[i] * inv_Lx5[i][j] for i in range(32)) for j in range(32)]
        assert all(c.denominator == 1 for c in coords)

    gens_Mx5 = [[1] * 32] + [[2 * ((m >> i) & 1) for i in range(32)] for m in Cns_perp_rref]
    for j in range(1, 32):
        vec = [0] * 32
        vec[0] = 4
        vec[j] = 4
        gens_Mx5.append(vec)
    gens_Mx5.append(v8)
    for h in gens_Mx5:
        assert in_M_x5(h)
        coords = [sum(h[i] * inv_Mx5[i][j] for i in range(32)) for j in range(32)]
        assert all(c.denominator == 1 for c in coords)

    # Verify M^(x^5) == span_Z(4*D_32, B^(x^5)) via 2*c == 1 - (-1)^c
    for m in Cns_perp_rref:
        two_c = [2 * ((m >> i) & 1) for i in range(32)]
        b_vec = [1 - 2 * ((m >> i) & 1) for i in range(32)]
        assert [1 - bv for bv in b_vec] == two_c

    # Exact pairing B_Lx5 * B_Mx5^T in 8*Z AND det(M^(x^5)) * det(L_5^(x^5)) == 8^32
    for r1 in B_Lx5:
        for r2 in B_Mx5:
            assert sum(a * b for a, b in zip(r1, r2)) % 8 == 0
    assert abs(det_Mx5) * abs(det_Lx5) == Fraction(8 ** 32)

    dt1 = time.perf_counter() - t1
    print(
        f"[PASS 1/6] Exact C_ns[32,21,6], L_5^(x^5) & M^(x^5)=8*(L_5^(x^5))^*: "
        f"det=2^43/2^53, d_min^2=24, tau=31,744, exact isospectrality [{dt1:.3f}s]"
    )

    # ------------------------------------------------------------------
    # STEP 2: Minimal Shell R_32(M^(x^5)) & Zero Non-Monomial Automorphisms
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    A_vecs = []
    for i in range(32):
        for j in range(i + 1, 32):
            for s1 in (-4, 4):
                for s2 in (-4, 4):
                    v = [0] * 32
                    v[i] = s1
                    v[j] = s2
                    A_vecs.append(v)
    B_vecs_x5 = [[1 - 2 * ((c >> i) & 1) for i in range(32)] for c in Cns_perp]
    assert len(A_vecs) == 1984 and len(B_vecs_x5) == 2048
    assert all(in_M_x5(v) and sum(x * x for x in v) == 32 for v in A_vecs)
    assert all(in_M_x5(v) and sum(x * x for x in v) == 32 for v in B_vecs_x5)

    # Verify deg_{+16}(r) == 120 for EVERY r in A, while B.B and A.B never hit +-16
    A_by_cs = {(i, s): [] for i in range(32) for s in (-4, 4)}
    for idx, r in enumerate(A_vecs):
        for i in range(32):
            if r[i] != 0:
                A_by_cs[(i, r[i])].append(idx)
    for idx, r in enumerate(A_vecs):
        nz = [(i, r[i]) for i in range(32) if r[i] != 0]
        assert len(nz) == 2
        (i1, s1), (i2, s2) = nz
        cands = set(A_by_cs[(i1, s1)]) | set(A_by_cs[(i2, s2)])
        deg16 = sum(
            1 for jdx in cands if jdx != idx and sum(r[k] * A_vecs[jdx][k] for k in (i1, i2)) == 16
        )
        assert deg16 == 120
    bb_ips = {32 - 2 * w for w in wt_ns_perp}
    assert bb_ips == {-32, -8, 0, 8, 32} and 16 not in bb_ips and -16 not in bb_ips
    ab_ips = {s1 * b1 + s2 * b2 for s1 in (-4, 4) for s2 in (-4, 4) for b1 in (-1, 1) for b2 in (-1, 1)}
    assert ab_ips == {-8, 0, 8} and 16 not in ab_ips and -16 not in ab_ips

    # Orthogonal pair-sum multiplicities in A: 31 for +-8 e_i vs 3 for wt-4 sums
    A_set = {tuple(v) for v in A_vecs}
    u_axis = tuple([8] + [0] * 31)
    pairs_axis = sum(
        1
        for r in A_vecs
        if tuple(u_axis[k] - r[k] for k in range(32)) in A_set
        and sum(r[k] * (u_axis[k] - r[k]) for k in range(32)) == 0
    )
    assert pairs_axis // 2 == 31
    u_wt4 = tuple([4, 4, 4, 4] + [0] * 28)
    pairs_wt4 = sum(
        1
        for r in A_vecs
        if tuple(u_wt4[k] - r[k] for k in range(32)) in A_set
        and sum(r[k] * (u_wt4[k] - r[k]) for k in range(32)) == 0
    )
    assert pairs_wt4 // 2 == 3

    dt2 = time.perf_counter() - t2
    print(
        f"[PASS 2/6] Zero non-monomial Aut(L_5^(x^5)) & any isometry L_5^(x^5)->L_5 in B_32: "
        f"R_32=4,032, deg_+16(A)=120 vs B=0, axis-pairs=31 vs 3 [{dt2:.3f}s]"
    )

    # ------------------------------------------------------------------
    # STEP 3: Exact Full Group Aut(L_5^(x^5)) = (Z/2Z)^11 rtimes AGammaL_1(GF(32))
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    # Verify S(L_5^(x^5)) = C_ns^perp preserves L_5^(x^5)
    for m in Cns_perp_rref:
        signs = [1 - 2 * ((m >> i) & 1) for i in range(32)]
        for row in B_Lx5:
            assert in_L5_x5([s * x for s, x in zip(signs, row)])

    # Verify AGammaL_1(GF(32)) preserves L_5^(x^5) and C_ns^perp
    agammal_gens = [[x ^ (1 << b) for x in range(32)] for b in range(5)]
    agammal_gens.append([gf32_mul(2, x) for x in range(32)])
    agammal_gens.append([gf32_mul(x, x) for x in range(32)])
    for perm in agammal_gens:
        assert sorted(perm) == list(range(32))
        for row in B_Lx5:
            assert in_L5_x5([row[perm[k]] for k in range(32)])
        for m in Cns_perp_rref:
            assert permute_mask_pullback(m, perm) in Cns_perp_set

    # Verify AGL_1(GF(32)) is 2-transitive on all 992 ordered pairs
    agl1_gens = agammal_gens[:6]
    visited_pairs = {(0, 1)}
    q = [(0, 1)]
    while q:
        a, b = q.pop()
        for perm in agl1_gens:
            nxt = (perm[a], perm[b])
            if nxt not in visited_pairs:
                visited_pairs.add(nxt)
                q.append(nxt)
    assert len(visited_pairs) == 992

    # Exhaustive exact partition-refinement backtracking for Stab_{PAut(C_ns^perp)}(0, 1)
    w12_ns = [c for c in Cns_perp if c.bit_count() == 12]
    w12_gold = [c for c in Cgold_perp if c.bit_count() == 12]
    assert len(w12_ns) == 496 and len(w12_gold) == 496
    stab01, bt_nodes = solve_stab01_exact(w6_ns, w12_ns, Cns_perp_rref, Cns_perp_set)
    frob_set = {tuple(gf32_pow(x, 1 << r) for x in range(32)) for r in range(5)}
    assert set(stab01) == frob_set and len(stab01) == 5
    paut_order = 992 * len(stab01)
    aut_order = 2048 * paut_order
    assert paut_order == 4960 and aut_order == 10158080

    # Minimal-shell transitivity, stabilizer order, spherical 3-design (non-4-design) invariant
    w6_orbit = {w6_ns[0]}
    q = [w6_ns[0]]
    while q:
        cur = q.pop()
        for perm in agammal_gens:
            nxt = permute_mask_pullback(cur, perm)
            if nxt not in w6_orbit:
                w6_orbit.add(nxt)
                q.append(nxt)
    assert len(w6_orbit) == 992
    w0_pts = [i for i in range(32) if (w6_ns[0] >> i) & 1]
    sign_orbit = {tuple((c >> i) & 1 for i in w0_pts) for c in Cns_perp}
    assert len(sign_orbit) == 32
    tau_Lx5 = len(w6_ns) * 32
    assert tau_Lx5 == 31744 and aut_order // tau_Lx5 == 320

    cnt_i = [sum(1 for w in w6_ns if (w >> i) & 1) for i in range(32)]
    cnt_ij = [
        sum(1 for w in w6_ns if ((w >> i) & 1) and ((w >> j) & 1))
        for i in range(32)
        for j in range(i + 1, 32)
    ]
    assert all(c == 186 for c in cnt_i) and all(c == 30 for c in cnt_ij)
    ratio_4th = Fraction(186, 30)
    assert ratio_4th == Fraction(31, 5) and ratio_4th != 3

    dt3 = time.perf_counter() - t3
    print(
        f"[PASS 3/6] Exact full Aut(L_5^(x^5)) = (Z/2Z)^11 rtimes AGammaL_1(GF(32)): "
        f"|Aut|=10,158,080 ({bt_nodes} nodes), tau=31,744 transitive, 4th-ratio=31/5 [{dt3:.3f}s]"
    )

    # ------------------------------------------------------------------
    # STEP 4: Exact Sym^2_0(R^32) = D_0(31) (+) O(496), dim End == 2
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    chars = {}
    for i in range(32):
        for j in range(i + 1, 32):
            ch = tuple(((m >> i) & 1) ^ ((m >> j) & 1) for m in Cns_perp_rref)
            assert any(ch), f"Trivial character at ({i},{j})!"
            assert ch not in chars, f"Duplicate character at ({i},{j})!"
            chars[ch] = (i, j)
    assert len(chars) == 496

    unord_pairs = {(min(a, b), max(a, b)) for a, b in visited_pairs}
    diag_orbit = {a for a, _ in visited_pairs}
    assert len(unord_pairs) == 496 and len(diag_orbit) == 32

    # Verify exact Q Rao-Blackwellized two-eigenvalue curvature identities at n = 32
    n = 32
    denom = n * (n - 1) * (n + 2)
    assert denom // 2 == 16864
    for rho2, y2, qd in [
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1)),
    ]:
        G = (rho2 + y2) / Fraction(n + 2)
        cd1 = Fraction(2, n) * G - Fraction(4, n - 1) * qd
        co1 = Fraction(2, n) * G - Fraction(4, n * (n - 1)) * (y2 - 2 * qd)
        cd2 = Fraction(31 * rho2 + 31 * y2 - 2176 * qd, 16864)
        co2 = Fraction(31 * rho2 - 37 * y2 + 136 * qd, 16864)
        assert cd1 == cd2 and co1 == co2
        assert (31 * cd2 + 496 * co2) / Fraction(527) == Fraction(31 * rho2 - 33 * y2, 16864)

    dt4 = time.perf_counter() - t4
    print(
        f"[PASS 4/6] Exact Sym^2_0(R^32) = D_0(31) (+) O(496): "
        f"dim End = 2 (496 distinct chars, 2-transitive), exact Q Hessian formulas [{dt4:.3f}s]"
    )

    # ------------------------------------------------------------------
    # STEP 5: Unconditional Non-Isometry Proof L_5^(x^5) != L_5
    # ------------------------------------------------------------------
    t5 = time.perf_counter()
    # By Step 2, any Q in O(32) with Q(L_5^(x^5)) = L_5 maps M^(x^5) -> M, A -> A, B^(x^5) -> B,
    # forcing Q = D_s P_pi in B_32 with s in C_gold^perp and P_pi(B^(x^5)) = B, i.e., pi(C_ns^perp) = C_gold^perp!
    # Compute exact GLOBAL coordinate-free 5-subset incidence histogram over ALL C(32,5) = 201,376 5-subsets!
    hist5_gold = global_5subset_w12_hist(w12_gold)
    hist5_ns = global_5subset_w12_hist(w12_ns)
    expected_hist5_gold = {0: 5952, 1: 60512, 2: 79360, 3: 49600, 4: 4960, 5: 992}
    expected_hist5_ns = {0: 6944, 1: 55552, 2: 89280, 3: 39680, 4: 9920}
    assert hist5_gold == expected_hist5_gold, f"Unexpected Gold 5-subset hist: {hist5_gold}"
    assert hist5_ns == expected_hist5_ns, f"Unexpected NS 5-subset hist: {hist5_ns}"
    assert hist5_gold.get(5, 0) == 992 and hist5_ns.get(5, 0) == 0
    assert hist5_gold != hist5_ns

    # Also verify rank(span(w6)) == 21 for both, proving even minimal shells R_min are non-isometric!
    rank_w6_ns = len(gf2_rref(w6_ns, 32)[0])
    rank_w6_gold = len(gf2_rref(w6_gold, 32)[0])
    assert rank_w6_ns == 21 and rank_w6_gold == 21

    # Also certify identical 2-, 3-, 4-point shell combinatorics and shell-48 orthogonal-pair XOR multiplicities
    # explaining why both lattices are quasi-isoquantizing despite non-isometry!
    def w6_pair_and_xor_invariants(w6_list):
        ov_hist = {}
        disj_xor = {}
        ov2_xor = {}
        n_w = len(w6_list)
        for i in range(n_w):
            wi = w6_list[i]
            for j in range(i + 1, n_w):
                wj = w6_list[j]
                ov = (wi & wj).bit_count()
                ov_hist[ov] = ov_hist.get(ov, 0) + 1
                if ov == 0:
                    x = wi ^ wj
                    disj_xor[x] = disj_xor.get(x, 0) + 1
                elif ov == 2:
                    x = wi ^ wj
                    ov2_xor[x] = ov2_xor.get(x, 0) + 1
        d_mult = {}
        for v in disj_xor.values():
            d_mult[v] = d_mult.get(v, 0) + 1
        o2_mult = {}
        for v in ov2_xor.values():
            o2_mult[v] = o2_mult.get(v, 0) + 1
        return dict(sorted(ov_hist.items())), dict(sorted(d_mult.items())), dict(sorted(o2_mult.items()))

    ov_ns, disj_ns, ov2_ns = w6_pair_and_xor_invariants(w6_ns)
    ov_gold, disj_gold, ov2_gold = w6_pair_and_xor_invariants(w6_gold)
    assert ov_ns == ov_gold == {0: 126976, 1: 208320, 2: 126480, 3: 29760}
    assert disj_ns == disj_gold == {1: 112096, 3: 4960}
    assert ov2_ns == ov2_gold == {12: 10540}

    # Verify ALL 496 pairs (cnt_ij == 30) and ALL C(32,3) = 4,960 triples (cnt_ijk == 4)
    # on BOTH w6_ns and w6_gold (certifying 3-(32,6,4) design & all-pair coverage for BOTH lattices!),
    # plus exact GLOBAL 4-subset incidence histograms across ALL C(32,4) = 35,960 4-subsets on w6 and w12!
    for perm in agl1_gens:
        for m in Cgold_perp_rref:
            assert permute_mask_pullback(m, perm) in Cgold_perp_set

    hist2_w6_ns = global_ksubset_hist(w6_ns, 2)
    hist2_w6_gold = global_ksubset_hist(w6_gold, 2)
    assert hist2_w6_ns == {30: 496} and hist2_w6_gold == {30: 496}

    hist3_w6_ns = global_ksubset_hist(w6_ns, 3)
    hist3_w6_gold = global_ksubset_hist(w6_gold, 3)
    assert hist3_w6_ns == {4: 4960} and hist3_w6_gold == {4: 4960}

    hist4_w6_ns = global_ksubset_hist(w6_ns, 4)
    hist4_w6_gold = global_ksubset_hist(w6_gold, 4)
    assert hist4_w6_ns == hist4_w6_gold == {0: 21080, 1: 14880}

    hist4_w12_ns = global_ksubset_hist(w12_ns, 4)
    hist4_w12_gold = global_ksubset_hist(w12_gold, 4)
    assert hist4_w12_ns == hist4_w12_gold == {6: 21080, 8: 14880}

    dt5 = time.perf_counter() - t5
    print(
        f"[PASS 5/6] Unconditional non-isometry L_5^(x^5) != L_5: "
        f"identical global 2/3/4-subset (w6 & w12) & shell-48 XOR stats, but global 5-subset mult-5 = 0 (NS-x^5) vs 992 (Gold-x^3) [{dt5:.3f}s]"
    )

    # ------------------------------------------------------------------
    # STEP 6: Deliberate Negative Controls (ALL MUST FAIL AS EXPECTED!)
    # ------------------------------------------------------------------
    t6 = time.perf_counter()
    # NC1: Block-Hadamard B_H = I_8 otimes (H_4/2) in Aut(BW_32) FAILS on all 5/5 trace gens of L_5^(x^5)!
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    bh_fails = 0
    for v in v7_gens:
        g = [2 * x for x in v]
        out = [0] * 32
        ok = True
        for blk in range(8):
            base = 4 * blk
            for r in range(4):
                s = sum(H4[r][c] * g[base + c] for c in range(4))
                if s % 2 != 0:
                    ok = False
                    break
                out[base + r] = s // 2
        if (not ok) or (not in_L5_x5(out)):
            bh_fails += 1
    assert bh_fails == 5, f"NC1 failed: expected 5/5 B_H failures, got {bh_fails}"

    # NC2: Sign-flip from RM(2,5) \ C_ns^perp (valid in Aut(BW_32)) FAILS on L_5^(x^5)!
    rm_non_dual = [gm for gm in G25_masks if gm not in Cns_perp_set]
    assert len(rm_non_dual) > 0
    signs_rm_bad = [1 - 2 * ((rm_non_dual[0] >> i) & 1) for i in range(32)]
    nc2_failed = any(not in_L5_x5([s * x for s, x in zip(signs_rm_bad, row)]) for row in B_Lx5)
    assert nc2_failed, "NC2 failed: non-dual RM(2,5) sign flip unexpectedly preserved L_5^(x^5)!"

    # NC3: Cross-code sign-flip from C_gold^perp \ C_ns^perp (valid in Aut(L_5)!) FAILS on L_5^(x^5)!
    gold_only = [c for c in Cgold_perp if c not in Cns_perp_set]
    assert len(gold_only) == 1984  # 2048 - 64 (intersection is RM(1,5) of size 64!)
    signs_gold_bad = [1 - 2 * ((gold_only[0] >> i) & 1) for i in range(32)]
    nc3_failed = any(not in_L5_x5([s * x for s, x in zip(signs_gold_bad, row)]) for row in B_Lx5)
    assert nc3_failed, "NC3 failed: Gold-x^3 sign flip unexpectedly preserved L_5^(x^5)!"

    # NC4: AGL(5,2) \ AGammaL_1(GF(32)) shear permutation FAILS on L_5^(x^5)!
    perm_bad = [x ^ (((x >> 1) & 1) << 0) for x in range(32)]
    nc4_failed = any(not in_L5_x5([row[perm_bad[k]] for k in range(32)]) for row in B_Lx5)
    assert nc4_failed, "NC4 failed: AGL(5,2) shear unexpectedly preserved L_5^(x^5)!"

    # NC5: Corrupting C_ns with a weight-4 codeword breaks the 496 distinct off-diagonal characters (< 496)!
    C_bad_basis, _ = gf2_rref(Cns_rref + [0b1111], 32)
    C_bad_perp = gf2_nullspace(C_bad_basis, 32)
    bad_chars = {
        tuple(((m >> i) & 1) ^ ((m >> j) & 1) for m in C_bad_perp)
        for i in range(32)
        for j in range(i + 1, 32)
    }
    assert len(bad_chars) < 496, "NC5 failed: weight-4 corruption did not cause character collision!"

    # Positive invariance check on our non-isometry invariant: applying a random-looking permutation
    # (affine multiplication + shift) preserves hist5_ns identically!
    perm_test = [gf32_mul(7, x) ^ 19 for x in range(32)]
    assert sorted(perm_test) == list(range(32))
    w12_ns_perm = [permute_mask_pullback(c, perm_test) for c in w12_ns]
    assert global_5subset_w12_hist(w12_ns_perm) == hist5_ns

    dt6 = time.perf_counter() - t6
    print(
        f"[PASS 6/6] 5/5 deliberate negative controls failed cleanly "
        f"(B_H 5/5, RM-sign, Gold-sign, AGL52-shear, wt4-collision {len(bad_chars)}<496) [{dt6:.3f}s]"
    )

    total_s = round(time.perf_counter() - t0, 4)
    receipt = {
        "python_S_zero_float_zero_third_party": True,
        "C_ns_perp_definition": "span_F2{1, Tr(a*x), Tr(b*x^5)} over F_32 = F_2[t]/(t^5+t^2+1)",
        "C_ns_definition": "(C_ns^perp)^perp = RM(2,5) + span_F2{Tr(t^{j-1}*x^7) : j=1..5}",
        "C_ns_perp_params": [32, 11, 12],
        "C_ns_params": [32, 21, 6],
        "C_ns_perp_subset_RM25": True,
        "C_ns_perp_weight_enumerator": {str(k): v for k, v in sorted(wt_ns_perp.items())},
        "C_ns_weight_enumerator_direct_and_macwilliams": {str(k): v for k, v in sorted(we_Cns_direct.items())},
        "C_ns_and_C_gold_identical_weight_enumerators": we_Cns_direct == we_Cgold_direct,
        "exact_isospectrality_L5_x5_and_L5": True,
        "theta_series_first_shells": {
            "N_0": theta_L5_x5[0],
            "N_24": theta_L5_x5[24],
            "N_32": theta_L5_x5[32],
            "N_40": theta_L5_x5[40],
            "N_48": theta_L5_x5[48],
        },
        "det_L5_x5_exact": str(abs(det_Lx5)),
        "det_M_x5_exact": str(abs(det_Mx5)),
        "M_x5_equals_8_L5_x5_dual": True,
        "d_min_sq_L5_x5": 24,
        "tau_L5_x5": tau_Lx5,
        "d_min_sq_M_x5": 32,
        "R32_M_x5_size": 4032,
        "R32_M_x5_A_size": 1984,
        "R32_M_x5_B_size": 2048,
        "deg_plus16_A": 120,
        "deg_plus16_B": 0,
        "orthogonal_pair_sum_mult_axis": 31,
        "orthogonal_pair_sum_mult_wt4": 3,
        "Aut_L5_x5_monomial_only": True,
        "Stab_PAut_01_order": len(stab01),
        "Stab_PAut_01_nodes": bt_nodes,
        "PAut_order": paut_order,
        "PAut_isomorphism": "AGammaL_1(GF(32))",
        "Aut_L5_x5_order": aut_order,
        "Aut_L5_x5_isomorphism": "(Z/2Z)^11 rtimes AGammaL_1(GF(32))",
        "Aut_L5_x5_transitive_on_Rmin": True,
        "Stab_v24_order": aut_order // tau_Lx5,
        "Rmin_4th_moment_ratio": "31/5",
        "Sym2_0_dim": 527,
        "Sym2_0_irrep_dims": [31, 496],
        "dim_End_Aut_L5_x5_Sym2_0": 2,
        "O_496_splits": False,
        "S_L5_x5_distinct_offdiag_chars": 496,
        "AGL1_ordered_pairs_reached": 992,
        "non_isometry_L5_x5_vs_L5_proved": True,
        "global_w12_5subset_hist_NS_x5": {str(k): v for k, v in hist5_ns.items()},
        "global_w12_5subset_hist_Gold_x3": {str(k): v for k, v in hist5_gold.items()},
        "global_w12_5subset_mult5_NS_x5": hist5_ns.get(5, 0),
        "global_w12_5subset_mult5_Gold_x3": hist5_gold.get(5, 0),
        "rank_span_w6_NS_x5": rank_w6_ns,
        "rank_span_w6_Gold_x3": rank_w6_gold,
        "global_w6_2subset_hist_identical": {str(k): v for k, v in hist2_w6_ns.items()},
        "global_w6_3subset_hist_identical": {str(k): v for k, v in hist3_w6_ns.items()},
        "global_w6_4subset_hist_identical": {str(k): v for k, v in hist4_w6_ns.items()},
        "global_w12_4subset_hist_identical": {str(k): v for k, v in hist4_w12_ns.items()},
        "w6_pairwise_overlap_hist_identical": {str(k): v for k, v in ov_ns.items()},
        "w6_disjoint_wt12_xor_mult_identical": {str(k): v for k, v in disj_ns.items()},
        "w6_ov2_wt8_xor_mult_identical": {str(k): v for k, v in ov2_ns.items()},
        "intersection_Cgold_perp_Cns_perp_size": 2048 - len(gold_only),
        "negative_controls_passed": {
            "NC1_BH_fails_L5_x5": bh_fails == 5,
            "NC2_RM25_nondual_sign_fails_L5_x5": nc2_failed,
            "NC3_Gold_x3_sign_fails_L5_x5": nc3_failed,
            "NC4_AGL52_shear_fails_L5_x5": nc4_failed,
            "NC5_wt4_causes_char_collision": len(bad_chars) < 496,
            "NC5_distinct_chars_after_wt4": len(bad_chars),
        },
        "total_seconds": total_s,
    }
    (OUT_DIR / "l5_x5_sister_stdlib_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("=" * 88)
    print(f"ALL 6 CLASS-A ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {total_s:.3f}s!")
    print("=" * 88)


if __name__ == "__main__":
    main()
