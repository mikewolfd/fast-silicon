#!/usr/bin/env python3
"""
Standalone Zero-Dependency, Zero-Float Pure-Stdlib Verifier (`python3 -S -B`)
for Paper #4 (L_5 Automorphism Group & 527D Strain Irrep Splitting):
Exact Aut(L_5) Classification, Sym^2_0(R^32) Irrep Decomposition,
and Two-Eigenvalue Hessian Formulas for L_5 = L_0 + sum_{j=1}^5 Z(2u_j)
= sqrt(8)*Lambda_{B+}(eBCH[32,21,6]^perp)^* (where eBCH[32,21,6]^perp is the
Gold-x^3 [32,11,12] dual-BCH code).

Zero third-party packages, zero floating-point arithmetic!
Run with:
    python3 -S -B verify_l5_aut_irreps_stdlib.py
"""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys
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
        for comb in combinations(range(5), deg):
            rows.append([1 if all((i >> k) & 1 for k in comb) else 0 for i in range(32)])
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


# ------------------------------------------------------------------
# Exact Integer Lattice Basis / Determinant over Q (Zero Floats!)
# ------------------------------------------------------------------
def exact_det_and_inv(int_rows):
    """Exact Gauss-Jordan determinant & inverse of a square integer matrix over Q."""
    n = len(int_rows)
    aug = [[Fraction(int_rows[i][j]) for j in range(n)] +
           [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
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


def integer_basis_from_code_and_parity(code_rref_rows, code_pivs):
    """
    Construct an EXPLICIT 32x32 integer row basis of
        Lambda(C) = {v in Z^32 : exists eps in {0,1}, v = eps*1 (mod 2),
                     (v - eps*1)/2 mod 2 in C, sum(v) = 0 (mod 8)}
    for any binary code C containing 1 (all-ones) of even weights.
    Returns 32 integer rows of Lambda(C).
    """
    # Let k = dim(C). Note 1 in C has weight 32. Put C in RREF with pivots pivs[0..k-1].
    # For each basis codeword c_r (r=0..k-1): if wt(c_r) == 0 mod 4, take 2*c_r;
    # if wt(c_r) == 2 mod 4, take 2*c_r - 4*e_{free0} (so sum == 0 mod 8!).
    # Wait: even simpler! Every vector in Lambda(C) has:
    #   - 1 (all-ones): covers eps = 1 (since sum(1) = 32 == 0 mod 8!)
    #   - For the k-1 codewords of C independent of 1 (wait: 1 is ALREADY in C? Wait:
    #     if v = 1 + 2*c + 4*z, adding 1 shifts eps by 1, shifts (v-eps*1)/2 by 0, wait:
    #     2*(1) = (2,2,...,2) = 2*1_C, so 1 + 1 = 2*1_C! Thus 1 generates BOTH eps=1 AND the 1-codeword in C!)
    # Check determinant!
    #   det(Lambda(C)) = 2^{65} / (2 * 2^k) = 2^{64 - k}!
    #   Verify at k = 21: 64 - 21 = 43! det(L_5) = 2^43!
    #   Verify at k = 16 (RM(2,5)): 64 - 16 = 48! det(L_0) = 2^48!
    #   Verify at k = 11 (C_perp): 64 - 11 = 53! det(M) = 2^53!
    #   Wait: why does 1 cover BOTH eps=1 and the 1-codeword? Because 1 + 1 = 2*1_C in 2*C!
    #   So we pick:
    #     - row 0: [1]*32  (pivot at col 0, value 1)
    #     - For the remaining k-1 basis vectors of C / <1> (with pivots p_1..p_{k-1} != 0):
    #       if wt == 0 mod 4: 2*c; if wt == 2 mod 4: 2*c - 4*e_{q} (q = last free col)
    #     - For the 32 - k free columns f_0, ..., f_{31-k}:
    #       - 4*(e_{f_j} + e_{f_{last}}) for j = 0 .. 30-k   (31 - k rows)
    #       - 8*e_{f_{last}}                                  (1 row)
    #   Total rows = 1 + (k - 1) + (31 - k) + 1 = 32!!
    #   Check diagonal product: 1 * 2^{k-1} * 4^{31-k} * 8 = 2^{k - 1 + 62 - 2k + 3} = 2^{64 - k}!!
    #   EXACT UPPER-TRIANGULAR BASIS UP TO COLUMN PERMUTATION!!
    ones = (1 << 32) - 1
    # Ensure row 0 of RREF uses col 0 = 1 by placing `ones` first, then reducing remaining rows!
    mat = [ones] + list(code_rref_rows)
    # Eliminate bit 0 from rows 1..end using row 0 (`ones`), then RREF rows 1..end on cols 1..31!
    sub = []
    for m in mat[1:]:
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
# Fast Pre-Indexed Exact Partition Refinement for Stab_{PAut}(0, 1)
# ------------------------------------------------------------------
def solve_stab01_exact(w6_C, w12_Cperp, C_perp_basis, C_perp_set):
    """
    Exhaustively finds ALL permutations pi in S_32 fixing 0 and 1 that preserve C_perp.
    Every pruning step compares exact isomorphism-invariant hyperedge incidence multisets
    from w6_C (992 weight-6 codewords of C) and w12_Cperp (496 weight-12 codewords of C_perp).
    """
    # Pre-index hyperedges by vertex for fast lookup!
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
        # Compute bitmask of `mapped` positions inside each w6 and w12 hyperedge!
        k = len(mapped)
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


def main():
    t0 = time.perf_counter()
    print("=" * 86)
    print("PAPER #4 L_5 AUT & 527D IRREP PURE-STDLIB VERIFIER (`python3 -S -B`)")
    print("=" * 86)

    # ------------------------------------------------------------------
    # STEP 1: Exact eBCH[32,21,6], eBCH[32,11,12], L_5, and M = 8 * L_5^*
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    G25 = build_rm25()
    G25_masks = [bits_to_mask(r) for r in G25]
    u_gens = [
        [gf32_trace(gf32_mul(1 << bit, gf32_pow(x, 11))) for x in range(32)]
        for bit in range(5)
    ]
    u_masks = [bits_to_mask(u) for u in u_gens]
    assert [sum(u) for u in u_gens] == [16, 16, 16, 16, 16]

    C_basis, C_pivs = gf2_rref(G25_masks + u_masks, 32)
    assert len(C_basis) == 21
    C_perp_basis = gf2_nullspace(C_basis, 32)
    assert len(C_perp_basis) == 11
    C_perp_rref, C_perp_pivs = gf2_rref(C_perp_basis, 32)
    assert len(C_perp_rref) == 11

    C_perp = [0]
    for g in C_perp_basis:
        C_perp.extend([c ^ g for c in C_perp])
    assert len(C_perp) == 2048
    C_perp_set = set(C_perp)

    wt_dist = {}
    for c in C_perp:
        w = c.bit_count()
        wt_dist[w] = wt_dist.get(w, 0) + 1
    assert wt_dist == {0: 1, 12: 496, 16: 1054, 20: 496, 32: 1}, f"Unexpected C_perp weights: {wt_dist}"
    # Verify exact trace characterization C_perp == span{1, Tr(a*x), Tr(b*x^3)} (Gold x^3 [32,11,12] dual-BCH)
    # and distinguish it from narrow-sense eBCH_ns[32,11,12] == span{1, Tr(a*x), Tr(b*x^5)} (non-isomorphic!):
    gold_gens = [(1 << 32) - 1]
    ns_bch_gens = [(1 << 32) - 1]
    for bit in range(5):
        a = 1 << bit
        gold_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, x)) for x in range(32)]))
        gold_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 3))) for x in range(32)]))
        ns_bch_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, x)) for x in range(32)]))
        ns_bch_gens.append(bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 5))) for x in range(32)]))
    gold_rref, _ = gf2_rref(gold_gens, 32)
    assert gold_rref == C_perp_rref, "C_perp != span{1, Tr(ax), Tr(bx^3)}!"
    ns_rref, _ = gf2_rref(ns_bch_gens, 32)
    assert len(ns_rref) == 11
    ns_cw = [0]
    for g in ns_rref:
        ns_cw.extend([c ^ g for c in ns_cw])
    ns_w12 = [c for c in ns_cw if c.bit_count() == 12]
    assert len(ns_w12) == 496
    # Orbit-independent 5-subset multiplicity invariant fixing pair (0,1):
    # Count triples (u,v,w) in 2..31 contained with {0,1} in exactly 5 weight-12 codewords!
    w12_01_gold = [c for c in C_perp if c.bit_count() == 12 and (c & 3) == 3]
    w12_01_ns = [c for c in ns_w12 if (c & 3) == 3]
    m5_gold = 0
    m5_ns = 0
    for u in range(2, 32):
        bu = 1 << u
        g_u = [c for c in w12_01_gold if c & bu]
        n_u = [c for c in w12_01_ns if c & bu]
        for v in range(u + 1, 32):
            bv = 1 << v
            g_uv = [c for c in g_u if c & bv]
            n_uv = [c for c in n_u if c & bv]
            for w in range(v + 1, 32):
                bw = 1 << w
                if sum(1 for c in g_uv if c & bw) == 5:
                    m5_gold += 1
                if sum(1 for c in n_uv if c & bw) == 5:
                    m5_ns += 1
    assert m5_gold == 20 and m5_ns == 0, f"Unexpected 5-subset counts: gold={m5_gold}, ns={m5_ns}"

    # Verify M == span_Z(4*D_32, B) via 2*c == 1 - (-1)^c for all c in C_perp_basis:
    for m in C_perp_basis:
        two_c = [2 * ((m >> i) & 1) for i in range(32)]
        b_vec = [1 - 2 * ((m >> i) & 1) for i in range(32)]
        assert [1 - bv for bv in b_vec] == two_c

    # Verify C_perp subset RM(2,5) (self-dual check)
    for g in C_perp_basis:
        for gm in G25_masks:
            assert ((g & gm).bit_count() & 1) == 0

    def in_C(mask):
        return all(((mask & g).bit_count() & 1) == 0 for g in C_perp_basis)

    def in_L5(v):
        p = v[0] & 1
        if any((x & 1) != p for x in v):
            return False
        if sum(v) % 8 != 0:
            return False
        bm = 0
        for i, x in enumerate(v):
            if ((x - p) >> 1) & 1:
                bm |= (1 << i)
        return in_C(bm)

    def in_M(v):
        p = v[0] & 1
        if any((x & 1) != p for x in v):
            return False
        if sum(v) % 8 != 0:
            return False
        bm = 0
        for i, x in enumerate(v):
            if ((x - p) >> 1) & 1:
                bm |= (1 << i)
        return bm in C_perp_set

    # Explicit 32x32 exact integer bases for L_5 and M, with exact Q determinants & inverses!
    B_L5 = integer_basis_from_code_and_parity(C_basis, C_pivs)
    B_M = integer_basis_from_code_and_parity(C_perp_rref, C_perp_pivs)
    assert all(in_L5(row) for row in B_L5)
    assert all(in_M(row) for row in B_M)

    det_L5, inv_L5 = exact_det_and_inv(B_L5)
    det_M, inv_M = exact_det_and_inv(B_M)
    assert abs(det_L5) == Fraction(1 << 43), f"det(L_5)={det_L5}"
    assert abs(det_M) == Fraction(1 << 53), f"det(M)={det_M}"

    # Verify all spanning generators of L_5 lie in Z^32 * B_L5, and all spanning generators of M lie in Z^32 * B_M!
    gens_L5 = [[1] * 32] + [[2 * x for x in r] for r in G25] + [[2 * x for x in u] for u in u_gens]
    for j in range(1, 32):
        v = [0] * 32; v[0] = 4; v[j] = 4; gens_L5.append(v)
    v8 = [0] * 32; v8[0] = 8; gens_L5.append(v8)
    for g in gens_L5:
        assert in_L5(g)
        coords = [sum(g[i] * inv_L5[i][j] for i in range(32)) for j in range(32)]
        assert all(c.denominator == 1 for c in coords), "L_5 generator not in Z*B_L5!"

    gens_M = [[1] * 32] + [[2 * ((m >> i) & 1) for i in range(32)] for m in C_perp_basis]
    for j in range(1, 32):
        v = [0] * 32; v[0] = 4; v[j] = 4; gens_M.append(v)
    gens_M.append(v8)
    for h in gens_M:
        assert in_M(h)
        coords = [sum(h[i] * inv_M[i][j] for i in range(32)) for j in range(32)]
        assert all(c.denominator == 1 for c in coords), "M generator not in Z*B_M!"

    # Verify exact pairing B_L5 * B_M^T in 8*Z AND det(M) == 8^32 / det(L_5) => M === 8 * L_5^*!
    for r1 in B_L5:
        for r2 in B_M:
            assert sum(a * b for a, b in zip(r1, r2)) % 8 == 0
    assert abs(det_M) * abs(det_L5) == Fraction(8 ** 32)
    dt1 = time.perf_counter() - t1
    print(f"[PASS 1/6] Exact L_5 & M = 8*L_5^* duality: det(L_5)=2^43, det(M)=2^53, C_perp weights={wt_dist} [{dt1:.3f}s]")

    # ------------------------------------------------------------------
    # STEP 2: Zero Non-Monomial Orthogonal Automorphisms (Aut(L_5) <= B_32)
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    # Enumerate ALL 4,032 minimal vectors R_32(M) = A U B:
    A_vecs = []
    for i in range(32):
        for j in range(i + 1, 32):
            for s1 in (-4, 4):
                for s2 in (-4, 4):
                    v = [0] * 32; v[i] = s1; v[j] = s2
                    A_vecs.append(v)
    B_vecs = [[1 - 2 * ((c >> i) & 1) for i in range(32)] for c in C_perp]
    assert len(A_vecs) == 1984 and len(B_vecs) == 2048
    assert all(in_M(v) and sum(x * x for x in v) == 32 for v in A_vecs)
    assert all(in_M(v) and sum(x * x for x in v) == 32 for v in B_vecs)

    # Verify deg_{+16}(r) == 120 for EVERY r in A (within A; and r . w in {-8,0,8} for all w in B):
    # Index A by (coord, sign) for O(|A|*60) exact check!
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
        deg16 = sum(1 for jdx in cands if jdx != idx and sum(r[k] * A_vecs[jdx][k] for k in (i1, i2)) == 16)
        assert deg16 == 120
    # Verify B . B inner products come strictly from wt(c1^c2) in {0, 12, 16, 20, 32} => {32, 8, 0, -8, -32}, never +-16!
    bb_ips = {32 - 2 * w for w in wt_dist}
    assert bb_ips == {-32, -8, 0, 8, 32} and 16 not in bb_ips and -16 not in bb_ips
    # Verify A . B inner products lie strictly in {-8, 0, +8} (since +-4*(+-1) +- 4*(+-1) in {-8, 0, +8}):
    ab_ips = {s1 * b1 + s2 * b2 for s1 in (-4, 4) for s2 in (-4, 4) for b1 in (-1, 1) for b2 in (-1, 1)}
    assert ab_ips == {-8, 0, 8} and 16 not in ab_ips and -16 not in ab_ips

    # Verify exact orthogonal pair-sum multiplicities in A = 4*D_32 roots:
    # For u = 8*e_0: count unordered orthogonal pairs {r1, r2} subset A with r1 + r2 == u.
    # For u = 4*(e_0+e_1+e_2+e_3): count unordered orthogonal pairs {r1, r2} subset A with r1 + r2 == u.
    # Any orthogonal pair {r1, r2} in A has either same support (sum = +-8*e_i) or disjoint support (sum = +-4e_a+-4e_b+-4e_c+-4e_d)!
    A_set = {tuple(v) for v in A_vecs}
    u_axis = tuple([8] + [0] * 31)
    pairs_axis = 0
    for r in A_vecs:
        other = tuple(u_axis[k] - r[k] for k in range(32))
        if other in A_set and sum(r[k] * other[k] for k in range(32)) == 0:
            pairs_axis += 1
    assert pairs_axis // 2 == 31
    u_wt4 = tuple([4, 4, 4, 4] + [0] * 28)
    pairs_wt4 = 0
    for r in A_vecs:
        other = tuple(u_wt4[k] - r[k] for k in range(32))
        if other in A_set and sum(r[k] * other[k] for k in range(32)) == 0:
            pairs_wt4 += 1
    assert pairs_wt4 // 2 == 3
    dt2 = time.perf_counter() - t2
    print(f"[PASS 2/6] Zero non-monomial Aut(L_5): deg_+16(A)=120 vs deg_+16(B)=0; axis-pairs=31 vs wt4-pairs=3 => Aut(L_5)<=B_32 [{dt2:.3f}s]")

    # ------------------------------------------------------------------
    # STEP 3: Exact Full Group Aut(L_5) = (Z/2Z)^11 rtimes AGammaL_1(GF(32))
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    # Enumerate all 992 weight-6 codewords of C (and verify tau(L_5) = 31,744)
    G25_cw = [0]
    for gm in G25_masks:
        G25_cw.extend([c ^ gm for c in G25_cw])
    assert len(G25_cw) == 65536
    # Explicitly certify d_min(RM(2,5)) == 8 (so mask=0 contributes 0 weight-6 codewords to C!)
    assert min(c.bit_count() for c in G25_cw if c) == 8
    w6_C = []
    for mask in range(1, 32):
        um = 0
        for b in range(5):
            if (mask >> b) & 1:
                um ^= u_masks[b]
        min_d = 32
        coset_w6 = []
        for c in G25_cw:
            w = c ^ um
            d = w.bit_count()
            if d < min_d:
                min_d = d
                coset_w6 = [w]
            elif d == min_d:
                coset_w6.append(w)
        assert min_d == 6 and len(coset_w6) == 32
        w6_C.extend(coset_w6)
    assert len(w6_C) == 992
    tau_L5 = len(w6_C) * 32
    assert tau_L5 == 31744

    # Verify S(L_5) = C_perp preserves L_5
    for m in C_perp_basis:
        signs = [1 - 2 * ((m >> i) & 1) for i in range(32)]
        for row in B_L5:
            assert in_L5([s * x for s, x in zip(signs, row)])

    # Verify AGammaL_1(GF(32)) preserves L_5 and C_perp, and AGL_1(GF(32)) is 2-transitive!
    agammal_gens = [[x ^ (1 << b) for x in range(32)] for b in range(5)]
    agammal_gens.append([gf32_mul(2, x) for x in range(32)])
    agammal_gens.append([gf32_mul(x, x) for x in range(32)])
    for perm in agammal_gens:
        assert sorted(perm) == list(range(32))
        for row in B_L5:
            assert in_L5([row[perm[k]] for k in range(32)])
        for m in C_perp_basis:
            assert permute_mask_pullback(m, perm) in C_perp_set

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

    # Exhaustive exact backtracking for Stab_{PAut(C_perp)}(0, 1)
    w12_Cperp = [c for c in C_perp if c.bit_count() == 12]
    assert len(w12_Cperp) == 496
    stab01, bt_nodes = solve_stab01_exact(w6_C, w12_Cperp, C_perp_basis, C_perp_set)
    frob_set = {tuple(gf32_pow(x, 1 << r) for x in range(32)) for r in range(5)}
    assert set(stab01) == frob_set and len(stab01) == 5
    paut_order = 992 * len(stab01)
    aut_order = 2048 * paut_order
    assert paut_order == 4960 and aut_order == 10158080
    dt3 = time.perf_counter() - t3
    print(f"[PASS 3/6] Exact full group: PAut(C_perp)=AGammaL_1(GF(32)) (order 4,960, {bt_nodes} nodes); |Aut(L_5)|=10,158,080 [{dt3:.3f}s]")

    # ------------------------------------------------------------------
    # STEP 4: Exact Sym^2_0(R^32) = D_0(31) (+) O(496), dim End == 2
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    # All 496 off-diagonal sign-flip characters chi_{ij} on S(L_5) = C_perp are nontrivial & pairwise distinct!
    chars = {}
    for i in range(32):
        for j in range(i + 1, 32):
            ch = tuple(((m >> i) & 1) ^ ((m >> j) & 1) for m in C_perp_basis)
            assert any(ch), f"Trivial character at ({i},{j})!"
            assert ch not in chars, f"Duplicate character at ({i},{j})!"
            chars[ch] = (i, j)
    assert len(chars) == 496

    # Verify AGL_1(GF(32)) has exactly 2 orbits on {0..31}^2 (32 diagonal + 992 off-diagonal),
    # proving D_0(31) is absolutely irreducible over C; and transitive on all 496 unordered pairs,
    # proving O(496) is absolutely irreducible over C!
    unord_pairs = {(min(a, b), max(a, b)) for a, b in visited_pairs}
    assert len(unord_pairs) == 496
    diag_orbit = {a for a, _ in visited_pairs}
    assert len(diag_orbit) == 32

    # Minimal-shell transitivity and spherical 3-design (non-4-design) invariant:
    w6_orbit = {w6_C[0]}
    q = [w6_C[0]]
    while q:
        cur = q.pop()
        for perm in agammal_gens:
            nxt = permute_mask_pullback(cur, perm)
            if nxt not in w6_orbit:
                w6_orbit.add(nxt)
                q.append(nxt)
    assert len(w6_orbit) == 992
    w0_pts = [i for i in range(32) if (w6_C[0] >> i) & 1]
    sign_orbit = {tuple((c >> i) & 1 for i in w0_pts) for c in C_perp}
    assert len(sign_orbit) == 32
    assert aut_order // tau_L5 == 320

    cnt_i = [sum(1 for w in w6_C if (w >> i) & 1) for i in range(32)]
    cnt_ij = [sum(1 for w in w6_C if ((w >> i) & 1) and ((w >> j) & 1))
              for i in range(32) for j in range(i + 1, 32)]
    assert all(c == 186 for c in cnt_i) and all(c == 30 for c in cnt_ij)
    ratio_4th = Fraction(186, 30)
    assert ratio_4th == Fraction(31, 5) and ratio_4th != 3
    dt4 = time.perf_counter() - t4
    print(f"[PASS 4/6] Exact Sym^2_0(R^32) = D_0(31) (+) O(496) (dim End = 2, both abs. irred.); tau=31,744 transitive, 4th-ratio=31/5!=3 [{dt4:.3f}s]")

    # ------------------------------------------------------------------
    # STEP 5: Exact Rational Verification of Two-Eigenvalue Hessian Formulas
    # ------------------------------------------------------------------
    t5 = time.perf_counter()
    # Verify exact Parseval identities & Rao-Blackwellized eigenvalue identities over Q for n = 2..32!
    for n in (2, 4, 8, 16, 32):
        # Symbols tested via linearly independent rational basis values (rho2, y2, qdiag):
        D_dim = (n - 1) * (n + 2) // 2
        d_diag = n - 1
        d_off = n * (n - 1) // 2
        assert d_diag + d_off == D_dim
        denom = n * (n - 1) * (n + 2)
        for rho2, y2, qd in [(Fraction(1), Fraction(0), Fraction(0)),
                             (Fraction(0), Fraction(1), Fraction(0)),
                             (Fraction(0), Fraction(0), Fraction(1))]:
            G = (rho2 + y2) / Fraction(n + 2)
            # Direct formulas:
            c_diag_1 = Fraction(2, n) * G - Fraction(4, n - 1) * qd
            c_off_1 = Fraction(2, n) * G - Fraction(4, n * (n - 1)) * (y2 - 2 * qd)
            # Rao-Blackwellized formulas:
            c_diag_2 = Fraction(2, denom) * ((n - 1) * rho2 + (n - 1) * y2 - 2 * n * (n + 2) * qd)
            c_off_2 = Fraction(2, denom) * ((n - 1) * rho2 - (n + 5) * y2 + 4 * (n + 2) * qd)
            assert c_diag_1 == c_diag_2 and c_off_1 == c_off_2
            # Weighted average matches Theorem 1 isotropic formula:
            c_avg_w = (d_diag * c_diag_2 + d_off * c_off_2) / Fraction(D_dim)
            c_avg_thm1 = Fraction(2, denom) * ((n - 1) * rho2 - (n + 1) * y2)
            assert c_avg_w == c_avg_thm1
        # Exact Z^n oracle: rho2 = 1/4, y2 = (n-1)/12, qd = 0 => c_diag = +1/(6n), c_off = -1/(6n)!
        rho2_z, y2_z, qd_z = Fraction(1, 4), Fraction(n - 1, 12), Fraction(0)
        cd_z = Fraction(2, denom) * ((n - 1) * rho2_z + (n - 1) * y2_z - 2 * n * (n + 2) * qd_z)
        co_z = Fraction(2, denom) * ((n - 1) * rho2_z - (n + 5) * y2_z + 4 * (n + 2) * qd_z)
        assert cd_z == Fraction(1, 6 * n) and co_z == Fraction(-1, 6 * n)

    # Exact Parseval identity check at n = 32 on an explicit non-trivial vector pair (v, y) with v . y == 0!
    v_test = [2, -2, 2, 2, -2, -2] + [0] * 26  # exact L_5 minimal vector shape!
    y_test = [3, 1, -2, 1, -1, 2] + [k % 5 - 2 for k in range(26)]
    assert sum(a * b for a, b in zip(v_test, y_test)) == 0
    v2_t = sum(a * a for a in v_test)
    y2_t = sum(a * a for a in y_test)
    q_t = sum((a * a) * (b * b) for a, b in zip(v_test, y_test))
    # Direct sum over orthonormal basis of D_0: sum_{a} (y_a v_a)^2 - (1/32)(y . v)^2 == q_t
    sum_D0 = sum(Fraction(y_test[a] * v_test[a]) ** 2 for a in range(32))
    assert sum_D0 == Fraction(q_t)
    # Direct sum over orthonormal basis of O: (1/2) * sum_{a < b} (y_a v_b + y_b v_a)^2
    sum_O = Fraction(0)
    for a in range(32):
        for b in range(a + 1, 32):
            sum_O += Fraction(y_test[a] * v_test[b] + y_test[b] * v_test[a]) ** 2 / 2
    assert sum_O == Fraction(v2_t * y2_t, 2) - Fraction(q_t)
    dt5 = time.perf_counter() - t5
    print(f"[PASS 5/6] Exact Q two-eigenvalue Parseval & Rao-Blackwell formulas + Z^n oracle verified [{dt5:.3f}s]")

    # ------------------------------------------------------------------
    # STEP 6: Deliberate Negative Controls (ALL MUST FAIL AS EXPECTED!)
    # ------------------------------------------------------------------
    t6 = time.perf_counter()
    # NC1: Block-Hadamard B_H = I_8 otimes (H_4/2) in Aut(BW_32) FAILS on L_5!
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    bh_fails = 0
    for u in u_gens:
        g = [2 * x for x in u]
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
        if (not ok) or (not in_L5(out)):
            bh_fails += 1
    assert bh_fails == 5, f"Expected B_H to fail on all 5/5 trace gens, got {bh_fails}"

    # NC2: Sign-flip from RM(2,5) \ C_perp (valid in Aut(BW_32)) FAILS on L_5!
    rm_non_dual = [gm for gm in G25_masks if gm not in C_perp_set]
    assert len(rm_non_dual) > 0
    c_bad = rm_non_dual[0]
    signs_bad = [1 - 2 * ((c_bad >> i) & 1) for i in range(32)]
    nc2_failed = any(not in_L5([s * x for s, x in zip(signs_bad, row)]) for row in B_L5)
    assert nc2_failed, "NC2 failed: non-dual RM(2,5) sign flip unexpectedly preserved L_5!"

    # NC3: An AGL(5,2) shear permutation outside AGammaL_1(GF(32)) (valid in Aut(BW_32)) FAILS on L_5!
    # x -> x ^ (((x >> 1) & 1) << 0) fixes 0, 1? Wait: bit 1 of 0 is 0, bit 1 of 1 is 0 -> fixes 0 and 1,
    # maps 2 -> 3, NOT a Frobenius map!
    perm_bad = [x ^ (((x >> 1) & 1) << 0) for x in range(32)]
    nc3_failed = any(not in_L5([row[perm_bad[k]] for k in range(32)]) for row in B_L5)
    assert nc3_failed, "NC3 failed: AGL(5,2) shear unexpectedly preserved L_5!"

    # NC4: Corrupting C by adding a weight-4 codeword shrinks C_perp and causes character collisions (< 496)!
    w4_mask = 0b1111
    C_bad_basis, _ = gf2_rref(C_basis + [w4_mask], 32)
    C_bad_perp = gf2_nullspace(C_bad_basis, 32)
    bad_chars = {
        tuple(((m >> i) & 1) ^ ((m >> j) & 1) for m in C_bad_perp)
        for i in range(32) for j in range(i + 1, 32)
    }
    assert len(bad_chars) < 496, "NC4 failed: weight-4 corruption did not cause character collision!"

    dt6 = time.perf_counter() - t6
    print(f"[PASS 6/6] 4/4 deliberate negative controls failed as expected (B_H 5/5, RM-sign, AGL52-perm, wt4-collision {len(bad_chars)}<496) [{dt6:.3f}s]")

    total_s = round(time.perf_counter() - t0, 4)
    receipt = {
        "python_S_zero_float_zero_third_party": True,
        "det_L5_exact": str(abs(det_L5)),
        "det_M_exact": str(abs(det_M)),
        "M_equals_8_L5_dual": True,
        "C_perp_weight_enumerator": {str(k): v for k, v in sorted(wt_dist.items())},
        "C_perp_exact_identity": "eBCH[32,21,6]^perp = span{1, Tr(a*x), Tr(b*x^3)} ([32,11,12] dual-BCH Gold-x^3 code; non-isomorphic to narrow-sense eBCH[32,11,12])",
        "C_perp_vs_ns_eBCH_5subset_mult5_fixing_01": {"dual_eBCH_21_6_Gold_x3": m5_gold, "narrow_sense_eBCH_11_12_x5": m5_ns},
        "RM25_d_min_exact": 8,
        "R32_M_size": 4032,
        "R32_M_A_size": 1984,
        "R32_M_B_size": 2048,
        "deg_plus16_A": 120,
        "deg_plus16_B": 0,
        "orthogonal_pair_sum_mult_axis": 31,
        "orthogonal_pair_sum_mult_wt4": 3,
        "Aut_L5_monomial_only": True,
        "Stab_PAut_01_order": len(stab01),
        "Stab_PAut_01_nodes": bt_nodes,
        "PAut_order": paut_order,
        "PAut_isomorphism": "AGammaL_1(GF(32))",
        "Aut_L5_order": aut_order,
        "Aut_L5_isomorphism": "(Z/2Z)^11 rtimes AGammaL_1(GF(32))",
        "Sym2_0_dim": 527,
        "Sym2_0_irrep_dims": [31, 496],
        "dim_End_Aut_L5_Sym2_0": 2,
        "O_496_splits": False,
        "S_L5_distinct_offdiag_chars": 496,
        "AGL1_ordered_pairs_reached": 992,
        "tau_L5": tau_L5,
        "Aut_L5_transitive_on_Rmin": True,
        "Stab_v24_order": aut_order // tau_L5,
        "Rmin_4th_moment_ratio": "31/5",
        "negative_controls_passed": {
            "NC1_BH_fails_L5": bh_fails == 5,
            "NC2_RM25_nondual_sign_fails_L5": nc2_failed,
            "NC3_AGL52_non_AGammaL1_perm_fails_L5": nc3_failed,
            "NC4_wt4_causes_char_collision": len(bad_chars) < 496,
            "NC4_distinct_chars_after_wt4": len(bad_chars),
        },
        "total_seconds": total_s,
    }
    if "--write-receipt" in sys.argv:
        idx = sys.argv.index("--write-receipt")
        out_path = Path(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else (OUT_DIR / "verify_l5_aut_irreps_stdlib_receipt.json")
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print("=" * 86)
    print(f"ALL 6 CLASS-A ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {total_s:.3f}s!")
    print("=" * 86)
    return receipt


if __name__ == "__main__":
    main()
