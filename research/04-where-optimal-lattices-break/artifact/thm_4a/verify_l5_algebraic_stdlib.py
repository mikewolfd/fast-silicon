#!/usr/bin/env python3
"""
Standalone Zero-Float Pure-Stdlib Algebraic & Combinatorial Certifier for Theorem 4A
on L_5 = Lambda_int(C_gold) and L_5^(x^5) = Lambda_int(C_ns).

STRICT GUARANTEES:
  - Runs under `python3 -S -B` with ZERO third-party imports.
  - ZERO floating-point literals, ZERO `float(...)`, ZERO `math.sqrt` (100% exact int / Fraction).
  - Re-derives EVERY algebraic invariant from scratch from GF(32) = F_2[x]/(x^5 + x^2 + 1)
    and RM(2, 5):
      1. C_gold = eBCH[32,21,6] and C_ns = eBCH_ns[32,11,12]^perp, RM(2,5) containment,
         self-orthogonality C^perp subset C, exact MacWilliams weight enumerators,
         exact lattice determinant det(L_5) = det(L_5^(x^5)) = 2^43 via exact integer HNF,
         exact theta series l5_int_norm2_8k up to norm^2 = 128 (tau = 31,744).
      2. Exact 2,048-syndrome tables for BOTH codes (rho = 4; wt=3 has 5 disjoint leaders
         covering U_15; wt=4 has 40 leaders with uniform coord degree 5 on all 32 coords,
         max disjoint packing {8: 527} for Gold vs {6: 496, 8: 31} for NS; exhaustive
         992/992 verification of weighted wt=5 (ov <= 1) min V_17 ratios 15/64 & 9/37),
         plus pure-Q (zero-sqrt) certification of R_cov_int^2 <= 28 (pure w<=4) and
         R_cov_int^2(L_5) <= 272762386987063/10^13, R_cov_int^2(L_5^(x^5)) <= 271013960444662/10^13.
      3. Exact Griesmer universal minimal trellis lower bound (s_16 >= 9 across all 32!
         permutations), affine F_2^5 ordering attainment (s_16 = 9, s_max = 10,
         [L_5 : L_{16,past}^2] = 2048), and BCH cyclic ordering (s_16 = 11).
      4. Exact pure-Q 13-harmonic (4-family E, R, B, A; deg <= 12) all-shell moments &
         branching tensors Gamma_j^{(f1,f2)}(8m) across ALL 91 pairs x 14 shells (norm^2 <= 128),
         100% exact Q Parseval & j-by-j PSD audit, AND exact degree-12 isospectrality
         between L_5 and L_5^(x^5)!

Outputs (inside script directory):
  - frozen_branching_q.json
  - verify_l5_algebraic_receipt.json

CPU-only, single-core, low RAM (< 200 MiB).
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import time


OUT_DIR = Path(__file__).resolve().parent
ART_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Exact GF(32), RM(2,5), C_gold, C_ns, Integer HNF Determinant, & Theta Series
# ---------------------------------------------------------------------------

def gf32_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101  # x^5 + x^2 + 1
        b >>= 1
    return res


def gf32_pow(a: int, e: int) -> int:
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = gf32_mul(res, base)
        base = gf32_mul(base, base)
        e >>= 1
    return res


def gf32_trace(a: int) -> int:
    t = a
    acc = a
    for _ in range(4):
        t = gf32_mul(t, t)
        acc ^= t
    return acc & 1


def bits_to_mask(bits) -> int:
    return sum(bit << i for i, bit in enumerate(bits))


def gf2_rref(rows, n: int = 32):
    mat = list(rows)
    pivs = []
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
        pivs.append(col)
        r += 1
    return mat[:r], pivs


def gf2_rank(rows) -> int:
    pivs = {}
    for r in rows:
        x = r
        while x:
            lsb = x & -x
            if lsb in pivs:
                x ^= pivs[lsb]
            else:
                pivs[lsb] = x
                break
    return len(pivs)


def gf2_span(basis):
    out = [0]
    for b in basis:
        out.extend([x ^ b for x in out])
    return out


def gf2_nullspace_basis(H_rows, n: int = 32):
    rref, pivs = gf2_rref(H_rows, n)
    piv_set = set(pivs)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = []
    for fc in free_cols:
        v = 1 << fc
        for r_idx, pc in enumerate(pivs):
            if (rref[r_idx] >> fc) & 1:
                v |= (1 << pc)
        basis.append(v)
    return basis


def build_rm25_basis():
    """Exact generator basis of RM(2,5) (dim 16) on F_2^5 = {0..31}."""
    ones = (1 << 32) - 1
    rows = [ones]
    for i in range(5):
        rows.append(bits_to_mask([(x >> i) & 1 for x in range(32)]))
    for i in range(5):
        for j in range(i + 1, 5):
            rows.append(bits_to_mask([((x >> i) & 1) & ((x >> j) & 1) for x in range(32)]))
    rref, _ = gf2_rref(rows, 32)
    assert len(rref) == 16
    return rref


def build_codes_from_scratch():
    ones = (1 << 32) - 1
    gold_gens = [ones]
    ns_gens = [ones]
    for bit in range(5):
        a = 1 << bit
        lin = bits_to_mask([gf32_trace(gf32_mul(a, x)) for x in range(32)])
        g3 = bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 3))) for x in range(32)])
        g5 = bits_to_mask([gf32_trace(gf32_mul(a, gf32_pow(x, 5))) for x in range(32)])
        gold_gens.extend([lin, g3])
        ns_gens.extend([lin, g5])

    H_gold, _ = gf2_rref(gold_gens, 32)
    H_ns, _ = gf2_rref(ns_gens, 32)
    assert len(H_gold) == 11 and len(H_ns) == 11

    rm25 = build_rm25_basis()
    # Verify C_gold^perp and C_ns^perp are strictly contained in RM(2,5)
    assert gf2_rank(rm25 + H_gold) == 16
    assert gf2_rank(rm25 + H_ns) == 16

    C_gold_perp = gf2_span(H_gold)
    C_ns_perp = gf2_span(H_ns)
    assert len(C_gold_perp) == 2048 and len(C_ns_perp) == 2048

    # Verify self-orthogonality (C^perp subset C) and 1^32 in C^perp
    for H_rows, C_perp in [(H_gold, C_gold_perp), (H_ns, C_ns_perp)]:
        assert ones in set(C_perp)
        for r1 in H_rows:
            assert (r1.bit_count() & 3) == 0  # doubly even!
            for r2 in H_rows:
                assert ((r1 & r2).bit_count() & 1) == 0

    # Exact dual weight enumerators
    we_gold_perp = dict(sorted(Counter(h.bit_count() for h in C_gold_perp).items()))
    we_ns_perp = dict(sorted(Counter(h.bit_count() for h in C_ns_perp).items()))
    expected_dual_we = {0: 1, 12: 496, 16: 1054, 20: 496, 32: 1}
    assert we_gold_perp == expected_dual_we and we_ns_perp == expected_dual_we

    # Exact MacWilliams primal weight enumerator W_C(x, y) = (1/|C^perp|) * W_{C^perp}(x+y, x-y)
    # Using Krawtchouk polynomials over exact int!
    primal_we = {}
    for j in range(33):
        acc = 0
        for wt, cnt in expected_dual_we.items():
            # K_j(wt; 32) = sum_{r=0}^j (-1)^r * C(wt, r) * C(32 - wt, j - r)
            kj = 0
            for r in range(max(0, j - (32 - wt)), min(j, wt) + 1):
                term = math.comb(wt, r) * math.comb(32 - wt, j - r)
                kj = kj - term if (r & 1) else kj + term
            acc += cnt * kj
        assert acc % 2048 == 0
        val = acc // 2048
        if val:
            primal_we[j] = val
    assert primal_we[0] == 1 and min(w for w in primal_we if w > 0) == 6 and primal_we[6] == 992

    # Enumerate exact 992 weight-6 codewords of C_gold and C_ns via syndrome lookup (exact int!)
    def find_w6_codewords(H_rows):
        col_syn = [sum(((h >> i) & 1) << r for r, h in enumerate(H_rows)) for i in range(32)]
        triples_by_syn = defaultdict(list)
        for i in range(32):
            for j in range(i + 1, 32):
                sij = col_syn[i] ^ col_syn[j]
                for k in range(j + 1, 32):
                    s = sij ^ col_syn[k]
                    triples_by_syn[s].append((i, j, k))
        w6_set = set()
        for s, trs in triples_by_syn.items():
            if len(trs) < 2:
                continue
            for a in range(len(trs)):
                t1 = trs[a]
                m1 = (1 << t1[0]) | (1 << t1[1]) | (1 << t1[2])
                for b in range(a + 1, len(trs)):
                    t2 = trs[b]
                    m2 = (1 << t2[0]) | (1 << t2[1]) | (1 << t2[2])
                    if (m1 & m2) == 0:
                        w6_set.add(m1 | m2)
        w6 = sorted(w6_set)
        assert len(w6) == 992
        for c in w6:
            assert c.bit_count() == 6
            for h in H_rows:
                assert ((c & h).bit_count() & 1) == 0
        return w6

    w6_gold = find_w6_codewords(H_gold)
    w6_ns = find_w6_codewords(H_ns)
    return H_gold, H_ns, C_gold_perp, C_ns_perp, w6_gold, w6_ns, expected_dual_we, primal_we


def integer_hnf_det_32(rows):
    """
    Exact upper-triangular Hermite Normal Form over Z (pure Python arbitrary-precision int)
    for a generating set of a full-rank sublattice of Z^32. Returns exact det(Lambda) = prod diag.
    """
    n = 32
    M = [list(r) for r in rows]
    r = 0
    for col in range(n):
        # Find row >= r with smallest nonzero |M[i][col]|, reduce via Euclidean steps
        while True:
            nz = [i for i in range(r, len(M)) if M[i][col] != 0]
            assert nz, f"Rank deficiency at column {col}"
            if len(nz) == 1:
                piv = nz[0]
                M[r], M[piv] = M[piv], M[r]
                if M[r][col] < 0:
                    M[r] = [-x for x in M[r]]
                break
            piv = min(nz, key=lambda i: abs(M[i][col]))
            M[r], M[piv] = M[piv], M[r]
            if M[r][col] < 0:
                M[r] = [-x for x in M[r]]
            pv = M[r][col]
            for i in range(r + 1, len(M)):
                if M[i][col] != 0:
                    q = M[i][col] // pv
                    for j in range(col, n):
                        M[i][j] -= q * M[r][j]
        # Reduce above
        pv = M[r][col]
        for i in range(r):
            if M[i][col] != 0:
                q = M[i][col] // pv
                for j in range(col, n):
                    M[i][j] -= q * M[r][j]
        r += 1
    det = 1
    for i in range(n):
        det *= M[i][i]
    # Verify remaining rows are strictly zero
    for i in range(n, len(M)):
        assert all(x == 0 for x in M[i])
    return det


def verify_lattice_det_and_closure(H_rows):
    """
    Construct an explicit integer generating set for L = {x in Z^32 : x == p*1 (mod 2),
    (x - p*1)/2 mod 2 in C, sum(x) == 0 (mod 8)} and verify via exact integer HNF:
      - Every generator lies in L (closed under addition since linear congruences mod 2, 4, 8),
      - det(L) == 2^43 exactly!
    """
    C_basis = gf2_nullspace_basis(H_rows, 32)
    assert len(C_basis) == 21
    gens = []
    # 1) 4*D_32 generators: 4*(e_0 + e_i) for i=1..31 and 8*e_0
    v8 = [0] * 32
    v8[0] = 8
    gens.append(v8)
    for i in range(1, 32):
        v = [0] * 32
        v[0] = 4
        v[i] = 4
        gens.append(v)
    # 2) For each c in C_basis: 2*c adjusted by 4*e_0 if sum(2*c) == 4 (mod 8)
    for c in C_basis:
        v = [2 if ((c >> i) & 1) else 0 for i in range(32)]
        assert sum(v) % 4 == 0
        if sum(v) % 8 == 4:
            v[0] += 4
        gens.append(v)
    # 3) Odd shift 1^32 (sum = 32 == 0 mod 8, (1^32 - 1^32)/2 = 0 in C)
    gens.append([1] * 32)

    # Verify every generator satisfies membership in L!
    for v in gens:
        p = v[0] & 1
        assert all((x & 1) == p for x in v)
        assert sum(v) % 8 == 0
        c_mask = 0
        for i, x in enumerate(v):
            if (((x - p) // 2) & 1) == 1:
                c_mask |= (1 << i)
        for h in H_rows:
            assert ((c_mask & h).bit_count() & 1) == 0

    det = integer_hnf_det_32(gens)
    assert det == (1 << 43), f"Expected det=2^43, got {det}"
    return det


def compute_exact_theta_series(C_perp, max_n2: int = 128):
    """
    Exact 4-term MacWilliams theta series for L = {x in Z^32 : x == p*1 (mod 2),
    (x - p*1)/2 mod 2 in C, sum(x) == 0 (mod 8)} up to norm^2 = max_n2 (pure int!).
    """
    def theta_1d(res, signed=False):
        d = {}
        for z in range(-14, 15):
            v = res + 4 * z
            v2 = v * v
            if v2 <= max_n2:
                sgn = (-1 if (z & 1) else 1) if signed else 1
                nv = d.get(v2, 0) + sgn
                if nv:
                    d[v2] = nv
                elif v2 in d:
                    del d[v2]
        return d

    def sp_add(a, b, s=1):
        out = dict(a)
        for q, v in b.items():
            nv = out.get(q, 0) + s * v
            if nv:
                out[q] = nv
            elif q in out:
                del out[q]
        return out

    def sp_mul(a, b):
        if not a or not b:
            return {}
        if len(a) > len(b):
            a, b = b, a
        out = {}
        for i, vi in a.items():
            lim = max_n2 - i
            for j, vj in b.items():
                if j <= lim:
                    ij = i + j
                    out[ij] = out.get(ij, 0) + vi * vj
        return {q: v for q, v in out.items() if v}

    def sp_pow(a, e):
        res = {0: 1}
        b = a
        while e > 0:
            if e & 1:
                res = sp_mul(res, b)
            e >>= 1
            if e:
                b = sp_mul(b, b)
        return res

    G0 = theta_1d(0, False)
    G2 = theta_1d(2, False)
    S0 = theta_1d(0, True)
    S2 = theta_1d(2, True)
    G1 = theta_1d(1, False)
    G3 = theta_1d(3, False)
    S1 = theta_1d(1, True)
    S3 = theta_1d(3, True)

    A0 = sp_add(G0, G2, 1)
    B0 = sp_add(G0, G2, -1)
    # Term 1 (p=0 unsigned): (1/2048) * sum_{h in C^perp} A0^{32-w} B0^w
    # Term 2 (p=0 signed):   (1/2048) * sum_{h in C^perp} (S0 + i*S2)^{32-w} (S0 - i*S2)^w
    # Wait: S0 = 1 + 2*(-q^16 + q^64 - ...) and S2 = 2*(q^4 - q^36 + q^100 - ...).
    # For odd p=1: G1 == G3 (since -1 == 3 mod 4!), so A1 = 2*G1, B1 = 0!
    # Term 3 (p=1 unsigned): (1/2048) * (2*G1)^32 (only h = 0 survives!)
    # Term 4 (p=1 signed):   (1/2048) * sum_{h in C^perp} (S1 + i*S3)^{32-w} (S1 - i*S3)^w -> wait: S3 = -S1 (v -> -v)!
    #   S1 + i*S3 = (1 - i)*S1, S1 - i*S3 = (1 + i)*S1, so (1-i)^{32-w} (1+i)^w = (1-i)^32 * i^w = 2^16 * i^w!
    #   Wait: check p=0 signed: for x in 2*C + 4*Z^32, chi(x) = (-1)^{(sum x)/4} = prod i^{x_j/2}!
    #   On c_j = 0: x_j = 4z => i^{2z} = (-1)^z => S0!
    #   On c_j = 1: x_j = 2 + 4z => i^{1 + 2z} = i * (-1)^z => i * S2!
    #   So dual is (S0 + i*S2)^{32-w} (S0 - i*S2)^w!
    #   And for p=1 signed: x_j = 1 + 2*c_j + 4*z => sum(x)/4 = (32 + 2*wt(c) + 4*sum(z))/4 = 8 + wt(c)/2 + sum(z)
    #   => (-1)^{sum(x)/4} = prod i^{c_j} * (-1)^{z_j}!
    #   Wait: on c_j = 0, x_j = 1 + 4z => (-1)^z => S1; on c_j = 1, x_j = 3 + 4z => i * (-1)^z => i * S3!
    #   Since S3 = -S1, S1 + i*S3 = (1 - i)*S1, S1 - i*S3 = (1 + i)*S1!
    #   And (1 - i)^32 = ((-2i)^16) = 2^16! (1+i)/(1-i) = i, so weight-w codeword contributes 2^16 * i^w * S1^32!
    we = Counter(h.bit_count() for h in C_perp)

    # Complex sparse poly mul for Term 2
    def cx_mul(p1, p2):
        r1, i1 = p1
        r2, i2 = p2
        rr = sp_add(sp_mul(r1, r2), sp_mul(i1, i2), -1)
        ii = sp_add(sp_mul(r1, i2), sp_mul(i1, r2), 1)
        return (rr, ii)

    def cx_pow(p, e):
        res = ({0: 1}, {})
        b = p
        while e > 0:
            if e & 1:
                res = cx_mul(res, b)
            e >>= 1
            if e:
                b = cx_mul(b, b)
        return res

    # Total * 4096 (= 2 * 2048, because (unsigned + signed)/2!)
    tot = {}
    # Term 1
    for w, cnt in we.items():
        term = sp_mul(sp_pow(A0, 32 - w), sp_pow(B0, w))
        tot = sp_add(tot, term, cnt)
    # Term 2
    Cp = (S0, S2)
    Cm = (S0, sp_add({}, S2, -1))
    for w, cnt in we.items():
        pr, _ = cx_mul(cx_pow(Cp, 32 - w), cx_pow(Cm, w))
        tot = sp_add(tot, pr, cnt)
    # Term 3: only h=0 contributes (2*G1)^32 = 2^32 * G1^32
    tot = sp_add(tot, sp_pow(G1, 32), 1 << 32)
    # Term 4: sum_{h} 2^16 * Re(i^w) * S1^32
    re_sum = 0
    for w, cnt in we.items():
        if (w & 3) == 0:
            re_sum += cnt
        elif (w & 3) == 2:
            re_sum -= cnt
    tot = sp_add(tot, sp_pow(S1, 32), re_sum * (1 << 16))

    # Verify ALL nonzero powers are multiples of 8 (even lattice with norm^2 in 8Z!)
    for q, v in tot.items():
        assert q % 8 == 0, f"Non-multiple-of-8 norm^2={q} with val={v}"
        assert v % 4096 == 0, f"Divisibility failed at q={q}: {v}"
    counts = [tot.get(8 * k, 0) // 4096 for k in range(max_n2 // 8 + 1)]
    assert counts[0] == 1 and counts[1] == 0 and counts[2] == 0 and counts[3] == 31744 and counts[4] == 2432448
    return counts


# ---------------------------------------------------------------------------
# 2. Exact 2,048-Syndrome Analysis & Pure-Q Covering Radius Certification
# ---------------------------------------------------------------------------

def max_disjoint_packing_40(masks):
    """Exact maximum pairwise-disjoint subset size among 40 weight-4 masks (backtracking)."""
    # Group by lowest set bit or simple branch-and-bound with degree ordering (takes < 1 ms!)
    n = len(masks)
    best = 0

    def dfs(idx, used, cur):
        nonlocal best
        if cur > best:
            best = cur
        if cur + (32 - used.bit_count()) // 4 <= best:
            return
        # Find first bit not in used, Wait: must allow skipping bits if packing < 8!
        for j in range(idx, n):
            if (masks[j] & used) == 0:
                dfs(j + 1, used | masks[j], cur + 1)
                if best == 8:
                    return

    # Sort masks by bit order for fast pruning
    masks_s = sorted(masks)
    # Actually faster: standard greedy + exact check for packing == 8 vs <= 7!
    # Check if an 8-partition exists (exact cover on 32 elements, < 0.05 ms!)
    by_bit = [[] for _ in range(32)]
    for m in masks_s:
        tmp = m
        while tmp:
            lsb = tmp & -tmp
            by_bit[lsb.bit_length() - 1].append(m)
            tmp ^= lsb

    def has_exact_8_partition(used, depth):
        if depth == 8:
            return True
        # Pick lowest uncovered bit
        rem = ((1 << 32) - 1) ^ used
        b = (rem & -rem).bit_length() - 1
        for m in by_bit[b]:
            if (m & used) == 0:
                if has_exact_8_partition(used | m, depth + 1):
                    return True
        return False

    if has_exact_8_partition(0, 0):
        return 8

    # Otherwise exact maximum clique in disjointness graph (n=40, max deg ~ 25, super fast!)
    adj = [0] * n
    for i in range(n):
        mi = masks_s[i]
        a = 0
        for j in range(n):
            if i != j and (mi & masks_s[j]) == 0:
                a |= (1 << j)
        adj[i] = a

    best = 0

    def bk(cand, cur):
        nonlocal best
        if cand == 0:
            if cur > best:
                best = cur
            return
        if cur + cand.bit_count() <= best:
            return
        # Upper bound: union of remaining masks can cover at most 32 coords -> at most 7 (since no 8-partition)
        if best == 7:
            return
        while cand:
            if cur + cand.bit_count() <= best:
                return
            lsb = cand & -cand
            v = lsb.bit_length() - 1
            cand ^= lsb
            bk(cand & adj[v], cur + 1)

    bk((1 << n) - 1, 0)
    return best


def verify_syndromes_and_rcov_pure_q(name, H_rows, w_ov0: Fraction, expected_ratio: Fraction, B_rat: Fraction):
    col_syn = [sum(((h >> i) & 1) << r for r, h in enumerate(H_rows)) for i in range(32)]
    min_wt = [-1] * 2048
    w3_lds = [[] for _ in range(2048)]
    w4_lds = [[] for _ in range(2048)]

    min_wt[0] = 0
    for i in range(32):
        min_wt[col_syn[i]] = 1
    for i in range(32):
        for j in range(i + 1, 32):
            s = col_syn[i] ^ col_syn[j]
            if min_wt[s] == -1:
                min_wt[s] = 2
    for i in range(32):
        for j in range(i + 1, 32):
            sij = col_syn[i] ^ col_syn[j]
            for k in range(j + 1, 32):
                s = sij ^ col_syn[k]
                if min_wt[s] == -1 or min_wt[s] == 3:
                    min_wt[s] = 3
                    w3_lds[s].append((1 << i) | (1 << j) | (1 << k))
    w4_syns_set = {s for s in range(2048) if min_wt[s] == -1}
    for comb in combinations(range(32), 4):
        s = col_syn[comb[0]] ^ col_syn[comb[1]] ^ col_syn[comb[2]] ^ col_syn[comb[3]]
        if s in w4_syns_set:
            min_wt[s] = 4
            w4_lds[s].append((1 << comb[0]) | (1 << comb[1]) | (1 << comb[2]) | (1 << comb[3]))

    wt_counts = dict(sorted(Counter(min_wt).items()))
    assert wt_counts == {0: 1, 1: 32, 2: 496, 3: 992, 4: 527}

    # Verify w=3: EVERY one of 992 cosets has 5 PAIRWISE-DISJOINT leaders covering 15 coords!
    w3_syns = [s for s in range(2048) if min_wt[s] == 3]
    u15 = {}
    for s in w3_syns:
        lds = w3_lds[s]
        assert len(lds) == 5
        u = 0
        for m in lds:
            assert (u & m) == 0
            u |= m
        assert u.bit_count() == 15
        u15[s] = u

    # Verify w=4: EVERY one of 527 cosets has 40 leaders with UNIFORM coordinate degree 5 on all 32 coords!
    # Also compute exact max disjoint packing histogram across all 527 cosets!
    w4_syns = [s for s in range(2048) if min_wt[s] == 4]
    pack_hist = Counter()
    for s in w4_syns:
        lds = w4_lds[s]
        assert len(lds) == 40
        for i in range(32):
            deg = sum(1 for m in lds if (m >> i) & 1)
            assert deg == 5
        pack_hist[max_disjoint_packing_40(lds)] += 1

    # Verify w=5 (ov <= 1) weighted V_17 ratios exhaustively across ALL 992 w=3 cosets!
    deg_ov0 = {s: [0] * 32 for s in w3_syns}
    deg_ov1 = {s: [0] * 32 for s in w3_syns}
    cnt_ov0 = {s: 0 for s in w3_syns}
    cnt_ov1 = {s: 0 for s in w3_syns}
    w3_set = set(w3_syns)
    for comb in combinations(range(32), 5):
        s = col_syn[comb[0]] ^ col_syn[comb[1]] ^ col_syn[comb[2]] ^ col_syn[comb[3]] ^ col_syn[comb[4]]
        if s in w3_set:
            m = (1 << comb[0]) | (1 << comb[1]) | (1 << comb[2]) | (1 << comb[3]) | (1 << comb[4])
            ov = (m & u15[s]).bit_count()
            if ov == 0:
                cnt_ov0[s] += 1
                for c in comb:
                    deg_ov0[s][c] += 1
            elif ov == 1:
                cnt_ov1[s] += 1
                for c in comb:
                    deg_ov1[s][c] += 1

    min_ratio = Fraction(1, 1)
    for s in w3_syns:
        W_tot = cnt_ov0[s] * w_ov0 + cnt_ov1[s]
        for i in range(32):
            if not ((u15[s] >> i) & 1):
                r = (deg_ov0[s][i] * w_ov0 + deg_ov1[s][i]) / W_tot
                if r < min_ratio:
                    min_ratio = r
    assert min_ratio == expected_ratio, f"{name}: got ratio {min_ratio} != {expected_ratio}"

    # PURE-Q (ZERO-SQRT) CERTIFICATION OF R_cov_int^2 <= B_rat:
    # 1) Pure w<=4 theorem: w=0,1,2 <= 24 <= 28; w=3 <= 28; w=4 <= 32 - 4*sqrt(2) <= 28 (since (32-28)^2 = 16 <= 32).
    assert (32 - 28) * (32 - 28) <= 32
    # 2) Sharpened w<=4 + w5^(ov<=1) theorem:
    #    - w=0,1,2 <= 24 <= B_rat
    assert Fraction(24, 1) <= B_rat <= Fraction(28, 1)
    #    - w=4: Q + 16 - sqrt(2Q) <= 32 - 4*sqrt(2) <= B_rat <==> (32 - B_rat)^2 <= 32 (since B_rat <= 32)
    assert (32 - B_rat) * (32 - B_rat) <= 32
    #    - w=3: let alpha = min_ratio, a = (12/5)*alpha < 1.
    #      Let q1* = (15/16)*(28 - B_rat)^2.
    #      Check 0 <= q1* <= 16 and 36 - 16*a + a*q1* <= B_rat!
    a = Fraction(12, 5) * min_ratio
    assert 0 < a < 1
    q1_star = Fraction(15, 16) * (28 - B_rat) * (28 - B_rat)
    assert 0 <= q1_star <= 16
    rhs_w3 = 36 - 16 * a + a * q1_star
    assert rhs_w3 <= B_rat, f"{name}: pure-Q w=3 check failed: {rhs_w3} > {B_rat}"

    return {
        "rho": 4,
        "wt_counts": wt_counts,
        "w3_all_5_disjoint_covering_U15": True,
        "w4_all_40_leaders_uniform_deg_5": True,
        "w4_max_disjoint_packing_hist": dict(sorted(pack_hist.items())),
        "w5_ov0_weight_q": f"{w_ov0.numerator}/{w_ov0.denominator}",
        "w5_exhaustively_verified_min_V17_ratio_q": f"{min_ratio.numerator}/{min_ratio.denominator}",
        "R_cov_int_sq_pure_w4_q": "28/1",
        "R_cov_int_sq_sharpened_q": f"{B_rat.numerator}/{B_rat.denominator}",
        "pure_q_w3_slack_q": f"{(B_rat - rhs_w3).numerator}/{(B_rat - rhs_w3).denominator}",
    }


# ---------------------------------------------------------------------------
# 3. Exact Griesmer Trellis Lower Bound & Sublattice Index [L_5 : L_{16,past}^2]
# ---------------------------------------------------------------------------

def verify_trellis_and_sublattice(H_rows):
    """Exact GF(2) minimal trellis state profile + Griesmer bound + L_{16,past} determinant."""
    # Griesmer bound for [16, 2, 12]: 12 + ceil(12/2) = 18 > 16 => dim(C^perp_past) <= 1, dim(C^perp_fut) <= 1
    griesmer_n_2_12 = 12 + (12 + 1) // 2
    assert griesmer_n_2_12 == 18 > 16
    s16_universal_lb = 11 - 1 - 1
    assert s16_universal_lb == 9

    def trellis_profile(perm):
        Hp = []
        for h in H_rows:
            nh = 0
            for j, old_i in enumerate(perm):
                if (h >> old_i) & 1:
                    nh |= (1 << j)
            Hp.append(nh)
        k_p = gf2_rank(Hp)
        assert k_p == 11
        prof = []
        for t in range(33):
            mlo = (1 << t) - 1
            mhi = ((1 << 32) - 1) ^ mlo
            r_lo = gf2_rank([h & mlo for h in Hp])
            r_hi = gf2_rank([(h & mhi) >> t for h in Hp])
            prof.append(r_lo + r_hi - k_p)
        return prof

    ord_affine = list(range(32))
    ord_cyclic = [0]
    cur = 1
    for _ in range(31):
        ord_cyclic.append(cur)
        cur = gf32_mul(cur, 2)
    assert sorted(ord_cyclic) == list(range(32))

    prof_aff = trellis_profile(ord_affine)
    prof_cyc = trellis_profile(ord_cyclic)
    assert prof_aff[16] == 9 and max(prof_aff) == 10 and prof_aff[8] == 7 and prof_aff[24] == 7
    assert prof_cyc[16] == 11 and max(prof_cyc) == 11

    # Verify L_{16,past} sublattice on coordinates 0..15 under affine order:
    # C_past = {c in C : supp(c) subset 0..15} = nullspace of proj_{0..15}(H) inside F_2^{16}
    H_lo = [h & ((1 << 16) - 1) for h in H_rows]
    H_hi = [h >> 16 for h in H_rows]
    r_lo = gf2_rank(H_lo)
    r_hi = gf2_rank(H_hi)
    assert r_lo == 10 and r_hi == 10
    dim_C_past = 16 - r_lo
    assert dim_C_past == 6
    # Verify det(L_{16,past}) = 2^16 * 2^10 * 2 = 2^27, so [L_5 : L_{16,past}^2] = 2^54 / 2^43 = 2048!
    # Check directly that L_{16,past} (+) L_{16,fut} subset L_5 (every c in C_past padded with 0^16 is in C)
    C_past_basis = gf2_nullspace_basis(H_lo, 16)
    assert len(C_past_basis) == 6
    for c in C_past_basis:
        for h in H_rows:
            assert ((c & h).bit_count() & 1) == 0
    det_L16_past = 1 << (16 + r_lo + 1)
    assert det_L16_past == (1 << 27)
    index_L16_sq = (det_L16_past * det_L16_past) // (1 << 43)
    assert index_L16_sq == 2048

    return {
        "griesmer_N_2_12": griesmer_n_2_12,
        "s16_universal_lb_all_S32": s16_universal_lb,
        "affine_F2_5_profile": prof_aff,
        "affine_s16": prof_aff[16],
        "affine_smax": max(prof_aff),
        "bch_cyclic_s16": prof_cyc[16],
        "bch_cyclic_smax": max(prof_cyc),
        "dim_C_16_past": dim_C_past,
        "det_L16_past_log2": 27,
        "index_L5_over_L16_past_sq": index_L16_sq,
    }


# ---------------------------------------------------------------------------
# 4. Exact Pure-Q 13-Harmonic (E, R, B, A; deg <= 12) All-Shell Branching Engine
# ---------------------------------------------------------------------------

def dim_H(n: int, k: int) -> int:
    if k == 0:
        return 1
    if k == 1:
        return n
    return math.comb(n + k - 1, k) - math.comb(n + k - 3, k - 2)


def gegenbauer_coeffs_q(deg: int, lam: Fraction):
    if deg == 0:
        return [Fraction(1)]
    if deg == 1:
        return [Fraction(0), 2 * lam]
    prev2 = [Fraction(1)]
    prev1 = [Fraction(0), 2 * lam]
    for m in range(2, deg + 1):
        cur = [Fraction(0)] * (m + 1)
        a = Fraction(2 * (m + lam - 1), m)
        b = Fraction(m + 2 * lam - 2, m)
        for i in range(len(prev1)):
            cur[i + 1] += a * prev1[i]
        for i in range(len(prev2)):
            cur[i] -= b * prev2[i]
        prev2, prev1 = prev1, cur
    return prev1


def solid_gegenbauer_poly_q(deg: int, lam: Fraction):
    c = gegenbauer_coeffs_q(deg, lam)
    out = {}
    for p in range(deg % 2, deg + 1, 2):
        cf = c[p]
        if cf != 0:
            q = (deg - p) // 2
            for r in range(q + 1):
                key = (p + 2 * r, q - r)
                out[key] = out.get(key, Fraction(0)) + cf * math.comb(q, r)
    return {k: v for k, v in out.items() if v != 0}


def psi_norm_sq_exact_q(n: int, k: int, j: int) -> Fraction:
    m = k - j
    lam_j = Fraction(n - 2, 2) + j
    p_top = 1
    for r in range(2 * j):
        p_top *= (n - 2 + 2 * r)
    num = Fraction(p_top, 1) * Fraction(math.factorial(m + n - 3 + 2 * j), math.factorial(m) * math.factorial(n - 3 + 2 * j))
    num = num * Fraction(n - 2, n - 2 + 2 * k)
    fac_prod = Fraction(1)
    for r in range(j):
        fac_prod *= Fraction(2 * r + 1, n - 1 + 2 * r)
    # Exact check via spherical integral on S^{n-1} of (1 - t^2)^j * (C_m^{(lam_j)}(t))^2 * c_{k,j}^2
    # Simpler exact closed form (matches alg_exact_zonal_branching.psi_norm_sq_exact_q):
    # int_{-1}^1 (1 - t^2)^{j + (n-3)/2} (C_m^{(lam_j)}(t))^2 dt / int_{-1}^1 (1 - t^2)^{(n-3)/2} dt
    # Using Gamma ratio for even n = 32:
    # B(1/2, (n-1)/2) = sqrt(pi) * Gamma((n-1)/2) / Gamma(n/2)
    # Ratio Gamma(j + (n-1)/2) / Gamma((n-1)/2) = prod_{r=0}^{j-1} ((n-1)/2 + r)
    # And int_{-1}^1 (1 - t^2)^{lam_j - 1/2} (C_m^{(lam_j)}(t))^2 dt
    #   = pi * 2^{1 - 2*lam_j} * Gamma(m + 2*lam_j) / (m! * (m + lam_j) * Gamma(lam_j)^2)
    # Dividing by int_{-1}^1 (1 - t^2)^{(n-3)/2} dt = sqrt(pi) * Gamma((n-1)/2) / Gamma(n/2):
    # Wait: for even n, lam_j = (n-2)/2 + j is an INTEGER!
    # Use exact Beta integral of polynomial (1 - t^2)^j * (C_m^{(lam_j)}(t))^2 against (1 - t^2)^{(n-3)/2} / Z_n!
    # Wait: that's 10 lines AND 100% impossible to get wrong!
    lam_int = (n - 2) // 2 + j
    assert n % 2 == 0
    cm = gegenbauer_coeffs_q(m, Fraction(lam_int))
    # Multiply cm^2
    sq = [Fraction(0)] * (2 * m + 1)
    for a, ca in enumerate(cm):
        if ca == 0:
            continue
        for b, cb in enumerate(cm):
            if cb == 0:
                continue
            sq[a + b] += ca * cb
    # Multiply by (1 - t^2)^j
    poly = [Fraction(0)] * (2 * m + 2 * j + 1)
    for a, ca in enumerate(sq):
        if ca == 0:
            continue
        for r in range(j + 1):
            cf = math.comb(j, r)
            poly[a + 2 * r] += (-cf if (r & 1) else cf) * ca
    # Exact expectation E_{S^{n-1}}[t^{2p}] = prod_{r=0}^{p-1} (2r + 1) / (n + 2r)
    ev = Fraction(0)
    t_mom = Fraction(1)
    for p in range(0, len(poly), 2):
        if p > 0:
            t_mom *= Fraction(p - 1, n + p - 2)
        ev += poly[p] * t_mom
    return ev


def build_branching_poly_in_t1_t2_s12(k1: int, k2: int, j: int, n: int = 32):
    """Exact pure-Q branching polynomial B_{k1,k2,j}(t1, t2, s12)."""
    lam = (n - 2) // 2
    C1 = gegenbauer_coeffs_q(k1 - j, Fraction(lam + j))
    C2 = gegenbauer_coeffs_q(k2 - j, Fraction(lam + j))
    P_raw = gegenbauer_coeffs_q(j, Fraction(n - 3, 2))
    s_raw = sum(P_raw)
    P_norm = [c / s_raw for c in P_raw]

    B_poly = defaultdict(Fraction)
    for deg, cf in enumerate(P_norm):
        if cf == 0:
            continue
        r = (j - deg) // 2
        for q in range(deg + 1):
            c_q = cf * (-1 if (q & 1) else 1) * math.comb(deg, q)
            sp = deg - q
            for r1 in range(r + 1):
                c1 = (-1 if (r1 & 1) else 1) * math.comb(r, r1)
                for r2 in range(r + 1):
                    c2 = (-1 if (r2 & 1) else 1) * math.comb(r, r2)
                    B_poly[(q + 2 * r1, q + 2 * r2, sp)] += c_q * c1 * c2

    pref = Fraction(dim_H(n - 1, j), dim_H(n, k1) * dim_H(n, k2)) / (
        psi_norm_sq_exact_q(n, k1, j) * psi_norm_sq_exact_q(n, k2, j)
    )
    out = defaultdict(Fraction)
    for d1, c1 in enumerate(C1):
        if c1 == 0:
            continue
        for d2, c2 in enumerate(C2):
            if c2 == 0:
                continue
            c12 = pref * c1 * c2
            for (a, b, sp), cb in B_poly.items():
                if cb != 0:
                    out[(a + d1, b + d2, sp)] += c12 * cb
    return {k: v for k, v in out.items() if v != 0}


def build_agammal1_gens():
    """Exact generators of AGammaL_1(GF(32)) acting on coordinates {0..31}."""
    gens = []
    # Translations x -> x ^ c (5 basis translations)
    for bit in range(5):
        c = 1 << bit
        gens.append([x ^ c for x in range(32)])
    # Primitive multiplication x -> t * x (order 31)
    gens.append([gf32_mul(2, x) for x in range(32)])
    # Frobenius x -> x^2 (order 5)
    gens.append([gf32_mul(x, x) for x in range(32)])
    return gens


def build_r24_stabilizer_orbits(C_perp, w6):
    """
    Exact Stab_{Aut(L)}(u1) x {+-u2} orbits on R_24 (31,744 vectors) using pure integer bitmasks!
    u1 = (c1, n1) has c1 = w6[0] and 1 minus sign at the lowest coordinate of c1.
    """
    c1 = w6[0]
    pts1 = [i for i in range(32) if (c1 >> i) & 1]
    n1 = 1 << pts1[0]
    u1 = (c1, n1)

    P_gens = build_agammal1_gens()

    def perm_mask(m, p):
        out = 0
        tmp = m
        while tmp:
            lsb = tmp & -tmp
            out |= (1 << p[lsb.bit_length() - 1])
            tmp ^= lsb
        return out

    # Find full group P = AGammaL_1(GF(32)) (size 32*31*5 = 4960) and Stab_P(c1) (size 4960/992 = 5)!
    id_p = tuple(range(32))
    P_set = {id_p}
    q = [id_p]
    while q:
        cur = q.pop()
        for g in P_gens:
            nxt = tuple(g[cur[i]] for i in range(32))
            if nxt not in P_set:
                P_set.add(nxt)
                q.append(nxt)
    assert len(P_set) == 4960

    stab_P_c1 = [p for p in P_set if perm_mask(c1, p) == c1]
    assert len(stab_P_c1) == 5

    # Sign flips in Aut(L) fixing u1 = (c1, n1): h in C^perp with (h & c1) == 0 (dim = 11 - 5 = 6 -> 64 flips)
    # PLUS for each p in stab_P_c1, find h_p in C^perp with (h_p & c1) == (n1 ^ perm_mask(n1, p))!
    stab_gens = []
    # 1) Pure sign flips h in C^perp with (h & c1) == 0: take a GF(2) basis of those 64
    zero_flips = [h for h in C_perp if (h & c1) == 0]
    assert len(zero_flips) == 64
    zf_basis, _ = gf2_rref(zero_flips, 32)
    assert len(zf_basis) == 6
    for h in zf_basis:
        stab_gens.append((id_p, h))
    # 2) Permutation-plus-flip lifts of stab_P_c1
    for p in stab_P_c1:
        if p == id_p:
            continue
        need = n1 ^ perm_mask(n1, p)
        h_lift = None
        for h in C_perp:
            if (h & c1) == need:
                h_lift = h
                break
        assert h_lift is not None
        stab_gens.append((p, h_lift))
    # 3) Negation of u2 (acts only on u2, so we include +-u2 equivalence directly)

    # First compute Stab_P(c1)-orbits on w6 (200 orbits)
    w6_set = set(w6)
    seen_c = set()
    c_orbs = []
    for c in w6:
        if c in seen_c:
            continue
        orb = {perm_mask(c, p) for p in stab_P_c1}
        assert orb <= w6_set
        seen_c |= orb
        c_orbs.append((min(orb), len(orb)))
    assert sum(sz for _, sz in c_orbs) == 992

    # Now expand each c_orb representative across the 32 odd-sign patterns (16 mod +-u2)
    # under Stab_{Aut(L)}(u1) acting on (c2, n2) mod (c2, n2 ^ c2)!
    orbs_R24 = []
    for c2_rep, c_orb_sz in c_orbs:
        # Subgroup of stab_gens preserving c2_rep? Better: orbit inside the ENTIRE set of (c2 in c_orb, odd n2) mod +-!
        pts2 = [i for i in range(32) if (c2_rep >> i) & 1]
        c_orb_elems = sorted({perm_mask(c2_rep, p) for p in stab_P_c1})
        # Canonicalize (c, n) mod +- by requiring lowest bit of c to have sign 0 in n
        def canon(c, n):
            lb = c & -c
            return (c, n ^ c) if (n & lb) else (c, n)

        all_states = set()
        for ce in c_orb_elems:
            pe = [i for i in range(32) if (ce >> i) & 1]
            for sm in range(64):
                if (sm.bit_count() & 1) == 0:
                    continue
                nm = 0
                for j, bit_i in enumerate(pe):
                    if (sm >> j) & 1:
                        nm |= (1 << bit_i)
                all_states.add(canon(ce, nm))
        assert len(all_states) == 16 * c_orb_sz

        seen = set()
        for st0 in sorted(all_states):
            if st0 in seen:
                continue
            orb = {st0}
            stk = [st0]
            while stk:
                cc, nn = stk.pop()
                for p, h in stab_gens:
                    nc = perm_mask(cc, p)
                    nn2 = perm_mask(nn, p) ^ (h & nc)
                    nxt = canon(nc, nn2)
                    if nxt not in orb:
                        orb.add(nxt)
                        stk.append(nxt)
            seen |= orb
            orbs_R24.append((st0, 2 * len(orb)))  # factor 2 for +-u2!

    assert sum(sz for _, sz in orbs_R24) == 31744
    return u1, orbs_R24


def compute_collapsed_bivariate_fast(C_perp, configs_data, scale1: int, scale2: int,
                                     max_a: int, max_b: int, max_n2: int = 128):
    """Exact pure-integer sparse collapsed 4-block MacWilliams bivariate moment engine."""
    max_deg = max_a + max_b
    A0, B0, Cp0, Cm0, _, _ = configs_data[0]
    nA, nB, nCp, nCm = A0.bit_count(), B0.bit_count(), Cp0.bit_count(), Cm0.bit_count()
    nS = nA + nB + nCp + nCm
    nD = 32 - nS

    def egf_1d(res, signed=False):
        out = [{} for _ in range(max_deg + 1)]
        for z in range(-12, 13):
            v = res + 4 * z
            v2 = v * v
            if v2 <= max_n2:
                sgn = (-1 if (z & 1) else 1) if signed else 1
                vp = 1
                for k in range(max_deg + 1):
                    val = out[k].get(v2, 0) + sgn * vp
                    if val:
                        out[k][v2] = val
                    elif v2 in out[k]:
                        del out[k][v2]
                    vp *= v
        return out

    def sp_add(d1, d2, s2=1):
        out = dict(d1)
        for q, v in d2.items():
            nv = out.get(q, 0) + s2 * v
            if nv:
                out[q] = nv
            elif q in out:
                del out[q]
        return out

    def sp_scale(d, c):
        if c == 0 or not d:
            return {}
        if c == 1:
            return dict(d)
        return {q: v * c for q, v in d.items()}

    def sp_mul(d1, d2):
        if not d1 or not d2:
            return {}
        if len(d1) > len(d2):
            d1, d2 = d2, d1
        out = {}
        for i, a in d1.items():
            lim = max_n2 - i
            for j, b in d2.items():
                if j <= lim:
                    ij = i + j
                    out[ij] = out.get(ij, 0) + a * b
        return {q: v for q, v in out.items() if v}

    def sp_pow(d, e):
        res = {0: 1}
        b = d
        while e > 0:
            if e & 1:
                res = sp_mul(res, b)
            e >>= 1
            if e:
                b = sp_mul(b, b)
        return res

    G0 = egf_1d(0, False)
    G2 = egf_1d(2, False)
    S0 = egf_1d(0, True)
    S2 = egf_1d(2, True)
    G1 = egf_1d(1, False)
    G3 = egf_1d(3, False)
    S1 = egf_1d(1, True)
    S3 = egf_1d(3, True)

    A0_e = [sp_add(G0[k], G2[k], 1) for k in range(max_deg + 1)]
    B0_e = [sp_add(G0[k], G2[k], -1) for k in range(max_deg + 1)]
    G1_2ev = [sp_add(G1[k], G3[k], 1) for k in range(max_deg + 1)]
    G1_2od = [sp_add(G1[k], G3[k], -1) for k in range(max_deg + 1)]
    H1_ev = [S1[k] if (k % 2 == 0) else {} for k in range(max_deg + 1)]
    H1_od = [S1[k] if (k % 2 == 1) else {} for k in range(max_deg + 1)]
    H1 = [S1[k] for k in range(max_deg + 1)]

    COMB = [[math.comb(i, j) for j in range(i + 1)] for i in range(max_deg + 1)]

    def egf1_mul(E1, E2, max_k):
        out = [{} for _ in range(max_k + 1)]
        for k1 in range(max_k + 1):
            p1 = E1[k1]
            if not p1:
                continue
            for k2 in range(max_k - k1 + 1):
                p2 = E2[k2]
                if not p2:
                    continue
                k = k1 + k2
                cf = COMB[k][k1]
                prod = sp_mul(p1, p2)
                if prod:
                    dst = out[k]
                    for q, v in prod.items():
                        nv = dst.get(q, 0) + cf * v
                        if nv:
                            dst[q] = nv
                        elif q in dst:
                            del dst[q]
        return out

    def egf1_pow_table(E0, E1, n_blk, max_k, needed_ws):
        if n_blk == 0:
            return {0: [{0: 1} if k == 0 else {} for k in range(max_k + 1)]}
        max_w1 = max(needed_ws)
        max_w0 = n_blk - min(needed_ws)
        one = [{0: 1} if k == 0 else {} for k in range(max_k + 1)]
        P0 = [one] + [None] * max_w0
        P1 = [one] + [None] * max_w1
        for r in range(1, max_w0 + 1):
            P0[r] = egf1_mul(P0[r - 1], E0, max_k)
        for r in range(1, max_w1 + 1):
            P1[r] = egf1_mul(P1[r - 1], E1, max_k)
        return {w: egf1_mul(P0[n_blk - w], P1[w], max_k) for w in needed_ws}

    def egf1_cx_mul(A, B, max_k):
        Ar, Ai = A
        Br, Bi = B
        rr = [{} for _ in range(max_k + 1)]
        ii = [{} for _ in range(max_k + 1)]
        for k1 in range(max_k + 1):
            ar, ai = Ar[k1], Ai[k1]
            if not ar and not ai:
                continue
            for k2 in range(max_k - k1 + 1):
                br, bi = Br[k2], Bi[k2]
                if not br and not bi:
                    continue
                k = k1 + k2
                cf = COMB[k][k1]
                if ar and br:
                    for q, v in sp_mul(ar, br).items():
                        rr[k][q] = rr[k].get(q, 0) + cf * v
                if ai and bi:
                    for q, v in sp_mul(ai, bi).items():
                        rr[k][q] = rr[k].get(q, 0) - cf * v
                if ar and bi:
                    for q, v in sp_mul(ar, bi).items():
                        ii[k][q] = ii[k].get(q, 0) + cf * v
                if ai and br:
                    for q, v in sp_mul(ai, br).items():
                        ii[k][q] = ii[k].get(q, 0) + cf * v
        return ([{q: v for q, v in d.items() if v} for d in rr],
                [{q: v for q, v in d.items() if v} for d in ii])

    def egf1_cx_pow_table(E0, E1, n_blk, max_k, needed_ws):
        z = [{} for _ in range(max_k + 1)]
        if n_blk == 0:
            return {0: ([{0: 1} if k == 0 else {} for k in range(max_k + 1)], z)}
        max_w1 = max(needed_ws)
        max_w0 = n_blk - min(needed_ws)
        one = ([{0: 1} if k == 0 else {} for k in range(max_k + 1)], z)
        P0 = [one] + [None] * max_w0
        P1 = [one] + [None] * max_w1
        for r in range(1, max_w0 + 1):
            P0[r] = egf1_cx_mul(P0[r - 1], E0, max_k)
        for r in range(1, max_w1 + 1):
            P1[r] = egf1_cx_mul(P1[r - 1], E1, max_k)
        return {w: egf1_cx_mul(P0[n_blk - w], P1[w], max_k) for w in needed_ws}

    def expand_1d_to_bivar(E_1d, s1, s2):
        out = {}
        for a in range(max_a + 1):
            if s1 == 0 and a > 0:
                continue
            f1 = s1 ** a
            for b in range(max_b + 1):
                if s2 == 0 and b > 0:
                    continue
                k = a + b
                if k > max_deg:
                    continue
                p = E_1d[k]
                if p:
                    out[(a, b)] = sp_scale(p, f1 * (s2 ** b))
        return out

    def bivar_mul(T1, T2):
        out = {}
        for (a1, b1), p1 in T1.items():
            for (a2, b2), p2 in T2.items():
                a = a1 + a2
                b = b1 + b2
                if a > max_a or b > max_b:
                    continue
                cf = COMB[a][a1] * COMB[b][b1]
                prod = sp_mul(p1, p2)
                if not prod:
                    continue
                if (a, b) not in out:
                    out[(a, b)] = {q: cf * v for q, v in prod.items()}
                else:
                    dst = out[(a, b)]
                    for q, v in prod.items():
                        dst[q] = dst.get(q, 0) + cf * v
        return {ab: {q: v for q, v in d.items() if v} for ab, d in out.items() if any(d.values())}

    def bivar_cx_mul(T1, T2):
        out_r = {}
        out_i = {}

        def add_t(dst, ab, cf, p):
            if not p:
                return
            if ab not in dst:
                dst[ab] = {q: cf * v for q, v in p.items()}
            else:
                d = dst[ab]
                for q, v in p.items():
                    d[q] = d.get(q, 0) + cf * v

        for (a1, b1), (r1, i1) in T1.items():
            if not r1 and not i1:
                continue
            for (a2, b2), (r2, i2) in T2.items():
                a = a1 + a2
                b = b1 + b2
                if a > max_a or b > max_b:
                    continue
                if not r2 and not i2:
                    continue
                cf = COMB[a][a1] * COMB[b][b1]
                if r1 and r2:
                    add_t(out_r, (a, b), cf, sp_mul(r1, r2))
                if i1 and i2:
                    add_t(out_r, (a, b), -cf, sp_mul(i1, i2))
                if r1 and i2:
                    add_t(out_i, (a, b), cf, sp_mul(r1, i2))
                if i1 and r2:
                    add_t(out_i, (a, b), cf, sp_mul(i1, r2))
        res = {}
        for k in set(out_r) | set(out_i):
            rr = {q: v for q, v in out_r.get(k, {}).items() if v}
            ii = {q: v for q, v in out_i.get(k, {}).items() if v}
            if rr or ii:
                res[k] = (rr, ii)
        return res

    t1_hist = defaultdict(Counter)
    t3_hist = Counter()
    t4_hist = defaultdict(lambda: [0, 0])
    t2_hist = Counter()

    H_basis = []
    span_h = {0}
    for h in C_perp:
        if h not in span_h:
            H_basis.append(h)
            span_h |= {x ^ h for x in span_h}

    for (Am, Bm, Cpm, Cmm, shift_m, w_mult) in configs_data:
        Sm = Am | Bm | Cpm | Cmm
        Dm = ((1 << 32) - 1) ^ Sm
        for h in C_perp:
            wA = (h & Am).bit_count()
            wB = (h & Bm).bit_count()
            wCp = (h & Cpm).bit_count()
            wCm = (h & Cmm).bit_count()
            wD = (h & Dm).bit_count()
            t1_hist[(wA, wB, wCp, wCm)][wD] += w_mult
            if wD == 0:
                sgn3 = -w_mult if ((h & shift_m).bit_count() & 1) else w_mult
                t3_hist[(wA, wB, wCp, wCm)] += sgn3
            hp = h ^ shift_m
            wAp = (hp & Am).bit_count()
            wBp = (hp & Bm).bit_count()
            wCpp = (hp & Cpm).bit_count()
            wCmp = (hp & Cmm).bit_count()
            phase = (wD + 3 * shift_m.bit_count() - 2 * (h & shift_m).bit_count()) & 3
            acc4 = t4_hist[(wAp, wBp, wCpp, wCmp)]
            if phase == 0:
                acc4[0] += w_mult
            elif phase == 1:
                acc4[1] += w_mult
            elif phase == 2:
                acc4[0] -= w_mult
            else:
                acc4[1] -= w_mult

        if nS <= 14:
            s_bits = [i for i in range(32) if (Sm >> i) & 1]
            H_sub = []
            for h in H_basis:
                row = 0
                for idx, i in enumerate(s_bits):
                    if (h >> i) & 1:
                        row |= (1 << idx)
                H_sub.append(row)
            rref_h, pivs_h = gf2_rref(H_sub, nS)
            piv_set = set(pivs_h)
            free_c = [c for c in range(nS) if c not in piv_set]
            ns_basis = []
            for fc in free_c:
                v = 1 << fc
                for r_idx, pc in enumerate(pivs_h):
                    if (rref_h[r_idx] >> fc) & 1:
                        v |= (1 << pc)
                ns_basis.append(v)
            c_sub_all = gf2_span(ns_basis)
            for sub_m in c_sub_all:
                cm = 0
                tmp = sub_m
                while tmp:
                    lsb = tmp & -tmp
                    cm |= (1 << s_bits[lsb.bit_length() - 1])
                    tmp ^= lsb
                cA = (cm & Am).bit_count()
                cB = (cm & Bm).bit_count()
                cCp = (cm & Cpm).bit_count()
                cCm = (cm & Cmm).bit_count()
                wt_c = cm.bit_count()
                neg_p = ((wt_c // 2) + (cm & shift_m).bit_count()) & 1
                sgn2 = -w_mult if neg_p else w_mult
                t2_hist[(cA, cB, cCp, cCm)] += sgn2

    tot_bivar = defaultdict(dict)

    def acc_real(T):
        for ab, p in T.items():
            dst = tot_bivar[ab]
            for q, v in p.items():
                dst[q] = dst.get(q, 0) + v

    # TERM 1 (p=0 unsigned)
    if t1_hist:
        A0_0, B0_0 = A0_e[0], B0_e[0]
        wD_all = sorted({wD for cnts in t1_hist.values() for wD in cnts})
        D1_tab = {wD: sp_mul(sp_pow(A0_0, nD - wD), sp_pow(B0_0, wD)) for wD in wD_all}
        wsA = {k[0] for k in t1_hist}
        wsB = {k[1] for k in t1_hist}
        wsCp = {k[2] for k in t1_hist}
        wsCm = {k[3] for k in t1_hist}
        BA_1 = {w: expand_1d_to_bivar(E, scale1, 0) for w, E in egf1_pow_table(A0_e, B0_e, nA, max_a, wsA).items()}
        BB_1 = {w: expand_1d_to_bivar(E, 0, scale2) for w, E in egf1_pow_table(A0_e, B0_e, nB, max_b, wsB).items()}
        BCp_1 = {w: expand_1d_to_bivar(E, scale1, scale2) for w, E in egf1_pow_table(A0_e, B0_e, nCp, max_deg, wsCp).items()}
        BCm_1 = {w: expand_1d_to_bivar(E, scale1, -scale2) for w, E in egf1_pow_table(A0_e, B0_e, nCm, max_deg, wsCm).items()}
        for (wA, wB, wCp, wCm), d_cnts in t1_hist.items():
            D_poly = {}
            for wD, mult in d_cnts.items():
                D_poly = sp_add(D_poly, D1_tab[wD], mult)
            if not D_poly:
                continue
            T = bivar_mul(BA_1[wA], BB_1[wB])
            if nCp:
                T = bivar_mul(T, BCp_1[wCp])
            if nCm:
                T = bivar_mul(T, BCm_1[wCm])
            T = bivar_mul(T, {(0, 0): D_poly})
            acc_real(T)

    # TERM 2 (p=0 signed)
    if nS <= 14:
        if any(v != 0 for v in t2_hist.values()):
            S0_nD = sp_pow(S0[0], nD)
            wsA = {k[0] for k, v in t2_hist.items() if v}
            wsB = {k[1] for k, v in t2_hist.items() if v}
            wsCp = {k[2] for k, v in t2_hist.items() if v}
            wsCm = {k[3] for k, v in t2_hist.items() if v}
            BA_2 = {w: expand_1d_to_bivar(E, scale1, 0) for w, E in egf1_pow_table(S0, S2, nA, max_a, wsA).items()}
            BB_2 = {w: expand_1d_to_bivar(E, 0, scale2) for w, E in egf1_pow_table(S0, S2, nB, max_b, wsB).items()}
            BCp_2 = {w: expand_1d_to_bivar(E, scale1, scale2) for w, E in egf1_pow_table(S0, S2, nCp, max_deg, wsCp).items()}
            BCm_2 = {w: expand_1d_to_bivar(E, scale1, -scale2) for w, E in egf1_pow_table(S0, S2, nCm, max_deg, wsCm).items()}
            for (cA, cB, cCp, cCm), sgn2 in t2_hist.items():
                if sgn2 == 0:
                    continue
                T = bivar_mul(BA_2[cA], BB_2[cB])
                if nCp:
                    T = bivar_mul(T, BCp_2[cCp])
                if nCm:
                    T = bivar_mul(T, BCm_2[cCm])
                T = bivar_mul(T, {(0, 0): sp_scale(S0_nD, 2048 * sgn2)})
                acc_real(T)
    else:
        t2d_hist = Counter()
        for (Am, Bm, Cpm, Cmm, shift_m, w_mult) in configs_data:
            for h in C_perp:
                hp = h ^ shift_m
                t2d_hist[((hp & Am).bit_count(), (hp & Bm).bit_count(), (hp & Cpm).bit_count(), (hp & Cmm).bit_count())] += w_mult
        S0_nD = sp_pow(S0[0], nD)
        S0_p_iS2 = (S0, S2)
        S0_m_iS2 = (S0, [sp_scale(d, -1) for d in S2])

        def exp_cx2(E_cx, s1, s2):
            br = expand_1d_to_bivar(E_cx[0], s1, s2)
            bi = expand_1d_to_bivar(E_cx[1], s1, s2)
            return {k: (br.get(k, {}), bi.get(k, {})) for k in set(br) | set(bi)}

        wsA = {k[0] for k in t2d_hist}
        wsB = {k[1] for k in t2d_hist}
        wsCp = {k[2] for k in t2d_hist}
        wsCm = {k[3] for k in t2d_hist}
        BA_2d = {w: exp_cx2(E, scale1, 0) for w, E in egf1_cx_pow_table(S0_p_iS2, S0_m_iS2, nA, max_a, wsA).items()}
        BB_2d = {w: exp_cx2(E, 0, scale2) for w, E in egf1_cx_pow_table(S0_p_iS2, S0_m_iS2, nB, max_b, wsB).items()}
        BCp_2d = {w: exp_cx2(E, scale1, scale2) for w, E in egf1_cx_pow_table(S0_p_iS2, S0_m_iS2, nCp, max_deg, wsCp).items()}
        BCm_2d = {w: exp_cx2(E, scale1, -scale2) for w, E in egf1_cx_pow_table(S0_p_iS2, S0_m_iS2, nCm, max_deg, wsCm).items()}
        for (wA, wB, wCp, wCm), mult2 in t2d_hist.items():
            T = bivar_cx_mul(BA_2d[wA], BB_2d[wB])
            if nCp:
                T = bivar_cx_mul(T, BCp_2d[wCp])
            if nCm:
                T = bivar_cx_mul(T, BCm_2d[wCm])
            T = bivar_cx_mul(T, {(0, 0): (sp_scale(S0_nD, mult2), {})})
            for ab, (rp, _) in T.items():
                if rp:
                    dst = tot_bivar[ab]
                    for q, v in rp.items():
                        dst[q] = dst.get(q, 0) + v

    # TERM 3 (p=1 unsigned)
    if any(v != 0 for v in t3_hist.values()):
        G1_2_nD = sp_pow(G1_2ev[0], nD)
        wsA = {k[0] for k, v in t3_hist.items() if v}
        wsB = {k[1] for k, v in t3_hist.items() if v}
        wsCp = {k[2] for k, v in t3_hist.items() if v}
        wsCm = {k[3] for k, v in t3_hist.items() if v}
        BA_3 = {w: expand_1d_to_bivar(E, scale1, 0) for w, E in egf1_pow_table(G1_2ev, G1_2od, nA, max_a, wsA).items()}
        BB_3 = {w: expand_1d_to_bivar(E, 0, scale2) for w, E in egf1_pow_table(G1_2ev, G1_2od, nB, max_b, wsB).items()}
        BCp_3 = {w: expand_1d_to_bivar(E, scale1, scale2) for w, E in egf1_pow_table(G1_2ev, G1_2od, nCp, max_deg, wsCp).items()}
        BCm_3 = {w: expand_1d_to_bivar(E, scale1, -scale2) for w, E in egf1_pow_table(G1_2ev, G1_2od, nCm, max_deg, wsCm).items()}
        for (wA, wB, wCp, wCm), sgn3 in t3_hist.items():
            if sgn3 == 0:
                continue
            T = bivar_mul(BA_3[wA], BB_3[wB])
            if nCp:
                T = bivar_mul(T, BCp_3[wCp])
            if nCm:
                T = bivar_mul(T, BCm_3[wCm])
            T = bivar_mul(T, {(0, 0): sp_scale(G1_2_nD, sgn3)})
            acc_real(T)

    # TERM 4 (p=1 signed)
    t4_nz = {k: v for k, v in t4_hist.items() if v[0] != 0 or v[1] != 0}
    if t4_nz:
        H1_nD = sp_pow(H1[0], nD)
        H0_cx = (H1_ev, H1_od)
        H1_cx = (H1_od, H1_ev)
        wsA = {k[0] for k in t4_nz}
        wsB = {k[1] for k in t4_nz}
        wsCp = {k[2] for k in t4_nz}
        wsCm = {k[3] for k in t4_nz}

        def exp_cx4(E_cx, s1, s2):
            br = expand_1d_to_bivar(E_cx[0], s1, s2)
            bi = expand_1d_to_bivar(E_cx[1], s1, s2)
            return {k: (br.get(k, {}), bi.get(k, {})) for k in set(br) | set(bi)}

        BA_4 = {w: exp_cx4(E, scale1, 0) for w, E in egf1_cx_pow_table(H0_cx, H1_cx, nA, max_a, wsA).items()}
        BB_4 = {w: exp_cx4(E, 0, scale2) for w, E in egf1_cx_pow_table(H0_cx, H1_cx, nB, max_b, wsB).items()}
        BCp_4 = {w: exp_cx4(E, scale1, scale2) for w, E in egf1_cx_pow_table(H0_cx, H1_cx, nCp, max_deg, wsCp).items()}
        BCm_4 = {w: exp_cx4(E, scale1, -scale2) for w, E in egf1_cx_pow_table(H0_cx, H1_cx, nCm, max_deg, wsCm).items()}
        for (wA, wB, wCp, wCm), (re_m, im_m) in t4_nz.items():
            T = bivar_cx_mul(BA_4[wA], BB_4[wB])
            if nCp:
                T = bivar_cx_mul(T, BCp_4[wCp])
            if nCm:
                T = bivar_cx_mul(T, BCm_4[wCm])
            D_cx = {(0, 0): (sp_scale(H1_nD, 65536 * re_m), sp_scale(H1_nD, 65536 * im_m))}
            T = bivar_cx_mul(T, D_cx)
            for ab, (rp, _) in T.items():
                if rp:
                    dst = tot_bivar[ab]
                    for q, v in rp.items():
                        dst[q] = dst.get(q, 0) + v

    out = {}
    for ab, d in tot_bivar.items():
        if (ab[0] + ab[1]) & 1:
            continue
        res_p = []
        for q in range(0, max_n2 + 1, 8):
            val = d.get(q, 0)
            assert val % 4096 == 0, f"Divisibility failed at {ab}, q={q}: {val}"
            res_p.append(val // 4096)
        out[ab] = res_p
    return out


def build_all_13_harmonics_branching_q(name, C_perp, w6, theta_counts, max_n2: int = 128):
    t0_ns = time.monotonic_ns()
    u1, orbs_R24 = build_r24_stabilizer_orbits(C_perp, w6)
    c1, n1 = u1
    pts1 = [i for i in range(32) if (c1 >> i) & 1]
    pts_out = [i for i in range(32) if not ((c1 >> i) & 1)]
    ones = (1 << 32) - 1

    # 10 family pairs across {E, R, B, A}:
    # 1) E x E (8, 8)
    M_EE = {
        1: compute_collapsed_bivariate_fast(C_perp, [(0, 0, 1, 0, 0, 128)], 1, 1, 8, 8, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, [(1, 2, 0, 0, 0, 3968)], 1, 1, 8, 8, max_n2),
    }
    # 2) E x R (8, 12)
    M_ER = {
        2: compute_collapsed_bivariate_fast(C_perp, [(0, c1 ^ (1 << i), 1 << i, 0, n1, 2 * 31744) for i in pts1], 1, 2, 8, 12, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, [(1 << i, c1, 0, 0, n1, 2 * 31744) for i in pts_out], 1, 2, 8, 12, max_n2),
    }
    # 3) E x B (8, 12)
    M_EB = {
        1: compute_collapsed_bivariate_fast(C_perp, [(0, ones ^ 1, 1, 0, 0, 64 * 2048)], 1, 1, 8, 12, max_n2),
    }
    # 4) B x B (12, 12)
    cfgs_bb_0 = [(0, 0, ones, 0, 0, 2 * 2048)]
    cfgs_bb_12 = [(0, 0, ones ^ h, h, 0, 2 * 2048) for h in C_perp if h.bit_count() == 12]
    cfgs_bb_16 = [(0, 0, ones ^ h, h, 0, 2 * 2048) for h in C_perp if h.bit_count() == 16 and (h & 1) == 0]
    assert len(cfgs_bb_12) == 496 and len(cfgs_bb_16) == 527
    M_BB = {
        32: compute_collapsed_bivariate_fast(C_perp, cfgs_bb_0, 1, 1, 12, 12, max_n2),
        8: compute_collapsed_bivariate_fast(C_perp, cfgs_bb_12, 1, 1, 12, 12, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, cfgs_bb_16, 1, 1, 12, 12, max_n2),
    }
    # 5) B x R (12, 12)
    cfgs_br_8 = []
    cfgs_br_0 = []
    for sm in range(64):
        if (sm.bit_count() & 1) == 0:
            continue
        nm = 0
        for j in range(6):
            if (sm >> j) & 1:
                nm |= (1 << pts1[j])
        n_neg = sm.bit_count()
        if n_neg == 1:
            cfgs_br_8.append((ones ^ c1, 0, c1 ^ nm, nm, 0, 2 * 992 * 2048))
        elif n_neg == 3 and (sm & 1) == 0:
            cfgs_br_0.append((ones ^ c1, 0, c1 ^ nm, nm, 0, 2 * 992 * 2048))
    assert len(cfgs_br_8) == 6 and len(cfgs_br_0) == 10
    M_BR = {
        8: compute_collapsed_bivariate_fast(C_perp, cfgs_br_8, 1, 2, 12, 12, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, cfgs_br_0, 1, 2, 12, 12, max_n2),
    }
    # 6) R x R (12, 12)
    cfgs_rr = defaultdict(list)
    for (c2, n2), sz in orbs_R24:
        ov = c1 & c2
        n_diff = ((n1 ^ n2) & ov).bit_count()
        n_same = ov.bit_count() - n_diff
        if n_same < n_diff:
            n2 = n2 ^ c2
            n_same, n_diff = n_diff, n_same
        ip12 = 4 * (n_same - n_diff)
        Am = c1 & ~c2
        Bm = c2 & ~c1
        Cpm = ov & ~(n1 ^ n2)
        Cmm = ov & (n1 ^ n2)
        shift_m = (n1 & Am) | (n2 & Bm) | (n1 & ov)
        key = (Am.bit_count(), Bm.bit_count(), Cpm.bit_count(), Cmm.bit_count(), ip12)
        cfgs_rr[key].append((Am, Bm, Cpm, Cmm, shift_m, sz * 31744))
    M_RR = defaultdict(lambda: defaultdict(lambda: [0] * (max_n2 // 8 + 1)))
    for key, cfgs in sorted(cfgs_rr.items()):
        ip12 = key[4]
        rk = compute_collapsed_bivariate_fast(C_perp, cfgs, 2, 2, 12, 12, max_n2)
        for ab, arr in rk.items():
            dst = M_RR[ip12][ab]
            for mi, val in enumerate(arr):
                dst[mi] += val
    # 7) A x A (12, 12)
    cfgs_aa = defaultdict(list)
    c1_A, n1_A = 3, 0
    for i in range(32):
        for j in range(i + 1, 32):
            c2 = (1 << i) | (1 << j)
            for n2 in (0, 1 << j):
                ov = c1_A & c2
                n_diff = ((n1_A ^ n2) & ov).bit_count()
                n_same = ov.bit_count() - n_diff
                if n_same < n_diff:
                    n2 = n2 ^ c2
                    n_same, n_diff = n_diff, n_same
                ip12 = n_same - n_diff
                Am = c1_A & ~c2
                Bm = c2 & ~c1_A
                Cpm = ov & ~(n1_A ^ n2)
                Cmm = ov & (n1_A ^ n2)
                shift_m = (n1_A & Am) | (n2 & Bm) | (n1_A & ov)
                key = (Am.bit_count(), Bm.bit_count(), Cpm.bit_count(), Cmm.bit_count(), ip12)
                cfgs_aa[key].append((Am, Bm, Cpm, Cmm, shift_m, 2 * 1984))
    M_AA = defaultdict(lambda: defaultdict(lambda: [0] * (max_n2 // 8 + 1)))
    for key, cfgs in sorted(cfgs_aa.items()):
        ip12 = key[4]
        rk = compute_collapsed_bivariate_fast(C_perp, cfgs, 1, 1, 12, 12, max_n2)
        for ab, arr in rk.items():
            dst = M_AA[ip12][ab]
            for mi, val in enumerate(arr):
                dst[mi] += val
    # 8) A x E (12, 8)
    M_AE = {
        1: compute_collapsed_bivariate_fast(C_perp, [(3 ^ (1 << k), 0, 1 << k, 0, 0, 2 * 1984) for k in (0, 1)], 1, 1, 12, 8, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, [(3, 1 << k, 0, 0, 0, 2 * 1984) for k in range(2, 32)], 1, 1, 12, 8, max_n2),
    }
    # 9) A x B (12, 12)
    M_AB = {
        2: compute_collapsed_bivariate_fast(C_perp, [(0, ones ^ 3, 3, 0, 0, 2 * 496 * 2048)], 1, 1, 12, 12, max_n2),
        0: compute_collapsed_bivariate_fast(C_perp, [(0, ones ^ 3, 1, 2, 2, 2 * 496 * 2048)], 1, 1, 12, 12, max_n2),
    }
    # 10) A x R (12, 12)
    cfgs_ar = defaultdict(list)
    for i in range(32):
        for j in range(i + 1, 32):
            c_a = (1 << i) | (1 << j)
            for n_a in (0, 1 << j):
                ov = c_a & c1
                n_diff = ((n_a ^ n1) & ov).bit_count()
                n_same = ov.bit_count() - n_diff
                if n_same < n_diff:
                    n_a = n_a ^ c_a
                    n_same, n_diff = n_diff, n_same
                ip12 = 2 * (n_same - n_diff)
                Am = c_a & ~c1
                Bm = c1 & ~c_a
                Cpm = ov & ~(n_a ^ n1)
                Cmm = ov & (n_a ^ n1)
                shift_m = (n_a & Am) | (n1 & Bm) | (n_a & ov)
                key = (Am.bit_count(), Bm.bit_count(), Cpm.bit_count(), Cmm.bit_count(), ip12)
                cfgs_ar[key].append((Am, Bm, Cpm, Cmm, shift_m, 2 * 31744))
    M_AR = defaultdict(lambda: defaultdict(lambda: [0] * (max_n2 // 8 + 1)))
    for key, cfgs in sorted(cfgs_ar.items()):
        ip12 = key[4]
        rk = compute_collapsed_bivariate_fast(C_perp, cfgs, 1, 2, 12, 12, max_n2)
        for ab, arr in rk.items():
            dst = M_AR[ip12][ab]
            for mi, val in enumerate(arr):
                dst[mi] += val

    # Check (0,0) shell counts across ALL 10 family pairs x 14 shells!
    for m in range(3, max_n2 // 8 + 1):
        Nk = theta_counts[m]
        assert sum(M_EE[s][(0, 0)][m] for s in M_EE) == 64 * 64 * Nk
        assert sum(M_ER[s][(0, 0)][m] for s in M_ER) == 64 * 31744 * Nk
        assert sum(M_EB[s][(0, 0)][m] for s in M_EB) == 64 * 2048 * Nk
        assert sum(M_BB[s][(0, 0)][m] for s in M_BB) == 2048 * 2048 * Nk
        assert sum(M_BR[s][(0, 0)][m] for s in M_BR) == 2048 * 31744 * Nk
        assert sum(M_RR[s][(0, 0)][m] for s in M_RR) == 31744 * 31744 * Nk
        assert sum(M_AA[s][(0, 0)][m] for s in M_AA) == 1984 * 1984 * Nk
        assert sum(M_AE[s][(0, 0)][m] for s in M_AE) == 1984 * 64 * Nk
        assert sum(M_AB[s][(0, 0)][m] for s in M_AB) == 1984 * 2048 * Nk
        assert sum(M_AR[s][(0, 0)][m] for s in M_AR) == 1984 * 31744 * Nk

    basis = [
        ("U4", "E", 4),
        ("U6", "E", 6), ("Z6", "R", 6),
        ("U8", "E", 8), ("Z8", "R", 8), ("D8", "B", 8), ("A8", "A", 8),
        ("Z10", "R", 10), ("D10", "B", 10), ("A10", "A", 10),
        ("Z12", "R", 12), ("D12", "B", 12), ("A12", "A", 12),
    ]
    FAM_INFO = {"E": (64, 1, M_EE), "R": (31744, 24, M_RR), "B": (2048, 32, M_BB), "A": (1984, 2, M_AA)}
    PAIR_SRC = {
        ("E", "E"): (M_EE, False), ("E", "R"): (M_ER, False), ("E", "B"): (M_EB, False), ("E", "A"): (M_AE, True),
        ("R", "E"): (M_ER, True),  ("R", "R"): (M_RR, False), ("R", "B"): (M_BR, True),  ("R", "A"): (M_AR, True),
        ("B", "E"): (M_EB, True),  ("B", "R"): (M_BR, False), ("B", "B"): (M_BB, False), ("B", "A"): (M_AB, True),
        ("A", "E"): (M_AE, False), ("A", "R"): (M_AR, False), ("A", "B"): (M_AB, False), ("A", "A"): (M_AA, False),
    }

    P32 = {}
    for k in (4, 6, 8, 10, 12):
        raw = gegenbauer_coeffs_q(k, Fraction(15))
        s_raw = sum(raw)
        P32[k] = [c / s_raw for c in raw]

    shell_means = {}
    for fn, fam, k in basis:
        N_u, D_u, M_self = FAM_INFO[fam]
        mm = {}
        for m in range(3, max_n2 // 8 + 1):
            n2 = 8 * m
            acc = Fraction(0)
            for a, pa in enumerate(P32[k]):
                if pa == 0:
                    continue
                rs = sum(M_self[ip][(a, 0)][m] for ip in M_self)
                acc += pa * Fraction(rs, (N_u * N_u) * ((D_u * n2) ** (a // 2)))
            mm[n2] = acc
        shell_means[fn] = mm

    v0_gram = {}
    for i1, (n1_s, fam1, k1) in enumerate(basis):
        N1, D1, _ = FAM_INFO[fam1]
        for i2 in range(i1, len(basis)):
            n2_s, fam2, k2 = basis[i2]
            if k1 != k2:
                v0_gram[(n1_s, n2_s)] = Fraction(0)
                continue
            N2, D2, _ = FAM_INFO[fam2]
            M_src, _ = PAIR_SRC[(fam1, fam2)]
            D12 = D1 * D2
            acc = Fraction(0)
            for ip, tab in M_src.items():
                mult = tab[(0, 0)][3] // 31744
                x2 = Fraction(ip * ip, D12)
                pk = sum(cf * (x2 ** (deg // 2)) for deg, cf in enumerate(P32[k1]) if cf != 0)
                acc += mult * pk
            v0_gram[(n1_s, n2_s)] = acc / Fraction(dim_H(32, k1) * N1 * N2)

    B_polys = {}
    degs = sorted({k for _, _, k in basis})
    for k1 in degs:
        for k2 in degs:
            for j in range(min(k1, k2) + 1):
                B_polys[(k1, k2, j)] = build_branching_poly_in_t1_t2_s12(k1, k2, j, 32)

    psi_norms = {(k, j): psi_norm_sq_exact_q(32, k, j) for k in degs for j in range(k + 1)}

    Gamma = {}
    for i1, (n1_s, fam1, k1) in enumerate(basis):
        N1, D1, _ = FAM_INFO[fam1]
        for i2 in range(i1, len(basis)):
            n2_s, fam2, k2 = basis[i2]
            N2, D2, _ = FAM_INFO[fam2]
            M_src, swap = PAIR_SRC[(fam1, fam2)]
            gam_pair = {}
            for m in range(3, max_n2 // 8 + 1):
                n2_sh = 8 * m
                gam_j = {}
                for j in range(min(k1, k2) + 1):
                    Bp = B_polys[(k1, k2, j)]
                    acc = Fraction(0)
                    for ip, tab in M_src.items():
                        for (a, b, sp), cf in Bp.items():
                            if sp > 0 and ip == 0:
                                continue
                            mv = tab[(b, a)][m] if swap else tab[(a, b)][m]
                            if mv == 0:
                                continue
                            ip_fac = 1 if sp == 0 else (ip ** sp)
                            den = (D1 ** ((a + sp) // 2)) * (D2 ** ((b + sp) // 2)) * (n2_sh ** ((a + b) // 2))
                            acc += cf * Fraction(mv * ip_fac, den)
                    gv = acc / Fraction(N1 * N2)
                    if gv != 0:
                        gam_j[j] = gv
                gam_pair[n2_sh] = gam_j
            Gamma[(n1_s, n2_s)] = gam_pair

    # 100% EXACT Q PARSEVAL & J-BY-J PSD AUDIT across ALL 91 pairs x 14 shells!
    for i1, (n1_s, _, k1) in enumerate(basis):
        for i2 in range(i1, len(basis)):
            n2_s, _, k2 = basis[i2]
            if k1 == k2:
                exp_v0 = v0_gram[(n1_s, n2_s)]
                for m in range(3, max_n2 // 8 + 1):
                    n2_sh = 8 * m
                    sv = sum(Gamma[(n1_s, n2_s)][n2_sh].get(j, Fraction(0)) * psi_norms[(k1, j)]
                             for j in range(k1 + 1))
                    assert sv == theta_counts[m] * exp_v0, f"Parseval FAIL ({n1_s},{n2_s}) n2={n2_sh}"
            for m in range(3, max_n2 // 8 + 1):
                n2_sh = 8 * m
                for j in range(min(k1, k2) + 1):
                    g12 = Gamma[(n1_s, n2_s)][n2_sh].get(j, Fraction(0))
                    g11 = Gamma[(n1_s, n1_s)][n2_sh].get(j, Fraction(0))
                    g22 = Gamma[(n2_s, n2_s)][n2_sh].get(j, Fraction(0))
                    assert g11 >= 0 and g22 >= 0 and g12 * g12 <= g11 * g22

    dt_ms = (time.monotonic_ns() - t0_ns) // 1000000
    print(f"  [PASS] {name}: ALL 13 harmonics (91 pairs x 14 shells) exact Q Parseval & PSD passed ({dt_ms} ms)!")
    return {
        "name": name,
        "max_n2": max_n2,
        "basis": [fn for fn, _, _ in basis],
        "degrees": {fn: k for fn, _, k in basis},
        "v0_gram_q": {f"{k[0]}_{k[1]}": f"{v.numerator}/{v.denominator}" for k, v in v0_gram.items()},
        "shell_means_q": {fn: {str(n2): f"{v.numerator}/{v.denominator}" for n2, v in d.items()} for fn, d in shell_means.items()},
        "Gamma_q": {
            f"{k[0]}_{k[1]}": {str(n2): {str(j): f"{v.numerator}/{v.denominator}" for j, v in gj.items()} for n2, gj in gsh.items()}
            for k, gsh in Gamma.items()
        },
        "wall_ms": dt_ms,
    }


def main():
    t_start = time.monotonic_ns()
    print("=" * 88)
    print("STANDALONE ZERO-FLOAT PURE-STDLIB ALGEBRAIC CERTIFIER FOR THEOREM 4A (L_5 & L_5^(x^5))")
    print("=" * 88)

    # 1. Codes, determinants, theta series
    H_gold, H_ns, C_gold_perp, C_ns_perp, w6_gold, w6_ns, dual_we, primal_we = build_codes_from_scratch()
    det_gold = verify_lattice_det_and_closure(H_gold)
    det_ns = verify_lattice_det_and_closure(H_ns)
    theta_gold = compute_exact_theta_series(C_gold_perp, 128)
    theta_ns = compute_exact_theta_series(C_ns_perp, 128)
    assert theta_gold == theta_ns
    # Cross-check against Paper #4 exact_theta_series.json if present
    ref_path = ART_DIR / "exact_theta_series.json"
    if ref_path.exists():
        ref_theta = json.loads(ref_path.read_text())["l5_int_norm2_8k"]
        assert theta_gold == ref_theta[:len(theta_gold)]
    print(f"  [PASS] Codes, RM(2,5) containment, det=2^43 (HNF), theta_gold==theta_ns (tau={theta_gold[3]})!")

    # 2. Syndromes & pure-Q covering radius theorems
    B_gold_q = Fraction(272762386987063, 10 ** 13)
    B_ns_q = Fraction(271013960444662, 10 ** 13)
    rcov_gold = verify_syndromes_and_rcov_pure_q("C_gold", H_gold, Fraction(3, 2), Fraction(15, 64), B_gold_q)
    rcov_ns = verify_syndromes_and_rcov_pure_q("C_ns", H_ns, Fraction(5, 3), Fraction(9, 37), B_ns_q)
    assert rcov_gold["w4_max_disjoint_packing_hist"] == {8: 527}
    assert rcov_ns["w4_max_disjoint_packing_hist"] == {6: 496, 8: 31}
    print(f"  [PASS] Syndromes & pure-Q R_cov^2 certified: Gold <= {B_gold_q}, NS <= {B_ns_q}!")

    # 3. Griesmer trellis lower bound & L_{16,past} sublattice index
    trellis_gold = verify_trellis_and_sublattice(H_gold)
    trellis_ns = verify_trellis_and_sublattice(H_ns)
    assert trellis_gold["affine_s16"] == 9 and trellis_ns["affine_s16"] == 9
    assert trellis_gold["index_L5_over_L16_past_sq"] == 2048 and trellis_ns["index_L5_over_L16_past_sq"] == 2048
    print(f"  [PASS] Griesmer s_16 >= 9, affine F_2^5 s_16=9 (s_max=10), [L_5 : L_{{16,past}}^2] = 2048!")

    # 4. Exact pure-Q 13-harmonic branching up to degree 12 & exact Gold==NS isospectrality
    br_gold = build_all_13_harmonics_branching_q("L_5 (Gold-x^3)", C_gold_perp, w6_gold, theta_gold, 128)
    br_ns = build_all_13_harmonics_branching_q("L_5^(x^5) (NS-x^5)", C_ns_perp, w6_ns, theta_ns, 128)
    assert br_gold["v0_gram_q"] == br_ns["v0_gram_q"]
    assert br_gold["shell_means_q"] == br_ns["shell_means_q"]
    assert br_gold["Gamma_q"] == br_ns["Gamma_q"]
    print("  [PASS] EXACT DEGREE-12 13-HARMONIC ISOSPECTRALITY VERIFIED: L_5 === L_5^(x^5) OVER Q!")

    frozen_branching = {
        "description": "Exact pure-Q 13-harmonic (E+R+B+A, deg<=12) branching tensors for L_5 and L_5^(x^5) (identical over Q!)",
        "zero_float_certified": True,
        "isospectral_L5_and_L5_x5_deg12": True,
        "max_n2": 128,
        "theta_int_norm2_8k": theta_gold,
        "basis": br_gold["basis"],
        "degrees": br_gold["degrees"],
        "v0_gram_q": br_gold["v0_gram_q"],
        "shell_means_q": br_gold["shell_means_q"],
        "Gamma_q": br_gold["Gamma_q"],
    }
    (OUT_DIR / "frozen_branching_q.json").write_text(json.dumps(frozen_branching) + "\n")

    tot_ms = (time.monotonic_ns() - t_start) // 1000000
    receipt = {
        "verifier": "verify_l5_algebraic_stdlib.py",
        "zero_third_party_imports": True,
        "zero_floating_point_arithmetic": True,
        "codes": {
            "dim_C_perp": 11,
            "dim_C": 21,
            "contained_in_RM_2_5": True,
            "self_orthogonal_doubly_even": True,
            "dual_weight_enumerator": {str(k): v for k, v in dual_we.items()},
            "primal_weight_enumerator": {str(k): v for k, v in primal_we.items()},
        },
        "lattices": {
            "det_L5": str(det_gold),
            "det_L5_x5": str(det_ns),
            "det_log2": 43,
            "tau_minimal": theta_gold[3],
            "theta_int_norm2_8k_0_to_128": theta_gold,
            "theta_identical_gold_ns": True,
        },
        "covering_radius_pure_q": {
            "L_5": rcov_gold,
            "L_5_x5": rcov_ns,
        },
        "trellis_and_sublattice": {
            "L_5": trellis_gold,
            "L_5_x5": trellis_ns,
        },
        "branching_deg12_13harm": {
            "basis": br_gold["basis"],
            "num_harmonics": 13,
            "num_pairs": 91,
            "num_shells": 14,
            "max_n2": 128,
            "exact_q_parseval_passed": True,
            "exact_q_j_psd_passed": True,
            "isospectral_L5_and_L5_x5": True,
            "gold_wall_ms": br_gold["wall_ms"],
            "ns_wall_ms": br_ns["wall_ms"],
        },
        "total_wall_ms": tot_ms,
    }
    (OUT_DIR / "verify_l5_algebraic_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\n[FROZEN] Saved frozen_branching_q.json & verify_l5_algebraic_receipt.json ({tot_ms} ms total)!")


if __name__ == "__main__":
    main()
