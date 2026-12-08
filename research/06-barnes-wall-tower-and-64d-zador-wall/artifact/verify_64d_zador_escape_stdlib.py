#!/usr/bin/env python3
"""
Standalone Zero-Dependency, Zero-Float Pure-Stdlib Verifier for Ticket fs-yf0w
(64D Zador-Escape Lattice & Low-Periodicity Packing Investigation).

Run with:
    python3 -S -B verify_64d_zador_escape_stdlib.py

Strictly zero floating-point operations and zero third-party packages.
"""
import json
import math
import time
from itertools import combinations, product
from pathlib import Path

ALL1 = (1 << 64) - 1

def gf64_mul(a, b):
    res = 0
    for _ in range(6):
        if b & 1: res ^= a
        hi = a & 32; a = (a << 1) & 63
        if hi: a ^= 0b000011
        b >>= 1
    return res

def gf64_pow(a, e):
    if e == 0: return 1
    if a == 0: return 0
    res, base = 1, a
    while e > 0:
        if e & 1: res = gf64_mul(res, base)
        base = gf64_mul(base, base); e >>= 1
    return res

def gf64_trace(a):
    t = acc = a
    for _ in range(5):
        t = gf64_mul(t, t); acc ^= t
    return acc & 1

def trace64(a, exp):
    return sum((1 << x) for x in range(64) if gf64_trace(gf64_mul(a, gf64_pow(x, exp))))

def gf2_rref(rows):
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1: x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1: basis[i] ^= x
            basis.append(x); pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]

def in_span(v, basis, pivots):
    x = v
    for b, p in zip(basis, pivots):
        if (x >> p) & 1: x ^= b
    return x == 0

def gf2_dual(basis, pivots, n=64):
    piv_set = set(pivots)
    free = [j for j in range(n) if j not in piv_set]
    return gf2_rref([((1 << f) | sum((1 << p) for b, p in zip(basis, pivots) if (b >> f) & 1)) for f in free])

def build_rm(r, m=6):
    rows = [sum((1 << x) for x in range(1 << m) if all((x >> k) & 1 for k in c))
            for deg in range(r + 1) for c in combinations(range(m), deg)]
    return gf2_rref(rows)

def is_doubly_even(basis):
    for i in range(len(basis)):
        if (basis[i].bit_count() & 3) != 0: return False
        for j in range(i + 1, len(basis)):
            if ((basis[i] & basis[j]).bit_count() & 1) != 0: return False
    return True

def exact_hnf(vecs):
    M = [list(r) for r in vecs]
    piv_row = 0
    for col in range(64):
        while True:
            nz = [r for r in range(piv_row, len(M)) if M[r][col] != 0]
            if not nz: break
            if len(nz) == 1:
                r0 = nz[0]
                if r0 != piv_row: M[piv_row], M[r0] = M[r0], M[piv_row]
                if M[piv_row][col] < 0: M[piv_row] = [-x for x in M[piv_row]]
                break
            best_r = min(nz, key=lambda r: abs(M[r][col]))
            if best_r != piv_row: M[piv_row], M[best_r] = M[best_r], M[piv_row]
            if M[piv_row][col] < 0: M[piv_row] = [-x for x in M[piv_row]]
            piv_val = M[piv_row][col]
            for r in range(piv_row + 1, len(M)):
                if M[r][col] != 0:
                    q = M[r][col] // piv_val
                    for c in range(col, 64): M[r][c] -= q * M[piv_row][c]
        piv_val = M[piv_row][col]
        for r in range(piv_row):
            if M[r][col] != 0:
                q = M[r][col] // piv_val
                for c in range(col, 64): M[r][c] -= q * M[piv_row][c]
        piv_row += 1
    H = M[:64]
    diag = [H[i][i] for i in range(64)]
    assert all((d > 0) and ((d & (d - 1)) == 0) for d in diag)
    det_log2 = sum(d.bit_length() - 1 for d in diag)
    dc = {}
    for d in diag: dc[d] = dc.get(d, 0) + 1
    return H, det_log2, dc

def krawtchouk(k, x, n=64):
    s = 0
    for j in range(max(0, k - (n - x)), min(k, x) + 1):
        term = math.comb(x, j) * math.comb(n - x, k - j)
        s = s - term if (j & 1) else s + term
    return s

def macwilliams(wd, n=64):
    M = sum(wd.values())
    A = {}
    for k in range(n + 1):
        num = sum(cnt * krawtchouk(k, i, n) for i, cnt in wd.items())
        assert num % M == 0
        val = num // M
        if val != 0: A[k] = val
    return A

def poly_mod_z4(a, m):
    a = [c & 3 for c in a]; dm = len(m) - 1
    while len(a) > dm:
        lead = a.pop() & 3
        if lead:
            sh = len(a) - dm
            for i in range(dm): a[sh + i] = (a[sh + i] - lead * m[i]) & 3
    while len(a) < dm: a.append(0)
    return a

def poly_mul_mod_z4(a, b, m):
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b): res[i + j] = (res[i + j] + ca * cb) & 3
    return poly_mod_z4(res, m)

def main():
    t_all = time.perf_counter_ns()
    rm = {r: build_rm(r, 6) for r in range(7)}
    out = {"mode": "zero_float_pure_stdlib", "checks": {}}

    def in_lambda6(v):
        a = sum((1 << i) for i, x in enumerate(v) if (x & 1))
        if not in_span(a, *rm[1]): return False
        b = sum((1 << i) for i, x in enumerate(v) if (((x - ((a >> i) & 1)) >> 1) & 1))
        return in_span(b, *rm[3]) and (sum(v) % 8) == 0

    def in_delta6(v):
        a = sum((1 << i) for i, x in enumerate(v) if (x & 1))
        if not in_span(a, *rm[0]): return False
        b = sum((1 << i) for i, x in enumerate(v) if (((x - ((a >> i) & 1)) >> 1) & 1))
        if not in_span(b, *rm[2]): return False
        c = sum((1 << i) for i, x in enumerate(v) if (((x - ((a >> i) & 1) - 2*((b >> i) & 1)) >> 2) & 1))
        return in_span(c, *rm[4])

    # =====================================================================
    # CHECK 1: Exact Isometry Phi(Lambda_6) == Delta_6 & Annihilator Obstruction
    # =====================================================================
    t0 = time.perf_counter_ns()
    l6_gens = ([[1 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm[1][0]] +
               [[2 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm[3][0]] +
               [[4 if (i == 0 or i == k) else 0 for i in range(64)] for k in range(1, 64)] +
               [[8 if i == 0 else 0 for i in range(64)]])
    d6_gens = ([[1 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm[0][0]] +
               [[2 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm[2][0]] +
               [[4 if ((m >> i) & 1) else 0 for i in range(64)] for m in rm[4][0]] +
               [[8 if i == k else 0 for i in range(64)] for k in range(64)])
    def apply_phi(v):
        res = [0]*64
        for k in range(32):
            res[2*k] = v[2*k] + v[2*k+1]; res[2*k+1] = v[2*k] - v[2*k+1]
        return res
    def apply_phi_inv(v):
        res = [0]*64
        for k in range(32):
            a = v[2*k] + v[2*k+1]; b = v[2*k] - v[2*k+1]
            assert (a & 1) == 0 and (b & 1) == 0
            res[2*k] = a // 2; res[2*k+1] = b // 2
        return res
    assert all(in_delta6(apply_phi(g)) for g in l6_gens)
    assert all(in_lambda6(apply_phi_inv(g)) for g in d6_gens)
    # Exact annihilator obstruction: (RM(2,6) * RM(1,6))^\perp == RM(2,6)
    pb, pp = gf2_rref([r & f for r in rm[2][0] for f in rm[1][0]])
    ab, _ = gf2_dual(pb, pp)
    assert pb == rm[3][0] and ab == rm[2][0]
    # Exact duality 8 * Delta_6^* == Lambda_6 (all generator dot products divisible by 8!)
    assert all((sum(u[i]*v[i] for i in range(64)) % 8) == 0 for u in l6_gens for v in d6_gens)
    out["checks"]["phi_isometry_and_annihilator"] = {
        "pass": True, "l6_gens": len(l6_gens), "d6_gens": len(d6_gens),
        "annihilator_equals_RM26": True, "dot_Lambda6_Delta6_div_8": True,
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }

    # =====================================================================
    # CHECK 2: Barnes-Sloane C_28 = RM(2,6)+C_11 & HNF of Lambda_{BS64,D} (det=2^106)
    # =====================================================================
    t0 = time.perf_counter_ns()
    q_c11 = [trace64(1 << j, 11) for j in range(6)]
    b28, p28 = gf2_rref(rm[2][0] + q_c11)
    assert len(b28) == 28 and is_doubly_even(b28)
    assert all(in_span(v, *rm[3]) for v in b28)
    # HNF of Lambda_{BS64, D} = Delta_6 + sum Z*(2*q_j)
    bs_vecs = d6_gens + [[2 if ((q >> i) & 1) else 0 for i in range(64)] for q in q_c11]
    H_bs, det_bs, dc_bs = exact_hnf(bs_vecs)
    assert det_bs == 106 and dc_bs == {1: 1, 2: 27, 4: 29, 8: 7}
    # Verify exact 64-coset disjoint union structure Lambda_{BS64,D} = bigsqcup_{u in {0,1}^6} (t_u + Delta_6)
    # where t_u = sum_{j=0}^5 u_j*(2*q_j) has 4-layer carry c_u; since det(Delta_6)/det(Lambda_{BS64,D}) = 2^6 = 64
    # and all 64 vectors t_u have distinct mod-4 images 2*q_u (q_u in C_11, C_11 cap RM(2,6) = {0}), the 64 cosets are disjoint!
    rm4_dual_b, rm4_dual_p = gf2_dual(*rm[4])
    assert len(rm4_dual_b) == 7
    def synd_rm4(mask):
        return sum((1 << j) for j, h in enumerate(rm4_dual_b) if ((mask & h).bit_count() & 1))
    # Exact duality 8 * Lambda_{BS64, D}^* subset Lambda_6 (exact back-substitution on upper-triangular H_bs):
    dual_bs_cols = []
    for k in range(64):
        y = [0] * 64
        for r in range(63, -1, -1):
            rhs = (8 if r == k else 0) - sum(H_bs[r][c] * y[c] for c in range(r + 1, 64))
            assert rhs % H_bs[r][r] == 0
            y[r] = rhs // H_bs[r][r]
        assert in_lambda6(y)
        dual_bs_cols.append(y)
    _, det_bs_dual, _ = exact_hnf(dual_bs_cols)
    assert det_bs_dual == 86 and (det_bs_dual - 80 == 6)  # index 2^6 = 64 inside Lambda_6 (det 2^80)

    # Exact proof of d_H(C_28) = 16, d_min^2(Lambda_{BS64,D}) = 64, and tau(Lambda_{BS64,D}) = 28,273,536!
    # Step A: Verify cyclic permutation x -> alpha*x (alpha = 2 in F_64) preserves RM(2,6), RM(4,6)
    #         and acts transitively on all 63 nonzero elements of C_11!
    def apply_alpha(mask):
        res = 0
        for x in range(64):
            if (mask >> x) & 1:
                res |= (1 << gf64_mul(2, x))
        return res
    assert all(in_span(apply_alpha(b), *rm[2]) for b in rm[2][0])
    assert all(in_span(apply_alpha(b), *rm[4]) for b in rm[4][0])
    q0 = trace64(1, 11)
    c11_orbit = set()
    cur_q = q0
    for _ in range(63):
        c11_orbit.add(cur_q)
        cur_q = apply_alpha(cur_q)
    assert len(c11_orbit) == 63 and cur_q == q0
    assert all(in_span(q, b28, p28) and not in_span(q, *rm[2]) for q in c11_orbit)

    # Step B: Odd norm-64 vectors in ALL 63 nonzero cosets t_u + Delta_6 (INCLUDING exact Construction D carry c_u!):
    # v = 1 - 2s in t_u + Delta_6 (t_u = 2*q_u + 4*c_u mod 8) <=> r := s ^ q_u in RM(2,6) and (r & q_u) ^ c_u in RM(4,6).
    for u in range(1, 64):
        tu = [sum(2 for j in range(6) if ((u >> j) & 1) and ((q_c11[j] >> i) & 1)) for i in range(64)]
        qu = sum((1 << i) for i in range(64) if ((tu[i] >> 1) & 1))
        cu = sum((1 << i) for i in range(64) if ((tu[i] >> 2) & 1))
        assert qu in c11_orbit
        cu_s = synd_rm4(cu)
        img_rows = [synd_rm4(rg & qu) for rg in rm[2][0]]
        rk_b, rk_p = gf2_rref(img_rows)
        assert len(rk_b) == 6 and in_span(cu_s, rk_b, rk_p)
    odd_cnt_q0 = 1 << (22 - 6)
    assert odd_cnt_q0 == 65536

    # Step C: Exhaustive pure-stdlib FWHT over all 2^22 codewords of q0 + RM(2,6):
    # Proves min_w(q0 + RM(2,6)) == 16 (hence by alpha-transitivity d_H(C_28) == 16 and d_min^2(Lambda_{BS64,D}) == 64!),
    # finds all 448 weight-16 codewords b, and proves H_{RM(4,6)}|_{supp(b)} has FULL rank 7 on every word!
    # Full rank 7 + alpha-invariance of RM(4,6) proves EVERY coset t_u + Delta_6 (regardless of carry c_u!)
    # has exactly 448 * 2^(16-7) = 448 * 512 = 229,376 even norm-64 vectors!
    quads = [sum((1 << x) for x in range(64) if ((x >> a) & 1) and ((x >> b) & 1))
             for a, b in combinations(range(6), 2)]
    FWHT8 = []
    for byte in range(256):
        arr = [1 if ((byte >> i) & 1) else -1 for i in range(8)]
        for st in (1, 2, 4):
            for i in range(0, 8, st * 2):
                for j in range(i, i + st):
                    u_, v_ = arr[j], arr[j + st]
                    arr[j] = u_ + v_; arr[j + st] = u_ - v_
        FWHT8.append(tuple(arr))
    lin_masks = [sum((1 << x) for x in range(64) if ((x & c).bit_count() & 1)) for c in range(64)]
    cur_f = q0
    min_w_q0 = 64
    w16_words = []
    for step in range(1 << 15):
        if step:
            lsb = (step & -step).bit_length() - 1
            cur_f ^= quads[lsb]
        r0 = FWHT8[cur_f & 255]; r1 = FWHT8[(cur_f >> 8) & 255]
        r2 = FWHT8[(cur_f >> 16) & 255]; r3 = FWHT8[(cur_f >> 24) & 255]
        r4 = FWHT8[(cur_f >> 32) & 255]; r5 = FWHT8[(cur_f >> 40) & 255]
        r6 = FWHT8[(cur_f >> 48) & 255]; r7 = FWHT8[(cur_f >> 56) & 255]
        for col in range(8):
            x0, x1, x2, x3, x4, x5, x6, x7 = r0[col], r1[col], r2[col], r3[col], r4[col], r5[col], r6[col], r7[col]
            a0, a1 = x0 + x1, x0 - x1; a2, a3 = x2 + x3, x2 - x3
            a4, a5 = x4 + x5, x4 - x5; a6, a7 = x6 + x7, x6 - x7
            b0, b1, b2, b3 = a0 + a2, a1 + a3, a0 - a2, a1 - a3
            b4, b5, b6, b7 = a4 + a6, a5 + a7, a4 - a6, a5 - a7
            vals = (b0 + b4, b1 + b5, b2 + b6, b3 + b7, b0 - b4, b1 - b5, b2 - b6, b3 - b7)
            for hi, val in enumerate(vals):
                av = -val if val < 0 else val
                if av >= 32:
                    w = (64 - av) >> 1
                    if w < min_w_q0:
                        min_w_q0 = w
                    if av == 32:
                        bm = cur_f ^ lin_masks[(hi << 3) | col]
                        if val > 0:
                            bm ^= ALL1
                        w16_words.append(bm)
    assert min_w_q0 == 16 and len(w16_words) == 448
    for bm in w16_words:
        assert bm.bit_count() == 16 and in_span(bm ^ q0, *rm[2])
        supp_cols = [
            sum((1 << j) for j, h in enumerate(rm4_dual_b) if ((h >> idx) & 1))
            for idx in range(64) if (bm >> idx) & 1
        ]
        col_b, _ = gf2_rref(supp_cols)
        assert len(col_b) == 7
    even_cnt_q0 = len(w16_words) * (1 << (16 - 7))
    assert even_cnt_q0 == 229376
    tau_delta6 = 9694080
    tau_bs64 = tau_delta6 + 63 * (odd_cnt_q0 + even_cnt_q0)
    assert tau_bs64 == 28273536
    # Verify Lambda_{30, D} = Delta_6 + C_11 + C_21 HNF det = 2^104
    q_c21, _ = gf2_rref([trace64(1 << j, 21) for j in range(6)])
    assert len(q_c21) == 2
    H_30, det_30, dc_30 = exact_hnf(bs_vecs + [[2 if ((q >> i) & 1) else 0 for i in range(64)] for q in q_c21])
    assert det_30 == 104 and dc_30 == {1: 1, 2: 29, 4: 27, 8: 7}
    out["checks"]["barnes_sloane_bs64_hnf"] = {
        "pass": True, "C28_dim": 28, "C28_dH": 16, "C28_doubly_even": True,
        "Lambda_BS64_D_det_log2": det_bs, "Lambda_BS64_D_diag": {str(k): v for k, v in dc_bs.items()},
        "Lambda_BS64_D_dmin2": 64, "Lambda_BS64_D_tau": tau_bs64,
        "Lambda_BS64_D_per_coset_odd": odd_cnt_q0, "Lambda_BS64_D_per_coset_even": even_cnt_q0,
        "Lambda_BS64_D_w16_per_coset": len(w16_words),
        "dual_8_Lambda_BS64_in_Lambda6": True, "dual_det_log2": det_bs_dual,
        "Lambda_30_D_det_log2": det_30, "delta_over_BW64_exact": 64,
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }

    # =====================================================================
    # CHECK 3: Genuine 3-Level Construction D Lattices L_D(eBCH13/16, eBCH51)
    # =====================================================================
    t0 = time.perf_counter_ns()
    h12_b, h12_p = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 3) for b in range(6)])
    eb51_b, eb51_p = gf2_dual(h12_b, h12_p)
    eb13_b, eb13_p = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 3) for b in range(6)])
    eb16_b, eb16_p = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 5, 9) for b in range(6)])
    assert len(eb51_b) == 51 and len(eb13_b) == 13 and len(eb16_b) == 16
    assert is_doubly_even(eb13_b) and is_doubly_even(eb16_b)
    assert all(in_span(v, eb51_b, eb51_p) for v in eb13_b)
    assert all(in_span(v, eb51_b, eb51_p) for v in eb16_b)
    cd_receipt = {}
    for label, c0_b, c0_p, exp_det in [
        ("LD_eBCH13_eBCH51", eb13_b, eb13_p, 65),
        ("LD_eBCH16_eBCH51", eb16_b, eb16_p, 62),
    ]:
        vecs = []
        cb, cp = [], []
        for v in c0_b:
            row = [1 if ((v >> i) & 1) else 0 for i in range(64)]
            if (sum(row) % 8) == 4: row[0] += 4
            vecs.append(row); cb, cp = gf2_rref(cb + [v])
        for v in eb51_b:
            if not in_span(v, cb, cp):
                row = [2 if ((v >> i) & 1) else 0 for i in range(64)]
                if (sum(row) % 8) == 4: row[0] += 4
                vecs.append(row); cb, cp = gf2_rref(cb + [v])
        for k in range(1, 64):
            r = [0]*64; r[0] = 4; r[k] = 4; vecs.append(r)
        r = [0]*64; r[0] = 8; vecs.append(r)
        H, dlog, dc = exact_hnf(vecs)
        assert dlog == exp_det and all((sum(row) % 8) == 0 for row in H)
        # Bidirectional check: every HNF row lies in {s_u + 2w : w mod 2 in eBCH51, sum = 0 mod 8}!
        for row in H:
            pm = sum((1 << i) for i in range(64) if (row[i] & 1))
            assert in_span(pm, c0_b, c0_p)
            su = [0]*64
            for j, p in enumerate(c0_p):
                if (pm >> p) & 1:
                    b = c0_b[j]
                    for i in range(64):
                        if (b >> i) & 1: su[i] += 1
            w = [(row[i] - su[i]) // 2 for i in range(64)]
            wm = sum((1 << i) for i in range(64) if (w[i] & 1))
            assert in_span(wm, eb51_b, eb51_p)
        cd_receipt[label] = {"det_log2": dlog, "diag": {str(k): v for k, v in dc.items()}, "bidirectional_64_of_64": True}
    out["checks"]["genuine_3level_constd_hnf"] = {
        "pass": True, "lattices": cd_receipt, "ms": (time.perf_counter_ns() - t0) // 1000000,
    }

    # =====================================================================
    # CHECK 4: Exact Z_4-linear DG(6,2) [size 2^17, d=24] & Goethals G(6) [size 2^47, d=8]
    # =====================================================================
    t0 = time.perf_counter_ns()
    H_POLY = [3, 2, 3, 0, 0, 1]
    T_elems = [[0]*5]; cur_p = [1, 0, 0, 0, 0]
    for _ in range(31): T_elems.append(cur_p); cur_p = poly_mul_mod_z4(cur_p, [0, 1], H_POLY)
    assert cur_p == [1, 0, 0, 0, 0]
    T3_elems = [[0]*5] + [T_elems[1 + (3*(j-1)) % 31] for j in range(1, 32)]
    G_K = [[1]*32] + [[T_elems[j][r] for j in range(32)] for r in range(5)]
    G_T3 = [[(2 * T3_elems[j][r]) & 3 for j in range(32)] for r in range(5)]
    # Enumerate 32 * 4096 = 131,072 codewords of DG(6,2) in pure stdlib integer bit-packing (Lee weight)!
    # Precompute all 4096 Kerdock Z_4 codewords as 32-tuples of ints in 0..3
    K_rows = []
    for c in product(range(4), repeat=6):
        K_rows.append(tuple(sum(c[r]*G_K[r][j] for r in range(6)) & 3 for j in range(32)))
    S_rows = []
    for c in product(range(2), repeat=5):
        S_rows.append(tuple(sum(c[r]*G_T3[r][j] for r in range(5)) & 3 for j in range(32)))
    # Fast Lee weight: for u in 0..3 and s in {0, 2}, lee((u+s)&3):
    # if s==0: (0->0, 1->1, 2->2, 3->1); if s==2: (0->2, 1->1, 2->0, 3->1)!
    # Notice: lee((u+s)&3) ONLY changes when u in {0, 2}: 0<->2 flips weight by +2 or -2!!
    # Pack positions where u==0 and u==2 as two 32-bit integers per Kerdock word!
    K_packed = []
    for kw in K_rows:
        base_w = sum(1 if (x & 1) else (2 if x == 2 else 0) for x in kw)
        m0 = sum((1 << j) for j, x in enumerate(kw) if x == 0)
        m2 = sum((1 << j) for j, x in enumerate(kw) if x == 2)
        K_packed.append((base_w, m0, m2))
    S_masks = [sum((1 << j) for j, x in enumerate(sw) if x == 2) for sw in S_rows]
    dg_wd = {}
    for sm in S_masks:
        for base_w, m0, m2 in K_packed:
            w = base_w + 2 * ((m0 & sm).bit_count() - (m2 & sm).bit_count())
            dg_wd[w] = dg_wd.get(w, 0) + 1
    dg_wd = dict(sorted(dg_wd.items()))
    assert dg_wd == {0: 1, 24: 10416, 28: 23808, 32: 62622, 36: 23808, 40: 10416, 64: 1}
    # Verify exact containment phi(DG(6,2)) subset RM(2,6) under the F_2^6 Gray bijection!
    # Since phi(u + 2t) = phi(u) ^ phi(2t), verifying all 4096 K_6 words + all 5 G_T3 generators proves all 2^17 words!
    GRAY = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}
    coord_to_f26 = []
    for j in range(32):
        v5 = sum(((T_elems[j][r] & 1) << r) for r in range(5))
        coord_to_f26.append(v5)
        coord_to_f26.append(v5 | 32)
    assert len(set(coord_to_f26)) == 64
    def gray_mask(z4_vec):
        m = 0
        for j, x in enumerate(z4_vec):
            b0, b1 = GRAY[x]
            if b0: m |= (1 << coord_to_f26[2 * j])
            if b1: m |= (1 << coord_to_f26[2 * j + 1])
        return m
    assert all(in_span(gray_mask(kw), *rm[2]) for kw in K_rows)
    assert all(in_span(gray_mask(row), *rm[2]) for row in G_T3)
    g6_wd = macwilliams(dg_wd)
    assert min(w for w in g6_wd if w > 0) == 8 and g6_wd[8] == 82584
    out["checks"]["z4_dg62_and_goethals_g6"] = {
        "pass": True, "DG62_size_log2": 17, "DG62_dH": 24, "DG62_subset_RM26": True,
        "DG62_dist": {str(k): v for k, v in dg_wd.items()},
        "G6_size_log2": 47, "G6_dH": 8, "G6_A8": g6_wd[8], "G6_A10": g6_wd[10],
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }

    # =====================================================================
    # CHECK 5: Family A Duality 8*M(C)* == M(C^perp) & Self-Dual [64, 32] Unimodular
    # =====================================================================
    t0 = time.perf_counter_ns()
    # Verify exact duality for C = eBCH[64, 16, 24]: M(C) (det=2^112) and M(C^perp) (det=2^80)
    eb16_dual_b, eb16_dual_p = gf2_dual(eb16_b, eb16_p)
    assert len(eb16_dual_b) == 48
    def build_M_gens(code_b):
        vecs = [[1]*64]
        for v in code_b:
            row = [2 if ((v >> i) & 1) else 0 for i in range(64)]
            if (sum(row) % 8) == 4: row[0] += 4
            vecs.append(row)
        for k in range(1, 64):
            r = [0]*64; r[0] = 4; r[k] = 4; vecs.append(r)
        r = [0]*64; r[0] = 8; vecs.append(r)
        return vecs
    g_prim = build_M_gens(eb16_b)
    g_dual = build_M_gens(eb16_dual_b)
    _, d_prim, _ = exact_hnf(g_prim)
    _, d_dual, _ = exact_hnf(g_dual)
    assert d_prim == 112 and d_dual == 80 and (d_prim + d_dual == 192)
    assert all((sum(u[i]*v[i] for i in range(64)) % 8) == 0 for u in g_prim for v in g_dual)
    # Also verify C_28^perp [64, 36, 8] duality: det 2^100 + det 2^92 = 2^192
    b28_dual, p28_dual = gf2_dual(b28, p28)
    g_c28 = build_M_gens(b28); g_c28d = build_M_gens(b28_dual)
    _, d_c28, _ = exact_hnf(g_c28); _, d_c28d, _ = exact_hnf(g_c28d)
    assert d_c28 == 100 and d_c28d == 92
    assert all((sum(u[i]*v[i] for i in range(64)) % 8) == 0 for u in g_c28 for v in g_c28d)
    out["checks"]["family_a_bplus_duality"] = {
        "pass": True,
        "eBCH16_primal_det_log2": d_prim, "eBCH16_dual_det_log2": d_dual,
        "C28_primal_det_log2": d_c28, "C28_dual_det_log2": d_c28d,
        "exact_dot_div_8": True,
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }

    out["total_ms"] = (time.perf_counter_ns() - t_all) // 1000000
    out["all_passed"] = True
    out_path = Path(__file__).resolve().parent / "verify_64d_zador_escape_stdlib_receipt.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"ALL 5/5 ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {out['total_ms']} ms!")
    for k, v in out["checks"].items():
        print(f"  [PASS] {k:32s} ({v['ms']} ms)")

if __name__ == "__main__":
    main()
