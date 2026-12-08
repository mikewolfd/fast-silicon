#!/usr/bin/env python3
"""
Standalone Zero-Dependency, Zero-Float Pure-Stdlib Verifier for:
  1. Theorem 1: Aut(BW_{2^m}) absolute irreducibility on Sym^2_0(R^{2^m})
     explicitly verified over Z / F_2 / Q for ALL m in {3, 4, 5, 6, 7}
     (E_8, BW_16, BW_32, BW_64, BW_128), plus m = 2 (D_4).
  2. Cao et al. (arXiv:2610.15288v1) Theorem 1.1 explicit norm realizations
     in (d_m, 2 d_m) for all m in {4, 5, 6, 7}.
  3. Theorem 2: Exact 4x4 Vandermonde solution over Q for R_64(BW_128)
     minimal-shell pair counts via Cao et al. Theorem 1.1 + spherical 7-design.
  4. Theorem 3: Exact all-m closed-form pair spectrum
       n_{2^{-r}}(BW_{2^m}) = 2^{2r^2 + r} * qbinom(m, 2r, 2)
     verified against all 4 spherical 7-design moments (M_0, M_2, M_4, M_6)
     over Q for m = 3..16, plus exact 7-design polytope bounds for m = 8, 9.

Run with:
    python3 -S -B verify_bw_tower_stdlib.py

Strictly zero floating-point operations and zero third-party packages.
"""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import time


# =========================================================================
# Exact Integer / GF(2) / Gaussian-Integer Primitives (ZERO FLOATS!)
# =========================================================================
def build_rm(r, m):
    """Return bitmask generators of RM(r, m) on F_2^m (indexed 0..2^m - 1)."""
    n = 1 << m
    rows = []
    for deg in range(r + 1):
        for comb_bits in combinations(range(m), deg):
            v = 0
            for x in range(n):
                ok = True
                for k in comb_bits:
                    if not ((x >> k) & 1):
                        ok = False
                        break
                if ok:
                    v |= (1 << x)
            rows.append(v)
    return rows


def gf2_rref(rows):
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1:
                x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1:
                    basis[i] ^= x
            basis.append(x)
            pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]


def qbinom2(m, k):
    """Exact Gaussian binomial coefficient [m choose k]_2 over Z."""
    if k < 0 or k > m:
        return 0
    if k == 0 or k == m:
        return 1
    k = min(k, m - k)
    num = 1
    den = 1
    for i in range(k):
        num *= (1 << (m - i)) - 1
        den *= (1 << (i + 1)) - 1
    assert num % den == 0
    return num // den


def bw_tau(m):
    """Exact kissing number tau(BW_{2^m}) = prod_{k=1}^m (2^k + 2)."""
    prod = 1
    for k in range(1, m + 1):
        prod *= (1 << k) + 2
    return prod


def cmul(p, q):
    """Gaussian integer multiplication (a+bi)(c+di)."""
    return (p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0])


def ckron(A, B):
    m1, n1 = len(A), len(A[0])
    m2, n2 = len(B), len(B[0])
    out = [[(0, 0)] * (n1 * n2) for _ in range(m1 * m2)]
    for i in range(m1):
        for j in range(n1):
            aij = A[i][j]
            if aij == (0, 0):
                continue
            for k in range(m2):
                for l in range(n2):
                    bkl = B[k][l]
                    if bkl != (0, 0):
                        out[i * m2 + k][j * n2 + l] = cmul(aij, bkl)
    return out


def build_lambda_basis(m):
    """
    Build exact integer basis columns of Lambda_m = rho_{m-1}(B^{otimes (m-1)} Z[i]^{2^{m-1}}),
    where B = [[1+i, 1], [0, 1]].
    Returns list of 2^m integer column vectors (each of length 2^m).
    """
    assert m >= 1
    B1 = [[(1, 1), (1, 0)], [(0, 0), (1, 0)]]
    M_c = [[(1, 0)]]
    for _ in range(m - 1):
        M_c = ckron(M_c, B1)
    dim_c = 1 << (m - 1)
    cols = []
    for c in range(dim_c):
        for mult in ((1, 0), (0, 1)):
            vec = []
            for r in range(dim_c):
                re, im = cmul(M_c[r][c], mult)
                vec.append(re)
                vec.append(im)
            cols.append(vec)
    return cols


def in_lambda_fast(m, v):
    """
    Exact O(m * 2^m) zero-float membership test for Lambda_m = rho_{m-1}(B^{otimes(m-1)} Z[i]^{2^{m-1}}).
    Applies (B^{-1})^{otimes(m-1)} via butterfly transform where B^{-1} = [[(1-i)/2, -(1-i)/2], [0, 1]],
    checking exact divisibility by 2 at every step.
    """
    n = 1 << m
    assert len(v) == n
    dim_c = n >> 1
    re = [v[2 * i] for i in range(dim_c)]
    im = [v[2 * i + 1] for i in range(dim_c)]
    step = 1
    for _ in range(m - 1):
        stride = step << 1
        for base in range(0, dim_c, stride):
            for off in range(step):
                i0 = base + off
                i1 = i0 + step
                dr = re[i0] - re[i1]
                di = im[i0] - im[i1]
                # (dr + i*di) * (1 - i) = (dr + di) + i*(di - dr)
                nr = dr + di
                ni = di - dr
                if (nr & 1) or (ni & 1):
                    return False
                re[i0] = nr >> 1
                im[i0] = ni >> 1
        step = stride
    return True


def in_lambda_rec(m, v):
    """Direct recursive membership test from Cao et al. Proposition 2.1 (Barnes-Wall / Nebe)."""
    if m == 1:
        return True
    half = 1 << (m - 1)
    u = v[:half]
    w = v[half:]
    if not in_lambda_rec(m - 1, u):
        return False
    if not in_lambda_rec(m - 1, w):
        return False
    diff = [u[i] - w[i] for i in range(half)]
    return in_delta_rec(m - 1, diff)


def in_delta_rec(m, v):
    if m == 1:
        return ((v[0] - v[1]) & 1) == 0
    half = 1 << (m - 1)
    u = v[:half]
    w = v[half:]
    if not in_delta_rec(m - 1, u):
        return False
    if not in_delta_rec(m - 1, w):
        return False
    diff_half = []
    for i in range(half):
        d = u[i] - w[i]
        if d & 1:
            return False
        diff_half.append(d >> 1)
    return in_lambda_rec(m - 1, diff_half)


def bareiss_det_int(M_in):
    """Exact fraction-free Bareiss integer determinant (zero floats!)."""
    n = len(M_in)
    M = [list(row) for row in M_in]
    sign = 1
    prev_piv = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap_r = None
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    swap_r = r
                    break
            if swap_r is None:
                return 0
            M[k], M[swap_r] = M[swap_r], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = M[i][j] * piv - M[i][k] * M[k][j]
                assert num % prev_piv == 0
                M[i][j] = num // prev_piv
            M[i][k] = 0
        prev_piv = piv
    return sign * M[n - 1][n - 1]


def verify_block_upper_tri_det(cols):
    """
    Verify matrix (whose columns are `cols`) is block-upper-triangular with 2x2 diagonal blocks,
    and return exact integer determinant = prod det(2x2 diagonal blocks).
    """
    n = len(cols)
    assert n % 2 == 0
    n_blk = n // 2
    for c_blk in range(n_blk):
        c0, c1 = 2 * c_blk, 2 * c_blk + 1
        for r in range(2 * (c_blk + 1), n):
            assert cols[c0][r] == 0 and cols[c1][r] == 0
    det = 1
    for b in range(n_blk):
        i0, i1 = 2 * b, 2 * b + 1
        a = cols[i0][i0]
        b_e = cols[i1][i0]
        c_e = cols[i0][i1]
        d = cols[i1][i1]
        det *= (a * d - b_e * c_e)
    return det


def verify_m_irreducibility(m):
    """
    Complete zero-float verification of Theorem 1 for Lambda_m = BW_{2^m}^{int}:
      - Basis equivalence (Gaussian B^{otimes(m-1)} vs Proposition 2.1 recursion)
      - Exact determinant 2^{(m-1) * 2^{m-2}}
      - RM(2, m) sign-flip subgroup D_c in Aut(Lambda_m)
      - All C(2^m, 2) off-diagonal pair characters nontrivial & pairwise distinct
      - AGL(m, 2) in Aut(Lambda_m) and full BFS 2-transitivity (2^m * (2^m - 1) ordered pairs)
      - Block Hadamard B_H = I_{2^{m-2}} (x) (1/2) H_4 in Aut(Lambda_m) + exact mixing witness
      - Cao et al. Theorem 1.1 explicit norm realizations in (d_m, 2 d_m)
    """
    t0 = time.perf_counter_ns()
    n = 1 << m
    d_m = 1 << (m - 1)
    expected_det_log2 = (m - 1) * (1 << (m - 2))

    # 1. Build basis & verify Proposition 2.1 equivalence + determinant
    cols = build_lambda_basis(m)
    assert len(cols) == n
    for col in cols:
        assert in_lambda_fast(m, col)
        assert in_lambda_rec(m, col)
    det_val = abs(verify_block_upper_tri_det(cols))
    assert det_val == (1 << expected_det_log2)
    if m <= 6:
        # Cross-check block-triangular determinant against full Bareiss determinant!
        assert abs(bareiss_det_int(cols)) == det_val

    # 2. Step 1: RM(2, m) diagonal sign-flip subgroup D_c in Aut(Lambda_m)
    rm2_basis, _ = gf2_rref(build_rm(2, m))
    expected_rm2_dim = 1 + m + (m * (m - 1)) // 2
    assert len(rm2_basis) == expected_rm2_dim
    for c in rm2_basis:
        for g in cols:
            flipped = [-g[i] if ((c >> i) & 1) else g[i] for i in range(n)]
            assert in_lambda_fast(m, flipped)

    # Verify all C(2^m, 2) off-diagonal pair characters are nontrivial & pairwise distinct
    sigs = set()
    for i in range(n):
        for j in range(i + 1, n):
            sig = 0
            for k, c in enumerate(rm2_basis):
                if ((c >> i) ^ (c >> j)) & 1:
                    sig |= (1 << k)
            assert sig != 0
            sigs.add(sig)
    n_pairs = n * (n - 1) // 2
    assert len(sigs) == n_pairs

    # 3. Step 2: AGL(m, 2) coordinate permutations in Aut(Lambda_m) + 2-transitivity BFS
    agl_gens = [[x ^ (1 << k) for x in range(n)] for k in range(m)]
    for i in range(m):
        for j in range(m):
            if i != j:
                agl_gens.append([x ^ (((x >> j) & 1) << i) for x in range(n)])
    for perm in agl_gens:
        for g in cols:
            permed = [g[perm[i]] for i in range(n)]
            assert in_lambda_fast(m, permed)

    vis = {(0, 1)}
    q_bfs = [(0, 1)]
    while q_bfs:
        a, b = q_bfs.pop()
        for perm in agl_gens:
            na, nb = perm[a], perm[b]
            if (na, nb) not in vis:
                vis.add((na, nb))
                q_bfs.append((na, nb))
    assert len(vis) == n * (n - 1)

    # 4. Step 3: Block Hadamard B_H = I_{2^{m-2}} (x) (1/2) H_4 in Aut(Lambda_m) + exact mixing
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    n_blk = n >> 2
    for g in cols:
        out = [0] * n
        for blk in range(n_blk):
            base = 4 * blk
            for r in range(4):
                s = (H4[r][0] * g[base] + H4[r][1] * g[base + 1] +
                     H4[r][2] * g[base + 2] + H4[r][3] * g[base + 3])
                assert (s & 1) == 0
                out[base + r] = s >> 1
        assert in_lambda_fast(m, out)
        if m <= 6:
            assert in_lambda_rec(m, out)

    # Exact rational verification of (B_H * diag(1, -1, 0, ..., 0) * B_H^T)_{0, 1} = 1/2 != 0
    # and orthogonality (1/2 H_4)^2 = I_4
    for r in range(4):
        for c in range(4):
            dot = sum(H4[r][k] * H4[c][k] for k in range(4))
            assert dot == (4 if r == c else 0)
    mix_01 = Fraction(H4[0][0] * H4[1][0] - H4[0][1] * H4[1][1], 4)
    assert mix_01 == Fraction(1, 2)

    # 5. Cao et al. Theorem 1.1 explicit norm realizations in (d_m, 2 d_m)
    cao_norms = []
    j_min = (m + 1) // 2  # ceil(m/2)
    j_max = m - 2
    for j in range(j_min, j_max + 1):
        a_exp = m - j
        p = [1 if ((x >> 0) & 1) == 0 else 0 for x in range(n)]
        q = [-(1 << (a_exp - 1)) if all(((x >> bit) & 1) == 0 for bit in range(1, 2 * a_exp)) else 0
             for x in range(n)]
        s = [p[i] + q[i] for i in range(n)]
        assert in_lambda_fast(m, p) and in_lambda_fast(m, q) and in_lambda_fast(m, s)
        assert in_lambda_rec(m, p) and in_lambda_rec(m, q) and in_lambda_rec(m, s)
        assert sum(u * u for u in p) == d_m
        assert sum(u * u for u in q) == d_m
        ns2 = sum(u * u for u in s)
        assert ns2 == 2 * d_m - (1 << j)
        cao_norms.append(ns2)
    cao_norms.sort()

    ms = (time.perf_counter_ns() - t0) // 1000000
    return {
        "m": m,
        "dim": n,
        "d_min_sq_int": d_m,
        "det_log2": expected_det_log2,
        "sym2_0_dim": (n + 2) * (n - 1) // 2,
        "rm2_dim": expected_rm2_dim,
        "distinct_pair_chars": n_pairs,
        "agl_generators": len(agl_gens),
        "agl_ordered_pair_orbit": len(vis),
        "block_hadamard_verified": True,
        "mixing_entry_01": str(mix_01),
        "cao_norms_in_dm_2dm": cao_norms,
        "bareiss_crosschecked": (m <= 6),
        "ms": ms,
        "pass": True,
    }


def solve_bw128_7design_vandermonde():
    """
    Exact 4x4 Vandermonde solution over Q for R_64(BW_128) (m = 7, n = 128)
    using ONLY Cao et al. Theorem 1.1 (norms in (64, 128) are {96, 112} ->
    non-antipodal |cos(theta)| in {1/2, 1/4, 1/8, 0}) + spherical 7-design moments!
    """
    t0 = time.perf_counter_ns()
    m = 7
    n = 128
    tau = bw_tau(m)
    assert tau == 1260230400

    # Even moments E_{S^{n-1}}[x_1^{2k}] * tau
    M0 = Fraction(tau, 1)
    M2 = Fraction(tau, n)
    M4 = Fraction(3 * tau, n * (n + 2))
    M6 = Fraction(15 * tau, n * (n + 2) * (n + 4))
    R1, R2, R3 = M2 - 2, M4 - 2, M6 - 2

    # 3x3 exact Vandermonde system for x = 2*n_{1/2}, y = 2*n_{1/4}, z = 2*n_{1/8}:
    #   x/4   + y/16   + z/64     = R1
    #   x/16  + y/256  + z/4096   = R2
    #   x/64  + y/4096 + z/262144 = R3
    x_sol = Fraction(262144 * R3 - 20480 * R2 + 256 * R1, 2880)
    y_sol = Fraction(4096 * R2 - 64 * R1 - 240 * x_sol, 12)
    z_sol = 64 * R1 - 16 * x_sol - 4 * y_sol

    assert x_sol.denominator == 1 and y_sol.denominator == 1 and z_sol.denominator == 1
    assert (int(x_sol) % 2 == 0) and (int(y_sol) % 2 == 0) and (int(z_sol) % 2 == 0)
    n_half = int(x_sol) // 2
    n_qtr = int(y_sol) // 2
    n_eig = int(z_sol) // 2
    n_zero = tau - 2 - 2 * (n_half + n_qtr + n_eig)

    assert n_half == 21336
    assert n_half == 8 * qbinom2(7, 2)
    assert n_qtr == 12094464
    assert n_qtr == 1024 * qbinom2(7, 4)
    assert n_eig == 266338304
    assert n_eig == (1 << 21) * qbinom2(7, 6)
    assert n_zero == 703322190

    # Re-verify all 4 spherical 7-design identities explicitly over Q
    assert 2 + 2 * (n_half + n_qtr + n_eig) + n_zero == M0
    assert 2 + 2 * n_half * Fraction(1, 4) + 2 * n_qtr * Fraction(1, 16) + 2 * n_eig * Fraction(1, 64) == M2
    assert 2 + 2 * n_half * Fraction(1, 16) + 2 * n_qtr * Fraction(1, 256) + 2 * n_eig * Fraction(1, 4096) == M4
    assert 2 + 2 * n_half * Fraction(1, 64) + 2 * n_qtr * Fraction(1, 4096) + 2 * n_eig * Fraction(1, 262144) == M6

    # Check 8th moment (verify BW_128 is a 7-design and NOT an 8-design)
    M8_sphere = Fraction(105 * tau, n * (n + 2) * (n + 4) * (n + 6))
    M8_bw128 = (2 + 2 * n_half * Fraction(1, 256)
                + 2 * n_qtr * Fraction(1, 65536)
                + 2 * n_eig * Fraction(1, 16777216))
    assert M8_bw128 != M8_sphere

    return {
        "pass": True,
        "m": m,
        "dim": n,
        "tau": tau,
        "n_1": 1,
        "n_half": n_half,
        "n_quarter": n_qtr,
        "n_eighth": n_eig,
        "n_zero": n_zero,
        "M8_equals_sphere": False,
        "M8_ratio_minus_1": str(M8_bw128 / M8_sphere - 1),
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }


def verify_all_m_pair_formula_and_polytopes():
    """
    Verify over Q for m = 2..16:
      1. Exact Barnes-Wall minimal vector sum over odd codimensions equals tau(BW_{2^m}).
      2. Exact closed-form pair counts n_{2^{-r}}(BW_{2^m}) = 2^{2r^2 + r} * [m choose 2r]_2
         satisfy ALL 4 spherical 7-design moments (M_0, M_2, M_4, M_6) for m = 3..16,
         and M_0, M_2, M_4 (not M_6) for m = 2 (D_4).
      3. For m = 8, 9 (5 cosines, 1 DOF under Cao et al. + 7-design), compute the exact
         1D feasible interval [w_min, w_max] for n_{1/16} over Q and confirm the exact
         stabilizer value lies strictly inside.
    """
    t0 = time.perf_counter_ns()
    per_m = {}
    for m in range(2, 17):
        n = 1 << m
        tau = bw_tau(m)
        # 1. Verify Barnes-Wall odd-codimension count matches tau(BW_{2^m})
        bw_odd_sum = 0
        for j in range((m + 1) // 2):
            codim = 2 * j + 1
            d = m - codim
            n_affine = (1 << codim) * qbinom2(m, codim)
            n_quad = 1 << (1 + d + d * (d - 1) // 2)
            bw_odd_sum += n_affine * n_quad
        assert bw_odd_sum == tau

        # 2. Exact closed-form pair counts
        K = m // 2
        counts = {}
        for r in range(1, K + 1):
            counts[r] = (1 << (2 * r * r + r)) * qbinom2(m, 2 * r)
        n_zero = tau - 2 - 2 * sum(counts.values())
        assert n_zero >= 0

        # Check moments M_0, M_2, M_4, M_6, M_8
        M_sp = {
            0: Fraction(tau, 1),
            2: Fraction(tau, n),
            4: Fraction(3 * tau, n * (n + 2)),
            6: Fraction(15 * tau, n * (n + 2) * (n + 4)),
            8: Fraction(105 * tau, n * (n + 2) * (n + 4) * (n + 6)),
        }
        M_bw = {}
        for deg in (0, 2, 4, 6, 8):
            if deg == 0:
                M_bw[0] = Fraction(2 + 2 * sum(counts.values()) + n_zero, 1)
            else:
                s = Fraction(2, 1)
                for r, cnt in counts.items():
                    s += Fraction(2 * cnt, 1 << (r * deg))
                M_bw[deg] = s

        assert M_bw[0] == M_sp[0]
        assert M_bw[2] == M_sp[2]
        assert M_bw[4] == M_sp[4]
        if m == 2:
            assert M_bw[6] != M_sp[6]  # D_4 is a 5-design, not 7-design
        else:
            assert M_bw[6] == M_sp[6]  # Every BW_{2^m} (m >= 3) is a 7-design!
            assert M_bw[8] != M_sp[8]  # Never an 8-design!

        per_m[str(m)] = {
            "dim": n,
            "tau": tau,
            "num_nonzero_cosines_below_1": K,
            "pair_counts_by_r": {str(r): counts[r] for r in range(1, K + 1)},
            "n_zero": n_zero,
            "is_7_design": (M_bw[6] == M_sp[6]),
            "is_8_design": (M_bw[8] == M_sp[8]),
        }

    # 3. Exact 1-DOF 7-design polytope for m = 8, 9 (free parameter t = n_{1/16} >= 0)
    polytopes_1dof = {}
    for m in (8, 9):
        n = 1 << m
        tau = bw_tau(m)
        M2 = Fraction(tau, n)
        M4 = Fraction(3 * tau, n * (n + 2))
        M6 = Fraction(15 * tau, n * (n + 2) * (n + 4))
        R1, R2, R3 = M2 - 2, M4 - 2, M6 - 2

        # With x = 2*n_{1/2}, y = 2*n_{1/4}, z = 2*n_{1/8}, w = 2*n_{1/16}:
        #   x/4 + y/16 + z/64 = R1 - w/256
        #   x/16 + y/256 + z/4096 = R2 - w/65536
        #   x/64 + y/4096 + z/262144 = R3 - w/16777216
        # Linear dependence on w: let (x0, y0, z0) be solution at w=0, and (dx, dy, dz) be derivative wrt w:
        def solve_xyz(r1, r2, r3):
            x = Fraction(262144 * r3 - 20480 * r2 + 256 * r1, 2880)
            y = Fraction(4096 * r2 - 64 * r1 - 240 * x, 12)
            z = 64 * r1 - 16 * x - 4 * y
            return x, y, z

        x0, y0, z0 = solve_xyz(R1, R2, R3)
        dx, dy, dz = solve_xyz(Fraction(-1, 256), Fraction(-1, 65536), Fraction(-1, 16777216))
        # Check exact slopes (independent of m!):
        # Wait: Lagrange basis polynomial at c=1/256 for nodes {1/4, 1/16, 1/64}
        assert (dx, dy, dz) == (Fraction(-1, 4096), Fraction(21, 1024), Fraction(-21, 64))
        # n_zero(w) = tau - 2 - (x + y + z + w) = (tau - 2 - x0 - y0 - z0) - (1 + dx + dy + dz) * w
        n0_0 = tau - 2 - (x0 + y0 + z0)
        dn0 = -(1 + dx + dy + dz)
        assert dn0 == Fraction(-2835, 4096)

        # Inequalities: w >= 0, x0 + dx*w >= 0, y0 + dy*w >= 0, z0 + dz*w >= 0, n0_0 + dn0*w >= 0
        w_lo = Fraction(0, 1)
        w_hi = None
        for val0, slope in ((x0, dx), (y0, dy), (z0, dz), (n0_0, dn0)):
            if slope > 0:
                bound = -val0 / slope
                if bound > w_lo:
                    w_lo = bound
            elif slope < 0:
                bound = -val0 / slope
                if w_hi is None or bound < w_hi:
                    w_hi = bound
        assert w_lo <= w_hi
        exact_w = 2 * per_m[str(m)]["pair_counts_by_r"]["4"]
        assert w_lo < exact_w < w_hi

        # Verify both endpoints satisfy all 4 moment equations identically
        endpoints = {}
        for label, w_ep in (("w_min", w_lo), ("w_exact", Fraction(exact_w, 1)), ("w_max", w_hi)):
            x_ep = x0 + dx * w_ep
            y_ep = y0 + dy * w_ep
            z_ep = z0 + dz * w_ep
            n0_ep = n0_0 + dn0 * w_ep
            assert x_ep >= 0 and y_ep >= 0 and z_ep >= 0 and w_ep >= 0 and n0_ep >= 0
            assert 2 + x_ep + y_ep + z_ep + w_ep + n0_ep == tau
            assert 2 + x_ep / 4 + y_ep / 16 + z_ep / 64 + w_ep / 256 == M2
            assert 2 + x_ep / 16 + y_ep / 256 + z_ep / 4096 + w_ep / 65536 == M4
            assert 2 + x_ep / 64 + y_ep / 4096 + z_ep / 262144 + w_ep / 16777216 == M6
            endpoints[label] = {
                "n_half": f"{(x_ep/2).numerator}/{(x_ep/2).denominator}",
                "n_quarter": f"{(y_ep/2).numerator}/{(y_ep/2).denominator}",
                "n_eighth": f"{(z_ep/2).numerator}/{(z_ep/2).denominator}",
                "n_sixteenth": f"{(w_ep/2).numerator}/{(w_ep/2).denominator}",
                "n_zero": f"{n0_ep.numerator}/{n0_ep.denominator}",
            }

        polytopes_1dof[str(m)] = {
            "dim": n,
            "slopes_wrt_w": {"dx": str(dx), "dy": str(dy), "dz": str(dz), "dn0": str(dn0)},
            "n16_min_exact": f"{(w_lo/2).numerator}/{(w_lo/2).denominator}",
            "n16_exact_stabilizer": exact_w // 2,
            "n16_max_exact": f"{(w_hi/2).numerator}/{(w_hi/2).denominator}",
            "endpoints": endpoints,
        }

    return {
        "pass": True,
        "m_range": "2..16",
        "all_m_ge_3_are_7_designs": True,
        "none_are_8_designs": True,
        "per_m": per_m,
        "polytopes_1dof_m8_m9": polytopes_1dof,
        "ms": (time.perf_counter_ns() - t0) // 1000000,
    }


def main():
    t_start = time.perf_counter_ns()
    receipt = {
        "mode": "zero_float_pure_stdlib",
        "checks": {
            "irreducibility_by_m": {},
        },
    }

    # Verify Theorem 1 explicitly across m = 2, 3, 4, 5, 6, 7
    for m in (2, 3, 4, 5, 6, 7):
        res_m = verify_m_irreducibility(m)
        receipt["checks"]["irreducibility_by_m"][str(m)] = res_m
        print(
            f"[PASS Thm 1 | m={m}, n={res_m['dim']:3d}] "
            f"det=2^{res_m['det_log2']:3d}, Sym^2_0 dim={res_m['sym2_0_dim']:4d}, "
            f"RM(2,{m}) dim={res_m['rm2_dim']:2d} -> {res_m['distinct_pair_chars']:4d} distinct chars, "
            f"AGL orbit={res_m['agl_ordered_pair_orbit']:5d}, B_H OK, "
            f"Cao norms={res_m['cao_norms_in_dm_2dm']} ({res_m['ms']} ms)"
        )

    # Verify Theorem 2 exact 7-design Vandermonde pair counts for BW_128
    res_128 = solve_bw128_7design_vandermonde()
    receipt["checks"]["bw128_7design_pair_counts"] = res_128
    print(
        f"[PASS Thm 2 | BW_128] tau={res_128['tau']:,}, "
        f"(n_1/2, n_1/4, n_1/8, n_0) = "
        f"({res_128['n_half']:,}, {res_128['n_quarter']:,}, {res_128['n_eighth']:,}, {res_128['n_zero']:,}) "
        f"({res_128['ms']} ms)"
    )

    # Verify Theorem 3 exact all-m closed-form pair counts & 7-design polytopes
    res_all = verify_all_m_pair_formula_and_polytopes()
    receipt["checks"]["all_m_pair_formula_and_polytopes"] = res_all
    print(
        f"[PASS Thm 3 | All m=2..16] Exact n_{{2^-r}} = 2^(2r^2+r)*[m choose 2r]_2 satisfies "
        f"all 4 7-design moments (M0,M2,M4,M6) for m=3..16 & 1-DOF polytopes verified for m=8,9 ({res_all['ms']} ms)"
    )
    for m_str in ("8", "9"):
        p = res_all["polytopes_1dof_m8_m9"][m_str]
        print(
            f"    m={m_str} (n={p['dim']}): 7-design polytope n_{{1/16}} in "
            f"[{p['n16_min_exact']}, {p['n16_max_exact']}] "
            f"(exact stabilizer: {p['n16_exact_stabilizer']:,})"
        )

    total_ms = (time.perf_counter_ns() - t_start) // 1000000
    receipt["total_ms"] = total_ms
    receipt["all_passed"] = True

    out_path = Path(__file__).resolve().parent / "verify_bw_tower_stdlib_receipt.json"
    with open(out_path, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\nALL ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {total_ms} ms! Saved {out_path.name}")


if __name__ == "__main__":
    main()
