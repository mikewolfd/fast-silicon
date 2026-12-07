#!/usr/bin/env python3
"""
H1 Zero-Dependency End-to-End Theorem 1 Verifier for E_8 Local Crystallization.

TRUST BASE: 100% Python standard library ONLY (`json`, `fractions`, `multiprocessing`,
`os`, `pathlib`, `time`). ZERO third-party packages (no mpmath, no numpy, no scipy, no sympy)
and ZERO floating-point arithmetic in any verification step!

All real-valued bounds (pi via Machin's alternating series, sqrt(6) via exact integer isqrt,
cos(2*pi*x) via exact symmetry reduction to [0, pi/2] + alternating Taylor bounds,
Popoviciu-Taylor Loewner error matrices, and 8x8 LDL^T positive-definiteness certification)
use exact arbitrary-precision signed-integer outward-rounded binary dyadic interval arithmetic
at 128-bit fractional precision (scale 2^128).

What this single script independently verifies end-to-end from first principles:
  1. Bourbaki E_8 simple roots, Cartan matrix even-unimodular check (|det A| = det(A A^T) = 1),
     highest root theta = (0,0,0,0,0,0,1,1), all 240 roots = Phi^+ U (-Phi^+), the 9 exact
     rational vertices of the fundamental alcove A = conv(0, v_1, ..., v_8) with exact
     Vol(A) = 1 / 696,729,600 = 1 / |W(E_8)|, covering radius R_cov(E_8) = max_i ||v_i||_2 = 1,
     and deep-hole norm-6 gap sqrt(6)/2 - 1 > 0.22474487 via 128-bit integer isqrt enclosure.
  2. Exact Fraction Gauss-Jordan RREF nullspace dimension proof that W(E_7) = <s_{a_1},...,s_{a_7}>-
     invariant symmetric 8x8 matrices M with M theta = 0 have rank 35 (dimension exactly 1),
     uniquely spanned by P_perp = I_8 - (1/2) theta theta^T.
  3. Exact Fraction first-principles simplex moments on A and 7-face F_0:
     G(E_8) = 929/12960, A_v/sqrt(2) = 1/30 (cross-checked via 7x7 Gram determinant),
     E_{F_0}[||y||^2] = 281/1296, s/sqrt(2) = 281/272160, pyramid identity
     8*G(E_8) = 2/5 + 168*(s/sqrt(2)), and facet Hessian H_v = (1/544320)*(4817 vv^T - 562 I_8).
  4. Exact multivariate polynomial proof over Q[k_1..k_8, u_1..u_8] of all five E_8
     spherical 2-, 4-, and 6-design identities + exact algebraic coefficient derivation
     yielding (12042, 1445, 1124/3, 57804, 1/3) in Q[pi, r, c].
  5. Exact Fraction 630-pair bilinear polarization verification over the 35-dim basis of
     Sym^2_0(R^8) proving sum_{Phi(E_8)} (Av)^T(I_8 - vv^T/2)(Av) = 48 tr(A^2) identically,
     yielding exact lattice strain coefficient c(E_8) = 223/40320 > 0.
  6. Rigorous pi enclosure via Machin's formula in exact Fractions (width < 10^-48),
     rounded outward to 128-bit dyadic interval [pi_lo, pi_hi], plus 128-bit analytic
     6-design ball bound on 0 < ||k||_2 <= r_0 = 11/20 certifying
     1 - (pi^2 / 3) r_0^2 > 0 and lambda_min(M(k)) >= 86,620.8986 * ||k||_2^2.
  7. Exact binary bisection replay of `e8_alcove_cert.json` in pure Fraction arithmetic:
     - Exact partition volume sum == 1 / 696,729,600 across all 5,510 leaves.
     - All 309 ball ('B') leaves satisfy ||q_j||_2^2 <= 121/400 in exact Fraction arithmetic.
     - All 215 unique vertices of the 5,201 Loewner ('L') leaves satisfy 0 <= q . v <= 1
       in exact Fraction arithmetic for every v in Phi^+(E_8).
     - All 46,809 symmetric 8x8 interval matrices [M(q_j) - E_bar(S) - 15000 I_8] pass
       128-bit outward-rounded LDL^T factorization with every pivot lower bound D_i.lo > 0.
  8. Deliberate negative control at alcove vertex v_8 (exact lambda_min(M(v_8)) = 52,664):
     confirms LDL^T accepts mu = 52,663 and rejects mu = 52,665.
"""

import json
import multiprocessing as mp_proc
import os
import time
from fractions import Fraction
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------------
# 128-bit Exact Integer Outward-Rounded Dyadic Interval Arithmetic
# ------------------------------------------------------------------
PREC = 128
SCALE = 1 << PREC
MASK = SCALE - 1


def iv_from_int(n):
    s = n << PREC
    return (s, s)


def iv_from_frac(f):
    """Exact outward enclosure of Fraction f as [lo / 2^PREC, hi / 2^PREC]."""
    num = f.numerator << PREC
    den = f.denominator
    lo = num // den
    hi = -((-num) // den)
    return (lo, hi)


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[1], a[1] - b[0])


def iv_neg(a):
    return (-a[1], -a[0])


def iv_mul_int(a, k):
    if k >= 0:
        return (a[0] * k, a[1] * k)
    return (a[1] * k, a[0] * k)


def iv_div_pos_int(a, k):
    """Exact outward division of interval a by positive integer k."""
    return (a[0] // k, -((-a[1]) // k))


def iv_mul_pos_frac(a, f):
    """Exact outward multiplication of interval a by positive Fraction f."""
    assert f > 0
    return iv_div_pos_int(iv_mul_int(a, f.numerator), f.denominator)


def iv_mul(a, b):
    a0, a1 = a
    b0, b1 = b
    p1 = a0 * b0
    p2 = a0 * b1
    p3 = a1 * b0
    p4 = a1 * b1
    lo = min(p1, p2, p3, p4) >> PREC
    hi = (max(p1, p2, p3, p4) + MASK) >> PREC
    return (lo, hi)


def iv_div_pos(a, b):
    """Exact outward division a / b assuming b[0] > 0."""
    a0, a1 = a
    b0, b1 = b
    if b0 <= 0:
        raise AssertionError(f"Non-positive interval divisor: [{b0}, {b1}]")
    lo = (a0 << PREC) // b1 if a0 >= 0 else (a0 << PREC) // b0
    hi = -((-(a1 << PREC)) // b0) if a1 >= 0 else -((-(a1 << PREC)) // b1)
    return (lo, hi)


def exact_isqrt(n):
    """Exact floor integer square root via pure-integer Newton iteration (zero floats)."""
    if n < 0:
        raise ValueError("exact_isqrt requires non-negative integer")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            break
        x = y
    assert x * x <= n < (x + 1) * (x + 1), f"isqrt postcondition failed for {n}"
    return x


def iv_sqrt_int_lo(n):
    """Exact 128-bit dyadic integer lower bound floor(sqrt(n) * 2^PREC)."""
    return exact_isqrt(n << (2 * PREC))


def iv_sqrt_int(n):
    """Tightest outward-rounded 128-bit dyadic enclosure [lo, hi] of sqrt(n) for integer n >= 0."""
    scaled = n << (2 * PREC)
    lo = exact_isqrt(scaled)
    hi = lo if lo * lo == scaled else lo + 1
    assert lo * lo <= scaled <= hi * hi
    return (lo, hi)


def format_dyadic_decimal(val_int, digits=12, round_up=False):
    """Format val_int / 2^PREC as a decimal string using pure integer arithmetic."""
    neg = val_int < 0
    v = -val_int if neg else val_int
    pow10 = 10 ** digits
    scaled_num = v * pow10
    if round_up:
        # Round away from -infinity (for upper bounds) or toward -infinity (for lower bounds)
        if not neg:
            q = (scaled_num + MASK) >> PREC
        else:
            q = scaled_num >> PREC
    else:
        if not neg:
            q = scaled_num >> PREC
        else:
            q = (scaled_num + MASK) >> PREC
    int_part, frac_part = divmod(q, pow10)
    sign_str = "-" if (neg and (int_part != 0 or frac_part != 0)) else ""
    return f"{sign_str}{int_part}.{frac_part:0{digits}d}"


# ------------------------------------------------------------------
# Rigorous Pi (Machin's Formula) and Cos(2*pi*x) in Pure Stdlib
# ------------------------------------------------------------------
def compute_pi_bounds_exact():
    """
    Rigorous rational bracket [pi_lo, pi_hi] via Machin's formula:
      pi / 4 = 4 * atan(1/5) - atan(1/239).
    By the alternating series remainder theorem for atan(1/q) = sum (-1)^k / ((2k+1) q^(2k+1)):
      sum_{k=0}^{2m-1} < atan(1/q) < sum_{k=0}^{2m}.
    """
    def atan_inv_q_bounds(q, m_pairs):
        lo = Fraction(0)
        q2 = q * q
        q_pow = q
        for k in range(2 * m_pairs):
            term = Fraction(1, (2 * k + 1) * q_pow)
            if k % 2 == 0:
                lo += term
            else:
                lo -= term
            q_pow *= q2
        # Add the next positive term k = 2*m_pairs for strict upper bound
        hi = lo + Fraction(1, (4 * m_pairs + 1) * q_pow)
        assert lo < hi
        return lo, hi

    a5_lo, a5_hi = atan_inv_q_bounds(5, 35)       # width < 10^-51
    a239_lo, a239_hi = atan_inv_q_bounds(239, 12) # width < 10^-60
    pi_lo_f = 16 * a5_lo - 4 * a239_hi
    pi_hi_f = 16 * a5_hi - 4 * a239_lo
    assert pi_lo_f < pi_hi_f
    assert pi_hi_f - pi_lo_f < Fraction(1, 10 ** 48)
    # Cross-check leading 35 decimal digits of pi
    pi_iv = (iv_from_frac(pi_lo_f)[0], iv_from_frac(pi_hi_f)[1])
    s_lo = format_dyadic_decimal(pi_iv[0], digits=37, round_up=False)
    s_hi = format_dyadic_decimal(pi_iv[1], digits=37, round_up=True)
    assert s_lo.startswith("3.14159265358979323846264338327950288")
    assert s_hi.startswith("3.14159265358979323846264338327950288")
    return pi_iv


def cos_2pi_frac_iv(x_frac, pi_iv, two_pi_iv):
    """
    Rigorous outward-rounded 128-bit dyadic enclosure of cos(2*pi*x) for exact Fraction x in [0, 1].
    Steps:
      1. Exact rational symmetry reduction to y in [0, 1/4] with sign in {+1, -1}.
      2. Compute u_iv enclosing 2*pi*y and verify 0 <= u_lo <= u_hi < pi/2.
      3. Since cos is strictly decreasing on [0, pi/2], cos(u_hi) <= cos(2*pi*y) <= cos(u_lo).
      4. On [0, pi/2], the integral Taylor remainder (-1)^M / (2M-1)! int_0^u (u-t)^(2M-1) cos(t) dt
         has exact sign (-1)^M (because cos(t) >= 0 on [0, pi/2]).
         Hence M = 22 (terms k=0..21) gives a strict LOWER bound at u_hi, and
         M = 23 (terms k=0..22) gives a strict UPPER bound at u_lo.
    """
    if x_frac == 0 or x_frac == 1:
        return (SCALE, SCALE)
    half = Fraction(1, 2)
    quarter = Fraction(1, 4)
    if x_frac == half:
        return (-SCALE, -SCALE)
    if x_frac == quarter or x_frac == Fraction(3, 4):
        return (0, 0)

    x = x_frac
    if x > half:
        x = Fraction(1) - x
    if x > quarter:
        sign = -1
        y = half - x
    else:
        sign = 1
        y = x

    u_iv = iv_mul(two_pi_iv, iv_from_frac(y))
    u_lo, u_hi = u_iv
    # Certify strictly inside (0, pi/2)
    assert u_lo > 0 and (u_hi << 1) < pi_iv[0], f"Reduced angle escaped (0, pi/2): {y}"

    def cos_poly_point(u_int, n_terms):
        # Evaluate sum_{k=0}^{n_terms-1} (-1)^k u^(2k) / (2k)! at exact dyadic point u = u_int / 2^PREC
        u_pt = (u_int, u_int)
        u2 = iv_mul(u_pt, u_pt)
        acc = (SCALE, SCALE)
        term = (SCALE, SCALE)
        for k in range(1, n_terms):
            term = iv_div_pos_int(iv_mul(term, u2), (2 * k - 1) * (2 * k))
            if k % 2 == 1:
                acc = iv_sub(acc, term)
            else:
                acc = iv_add(acc, term)
        return acc

    # Lower bound from u_hi with even n_terms = 22 (last term k=21 negative)
    lo_iv = cos_poly_point(u_hi, 22)
    # Upper bound from u_lo with odd n_terms = 23 (last term k=22 positive)
    hi_iv = cos_poly_point(u_lo, 23)
    c_lo = max(-SCALE, lo_iv[0])
    c_hi = min(SCALE, hi_iv[1])
    assert c_lo <= c_hi
    if sign == -1:
        return (-c_hi, -c_lo)
    return (c_lo, c_hi)


# ------------------------------------------------------------------
# Pure Exact Fraction Linear Algebra & End-to-End Symbolic Proofs
# ------------------------------------------------------------------
def mat_inv_det_frac(M):
    n = len(M)
    A = [
        [Fraction(M[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0) for j in range(n)]
        for i in range(n)
    ]
    det = Fraction(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("Singular matrix")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        det *= pv
        inv_pv = Fraction(1) / pv
        A[col] = [x * inv_pv for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [A[r][c] - fac * A[col][c] for c in range(2 * n)]
    return [row[n:] for row in A], det


def dot_frac(u, v):
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def build_exact_e8_fraction():
    """
    Stage 1: Exact Bourbaki E_8 simple roots, Cartan even-unimodular check,
    highest root theta = (0,0,0,0,0,0,1,1), 240 roots = Phi^+ U (-Phi^+),
    alcove A = conv(0, v_1, ..., v_8) with Vol(A) = 1 / |W(E_8)|,
    covering radius R_cov(E_8) = max_i ||v_i||_2 = 1, and deep-hole norm-6 gap
    sqrt(6)/2 - 1 > 0.22474487 certified via 128-bit integer square-root enclosure.
    """
    half = Fraction(1, 2)
    A = [
        [half, -half, -half, -half, -half, -half, -half, half],
        [Fraction(1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(1), Fraction(0)],
    ]
    A_inv, det_A = mat_inv_det_frac(A)
    assert abs(det_A) == 1, f"E_8 basis not unimodular: det={det_A}"

    # Cartan matrix C = A * A^T: verify even unimodular (det = 1, C_ii = 2, all C_ij integers)
    Cartan = [[dot_frac(A[i], A[j]) for j in range(8)] for i in range(8)]
    _, det_C = mat_inv_det_frac(Cartan)
    assert det_C == 1, f"E_8 Cartan det != 1: {det_C}"
    for i in range(8):
        assert Cartan[i][i] == 2, f"Non-even diagonal Cartan[{i}][{i}]={Cartan[i][i]}"
        for j in range(8):
            assert Cartan[i][j].denominator == 1, f"Non-integer Cartan[{i}][{j}]={Cartan[i][j]}"

    # Fundamental weights Omega = (A^{-1})^T satisfying A * Omega^T = I_8
    Omega = [[A_inv[r][i] for r in range(8)] for i in range(8)]
    for i in range(8):
        for j in range(8):
            assert dot_frac(A[i], Omega[j]) == (Fraction(1) if i == j else Fraction(0))

    marks = [2, 3, 4, 6, 5, 4, 3, 2]
    theta = tuple(sum((marks[i] * A[i][c] for i in range(8)), Fraction(0)) for c in range(8))
    assert theta == (
        Fraction(0), Fraction(0), Fraction(0), Fraction(0),
        Fraction(0), Fraction(0), Fraction(1), Fraction(1),
    ), f"Unexpected highest root theta={theta}"
    assert dot_frac(theta, theta) == 2

    V_nz = [[Omega[i][c] / marks[i] for c in range(8)] for i in range(8)]
    _, det_V = mat_inv_det_frac(V_nz)
    W_E8_order = 696729600
    vol_alcove = abs(det_V) / 40320
    assert vol_alcove == Fraction(1, W_E8_order), f"Bad alcove volume: {vol_alcove}"
    V_root = [tuple([Fraction(0)] * 8)] + [tuple(row) for row in V_nz]

    # Covering radius R_cov(E_8) = max_i ||v_i||_2 = 1 (attained uniquely at deep hole v_1)
    alcove_n2 = [dot_frac(v, v) for v in V_root]
    max_alcove_n2 = max(alcove_n2)
    assert max_alcove_n2 == Fraction(1), f"Bad covering radius^2: {max_alcove_n2}"
    assert alcove_n2[1] == Fraction(1)
    assert all(alcove_n2[i] < Fraction(1) for i in range(9) if i != 1)

    # Deep-hole norm-6 hyperplane separation gap: sqrt(6)/2 - 1 > 0.22474487 via 128-bit isqrt
    sqrt6_lo = iv_sqrt_int_lo(6)
    sqrt6_iv = iv_sqrt_int(6)
    assert sqrt6_iv[0] == sqrt6_lo
    gap_norm6_iv = iv_sub(iv_div_pos_int(sqrt6_iv, 2), (SCALE, SCALE))
    assert gap_norm6_iv[0] * (10 ** 8) > 22474487 * SCALE, (
        f"Norm-6 gap too small: {format_dyadic_decimal(gap_norm6_iv[0], 12)}"
    )

    all_roots = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [Fraction(0)] * 8
                    v[i] = Fraction(si)
                    v[j] = Fraction(sj)
                    all_roots.append(tuple(v))
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            all_roots.append(tuple(half if ((mask >> i) & 1) == 0 else -half for i in range(8)))
    assert len(all_roots) == 240
    pos_roots = []
    neg_roots = []
    for r in all_roots:
        assert dot_frac(r, r) == 2
        coeffs = [sum((r[k] * A_inv[k][j] for k in range(8)), Fraction(0)) for j in range(8)]
        assert all(c.denominator == 1 for c in coeffs), "Root not in simple root Z-span"
        if all(c >= 0 for c in coeffs):
            assert all(coeffs[j] <= marks[j] for j in range(8)), "Root exceeded highest root marks"
            pos_roots.append(r)
        else:
            assert all(c <= 0 for c in coeffs), "Root has mixed signs in simple root basis"
            neg_roots.append(r)
    assert len(pos_roots) == 120 and len(neg_roots) == 120
    assert theta in pos_roots
    for r in pos_roots:
        for vi in V_root:
            d = dot_frac(r, vi)
            assert Fraction(0) <= d <= Fraction(1), f"Positive root escaped [0,1] on alcove: {d}"
    return A, theta, V_root, pos_roots, vol_alcove, gap_norm6_iv


def rref_nullspace_frac(rows, ncols):
    """Exact Fraction Gauss-Jordan RREF; returns (rank, pivot_cols, nullspace_basis)."""
    mat = [list(r) for r in rows]
    nrows = len(mat)
    pivot_cols = []
    r = 0
    for c in range(ncols):
        if r >= nrows:
            break
        piv = None
        for i in range(r, nrows):
            if mat[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        inv_pv = Fraction(1) / mat[r][c]
        row_r = [x * inv_pv for x in mat[r]]
        mat[r] = row_r
        for i in range(nrows):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                row_i = mat[i]
                mat[i] = [row_i[j] - fac * row_r[j] for j in range(ncols)]
        pivot_cols.append(c)
        r += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(ncols) if c not in pivot_set]
    null_basis = []
    for fc in free_cols:
        vec = [Fraction(0)] * ncols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = -mat[row_idx][fc]
        # Independently certify A * vec == 0 on every original equation
        for orig_row in rows:
            assert dot_frac(orig_row, vec) == 0
        null_basis.append(vec)
    return len(pivot_cols), pivot_cols, null_basis


def verify_we7_invariant_subspace(A, theta):
    """
    Stage 2: Exact Fraction Gauss-Jordan proof that W(E_7) = <s_{alpha_1}, ..., s_{alpha_7}>-
    invariant symmetric 8x8 matrices M satisfying M * theta = 0 form a 1-dimensional space
    uniquely spanned by P_perp = I_8 - (1/2) theta theta^T.
    """
    stab_indices = [i for i in range(8) if dot_frac(A[i], theta) == 0]
    assert stab_indices == [0, 1, 2, 3, 4, 5, 6], f"Unexpected W(E_7) simple root indices: {stab_indices}"
    stab_simple = [A[i] for i in stab_indices]

    pairs = [(i, j) for i in range(8) for j in range(i, 8)]
    assert len(pairs) == 36
    pair_idx = {}
    for idx, (i, j) in enumerate(pairs):
        pair_idx[(i, j)] = idx
        pair_idx[(j, i)] = idx

    eqs = []
    # Linear constraints: M * theta = 0 (8 equations)
    for i in range(8):
        row = [Fraction(0)] * 36
        for j in range(8):
            if theta[j] != 0:
                row[pair_idx[(i, j)]] += theta[j]
        if any(x != 0 for x in row):
            eqs.append(row)

    # Linear constraints: R_alpha * M * R_alpha - M = 0 for each alpha in {alpha_1, ..., alpha_7}
    reflections = []
    for alpha in stab_simple:
        R = [
            [Fraction(1 if i == j else 0) - alpha[i] * alpha[j] for j in range(8)]
            for i in range(8)
        ]
        # Verify R is an orthogonal reflection fixing theta
        for i in range(8):
            assert dot_frac(R[i], theta) == theta[i]
            for j in range(8):
                assert R[i][j] == R[j][i]
                assert sum((R[i][k] * R[k][j] for k in range(8)), Fraction(0)) == (
                    Fraction(1) if i == j else Fraction(0)
                )
        reflections.append(R)
        for i in range(8):
            Ri = R[i]
            nz_p = [p for p in range(8) if Ri[p] != 0]
            for j in range(i, 8):
                Rj = R[j]
                nz_q = [q for q in range(8) if Rj[q] != 0]
                row = [Fraction(0)] * 36
                for p in nz_p:
                    rip = Ri[p]
                    for q in nz_q:
                        row[pair_idx[(p, q)]] += rip * Rj[q]
                row[pair_idx[(i, j)]] -= Fraction(1)
                if any(x != 0 for x in row):
                    eqs.append(row)

    rank, _, null_basis = rref_nullspace_frac(eqs, 36)
    assert rank == 35, f"Expected rank 35, got {rank}"
    assert len(null_basis) == 1, f"Expected 1D nullspace, got dim={len(null_basis)}"

    v_null = null_basis[0]
    M_basis = [[v_null[pair_idx[(i, j)]] for j in range(8)] for i in range(8)]
    P_perp = [
        [Fraction(1 if i == j else 0) - theta[i] * theta[j] / 2 for j in range(8)]
        for i in range(8)
    ]
    assert P_perp[0][0] == Fraction(1) and M_basis[0][0] != 0
    scale = M_basis[0][0] / P_perp[0][0]
    for i in range(8):
        for j in range(8):
            assert M_basis[i][j] == scale * P_perp[i][j], (
                f"Nullspace basis mismatch at ({i},{j}): {M_basis[i][j]} != {scale * P_perp[i][j]}"
            )
    # Direct verification on P_perp itself
    assert sum((P_perp[i][i] for i in range(8)), Fraction(0)) == Fraction(7)
    for i in range(8):
        assert dot_frac(P_perp[i], theta) == 0
    for R in reflections:
        for i in range(8):
            for j in range(8):
                val = sum(
                    (R[i][p] * P_perp[p][q] * R[q][j] for p in range(8) for q in range(8)),
                    Fraction(0),
                )
                assert val == P_perp[i][j]
    return rank, len(null_basis), len(eqs)


def verify_alcove_moments_and_hessian(V_root, theta, vol_alcove):
    """
    Stage 3: Exact Fraction first-principles simplex moments from alcove A and 7-face F_0:
      - G(E_8) = 929/12960
      - A_v / sqrt(2) = 1/30 (cross-checked by both alcove-pyramid height and 7x7 Gram determinant)
      - E_{F_0}[||y||^2] = 281/1296
      - s / sqrt(2) = 281/272160
      - Pyramid identity: 8 * G(E_8) = 2/5 + 168 * (s / sqrt(2))
      - Facet Hessian: H_v = (1/544320) * (4817 vv^T - 562 I_8)
    """
    W_E8_order = 696729600
    W_E7_order = W_E8_order // 240
    assert W_E7_order == 2903040

    # 8-simplex A = conv(v_0, ..., v_8): E_A[||x||^2] = (sum ||v_i||^2 + ||sum v_i||^2) / (9*10)
    sum_v2 = sum((dot_frac(p, p) for p in V_root), Fraction(0))
    sum_v = tuple(sum((p[c] for p in V_root), Fraction(0)) for c in range(8))
    E_x2 = (sum_v2 + dot_frac(sum_v, sum_v)) / 90
    G_E8 = E_x2 / 8
    assert G_E8 == Fraction(929, 12960), f"Unexpected G(E_8)={G_E8}"

    # 7-face F_0 = conv(v_1, ..., v_8) lies on hyperplane x . theta = 1
    F0_verts = V_root[1:]
    for v in F0_verts:
        assert dot_frac(v, theta) == Fraction(1)

    # Height h = 1/||theta|| = 1/sqrt(2), Vol(A) = (1/8) * h * Area(F_0), Area(F_theta) = |W(E_7)| * Area(F_0)
    # => A_v / ||v|| = (8 * |W(E_8)| * Vol(A)) / 240 = 1/30
    A_v_over_sqrt2 = Fraction(8 * W_E8_order, 240) * vol_alcove
    assert A_v_over_sqrt2 == Fraction(1, 30), f"Unexpected A_v/sqrt(2)={A_v_over_sqrt2}"

    # Independent Gram-determinant check of Area(F_0)^2 = det(B B^T) / (7!)^2
    edges = [tuple(F0_verts[k][c] - F0_verts[0][c] for c in range(8)) for k in range(1, 8)]
    gram_F0 = [[dot_frac(edges[a], edges[b]) for b in range(7)] for a in range(7)]
    _, det_gram_F0 = mat_inv_det_frac(gram_F0)
    fact7 = 5040
    # (A_v / sqrt(2))^2 == |W(E_7)|^2 * det(gram_F0) / (2 * (7!)^2)
    area_over_sqrt2_sq = Fraction(W_E7_order * W_E7_order, 2 * fact7 * fact7) * det_gram_F0
    assert area_over_sqrt2_sq == A_v_over_sqrt2 * A_v_over_sqrt2, (
        f"Gram-determinant cross-check failed: {area_over_sqrt2_sq} != {A_v_over_sqrt2 ** 2}"
    )

    # Transverse second moment on 7-simplex F_0: y_i = v_i - theta/2 (all perp theta)
    mid_theta = tuple(c / 2 for c in theta)
    Y_F0 = [tuple(v[c] - mid_theta[c] for c in range(8)) for v in F0_verts]
    for y in Y_F0:
        assert dot_frac(y, theta) == 0
    sum_y2 = sum((dot_frac(y, y) for y in Y_F0), Fraction(0))
    sum_y = tuple(sum((y[c] for y in Y_F0), Fraction(0)) for c in range(8))
    E_y2_F0 = (sum_y2 + dot_frac(sum_y, sum_y)) / 72
    assert E_y2_F0 == Fraction(281, 1296), f"Unexpected E_F0[||y||^2]={E_y2_F0}"

    # By Stage 2 (W(E_7)-invariance), S_theta = s * P_perp => tr(S_theta) = 7*s = A_theta * E_F0[||y||^2]
    s_over_sqrt2 = A_v_over_sqrt2 * E_y2_F0 / 7
    assert s_over_sqrt2 == Fraction(281, 272160), f"Unexpected s/sqrt(2)={s_over_sqrt2}"

    # Pyramid second-moment identity cross-check: 8 * G(E_8) = 2/5 + 168 * (s / sqrt(2))
    assert 8 * G_E8 == Fraction(2, 5) + 168 * s_over_sqrt2

    # Facet Hessian H_v = (1/||v||)*((A_v/4) vv^T - S_v) = (A_v/(4*sqrt(2)) + s/(2*sqrt(2))) vv^T - (s/sqrt(2)) I_8
    c_vv = A_v_over_sqrt2 / 4 + s_over_sqrt2 / 2
    c_I = s_over_sqrt2
    assert c_vv == Fraction(4817, 544320), f"Unexpected c_vv={c_vv}"
    assert c_I == Fraction(562, 544320), f"Unexpected c_I={c_I}"
    # Verify exact Loewner PSD splitting constants: 4817 vv^T - 562 I_8 = 4536 vv^T - 562 (I_8 - vv^T/2)
    assert c_vv * 544320 - (c_I * 544320) / 2 == Fraction(4536)
    assert (c_I * 544320) / 2 == Fraction(281)
    return G_E8, A_v_over_sqrt2, E_y2_F0, s_over_sqrt2, c_vv, c_I


def verify_spherical_design_and_ball_algebra(pos_roots, a_vv, a_I):
    """
    Stage 4: Exact multivariate polynomial verification over Q[k_1..k_8, u_1..u_8]
    (sparse exponent dicts with exact Fraction) of all five 2-, 4-, and 6-design identities,
    plus exact algebraic derivation in Q[pi, r, c] of the analytic-ball polynomial coefficients
    (12042, 1445, 1124/3, 57804, 1/3).
    """
    def add_poly(acc, poly_dict, scale=Fraction(1)):
        for mon, coeff in poly_dict.items():
            acc[mon] = acc.get(mon, Fraction(0)) + coeff * scale

    def mul_poly(p1, p2):
        res = {}
        add_int = int.__add__
        for m1, c1 in p1.items():
            for m2, c2 in p2.items():
                m = tuple(map(add_int, m1, m2))
                res[m] = res.get(m, Fraction(0)) + c1 * c2
        return {m: c for m, c in res.items() if c != 0}

    def lin_poly(vec, offset):
        d = {}
        for idx, fv in enumerate(vec):
            if fv != 0:
                m = [0] * 16
                m[offset + idx] = 1
                d[tuple(m)] = fv
        return d

    def check_poly_eq(lhs, rhs, name):
        diff = dict(lhs)
        add_poly(diff, rhs, Fraction(-1))
        diff = {m: c for m, c in diff.items() if c != 0}
        assert len(diff) == 0, f"Polynomial identity {name} FAILED ({len(diff)} nonzero terms)"

    p_k2 = {}
    p_u2 = {}
    p_ku = {}
    for idx in range(8):
        mk = [0] * 16; mk[idx] = 2; p_k2[tuple(mk)] = Fraction(1)
        mu = [0] * 16; mu[8 + idx] = 2; p_u2[tuple(mu)] = Fraction(1)
        mku = [0] * 16; mku[idx] = 1; mku[8 + idx] = 1; p_ku[tuple(mku)] = Fraction(1)

    p_k4 = mul_poly(p_k2, p_k2)
    p_k6 = mul_poly(p_k4, p_k2)
    p_k2u2 = mul_poly(p_k2, p_u2)
    p_ku2 = mul_poly(p_ku, p_ku)

    sum_k2 = {}
    sum_k4 = {}
    sum_k6 = {}
    sum_k2u2 = {}
    sum_k4u2 = {}
    for r in pos_roots:
        lk = lin_poly(r, 0)
        lu = lin_poly(r, 8)
        lk2 = mul_poly(lk, lk)
        lu2 = mul_poly(lu, lu)
        lk4 = mul_poly(lk2, lk2)
        lk6 = mul_poly(lk4, lk2)
        add_poly(sum_k2, lk2)
        add_poly(sum_k4, lk4)
        add_poly(sum_k6, lk6)
        add_poly(sum_k2u2, mul_poly(lk2, lu2))
        add_poly(sum_k4u2, mul_poly(lk4, lu2))

    d_k2 = Fraction(30)
    d_k4 = Fraction(18)
    d_k6 = Fraction(15)
    d_k2u2_a, d_k2u2_b = Fraction(6), Fraction(12)
    d_k4u2_a, d_k4u2_b = Fraction(3), Fraction(12)

    rhs_k2 = {m: c * d_k2 for m, c in p_k2.items()}
    rhs_k4 = {m: c * d_k4 for m, c in p_k4.items()}
    rhs_k6 = {m: c * d_k6 for m, c in p_k6.items()}

    rhs_k2u2 = {}
    add_poly(rhs_k2u2, p_k2u2, d_k2u2_a)
    add_poly(rhs_k2u2, p_ku2, d_k2u2_b)

    rhs_k4u2 = {}
    add_poly(rhs_k4u2, mul_poly(p_k4, p_u2), d_k4u2_a)
    add_poly(rhs_k4u2, mul_poly(p_k2, p_ku2), d_k4u2_b)

    identities = [
        ("sum_{Phi^+} (k.v)^2 == 30 ||k||^2", sum_k2, rhs_k2),
        ("sum_{Phi^+} (k.v)^4 == 18 ||k||^4", sum_k4, rhs_k4),
        ("sum_{Phi^+} (k.v)^6 == 15 ||k||^6", sum_k6, rhs_k6),
        ("sum_{Phi^+} (k.v)^2 (u.v)^2 == 6(||k||^2||u||^2 + 2(k.u)^2)", sum_k2u2, rhs_k2u2),
        ("sum_{Phi^+} (k.v)^4 (u.v)^2 == 3||k||^2(||k||^2||u||^2 + 4(k.u)^2)", sum_k4u2, rhs_k4u2),
    ]
    for name, lhs, rhs in identities:
        check_poly_eq(lhs, rhs, name)

    # Exact algebraic derivation of the 6-design analytic ball lower bound in Q[pi, r, c]
    # Monomial key = (deg_pi, deg_r, deg_c).
    # From R(x) = x^2/2 - (1 - cos x) satisfying x^4/24 - x^6/720 <= R(x) <= x^4/24 with x_v = 2*pi*(k.v):
    #   quad: +(2*pi)^2/2 * r^2 * [a_vv*(d_k2u2_a + d_k2u2_b*c^2) - a_I*d_k2]
    #   quar: -(2*pi)^4/24 * r^4 * [a_vv*(d_k4u2_a + d_k4u2_b*c^2) - a_I*d_k4]
    #   sext: -(2*pi)^6/720 * r^6 * [a_I*d_k6]
    lb_poly = {}
    add_poly(lb_poly, {
        (2, 2, 0): Fraction(2) * (a_vv * d_k2u2_a - a_I * d_k2),
        (2, 2, 2): Fraction(2) * (a_vv * d_k2u2_b),
    })
    add_poly(lb_poly, {
        (4, 4, 0): -Fraction(2, 3) * (a_vv * d_k4u2_a - a_I * d_k4),
        (4, 4, 2): -Fraction(2, 3) * (a_vv * d_k4u2_b),
    })
    add_poly(lb_poly, {
        (6, 6, 0): -Fraction(4, 45) * (a_I * d_k6),
    })

    # Extract and verify exact closed-form coefficients inside 2*pi^2*r^2 * [...]
    coeff_c0 = lb_poly[(2, 2, 0)] / 2
    coeff_c0_r2 = -lb_poly[(4, 4, 0)] / 2
    coeff_c0_r4 = -lb_poly[(6, 6, 0)] / 2
    coeff_c2 = lb_poly[(2, 2, 2)] / 2
    coeff_c2_decay = (-lb_poly[(4, 4, 2)] / 2) / coeff_c2

    assert coeff_c0 == Fraction(12042), f"Bad c0: {coeff_c0}"
    assert coeff_c0_r2 == Fraction(1445), f"Bad c0_r2: {coeff_c0_r2}"
    assert coeff_c0_r4 == Fraction(1124, 3), f"Bad c0_r4: {coeff_c0_r4}"
    assert coeff_c2 == Fraction(57804), f"Bad c2: {coeff_c2}"
    assert coeff_c2_decay == Fraction(1, 3), f"Bad c2_decay: {coeff_c2_decay}"

    # Verify full polynomial equality against factored target expression in Q[pi, r, c]
    target_poly = {
        (2, 2, 0): Fraction(2) * coeff_c0,
        (4, 4, 0): -Fraction(2) * coeff_c0_r2,
        (6, 6, 0): -Fraction(2) * coeff_c0_r4,
        (2, 2, 2): Fraction(2) * coeff_c2,
        (4, 4, 2): -Fraction(2) * coeff_c2 * coeff_c2_decay,
    }
    check_poly_eq(lb_poly, target_poly, "6-design analytic ball lower bound in Q[pi, r, c]")

    return (
        [name for name, _, _ in identities],
        (coeff_c0, coeff_c0_r2, coeff_c0_r4, coeff_c2, coeff_c2_decay),
    )


def verify_sym2_0_polarization_and_strain(pos_roots, G_E8, s_over_sqrt2):
    """
    Stage 5: Exact Fraction 630-pair bilinear polarization verification over the 35-dim
    basis of Sym^2_0(R^8), proving:
      sum_{v in Phi(E_8)} (Av)^T (I_8 - (1/2) vv^T) (Av) == 48 * tr(A^2)
    identically for all traceless symmetric 8x8 matrices A, yielding exact
    lattice strain coefficient c(E_8) = (2/8)*G(E_8) - (2/8)*(s/sqrt(2))*48 = 223/40320.
    """
    sym_basis = []
    for i in range(7):
        E = [[Fraction(0)] * 8 for _ in range(8)]
        E[i][i] = Fraction(1)
        E[7][7] = Fraction(-1)
        sym_basis.append(E)
    for i in range(8):
        for j in range(i + 1, 8):
            E = [[Fraction(0)] * 8 for _ in range(8)]
            E[i][j] = Fraction(1)
            E[j][i] = Fraction(1)
            sym_basis.append(E)
    assert len(sym_basis) == 35

    # Verify every basis element is symmetric, traceless, and the 35 matrices are linearly independent
    for E in sym_basis:
        assert sum((E[i][i] for i in range(8)), Fraction(0)) == 0
        for i in range(8):
            for j in range(8):
                assert E[i][j] == E[j][i]

    tr_gram = [
        [
            sum((sym_basis[a][i][j] * sym_basis[b][j][i] for i in range(8) for j in range(8)), Fraction(0))
            for b in range(35)
        ]
        for a in range(35)
    ]
    _, det_tr_gram = mat_inv_det_frac(tr_gram)
    assert det_tr_gram != 0, "Sym^2_0(R^8) basis not linearly independent"

    # Precompute E_a * v and v^T E_a v across all 120 positive roots
    Av_list = []
    vAv_list = []
    for a in range(35):
        Ea = sym_basis[a]
        av_a = []
        vav_a = []
        for r in pos_roots:
            av = [sum((Ea[i][j] * r[j] for j in range(8)), Fraction(0)) for i in range(8)]
            vav = sum((r[i] * av[i] for i in range(8)), Fraction(0))
            av_a.append(av)
            vav_a.append(vav)
        Av_list.append(av_a)
        vAv_list.append(vav_a)

    # Check ALL 35*(35+1)/2 = 630 symmetric bilinear pairs (factor 2 accounts for Phi = Phi^+ U (-Phi^+))
    half = Fraction(1, 2)
    pairs_checked = 0
    for a in range(35):
        av_a = Av_list[a]
        vav_a = vAv_list[a]
        for b in range(a, 35):
            av_b = Av_list[b]
            vav_b = vAv_list[b]
            bilin = Fraction(0)
            for idx in range(120):
                dot_ab = sum((av_a[idx][i] * av_b[idx][i] for i in range(8)), Fraction(0))
                bilin += 2 * (dot_ab - half * vav_a[idx] * vav_b[idx])
            assert bilin == 48 * tr_gram[a][b], (
                f"Polarization mismatch at pair ({a},{b}): {bilin} != {48 * tr_gram[a][b]}"
            )
            pairs_checked += 1
    assert pairs_checked == 630

    pushforward = Fraction(2, 8) * G_E8
    facet_relax = Fraction(2, 8) * s_over_sqrt2 * 48
    coeff_strain = pushforward - facet_relax
    assert coeff_strain == Fraction(223, 40320), f"Unexpected c(E_8)={coeff_strain}"
    assert coeff_strain > 0
    return pairs_checked, pushforward, facet_relax, coeff_strain


# ------------------------------------------------------------------
# Outward-Rounded 128-bit Dyadic LDL^T Factorization (Zero Square Roots!)
# ------------------------------------------------------------------
def iv_ldlt_min_pivot(B):
    """
    Rigorous outward-rounded LDL^T factorization on lower-triangle symmetric 8x8 interval matrix B.
    If every diagonal pivot interval satisfies D[i][0] > 0, then EVERY real symmetric matrix
    B_true in B admits B_true = L D L^T with unit lower-triangular L and D_i > 0, hence B_true > 0.
    Returns min_{i=0..7} D[i][0] (exact 128-bit dyadic integer lower bound).
    """
    L = [[(0, 0)] * 8 for _ in range(8)]
    W = [[(0, 0)] * 8 for _ in range(8)]
    min_d_lo = None
    for i in range(8):
        d = B[i][i]
        for k in range(i):
            d = iv_sub(d, iv_mul(L[i][k], W[i][k]))
        if d[0] <= 0:
            raise AssertionError(
                f"Interval LDL^T failed at pivot i={i}: D_i = "
                f"[{format_dyadic_decimal(d[0], 6)}, {format_dyadic_decimal(d[1], 6, True)}]"
            )
        if min_d_lo is None or d[0] < min_d_lo:
            min_d_lo = d[0]
        for r in range(i + 1, 8):
            w = B[r][i]
            for k in range(i):
                w = iv_sub(w, iv_mul(L[r][k], W[i][k]))
            W[r][i] = w
            L[r][i] = iv_div_pos(w, d)
    return min_d_lo


# ------------------------------------------------------------------
# Parallel Worker State & Routines
# ------------------------------------------------------------------
_POS_ROOTS = None
_VV_SPARSE = None  # per root v: list of (r, c, exact_quarter_int) since r[i]*r[j] in {-1, -1/4, 1/4, 1}!
_PI_IV = None
_TWO_PI_IV = None
_FOUR_PI2_IV = None
_MU_LOEW_IV = None
_VERTEX_DOTS = None
_VERTEX_M_IV = None


def _build_vv_sparse_quarters(pos_roots):
    """Every root entry is in {0, +-1/2, +-1}, so 4 * r[i] * r[j] is ALWAYS an exact integer in {-4, -1, 1, 4}!"""
    sparse = []
    for r in pos_roots:
        entries = []
        for i in range(8):
            if r[i] == 0:
                continue
            for j in range(i + 1):
                if r[j] == 0:
                    continue
                q4 = 4 * r[i] * r[j]
                assert q4.denominator == 1
                entries.append((i, j, int(q4.numerator)))
        sparse.append(entries)
    return sparse


def _init_vertex_worker(pos_roots_pairs, pi_iv):
    global _POS_ROOTS, _VV_SPARSE, _PI_IV, _TWO_PI_IV
    _POS_ROOTS = [tuple(Fraction(n, d) for (n, d) in r) for r in pos_roots_pairs]
    _VV_SPARSE = _build_vv_sparse_quarters(_POS_ROOTS)
    _PI_IV = pi_iv
    _TWO_PI_IV = iv_mul_int(pi_iv, 2)


def _compute_vertex_batch(v_batch):
    one_iv = (SCALE, SCALE)
    out = []
    for vid, pt_pairs in v_batch:
        pt = tuple(Fraction(n, d) for (n, d) in pt_pairs)
        dots = []
        M_tri = [[(0, 0)] * (r + 1) for r in range(8)]
        w_sum = (0, 0)
        for v in range(120):
            xv = dot_frac(pt, _POS_ROOTS[v])
            if not (Fraction(0) <= xv <= Fraction(1)):
                raise AssertionError(f"Vertex {vid}: dot product out of [0,1]: {xv}")
            dots.append((xv.numerator, xv.denominator))
            if xv == 0 or xv == 1:
                continue
            cv_cos = cos_2pi_frac_iv(xv, _PI_IV, _TWO_PI_IV)
            wv = iv_sub(one_iv, cv_cos)
            w_sum = iv_add(w_sum, wv)
            # Contribution is 4817 * wv * (q4 / 4) = iv_div_pos_int(iv_mul_int(wv, 4817 * q4), 4)
            c4817_wv = iv_mul_int(wv, 4817)
            for (r, c, q4) in _VV_SPARSE[v]:
                # q4 in {-4, -1, 1, 4} -> if |q4| == 4, exact multiply by +-1; else exact / 4!
                if q4 == 4:
                    term = c4817_wv
                elif q4 == -4:
                    term = iv_neg(c4817_wv)
                elif q4 == 1:
                    term = iv_div_pos_int(c4817_wv, 4)
                else:  # q4 == -1
                    term = iv_div_pos_int(iv_neg(c4817_wv), 4)
                M_tri[r][c] = iv_add(M_tri[r][c], term)
        diag_sub = iv_mul_int(w_sum, 562)
        for i in range(8):
            M_tri[i][i] = iv_sub(M_tri[i][i], diag_sub)
        out.append((vid, dots, M_tri))
    return out


def _init_leaf_worker(pos_roots_pairs, pi_iv, mu_loew, vertex_dots, vertex_m_iv):
    global _POS_ROOTS, _VV_SPARSE, _PI_IV, _TWO_PI_IV, _FOUR_PI2_IV, _MU_LOEW_IV, _VERTEX_DOTS, _VERTEX_M_IV
    _POS_ROOTS = [tuple(Fraction(n, d) for (n, d) in r) for r in pos_roots_pairs]
    _VV_SPARSE = _build_vv_sparse_quarters(_POS_ROOTS)
    _PI_IV = pi_iv
    _TWO_PI_IV = iv_mul_int(pi_iv, 2)
    _FOUR_PI2_IV = iv_mul_int(iv_mul(pi_iv, pi_iv), 4)
    _MU_LOEW_IV = iv_from_int(mu_loew)
    _VERTEX_DOTS = [[Fraction(n, d) for (n, d) in ds] for ds in vertex_dots]
    _VERTEX_M_IV = vertex_m_iv


def _verify_leaf_batch(leaf_batch):
    half_frac = Fraction(1, 2)
    cos_cache = {}

    def get_cos(fr):
        res = cos_cache.get(fr)
        if res is None:
            res = cos_2pi_frac_iv(fr, _PI_IV, _TWO_PI_IV)
            cos_cache[fr] = res
        return res

    min_pivot_batch = None
    count = 0
    for _, vids in leaf_batch:
        E_tri = [[(0, 0)] * (r + 1) for r in range(8)]
        c_I_sum = (0, 0)

        for v in range(120):
            a = _VERTEX_DOTS[vids[0]][v]
            b = a
            for j in range(1, 9):
                val = _VERTEX_DOTS[vids[j]][v]
                if val < a:
                    a = val
                elif val > b:
                    b = val
            if a == b:
                continue
            delta2_over_8 = iv_from_frac((b - a) * (b - a) / 8)
            ca = get_cos(a)
            cb = get_cos(b)
            cmax_hi = max(ca[1], cb[1])
            if cmax_hi > 0:
                # Point upper bound Mp >= 4*pi^2 * max(0, max cos)
                mp_hi = iv_mul(_FOUR_PI2_IV, (cmax_hi, cmax_hi))[1]
                Mp = (mp_hi, mp_hi)
            else:
                Mp = (0, 0)
            if a <= half_frac <= b:
                cmin_lo = -SCALE
            else:
                cmin_lo = min(ca[0], cb[0])
            if cmin_lo < 0:
                mn_hi = iv_mul(_FOUR_PI2_IV, (-cmin_lo, -cmin_lo))[1]
                mn = (mn_hi, mn_hi)
            else:
                mn = (0, 0)

            # E_v = ((b-a)^2 / 8) * ( (4536*Mp - 281*mn) vv^T + 562*mn I_8 )
            coeff_vv = iv_mul(delta2_over_8, iv_sub(iv_mul_int(Mp, 4536), iv_mul_int(mn, 281)))
            c_I_sum = iv_add(c_I_sum, iv_mul(delta2_over_8, iv_mul_int(mn, 562)))
            for (r, c, q4) in _VV_SPARSE[v]:
                if q4 == 4:
                    term = coeff_vv
                elif q4 == -4:
                    term = iv_neg(coeff_vv)
                elif q4 == 1:
                    term = iv_div_pos_int(coeff_vv, 4)
                else:
                    term = iv_div_pos_int(iv_neg(coeff_vv), 4)
                E_tri[r][c] = iv_add(E_tri[r][c], term)

        for i in range(8):
            E_tri[i][i] = iv_add(E_tri[i][i], c_I_sum)

        for vid in vids:
            M_tri = _VERTEX_M_IV[vid]
            B = [[iv_sub(M_tri[r][c], E_tri[r][c]) for c in range(r + 1)] for r in range(8)]
            for i in range(8):
                B[i][i] = iv_sub(B[i][i], _MU_LOEW_IV)
            piv_min = iv_ldlt_min_pivot(B)
            if min_pivot_batch is None or piv_min < min_pivot_batch:
                min_pivot_batch = piv_min
        count += 1
    return count, min_pivot_batch


def run_negative_control_v8(V_root, pos_roots, pi_iv):
    """Verify LDL^T gate is non-vacuous at vertex v_8 (exact lambda_min(M(v_8)) = 52,664)."""
    v8 = V_root[8]
    two_pi_iv = iv_mul_int(pi_iv, 2)
    vv_sparse = _build_vv_sparse_quarters(pos_roots)
    one_iv = (SCALE, SCALE)
    M_v8 = [[(0, 0)] * (r + 1) for r in range(8)]
    w_sum = (0, 0)
    for v, r_vec in enumerate(pos_roots):
        xv = dot_frac(v8, r_vec)
        if xv == 0 or xv == 1:
            continue
        wv = iv_sub(one_iv, cos_2pi_frac_iv(xv, pi_iv, two_pi_iv))
        w_sum = iv_add(w_sum, wv)
        c4817_wv = iv_mul_int(wv, 4817)
        for (r, c, q4) in vv_sparse[v]:
            if q4 == 4:
                term = c4817_wv
            elif q4 == -4:
                term = iv_neg(c4817_wv)
            elif q4 == 1:
                term = iv_div_pos_int(c4817_wv, 4)
            else:
                term = iv_div_pos_int(iv_neg(c4817_wv), 4)
            M_v8[r][c] = iv_add(M_v8[r][c], term)
    diag_sub = iv_mul_int(w_sum, 562)
    for i in range(8):
        M_v8[i][i] = iv_sub(M_v8[i][i], diag_sub)

    def test_mu(mu_val):
        mu_iv = iv_from_int(mu_val)
        B = [[M_v8[r][c] for c in range(r + 1)] for r in range(8)]
        for i in range(8):
            B[i][i] = iv_sub(B[i][i], mu_iv)
        return iv_ldlt_min_pivot(B)

    piv_pass = test_mu(52663)
    assert piv_pass > 0
    rejected = False
    try:
        test_mu(52665)
    except AssertionError:
        rejected = True
    assert rejected, "NEGATIVE CONTROL FAILED: LDL^T accepted mu=52665 > 52664!"
    return piv_pass


def main():
    t0 = time.monotonic()
    print("=" * 78)
    print("H1 ZERO-DEPENDENCY END-TO-END THEOREM 1 VERIFIER (PURE STDLIB, ZERO FLOATS!)")
    print("=" * 78)

    cert_path = OUT_DIR / "e8_alcove_cert.json"
    cert = json.loads(cert_path.read_text())
    r0_frac = Fraction(cert["r0_num"], cert["r0_den"])
    r0_sq = r0_frac * r0_frac
    mu_loew = int(cert["mu_loew"])

    # Stage 1: Exact Bourbaki E_8, Cartan, highest root, covering radius, deep-hole norm-6 gap
    t_sym = time.monotonic()
    A, theta, V_root, pos_roots, vol_alcove, gap_norm6_iv = build_exact_e8_fraction()
    gap_norm6_lb_str = format_dyadic_decimal(gap_norm6_iv[0], 12, round_up=False)
    print(f"[PASS] Stage 1: E_8 even-unimodular Cartan (|det A|=det C=1), theta={[int(x) for x in theta]},")
    print(f"       240 roots = Phi^+ U (-Phi^+), Vol(A) = {vol_alcove}, R_cov(E_8) = 1,")
    print(f"       deep-hole norm-6 gap sqrt(6)/2 - 1 >= {gap_norm6_lb_str} > 0.22474487 (128-bit isqrt)")

    # Stage 2: Exact Fraction Gauss-Jordan nullspace proof for W(E_7)-invariant symmetric tensors
    we7_rank, we7_null_dim, we7_eq_count = verify_we7_invariant_subspace(A, theta)
    print(f"[PASS] Stage 2: W(E_7) Gauss-Jordan RREF ({we7_eq_count} eqs, 36 vars): rank = {we7_rank},")
    print(f"       nullspace dim = {we7_null_dim}, uniquely spanned by I_8 - (1/2) theta theta^T")

    # Stage 3: Exact Fraction first-principles alcove and 7-face moments + facet Hessian
    G_E8, A_v_over_sqrt2, E_y2_F0, s_over_sqrt2, c_vv, c_I = verify_alcove_moments_and_hessian(
        V_root, theta, vol_alcove
    )
    a_vv_int = c_vv * 544320
    a_I_int = c_I * 544320
    assert a_vv_int == Fraction(4817) and a_I_int == Fraction(562)
    print(f"[PASS] Stage 3: Exact alcove & 7-face moments: G(E_8) = {G_E8}, A_v/sqrt(2) = {A_v_over_sqrt2} (Gram-verified),")
    print(f"       E_{{F_0}}[||y||^2] = {E_y2_F0}, s/sqrt(2) = {s_over_sqrt2}, pyramid 8*G(E_8) == 2/5 + 168*(s/sqrt(2)),")
    print(f"       H_v = (1/544320) * ({int(a_vv_int)} vv^T - {int(a_I_int)} I_8)")

    # Stage 4: Exact multivariate polynomial proof of all five 2-, 4-, 6-design identities + ball algebra
    design_names, ball_coeffs = verify_spherical_design_and_ball_algebra(pos_roots, a_vv_int, a_I_int)
    coeff_c0, coeff_c0_r2, coeff_c0_r4, coeff_c2, coeff_c2_decay = ball_coeffs
    print(f"[PASS] Stage 4: Exact multivariate polynomial proof over Q[k_1..k_8, u_1..u_8] of all {len(design_names)} design identities;")
    print(f"       exact analytic-ball coeffs = ({coeff_c0}, {coeff_c0_r2}, {coeff_c0_r4}, {coeff_c2}, {coeff_c2_decay})")

    # Stage 5: Exact Fraction 630-pair bilinear polarization over 35-dim Sym^2_0(R^8) -> c(E_8) = 223/40320
    pairs_checked, pushforward, facet_relax, coeff_strain = verify_sym2_0_polarization_and_strain(
        pos_roots, G_E8, s_over_sqrt2
    )
    sym_elapsed = time.monotonic() - t_sym
    print(f"[PASS] Stage 5: Exact 630-pair bilinear polarization over 35-dim Sym^2_0(R^8) ({pairs_checked}/630 pairs):")
    print(f"       sum_{{Phi}} (Av)^T(I-vv^T/2)(Av) == 48 tr(A^2) => c(E_8) = {pushforward} - {facet_relax} = {coeff_strain} > 0 ({sym_elapsed:.2f}s)")

    # Stage 6: Rigorous Machin pi + 128-bit dyadic analytic 6-design ball on 0 < ||k||_2 <= r_0 = 11/20
    pi_iv = compute_pi_bounds_exact()
    print(f"[PASS] Stage 6a: Rigorous Machin pi interval (128-bit dyadic): width = {pi_iv[1] - pi_iv[0]} ULPs at 2^-128")

    pi2_iv = iv_mul(pi_iv, pi_iv)
    pi4_iv = iv_mul(pi2_iv, pi2_iv)
    r0_sq_iv = iv_from_frac(r0_sq)
    r0_4_iv = iv_from_frac(r0_sq * r0_sq)

    c2_iv = iv_sub((SCALE, SCALE), iv_mul_pos_frac(iv_mul(pi2_iv, r0_sq_iv), coeff_c2_decay))
    br_iv = iv_sub(
        iv_sub(iv_from_frac(coeff_c0), iv_mul_pos_frac(iv_mul(pi2_iv, r0_sq_iv), coeff_c0_r2)),
        iv_mul_pos_frac(iv_mul(pi4_iv, r0_4_iv), coeff_c0_r4),
    )
    ball_quad_floor = iv_mul(iv_mul_int(pi2_iv, 2), br_iv)
    assert c2_iv[0] > 0 and br_iv[0] > 0 and ball_quad_floor[0] > (mu_loew << PREC)
    print(f"[PASS] Stage 6b: 128-bit dyadic analytic 6-design ball (0 < ||k|| <= {r0_frac}):")
    print(f"       1 - (pi^2/3)*r_0^2       >= {format_dyadic_decimal(c2_iv[0], 12)} > 0")
    print(f"       lambda_min(M(k))/||k||^2 >= {format_dyadic_decimal(ball_quad_floor[0], 10)} > {mu_loew}")

    # Stage 7: Exact Fraction binary bisection replay
    ball_leaves = 0
    loewner_leaf_vids = []
    vertex_to_id = {}
    unique_vertices = []
    vol_sum = Fraction(0)
    max_depth = 0
    max_ball_norm2 = Fraction(0)

    def get_vid(pt):
        vid = vertex_to_id.get(pt)
        if vid is None:
            vid = len(unique_vertices)
            vertex_to_id[pt] = vid
            unique_vertices.append(pt)
        return vid

    def walk(node, S, vol, depth):
        nonlocal ball_leaves, vol_sum, max_depth, max_ball_norm2
        if depth > max_depth:
            max_depth = depth
        if len(node) == 1:
            tag = node[0]
            vol_sum += vol
            if tag == "B":
                for pt in S:
                    n2 = dot_frac(pt, pt)
                    assert n2 <= r0_sq, f"Ball leaf violated ||q||^2 <= {r0_sq}: {n2}"
                    if n2 > max_ball_norm2:
                        max_ball_norm2 = n2
                ball_leaves += 1
            elif tag == "L":
                vids = tuple(get_vid(pt) for pt in S)
                loewner_leaf_vids.append((len(loewner_leaf_vids), vids))
            else:
                raise ValueError(f"Unknown leaf tag: {tag}")
            return
        i, j, left, right = node
        assert 0 <= i < j <= 8
        mid = tuple((S[i][c] + S[j][c]) / 2 for c in range(8))
        S_left = list(S); S_left[j] = mid
        S_right = list(S); S_right[i] = mid
        half_vol = vol / 2
        walk(left, S_left, half_vol, depth + 1)
        walk(right, S_right, half_vol, depth + 1)

    walk(cert["tree"], V_root, vol_alcove, 0)
    assert vol_sum == vol_alcove, f"Partition volume mismatch: {vol_sum} != {vol_alcove}"
    print(f"[PASS] Stage 7a: Exact Fraction partition verified: sum Vol = {vol_sum} == 1/696729600")
    print(f"       Ball leaves = {ball_leaves} (max ||q||^2 = {max_ball_norm2} <= {r0_sq}); Loewner leaves = {len(loewner_leaf_vids)} ({len(unique_vertices)} unique vertices)")

    pos_roots_pairs = [[(x.numerator, x.denominator) for x in r] for r in pos_roots]
    n_workers = min(os.cpu_count() or 4, 12)

    # Phase A: Compute 128-bit dyadic [M(q)] once per unique vertex
    t_v = time.monotonic()
    v_items = [(vid, [(x.numerator, x.denominator) for x in pt]) for vid, pt in enumerate(unique_vertices)]
    v_chunk = max(1, (len(v_items) + n_workers * 4 - 1) // (n_workers * 4))
    v_batches = [v_items[i:i + v_chunk] for i in range(0, len(v_items), v_chunk)]
    vertex_dots = [None] * len(unique_vertices)
    vertex_m_iv = [None] * len(unique_vertices)
    with mp_proc.Pool(processes=n_workers, initializer=_init_vertex_worker, initargs=(pos_roots_pairs, pi_iv)) as pool:
        for batch_out in pool.imap_unordered(_compute_vertex_batch, v_batches):
            for vid, dots, M_tri in batch_out:
                vertex_dots[vid] = dots
                vertex_m_iv[vid] = M_tri
    v_elapsed = time.monotonic() - t_v
    print(f"[PASS] Stage 7b: Computed 128-bit dyadic [M(q)] on all {len(unique_vertices)} unique vertices in {v_elapsed:.2f}s")

    # Phase B: Verify ALL 5,201 Loewner leaves (46,809 matrices) via 128-bit outward-rounded LDL^T
    t_l = time.monotonic()
    l_chunk = max(1, (len(loewner_leaf_vids) + n_workers * 4 - 1) // (n_workers * 4))
    l_batches = [loewner_leaf_vids[i:i + l_chunk] for i in range(0, len(loewner_leaf_vids), l_chunk)]
    verified_loew = 0
    global_min_pivot = None
    with mp_proc.Pool(
        processes=n_workers,
        initializer=_init_leaf_worker,
        initargs=(pos_roots_pairs, pi_iv, mu_loew, vertex_dots, vertex_m_iv),
    ) as pool:
        for cnt, min_piv in pool.imap_unordered(_verify_leaf_batch, l_batches):
            verified_loew += cnt
            if global_min_pivot is None or min_piv < global_min_pivot:
                global_min_pivot = min_piv
    assert verified_loew == len(loewner_leaf_vids)
    assert global_min_pivot is not None and global_min_pivot > 0
    l_elapsed = time.monotonic() - t_l

    # Stage 8: Deliberate negative control at v_8 (true lmin = 52,664)
    neg_piv_pass = run_negative_control_v8(V_root, pos_roots, pi_iv)
    total_elapsed = time.monotonic() - t0

    min_piv_str = format_dyadic_decimal(global_min_pivot, 8)
    neg_piv_str = format_dyadic_decimal(neg_piv_pass, 8)
    print(f"[PASS] Stage 7c: ALL {verified_loew}/{len(loewner_leaf_vids)} Loewner leaves ({verified_loew * 9} 8x8 interval matrices) CERTIFIED PD via LDL^T in {l_elapsed:.2f}s!")
    print(f"       Min LDL^T pivot lower bound D_i.lo = {min_piv_str} > 0")
    print(f"[PASS] Stage 8: Negative control at v_8 (true lmin = 52,664): mu=52,663 PASS (D_i.lo={neg_piv_str}), mu=52,665 REJECTED!")
    print(f"TOTAL ZERO-DEPENDENCY STDLIB THEOREM 1 VERIFICATION TIME: {total_elapsed:.2f}s (ZERO ERRORS, ZERO 3RD-PARTY PACKAGES!)")

    receipt = {
        "status": "CERTIFIED_100_PERCENT_ZERO_DEPENDENCY_STDLIB",
        "theorem1_end_to_end_verified": True,
        "trust_base": "Python standard library ONLY (json, fractions, multiprocessing, os, pathlib, time); ZERO third-party packages, ZERO floats, exact Fraction algebra + 128-bit integer dyadic outward-rounded intervals + LDL^T",
        "dyadic_precision_bits": PREC,
        "cartan_even_unimodular_verified": True,
        "highest_root_exact": [int(x) for x in theta],
        "all_roots_count": 240,
        "positive_roots_count": len(pos_roots),
        "covering_radius_sq_exact": "1",
        "deep_hole_norm6_gap_lb": gap_norm6_lb_str,
        "deep_hole_norm6_gap_gt_0_22474487": True,
        "we7_invariant_system_unknowns": 36,
        "we7_invariant_system_equations": we7_eq_count,
        "we7_invariant_system_rank": we7_rank,
        "we7_invariant_nullspace_dim": we7_null_dim,
        "we7_invariant_spans_P_perp": True,
        "G_E8_exact": str(G_E8),
        "A_v_over_sqrt2_exact": str(A_v_over_sqrt2),
        "A_v_over_sqrt2_gram_det_verified": True,
        "E_y2_F0_exact": str(E_y2_F0),
        "s_over_sqrt2_exact": str(s_over_sqrt2),
        "pyramid_identity_verified": True,
        "H_v_coeff_vv_exact": str(c_vv),
        "H_v_coeff_I_exact": str(c_I),
        "spherical_design_polynomial_identities_count": len(design_names),
        "spherical_design_polynomial_identities_verified": design_names,
        "analytic_ball_algebraic_coeffs_verified": {
            "c0": str(coeff_c0),
            "c0_r2": str(coeff_c0_r2),
            "c0_r4": str(coeff_c0_r4),
            "c2_main": str(coeff_c2),
            "c2_decay": str(coeff_c2_decay),
        },
        "sym2_0_basis_dim": 35,
        "sym2_0_bilinear_pairs_verified": pairs_checked,
        "lattice_strain_coeff_c_E8_exact": str(coeff_strain),
        "pi_interval_width_ulps": pi_iv[1] - pi_iv[0],
        "alcove_volume_exact": str(vol_alcove),
        "partition_volume_match": True,
        "r0_exact": str(r0_frac),
        "max_ball_norm2_exact": str(max_ball_norm2),
        "ball_c2_coeff_lb": format_dyadic_decimal(c2_iv[0], 15),
        "ball_bracket_lb": format_dyadic_decimal(br_iv[0], 12),
        "ball_quad_floor_lb": format_dyadic_decimal(ball_quad_floor[0], 12),
        "mu_loew_certified": mu_loew,
        "global_coercivity_const_certified": mu_loew,
        "ball_leaves_verified": ball_leaves,
        "loewner_leaves_verified": verified_loew,
        "unique_loewner_vertices": len(unique_vertices),
        "total_leaves_verified": ball_leaves + verified_loew,
        "interval_ldlt_matrices_verified": verified_loew * 9,
        "min_ldlt_pivot_lower_bound": min_piv_str,
        "negative_control_v8_pass_mu52663_pivot_lb": neg_piv_str,
        "negative_control_v8_reject_mu52665": True,
        "max_tree_depth": max_depth,
        "cpu_workers": n_workers,
        "symbolic_exact_seconds": round(sym_elapsed, 3),
        "vertex_seconds": round(v_elapsed, 3),
        "leaf_ldlt_seconds": round(l_elapsed, 3),
        "total_verify_seconds": round(total_elapsed, 3),
    }
    (OUT_DIR / "h1_verify_stdlib_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
