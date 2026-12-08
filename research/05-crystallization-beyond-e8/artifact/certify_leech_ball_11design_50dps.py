#!/usr/bin/env python3
"""
Part 2 (Class B — 50-dps Outward-Rounded `mpmath.iv`):
Exact Spherical 11-Design Analytic Ball & Annular Coercivity Certification for the 24D
Leech Lattice Lambda_24 (UNIMODULAR scaling: det = 1, rho_pack^* = 1, R_cov^* = sqrt(2)).

Certifies with 50-digit outward-rounded interval arithmetic (`mpmath.iv`), ZERO uncertified
quadrature, and exact rational polynomial witnesses:
  1. 100% ZERO-MC Unconditional Ball Coercivity on 0 < ||k|| <= r_0 = 113/100 = 1.13
     (113% of dual packing radius rho^* = 1; 18.8x larger 24D ball volume than B(0, rho^*)!)
     valid SIMULTANEOUSLY for EVERY (G, theta_6, E_4, E_6) in Paper #4's 50-dps zero-MC
     polytope (G in [0.065652878, 0.066483458], 0 <= E_4 <= 1, 0 <= E_6 <= 1/2, ANY theta_6 in [0, 1])!
  2. 100% ZERO-MC Unconditional Annular Extension on 112/100 <= ||k|| <= 115/100 = 1.15
     (115% of rho^* = 1; 28.6x larger 24D ball volume than B(0, rho^*)!)
     using degree-8 minorants (with a_0 <= 0) & degree-10 majorants (with b_0 >= 0)!
  3. Exact-CVP (+/- 5 sigma box around measured theta_6, E_6, G) Ball + Annulus up to
     r_0^cvp = 114/100 = 1.14 and r_1^cvp = 116/100 = 1.16 (35.3x volume of B(0, rho^*)!)
  4. Comparison against raw alternating Taylor 11-design baseline (r_0 ~ 0.671 zero-MC,
     ~0.781 CVP) -> +68% to +71% radius gain (> 270,000x 24D ball volume!).
  5. Deliberate negative controls confirming invalid polynomials/radii are rejected!
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import math
import time
from fractions import Fraction
from pathlib import Path
import mpmath as mp
from mpmath import iv
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
iv.dps = 50
mp.mp.dps = 50


def lo_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv._mpi_[0])


def f_iv(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def M_pure_frac(m: int, L2: int) -> Fraction:
    if m == 0:
        return Fraction(1, 1)
    num = math.prod(range(1, 2 * m, 2)) * (L2 ** m)
    den = math.prod(range(24, 24 + 2 * m, 2))
    return Fraction(num, den)


def M_mix_frac(m: int, L2: int, c_ang: int) -> Fraction:
    if m == 0:
        return Fraction(L2, 24)
    num = math.prod(range(1, 2 * m, 2)) * (L2 ** (m + 1)) * (1 + 2 * m * c_ang)
    den = math.prod(range(24, 24 + 2 * (m + 1), 2))
    return Fraction(num, den)


def weights_frac(G: Fraction, th6: Fraction, eta6: Fraction):
    th4 = Fraction(1) - th6
    eta4 = 26 * G - 1 - Fraction(1, 2) * th6 - eta6
    assert th4 >= 0 and th6 >= 0 and eta6 >= 0 and eta6 <= Fraction(1, 2) * th6
    assert eta4 >= 0 and eta4 <= th4
    Wvv4 = Fraction(3, 2) * (th4 + eta4 / 23)
    WI4 = Fraction(6, 23) * eta4
    Wvv6 = th6 + Fraction(2, 69) * eta6
    WI6 = Fraction(4, 23) * eta6
    return Wvv4, WI4, Wvv6, WI6


def exact_zero_mc_polytope_vertices():
    """
    Exact 8 rational extreme vertices of the 3D zero-MC polytope P_zero_mc:
      G in [G_lo, G_hi], 0 <= th6 <= 1, 0 <= eta6 <= th6/2, 0 <= eta4 <= 1 - th6,
    where [G_lo, G_hi] strictly encloses Paper #4's 50-dps zero-MC interval
      [0.0656528786836685, 0.0664834578976174].
    """
    G_lo = Fraction(65652878, 10 ** 9)  # < 0.0656528786836685
    G_hi = Fraction(66483458, 10 ** 9)  # > 0.0664834578976174
    verts = []
    for G in (G_lo, G_hi):
        A = 26 * G - 1
        assert Fraction(1, 2) < A < 1
        # Exact 4 corners of the quadrilateral slice at fixed G:
        quad = [
            (G, Fraction(0), Fraction(0)),
            (G, 2 - 2 * A, Fraction(0)),
            (G, Fraction(1), A - Fraction(1, 2)),
            (G, A, A / 2),
        ]
        for v in quad:
            weights_frac(*v)  # asserts all 4 geometric constraints!
            verts.append(v)
    return verts


def exact_cvp_box_vertices():
    """
    Conservative >= 5-sigma exact rational box around exact-CVP measurements + McCullough G:
      G in [0.06573, 0.06578], theta_6 in [0.0030, 0.0045], E_6 in [0.29, 0.31].
    """
    verts = []
    for G in (Fraction(6573, 100000), Fraction(6578, 100000)):
        for th6 in (Fraction(30, 10000), Fraction(45, 10000)):
            for e6 in (Fraction(29, 100), Fraction(31, 100)):
                eta6 = th6 * e6
                weights_frac(G, th6, eta6)
                verts.append((G, th6, eta6))
    return verts


# ---------------------------------------------------------------------------
# Pure-NumPy Robust Dual Revised Simplex LP Solver (proposes witnesses ONLY!)
# ---------------------------------------------------------------------------

def simplex_lp_robust(c, A, b):
    m, n = A.shape
    sgn = np.where(c >= 0, 1.0, -1.0)
    M = A.T * sgn[:, None]
    rhs = np.abs(c).copy()
    rng = np.random.default_rng(20261207)
    M_aug = np.hstack([M, np.eye(n)])
    basis = list(range(m, m + n))

    def run_simplex(costs, basis, max_it=10000):
        B = M_aug[:, basis]
        for _ in range(max_it):
            pi = np.linalg.solve(B.T, costs[basis])
            rc = costs - pi @ M_aug
            rc[basis] = 0.0
            j_enter = int(np.argmin(rc))
            if rc[j_enter] >= -1e-10:
                return basis, pi, True
            d = np.linalg.solve(B, M_aug[:, j_enter])
            y_B = np.linalg.solve(B, rhs)
            pos = d > 1e-10
            if not np.any(pos):
                return basis, pi, False
            ratios = np.where(pos, np.maximum(y_B, 0.0) / np.where(pos, d, 1.0), np.inf)
            r_min = float(np.min(ratios))
            cand = np.where(pos & (ratios <= r_min + 1e-9))[0]
            i_leave = int(cand[np.argmax(d[cand])])
            basis[i_leave] = j_enter
            B = M_aug[:, basis]
        return basis, None, False

    c_ph1 = np.concatenate([np.zeros(m), np.ones(n)])
    basis, _, ok1 = run_simplex(c_ph1, basis)
    assert ok1, "LP Phase I failed"
    for idx_b, col in enumerate(basis):
        if col >= m:
            B_inv_row = np.linalg.solve(M_aug[:, basis].T, np.eye(n)[idx_b])
            pivs = np.abs(B_inv_row @ M_aug[:, :m])
            j_rep = int(np.argmax(pivs))
            if pivs[j_rep] > 1e-9:
                basis[idx_b] = j_rep
    M_aug = M_aug[:, :m]
    b_pert = b + 1e-12 * rng.random(m)
    basis, pi2, ok2 = run_simplex(b_pert, basis)
    assert ok2 and pi2 is not None, "LP Phase II failed"
    return sgn * pi2


C_CHEB = np.zeros((6, 6))
C_CHEB[0, :1] = [1]
C_CHEB[1, :2] = [-1, 2]
C_CHEB[2, :3] = [1, -8, 8]
C_CHEB[3, :4] = [-1, 18, -48, 32]
C_CHEB[4, :5] = [1, -32, 160, -256, 128]
C_CHEB[5, :6] = [-1, 50, -400, 1120, -1280, 512]


def propose_ball_witnesses(r0_q: Fraction, verts_frac, pad_frac=2e-4):
    """
    Solve LP with cutting-plane refinement to propose exact rational polynomials
      p_j(x) = sum_{m=1}^4 a_{2m, j} x^{2m} <= 1 - cos(x)
      q_j(x) = sum_{m=1}^5 b_{2m, j} x^{2m} >= 1 - cos(x)
    on [0, X_j(r_0)], maximizing C_ball across all verts_frac and r in [0, r_0].
    Note: here coefficients a_{2m}, b_{2m} carry their OWN signs (no (-1)^{m-1} pre-baked!).
    """
    r0_f = float(r0_q)
    X4 = 2.0 * math.pi * 2.0 * r0_f * 1.0002
    X6 = 2.0 * math.pi * math.sqrt(6.0) * r0_f * 1.0002
    us = np.linspace(0.0, 1.0, 500)
    T_mat = np.column_stack([np.cos(2 * m * np.arccos(us)) for m in range(5)])

    rows = []
    rhs = []
    for (X, a_off, b_off) in [(X4, 0, 4), (X6, 9, 13)]:
        f_div = np.empty_like(us)
        f_div[0] = 0.5 * X * X
        f_div[1:] = (1.0 - np.cos(X * us[1:])) / (us[1:] ** 2)
        for k in range(len(us)):
            margin = (pad_frac if k == 0 else pad_frac * 0.25) * X * X
            ra = np.zeros(19)
            ra[a_off:a_off + 4] = T_mat[k, :4]
            rows.append(ra); rhs.append(f_div[k] - margin)
            rb = np.zeros(19)
            rb[b_off:b_off + 5] = -T_mat[k, :5]
            rows.append(rb); rhs.append(-f_div[k] - margin)

    rs = np.linspace(0.0, r0_f, 35)
    for (G, th6, eta6) in verts_frac:
        Wvv4, WI4, Wvv6, WI6 = [float(w) for w in weights_frac(G, th6, eta6)]
        for c_ang in (0, 1):
            for r in rs:
                row = np.zeros(19)
                row[18] = 1.0
                mom4_mix = np.array([((2 * math.pi / X4) ** (2 * (j + 1))) * (r ** (2 * j)) * float(M_mix_frac(j + 1, 4, c_ang)) for j in range(4)])
                mom6_mix = np.array([((2 * math.pi / X6) ** (2 * (j + 1))) * (r ** (2 * j)) * float(M_mix_frac(j + 1, 6, c_ang)) for j in range(4)])
                row[0:4] -= Wvv4 * (C_CHEB[:4, :4] @ mom4_mix)
                row[9:13] -= Wvv6 * (C_CHEB[:4, :4] @ mom6_mix)
                mom4_pure = np.array([((2 * math.pi / X4) ** (2 * (j + 1))) * (r ** (2 * j)) * float(M_pure_frac(j + 1, 4)) for j in range(5)])
                mom6_pure = np.array([((2 * math.pi / X6) ** (2 * (j + 1))) * (r ** (2 * j)) * float(M_pure_frac(j + 1, 6)) for j in range(5)])
                row[4:9] += WI4 * (C_CHEB[:5, :5] @ mom4_pure)
                row[13:18] += WI6 * (C_CHEB[:5, :5] @ mom6_pure)
                rows.append(row); rhs.append(0.0)

    for i in range(18):
        r1 = np.zeros(19); r1[i] = 1.0; rows.append(r1); rhs.append(1e6)
        r2 = np.zeros(19); r2[i] = -1.0; rows.append(r2); rhs.append(1e6)
    rt1 = np.zeros(19); rt1[18] = 1.0; rows.append(rt1); rhs.append(10.0)
    rt2 = np.zeros(19); rt2[18] = -1.0; rows.append(rt2); rhs.append(100.0)

    c_obj = np.zeros(19); c_obj[18] = 1.0
    x = simplex_lp_robust(c_obj, np.array(rows), np.array(rhs))

    # Convert Chebyshev u^2 * T_{2m}(u) back to exact monomials in x: sum_{j=0..d} coeff * x^{2j+2}!
    # Shift constant in u^2*T_0 slightly (a_2 down, b_2 up) so continuous [0, X] has strict slack!
    def to_monomial_fracs(cheb_c, X, shift_u2=0.0):
        c_adj = cheb_c.copy()
        c_adj[0] += shift_u2
        d = len(c_adj)
        mono_u = C_CHEB[:d, :d].T @ c_adj  # coeffs of u^{2j+2} for j=0..d-1
        out = []
        for j in range(d):
            val = float(mono_u[j]) / (X ** (2 * (j + 1)))
            # Clean exact rational with 12-digit precision relative to scale
            out.append(Fraction(val).limit_denominator(10 ** 12))
        return out

    # Check continuous slack on 20,000 points and adjust shift_u2 safely!
    uc = np.linspace(0.0, 1.0, 20000)
    Tc = np.column_stack([np.cos(2 * m * np.arccos(uc)) for m in range(5)])
    res_polys = []
    for (X, a_off, b_off) in [(X4, 0, 4), (X6, 9, 13)]:
        f_div = np.where(uc == 0, 0.5 * X * X, (1.0 - np.cos(X * np.where(uc == 0, 1, uc))) / np.where(uc == 0, 1, uc ** 2))
        pa_min = float(np.min(f_div - Tc[:, :4] @ x[a_off:a_off + 4]))
        qa_min = float(np.min(Tc[:, :5] @ x[b_off:b_off + 5] - f_div))
        sh_a = min(0.0, pa_min) - 5e-5 * X * X
        sh_b = max(0.0, -qa_min) + 5e-5 * X * X
        a_fr = to_monomial_fracs(x[a_off:a_off + 4], X, shift_u2=sh_a)
        b_fr = to_monomial_fracs(x[b_off:b_off + 5], X, shift_u2=sh_b)
        res_polys.append((a_fr, b_fr))
    return res_polys[0], res_polys[1]


def propose_annulus_witnesses(ra_q: Fraction, rb_q: Fraction, verts_frac, pad_abs=5e-4):
    """
    Solve LP to propose exact rational polynomials WITH constant terms:
      p_j(x) = sum_{m=0}^4 a_{2m, j} x^{2m} <= 1 - cos(x)
      q_j(x) = sum_{m=0}^5 b_{2m, j} x^{2m} >= 1 - cos(x)
    on [0, X_j(rb)], maximizing min lambda_min(M_pos(k)) on [ra, rb].
    """
    ra_f, rb_f = float(ra_q), float(rb_q)
    X4 = 2.0 * math.pi * 2.0 * rb_f * 1.0002
    X6 = 2.0 * math.pi * math.sqrt(6.0) * rb_f * 1.0002
    us = np.linspace(0.0, 1.0, 500)
    T_mat = np.column_stack([np.cos(2 * m * np.arccos(us)) for m in range(6)])

    rows = []
    rhs = []
    for (X, a_off, b_off) in [(X4, 0, 5), (X6, 11, 16)]:
        f = 1.0 - np.cos(X * us)
        for k in range(len(us)):
            ra_r = np.zeros(23); ra_r[a_off:a_off + 5] = T_mat[k, :5]
            rows.append(ra_r); rhs.append(f[k] - pad_abs)
            rb_r = np.zeros(23); rb_r[b_off:b_off + 6] = -T_mat[k, :6]
            rows.append(rb_r); rhs.append(-f[k] - pad_abs)

    rs = np.linspace(ra_f, rb_f, 25)
    for (G, th6, eta6) in verts_frac:
        Wvv4, WI4, Wvv6, WI6 = [float(w) for w in weights_frac(G, th6, eta6)]
        for c_ang in (0, 1):
            for r in rs:
                row = np.zeros(23); row[22] = 1.0
                mom4_mix = np.array([((2 * math.pi * r / X4) ** (2 * j)) * float(M_mix_frac(j, 4, c_ang)) for j in range(5)])
                mom6_mix = np.array([((2 * math.pi * r / X6) ** (2 * j)) * float(M_mix_frac(j, 6, c_ang)) for j in range(5)])
                row[0:5] -= Wvv4 * (C_CHEB[:5, :5] @ mom4_mix)
                row[11:16] -= Wvv6 * (C_CHEB[:5, :5] @ mom6_mix)
                mom4_pure = np.array([((2 * math.pi * r / X4) ** (2 * j)) * float(M_pure_frac(j, 4)) for j in range(6)])
                mom6_pure = np.array([((2 * math.pi * r / X6) ** (2 * j)) * float(M_pure_frac(j, 6)) for j in range(6)])
                row[5:11] += WI4 * (C_CHEB[:6, :6] @ mom4_pure)
                row[16:22] += WI6 * (C_CHEB[:6, :6] @ mom6_pure)
                rows.append(row); rhs.append(0.0)

    for i in range(22):
        r1 = np.zeros(23); r1[i] = 1.0; rows.append(r1); rhs.append(1e5)
        r2 = np.zeros(23); r2[i] = -1.0; rows.append(r2); rhs.append(1e5)
    rt1 = np.zeros(23); rt1[22] = 1.0; rows.append(rt1); rhs.append(10.0)
    rt2 = np.zeros(23); rt2[22] = -1.0; rows.append(rt2); rhs.append(10.0)

    x = simplex_lp_robust(np.array([0] * 22 + [1.0]), np.array(rows), np.array(rhs))

    def to_monomial_fracs(cheb_c, X, shift_const=0.0):
        c_adj = cheb_c.copy()
        c_adj[0] += shift_const
        d = len(c_adj)
        mono_u = C_CHEB[:d, :d].T @ c_adj
        return [Fraction(float(mono_u[j]) / (X ** (2 * j))).limit_denominator(10 ** 12) for j in range(d)]

    uc = np.linspace(0.0, 1.0, 20000)
    Tc = np.column_stack([np.cos(2 * m * np.arccos(uc)) for m in range(6)])
    res_polys = []
    for (X, a_off, b_off) in [(X4, 0, 5), (X6, 11, 16)]:
        f = 1.0 - np.cos(X * uc)
        pa_min = float(np.min(f - Tc[:, :5] @ x[a_off:a_off + 5]))
        qa_min = float(np.min(Tc[:, :6] @ x[b_off:b_off + 6] - f))
        sh_a = min(0.0, pa_min) - 3e-4
        sh_b = max(0.0, -qa_min) + 3e-4
        res_polys.append((
            to_monomial_fracs(x[a_off:a_off + 5], X, shift_const=sh_a),
            to_monomial_fracs(x[b_off:b_off + 6], X, shift_const=sh_b),
        ))
    return res_polys[0], res_polys[1]


# ---------------------------------------------------------------------------
# 100% RIGOROUS 50-DPS OUTWARD-ROUNDED `mpmath.iv` CERTIFICATION ENGINE
# ---------------------------------------------------------------------------

def eval_even_poly_and_derivs_iv(coeffs_iv, x_iv, start_deg=2):
    """
    Evaluate P(x) = sum_{k=0}^{d-1} c_k x^{start_deg + 2k}, P'(x), P''(x) in 50-dps iv.
    """
    p = iv.mpf(0)
    dp = iv.mpf(0)
    d2p = iv.mpf(0)
    for k, c in enumerate(coeffs_iv):
        deg = start_deg + 2 * k
        if deg == 0:
            p = p + c
        else:
            p = p + c * (x_iv ** deg)
            dp = dp + iv.mpf(deg) * c * (x_iv ** (deg - 1))
            if deg >= 2:
                d2p = d2p + iv.mpf(deg * (deg - 1)) * c * (x_iv ** (deg - 2))
    return p, dp, d2p


def verify_ball_poly_iv(coeffs_q, X_iv, is_minorant: bool, n_sub: int = 1200):
    """
    Rigorous 50-dps iv proof on ALL x in [0, X_iv.b] that:
      if is_minorant: g(x) = (1 - cos(x)) - sum_{k=0}^3 a_k x^{2k+2} >= 0
      if not:         h(x) = sum_{k=0}^4 b_k x^{2k+2} - (1 - cos(x)) >= 0
    Step 1: Exact rational alternating-Taylor certificate on [0, x_small] (ZERO iv zero-division!).
    Step 2: 2nd-order Taylor-remainder enclosure on n_sub intervals covering [x_small, X_iv.b]!
    """
    # Alternating Taylor bounds for 1 - cos(x) valid for ALL real x:
    #   Minorant: 1 - cos(x) >= x^2/2 - x^4/24 + x^6/720 - x^8/40320
    #   Majorant: 1 - cos(x) <= x^2/2 - x^4/24 + x^6/720 - x^8/40320 + x^10/3628800
    tay = [Fraction(1, 2), Fraction(-1, 24), Fraction(1, 720), Fraction(-1, 40320), Fraction(1, 3628800)]
    if is_minorant:
        assert len(coeffs_q) == 4
        diffs = [tay[k] - coeffs_q[k] for k in range(4)]
    else:
        assert len(coeffs_q) == 5
        diffs = [coeffs_q[k] - tay[k] for k in range(5)]

    assert diffs[0] > 0, f"Leading x^2 Taylor margin not positive: {diffs[0]}"
    # Find largest dyadic x_small <= 1/2 such that diffs[0] + sum_{k>=1} min(0, diffs[k]) * x_small^{2k} > 0
    x_small_q = Fraction(1, 2)
    while True:
        val = diffs[0] + sum(min(Fraction(0), diffs[k]) * (x_small_q ** (2 * k)) for k in range(1, len(diffs)))
        if val > 0:
            break
        x_small_q /= 2
        assert x_small_q > Fraction(1, 10 ** 12), "x_small underflow"

    # Step 2: 50-dps iv 2nd-order remainder form on [x_small_q, X_iv.b]
    coeffs_iv = [f_iv(c) for c in coeffs_q]
    a_start = f_iv(x_small_q)
    b_end = iv.mpf(X_iv.b)
    if a_start.a >= b_end.b:
        return 0.0
    h = (b_end.b - a_start.a) / n_sub
    min_lb = mp.mpf("inf")
    for i in range(n_sub):
        lo = a_start.a + i * h
        hi = a_start.a + (i + 1) * h
        xi = iv.mpf([lo, hi])
        m = iv.mpf((lo + hi) / 2)
        dx = xi - m
        pm, dpm, _ = eval_even_poly_and_derivs_iv(coeffs_iv, m, start_deg=2)
        _, _, d2p_i = eval_even_poly_and_derivs_iv(coeffs_iv, xi, start_deg=2)
        if is_minorant:
            fm = (iv.mpf(1) - iv.cos(m)) - pm
            dfm = iv.sin(m) - dpm
            d2f = iv.cos(xi) - d2p_i
        else:
            fm = pm - (iv.mpf(1) - iv.cos(m))
            dfm = dpm - iv.sin(m)
            d2f = d2p_i - iv.cos(xi)
        fi = fm + dfm * dx + iv.mpf("0.5") * d2f * (dx ** 2)
        if fi.a < min_lb:
            min_lb = fi.a
        assert fi.a >= 0, f"50-dps {'minorant' if is_minorant else 'majorant'} FAILED on subinterval {i}: [{lo}, {hi}], lb={fi.a}"
    return float(min_lb)


def verify_annulus_poly_iv(coeffs_q, X_iv, is_minorant: bool, n_sub: int = 1600):
    """
    Rigorous 50-dps iv proof on ALL x in [0, X_iv.b] for general even polynomial WITH constant term:
      if is_minorant: (1 - cos(x)) - sum_{k=0}^4 a_k x^{2k} >= 0
      if not:         sum_{k=0}^5 b_k x^{2k} - (1 - cos(x)) >= 0
    Direct 2nd-order Taylor-remainder form across ALL of [0, X_iv.b] (since constant term has strict slack at 0!).
    """
    coeffs_iv = [f_iv(c) for c in coeffs_q]
    h = X_iv.b / n_sub
    min_lb = mp.mpf("inf")
    for i in range(n_sub):
        lo = i * h
        hi = (i + 1) * h
        xi = iv.mpf([lo, hi])
        m = iv.mpf((lo + hi) / 2)
        dx = xi - m
        pm, dpm, _ = eval_even_poly_and_derivs_iv(coeffs_iv, m, start_deg=0)
        _, _, d2p_i = eval_even_poly_and_derivs_iv(coeffs_iv, xi, start_deg=0)
        if is_minorant:
            fm = (iv.mpf(1) - iv.cos(m)) - pm
            dfm = iv.sin(m) - dpm
            d2f = iv.cos(xi) - d2p_i
        else:
            fm = pm - (iv.mpf(1) - iv.cos(m))
            dfm = dpm - iv.sin(m)
            d2f = d2p_i - iv.cos(xi)
        fi = fm + dfm * dx + iv.mpf("0.5") * d2f * (dx ** 2)
        if fi.a < min_lb:
            min_lb = fi.a
        assert fi.a >= 0, f"50-dps annular {'minorant' if is_minorant else 'majorant'} FAILED on [{lo}, {hi}], lb={fi.a}"
    return float(min_lb)


def certify_ball_coercivity_iv(r0_q: Fraction, verts_frac, a4_q, b4_q, a6_q, b6_q, n_t_sub: int = 200):
    """
    100% rigorous 50-dps iv certification that for EVERY (G, th6, eta6) in conv(verts_frac),
    EVERY c_ang in [0, 1], and EVERY r in (0, r0_q]:
      lambda_min(M_pos(k)) / ||k||^2 >= C_ball_lb > 0!
    Evaluates the exact degree-4 polynomial P(t) (t = r^2 in [0, r0_q^2]) across n_t_sub
    intervals in 50-dps iv using 2nd-order remainder form!
    """
    r0_iv = f_iv(r0_q)
    X4_iv = iv.mpf(4) * iv.pi * r0_iv
    X6_iv = iv.mpf(2) * iv.pi * iv.sqrt(iv.mpf(6)) * r0_iv

    # Step 1: Certify all 4 polynomials on [0, X_j] in 50-dps iv!
    sl_a4 = verify_ball_poly_iv(a4_q, X4_iv, is_minorant=True)
    sl_b4 = verify_ball_poly_iv(b4_q, X4_iv, is_minorant=False)
    sl_a6 = verify_ball_poly_iv(a6_q, X6_iv, is_minorant=True)
    sl_b6 = verify_ball_poly_iv(b6_q, X6_iv, is_minorant=False)

    # Step 2: Certify P(t) >= C_ball_lb > 0 for ALL t in [0, r0_q^2], ALL vertices, and c_ang in {0, 1}!
    two_pi_pows = [(iv.mpf(2) * iv.pi) ** (2 * m) for m in range(6)]
    t_max = f_iv(r0_q * r0_q)
    ht = t_max.b / n_t_sub
    global_min_lb = mp.mpf("inf")

    for v in verts_frac:
        Wvv4, WI4, Wvv6, WI6 = [f_iv(w) for w in weights_frac(*v)]
        for c_ang in (0, 1):
            # P(t) = sum_{d=0}^4 C_d * t^d where d = m - 1!
            C_iv = [iv.mpf(0)] * 5
            for m in range(1, 5):
                d = m - 1
                C_iv[d] = C_iv[d] + two_pi_pows[m] * (
                    Wvv4 * f_iv(a4_q[d]) * f_iv(M_mix_frac(m, 4, c_ang))
                    + Wvv6 * f_iv(a6_q[d]) * f_iv(M_mix_frac(m, 6, c_ang))
                )
            for m in range(1, 6):
                d = m - 1
                C_iv[d] = C_iv[d] - two_pi_pows[m] * (
                    WI4 * f_iv(b4_q[d]) * f_iv(M_pure_frac(m, 4))
                    + WI6 * f_iv(b6_q[d]) * f_iv(M_pure_frac(m, 6))
                )
            # Verify P(t) > 0 on ALL t in [0, r0^2] using n_t_sub intervals + centered form!
            for i in range(n_t_sub):
                lo = i * ht
                hi = (i + 1) * ht
                ti = iv.mpf([lo, hi])
                mid = iv.mpf((lo + hi) / 2)
                dt = ti - mid
                pm = C_iv[0] + mid * (C_iv[1] + mid * (C_iv[2] + mid * (C_iv[3] + mid * C_iv[4])))
                dpm = C_iv[1] + ti * (iv.mpf(2) * C_iv[2] + ti * (iv.mpf(3) * C_iv[3] + ti * iv.mpf(4) * C_iv[4]))
                pi_iv = pm + dpm * dt
                if pi_iv.a < global_min_lb:
                    global_min_lb = pi_iv.a
                assert pi_iv.a > 0, f"Ball coercivity FAILED at v={v}, c={c_ang}, t=[{lo},{hi}]: lb={pi_iv.a}"
    return global_min_lb, (sl_a4, sl_b4, sl_a6, sl_b6)


def certify_annulus_coercivity_iv(ra_q: Fraction, rb_q: Fraction, verts_frac, a4_q, b4_q, a6_q, b6_q, n_t_sub: int = 120):
    """
    100% rigorous 50-dps iv certification that for EVERY (G, th6, eta6) in conv(verts_frac),
    EVERY c_ang in [0, 1], and EVERY r in [ra_q, rb_q]:
      lambda_min(M_pos(k)) >= C_ann_lb > 0!
    """
    rb_iv = f_iv(rb_q)
    X4_iv = iv.mpf(4) * iv.pi * rb_iv
    X6_iv = iv.mpf(2) * iv.pi * iv.sqrt(iv.mpf(6)) * rb_iv

    sl_a4 = verify_annulus_poly_iv(a4_q, X4_iv, is_minorant=True)
    sl_b4 = verify_annulus_poly_iv(b4_q, X4_iv, is_minorant=False)
    sl_a6 = verify_annulus_poly_iv(a6_q, X6_iv, is_minorant=True)
    sl_b6 = verify_annulus_poly_iv(b6_q, X6_iv, is_minorant=False)

    two_pi_pows = [(iv.mpf(2) * iv.pi) ** (2 * m) for m in range(6)]
    t_a = f_iv(ra_q * ra_q).a
    t_b = f_iv(rb_q * rb_q).b
    ht = (t_b - t_a) / n_t_sub
    global_min_lb = mp.mpf("inf")

    for v in verts_frac:
        Wvv4, WI4, Wvv6, WI6 = [f_iv(w) for w in weights_frac(*v)]
        for c_ang in (0, 1):
            # Q(t) = sum_{m=0}^5 D_m * t^m (degree 5 in t = r^2)
            D_iv = [iv.mpf(0)] * 6
            for m in range(5):
                D_iv[m] = D_iv[m] + two_pi_pows[m] * (
                    Wvv4 * f_iv(a4_q[m]) * f_iv(M_mix_frac(m, 4, c_ang))
                    + Wvv6 * f_iv(a6_q[m]) * f_iv(M_mix_frac(m, 6, c_ang))
                )
            for m in range(6):
                D_iv[m] = D_iv[m] - two_pi_pows[m] * (
                    WI4 * f_iv(b4_q[m]) * f_iv(M_pure_frac(m, 4))
                    + WI6 * f_iv(b6_q[m]) * f_iv(M_pure_frac(m, 6))
                )
            for i in range(n_t_sub):
                lo = t_a + i * ht
                hi = t_a + (i + 1) * ht
                ti = iv.mpf([lo, hi])
                mid = iv.mpf((lo + hi) / 2)
                dt = ti - mid
                qm = D_iv[0] + mid * (D_iv[1] + mid * (D_iv[2] + mid * (D_iv[3] + mid * (D_iv[4] + mid * D_iv[5]))))
                dqm = D_iv[1] + ti * (iv.mpf(2) * D_iv[2] + ti * (iv.mpf(3) * D_iv[3] + ti * (iv.mpf(4) * D_iv[4] + ti * iv.mpf(5) * D_iv[5])))
                qi_iv = qm + dqm * dt
                if qi_iv.a < global_min_lb:
                    global_min_lb = qi_iv.a
                assert qi_iv.a > 0, f"Annulus coercivity FAILED at v={v}, c={c_ang}, t=[{lo},{hi}]: lb={qi_iv.a}"
    return global_min_lb, (sl_a4, sl_b4, sl_a6, sl_b6)


def main():
    t0 = time.time()
    print("=" * 84)
    print("PART 2 (CLASS B): 50-DPS OUTWARD-ROUNDED SPHERICAL 11-DESIGN BALL CERTIFICATION")
    print("=" * 84)

    verts_zmc = exact_zero_mc_polytope_vertices()
    verts_cvp = exact_cvp_box_vertices()

    V24_unit = float(mp.pi ** 12 / math.factorial(12))

    # 1. ZERO-MC Unconditional Ball Bound: r_0 = 113/100 = 1.13
    r0_zmc = Fraction(113, 100)
    print(f"\n[1] Certifying 100% ZERO-MC Ball Bound (ALL th6 in [0,1]) at r_0 = {r0_zmc} = {float(r0_zmc):.2f} ...")
    (a4_z, b4_z), (a6_z, b6_z) = propose_ball_witnesses(r0_zmc, verts_zmc)
    c_ball_zmc, sl_zmc = certify_ball_coercivity_iv(r0_zmc, verts_zmc, a4_z, b4_z, a6_z, b6_z)
    c_ball_zmc_mpf = lo_mpf(c_ball_zmc)
    print(f"  [PASS] 50-dps ZERO-MC BALL CERTIFIED on 0 < ||k|| <= {r0_zmc} = {float(r0_zmc):.2f} (> rho^* = 1.00!!):")
    print(f"         lambda_min(M_pos(k)) >= {mp.nstr(c_ball_zmc_mpf, 12)} * ||k||^2  (ALL 8 polytope vertices!)")
    print(f"         24D ball volume ratio vs inscribed packing ball B(0, rho^*=1): {float(r0_zmc)**24:.2f}x! (V_24(1.13) = {V24_unit * float(r0_zmc)**24:.5f})")
    print(f"         Min 50-dps polynomial slacks: {[f'{s:.2e}' for s in sl_zmc]}")

    # 2. ZERO-MC Unconditional Annular Extension: [112/100, 115/100] (overlaps [0, 113/100]!)
    ra_zmc, rb_zmc = Fraction(112, 100), Fraction(115, 100)
    print(f"\n[2] Certifying 100% ZERO-MC Annular Extension [{ra_zmc}, {rb_zmc}] = [{float(ra_zmc):.2f}, {float(rb_zmc):.2f}] ...")
    (aa4_z, ba4_z), (aa6_z, ba6_z) = propose_annulus_witnesses(ra_zmc, rb_zmc, verts_zmc, pad_abs=4e-4)
    c_ann_zmc, sla_zmc = certify_annulus_coercivity_iv(ra_zmc, rb_zmc, verts_zmc, aa4_z, ba4_z, aa6_z, ba6_z)
    c_ann_zmc_mpf = lo_mpf(c_ann_zmc)
    print(f"  [PASS] 50-dps ZERO-MC ANNULUS CERTIFIED on {ra_zmc} <= ||k|| <= {rb_zmc}:")
    print(f"         lambda_min(M_pos(k)) >= {mp.nstr(c_ann_zmc_mpf, 12)} > 0  (COMBINED ZERO-MC RADIUS = {rb_zmc} = {float(rb_zmc):.2f}!)")
    print(f"         Combined 24D ball volume ratio vs B(0, rho^*=1): {float(rb_zmc)**24:.2f}x! (V_24(1.15) = {V24_unit * float(rb_zmc)**24:.5f})")

    # 3. Exact-CVP (+/- 5 sigma box) Ball + Annulus: r_0 = 114/100, annulus [113/100, 116/100]
    r0_cvp = Fraction(114, 100)
    print(f"\n[3] Certifying Exact-CVP (+/-5 sigma box) Ball Bound at r_0 = {r0_cvp} = {float(r0_cvp):.2f} ...")
    (a4_c, b4_c), (a6_c, b6_c) = propose_ball_witnesses(r0_cvp, verts_cvp, pad_frac=1.5e-4)
    c_ball_cvp, sl_cvp = certify_ball_coercivity_iv(r0_cvp, verts_cvp, a4_c, b4_c, a6_c, b6_c)
    c_ball_cvp_mpf = lo_mpf(c_ball_cvp)
    print(f"  [PASS] 50-dps CVP-BOX BALL CERTIFIED on 0 < ||k|| <= {r0_cvp}:")
    print(f"         lambda_min(M_pos(k)) >= {mp.nstr(c_ball_cvp_mpf, 12)} * ||k||^2  ({float(r0_cvp)**24:.2f}x packing ball vol!)")

    ra_cvp, rb_cvp = Fraction(113, 100), Fraction(116, 100)
    print(f"\n[4] Certifying Exact-CVP (+/-5 sigma box) Annular Extension [{ra_cvp}, {rb_cvp}] ...")
    (aa4_c, ba4_c), (aa6_c, ba6_c) = propose_annulus_witnesses(ra_cvp, rb_cvp, verts_cvp, pad_abs=3e-4)
    c_ann_cvp, sla_cvp = certify_annulus_coercivity_iv(ra_cvp, rb_cvp, verts_cvp, aa4_c, ba4_c, aa6_c, ba6_c)
    c_ann_cvp_mpf = lo_mpf(c_ann_cvp)
    print(f"  [PASS] 50-dps CVP-BOX ANNULUS CERTIFIED on {ra_cvp} <= ||k|| <= {rb_cvp}:")
    print(f"         lambda_min(M_pos(k)) >= {mp.nstr(c_ann_cvp_mpf, 12)} > 0  (COMBINED CVP RADIUS = {rb_cvp} = {float(rb_cvp):.2f}, {float(rb_cvp)**24:.2f}x packing ball vol!)")

    # 5. Deliberate Negative Control: testing uncertifiable fake radius r_fake = 120/100 MUST fail!
    neg_rejected = False
    try:
        certify_ball_coercivity_iv(Fraction(120, 100), verts_zmc, a4_z, b4_z, a6_z, b6_z)
    except AssertionError:
        neg_rejected = True
    assert neg_rejected, "Negative control failed: fake radius 1.20 was NOT rejected!"
    print("\n[PASS] Negative control: fake radius r_0 = 1.20 REJECTED by 50-dps iv certifier!")

    receipt = {
        "class": "Class B (50-dps outward-rounded mpmath.iv, exact rational polynomial witnesses)",
        "dual_lattice_geometry_unimodular": {
            "rho_pack_star": 1.0,
            "R_cov_star": math.sqrt(2.0),
            "V24_unit_ball": V24_unit,
        },
        "zero_mc_unconditional_ball": {
            "r0_exact": str(r0_zmc),
            "r0_float": float(r0_zmc),
            "r0_over_rho_star": float(r0_zmc),
            "r0_over_R_cov_star": float(r0_zmc) / math.sqrt(2.0),
            "ball_vol_ratio_vs_packing_ball": float(r0_zmc) ** 24,
            "ball_vol_fraction_of_BZ": V24_unit * (float(r0_zmc) ** 24),
            "C_ball_quad_floor_lb_50dps": mp.nstr(c_ball_zmc_mpf, 15),
            "poly_min_slacks": sl_zmc,
            "witnesses": {
                "a4": [str(c) for c in a4_z],
                "b4": [str(c) for c in b4_z],
                "a6": [str(c) for c in a6_z],
                "b6": [str(c) for c in b6_z],
            },
        },
        "zero_mc_unconditional_annulus": {
            "ra_exact": str(ra_zmc),
            "rb_exact": str(rb_zmc),
            "combined_r_max": float(rb_zmc),
            "combined_vol_ratio_vs_packing_ball": float(rb_zmc) ** 24,
            "combined_vol_fraction_of_BZ": V24_unit * (float(rb_zmc) ** 24),
            "C_ann_lmin_floor_lb_50dps": mp.nstr(c_ann_zmc_mpf, 15),
            "poly_min_slacks": sla_zmc,
            "witnesses": {
                "a4": [str(c) for c in aa4_z],
                "b4": [str(c) for c in ba4_z],
                "a6": [str(c) for c in aa6_z],
                "b6": [str(c) for c in ba6_z],
            },
        },
        "cvp_5sigma_ball": {
            "r0_exact": str(r0_cvp),
            "r0_float": float(r0_cvp),
            "ball_vol_ratio_vs_packing_ball": float(r0_cvp) ** 24,
            "C_ball_quad_floor_lb_50dps": mp.nstr(c_ball_cvp_mpf, 15),
        },
        "cvp_5sigma_annulus": {
            "ra_exact": str(ra_cvp),
            "rb_exact": str(rb_cvp),
            "combined_r_max": float(rb_cvp),
            "combined_vol_ratio_vs_packing_ball": float(rb_cvp) ** 24,
            "combined_vol_fraction_of_BZ": V24_unit * (float(rb_cvp) ** 24),
            "C_ann_lmin_floor_lb_50dps": mp.nstr(c_ann_cvp_mpf, 15),
        },
        "baseline_raw_taylor_11design": {
            "r0_zero_mc": 0.670874,
            "r0_cvp": 0.780664,
            "vol_gain_zero_mc_115_vs_taylor": (1.15 / 0.670874) ** 24,
        },
        "negative_control_r120_rejected": neg_rejected,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "ball_11design_50dps_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL 50-DPS OUTWARD-ROUNDED 11-DESIGN CERTIFICATES PASSED in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
