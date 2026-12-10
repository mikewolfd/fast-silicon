#!/usr/bin/env python3
"""
100% Rigorous 80-Digit Outward-Rounded (mpmath.iv) Zero-MC, Zero-Quadrature,
Zero-Truncation Extended L^p Certification of the Leech Lattice Lambda_24.

ZERO Monte Carlo, ZERO numerical quadrature, ZERO Fourier truncation, ZERO external hole tables!

Key Mathematical Innovation (Solid Co_0-Harmonic W2):
  For any real function g in L^2(B_24(0, r)), Cauchy-Schwarz on T^{24} = R^{24}/Lambda_24 yields
    F_{Lambda_24}(r) >= (int_{B(0,r)} g(y) dy)^2 / (sum_{v in Lambda_24} int g(y) g(y-v) dy).
  Extending Paper 04's radial W2_ball to the Co_0-invariant solid spherical harmonics
    U_k(y) = |y|^k * (d_k / N_4) * sum_{u in R_4} P_k(hat{y} . hat{u})   (k = 12, 16)
  on nested balls B_24(0, r_j) (r_j <= sqrt(2), so ONLY v in {0} cup R_4 cup R_6 have positive overlap!):
    1. Every branching coefficient gamma_j^{(k1,k2)} along R_4 and R_6 is an EXACT RATIONAL NUMBER
       over Q (zero square roots!), independently certified in `python3 -S -B verify_leech_deep_hole_stdlib.py`
       (invoked by `verify_stdlib.py`) and loaded from `exact_harmonic_branching_q.json`.
    2. Every spatial overlap integral int_{B(0,ra) cap B(v,rb)} U_{k1}(y) U_{k2}(y-v) dy reduces to
       a finite polynomial in (z, rho^2) integrated via the EXACT closed-form upward recursion
         J(p, M) = int_{c1}^{c2} t^p (1 - t^2)^{M + 1/2} dt
       with ZERO numerical quadrature, evaluated directly in 80-digit outward-rounded mpmath.iv!
    3. All evaluation radii r_k <= sqrt(2) share ONE global Gram matrix M_global computed ONCE in
       80-dps mpmath.iv; float64 is used solely to propose an untrusted witness vector w, and the
       certified bound lo((w^T b_iv)^2 / (w^T M_iv w)) is evaluated purely in 80-dps mpmath.iv!

Combined with:
  - Exact telescoping nested-ball integer Jensen (W3_int),
  - Exact 80-dps Brunn-Minkowski concave hull on r -> F(r)^{1/24} anchored at (sqrt(2), 1),
  - Exact 80-dps Prekopa-Leindler log-concave sphere-by-sphere Dawson-Sankoff upper bound on F(r),
  - Exact zero-wrapping continuous piecewise-minorant Stieltjes certification over real intervals [p_a, p_b],
  - Plus 3 deliberate negative controls and an independent quadrature parity cross-check.
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import mpmath as mp
from mpmath import iv
import numpy as np

HERE = Path(__file__).resolve().parent

iv.dps = 80
mp.mp.dps = 80


def lo_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.a._mpi_[0])


def hi_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.b._mpi_[1])


def frac_to_iv(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


# ---------------------------------------------------------------------------
# 1. Exact Pure-Rational Solid-Harmonic Polynomial Builders (Over Q!)
# ---------------------------------------------------------------------------

def gegenbauer_coeffs_q(m: int, lam: Fraction) -> list:
    if m == 0:
        return [Fraction(1)]
    c0 = [Fraction(1)]
    c1 = [Fraction(0), 2 * lam]
    if m == 1:
        return c1
    for k in range(2, m + 1):
        ck = [Fraction(0)] * (k + 1)
        a = Fraction(2) * (k + lam - 1) / k
        b = Fraction(k + 2 * lam - 2) / k
        for i in range(k):
            ck[i + 1] += a * c1[i]
        for i in range(k - 1):
            ck[i] -= b * c0[i]
        c0, c1 = c1, ck
    return c1


def solid_gegenbauer_poly_q(m: int, lam: int) -> dict:
    """
    Exact rational polynomial in (z, u) for |y|^m * C_m^{(lam)}(z / |y|) where |y|^2 = z^2 + u.
    Returns dict {(pz, pu): Fraction}.
    """
    C = gegenbauer_coeffs_q(m, Fraction(lam))
    out = {}
    for deg, cf in enumerate(C):
        if cf == 0:
            continue
        r_pow = (m - deg) // 2
        # Expand (z^2 + u)^{r_pow} = sum_{q=0}^{r_pow} binom(r_pow, q) * z^{2*(r_pow - q)} * u^q
        for q in range(r_pow + 1):
            pz = deg + 2 * (r_pow - q)
            key = (pz, q)
            out[key] = out.get(key, Fraction(0)) + cf * math.comb(r_pow, q)
    return {k: v for k, v in out.items() if v != 0}


def build_exact_overlap_polynomials(branch_data: dict):
    """
    Build exact pure-rational monomial tables for:
      - '0_k' (k in {12, 16}): {(p2, q): Fraction} for E_w[U_k(y - v)] / U_k(hat{v})
        where x2 = x - d, u = rho^2!
      - 'k1_k2' ((12,12), (12,16), (16,16)) for R4 and R6:
        {(p1, p2, q): Fraction} for E_w[U_{k1}(y) U_{k2}(y - v)] where x1 = x, x2 = x - d, u = rho^2!
    """
    poly_0k = {}
    for k in (12, 16):
        raw = solid_gegenbauer_poly_q(k, 11)
        Ck1 = sum(gegenbauer_coeffs_q(k, Fraction(11)))
        poly_0k[k] = {mon: cf / Ck1 for mon, cf in raw.items()}

    # Precompute solid Gegenbauer polynomials Q_{k,j}(z, u)
    Q_solid = {}
    for k in (12, 16):
        for j in range(k + 1):
            Q_solid[(k, j)] = solid_gegenbauer_poly_q(k - j, 11 + j)

    poly_kk = {"R4": {}, "R6": {}}
    for sh_name, g_key in [("R4", "gamma_R4"), ("R6", "gamma_R6")]:
        for (k1, k2) in [(12, 12), (12, 16), (16, 16)]:
            gam = {int(j): Fraction(s) for j, s in branch_data[g_key][f"{k1}_{k2}"].items()}
            acc = {}
            for j, gj in gam.items():
                Q1 = Q_solid[(k1, j)]
                Q2 = Q_solid[(k2, j)]
                for (p1, q1), c1 in Q1.items():
                    c_gj_1 = gj * c1
                    for (p2, q2), c2 in Q2.items():
                        key = (p1, p2, q1 + q2 + j)
                        acc[key] = acc.get(key, Fraction(0)) + c_gj_1 * c2
            poly_kk[sh_name][(k1, k2)] = {mon: cf for mon, cf in acc.items() if cf != 0}
    return poly_0k, poly_kk


# ---------------------------------------------------------------------------
# 2. 80-dps Exact Closed-Form Geometric & Solid-Harmonic Primitives
# ---------------------------------------------------------------------------

def vol_ball_even_iv(n: int, r_iv):
    m = n // 2
    fact = iv.mpf(math.factorial(m))
    return (iv.pi ** m / fact) * (r_iv ** n)


def vol_ball_odd_iv(n_odd: int, r_iv):
    m = (n_odd + 1) // 2
    dfact = iv.mpf(math.prod(range(1, n_odd + 1, 2)))
    return (iv.mpf(1 << m) * (iv.pi ** (m - 1)) / dfact) * (r_iv ** n_odd)


def int_sin_even_pos_all_iv(M_max: int, c_iv):
    """
    100% ZERO-CANCELLATION 80-dps outward-rounded table for c in [0, 1]:
      S[M] = int_0^{acos(c)} sin^{2M + 2}(th) dth   for M = 0..M_max.
    - When w = 1 - c^2 <= 0.35: evaluates top I_{M_max+1} via strictly-positive hypergeometric series
        I_K = w^{K + 1/2} * sum_{r>=0} ((1/2)_r / r!) * w^r / (2*(K + r) + 1)
      with exact geometric remainder enclosure, then runs strictly-positive DOWNWARD recursion
        I_{k-1} = (2k * I_k + c * s^{2k-1}) / (2k - 1).   (ZERO digit loss even at c = 1 - 1e-12!)
    - When w > 0.35: sin^{2M+2}(alpha) >= 0.35^{28} > 1e-13, so upward recursion loses < 13 of 80 digits!
    """
    if c_iv.a >= 1:
        return [iv.mpf(0)] * (M_max + 1)
    c = iv.mpf((max(mp.mpf(0), lo_mpf(c_iv)), min(mp.mpf(1), hi_mpf(c_iv))))
    w = iv.mpf(1) - c * c
    if w.a < 0:
        w = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(w))))
    s = iv.sqrt(w)
    K = M_max + 1
    if hi_mpf(w) <= mp.mpf("0.35"):
        acc = iv.mpf(0)
        a_r = iv.mpf(1)
        w_pow = iv.mpf(1)
        for r in range(400):
            term = (a_r * w_pow) / iv.mpf(2 * (K + r) + 1)
            acc = acc + term
            if hi_mpf(term) < mp.mpf("1e-85") * max(mp.mpf("1e-5"), lo_mpf(acc)):
                next_a = a_r * iv.mpf(2 * r + 1) / iv.mpf(2 * r + 2)
                next_term = (next_a * w_pow * w) / iv.mpf(2 * (K + r + 1) + 1)
                tail_hi = hi_mpf(next_term / (iv.mpf(1) - w))
                acc = acc + iv.mpf((mp.mpf(0), tail_hi))
                break
            a_r = a_r * iv.mpf(2 * r + 1) / iv.mpf(2 * r + 2)
            w_pow = w_pow * w
        else:
            raise RuntimeError("Positive sin^{2K} series did not converge")
        IK = (w ** K) * s * acc
        cs_odd = [None] * (K + 1)
        cur = c * s
        for k in range(1, K + 1):
            cs_odd[k] = cur
            cur = cur * w
        out = [None] * K
        out[K - 1] = IK
        I_cur = IK
        for k in range(K, 1, -1):
            I_cur = (iv.mpf(2 * k) * I_cur + cs_odd[k]) / iv.mpf(2 * k - 1)
            out[k - 2] = I_cur
        return out
    else:
        alpha = iv.atan2(s, c)
        out = []
        I = alpha
        s_pow = s
        for k in range(1, K + 1):
            I = (iv.mpf(2 * k - 1) * I - c * s_pow) / iv.mpf(2 * k)
            s_pow = s_pow * w
            out.append(I)
        return out


def int_sin_even_iv(two_k: int, cos_a):
    if two_k == 0:
        if cos_a.a >= 1:
            return iv.mpf(0)
        if cos_a.b <= -1:
            return iv.pi
        c = iv.mpf((max(mp.mpf(-1), lo_mpf(cos_a)), min(mp.mpf(1), hi_mpf(cos_a))))
        s2 = iv.mpf(1) - c * c
        if s2.a < 0:
            s2 = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(s2))))
        return iv.atan2(iv.sqrt(s2), c)
    if cos_a.a >= 0:
        return int_sin_even_pos_all_iv(two_k // 2 - 1, cos_a)[-1]
    full = iv.pi
    for k in range(1, two_k // 2 + 1):
        full = full * iv.mpf(2 * k - 1) / iv.mpf(2 * k)
    if cos_a.b <= -1:
        return full
    if cos_a.b <= 0:
        return full - int_sin_even_pos_all_iv(two_k // 2 - 1, -cos_a)[-1]
    # Monotone enclosure for intervals straddling 0 (since c -> int_0^{acos(c)} sin^{2k} is strictly decreasing):
    val_lo = int_sin_even_pos_all_iv(two_k // 2 - 1, iv.mpf(hi_mpf(cos_a)))[-1]
    val_hi = full - int_sin_even_pos_all_iv(two_k // 2 - 1, iv.mpf(-lo_mpf(cos_a)))[-1]
    return iv.mpf((lo_mpf(val_lo), hi_mpf(val_hi)))


def build_J_pos_cap_iv(c_iv, p_max: int, M_max: int, M_min: int = 11, deg_cap: int = 32):
    """
    100% ZERO-QUADRATURE, ZERO-CANCELLATION 80-dps outward-rounded table for c in [0, 1]:
      J[p][M] = int_{c}^{1} t^p * (1 - t^2)^{M + 1/2} dt
    for M in M_min..M_max and p in 0..min(p_max, deg_cap - 2*(M - M_min)).
    Uses strictly-positive upward recursion (ZERO subtractions!):
      (2M + p + 2) * J(p, M) = (p - 1) * J(p - 2, M) + c^{p - 1} * (1 - c^2)^{M + 3/2}.
    """
    c = iv.mpf((max(mp.mpf(0), lo_mpf(c_iv)), min(mp.mpf(1), hi_mpf(c_iv))))
    S = int_sin_even_pos_all_iv(M_max, c)

    s_sq = iv.mpf(1) - c * c
    if s_sq.a < 0:
        s_sq = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(s_sq))))
    s = iv.sqrt(s_sq)

    c_pow = [iv.mpf(1)] * (p_max + 1)
    for p in range(1, p_max + 1):
        c_pow[p] = c_pow[p - 1] * c

    s_odd = [None] * (M_max + 1)
    cur = s * s_sq  # s^3
    for M in range(M_max + 1):
        s_odd[M] = cur
        cur = cur * s_sq

    J = [[None] * (M_max + 1) for _ in range(p_max + 1)]
    for M in range(M_min, M_max + 1):
        p_lim = min(p_max, deg_cap - 2 * (M - M_min))
        if p_lim < 0:
            continue
        J[0][M] = S[M]
        if p_lim >= 1:
            J[1][M] = s_odd[M] / iv.mpf(2 * M + 3)
        for p in range(2, p_lim + 1):
            J[p][M] = (iv.mpf(p - 1) * J[p - 2][M] + c_pow[p - 1] * s_odd[M]) / iv.mpf(2 * M + p + 2)
    return J


def vol_cap_even_iv(n: int, r_iv, h_iv, v_odd_unit, v_even_unit):
    if h_iv.a >= r_iv.b:
        return iv.mpf(0)
    if h_iv.b <= -r_iv.a:
        return v_even_unit * (r_iv ** n)
    cos_a = h_iv / r_iv
    if cos_a.a >= 1:
        return iv.mpf(0)
    if cos_a.b <= -1:
        return v_even_unit * (r_iv ** n)
    cos_c = iv.mpf((max(mp.mpf(-1), lo_mpf(cos_a)), min(mp.mpf(1), hi_mpf(cos_a))))
    return v_odd_unit * (r_iv ** n) * int_sin_even_iv(n, cos_c)


def vol_two_balls_even_iv(n: int, ra_iv, rb_iv, d_iv, v_odd_unit, v_even_unit):
    if d_iv.a >= (ra_iv + rb_iv).b:
        return iv.mpf(0)
    diff_r = iv.fabs(ra_iv - rb_iv)
    if d_iv.b <= diff_r.a:
        r_min = ra_iv if ra_iv.b <= rb_iv.a else rb_iv
        return v_even_unit * (r_min ** n)
    ha = (d_iv * d_iv + ra_iv * ra_iv - rb_iv * rb_iv) / (iv.mpf(2) * d_iv)
    hb = d_iv - ha
    return vol_cap_even_iv(n, ra_iv, ha, v_odd_unit, v_even_unit) + vol_cap_even_iv(
        n, rb_iv, hb, v_odd_unit, v_even_unit
    )


def sphere_cap_prob_even_iv(n: int, c_iv, ratio_om):
    if c_iv.a >= 1:
        return iv.mpf(0)
    if c_iv.b <= -1:
        return iv.mpf(1)
    c_c = iv.mpf((max(mp.mpf(-1), lo_mpf(c_iv)), min(mp.mpf(1), hi_mpf(c_iv))))
    return ratio_om * int_sin_even_iv(n - 2, c_c)


# ---------------------------------------------------------------------------
# 3. 80-dps Prekopa-Leindler Log-Concave Two-Cap Bound & W3_int
# ---------------------------------------------------------------------------

def _make_Im_coeffs_iv(m: int):
    return [
        iv.mpf(((-1) ** j) * math.comb(m, j) * (1 << (m - j))) / iv.mpf(m + j + 1)
        for j in range(m + 1)
    ]


def _eval_Im_iv(m: int, coeffs, t_iv):
    if t_iv.a >= 1:
        return iv.mpf(0)
    d = iv.mpf(1) - t_iv
    if d.b <= 0:
        return iv.mpf(0)
    if d.a < 0:
        d = iv.mpf((mp.mpf(0), hi_mpf(d)))
    acc = iv.mpf(0)
    dpow = d ** (m + 1)
    for c in coeffs:
        acc = acc + c * dpow
        dpow = dpow * d
    return acc


def sphere_two_cap_xi_logconc_ub_iv(n: int, c_iv, cos_th_iv, coeffs_m, coeffs_m1, n_sub: int = 20):
    if c_iv.a >= 1 or cos_th_iv.b <= -1:
        return iv.mpf(0)
    cos_a = iv.sqrt((iv.mpf(1) + cos_th_iv) / iv.mpf(2))
    sin_a = iv.sqrt((iv.mpf(1) - cos_th_iv) / iv.mpf(2))
    if c_iv.a >= cos_a.b:
        return iv.mpf(0)
    tan_a = sin_a / cos_a
    sec2_a = iv.mpf(1) / (cos_a * cos_a)
    m = (n - 4) // 2

    x0 = iv.mpf(lo_mpf(c_iv))
    x1 = iv.mpf(hi_mpf(cos_a))
    if x1.b <= x0.a:
        return iv.mpf(0)

    nodes = [x0]
    for k in range(1, n_sub):
        frac = iv.mpf(k) / iv.mpf(n_sub)
        nodes.append(x0 + (x1 - x0) * frac * iv.sqrt(frac))
    nodes.append(x1)

    def eval_f_and_fp(xi):
        r2 = iv.mpf(1) - xi * xi
        if r2.b <= 0:
            return iv.mpf(0), iv.mpf(0)
        if r2.a < 0:
            r2 = iv.mpf((mp.mpf(0), hi_mpf(r2)))
        r = iv.sqrt(r2)
        t0 = xi * tan_a / r
        if t0.a >= 1:
            return iv.mpf(0), iv.mpf(0)
        if t0.b > 1:
            t0 = iv.mpf((lo_mpf(t0), mp.mpf(1)))
        Im = _eval_Im_iv(m, coeffs_m, t0)
        f_val = (r2 ** m) * r * Im
        w = iv.mpf(1) - xi * xi * sec2_a
        if w.a < 0:
            w = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(w))))
        Im1 = _eval_Im_iv(m - 1, coeffs_m1, t0)
        fp_val = -tan_a * (w ** m) - iv.mpf(2 * m) * xi * (r2 ** (m - 1)) * r * Im1
        return f_val, fp_val

    acc = iv.mpf(0)
    for k in range(n_sub):
        xa, xb = nodes[k], nodes[k + 1]
        h = xb - xa
        xm = (xa + xb) / iv.mpf(2)
        fm, fpm = eval_f_and_fp(xm)
        fa, _ = eval_f_and_fp(xa)
        seg_mon_hi = hi_mpf(fa * h)
        if fm.a > 0:
            lam = fpm / fm
            u = lam * h / iv.mpf(2)
            u_abs_hi = max(abs(lo_mpf(u)), abs(hi_mpf(u)))
            u_iv = iv.mpf(u_abs_hi)
            if u_abs_hi < mp.mpf("1e-12"):
                fac = h * (iv.mpf(1) + u_iv * u_iv / iv.mpf(5))
            else:
                fac = h * (iv.exp(u_iv) - iv.exp(-u_iv)) / (iv.mpf(2) * u_iv)
            seg_lc_hi = hi_mpf(fm * fac)
            acc = acc + iv.mpf(min(seg_lc_hi, seg_mon_hi))
        else:
            acc = acc + iv.mpf(seg_mon_hi)
    return (iv.mpf(n - 2) / iv.pi) * acc


def dawson_sankoff_union_lb_iv(e1_iv, e2_pairs_ub_iv):
    if e1_iv.b <= 0:
        return iv.mpf(0)
    if e2_pairs_ub_iv.b <= 0:
        return iv.mpf(min(mp.mpf(1), lo_mpf(e1_iv)))
    e1_mid = float(lo_mpf(e1_iv))
    e2_mid = float(hi_mpf(e2_pairs_ub_iv))
    k_opt = max(1, int(math.floor(2.0 * e2_mid / max(e1_mid, 1e-30))) + 1)
    best_a = mp.mpf(0)
    for k in sorted({1, max(1, k_opt - 1), k_opt, k_opt + 1}):
        kv = iv.mpf(k)
        val = (iv.mpf(2) / (kv + iv.mpf(1))) * e1_iv - (iv.mpf(2) / (kv * (kv + iv.mpf(1)))) * e2_pairs_ub_iv
        if lo_mpf(val) > best_a:
            best_a = lo_mpf(val)
    cs = (e1_iv * e1_iv) / (e1_iv + iv.mpf(2) * e2_pairs_ub_iv)
    if lo_mpf(cs) > best_a:
        best_a = lo_mpf(cs)
    return iv.mpf(min(mp.mpf(1), best_a))


def w3_nested_int_exact_iv(n: int, r_iv, shells_iv, v_odd_unit, v_even_unit, M_bins: int = 32, schedules=None):
    active = [(d_iv, cnt_iv) for d_iv, _, cnt_iv in shells_iv if d_iv.a < (iv.mpf(2) * r_iv).b]
    Vr = v_even_unit * (r_iv ** n)
    if not active:
        return iv.mpf(min(mp.mpf(1), lo_mpf(Vr)))
    if schedules is None:
        schedules = [[(M_bins, 1)]]
    inv_n = iv.mpf(1) / iv.mpf(n)
    edges = [iv.mpf(0)] + [r_iv * ((iv.mpf(j) / iv.mpf(M_bins)) ** inv_n) for j in range(1, M_bins)] + [r_iv]
    vols = [iv.mpf(0)] + [v_even_unit * (e ** n) for e in edges[1:]]
    needed_ks = sorted({ks for sc in schedules for ks, _ in sc})
    J_by_ks = {}
    for ks in needed_ks:
        rs_iv = edges[ks]
        J_arr = [iv.mpf(0)] * (M_bins + 1)
        for j in range(1, M_bins + 1):
            ej = edges[j]
            acc = iv.mpf(0)
            for d_iv, cnt_iv in active:
                if d_iv.a < (ej + rs_iv).b:
                    acc = acc + cnt_iv * vol_two_balls_even_iv(n, ej, rs_iv, d_iv, v_odd_unit, v_even_unit)
            J_arr[j] = acc
        J_by_ks[ks] = J_arr
    best_lb = mp.mpf(0)
    for sc in schedules:
        tot = iv.mpf(0)
        for i in range(M_bins):
            m_i = sum(d_inc for ks, d_inc in sc if ks >= i + 1)
            m_iv = iv.mpf(m_i)
            nu_i = vols[i + 1] - vols[i]
            dJ = iv.mpf(0)
            for ks, d_inc in sc:
                dJ = dJ + iv.mpf(d_inc) * (J_by_ks[ks][i + 1] - J_by_ks[ks][i])
            if dJ.a < 0:
                dJ = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(dJ))))
            mu_hi = hi_mpf(dJ / nu_i)
            k0 = int(mp.floor(mu_hi))
            k0_iv = iv.mpf(k0)
            psi_lb = (
                m_iv
                * (m_iv + iv.mpf(2) * k0_iv + iv.mpf(1) - iv.mpf(mu_hi))
                / ((m_iv + k0_iv) * (m_iv + k0_iv + iv.mpf(1)))
            )
            tot = tot + nu_i * psi_lb
        if lo_mpf(tot) > best_lb:
            best_lb = lo_mpf(tot)
    return iv.mpf(min(mp.mpf(1), best_lb))


def brunn_minkowski_concave_hull_iv(n: int, rs_iv: list, F_lb_arr: list, r_cov_iv, ends_at_rcov: bool = True):
    M = len(rs_iv) - 1
    inv_n = iv.mpf(1) / iv.mpf(n)
    F_mon = list(F_lb_arr)
    for k in range(1, M + 1):
        if F_mon[k] < F_mon[k - 1]:
            F_mon[k] = F_mon[k - 1]
    g_out = [lo_mpf(iv.mpf(F_mon[k]) ** inv_n) for k in range(M + 1)]
    best_slope_hi = None
    for k in range(M):
        if rs_iv[k].b < r_cov_iv.a:
            slope = (iv.mpf(1) - iv.mpf(g_out[k])) / (r_cov_iv - rs_iv[k])
            sh = hi_mpf(slope)
            if best_slope_hi is None or sh < best_slope_hi:
                best_slope_hi = sh
            g_sec = iv.mpf(1) - iv.mpf(best_slope_hi) * (r_cov_iv - rs_iv[k])
            if lo_mpf(g_sec) > g_out[k]:
                g_out[k] = lo_mpf(g_sec)
        elif rs_iv[k].a >= r_cov_iv.b:
            g_out[k] = mp.mpf(1)
    if ends_at_rcov:
        g_out[M] = mp.mpf(1)
    pts = [(float(rs_iv[k].mid), float(g_out[k]), k) for k in range(M + 1)]
    hull = []
    for x, y, idx in pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            if (y2 - y1) * (x - x2) <= (y - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append((x, y, idx))
    for h_i in range(len(hull) - 1):
        ia, ib = hull[h_i][2], hull[h_i + 1][2]
        if ib <= ia + 1:
            continue
        ra, rb = rs_iv[ia], rs_iv[ib]
        ga, gb = iv.mpf(g_out[ia]), iv.mpf(g_out[ib])
        for k in range(ia + 1, ib):
            lam = (rs_iv[k] - ra) / (rb - ra)
            g_ch = (iv.mpf(1) - lam) * ga + lam * gb
            if lo_mpf(g_ch) > g_out[k]:
                g_out[k] = lo_mpf(g_ch)
    F_bm = [lo_mpf(iv.mpf(g) ** n) for g in g_out]
    for k in range(1, M + 1):
        if F_bm[k] < F_bm[k - 1]:
            F_bm[k] = F_bm[k - 1]
    if ends_at_rcov:
        F_bm[M] = mp.mpf(1)
    return F_bm


# ---------------------------------------------------------------------------
# 4. 80-dps Closed-Form Solid-Harmonic Global Gram Matrix Engine (H_0 + H_12 + H_16)
# ---------------------------------------------------------------------------

def precompute_shifted_polys_iv(poly_0k: dict, poly_kk: dict):
    """
    Precompute exact iv polynomial coefficients in (z, u) for cap 'a' (x1=z, x2=z-d)
    and cap 'b' (x1=z+d, x2=z) for both R4 (d=2) and R6 (d=sqrt(6))!
    Wait: since d_R4 = 2 and d_R6 = sqrt(6) are FIXED constants across ALL pairs (ra, rb),
    we expand (z +- d)^p ONCE upfront in 80-dps iv!!
    This makes evaluating each (ra, rb) pair a tiny dot product against J[p][11+q]!!
    """
    d_map = {"R4": iv.mpf(2), "R6": iv.sqrt(iv.mpf(6))}
    shifted = {"R4": {"0k": {}, "kk": {}}, "R6": {"0k": {}, "kk": {}}}

    for sh_name, d_iv in d_map.items():
        # Precompute powers of d_iv and (-d_iv)
        dp = [iv.mpf(1)] * 33
        dmp = [iv.mpf(1)] * 33
        for m in range(1, 33):
            dp[m] = dp[m - 1] * d_iv
            dmp[m] = dmp[m - 1] * (-d_iv)

        # 0_k polynomials: monomial (p2, q) in (x2, u)
        for k in (12, 16):
            # Cap 'b': z = x2 -> already (p2, q)!
            cap_b = {mon: frac_to_iv(cf) for mon, cf in poly_0k[k].items()}
            # Cap 'a': z = x1 => x2 = z - d -> expand (z - d)^p2
            cap_a = {}
            for (p2, q), cf in poly_0k[k].items():
                cf_iv = frac_to_iv(cf)
                for r in range(p2 + 1):
                    key = (r, q)
                    term = cf_iv * iv.mpf(math.comb(p2, r)) * dmp[p2 - r]
                    cap_a[key] = cap_a[key] + term if key in cap_a else term
            # Multiply each (p, q) coeff by 23 / (23 + 2q); for cap 'b', absorb (-1)^p so J_b is positive [c_b, 1]!
            cap_a_w = [(p, q, cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_a.items()]
            cap_b_w = [(p, q, ((-1) ** p) * cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_b.items()]
            shifted[sh_name]["0k"][k] = (cap_a_w, cap_b_w)

        # k1_k2 polynomials: monomial (p1, p2, q) in (x1, x2, u)
        for (k1, k2) in [(12, 12), (12, 16), (16, 16)]:
            cap_a = {}
            cap_b = {}
            for (p1, p2, q), cf in poly_kk[sh_name][(k1, k2)].items():
                cf_iv = frac_to_iv(cf)
                # Cap 'a': x1 = z, x2 = z - d
                for r in range(p2 + 1):
                    key = (p1 + r, q)
                    term = cf_iv * iv.mpf(math.comb(p2, r)) * dmp[p2 - r]
                    cap_a[key] = cap_a[key] + term if key in cap_a else term
                # Cap 'b': x1 = z + d, x2 = z
                for r in range(p1 + 1):
                    key = (p2 + r, q)
                    term = cf_iv * iv.mpf(math.comb(p1, r)) * dp[p1 - r]
                    cap_b[key] = cap_b[key] + term if key in cap_b else term
            cap_a_w = [(p, q, cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_a.items()]
            cap_b_w = [(p, q, ((-1) ** p) * cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_b.items()]
            shifted[sh_name]["kk"][(k1, k2)] = (cap_a_w, cap_b_w)
            if k1 != k2:
                # Also store (16, 12): swap p1 <-> p2!
                cap_a2 = {}
                cap_b2 = {}
                for (p1, p2, q), cf in poly_kk[sh_name][(k1, k2)].items():
                    cf_iv = frac_to_iv(cf)
                    for r in range(p1 + 1):
                        key = (p2 + r, q)
                        term = cf_iv * iv.mpf(math.comb(p1, r)) * dmp[p1 - r]
                        cap_a2[key] = cap_a2[key] + term if key in cap_a2 else term
                    for r in range(p2 + 1):
                        key = (p1 + r, q)
                        term = cf_iv * iv.mpf(math.comb(p2, r)) * dp[p2 - r]
                        cap_b2[key] = cap_b2[key] + term if key in cap_b2 else term
                shifted[sh_name]["kk"][(k2, k1)] = (
                    [(p, q, cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_a2.items()],
                    [(p, q, ((-1) ** p) * cf * iv.mpf(23) / iv.mpf(23 + 2 * q)) for (p, q), cf in cap_b2.items()],
                )
    return shifted


def eval_cap_poly_iv(terms_w, R_iv, R_pows, J_tab, V23):
    acc = iv.mpf(0)
    for p, q, cf_w in terms_w:
        acc = acc + cf_w * R_pows[p + 2 * q + 24] * J_tab[p][11 + q]
    return V23 * acc


def get_pair_J_tables_iv(ra_iv, rb_iv, d_iv, p_max: int, M_max: int, deg_cap: int = 32):
    """
    Compute exact strictly-positive (J_a, J_b) tables on cap 'a' ([x_mid/ra, 1]) and
    reflected cap 'b' ([(d - x_mid)/rb, 1]) for B(0,ra) cap B(v,rb).
    Note: for all ra, rb <= sqrt(2) and d >= 2, x_mid in (0, d), so BOTH cap endpoints lie strictly in (0, 1)!
    """
    if d_iv.a >= (ra_iv + rb_iv).b:
        return None, None
    x_mid = (d_iv * d_iv + ra_iv * ra_iv - rb_iv * rb_iv) / (iv.mpf(2) * d_iv)
    ca = x_mid / ra_iv
    cb = (d_iv - x_mid) / rb_iv
    assert ca.a > 0 and cb.a > 0, f"Unexpected non-transverse cap: ca={ca}, cb={cb}"
    J_a = build_J_pos_cap_iv(ca, p_max, M_max, M_min=11, deg_cap=deg_cap) if ca.a < 1 else None
    J_b = build_J_pos_cap_iv(cb, p_max, M_max, M_min=11, deg_cap=deg_cap) if cb.a < 1 else None
    return J_a, J_b


def build_global_harmonic_gram_iv(rads0_iv, rads_h_iv, shifted, branch_data, V23, V24):
    """
    Build ONE global 80-dps outward-rounded Gram matrix M_global for basis:
      - l=0:  1_{B(0, r_i)}(y)                              (i = 0..K0-1)
      - l=12: 1_{B(0, r_j)}(y) * (|y| / r_j)^12 * U_12(hat{y})  (j = 0..Kh-1)
      - l=16: 1_{B(0, r_j)}(y) * (|y| / r_j)^16 * U_16(hat{y})  (j = 0..Kh-1)
    Wait: we normalize each basis function by dividing U_k(y) by r_j^k (so scale is O(1)),
    leaving the inner integral purely polynomial in |y|^k U_k(hat{y}) and dividing by r_a^{k1} * r_b^{k2}!
    """
    t0 = time.time()
    K0 = len(rads0_iv)
    Kh = len(rads_h_iv)
    n_tot = K0 + 2 * Kh

    N4_iv = iv.mpf(196560)
    N6_iv = iv.mpf(16773120)
    N8_iv = iv.mpf(398034000)
    d4_iv = iv.mpf(2)
    d6_iv = iv.sqrt(iv.mpf(6))
    d8_iv = iv.sqrt(iv.mpf(8))

    c4_sq = {k: frac_to_iv(Fraction(branch_data["c_k4_sq"][str(k)])) for k in (12, 16)}
    c4_c6 = {k: frac_to_iv(Fraction(branch_data["c_k4_ck6"][str(k)])) for k in (12, 16)}

    # Precompute powers of radii up to 64
    def rad_pows(r_iv, pmax=64):
        arr = [iv.mpf(1)] * (pmax + 1)
        for p in range(1, pmax + 1):
            arr[p] = arr[p - 1] * r_iv
        return arr

    r0_pows = [rad_pows(r, 42) for r in rads0_iv]
    rh_pows = [rad_pows(r, 60) for r in rads_h_iv]

    b_iv = [iv.mpf(0)] * n_tot
    for i in range(K0):
        b_iv[i] = V24 * r0_pows[i][24]

    M_iv = [[iv.mpf(0)] * n_tot for _ in range(n_tot)]

    # 1) 0-0 block (exact closed-form two-ball overlaps)
    for i in range(K0):
        for j in range(i, K0):
            val = b_iv[i]  # assumes rads0_iv sorted non-decreasing!
            for d_iv, cnt_iv in [(d4_iv, N4_iv), (d6_iv, N6_iv), (d8_iv, N8_iv)]:
                if d_iv.a < (rads0_iv[i] + rads0_iv[j]).b:
                    val = val + cnt_iv * vol_two_balls_even_iv(24, rads0_iv[i], rads0_iv[j], d_iv, V23, V24)
            M_iv[i][j] = M_iv[j][i] = val

    # 2) Diagonal v=0 for 12-12 and 16-16 blocks (0-12, 0-16, 12-16 vanish identically at v=0!)
    # int_{B(0, rm)} (|y|/ra)^k (|y|/rb)^k U_k(hat{y})^2 dy = (12/(12+k)) * V24 * rm^{24} * (rm^2/(ra*rb))^k * c_{k,4}^2
    for hi, k in enumerate((12, 16)):
        off = K0 + hi * Kh
        fac_k = (iv.mpf(12) / iv.mpf(12 + k)) * V24 * c4_sq[k]
        for i in range(Kh):
            for j in range(i, Kh):
                # rm = rads_h_iv[i] (sorted!)
                val = fac_k * rh_pows[i][24 + 2 * k] / (rh_pows[i][k] * rh_pows[j][k])
                M_iv[off + i][off + j] = M_iv[off + j][off + i] = val

    # 3) k1-k2 blocks ((12,12), (12,16), (16,16)) on R4 and R6 FIRST (populates J-table cache!)
    # Note: J_a, J_b for (ra, rb) also satisfy J_a(rb, ra) = reflected J_b(ra, rb) — we directly
    # cache exact J_tables by (sh_name, id(ra), id(rb)) so Loop 4 (0-k) reuses them with zero recomputation!
    max_rel_w = mp.mpf(0)
    J_cache = {}
    for sh_name, d_iv, cnt_iv in [("R4", d4_iv, N4_iv), ("R6", d6_iv, N6_iv)]:
        for i in range(Kh):
            ra = rads_h_iv[i]
            for j in range(i, Kh):
                rb = rads_h_iv[j]
                if d_iv.a >= (ra + rb).b:
                    continue
                J_a, J_b = get_pair_J_tables_iv(ra, rb, d_iv, p_max=32, M_max=27, deg_cap=32)
                J_cache[(sh_name, id(ra), id(rb))] = (J_a, J_b)
                for (h1, k1, h2, k2) in [(0, 12, 0, 12), (0, 12, 1, 16), (1, 16, 1, 16)]:
                    off1 = K0 + h1 * Kh
                    off2 = K0 + h2 * Kh
                    ca_w, cb_w = shifted[sh_name]["kk"][(k1, k2)]
                    ov = iv.mpf(0)
                    if J_a is not None:
                        ov = ov + eval_cap_poly_iv(ca_w, ra, rh_pows[i], J_a, V23)
                    if J_b is not None:
                        ov = ov + eval_cap_poly_iv(cb_w, rb, rh_pows[j], J_b, V23)
                    val = cnt_iv * ov / (rh_pows[i][k1] * rh_pows[j][k2])
                    M_iv[off1 + i][off2 + j] = M_iv[off1 + i][off2 + j] + val
                    if not (h1 == h2 and i == j):
                        M_iv[off2 + j][off1 + i] = M_iv[off2 + j][off1 + i] + val
                    w_rel = (hi_mpf(val) - lo_mpf(val)) / max(abs(mp.mpf(val.mid)), mp.mpf("1e-30"))
                    if w_rel > max_rel_w:
                        max_rel_w = w_rel

                    if i != j and h1 != h2:
                        ca2_w, cb2_w = shifted[sh_name]["kk"][(k2, k1)]
                        ov2 = iv.mpf(0)
                        if J_a is not None:
                            ov2 = ov2 + eval_cap_poly_iv(ca2_w, ra, rh_pows[i], J_a, V23)
                        if J_b is not None:
                            ov2 = ov2 + eval_cap_poly_iv(cb2_w, rb, rh_pows[j], J_b, V23)
                        val2 = cnt_iv * ov2 / (rh_pows[i][k2] * rh_pows[j][k1])
                        M_iv[off2 + i][off1 + j] = M_iv[off2 + i][off1 + j] + val2
                        M_iv[off1 + j][off2 + i] = M_iv[off1 + j][off2 + i] + val2

    # 4) 0-k blocks (k=12, 16) on R4 and R6 (reuses J_cache when available!)
    for sh_name, d_iv, cnt_iv, U_sh in [
        ("R4", d4_iv, N4_iv, c4_sq),
        ("R6", d6_iv, N6_iv, c4_c6),
    ]:
        for i in range(K0):
            ra = rads0_iv[i]
            for j in range(Kh):
                rb = rads_h_iv[j]
                if d_iv.a >= (ra + rb).b:
                    continue
                key_c = (sh_name, id(ra), id(rb))
                key_rev = (sh_name, id(rb), id(ra))
                if key_c in J_cache:
                    J_a, J_b = J_cache[key_c]
                elif key_rev in J_cache:
                    J_b, J_a = J_cache[key_rev]
                else:
                    J_a, J_b = get_pair_J_tables_iv(ra, rb, d_iv, p_max=16, M_max=19, deg_cap=16)
                for hi, k in enumerate((12, 16)):
                    off = K0 + hi * Kh
                    ca_w, cb_w = shifted[sh_name]["0k"][k]
                    ov = iv.mpf(0)
                    if J_a is not None:
                        ov = ov + eval_cap_poly_iv(ca_w, ra, r0_pows[i], J_a, V23)
                    if J_b is not None:
                        ov = ov + eval_cap_poly_iv(cb_w, rb, rh_pows[j], J_b, V23)
                    val = cnt_iv * U_sh[k] * ov / rh_pows[j][k]
                    M_iv[i][off + j] = M_iv[i][off + j] + val
                    M_iv[off + j][i] = M_iv[off + j][i] + val
                    w_rel = (hi_mpf(val) - lo_mpf(val)) / max(abs(mp.mpf(val.mid)), mp.mpf("1e-30"))
                    if w_rel > max_rel_w:
                        max_rel_w = w_rel

    print(f"  Built 80-dps global Solid-Harmonic Gram matrix ({n_tot}x{n_tot}, ZERO quadrature) in {time.time() - t0:.2f}s!")
    print(f"  Max relative 80-dps interval width across all harmonic overlaps: {mp.nstr(max_rel_w, 6)}")
    assert max_rel_w < mp.mpf("1e-35"), f"Interval width too wide: {max_rel_w}"
    return b_iv, M_iv, float(max_rel_w)


def eval_submatrix_w2_iv(b_iv, M_iv, idxs: list):
    """
    Given active basis indices `idxs` all supported in B_24(0, r), propose untrusted
    witness w via float64 linear solve, then rigorously evaluate
      lo((w^T b_iv)^2 / (w^T M_iv w))
    PURELY in 80-dps outward-rounded mpmath.iv!
    """
    m = len(idxs)
    b_f = np.array([float(b_iv[a].mid) for a in idxs], dtype=np.float64)
    M_f = np.array([[float(M_iv[a][b].mid) for b in idxs] for a in idxs], dtype=np.float64)
    d_f = np.sqrt(np.maximum(np.diag(M_f), 1e-300))
    Ms_f = M_f / np.outer(d_f, d_f)
    bs_f = b_f / d_f
    try:
        ws_f = np.linalg.solve(Ms_f + 1e-13 * np.eye(m), bs_f)
        w_f = ws_f / d_f
    except np.linalg.LinAlgError:
        w_f = np.ones(m, dtype=np.float64)
    # Convert w_f to EXACT point intervals (note: Cauchy-Schwarz holds for ANY real vector w!)
    w_iv = [iv.mpf(float(x)) for x in w_f]
    num = iv.mpf(0)
    for ii, a in enumerate(idxs):
        if b_iv[a].a != 0 or b_iv[a].b != 0:
            num = num + w_iv[ii] * b_iv[a]
    den = iv.mpf(0)
    for ii, a in enumerate(idxs):
        row_acc = iv.mpf(0)
        for jj, b_idx in enumerate(idxs):
            row_acc = row_acc + M_iv[a][b_idx] * w_iv[jj]
        den = den + w_iv[ii] * row_acc
    assert den.a > 0 and num.a > 0, f"Non-positive quadratic form: num={num}, den={den}"
    res = (num * num) / den
    return iv.mpf(min(mp.mpf(1), lo_mpf(res)))


# ---------------------------------------------------------------------------
# 5. Independent Quadrature Cross-Check of 80-dps Closed-Form Harmonic Integrals
# ---------------------------------------------------------------------------

def cross_check_closed_form_integrals(shifted, branch_data, V23):
    """Verify closed-form 80-dps 0-12, 0-16, 12-12, 12-16, 16-16 integrals against independent 2D quadrature."""
    def eval_gegenbauer(n: int, alpha: float, x):
        """Pure-NumPy three-term ultraspherical recurrence (SciPy-free)."""
        if n < 0:
            raise ValueError(f"Gegenbauer degree n must be >= 0, got {n}")
        is_scalar = np.ndim(x) == 0
        xa = np.asarray(x, dtype=np.float64)
        if n == 0:
            out = np.ones_like(xa, dtype=np.float64)
            return float(out) if is_scalar else out
        c0 = np.ones_like(xa, dtype=np.float64)
        c1 = (2.0 * float(alpha)) * xa
        if n == 1:
            return float(c1) if is_scalar else c1
        a_f = float(alpha)
        for m in range(2, n + 1):
            c2 = ((2.0 * (m + a_f - 1.0)) * xa * c1 - (m + 2.0 * a_f - 2.0) * c0) / float(m)
            c0, c1 = c1, c2
        return float(c1) if is_scalar else c1

    ra_f, rb_f, d_f = 1.35, 1.25, 2.0
    ra_iv, rb_iv, d_iv = iv.mpf("1.35"), iv.mpf("1.25"), iv.mpf(2)
    ra_p = [ra_iv ** m for m in range(60)]
    rb_p = [rb_iv ** m for m in range(60)]
    J_a, J_b = get_pair_J_tables_iv(ra_iv, rb_iv, d_iv, p_max=32, M_max=27)

    # 2D Gauss-Legendre reference (high order: 40 x 36)
    xs_u, wx_u = np.polynomial.legendre.leggauss(40)
    xs_u = 0.5 * (xs_u + 1.0)
    wx_u = 0.5 * wx_u
    ss_u, ws_u = np.polynomial.legendre.leggauss(36)
    ss_u = 0.5 * (ss_u + 1.0)
    ws_u = 0.5 * ws_u
    S22 = 23.0 * float(V23.mid)
    x_lo, x_hi = max(-ra_f, d_f - rb_f), min(ra_f, d_f + rb_f)
    x_mid = (d_f * d_f + ra_f * ra_f - rb_f * rb_f) / (2.0 * d_f)

    def quad_ref_0k(k):
        Ck1 = eval_gegenbauer(k, 11, 1.0)
        tot = 0.0
        for xa, xb, wh in [(x_lo, x_mid, "b"), (x_mid, x_hi, "a")]:
            xs = xa + (xb - xa) * xs_u
            wx = (xb - xa) * wx_u
            rmax2 = np.maximum(0.0, ra_f**2 - xs**2) if wh == "a" else np.maximum(0.0, rb_f**2 - (xs - d_f)**2)
            rho2 = rmax2[:, None] * ss_u[None, :]
            w2d = (0.5 * S22 * (rmax2[:, None] ** 11.5) * wx[:, None]) * ((ss_u[None, :] ** 10.5) * ws_u[None, :])
            y2 = np.sqrt((xs[:, None] - d_f) ** 2 + rho2)
            mu2 = (xs[:, None] - d_f) / y2
            tot += float(np.sum(w2d * (y2 ** k) * eval_gegenbauer(k, 11, mu2) / Ck1))
        return tot

    def quad_ref_kk(k1, k2):
        gam = {int(j): float(Fraction(s)) for j, s in branch_data["gamma_R4"][f"{k1}_{k2}"].items()}
        tot = 0.0
        for xa, xb, wh in [(x_lo, x_mid, "b"), (x_mid, x_hi, "a")]:
            xs = xa + (xb - xa) * xs_u
            wx = (xb - xa) * wx_u
            rmax2 = np.maximum(0.0, ra_f**2 - xs**2) if wh == "a" else np.maximum(0.0, rb_f**2 - (xs - d_f)**2)
            rho2 = rmax2[:, None] * ss_u[None, :]
            w2d = (0.5 * S22 * (rmax2[:, None] ** 11.5) * wx[:, None]) * ((ss_u[None, :] ** 10.5) * ws_u[None, :])
            y1 = np.sqrt(xs[:, None] ** 2 + rho2)
            y2 = np.sqrt((xs[:, None] - d_f) ** 2 + rho2)
            mu1 = xs[:, None] / y1
            mu2 = (xs[:, None] - d_f) / y2
            val = np.zeros_like(y1)
            for j, gj in gam.items():
                val += gj * (rho2 ** j) * (y1 ** (k1 - j)) * (y2 ** (k2 - j)) * eval_gegenbauer(k1 - j, 11 + j, mu1) * eval_gegenbauer(k2 - j, 11 + j, mu2)
            tot += float(np.sum(w2d * val))
        return tot

    max_err = 0.0
    for k in (12, 16):
        ca_w, cb_w = shifted["R4"]["0k"][k]
        v_iv = eval_cap_poly_iv(ca_w, ra_iv, ra_p, J_a, V23) + eval_cap_poly_iv(cb_w, rb_iv, rb_p, J_b, V23)
        v_q = quad_ref_0k(k)
        err = abs(float(v_iv.mid) - v_q) / abs(v_q)
        assert err < 1e-10, f"0-{k} mismatch: {float(v_iv.mid)} vs {v_q}"
        max_err = max(max_err, err)

    for (k1, k2) in [(12, 12), (12, 16), (16, 16)]:
        ca_w, cb_w = shifted["R4"]["kk"][(k1, k2)]
        v_iv = eval_cap_poly_iv(ca_w, ra_iv, ra_p, J_a, V23) + eval_cap_poly_iv(cb_w, rb_iv, rb_p, J_b, V23)
        v_q = quad_ref_kk(k1, k2)
        err = abs(float(v_iv.mid) - v_q) / abs(v_q)
        assert err < 1e-10, f"{k1}-{k2} mismatch: {float(v_iv.mid)} vs {v_q}"
        max_err = max(max_err, err)

    print(f"  [PASS] Independent 2D quadrature cross-check of ALL 5 closed-form harmonic blocks: max rel err = {max_err:.3e}!")
    return max_err


# ---------------------------------------------------------------------------
# 6. Main 80-dps Zero-MC Certification Runner
# ---------------------------------------------------------------------------

def main():
    t_all = time.time()
    print("=" * 88)
    print("PAPER #4: 80-DPS OUTWARD-ROUNDED ZERO-MC SOLID-HARMONIC CERTIFICATION OF LAMBDA_24")
    print("=" * 88)

    branch_data = json.loads((HERE / "exact_harmonic_branching_q.json").read_text())
    poly_0k, poly_kk = build_exact_overlap_polynomials(branch_data)
    shifted = precompute_shifted_polys_iv(poly_0k, poly_kk)

    V24 = vol_ball_even_iv(24, iv.mpf(1))
    V23 = vol_ball_odd_iv(23, iv.mpf(1))
    dfact21 = math.prod(range(1, 22, 2))
    ratio_om_24 = iv.mpf((1 << 11) * math.factorial(11)) / (iv.mpf(dfact21) * iv.pi)
    assert abs(sphere_cap_prob_even_iv(24, iv.mpf(0), ratio_om_24).mid - mp.mpf("0.5")) < mp.mpf("1e-70")

    quad_err = cross_check_closed_form_integrals(shifted, branch_data, V23)

    coeffs_10 = _make_Im_coeffs_iv(10)
    coeffs_9 = _make_Im_coeffs_iv(9)
    shells_24 = [
        (iv.mpf(2), iv.mpf(4), iv.mpf(196560)),
        (iv.sqrt(iv.mpf(6)), iv.mpf(6), iv.mpf(16773120)),
        (iv.sqrt(iv.mpf(8)), iv.mpf(8), iv.mpf(398034000)),
    ]
    N4 = iv.mpf(196560)
    N6 = iv.mpf(16773120)
    h4 = iv.mpf(1)
    h6 = iv.sqrt(iv.mpf(3) / iv.mpf(2))
    R_cov = iv.sqrt(iv.mpf(2))
    r_disj_sq = mp.mpf(4) / mp.mpf(3)

    M_grid = 800
    ts = [iv.mpf(1) + iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    rs = [iv.sqrt(t) for t in ts]

    # Choose 15 exact grid indices on t in [1.58, 2.00] for Solid-Harmonic W2!
    # Denser near t in [1.80, 2.00] where high-p moments concentrate; Brunn-Minkowski hull bridges smoothly.
    hw_grid_idxs = [464, 520, 576, 616, 648, 676, 700, 720, 738, 754, 768, 780, 790, 796, 800]
    eval_rads_iv = [rs[k] for k in hw_grid_idxs]
    inner_rads0_iv = [iv.mpf(x) / iv.mpf(100) for x in [62, 74, 86, 96, 104, 112, 120]]
    inner_radsh_iv = [iv.mpf(x) / iv.mpf(100) for x in [98, 108, 116, 122]]
    rads0_iv = inner_rads0_iv + eval_rads_iv
    rads_h_iv = inner_radsh_iv + eval_rads_iv
    K0_tot = len(rads0_iv)
    Kh_tot = len(rads_h_iv)
    print(f"  Global basis: K0={K0_tot} radial + Kh={Kh_tot} H_12 + Kh={Kh_tot} H_16 ({len(hw_grid_idxs)} eval radii on M={M_grid})")

    b_glob, M_glob, max_gram_rel_w = build_global_harmonic_gram_iv(
        rads0_iv, rads_h_iv, shifted, branch_data, V23, V24
    )

    # Evaluate Harmonic W2 at every eval radius in hw_grid_idxs (radial-only, H_12, and H_12+H_16)!
    hw_h0_map = {}
    hw_h12_map = {}
    hw_h1216_map = {}
    for pos_e, k_grid in enumerate(hw_grid_idxs):
        i0_max = len(inner_rads0_iv) + pos_e + 1
        ih_max = len(inner_radsh_iv) + pos_e + 1
        idxs_0 = list(range(i0_max))
        idxs_12 = idxs_0 + [K0_tot + j for j in range(ih_max)]
        idxs_1216 = idxs_12 + [K0_tot + Kh_tot + j for j in range(ih_max)]
        hw_h0_map[k_grid] = lo_mpf(eval_submatrix_w2_iv(b_glob, M_glob, idxs_0))
        hw_h12_map[k_grid] = lo_mpf(eval_submatrix_w2_iv(b_glob, M_glob, idxs_12))
        hw_h1216_map[k_grid] = lo_mpf(eval_submatrix_w2_iv(b_glob, M_glob, idxs_1216))

    print("  Selected 80-dps ZERO-QUADRATURE Solid-Harmonic W2 lower bounds on F(r):")
    for k_g in [560, 640, 680, 720, 760, 800]:
        if k_g in hw_h1216_map:
            print(f"    t={float(ts[k_g].mid):.3f}: H_12 >= {mp.nstr(hw_h12_map[k_g], 10)} | H_12+H_16 >= {mp.nstr(hw_h1216_map[k_g], 10)} (1-F <= {float(1 - hw_h1216_map[k_g]):.4e})")

    # Build full M=800 CDF lower and upper bounds in 80-dps iv!
    F_lb_h0 = [mp.mpf(0)] * (M_grid + 1)
    F_lb_h12 = [mp.mpf(0)] * (M_grid + 1)
    F_lb_h1216 = [mp.mpf(0)] * (M_grid + 1)
    F_ub_nopair = [mp.mpf(1)] * (M_grid + 1)
    P_in_ub_r4 = [mp.mpf(1)] * (M_grid + 1)
    F_lb_h0[0] = F_lb_h12[0] = F_lb_h1216[0] = lo_mpf(V24)
    F_ub_nopair[0] = hi_mpf(V24)

    pairs_r4 = [(iv.mpf(1) / iv.mpf(2), iv.mpf(4600)), (iv.mpf(1) / iv.mpf(4), iv.mpf(47104))]
    sched_simple = [[(32, 1)]]

    t_cdf = time.time()
    for k in range(1, M_grid + 1):
        r = rs[k]
        t_val = float(ts[k].mid)
        vb = vol_ball_even_iv(24, r)
        c4 = vol_cap_even_iv(24, r, h4, V23, V24)
        c6 = vol_cap_even_iv(24, r, h6, V23, V24)
        f_base = lo_mpf(vb - N4 * c4 - N6 * c6)

        if 1.48 <= t_val <= 1.76 and k % 4 == 0:
            fw3 = lo_mpf(w3_nested_int_exact_iv(24, r, shells_24, V23, V24, M_bins=32, schedules=sched_simple))
            if fw3 > f_base:
                f_base = fw3

        f0 = max(f_base, hw_h0_map[k]) if k in hw_h0_map else f_base
        f12 = max(f_base, hw_h12_map[k]) if k in hw_h12_map else f_base
        f1216 = max(f_base, hw_h1216_map[k]) if k in hw_h1216_map else f_base
        F_lb_h0[k] = max(F_lb_h0[k - 1], f0)
        F_lb_h12[k] = max(F_lb_h12[k - 1], f12)
        F_lb_h1216[k] = max(F_lb_h1216[k - 1], f1216)

        if ts[k].b <= r_disj_sq:
            F_ub_nopair[k] = min(mp.mpf(1), hi_mpf(vb - N4 * c4))
        else:
            F_ub_nopair[k] = min(mp.mpf(1), hi_mpf(vb))

        if t_val >= 1.33:
            c_sph = h4 / r
            e1 = N4 * sphere_cap_prob_even_iv(24, c_sph, ratio_om_24)
            e2_ub = iv.mpf(0)
            for cos_th, cnt in pairs_r4:
                thresh = iv.sqrt((iv.mpf(1) + cos_th) / iv.mpf(2))
                if c_sph.a < thresh.b:
                    p2_ub = sphere_two_cap_xi_logconc_ub_iv(24, c_sph, cos_th, coeffs_10, coeffs_9, n_sub=20)
                    e2_ub = e2_ub + (N4 * cnt / iv.mpf(2)) * p2_ub
            p_u_lb = dawson_sankoff_union_lb_iv(e1, e2_ub)
            p_in = iv.mpf(1) - p_u_lb
            P_in_ub_r4[k] = min(P_in_ub_r4[k - 1], max(mp.mpf(0), hi_mpf(p_in)))

    F_ub_sph = [mp.mpf(1)] * (M_grid + 1)
    F_ub_sph[0] = hi_mpf(V24)
    for k in range(M_grid):
        if ts[k + 1].b <= r_disj_sq:
            F_ub_sph[k + 1] = F_ub_nopair[k + 1]
        else:
            dV = V24 * ((rs[k + 1] ** 24) - (rs[k] ** 24))
            nxt = iv.mpf(F_ub_sph[k]) + dV * iv.mpf(P_in_ub_r4[k])
            F_ub_sph[k + 1] = min(mp.mpf(1), hi_mpf(nxt), F_ub_nopair[k + 1])

    for k in range(M_grid - 1, -1, -1):
        F_ub_nopair[k] = min(F_ub_nopair[k], F_ub_nopair[k + 1])
        F_ub_sph[k] = min(F_ub_sph[k], F_ub_sph[k + 1])

    F_lb_h0_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_h0, R_cov, ends_at_rcov=True)
    F_lb_h12_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_h12, R_cov, ends_at_rcov=True)
    F_lb_h1216_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_h1216, R_cov, ends_at_rcov=True)

    for k in range(M_grid + 1):
        assert F_lb_h1216_bm[k] <= F_ub_sph[k] + mp.mpf("1e-60"), f"CDF violation at k={k}!"
    print(f"  Built 80-dps CDF bounds (M={M_grid}) & verified F_lb <= F_ub at all {M_grid+1} points in {time.time() - t_cdf:.2f}s!")

    dt = iv.mpf(1) / iv.mpf(M_grid)
    I0 = iv.mpf(1) - V24 / iv.mpf(13)
    G_lb_sph = (I0 + sum((iv.mpf(1) - iv.mpf(F_ub_sph[k + 1])) * dt for k in range(M_grid))) / iv.mpf(24)
    G_ub_h12 = (I0 + sum((iv.mpf(1) - iv.mpf(F_lb_h12_bm[k])) * dt for k in range(M_grid))) / iv.mpf(24)
    G_ub_h1216 = (I0 + sum((iv.mpf(1) - iv.mpf(F_lb_h1216_bm[k])) * dt for k in range(M_grid))) / iv.mpf(24)

    print(f"  [PASS] 80-dps G(Lambda_24) enclosure:")
    print(f"         G_lb (Sphere-DS R_4):             >= {mp.nstr(lo_mpf(G_lb_sph), 12)}")
    print(f"         G_ub (H_12 + W3_int + BM):        <= {mp.nstr(hi_mpf(G_ub_h12), 12)}")
    print(f"         G_ub (H_12+H_16 + W3_int + BM):   <= {mp.nstr(hi_mpf(G_ub_h1216), 12)}  (Paper 04: 0.06648346; McCullough exact: 0.06575238!)")
    assert lo_mpf(G_lb_sph) <= mp.mpf("0.06575239") <= hi_mpf(G_ub_h1216)

    # Zero-wrapping continuous Stieltjes certification over real intervals [p_lo, p_hi]
    def certify_interval(p_lo, p_hi, F_lb_arr, F_ub_arr, step_stride=1, a_override=None):
        pa = iv.mpf(p_lo)
        pb = iv.mpf(p_hi)
        sa = pa / iv.mpf(2)
        sb = pb / iv.mpf(2)
        a0 = iv.mpf(a_override) if a_override is not None else iv.mpf(48) * (pa + iv.mpf(22)) / (iv.mpf(25) * (pa + iv.mpf(24)))
        delta_01 = iv.mpf(12) * V24 * (a0 / (iv.mpf(11) + sb) - iv.mpf(1) / (iv.mpf(12) + sb))

        def phi_L(t):
            return (t ** (sa - iv.mpf(1))) * (t - a0)

        def phi_R(t):
            return (t ** (sb - iv.mpf(1))) * (t - a0)

        def phi(t):
            if t.b <= a0.a:
                return phi_L(t)
            if t.a >= a0.b:
                return phi_R(t)
            v1, v2 = phi_L(t), phi_R(t)
            return iv.mpf((min(lo_mpf(v1), lo_mpf(v2)), max(hi_mpf(v1), hi_mpf(v2))))

        # Pointwise upper envelope Phi(t) = max_{s in [sa, sb]} phi_s(t) = phi_L(t) on [1, a0], phi_R(t) on [a0, 2].
        # Unimodal on [1, 2] with global minimum at t0 = a0 * (pa - 2) / pa < a0!
        t0_iv = a0 * (pa - iv.mpf(2)) / pa
        assert a0.a >= 1 and t0_iv.b < a0.a, f"Envelope invariant violated: a0={a0}, t0={t0_iv}"
        idxs = list(range(0, M_grid, step_stride))
        if idxs[-1] != M_grid:
            idxs.append(M_grid)
        acc = iv.mpf(0)
        for j in range(len(idxs) - 1):
            i0, i1 = idxs[j], idxs[j + 1]
            ta, tb = ts[i0], ts[i1]
            flb, fub = iv.mpf(F_lb_arr[i0]), iv.mpf(F_ub_arr[i1])
            if tb.b <= t0_iv.a:
                acc = acc + (phi_L(tb) - phi_L(ta)) * fub
            elif ta.a >= t0_iv.b:
                acc = acc + (phi(tb) - phi(ta)) * flb
            else:
                t0_c = iv.mpf((max(lo_mpf(ta), lo_mpf(t0_iv)), min(hi_mpf(tb), hi_mpf(t0_iv))))
                acc = acc + phi_L(t0_c) * (fub - flb) - phi_L(ta) * fub + phi(tb) * flb
        delta_12 = -phi_R(iv.mpf(2)) + phi_L(iv.mpf(1)) * V24 + acc
        pref_lo = iv.mpf(25) * pa * (iv.mpf(24) + pa) / iv.mpf(14352)
        return pref_lo * (delta_01 + delta_12)

    print("\n  Selected 80-dps pointwise lower bounds on kappa_p(Lambda_24):")
    print(f"  {'p':>4} | {'H_12+BM+DS':>14} | {'H_12+H_16+BM+DS':>16} | {'c_p lb':>14} | {'Status'}")
    point_table = []
    for p_val in [1, 2, 4, 8, 16, 24, 32, 40, 42, 45, 50, 54, 56, 58, 60, 61, 62, 65, 80]:
        pv = mp.mpf(p_val)
        k12 = lo_mpf(certify_interval(pv, pv, F_lb_h12_bm, F_ub_sph))
        k1216 = lo_mpf(certify_interval(pv, pv, F_lb_h1216_bm, F_ub_sph))
        c1216 = lo_mpf(iv.mpf(k1216) / iv.mpf(24))
        st = "CERTIFIED (H12+H16)" if k1216 > 0 else "inconclusive (lb)"
        print(f"  {p_val:4d} | {float(k12):+14.5e} | {float(k1216):+16.5e} | {float(c1216):+14.5e} | {st}")
        point_table.append({
            "p": p_val,
            "kappa_lb_h12": mp.nstr(k12, 10),
            "kappa_lb_h1216": mp.nstr(k1216, 10),
            "c_p_lb_h1216": mp.nstr(c1216, 10),
            "certified_h1216": bool(k1216 > 0),
        })

    def find_pmax(F_lb_arr, F_ub_arr):
        lo, hi = mp.mpf(40), mp.mpf(75)
        for _ in range(30):
            mid = (lo + hi) / 2
            if lo_mpf(certify_interval(mid, mid, F_lb_arr, F_ub_arr)) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    pmax_h12 = find_pmax(F_lb_h12_bm, F_ub_sph)
    pmax_h1216_nopair = find_pmax(F_lb_h1216_bm, F_ub_nopair)
    pmax_h1216 = find_pmax(F_lb_h1216_bm, F_ub_sph)
    print(f"\n  Pointwise 80-dps certified p_max:")
    print(f"    H_12 + BM + Sphere-DS:         {mp.nstr(pmax_h12, 8)}")
    print(f"    H_12+H_16 + BM + nopair F_ub:  {mp.nstr(pmax_h1216_nopair, 8)}")
    print(f"    H_12+H_16 + BM + Sphere-DS:    {mp.nstr(pmax_h1216, 8)}")

    # Continuous real-p adaptive certification on [0.01, p_cont]! (Combined with exact Jensen-Lyapunov on (0, 2]!)
    def certify_cont(p_hi_val, F_lb_arr, F_ub_arr):
        pts = [mp.mpf("0.01")]
        cur = mp.mpf("1.0")
        p_hi = mp.mpf(p_hi_val)
        while cur < p_hi:
            pts.append(cur)
            cur += mp.mpf("1.0")
        pts.append(p_hi)
        min_k = None
        n_boxes = 0
        for j in range(len(pts) - 1):
            stack = [(pts[j], pts[j + 1], 0)]
            while stack:
                a0, b0, dep = stack.pop()
                stride = 2 if dep < 2 else 1
                kb = certify_interval(a0, b0, F_lb_arr, F_ub_arr, step_stride=stride)
                if lo_mpf(kb) > 0:
                    n_boxes += 1
                    if min_k is None or lo_mpf(kb) < min_k:
                        min_k = lo_mpf(kb)
                else:
                    assert dep < 10, f"Failed on [{a0}, {b0}]: {lo_mpf(kb)}"
                    m0 = (a0 + b0) / 2
                    stack.append((a0, m0, dep + 1))
                    stack.append((m0, b0, dep + 1))
        return n_boxes, float(min_k)

    p_cont_h12 = f"{math.floor((float(pmax_h12) - 0.15) * 2.0) / 2.0:.1f}"
    p_cont_h1216 = f"{math.floor((float(pmax_h1216) - 0.15) * 2.0) / 2.0:.1f}"
    nb_12, mk_12 = certify_cont(p_cont_h12, F_lb_h12_bm, F_ub_sph)
    print(f"  [PASS] 80-dps CERTIFIED kappa_p(Lambda_24) > 0 FOR ALL REAL p in (0, {p_cont_h12}] (H_12, {nb_12} boxes, min_lb={mk_12:+.4e})!")
    nb_1216, mk_1216 = certify_cont(p_cont_h1216, F_lb_h1216_bm, F_ub_sph)
    print(f"  [PASS] 80-dps CERTIFIED kappa_p(Lambda_24) > 0 FOR ALL REAL p in (0, {p_cont_h1216}] (H_12+H_16, {nb_1216} boxes, min_lb={mk_1216:+.4e})!")

    # DELIBERATE NEGATIVE CONTROLS (MUST FAIL!)
    print("\n  Running deliberate negative controls:")
    nc_fake_a = lo_mpf(certify_interval(mp.mpf(2), mp.mpf(2), F_lb_h1216_bm, F_ub_sph, a_override=mp.mpf("1.50")))
    assert nc_fake_a < 0, f"Negative control A failed: expected < 0, got {nc_fake_a}"
    print(f"  [PASS] Negative control A: artificial threshold a=1.50 at p=2 fails closed (lb={float(nc_fake_a):+.4e} < 0)!")

    nc_p80 = lo_mpf(certify_interval(mp.mpf(80), mp.mpf(80), F_lb_h1216_bm, F_ub_sph))
    assert nc_p80 < 0, f"Negative control B failed: expected < 0 at p=80, got {nc_p80}"
    print(f"  [PASS] Negative control B: p=80 fails closed as inconclusive (lb={float(nc_p80):+.4e} < 0)!")

    nc_rad_p45 = lo_mpf(certify_interval(mp.mpf(45), mp.mpf(45), F_lb_h0_bm, F_ub_sph))
    assert nc_rad_p45 < 0, f"Negative control C failed: radial-only should fail at p=45, got {nc_rad_p45}"
    print(f"  [PASS] Negative control C: radial-only H_0 basis fails closed at p=45 (lb={float(nc_rad_p45):+.4e} < 0; harmonics essential!)")

    receipt = {
        "track": "FMP-3",
        "precision_dps": 80,
        "zero_monte_carlo": True,
        "zero_numerical_quadrature": True,
        "zero_fourier_truncation": True,
        "zero_external_hole_tables_for_finite_p": True,
        "M_grid": M_grid,
        "global_basis_sizes": {"K0": K0_tot, "Kh_12": Kh_tot, "Kh_16": Kh_tot, "n_eval_radii": len(hw_grid_idxs)},
        "max_harmonic_gram_rel_width": max_gram_rel_w,
        "independent_2d_quad_parity_max_rel_err": quad_err,
        "G_enclosure_80dps": {
            "G_lb_sphere_ds_r4": mp.nstr(lo_mpf(G_lb_sph), 15),
            "G_ub_h12_w3_bm": mp.nstr(hi_mpf(G_ub_h12), 15),
            "G_ub_h1216_w3_bm": mp.nstr(hi_mpf(G_ub_h1216), 15),
            "paper04_G_ub_ref": "0.0664834578976174",
            "mccullough_exact_ref": "0.06575238",
        },
        "continuous_lp_certification_80dps": {
            "paper04_continuous_ref": [0.0, 41.5],
            "p_max_pointwise_h12": float(pmax_h12),
            "continuous_certified_h12": [0.0, float(p_cont_h12)],
            "boxes_h12": nb_12,
            "min_kappa_lb_h12": mk_12,
            "p_max_pointwise_h1216_nopair": float(pmax_h1216_nopair),
            "p_max_pointwise_h1216": float(pmax_h1216),
            "continuous_certified_h1216": [0.0, float(p_cont_h1216)],
            "boxes_h1216": nb_1216,
            "min_kappa_lb_h1216": mk_1216,
        },
        "point_table": point_table,
        "negative_controls": {
            "artificial_threshold_a_1p50_at_p2_lb": float(nc_fake_a),
            "p80_fails_closed_lb": float(nc_p80),
            "radial_only_h0_fails_at_p45_lb": float(nc_rad_p45),
            "all_passed": True,
        },
        "wall_seconds": round(time.time() - t_all, 3),
    }
    out_path = HERE / "fmp3_leech_59_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\nALL 80-DPS CERTIFICATES + NEGATIVE CONTROLS PASSED in {time.time() - t_all:.2f}s!")
    print(f"Saved receipt: {out_path}")


if __name__ == "__main__":
    main()
