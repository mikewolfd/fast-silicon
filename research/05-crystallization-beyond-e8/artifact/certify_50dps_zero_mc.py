#!/usr/bin/env python3
"""
100% Rigorous 50-Digit Outward-Rounded (mpmath.iv) Zero-MC Certification Suite
for Paper #4 ("Where Optimal Lattices Break").

ZERO Monte Carlo, ZERO truncation, ZERO uncertified quadrature, ZERO external hole tables!

Methods certified in 50-digit outward-rounded interval arithmetic (mpmath.iv):
  1. Exact Telescoping Nested-Ball Integer-Weighted Jensen (W3_int):
       Partition B_n(0, r) into equal-volume annuli; exact cumulative weighted overlap J_w(e_j)
       computed in closed form via two-ball intersections (zero quadrature, zero bin-endpoint slack),
       combined with the exact piecewise-linear integer convex hull psi_m(mu).
  2. Exact Nested-Ball Optimal-Kernel Primal Cauchy-Schwarz (W2_ball):
       Exact closed-form two-ball Gram matrix M_ab in 50-dps iv; zero quadrature.
  3. Exact 50-dps Brunn-Minkowski Concave Hull on r -> F_Lambda(r)^{1/n}.
  4. Exact 50-dps Prekopa-Leindler Log-Concave Sphere-by-Sphere Dawson-Sankoff upper bound on F(r):
       Using the rotated two-cap integral
         P_2(n, c, cos_theta) = ((n - 2) / pi) * int_c^{cos a} f(xi) d xi,
       where f(xi) = (1 - xi^2)^{(n-3)/2} * I_{(n-4)/2}(xi * tan a / sqrt(1 - xi^2)) is
       log-concave by Prekopa's theorem (1971/1973), yielding a 100% rigorous O(h^2) midpoint-tangent
       exponential upper bound.
  5. Exact integer verification of the 2-line covering-radius sublattice containment
       (2^{1/4} BW_16) (+) (2^{1/4} BW_16) subset BW_32 subset L_5,
       yielding R_cov^2(BW_32) <= 6 and R_cov^2(L_5) <= 6 * 2^{5/16}.
  6. 50-dps outward-rounded verification of the 32D Charlier-Poisson degree-d (d = 1..4)
       polynomial-moment barrier integrals.
"""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import mpmath as mp
from mpmath import iv
import numpy as np

HERE = Path(__file__).resolve().parent

iv.dps = 50
mp.mp.dps = 50


def lo_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.a._mpi_[0])


def hi_mpf(x_iv) -> mp.mpf:
    return mp.mpf(x_iv.b._mpi_[1])


# ---------------------------------------------------------------------------
# 50-dps Outward-Rounded Exact Geometric Primitives (ZERO Quadrature Error)
# ---------------------------------------------------------------------------

def vol_ball_even_iv(n: int, r_iv):
    m = n // 2
    fact = iv.mpf(1)
    for k in range(2, m + 1):
        fact = fact * iv.mpf(k)
    return (iv.pi ** m / fact) * (r_iv ** n)


def vol_ball_odd_iv(n_odd: int, r_iv):
    m = (n_odd + 1) // 2
    dfact = iv.mpf(1)
    for k in range(1, n_odd + 1, 2):
        dfact = dfact * iv.mpf(k)
    return (iv.mpf(2) ** m * (iv.pi ** (m - 1)) / dfact) * (r_iv ** n_odd)


def int_sin_even_iv(two_k: int, cos_a):
    if cos_a.a >= 1:
        return iv.mpf(0)
    if cos_a.b <= -1:
        num = iv.pi
        for j in range(1, two_k // 2 + 1):
            num = num * iv.mpf(2 * j - 1) / iv.mpf(2 * j)
        return num
    s2 = iv.mpf(1) - cos_a * cos_a
    if s2.b <= 0:
        return iv.mpf(0)
    if s2.a < 0:
        s2 = iv.mpf((mp.mpf(0), hi_mpf(s2)))
    sin_a = iv.sqrt(s2)
    alpha = iv.atan2(sin_a, cos_a)
    I = alpha
    s_pow = sin_a
    for j in range(1, two_k // 2 + 1):
        I = (iv.mpf(2 * j - 1) / iv.mpf(2 * j)) * I - (cos_a * s_pow) / iv.mpf(2 * j)
        s_pow = s_pow * s2
    return I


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
    """Exact closed-form volume of B_n(0, ra) cap B_n(v, rb) at center distance d = ||v||."""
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
# 50-dps Prekopa Log-Concave Two-Cap Probability Upper Bound
# ---------------------------------------------------------------------------

def _make_Im_coeffs_iv(m: int):
    return [
        iv.mpf(((-1) ** j) * math.comb(m, j) * (2 ** (m - j))) / iv.mpf(m + j + 1)
        for j in range(m + 1)
    ]


def _eval_Im_iv(m: int, coeffs, t_iv):
    """Exact int_t^1 (1 - s^2)^m ds via d = 1 - t (zero cancellation as t -> 1)."""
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
    """
    100% rigorous outward-rounded UPPER BOUND on P_{S^{n-1}}(u.e1 >= c AND u.e2 >= c)
    where e1.e2 = cos_th > -1, using the orthogonal rotation (xi, eta) = R_a (x, y):
      P_2 = ((n - 2) / pi) * int_c^{cos a} f(xi) d xi,
      f(xi) = int_{xi*tan a}^{sqrt(1 - xi^2)} (1 - xi^2 - eta^2)^m d eta
            = (1 - xi^2)^{m + 1/2} * I_m(xi * tan a / sqrt(1 - xi^2)),  m = (n - 4) // 2.
    Because log((1 - xi^2 - eta^2)^m) has strictly negative definite Hessian on the convex domain
    D = {xi^2 + eta^2 < 1, eta >= xi*tan a}, Prekopa's theorem (1971/1973) guarantees f(xi) is
    log-concave on (0, cos a). Therefore on every subinterval [xa, xb] with midpoint xm:
      f(xi) <= f(xm) * exp((f'(xm)/f(xm)) * (xi - xm)),
    giving a 100% rigorous O(h^2) upper bound (also capped by elementary monotone f(xa)*h).
    """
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
        xa = nodes[k]
        xb = nodes[k + 1]
        h = xb - xa
        xm = (xa + xb) / iv.mpf(2)
        fm, fpm = eval_f_and_fp(xm)
        fa, _ = eval_f_and_fp(xa)
        seg_mon_hi = hi_mpf(fa * h)
        if fm.a > 0:
            lam = fpm / fm
            u = lam * h / iv.mpf(2)
            # sinh(u)/u is even and strictly increasing in |u|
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


# ---------------------------------------------------------------------------
# Exact Telescoping Nested-Ball Integer-Weighted Jensen (W3_int) & W2_ball
# ---------------------------------------------------------------------------

def w3_nested_int_exact_iv(n: int, r_iv, shells_iv, v_odd_unit, v_even_unit,
                           M_bins: int = 32, schedules=None):
    """
    100% rigorous 50-dps exact (zero bin-endpoint slack, zero quadrature) LOWER BOUND on F_Lambda(r).
    For any nested-ball integer weight w(y) = sum_s d_s * 1_{B(0, r_s)}(y) with d_s in Z_{>=1}
    and r_s = r * (k_s / M_bins)^{1/n} aligning with equal-volume annulus edges e_j:
      - w(y) == m_i in Z_{>=1} is constant on annulus A_i = B(0, e_{i+1}) \\ B(0, e_i),
      - S(y) = sum_{v != 0} w(y - v) is a nonnegative integer random variable,
      - Exact annulus mean is mu_i = (J_w(e_{i+1}) - J_w(e_i)) / Vol(A_i), where
        J_w(e_j) = sum_s d_s * J(e_j, r_s) uses closed-form two-ball overlaps.
    """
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


def w2_nested_balls_zero_quad_iv(n: int, r_iv, shells_iv, v_odd_unit, v_even_unit, K_balls: int = 10):
    """100% rigorous zero-quadrature 50-dps Nested-Ball Optimal-Kernel Primal Cauchy-Schwarz."""
    active = [(d_iv, cnt_iv) for d_iv, _, cnt_iv in shells_iv if d_iv.a < (iv.mpf(2) * r_iv).b]
    Vr = v_even_unit * (r_iv ** n)
    if not active:
        return iv.mpf(min(mp.mpf(1), lo_mpf(Vr)))

    inv_n = iv.mpf(1) / iv.mpf(n)
    rads = [r_iv * ((iv.mpf(k) / iv.mpf(K_balls)) ** inv_n) for k in range(1, K_balls)] + [r_iv]
    b_iv = [v_even_unit * (rk ** n) for rk in rads]

    M_iv = [[iv.mpf(0)] * K_balls for _ in range(K_balls)]
    for a in range(K_balls):
        for b in range(a, K_balls):
            val = b_iv[a]
            for d_iv, cnt_iv in active:
                if d_iv.a < (rads[a] + rads[b]).b:
                    val = val + cnt_iv * vol_two_balls_even_iv(n, rads[a], rads[b], d_iv, v_odd_unit, v_even_unit)
            M_iv[a][b] = M_iv[b][a] = val

    b_f = np.array([float(x.mid) for x in b_iv], dtype=np.float64)
    M_f = np.array([[float(M_iv[a][b].mid) for b in range(K_balls)] for a in range(K_balls)], dtype=np.float64)
    try:
        w_f = np.linalg.solve(M_f + 1e-13 * np.diag(np.diag(M_f)), b_f)
    except np.linalg.LinAlgError:
        w_f = np.ones(K_balls, dtype=np.float64)
    w_iv = [iv.mpf(float(x)) for x in w_f]

    num = iv.mpf(0)
    for a in range(K_balls):
        num = num + w_iv[a] * b_iv[a]
    den = iv.mpf(0)
    for a in range(K_balls):
        row_acc = iv.mpf(0)
        for b in range(K_balls):
            row_acc = row_acc + M_iv[a][b] * w_iv[b]
        den = den + w_iv[a] * row_acc

    if den.a <= 0 or num.a <= 0:
        return iv.mpf(0)
    res = (num * num) / den
    return iv.mpf(min(mp.mpf(1), lo_mpf(res)))


def brunn_minkowski_concave_hull_iv(n: int, rs_iv: list, F_lb_arr: list, r_cov_iv, ends_at_rcov: bool = False):
    M = len(rs_iv) - 1
    inv_n = iv.mpf(1) / iv.mpf(n)
    F_mon = list(F_lb_arr)
    for k in range(1, M + 1):
        if F_mon[k] < F_mon[k - 1]:
            F_mon[k] = F_mon[k - 1]
    g_out = [lo_mpf(iv.mpf(F_mon[k]) ** inv_n) for k in range(M + 1)]

    # 1) Secants to (r_cov, 1)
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
        # else: rs_iv[k] straddles r_cov_iv; conservatively leave g_out[k] unchanged
    if ends_at_rcov:
        assert rs_iv[M].b >= r_cov_iv.a, "ends_at_rcov=True requires grid endpoint rs_iv[M] to reach r_cov_iv"
        g_out[M] = mp.mpf(1)

    # 2) Upper concave hull chords verified in 50-dps iv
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
        ia = hull[h_i][2]
        ib = hull[h_i + 1][2]
        if ib <= ia + 1:
            continue
        ra = rs_iv[ia]
        rb = rs_iv[ib]
        ga = iv.mpf(g_out[ia])
        gb = iv.mpf(g_out[ib])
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
# EXACT INTEGER VERIFICATION OF THE 2-LINE 32D COVERING-RADIUS SUBLATTICE BOUND
# ---------------------------------------------------------------------------

def verify_bw16_sublattice_covering_bound():
    """
    Exact integer proof (zero floats) that M_int = Phi_+(BW_16^int) (+) Phi_-(BW_16^int) subset L_0,
    where Phi_+(y) = (Psi y, Psi y), Phi_-(y) = (Psi y, -Psi y), Psi = I_8 otimes [[1,-1],[1,1]].
    Since ||Phi_+-(y)||^2 = 4 ||y||^2 and R_cov^2(BW_16^int) = 6, this proves in 2 lines:
      R_cov^2(BW_32) <= 48 / 8 = 6,   R_cov^2(L_5) <= 6 * 2^{5/16}.
    """
    def rm_rows(r: int, m: int):
        n = 1 << m
        rows = [[1] * n]
        for deg in range(1, r + 1):
            for comb in itertools.combinations(range(m), deg):
                rows.append([1 if all((i >> k) & 1 for k in comb) else 0 for i in range(n)])
        return rows

    G25 = rm_rows(2, 5)
    G14 = rm_rows(1, 4)
    G34 = rm_rows(3, 4)

    def in_L0(v):
        p = v[0] & 1
        if any((x & 1) != p for x in v):
            return False
        w = [x - p for x in v]
        b = [(x >> 1) & 1 for x in w]
        for row in G25:
            if sum(a * c for a, c in zip(b, row)) & 1:
                return False
        z = [(x - 2 * c) >> 2 for x, c in zip(w, b)]
        return (sum(z) & 1) == 0

    def apply_psi(y):
        out = [0] * 16
        for k in range(8):
            a, b = y[2 * k], y[2 * k + 1]
            out[2 * k] = a - b
            out[2 * k + 1] = a + b
        return out

    bw16_gens = (
        G14
        + [[2 * x for x in row] for row in G34]
        + [[4 if j == i else 0 for j in range(16)] for i in range(16)]
    )
    for g in bw16_gens:
        pg = apply_psi(g)
        vp = pg + pg
        vm = pg + [-x for x in pg]
        assert sum(x * x for x in vp) == 4 * sum(x * x for x in g)
        assert sum(x * x for x in vm) == 4 * sum(x * x for x in g)
        assert sum(a * b for a, b in zip(vp, vm)) == 0
        assert in_L0(vp) and in_L0(vm)

    print("  [PASS] Exact integer check: Phi_+(BW_16^int) (+) Phi_-(BW_16^int) subset L_0 = sqrt(8)*BW_32")
    print("         => R_cov^2(BW_32) <= 6 and R_cov^2(L_5) <= 6 * 2^{5/16} = 7.45114687 (zero MC)!")
    return {"bw16_generators_verified": len(bw16_gens), "R_cov_sq_ub_BW32": 6.0, "R_cov_sq_ub_L5_exact": "6 * 2^(5/16)"}


# ---------------------------------------------------------------------------
# CERTIFICATE 1: LEECH LATTICE LAMBDA_24 (50-dps ZERO-MC)
# ---------------------------------------------------------------------------

def certify_leech_50dps(M_grid: int = 800):
    t0 = time.time()
    print("=" * 88)
    print(f"CERTIFICATE 1: LEECH LATTICE LAMBDA_24 (50-dps outward-rounded, ZERO MC, M={M_grid})")
    print("=" * 88)

    assert 1 + 196560 // 2 + 16773120 // 2 + 398034000 // 48 == (1 << 24)
    assert 2 + 2 * 4600 + 2 * 47104 + 93150 == 196560
    assert 32 + 9200 * 4 + 94208 * 1 == (196560 * 16) // 24
    assert 512 + 9200 * 16 + 94208 * 1 == (3 * 196560 * 256) // (24 * 26)
    assert 8192 + 9200 * 64 + 94208 * 1 == (15 * 196560 * 4096) // (24 * 26 * 28)

    V24 = vol_ball_even_iv(24, iv.mpf(1))
    V23 = vol_ball_odd_iv(23, iv.mpf(1))
    dfact21 = math.prod(range(1, 22, 2))
    ratio_om_24 = iv.mpf((2 ** 11) * math.factorial(11)) / (iv.mpf(dfact21) * iv.pi)
    assert abs(sphere_cap_prob_even_iv(24, iv.mpf(0), ratio_om_24).mid - mp.mpf("0.5")) < mp.mpf("1e-45")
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

    ts = [iv.mpf(1) + iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    rs = [iv.sqrt(t) for t in ts]

    F_lb_bonf1 = [mp.mpf(0)] * (M_grid + 1)
    F_lb_new = [mp.mpf(0)] * (M_grid + 1)
    F_ub_nopair = [mp.mpf(1)] * (M_grid + 1)
    P_in_ub_r4 = [mp.mpf(1)] * (M_grid + 1)

    F_lb_bonf1[0] = F_lb_new[0] = lo_mpf(V24)
    F_ub_nopair[0] = hi_mpf(V24)

    # For r <= sqrt(2), c = 1/r >= 1/sqrt(2), so pairs with cos_th <= 0 have measure-0 overlap.
    pairs_r4 = [(iv.mpf(1) / iv.mpf(2), iv.mpf(4600)), (iv.mpf(1) / iv.mpf(4), iv.mpf(47104))]

    sched_simple = [[(32, 1)]]
    sched_multi = [
        [(32, 1)],
        [(16, 1), (32, 1)],
        [(4, 3), (12, 2), (20, 1), (32, 1)],
        [(8, 3), (16, 2), (24, 1), (32, 1)],
    ]

    for k in range(1, M_grid + 1):
        r = rs[k]
        t_val = float(ts[k].mid)
        vb = vol_ball_even_iv(24, r)
        c4 = vol_cap_even_iv(24, r, h4, V23, V24)
        c6 = vol_cap_even_iv(24, r, h6, V23, V24)
        fb1 = vb - N4 * c4 - N6 * c6
        F_lb_bonf1[k] = max(F_lb_bonf1[k - 1], lo_mpf(fb1))

        f_best_k = lo_mpf(fb1)
        if t_val >= 1.48 and (k % 4 == 0 or (t_val >= 1.72 and k % 2 == 0) or k == M_grid):
            sc = sched_multi if t_val >= 1.80 else sched_simple
            f_w3 = w3_nested_int_exact_iv(24, r, shells_24, V23, V24, M_bins=32, schedules=sc)
            if lo_mpf(f_w3) > f_best_k:
                f_best_k = lo_mpf(f_w3)
        if t_val >= 1.76 and (k % 8 == 0 or k == M_grid):
            f_w2 = w2_nested_balls_zero_quad_iv(24, r, shells_24, V23, V24, K_balls=10)
            if lo_mpf(f_w2) > f_best_k:
                f_best_k = lo_mpf(f_w2)
        F_lb_new[k] = max(F_lb_new[k - 1], f_best_k)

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

    F_lb_bonf1_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_bonf1, R_cov, ends_at_rcov=True)
    F_lb_new_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_new, R_cov, ends_at_rcov=True)

    for k in range(M_grid + 1):
        assert F_lb_new_bm[k] <= F_ub_sph[k] + mp.mpf("1e-40"), f"Leech CDF violation at k={k}!"

    dt = iv.mpf(1) / iv.mpf(M_grid)
    I0 = iv.mpf(1) - V24 / iv.mpf(13)
    G_ub_bonf1_bm = (I0 + sum((iv.mpf(1) - iv.mpf(F_lb_bonf1_bm[k])) * dt for k in range(M_grid))) / iv.mpf(24)
    G_ub_new_bm = (I0 + sum((iv.mpf(1) - iv.mpf(F_lb_new_bm[k])) * dt for k in range(M_grid))) / iv.mpf(24)
    G_lb_sph = (I0 + sum((iv.mpf(1) - iv.mpf(F_ub_sph[k + 1])) * dt for k in range(M_grid))) / iv.mpf(24)

    print(f"  Built 50-dps Leech CDF bounds (ZERO quadrature, ZERO MC) in {time.time() - t0:.2f}s:")
    print(f"    G_lb(Lambda_24) [Sphere-DS R_4]:          >= {mp.nstr(lo_mpf(G_lb_sph), 12)}  (McCullough exact = 0.06575238)")
    print(f"    G_ub(Lambda_24) [Bonf1+BM ref]:           <= {mp.nstr(hi_mpf(G_ub_bonf1_bm), 12)}")
    print(f"    G_ub(Lambda_24) [NEW W3_int+W2+BM]:       <= {mp.nstr(hi_mpf(G_ub_new_bm), 12)}  (ZERO pair counts!)")
    assert lo_mpf(G_lb_sph) <= mp.mpf("0.06575239") <= hi_mpf(G_ub_new_bm)

    def certify_interval(p_lo, p_hi, F_lb_arr, F_ub_arr, step_stride=1):
        pa = iv.mpf(p_lo)
        pb = iv.mpf(p_hi)
        sa = pa / iv.mpf(2)
        sb = pb / iv.mpf(2)
        a0 = iv.mpf(48) * (pa + iv.mpf(22)) / (iv.mpf(25) * (pa + iv.mpf(24)))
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
            v1 = phi_L(t)
            v2 = phi_R(t)
            return iv.mpf((min(lo_mpf(v1), lo_mpf(v2)), max(hi_mpf(v1), hi_mpf(v2))))

        t0_iv = a0 * (pa - iv.mpf(2)) / pa
        idxs = list(range(0, M_grid, step_stride))
        if idxs[-1] != M_grid:
            idxs.append(M_grid)
        acc = iv.mpf(0)
        for j in range(len(idxs) - 1):
            i0 = idxs[j]
            i1 = idxs[j + 1]
            ta = ts[i0]
            tb = ts[i1]
            flb = iv.mpf(F_lb_arr[i0])
            fub = iv.mpf(F_ub_arr[i1])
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

    # Selected pointwise table for manuscript Table 4
    print("\n  Selected 50-dps pointwise lower bounds on kappa_p(Lambda_24):")
    print(f"  {'p':>4} | {'Bonf1+BM':>14} | {'W3_int+W2+BM':>14} | {'+Sphere-DS':>14} | {'c_p lb':>14}")
    point_table = []
    for p_val in [1, 2, 4, 8, 16, 20, 28, 32, 34, 38, 39, 41, 42, 43]:
        pv = mp.mpf(p_val)
        k_b1 = lo_mpf(certify_interval(pv, pv, F_lb_bonf1_bm, F_ub_nopair))
        k_np = lo_mpf(certify_interval(pv, pv, F_lb_new_bm, F_ub_nopair))
        k_sp = lo_mpf(certify_interval(pv, pv, F_lb_new_bm, F_ub_sph))
        c_sp = lo_mpf(iv.mpf(k_sp) / iv.mpf(24))
        print(f"  {p_val:4d} | {float(k_b1):+14.5e} | {float(k_np):+14.5e} | {float(k_sp):+14.5e} | {float(c_sp):+14.5e}")
        point_table.append({
            "p": p_val,
            "kappa_lb_bonf1_bm": mp.nstr(k_b1, 10),
            "kappa_lb_w3int_zero_pairs": mp.nstr(k_np, 10),
            "kappa_lb_w3int_sphere_ds": mp.nstr(k_sp, 10),
            "c_p_lb_w3int_sphere_ds": mp.nstr(c_sp, 10),
            "certified_zero_pairs": bool(k_np > 0),
            "certified_with_pairs": bool(k_sp > 0),
        })

    def find_pmax(F_lb_arr, F_ub_arr):
        lo, hi = mp.mpf(30), mp.mpf(55)
        for _ in range(30):
            mid = (lo + hi) / 2
            if lo_mpf(certify_interval(mid, mid, F_lb_arr, F_ub_arr)) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    pmax_nopair = find_pmax(F_lb_new_bm, F_ub_nopair)
    pmax_pairs = find_pmax(F_lb_new_bm, F_ub_sph)
    print(f"\n    Pointwise certified p_max (ZERO pair counts):   {mp.nstr(pmax_nopair, 8)}")
    print(f"    Pointwise certified p_max (with R_4 pairs):     {mp.nstr(pmax_pairs, 8)}")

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

    p_cont_np = f"{math.floor((float(pmax_nopair) - 0.15) * 2.0) / 2.0:.1f}"
    p_cont_p = f"{math.floor((float(pmax_pairs) - 0.15) * 2.0) / 2.0:.1f}"
    nb1, mk1 = certify_cont(p_cont_np, F_lb_new_bm, F_ub_nopair)
    print(f"  [PASS] 50-dps CERTIFIED kappa_p(Lambda_24) > 0 FOR ALL REAL p in (0, {p_cont_np}] (ZERO pair counts, {nb1} boxes, min_lb={mk1:+.4e})!")
    nb2, mk2 = certify_cont(p_cont_p, F_lb_new_bm, F_ub_sph)
    print(f"  [PASS] 50-dps CERTIFIED kappa_p(Lambda_24) > 0 FOR ALL REAL p in (0, {p_cont_p}] (with R_4 pairs, {nb2} boxes, min_lb={mk2:+.4e})!")

    return {
        "M_grid": M_grid,
        "G_lb_sphere_ds_50dps": mp.nstr(lo_mpf(G_lb_sph), 15),
        "G_ub_bonf1_bm_50dps": mp.nstr(hi_mpf(G_ub_bonf1_bm), 15),
        "G_ub_w3int_w2_bm_50dps": mp.nstr(hi_mpf(G_ub_new_bm), 15),
        "p_max_pointwise_zero_pairs": float(pmax_nopair),
        "p_max_pointwise_with_pairs": float(pmax_pairs),
        "continuous_certified_zero_pairs": [0.0, float(p_cont_np)],
        "continuous_boxes_zero_pairs": nb1,
        "min_kappa_lb_zero_pairs": mk1,
        "continuous_certified_with_pairs": [0.0, float(p_cont_p)],
        "continuous_boxes_with_pairs": nb2,
        "min_kappa_lb_with_pairs": mk2,
        "point_table": point_table,
        "wall_seconds": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# CERTIFICATE 2: BW_32 ZERO-MC G LOWER BOUND BEATING CONWAY-SLOANE 1985
# ---------------------------------------------------------------------------

def certify_bw32_G_lb_50dps(M_grid: int = 800):
    t0 = time.time()
    print("\n" + "=" * 88)
    print(f"CERTIFICATE 2: BW_32 ZERO-MC G LOWER BOUND (50-dps outward-rounded, M={M_grid})")
    print("=" * 88)
    assert 2 + 2 * 1240 + 2 * 31744 + 80910 == 146880
    assert 2 * 16 + 2480 * 4 + 63488 * 1 == (146880 * 16) // 32
    assert 2 * 256 + 2480 * 16 + 63488 * 1 == (3 * 146880 * 256) // (32 * 34)
    assert 2 * 4096 + 2480 * 64 + 63488 * 1 == (15 * 146880 * 4096) // (32 * 34 * 36)
    print("  [PASS] Exact 0/2/4/6-design identities uniquely certify R_4(BW_32) pair counts: 1240 (+-1/2), 31744 (+-1/4), 80910 (0)!")

    V32 = vol_ball_even_iv(32, iv.mpf(1))
    dfact29 = math.prod(range(1, 30, 2))
    ratio_om_32 = iv.mpf((2 ** 15) * math.factorial(15)) / (iv.mpf(dfact29) * iv.pi)
    assert abs(sphere_cap_prob_even_iv(32, iv.mpf(0), ratio_om_32).mid - mp.mpf("0.5")) < mp.mpf("1e-45")
    coeffs_14 = _make_Im_coeffs_iv(14)
    coeffs_13 = _make_Im_coeffs_iv(13)

    N4 = iv.mpf(146880)
    h4 = iv.mpf(1)
    pairs_r4 = [
        (iv.mpf(1) / iv.mpf(2), iv.mpf(1240)),
        (iv.mpf(1) / iv.mpf(4), iv.mpf(31744)),
        (iv.mpf(0), iv.mpf(80910)),
        (iv.mpf(-1) / iv.mpf(4), iv.mpf(31744)),
        (iv.mpf(-1) / iv.mpf(2), iv.mpf(1240)),
    ]

    r_max = iv.mpf("1.55")
    rs = [iv.mpf(1) + (r_max - iv.mpf(1)) * iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    ts = [r * r for r in rs]
    P_in_ub = [mp.mpf(1)] * (M_grid + 1)
    F_ub = [mp.mpf(1)] * (M_grid + 1)
    F_ub[0] = hi_mpf(V32)

    for k in range(M_grid):
        r = rs[k + 1]
        c_sph = h4 / r
        e1 = N4 * sphere_cap_prob_even_iv(32, c_sph, ratio_om_32)
        e2_ub = iv.mpf(0)
        for cos_th, cnt in pairs_r4:
            thresh = iv.sqrt((iv.mpf(1) + cos_th) / iv.mpf(2))
            if c_sph.a < thresh.b:
                p2_ub = sphere_two_cap_xi_logconc_ub_iv(32, c_sph, cos_th, coeffs_14, coeffs_13, n_sub=20)
                e2_ub = e2_ub + (N4 * cnt / iv.mpf(2)) * p2_ub
        p_u_lb = dawson_sankoff_union_lb_iv(e1, e2_ub)
        p_in = iv.mpf(1) - p_u_lb
        P_in_ub[k + 1] = min(P_in_ub[k], max(mp.mpf(0), hi_mpf(p_in)))

        dV = V32 * ((rs[k + 1] ** 32) - (rs[k] ** 32))
        nxt = iv.mpf(F_ub[k]) + dV * iv.mpf(P_in_ub[k])
        F_ub[k + 1] = min(mp.mpf(1), hi_mpf(nxt))
        if F_ub[k + 1] >= mp.mpf(1):
            for j in range(k + 2, M_grid + 1):
                F_ub[j] = mp.mpf(1)
            break

    I0 = iv.mpf(1) - V32 / iv.mpf(17)
    I_mid = iv.mpf(0)
    for k in range(M_grid):
        dt_k = ts[k + 1] - ts[k]
        I_mid = I_mid + (iv.mpf(1) - iv.mpf(F_ub[k + 1])) * dt_k
    G_lb = (I0 + I_mid) / iv.mpf(32)
    thresh_lb = (iv.mpf(561) / iv.mpf(32)) * G_lb

    print(f"  [PASS] 50-dps CERTIFIED G(BW_32) >= {mp.nstr(lo_mpf(G_lb), 12)}  (beats Conway-Sloane 1985: 0.06440427 by +{float(lo_mpf(G_lb)) - 0.06440427:.6f}!)")
    print(f"  [PASS] 50-dps CERTIFIED (561/32)*G(BW_32) >= {mp.nstr(lo_mpf(thresh_lb), 12)}  (vs CS-1985: 1.129087, MC rho_bar^2 = 1.12485!)")
    min_req = mp.mpf("0.06480") if M_grid >= 400 else mp.mpf("0.06450")
    assert lo_mpf(G_lb) > min_req and lo_mpf(G_lb) < mp.mpf("0.06556")
    return {
        "M_grid": M_grid,
        "G_lb_bw32_50dps": mp.nstr(lo_mpf(G_lb), 15),
        "critical_threshold_561_32_G_lb_50dps": mp.nstr(lo_mpf(thresh_lb), 15),
        "conway_sloane_1985_G_lb": 0.06440427,
        "improvement_over_cs1985": float(lo_mpf(G_lb)) - 0.06440427,
        "wall_seconds": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# CERTIFICATE 3: ZERO-TRUNCATION 50-dps G UPPER BOUNDS ON E_8, BW_32, AND L_5
# ---------------------------------------------------------------------------

def certify_G_ub_50dps(name: str, n: int, shells_iv, r_pack_iv, r_cov_ub_iv, G_true_ref: float, M_grid: int = 100):
    t0 = time.time()
    max_shell_d2_lo = max(lo_mpf(d2_iv) for _, d2_iv, _ in shells_iv)
    req_d2_hi = hi_mpf((iv.mpf(2) * r_cov_ub_iv) ** 2)
    assert max_shell_d2_lo > req_d2_hi, (
        f"Shell table truncation on {name}: max shell d^2 = {max_shell_d2_lo} <= (2*R_cov)^2 = {req_d2_hi}"
    )

    Vn = vol_ball_even_iv(n, iv.mpf(1))
    Vn_odd = vol_ball_odd_iv(n - 1, iv.mpf(1))
    m_half = n // 2

    t_pack = r_pack_iv * r_pack_iv
    t_mid = min(iv.mpf(3), r_cov_ub_iv * r_cov_ub_iv) if n == 32 else (r_cov_ub_iv * r_cov_ub_iv)
    ts = [t_pack + (t_mid - t_pack) * iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    rs = [iv.sqrt(t) for t in ts]

    sched_simple = [[(32, 1)]]
    sched_multi = [
        [(32, 1)],
        [(16, 1), (32, 1)],
        [(8, 2), (16, 1), (32, 1)],
        [(4, 3), (12, 2), (20, 1), (32, 1)],
    ]

    F_lb = [mp.mpf(0)] * (M_grid + 1)
    F_lb[0] = lo_mpf(Vn * (r_pack_iv ** n))
    for k in range(1, M_grid + 1):
        r = rs[k]
        t_val = float(ts[k].mid)
        use_multi = (n == 8 and t_val >= 0.72) or (n == 32 and t_val >= 2.15)
        f1 = w3_nested_int_exact_iv(
            n, r, shells_iv, Vn_odd, Vn, M_bins=32,
            schedules=(sched_multi if (use_multi and (k % 2 == 0 or k == M_grid)) else sched_simple),
        )
        f_best = lo_mpf(f1)
        if n == 8 and t_val >= 0.72 and (k % 2 == 0 or k == M_grid):
            f2 = w2_nested_balls_zero_quad_iv(n, r, shells_iv, Vn_odd, Vn, K_balls=8)
            if lo_mpf(f2) > f_best:
                f_best = lo_mpf(f2)
        elif n == 32 and t_val >= 2.20 and (k % 4 == 0 or k == M_grid):
            f2 = w2_nested_balls_zero_quad_iv(n, r, shells_iv, Vn_odd, Vn, K_balls=6)
            if lo_mpf(f2) > f_best:
                f_best = lo_mpf(f2)
        F_lb[k] = max(F_lb[k - 1], f_best)

    F_bm = brunn_minkowski_concave_hull_iv(n, rs, F_lb, r_cov_ub_iv, ends_at_rcov=(n != 32))

    I0 = t_pack - Vn * (r_pack_iv ** (n + 2)) / iv.mpf(m_half + 1)
    I_mid = iv.mpf(0)
    for k in range(M_grid):
        I_mid = I_mid + (iv.mpf(1) - iv.mpf(F_bm[k])) * (ts[k + 1] - ts[k])

    I_tail = iv.mpf(0)
    t_end = r_cov_ub_iv * r_cov_ub_iv
    if t_end.a > t_mid.b + mp.mpf("1e-12"):
        M_tail = 30
        t_tails = [t_mid + (t_end - t_mid) * iv.mpf(k) / iv.mpf(M_tail) for k in range(M_tail + 1)]
        for k in range(M_tail):
            rk = iv.sqrt(t_tails[k])
            Vr = Vn * (rk ** n)
            cap_sum = iv.mpf(0)
            for d_iv, _, cnt_iv in shells_iv:
                if d_iv.a < (iv.mpf(2) * rk).b:
                    cap_sum = cap_sum + cnt_iv * vol_cap_even_iv(n, rk, d_iv / iv.mpf(2), Vn_odd, Vn)
            f_w1 = (Vr * Vr) / (Vr + iv.mpf(2) * cap_sum)
            f_use = max(lo_mpf(f_w1), F_bm[-1])
            I_tail = I_tail + (iv.mpf(1) - iv.mpf(f_use)) * (t_tails[k + 1] - t_tails[k])

    G_ub = (I0 + I_mid + I_tail) / iv.mpf(n)
    print(f"  [PASS] 50-dps ZERO-TRUNCATION G({name}) <= {mp.nstr(hi_mpf(G_ub), 12)} (true/MC = {G_true_ref:.8f}, tail = {float(hi_mpf(I_tail))/n:.2e}, {time.time()-t0:.2f}s)")
    assert hi_mpf(G_ub) >= mp.mpf(str(G_true_ref)) - mp.mpf("1e-6"), f"BUG on {name}!"
    return {
        "G_ub_50dps": mp.nstr(hi_mpf(G_ub), 15),
        "tail_contrib_G": float(hi_mpf(I_tail)) / n,
        "R_cov_ub_sq": float(hi_mpf(t_end)),
        "wall_seconds": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# CERTIFICATE 4: EXACT 32D CHARLIER-POISSON DEGREE-d MOMENT BARRIER (50-dps)
# ---------------------------------------------------------------------------

def certify_poisson_32d_barrier_50dps():
    """
    For N ~ Poisson(V(r)), the monic Charlier orthogonal polynomials yield the exact identity:
      min_{Q(0)=1, deg Q <= d} E[Q(N)^2] = (sum_{k=0}^d V(r)^k / k!)^{-1}.
    Since f_d(t) = (sum_{k=0}^d (V_32 * t^16)^k / k!)^{-1} is strictly decreasing on [0, inf),
    elementary monotone Riemann sums + analytic tail bound certify exact 50-dps enclosures for
    G_Pois^{(d)}(32) = (1/32) int_0^inf f_d(t) dt for d = 1, 2, 3, 4.
    """
    t0 = time.time()
    print("\n" + "=" * 88)
    print("CERTIFICATE 4: 32D CHARLIER-POISSON DEGREE-d MOMENT BARRIER (50-dps)")
    print("=" * 88)
    V32 = vol_ball_even_iv(32, iv.mpf(1))

    # Piecewise-uniform grid clustered tightly on the drop zone [1.6, 3.2]
    grid = [iv.mpf(0)]
    segments = [
        (iv.mpf(0), iv.mpf("1.6"), 40),
        (iv.mpf("1.6"), iv.mpf("3.2"), 4000),
        (iv.mpf("3.2"), iv.mpf("6.0"), 200),
    ]
    for a, b, m in segments:
        for k in range(1, m + 1):
            grid.append(a + (b - a) * iv.mpf(k) / iv.mpf(m))
    T_end = grid[-1]

    out = {}
    for d in (1, 2, 3, 4):
        facts = [iv.mpf(math.factorial(k)) for k in range(d + 1)]
        vals = []
        for t in grid:
            u = V32 * (t ** 16)
            s = iv.mpf(1)
            up = iv.mpf(1)
            for k in range(1, d + 1):
                up = up * u
                s = s + up / facts[k]
            vals.append(iv.mpf(1) / s)
        # Strict monotonicity of f_d: lower Riemann sum uses right endpoints, upper uses left endpoints
        lb = iv.mpf(0)
        ub = iv.mpf(0)
        for j in range(len(grid) - 1):
            dt = grid[j + 1] - grid[j]
            lb = lb + vals[j + 1] * dt
            ub = ub + vals[j] * dt
        # Analytic upper bound on tail int_{T_end}^inf f_d(t) dt <= d! / ((16d - 1) * V32^d * T_end^{16d - 1})
        tail_ub = facts[d] / (iv.mpf(16 * d - 1) * (V32 ** d) * (T_end ** (16 * d - 1)))
        G_lo = lo_mpf(lb / iv.mpf(32))
        G_hi = hi_mpf((ub + tail_ub) / iv.mpf(32))
        out[f"d_{d}"] = {
            "moments": 2 * d,
            "G_lb_50dps": mp.nstr(G_lo, 10),
            "G_ub_50dps": mp.nstr(G_hi, 10),
        }
        print(f"  [PASS] d={d} ({2*d} moments): G_Pois^(d)(32) in [{mp.nstr(G_lo, 9)}, {mp.nstr(G_hi, 9)}]")
    assert mp.mpf(out["d_3"]["G_lb_50dps"]) > mp.mpf("0.06564")
    out["wall_seconds"] = round(time.time() - t0, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast coarse-grid sanity check (M_grid=120) without overwriting receipt_50dps_cert.json",
    )
    args = ap.parse_args()

    t_all = time.time()
    data = json.loads((HERE / "exact_theta_series.json").read_text())

    print("=" * 88)
    print("PRE-CHECK: 2-LINE SUBLATTICE COVERING-RADIUS BOUND (ZERO FLOATS)")
    print("=" * 88)
    res_rcov = verify_bw16_sublattice_covering_bound()

    m_main = 120 if args.quick else 800
    m_ub = 40 if args.quick else 100
    m_e8 = 40 if args.quick else 120

    res_leech = certify_leech_50dps(M_grid=m_main)
    res_bw32_lb = certify_bw32_G_lb_50dps(M_grid=m_main)

    print("\n" + "=" * 88)
    print("CERTIFICATE 3: ZERO-TRUNCATION 50-dps G UPPER BOUNDS (E_8, BW_32, L_5)")
    print("=" * 88)
    shells_e8 = [
        (iv.sqrt(iv.mpf(2 * m)), iv.mpf(2 * m), iv.mpf(c))
        for m, c in enumerate(data["e8_norm2_2m"])
        if m >= 1 and c > 0
    ]
    res_e8 = certify_G_ub_50dps(
        "E_8", 8, shells_e8, iv.sqrt(iv.mpf(1) / iv.mpf(2)), iv.mpf(1), 929.0 / (8.0 * 1620.0), M_grid=m_e8
    )

    shells_bw32 = [
        (iv.sqrt(iv.mpf(2 * m)), iv.mpf(2 * m), iv.mpf(c))
        for m, c in enumerate(data["bw32_norm2_2m"])
        if m >= 1 and c > 0
    ]
    res_bw32_ub = certify_G_ub_50dps("BW_32", 32, shells_bw32, iv.mpf(1), iv.sqrt(iv.mpf(6)), 0.0655594, M_grid=m_ub)

    scale_l5_iv = iv.mpf(2) ** (iv.mpf(-43) / iv.mpf(16))
    shells_l5 = [
        (iv.sqrt(iv.mpf(8 * k) * scale_l5_iv), iv.mpf(8 * k) * scale_l5_iv, iv.mpf(c))
        for k, c in enumerate(data["l5_int_norm2_8k"])
        if k >= 1 and c > 0
    ]
    r_pack_l5 = iv.sqrt(iv.mpf(24) * scale_l5_iv) / iv.mpf(2)
    r_cov_l5_ub = iv.sqrt(iv.mpf(6) * (iv.mpf(2) ** (iv.mpf(5) / iv.mpf(16))))
    res_l5_ub = certify_G_ub_50dps("L_5", 32, shells_l5, r_pack_l5, r_cov_l5_ub, 0.0652919, M_grid=m_ub)

    res_pois = certify_poisson_32d_barrier_50dps()

    out = {
        "precision_dps": 50,
        "zero_monte_carlo": True,
        "zero_truncation": True,
        "zero_uncertified_quadrature": True,
        "sublattice_covering_bound": res_rcov,
        "certificate_1_leech_lambda24": res_leech,
        "certificate_2_bw32_G_lb": res_bw32_lb,
        "certificate_3_zero_truncation_G_ub": {
            "E_8": res_e8,
            "BW_32": res_bw32_ub,
            "L_5": res_l5_ub,
        },
        "certificate_4_poisson_32d_barrier": res_pois,
        "total_wall_seconds": round(time.time() - t_all, 3),
    }
    if not args.quick:
        receipt_path = HERE / "receipt_50dps_cert.json"
        receipt_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nALL 50-DPS CERTIFICATES PASSED! Saved to {receipt_path.name} in {time.time() - t_all:.2f}s")
    else:
        print(f"\nALL 50-DPS CERTIFICATES PASSED (--quick mode) in {time.time() - t_all:.2f}s")


if __name__ == "__main__":
    main()
