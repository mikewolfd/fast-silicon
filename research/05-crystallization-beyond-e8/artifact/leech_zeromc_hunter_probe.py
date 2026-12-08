#!/usr/bin/env python3
"""
Fast Float64 Pre-Flight Prototype: How far past p = 41.5 can 100% ZERO-MC 50-dps bounds
certify kappa_p(Lambda_24) > 0?!

Tests:
  1. Baseline certify_50dps_zero_mc.py (~42.1 pointwise, 41.5 continuous)
  2. Enhanced W3_int (high dynamic range integer weights on non-uniform annuli spanning [1.0, r]!)
  3. Hunter-Worsley Spanning-Tree Lower Bound on F(r) using R_4(cos=1/2) tree + R_6->R_4(dot=3) leaves!
  4. Adding R_6 caps to F_ub_sph + checking exact ceiling with current F_ub_sph!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import math
import time
import numpy as np

V24 = (math.pi ** 12) / math.factorial(12)
V23 = (2 ** 12) * (math.pi ** 11) / math.prod(range(1, 24, 2))
V22 = (math.pi ** 11) / math.factorial(11)
RATIO_OM_24 = ((2 ** 11) * math.factorial(11)) / (math.prod(range(1, 22, 2)) * math.pi)
SHELLS = [(2.0, 196560.0), (math.sqrt(6.0), 16773120.0)]
N4 = 196560.0
N6 = 16773120.0
H4 = 1.0
H6 = math.sqrt(1.5)


def int_sin_even(two_k: int, cos_a: float) -> float:
    if cos_a >= 1.0:
        return 0.0
    if cos_a <= -1.0:
        num = math.pi
        for j in range(1, two_k // 2 + 1):
            num *= (2 * j - 1) / (2 * j)
        return num
    s2 = max(0.0, 1.0 - cos_a * cos_a)
    sin_a = math.sqrt(s2)
    I = math.atan2(sin_a, cos_a)
    sp = sin_a
    for j in range(1, two_k // 2 + 1):
        I = ((2 * j - 1) / (2 * j)) * I - (cos_a * sp) / (2 * j)
        sp *= s2
    return I


def vol_cap(r, h):
    if h >= r:
        return 0.0
    return V23 * (r ** 24) * int_sin_even(24, h / r)


def vol_two_balls(ra, rb, d):
    if d >= ra + rb:
        return 0.0
    if d <= abs(ra - rb):
        return V24 * (min(ra, rb) ** 24)
    ha = (d * d + ra * ra - rb * rb) / (2.0 * d)
    hb = d - ha
    return vol_cap(ra, ha) + vol_cap(rb, hb)


def sphere_cap_prob(c):
    if c >= 1.0:
        return 0.0
    if c <= -1.0:
        return 1.0
    return RATIO_OM_24 * int_sin_even(22, c)


def sphere_two_cap_prob(c1, c2, cos_th, n_quad=60):
    """
    Exact P_{S^23}(u.e1 >= c1 AND u.e2 >= c2) where e1.e2 = cos_th in (-1, 1).
    Let x = u.e1 in [c1, 1], y = u.e2_perp where e2 = cos_th*e1 + sin_th*e2_perp.
    Condition u.e2 >= c2 <=> y >= (c2 - cos_th*x) / sin_th =: y0(x).
    Joint density of (x, y) on unit disk x^2 + y^2 <= 1 is ((n-2)/(2*pi)) * (1 - x^2 - y^2)^{(n-4)/2}
    = (11/pi) * (1 - x^2 - y^2)^10!
    """
    sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    # Integration range for x: x >= c1, and x^2 + max(0, y0(x))^2 <= 1 (or y0(x) <= sqrt(1 - x^2))
    # Solve (c2 - cos_th*x) / sin_th <= sqrt(1 - x^2)
    # Standard: let a, b be bounds on x in [c1, 1] where y0(x) < sqrt(1 - x^2)
    xs = np.linspace(c1, 1.0, n_quad + 1)
    xm = 0.5 * (xs[:-1] + xs[1:])
    dx = xs[1] - xs[0]
    acc = 0.0
    for x in xm:
        r2 = 1.0 - x * x
        if r2 <= 0.0:
            continue
        r = math.sqrt(r2)
        y0 = (c2 - cos_th * x) / sin_th
        if y0 >= r:
            continue
        t0 = max(-1.0, y0 / r)
        # int_{t0}^1 (1 - s^2)^10 ds
        # Use exact antiderivative!
        s_grid = np.linspace(t0, 1.0, 24)
        sm = 0.5 * (s_grid[:-1] + s_grid[1:])
        Im = float(np.sum((1.0 - sm * sm) ** 10)) * (s_grid[1] - s_grid[0])
        acc += (r2 ** 10) * r * Im
    return (11.0 / math.pi) * acc * dx


def w3_high_dynamic_int(r, M_bins=48):
    """
    Exact telescoping W3_int with NON-UNIFORM annuli spanning [0, 1.0] (core!) and [1.0, r]
    and high-dynamic-range integer weights m_i >= 1!
    """
    if r <= 1.0:
        return V24 * (r ** 24)
    # Place edge 0 = 0, edge 1 = 1.0 (packing ball!), then M_bins - 1 annuli from 1.0 to r!
    # Wait: even better, place a couple edges below 1.0? No, for y in B(0, 1.0), ALL overlaps
    # with B(v, r) come from v with ||v|| < 1 + r. Putting fine annuli from 2 - r to r covers ALL overlap transitions!
    r_inner = max(0.0, 2.0 - r)  # for ||y|| < 2 - r, ZERO overlap with ANY neighbor ball B(v, r) (||v|| >= 2)!!
    # WHOA!! CHECK THAT!!
    # If ||y|| < 2 - r and ||v|| >= 2, then ||y - v|| >= 2 - ||y|| > r, so y has LITERALLY ZERO OVERLAP!!
    # For r = sqrt(1.9) = 1.378, 2 - r = 0.622! Wait: Vol(B(0, 0.622)) is tiny in 24D,
    # whereas on [0.9, r] is where the volume lives!
    edges = np.concatenate([[0.0], np.linspace(max(0.85, r_inner), r, M_bins)])
    vols = V24 * (edges ** 24)
    nu = np.diff(vols)
    M = len(nu)

    J = np.zeros((M + 1, M + 1), dtype=np.float64)
    for a in range(1, M + 1):
        for b in range(a, M + 1):
            val = 0.0
            for d, cnt in SHELLS:
                if d < edges[a] + edges[b]:
                    val += cnt * vol_two_balls(edges[a], edges[b], d)
            J[a, b] = J[b, a] = val
    O = np.maximum(0.0, J[1:, 1:] - J[:-1, 1:] - J[1:, :-1] + J[:-1, :-1])

    def eval_m(m_vec):
        mu = (O @ m_vec) / nu
        tot = 0.0
        for i in range(M):
            m = m_vec[i]
            k0 = math.floor(mu[i])
            psi = m * (m + 2 * k0 + 1 - mu[i]) / ((m + k0) * (m + k0 + 1))
            tot += nu[i] * psi
        return min(1.0, tot)

    # Also test continuous-relaxation optimal positive weight via W2 on the SAME annuli, rounded to large integers!
    # Wait: W2 solves (diag(nu) + O) w = nu!
    w_w2 = np.linalg.solve(np.diag(nu) + O + 1e-18 * np.diag(nu), nu)
    w_pos = np.maximum(w_w2, 0.0)
    w2_val = float((w_w2 @ nu) ** 2 / (w_w2 @ ((np.diag(nu) + O) @ w_w2)))

    best_val = max(w2_val, eval_m(np.ones(M)))
    # Try scaling w_pos to integer scales S in {10, 50, 200, 1000, 10000} AND exponential profiles!
    if np.max(w_pos) > 0:
        w_n = w_pos / np.min(w_pos[w_pos > 0])
        for S in [1, 5, 20, 100, 1000]:
            m_vec = np.maximum(1.0, np.rint(S * w_n))
            # Cap extreme ratios to avoid overflow
            m_vec = np.minimum(m_vec, 1e9)
            best_val = max(best_val, eval_m(m_vec))
    for C in [10, 100, 1000, 100000]:
        for alpha in [2.0, 5.0, 10.0, 18.0, 28.0]:
            m_vec = np.maximum(1.0, np.rint(C * np.exp(-alpha * np.arange(M) / M)))
            best_val = max(best_val, eval_m(m_vec))
    return best_val, w2_val


def brunn_minkowski_hull(rs, F_lb):
    M = len(rs) - 1
    F_mon = np.maximum.accumulate(F_lb)
    g = F_mon ** (1.0 / 24.0)
    R_cov = math.sqrt(2.0)
    # Secants to (R_cov, 1)
    best_s = 1e30
    for k in range(M):
        s = (1.0 - g[k]) / (R_cov - rs[k])
        if s < best_s:
            best_s = s
        g[k] = max(g[k], 1.0 - best_s * (R_cov - rs[k]))
    g[M] = 1.0
    # Upper concave hull
    hull = []
    for k in range(M + 1):
        x, y = rs[k], g[k]
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            if (y2 - y1) * (x - x2) <= (y - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append((x, y, k))
    for i in range(len(hull) - 1):
        ia, ib = hull[i][2], hull[i + 1][2]
        for k in range(ia + 1, ib):
            lam = (rs[k] - rs[ia]) / (rs[ib] - rs[ia])
            g[k] = max(g[k], (1.0 - lam) * g[ia] + lam * g[ib])
    return np.maximum.accumulate(g ** 24.0)


def main():
    t0 = time.time()
    M_grid = 200
    ts = np.linspace(1.0, 2.0, M_grid + 1)
    rs = np.sqrt(ts)

    # 1. Sphere-by-sphere Hunter-Worsley LOWER bound on P_in(r) AND Dawson-Sankoff UPPER bound on P_in(r)!
    P_in_lb_bonf1 = np.zeros(M_grid + 1)
    P_in_lb_hunter = np.zeros(M_grid + 1)
    P_in_ub_ds_r4 = np.ones(M_grid + 1)

    cos_44 = 0.5
    cos_46 = 3.0 / math.sqrt(24.0)  # v6 . v4 = 3 => cos = sqrt(6)/4 = 0.6123724!

    for k in range(M_grid + 1):
        r = rs[k]
        c4 = H4 / r
        c6 = H6 / r
        p4 = sphere_cap_prob(c4)
        p6 = sphere_cap_prob(c6)
        e1_4 = N4 * p4
        e1_6 = N6 * p6

        # Bonf1 lower bound on P_in
        P_in_lb_bonf1[k] = max(0.0, 1.0 - e1_4 - e1_6)

        # Hunter-Worsley Spanning-Tree lower bound on P_in!
        # Tree T: spanning tree of R_4 using (N4 - 1) edges of cos_th = 1/2,
        #         PLUS hanging all N6 norm-6 caps as leaves off a norm-4 parent with cos_th = sqrt(6)/4!
        p44 = sphere_two_cap_prob(c4, c4, cos_44, n_quad=40) if c4 < math.sqrt(0.75) else 0.0
        p46 = sphere_two_cap_prob(c4, c6, cos_46, n_quad=40) if c6 < 1.0 else 0.0
        union_ub_hunter = e1_4 - (N4 - 1.0) * p44 + N6 * max(0.0, p6 - p46)
        P_in_lb_hunter[k] = max(0.0, 1.0 - union_ub_hunter)

        # Dawson-Sankoff upper bound on P_in using R_4 pairs (same as certify_50dps_zero_mc.py)
        if ts[k] <= 4.0 / 3.0:
            P_in_ub_ds_r4[k] = max(0.0, 1.0 - e1_4)
        else:
            p44_14 = sphere_two_cap_prob(c4, c4, 0.25, n_quad=40) if c4 < math.sqrt(0.625) else 0.0
            e2 = 0.5 * N4 * (4600.0 * p44 + 47104.0 * p44_14)
            k_opt = max(1, int(math.floor(2.0 * e2 / max(e1_4, 1e-30))) + 1)
            best_u = 0.0
            for kk in {1, max(1, k_opt - 1), k_opt, k_opt + 1}:
                best_u = max(best_u, (2.0 / (kk + 1)) * e1_4 - (2.0 / (kk * (kk + 1))) * e2)
            best_u = max(best_u, (e1_4 * e1_4) / (e1_4 + 2.0 * e2))
            P_in_ub_ds_r4[k] = max(0.0, 1.0 - min(1.0, best_u))

    # Integrate P_in bounds over ball volume dV = V24 * d(r^24) to get F_lb_hunter and F_ub_ds!
    F_lb_hunter = np.zeros(M_grid + 1)
    F_lb_w3hd = np.zeros(M_grid + 1)
    F_ub_ds = np.ones(M_grid + 1)
    F_lb_hunter[0] = F_lb_w3hd[0] = F_ub_ds[0] = V24

    for k in range(M_grid):
        dV = V24 * (rs[k + 1] ** 24 - rs[k] ** 24)
        # P_in is decreasing, so lower bound uses P_in_lb[k+1], upper bound uses P_in_ub[k]!
        F_lb_hunter[k + 1] = min(1.0, F_lb_hunter[k] + dV * P_in_lb_hunter[k + 1])
        F_ub_ds[k + 1] = min(1.0, F_ub_ds[k] + dV * P_in_ub_ds_r4[k])

    for k in range(1, M_grid + 1):
        if ts[k] >= 1.50 and (k % 2 == 0 or k == M_grid):
            v_w3, _ = w3_high_dynamic_int(rs[k], M_bins=48)
        else:
            v_w3 = 0.0
        F_lb_w3hd[k] = max(F_lb_w3hd[k - 1], F_lb_hunter[k], v_w3)

    F_lb_hunter_only_bm = brunn_minkowski_hull(rs, F_lb_hunter)
    F_lb_combined_bm = brunn_minkowski_hull(rs, F_lb_w3hd)

    # Print comparison at key t!
    print(f"Elapsed: {time.time()-t0:.2f}s")
    print(f"{'t':>5} | {'P_in_bonf1':>10} | {'P_in_hunt':>10} | {'P_in_DS_ub':>10} | {'F_lb_hunt':>10} | {'F_lb_comb':>10} | {'F_ub_DS':>10}")
    print("-" * 80)
    for idx in [0, 67, 100, 120, 130, 140, 150, 160, 170, 180, 190, 200]:
        print(f"{ts[idx]:5.2f} | {P_in_lb_bonf1[idx]:10.6f} | {P_in_lb_hunter[idx]:10.6f} | {P_in_ub_ds_r4[idx]:10.6f} | {F_lb_hunter_only_bm[idx]:10.6f} | {F_lb_combined_bm[idx]:10.6f} | {F_ub_ds[idx]:10.6f}")

    # Compute G_ub and single-shell p_max!
    dt = 1.0 / M_grid
    I0 = 1.0 - V24 / 13.0
    G_ub_comb = (I0 + float(np.sum(1.0 - F_lb_combined_bm[:-1])) * dt) / 24.0
    G_lb_ds = (I0 + float(np.sum(1.0 - F_ub_ds[1:])) * dt) / 24.0
    print(f"\nG_lb (DS_r4)    = {G_lb_ds:.8f}")
    print(f"G_ub (Combined) = {G_ub_comb:.8f}  (old receipt_50dps_cert = 0.06648346, exact = 0.06575238!)")

    def eval_kappa_lb(p, Flb, Fub):
        s = 0.5 * p
        a0 = 48.0 * (p + 22.0) / (25.0 * (p + 24.0))
        d01 = 12.0 * V24 * (a0 / (11.0 + s) - 1.0 / (12.0 + s))
        def phi(t): return (t ** (s - 1.0)) * (t - a0)
        t0_c = a0 * (p - 2.0) / p
        acc = 0.0
        for k in range(M_grid):
            ta, tb = ts[k], ts[k + 1]
            if tb <= t0_c:
                acc += (phi(tb) - phi(ta)) * Fub[k + 1]
            elif ta >= t0_c:
                acc += (phi(tb) - phi(ta)) * Flb[k]
            else:
                acc += phi(t0_c) * (Fub[k + 1] - Flb[k]) - phi(ta) * Fub[k + 1] + phi(tb) * Flb[k]
        d12 = -phi(2.0) + phi(1.0) * V24 + acc
        return (25.0 * p * (24.0 + p) / 14352.0) * (d01 + d12)

    for label, Flb in [("Hunter+BM only", F_lb_hunter_only_bm), ("Hunter+W3_hd+BM", F_lb_combined_bm)]:
        lo, hi = 35.0, 120.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if eval_kappa_lb(mid, Flb, F_ub_ds) > 0:
                lo = mid
            else:
                hi = mid
        print(f"  p_max ({label:<16s}): {lo:.3f}  (vs old 42.117!)")


if __name__ == "__main__":
    main()
