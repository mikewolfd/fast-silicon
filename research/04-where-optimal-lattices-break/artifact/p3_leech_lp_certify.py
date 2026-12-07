#!/usr/bin/env python3
"""
100% Rigorous 50-Digit Outward-Rounded Certification of Leech Lattice Lambda_24
Strict Lattice Local Optimality Across Continuous L^p Exponents (ZERO Monte Carlo!).

Methods compared:
  - Bonf1 (Paper #1 baseline): 1st-order Bonferroni lower bound on F(r) + exact disjoint [0, sqrt(4/3)].
  - Bonf1 + BM (zero pair counts): adds 3-line Brunn-Minkowski concavity of r -> F(r)^{1/24}
    anchored at F(sqrt(2)) = 1.
  - Bonf2 + BM: additionally tightens F_ub on (sqrt(4/3), sqrt(2)] via 2nd-order Bonferroni
    pairwise overlaps of the 196,560 norm-4 caps (exact Leech inner-product counts 4600, 47104).

For continuous real intervals [p_a, p_b], uses the exact pointwise minorant:
  t^{p/2 - 1} (a(p) - t) >= psi(t) :=
    t^{p_b/2 - 1} (a(p_a) - t)   for t in [0, 1],
    t^{p_a/2 - 1} (a(p_a) - t)   for t in [1, a(p_a)],
    t^{p_b/2 - 1} (a(p_a) - t)   for t in [a(p_a), 2],
which is continuous on [0, 2] with ZERO interval-exponent wrapping!
"""

import json
import math
import time
from pathlib import Path

import mpmath as mp
from mpmath import iv

OUT_DIR = Path(__file__).resolve().parent

iv.dps = 50
mp.mp.dps = 50


def vol_ball_iv(n, r_iv):
    m = n // 2
    fact = iv.mpf(1)
    for k in range(2, m + 1):
        fact = fact * iv.mpf(k)
    return (iv.pi ** m / fact) * (r_iv ** n)


def vol_ball_odd_iv(n_odd, r_iv):
    m = (n_odd + 1) // 2
    dfact = iv.mpf(1)
    for k in range(1, n_odd + 1, 2):
        dfact = dfact * iv.mpf(k)
    return (iv.mpf(2) ** m * (iv.pi ** (m - 1)) / dfact) * (r_iv ** n_odd)


def int_sin_even_iv(n, cos_a):
    s2 = iv.mpf(1) - cos_a * cos_a
    if s2.b <= 0:
        return iv.mpf(0)
    if s2.a < 0:
        s2 = iv.mpf((mp.mpf(0), mp.mpf(s2.b._mpi_[1])))
    sin_a = iv.sqrt(s2)
    alpha = iv.atan2(sin_a, cos_a)
    I = alpha
    s_pow = sin_a
    for k in range(1, n // 2 + 1):
        I = (iv.mpf(2 * k - 1) / iv.mpf(2 * k)) * I - (cos_a * s_pow) / iv.mpf(2 * k)
        s_pow = s_pow * s2
    return I


V24_UNIT = vol_ball_iv(24, iv.mpf(1))
V23_UNIT = vol_ball_odd_iv(23, iv.mpf(1))
V22_UNIT = vol_ball_iv(22, iv.mpf(1))


def vol_cap_24_iv(r_iv, h_iv):
    if r_iv.b <= h_iv.a:
        return iv.mpf(0)
    cos_a = h_iv / r_iv
    if cos_a.a >= 1:
        return iv.mpf(0)
    return V23_UNIT * (r_iv ** 24) * int_sin_even_iv(24, cos_a)


POLY11_COEFFS = [
    iv.mpf(((-1) ** j) * math.comb(11, j)) / iv.mpf(2 * j + 1)
    for j in range(12)
]


def int_1m_u2_11_iv(t_iv):
    t2 = t_iv * t_iv
    acc = iv.mpf(0)
    tp = t_iv
    for c in POLY11_COEFFS:
        acc = acc + c * tp
        tp = tp * t2
    return acc


def vol_two_caps_24_ub_iv(r_iv, cos_theta_iv, n_sub=10):
    cos_a = iv.sqrt((iv.mpf(1) + cos_theta_iv) / iv.mpf(2))
    sin_a = iv.sqrt((iv.mpf(1) - cos_theta_iv) / iv.mpf(2))
    x_min = iv.mpf(1) / cos_a
    if r_iv.b <= x_min.a:
        return iv.mpf(0)
    r2 = r_iv * r_iv
    x1_star = cos_a + sin_a * iv.sqrt(r2 - iv.mpf(1))
    piece2 = vol_cap_24_iv(r_iv, x1_star)
    dx = (x1_star - x_min) / iv.mpf(n_sub)
    acc = iv.mpf(0)
    for k in range(n_sub):
        xa = x_min + iv.mpf(k) * dx
        xb = x_min + iv.mpf(k + 1) * dx
        x_box = iv.mpf((xa.a, xb.b))
        a = r2 - x_box * x_box
        if a.a < 0:
            a = iv.mpf((mp.mpf(0), a.b))
        sq_a = iv.sqrt(a)
        y_max = (x_box * cos_a - iv.mpf(1)) / sin_a
        if y_max.a < 0:
            y_max = iv.mpf((mp.mpf(0), y_max.b))
        t_box = y_max / sq_a
        if t_box.b > 1:
            t_box = iv.mpf((t_box.a, mp.mpf(1)))
        P_hi = int_1m_u2_11_iv(iv.mpf(t_box.b))
        a_hi = r2 - xa * xa
        val_hi = (a_hi ** 11) * iv.sqrt(a_hi) * P_hi
        acc = acc + val_hi * dx
    return iv.mpf(2) * V22_UNIT * acc + piece2


def build_leech_cdf_bounds(M_grid=2000):
    assert 1 + 196560 // 2 + 16773120 // 2 + 398034000 // 48 == (1 << 24)
    assert 2 + 2 * 4600 + 2 * 47104 + 93150 == 196560
    assert 32 + 9200 * 4 + 94208 * 1 == (196560 * 16) // 24
    assert 512 + 9200 * 16 + 94208 * 1 == (3 * 196560 * 256) // (24 * 26)
    assert 8192 + 9200 * 64 + 94208 * 1 == (15 * 196560 * 4096) // (24 * 26 * 28)

    N4 = iv.mpf(196560)
    N6 = iv.mpf(16773120)
    h4 = iv.mpf(1)
    h6 = iv.sqrt(iv.mpf(3) / iv.mpf(2))
    P4_2 = iv.mpf(196560 * 4600 // 2)
    P4_1 = iv.mpf(196560 * 47104 // 2)
    R_cov = iv.sqrt(iv.mpf(2))

    ts = [iv.mpf(1) + iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    rs = [iv.sqrt(t) for t in ts]

    F_lb_raw = [mp.mpf(0)] * (M_grid + 1)
    F_ub_simple = [mp.mpf(1)] * (M_grid + 1)
    F_ub_bonf2 = [mp.mpf(1)] * (M_grid + 1)

    cur_lb = mp.mpf(0)
    r_disj_sq = mp.mpf(4) / mp.mpf(3)
    for k in range(M_grid + 1):
        r = rs[k]
        vb = vol_ball_iv(24, r)
        c4 = vol_cap_24_iv(r, h4)
        c6 = vol_cap_24_iv(r, h6)
        lb_val = vb - N4 * c4 - N6 * c6
        if lb_val.a > cur_lb:
            cur_lb = lb_val.a
        F_lb_raw[k] = cur_lb

        if ts[k].b <= r_disj_sq:
            ub_ex = min(mp.mpf(1), (vb - N4 * c4).b)
            F_ub_simple[k] = ub_ex
            F_ub_bonf2[k] = ub_ex
        else:
            F_ub_simple[k] = min(mp.mpf(1), vb.b)
            base = vb - N4 * c4
            if base.b < 1:
                ov2 = vol_two_caps_24_ub_iv(r, iv.mpf(1) / iv.mpf(2), n_sub=10)
                ov1 = vol_two_caps_24_ub_iv(r, iv.mpf(1) / iv.mpf(4), n_sub=10) if ts[k].b > mp.mpf(8) / mp.mpf(5) else iv.mpf(0)
                F_ub_bonf2[k] = min(mp.mpf(1), (base + P4_2 * ov2 + P4_1 * ov1).b)
            else:
                F_ub_bonf2[k] = mp.mpf(1)

    for k in range(M_grid - 1, -1, -1):
        F_ub_simple[k] = min(F_ub_simple[k], F_ub_simple[k + 1])
        F_ub_bonf2[k] = min(F_ub_bonf2[k], F_ub_bonf2[k + 1])

    # Brunn-Minkowski concavity boost on [1, 2]
    g_lb = [iv.mpf(F_lb_raw[k]) ** (iv.mpf(1) / iv.mpf(24)) for k in range(M_grid + 1)]
    F_lb_bm = list(F_lb_raw)
    best_slope = None
    for k in range(M_grid):
        slope_iv = (iv.mpf(1) - g_lb[k]) / (R_cov - rs[k])
        if best_slope is None or slope_iv.b < best_slope.b:
            best_slope = slope_iv
        g_bm = iv.mpf(1) - best_slope * (R_cov - rs[k])
        if g_bm.a > 0:
            f_bm = (g_bm ** 24).a
            if f_bm > F_lb_bm[k]:
                F_lb_bm[k] = f_bm
    F_lb_bm[M_grid] = mp.mpf(1)

    for k in range(1, M_grid + 1):
        if F_lb_bm[k] < F_lb_bm[k - 1]:
            F_lb_bm[k] = F_lb_bm[k - 1]
        assert F_lb_bm[k] <= F_ub_bonf2[k] + mp.mpf("1e-40")

    return ts, F_lb_raw, F_lb_bm, F_ub_simple, F_ub_bonf2


def certify_leech_interval(p_lo, p_hi, ts, F_lb_arr, F_ub_arr, step_stride=1):
    """
    Rigorous outward-rounded LOWER BOUND on kappa_p(Lambda_24) valid simultaneously
    for EVERY real p in [p_lo, p_hi] (works for point p_lo == p_hi too!).

    Uses the exact continuous piecewise-point minorant psi(t) <= t^{p/2-1}(a(p)-t):
      Let a0 = a(p_lo) <= a(p), sa = p_lo/2, sb = p_hi/2.
      - On [0, 1]: psi(t) = t^{sb-1}(a0 - t)  (exact analytic integral against 12*V24(1)*t^11 dt)
      - On [1, a0]: psi(t) = t^{sa-1}(a0 - t)  (Phi_L(t) := -psi(t) has single min at t0 = a0*(p_lo-2)/p_lo)
      - On [a0, 2]: psi(t) = t^{sb-1}(a0 - t)  (Phi_R(t) := -psi(t) is strictly increasing on [a0, 2]!)
    Note: Phi(t) = -psi(t) is continuous across t = a0 (where Phi(a0) = 0!), so Stieltjes integration
    by parts gives:
      int_1^2 psi(t) dF(t) = -Phi(2) + Phi(1)*V24(1) + int_1^2 Phi'(t) F(t) dt,
    where Phi'(t) <= 0 on [1, t0] and Phi'(t) >= 0 on [t0, 2]!
    """
    pa = iv.mpf(p_lo)
    pb = iv.mpf(p_hi)
    assert pa.a > 0 and pa.b <= pb.a + mp.mpf("1e-45")
    sa = pa / iv.mpf(2)
    sb = pb / iv.mpf(2)
    a0 = iv.mpf(48) * (pa + iv.mpf(22)) / (iv.mpf(25) * (pa + iv.mpf(24)))
    # Note: a0 > 1.76 > 1 and a0 < 1.92 < 2 for all p > 0!
    assert a0.a > 1 and a0.b < 2

    # 1. Exact analytic integral on [0, 1] of t^{sb-1}(a0 - t) * 12*V24(1)*t^11 dt
    delta_01 = iv.mpf(12) * V24_UNIT * (a0 / (iv.mpf(11) + sb) - iv.mpf(1) / (iv.mpf(12) + sb))

    # 2. Piecewise Phi(t) = -psi(t) on [1, 2]
    def phi_L(t):
        return (t ** (sa - iv.mpf(1))) * (t - a0)

    def phi_R(t):
        return (t ** (sb - iv.mpf(1))) * (t - a0)

    def phi(t):
        if t.b <= a0.a:
            return phi_L(t)
        if t.a >= a0.b:
            return phi_R(t)
        # If t straddles a0 (only possible at grid point near a0), conservatively enclose both
        v1 = phi_L(t)
        v2 = phi_R(t)
        return iv.mpf((min(v1.a, v2.a), max(v1.b, v2.b)))

    t0_iv = a0 * (pa - iv.mpf(2)) / pa  # <= a0 always!
    M_full = len(ts) - 1
    idxs = list(range(0, M_full, step_stride))
    if idxs[-1] != M_full:
        idxs.append(M_full)

    int_12_lb = iv.mpf(0)
    for j in range(len(idxs) - 1):
        i0 = idxs[j]
        i1 = idxs[j + 1]
        ta = ts[i0]
        tb = ts[i1]
        flb = iv.mpf(F_lb_arr[i0])
        fub = iv.mpf(F_ub_arr[i1])
        if tb.b <= t0_iv.a:
            # Phi' <= 0 on [ta, tb]
            int_12_lb = int_12_lb + (phi_L(tb) - phi_L(ta)) * fub
        elif ta.a >= t0_iv.b:
            # Phi' >= 0 on [ta, tb] (may straddle a0, which is fine since Phi is continuous and increasing!)
            int_12_lb = int_12_lb + (phi(tb) - phi(ta)) * flb
        else:
            t0_c = iv.mpf((max(ta.a, t0_iv.a), min(tb.b, t0_iv.b)))
            int_12_lb = int_12_lb + phi_L(t0_c) * (fub - flb) - phi_L(ta) * fub + phi(tb) * flb

    delta_12 = -phi_R(iv.mpf(2)) + phi_L(iv.mpf(1)) * V24_UNIT + int_12_lb
    delta_tot = delta_01 + delta_12
    # Lower bound prefactor at p = p_lo (strictly increasing in p > 0!)
    pref_lo = iv.mpf(25) * pa * (iv.mpf(24) + pa) / iv.mpf(14352)
    return pref_lo * delta_tot


def main():
    t0 = time.time()
    M_grid = 2000
    ts, F_lb_raw, F_lb_bm, F_ub_simple, F_ub_bonf2 = build_leech_cdf_bounds(M_grid)
    print(f"Built 50-dps Leech CDF bounds on [1, 2] (M={M_grid}) in {time.time()-t0:.2f}s")

    dt = iv.mpf(1) / iv.mpf(M_grid)
    int_F_raw = sum((iv.mpf(F_lb_raw[k]) * dt for k in range(M_grid)), iv.mpf(0))
    int_F_bm = sum((iv.mpf(F_lb_bm[k]) * dt for k in range(M_grid)), iv.mpf(0))
    G_ub_raw = (iv.mpf(2) - V24_UNIT / iv.mpf(13) - int_F_raw) / iv.mpf(24)
    G_ub_bm = (iv.mpf(2) - V24_UNIT / iv.mpf(13) - int_F_bm) / iv.mpf(24)
    print(f"  G(Lambda_24) <= {mp.nstr(G_ub_raw.b, 12)} (raw Bonf1)")
    print(f"  G(Lambda_24) <= {mp.nstr(G_ub_bm.b, 12)} (Bonf1 + Brunn-Minkowski boost!)")

    print("\n" + "=" * 98)
    print("LEECH LATTICE LAMBDA_24 L^p CERTIFICATION (50-dps outward-rounded, ZERO Monte Carlo)")
    print("=" * 98)
    print(f"{'p':>5} | {'Bonf1 only':>15} | {'Bonf1 + BM':>15} | {'Bonf2 + BM':>15} | {'c_p lb (Bonf2+BM)':>18} | {'Status'}")
    print("-" * 98)
    point_table = []
    for p_val in [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30, 32, 33, 34, 35, 36, 40, 50, 100, 200]:
        pv = mp.mpf(p_val)
        k_raw = certify_leech_interval(pv, pv, ts, F_lb_raw, F_ub_simple)
        k_bm1 = certify_leech_interval(pv, pv, ts, F_lb_bm, F_ub_simple)
        k_bm2 = certify_leech_interval(pv, pv, ts, F_lb_bm, F_ub_bonf2)
        c_bm2 = k_bm2 / iv.mpf(24)
        st = "CERTIFIED (Bonf2+BM)" if k_bm2.a > 0 else "inconclusive (bonf)"
        if k_bm1.a > 0:
            st = "CERTIFIED (Bonf1+BM)"
        print(
            f"{p_val:5d} | {float(k_raw.a):+15.5e} | {float(k_bm1.a):+15.5e} | "
            f"{float(k_bm2.a):+15.5e} | {float(c_bm2.a):+18.6e} | {st}"
        )
        point_table.append({
            "p": p_val,
            "kappa_lb_bonf1": float(k_raw.a),
            "kappa_lb_bonf1_bm": float(k_bm1.a),
            "kappa_lb_bonf2_bm": float(k_bm2.a),
            "c_p_lb_bonf2_bm": float(c_bm2.a),
            "certified_bonf1": bool(k_raw.a > 0),
            "certified_bonf1_bm": bool(k_bm1.a > 0),
            "certified_bonf2_bm": bool(k_bm2.a > 0),
        })

    def find_max_cert_p(F_lb_arr, F_ub_arr):
        lo = mp.mpf(30)
        hi = mp.mpf(36)
        for _ in range(35):
            mid = (lo + hi) / 2
            k_val = certify_leech_interval(mid, mid, ts, F_lb_arr, F_ub_arr)
            if k_val.a > 0:
                lo = mid
            else:
                hi = mid
        return lo

    pmax_bm1 = find_max_cert_p(F_lb_bm, F_ub_simple)
    pmax_bm2 = find_max_cert_p(F_lb_bm, F_ub_bonf2)
    print(f"\nMax rigorously certified p:")
    print(f"  Bonf1 + BM (zero pair counts): p_max = {mp.nstr(pmax_bm1, 8)}")
    print(f"  Bonf2 + BM (with pair counts): p_max = {mp.nstr(pmax_bm2, 8)}")

    # Continuous real-p certification using step_stride=5 (400 subintervals on [1,2], super fast!)
    t_c = time.time()
    def certify_continuous(p_lo_str, p_hi_str, F_lb_arr, F_ub_arr):
        p_lo = mp.mpf(p_lo_str)
        p_hi = mp.mpf(p_hi_str)
        # Adaptive stack starting from coarse steps of 0.5
        pts = [p_lo]
        cur = mp.mpf("0.5")
        while cur < p_hi:
            if cur > pts[-1]:
                pts.append(cur)
            cur += mp.mpf("0.5")
        pts.append(p_hi)
        min_k = None
        n_leaves = 0
        for j in range(len(pts) - 1):
            stack = [(pts[j], pts[j + 1], 0)]
            while stack:
                a0, b0, dep = stack.pop()
                # Use stride=4 for speed, fall back to stride=1 near the upper edge if needed
                stride = 4 if dep < 3 else 1
                kb = certify_leech_interval(a0, b0, ts, F_lb_arr, F_ub_arr, step_stride=stride)
                if kb.a > 0:
                    n_leaves += 1
                    if min_k is None or kb.a < min_k:
                        min_k = kb.a
                else:
                    assert dep < 10, f"Failed on [{a0}, {b0}]: {kb.a}"
                    m0 = (a0 + b0) / 2
                    stack.append((a0, m0, dep + 1))
                    stack.append((m0, b0, dep + 1))
        return n_leaves, float(min_k)

    n1, mk1 = certify_continuous("0.01", "32.5", F_lb_bm, F_ub_simple)
    print(f"\n[PASS] CERTIFIED kappa_p(Lambda_24) > 0 FOR EVERY REAL p in [0.01, 32.5] (Bonf1+BM, {n1} boxes, ZERO pair counts, ZERO MC, min_lb={mk1:+.4e})!")
    n2, mk2 = certify_continuous("0.01", "34.0", F_lb_bm, F_ub_bonf2)
    print(f"[PASS] CERTIFIED kappa_p(Lambda_24) > 0 FOR EVERY REAL p in [0.01, 34.0] (Bonf2+BM, {n2} boxes, ZERO MC, min_lb={mk2:+.4e}) in {time.time()-t_c:.2f}s!")

    out = {
        "M_grid_on_1_to_2": M_grid,
        "G_ub_bonf1": mp.nstr(G_ub_raw.b, 15),
        "G_ub_bonf1_bm": mp.nstr(G_ub_bm.b, 15),
        "p_max_certified_bonf1_bm": float(pmax_bm1),
        "p_max_certified_bonf2_bm": float(pmax_bm2),
        "continuous_certified_range_bonf1_bm": [0.01, 32.5],
        "continuous_boxes_bonf1_bm": n1,
        "min_kappa_lb_bonf1_bm": mk1,
        "continuous_certified_range_bonf2_bm": [0.01, 34.0],
        "continuous_boxes_bonf2_bm": n2,
        "min_kappa_lb_bonf2_bm": mk2,
        "point_table": point_table,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "p3_leech_lp_certify_receipt.json").write_text(json.dumps(out, indent=2))
    print(f"Saved receipt to {OUT_DIR / 'p3_leech_lp_certify_receipt.json'}")


if __name__ == "__main__":
    main()
