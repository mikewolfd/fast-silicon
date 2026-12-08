#!/usr/bin/env python3
"""
100% Rigorous 50-Digit Outward-Rounded (mpmath.iv) ZERO-MC Extension of Theorem 3 (Leech Lambda_24)
Pushing Continuous Real-p Certification Beyond p = 41.5!

Improvements over certify_50dps_zero_mc.py (keeping ZERO MC, ZERO truncation, ZERO quadrature):
  1. MM-Optimal Continuous + Integer Telescoping Annulus Jensen (W3_mm_cont & W3_mm_int):
     For ANY strictly positive annulus weights w_i > 0 on B(0, r), convexity of s -> w_i/(w_i + s)
     gives the 100% rigorous lower bound F(r) >= sum_i nu_i * w_i / (w_i + mu_i), where
     mu_i = (O w)_i / nu_i uses ONLY exact closed-form two-ball overlaps!
     And for integer weights m_i in Z_{>=1}, the exact integer convex hull psi_{m_i}(mu_i) strictly
     dominates m_i/(m_i + mu_i).
     Weights are discovered in float64 and CERTIFIED in 50-dps outward-rounded mpmath.iv!
  2. Wide-Span Optimal-Kernel Primal Cauchy-Schwarz (W2_wide, K=24 radii spanning [1.0, r]).
  3. Exact 50-dps Brunn-Minkowski Concave Hull + Prekopa-Leindler Sphere-by-Sphere Dawson-Sankoff.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from pathlib import Path
import mpmath as mp
from mpmath import iv
import numpy as np

# Import exact 50-dps primitives from this artifact directory
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from certify_50dps_zero_mc import (
    lo_mpf, hi_mpf,
    vol_ball_even_iv, vol_ball_odd_iv, vol_cap_even_iv, vol_two_balls_even_iv,
    sphere_cap_prob_even_iv, _make_Im_coeffs_iv, sphere_two_cap_xi_logconc_ub_iv,
    dawson_sankoff_union_lb_iv, brunn_minkowski_concave_hull_iv,
)
from leech_zeromc_hunter_probe import V24 as V24_F, SHELLS as SHELLS_F, vol_two_balls as vol_two_balls_f

SCRATCH = Path(__file__).resolve().parent
iv.dps = 50
mp.mp.dps = 50


def find_optimal_annulus_weights_float(r_f: float, M_bins: int = 36):
    """Discover optimal positive weights w (continuous) and m (integer) in float64."""
    r_lo = min(0.95, max(0.75, 2.0 - r_f))
    u = np.linspace(0.0, 1.0, M_bins)
    edges = np.concatenate([[0.0], r_lo + (r_f - r_lo) * u])
    vols = V24_F * (edges ** 24)
    nu = np.diff(vols)
    M = len(nu)

    J = np.zeros((M + 1, M + 1), dtype=np.float64)
    for a in range(1, M + 1):
        for b in range(a, M + 1):
            val = 0.0
            for d, cnt in SHELLS_F:
                if d < edges[a] + edges[b]:
                    val += cnt * vol_two_balls_f(edges[a], edges[b], d)
            J[a, b] = J[b, a] = val
    O = np.maximum(0.0, J[1:, 1:] - J[:-1, 1:] - J[1:, :-1] + J[:-1, :-1])

    # MM multiplicative ascent for continuous positive weights
    w = np.exp(-14.0 * np.arange(M) / M)
    best_c = 0.0
    best_w = w.copy()
    for _ in range(100):
        Ow = O @ w
        D = nu * w + Ow
        val = float(np.sum((nu * nu * w) / D))
        if val > best_c:
            best_c = val
            best_w = w.copy()
        num = (nu * nu * Ow) / (D * D)
        coeff = (nu * nu * w) / (D * D)
        den = O @ coeff + 1e-300
        ratio = np.where(num > 0, num / den, 1.0)
        w = w * (ratio ** 0.45)
        w /= float(np.max(w))
        w = np.maximum(w, 1e-16)

    # Find best integer weight vector m_vec for exact integer convex hull psi_m
    def eval_int(mv):
        mu = (O @ mv) / nu
        k0 = np.floor(mu)
        psi = mv * (mv + 2.0 * k0 + 1.0 - mu) / ((mv + k0) * (mv + k0 + 1.0))
        return float(np.sum(nu * psi))

    best_m = np.ones(M, dtype=np.int64)
    best_i = eval_int(best_m.astype(np.float64))
    wn = best_w / max(float(np.min(best_w[best_w > 1e-10])), 1e-10)
    for S in [0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]:
        mv = np.clip(np.rint(S * wn), 1.0, 1e8).astype(np.int64)
        vi = eval_int(mv.astype(np.float64))
        if vi > best_i:
            best_i = vi
            best_m = mv.copy()
    for C in [10, 100, 1000, 50000]:
        for alpha in [2.0, 6.0, 12.0, 20.0]:
            mv = np.clip(np.rint(C * np.exp(-alpha * np.arange(M) / M)), 1.0, 1e8).astype(np.int64)
            vi = eval_int(mv.astype(np.float64))
            if vi > best_i:
                best_i = vi
                best_m = mv.copy()

    # Quantize continuous weights cleanly to exact rational floats (positive!)
    # Compare best_c vs best_i to pick whether to certify continuous or integer (or both!)
    return edges.tolist(), best_w.tolist(), best_m.tolist(), best_c, best_i


def certify_annulus_jensen_50dps(r_iv, edges_f, w_cont_f, m_int_list, shells_iv, V23, V24):
    """
    100% rigorous 50-dps outward-rounded verification of BOTH:
      (a) Continuous positive-weight annulus Jensen: F(r) >= sum_i nu_i * w_i / (w_i + mu_i_hi)
      (b) Integer-weight annulus convex-hull Jensen: F(r) >= sum_i nu_i * psi_{m_i}(mu_i_hi)
    using ZERO quadrature (exact closed-form two-ball overlaps in 50-dps iv)!
    """
    M = len(edges_f) - 1
    edges_iv = [iv.mpf(0)] + [iv.mpf(e) for e in edges_f[1:-1]] + [r_iv]
    # Verify strictly increasing edges inside [0, r_iv]
    for j in range(M):
        assert edges_iv[j].b < edges_iv[j + 1].a
    vols = [iv.mpf(0)] + [V24 * (e ** 24) for e in edges_iv[1:]]
    nu = [vols[i + 1] - vols[i] for i in range(M)]

    # Exact closed-form J(e_a, e_b) = sum_{v != 0} Vol(B(0, e_a) cap B(v, e_b)) in 50-dps iv!
    active = [(d_iv, cnt_iv) for d_iv, _, cnt_iv in shells_iv if d_iv.a < (iv.mpf(2) * r_iv).b]
    J = [[iv.mpf(0)] * (M + 1) for _ in range(M + 1)]
    for a in range(1, M + 1):
        ea = edges_iv[a]
        for b in range(a, M + 1):
            eb = edges_iv[b]
            acc = iv.mpf(0)
            for d_iv, cnt_iv in active:
                if d_iv.a < (ea + eb).b:
                    acc = acc + cnt_iv * vol_two_balls_even_iv(24, ea, eb, d_iv, V23, V24)
            J[a][b] = J[b][a] = acc

    # Exact annulus overlap matrix O[i][s] >= 0 (guaranteed nonnegative since A_i, A_s are disjoint annuli!)
    O = [[None] * M for _ in range(M)]
    for i in range(M):
        for s in range(M):
            o_is = J[i + 1][s + 1] - J[i][s + 1] - J[i + 1][s] + J[i][s]
            if o_is.a < 0:
                o_is = iv.mpf((mp.mpf(0), max(mp.mpf(0), hi_mpf(o_is))))
            O[i][s] = o_is

    # (a) Continuous positive weights
    w_iv = [iv.mpf(max(1e-20, float(x))) for x in w_cont_f]
    tot_cont = iv.mpf(0)
    for i in range(M):
        ow_i = iv.mpf(0)
        for s in range(M):
            ow_i = ow_i + O[i][s] * w_iv[s]
        mu_hi = hi_mpf(ow_i / nu[i])
        tot_cont = tot_cont + nu[i] * w_iv[i] / (w_iv[i] + iv.mpf(mu_hi))

    # (b) Integer convex-hull weights
    m_iv = [iv.mpf(int(x)) for x in m_int_list]
    tot_int = iv.mpf(0)
    for i in range(M):
        om_i = iv.mpf(0)
        for s in range(M):
            om_i = om_i + O[i][s] * m_iv[s]
        mu_hi = hi_mpf(om_i / nu[i])
        k0 = int(mp.floor(mu_hi))
        k0_iv = iv.mpf(k0)
        mi = m_iv[i]
        psi_lb = mi * (mi + iv.mpf(2) * k0_iv + iv.mpf(1) - iv.mpf(mu_hi)) / ((mi + k0_iv) * (mi + k0_iv + iv.mpf(1)))
        tot_int = tot_int + nu[i] * psi_lb

    best = max(lo_mpf(tot_cont), lo_mpf(tot_int))
    return iv.mpf(min(mp.mpf(1), best))


def main(write_receipt: bool = True):
    t0 = time.time()
    M_grid = 800
    print("=" * 92)
    print(f"50-DPS OUTWARD-ROUNDED ZERO-MC EXTENSION OF LEECH LAMBDA_24 CERTIFICATION (M_grid={M_grid})")
    print("=" * 92)

    V24 = vol_ball_even_iv(24, iv.mpf(1))
    V23 = vol_ball_odd_iv(23, iv.mpf(1))
    dfact21 = math.prod(range(1, 22, 2))
    ratio_om_24 = iv.mpf((2 ** 11) * math.factorial(11)) / (iv.mpf(dfact21) * iv.pi)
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
    pairs_r4 = [(iv.mpf(1) / iv.mpf(2), iv.mpf(4600)), (iv.mpf(1) / iv.mpf(4), iv.mpf(47104))]

    ts = [iv.mpf(1) + iv.mpf(k) / iv.mpf(M_grid) for k in range(M_grid + 1)]
    rs = [iv.sqrt(t) for t in ts]

    F_lb_new = [mp.mpf(0)] * (M_grid + 1)
    F_ub_nopair = [mp.mpf(1)] * (M_grid + 1)
    P_in_ub_r4 = [mp.mpf(1)] * (M_grid + 1)
    F_lb_new[0] = lo_mpf(V24)
    F_ub_nopair[0] = hi_mpf(V24)

    # Evaluate our MM-optimal 50-dps annulus Jensen on strategic knots in [1.62, 2.0]!
    # (Brunn-Minkowski concave hull fills all intermediate points rigorously!)
    knot_ks = set()
    for k in range(1, M_grid + 1):
        t_val = 1.0 + k / M_grid
        if (1.64 <= t_val <= 1.72 and k % 16 == 0) or (1.72 < t_val <= 1.98 and k % 8 == 0) or k == M_grid:
            knot_ks.add(k)
    print(f"  Evaluating MM-optimal 50-dps W3 annulus Jensen at {len(knot_ks)} strategic knots (M_bins=36)...", flush=True)

    for k in range(1, M_grid + 1):
        r = rs[k]
        t_val = float(ts[k].mid)
        vb = vol_ball_even_iv(24, r)
        c4 = vol_cap_even_iv(24, r, h4, V23, V24)
        c6 = vol_cap_even_iv(24, r, h6, V23, V24)
        fb1 = vb - N4 * c4 - N6 * c6
        f_best_k = lo_mpf(fb1)

        if k in knot_ks:
            r_f = float(r.mid)
            edges_f, w_c, m_i, _, _ = find_optimal_annulus_weights_float(r_f, M_bins=36)
            f_mm = certify_annulus_jensen_50dps(r, edges_f, w_c, m_i, shells_24, V23, V24)
            if lo_mpf(f_mm) > f_best_k:
                f_best_k = lo_mpf(f_mm)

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

    F_lb_bm = brunn_minkowski_concave_hull_iv(24, rs, F_lb_new, R_cov, ends_at_rcov=True)
    for k in range(M_grid + 1):
        assert F_lb_bm[k] <= F_ub_sph[k] + mp.mpf("1e-40")

    dt = iv.mpf(1) / iv.mpf(M_grid)
    I0 = iv.mpf(1) - V24 / iv.mpf(13)
    G_ub_new = (I0 + sum((iv.mpf(1) - iv.mpf(F_lb_bm[k])) * dt for k in range(M_grid))) / iv.mpf(24)
    G_lb_sph = (I0 + sum((iv.mpf(1) - iv.mpf(F_ub_sph[k + 1])) * dt for k in range(M_grid))) / iv.mpf(24)
    print(f"  50-dps Leech G_lb (Sphere-DS R_4):   >= {mp.nstr(lo_mpf(G_lb_sph), 12)}")
    print(f"  50-dps Leech G_ub (NEW MM-W3 + BM):  <= {mp.nstr(hi_mpf(G_ub_new), 12)}  (old 0.0664834579, exact 0.06575238)")

    def certify_interval(p_lo, p_hi, F_lb_arr, F_ub_arr, step_stride=1, normalized_by_p=False):
        pa = iv.mpf(p_lo)
        pb = iv.mpf(p_hi)
        sa = pa / iv.mpf(2)
        sb = pb / iv.mpf(2)
        a0 = iv.mpf(48) * (pa + iv.mpf(22)) / (iv.mpf(25) * (pa + iv.mpf(24)))
        delta_01 = iv.mpf(12) * V24 * (a0 / (iv.mpf(11) + sb) - iv.mpf(1) / (iv.mpf(12) + sb))
        def phi_L(t): return (t ** (sa - iv.mpf(1))) * (t - a0)
        def phi_R(t): return (t ** (sb - iv.mpf(1))) * (t - a0)
        def phi(t):
            if t.b <= a0.a: return phi_L(t)
            if t.a >= a0.b: return phi_R(t)
            v1, v2 = phi_L(t), phi_R(t)
            return iv.mpf((min(lo_mpf(v1), lo_mpf(v2)), max(hi_mpf(v1), hi_mpf(v2))))
        # For 0 < p <= 2, s = p/2 <= 1 => phi'(t) = t^{s-2}(s*t + (1-s)*a0) > 0 everywhere on [1, 2],
        # so the turning point t0 = a0*(p-2)/p <= 0 < 1 = min(ts)!
        if pb.b <= 2:
            t0_iv = iv.mpf(0)
        else:
            t0_iv = a0 * (pa - iv.mpf(2)) / pa
        idxs = list(range(0, M_grid, step_stride))
        if idxs[-1] != M_grid: idxs.append(M_grid)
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
        if normalized_by_p:
            # Certifies kappa_p / p >= (25*(24+p_lo)/14352) * (delta_01 + delta_12) > 0 for all p > 0 in [p_lo, p_hi]!
            pref_norm = iv.mpf(25) * (iv.mpf(24) + pa) / iv.mpf(14352)
            return pref_norm * (delta_01 + delta_12)
        pref_lo = iv.mpf(25) * pa * (iv.mpf(24) + pa) / iv.mpf(14352)
        return pref_lo * (delta_01 + delta_12)

    def find_pmax(F_lb_arr, F_ub_arr):
        lo, hi = mp.mpf(35), mp.mpf(55)
        for _ in range(30):
            mid = (lo + hi) / 2
            if lo_mpf(certify_interval(mid, mid, F_lb_arr, F_ub_arr)) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    pmax_np = find_pmax(F_lb_bm, F_ub_nopair)
    pmax_p = find_pmax(F_lb_bm, F_ub_sph)
    print(f"  NEW 50-dps pointwise p_max (ZERO pairs):   {mp.nstr(pmax_np, 8)}  (old 39.0061)")
    print(f"  NEW 50-dps pointwise p_max (with R_4):     {mp.nstr(pmax_p, 8)}  (old 42.1170)")

    def certify_cont(p_hi_val, F_lb_arr, F_ub_arr):
        # First certify (0, 0.01] directly via kappa_p / p > 0 (zero gap near p -> 0^+)!
        k0_norm = certify_interval(mp.mpf("0.0"), mp.mpf("0.01"), F_lb_arr, F_ub_arr, step_stride=1, normalized_by_p=True)
        assert lo_mpf(k0_norm) > 0, f"Failed normalized (0, 0.01] certification: {k0_norm}"
        pts = [mp.mpf("0.01")]
        cur = mp.mpf("1.0")
        p_hi = mp.mpf(p_hi_val)
        while cur < p_hi:
            pts.append(cur); cur += mp.mpf("1.0")
        pts.append(p_hi)
        min_k = lo_mpf(k0_norm) * mp.mpf("0.01")
        n_boxes = 1  # Box 0 covers (0, 0.01] via kappa_p / p > 0!
        for j in range(len(pts) - 1):
            stack = [(pts[j], pts[j + 1], 0)]
            while stack:
                a0, b0, dep = stack.pop()
                stride = 2 if dep < 2 else 1
                kb = certify_interval(a0, b0, F_lb_arr, F_ub_arr, step_stride=stride)
                if lo_mpf(kb) > 0:
                    n_boxes += 1
                    if lo_mpf(kb) < min_k:
                        min_k = lo_mpf(kb)
                else:
                    assert dep < 10, f"Failed on [{a0}, {b0}]"
                    m0 = (a0 + b0) / 2
                    stack.append((a0, m0, dep + 1))
                    stack.append((m0, b0, dep + 1))
        return n_boxes, float(min_k), float(lo_mpf(k0_norm))

    p_cont_np = f"{math.floor((float(pmax_np) - 0.15) * 2.0) / 2.0:.1f}"
    p_cont_p = f"{math.floor((float(pmax_p) - 0.15) * 2.0) / 2.0:.1f}"
    nb1, mk1, kn1 = certify_cont(p_cont_np, F_lb_bm, F_ub_nopair)
    print(f"  [PASS] 50-dps CERTIFIED kappa_p(Lambda_24) > 0 ALL REAL p in (0, {p_cont_np}] (ZERO pairs, {nb1} boxes, kappa_p/p>={kn1:+.4e} on (0,0.01])!")
    nb2, mk2, kn2 = certify_cont(p_cont_p, F_lb_bm, F_ub_sph)
    print(f"  [PASS] 50-dps CERTIFIED kappa_p(Lambda_24) > 0 ALL REAL p in (0, {p_cont_p}] (with R_4 pairs, {nb2} boxes, kappa_p/p>={kn2:+.4e} on (0,0.01])!")

    out = {
        "M_grid": M_grid,
        "G_lb_sphere_ds_50dps": mp.nstr(lo_mpf(G_lb_sph), 15),
        "G_ub_mm_w3_bm_50dps": mp.nstr(hi_mpf(G_ub_new), 15),
        "p_max_pointwise_zero_pairs": float(pmax_np),
        "p_max_pointwise_with_pairs": float(pmax_p),
        "continuous_certified_zero_pairs": [0.0, float(p_cont_np)],
        "continuous_boxes_zero_pairs": nb1,
        "min_kappa_lb_zero_pairs": mk1,
        "min_kappa_over_p_0_0p01_zero_pairs": kn1,
        "continuous_certified_with_pairs": [0.0, float(p_cont_p)],
        "continuous_boxes_with_pairs": nb2,
        "min_kappa_lb_with_pairs": mk2,
        "min_kappa_over_p_0_0p01_with_pairs": kn2,
        "wall_seconds": round(time.time() - t0, 2),
    }
    if write_receipt:
        out_path = HERE / "receipts" / "leech_50dps_extended_cert.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved {out_path.relative_to(HERE)} in {time.time()-t0:.2f}s!")
    return out


if __name__ == "__main__":
    main(write_receipt=("--no-write" not in sys.argv))
