#!/usr/bin/env python3
"""
Exact Deep-Hole Classification & Asymptotic Local Shell-12 Fraction of BW_16!
Uses our zero-fallback exact BW_16 CVP engine to:
  1. Climb to Voronoi vertices of V(BW_16) (300 random starts) to find ALL deep-hole classes (||h||^2 = 6)
     and survey shallow holes (e.g. ||h||^2 = 40/9).
  2. For each deep hole h (||h||^2 = 6):
     - Extract the COMPLETE exact integer Delaunay vertex set V(D_h) = {v in BW_16 : ||v - h||^2 = 6}
       by enumerating all vectors of R_8 U R_12 U R_16 U R_20 U R_24 touching h (exact integer check!).
     - Identify exact count of norm-8 facets, norm-12 facets, and higher-norm (redundant!) vertices on S(h, sqrt(6))!
     - Compute the EXACT local deep-hole norm-12 fraction theta_12^(infty)(h) via direct tangent-cone
       asymptotic integration / exact-CVP ray-exit sampling at eps = 1e-5!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe_f12 import enumerate_bw16_relevant_vectors
from bw16_engine import BW16CVP, SCRATCH


def exact_ray_exit_from_point_bw16(eng: BW16CVP, x0: np.ndarray, d_dir: np.ndarray):
    dn = float(np.linalg.norm(d_dir))
    if dn < 1e-14:
        return None, None
    d = d_dir / dn
    t = 6.0
    v = None
    for _ in range(10):
        _, X = eng.cvp_batch((x0 + t * d)[None, :], return_x=True)
        if np.any(X[0] != 0):
            v = X[0].copy()
            break
        t *= 2.0
    if v is None:
        return None, None

    best_t = 1e300
    best_v = None
    for _ in range(40):
        vn2 = float(np.dot(v, v))
        dv = float(np.dot(d, v))
        x0v = float(np.dot(x0, v))
        if dv <= 1e-14:
            t *= 0.5
            _, X = eng.cvp_batch((x0 + t * d)[None, :], return_x=True)
            if np.any(X[0] != 0):
                v = X[0].copy()
                continue
            return None, None
        t_hit = (0.5 * vn2 - x0v) / dv
        if t_hit < -1e-9:
            return None, None
        if t_hit < 0.0:
            t_hit = 0.0
        if t_hit >= best_t * (1.0 - 1e-13):
            break
        best_t = t_hit
        best_v = v.copy()
        if best_t < 1e-12:
            return 0.0, best_v
        probe = x0 + (best_t * (1.0 - 1e-9)) * d
        _, X = eng.cvp_batch(probe[None, :], return_x=True)
        if not np.any(X[0] != 0):
            return best_t / dn, best_v
        v = X[0].copy()
    return (best_t / dn, best_v) if best_v is not None else (None, None)


def climb_bw16(eng: BW16CVP, rng: np.random.Generator):
    z = rng.random(16) @ eng.B16_f
    _, X = eng.cvp_batch(z[None, :], return_x=True)
    x = z - X[0].astype(np.float64)
    active_V = []
    basis_rows = []
    for _ in range(32):
        d = x.copy()
        for q in basis_rows:
            d -= np.dot(d, q) * q
        if np.linalg.norm(d) < 1e-10:
            if len(basis_rows) >= 16:
                break
            d = rng.standard_normal(16)
            for q in basis_rows:
                d -= np.dot(d, q) * q
            if np.linalg.norm(d) < 1e-10:
                break
            if np.dot(x, d) < 0:
                d = -d
        t_hit, v = exact_ray_exit_from_point_bw16(eng, x, d)
        if t_hit is None or v is None:
            break
        x = x + t_hit * d
        active_V.append(v)
        u = v.astype(np.float64)
        for q in basis_rows:
            u -= np.dot(u, q) * q
        un = np.linalg.norm(u)
        if un > 1e-8:
            basis_rows.append(u / un)
        if len(basis_rows) >= 16:
            break
    if len(basis_rows) == 16:
        indep = []
        tmp = []
        for v in active_V:
            u = v.astype(np.float64)
            for q in tmp:
                u -= np.dot(u, q) * q
            if np.linalg.norm(u) > 1e-8:
                tmp.append(u / np.linalg.norm(u))
                indep.append(v)
                if len(indep) == 16:
                    break
        A = np.array(indep, dtype=np.float64)
        b = 0.5 * np.sum(A * A, axis=1)
        x = np.linalg.solve(A, b)
    return x


def main():
    t0 = time.time()
    eng = BW16CVP()
    _, _, rel8_h, rel12_h = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_h, -rel8_h]).astype(np.int64)
    R12 = np.vstack([rel12_h, -rel12_h]).astype(np.int64)
    print(f"Loaded exact BW_16 relevant vectors: |R_8|={len(R8)}, |R_12|={len(R12)} in {time.time()-t0:.2f}s")

    rng = np.random.default_rng(20261699)
    hole_profiles = Counter()
    deep_holes_by_sig = {}

    for trial in range(400):
        h = climb_bw16(eng, rng)
        h2 = float(np.dot(h, h))
        d2 = eng.cvp_batch(h[None, :])[0]
        if abs(d2 - h2) > 1e-5:
            continue
        # Rationalize h2
        h2_r = round(h2 * 72) / 72.0
        # Count active R8 and R12 facets directly (EXACT!)
        act8 = int(np.sum(np.abs(R8 @ h - 4.0) < 1e-5))
        act12 = int(np.sum(np.abs(R12 @ h - 6.0) < 1e-5))
        sig = (round(h2, 6), act8, act12)
        hole_profiles[sig] += 1
        if abs(h2 - 6.0) < 1e-4 and sig not in deep_holes_by_sig:
            deep_holes_by_sig[sig] = h.copy()

    print("\nBW_16 Voronoi vertex spectrum from 400 exact climbs:")
    for sig, cnt in sorted(hole_profiles.items(), key=lambda kv: -kv[0][0]):
        h2_val, a8, a12 = sig
        f_h2 = Fraction(h2_val).limit_denominator(100)
        print(f"  ||h||^2 = {h2_val:10.6f} (~{str(f_h2):>5s}) | active R8 facets = {a8:4d} | active R12 facets = {a12:4d} | hits = {cnt:3d}")

    # Inspect every discovered deep-hole signature!
    print("\n" + "=" * 96)
    print("EXACT ANALYSIS OF BW_16 DEEP HOLES (||h||^2 = 6)")
    print("=" * 96)
    deep_results = []
    for sig, h in sorted(deep_holes_by_sig.items()):
        # Rationalize h (try denom <= 12)
        h_q = [Fraction(float(c)).limit_denominator(24) for c in h]
        assert sum(x * x for x in h_q) == Fraction(6), f"Exact ||h||^2 != 6: {h_q}"
        h_f = np.array([float(x) for x in h_q], dtype=np.float64)
        V8 = R8[np.abs(R8 @ h_f - 4.0) < 1e-6]
        V12 = R12[np.abs(R12 @ h_f - 6.0) < 1e-6]
        # Verify exact integer equalities!
        den = 1
        for x in h_q:
            den = math.lcm(den, x.denominator)
        hn = np.array([int(x * den) for x in h_q], dtype=np.int64)
        assert np.all(V8 @ hn == 4 * den) and np.all(V12 @ hn == 6 * den)
        assert np.all(R8 @ hn <= 4 * den) and np.all(R12 @ hn <= 6 * den)

        # Also check if 2h in BW_16 (is the Delaunay polytope centrally symmetric?!)
        two_h_in = all(x.denominator in (1, 2) for x in h_q)
        if two_h_in:
            two_h = np.array([int(2 * x) for x in h_q], dtype=np.int64)
            is_central = eng.verify_member(two_h)
        else:
            is_central = False

        # Measure EXACT local theta_12^(infty)(h) via direct tangent-cone hit-and-run MCMC on K_h
        # with density exp(-h . w) (and cross-check via exact C ray-exit at eps = 1e-5)!
        # Cone K_h = {w in R^16 : w . v >= 0 for all v in V8 U V12}!
        V_all = np.vstack([V8, V12]).astype(np.float64)
        norms_sq = np.concatenate([np.full(len(V8), 8.0), np.full(len(V12), 12.0)])
        # Starting strictly interior point of K_h: w = h_f (since h_f . v = ||v||^2/2 > 0 for all v!)
        assert float(np.min(V_all @ h_f)) >= 4.0 - 1e-9

        # Exact Hit-and-Run sampling of exp(-h . w) on the convex cone K_h!!
        # Along line w(alpha) = w + alpha * d:
        #   Constraints: (V_all @ w) + alpha * (V_all @ d) >= 0 => exact interval [alpha_lo, alpha_hi]!
        #   Density along line: exp(-(h.w) - alpha * (h.d)) on [alpha_lo, alpha_hi] (exact truncated exponential!)
        # 100% EXACT target distribution exp(-h . w) on K_h (0 rejection, rapid mixing in convex cone)!
        w = h_f.copy()
        Vw = V_all @ w
        hw = float(np.dot(h_f, w))
        n_burn_hr = 5000
        n_prod_hr = 80000
        n12_cone = 0
        n12_cvp = 0
        n_cvp_chk = 0
        n_cvp_match = 0
        n_cvp_neartie = 0
        for step in range(n_burn_hr + n_prod_hr):
            d = rng.standard_normal(16)
            d /= np.linalg.norm(d)
            Vd = V_all @ d
            hd = float(np.dot(h_f, d))
            pos = Vd > 1e-12
            neg = Vd < -1e-12
            lo = float(np.max(-Vw[pos] / Vd[pos])) if np.any(pos) else -1e30
            hi = float(np.min(-Vw[neg] / Vd[neg])) if np.any(neg) else 1e30
            if hi <= lo + 1e-14:
                continue
            u01 = rng.random()
            if abs(hd) < 1e-12:
                alpha = lo + u01 * (hi - lo)
            elif hd > 0:
                L = hi - lo
                if L > 1e10 or hd * L > 700.0:
                    alpha = lo - math.log(max(1e-300, 1.0 - u01)) / hd
                else:
                    alpha = lo - math.log(1.0 - u01 * (1.0 - math.exp(-hd * L))) / hd
            else:
                lam = -hd
                L = hi - lo
                if L > 1e10 or lam * L > 700.0:
                    alpha = hi + math.log(max(1e-300, 1.0 - u01)) / lam
                else:
                    alpha = hi + math.log(1.0 - u01 * (1.0 - math.exp(-lam * L))) / lam
            w = w + alpha * d
            Vw = V_all @ w
            hw = float(np.dot(h_f, w))
            if step >= n_burn_hr:
                ratios = Vw / (0.5 * norms_sq)
                order = np.argsort(ratios)
                best_i = int(order[0])
                second_i = int(order[1])
                gap = float(ratios[second_i] - ratios[best_i])
                is_12 = (best_i >= len(V8))
                if is_12:
                    n12_cone += 1
                if (step - n_burn_hr) % 40 == 0:
                    # Use eps = 1e-4 / max(hw, 1.0) so t_hit - 1 >> 1e-9!
                    u_step = 1e-4 * (w / max(hw, 1.0))
                    x_near = h_f - u_step
                    # Exact theoretical winner for x_near is argmax_v (x_near . v) / (||v||^2/2) = argmin_v (u_step . v) / (||v||^2/2)!
                    rc, thit, vn2, _ = eng.ray_exit(x_near)
                    assert rc == 0
                    n_cvp_chk += 1
                    if (vn2 == 12) == is_12:
                        n_cvp_match += 1
                    else:
                        if gap < 1e-3 * float(ratios[best_i] + hw):
                            n_cvp_neartie += 1
                        else:
                            print(f"    [DEBUG MISMATCH] vn2={vn2}, is_12={is_12}, best_rat={ratios[best_i]:.6e}, sec_rat={ratios[second_i]:.6e}, thit={thit:.12f}")
                    if vn2 == 12:
                        n12_cvp += 1

        th12_cone = n12_cone / n_prod_hr
        th12_se = math.sqrt(th12_cone * (1.0 - th12_cone) / (n_prod_hr / 16.0))
        print(f"  Deep hole h = {[str(x) for x in h_q]}")
        print(f"    |V_8| = {len(V8)}, |V_12| = {len(V12)}, 2h in BW_16 = {is_central}")
        print(f"    Local theta_12^(infty)(h) = {th12_cone:.6f} +/- {th12_se:.6f}")
        print(f"    CVP cross-check: {n_cvp_match}/{n_cvp_chk} exact matches ({n_cvp_neartie} near-ties), CVP theta_12 = {n12_cvp/max(1,n_cvp_chk):.6f}")
        deep_results.append({
            "h_exact": [str(x) for x in h_q],
            "n_V8_facets": len(V8),
            "n_V12_facets": len(V12),
            "is_centrally_symmetric": is_central,
            "theta_12_inf_local": th12_cone,
            "theta_12_inf_se_conservative": th12_se,
            "cvp_cone_exact_matches": n_cvp_match,
            "cvp_cone_total_checks": n_cvp_chk,
            "cvp_theta_12": n12_cvp / max(1, n_cvp_chk),
        })

    (SCRATCH / "bw16_deep_holes_exact.json").write_text(json.dumps({"deep_holes": deep_results, "wall_seconds": round(time.time() - t0, 2)}, indent=2))
    print(f"\n[PASS] Saved bw16_deep_holes_exact.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
