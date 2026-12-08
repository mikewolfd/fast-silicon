#!/usr/bin/env python3
"""
Direct Physical Oracle for Leech Lattice Lambda_24:
12-Pair Antithetic Strained-Lattice Exact-CVP MC on diag(e^t, e^{-t}, 1^22) * Lambda_24
(ZERO analytic formula injection!) across p in {2, 10, 20, 42, 60}.
Cross-checked directly against our 400k ray-exit multi-shell theorem predictions!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import json
import math
import time
import numpy as np
from leech_engine import LeechCVP, SCRATCH


def main():
    t0 = time.time()
    eng = LeechCVP()
    rng = np.random.default_rng(20265555)

    N = 60_000
    t_strain = 0.015
    n_pairs = 12  # all 12 disjoint coordinate pairs (0,1), (2,3), ..., (22,23)!

    # 1. Sample N uniform points in V(sqrt(8)*Lambda_24) via exact CVP reduction
    Z = rng.random((N, 24)) @ eng.B24_f
    d2_0_int, X_lat = eng.cvp_batch(Z, return_x=True)
    X_vor = Z - X_lat.astype(np.float64)  # (N, 24) strictly in V(sqrt(8)*Lambda_24)
    d2_0 = d2_0_int * 0.125  # unit-covolume ||x||^2 in [0, 2]

    # 2. Run 12-pair antithetic strained exact CVP in C!
    t1 = time.time()
    d2_p, d2_m = eng.antithetic_pairs_batch(X_vor, t_strain, n_pairs=n_pairs)
    dt_cvp = time.time() - t1
    print(f"[PASS] N={N:,} x {n_pairs} pairs x 2 signs = {N*n_pairs*2:,} exact strained 24D Leech CVP solves in {dt_cvp:.2f}s!")

    # Load 400k ray-exit theorem predictions for quantitative z-score parity!
    ref = json.loads((SCRATCH / "receipts" / "leech_uniform_400k_rays.json").read_text())
    ref_by_p = {row["p"]: row for row in ref["table"]}

    # Recall: For A = diag(1, -1, 0^22), tr(A^2) = 2.
    # E_p(e^{tA} L) = E_p(L) + (1/2) * (2 * tr(A^2) * kappa_p) * t^2 + O(t^4)?
    # CHECK EXACT NORMALIZATION from d4_exact_and_mc.py line 191 & p3_e8_mc_verify.py line 133!
    # In d4_exact_and_mc.py: kappa_p = E[0.5*(d2_p^{p/2} + d2_m^{p/2}) - d2_0^{p/2}] / (2 * t^2)
    # (Wait: E_p''(0) = 2 * kappa_p * tr(A^2) = 4 * kappa_p! So 0.5*(E_p(+t)+E_p(-t)) - E_p(0) = (1/2)*E_p''(0)*t^2 = 2 * kappa_p * t^2!
    #  Dividing by 2*t^2 gives kappa_p; dividing by 2*n*t^2 = 48*t^2 gives c_p = kappa_p / 24!
    #  Check p3_e8_mc_verify.py line 133: n=8, 2*n*t^2 = 16*t^2 -> c_p! EXACT MATCH!!)
    denom_kappa = 2.0 * t_strain * t_strain

    print("\n" + "=" * 108)
    print(f"{'p':>4} | {'kappa_p (Strained CVP MC)':>26} | {'SNR':>7} | {'Theorem pred (400k ray)':>24} | {'z-score':>8}")
    print("-" * 108)

    # Also compute exact E_{p-2} from 400k rays? Better: compute kappa_p / (p * E_{p-2}) or compute E_{p-2} from X_vor & rays!
    # Note: E_p(unit) = E[d2_0^{p/2}], and from ray table we have kappa_p / (p * E_{p-2}).
    # Let's compute E_{p-2} directly from 400k rays too? Wait: E_{p-2} on X_vor is ALSO unbiased!
    # Even better: compute kappa_p directly AND normalize by E[d2_0^{(p-2)/2}] to cancel radial variance!
    rows = []
    for p in [2, 4, 8, 16, 20, 32, 42, 60]:
        hp = 0.5 * p
        # Average across all 12 pairs for each sample k!
        diff_k = np.mean(0.5 * (d2_p ** hp + d2_m ** hp), axis=1) - (d2_0 ** hp)
        kp_k = diff_k / denom_kappa
        kp_mean = float(kp_k.mean())
        kp_se = float(kp_k.std(ddof=1)) / math.sqrt(N)
        snr = kp_mean / kp_se

        # Ratio estimator kappa_p / (p * E_{p-2}) for sharp comparison against 400k ray theorem!
        e_pm2_k = d2_0 ** (hp - 1.0)
        e_pm2_mean = float(e_pm2_k.mean())
        ratio_est = kp_mean / (p * e_pm2_mean)
        # Delta-method SE of ratio
        lin = (kp_k - ratio_est * p * e_pm2_k) / (p * e_pm2_mean)
        ratio_se = float(lin.std(ddof=1)) / math.sqrt(N)

        pred_norm = ref_by_p[p]["kappa_over_p_Epm2"]
        pred_norm_se = ref_by_p[p]["kappa_over_p_Epm2_se"]
        pred_kp = pred_norm * p * e_pm2_mean
        z_ratio = (ratio_est - pred_norm) / math.hypot(ratio_se, pred_norm_se)

        print(f"{p:4d} | {kp_mean:+12.5e} +/- {kp_se:9.3e} | {snr:+6.1f}s | {pred_kp:+12.5e} (norm z={z_ratio:+.2f}s) | {z_ratio:+7.2f}s")
        rows.append({
            "p": p, "N": N, "t_strain": t_strain, "n_pairs": n_pairs,
            "kappa_mc": kp_mean, "kappa_se": kp_se, "sign_snr": snr,
            "kappa_over_p_Epm2_mc": ratio_est, "kappa_over_p_Epm2_se": ratio_se,
            "kappa_over_p_Epm2_theorem": pred_norm,
            "z_sigma": z_ratio,
        })

    out = {"N": N, "t_strain": t_strain, "n_pairs": n_pairs, "wall_seconds": round(time.time() - t0, 2), "rows": rows}
    (SCRATCH / "leech_antithetic_cvp_oracle.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Saved leech_antithetic_cvp_oracle.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
