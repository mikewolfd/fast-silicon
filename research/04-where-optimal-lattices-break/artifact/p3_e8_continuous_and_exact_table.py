#!/usr/bin/env python3
"""
Generate exact rational tables (p = 2, 4, ..., 20 and p = 140, 142),
brute-force simplex cross-check through k = 4 (p = 8),
and 80-dps rigorous Lagrange-remainder continuous real-p tables for E_8 across p in [1, 180],
plus exact 45-digit certification of p_*(E_8).
"""

import json
import math
import time
from fractions import Fraction
from pathlib import Path

import mpmath as mp
from mpmath import iv

from e8_exact_even_moments import brute_force_M2k_check
from e8_find_pstar import eval_Mp_rigorous

OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    data = json.loads((OUT_DIR / "e8_exact_even_moments.json").read_text())
    M = [Fraction(int(d["num"]), int(d["den"])) for d in data]
    K_max = len(M) - 1
    assert K_max == 90

    # Independent brute-force simplex monomial check through k = 4 (p = 8)!
    M_bf = brute_force_M2k_check(4)
    for k in range(5):
        assert M[k] == M_bf[k], f"Mismatch at k={k}"
    print("[PASS] Independent brute-force 7-simplex monomial integration matches DP identically for p = 0, 2, 4, 6, 8!")

    # Exact rational table for p = 2..20
    exact_even_2_to_20 = []
    print("\nEXACT RATIONAL E_8 MOMENTS AND CURVATURE (p = 2, 4, ..., 20):")
    for k in range(1, 11):
        p = 2 * k
        Mp = M[k]
        Ep = Fraction(8, 8 + p) * Mp
        kp = Fraction(p, 70) * (8 * M[k - 1] - 9 * Mp)
        cp = kp / 8
        ratio = Mp / M[k - 1]
        exact_even_2_to_20.append({
            "p": p,
            "M_p": f"{Mp.numerator}/{Mp.denominator}",
            "E_p": f"{Ep.numerator}/{Ep.denominator}",
            "kappa_p": f"{kp.numerator}/{kp.denominator}",
            "c_p": f"{cp.numerator}/{cp.denominator}",
            "E_p_float": float(Ep),
            "c_p_float": float(cp),
            "M_ratio_float": float(ratio),
        })
        print(f"  p={p:2d}: E_p = {float(Ep):.12f}, c_p = {float(cp):.12f}")
        if p <= 10:
            print(f"        E_{p} = {Ep}")
            print(f"        c_{p} = {cp}")

    # Exact rational crossing witness at p = 140 (+) and p = 142 (-)
    k140 = 70
    k142 = 71
    cp_140 = Fraction(140, 560) * (8 * M[k140 - 1] - 9 * M[k140])
    cp_142 = Fraction(142, 560) * (8 * M[k142 - 1] - 9 * M[k142])
    assert cp_140 > 0 and cp_142 < 0
    print(f"\n[PASS] Pure exact rational sign flip:")
    print(f"  c_140(E_8) = +{float(cp_140):.12e} > 0  (num digits={len(str(abs(cp_140.numerator)))}, den digits={len(str(cp_140.denominator))})")
    print(f"  c_142(E_8) = {float(cp_142):.12e} < 0  (num digits={len(str(abs(cp_142.numerator)))}, den digits={len(str(cp_142.denominator))})")

    # Precompute exact centered moments mu_m = E[(4/3 Y - 1)^m]
    mu_exact = []
    f43 = Fraction(4, 3)
    for m in range(K_max + 1):
        val = Fraction(0)
        p43 = Fraction(1)
        for j in range(m + 1):
            val += math.comb(m, j) * p43 * ((-1) ** (m - j)) * M[j]
            p43 *= f43
        mu_exact.append(val)

    iv.dps = 80
    mp.mp.dps = 80
    mu_iv = [iv.mpf(x.numerator) / iv.mpf(x.denominator) for x in mu_exact]

    # Continuous real-p table for p in [1, 50] plus key high-p points
    # Note: for p in (0, 2), M_{p-2} has s = (p-2)/2 < 0, which STILL works cleanly with Lagrange remainder
    # because (1 + x)^s with s < 0 ALSO has |binom(s, K+1)| * (3/2)^{K+1-s} * (1/3)^{K+1} = |binom(s, K+1)| / 2^{s+K+1}!!
    # Let's verify p=1 (s=-1/2 for M_{-1}) by checking convergence against K_use=80 vs K_use=90!
    m_neg1_80 = eval_Mp_rigorous(iv.mpf(-1), mu_iv, 80)
    m_neg1_90 = eval_Mp_rigorous(iv.mpf(-1), mu_iv, 90)
    assert m_neg1_90.a >= m_neg1_80.a - mp.mpf("1e-70") and m_neg1_90.b <= m_neg1_80.b + mp.mpf("1e-70")
    print(f"\n[PASS] p = 1 check (M_{{-1}}): width(K=90) = {float(m_neg1_90.b - m_neg1_90.a):.2e}, M_{{-1}} = {mp.nstr(m_neg1_90.a, 15)}")

    cont_ps = [
        1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50,
        75, 100, 120, 130, 138, 140, 141, 141.7, 141.71372545876833, 141.72, 142, 144, 150, 160, 175
    ]
    cont_table = []
    print("\nRIGOROUS 80-DPS CONTINUOUS REAL-p TABLE FOR E_8:")
    print(f"{'p':>8} | {'E_p(E_8)':>16} | {'M_p / M_{p-2}':>14} | {'c_p(E_8)':>16} | {'kappa_p/E_p':>12} | {'width(c_p)'}")
    print("-" * 88)
    for pv in cont_ps:
        p_iv = iv.mpf(str(pv))
        Mp = eval_Mp_rigorous(p_iv, mu_iv, K_max)
        Mpm2 = eval_Mp_rigorous(p_iv - iv.mpf(2), mu_iv, K_max)
        Ep = (iv.mpf(8) / (iv.mpf(8) + p_iv)) * Mp
        kp = (p_iv / iv.mpf(70)) * (iv.mpf(8) * Mpm2 - iv.mpf(9) * Mp)
        cp = kp / iv.mpf(8)
        ratio = Mp / Mpm2
        log_k = kp / Ep
        w_cp = float(cp.b - cp.a)
        cont_table.append({
            "p": pv,
            "E_p": mp.nstr(Ep.a, 18),
            "M_ratio": mp.nstr(ratio.a, 18),
            "c_p": mp.nstr(cp.a, 18),
            "kappa_over_E": mp.nstr(log_k.a, 12),
            "c_p_interval_width": w_cp,
        })
        print(f"{pv:8.4g} | {float(Ep.a):16.8e} | {float(ratio.a):14.10f} | {float(cp.a):+16.8e} | {float(log_k.a):+12.6f} | {w_cp:.2e}")

    # Pinpoint p_*(E_8) to 45 digits!
    lo = mp.mpf(140)
    hi = mp.mpf(142)
    for _ in range(160):
        mid = (lo + hi) / 2
        pm = iv.mpf(mid)
        diff = iv.mpf(8) * eval_Mp_rigorous(pm - iv.mpf(2), mu_iv, K_max) - iv.mpf(9) * eval_Mp_rigorous(pm, mu_iv, K_max)
        if diff.a > 0:
            lo = mid
        elif diff.b < 0:
            hi = mid
        else:
            break
    # Verify final strict bracket
    d_lo = iv.mpf(8) * eval_Mp_rigorous(iv.mpf(lo) - iv.mpf(2), mu_iv, K_max) - iv.mpf(9) * eval_Mp_rigorous(iv.mpf(lo), mu_iv, K_max)
    d_hi = iv.mpf(8) * eval_Mp_rigorous(iv.mpf(hi) - iv.mpf(2), mu_iv, K_max) - iv.mpf(9) * eval_Mp_rigorous(iv.mpf(hi), mu_iv, K_max)
    assert d_lo.a > 0 and d_hi.b < 0

    out = {
        "brute_force_verified_even_p": [0, 2, 4, 6, 8],
        "p_star_E8_lo": mp.nstr(lo, 46),
        "p_star_E8_hi": mp.nstr(hi, 46),
        "p_star_E8_width": float(hi - lo),
        "exact_even_bracket": [140, 142],
        "c_140_float": float(cp_140),
        "c_142_float": float(cp_142),
        "exact_even_2_to_20": exact_even_2_to_20,
        "continuous_table": cont_table,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "p3_e8_exact_table_receipt.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved exact table & 45-digit p_*(E_8) receipt in {time.time()-t0:.2f}s.")


if __name__ == "__main__":
    main()
