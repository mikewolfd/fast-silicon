#!/usr/bin/env python3
"""
Mission C2.1: Exact Rational (Q) Extraction & Verification of
  theta_6^{(2n+2)}(Lambda_24), J_6(2n), M_true(2n+2), and kappa_{2n+2}(Lambda_24)
for n = 0..20 (p = 2, 4, ..., 42) from McCullough's face_recursion.py.

STRICT RULES:
- ZERO SciPy, ZERO floats in exact derivation! Pure Python stdlib Fractions + mpmath (80 dps for decimal display).
- Tier C (307-Hole-Census-Backed, Zero-MC).
"""

import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import time

import mpmath as mp

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

mp.mp.dps = 80

SCRATCH = Path(__file__).resolve().parent
EXTRACTED = SCRATCH / "mccullough_zenodo" / "extracted" / "LEECH_VORONOI_MOMENTS"
CENSUS_PATH = EXTRACTED / "data" / "leech_hole_census.json"
MOMENTS_CSV = EXTRACTED / "data" / "leech_moments.csv"
PT_BRIDGE_JSON = Path(__file__).resolve().parents[3] / "research" / "05-crystallization-beyond-e8" / "artifact" / "receipts" / "leech_pt_allp_bridge.json"
OUT_RECEIPT = SCRATCH / "theta6_exact_q_receipt.json"

sys.path.insert(0, str(EXTRACTED / "code"))
import face_recursion as fr  # noqa: E402


def frac_to_dec(q: Fraction, digits: int = 40) -> str:
    return mp.nstr(mp.mpf(q.numerator) / mp.mpf(q.denominator), digits)


def load_moments_csv():
    out = {}
    with MOMENTS_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[int(row["n"])] = Fraction(int(row["numerator"]), int(row["denominator"]))
    return out


def main():
    t0 = time.time()
    K = 20
    print("=" * 84)
    print(f"MISSION C2.1: EXACT Q VERIFICATION OF theta_6^(2n+2) & kappa_(2n+2) (n=0..{K})")
    print("=" * 84)

    mu_csv = load_moments_csv()
    pt_bridge = json.loads(PT_BRIDGE_JSON.read_text(encoding="utf-8"))
    pt_by_p = {int(round(r["p"])): r for r in pt_bridge["table"]}

    t_b = time.time()
    S = fr.build(str(CENSUS_PATH))
    build_s = time.time() - t_b
    M = len(S["order"])
    n_links = sum(len(l) for l in S["links"])
    top = S["top"]
    order = S["order"]
    idx = {k: i for i, k in enumerate(order)}

    idx_a1a1 = idx[(("a", 1), ("a", 1))]
    idx_a2 = idx[(("a", 2),)]
    top_links = S["links"][top]

    print(f"[PASS] Built face DAG: M={M} types, {n_links} links, {len(S['term'])} shallow, {len(S['src'])} deep facets ({build_s:.2f}s)")
    assert S["d"][top] == 24 and S["s"][top] == Fraction(0)
    assert top not in S["src"]
    assert set(top_links.keys()) == {idx_a1a1, idx_a2}, f"Unexpected top links: {top_links}"
    c_a1a1 = top_links[idx_a1a1]
    c_a2 = top_links[idx_a2]
    assert c_a1a1 == Fraction(4, 1), f"Expected c_top,a1+a1 = 4, got {c_a1a1}"
    assert c_a2 == Fraction(6, 1), f"Expected c_top,a2 = 6, got {c_a2}"
    assert S["s"][idx_a1a1] == Fraction(1, 1), f"Expected s(a1+a1)=1, got {S['s'][idx_a1a1]}"
    assert S["s"][idx_a2] == Fraction(3, 2), f"Expected s(a2)=3/2, got {S['s'][idx_a2]}"
    assert S["d"][idx_a1a1] == 23 and S["d"][idx_a2] == 23
    print(f"[PASS] Verified top equation: (24 + 2n) U_top(n) = {c_a1a1} U_(a1+a1)(n) + {c_a2} U_(a2)(n)")
    print(f"       where s(a1+a1) = {S['s'][idx_a1a1]} (rho_4^2=1, R_4 facets) and s(a2) = {S['s'][idx_a2]} (rho_6^2=3/2, R_6 facets).")

    # Run exact rational solve for n = 0..K, extracting ONLY top, idx_a1a1, idx_a2 at each step (low RAM!)
    s_arr, d_arr, links, term, src = S["s"], S["d"], S["links"], S["term"], S["src"]
    lk = [[(e, c.numerator, c.denominator) for e, c in links[i].items()] for i in range(M)]
    prev = None
    rows = []

    t_s = time.time()
    for n in range(K + 1):
        cur = [None] * M
        for i in range(M):
            if d_arr[i] == 0:
                x = term.get(i, Fraction(0)) * (s_arr[i] ** n)
                cur[i] = (x.numerator, x.denominator)
                continue
            terms = []
            b = src.get(i)
            if b:
                terms.append((b.numerator << n, b.denominator))
            for e, cn, cd in lk[i]:
                xn, xd = cur[e]
                if xn:
                    terms.append((cn * xn, cd * xd))
            if n and prev[i][0]:
                si = s_arr[i]
                terms.append((2 * n * si.numerator * prev[i][0], si.denominator * prev[i][1]))
            L = 1
            for _, td in terms:
                if L % td:
                    L = L * td // math.gcd(L, td)
            num = sum(tn * (L // td) for tn, td in terms)
            den = L * (d_arr[i] + 2 * n)
            g = math.gcd(num, den)
            cur[i] = (num // g, den // g)

        U_top = Fraction(*cur[top])
        U_a1a1 = Fraction(*cur[idx_a1a1])
        U_a2 = Fraction(*cur[idx_a2])

        # Exact identity checks
        assert U_top == mu_csv[n], f"U_top({n}) != mu_{n} from leech_moments.csv!"
        J4 = c_a1a1 * U_a1a1
        J6 = c_a2 * U_a2
        assert (24 + 2 * n) * U_top == J4 + J6, f"Divergence split mismatch at n={n}!"

        p = 2 * n + 2  # theta_6^{(p)} uses p - 2 = 2n
        theta6 = J6 / ((24 + 2 * n) * U_top)

        # Compute exact M_1sh(p), M_true(p), and kappa_p using mu_csv[n+1] = E_p and U_top = E_{p-2}!
        E_pm2 = U_top
        E_p = mu_csv[n + 1]
        a24_p = Fraction(48 * (p + 22), 25 * (p + 24))
        ratio_E = E_p / E_pm2
        M_1sh = a24_p - ratio_E
        M_true = a24_p * (Fraction(1) + Fraction(1, 2) * theta6) - ratio_E
        # Cross-check identity: a24_p*(1 + 0.5*theta6)*E_{p-2} - E_p == a24_p*E_{p-2} + 24/(25*(p+24))*J6 - E_p
        bracket_1 = M_true * E_pm2
        bracket_2 = a24_p * E_pm2 + Fraction(24, 25 * (p + 24)) * J6 - E_p
        assert bracket_1 == bracket_2, f"Curvature bracket identity failed at p={p}!"
        kappa_p = Fraction(25 * p * (24 + p), 14352) * bracket_1
        assert kappa_p > 0 and M_true > 0

        row = {
            "n": n,
            "p": p,
            "E_2n_digits": [len(str(U_top.numerator)), len(str(U_top.denominator))],
            "J6_2n_num": str(J6.numerator),
            "J6_2n_den": str(J6.denominator),
            "J6_2n_dec40": frac_to_dec(J6, 40),
            "theta6_p_num": str(theta6.numerator),
            "theta6_p_den": str(theta6.denominator),
            "theta6_p_dec40": frac_to_dec(theta6, 40),
            "E_p_over_E_pm2_dec30": frac_to_dec(ratio_E, 30),
            "M_1sh_dec30": frac_to_dec(M_1sh, 30),
            "M_true_dec30": frac_to_dec(M_true, 30),
            "kappa_p_dec30": frac_to_dec(kappa_p, 30),
            "kappa_p_exact_digits": [len(str(kappa_p.numerator)), len(str(kappa_p.denominator))],
        }
        if n <= 4:
            row["kappa_p_num"] = str(kappa_p.numerator)
            row["kappa_p_den"] = str(kappa_p.denominator)
        rows.append(row)
        prev = cur
        if n in (0, 1, 4, 9, 14, 20):
            print(f"  n={n:2d} (p={p:2d}): theta_6^(p) = {frac_to_dec(theta6, 18)} | "
                  f"M_true = {frac_to_dec(M_true, 15)} | kappa_p = {frac_to_dec(kappa_p, 15)} ({time.time()-t_s:.2f}s)", flush=True)

    print(f"\n[PASS] U_top(n) == mu_n (leech_moments.csv) IDENTICALLY in exact Q for all n=0..{K}!")
    print(f"[PASS] Exact rational theta_6^(2) = theta_6(Lambda_24) in lowest terms:")
    r0 = rows[0]
    print(f"       num = {r0['theta6_p_num']} ({len(r0['theta6_p_num'])} digits)")
    print(f"       den = {r0['theta6_p_den']} ({len(r0['theta6_p_den'])} digits)")
    print(f"       dec = {r0['theta6_p_dec40']}")
    # Compare against Paper #5 exact-CVP 0.003750 +/- 0.000112
    th6_0_f = float(Fraction(int(r0["theta6_p_num"]), int(r0["theta6_p_den"])))
    z_p5 = (0.003750 - th6_0_f) / 0.000112
    print(f"       vs Paper #5 exact-CVP (0.003750 +/- 0.000112): diff = {0.003750 - th6_0_f:+.6e} ({z_p5:+.2f} sigma)")

    # Compare against leech_pt_allp_bridge.json at p = 2, 10, 20, 30, 42
    print("\nComparison vs Paper #5 PT-MCMC bridge (leech_pt_allp_bridge.json):")
    print(f"  {'p':>3} | {'theta6 exact':>14} | {'theta6 PT-MC':>14} | {'z(th6)':>7} | {'M_true exact':>14} | {'M_true PT-MC':>14} | {'z(M_true)':>9}")
    pt_comparisons = []
    for p_chk in (2, 10, 20, 30, 42):
        rr = rows[(p_chk - 2) // 2]
        pt = pt_by_p[p_chk]
        th_ex = float(Fraction(int(rr["theta6_p_num"]), int(rr["theta6_p_den"])))
        mt_ex = float(mp.mpf(rr["M_true_dec30"]))
        re_ex = float(mp.mpf(rr["E_p_over_E_pm2_dec30"]))
        z_th = (pt["theta_6"] - th_ex) / pt["theta_6_se"]
        z_mt = (pt["margin_true"] - mt_ex) / pt["margin_true_se"]
        z_re = (pt["Ep_over_Epm2"] - re_ex) / pt["Ep_over_Epm2_se"]
        print(f"  {p_chk:3d} | {th_ex:14.10f} | {pt['theta_6']:14.10f} | {z_th:+7.2f} | {mt_ex:14.10f} | {pt['margin_true']:14.10f} | {z_mt:+9.2f}")
        pt_comparisons.append({
            "p": p_chk,
            "theta6_exact": th_ex,
            "theta6_pt_mc": pt["theta_6"],
            "theta6_pt_se": pt["theta_6_se"],
            "theta6_z_score": round(z_th, 3),
            "Ep_over_Epm2_exact": re_ex,
            "Ep_over_Epm2_pt_mc": pt["Ep_over_Epm2"],
            "Ep_over_Epm2_z_score": round(z_re, 3),
            "M_true_exact": mt_ex,
            "M_true_pt_mc": pt["margin_true"],
            "M_true_pt_se": pt["margin_true_se"],
            "M_true_z_score": round(z_mt, 3),
        })

    # Verify theta_6^(2n+2) is strictly increasing for n=0..20
    th_vals = [Fraction(int(r["theta6_p_num"]), int(r["theta6_p_den"])) for r in rows]
    th_inc = all(th_vals[i] < th_vals[i + 1] for i in range(len(th_vals) - 1))
    print(f"\n[PASS] Exact theta_6^(2n+2) strictly increasing across n=0..20? {th_inc}")

    receipt = {
        "mission": "C2.1",
        "dependency_tier": "Tier C (307-Hole-Census-Backed, Zero-MC; McCullough Prop. 4)",
        "zero_scipy": True,
        "zero_monte_carlo": True,
        "dag_stats": {
            "num_types": M,
            "num_links": n_links,
            "num_shallow": len(S["term"]),
            "num_deep_facets": len(S["src"]),
            "top_index": top,
            "idx_a1a1": idx_a1a1,
            "idx_a2": idx_a2,
            "c_top_a1a1": str(c_a1a1),
            "c_top_a2": str(c_a2),
        },
        "exact_U_top_matches_csv_n_0_to_20": True,
        "theta6_2_exact_lowest_terms": {
            "numerator": r0["theta6_p_num"],
            "denominator": r0["theta6_p_den"],
            "num_digits": len(r0["theta6_p_num"]),
            "den_digits": len(r0["theta6_p_den"]),
            "decimal_40": r0["theta6_p_dec40"],
            "paper5_exact_cvp_ref": "0.003750 +/- 0.000112",
            "z_score_vs_paper5_cvp": round(z_p5, 3),
        },
        "theta6_strictly_increasing_n_0_to_20": th_inc,
        "pt_bridge_comparisons": pt_comparisons,
        "rows_n_0_to_20": rows,
        "wall_seconds": round(time.time() - t0, 3),
    }
    OUT_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Saved exact Q receipt: {OUT_RECEIPT} (wall={receipt['wall_seconds']}s)")


if __name__ == "__main__":
    main()
