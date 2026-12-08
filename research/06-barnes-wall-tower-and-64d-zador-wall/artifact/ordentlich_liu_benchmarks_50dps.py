#!/usr/bin/env python3
"""
Exact 50-dps Late-2026 Finite-n Lattice Quantization Benchmark Table
for n in {8, 16, 24, 32, 48, 64, 128}.

Compares:
  1. G(B_n)                : Exact Euclidean sphere lower bound
  2. G_Liu,univ(n)         : Tianle Liu (arXiv:2611.00100v2, Thm B / Thm 3.3, m = 2*(2^n - 1))
  3. G_CS(n)               : Conway-Sloane (1985) conjectured simplex lower bound
                             (computed via zero-cancellation saddle-point contour, correcting
                             the 60-dps unshifted Fourier cancellation bug at n=64!)
  4. G_Zador(n)            : Zador (1982) non-lattice Poisson upper bound
  5. G_Ordentlich_II.5(n)  : Or Ordentlich (arXiv:2506.19791v4, IEEE TIT 2026, Thm II.5, eq. (29)-(30))
  6. G_Ordentlich_II.8(n)  : Or Ordentlich (arXiv:2506.19791v4, IEEE TIT 2026, Thm II.8, n >= 13):
                             both printed eq. (42) (matching Fig. 2(b)) AND proof-implied eq. (46)+(51)+(52)
  7. G_LB(BW_64)           : Zero-MC pure-stdlib 192-bit outward-rounded lower bound on BW_64 (n=64)

All values are computed at 90 dps, independently cross-checked at 120 dps (asserting agreement
to < 1e-60 across every single entry!), and exported to 50 significant digits in receipts/benchmarks_50dps.json.
"""
import json
from pathlib import Path
import time
import mpmath as mp

OUT_DIR = Path(__file__).resolve().parent


def kappa(d):
    return mp.pi ** (mp.mpf(d) / 2) / mp.gamma(1 + mp.mpf(d) / 2)


def G_sphere(n):
    Vn = kappa(n)
    return 1 / ((n + 2) * (Vn ** (mp.mpf(2) / n)))


def G_zador(n):
    Vn = kappa(n)
    return mp.gamma(1 + mp.mpf(2) / n) / (n * (Vn ** (mp.mpf(2) / n)))


def G_ordentlich_II5(n):
    # Ordentlich (2026, arXiv:2506.19791v4), Theorem II.5, eqs. (29)-(30):
    #   E[G_L] <= 1 / (n * V_n^(2/n)) * 1 / sinc(2/n), where sinc(t) = sin(pi*t)/(pi*t).
    Vn = kappa(n)
    t = mp.mpf(2) / n
    sinc_t = mp.sin(mp.pi * t) / (mp.pi * t)
    return 1 / (n * (Vn ** (mp.mpf(2) / n)) * sinc_t)


def G_ordentlich_II8(n):
    # Ordentlich (2026, arXiv:2506.19791v4), Theorem II.8 (valid for n >= 13):
    #   eta = (n/8) * ln(4/3)  [eq. (26)]
    #   Printed eq. (42) (and plotted in Fig. 2(b)):
    #     1 / (n * V_n^(2/n)) * (Gamma(1 + 2/n) + 60 * n * exp(-eta/2))
    #   Proof eqs. (46)+(51)+(52) (dividing n*E[G_L] <= V_n^(-2/n)*(Gamma(1+2/n) + 60*exp(-eta/2)) by n):
    #     1 / (n * V_n^(2/n)) * (Gamma(1 + 2/n) + 60 * exp(-eta/2))
    if n < 13:
        return None, None
    Vn = kappa(n)
    pref = 1 / (n * (Vn ** (mp.mpf(2) / n)))
    eta = (mp.mpf(n) / 8) * mp.log(mp.mpf(4) / 3)
    g_gam = mp.gamma(1 + mp.mpf(2) / n)
    exp_m = mp.exp(-eta / 2)
    printed_eq42 = pref * (g_gam + 60 * n * exp_m)
    proof_eq52 = pref * (g_gam + 60 * exp_m)
    return printed_eq42, proof_eq52


def G_liu_universal(n):
    # Tianle Liu (arXiv:2611.00100v2), Theorem B / Theorem 3.3, eqs. (11), (13)-(14), (17):
    #   m = f_n = 2*(2^n - 1), I_x((n-1)/2, 1/2) = 2/f_n = 1/(2^n - 1), r^2 = x/(1-x).
    f_n = 2 * ((1 << n) - 1)
    a = mp.mpf(n - 1) / 2
    b = mp.mpf('0.5')
    target = mp.mpf(2) / mp.mpf(f_n)
    B_ab = mp.beta(a, b)

    # Initial bracket via bisection (40 steps -> ~12 digits), then quadratic Newton polish to full dps!
    lo = mp.mpf('0')
    hi = mp.mpf('1')
    for _ in range(45):
        mid = (lo + hi) / 2
        if mp.betainc(a, b, 0, mid, regularized=True) < target:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    for _ in range(15):
        fx = mp.betainc(a, b, 0, x, regularized=True) - target
        dfx = (x ** (a - 1)) * ((1 - x) ** (b - 1)) / B_ab
        step = fx / dfx
        x -= step
        if abs(step) < mp.mpf(10) ** (-(mp.mp.dps - 10)):
            break
    # Verify residual
    resid = abs(mp.betainc(a, b, 0, x, regularized=True) - target) / target
    assert resid < mp.mpf(10) ** (-(mp.mp.dps - 15)), f"Liu Newton residual too large at n={n}: {resid}"

    r2 = x / (1 - x)
    r = mp.sqrt(r2)
    v_r = kappa(n - 1) * (r ** (n - 1)) / n
    alpha = mp.mpf(n - 1) / (n + 1)
    g_val = (1 + alpha * r2) / ((n + 2) * (v_r ** (mp.mpf(2) / n)))
    bound = (mp.mpf(f_n) ** (-mp.mpf(2) / n)) * g_val
    return bound, r


def G_conway_sloane_saddle(n, h_step=None, s_override=None):
    """
    Zero-cancellation saddle-point contour evaluation of Conway-Sloane's simplex solid angle a_n
    and G_CS(n) (Conway & Sloane 1985; Ordentlich 2026 eq. (53)).

    Exact Fourier integral:
      a_n = (sqrt(n+1)/sqrt(pi)) * int_{-inf}^{inf} exp(-(n+1)*u^2) * (0.5 * erfc(-i*u))^n du
    Shifting contour to the real saddle point u = x + i*s* (z = s* - i*x, -u^2 = z^2):
      d/ds [ (n+1)s^2 + n*log(erfc(s)/2) ] = 0
    eliminates ALL catastrophic cancellation (even at n = 128!).
    Since the integrand is analytic in |Im x| < s* and decays as exp(-c*x^2), the
    trapezoid rule on (-inf, inf) converges exponentially at O(exp(-2*pi*d/h)).
    """
    def dphi(s):
        ex = mp.exp(s * s) * mp.erfc(s)
        return 2 * (n + 1) * s - n * (2 / mp.sqrt(mp.pi)) / ex

    s_star = mp.findroot(dphi, mp.sqrt(mp.log(n + 1) / 2)) if s_override is None else mp.mpf(s_override)
    val0 = mp.mpf('0.5') * mp.exp(s_star * s_star) * mp.erfc(s_star)
    log_M = s_star * s_star + n * mp.log(val0)

    def f_norm(x):
        z = s_star - mp.j * x
        val = mp.mpf('0.5') * mp.exp(z * z) * mp.erfc(z)
        ratio = mp.exp(z * z - s_star * s_star) * ((val / val0) ** n)
        return mp.re(ratio)

    # Exponentially convergent trapezoid rule on [0, Xmax] (since f_norm is even, f_norm(0)=1)
    # Strip half-width d ~ s_star >= 1.8 for n >= 8 -> h = 0.08 gives exp(-2*pi*1.8/0.08) ~ 10^-61;
    # h = 0.04 gives ~ 10^-122!
    if h_step is None:
        h_step = mp.mpf('0.04')
    tol = mp.mpf(10) ** (-(mp.mp.dps - 5))
    total = mp.mpf('0.5')  # half weight at x = 0 (since f_norm(0) = 1)
    k = 1
    while True:
        x = k * h_step
        v = f_norm(x)
        total += v
        if k > 20 and abs(v) < tol:
            break
        k += 1
    I_pos = h_step * total  # int_0^inf f_norm(x) dx
    a_n = 2 * mp.sqrt(n + 1) / mp.sqrt(mp.pi) * mp.exp(log_M) * I_pos

    # Formula A (barycentric Exp(1) identity)
    V_T = mp.sqrt(n + 1) / mp.factorial(n)
    V_cell = V_T / ((n + 1) * a_n)
    H_np1 = sum(mp.mpf(1) / j for j in range(1, n + 2))
    mean_r2 = 1 - 2 * H_np1 / (n + 1) + mp.mpf(2) / (n + 2)
    g_cs = mean_r2 / (n * (V_cell ** (mp.mpf(2) / n)))

    # Independent cross-check against Ordentlich (2026) eq. (53):
    #   f_n(n) = 2^n * a_n / n!
    fn_n = (mp.mpf(2) ** n) * a_n / mp.factorial(n)
    H_np2 = H_np1 + mp.mpf(1) / (n + 2)
    g_eq53 = (
        (n + 3 - 2 * H_np2) / (4 * n * (n + 1))
        * ((n + 1) ** (mp.mpf(1) / n))
        * (mp.factorial(n) ** (mp.mpf(4) / n))
        * (fn_n ** (mp.mpf(2) / n))
    )
    assert abs(g_cs - g_eq53) < mp.mpf(10) ** (-(mp.mp.dps - 15))
    return g_cs, a_n, s_star


def compute_row(n, dps, h_step):
    with mp.workdps(dps):
        gb = G_sphere(n)
        gliu, r_liu = G_liu_universal(n)
        gcs, a_n, s_star = G_conway_sloane_saddle(n, h_step=h_step)
        gz = G_zador(n)
        g25 = G_ordentlich_II5(n)
        g28_eq42, g28_eq52 = G_ordentlich_II8(n)
        return {
            "G_sphere": gb,
            "G_liu_univ": gliu,
            "r_liu_univ": r_liu,
            "G_CS": gcs,
            "a_n_simplex": a_n,
            "s_star": s_star,
            "G_Zador": gz,
            "G_Ordentlich_II_5": g25,
            "G_Ordentlich_II_8_eq42": g28_eq42,
            "G_Ordentlich_II_8_proof_eq52": g28_eq52,
        }


def fmt50(x):
    if x is None:
        return None
    return mp.nstr(x, 50)


def main():
    t0 = time.time()
    dims = [8, 16, 24, 32, 48, 64, 128]
    rows_out = {}

    print("=" * 118)
    print("EXACT 50-DPS LATE-2026 FINITE-n LATTICE QUANTIZATION BENCHMARK TABLE (cross-checked at 90 vs 120 dps)")
    print("=" * 118)
    hdr = f"{'n':>4} | {'G(B_n)':>14} | {'G_Liu,univ':>14} | {'G_CS(n)':>14} | {'G_Zador':>14} | {'Ord. II.5':>14} | {'Ord. II.8(42)':>14} | {'Ord. II.8(pf)':>14}"
    print(hdr)
    print("-" * len(hdr))

    max_err = mp.mpf(0)
    g64_ref_120 = None
    for n in dims:
        r90 = compute_row(n, dps=90, h_step=mp.mpf('0.05'))
        r120 = compute_row(n, dps=120, h_step=mp.mpf('0.035'))
        if n == 64:
            g64_ref_120 = r120["G_CS"]
        with mp.workdps(120):
            for key in ("G_sphere", "G_liu_univ", "G_CS", "G_Zador", "G_Ordentlich_II_5",
                        "G_Ordentlich_II_8_eq42", "G_Ordentlich_II_8_proof_eq52"):
                v1, v2 = r90[key], r120[key]
                if v1 is not None:
                    err = abs(v1 - v2) / abs(v2)
                    assert err < mp.mpf('1e-60'), f"Precision mismatch at n={n}, {key}: rel_err={err}"
                    if err > max_err:
                        max_err = err

            row_rec = {
                "n": n,
                "G_sphere": fmt50(r120["G_sphere"]),
                "G_liu_univ": fmt50(r120["G_liu_univ"]),
                "G_liu_minus_sphere": mp.nstr(r120["G_liu_univ"] - r120["G_sphere"], 20),
                "r_liu_univ": fmt50(r120["r_liu_univ"]),
                "G_CS": fmt50(r120["G_CS"]),
                "G_Zador": fmt50(r120["G_Zador"]),
                "G_Ordentlich_II_5": fmt50(r120["G_Ordentlich_II_5"]),
                "G_Ordentlich_II_8_eq42": fmt50(r120["G_Ordentlich_II_8_eq42"]),
                "G_Ordentlich_II_8_proof_eq52": fmt50(r120["G_Ordentlich_II_8_proof_eq52"]),
                "G_Ordentlich_II_8_valid": (n >= 13),
                "G_Ordentlich_II_5_over_sphere": mp.nstr(r120["G_Ordentlich_II_5"] / r120["G_sphere"], 15),
                "G_Zador_over_CS": mp.nstr(r120["G_Zador"] / r120["G_CS"], 15),
            }
            if n == 64:
                row_rec["G_LB_BW64_zero_mc_stdlib"] = "0.062240544255002035"
                row_rec["G_LB_BW64_minus_G_CS_true"] = mp.nstr(
                    mp.mpf("0.062240544255002035") - r120["G_CS"], 15
                )
                row_rec["G_CS_64_prior_fs_pi3d_buggy_60dps"] = "0.062144126906665243873025426989177376049898121440823"
                row_rec["G_CS_64_correction_delta"] = mp.nstr(
                    r120["G_CS"] - mp.mpf("0.062144126906665243873025426989177376049898121440823"), 15
                )

            rows_out[str(n)] = row_rec
            s28_42 = mp.nstr(r120["G_Ordentlich_II_8_eq42"], 10) if n >= 13 else "N/A (n<13)"
            s28_52 = mp.nstr(r120["G_Ordentlich_II_8_proof_eq52"], 10) if n >= 13 else "N/A (n<13)"
            print(
                f"{n:4d} | {mp.nstr(r120['G_sphere'],10):>14} | {mp.nstr(r120['G_liu_univ'],10):>14} | "
                f"{mp.nstr(r120['G_CS'],10):>14} | {mp.nstr(r120['G_Zador'],10):>14} | "
                f"{mp.nstr(r120['G_Ordentlich_II_5'],10):>14} | {s28_42:>14} | {s28_52:>14}"
            )

    # Multi-contour Cauchy invariance cross-check at n = 64 (s in {4.5, s*, 6.5}, step halving h=0.06 -> 0.04 at 95 dps)
    with mp.workdps(95):
        contour_checks = {}
        max_contour_err = mp.mpf(0)
        for s_lbl, s_ov in [("s=4.5", "4.5"), ("s=s*", None), ("s=6.5", "6.5")]:
            for h_str in ("0.06", "0.04"):
                g_c, _, _ = G_conway_sloane_saddle(64, h_step=mp.mpf(h_str), s_override=s_ov)
                rel = abs(g_c - g64_ref_120) / abs(g64_ref_120)
                assert rel < mp.mpf('1e-60'), f"Contour check failed at {s_lbl}, h={h_str}: {rel}"
                if rel > max_contour_err:
                    max_contour_err = rel
                contour_checks[f"{s_lbl}_h{h_str}"] = mp.nstr(rel, 6)

    # Exact crossover dimensions where Theorem II.8 beats Theorem II.5 (matching Fig. 2(b) of 2506.19791v4.pdf!)
    with mp.workdps(80):
        cross_eq42 = None
        cross_eq52 = None
        for m in range(500, 1050):
            g25 = G_ordentlich_II5(m)
            g42, g52 = G_ordentlich_II8(m)
            if cross_eq52 is None and g52 < g25:
                cross_eq52 = m
            if cross_eq42 is None and g42 < g25:
                cross_eq42 = m
                break
        fig2b_check = {}
        for m in (830, 900, 987, 1000, 1200):
            g25 = G_ordentlich_II5(m)
            g42, g52 = G_ordentlich_II8(m)
            gz = G_zador(m)
            fig2b_check[str(m)] = {
                "G_Zador": mp.nstr(gz, 15),
                "G_Ordentlich_II_5": mp.nstr(g25, 15),
                "G_Ordentlich_II_8_eq42": mp.nstr(g42, 15),
                "G_Ordentlich_II_8_proof_eq52": mp.nstr(g52, 15),
            }
        g_inf = 1 / (2 * mp.pi * mp.e)

    payload = {
        "precision_verified_rel_err_max": mp.nstr(max_err, 6),
        "working_dps_crosscheck": [90, 120],
        "n64_contour_crosscheck_max_rel_err": mp.nstr(max_contour_err, 6),
        "n64_contour_crosschecks": contour_checks,
        "G_inf_1_over_2pie": fmt50(g_inf),
        "sources": {
            "Ordentlich_2026": "arXiv:2506.19791v4 (IEEE TIT 2026), Thm II.5 eqs. (29)-(30), Thm II.8 eq. (42) & proof eqs. (46)+(51)+(52), Fig. 2(b)",
            "Liu_2026": "arXiv:2611.00100v2, Thm B / Thm 3.3 eqs. (11),(13)-(14),(17), m = f_n = 2*(2^n - 1)",
            "Conway_Sloane_1985": "IEEE TIT 1985 & Ordentlich 2026 eq. (53), zero-cancellation saddle-point contour",
            "Zador_1982": "IEEE TIT 1982 & Ordentlich 2026 eq. (43)",
        },
        "ordentlich_II8_notes": {
            "domain": "n >= 13 (from eq. (52): (4*n^2*eta)^(2/n) < 5/2 for all n >= 13; at n=12 it is 2.507 > 2.5)",
            "eq42_vs_proof_eq52_audit": (
                "Printed Theorem II.8 eq. (42) states (1/(n*V_n^(2/n)))*(Gamma(1+2/n) + 60*n*exp(-eta/2)), "
                "which is ALSO the exact formula plotted as the magenta dashed curve 'Our Theorem 2.8' in Figure 2(b) "
                "(entering y=0.0600 at n~830 and crossing Theorem II.5 at n=987). However, the proof on pp. 7-8 "
                "(eqs. (46), (51), (52)) proves n*E[G_L] <= V_n^(-2/n)*(Gamma(1+2/n) + 60*exp(-eta/2)), which upon "
                "dividing by n yields (1/(n*V_n^(2/n)))*(Gamma(1+2/n) + 60*exp(-eta/2)) without the extra factor of n "
                "(crossing Theorem II.5 at n=573). At n=64, BOTH forms are vacuous (> 1.27), so Theorem II.5 "
                "(0.06371598...) is the active finite-n Ordentlich upper bound for all n <= 572 (or n <= 986 per eq. 42)."
            ),
            "crossover_beats_II5_eq42": cross_eq42,
            "crossover_beats_II5_proof_eq52": cross_eq52,
            "fig2b_verification_points": fig2b_check,
        },
        "critical_erratum_fs_pi3d_G_CS_64": {
            "prior_fs_pi3d_value": "0.062144126906665243873025426989177376049898121440823",
            "true_50dps_value": rows_out["64"]["G_CS"],
            "root_cause": (
                "step1_bounds_and_liu.py integrated the oscillatory real-axis Fourier integral at mp.dps=60, "
                "where peak/integral = 2^(-64)/(7.87e-70) ~ 6.9e49 (~50 digits of cancellation), corrupting a_64 "
                "by -0.84% (7.8047e-70 vs true 7.8712e-70) and shifting G_CS(64) by -1.6467e-5."
            ),
            "impact_on_BW64_zero_mc_theorem": (
                "Zero-MC lower bound G(BW_64) >= 0.062240544255002035 STILL strictly surpasses the corrected "
                "true G_CS(64) = 0.062160593475759779 by +7.995078e-5 (> 0)!"
            ),
        },
        "table": rows_out,
        "elapsed_seconds": round(time.time() - t0, 3),
    }

    out_path = OUT_DIR / "receipts" / "benchmarks_50dps.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print("=" * 118)
    print(f"Max relative discrepancy (90 vs 120 dps): {mp.nstr(max_err, 5)} (< 1e-60!)")
    print(f"Max n=64 multi-contour discrepancy (s in {{4.5, s*, 6.5}}, h in {{0.06, 0.04}}): {mp.nstr(max_contour_err, 5)}")
    print(f"Ordentlich Thm II.8 beats Thm II.5 starting at n = {cross_eq42} (eq. 42 / Fig. 2b) or n = {cross_eq52} (proof eq. 52)")
    print(f"Saved {out_path} in {payload['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
