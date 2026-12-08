#!/usr/bin/env python3
"""
Standalone 50-dps Outward-Rounded `mpmath.iv` Spherical 6-Design Ball + Overlapping Annulus
Certifier for 16D BW_16 (Closes ALL 0 < ||k||_2 <= 47/100 with ZERO Inner-Ball Gap!).

Theorem 1(2) Inner Region Proof:
  For any k in R^16 with 0 < r = ||k||_2 <= 47/100 and any unit vector u in S^15 with
  c_ang = (u . k_hat)^2 in [0, 1], since R_8^+ and R_12^+ are exact spherical 6-designs,
  every degree-4 minorant a2*x^2 - a4*x^4 <= 1 - cos(x) and degree-6 majorant
  b2*x^2 - b4*x^4 + b6*x^6 >= 1 - cos(x) on [0, 2*pi*sqrt(L^2)*r_max] yields a quadratic
  lower bound in t = r^2 = ||k||_2^2:
    u^T M_pos^{int}(k) u / ||k||_2^2 >= Q(t; c_ang) = C_0(c_ang) + B_1(c_ang)*t + B_2(c_ang)*t^2,
  which is affine linear in c_ang in [0, 1] (hence minimized at c_ang in {0, 1}).

  1. Inner Ball 0 < r <= r_in = 3/10 (t in (0, 9/100]):
     Uses exact global alternating Taylor bounds a2 = b2 = 1/2, a4 = b4 = 1/24, b6 = 1/720
     (valid for ALL real x). Verifies in 50-dps iv that C_0 > 0, B_1 < 0, B_2 < 0 for
     c_ang in {0, 1}, so Q_in(t) is strictly decreasing on [0, 9/100] and attains its
     global minimum on (0, 3/10] at t = 9/100!
  2. Overlapping Annulus 3/10 <= r <= 47/100 (t in [9/100, 2209/10000]):
     Uses optimized rational 6-design polynomial witnesses verified in 50-dps iv on
     [0, 2*pi*sqrt(L^2)*(47/100)]. Verifies B_2(c_ang) < 0 strictly (so Q_ann(t) is
     strictly concave in t = r^2) and evaluates BOTH endpoints t = 9/100 and
     t = 2209/10000 for c_ang in {0, 1}!
  3. Negative controls:
     - NC-1: Verifies that Q_ann(0; 0) < 0 (confirming the annulus polynomial alone fails
       near k = 0 and the inner ball is essential!).
     - NC-2: Verifies that fake outer radius r_fake = 50/100 is strictly rejected!
"""
import json
import math
import time
from fractions import Fraction
from pathlib import Path
import mpmath as mp
from mpmath import iv

HERE = Path(__file__).resolve().parent
iv.dps = 50
mp.mp.dps = 50


def f_iv(fr: Fraction):
    return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)


def verify_deg4_minorant_iv(a2: Fraction, a4: Fraction, X_iv, n_sub: int = 600):
    """Verify g(x) = (1 - cos(x)) - (a2*x^2 - a4*x^4) >= 0 on [0, X_iv.b] in 50-dps iv."""
    a2_iv, a4_iv = f_iv(a2), f_iv(a4)
    X_hi = mp.mpf(X_iv._mpi_[1])
    x_sm = mp.mpf("0.5")
    # Analytic alternating Taylor bound on [0, x_sm]: 1 - cos(x) >= x^2/2 - x^4/24
    c2 = iv.mpf("0.5") - a2_iv
    c4 = a4_iv - iv.mpf(1) / iv.mpf(24)
    q_sm = c2 + c4 * iv.mpf([mp.mpf(0), x_sm * x_sm])
    assert mp.mpf(q_sm._mpi_[0]) > 0, f"Deg-4 minorant failed on [0, {x_sm}]: {q_sm}"

    # 2nd-order centered Taylor form on [x_sm, X_hi]:
    #   g(x) in g(m) + g'(m)*[-hw, hw] + 0.5*g''([xa, xb])*[0, hw^2]
    h = (X_hi - x_sm) / n_sub
    xs = [x_sm + i * h for i in range(n_sub)] + [X_hi]
    min_slack = mp.mpf("inf")
    for i in range(n_sub):
        xa, xb = xs[i], xs[i + 1]
        xm_mp = (xa + xb) / 2
        xm = iv.mpf(xm_mp)
        hw_hi = max(mp.mpf((iv.mpf(xb) - xm)._mpi_[1]), mp.mpf((xm - iv.mpf(xa))._mpi_[1]))
        hw_iv = iv.mpf(hw_hi)
        dx = iv.mpf([-hw_hi, hw_hi])
        dx2 = iv.mpf([mp.mpf(0), mp.mpf((hw_iv * hw_iv)._mpi_[1])])
        xi = iv.mpf([xa, xb])
        xm2 = xm * xm
        gm = (iv.mpf(1) - iv.cos(xm)) - (a2_iv * xm2 - a4_iv * xm2 * xm2)
        gpm = iv.sin(xm) - iv.mpf(2) * a2_iv * xm + iv.mpf(4) * a4_iv * (xm ** 3)
        gpp = iv.cos(xi) - iv.mpf(2) * a2_iv + iv.mpf(12) * a4_iv * (xi ** 2)
        val = gm + gpm * dx + iv.mpf("0.5") * gpp * dx2
        slack = mp.mpf(val._mpi_[0])
        assert slack > 0, f"Deg-4 minorant failed on bin {i} [{xa}, {xb}]: {val}"
        if slack < min_slack:
            min_slack = slack
    return float(min_slack)


def verify_deg6_majorant_iv(b2: Fraction, b4: Fraction, b6: Fraction, X_iv, n_sub: int = 600):
    """Verify h(x) = (b2*x^2 - b4*x^4 + b6*x^6) - (1 - cos(x)) >= 0 on [0, X_iv.b] in 50-dps iv."""
    b2_iv, b4_iv, b6_iv = f_iv(b2), f_iv(b4), f_iv(b6)
    X_hi = mp.mpf(X_iv._mpi_[1])
    x_sm = mp.mpf("0.5")
    # Analytic alternating Taylor bound on [0, x_sm]: 1 - cos(x) <= x^2/2 - x^4/24 + x^6/720
    c2 = b2_iv - iv.mpf("0.5")
    c4 = iv.mpf(1) / iv.mpf(24) - b4_iv
    c6 = b6_iv - iv.mpf(1) / iv.mpf(720)
    z = iv.mpf([mp.mpf(0), x_sm * x_sm])
    q_sm = c2 + c4 * z + c6 * z * z
    assert mp.mpf(q_sm._mpi_[0]) > 0, f"Deg-6 majorant failed on [0, {x_sm}]: {q_sm}"

    # 2nd-order centered Taylor form on [x_sm, X_hi]:
    #   h(x) in h(m) + h'(m)*[-hw, hw] + 0.5*h''([xa, xb])*[0, hw^2]
    h = (X_hi - x_sm) / n_sub
    xs = [x_sm + i * h for i in range(n_sub)] + [X_hi]
    min_slack = mp.mpf("inf")
    for i in range(n_sub):
        xa, xb = xs[i], xs[i + 1]
        xm_mp = (xa + xb) / 2
        xm = iv.mpf(xm_mp)
        hw_hi = max(mp.mpf((iv.mpf(xb) - xm)._mpi_[1]), mp.mpf((xm - iv.mpf(xa))._mpi_[1]))
        hw_iv = iv.mpf(hw_hi)
        dx = iv.mpf([-hw_hi, hw_hi])
        dx2 = iv.mpf([mp.mpf(0), mp.mpf((hw_iv * hw_iv)._mpi_[1])])
        xi = iv.mpf([xa, xb])
        xm2 = xm * xm
        hm = (b2_iv * xm2 - b4_iv * xm2 * xm2 + b6_iv * xm2 * xm2 * xm2) - (iv.mpf(1) - iv.cos(xm))
        hpm = iv.mpf(2) * b2_iv * xm - iv.mpf(4) * b4_iv * (xm ** 3) + iv.mpf(6) * b6_iv * (xm ** 5) - iv.sin(xm)
        hpp = iv.mpf(2) * b2_iv - iv.mpf(12) * b4_iv * (xi ** 2) + iv.mpf(30) * b6_iv * (xi ** 4) - iv.cos(xi)
        val = hm + hpm * dx + iv.mpf("0.5") * hpp * dx2
        slack = mp.mpf(val._mpi_[0])
        assert slack > 0, f"Deg-6 majorant failed on bin {i} [{xa}, {xb}]: {val}"
        if slack < min_slack:
            min_slack = slack
    return float(min_slack)


def quad_coeffs_iv(shells, polys, c_ang: int):
    """
    Compute exact 50-dps iv coefficients (C0, B1, B2) of the quadratic lower bound:
      u^T M_pos^{int}(k) u / ||k||^2 >= C0 + B1 * r^2 + B2 * r^4.
    """
    p2 = (iv.mpf(2) * iv.pi) ** 2
    p4 = (iv.mpf(2) * iv.pi) ** 4
    p6 = (iv.mpf(2) * iv.pi) ** 6
    C0 = iv.mpf(0)
    B1 = iv.mpf(0)
    B2 = iv.mpf(0)
    for (N, L2, cvv_q, cI_q), (a2, a4, b2, b4, b6) in zip(shells, polys):
        S22 = Fraction(N * (L2 ** 2), 576) * (1 + 2 * c_ang)
        S42 = Fraction(3 * N * (L2 ** 3), 11520) * (1 + 4 * c_ang)
        S2 = Fraction(N * L2, 32)
        S4 = Fraction(3 * N * (L2 ** 2), 576)
        S6 = Fraction(15 * N * (L2 ** 3), 11520)
        C0 += f_iv(cvv_q) * f_iv(a2) * p2 * f_iv(S22) - f_iv(cI_q) * f_iv(b2) * p2 * f_iv(S2)
        B1 += -f_iv(cvv_q) * f_iv(a4) * p4 * f_iv(S42) + f_iv(cI_q) * f_iv(b4) * p4 * f_iv(S4)
        B2 += -f_iv(cI_q) * f_iv(b6) * p6 * f_iv(S6)
    return C0, B1, B2


def eval_quad_iv(C0, B1, B2, t_iv):
    return C0 + B1 * t_iv + B2 * (t_iv * t_iv)


def main(write_receipt: bool = True):
    t0 = time.time()
    print("=" * 88)
    print("50-DPS MPMATH.IV 6-DESIGN INNER BALL + OVERLAPPING ANNULUS PROOF FOR 16D BW_16")
    print("=" * 88)

    # Exact rational Hessian coefficients of M_pos^{int}(k) from Theorem 1(1) + U_pk
    cvv_8 = Fraction(1086974101216, 1130441437125)
    cI_8 = Fraction(6246414688, 17391406725)
    cvv_12 = Fraction(638139617, 425577952800)
    cI_12 = Fraction(49171027, 177324147000)
    shells = [(4320, 8, cvv_8, cI_8), (61440, 12, cvv_12, cI_12)]

    r_in_q = Fraction(3, 10)
    r_0_q = Fraction(47, 100)
    t_in_iv = f_iv(r_in_q * r_in_q)
    t_0_iv = f_iv(r_0_q * r_0_q)

    # ------------------------------------------------------------------
    # Region A: Inner Ball 0 < r <= 3/10 (Exact Global Alternating Taylor)
    # ------------------------------------------------------------------
    # For ALL real x: x^2/2 - x^4/24 <= 1 - cos(x) <= x^2/2 - x^4/24 + x^6/720!
    taylor_poly = (Fraction(1, 2), Fraction(1, 24), Fraction(1, 2), Fraction(1, 24), Fraction(1, 720))
    in_lbs = {}
    for c_ang in (0, 1):
        C0, B1, B2 = quad_coeffs_iv(shells, [taylor_poly, taylor_poly], c_ang)
        # Verify strictly decreasing on [0, t_in]: C0 > 0, B1 < 0, B2 < 0!
        assert mp.mpf(C0._mpi_[0]) > 0, f"Inner ball C0 <= 0 at c_ang={c_ang}"
        assert mp.mpf(B1._mpi_[1]) < 0, f"Inner ball B1 >= 0 at c_ang={c_ang}"
        assert mp.mpf(B2._mpi_[1]) < 0, f"Inner ball B2 >= 0 at c_ang={c_ang}"
        val_in = eval_quad_iv(C0, B1, B2, t_in_iv)
        lb = mp.mpf(val_in._mpi_[0])
        assert lb > 0, f"Inner ball failed at r=3/10, c_ang={c_ang}: {val_in}"
        in_lbs[c_ang] = (lb, mp.mpf(C0._mpi_[0]), mp.mpf(B1._mpi_[1]), mp.mpf(B2._mpi_[1]))
    inner_floor = min(in_lbs[0][0], in_lbs[1][0])
    print(f"[PASS] Region A (Inner Ball 0 < ||k|| <= 3/10, exact global alternating Taylor):")
    print(f"       Monotone decreasing in r^2 (C0 > 0, B1 < 0, B2 < 0 verified in 50-dps iv)")
    print(f"       c_ang=0 floor at r=3/10: {mp.nstr(in_lbs[0][0], 15)} | c_ang=1: {mp.nstr(in_lbs[1][0], 15)}")
    print(f"       => Global inner-ball floor: lambda_min(M(k)) >= {mp.nstr(inner_floor, 15)} * ||k||^2!")

    # ------------------------------------------------------------------
    # Region B: Overlapping Annulus 3/10 <= r <= 47/100 (Concave Quadratic!)
    # ------------------------------------------------------------------
    a2_8, a4_8 = Fraction(470147, 1250000), Fraction(178201, 10000000)
    a2_12, a4_12 = Fraction(2742201, 10000000), Fraction(53787, 5000000)
    b2_8, b4_8, b6_8 = Fraction(50101, 100000), Fraction(366581, 10000000), Fraction(3699, 5000000)
    b2_12, b4_12, b6_12 = Fraction(50101, 100000), Fraction(5033, 156250), Fraction(2667, 5000000)

    r0_iv = f_iv(r_0_q)
    X8_iv = iv.mpf(2) * iv.pi * iv.sqrt(iv.mpf(8)) * r0_iv
    X12_iv = iv.mpf(2) * iv.pi * iv.sqrt(iv.mpf(12)) * r0_iv
    m8 = verify_deg4_minorant_iv(a2_8, a4_8, X8_iv)
    m12 = verify_deg4_minorant_iv(a2_12, a4_12, X12_iv)
    u8 = verify_deg6_majorant_iv(b2_8, b4_8, b6_8, X8_iv)
    u12 = verify_deg6_majorant_iv(b2_12, b4_12, b6_12, X12_iv)

    opt_polys = [(a2_8, a4_8, b2_8, b4_8, b6_8), (a2_12, a4_12, b2_12, b4_12, b6_12)]
    ann_res = {}
    for c_ang in (0, 1):
        C0, B1, B2 = quad_coeffs_iv(shells, opt_polys, c_ang)
        # Strict concavity in t = r^2: B2 < 0 => min on [t_in, t_0] is AT AN ENDPOINT!
        assert mp.mpf(B2._mpi_[1]) < 0, f"Annulus quadratic not concave at c_ang={c_ang}: B2={B2}"
        v_lo = eval_quad_iv(C0, B1, B2, t_in_iv)
        v_hi = eval_quad_iv(C0, B1, B2, t_0_iv)
        lb_lo = mp.mpf(v_lo._mpi_[0])
        lb_hi = mp.mpf(v_hi._mpi_[0])
        assert lb_lo > 0 and lb_hi > 0, f"Annulus endpoint failed at c_ang={c_ang}: lo={lb_lo}, hi={lb_hi}"
        ann_res[c_ang] = (min(lb_lo, lb_hi), lb_lo, lb_hi, mp.mpf(C0._mpi_[1]), mp.mpf(B2._mpi_[1]))

    ann_floor = min(ann_res[0][0], ann_res[1][0])
    global_floor = min(inner_floor, ann_floor)
    print(f"[PASS] Region B (Overlapping Annulus 3/10 <= ||k|| <= 47/100, strictly concave B2 < 0):")
    print(f"       c_ang=0: Q(r=3/10) >= {mp.nstr(ann_res[0][1], 12)}, Q(r=47/100) >= {mp.nstr(ann_res[0][2], 12)}")
    print(f"       c_ang=1: Q(r=3/10) >= {mp.nstr(ann_res[1][1], 12)}, Q(r=47/100) >= {mp.nstr(ann_res[1][2], 12)}")
    print(f"       => Annulus floor: {mp.nstr(ann_floor, 15)} * ||k||^2!")
    print(f"[PASS] COMBINED FULL BALL 0 < ||k|| <= 47/100 CERTIFIED:")
    print(f"       lambda_min(M_pos^int(k)) >= {mp.nstr(global_floor, 15)} * ||k||^2  (ZERO inner-ball gap!)")

    # ------------------------------------------------------------------
    # Negative Controls (NC-1: annulus poly alone fails at r->0; NC-2: fake r=50/100 fails)
    # ------------------------------------------------------------------
    assert ann_res[0][3] < 0, "NC-1 failed: expected C0(0) < 0 for annulus polynomial!"
    print(f"[PASS] NC-1: Annulus polynomial alone has C0(0) <= {mp.nstr(ann_res[0][3], 8)} < 0 (inner ball essential!)")

    r_fake_iv = f_iv(Fraction(50, 100))
    C0_f, B1_f, B2_f = quad_coeffs_iv(shells, opt_polys, 0)
    v_fake = eval_quad_iv(C0_f, B1_f, B2_f, r_fake_iv * r_fake_iv)
    assert mp.mpf(v_fake._mpi_[1]) < 0, f"NC-2 failed: expected negative at r=50/100, got {v_fake}"
    print(f"[PASS] NC-2: Fake outer radius r=50/100 strictly REJECTED (Q(0.5^2; 0) <= {mp.nstr(mp.mpf(v_fake._mpi_[1]), 8)} < 0)!")

    receipt = {
        "class": "Class B (50-dps outward-rounded mpmath.iv, full punctured ball 0 < ||k|| <= 47/100)",
        "r_inner_exact": str(r_in_q),
        "r0_outer_exact": str(r_0_q),
        "region_A_inner_ball_taylor": {
            "range": "(0, 3/10]",
            "strictly_decreasing_in_r2": True,
            "c_ang0_lb": mp.nstr(in_lbs[0][0], 20),
            "c_ang1_lb": mp.nstr(in_lbs[1][0], 20),
            "floor_lb": mp.nstr(inner_floor, 20),
        },
        "region_B_overlapping_annulus": {
            "range": "[3/10, 47/100]",
            "strictly_concave_in_r2": True,
            "c_ang0_at_3_10_lb": mp.nstr(ann_res[0][1], 20),
            "c_ang0_at_47_100_lb": mp.nstr(ann_res[0][2], 20),
            "c_ang1_at_3_10_lb": mp.nstr(ann_res[1][1], 20),
            "c_ang1_at_47_100_lb": mp.nstr(ann_res[1][2], 20),
            "floor_lb": mp.nstr(ann_floor, 20),
            "minorant_slacks": {"R8": m8, "R12": m12},
            "majorant_slacks": {"R8": u8, "R12": u12},
        },
        "combined_full_ball_floor_lb": mp.nstr(global_floor, 20),
        "negative_controls": {
            "NC1_annulus_alone_C0_negative": float(ann_res[0][3]),
            "NC1_rejected": True,
            "NC2_fake_r50_100_value": float(mp.mpf(v_fake._mpi_[1])),
            "NC2_rejected": True,
        },
        "wall_seconds": round(time.time() - t0, 3),
    }
    if write_receipt:
        out_path = HERE / "receipts" / "bw16_ball_6design_50dps_receipt.json"
        out_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Saved {out_path.name} in {time.time() - t0:.2f}s!")
    return receipt


if __name__ == "__main__":
    import sys as _sys
    main(write_receipt=("--no-write" not in _sys.argv))
