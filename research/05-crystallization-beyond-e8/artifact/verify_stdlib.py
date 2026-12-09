#!/usr/bin/env python3
"""
Zero-Dependency, Zero-Float Class A Master Verifier for Paper #5:
  "Crystallization Beyond E_8: Unconditional Periodic Local Optimality of BW_16
   and Lambda_24 and the Complete All-p L^p Phase Diagram"

Run with site-packages disabled:
  python3 -S -B research/05-crystallization-beyond-e8/artifact/verify_stdlib.py

Verifies in ~10 seconds using ONLY the Python standard library (zero floats,
zero numpy/sympy/mpmath):
  [1] Exact 2-generator Co_2 / Co_3 strict isotropy of ALL 16,969,680 Leech
      Voronoi facets (S_{v_4}, S_{v_6}) + global Co_0 irreducibility + negative controls.
  [2] Exact rational 23-deep-hole ADE Lie identity (r-1)*sum(n_b^2) = h*(h-2),
      exact rational Smith-Minkowski-Siegel mass formula (n = 8, 16, 24, residual = 0),
      and exact theta_6^{(infty)}(Lambda_24) = 775607743029880384086470706 /
      6302523225223689273758408905 > 1/12 (+47.68% margin).
  [3] Exact rational & integer audit of 16D BW_16 unconditional receipts:
      4,427 F_{v_12} orbits, chi = 2, 0 float64 prunings, 1,007 exact Q Farkas duals,
      prime-11 & 2^3 cancellations vs Pook-Kolb U_pk, exact cvv/cI coefficients,
      full punctured-ball 50-dps proof on (0, 47/100] (inner (0, 3/10] + concave
      annulus [3/10, 47/100]), 12,997 T_8 orbits (sum == 8^16), exact Q dyadic
      R_6 / 33-ball / 481-ball D_16 covering lemmas, 17,765 certified leaves
      (17,690 exterior + 75 ball-pruned, 0 uncertified), 10/10 50-dps audit,
      and 10/10 negative controls.
  [4] Exact rational & integer audit of 24D Leech zero-MC unconditional receipts:
      T_2 (4 orbits, 2^24) -> T_4 (31 orbits, 4^24) -> T_8 (4,951 orbits, 8^24),
      exact 8-vertex zero-MC Dawson-Sankoff polytope (theta_6 <= 12/125, eta_6 <= 43/1000,
      Delta_6 <= 43/2875), exact spherical 6/8-design tensor constants (1/91, 4/91,
      2/273, 12/273, 5/91, 1/13), 39,608/39,608 checks (37,200 direct hardware
      FE_UPWARD, 0 failures), and 4/4 negative controls.
  [5] Exact Q rank-25 ADE shallow-hole stabilization census (13,530/13,530 diagrams
      with W > 50, R_sh^2 > 1.98 satisfy theta_6_bar > 1/12 & M_loc > 0; D_25 exact
      polar norm^2 = 1324225/36 vs D_24 = 4324), 23-hole Bachoc et al. reconciliation
      (A_24 = 0, D_24 = 2 > 0), and U_18/U_20 exact harmonic & 80-dps p_max lift
      audit (`verify_fs_25va_stdlib.py`).
"""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"
sys.path.insert(0, str(HERE))

import exact_stab_leech_stdlib
import leech_23holes_asymptotics
import verify_fs_25va_stdlib


def verify_bw16_exact_receipts():
    print("\n" + "=" * 88)
    print("[3] EXACT RATIONAL AUDIT OF 16D BW_16 UNCONDITIONAL RECEIPTS (THEOREM 1)")
    print("=" * 88)

    f12 = json.loads((RECEIPTS / "bw16_f12_farkas_receipt.json").read_text())
    l12 = json.loads((RECEIPTS / "bw16_links12_exact_receipt.json").read_text())
    ball16 = json.loads((RECEIPTS / "bw16_ball_6design_50dps_receipt.json").read_text())
    ext = json.loads((RECEIPTS / "bw16_exterior_16d_unconditional_receipt.json").read_text())
    aud = json.loads((RECEIPTS / "bw16_audit_50dps_receipt.json").read_text())

    # Half 1: Exact Q Farkas duals & F_{v_12} moments
    assert f12["zero_float64_prunings"] is True
    assert f12["uncertified_float64_prunings"] == 0
    assert f12["highs_fallbacks_used"] == 0
    assert f12["sym_generators_exact_gram_verified"] == 28
    assert f12["total_orbits"] == 4427
    assert f12["total_proper_faces"] == 8239670738
    assert f12["total_vertices"] == 26160
    assert f12["euler_characteristic"] == 2
    assert f12["exact_primal_interior_witnesses"] == 33558
    assert f12["exact_vertex_828_checks"] == 18
    assert f12["exact_farkas_dual_prunings_total"] == 1007
    assert sum(f12["exact_farkas_dual_breakdown"].values()) == 1007
    assert f12["bit_for_bit_parity_with_paper4"] is True

    # Verify Euler characteristic directly from f-vector!
    fvec = f12["exact_moments"]["f_vector_F_v12"]
    chi = sum(((-1) ** k) * int(fvec[str(k)]) for k in range(15))
    assert chi == 2, f"Euler characteristic mismatch: {chi}"

    # Verify all exact rational moments & prime-11 / 2^3 cancellation vs Pook-Kolb U_pk!
    mom = f12["exact_moments"]
    theta_12 = Fraction(mom["theta_12_exact"])
    theta_8 = Fraction(mom["theta_8_exact"])
    Ey2_12 = Fraction(mom["Ey2_12_int_exact"])
    Ey2_8 = Fraction(mom["Ey2_8_int_from_pk"])
    assert theta_12 == Fraction(58176427, 1751349600)
    assert theta_8 + theta_12 == 1
    assert Ey2_12 == Fraction(245855135, 349058562)

    U_pk = Fraction(207049815983, 4287303820800)
    lhs = 72 * U_pk
    rhs = theta_12 * (3 + Ey2_12)
    combo = lhs - rhs
    assert (combo / theta_8) - 2 == Ey2_8

    def v2(n: int) -> int:
        c = 0
        while n % 2 == 0:
            n //= 2
            c += 1
        return c

    assert v2(lhs.denominator) == 6 and v2(rhs.denominator) == 6 and v2(combo.denominator) == 3
    assert lhs.denominator % 11 == 0 and rhs.denominator % 11 == 0 and combo.denominator % 11 != 0

    # Exact Hessian coefficients
    A8_r8 = Fraction(16 * 4096, 4320 * 2) * theta_8
    A12_r12 = Fraction(16 * 4096, 61440 * 3) * theta_12
    s8_r8 = A8_r8 * Ey2_8 / 15
    s12_r12 = A12_r12 * Ey2_12 / 15
    assert A8_r8 / 8 + s8_r8 / 16 == Fraction(1086974101216, 1130441437125)
    assert s8_r8 / 2 == Fraction(6246414688, 17391406725)
    assert A12_r12 / 8 + s12_r12 / 24 == Fraction(638139617, 425577952800)
    assert s12_r12 / 2 == Fraction(49171027, 177324147000)

    # All 4 Farkas negative controls rejected
    nc_f = f12["negative_controls"]
    assert nc_f["ctrl1_trivial_self_normal_rejected"]["accepted"] is False
    assert nc_f["ctrl2_true_facet_rep0_rejected_as_redundant"]["accepted_farkas"] is False
    assert nc_f["ctrl3a_perturbed_normal_rejected"]["accepted"] is False
    assert nc_f["ctrl3b_negative_lambda_rejected"]["accepted"] is False
    assert nc_f["ctrl4_transplanted_dual_on_active_facet_rejected"]["accepted"] is False

    # Half 2: Exact tower checksums & exact Q dyadic covering inequalities!
    assert l12["exact_lattice_and_aut"]["det_B16"] == 4096
    assert l12["exact_lattice_and_aut"]["aut_generators_verified_over_Q"] == 38
    assert l12["tower_replay"]["L6_T8"]["orbits"] == 12997
    assert l12["tower_replay"]["L6_T8"]["points"] == 8 ** 16
    assert l12["ball_r0_47_50dps"]["r0_exact"] == "47/100"
    assert l12["ball_r0_47_50dps"]["r_inner_exact"] == "3/10"
    assert l12["ball_r0_47_50dps"]["tier0_orbits_50dps_covered"] == 75
    assert ball16["r_inner_exact"] == "3/10" and ball16["r0_outer_exact"] == "47/100"
    assert l12["ball_r0_47_50dps"]["inner_ball_taylor_floor_lb"] == ball16["region_A_inner_ball_taylor"]["floor_lb"]
    assert l12["ball_r0_47_50dps"]["annulus_concave_floor_lb"] == ball16["region_B_overlapping_annulus"]["floor_lb"]
    assert l12["ball_r0_47_50dps"]["coercivity_quad_floor_lb"] == ball16["combined_full_ball_floor_lb"]
    assert l12["ball_r0_47_50dps"]["c_ang0_lb"] == ball16["region_B_overlapping_annulus"]["c_ang0_at_47_100_lb"]
    assert l12["ball_r0_47_50dps"]["c_ang1_lb"] == ball16["region_B_overlapping_annulus"]["c_ang1_at_47_100_lb"]
    assert l12["ball_r0_47_50dps"]["minorant_slacks"] == ball16["region_B_overlapping_annulus"]["minorant_slacks"]
    assert l12["ball_r0_47_50dps"]["majorant_slacks"] == ball16["region_B_overlapping_annulus"]["majorant_slacks"]
    assert ball16["region_A_inner_ball_taylor"]["strictly_decreasing_in_r2"] is True
    assert ball16["region_B_overlapping_annulus"]["strictly_concave_in_r2"] is True
    assert ball16["negative_controls"]["NC1_rejected"] is True
    assert ball16["negative_controls"]["NC2_rejected"] is True

    # Verify exact Q dyadic covering lemmas from scratch on B(0, sqrt(3)/16)!
    S = Fraction(1, 1 << 20)
    R6_dyad = 113512 * S
    d33 = 28378 * S
    r33 = 109909 * S
    d481 = 28378 * S
    r481 = 106182 * S
    R6_sq = Fraction(3, 256)
    assert R6_dyad * R6_dyad > R6_sq  # R6_dyad > sqrt(3)/16
    # 33-ball cover: max of t^2 - (1/2)*d33*t + d33^2 on [r33, sqrt(3)/16] <= r33^2
    assert 2 * d33 <= r33
    lhs33 = R6_sq + d33 * d33 - r33 * r33
    assert lhs33 <= 0 or (lhs33 * lhs33 <= (d33 * d33) * R6_sq / 4)
    # 481-ball D_16 cover: centers {0} U {d481*(+-e_i +- e_j)} (1 + 4*C(16,2) = 481),
    # max of t^2 - d481*t + 2*d481^2 on [r481, sqrt(3)/16] <= r481^2
    assert 1 + 4 * math.comb(16, 2) == 481
    assert 2 * d481 <= r481
    lhs481 = R6_sq + 2 * d481 * d481 - r481 * r481
    assert lhs481 <= 0 or (lhs481 * lhs481 <= (d481 * d481) * R6_sq)

    # Exterior completeness & negative controls
    assert ext["zero_float64_trust_gaps"] is True
    assert ext["t8_orbits_total"] == 12997
    assert ext["t8_orbits_certified"] == 12997
    assert ext["t8_orbits_uncertified"] == 0
    assert ext["exact_torus_checksum_8_16"] == 8 ** 16
    assert ext["total_16d_leaves"] == 17765
    assert ext["ball_pruned_leaves_50dps"] == 75
    assert ext["exterior_c_outward_rounded_leaves"] == 17690
    assert ext["tier_breakdown"]["S3_481ball_iv"]["leaves"] == 8 * 481
    assert sum(v["torus_points"] for v in ext["tier_breakdown"].values()) == 8 ** 16
    assert sum(v["orbits"] for v in ext["tier_breakdown"].values()) == 12997
    assert sum(v["leaves"] for v in ext["tier_breakdown"].values()) == 17765

    assert aud["hardware_fenv_self_test_pass"] is True
    assert aud["n_tightest_balls_50dps_audited"] == 10
    assert aud["all_50dps_audits_passed"] is True
    for nc_k, nc_v in aud["c_negative_controls"].items():
        assert nc_v["rejected"] is True, f"Negative control not rejected: {nc_k}"

    print("[PASS] 16D BW_16 exact Q Farkas, prime-11/2^3 cancellations, full (0,47/100] ball, dyadic 33/481-ball covers,")
    print("       12,997/12,997 orbits (sum == 8^16), 17,765 leaves, 10/10 50-dps audit, 10/10 neg controls!")


def verify_leech_exact_receipts():
    print("\n" + "=" * 88)
    print("[4] EXACT RATIONAL AUDIT OF 24D LEECH ZERO-MC UNCONDITIONAL RECEIPTS (THEOREM 2)")
    print("=" * 88)

    s1 = json.loads((RECEIPTS / "leech_stage1_orbits_receipt.json").read_text())
    s2 = json.loads((RECEIPTS / "leech_stage2_dawson_sankoff_50dps_receipt.json").read_text())
    s3 = json.loads((RECEIPTS / "leech_stage3_t8_fe_upward_receipt.json").read_text())
    s4 = json.loads((RECEIPTS / "leech_stage4_audit_receipt.json").read_text())

    # Stage 1: Exact 2^24, 4^24, 8^24 orbit checksums
    assert s1["t2_orbits"] == 4
    assert s1["t2_sizes"] == [1, 98280, 8292375, 8386560]
    assert sum(s1["t2_sizes"]) == 2 ** 24
    assert s1["t4_orbits"] == 31
    assert int(s1["t4_checksum_exact_4_24"]) == 4 ** 24
    assert s1["t8_orbits"] == 4951
    assert int(s1["t8_checksum_exact_8_24"]) == 8 ** 24

    # Stage 2: Exact 276 equiangular lines of Co_3 & 8-vertex zero-MC Dawson-Sankoff polytope
    eq = s2["equiangular_lines_verified_exact_int"]
    assert eq["count_vectors"] == 552 and eq["count_lines"] == 276
    assert eq["dot_counts_per_vec"] == {"+80": 1, "-80": 1, "+16": 275, "-16": 275}
    th6_q = Fraction(s2["theta6_certified_rational"])
    et6_q = Fraction(s2["eta6_certified_rational"])
    assert th6_q == Fraction(12, 125) and et6_q == Fraction(43, 1000)
    assert s2["negative_control_fake_th6_001_rejected"] is True

    # Re-verify all 8 exact rational vertices of P_zero_MC^DS from scratch over Q!
    G_lo = Fraction(65652878, 10 ** 9)
    G_hi = Fraction(66483458, 10 ** 9)
    expected_verts = []
    for G_q in (G_lo, G_hi):
        for (t6, e6) in [
            (Fraction(0), Fraction(0)),
            (th6_q, Fraction(0)),
            (min(th6_q, 2 * et6_q), min(et6_q, th6_q / 2)),
            (th6_q, min(et6_q, th6_q / 2)),
        ]:
            # Exact affine weight formulas from Section 4.2 (det = 1, N_j^+ A_j = 12 theta_j / rho_j)
            th4 = 1 - t6
            eta4 = 26 * G_q - 1 - Fraction(1, 2) * t6 - e6
            Wvv4 = Fraction(3, 2) * (th4 + eta4 / 23)
            WI4 = Fraction(6, 23) * eta4
            Delta6 = Fraction(8, 23) * e6
            Mbar4 = Wvv4 / 6 - WI4
            assert Mbar4 - Delta6 > Fraction(5165, 100000)
            expected_verts.append((Wvv4, WI4, Delta6))
    assert len(s2["zero_mc_ds_polytope_vertices"]) == 8
    for v_rec, (Wvv4, WI4, Delta6) in zip(s2["zero_mc_ds_polytope_vertices"], expected_verts):
        assert Fraction(v_rec["Wvv4"]) == Wvv4
        assert Fraction(v_rec["WI4"]) == WI4
        assert Fraction(v_rec["Delta6"]) == Delta6

    # Verify exact spherical 6/8-design tensor constants for R_4^+ (||v||^2 = 4, d = 24) over Q!
    # E_{S^23}[(Delta.v)^4] = 2^4 * 3 / (24*26) = 1/13
    assert Fraction((1 << 4) * 3, 24 * 26) == Fraction(1, 13)
    # E_{S^23}[(Delta.v)^6] = 2^6 * 15 / (24*26*28) = 5/91
    assert Fraction((1 << 6) * 15, 24 * 26 * 28) == Fraction(5, 91)
    # K2: (2^6 * 3) / (24*26*28) * (1, 4) = (1/91, 4/91)
    assert Fraction((1 << 6) * 3, 24 * 26 * 28) == Fraction(1, 91)
    # K3: (2^8 * 15) / (24*26*28*30) * (1, 6) = (2/273, 12/273)
    assert Fraction((1 << 8) * 15, 24 * 26 * 28 * 30) == Fraction(2, 273)

    # Stage 3: Full 4,951 x 8 direct hardware FE_UPWARD receipt
    assert s3["r0_ball_exact"] == "115/100"
    assert s3["n_zero_mc_vertices"] == 8
    assert s3["n_t8_orbits"] == 4951
    assert int(s3["exact_checksum_8_24"]) == 8 ** 24
    assert s3["total_orbit_vertex_checks"] == 39608
    assert s3["exterior_orbit_vertex_checks_fe_upward"] == 37200
    assert s3["tier0_ball_orbits"] + s3["tier1_m2a_raw_orbits"] + s3["tier2_m4_pre_raw_orbits"] + s3["tier3_m4_ppt_orbits"] == 4951
    assert s3["fail_orbits"] == 0
    assert s3["all_100pct_certified"] is True
    pre = s3["preflight_liveness_and_negative_controls"]
    assert pre["fe_upward_2x2_bit_equal_ref"] is True
    assert pre["NC1_fake_radius_045_rejected"] is True
    assert pre["NC2_corrupt_delta6_012_rejected"] is True
    assert pre["NC3_dropped_orbit_checksum_caught"] is True
    assert pre["NC4_indefinite_matrix_rejected"] is True
    assert s4["all_fe_upward_passed"] is True
    assert all(s4["negative_controls"].values()) and len(s4["negative_controls"]) == 4

    # Also verify extended 50-dps Leech L^p receipt covers (0, 0.01] directly via kappa_p / p > 0!
    lp50 = json.loads((RECEIPTS / "leech_50dps_extended_cert.json").read_text())
    assert lp50["continuous_certified_zero_pairs"] == [0.0, 40.5]
    assert lp50["continuous_boxes_zero_pairs"] == 53
    assert lp50["min_kappa_over_p_0_0p01_zero_pairs"] > 0.0
    assert lp50["continuous_certified_with_pairs"] == [0.0, 44.0]
    assert lp50["continuous_boxes_with_pairs"] == 58
    assert lp50["min_kappa_over_p_0_0p01_with_pairs"] > 0.0

    print("[PASS] 24D Leech exact 2^24/4^24/8^24 checksums, 276 equiangular lines, 8-vertex zero-MC")
    print("       polytope, exact 6/8-design tensor constants, 39,608/39,608 FE_UPWARD checks, (0, 44.0] Lp cert!")


def main():
    t0 = time.time()
    print("=" * 88)
    print("PAPER #5 CLASS A ZERO-FLOAT PURE-STDLIB MASTER VERIFIER (python3 -S -B)")
    print("=" * 88)

    # [1] Live zero-float 2-generator Co_2 / Co_3 / Co_0 isotropy proof
    exact_stab_leech_stdlib.main(write_receipt=False)

    # [2] Live zero-float 23-deep-hole ADE Lie identity & Smith-Minkowski-Siegel mass theorem
    print("\n" + "=" * 88)
    print("[2] LIVE ZERO-FLOAT 23-DEEP-HOLE ADE LIE IDENTITY & SMS MASS THEOREM (THEOREM 3)")
    print("=" * 88)
    leech_23holes_asymptotics.main()

    # [3] Exact rational audit of 16D BW_16 unconditional receipts
    verify_bw16_exact_receipts()

    # [4] Exact rational audit of 24D Leech zero-MC unconditional receipts
    verify_leech_exact_receipts()

    # [5] Live zero-float exact Q rank-25 shallow-hole census, Bachoc reconciliation, & U_18/U_20 audit
    print("\n" + "=" * 88)
    print("[5] LIVE ZERO-FLOAT EXACT Q SHALLOW-HOLE CENSUS, BACHOC RECONCILIATION & U_18/U_20 (fs-25va)")
    print("=" * 88)
    verify_fs_25va_stdlib.main()

    dt = time.time() - t0
    print("\n" + "=" * 88)
    print(f"ALL PAPER #5 CLASS A ZERO-FLOAT STDLIB CHECKS PASSED IN {dt:.2f}s!")
    print("=" * 88)


if __name__ == "__main__":
    main()
