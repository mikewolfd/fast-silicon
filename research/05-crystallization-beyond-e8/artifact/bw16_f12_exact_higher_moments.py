#!/usr/bin/env python3
"""
Bonus Class A Exact Rational Higher Moments of the 15D BW_16 Norm-12 Facet F_{v_12}!
Computes 100% EXACT RATIONAL (zero-approximation Q) moments:
  - M_{2m}(F_{v_12}) / sqrt(3)  for m = 0, 1, ..., M_MAX (M_MAX = 45 => p up to 92!)
  - E_{F_{v_12}}[||y||^{2m}], E_{F_{v_12}}[||x||^{2m}] = E_{F_{v_12}}[(3 + ||y||^2)^m]
  - Exact rational shell-12 radial moments E_{2m}^{(12)}(BW_16^int)
  - Exact rational ratios E_{p}^{(12)} / E_{p-2}^{(12)} straddling p_*(BW_16) = 81.6!

Uses the exact 4,427-orbit face lattice of F_{v_12} (100% Farkas-hardened exact Q BFS from
exact_f12_bfs_farkas.py: 0 uncertified float64 prunings, 1,007 exact Q Farkas duals, chi = 2)
and Euler's exact homogeneous divergence recursion:
  M_{2m}(F) = (1 / (k + 2m)) * sum_{E < F} s_{E|F} * sum_{j=0}^m comb(m, j) * s_{E|F}^{2(m-j)} * M_{2j}(E).
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

ARTIFACT = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT))

from probe_f12 import enumerate_bw16_relevant_vectors
from verify_stab_v12_and_facets import build_exact_aut_gens
from exact_f12_bfs_farkas import (
    sqfree_sqrt_frac,
    mul_rad,
    build_symmetry_engine,
    build_farkas_certified_face_lattice,
)


def main():
    t_start = time.time()
    M_MAX = 45  # exact even moments up to ||x||^{90} (ratios up to p = 90, straddling p_*(BW_16)!)
    print("=" * 84)
    print(f"EXACT RATIONAL HIGHER MOMENTS OF BW_16 FACET F_{{v_12}} (m = 0..{M_MAX}, p up to {2*M_MAX})")
    print("=" * 84, flush=True)

    aut_gens_q, _, _, _, _, _ = build_exact_aut_gens()
    aut_gens_f = [np.array([[float(x) for x in row] for row in g]) for g in aut_gens_q]
    B16, CW14, rel8_half, rel12_half = enumerate_bw16_relevant_vectors()
    R8 = np.vstack([rel8_half, -rel8_half])
    R12 = np.vstack([rel12_half, -rel12_half])

    v12 = np.array([-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    v12_list = v12.tolist()
    W8_6 = R8[R8 @ v12 == 6]
    W8_4 = R8[R8 @ v12 == 4]
    W12_8 = R12[R12 @ v12 == 8]
    N_all = np.vstack([
        6 * W8_6 - 3 * v12[None, :],
        3 * W8_4 - v12[None, :],
        3 * W12_8 - 2 * v12[None, :],
    ])
    N_all_list = N_all.tolist()
    N_all_f = N_all.astype(np.float64)
    G_all_int = N_all @ N_all.T
    sym = build_symmetry_engine(N_all, aut_gens_f, v12)

    # Verify EVERY symmetry generator preserves exact 828x828 integer Gram matrix!
    for gi, p in enumerate(sym["sym_gens_828"]):
        p_arr = np.array(p, dtype=np.int64)
        assert np.array_equal(G_all_int[np.ix_(p_arr, p_arr)], G_all_int), f"Gen {gi} failed exact Gram check!"

    root_oid, orbit_data, layer_oids, stats = build_farkas_certified_face_lattice(
        v12_list, N_all_list, N_all_f, G_all_int, sym
    )
    assert stats["uncertified_float64_prunings"] == 0

    # Verify exact Euler characteristic == 2 and orbit count == 4427!
    euler = sum(((-1) ** k) * sum(2903040 // orbit_data[o]["stab_ord"] for o in layer_oids[k]) for k in range(15))
    assert euler == 2 and len(orbit_data) == 4427
    print(
        f"[PASS] Rebuilt exact 4,427-orbit F_{{v_12}} face lattice "
        f"(chi={euler}, 0 float64 prunings, {sum(stats['farkas_counts'].values())} exact Q Farkas duals) "
        f"in {time.time()-t_start:.1f}s!",
        flush=True,
    )

    # Exact Bottom-Up Higher-Moment Accumulation M_{2m}(F) for m = 0..M_MAX in exact Q[sqrt(d)]!
    # Optimization: compute in scaled form B_{m}(F) = M_{2m}(F) / m! so binomial recursion becomes
    # simple convolution:  B_m(F) = (1 / (k + 2m)) * sum_{E<F} s_{E|F} * sum_{j=0}^m (s_{E|F}^{2(m-j)} / (m-j)!) * B_j(E)!
    t_acc = time.time()
    inv_fact = [Fraction(1, math.factorial(m)) for m in range(M_MAX + 1)]
    fact = [math.factorial(m) for m in range(M_MAX + 1)]

    for oid in layer_oids[0]:
        orbit_data[oid]["B_q"] = [Fraction(1)] + [Fraction(0)] * M_MAX
        orbit_data[oid]["rad"] = 1

    for k in range(1, 16):
        for oid in layer_oids[k]:
            data = orbit_data[oid]
            acc_B = [Fraction(0)] * (M_MAX + 1)
            rad_F = None
            for orb_sz, child_oid, _, s_sign, s_sq in data["children"]:
                if s_sign == 0:
                    continue
                cd = orbit_data[child_oid]
                cB = cd["B_q"]
                c_rad = cd["rad"]
                s_q, s_rad = sqfree_sqrt_frac(s_sq)
                pref_q, term_rad = mul_rad(Fraction(orb_sz * s_sign) * s_q, s_rad, Fraction(1), c_rad)
                if rad_F is None:
                    rad_F = term_rad
                else:
                    assert rad_F == term_rad
                # Precompute pow_s[r] = s_sq^r / r! for r = 0..M_MAX
                pow_s = [Fraction(1)] * (M_MAX + 1)
                cur = Fraction(1)
                for r in range(1, M_MAX + 1):
                    cur = cur * s_sq / r
                    pow_s[r] = cur
                # Convolve!
                for m in range(M_MAX + 1):
                    sm = Fraction(0)
                    for j in range(m + 1):
                        if cB[j]:
                            sm += pow_s[m - j] * cB[j]
                    acc_B[m] += pref_q * sm
            assert rad_F is not None and acc_B[0] > 0
            data["B_q"] = [acc_B[m] / (k + 2 * m) for m in range(M_MAX + 1)]
            data["rad"] = rad_F
        print(f"  [acc k={k:2d}] done ({time.time()-t_acc:.1f}s)", flush=True)

    root_B = orbit_data[root_oid]["B_q"]
    assert orbit_data[root_oid]["rad"] == 3
    M_q = [root_B[m] * fact[m] for m in range(M_MAX + 1)]

    # Verify EXACT bit-for-bit parity with f12_exact_moments.json for m=0 and m=1!
    assert M_q[0] == Fraction(58176427, 4925670750), f"M_0 mismatch: {M_q[0]}"
    assert M_q[1] == Fraction(49171027, 5910804900), f"M_2 mismatch: {M_q[1]}"
    theta12_2 = Fraction(61440 * 3, 16 * 4096) * M_q[0]
    assert theta12_2 == Fraction(58176427, 1751349600)
    print(f"[PASS] Exact m=0,1 bit-for-bit match with f12_exact_moments.json! Bottom-up time: {time.time()-t_acc:.2f}s!")

    # Compute exact rational E_{F12}[||y||^{2m}], E_{F12}[||x||^{2m}], and E_{2m}^{(12)}(BW_16^int)!
    Ey = [M_q[m] / M_q[0] for m in range(M_MAX + 1)]
    Ex = []
    E12_int = []
    for m in range(M_MAX + 1):
        # E[(3 + ||y||^2)^m] = sum_{j=0}^m comb(m, j) * 3^{m-j} * E[||y||^{2j}]
        ex_m = sum(math.comb(m, j) * (3 ** (m - j)) * Ey[j] for j in range(m + 1))
        Ex.append(ex_m)
        E12_int.append(Fraction(16, 16 + 2 * m) * theta12_2 * ex_m)

    print("\nEXACT RATIONAL F_{v_12} HIGHER MOMENTS & SHELL-12 RATIOS (ZERO APPROXIMATION!):")
    print(f"{'2m':>4} | {'E_F12[||y||^{2m}]':>16} | {'E_F12[||x||^{2m}]':>18} | {'E_F12[x^{2m}]/E_F12[x^{2m-2}]':>29} | {'E_{2m}^(12)/E_{2m-2}^(12)':>25}")
    print("-" * 102)
    summary = []
    for m in range(M_MAX + 1):
        ey_f = float(Ey[m])
        ex_f = float(Ex[m])
        rx = float(Ex[m] / Ex[m - 1]) if m >= 1 else float("nan")
        re12 = float(E12_int[m] / E12_int[m - 1]) if m >= 1 else float("nan")
        if m in [0, 1, 2, 4, 8, 10, 15, 20, 25, 30, 35, 40, 41, 42, 45]:
            print(f"{2*m:4d} | {ey_f:16.8e} | {ex_f:18.8e} | {rx:29.10f} | {re12:25.10f}")
        summary.append({
            "two_m": 2 * m,
            "Ey_2m_float": ey_f,
            "Ex_2m_float": ex_f,
            "ratio_Ex_exact_float": None if m == 0 else rx,
            "ratio_E12_exact_float": None if m == 0 else re12,
            "Ey_2m_num_digits": len(str(Ey[m].numerator)),
            "Ey_2m_exact": str(Ey[m]) if m <= 12 else None,
            "Ex_2m_exact": str(Ex[m]) if m <= 12 else None,
        })

    out = {
        "M_MAX": M_MAX,
        "euler_characteristic": euler,
        "total_orbits": len(orbit_data),
        "zero_float64_prunings": True,
        "exact_farkas_dual_prunings_total": sum(stats["farkas_counts"].values()),
        "theta_12_p2_exact": str(theta12_2),
        "wall_seconds": round(time.time() - t_start, 2),
        "moments": summary,
    }
    out_path = ARTIFACT / "receipts" / "bw16_f12_exact_higher_moments.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[PASS] Saved {out_path.relative_to(ARTIFACT)} in {time.time()-t_start:.1f}s total!")


if __name__ == "__main__":
    main()
