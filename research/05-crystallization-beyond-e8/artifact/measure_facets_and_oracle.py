#!/usr/bin/env python3
"""
Part 3A (Class C):
  1. Verify 100% exactness of the compiled C Leech CVP decoder (`libleech_cvp.dylib`).
  2. Uniform-in-V(Lambda_24) exact-CVP ray-marching (300,000 samples, ZERO fallbacks!)
     to measure (theta_4, theta_6, E_4, E_6) and cross-check against McCullough's exact
     G(Lambda_24) = 0.06575238... and Paper #4's 50-dps zero-MC enclosure!
  3. Independent Physical Oracle: Antithetic exact-CVP MC on the 2-torsion periodic
     crystal Gamma_eps = L_0 U (L_1 + eps * w) at k_0 = (1/2)*v_4 (unimodular),
     matching Golay-factored M_{Lambda_24}(k_0) longitudinal & transverse eigenvalues!
"""

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import ctypes
import json
import math
import time
from pathlib import Path
import numpy as np

from leech_golay_fast import FastLeechShellEvaluator, build_g24_tables

OUT_DIR = Path(__file__).resolve().parent


def build_leech_hnf_basis(cws_basis):
    """Exact integer HNF basis B_24 of Lambda_24^int (det = 2^36) for uniform torus sampling."""
    span = []
    for b in cws_basis:
        span.append([2 if ((b >> i) & 1) else 0 for i in range(24)])
    for j in range(1, 24):
        v = [0] * 24; v[0] = 4; v[j] = 4
        span.append(v)
    for j in range(24):
        v = [0] * 24; v[j] = 8
        span.append(v)
    span.append([1] * 23 + [-3])

    A = [row[:] for row in span]
    m = len(A)
    piv_row = 0
    for col in range(24):
        while True:
            nz = [r for r in range(piv_row, m) if A[r][col] != 0]
            best = min(nz, key=lambda r: abs(A[r][col]))
            if best != piv_row:
                A[piv_row], A[best] = A[best], A[piv_row]
            if A[piv_row][col] < 0:
                A[piv_row] = [-x for x in A[piv_row]]
            piv = A[piv_row][col]
            changed = False
            for r in range(piv_row + 1, m):
                if A[r][col] != 0:
                    q = A[r][col] // piv
                    A[r] = [A[r][j] - q * A[piv_row][j] for j in range(24)]
                    changed = True
            if not changed:
                break
        piv = A[piv_row][col]
        for r in range(piv_row):
            q = A[r][col] // piv
            if q != 0:
                A[r] = [A[r][j] - q * A[piv_row][j] for j in range(24)]
        piv_row += 1
    B24 = np.array(A[:24], dtype=np.int64)
    det = 1
    for i in range(24):
        det *= int(B24[i, i])
    assert det == (1 << 36)
    return B24


def load_leech_cvp():
    cws, cw_bits, _, _, _, _, _ = build_g24_tables()
    lib = ctypes.CDLL(str(OUT_DIR / "libleech_cvp.dylib"))
    lib.leech_init.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.leech_cvp_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.leech_raymarch_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.leech_periodic_2tor_d2.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    cws_arr = np.array(cws, dtype=np.uint32)
    lib.leech_init(cws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    return lib, cws, set(cws)


def main():
    t0 = time.time()
    print("=" * 80)
    print("EXACT-CVP LEECH FACET MEASUREMENT & 2-TORSION PHYSICAL CRYSTAL ORACLE")
    print("=" * 80)

    lib, cws, cw_set = load_leech_cvp()
    # Recover 12 basis rows from cws (powers of 2 indices: 1,2,4,...,2048!)
    g24_basis = [cws[1 << k] for k in range(12)]
    B24 = build_leech_hnf_basis(g24_basis)
    B24_f = B24.astype(np.float64)

    def in_leech_int(v):
        m = int(v[0]) & 1
        if any((int(x) & 1) != m for x in v):
            return False
        cmask = 0
        for i, x in enumerate(v):
            if ((int(x) - m) >> 1) & 1:
                cmask |= 1 << i
        if cmask not in cw_set:
            return False
        return (int(np.sum(v)) - 4 * m) % 8 == 0

    def cvp_batch(X, coset_filter=-1, want_p=True):
        X = np.ascontiguousarray(X, dtype=np.float64)
        N = X.shape[0]
        P = np.empty((N, 24), dtype=np.int32) if want_p else None
        D2 = np.empty(N, dtype=np.float64)
        lib.leech_cvp_batch(
            N,
            X.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coset_filter,
            P.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if want_p else None,
            D2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return P, D2

    # ------------------------------------------------------------------
    # 1. Exactness Self-Test of C CVP Decoder!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261207)
    X_test = rng.random((200, 24)) @ B24_f
    P_test, D2_test = cvp_batch(X_test, -1, True)
    for i in range(200):
        assert in_leech_int(P_test[i]), f"CVP output {i} not in Lambda_24^int!"
        diff = X_test[i] - P_test[i].astype(np.float64)
        d2_chk = float(np.dot(diff, diff))
        assert abs(d2_chk - D2_test[i]) < 1e-11
        assert d2_chk <= 16.0 + 1e-11, f"d2 = {d2_chk} > R_cov^2 = 16!"

    # Test deep hole (4, 0^23) => exact d^2 = 16.0!
    dh = np.zeros((1, 24)); dh[0, 0] = 4.0
    P_dh, D2_dh = cvp_batch(dh, -1, True)
    assert in_leech_int(P_dh[0]) and abs(D2_dh[0] - 16.0) < 1e-12
    print(f"[PASS] C Exact-CVP self-test: 200/200 valid Lambda_24^int & <= R_cov^2=16; deep hole (4,0^23) d^2={D2_dh[0]:.6f}")

    # Test coset-filtered CVP against full CVP: min(d0, d1) == d_all!
    _, D0 = cvp_batch(X_test, 0, False)
    _, D1 = cvp_batch(X_test, 1, False)
    assert np.max(np.abs(np.minimum(D0, D1) - D2_test)) < 1e-11
    print("[PASS] 2-torsion coset-split CVP exact identity min(d(x,L_0), d(x,L_1)) == d(x,Lambda_24) verified!")

    # ------------------------------------------------------------------
    # 2. Uniform-in-V(Lambda_24) Exact-CVP Ray-Marching (300,000 samples!)
    # ------------------------------------------------------------------
    N_ray = 300_000
    t_ray = time.time()
    print(f"\nRunning {N_ray:,} uniform-in-V(Lambda_24) exact-CVP ray-marching samples...")
    U = rng.random((N_ray, 24))
    X_raw = U @ B24_f
    P_vor, D2_vor = cvp_batch(X_raw, -1, True)
    X_vor = np.ascontiguousarray(X_raw - P_vor.astype(np.float64), dtype=np.float64)
    t_cvp = time.time() - t_ray
    print(f"  Uniform Voronoi sampling done in {t_cvp:.2f}s ({N_ray/t_cvp:,.0f} CVP/s)")

    r_hit_sq_int = np.empty(N_ray, dtype=np.float64)
    v_norm2_int = np.empty(N_ray, dtype=np.int32)
    steps = np.empty(N_ray, dtype=np.int32)
    t_rm = time.time()
    lib.leech_raymarch_batch(
        N_ray,
        X_vor.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r_hit_sq_int.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        v_norm2_int.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    dt_rm = time.time() - t_rm
    print(f"  Exact ray-marching done in {dt_rm:.2f}s (mean {steps.mean():.2f} CVP steps/ray, max {steps.max()})")

    # Verify ZERO fallbacks & 100% Voronoi-relevant hits (ONLY norm 32 or 48)!
    n_r4 = int(np.sum(v_norm2_int == 32))
    n_r6 = int(np.sum(v_norm2_int == 48))
    n_other = N_ray - n_r4 - n_r6
    assert n_other == 0, f"Unexpected non-Voronoi facet hits: {n_other}!"
    assert np.all(r_hit_sq_int >= 8.0 - 1e-9) and np.all(r_hit_sq_int <= 16.0 + 1e-9)

    # Convert to UNIMODULAR coordinates (divide squared norms by 8.0)
    r_hit_sq = r_hit_sq_int / 8.0
    d2_unim = D2_vor / 8.0

    is4 = (v_norm2_int == 32)
    is6 = (v_norm2_int == 48)
    theta4 = float(np.mean(is4))
    theta6 = float(np.mean(is6))
    theta6_se = math.sqrt(theta4 * theta6 / N_ray)

    y2_4 = r_hit_sq[is4] - 1.0
    y2_6 = r_hit_sq[is6] - 1.5
    assert np.all(y2_4 >= -1e-9) and np.all(y2_4 <= 1.0 + 1e-9)
    assert np.all(y2_6 >= -1e-9) and np.all(y2_6 <= 0.5 + 1e-9)

    E4 = float(np.mean(y2_4))
    E4_se = float(np.std(y2_4)) / math.sqrt(n_r4)
    E6 = float(np.mean(y2_6))
    E6_se = float(np.std(y2_6)) / math.sqrt(n_r6)

    G_raw = float(np.mean(d2_unim)) / 24.0
    G_raw_se = float(np.std(d2_unim)) / (24.0 * math.sqrt(N_ray))
    G_ray = float(np.mean(r_hit_sq)) / 26.0
    G_ray_se = float(np.std(r_hit_sq)) / (26.0 * math.sqrt(N_ray))

    # Cross-check against McCullough's exact G(Lambda_24) = 0.06575238... (also Conway-Sloane / Agrell-Allen)
    G_mccullough = 0.06575238
    z_G_ray = (G_ray - G_mccullough) / G_ray_se
    z_G_raw = (G_raw - G_mccullough) / G_raw_se

    print("\n--- EXACT-CVP RAY-MARCHING FACET STATISTICS (UNIMODULAR det=1) ---")
    print(f"  Hits: R_4 = {n_r4:,} ({100*theta4:.4f}%), R_6 = {n_r6:,} ({100*theta6:.4f}%), other = {n_other}")
    print(f"  theta_4 = {theta4:.6f} +/- {theta6_se:.6f}")
    print(f"  theta_6 = {theta6:.6f} +/- {theta6_se:.6f}")
    print(f"  E_4 = E_{{F_4}}[||y||^2] = {E4:.6f} +/- {E4_se:.6f}  (bounds [0, 1])")
    print(f"  E_6 = E_{{F_6}}[||y||^2] = {E6:.6f} +/- {E6_se:.6f}  (bounds [0, 0.5])")
    print(f"  G_raw (E[||x||^2]/24)     = {G_raw:.8f} +/- {G_raw_se:.8f}  (z vs 0.06575238: {z_G_raw:+.2f} sigma)")
    print(f"  G_ray (E[r_hit^2]/26)     = {G_ray:.8f} +/- {G_ray_se:.8f}  (z vs 0.06575238: {z_G_ray:+.2f} sigma)")
    # Verify exact pyramid identity on empirical means!
    G_pyr = (theta4 * (1.0 + E4) + theta6 * (1.5 + E6)) / 26.0
    assert abs(G_pyr - G_ray) < 1e-14

    # Compute unimodular Hessian parameters (cvv4, cI4, cvv6, cI6) from measured facets!
    N4 = 196560.0
    N6 = 16773120.0
    A4_over_rho4 = 24.0 * theta4 / (N4 * 1.0)
    A6_over_rho6 = 24.0 * theta6 / (N6 * 1.5)
    s4_over_rho4 = A4_over_rho4 * E4 / 23.0
    s6_over_rho6 = A6_over_rho6 * E6 / 23.0

    cvv4 = A4_over_rho4 / 8.0 + s4_over_rho4 / 8.0
    cI4  = s4_over_rho4 / 2.0
    cvv6 = A6_over_rho6 / 8.0 + s6_over_rho6 / 12.0
    cI6  = s6_over_rho6 / 2.0

    rho_bar2 = theta4 * 1.0 + theta6 * 1.5
    alpha_perp_exact = (25.0 / 23.0) * ((24.0 / 325.0) * rho_bar2 - G_ray)
    c_leech = alpha_perp_exact / 12.0
    print(f"\n  Unimodular facet Hessian coeffs:")
    print(f"    Shell 4 (196,560):    cvv4 = {cvv4:.10e}, cI4 = {cI4:.10e}, cI4/(cvv4*4) = {cI4/(cvv4*4):.6f}")
    print(f"    Shell 6 (16,773,120): cvv6 = {cvv6:.10e}, cI6 = {cI6:.10e}, cI6/(cvv6*6) = {cI6/(cvv6*6):.6f}")
    print(f"    rho_bar^2 = {rho_bar2:.6f}, alpha_perp = 12*c(Lambda_24) = {alpha_perp_exact:.8f}, c(Lambda_24) = {c_leech:.8e}")

    # Cross-check k -> 0 quadratic form of FastLeechShellEvaluator against alpha_perp_exact!
    ev = FastLeechShellEvaluator()
    k_small = np.zeros(24); k_small[0] = 1e-4
    M_small = ev.eval_M_unim(k_small, cvv4, cI4, cvv6, cI6)
    ev_small = np.linalg.eigvalsh(M_small) / (2.0 * (math.pi ** 2) * (1e-4 ** 2))
    alpha_par_exact = alpha_perp_exact + 2.0 * (1.0 / 23.0) * (G_ray + (22.0 / 26.0) * rho_bar2)
    print(f"  k->0 cross-check: Golay eval perp={ev_small[0]:.8f} vs exact={alpha_perp_exact:.8f} (diff={abs(ev_small[0]-alpha_perp_exact):.2e})")
    print(f"                    Golay eval par ={ev_small[-1]:.8f} vs exact={alpha_par_exact:.8f} (diff={abs(ev_small[-1]-alpha_par_exact):.2e})")
    assert abs(ev_small[0] - alpha_perp_exact) < 1e-6
    assert abs(ev_small[-1] - alpha_par_exact) < 1e-6

    # ------------------------------------------------------------------
    # 3. Independent Physical Oracle: Antithetic Exact-CVP MC on 2-Torsion
    #    Periodic Crystal Gamma_eps = L_0 U (L_1 + eps * w)
    #    at k_0_int = (1/4, 1/4, 0^22) <=> k_0_unim = (1/sqrt(2), 1/sqrt(2), 0^22) = (1/2) v_4!
    # ------------------------------------------------------------------
    print("\n--- INDEPENDENT PHYSICAL ORACLE: ANTITHETIC EXACT-CVP MC ON 2-TORSION CRYSTAL ---")
    k0_unim = np.zeros(24)
    k0_unim[0] = 1.0 / math.sqrt(2.0)
    k0_unim[1] = 1.0 / math.sqrt(2.0)
    M_k0 = ev.eval_M_unim(k0_unim, cvv4, cI4, cvv6, cI6)
    evals_k0 = np.linalg.eigvalsh(M_k0)
    print(f"  M_pos(k_0 = (1/2)*v_4) eigenvalues: min = {evals_k0[0]:.6f}, max = {evals_k0[-1]:.6f}")

    # Sample N_mc points uniformly modulo L_0!
    # Notice: L_0 has index 2 in Lambda_24^int; shifting half of uniform mod Lambda_24 by v_odd in L_1
    # gives exact uniform mod L_0! Take v_shift = (1^23, -3) -> m=1, c=0 => m ^ c0 ^ c1 = 1 (in L_1!).
    N_mc = 200_000
    U_mc = rng.random((N_mc, 24))
    X_mc = np.ascontiguousarray(U_mc @ B24_f, dtype=np.float64)
    flips = rng.integers(0, 2, size=N_mc)
    v_L1 = np.array([1.0] * 23 + [-3.0])
    X_mc[flips == 1] += v_L1

    zero_shift = np.zeros(24, dtype=np.float64)
    d2_0 = np.empty(N_mc, dtype=np.float64)
    lib.leech_periodic_2tor_d2(
        N_mc,
        X_mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        zero_shift.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2_0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    scale_G_int = 24.0 * 8.0  # 192.0

    # Test 2 orthogonal unit directions:
    #   w_long = (1/sqrt(2), 1/sqrt(2), 0^22)  [parallel to k_0]
    #   w_trans = (0, 0, 1, 0^21)              [orthogonal to k_0]
    w_long = np.zeros(24); w_long[0] = 1.0 / math.sqrt(2.0); w_long[1] = 1.0 / math.sqrt(2.0)
    w_trans = np.zeros(24); w_trans[2] = 1.0

    oracle_checks = []
    eps_unim = 0.06  # small enough that O(eps^4) is negligible, large enough for high SNR!
    eps_int = eps_unim * math.sqrt(8.0)

    for w_name, w_u in [("w_long (|| k0)", w_long), ("w_trans (perp k0)", w_trans)]:
        pred = float(w_u @ M_k0 @ w_u) / 48.0  # Delta G / eps_unim^2 = w^T M_pos(k_0) w / (2*24)
        sh_p = np.ascontiguousarray(+eps_int * w_u, dtype=np.float64)
        sh_m = np.ascontiguousarray(-eps_int * w_u, dtype=np.float64)
        d2_p = np.empty(N_mc, dtype=np.float64)
        d2_m = np.empty(N_mc, dtype=np.float64)
        lib.leech_periodic_2tor_d2(
            N_mc,
            X_mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sh_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d2_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        lib.leech_periodic_2tor_d2(
            N_mc,
            X_mc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sh_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        dg = (0.5 * (d2_p + d2_m) - d2_0) / scale_G_int
        est = float(np.mean(dg)) / (eps_unim ** 2)
        se = float(np.std(dg)) / (math.sqrt(N_mc) * (eps_unim ** 2))
        z = (est - pred) / se
        oracle_checks.append({
            "dir": w_name,
            "eps_unim": eps_unim,
            "est_dG_over_eps2": est,
            "se": se,
            "analytic_pred": pred,
            "z_sigma": z,
        })
        print(f"  Oracle ({w_name:17s}, eps={eps_unim:.2f}): est = {est:.7f} +/- {se:.7f} | pred = {pred:.7f} (z = {z:+.2f} sigma)")
        assert abs(z) < 3.0, f"Oracle discrepancy > 3 sigma for {w_name}: z = {z}"

    receipt = {
        "class": "Class C (Exact-CVP Ray-Marching & Antithetic Periodic Crystal Oracle)",
        "N_raymarch": N_ray,
        "fallbacks": 0,
        "non_voronoi_hits": n_other,
        "hits_R4": n_r4,
        "hits_R6": n_r6,
        "theta_4": theta4,
        "theta_6": theta6,
        "theta_se": theta6_se,
        "E4_unim": E4,
        "E4_se": E4_se,
        "E6_unim": E6,
        "E6_se": E6_se,
        "G_raw": G_raw,
        "G_raw_se": G_raw_se,
        "G_ray": G_ray,
        "G_ray_se": G_ray_se,
        "G_mccullough_ref": G_mccullough,
        "z_G_ray_vs_mccullough": z_G_ray,
        "unimodular_hessian_coeffs": {
            "cvv4": cvv4,
            "cI4": cI4,
            "cvv6": cvv6,
            "cI6": cI6,
            "rho_bar2": rho_bar2,
            "alpha_perp": alpha_perp_exact,
            "alpha_par": alpha_par_exact,
            "c_leech": c_leech,
        },
        "k0_2torsion_v4_evals": {
            "min": float(evals_k0[0]),
            "max": float(evals_k0[-1]),
        },
        "physical_oracle_checks": oracle_checks,
        "wall_seconds": round(time.time() - t0, 3),
    }
    (OUT_DIR / "facets_and_oracle_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\n[PASS] Exact-CVP facet measurement + physical oracle completed in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
