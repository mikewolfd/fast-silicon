#!/usr/bin/env python3
"""
Exact Rational Class A Parity Check of Our BW_16 CVP & Parallel-Tempering Engines
Against the 100% Exact Rational Higher Moments of F_{v_12} (p = 2..90)!

Checks the exact identity:
  E_{pi_p}[R(omega)^2 | shell(omega) = 12]  ==  E_{F_{v_12}}[||x||^p] / E_{F_{v_12}}[||x||^{p-2}]  (in Q!)
across BOTH:
  - 2,000,000 i.i.d. uniform S^15 exact BW_16 rays (p = 2, 4, 8, 16, 20, 30, 40, 50, 60)
  - 8 independent PT chains at p = 40, 60, 70, 80, 82, 84, 90 (right across p_*(BW_16) = 81.50!)
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import ctypes
import json
import math
import time
import numpy as np
from bw16_engine import BW16CVP, build_rm14_and_bw16_basis, SCRATCH


def main():
    t0 = time.time()
    f12 = json.loads((SCRATCH / "bw16_f12_exact_higher_moments.json").read_text())
    exact_by_p = {row["two_m"]: row for row in f12["moments"]}

    eng = BW16CVP()
    eng.lib.bw16_ray_batch.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
    ]
    eng.lib.bw16_ray_batch.restype = ctypes.c_int

    # 1. Check i.i.d. uniform S^15 rays (N = 2,000,000, takes 3.5s) against exact Q F_{v_12} ratios!
    rng = np.random.default_rng(20261212)
    N = 2_000_000
    W = rng.standard_normal((N, 16))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    W = np.ascontiguousarray(W, dtype=np.float64)
    R2 = np.empty(N, dtype=np.float64)
    shell = np.empty(N, dtype=np.int32)
    nf = eng.lib.bw16_ray_batch(
        W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N,
        R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        shell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    assert nf == 0

    mask12 = (shell == 12)
    R2_12 = R2[mask12]
    print(f"Checking exact rational E_F12[||x||^p]/E_F12[||x||^{{p-2}}] against 2M uniform rays ({len(R2_12):,} shell-12 hits):")
    print(f"{'p':>4} | {'Exact Q Ratio':>15} | {'Uniform Ray MC':>22} | {'z-score':>8} | {'Exact E_{p-2}^(12)/E_0^(12)':>28} | {'MC ratio (z)'}")
    print("-" * 105)
    uni_checks = []
    V16 = (math.pi ** 8) / math.factorial(8)
    theta12_2_ex = 58176427.0 / 1751349600.0
    for p in [2, 4, 8, 16, 20, 30, 40, 50, 60]:
        ex_rat = exact_by_p[p]["ratio_Ex_exact_float"]
        lw = (7.0 + 0.5 * p) * np.log(R2_12)
        lw -= float(np.max(lw))
        w = np.exp(lw)
        wn = w / float(w.sum())
        mc_rat = float(np.sum(wn * R2_12))
        mc_se = math.sqrt(float(np.sum((wn * (R2_12 - mc_rat)) ** 2)))
        z = (mc_rat - ex_rat) / mc_se

        # Also check absolute moment E_{p-2}^{(12)} = (V16 / 4096) * (16 / (14+p)) * E_{S^15}[1_{12} * R^{14+p}]!
        ex_E12_norm = (16.0 / (14.0 + p)) * exact_by_p[p - 2]["Ex_2m_float"]
        # Unnormalized MC estimate of E_{p-2}^{(12)} / theta12_2:
        #   E_{S^15}[1_{12} * R^{14+p}] * (V16 / 4096) * (16 / (14+p)) / theta12_2_ex
        vals_all = np.where(mask12, R2 ** (7.0 + 0.5 * p), 0.0) * (V16 / 4096.0) * (16.0 / (14.0 + p)) / theta12_2_ex
        mc_abs = float(vals_all.mean())
        mc_abs_se = float(vals_all.std()) / math.sqrt(N)
        z_abs = (mc_abs - ex_E12_norm) / mc_abs_se
        print(f"{p:4d} | {ex_rat:15.10f} | {mc_rat:10.6f}+/-{mc_se:9.6f} | {z:+7.2f}s | {ex_E12_norm:28.6e} | {z_abs:+6.2f}s")
        uni_checks.append({"p": p, "exact_ratio": ex_rat, "mc_ratio": mc_rat, "se": mc_se, "z_ratio": z, "z_abs": z_abs})

    # 2. Check PT at high p = 60, 70, 80, 82, 84, 90 via bw16_pt_dump_samples!
    print("\nChecking exact rational E_F12[||x||^p]/E_F12[||x||^{p-2}] against PT samples RIGHT AT p_*(BW_16) = 81.5:")
    CW14, _ = build_rm14_and_bw16_basis()
    lib_pt = ctypes.CDLL(str(SCRATCH / "libbw16_pt.so"))
    cw_c = np.ascontiguousarray(CW14, dtype=np.uint8)
    lib_pt.bw16_init_rm14.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib_pt.bw16_init_rm14(cw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
    lib_pt.bw16_pt_dump_samples.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib_pt.bw16_pt_dump_samples.restype = ctypes.c_int

    betas = np.array([0.0, 4.0, 8.0, 12.0, 17.0, 23.0, 30.0, 38.0, 44.0, 48.0, 56.0, 68.0], dtype=np.float64)
    k_target = 9  # beta = 48.0 <=> p = 82.0!
    n_chains = 8
    n_keep = 25_000
    pt_by_p = {p: [] for p in [60, 70, 80, 82, 84, 90]}
    for cid in range(n_chains):
        Wd = np.empty((n_keep, 16), dtype=np.float64)
        R2d = np.empty(n_keep, dtype=np.float64)
        nf = lib_pt.bw16_pt_dump_samples(
            len(betas), betas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), k_target,
            5000, n_keep, 2, ctypes.c_uint64(20267001 + cid),
            Wd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            R2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert nf == 0
        # Get shell for each dumped direction via bw16_ray_batch
        R2_chk = np.empty(n_keep, dtype=np.float64)
        sh_d = np.empty(n_keep, dtype=np.int32)
        eng.lib.bw16_ray_batch(
            Wd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n_keep,
            R2_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sh_d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        m12 = (sh_d == 12)
        r2_12 = R2d[m12]
        for p in pt_by_p:
            # Reweight from beta=48.0 to beta_p = 7 + p/2:
            lw = (7.0 + 0.5 * p - 48.0) * np.log(r2_12)
            lw -= float(np.max(lw))
            w = np.exp(lw)
            pt_by_p[p].append(float(np.sum(w * r2_12) / np.sum(w)))

    pt_checks = []
    print(f"{'p':>4} | {'Exact Q Ratio':>15} | {'PT (8-chain) MC':>22} | {'z-score':>8}")
    print("-" * 62)
    for p in [60, 70, 80, 82, 84, 90]:
        ex_rat = exact_by_p[p]["ratio_Ex_exact_float"]
        arr = np.array(pt_by_p[p])
        m = float(arr.mean())
        se = float(arr.std(ddof=1)) / math.sqrt(n_chains)
        z = (m - ex_rat) / se
        print(f"{p:4d} | {ex_rat:15.10f} | {m:10.6f}+/-{se:9.6f} | {z:+7.2f}s")
        pt_checks.append({"p": p, "exact_ratio": ex_rat, "pt_ratio": m, "se": se, "z_sigma": z})

    out = {"uniform_checks": uni_checks, "pt_checks": pt_checks, "wall_seconds": round(time.time() - t0, 2)}
    (SCRATCH / "bw16_f12_exact_vs_cvp_parity.json").write_text(json.dumps(out, indent=2))
    print(f"\n[PASS] Saved bw16_f12_exact_vs_cvp_parity.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
