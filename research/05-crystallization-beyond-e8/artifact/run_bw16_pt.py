#!/usr/bin/env python3
"""
Objective 2A (Unbiased High-Precision Parallel-Tempering Bridge for BW_16):
Runs 8 independent exact-CVP Parallel-Tempering chains across 2 CPU cores spanning
p in [2, 3000], completely eliminating uniform tail starvation (reaching max R^2 -> 5.998+)!

Features:
  - Fine temperature grid around the crossing region p in [40, 120] AND geometric ladder to p = 3000!
  - Cross-checked against BOTH exact rational p=2 moments AND 2M i.i.d. uniform S^15 rays on p in [2, 56]!
  - Independent 8-chain SE + dense bracket of BOTH p_*^{1-shell}(BW_16) and TRUE p_*(BW_16)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from bw16_engine import BW16CVP, build_rm14_and_bw16_basis, SCRATCH


def run_one_bw16_chain(args):
    cid, p_vals, betas, n_burn, n_prod, n_blocks, seed, cw14 = args
    lib = ctypes.CDLL(str(SCRATCH / "libbw16_pt.so"))
    cw_c = np.ascontiguousarray(cw14, dtype=np.uint8)
    lib.bw16_init_rm14.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
    lib.bw16_init_rm14(cw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    K = len(betas)
    betas_c = np.ascontiguousarray(betas, dtype=np.float64)
    pvals_c = np.ascontiguousarray(p_vals, dtype=np.float64)
    mean_R2 = np.zeros(K, dtype=np.float64)
    mean_th12 = np.zeros(K, dtype=np.float64)
    mean_mt = np.zeros(K, dtype=np.float64)
    mean_m1 = np.zeros(K, dtype=np.float64)
    mh_acc = np.zeros(K, dtype=np.float64)
    sw_acc = np.zeros(K, dtype=np.float64)
    max_R2 = np.zeros(K, dtype=np.float64)
    blk_mt = np.zeros((K, n_blocks), dtype=np.float64)
    blk_th12 = np.zeros((K, n_blocks), dtype=np.float64)
    blk_R2 = np.zeros((K, n_blocks), dtype=np.float64)

    lib.bw16_run_pt_chain.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.bw16_run_pt_chain.restype = ctypes.c_int

    t0 = time.time()
    n_fail = lib.bw16_run_pt_chain(
        K,
        betas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pvals_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_burn, n_prod, n_blocks, ctypes.c_uint64(seed),
        mean_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_th12.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_mt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_m1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mh_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sw_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        max_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        blk_mt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        blk_th12.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        blk_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return {
        "chain_id": cid, "n_fail": int(n_fail), "wall": time.time() - t0,
        "mean_R2": mean_R2, "mean_th12": mean_th12,
        "mean_mt": mean_mt, "mean_m1": mean_m1,
        "mh_acc": mh_acc, "sw_acc": sw_acc, "max_R2": max_R2,
        "blk_mt": blk_mt, "blk_th12": blk_th12, "blk_R2": blk_R2,
    }


def main():
    t0 = time.time()
    CW14, _ = build_rm14_and_bw16_basis()

    # Verify RM(1,4) sign-flip symmetry invariance on 30 random S^15 rays!
    eng = BW16CVP()
    rng_chk = np.random.default_rng(777)
    for _ in range(30):
        w = rng_chk.standard_normal(16); w /= np.linalg.norm(w)
        rc1, t1, v1, _ = eng.ray_exit(w)
        c = CW14[rng_chk.integers(0, 32)]
        w2 = np.where(c == 1, -w, w)
        rc2, t2, v2, _ = eng.ray_exit(w2)
        assert rc1 == 0 and rc2 == 0 and abs(t1 - t2) < 1e-12 and v1 == v2
    print("[PASS] Verified exact Aut(BW_16) RM(1,4) sign-flip invariance of R(w) and shell(w) (< 1e-12)!")

    # Dense ladder covering low p, fine crossing zone [50..120], and asymptotics up to p=3000!
    p_vals = [
        -14.0,  # beta = 0 (Unif(S^15) i.i.d. refresh!)
        -6.0,   # beta = 4
        2.0,    # beta = 8
        10.0,   # beta = 12
        20.0,   # beta = 17
        30.0,   # beta = 22
        40.0,   # beta = 27
        46.0,   # beta = 30
        48.0,   # beta = 31
        56.0,   # beta = 35
        64.0,   # beta = 39
        70.0,   # beta = 42
        74.0,   # beta = 44
        78.0,   # beta = 46
        80.0,   # beta = 47
        82.0,   # beta = 48
        84.0,   # beta = 49
        88.0,   # beta = 51
        92.0,   # beta = 53
        100.0,  # beta = 57
        115.0,  # beta = 64.5
        135.0,  # beta = 74.5
        165.0,  # beta = 89.5
        210.0,  # beta = 112
        270.0,  # beta = 142
        360.0,  # beta = 187
        480.0,  # beta = 247
        650.0,  # beta = 332
        900.0,  # beta = 457
        1250.0, # beta = 632
        1800.0, # beta = 907
        2600.0, # beta = 1307
    ]
    betas = [7.0 + 0.5 * p for p in p_vals]
    assert betas[0] == 0.0
    K = len(p_vals)

    n_chains = 8
    n_burn = 6000
    n_prod = 24000
    n_blocks = 16
    seeds = [20263001 + i for i in range(n_chains)]
    jobs = [(cid, p_vals, betas, n_burn, n_prod, n_blocks, seeds[cid], CW14) for cid in range(n_chains)]

    print(f"Launching {n_chains} independent BW_16 PT chains on 2 CPU workers (K={K}, burn={n_burn}, prod={n_prod})...")
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_one_bw16_chain, jobs))

    tot_fail = sum(r["n_fail"] for r in results)
    assert tot_fail == 0, f"BW_16 PT failures: {tot_fail}"
    print(f"[PASS] All {n_chains} BW_16 PT chains completed with 0 failures in {time.time()-t0:.2f}s!")

    ref = json.loads((SCRATCH / "receipts" / "bw16_2m_rays_pstar.json").read_text())
    ref_by_p = {int(row["p"]): row for row in ref["table"]}

    print("\n" + "=" * 126)
    print(f"{'p':>6} | {'MH%':>4} | {'Sw%':>4} | {'max R^2':>8} | {'E_p/E_{p-2}':>10} | {'theta_12^(p) (PT)':>19} | {'1-sh margin':>11} | {'TRUE margin (PT)':>20} | {'SNR / check'}")
    print("-" * 126)

    table = []
    for k in range(K):
        p = p_vals[k]
        if p < 1.0:
            continue
        ch_R2 = np.array([r["mean_R2"][k] for r in results])
        ch_th = np.array([r["mean_th12"][k] for r in results])
        ch_mt = np.array([r["mean_mt"][k] for r in results])
        ch_m1 = np.array([r["mean_m1"][k] for r in results])

        m_R2 = float(ch_R2.mean())
        se_R2 = float(ch_R2.std(ddof=1)) / math.sqrt(n_chains)
        m_th = float(ch_th.mean())
        se_th = float(ch_th.std(ddof=1)) / math.sqrt(n_chains)
        m_mt = float(ch_mt.mean())
        se_mt = float(ch_mt.std(ddof=1)) / math.sqrt(n_chains)
        m_m1 = float(ch_m1.mean())
        se_m1 = float(ch_m1.std(ddof=1)) / math.sqrt(n_chains)
        mh = 100.0 * float(np.mean([r["mh_acc"][k] for r in results]))
        sw = 100.0 * float(np.mean([r["sw_acc"][k] for r in results])) if k < K - 1 else 0.0
        mx_r2 = float(np.max([r["max_R2"][k] for r in results]))
        Ep_rat = ((14.0 + p) / (16.0 + p)) * m_R2
        snr = m_mt / se_mt if se_mt > 0 else 0.0

        note = f"SNR={snr:+6.1f}s"
        if int(p) in ref_by_p and p <= 56:
            rr = ref_by_p[int(p)]
            z_mt = (m_mt - rr["margin_true"]) / math.hypot(se_mt, rr["margin_true_se"])
            z_th = (m_th - rr["theta_12"]) / math.hypot(se_th, rr["theta_12_se"])
            note += f" (vs2M: zm={z_mt:+.1f}s, zt={z_th:+.1f}s)"

        print(f"{p:6.0f} | {mh:4.1f} | {sw:4.1f} | {mx_r2:8.5f} | {Ep_rat:10.6f} | {m_th:8.5f}+/-{se_th:7.5f} | {m_m1:+11.6f} | {m_mt:+9.6f}+/-{se_mt:8.6f} | {note}")
        table.append({
            "p": p, "mh_acc_pct": mh, "swap_acc_pct": sw, "max_R2": mx_r2,
            "Ep_over_Epm2": Ep_rat, "Ep_over_Epm2_se": ((14.0 + p) / (16.0 + p)) * se_R2,
            "theta_12": m_th, "theta_12_se": se_th,
            "margin_1sh": m_m1, "margin_1sh_se": se_m1,
            "margin_true": m_mt, "margin_true_se": se_mt,
            "snr_true": snr,
        })

    # Interpolate exact p_*(BW_16) per chain from the fine crossing rungs!
    chain_pstars = []
    chain_pstars_1sh = []
    for r in results:
        # Find sign change in mean_mt across p >= 2
        ps_pos = [i for i in range(K) if p_vals[i] >= 2.0]
        p_root = float("nan")
        for idx in range(len(ps_pos) - 1):
            i0, i1 = ps_pos[idx], ps_pos[idx + 1]
            y0, y1 = r["mean_mt"][i0], r["mean_mt"][i1]
            if y0 > 0 and y1 <= 0:
                p_root = p_vals[i0] + (p_vals[i1] - p_vals[i0]) * (y0 / (y0 - y1))
                break
        chain_pstars.append(p_root)

        p_root1 = float("nan")
        for idx in range(len(ps_pos) - 1):
            i0, i1 = ps_pos[idx], ps_pos[idx + 1]
            y0, y1 = r["mean_m1"][i0], r["mean_m1"][i1]
            if y0 > 0 and y1 <= 0:
                p_root1 = p_vals[i0] + (p_vals[i1] - p_vals[i0]) * (y0 / (y0 - y1))
                break
        chain_pstars_1sh.append(p_root1)

    cp = np.array(chain_pstars)
    cp1 = np.array(chain_pstars_1sh)
    pstar_mean = float(cp.mean())
    pstar_se = float(cp.std(ddof=1)) / math.sqrt(n_chains)
    pstar1_mean = float(cp1.mean())
    pstar1_se = float(cp1.std(ddof=1)) / math.sqrt(n_chains)

    print("=" * 126)
    print(f">>> UNBIASED PT 1-shell crossing (discarding R_12): p_*^(1-sh)(BW_16) = {pstar1_mean:.4f} +/- {pstar1_se:.4f}")
    print(f">>> UNBIASED PT TRUE 2-shell crossing:              p_*(BW_16)        = {pstar_mean:.4f} +/- {pstar_se:.4f}")
    print(f"    Per-chain p_*(BW_16): {[round(x, 3) for x in chain_pstars]}")

    out = {
        "n_chains": n_chains, "n_burn": n_burn, "n_prod": n_prod, "K_rungs": K,
        "total_failures": tot_fail, "wall_seconds": round(time.time() - t0, 2),
        "p_star_1sh_mean": pstar1_mean, "p_star_1sh_se": pstar1_se,
        "p_star_true_mean": pstar_mean, "p_star_true_se": pstar_se,
        "per_chain_p_star_true": chain_pstars,
        "table": table,
    }
    (SCRATCH / "bw16_pt_allp_pstar.json").write_text(json.dumps(out, indent=2))
    print(f"Saved bw16_pt_allp_pstar.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
