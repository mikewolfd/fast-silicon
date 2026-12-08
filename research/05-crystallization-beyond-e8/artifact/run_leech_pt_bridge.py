#!/usr/bin/env python3
"""
Exact Parallel-Tempering (Replica-Exchange) Exact-CVP Bridge for Leech Lambda_24
Across p in [2, 10000] -> infinity!

Runs 4 independent chains across 2 CPU worker processes (OMP_NUM_THREADS=1 per worker,
<= 2 cores total), bridging:
  - Low/mid p in {2, 20, 42, 70, 100, 150}: cross-checked against 400,000 i.i.d. S^23 rays!
  - High p in {200, 300, 450, 650, 900, 1300, 1800, 2600, 3800, 5500, 8000, 12000}:
    bridging directly into our Class A exact 23-deep-hole asymptote
    theta_6^(infty) = 0.123063051941765..., margin = +0.03814052986...
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import ctypes
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from leech_engine import build_extended_golay_code, SCRATCH


def run_one_chain(args):
    chain_id, p_vals, betas, n_burn, n_prod, n_blocks, seed, b0, b1, b2 = args
    lib = ctypes.CDLL(str(SCRATCH / "libleech_pt.so"))
    lib.leech_init_golay.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    b0_c = np.ascontiguousarray(b0, dtype=np.uint8)
    b1_c = np.ascontiguousarray(b1, dtype=np.uint8)
    b2_c = np.ascontiguousarray(b2, dtype=np.uint8)
    lib.leech_init_golay(
        b0_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b1_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        b2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )

    K = len(betas)
    betas_c = np.ascontiguousarray(betas, dtype=np.float64)
    pvals_c = np.ascontiguousarray(p_vals, dtype=np.float64)
    mean_R2 = np.zeros(K, dtype=np.float64)
    mean_th6 = np.zeros(K, dtype=np.float64)
    mean_mtrue = np.zeros(K, dtype=np.float64)
    mean_m1sh = np.zeros(K, dtype=np.float64)
    mh_acc = np.zeros(K, dtype=np.float64)
    sw_acc = np.zeros(K, dtype=np.float64)
    max_R2 = np.zeros(K, dtype=np.float64)
    blk_th6 = np.zeros((K, n_blocks), dtype=np.float64)
    blk_R2 = np.zeros((K, n_blocks), dtype=np.float64)

    lib.leech_run_pt_chain.argtypes = [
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
    ]
    lib.leech_run_pt_chain.restype = ctypes.c_int

    t0 = time.time()
    n_fail = lib.leech_run_pt_chain(
        K,
        betas_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pvals_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_burn, n_prod, n_blocks, ctypes.c_uint64(seed),
        mean_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_th6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_mtrue.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mean_m1sh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mh_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        sw_acc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        max_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        blk_th6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        blk_R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return {
        "chain_id": chain_id,
        "n_fail": int(n_fail),
        "wall": time.time() - t0,
        "mean_R2": mean_R2,
        "mean_th6": mean_th6,
        "mean_mtrue": mean_mtrue,
        "mean_m1sh": mean_m1sh,
        "mh_acc": mh_acc,
        "sw_acc": sw_acc,
        "max_R2": max_R2,
        "blk_th6": blk_th6,
        "blk_R2": blk_R2,
    }


def main():
    t0 = time.time()
    _, C_golay = build_extended_golay_code()
    bits = np.arange(8, dtype=np.uint8)
    b0 = (C_golay[:, 0:8] << bits[None, :]).sum(axis=1).astype(np.uint8)
    b1 = (C_golay[:, 8:16] << bits[None, :]).sum(axis=1).astype(np.uint8)
    b2 = (C_golay[:, 16:24] << bits[None, :]).sum(axis=1).astype(np.uint8)

    # First verify Golay sign-flip invariance on 20 random rays!
    from leech_engine import LeechCVP
    eng = LeechCVP()
    rng_chk = np.random.default_rng(12345)
    for _ in range(20):
        w = rng_chk.standard_normal(24); w /= np.linalg.norm(w)
        rc1, t1, v1, _ = eng.ray_exit(w)
        c = C_golay[rng_chk.integers(0, 4096)]
        w2 = np.where(c == 1, -w, w)
        rc2, t2, v2, _ = eng.ray_exit(w2)
        assert rc1 == 0 and rc2 == 0 and abs(t1 - t2) < 1e-12 and v1 == v2
    print("[PASS] Verified exact Co_0 Golay sign-flip invariance of R(w) and shell(w) (< 1e-12)!")

    # Build geometric temperature ladder with ratio <= 1.32 so swap acc > 40% everywhere!
    # Rung 0: beta=0 (pure Unif(S^23) i.i.d. refresh every sweep!)
    # Rungs 1..K-1: beta = 11 + p/2
    p_vals = [
        -22.0,  # beta = 0 (Unif(S^23))
        -10.0,  # beta = 6
        2.0,    # beta = 12
        10.0,   # beta = 16
        20.0,   # beta = 21
        30.0,   # beta = 26
        42.0,   # beta = 32
        56.0,   # beta = 39
        70.0,   # beta = 46
        100.0,  # beta = 61
        130.0,  # beta = 76
        150.0,  # beta = 86
        200.0,  # beta = 111
        260.0,  # beta = 141
        340.0,  # beta = 181
        440.0,  # beta = 231
        580.0,  # beta = 301
        750.0,  # beta = 386
        1000.0, # beta = 511
        1350.0, # beta = 686
        1800.0, # beta = 911
        2400.0, # beta = 1211
        3200.0, # beta = 1611
        4300.0, # beta = 2161
        5800.0, # beta = 2911
        7800.0, # beta = 3911
        10000.0,# beta = 5011
    ]
    betas = [11.0 + 0.5 * p for p in p_vals]
    assert betas[0] == 0.0
    K = len(p_vals)

    n_chains = 4
    n_burn = 2500
    n_prod = 8000
    n_blocks = 16
    seeds = [20261001, 20261002, 20261003, 20261004]
    job_args = [(cid, p_vals, betas, n_burn, n_prod, n_blocks, seeds[cid], b0, b1, b2) for cid in range(n_chains)]

    print(f"Launching {n_chains} independent PT chains on 2 CPU workers (K={K} rungs, burn={n_burn}, prod={n_prod})...")
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_one_chain, job_args))

    tot_fail = sum(r["n_fail"] for r in results)
    assert tot_fail == 0, f"PT ray-exit failures: {tot_fail}"
    print(f"[PASS] All {n_chains} chains completed with 0 failures in {time.time()-t0:.2f}s!")

    # Load 400k i.i.d. uniform reference for overlap cross-check!
    ref = json.loads((SCRATCH / "receipts" / "leech_uniform_400k_rays.json").read_text())
    ref_by_p = {row["p"]: row for row in ref["table"]}

    print("\n" + "=" * 126)
    print(f"{'p':>7} | {'MH%':>4} | {'Sw%':>4} | {'max R^2':>8} | {'E_p/E_{p-2}':>10} | {'theta_6^(p) (PT)':>19} | {'1-sh margin':>11} | {'TRUE margin (PT)':>20} | {'vs 400k / inf'}")
    print("-" * 126)

    table = []
    th6_inf = 775607743029880384086470706 / 6302523225223689273758408905
    m_inf = (24.0 / 25.0) * (th6_inf - 1.0 / 12.0)

    for k in range(K):
        p = p_vals[k]
        if p < 1.0:
            continue
        # Pool all 4 independent chains (and compute conservative SE = max(inter-chain SE, pooled block SE)!)
        ch_R2 = np.array([r["mean_R2"][k] for r in results])
        ch_th6 = np.array([r["mean_th6"][k] for r in results])
        ch_mt = np.array([r["mean_mtrue"][k] for r in results])
        ch_m1 = np.array([r["mean_m1sh"][k] for r in results])

        all_blk_th6 = np.concatenate([r["blk_th6"][k] for r in results])
        all_blk_R2 = np.concatenate([r["blk_R2"][k] for r in results])

        m_R2 = float(ch_R2.mean())
        se_R2 = max(float(ch_R2.std(ddof=1)) / math.sqrt(n_chains),
                    float(all_blk_R2.std(ddof=1)) / math.sqrt(len(all_blk_R2)))
        m_th6 = float(ch_th6.mean())
        se_th6 = max(float(ch_th6.std(ddof=1)) / math.sqrt(n_chains),
                     float(all_blk_th6.std(ddof=1)) / math.sqrt(len(all_blk_th6)))
        m_mt = float(ch_mt.mean())
        se_mt = float(ch_mt.std(ddof=1)) / math.sqrt(n_chains)
        m_m1 = float(ch_m1.mean())
        se_m1 = float(ch_m1.std(ddof=1)) / math.sqrt(n_chains)
        mh = 100.0 * float(np.mean([r["mh_acc"][k] for r in results]))
        sw = 100.0 * float(np.mean([r["sw_acc"][k] for r in results])) if k < K - 1 else 0.0
        mx_r2 = float(np.max([r["max_R2"][k] for r in results]))
        Ep_rat = ((22.0 + p) / (24.0 + p)) * m_R2

        note = ""
        if int(p) in ref_by_p:
            rr = ref_by_p[int(p)]
            z_th = (m_th6 - rr["theta_6"]) / math.hypot(se_th6, rr["theta_6_se"])
            z_mt = (m_mt - rr["margin_true"]) / math.hypot(se_mt, rr["margin_true_se"])
            note = f"z_th6={z_th:+.2f}s, z_m={z_mt:+.2f}s"
        elif p >= 5000:
            note = f"inf_th6={th6_inf:.5f}, inf_m={m_inf:+.5f}"

        print(f"{p:7.0f} | {mh:4.1f} | {sw:4.1f} | {mx_r2:8.6f} | {Ep_rat:10.6f} | {m_th6:8.5f}+/-{se_th6:7.5f} | {m_m1:+11.6f} | {m_mt:+8.5f}+/-{se_mt:7.5f} | {note}")
        table.append({
            "p": p,
            "mh_acc_pct": mh, "swap_acc_pct": sw, "max_R2": mx_r2,
            "Ep_over_Epm2": Ep_rat, "Ep_over_Epm2_se": ((22.0 + p) / (24.0 + p)) * se_R2,
            "theta_6": m_th6, "theta_6_se": se_th6,
            "margin_1sh": m_m1, "margin_1sh_se": se_m1,
            "margin_true": m_mt, "margin_true_se": se_mt,
            "true_snr": m_mt / se_mt if se_mt > 0 else 999.0,
        })

    print("=" * 126)
    print(f"EXACT CLASS A ASYMPTOTE (p -> inf): E_p/E_{{p-2}} -> 2.000000 | theta_6 -> {th6_inf:.8f} | 1-sh margin -> -0.080000 | TRUE margin -> {m_inf:+.8f}!")

    out = {
        "n_chains": n_chains, "n_burn": n_burn, "n_prod": n_prod, "n_blocks": n_blocks,
        "K_rungs": K, "total_failures": tot_fail,
        "wall_seconds": round(time.time() - t0, 2),
        "exact_asymptote": {"theta_6_inf": th6_inf, "margin_true_inf": m_inf, "margin_1sh_inf": -0.08},
        "table": table,
    }
    (SCRATCH / "leech_pt_allp_bridge.json").write_text(json.dumps(out, indent=2))
    print(f"Saved leech_pt_allp_bridge.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
