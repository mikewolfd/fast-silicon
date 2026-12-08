#!/usr/bin/env python3
"""
Ultra-High-Precision Focused Parallel-Tempering Bracket of p_*(BW_16)
(16 independent exact-CVP chains across 2 CPU cores, fine 0.5-spaced grid on [78, 85]!).
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from bw16_engine import build_rm14_and_bw16_basis, SCRATCH
from run_bw16_pt import run_one_bw16_chain


def main():
    t0 = time.time()
    CW14, _ = build_rm14_and_bw16_basis()

    # Bridge cleanly from beta=0 (Unif(S^15)) up to dense crossing grid [78..85] + tail anchor!
    p_vals = [
        -14.0,  # beta = 0 (Unif(S^15) i.i.d. refresh!)
        -4.0,   # beta = 5
        6.0,    # beta = 10
        18.0,   # beta = 16
        32.0,   # beta = 23
        48.0,   # beta = 31
        64.0,   # beta = 39
        74.0,   # beta = 44
        78.0,   # beta = 46
        79.5,   # beta = 46.75
        80.5,   # beta = 47.25
        81.0,   # beta = 47.5
        81.5,   # beta = 47.75
        82.0,   # beta = 48.0
        82.5,   # beta = 48.25
        83.5,   # beta = 48.75
        85.0,   # beta = 49.5
        90.0,   # beta = 52.0
        105.0,  # beta = 59.5
        125.0,  # beta = 69.5
    ]
    betas = [7.0 + 0.5 * p for p in p_vals]
    K = len(p_vals)

    n_chains = 16
    n_burn = 6000
    n_prod = 28000
    n_blocks = 16
    seeds = [20268001 + i for i in range(n_chains)]
    jobs = [(cid, p_vals, betas, n_burn, n_prod, n_blocks, seeds[cid], CW14) for cid in range(n_chains)]

    print(f"Launching {n_chains} independent focused BW_16 PT chains on 2 CPU cores (K={K}, burn={n_burn}, prod={n_prod})...")
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(run_one_bw16_chain, jobs))

    tot_fail = sum(r["n_fail"] for r in results)
    assert tot_fail == 0
    print(f"[PASS] All {n_chains} focused chains finished with 0 failures in {time.time()-t0:.2f}s!")

    print("\n" + "=" * 108)
    print(f"{'p':>6} | {'MH%':>4} | {'Sw%':>4} | {'E_p/E_{p-2}':>10} | {'theta_12^(p)':>18} | {'TRUE margin':>22} | {'SNR':>7}")
    print("-" * 108)
    rows = []
    for k in range(K):
        p = p_vals[k]
        if p < 70.0 or p > 95.0:
            continue
        ch_R2 = np.array([r["mean_R2"][k] for r in results])
        ch_th = np.array([r["mean_th12"][k] for r in results])
        ch_mt = np.array([r["mean_mt"][k] for r in results])
        m_R2 = float(ch_R2.mean())
        m_th = float(ch_th.mean()); se_th = float(ch_th.std(ddof=1)) / math.sqrt(n_chains)
        m_mt = float(ch_mt.mean()); se_mt = float(ch_mt.std(ddof=1)) / math.sqrt(n_chains)
        mh = 100.0 * float(np.mean([r["mh_acc"][k] for r in results]))
        sw = 100.0 * float(np.mean([r["sw_acc"][k] for r in results])) if k < K - 1 else 0.0
        Ep_rat = ((14.0 + p) / (16.0 + p)) * m_R2
        snr = m_mt / se_mt
        print(f"{p:6.1f} | {mh:4.1f} | {sw:4.1f} | {Ep_rat:10.6f} | {m_th:8.5f}+/-{se_th:7.5f} | {m_mt:+9.6f}+/-{se_mt:8.6f} | {snr:+6.1f}s")
        rows.append({
            "p": p, "Ep_over_Epm2": Ep_rat,
            "theta_12": m_th, "theta_12_se": se_th,
            "margin_true": m_mt, "margin_true_se": se_mt, "snr": snr,
        })

    # Per-chain root via weighted linear regression of margin_true(p) on the tight linear window [79.5, 83.5]!
    win_ks = [k for k in range(K) if 79.0 <= p_vals[k] <= 84.0]
    p_win = np.array([p_vals[k] for k in win_ks])
    chain_roots = []
    for r in results:
        y_win = np.array([r["mean_mt"][k] for k in win_ks])
        # Linear fit y = a + b*(p - 81.5)
        x = p_win - 81.5
        b, a = np.polyfit(x, y_win, 1)
        root = 81.5 - a / b
        chain_roots.append(float(root))
    cr = np.array(chain_roots)
    mean_pstar = float(cr.mean())
    se_pstar = float(cr.std(ddof=1)) / math.sqrt(n_chains)

    print("=" * 108)
    print(f">>> ULTRA-TIGHT 16-CHAIN p_*(BW_16) = {mean_pstar:.4f} +/- {se_pstar:.4f}  (95% CI: [{mean_pstar-1.96*se_pstar:.3f}, {mean_pstar+1.96*se_pstar:.3f}])")
    print(f"    Per-chain roots: {[round(x, 3) for x in chain_roots]}")

    out = {
        "n_chains": n_chains, "n_burn": n_burn, "n_prod": n_prod, "total_failures": tot_fail,
        "p_star_mean": mean_pstar, "p_star_se": se_pstar,
        "ci_95": [mean_pstar - 1.96 * se_pstar, mean_pstar + 1.96 * se_pstar],
        "per_chain_roots": chain_roots,
        "window_table": rows,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (SCRATCH / "bw16_pstar_tight_16chain.json").write_text(json.dumps(out, indent=2))
    print(f"Saved bw16_pstar_tight_16chain.json in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
