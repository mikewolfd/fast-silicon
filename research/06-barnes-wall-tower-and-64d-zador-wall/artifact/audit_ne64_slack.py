#!/usr/bin/env python3
"""Paired N=60 internal decoder-slack audit for Ne_64 (3 CPU cores, 0 GPU)."""
import json, math, os, sys, time
import multiprocessing as mp_proc
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_fs_5vd8 as r5


def main():
    swap_before = r5.get_swap_mb()
    r5.ensure_all_so()
    G_ne = r5.parse_ne64_gram()
    rng_ne = np.random.default_rng(2026120903)
    U_ne_60 = np.ascontiguousarray(rng_ne.uniform(0.0, 1.0, size=(2000, 64))[:60], dtype=np.float64)

    with mp_proc.Pool(3) as pool:
        Ga, Ua, Uinva, _ = r5.build_multibasis_parallel(pool, G_ne, 48, bkz_beta=44, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=2026)
        _, d2_base, _, _, _, dt0 = r5.run_variational_decode(pool, G_ne, Ga, Ua, Uinva, U_ne_60, 32, 0.85, 1200000, 0.82, 0.023, seed=4003)
        _, d2_deep1, _, _, _, dt1 = r5.run_variational_decode(pool, G_ne, Ga, Ua, Uinva, U_ne_60, 32, 0.85, 4000000, 0.70, 0.028, seed=4003)
        Ga2, Ua2, Uinva2, _ = r5.build_multibasis_parallel(pool, G_ne, 48, bkz_beta=44, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=9026)
        _, d2_deep2, _, _, _, dt2 = r5.run_variational_decode(pool, G_ne, Ga2, Ua2, Uinva2, U_ne_60, 32, 0.85, 4000000, 0.70, 0.028, seed=5003)

    sc = r5.SCALE_3MOD
    d2_best1 = np.minimum(d2_base, d2_deep1)
    d2_best2 = np.minimum(d2_best1, d2_deep2)
    diff1 = (d2_base - d2_best1) / sc
    diff2 = (d2_base - d2_best2) / sc
    swap_after = r5.get_swap_mb()

    out = {
        "N_paired": 60,
        "swap_delta_mb": round(swap_after - swap_before, 2),
        "base_G_UB": float(d2_base.mean() / sc),
        "base_sec": dt0,
        "deep48_G_UB": float(d2_best1.mean() / sc),
        "deep48_sec": dt1,
        "deep48_paired_drop": float(diff1.mean()),
        "deep48_paired_drop_se": float(diff1.std(ddof=1) / math.sqrt(60)),
        "deep48_improved_count": int(np.sum(diff1 > 1e-7)),
        "deep96_G_UB": float(d2_best2.mean() / sc),
        "deep96_sec": dt2,
        "deep96_paired_drop": float(diff2.mean()),
        "deep96_paired_drop_se": float(diff2.std(ddof=1) / math.sqrt(60)),
        "deep96_improved_count": int(np.sum(diff2 > 1e-7)),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
