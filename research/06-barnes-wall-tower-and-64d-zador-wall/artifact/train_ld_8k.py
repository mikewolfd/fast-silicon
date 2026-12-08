#!/usr/bin/env python3
"""
Standalone Reproducible Generator for sigma_ld_8k.npy (N_train = 8,000, seed = 2026120901).
Also documents compilation of libcvp64_ref.so from cvp64_zador_escape2.c:
  cc -O3 -march=native -shared -fPIC cvp64_zador_escape2.c -o libcvp64_ref.so -lm
"""
import multiprocessing as mp_proc
import os
from pathlib import Path
import sys
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import test_oracle_parity as top
import screen_part_a as spa

if __name__ == "__main__":
    N_TRAIN = 8000
    N_WORKERS = 6
    SEED = 2026120901
    rng = np.random.default_rng(SEED)
    X_tr = rng.uniform(0.0, 8.0, size=(N_TRAIN, 64))
    spa._get_reflib()
    t0 = time.time()
    with mp_proc.Pool(N_WORKERS) as pool:
        outs = pool.map(spa._worker_ld_ref, np.array_split(X_tr, N_WORKERS))
    dt = time.time() - t0
    d2 = np.concatenate([o[0] for o in outs])
    V = np.concatenate([o[1] for o in outs])
    for i in range(100):
        assert top.in_ld(V[i])
    E = X_tr - V
    Sigma = (E.T @ E) / N_TRAIN
    np.save(SCRATCH / "sigma_ld_8k.npy", Sigma)
    G = d2 / spa.SCALE_LD
    print(f"Saved sigma_ld_8k.npy (N={N_TRAIN}, seed={SEED}, {dt:.1f}s): G={G.mean():.7f} +- {G.std(ddof=1)/np.sqrt(N_TRAIN):.7f}")
