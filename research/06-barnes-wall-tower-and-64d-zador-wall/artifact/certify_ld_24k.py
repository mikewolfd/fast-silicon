#!/usr/bin/env python3
"""
Track A1 Definitive High-N (N = 24,000 fresh independent CRN samples, 6 cores, 100%-exact C CVP):
Tests whether ANY diagonal, block-2x2 non-diagonal, cross-half non-diagonal, hybrid bent,
or full-dense Haar-orthogonal SL_64(R) strain breaks G_Zador(64) = 0.06252596 on L_D(eBCH_16, eBCH_51),
and measures L_D's exact first-order gradient (U-stat on N=24k + 8k = 32k) and second-order curvature!
"""
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.linalg import expm

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRATCH))
import test_oracle_parity as top
import screen_part_a as spa

SCALE_LD = spa.SCALE_LD
G_ZADOR_64 = spa.G_ZADOR_64

if __name__ == "__main__":
    N_WORKERS = 6
    N_CERT = 24000
    SEED = 2026121001

    _fmp4_rec = json.loads((SCRATCH / "receipts" / "fmp4_verify_stdlib_receipt.json").read_text())
    T_diag_R24 = np.array(_fmp4_rec["checks"]["ld_schur_and_r24_inertia"]["R24_T_diag"], dtype=np.int64)
    S_alg_diag = T_diag_R24.astype(np.float64) - T_diag_R24.mean()
    S_alg_diag *= math.sqrt(64.0 / np.sum(S_alg_diag ** 2))

    S_nonlin_diag = np.array([
        1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1) ^ ((x >> 5) & 1)) == 0 else -1.0
        for x in range(64)
    ])

    pair_std = np.arange(64, dtype=np.int32)
    pivs = list(top.EB16_P)
    nonpivs = [i for i in range(64) if i not in pivs]
    pair_piv = []
    for k in range(16): pair_piv.extend([pivs[k], nonpivs[k]])
    for k in range(16): pair_piv.extend([nonpivs[16 + 2 * k], nonpivs[16 + 2 * k + 1]])
    pair_piv = np.array(pair_piv, dtype=np.int32)

    S_blk_off_plot = np.zeros((32, 2, 2))
    for p in range(32): S_blk_off_plot[p, 0, 1] = S_blk_off_plot[p, 1, 0] = 1.0

    S_blk_off_piv = np.zeros((32, 2, 2))
    for p in range(16): S_blk_off_piv[p, 0, 1] = S_blk_off_piv[p, 1, 0] = math.sqrt(2.0)

    S_blk_hybrid = np.zeros((32, 2, 2))
    for p in range(32):
        sig = 1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1)) ^ ((p >> 4) & 1)) == 0 else -1.0
        S_blk_hybrid[p, 0, 0] = S_nonlin_diag[2 * p] / math.sqrt(2.0)
        S_blk_hybrid[p, 1, 1] = S_nonlin_diag[2 * p + 1] / math.sqrt(2.0)
        S_blk_hybrid[p, 0, 1] = S_blk_hybrid[p, 1, 0] = sig / math.sqrt(2.0)
    assert abs(np.sum(S_blk_hybrid ** 2) - 64.0) < 1e-11

    # Full dense Haar-orthogonal symmetric traceless S with ||S||_F^2 = 64 AND ||S||_op == 1.0!
    rng_h = np.random.default_rng(2026121099)
    Q_haar, _ = np.linalg.qr(rng_h.standard_normal((64, 64)))
    S_haar_dense = Q_haar @ np.diag([1.0] * 32 + [-1.0] * 32) @ Q_haar.T
    S_haar_dense = 0.5 * (S_haar_dense + S_haar_dense.T)
    assert abs(np.trace(S_haar_dense)) < 1e-11 and abs(np.sum(S_haar_dense ** 2) - 64.0) < 1e-11

    rng = np.random.default_rng(SEED)
    X_all = rng.uniform(0.0, 8.0, size=(N_CERT, 64))
    chunks = np.array_split(X_all, N_WORKERS)

    receipt = {
        "N_cert": N_CERT, "seed": SEED, "n_workers": N_WORKERS,
        "G_Zador_64": G_ZADOR_64, "directions": {},
    }

    spa._get_wlib()
    spa._get_reflib()
    with mp_proc.Pool(N_WORKERS) as pool:
        t0 = time.time()
        outs0 = pool.map(spa._worker_ld_ref, chunks)
        dt0 = time.time() - t0
        d2_0 = np.concatenate([o[0] for o in outs0])
        V_0 = np.concatenate([o[1] for o in outs0])
        for i in range(100): assert top.in_ld(V_0[i])
        V_0_chunks = np.array_split(V_0, N_WORKERS)
        g0 = d2_0 / SCALE_LD
        g0_m = float(g0.mean()); g0_se = float(g0.std(ddof=1) / math.sqrt(N_CERT))

        # High-precision N = 24,000 gradient U-statistic & 1-DOF projections!
        E = X_all - V_0
        Sigma = (E.T @ E) / N_CERT
        Sigma0 = Sigma - (np.trace(Sigma) / 64.0) * np.eye(64)
        r2 = np.sum(E ** 2, axis=1)
        u_stat = (N_CERT / (N_CERT - 1.0)) * float(np.sum(Sigma0 ** 2)) - (63.0 / 64.0) * float(np.sum(r2 ** 2)) / (N_CERT * (N_CERT - 1.0))
        blk_s0 = []
        for b in range(24):
            Eb = E[b * (N_CERT // 24):(b + 1) * (N_CERT // 24)]
            Sb = (Eb.T @ Eb) / len(Eb)
            blk_s0.append(Sb - (np.trace(Sb) / 64.0) * np.eye(64))
        pinners = [float(np.sum(blk_s0[i] * blk_s0[j])) for i in range(24) for j in range(i + 1, 24)]
        u_m, u_s = float(np.mean(pinners)), float(np.std(pinners, ddof=1) / math.sqrt(len(pinners)))
        q_alg = np.sum((E ** 2) * S_alg_diag[None, :], axis=1)
        alg_m, alg_s = float(q_alg.mean()), float(q_alg.std(ddof=1) / math.sqrt(N_CERT))
        # Out-of-sample projection onto training Sigma0_8k!
        Sigma_8k = np.load(SCRATCH / "sigma_ld_8k.npy")
        Sigma0_8k = Sigma_8k - (np.trace(Sigma_8k) / 64.0) * np.eye(64)
        S_tr_unit = Sigma0_8k / np.linalg.norm(Sigma0_8k, "fro") * 8.0  # ||S||_F^2 = 64
        q_oos = np.sum((E @ S_tr_unit) * E, axis=1)
        oos_m, oos_s = float(q_oos.mean()), float(q_oos.std(ddof=1) / math.sqrt(N_CERT))

        print(f"=== BASELINE L_D (N={N_CERT}, {dt0:.1f}s): G = {g0_m:.7f} +- {g0_se:.7f} (vs Zador: {g0_m - G_ZADOR_64:+.7f}, {(g0_m - G_ZADOR_64)/g0_se:+.2f}s) ===", flush=True)
        print(f"  Gradient U-stat ||Sigma_0||_F^2 = {u_stat:+.4e} (24-blk: {u_m:+.4e} +- {u_s:.4e}, z={u_m/u_s:+.2f})", flush=True)
        print(f"  1-DOF S_alg_R24 : <S, Sigma0> = {alg_m:+.6f} +- {alg_s:.6f} (z={alg_m/alg_s:+.2f}) -> dG/deps = {(2/SCALE_LD)*alg_m:+.6f} +- {(2/SCALE_LD)*alg_s:.6f}", flush=True)
        print(f"  1-DOF OOS train : <S_tr, Sigma0> = {oos_m:+.6f} +- {oos_s:.6f} (z={oos_m/oos_s:+.2f})", flush=True)
        receipt["baseline_LD"] = {
            "G_mean": g0_m, "G_se": g0_se, "z_vs_zador": (g0_m - G_ZADOR_64) / g0_se,
            "wall_sec": round(dt0, 2),
            "grad_u_stat_frob2": u_stat, "grad_blk24_mean": u_m, "grad_blk24_se": u_s, "grad_blk24_z": u_m / u_s,
            "S_alg_R24_dot": alg_m, "S_alg_R24_se": alg_s, "S_alg_R24_z": alg_m / alg_s,
            "S_alg_R24_dG_deps": (2.0 / SCALE_LD) * alg_m, "S_alg_R24_dG_deps_se": (2.0 / SCALE_LD) * alg_s,
            "OOS_train8k_dot": oos_m, "OOS_train8k_se": oos_s, "OOS_train8k_z": oos_m / oos_s,
        }
        np.save(SCRATCH / "sigma_ld_24k.npy", Sigma)

        tests = [
            ("LD_S_alg_R24 (diag)",     "diag",  None,     S_alg_diag,     [0.06]),
            ("LD_S_diag_nonlin (diag)", "diag",  None,     S_nonlin_diag,  [0.06, 0.10]),
            ("LD_S_off_plotkin (2x2)",  "blk2",  pair_std, S_blk_off_plot, [0.06, 0.10]),
            ("LD_S_off_piv (cross2x2)", "blk2",  pair_piv, S_blk_off_piv,  [0.06, 0.10]),
            ("LD_S_hybrid (diag+off)",  "blk2",  pair_std, S_blk_hybrid,   [0.08, 0.12]),
            ("LD_S_haar_dense (64x64)", "dense", None,     S_haar_dense,   [0.02]),
        ]

        for label, kind, pidx, S_obj, eps_list in tests:
            print(f"\n--- {label} (N={N_CERT}, ||S||_F^2 = 64) ---", flush=True)
            d_out = {}
            for eps in eps_list:
                t0 = time.time()
                if kind == "diag":
                    wtp = np.exp(+2.0 * eps * S_obj); wtm = np.exp(-2.0 * eps * S_obj)
                    op = pool.map(spa._worker_ld_diag, [(chunks[w], wtp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(spa._worker_ld_diag, [(chunks[w], wtm, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                elif kind == "blk2":
                    Mp = spa.make_blk2_M(S_obj, +eps); Mm = spa.make_blk2_M(S_obj, -eps)
                    op = pool.map(spa._worker_ld_blk2, [(chunks[w], pidx, Mp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(spa._worker_ld_blk2, [(chunks[w], pidx, Mm, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                else:
                    Mp = np.ascontiguousarray(expm(+2.0 * eps * S_obj), dtype=np.float64)
                    Mm = np.ascontiguousarray(expm(-2.0 * eps * S_obj), dtype=np.float64)
                    Dp, _ = top.spectral_diag_envelope(Mp); Dm, _ = top.spectral_diag_envelope(Mm)
                    op = pool.map(spa._worker_full_dense, [(0, chunks[w], Mp, Dp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                    om = pool.map(spa._worker_full_dense, [(0, chunks[w], Mm, Dm, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                for v in op[0][1]: assert top.in_ld(v)
                for v in om[0][1]: assert top.in_ld(v)
                gp = np.concatenate([o[0] for o in op]) / SCALE_LD
                gm = np.concatenate([o[0] for o in om]) / SCALE_LD
                st = spa.summarize_pair(g0, gp, gm, eps, N_CERT)
                g_sym = 0.5 * (gp + gm)
                st["G_even_mean"] = float(g_sym.mean())
                st["G_even_se"] = float(g_sym.std(ddof=1) / math.sqrt(N_CERT))
                st["z_even_vs_zador"] = (st["G_even_mean"] - G_ZADOR_64) / st["G_even_se"]
                dt = time.time() - t0
                st["sec"] = round(dt, 2)
                print(
                    f"  eps={eps:.3f}: G_sym={st['G_even_mean']:.7f} | "
                    f"EVEN={st['dG_even']:+.7f}+-{st['dG_even_se']:.7f} ({st['z_even']:+6.2f}s) "
                    f"c={st['c_even']:+.6f}+-{st['c_even_se']:.6f} | "
                    f"ODD={st['dG_odd']:+.7f} ({st['z_odd']:+5.2f}s) | {dt:.1f}s",
                    flush=True,
                )
                d_out[f"{eps:.3f}"] = st
            receipt["directions"][label] = d_out

    (SCRATCH / "certify_ld_24k_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved {SCRATCH / 'certify_ld_24k_receipt.json'}", flush=True)
