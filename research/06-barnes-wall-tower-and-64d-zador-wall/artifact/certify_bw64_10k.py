#!/usr/bin/env python3
"""
Track A2 Definitive High-N (N = 10,000 fresh independent CRN samples, 6 cores, 100%-exact C CVP)
Non-Diagonal SL_64(R) Certification on BW_64:
  Certifies head-to-head on the EXACT SAME N = 10,000 targets:
    1. BW_S_bent       : Paper 06 pure-diagonal champion (eps = +0.15, +0.18)
    2. BW_off_plotkin  : Pure off-diagonal Plotkin conjugate I_32 (x) [[0,1],[1,0]] (antithetic!)
    3. BW_off_nonlin   : Pure off-diagonal deg-2 bent (exact +eps <-> -eps isometry, antithetic!)
    4. BW_hybrid_sym   : Combined diag S_nonlin + off-diag S_off_nonlin (EXACT +eps <-> -eps isometry!)
    5. BW_hybrid_bent  : Combined diag S_bent + off-diag S_off_nonlin (+eps & -eps separate!)
    6. BW_dense_haar   : 100% FULL DENSE 64x64 Haar-orthogonal symmetric S (||S||_op=1, ||S||_F^2=64)
                         directly verifying Theorem 1's isotropic Hessian c(BW_64) = -0.0001771!

Includes exact swap-isometry CVP verification (<= 1e-12) and direct paired comparisons vs BW_S_bent!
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

SCALE_BW64 = spa.SCALE_BW64
G_ZADOR_64 = spa.G_ZADOR_64
C_THEORY = -0.00017713801740052237
C_THEORY_SE = 9.18457522990866e-06

if __name__ == "__main__":
    N_WORKERS = 6
    N_CERT = 10000
    SEED = 2026121002

    pair_std = np.arange(64, dtype=np.int32)
    b6 = np.array([
        1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ (((x >> 4) & 1) & ((x >> 5) & 1))) == 0 else -1.0
        for x in range(64)
    ])
    S_bent_diag = (b6 - 0.125) * math.sqrt(64.0 / 63.0)
    S_nonlin_diag = np.array([
        1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1) ^ ((x >> 5) & 1)) == 0 else -1.0
        for x in range(64)
    ])

    S_blk_dbent = np.zeros((32, 2, 2))
    for p in range(32): S_blk_dbent[p, 0, 0] = S_bent_diag[2 * p]; S_blk_dbent[p, 1, 1] = S_bent_diag[2 * p + 1]

    S_blk_off_plot = np.zeros((32, 2, 2))
    for p in range(32): S_blk_off_plot[p, 0, 1] = S_blk_off_plot[p, 1, 0] = 1.0

    S_blk_off_nonlin = np.zeros((32, 2, 2))
    for p in range(32):
        sig = 1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1)) ^ ((p >> 4) & 1)) == 0 else -1.0
        S_blk_off_nonlin[p, 0, 1] = S_blk_off_nonlin[p, 1, 0] = sig

    # Exact +eps <-> -eps isometric hybrid: (1/sqrt(2)) * (diag(S_nonlin) + S_off_nonlin)
    S_blk_hybrid_sym = np.zeros((32, 2, 2))
    for p in range(32):
        sig = S_blk_off_nonlin[p, 0, 1]
        S_blk_hybrid_sym[p, 0, 0] = S_nonlin_diag[2 * p] / math.sqrt(2.0)
        S_blk_hybrid_sym[p, 1, 1] = S_nonlin_diag[2 * p + 1] / math.sqrt(2.0)
        S_blk_hybrid_sym[p, 0, 1] = S_blk_hybrid_sym[p, 1, 0] = sig / math.sqrt(2.0)

    # Asymmetric hybrid bent: (1/sqrt(2)) * (diag(S_bent) + S_off_nonlin)
    S_blk_hybrid_bent = np.zeros((32, 2, 2))
    for p in range(32):
        sig = S_blk_off_nonlin[p, 0, 1]
        S_blk_hybrid_bent[p, 0, 0] = S_bent_diag[2 * p] / math.sqrt(2.0)
        S_blk_hybrid_bent[p, 1, 1] = S_bent_diag[2 * p + 1] / math.sqrt(2.0)
        S_blk_hybrid_bent[p, 0, 1] = S_blk_hybrid_bent[p, 1, 0] = sig / math.sqrt(2.0)

    # Verify exact Frobenius norms = 64, tracelessness, and exact L<->R anti-symmetry for off_nonlin & hybrid_sym!
    for name, S_b in [
        ("dbent", S_blk_dbent), ("off_plot", S_blk_off_plot), ("off_nonlin", S_blk_off_nonlin),
        ("hybrid_sym", S_blk_hybrid_sym), ("hybrid_bent", S_blk_hybrid_bent),
    ]:
        assert abs(np.sum(S_b ** 2) - 64.0) < 1e-11, name
        assert abs(sum(S_b[p, 0, 0] + S_b[p, 1, 1] for p in range(32))) < 1e-11, name
    assert np.allclose(S_blk_off_nonlin[:16], -S_blk_off_nonlin[16:])
    assert np.allclose(S_blk_hybrid_sym[:16], -S_blk_hybrid_sym[16:])

    # 100% full-dense Haar-orthogonal symmetric traceless S (||S||_F^2 = 64, ||S||_op = 1.0)
    rng_h = np.random.default_rng(2026121088)
    Q_haar, _ = np.linalg.qr(rng_h.standard_normal((64, 64)))
    S_haar = Q_haar @ np.diag([1.0] * 32 + [-1.0] * 32) @ Q_haar.T
    S_haar = 0.5 * (S_haar + S_haar.T)
    assert abs(np.trace(S_haar)) < 1e-11 and abs(np.sum(S_haar ** 2) - 64.0) < 1e-11

    # Exact isometry CVP checks: L<->R swap (x -> x^32) for off_nonlin & hybrid_sym,
    # AND odd-coordinate sign-flip D_{x_0} = diag(+1,-1,...) for off_plotkin!
    rng_chk = np.random.default_rng(2026121077)
    X_chk = rng_chk.uniform(0.0, 8.0, size=(6, 64))
    X_chk_sw = np.ascontiguousarray(np.concatenate([X_chk[:, 32:], X_chk[:, :32]], axis=1))
    signs_x0 = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(64)], dtype=np.float64)
    X_chk_fl = np.ascontiguousarray(X_chk * signs_x0[None, :])
    swap_errs = {}
    for lbl, S_b, X_iso, eps_iso in [
        ("BW_off_nonlin", S_blk_off_nonlin, X_chk_sw, 0.16),
        ("BW_hybrid_sym", S_blk_hybrid_sym, X_chk_sw, 0.16),
        ("BW_off_plotkin", S_blk_off_plot, X_chk_fl, 0.08),
    ]:
        Mp = spa.make_blk2_M(S_b, +eps_iso); Mm = spa.make_blk2_M(S_b, -eps_iso)
        dp, vp, _ = spa._worker_bw64_blk2((X_chk, pair_std, Mp, None, 6))
        dm, vm, _ = spa._worker_bw64_blk2((X_iso, pair_std, Mm, None, 6))
        for v in vp: assert top.in_lambda6(v)
        for v in vm: assert top.in_lambda6(v)
        err = float(np.max(np.abs(dp - dm)))
        assert err < 1e-12, f"Isometry failed for {lbl}: {err}"
        swap_errs[lbl] = err
    print(f"[PASS] Exact isometries verified by CVP: {swap_errs}", flush=True)

    rng = np.random.default_rng(SEED)
    X_all = rng.uniform(0.0, 8.0, size=(N_CERT, 64))
    chunks = np.array_split(X_all, N_WORKERS)
    M_id = np.tile(np.array([1.0, 0.0, 1.0]), 32)

    receipt = {
        "N_cert": N_CERT, "seed": SEED, "n_workers": N_WORKERS,
        "C_theory": C_THEORY, "C_theory_se": C_THEORY_SE, "G_Zador_64": G_ZADOR_64,
        "swap_isometry_checks": swap_errs,
        "directions": {},
    }

    spa._get_wlib()
    with mp_proc.Pool(N_WORKERS) as pool:
        t0 = time.time()
        outs0 = pool.map(spa._worker_bw64_blk2, [(chunks[w], pair_std, M_id, None, len(chunks[w])) for w in range(N_WORKERS)])
        dt0 = time.time() - t0
        d2_0 = np.concatenate([o[0] for o in outs0])
        V_0 = np.concatenate([o[1] for o in outs0])
        for i in range(100): assert top.in_lambda6(V_0[i])
        V_0_chunks = np.array_split(V_0, N_WORKERS)
        g0 = d2_0 / SCALE_BW64
        g0_m = float(g0.mean()); g0_se = float(g0.std(ddof=1) / math.sqrt(N_CERT))
        print(f"\n=== BASELINE BW_64 (N={N_CERT}, {dt0:.1f}s): G = {g0_m:.7f} +- {g0_se:.7f} ===", flush=True)
        receipt["baseline_BW64"] = {"G_mean": g0_m, "G_se": g0_se, "wall_sec": round(dt0, 2)}

        # 1. Reference Paper 06 pure-diagonal champion BW_S_bent at eps = +0.15 (and +0.18)
        print("\n=== REF: BW_S_bent (Paper 06 pure-diagonal champion, separate +eps) ===", flush=True)
        g_sbent = {}
        ref_out = {}
        for eps in (0.15, 0.18):
            t0 = time.time()
            Mp = spa.make_blk2_M(S_blk_dbent, +eps)
            op = pool.map(spa._worker_bw64_blk2, [(chunks[w], pair_std, Mp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
            for v in op[0][1]: assert top.in_lambda6(v)
            ge = np.concatenate([o[0] for o in op]) / SCALE_BW64
            g_sbent[eps] = ge
            diff = ge - g0
            dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_CERT))
            dt = time.time() - t0
            print(f"  eps=+{eps:.2f}: G={ge.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+6.2f}s) | {dt:.1f}s", flush=True)
            ref_out[f"+{eps:.2f}"] = {"eps": eps, "G_mean": float(ge.mean()), "G_se": float(ge.std(ddof=1)/math.sqrt(N_CERT)), "dG": dm, "dG_se": dse, "z": dm/dse, "sec": round(dt, 2)}
        receipt["directions"]["BW_S_bent_ref"] = ref_out
        g_ref_best = g_sbent[0.15]

        # 2. Exact-isometry antithetic non-diagonal families: off_plotkin, off_nonlin, hybrid_sym
        for label, S_b, eps_list in [
            ("BW_off_plotkin", S_blk_off_plot,   [0.04, 0.06, 0.08]),
            ("BW_off_nonlin",  S_blk_off_nonlin, [0.06, 0.10, 0.14, 0.16, 0.18]),
            ("BW_hybrid_sym",  S_blk_hybrid_sym, [0.10, 0.14, 0.18, 0.20, 0.22]),
        ]:
            print(f"\n=== {label} (antithetic +eps/-eps, N={N_CERT}) ===", flush=True)
            d_out = {}
            for eps in eps_list:
                t0 = time.time()
                Mp = spa.make_blk2_M(S_b, +eps); Mm = spa.make_blk2_M(S_b, -eps)
                op = pool.map(spa._worker_bw64_blk2, [(chunks[w], pair_std, Mp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                om = pool.map(spa._worker_bw64_blk2, [(chunks[w], pair_std, Mm, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
                for v in op[0][1]: assert top.in_lambda6(v)
                for v in om[0][1]: assert top.in_lambda6(v)
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
                gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
                gsym = 0.5 * (gp + gm)
                diff = gsym - g0
                dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_CERT))
                c_e = dm / (64.0 * eps * eps); cs_e = dse / (64.0 * eps * eps)
                z_th = (c_e - C_THEORY) / math.sqrt(cs_e ** 2 + C_THEORY_SE ** 2)
                # Head-to-head paired diff vs BW_S_bent(+0.15)
                h2h = gsym - g_ref_best
                hm = float(h2h.mean()); hse = float(h2h.std(ddof=1) / math.sqrt(N_CERT))
                dt = time.time() - t0
                print(
                    f"  eps={eps:.2f}: G={gsym.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+6.2f}s) | "
                    f"c={c_e:+.6f}+-{cs_e:.6f} (vs th: {z_th:+5.2f}s) | vs S_bent: {hm:+.7f}({hm/hse:+5.2f}s) | {dt:.1f}s",
                    flush=True,
                )
                d_out[f"{eps:.2f}"] = {
                    "eps": eps, "G_mean": float(gsym.mean()), "G_se": float(gsym.std(ddof=1)/math.sqrt(N_CERT)),
                    "dG_antith": dm, "dG_se": dse, "z_drop": dm / dse,
                    "c_emp": c_e, "c_se": cs_e, "z_vs_theory": z_th,
                    "vs_S_bent_15": hm, "vs_S_bent_15_se": hse, "z_vs_S_bent_15": hm / hse,
                    "sec": round(dt, 2),
                }
            receipt["directions"][label] = d_out

        # 3. Asymmetric BW_hybrid_bent (separate +eps and -eps, no averaging!)
        print(f"\n=== BW_hybrid_bent (diag S_bent + off S_off_nonlin, separate signs, N={N_CERT}) ===", flush=True)
        hb_out = {}
        for eps in (-0.18, +0.14, +0.18, +0.20, +0.22):
            t0 = time.time()
            M_e = spa.make_blk2_M(S_blk_hybrid_bent, eps)
            op = pool.map(spa._worker_bw64_blk2, [(chunks[w], pair_std, M_e, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
            for v in op[0][1]: assert top.in_lambda6(v)
            ge = np.concatenate([o[0] for o in op]) / SCALE_BW64
            diff = ge - g0
            dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_CERT))
            h2h = ge - g_ref_best
            hm = float(h2h.mean()); hse = float(h2h.std(ddof=1) / math.sqrt(N_CERT))
            dt = time.time() - t0
            print(
                f"  eps={eps:+.2f}: G={ge.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+6.2f}s) | "
                f"vs S_bent(+0.15): {hm:+.7f}+-{hse:.7f} (z={hm/hse:+5.2f}s) | {dt:.1f}s",
                flush=True,
            )
            hb_out[f"{eps:+.2f}"] = {
                "eps": eps, "G_mean": float(ge.mean()), "G_se": float(ge.std(ddof=1)/math.sqrt(N_CERT)),
                "dG": dm, "dG_se": dse, "z_drop": dm / dse,
                "vs_S_bent_15": hm, "vs_S_bent_15_se": hse, "z_vs_S_bent_15": hm / hse,
                "sec": round(dt, 2),
            }
        receipt["directions"]["BW_hybrid_bent"] = hb_out

        # 4. 100% FULL DENSE 64x64 Haar-orthogonal symmetric S (direct Theorem 1 isotropic curvature verification!)
        print(f"\n=== BW_dense_haar (100% FULL DENSE 64x64, ||S||_op=1, ||S||_F^2=64, N={N_CERT}) ===", flush=True)
        hd_out = {}
        for eps in (0.025, 0.035):
            t0 = time.time()
            Mp = np.ascontiguousarray(expm(+2.0 * eps * S_haar), dtype=np.float64)
            Mm = np.ascontiguousarray(expm(-2.0 * eps * S_haar), dtype=np.float64)
            Dp, _ = top.spectral_diag_envelope(Mp); Dm, _ = top.spectral_diag_envelope(Mm)
            op = pool.map(spa._worker_full_dense, [(1, chunks[w], Mp, Dp, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
            om = pool.map(spa._worker_full_dense, [(1, chunks[w], Mm, Dm, V_0_chunks[w], 15 if w == 0 else 0) for w in range(N_WORKERS)])
            for v in op[0][1]: assert top.in_lambda6(v)
            for v in om[0][1]: assert top.in_lambda6(v)
            gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
            gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
            gsym = 0.5 * (gp + gm)
            diff = gsym - g0
            dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_CERT))
            c_e = dm / (64.0 * eps * eps); cs_e = dse / (64.0 * eps * eps)
            z_th = (c_e - C_THEORY) / math.sqrt(cs_e ** 2 + C_THEORY_SE ** 2)
            dt = time.time() - t0
            print(
                f"  eps={eps:.3f}: dG_even={dm:+.7f}+-{dse:.7f} (z={dm/dse:+6.2f}s) | "
                f"c_emp={c_e:+.6f}+-{cs_e:.6f} (vs Thm1 {C_THEORY:+.6f}: {z_th:+5.2f}s) | {dt:.1f}s",
                flush=True,
            )
            hd_out[f"{eps:.3f}"] = {
                "eps": eps, "dG_even": dm, "dG_se": dse, "z_drop": dm / dse,
                "c_emp": c_e, "c_se": cs_e, "z_vs_theory": z_th, "sec": round(dt, 2),
            }
        receipt["directions"]["BW_dense_haar"] = hd_out

    (SCRATCH / "certify_bw64_10k_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved {SCRATCH / 'certify_bw64_10k_receipt.json'}", flush=True)
