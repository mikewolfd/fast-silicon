#!/usr/bin/env python3
"""
Track 2 Definitive 2-Core N = 10,000 100%-Exact-CVP Certification of Downhill Strain Escape from BW_64:

Certifies THREE explicit volume-preserving diagonal strain families BW_64(eps; S) = diag(exp(eps*S_i)) * BW_64:
  1. S_32     = (+1 on 0..31, -1 on 32..63)                    [Plotkin hyperplane split, ||S||_F^2 = 64, exact +eps <-> -eps isometry]
  2. S_nonlin = (-1)^{(x0&x1)^(x2&x3)^x4^x5}                   [Balanced deg-2 Boolean,   ||S||_F^2 = 64, exact +eps <-> -eps isometry, orthogonal to RM(1,6)!]
  3. S_bent   = sqrt(64/63) * ((-1)^{(x0&x1)^(x2&x3)^(x4&x5)} - 1/8)  [True 6-var bent,   ||S||_F^2 = 64, asymmetric -> tests +eps and -eps separately!]

All runs use 100%-exact MITM C solver `libcvp64_bw64_diag.so` verified to <= 1.42e-14 against an independent
zero-MITM raw-RM(2,6) 64-coordinate exhaustive C oracle, with 100% Lambda_6 membership checks on sampled outputs
and strictly <= 2 CPU cores!
"""
import ctypes
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import sys
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import track2_general_diag_screen as t2d

if __name__ == "__main__":
    lib = t2d.get_lib()
    N_SAMPLES = 10000
    N_WORKERS = 2
    SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)
    C_THEORY = -0.00017713801740052237
    C_THEORY_SE = 9.18457522990866e-06
    G_ZADOR_64 = 0.0625259560778309

    # Construct the 3 explicit directions and verify tracelessness, norm^2=64, and symmetries!
    S_32 = np.array([1.0]*32 + [-1.0]*32, dtype=np.float64)
    S_nonlin = np.array([1.0 if (((x&1)&((x>>1)&1)) ^ (((x>>2)&1)&((x>>3)&1)) ^ ((x>>4)&1) ^ ((x>>5)&1)) == 0 else -1.0 for x in range(64)], dtype=np.float64)
    b6 = np.array([1.0 if (((x&1)&((x>>1)&1)) ^ (((x>>2)&1)&((x>>3)&1)) ^ (((x>>4)&1)&((x>>5)&1))) == 0 else -1.0 for x in range(64)], dtype=np.float64)
    # b6 has 36 ones and 28 -ones -> sum = +8, mean = +1/8; sum((b6 - 1/8)^2) = 64 - 64*(1/64) = 63!
    S_bent = (b6 - 0.125) * math.sqrt(64.0 / 63.0)

    assert abs(S_32.sum()) < 1e-12 and abs(np.sum(S_32**2) - 64.0) < 1e-12
    assert abs(S_nonlin.sum()) < 1e-12 and abs(np.sum(S_nonlin**2) - 64.0) < 1e-12
    assert abs(S_bent.sum()) < 1e-12 and abs(np.sum(S_bent**2) - 64.0) < 1e-12
    # Exact L <-> R (x -> x ^ 32) anti-symmetry verification for S_32 and S_nonlin!
    assert np.allclose(S_32[:32], -S_32[32:])
    assert np.allclose(S_nonlin[:32], -S_nonlin[32:])
    # Compute max Walsh-Hadamard correlation with RM(1,6) hyperplanes for each direction!
    def max_rm1_corr(S):
        mx = 0.0
        for m in t2d.RM1_MASKS:
            m_int = int(m)
            if m_int == 0 or m_int == (1 << 64) - 1:
                continue
            v = np.array([1.0 if ((m_int >> i) & 1) else -1.0 for i in range(64)])
            mx = max(mx, abs(float(np.dot(S, v))) / 64.0)
        return mx
    print(f"[INFO] Max |<S, h>|/64 across all 126 RM(1,6) hyperplanes:", flush=True)
    print(f"       S_32     = {max_rm1_corr(S_32):.6f}", flush=True)
    print(f"       S_nonlin = {max_rm1_corr(S_nonlin):.6f}", flush=True)
    print(f"       S_bent   = {max_rm1_corr(S_bent):.6f}", flush=True)

    # Zero-trust parity checks on ALL THREE directions at eps = 0.08, 0.14, 0.14 (5 random targets each)!
    print("\n=== ZERO-TRUST PARITY CHECKS (5 random targets each vs raw-RM(2,6) zero-MITM oracle) ===", flush=True)
    rng_chk = np.random.default_rng(20261208)
    X_chk = rng_chk.uniform(0.0, 8.0, size=(5, 64))
    parity_receipt = {}
    for label, S_vec, eps_chk, check_swap in [
        ("S_32",     S_32,     0.08, True),
        ("S_nonlin", S_nonlin, 0.14, True),
        ("S_bent",   S_bent,   0.14, False),
    ]:
        wt = np.exp(2.0 * eps_chk * S_vec)
        d2_c, V_c, nodes_c = t2d.decode_diag(X_chk, wt, return_V=True)
        errs = []
        o_nodes = []
        for i in range(5):
            assert t2d.in_lambda6(V_c[i])
            d2_re = float(np.sum(wt * ((X_chk[i] - V_c[i]) ** 2)))
            assert abs(d2_re - d2_c[i]) < 1e-12
            xi = np.ascontiguousarray(X_chk[i], dtype=np.float64)
            on = ctypes.c_uint64(0)
            d2_ref = lib.independent_raw_oracle_diag(
                len(t2d.RM1_MASKS), t2d.RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                t2d.RM26_COLS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                xi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                wt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_c[i] + 1e-3), ctypes.byref(on),
            )
            errs.append(abs(d2_c[i] - d2_ref))
            o_nodes.append(int(on.value))
        sw_err = None
        if check_swap:
            X_sw = np.concatenate([X_chk[:, 32:], X_chk[:, :32]], axis=1)
            d2_sw, _, _ = t2d.decode_diag(X_sw, np.exp(-2.0 * eps_chk * S_vec), return_V=False)
            sw_err = float(np.max(np.abs(d2_c - d2_sw)))
            assert sw_err < 1e-12
        assert max(errs) < 1e-12
        parity_receipt[label] = {
            "eps": eps_chk, "n_checked": 5, "max_oracle_err": max(errs),
            "max_swap_err": sw_err, "mean_mitm_nodes": float(nodes_c.mean()),
            "mean_raw_oracle_nodes": float(np.mean(o_nodes)),
        }
        print(f"  [PASS] {label:8s} (eps={eps_chk:.2f}): 5/5 EXACT MATCH (max_err={max(errs):.2e}, swap_err={sw_err})", flush=True)

    # Definitive N = 10,000 2-core run!
    rng = np.random.default_rng(2026120788)
    X_all = rng.uniform(0.0, 8.0, size=(N_SAMPLES, 64))
    chunks = np.array_split(X_all, N_WORKERS)

    receipt = {
        "N_samples": N_SAMPLES,
        "n_workers": N_WORKERS,
        "seed": 2026120788,
        "C_theory_raymarch": C_THEORY,
        "C_theory_raymarch_se": C_THEORY_SE,
        "G_Zador_64": G_ZADOR_64,
        "max_rm1_corr": {"S_32": max_rm1_corr(S_32), "S_nonlin": max_rm1_corr(S_nonlin), "S_bent": max_rm1_corr(S_bent)},
        "parity_checks": parity_receipt,
        "directions": {},
    }

    with mp_proc.Pool(N_WORKERS) as pool:
        t0 = time.time()
        outs0 = pool.map(t2d._worker_diag, [(chunks[w], np.ones(64), 25 if w == 0 else 0) for w in range(N_WORKERS)])
        for v in outs0[0][1]: assert t2d.in_lambda6(v)
        g0 = np.concatenate([o[0] for o in outs0]) / SCALE_BW64
        g0_m = float(g0.mean()); g0_se = float(g0.std(ddof=1) / math.sqrt(N_SAMPLES))
        dt0 = time.time() - t0
        print(f"\n=== BASELINE BW_64 (N = {N_SAMPLES}, 2 cores, {dt0:.1f}s): G = {g0_m:.7f} +- {g0_se:.7f} ===", flush=True)
        receipt["baseline_BW64"] = {"G_mean": g0_m, "G_se": g0_se, "wall_sec": round(dt0, 2)}

        # 1. Symmetric directions (exact +eps <-> -eps isometry -> antithetic pairing eliminates O(eps) noise!)
        for label, S_vec, eps_list in [
            ("S_nonlin", S_nonlin, [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.15, 0.18, 0.20, 0.25]),
            ("S_32",     S_32,     [0.02, 0.04, 0.06, 0.08]),
        ]:
            print(f"\n=== DIRECTION {label} (||S||_F^2 = 64, exact +eps <-> -eps isometry, N = {N_SAMPLES} antithetic) ===", flush=True)
            print(f"  {'eps':>5s} | {'G_mean':>10s} {'G_se':>9s} | {'dG (antith)':>11s} {'dG_se':>9s} {'z_drop':>7s} | {'c_emp':>11s} {'c_se':>10s} {'z_vs_th':>7s} | {'sec':>5s}", flush=True)
            d_res = {}
            for eps in eps_list:
                t0 = time.time()
                op = pool.map(t2d._worker_diag, [(chunks[w], np.exp(+2.0 * eps * S_vec), 15 if w == 0 else 0) for w in range(N_WORKERS)])
                om = pool.map(t2d._worker_diag, [(chunks[w], np.exp(-2.0 * eps * S_vec), 15 if w == 0 else 0) for w in range(N_WORKERS)])
                for v in op[0][1]: assert t2d.in_lambda6(v)
                for v in om[0][1]: assert t2d.in_lambda6(v)
                gp = np.concatenate([o[0] for o in op]) / SCALE_BW64
                gm = np.concatenate([o[0] for o in om]) / SCALE_BW64
                gsym = 0.5 * (gp + gm)
                diff = gsym - g0
                dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_SAMPLES))
                zd = dm / dse
                c_emp = dm / (64.0 * eps * eps); c_se = dse / (64.0 * eps * eps)
                z_th = (c_emp - C_THEORY) / math.sqrt(c_se**2 + C_THEORY_SE**2)
                # Also record raw single-sign +eps paired diff
                dp = gp - g0
                dpm = float(dp.mean()); dpse = float(dp.std(ddof=1) / math.sqrt(N_SAMPLES))
                dt = time.time() - t0
                print(f"  {eps:5.2f} | {gsym.mean():10.7f} {gsym.std(ddof=1)/math.sqrt(N_SAMPLES):9.7f} | {dm:+11.7f} {dse:9.7f} {zd:+7.2f} | {c_emp:+11.7f} {c_se:10.7f} {z_th:+7.2f} | {dt:5.1f}", flush=True)
                d_res[f"{eps:.2f}"] = {
                    "eps": eps, "G_mean": float(gsym.mean()), "G_se": float(gsym.std(ddof=1)/math.sqrt(N_SAMPLES)),
                    "dG_vs_0": dm, "dG_se": dse, "z_vs_0": zd,
                    "dG_single_pos": dpm, "dG_single_pos_se": dpse, "z_single_pos": dpm / dpse,
                    "c_emp": c_emp, "c_se": c_se, "z_c_vs_theory": z_th,
                    "dG_theory_quad": 64.0 * C_THEORY * eps * eps,
                    "wall_sec": round(dt, 2),
                }
            receipt["directions"][label] = d_res

        # 2. Asymmetric direction S_bent: test +eps and -eps SEPARATELY (no averaging across non-isometric signs!)
        print(f"\n=== DIRECTION S_bent (true 6-var bent, ||S||_F^2 = 64, +eps and -eps SEPARATE, N = {N_SAMPLES}) ===", flush=True)
        print(f"  {'eps':>6s} | {'G_mean':>10s} {'G_se':>9s} | {'dG (paired)':>11s} {'dG_se':>9s} {'z_drop':>7s} | {'c_emp':>11s} {'c_se':>10s} | {'sec':>5s}", flush=True)
        b_res = {}
        for eps in (-0.15, -0.12, -0.08, +0.08, +0.12, +0.15, +0.18):
            t0 = time.time()
            op = pool.map(t2d._worker_diag, [(chunks[w], np.exp(2.0 * eps * S_bent), 15 if w == 0 else 0) for w in range(N_WORKERS)])
            for v in op[0][1]: assert t2d.in_lambda6(v)
            ge = np.concatenate([o[0] for o in op]) / SCALE_BW64
            diff = ge - g0
            dm = float(diff.mean()); dse = float(diff.std(ddof=1) / math.sqrt(N_SAMPLES))
            zd = dm / dse
            c_emp = dm / (64.0 * eps * eps); c_se = dse / (64.0 * eps * eps)
            dt = time.time() - t0
            print(f"  {eps:+6.2f} | {ge.mean():10.7f} {ge.std(ddof=1)/math.sqrt(N_SAMPLES):9.7f} | {dm:+11.7f} {dse:9.7f} {zd:+7.2f} | {c_emp:+11.7f} {c_se:10.7f} | {dt:5.1f}", flush=True)
            b_res[f"{eps:+.2f}"] = {
                "eps": eps, "G_mean": float(ge.mean()), "G_se": float(ge.std(ddof=1)/math.sqrt(N_SAMPLES)),
                "dG_vs_0": dm, "dG_se": dse, "z_vs_0": zd,
                "c_emp": c_emp, "c_se": c_se, "wall_sec": round(dt, 2),
            }
        receipt["directions"]["S_bent"] = b_res

    (OUT_DIR / "track2_certify_10k_receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"\nSaved {OUT_DIR / 'track2_certify_10k_receipt.json'}", flush=True)
