#!/usr/bin/env python3
"""
Deliverable 2 (Pincer 4B-i Part 2):
Certified N=2,000 Variational Upper-Bound Campaign on Ne_64 + Exact-CVP Controls (BW_64 & L_D).

Strictly inside scratch/thm_4b_64d_wall/comp/, CPU-only, 1 core, < 500 MiB RAM.
Runs the IDENTICAL general-purpose 64D multi-basis variational CVP decoder
(K=24 exact-Z verified BKZ-44 bases, 4,000-vector minimal bank, Klein warm-start,
Shared-R2 power-law extreme-pruned SE with alpha=0.80, cadd=0.015, node_cap=1,000,000,
interleaved 1-opt + top-96 2-opt) on N=2,000 exact uniform torus points u in [0,1)^64 for:
  1. BW_64 (Delta_6) paired with 100%-exact C CVP (Mode 100, libcvp64_zador_escape2.so)
  2. L_D(eBCH_16, eBCH_51) paired with 100%-exact C CVP (Mode 105, libcvp64_zador_escape2.so)
  3. Ne_64 (exact verified Gram G0 from CQ64b.html), PLUS a bonus Stage-5 32D+32D Schur-Split
     CVP refinement on the top-40% highest-residual points (still 100% sound integer z_hat
     scored directly against canonical G0!).

Outputs:
  - comp/ne64_var_2k_samples.npz  (exact U_pts, Z_hat_generic, Z_hat_final, d2 arrays for 4B-Verify!)
  - comp/controls_2k_samples.npz  (paired BW_64 & L_D U_pts, Z_hat, V_exact, d2 arrays)
  - comp/ne64_var_2k_receipt.json (complete stage-by-stage stats, exact control slack,
                                   Zamir-Feder whiteness, swap before/after, runtime)
"""

from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import lattice_bases_64 as lb

COMP_DIR = lb.COMP_DIR


def zamir_feder_whiteness_gram(G0: np.ndarray, U_pts: np.ndarray, Z_hat: np.ndarray) -> dict[str, float]:
    """Zamir-Feder (2202.09605v2) normalized covariance W = (d / E||e||^2) E[e e^T]
    in Euclidean frame e = R (u - z), where R^T R = G0 (eigenvalues of W are orthogonal-frame invariant).
    """
    d = G0.shape[0]
    L = np.linalg.cholesky(G0.astype(np.float64))  # G0 = L @ L.T -> R = L.T satisfies R^T R = L L^T = G0
    diff = U_pts - Z_hat.astype(np.float64)        # N x d
    E = diff @ L                                   # (L^T diff^T)^T = diff @ L -> ||E_i||^2 = diff_i^T L L^T diff_i = diff_i^T G0 diff_i
    cov = (E.T @ E) / float(len(U_pts))
    tr_cov = float(np.trace(cov))
    W = (d / tr_cov) * cov
    W = 0.5 * (W + W.T)
    eigs = np.linalg.eigvalsh(W)
    amgm = float(1.0 - math.exp(float(np.mean(np.log(np.maximum(eigs, 1e-15))))))
    off_max = float(np.max(np.abs(W - np.diag(np.diag(W)))))
    return {
        "mean_e_norm2_check": tr_cov,
        "lam_min": round(float(eigs[0]), 6),
        "lam_max": round(float(eigs[-1]), 6),
        "cond_W": round(float(eigs[-1] / max(1e-12, eigs[0])), 6),
        "frob_dev_norm": round(float(np.linalg.norm(W - np.eye(d), "fro") / math.sqrt(d)), 6),
        "max_diag_dev": round(float(np.max(np.abs(np.diag(W) - 1.0))), 6),
        "max_off_diag": round(off_max, 6),
        "amgm_whitening_headroom": round(amgm, 6),
    }


def decode_chunked_generic(
    lib_var, label: str, G0: np.ndarray, scale: float, ens: dict, V_bank: np.ndarray,
    U_pts: np.ndarray, cfg: dict, chunk_size: int = 200,
) -> dict:
    N = U_pts.shape[0]
    K = ens["G_all"].shape[0]
    Z_out = np.empty((N, 64), dtype=np.int64)
    d2_out = np.empty(N, dtype=np.float64)
    s1 = np.empty(N, dtype=np.float64)
    s2 = np.empty(N, dtype=np.float64)
    s3 = np.empty(N, dtype=np.float64)
    nodes = np.empty(N, dtype=np.uint64)

    t0 = time.perf_counter()
    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        nc = end - start
        Uc = np.ascontiguousarray(U_pts[start:end], dtype=np.float64)
        Zc = np.empty((nc, 64), dtype=np.int64)
        d2c = np.empty(nc, dtype=np.float64)
        s1c = np.empty(nc, dtype=np.float64)
        s2c = np.empty(nc, dtype=np.float64)
        s3c = np.empty(nc, dtype=np.float64)
        ndc = np.empty(nc, dtype=np.uint64)
        lib_var.decode_multibasis_batch_64_v2(
            64, G0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            K, ens["G_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens["U_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens["Uinv_all"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(V_bank), V_bank.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(V_bank) > 0 else None,
            nc, Uc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cfg["n_klein"], cfg["klein_s0"], cfg["se_node_cap"], cfg["prune_alpha"], cfg["prune_cadd"],
            cfg["do_2opt"], cfg["do_se_repass"], cfg["n_ils_kicks"], cfg["seed"] + start,
            Zc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s1c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s2c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            s3c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ndc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        Z_out[start:end] = Zc
        d2_out[start:end] = d2c
        s1[start:end] = s1c
        s2[start:end] = s2c
        s3[start:end] = s3c
        nodes[start:end] = ndc

        g_so_far = d2_out[:end] / scale
        gm = float(np.mean(g_so_far))
        gse = float(np.std(g_so_far, ddof=1) / math.sqrt(end)) if end > 1 else 0.0
        dt = time.perf_counter() - t0
        print(
            f"  [{label:5s}] {end:4d}/{N} | G_UB={gm:.7f} +- {gse:.7f} (vsZad {gm - lb.G_ZADOR_64:+.7f}) | "
            f"elapsed={dt:6.1f}s ({dt * 1000.0 / end:5.1f} ms/pt)",
            flush=True,
        )

    # Independent NumPy float64 Gram re-score check on ALL N points!
    G0_f = G0.astype(np.float64)
    diff = U_pts - Z_out.astype(np.float64)
    d2_recheck = np.einsum("ni,ij,nj->n", diff, G0_f, diff)
    max_rescore_err = float(np.max(np.abs(d2_recheck - d2_out)))
    assert max_rescore_err < 1e-10, f"Gram rescore mismatch {max_rescore_err}"

    return {
        "Z": Z_out,
        "d2": d2_out,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "nodes": nodes,
        "sec": round(time.perf_counter() - t0, 2),
        "max_rescore_err": max_rescore_err,
    }


def summarize_stage(arr: np.ndarray, scale: float) -> dict[str, float]:
    g = arr / scale
    m = float(np.mean(g))
    se = float(np.std(g, ddof=1) / math.sqrt(len(g)))
    return {
        "G_mean": m,
        "G_se": se,
        "gap_vs_zador": m - lb.G_ZADOR_64,
        "z_vs_zador": (m - lb.G_ZADOR_64) / se,
        "gap_vs_ordentlich": m - lb.G_ORDENTLICH_II5_64,
        "z_vs_ordentlich": (m - lb.G_ORDENTLICH_II5_64) / se,
    }


def main() -> None:
    t_all = time.perf_counter()
    swap_before = lb.get_swap_used_mb()
    N_PTS = 2000
    SEED_TORUS = 2026120964

    print(f"=== DELIVERABLE 2: CERTIFIED N={N_PTS:,} VARIATIONAL CVP CAMPAIGN (swap={swap_before:.2f} MiB) ===", flush=True)
    lats = lb.build_controls_and_ne64()
    lib_var = lb.load_var_lib()
    lib_exact = lb.load_exact_cvp_lib()

    # Identical generic decoder configuration across Ne_64, BW_64, and L_D!
    DECODER_CFG = {
        "K_bases": 24,
        "bkz_schedule": [(28, 5, 250_000, 0.70), (38, 3, 500_000, 1.05), (44, 2, 800_000, 1.25)],
        "bank_max_total": 4000,
        "n_klein": 12,
        "klein_s0": 1.2,
        "se_node_cap": 1_000_000,
        "prune_alpha": 0.80,
        "prune_cadd": 0.015,
        "do_2opt": 1,
        "do_se_repass": 1,
        "n_ils_kicks": 0,
        "seed": 20261209,
    }

    # Build exact-Z verified K=24 BKZ-44 ensembles and short-vector banks
    ensembles = {}
    banks = {}
    bank_info = {}
    for idx_l, (name, norm_cut, seed_b) in enumerate([
        ("BW_64", 64.5, 101),
        ("L_D", 24.5, 202),
        ("Ne_64", 12.5, 303),
    ]):
        ens = lb.generate_bkz_ensemble(
            lib_var, lats[name]["G0"], K=DECODER_CFG["K_bases"], seed=seed_b, bkz_schedule=DECODER_CFG["bkz_schedule"]
        )
        bank, binfo = lb.harvest_short_bank(
            lib_var, lats[name]["G0"], ens, norm_cut,
            per_basis_max=1000, node_cap=1_000_000, prune_alpha=1.20, max_total=DECODER_CFG["bank_max_total"],
        )
        ensembles[name] = ens
        banks[name] = bank
        bank_info[name] = binfo
        print(
            f"[ENSEMBLE] {name:5s}: K={DECODER_CFG['K_bases']} BKZ-44 ({ens['sec']}s), "
            f"max|U|={ens['max_abs_U']}, max|Uinv|={ens['max_abs_Uinv']}, B0={ens['B0_mean']:.2f}, "
            f"B63={ens['Blast_mean']:.2f}, bank={binfo['n_bank']}",
            flush=True,
        )

    # =========================================================================
    # UNIT TEST: 20 random torus points on BW_64 & L_D (basis-to-exact-CVP map)
    # =========================================================================
    rng_ut = np.random.default_rng(2026120900)
    U20 = np.ascontiguousarray(rng_ut.uniform(0.0, 1.0, size=(20, 64)), dtype=np.float64)
    unit_test_receipt = {}
    for name, exact_fn in [("BW_64", lb.exact_cvp_bw64), ("L_D", lb.exact_cvp_ld)]:
        info = lats[name]
        B_mat = info["B"]
        X20 = np.ascontiguousarray(U20 @ B_mat.T, dtype=np.float64)
        d2_ex, V_ex, _ = exact_fn(lib_exact, info, X20)
        res20 = decode_chunked_generic(
            lib_var, f"{name}_UT", info["G0"], info["scale"], ensembles[name], banks[name], U20,
            {**DECODER_CFG, "se_node_cap": 100_000, "prune_alpha": 1.00}, chunk_size=20
        )
        max_eucl_err = 0.0
        for i in range(20):
            assert info["in_lattice"](V_ex[i]), f"{name} exact v not in lattice!"
            v_var = B_mat @ res20["Z"][i]
            assert info["in_lattice"](v_var), f"{name} var B@z not in lattice!"
            d2_e = float(np.sum((X20[i] - v_var.astype(np.float64)) ** 2))
            max_eucl_err = max(max_eucl_err, abs(d2_e - res20["d2"][i]))
            assert d2_ex[i] <= res20["d2"][i] + 1e-10, f"{name} soundness violated!"
        assert max_eucl_err < 1e-8
        unit_test_receipt[name] = {
            "pass": True,
            "n_points": 20,
            "all_exact_in_lattice": True,
            "all_var_Bz_in_lattice": True,
            "all_d2_exact_le_d2_var": True,
            "max_gram_vs_euclidean_err": max_eucl_err,
        }
        print(f"[UNIT TEST PASS] {name:5s}: 20/20 valid, d2_ex <= d2_var, max_eucl_err={max_eucl_err:.2e}", flush=True)

    # =========================================================================
    # DRAW EXACT UNIFORM TORUS SAMPLES (N=2,000, independent streams per lattice)
    # =========================================================================
    rng_bw = np.random.default_rng(SEED_TORUS + 1)
    rng_ld = np.random.default_rng(SEED_TORUS + 2)
    rng_ne = np.random.default_rng(SEED_TORUS + 3)
    U_bw = np.ascontiguousarray(rng_bw.uniform(0.0, 1.0, size=(N_PTS, 64)), dtype=np.float64)
    U_ld = np.ascontiguousarray(rng_ld.uniform(0.0, 1.0, size=(N_PTS, 64)), dtype=np.float64)
    U_ne = np.ascontiguousarray(rng_ne.uniform(0.0, 1.0, size=(N_PTS, 64)), dtype=np.float64)

    # =========================================================================
    # RUN 1: BW_64 CONTROL (N=2,000 paired Exact C CVP + Variational CVP)
    # =========================================================================
    print(f"\n--- CONTROL 1: BW_64 (Delta_6, N={N_PTS:,}) ---", flush=True)
    X_bw = np.ascontiguousarray(U_bw @ lats["BW_64"]["B"].T, dtype=np.float64)
    t_ex = time.perf_counter()
    d2_bw_ex, V_bw_ex, nd_bw_ex = lb.exact_cvp_bw64(lib_exact, lats["BW_64"], X_bw)
    dt_bw_ex = time.perf_counter() - t_ex
    for i in range(0, N_PTS, 10):
        assert lats["BW_64"]["in_lattice"](V_bw_ex[i])
    st_bw_ex = summarize_stage(d2_bw_ex, lats["BW_64"]["scale"])
    print(f"  [BW_64 EXACT] G={st_bw_ex['G_mean']:.7f} +- {st_bw_ex['G_se']:.7f} ({dt_bw_ex:.2f}s)", flush=True)

    res_bw_var = decode_chunked_generic(
        lib_var, "BW_64", lats["BW_64"]["G0"], lats["BW_64"]["scale"],
        ensembles["BW_64"], banks["BW_64"], U_bw, DECODER_CFG, chunk_size=200
    )
    # Verify soundness on ALL 2,000 points!
    assert np.all(d2_bw_ex <= res_bw_var["d2"] + 1e-10), "BW_64 soundness violation!"
    for i in range(0, N_PTS, 10):
        assert lats["BW_64"]["in_lattice"](lats["BW_64"]["B"] @ res_bw_var["Z"][i])
    slack_bw_arr = (res_bw_var["d2"] - d2_bw_ex) / lats["BW_64"]["scale"]
    slack_bw_mean = float(np.mean(slack_bw_arr))
    slack_bw_se = float(np.std(slack_bw_arr, ddof=1) / math.sqrt(N_PTS))
    hits_bw = int(np.sum(np.abs(res_bw_var["d2"] - d2_bw_ex) < 1e-8))
    print(
        f"  [BW_64 SLACK] Delta_dec = {slack_bw_mean:+.7f} +- {slack_bw_se:.7f} | "
        f"exact_hits = {hits_bw}/{N_PTS} ({100.0*hits_bw/N_PTS:.2f}%)",
        flush=True,
    )

    # =========================================================================
    # RUN 2: L_D(eBCH_16, eBCH_51) CONTROL (N=2,000 paired Exact C CVP + Variational CVP)
    # =========================================================================
    print(f"\n--- CONTROL 2: L_D(eBCH_16, eBCH_51) (N={N_PTS:,}) ---", flush=True)
    X_ld = np.ascontiguousarray(U_ld @ lats["L_D"]["B"].T, dtype=np.float64)
    t_ex = time.perf_counter()
    d2_ld_ex, V_ld_ex, nd_ld_ex = lb.exact_cvp_ld(lib_exact, lats["L_D"], X_ld)
    dt_ld_ex = time.perf_counter() - t_ex
    for i in range(0, N_PTS, 10):
        assert lats["L_D"]["in_lattice"](V_ld_ex[i])
    st_ld_ex = summarize_stage(d2_ld_ex, lats["L_D"]["scale"])
    print(f"  [L_D   EXACT] G={st_ld_ex['G_mean']:.7f} +- {st_ld_ex['G_se']:.7f} ({dt_ld_ex:.2f}s)", flush=True)

    res_ld_var = decode_chunked_generic(
        lib_var, "L_D", lats["L_D"]["G0"], lats["L_D"]["scale"],
        ensembles["L_D"], banks["L_D"], U_ld, DECODER_CFG, chunk_size=200
    )
    assert np.all(d2_ld_ex <= res_ld_var["d2"] + 1e-10), "L_D soundness violation!"
    for i in range(0, N_PTS, 10):
        assert lats["L_D"]["in_lattice"](lats["L_D"]["B"] @ res_ld_var["Z"][i])
    slack_ld_arr = (res_ld_var["d2"] - d2_ld_ex) / lats["L_D"]["scale"]
    slack_ld_mean = float(np.mean(slack_ld_arr))
    slack_ld_se = float(np.std(slack_ld_arr, ddof=1) / math.sqrt(N_PTS))
    hits_ld = int(np.sum(np.abs(res_ld_var["d2"] - d2_ld_ex) < 1e-8))
    print(
        f"  [L_D   SLACK] Delta_dec = {slack_ld_mean:+.7f} +- {slack_ld_se:.7f} | "
        f"exact_hits = {hits_ld}/{N_PTS} ({100.0*hits_ld/N_PTS:.2f}%)",
        flush=True,
    )

    # Save controls right away
    np.savez_compressed(
        COMP_DIR / "controls_2k_samples.npz",
        U_bw=U_bw, Z_bw_var=res_bw_var["Z"], d2_bw_var=res_bw_var["d2"], d2_bw_exact=d2_bw_ex, V_bw_exact=V_bw_ex,
        U_ld=U_ld, Z_ld_var=res_ld_var["Z"], d2_ld_var=res_ld_var["d2"], d2_ld_exact=d2_ld_ex, V_ld_exact=V_ld_ex,
    )

    # =========================================================================
    # RUN 3: Ne_64 CERTIFIED VARIATIONAL UPPER BOUND (N=2,000, Identical Generic + Stage-5 Schur32!)
    # =========================================================================
    print(f"\n--- TARGET: Ne_64 (N={N_PTS:,}, Identical Generic 64D Decoder) ---", flush=True)
    res_ne_gen = decode_chunked_generic(
        lib_var, "Ne_64", lats["Ne_64"]["G0"], lats["Ne_64"]["scale"],
        ensembles["Ne_64"], banks["Ne_64"], U_ne, DECODER_CFG, chunk_size=200
    )
    st_ne_s1 = summarize_stage(res_ne_gen["s1"], lats["Ne_64"]["scale"])
    st_ne_s2 = summarize_stage(res_ne_gen["s2"], lats["Ne_64"]["scale"])
    st_ne_s3 = summarize_stage(res_ne_gen["s3"], lats["Ne_64"]["scale"])
    st_ne_s4 = summarize_stage(res_ne_gen["d2"], lats["Ne_64"]["scale"])
    print(
        f"  [Ne_64 GENERIC S4] RIGOROUS SOUND UB: G_UB = {st_ne_s4['G_mean']:.7f} +- {st_ne_s4['G_se']:.7f} | "
        f"vs Zador: {st_ne_s4['gap_vs_zador']:+.7f} ({st_ne_s4['z_vs_zador']:+.2f}s) | "
        f"vs Ordentlich: {st_ne_s4['gap_vs_ordentlich']:+.7f} ({st_ne_s4['z_vs_ordentlich']:+.2f}s)",
        flush=True,
    )

    # Stage 5 Bonus: 2-basis 32D+32D Schur-Split CVP refinement on top-40% highest-d2 points of Ne_64!
    # Every improved z_hat is still a certified integer vector in Z^64 scored directly against canonical G0!
    print("\n--- STAGE 5 BONUS: 2-Basis 32D+32D Schur-Split CVP on Top-40% Residual Ne_64 Points ---", flush=True)
    t_s5 = time.perf_counter()
    ens_H32 = lb.generate_bkz_ensemble(lib_var, lats["Ne_64"]["H32"], K=2, seed=404, bkz_schedule=[(32, 4, 2_000_000, 0.0)])
    ens_S32 = lb.generate_bkz_ensemble(lib_var, lats["Ne_64"]["S32"], K=2, seed=505, bkz_schedule=[(32, 4, 2_000_000, 0.0)])
    Z_ne_final = res_ne_gen["Z"].copy()
    d2_ne_final = res_ne_gen["d2"].copy()
    n_top = int(0.40 * N_PTS)  # top 800 highest-residual points
    top_idx = np.argsort(d2_ne_final)[-n_top:]
    U_top = np.ascontiguousarray(U_ne[top_idx], dtype=np.float64)
    Z_top = np.ascontiguousarray(Z_ne_final[top_idx], dtype=np.int64)
    d2_top = np.ascontiguousarray(d2_ne_final[top_idx], dtype=np.float64)
    total_leaves_s5 = 0
    total_inodes_s5 = 0
    for k in range(2):
        leaves = np.zeros(n_top, dtype=np.uint64)
        inodes = np.zeros(n_top, dtype=np.uint64)
        tk = time.perf_counter()
        lib_var.decode_ne64_schur32_batch(
            lats["Ne_64"]["G0"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_H32["G_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_H32["U_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_H32["Uinv_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_S32["G_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_S32["U_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ens_S32["Uinv_all"][k].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            lats["Ne_64"]["M_schur"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            n_top, U_top.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            5.20, 1.15, 1.00, 0.12, 3_500_000, 600,
            Z_top.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2_top.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            leaves.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            inodes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        total_leaves_s5 += int(np.sum(leaves))
        total_inodes_s5 += int(np.sum(inodes))
        Z_ne_final[top_idx] = Z_top
        d2_ne_final[top_idx] = d2_top
        st_k = summarize_stage(d2_ne_final, lats["Ne_64"]["scale"])
        print(
            f"  [Ne_64 SCHUR32 {k+1}/2] G_UB = {st_k['G_mean']:.7f} +- {st_k['G_se']:.7f} | "
            f"vs Zador: {st_k['gap_vs_zador']:+.7f} ({st_k['z_vs_zador']:+.2f}s) | {time.perf_counter()-tk:.1f}s",
            flush=True,
        )
    dt_s5 = time.perf_counter() - t_s5

    # Exact canonical G0 re-score verification on ALL 2,000 final Ne_64 points!
    G0_ne_f = lats["Ne_64"]["G0"].astype(np.float64)
    diff_ne = U_ne - Z_ne_final.astype(np.float64)
    d2_ne_recheck = np.einsum("ni,ij,nj->n", diff_ne, G0_ne_f, diff_ne)
    max_ne_err = float(np.max(np.abs(d2_ne_recheck - d2_ne_final)))
    assert max_ne_err < 1e-10
    assert np.all(d2_ne_final <= res_ne_gen["d2"] + 1e-12)
    s5_improved_pts = int(np.sum(d2_ne_final < res_ne_gen["d2"] - 1e-9))

    st_ne_s5 = summarize_stage(d2_ne_final, lats["Ne_64"]["scale"])
    zf_ne_gen = zamir_feder_whiteness_gram(lats["Ne_64"]["G0"], U_ne, res_ne_gen["Z"])
    zf_ne_fin = zamir_feder_whiteness_gram(lats["Ne_64"]["G0"], U_ne, Z_ne_final)
    assert abs(zf_ne_fin["mean_e_norm2_check"] - float(np.mean(d2_ne_final))) < 1e-10

    # Save ALL 2,000 Ne_64 samples (u, z_hat_generic, z_hat_final, d2) for independent 4B-Verify re-scoring!
    np.savez_compressed(
        COMP_DIR / "ne64_var_2k_samples.npz",
        U_pts=U_ne,
        Z_hat_generic=res_ne_gen["Z"],
        d2_generic=res_ne_gen["d2"],
        Z_hat=Z_ne_final,
        d2_final=d2_ne_final,
        d2_stage1=res_ne_gen["s1"],
        d2_stage2=res_ne_gen["s2"],
        d2_stage3=res_ne_gen["s3"],
        G0=lats["Ne_64"]["G0"],
    )

    swap_after = lb.get_swap_used_mb()
    swap_delta = round(swap_after - swap_before, 2)
    elapsed_sec = round(time.perf_counter() - t_all, 2)

    # Diagnostic de-slacked estimates (explicitly NOT rigorous bounds — only diagnostic!)
    deslack_via_bw = st_ne_s4["G_mean"] - slack_bw_mean
    deslack_via_bw_se = math.sqrt(st_ne_s4["G_se"] ** 2 + slack_bw_se ** 2)
    deslack_via_ld = st_ne_s4["G_mean"] - slack_ld_mean
    deslack_via_ld_se = math.sqrt(st_ne_s4["G_se"] ** 2 + slack_ld_se ** 2)

    receipt = {
        "deliverable": "4B-i Part 2: Certified N=2,000 Variational UB on Ne_64 + Paired Exact-CVP Controls",
        "N_pts": N_PTS,
        "seed_base": SEED_TORUS,
        "benchmarks": {
            "G_B64": lb.G_B64,
            "G_Zador_64": lb.G_ZADOR_64,
            "G_Ordentlich_II5_64": lb.G_ORDENTLICH_II5_64,
            "Ne_64_scale_exact": "64 * sqrt(3)",
            "Ne_64_scale_float": lats["Ne_64"]["scale"],
            "BW_64_Delta6_scale_exact": "512 * sqrt(2)",
            "BW_64_Delta6_scale_float": lats["BW_64"]["scale"],
            "L_D_scale_exact": "64 * 2^(31/16)",
            "L_D_scale_float": lats["L_D"]["scale"],
        },
        "decoder_config_identical_generic": DECODER_CFG,
        "ensembles": {
            nm: {
                "K_bases": DECODER_CFG["K_bases"],
                "max_abs_U": ensembles[nm]["max_abs_U"],
                "max_abs_Uinv": ensembles[nm]["max_abs_Uinv"],
                "B0_mean": round(ensembles[nm]["B0_mean"], 4),
                "Blast_mean": round(ensembles[nm]["Blast_mean"], 4),
                "bkz_sec": ensembles[nm]["sec"],
                "bank": bank_info[nm],
            }
            for nm in ("BW_64", "L_D", "Ne_64")
        },
        "unit_tests_20pt_basis_to_exact_cvp": unit_test_receipt,
        "controls": {
            "BW_64_Delta6": {
                "exact_cvp": {**st_bw_ex, "sec": round(dt_bw_ex, 2), "total_nodes": nd_bw_ex},
                "variational_stages": {
                    "stage1_babai": summarize_stage(res_bw_var["s1"], lats["BW_64"]["scale"]),
                    "stage2_klein_1opt": summarize_stage(res_bw_var["s2"], lats["BW_64"]["scale"]),
                    "stage3_multibasis_se": summarize_stage(res_bw_var["s3"], lats["BW_64"]["scale"]),
                    "stage4_final_2opt": summarize_stage(res_bw_var["d2"], lats["BW_64"]["scale"]),
                },
                "paired_decoder_slack": {
                    "Delta_dec_mean": slack_bw_mean,
                    "Delta_dec_se": slack_bw_se,
                    "exact_hits": hits_bw,
                    "exact_hit_rate": round(hits_bw / N_PTS, 4),
                    "max_soundness_violation": float(np.max(d2_bw_ex - res_bw_var["d2"])),
                },
                "var_sec": res_bw_var["sec"],
                "var_total_nodes": int(np.sum(res_bw_var["nodes"])),
            },
            "L_D_eBCH16_eBCH51": {
                "exact_cvp": {**st_ld_ex, "sec": round(dt_ld_ex, 2), "total_nodes": nd_ld_ex},
                "variational_stages": {
                    "stage1_babai": summarize_stage(res_ld_var["s1"], lats["L_D"]["scale"]),
                    "stage2_klein_1opt": summarize_stage(res_ld_var["s2"], lats["L_D"]["scale"]),
                    "stage3_multibasis_se": summarize_stage(res_ld_var["s3"], lats["L_D"]["scale"]),
                    "stage4_final_2opt": summarize_stage(res_ld_var["d2"], lats["L_D"]["scale"]),
                },
                "paired_decoder_slack": {
                    "Delta_dec_mean": slack_ld_mean,
                    "Delta_dec_se": slack_ld_se,
                    "exact_hits": hits_ld,
                    "exact_hit_rate": round(hits_ld / N_PTS, 4),
                    "max_soundness_violation": float(np.max(d2_ld_ex - res_ld_var["d2"])),
                },
                "var_sec": res_ld_var["sec"],
                "var_total_nodes": int(np.sum(res_ld_var["nodes"])),
            },
        },
        "Ne_64_RIGOROUS_SOUND_UPPER_BOUND": {
            "status": "RIGOROUS_ONE_SIDED_VARIATIONAL_UPPER_BOUND_SUBJECT_ONLY_TO_MC_SE",
            "stage1_babai": st_ne_s1,
            "stage2_klein_1opt": st_ne_s2,
            "stage3_multibasis_se": st_ne_s3,
            "stage4_generic_final_2opt": st_ne_s4,
            "stage5_schur32_bonus_final": {
                **st_ne_s5,
                "refined_subset_size": n_top,
                "improved_points": s5_improved_pts,
                "schur32_sec": round(dt_s5, 2),
                "schur32_total_leaves": total_leaves_s5,
                "schur32_total_inner_nodes": total_inodes_s5,
            },
            "generic_var_sec": res_ne_gen["sec"],
            "generic_var_total_nodes": int(np.sum(res_ne_gen["nodes"])),
            "max_canonical_gram_rescore_err": max_ne_err,
            "zamir_feder_whiteness_generic": zf_ne_gen,
            "zamir_feder_whiteness_final": zf_ne_fin,
            "clears_zador_by_3se_generic": bool(st_ne_s4["z_vs_zador"] <= -3.0),
            "clears_zador_by_3se_schur32": bool(st_ne_s5["z_vs_zador"] <= -3.0),
            "clears_ordentlich_by_3se_generic": bool(st_ne_s4["z_vs_ordentlich"] <= -3.0),
        },
        "DIAGNOSTIC_ONLY_NOT_A_RIGOROUS_BOUND_deslacked_Ne64": {
            "warning": "DIAGNOSTIC HEURISTIC ONLY — subtracting control decoder slack is NOT a rigorous bound!",
            "using_BW64_slack": {
                "G_est": deslack_via_bw,
                "se": deslack_via_bw_se,
                "gap_vs_zador": deslack_via_bw - lb.G_ZADOR_64,
                "z_vs_zador": (deslack_via_bw - lb.G_ZADOR_64) / deslack_via_bw_se,
            },
            "using_LD_slack": {
                "G_est": deslack_via_ld,
                "se": deslack_via_ld_se,
                "gap_vs_zador": deslack_via_ld - lb.G_ZADOR_64,
                "z_vs_zador": (deslack_via_ld - lb.G_ZADOR_64) / deslack_via_ld_se,
            },
        },
        "resources": {
            "n_cores": 1,
            "gpu_used": False,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta,
            "elapsed_sec": elapsed_sec,
        },
        "sample_files": {
            "ne64_samples_npz": str(COMP_DIR / "ne64_var_2k_samples.npz"),
            "controls_samples_npz": str(COMP_DIR / "controls_2k_samples.npz"),
        },
    }

    out_path = COMP_DIR / "ne64_var_2k_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"DELIVERABLE 2 COMPLETE in {elapsed_sec:.1f}s | Swap: {swap_before:.2f} -> {swap_after:.2f} MiB (delta {swap_delta:+.2f} MiB)")
    print(f"  [BW_64] Exact={st_bw_ex['G_mean']:.7f} | Var={receipt['controls']['BW_64_Delta6']['variational_stages']['stage4_final_2opt']['G_mean']:.7f} | Delta_dec={slack_bw_mean:+.7f}+-{slack_bw_se:.7f} ({100*hits_bw/N_PTS:.1f}% exact)")
    print(f"  [L_D  ] Exact={st_ld_ex['G_mean']:.7f} | Var={receipt['controls']['L_D_eBCH16_eBCH51']['variational_stages']['stage4_final_2opt']['G_mean']:.7f} | Delta_dec={slack_ld_mean:+.7f}+-{slack_ld_se:.7f} ({100*hits_ld/N_PTS:.1f}% exact)")
    print(f"  [Ne_64 GENERIC S4] RIGOROUS SOUND UB = {st_ne_s4['G_mean']:.7f} +- {st_ne_s4['G_se']:.7f} (vs Zador: {st_ne_s4['gap_vs_zador']:+.7f}, {st_ne_s4['z_vs_zador']:+.2f}s)")
    print(f"  [Ne_64 SCHUR32 S5] RIGOROUS SOUND UB = {st_ne_s5['G_mean']:.7f} +- {st_ne_s5['G_se']:.7f} (vs Zador: {st_ne_s5['gap_vs_zador']:+.7f}, {st_ne_s5['z_vs_zador']:+.2f}s)")
    print(f"  [Ne_64 ZF Whiteness] cond_W={zf_ne_fin['cond_W']:.4f}, amgm={zf_ne_fin['amgm_whitening_headroom']:.6f}")
    print(f"  [DIAGNOSTIC ONLY] De-slacked via LD = {deslack_via_ld:.7f} +- {deslack_via_ld_se:.7f} ({(deslack_via_ld-lb.G_ZADOR_64)/deslack_via_ld_se:+.2f}s vs Zador)")
    print(f"  Saved: {out_path}")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
