#!/usr/bin/env python3
"""
Phase A2 Benchmark (Pincer 4B-ii Kill/Promotion Gate):
Certified N=2,000 Variational Upper-Bound NSM Evaluation of 4B-Alg's Top 3 Zero-Schur
Coprime CRT Eisenstein 64D Lattices from alg/eisenstein_candidates.json:
  1. crt_m1_b_pless36_cap44_minA4  (gamma=6.0145, det G0 = 2^20 * 3^68, Z[omega]-module with W)
  2. crt_m2_12_pless36_cap53       (gamma=5.8210, det G0 = 2^4  * 3^80)
  3. crt_m1_a_hamming3_paley29     (gamma=5.7832, det G0 = 2^68 * 3^40, Z[omega]-module with W)

Strictly inside scratch/thm_4b_64d_wall/comp/, <= 2 CPU cores (OMP/OPENBLAS/VECLIB=1),
< 500 MiB RAM, 0 GPU, swap monitored before/after.
Exact-Z verifies every G0 (symmetry, evenness, exact-Q LDL^T PD, Bareiss det == 2^e2 * 3^e3,
exact scale_factor = 64 * det(G0)^(1/64)) and every W (W^T G0 W == G0, W^3 == I, W^2+W+I == 0)
plus every BKZ-44 basis U_k (U_k^T G0 U_k == G_k, U_k @ Uinv_k == I).

Outputs:
  - comp/crt_eisenstein_var_receipt.json
  - comp/crt_eisenstein_var_samples.npz
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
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
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import lattice_bases_64 as lb

COMP_DIR = lb.COMP_DIR
ALG_CAND_PATH = COMP_DIR.parent / "alg" / "eisenstein_candidates.json"

TARGET_NAMES = [
    "crt_m1_b_pless36_cap44_minA4",
    "crt_m2_12_pless36_cap53",
    "crt_m1_a_hamming3_paley29",
]

G_BW64_50K = 0.06320454
G_BW64_50K_SE = 0.00001233
G_LD_50K = 0.06253423
G_ZADOR_64 = lb.G_ZADOR_64
G_ORDENTLICH_II5_64 = lb.G_ORDENTLICH_II5_64
GAMMA_BW64 = 4.0 * math.sqrt(2.0)

_WORKER_LIB = None


def _get_worker_lib():
    global _WORKER_LIB
    if _WORKER_LIB is None:
        _WORKER_LIB = lb.load_var_lib()
    return _WORKER_LIB


def _decode_worker(args):
    G0, G_all, U_all, Uinv_all, V_bank, U_chunk, cfg, seed_off = args
    lib = _get_worker_lib()
    nc = U_chunk.shape[0]
    K = G_all.shape[0]
    Uc = np.ascontiguousarray(U_chunk, dtype=np.float64)
    Zc = np.empty((nc, 64), dtype=np.int64)
    d2c = np.empty(nc, dtype=np.float64)
    s1c = np.empty(nc, dtype=np.float64)
    s2c = np.empty(nc, dtype=np.float64)
    s3c = np.empty(nc, dtype=np.float64)
    ndc = np.empty(nc, dtype=np.uint64)
    lib.decode_multibasis_batch_64_v2(
        64, G0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        K, G_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        U_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Uinv_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        len(V_bank), V_bank.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if len(V_bank) > 0 else None,
        nc, Uc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cfg["n_klein"], cfg["klein_s0"], cfg["se_node_cap"], cfg["prune_alpha"], cfg["prune_cadd"],
        cfg["do_2opt"], cfg["do_se_repass"], cfg["n_ils_kicks"], cfg["seed"] + seed_off,
        Zc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d2c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s1c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s2c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s3c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ndc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return Zc, d2c, s1c, s2c, s3c, ndc


def exact_ldlt_pd_q(G_list: list[list[int]]) -> bool:
    n = len(G_list)
    L = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for i in range(n):
        L[i][i] = Fraction(1)
        for j in range(i):
            s = Fraction(G_list[i][j])
            for k in range(j):
                s -= L[i][k] * L[j][k] * D[k]
            L[i][j] = s / D[j]
        diag = Fraction(G_list[i][i])
        for k in range(i):
            diag -= L[i][k] * L[i][k] * D[k]
        if diag <= 0:
            return False
        D[i] = diag
    return True


def exact_verify_candidate(cand: dict) -> tuple[np.ndarray, np.ndarray | None, float, dict]:
    """100% exact-Z verification of G0, Bareiss det == 2^e2 * 3^e3, exact-Q PD, scale_factor, and optional W."""
    t0 = time.perf_counter()
    G_list = cand["G0"]
    assert len(G_list) == 64 and all(len(r) == 64 for r in G_list)
    assert all(G_list[i][j] == G_list[j][i] for i in range(64) for j in range(64))
    assert all(G_list[i][i] > 0 and (G_list[i][i] % 2 == 0) for i in range(64))
    assert exact_ldlt_pd_q(G_list), f"Not PD: {cand['name']}"

    det_exact = lb.bareiss_det_exact(G_list)
    e2 = int(cand["det_G0_exp2"])
    e3 = int(cand["det_G0_exp3"])
    expected_det = (1 << e2) * (3 ** e3)
    assert det_exact == expected_det, f"Bareiss det mismatch on {cand['name']}: {det_exact} != {expected_det}"
    assert str(det_exact) == str(cand["det_G0_exact"])

    # Exact scale factor = 64 * (2^e2 * 3^e3)^(1/64)
    scale_exact = 64.0 * math.exp((e2 * math.log(2.0) + e3 * math.log(3.0)) / 64.0)
    assert abs(scale_exact - float(cand["scale_factor"])) < 1e-12
    gamma_exact = float(cand["d_min_sq"]) / (scale_exact / 64.0)
    assert abs(gamma_exact - float(cand["gamma"])) < 1e-12

    G0 = np.ascontiguousarray(np.array(G_list, dtype=np.int64))
    W_np = None
    w_info = {"present": False}
    if cand.get("omega_automorphism_W") is not None:
        W_list = cand["omega_automorphism_W"]
        W_np = np.ascontiguousarray(np.array(W_list, dtype=np.int64))
        # Exact Python bigint check of W^T G0 W == G0, W^3 == I, W^2 + W + I == 0, and exact inverse W^{-1} == W^2!
        W_inv = lb.verify_unimodular_gram_exact(G0, W_np, G0)
        W2 = W_np @ W_np
        I64 = np.eye(64, dtype=np.int64)
        assert np.array_equal(W2, W_inv), "W^2 != W^{-1}"
        assert np.array_equal(W2 + W_np + I64, np.zeros((64, 64), dtype=np.int64)), "W^2 + W + I != 0"
        assert np.array_equal(W2 @ W_np, I64), "W^3 != I"
        w_info = {
            "present": True,
            "WT_G0_W_eq_G0_exact": True,
            "W3_eq_I_exact": True,
            "W2_plus_W_plus_I_eq_0_exact": True,
            "max_abs_W": int(np.max(np.abs(W_np))),
            "max_abs_W2": int(np.max(np.abs(W2))),
        }

    return G0, W_np, scale_exact, {
        "pass": True,
        "symmetric_even_pd_exact": True,
        "det_formula": cand["det_formula"],
        "bareiss_det_matches_2e2_3e3": True,
        "det_G0_exact": str(det_exact),
        "scale_factor_exact": scale_exact,
        "d_min_sq": int(cand["d_min_sq"]),
        "gamma_exact": gamma_exact,
        "gamma_gt_BW64": bool(gamma_exact > GAMMA_BW64),
        "omega_W_check": w_info,
        "verify_sec": round(time.perf_counter() - t0, 2),
    }


def build_ensemble_with_optional_W(
    lib_var, G0: np.ndarray, W_np: np.ndarray | None, K_total: int, seed: int, bkz_sched: list,
    d_min_sq: int, max_bank: int = 4000, use_W_expansion: bool = False,
) -> tuple[dict, np.ndarray, dict]:
    """Build K_total exact-Z verified BKZ-44 bases. By default (use_W_expansion=False) builds K_total
    independent BKZ-44 bases for symmetric cross-candidate evaluation; when use_W_expansion=True and
    W is present, generates K_total // 3 independent bases expanded by {I, W, W^2}.
    """
    t0 = time.perf_counter()
    if use_W_expansion and W_np is not None and (K_total % 3 == 0):
        K_base = K_total // 3
        ens_base = lb.generate_bkz_ensemble(lib_var, G0, K=K_base, seed=seed, bkz_schedule=bkz_sched)
        W2 = np.ascontiguousarray(W_np @ W_np, dtype=np.int64)
        I64 = np.eye(64, dtype=np.int64)
        W_pows = [(I64, I64), (W_np, W2), (W2, W_np)]  # (W^r, (W^r)^{-1})

        G_all = np.empty((K_total, 64, 64), dtype=np.int64)
        U_all = np.empty((K_total, 64, 64), dtype=np.int64)
        Uinv_all = np.empty((K_total, 64, 64), dtype=np.int64)
        B_all = np.empty((K_total, 64), dtype=np.float64)
        idx = 0
        for r, (Wr, Wr_inv) in enumerate(W_pows):
            for k in range(K_base):
                Uk = np.ascontiguousarray(Wr @ ens_base["U_all"][k], dtype=np.int64)
                Uinvk = np.ascontiguousarray(ens_base["Uinv_all"][k] @ Wr_inv, dtype=np.int64)
                Gk = ens_base["G_all"][k]
                # Exact-Z verify EVERY expanded basis!
                Uinv_chk = lb.verify_unimodular_gram_exact(G0, Uk, Gk)
                assert np.array_equal(Uinv_chk, Uinvk)
                G_all[idx] = Gk
                U_all[idx] = Uk
                Uinv_all[idx] = Uinvk
                B_all[idx] = ens_base["B_all"][k]
                idx += 1
        ens = {
            "G_all": np.ascontiguousarray(G_all, dtype=np.int64),
            "U_all": np.ascontiguousarray(U_all, dtype=np.int64),
            "Uinv_all": np.ascontiguousarray(Uinv_all, dtype=np.int64),
            "B_all": B_all,
            "used_W_3x_expansion": True,
            "K_base_independent": K_base,
            "K_total": K_total,
            "max_abs_U": int(np.max(np.abs(U_all))),
            "max_abs_Uinv": int(np.max(np.abs(Uinv_all))),
            "B0_mean": float(np.mean(B_all[:, 0])),
            "Blast_mean": float(np.mean(B_all[:, -1])),
            "sec": round(time.perf_counter() - t0, 2),
        }
    else:
        ens = lb.generate_bkz_ensemble(lib_var, G0, K=K_total, seed=seed, bkz_schedule=bkz_sched)
        ens["used_W_3x_expansion"] = False
        ens["K_base_independent"] = K_total
        ens["K_total"] = K_total

    # Harvest minimal vectors across all K_total bases (automatically includes W/W^2 orbit images!)
    bank, binfo = lb.harvest_short_bank(
        lib_var, G0, ens, float(d_min_sq) + 0.5,
        per_basis_max=1000, node_cap=1_000_000, prune_alpha=1.20, max_total=max_bank,
    )
    return ens, bank, binfo


def zamir_feder_whiteness_gram(G0: np.ndarray, U_pts: np.ndarray, Z_hat: np.ndarray) -> dict[str, float]:
    d = G0.shape[0]
    L = np.linalg.cholesky(G0.astype(np.float64))
    diff = U_pts - Z_hat.astype(np.float64)
    E = diff @ L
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


def summarize_stage(arr: np.ndarray, scale: float) -> dict[str, float]:
    g = arr / scale
    m = float(np.mean(g))
    se = float(np.std(g, ddof=1) / math.sqrt(len(g)))
    se_bw_comb = math.sqrt(se ** 2 + G_BW64_50K_SE ** 2)
    return {
        "G_mean": m,
        "G_se": se,
        "gap_vs_BW64": m - G_BW64_50K,
        "z_vs_BW64_combined": (m - G_BW64_50K) / se_bw_comb,
        "gap_vs_zador": m - G_ZADOR_64,
        "z_vs_zador": (m - G_ZADOR_64) / se,
        "gap_vs_ordentlich": m - G_ORDENTLICH_II5_64,
        "z_vs_ordentlich": (m - G_ORDENTLICH_II5_64) / se,
    }


def main() -> None:
    t_all = time.perf_counter()
    swap_before = lb.get_swap_used_mb()
    N_PTS = 2000
    N_WORKERS = 2
    SEED_BASE = 2026120942

    print(f"=== PHASE A2: CERTIFIED N={N_PTS:,} VARIATIONAL CVP ON TOP 3 CRT EISENSTEIN LATTICES (2 cores, swap={swap_before:.2f} MiB) ===", flush=True)

    cand_doc = json.loads(ALG_CAND_PATH.read_text(encoding="utf-8"))
    cand_map = {c["name"]: c for c in cand_doc["candidates"]}
    for nm in TARGET_NAMES:
        assert nm in cand_map, f"Missing target {nm} in {ALG_CAND_PATH}"

    DECODER_CFG = {
        "K_bases": 24,
        "bkz_schedule": [(28, 4, 250_000, 0.70), (38, 3, 500_000, 1.05), (44, 2, 800_000, 1.25)],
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

    lib_var = lb.load_var_lib()
    results = {}
    npz_payload: dict[str, np.ndarray] = {}

    with mp_proc.Pool(N_WORKERS) as pool:
        for idx_c, name in enumerate(TARGET_NAMES):
            cand = cand_map[name]
            print(f"\n--- [{idx_c+1}/3] {name} ({cand['det_formula']}, gamma={cand['gamma']:.4f}) ---", flush=True)
            G0, W_np, scale_exact, ver_info = exact_verify_candidate(cand)
            print(
                f"  [EXACT-Z PASS] det={ver_info['det_formula']}, scale={scale_exact:.6f}, "
                f"gamma={ver_info['gamma_exact']:.6f} (>BW64: {ver_info['gamma_gt_BW64']}), "
                f"W_present={ver_info['omega_W_check']['present']} ({ver_info['verify_sec']}s)",
                flush=True,
            )

            ens, bank, binfo = build_ensemble_with_optional_W(
                lib_var, G0, W_np, DECODER_CFG["K_bases"], seed=400 + idx_c * 37,
                bkz_sched=DECODER_CFG["bkz_schedule"], d_min_sq=ver_info["d_min_sq"],
                max_bank=DECODER_CFG["bank_max_total"],
            )
            print(
                f"  [ENSEMBLE] K={ens['K_total']} (W_3x={ens['used_W_3x_expansion']}, base={ens['K_base_independent']}), "
                f"max|U|={ens['max_abs_U']}, max|Uinv|={ens['max_abs_Uinv']}, B0={ens['B0_mean']:.2f}, "
                f"B63={ens['Blast_mean']:.2f}, bank={binfo['n_bank']} ({ens['sec']}s)",
                flush=True,
            )

            rng = np.random.default_rng(SEED_BASE + idx_c + 1)
            U_pts = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(N_PTS, 64)), dtype=np.float64)

            # Split into 2 workers (5 chunks of 200 per worker -> progress prints every 400 pts!)
            Z_out = np.empty((N_PTS, 64), dtype=np.int64)
            d2_out = np.empty(N_PTS, dtype=np.float64)
            s1 = np.empty(N_PTS, dtype=np.float64)
            s2 = np.empty(N_PTS, dtype=np.float64)
            s3 = np.empty(N_PTS, dtype=np.float64)
            nodes = np.empty(N_PTS, dtype=np.uint64)

            t_dec = time.perf_counter()
            step = 400  # 200 pts per worker per batch
            for start in range(0, N_PTS, step):
                end = min(N_PTS, start + step)
                mid = start + (end - start) // 2
                jobs = [
                    (G0, ens["G_all"], ens["U_all"], ens["Uinv_all"], bank, U_pts[start:mid], DECODER_CFG, start),
                    (G0, ens["G_all"], ens["U_all"], ens["Uinv_all"], bank, U_pts[mid:end], DECODER_CFG, mid),
                ]
                outs = pool.map(_decode_worker, jobs)
                Z_out[start:mid], d2_out[start:mid], s1[start:mid], s2[start:mid], s3[start:mid], nodes[start:mid] = outs[0]
                Z_out[mid:end], d2_out[mid:end], s1[mid:end], s2[mid:end], s3[mid:end], nodes[mid:end] = outs[1]

                g_cur = d2_out[:end] / scale_exact
                gm = float(np.mean(g_cur))
                gse = float(np.std(g_cur, ddof=1) / math.sqrt(end))
                dt = time.perf_counter() - t_dec
                print(
                    f"    {end:4d}/{N_PTS} | G_UB={gm:.7f} +- {gse:.7f} | "
                    f"vsBW64={gm - G_BW64_50K:+.7f} | vsZad={gm - G_ZADOR_64:+.7f} | {dt:5.1f}s ({dt*1000/end:4.1f} ms/pt wall)",
                    flush=True,
                )
            dec_sec = round(time.perf_counter() - t_dec, 2)

            # Independent canonical G0 exact float64 re-score check on ALL N_PTS points!
            G0_f = G0.astype(np.float64)
            diff = U_pts - Z_out.astype(np.float64)
            d2_recheck = np.einsum("ni,ij,nj->n", diff, G0_f, diff)
            max_err = float(np.max(np.abs(d2_recheck - d2_out)))
            assert max_err < 1e-9, f"Rescore mismatch {max_err}"

            st1 = summarize_stage(s1, scale_exact)
            st2 = summarize_stage(s2, scale_exact)
            st3 = summarize_stage(s3, scale_exact)
            st4 = summarize_stage(d2_out, scale_exact)
            zf = zamir_feder_whiteness_gram(G0, U_pts, Z_out)
            assert abs(zf["mean_e_norm2_check"] - float(np.mean(d2_out))) < 1e-9

            beats_bw64_3se = bool(st4["z_vs_BW64_combined"] <= -3.0)
            beats_ordentlich_3se = bool(st4["z_vs_ordentlich"] <= -3.0)
            beats_zador_3se = bool(st4["z_vs_zador"] <= -3.0)

            print(
                f"  [DONE {name}] RIGOROUS SOUND UB: G_UB={st4['G_mean']:.7f} +- {st4['G_se']:.7f} | "
                f"vs BW64: {st4['gap_vs_BW64']:+.7f} ({st4['z_vs_BW64_combined']:+.2f}s) | "
                f"vs Zador: {st4['gap_vs_zador']:+.7f} ({st4['z_vs_zador']:+.2f}s) | "
                f"vs Ord: {st4['gap_vs_ordentlich']:+.7f} ({st4['z_vs_ordentlich']:+.2f}s) | "
                f"ZF cond_W={zf['cond_W']:.4f}",
                flush=True,
            )

            results[name] = {
                "name": name,
                "family": cand["family"],
                "description": cand["description"],
                "is_Z_omega_module": bool(cand["is_Z_omega_module"]),
                "exact_z_verification": ver_info,
                "ensemble": {
                    "K_total": ens["K_total"],
                    "K_base_independent": ens["K_base_independent"],
                    "used_W_3x_expansion": ens["used_W_3x_expansion"],
                    "max_abs_U": ens["max_abs_U"],
                    "max_abs_Uinv": ens["max_abs_Uinv"],
                    "B0_mean": round(ens["B0_mean"], 4),
                    "Blast_mean": round(ens["Blast_mean"], 4),
                    "bkz_sec": ens["sec"],
                    "bank": binfo,
                },
                "status": "RIGOROUS_ONE_SIDED_VARIATIONAL_UPPER_BOUND_SUBJECT_ONLY_TO_MC_SE",
                "stages": {
                    "stage1_babai": st1,
                    "stage2_klein_1opt": st2,
                    "stage3_multibasis_se": st3,
                    "stage4_final_2opt": st4,
                },
                "max_canonical_gram_rescore_err": max_err,
                "zamir_feder_whiteness": zf,
                "var_sec_wall": dec_sec,
                "var_total_nodes": int(np.sum(nodes)),
                "gate_checks": {
                    "gamma_gt_BW64": ver_info["gamma_gt_BW64"],
                    "sound_G_UB_beats_BW64_by_3se": beats_bw64_3se,
                    "sound_G_UB_beats_Ordentlich_by_3se": beats_ordentlich_3se,
                    "sound_G_UB_beats_Zador_by_3se": beats_zador_3se,
                    "pincer_4b_ii_promote": bool(ver_info["gamma_gt_BW64"] and beats_bw64_3se),
                },
            }

            npz_payload[f"{name}__G0"] = G0
            npz_payload[f"{name}__U_pts"] = U_pts
            npz_payload[f"{name}__Z_hat"] = Z_out
            npz_payload[f"{name}__d2"] = d2_out
            npz_payload[f"{name}__d2_s1"] = s1
            npz_payload[f"{name}__d2_s2"] = s2
            npz_payload[f"{name}__d2_s3"] = s3

    np.savez_compressed(COMP_DIR / "crt_eisenstein_var_samples.npz", **npz_payload)

    swap_after = lb.get_swap_used_mb()
    swap_delta = round(swap_after - swap_before, 2)
    elapsed = round(time.perf_counter() - t_all, 2)

    best_name = min(TARGET_NAMES, key=lambda nm: results[nm]["stages"]["stage4_final_2opt"]["G_mean"])
    any_promote = any(results[nm]["gate_checks"]["pincer_4b_ii_promote"] for nm in TARGET_NAMES)

    receipt = {
        "deliverable": "Phase A2 (Pincer 4B-ii Kill/Promotion Gate): Certified N=2,000 Variational UB on Top 3 Coprime CRT Eisenstein 64D Lattices",
        "source_candidates": str(ALG_CAND_PATH),
        "N_pts": N_PTS,
        "n_workers": N_WORKERS,
        "seed_base": SEED_BASE,
        "benchmarks": {
            "G_BW64_50k_exact": G_BW64_50K,
            "G_BW64_50k_se": G_BW64_50K_SE,
            "G_LD_50k_exact": G_LD_50K,
            "G_Zador_64": G_ZADOR_64,
            "G_Ordentlich_II5_64": G_ORDENTLICH_II5_64,
            "BW64_gamma": GAMMA_BW64,
            "reference_control_slacks_same_decoder_N2000": {
                "BW_64_Delta_dec": "+0.0000624 +- 0.0000075 (93.8% exact)",
                "L_D_Delta_dec": "+0.0002000 +- 0.0000155 (85.4% exact)",
            },
        },
        "decoder_config": DECODER_CFG,
        "results": results,
        "best_candidate": {
            "name": best_name,
            "gamma": results[best_name]["exact_z_verification"]["gamma_exact"],
            **results[best_name]["stages"]["stage4_final_2opt"],
        },
        "pincer_4b_ii_verdict": "PROMOTE" if any_promote else "KILL",
        "resources": {
            "n_cores": N_WORKERS,
            "gpu_used": False,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta,
            "elapsed_sec": elapsed,
        },
        "samples_npz": str(COMP_DIR / "crt_eisenstein_var_samples.npz"),
    }

    out_path = COMP_DIR / "crt_eisenstein_var_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 82)
    print(f"PHASE A2 COMPLETE in {elapsed:.1f}s | Verdict={receipt['pincer_4b_ii_verdict']} | Swap: {swap_before:.2f} -> {swap_after:.2f} MiB ({swap_delta:+.2f})")
    for nm in TARGET_NAMES:
        r = results[nm]
        st = r["stages"]["stage4_final_2opt"]
        print(
            f"  {nm:30s} | gamma={r['exact_z_verification']['gamma_exact']:.4f} | "
            f"G_UB={st['G_mean']:.7f}+-{st['G_se']:.7f} | "
            f"vsBW64={st['gap_vs_BW64']:+.7f} ({st['z_vs_BW64_combined']:+6.2f}s) | "
            f"vsZad={st['gap_vs_zador']:+.7f} ({st['z_vs_zador']:+6.2f}s) | "
            f"PROMOTE={r['gate_checks']['pincer_4b_ii_promote']}"
        )
    print(f"  Saved: {out_path}")
    print("=" * 82, flush=True)


def run_symmetric_k24_m1b_update() -> None:
    """Phase C Repair 4B (P1-3 Part B): Re-evaluate crt_m1_b_pless36_cap44_minA4 on the EXACT SAME
    N=2,000 torus points with 24 INDEPENDENT BKZ-44 bases + up to 4,000 norm-24 bank vectors
    (matching crt_m2_12_pless36_cap53's exact budget), preserving the prior 8x3 W-expanded comparison.
    """
    t_all = time.perf_counter()
    swap_before = lb.get_swap_used_mb()
    N_PTS = 2000
    N_WORKERS = 2
    SEED_BASE = 2026120942
    name = "crt_m1_b_pless36_cap44_minA4"

    print(f"=== PHASE C SYMMETRIC K=24 INDEPENDENT-BASIS CHECK ON {name} (N={N_PTS:,}, 2 cores, swap={swap_before:.2f} MiB) ===", flush=True)
    cand_doc = json.loads(ALG_CAND_PATH.read_text(encoding="utf-8"))
    cand_map = {c["name"]: c for c in cand_doc["candidates"]}
    cand = cand_map[name]

    rec_path = COMP_DIR / "crt_eisenstein_var_receipt.json"
    npz_path = COMP_DIR / "crt_eisenstein_var_samples.npz"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    old_smp = dict(np.load(npz_path))

    DECODER_CFG = rec["decoder_config"]
    lib_var = lb.load_var_lib()
    G0, W_np, scale_exact, ver_info = exact_verify_candidate(cand)
    assert np.array_equal(G0, old_smp[f"{name}__G0"]), "G0 mismatch vs saved samples!"

    # Reproduce exact same U_pts from SEED_BASE + 1 and assert bit-for-bit equality!
    rng = np.random.default_rng(SEED_BASE + 1)
    U_pts = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(N_PTS, 64)), dtype=np.float64)
    assert np.array_equal(U_pts, old_smp[f"{name}__U_pts"]), "U_pts mismatch!"

    # Build 24 INDEPENDENT BKZ-44 bases (use_W_expansion=False, exact same budget as crt_m2_12_pless36_cap53!)
    ens, bank, binfo = build_ensemble_with_optional_W(
        lib_var, G0, W_np, DECODER_CFG["K_bases"], seed=400,
        bkz_sched=[tuple(x) for x in DECODER_CFG["bkz_schedule"]],
        d_min_sq=ver_info["d_min_sq"],
        max_bank=DECODER_CFG["bank_max_total"],
        use_W_expansion=False,
    )
    print(
        f"  [ENSEMBLE SYM K=24] K={ens['K_total']} (W_3x={ens['used_W_3x_expansion']}, indep={ens['K_base_independent']}), "
        f"max|U|={ens['max_abs_U']}, max|Uinv|={ens['max_abs_Uinv']}, B0={ens['B0_mean']:.2f}, "
        f"B63={ens['Blast_mean']:.2f}, bank={binfo['n_bank']} ({ens['sec']}s)",
        flush=True,
    )

    Z_out = np.empty((N_PTS, 64), dtype=np.int64)
    d2_out = np.empty(N_PTS, dtype=np.float64)
    s1 = np.empty(N_PTS, dtype=np.float64)
    s2 = np.empty(N_PTS, dtype=np.float64)
    s3 = np.empty(N_PTS, dtype=np.float64)
    nodes = np.empty(N_PTS, dtype=np.uint64)

    t_dec = time.perf_counter()
    with mp_proc.Pool(N_WORKERS) as pool:
        step = 400
        for start in range(0, N_PTS, step):
            end = min(N_PTS, start + step)
            mid = start + (end - start) // 2
            jobs = [
                (G0, ens["G_all"], ens["U_all"], ens["Uinv_all"], bank, U_pts[start:mid], DECODER_CFG, start),
                (G0, ens["G_all"], ens["U_all"], ens["Uinv_all"], bank, U_pts[mid:end], DECODER_CFG, mid),
            ]
            outs = pool.map(_decode_worker, jobs)
            Z_out[start:mid], d2_out[start:mid], s1[start:mid], s2[start:mid], s3[start:mid], nodes[start:mid] = outs[0]
            Z_out[mid:end], d2_out[mid:end], s1[mid:end], s2[mid:end], s3[mid:end], nodes[mid:end] = outs[1]
            g_cur = d2_out[:end] / scale_exact
            gm = float(np.mean(g_cur))
            gse = float(np.std(g_cur, ddof=1) / math.sqrt(end))
            dt = time.perf_counter() - t_dec
            print(
                f"    {end:4d}/{N_PTS} | G_UB={gm:.7f} +- {gse:.7f} | "
                f"vsBW64={gm - G_BW64_50K:+.7f} | vsZad={gm - G_ZADOR_64:+.7f} | {dt:5.1f}s",
                flush=True,
            )
    dec_sec = round(time.perf_counter() - t_dec, 2)

    # Canonical G0 exact float64 re-score check
    G0_f = G0.astype(np.float64)
    diff = U_pts - Z_out.astype(np.float64)
    d2_recheck = np.einsum("ni,ij,nj->n", diff, G0_f, diff)
    max_err = float(np.max(np.abs(d2_recheck - d2_out)))
    assert max_err < 1e-9, f"Rescore mismatch {max_err}"

    st1 = summarize_stage(s1, scale_exact)
    st2 = summarize_stage(s2, scale_exact)
    st3 = summarize_stage(s3, scale_exact)
    st4 = summarize_stage(d2_out, scale_exact)
    zf = zamir_feder_whiteness_gram(G0, U_pts, Z_out)
    assert abs(zf["mean_e_norm2_check"] - float(np.mean(d2_out))) < 1e-9

    prior_8x3 = {
        "ensemble": rec["results"][name]["ensemble"],
        "stage4_final_2opt": rec["results"][name]["stages"]["stage4_final_2opt"],
        "zamir_feder_whiteness": rec["results"][name]["zamir_feder_whiteness"],
        "var_sec_wall": rec["results"][name]["var_sec_wall"],
        "gate_checks": rec["results"][name]["gate_checks"],
    }
    # Preserve prior 8x3 samples cleanly in npz, update canonical keys to symmetric K=24 independent run!
    if f"{name}__Z_hat_8x3_W" not in old_smp:
        old_smp[f"{name}__Z_hat_8x3_W"] = old_smp[f"{name}__Z_hat"]
        old_smp[f"{name}__d2_8x3_W"] = old_smp[f"{name}__d2"]
    old_smp[f"{name}__Z_hat"] = Z_out
    old_smp[f"{name}__d2"] = d2_out
    old_smp[f"{name}__d2_s1"] = s1
    old_smp[f"{name}__d2_s2"] = s2
    old_smp[f"{name}__d2_s3"] = s3
    np.savez_compressed(npz_path, **old_smp)

    beats_bw64_3se = bool(st4["z_vs_BW64_combined"] <= -3.0)
    beats_ordentlich_3se = bool(st4["z_vs_ordentlich"] <= -3.0)
    beats_zador_3se = bool(st4["z_vs_zador"] <= -3.0)
    swap_after = lb.get_swap_used_mb()
    swap_delta = round(swap_after - swap_before, 2)
    elapsed = round(time.perf_counter() - t_all, 2)

    rec["results"][name] = {
        "name": name,
        "family": cand["family"],
        "description": cand["description"],
        "is_Z_omega_module": bool(cand["is_Z_omega_module"]),
        "exact_z_verification": ver_info,
        "ensemble": {
            "K_total": ens["K_total"],
            "K_base_independent": ens["K_base_independent"],
            "used_W_3x_expansion": ens["used_W_3x_expansion"],
            "max_abs_U": ens["max_abs_U"],
            "max_abs_Uinv": ens["max_abs_Uinv"],
            "B0_mean": round(ens["B0_mean"], 4),
            "Blast_mean": round(ens["Blast_mean"], 4),
            "bkz_sec": ens["sec"],
            "bank": binfo,
        },
        "status": "RIGOROUS_ONE_SIDED_VARIATIONAL_UPPER_BOUND_SUBJECT_ONLY_TO_MC_SE",
        "stages": {
            "stage1_babai": st1,
            "stage2_klein_1opt": st2,
            "stage3_multibasis_se": st3,
            "stage4_final_2opt": st4,
        },
        "max_canonical_gram_rescore_err": max_err,
        "zamir_feder_whiteness": zf,
        "var_sec_wall": dec_sec,
        "var_total_nodes": int(np.sum(nodes)),
        "gate_checks": {
            "gamma_gt_BW64": ver_info["gamma_gt_BW64"],
            "sound_G_UB_beats_BW64_by_3se": beats_bw64_3se,
            "sound_G_UB_beats_Ordentlich_by_3se": beats_ordentlich_3se,
            "sound_G_UB_beats_Zador_by_3se": beats_zador_3se,
            "pincer_4b_ii_promote": bool(ver_info["gamma_gt_BW64"] and beats_bw64_3se),
        },
        "prior_8x3_W_expanded_comparison": prior_8x3,
    }
    best_name = min(TARGET_NAMES, key=lambda nm: rec["results"][nm]["stages"]["stage4_final_2opt"]["G_mean"])
    rec["best_candidate"] = {
        "name": best_name,
        "gamma": rec["results"][best_name]["exact_z_verification"]["gamma_exact"],
        **rec["results"][best_name]["stages"]["stage4_final_2opt"],
    }
    rec["phase_c_symmetric_k24_m1b_update"] = {
        "note": "Re-evaluated crt_m1_b_pless36_cap44_minA4 with K=24 independent BKZ-44 bases and up to 4,000 bank vectors (symmetric with crt_m2_12_pless36_cap53) on the exact same N=2,000 torus points.",
        "delta_G_vs_8x3_W": st4["G_mean"] - prior_8x3["stage4_final_2opt"]["G_mean"],
        "bank_size_new": binfo["n_bank"],
        "bank_size_prior_8x3": prior_8x3["ensemble"]["bank"]["n_bank"],
        "n_cores": N_WORKERS,
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_delta_mb": swap_delta,
        "elapsed_sec": elapsed,
    }
    rec_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 82)
    print(f"SYMMETRIC K=24 INDEPENDENT CHECK COMPLETE ({elapsed:.1f}s) | Swap: {swap_before:.2f} -> {swap_after:.2f} MiB ({swap_delta:+.2f})")
    print(f"  Prior 8x3 W-expanded : G_UB = {prior_8x3['stage4_final_2opt']['G_mean']:.7f} +- {prior_8x3['stage4_final_2opt']['G_se']:.7f} (z_BW64={prior_8x3['stage4_final_2opt']['z_vs_BW64_combined']:+.2f}s, bank={prior_8x3['ensemble']['bank']['n_bank']})")
    print(f"  Sym K=24 Independent : G_UB = {st4['G_mean']:.7f} +- {st4['G_se']:.7f} (z_BW64={st4['z_vs_BW64_combined']:+.2f}s, bank={binfo['n_bank']})")
    print(f"  Delta G (K24 - 8x3)  : {st4['G_mean'] - prior_8x3['stage4_final_2opt']['G_mean']:+.7f} | PROMOTE={rec['results'][name]['gate_checks']['pincer_4b_ii_promote']}")
    print("=" * 82, flush=True)


if __name__ == "__main__":
    if "--only-symmetric-m1b" in sys.argv:
        run_symmetric_k24_m1b_update()
    else:
        main()
