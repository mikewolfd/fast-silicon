#!/usr/bin/env python3
"""
Deliverable 3 Part 1 (Pincer 4B-iii):
Independent Audit of fs-bu8c (BW64_k3_cliff_iso1) & Wave-2 N>=100,000 Readiness Check.

Strictly inside scratch/thm_4b_64d_wall/comp/, CPU-only, 1 core, 0 GPU.
Independently verifies:
  1. Exact algebraic & numerical tr(S)=0, S_q^2 = I_4 (Clifford Cl_{3,0} anti-commutation),
     exact eigenvalues {-1, -1, +1, +1} per 4x4 block, exact closed-form exp(eps*S_q) = cosh(eps)*I + sinh(eps)*S_q,
     exact det(exp(eps*S)) == 1 (< 1e-14 numerically & identically algebraically), and minimal quartic tr(S^4)==64.
  2. Exact L<->R coordinate-swap antisymmetry S_{q+8} == -S_q and exact CVP isometry d2(+eps, x) == d2(-eps, swap(x)) (< 1e-13).
  3. Exact Zamir-Feder whiteness matrix W = (64 / E||e||^2) E[e e^T] formula, symmetry, trace==64, and eigenvalues.
  4. Single-threaded N=1,000 paired CRN + antithetic probe at eps in {0.28, 0.32, 0.36} (plus k=2 ref at 0.20)
     via scratch/dp_wave1_screens/libbw64_blk4_cvp.so (read-only) to test headroom beyond eps=0.28, check
     MAX_QUAD_OPTS overflow safety (rc==0), and measure exact sec/1k samples for Wave-2 N=100,000 wall-time projection.
"""

from __future__ import annotations

import ctypes
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[4]
COMP_DIR = Path(__file__).resolve().parent
DP_DIR = REPO_ROOT / "scratch" / "dp_wave1_screens"

SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)  # Lambda_6 covol = 2^80 => V^(2/64) = 2^(5/2) = 4*sqrt(2)
G_ZADOR_64 = 0.062525956077785529
G_BW64_50K_REF = 0.06320454
G_BW64_50K_SE = 0.00001233


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else float("nan")


# Independent self-contained RM(1,6)/RM(3,6) builders (zero dependency on research/ imports)
def gf2_rref(rows: list[int]) -> tuple[list[int], list[int]]:
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1:
                x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1:
                    basis[i] ^= x
            basis.append(x)
            pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]


def in_span(v: int, basis: list[int], pivots: list[int]) -> bool:
    x = v
    for b, p in zip(basis, pivots):
        if (x >> p) & 1:
            x ^= b
    return x == 0


def build_rm_rows(r: int, m: int = 6) -> list[int]:
    n = 1 << m
    return [
        sum((1 << x) for x in range(n) if all((x >> k) & 1 for k in comb))
        for deg in range(r + 1)
        for comb in combinations(range(m), deg)
    ]


def enum_linear_masks(basis: list[int]) -> np.ndarray:
    k = len(basis)
    out = np.empty(1 << k, dtype=np.uint64)
    cur = 0
    out[0] = 0
    for step in range(1, 1 << k):
        lsb = (step & -step).bit_length() - 1
        cur ^= basis[lsb]
        out[step] = cur
    return out


RM1_B, RM1_P = gf2_rref(build_rm_rows(1, 6))
RM3_B, RM3_P = gf2_rref(build_rm_rows(3, 6))
RM1_MASKS = enum_linear_masks(RM1_B)
RM15_COL = np.ascontiguousarray(np.array([1 | (a << 1) for a in range(32)], dtype=np.uint32))
Q10_ROWS = [sum((1 << x) for x in range(32) if ((x >> c[0]) & 1) and ((x >> c[1]) & 1)) for c in combinations(range(5), 2)]
Q10_COL = np.ascontiguousarray(np.array([sum((((Q10_ROWS[k] >> a) & 1) << k) for k in range(10)) for a in range(32)], dtype=np.uint32))


def in_lambda6(v: np.ndarray) -> bool:
    a = sum((1 << i) for i in range(64) if int(v[i]) & 1)
    if not in_span(a, RM1_B, RM1_P):
        return False
    b = sum((1 << i) for i in range(64) if ((int(v[i]) - ((a >> i) & 1)) >> 1) & 1)
    return in_span(b, RM3_B, RM3_P) and (int(np.sum(v)) % 8 == 0)


def build_k3_cliff_iso1() -> np.ndarray:
    A1 = np.diag([1.0, -1.0, 1.0, -1.0])
    A2 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.float64)
    A3 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.float64)
    # Exact Clifford Cl_{3,0} relations
    for i, Ai in enumerate((A1, A2, A3)):
        assert np.array_equal(Ai, Ai.T)
        assert np.array_equal(Ai @ Ai, np.eye(4))
        assert np.trace(Ai) == 0.0
        for j, Aj in enumerate((A1, A2, A3)):
            if i < j:
                assert np.array_equal(Ai @ Aj + Aj @ Ai, np.zeros((4, 4)))
    S_blk4 = np.zeros((16, 4, 4), dtype=np.float64)
    for q in range(16):
        q0, q1, q2, q3 = q & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        c1 = 1.0 if ((q0 & q1) ^ q2 ^ q3) == 0 else -1.0
        c2 = 1.0 if ((q0 & q2) ^ q1 ^ q3) == 0 else -1.0
        c3 = 1.0 if ((q1 & q2) ^ q0 ^ q3) == 0 else -1.0
        S_blk4[q] = (c1 * A1 + c2 * A2 + c3 * A3) / math.sqrt(3.0)
    return S_blk4


def build_k2_hybrid_sym_blk4() -> np.ndarray:
    S_nonlin64 = np.array([
        1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) ^ ((x >> 4) & 1) ^ ((x >> 5) & 1)) == 0 else -1.0
        for x in range(64)
    ])
    S_blk4 = np.zeros((16, 4, 4), dtype=np.float64)
    for p in range(32):
        sig = 1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1)) ^ ((p >> 4) & 1)) == 0 else -1.0
        Sp = np.array([[S_nonlin64[2 * p], sig], [sig, S_nonlin64[2 * p + 1]]], dtype=np.float64) / math.sqrt(2.0)
        q = p // 2
        off = 2 * (p % 2)
        S_blk4[q, off : off + 2, off : off + 2] = Sp
    return S_blk4


def expm_sym_exact(S_blk4: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute exact exp(eps*S) and M=exp(2*eps*S) via eigendecomposition (zero scipy!),
    and cross-check closed-form cosh(eps)I + sinh(eps)S when S_q^2 == I_4.
    """
    M_arr = np.zeros((16, 4, 4), dtype=np.float64)
    A_full = np.zeros((64, 64), dtype=np.float64)
    max_eig_sum = 0.0
    max_det_err = 0.0
    max_closed_form_err = 0.0
    is_involutory = True
    logdet_total = 0.0
    for q in range(16):
        Sq = 0.5 * (S_blk4[q] + S_blk4[q].T)
        if np.max(np.abs(Sq @ Sq - np.eye(4))) > 1e-12:
            is_involutory = False
        w, V = np.linalg.eigh(Sq)
        max_eig_sum = max(max_eig_sum, abs(float(np.sum(w))))
        Aq = (V * np.exp(eps * w)[None, :]) @ V.T
        Aq = 0.5 * (Aq + Aq.T)
        Mq = (V * np.exp(2.0 * eps * w)[None, :]) @ V.T
        Mq = 0.5 * (Mq + Mq.T)
        if is_involutory:
            Aq_cf = math.cosh(eps) * np.eye(4) + math.sinh(eps) * Sq
            Mq_cf = math.cosh(2.0 * eps) * np.eye(4) + math.sinh(2.0 * eps) * Sq
            max_closed_form_err = max(max_closed_form_err, float(np.max(np.abs(Aq - Aq_cf))), float(np.max(np.abs(Mq - Mq_cf))))
        det_Aq = float(np.linalg.det(Aq))
        det_Mq = float(np.linalg.det(Mq))
        max_det_err = max(max_det_err, abs(det_Aq - 1.0), abs(det_Mq - 1.0))
        sign, ld = np.linalg.slogdet(Mq)
        assert sign > 0
        logdet_total += float(ld)
        A_full[4 * q : 4 * q + 4, 4 * q : 4 * q + 4] = Aq
        M_arr[q] = Mq
    assert abs(logdet_total) < 1e-13, f"logdet_total={logdet_total}"
    return np.ascontiguousarray(M_arr.reshape(-1)), A_full, {
        "is_involutory_Sq2_eq_I": is_involutory,
        "max_block_eig_sum_abs": max_eig_sum,
        "max_block_det_err": max_det_err,
        "total_logdet_M_abs": abs(logdet_total),
        "max_closed_form_cosh_sinh_err": max_closed_form_err if is_involutory else None,
    }


def zamir_feder_whiteness(X: np.ndarray, V: np.ndarray, A_full: np.ndarray) -> dict[str, float]:
    d = X.shape[1]
    E = (X - V.astype(np.float64)) @ A_full.T
    cov = (E.T @ E) / float(X.shape[0])
    tr_cov = float(np.trace(cov))
    W = (d / tr_cov) * cov
    W = 0.5 * (W + W.T)
    eigs = np.linalg.eigvalsh(W)
    assert abs(float(np.sum(eigs)) - d) < 1e-10
    amgm = float(1.0 - math.exp(float(np.mean(np.log(np.maximum(eigs, 1e-15))))))
    off_max = float(np.max(np.abs(W - np.diag(np.diag(W)))))
    return {
        "tr_W_check": round(float(np.sum(eigs)), 10),
        "lam_min": round(float(eigs[0]), 5),
        "lam_max": round(float(eigs[-1]), 5),
        "cond_W": round(float(eigs[-1] / max(1e-12, eigs[0])), 5),
        "frob_dev_norm": round(float(np.linalg.norm(W - np.eye(d), "fro") / math.sqrt(d)), 5),
        "max_diag_dev": round(float(np.max(np.abs(np.diag(W) - 1.0))), 5),
        "max_off_diag": round(off_max, 5),
        "amgm_whitening_headroom": round(amgm, 6),
    }


def main() -> None:
    t0 = time.perf_counter()
    swap_before = get_swap_used_mb()
    print(f"=== DELIVERABLE 3 PART 1: BW_64 k=3/4 CLIFF-STRAIN AUDIT (swap={swap_before:.2f} MiB) ===", flush=True)

    bu8c_ref = json.loads((DP_DIR / "fs_bu8c_receipt.json").read_text(encoding="utf-8"))
    S_cliff = build_k3_cliff_iso1()
    S_k2 = build_k2_hybrid_sym_blk4()

    # 1. Exact algebraic & numerical verification of BW64_k3_cliff_iso1
    S_full = np.zeros((64, 64), dtype=np.float64)
    for q in range(16):
        S_full[4 * q : 4 * q + 4, 4 * q : 4 * q + 4] = S_cliff[q]
    tr_S = float(np.trace(S_full))
    frob2_S = float(np.sum(S_full ** 2))
    tr_S4 = float(np.trace(S_full @ S_full @ S_full @ S_full))
    max_Sq2_err = max(float(np.max(np.abs(S_cliff[q] @ S_cliff[q] - np.eye(4)))) for q in range(16))
    max_lr_antisym_err = float(np.max(np.abs(S_cliff[:8] + S_cliff[8:])))
    assert abs(tr_S) < 1e-14 and abs(frob2_S - 64.0) < 1e-13 and abs(tr_S4 - 64.0) < 1e-12
    assert max_Sq2_err < 1e-14 and max_lr_antisym_err < 1e-15

    unimod_checks = {}
    for eps in (0.20, 0.24, 0.28, 0.32, 0.36):
        _, _, info = expm_sym_exact(S_cliff, eps)
        assert info["max_block_eig_sum_abs"] < 1e-14
        assert info["max_block_det_err"] < 1e-14
        assert info["total_logdet_M_abs"] < 1e-13
        assert info["max_closed_form_cosh_sinh_err"] < 1e-14
        unimod_checks[f"{eps:.2f}"] = info
    print(f"[PASS] Algebraic & numerical Clifford Cl_(3,0) checks: tr(S)={tr_S:.2e}, ||S||_F^2={frob2_S:.1f}, tr(S^4)={tr_S4:.1f}, max|S_q^2-I|={max_Sq2_err:.2e}, max|S_L+S_R|={max_lr_antisym_err:.2e}", flush=True)

    # Load read-only C CVP libraries from scratch/dp_wave1_screens/
    lib4 = ctypes.CDLL(str(DP_DIR / "libbw64_blk4_cvp.so"))
    lib4.decode_batch_bw64_blk4.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib4.decode_batch_bw64_blk4.restype = ctypes.c_int

    lib2 = ctypes.CDLL(str(DP_DIR / "libcvp64_nondiag.so"))
    lib2.decode_batch_bw64_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib2.decode_batch_bw64_blk2.restype = ctypes.c_int

    def run_blk4(X_in: np.ndarray, M_flat: np.ndarray, V_seed: np.ndarray | None):
        X_c = np.ascontiguousarray(X_in, dtype=np.float64)
        M_c = np.ascontiguousarray(M_flat, dtype=np.float64)
        Vs_c = np.ascontiguousarray(V_seed, dtype=np.int32) if V_seed is not None else None
        N = X_c.shape[0]
        d2 = np.empty(N, dtype=np.float64)
        V = np.empty((N, 64), dtype=np.int32)
        nd = np.empty(N, dtype=np.uint64)
        rc = lib4.decode_batch_bw64_blk4(
            128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            Vs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if Vs_c is not None else None,
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return rc, d2, V, int(nd.sum())

    def run_blk2_id(X_in: np.ndarray):
        X_c = np.ascontiguousarray(X_in, dtype=np.float64)
        p_c = np.arange(64, dtype=np.int32)
        M_c = np.ascontiguousarray(np.tile(np.array([1.0, 0.0, 1.0]), 32), dtype=np.float64)
        N = X_c.shape[0]
        d2 = np.empty(N, dtype=np.float64)
        V = np.empty((N, 64), dtype=np.int32)
        nd = np.empty(N, dtype=np.uint64)
        rc = lib2.decode_batch_bw64_blk2(
            128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            N, X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            None,
            d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        assert rc == 0
        return d2, V, int(nd.sum())

    # 2. Independent N=1,000 single-threaded paired CRN probe at eps in {0.28, 0.32, 0.36}
    #    (plus exact L<->R isometry check at eps=0.28 & 0.36 and k=2 ref at eps=0.20!)
    N_PROBE = 1000
    rng = np.random.default_rng(2026120988)  # fresh independent seed vs fs-bu8c!
    X = np.ascontiguousarray(rng.uniform(0.0, 8.0, size=(N_PROBE, 64)), dtype=np.float64)

    tb = time.perf_counter()
    d2_0, V_0, nd_0 = run_blk2_id(X)
    dt_0 = time.perf_counter() - tb
    for i in range(100):
        assert in_lambda6(V_0[i])
    g0 = d2_0 / SCALE_BW64
    wf_0 = zamir_feder_whiteness(X, V_0, np.eye(64))
    print(f"[BASELINE N={N_PROBE}] G(BW_64)={g0.mean():.7f} +- {g0.std(ddof=1)/math.sqrt(N_PROBE):.7f} | ZF cond_W={wf_0['cond_W']:.4f} | {dt_0:.2f}s", flush=True)

    # Exact L<->R swap isometry check at eps=0.28 and eps=0.36
    X_chk = np.ascontiguousarray(X[:10])
    V_chk = np.ascontiguousarray(V_0[:10])
    X_sw = np.ascontiguousarray(np.concatenate([X_chk[:, 32:], X_chk[:, :32]], axis=1))
    V_sw = np.ascontiguousarray(np.concatenate([V_chk[:, 32:], V_chk[:, :32]], axis=1))
    isometry_errs = {}
    for eps_iso in (0.28, 0.36):
        Mp, _, _ = expm_sym_exact(S_cliff, +eps_iso)
        Mm, _, _ = expm_sym_exact(S_cliff, -eps_iso)
        rcp, dp, vp, _ = run_blk4(X_chk, Mp, V_chk)
        rcm, dm, vm, _ = run_blk4(X_sw, Mm, V_sw)
        assert rcp == 0 and rcm == 0
        assert all(in_lambda6(v) for v in vp) and all(in_lambda6(v) for v in vm)
        err = float(np.max(np.abs(dp - dm)))
        assert err < 1e-12, f"Isometry failed at eps={eps_iso}: {err}"
        isometry_errs[f"{eps_iso:.2f}"] = err
    print(f"[PASS] Exact L<->R swap isometry verified on N=10: {isometry_errs}", flush=True)

    # Paired k=2 reference at eps=0.20 (using blk4 to also confirm parity & timing)
    tk2 = time.perf_counter()
    Mp_k2, Ap_k2, _ = expm_sym_exact(S_k2, +0.20)
    Mm_k2, _, _ = expm_sym_exact(S_k2, -0.20)
    rc1, d2_k2p, V_k2p, nd_k2p = run_blk4(X, Mp_k2, V_0)
    rc2, d2_k2m, V_k2m, nd_k2m = run_blk4(X, Mm_k2, V_0)
    assert rc1 == 0 and rc2 == 0
    g_k2 = 0.5 * (d2_k2p + d2_k2m) / SCALE_BW64
    dg_k2 = g_k2 - g0
    dm_k2 = float(dg_k2.mean())
    dse_k2 = float(dg_k2.std(ddof=1) / math.sqrt(N_PROBE))
    dt_k2 = time.perf_counter() - tk2
    print(f"[k=2 REF eps=0.20] dG={dm_k2:+.7f} +- {dse_k2:.7f} (z={dm_k2/dse_k2:+.2f}s) | {dt_k2:.2f}s", flush=True)

    # Probe eps in {0.28, 0.32, 0.36} on 1 CPU core!
    probe_results = {}
    for eps in (0.28, 0.32, 0.36):
        ts = time.perf_counter()
        Mp, Ap, _ = expm_sym_exact(S_cliff, +eps)
        Mm, Am, _ = expm_sym_exact(S_cliff, -eps)
        rcp, dp, Vp, ndp = run_blk4(X, Mp, V_0)
        rcm, dm_arr, Vm, ndm = run_blk4(X, Mm, V_0)
        dt = time.perf_counter() - ts
        if rcp != 0 or rcm != 0:
            print(f"  [eps={eps:.2f}] OVERFLOW/ERR rc_pos={rcp}, rc_neg={rcm} ({dt:.2f}s)", flush=True)
            probe_results[f"{eps:.2f}"] = {"eps": eps, "rc_pos": rcp, "rc_neg": rcm, "overflow": True, "sec": round(dt, 2)}
            continue
        for i in range(0, N_PROBE, 20):
            assert in_lambda6(Vp[i]) and in_lambda6(Vm[i])
        gp = dp / SCALE_BW64
        gm_ = dm_arr / SCALE_BW64
        gsym = 0.5 * (gp + gm_)
        dg = gsym - g0
        dm = float(dg.mean())
        dse = float(dg.std(ddof=1) / math.sqrt(N_PROBE))
        h2h = gsym - g_k2
        hm = float(h2h.mean())
        hse = float(h2h.std(ddof=1) / math.sqrt(N_PROBE))
        ratio = dm / dm_k2 if dm_k2 < 0 else 0.0
        wf_p = zamir_feder_whiteness(X, Vp, Ap)
        # Antithetic-symmetrized whiteness covariance check: W_sym = 0.5*(W(+eps) + P_swap W(-eps) P_swap)
        Ep = (X - Vp.astype(np.float64)) @ Ap.T
        Em = (X - Vm.astype(np.float64)) @ Am.T
        Em_sw = np.concatenate([Em[:, 32:], Em[:, :32]], axis=1)
        cov_sym = 0.5 * ((Ep.T @ Ep) + (Em_sw.T @ Em_sw)) / float(N_PROBE)
        W_sym = (64.0 / float(np.trace(cov_sym))) * cov_sym
        W_sym = 0.5 * (W_sym + W_sym.T)
        eigs_sym = np.linalg.eigvalsh(W_sym)
        cond_sym = float(eigs_sym[-1] / max(1e-12, eigs_sym[0]))

        # Exact anchored estimate using 50k BW_64 baseline
        g_anch = G_BW64_50K_REF + dm
        se_anch = math.sqrt(G_BW64_50K_SE ** 2 + dse ** 2)

        print(
            f"  [eps={eps:.2f}] G={gsym.mean():.7f} | dG={dm:+.7f}+-{dse:.7f} (z={dm/dse:+.2f}s) | "
            f"ratio_vs_k2={ratio:.3f}x | h2h={hm:+.7f} ({hm/hse:+.2f}s) | "
            f"ZF cond={wf_p['cond_W']:.3f} (sym={cond_sym:.3f}) | nodes={(ndp+ndm)/N_PROBE:.0f}/pt | {dt:.2f}s/1k (1-core)",
            flush=True,
        )
        probe_results[f"{eps:.2f}"] = {
            "eps": eps,
            "rc_pos": rcp,
            "rc_neg": rcm,
            "overflow": False,
            "G_mean": float(gsym.mean()),
            "G_se": float(gsym.std(ddof=1) / math.sqrt(N_PROBE)),
            "dG_antith": dm,
            "dG_se": dse,
            "z_drop": dm / dse,
            "ratio_vs_k2": round(ratio, 4),
            "h2h_vs_k2": hm,
            "h2h_se": hse,
            "z_h2h_vs_k2": hm / hse,
            "G_anchored_50k": g_anch,
            "G_anchored_se": se_anch,
            "gap_anchored_vs_zador": g_anch - G_ZADOR_64,
            "zamir_feder_pos": wf_p,
            "zamir_feder_antith_cond_W": round(cond_sym, 5),
            "total_nodes_antith": ndp + ndm,
            "sec_1k_1core": round(dt, 2),
            "proj_sec_100k_1core": round(dt * 100.0, 1),
            "proj_min_100k_2core": round(dt * 100.0 / 120.0, 2),
            "proj_min_100k_3core": round(dt * 100.0 / 180.0, 2),
        }

    swap_after = get_swap_used_mb()
    swap_delta = round(swap_after - swap_before, 2)

    audit_receipt = {
        "deliverable": "4B-iii Part 1: BW64_k3_cliff_iso1 Independent Audit & Wave-2 N>=100k Readiness",
        "source_receipt_audited": str(DP_DIR / "fs_bu8c_receipt.json"),
        "bu8c_ref_best": bu8c_ref["best_bw64_k4"],
        "algebraic_verification": {
            "pass": True,
            "clifford_Cl30_anticommutation_exact": True,
            "tr_S": tr_S,
            "frob2_S": frob2_S,
            "tr_S4_global_min_64": tr_S4,
            "max_Sq2_minus_I_err": max_Sq2_err,
            "exact_block_eigenvalues": [-1, -1, 1, 1],
            "exact_closed_form_expm": "exp(eps*S_q) = cosh(eps)*I_4 + sinh(eps)*S_q",
            "max_LR_antisymmetry_err": max_lr_antisym_err,
            "unimodular_det_checks": unimod_checks,
        },
        "cvp_isometry_checks": {
            "pass": True,
            "max_err_by_eps": isometry_errs,
        },
        "probe_N1000_single_core": {
            "N_probe": N_PROBE,
            "seed": 2026120988,
            "baseline_BW64": {
                "G_mean": float(g0.mean()),
                "G_se": float(g0.std(ddof=1) / math.sqrt(N_PROBE)),
                "zamir_feder": wf_0,
                "sec_1k_1core": round(dt_0, 2),
            },
            "k2_ref_eps020": {
                "dG_antith": dm_k2,
                "dG_se": dse_k2,
                "z_drop": dm_k2 / dse_k2,
                "sec_1k_1core": round(dt_k2, 2),
            },
            "BW64_k3_cliff_iso1": probe_results,
        },
        "resources": {
            "n_cores": 1,
            "gpu_used": False,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    }

    out_json = COMP_DIR / "bu8c_audit_receipt.json"
    out_json.write_text(json.dumps(audit_receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} | Swap: {swap_before:.2f} -> {swap_after:.2f} MiB (delta {swap_delta:+.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
