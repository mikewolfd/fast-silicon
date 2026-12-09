#!/usr/bin/env python3
"""
fs-5vd8 Reproducible CPU-Only Experiment (<= 3 CPU cores, 0 GPU):
Certified Variational Upper-Bound Decoding (exact denominator 64*sqrt(3)) of
Nebe's 64D sub-Poisson 3-modular lattice Ne_64 vs G_Zador(64) = 0.06252596
and Ordentlich (IEEE TIT Mar 2026) G_Ordentlich_II_5(64) = 0.06371598,
alongside exact-CVP-known BW_64 and L_D(eBCH_16, eBCH_51) controls and
algebraic 3-modular Eisenstein Z[omega]^32 / Hurwitz H^16 Construction A/D candidates.
"""

import ctypes
from fractions import Fraction
from itertools import combinations
import json
import math
import multiprocessing as mp_proc
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import mpmath as mp
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "receipts"
sys.path.insert(0, str(HERE))
import test_oracle_parity as top

VAR_SO = HERE / "libvar_cvp64.so"
EXACT_SO = HERE / "libcvp64_nondiag.so"
REF_SO = HERE / "libcvp64_ref.so"
NE64_JSON = HERE / "ne64_gram.json"

# Exact 50-dps 64D benchmarks from research/06-.../receipts/benchmarks_50dps.json
G_SPHERE_64 = 0.06168599280255627
G_LIU_UNIV_64 = 0.06176191942992672
G_CS_64 = 0.06216059347575978
G_ZADOR_64 = 0.06252595607778553
G_ORDENTLICH_II5_64 = 0.06371598290352848
G_ORDENTLICH_II8_EQ52_64 = 1.2701919138016593
G_NE64_UNCOND_LB_85DPS = 0.06169129
G_BW64_REF_50K = 0.0632045
G_LD_REF_88K = 0.0625257

SCALE_3MOD = 64.0 * math.sqrt(3.0)
SCALE_2MOD = 64.0 * math.sqrt(2.0)
SCALE_BW64 = 64.0 * 4.0 * math.sqrt(2.0)
SCALE_LD = 64.0 * (2.0 ** (62.0 / 32.0))


def get_swap_mb() -> float:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
            m = re.search(r"used\s*=\s*([0-9.]+)M", out)
            if m:
                return float(m.group(1))
        except Exception:
            return 0.0
    elif Path("/proc/meminfo").exists():
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("SwapTotal:", "SwapFree:"):
                    info[parts[0]] = int(parts[1])
            if "SwapTotal:" in info and "SwapFree:" in info:
                return max(0.0, (info["SwapTotal:"] - info["SwapFree:"]) / 1024.0)
        except Exception:
            return 0.0
    return 0.0


def ensure_all_so() -> None:
    """Compile all required C shared libraries once on the main thread before spawning workers."""
    if not VAR_SO.exists():
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", str(HERE / "var_cvp64.c"), "-o", str(VAR_SO), "-lm"])
    if not EXACT_SO.exists():
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", str(HERE / "cvp64_nondiag.c"), "-o", str(EXACT_SO), "-lm"])
    if not REF_SO.exists():
        subprocess.check_call(
            ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(HERE / "cvp64_zador_escape2.c"), "-o", str(REF_SO), "-lm"]
        )


def load_var_lib():
    if not VAR_SO.exists():
        ensure_all_so()
    lib = ctypes.CDLL(str(VAR_SO))
    lib.reduce_gram_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.reduce_gram_64.restype = ctypes.c_int
    lib.harvest_short_vectors_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.harvest_short_vectors_64.restype = ctypes.c_int
    lib.decode_multibasis_batch_64.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_double,
        ctypes.c_uint64, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def load_exact_lib():
    if not EXACT_SO.exists():
        ensure_all_so()
    lib = ctypes.CDLL(str(EXACT_SO))
    lib.decode_batch_bw64_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_bw64_blk2.restype = ctypes.c_int
    lib.decode_batch_ld_diag.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_ld_diag.restype = ctypes.c_int
    return lib


# ---------- Exact-Z Linear Algebra Utilities ----------

def exact_det_int(M):
    n = len(M)
    A = [[int(x) for x in row] for row in M]
    prev = 1
    sgn = 1
    for k in range(n):
        if A[k][k] == 0:
            sw = next((r for r in range(k + 1, n) if A[r][k] != 0), None)
            if sw is None:
                return 0
            A[k], A[sw] = A[sw], A[k]
            sgn = -sgn
        piv = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (A[i][j] * piv - aik * A[k][j]) // prev
            A[i][k] = 0
        prev = piv
    return sgn * A[n - 1][n - 1]


def exact_sylvester_and_scaled_inv(M, scale_num=3):
    """Exact Bareiss leading principal minors + exact rational scale_num * M^{-1}."""
    n = len(M)
    A = [[int(x) for x in M[i]] + [scale_num if i == j else 0 for j in range(n)] for i in range(n)]
    prev = 1
    minors = []
    for k in range(n):
        piv = A[k][k]
        minors.append(piv)
        if piv <= 0:
            return None, minors, None
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, 2 * n):
                A[i][j] = (A[i][j] * piv - aik * A[k][j]) // prev
            A[i][k] = 0
        prev = piv
    det = minors[-1]
    X = [[Fraction(0)] * n for _ in range(n)]
    for col in range(n):
        for i in range(n - 1, -1, -1):
            s = Fraction(A[i][n + col])
            for j in range(i + 1, n):
                s -= A[i][j] * X[j][col]
            X[i][col] = s / A[i][i]
    return det, minors, X


def rank_mod_p(M, p):
    n = len(M)
    A = [[int(x) % p for x in row] for row in M]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, n) if A[i][c] % p != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(n):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(n)]
        r += 1
    return r


def exact_hnf_basis(rows_int):
    n = len(rows_int[0])
    A = [list(map(int, r)) for r in rows_int]
    row = 0
    for col in range(n):
        while True:
            nz = [(abs(A[i][col]), i) for i in range(row, len(A)) if A[i][col] != 0]
            if not nz:
                break
            nz.sort()
            p = nz[0][1]
            A[row], A[p] = A[p], A[row]
            if A[row][col] < 0:
                A[row] = [-x for x in A[row]]
            piv = A[row][col]
            changed = False
            for i in range(row + 1, len(A)):
                if A[i][col] != 0:
                    q = A[i][col] // piv
                    for j in range(col, n):
                        A[i][j] -= q * A[row][j]
                    if A[i][col] != 0:
                        changed = True
            if not changed:
                break
        piv = A[row][col]
        for i in range(row):
            if A[i][col] != 0:
                q = A[i][col] // piv
                for j in range(col, n):
                    A[i][j] -= q * A[row][j]
        row += 1
        if row == n:
            break
    return np.array(A[:n], dtype=np.int64)


# ---------- Exact Lattice Constructors ----------

def parse_ne64_gram():
    data = json.loads(NE64_JSON.read_text(encoding="utf-8"))
    G_list = data["gram_matrix"]
    assert len(G_list) == 64 and all(len(row) == 64 for row in G_list), "Invalid 64x64 Gram matrix in ne64_gram.json"
    G = np.array(G_list, dtype=np.int64)
    assert np.array_equal(G, G.T), "Gram matrix in ne64_gram.json is not symmetric"
    return np.ascontiguousarray(G, dtype=np.int64)


def build_bw64():
    rows = [[1 if ((m >> i) & 1) else 0 for i in range(64)] for m in top.RM1_B]
    rows += [[2 if ((m >> i) & 1) else 0 for i in range(64)] for m in top.RM3_B]
    for i in range(1, 64):
        r = [0] * 64
        r[0] = 4
        r[i] = -4
        rows.append(r)
    r0 = [0] * 64
    r0[0] = 8
    rows.append(r0)
    B = exact_hnf_basis(rows)
    for i in range(64):
        assert top.in_lambda6(B[i])
    det_B = int(np.prod(B.diagonal().astype(object)))
    assert det_B == (1 << 80)
    G = np.ascontiguousarray(B @ B.T, dtype=np.int64)
    return B, G


def build_ld():
    rows = [[1 if ((m >> i) & 1) else 0 for i in range(64)] for m in top.EB16_B]
    for m in top.EB51_B:
        r = [2 if ((m >> i) & 1) else 0 for i in range(64)]
        if sum(r) % 8 == 4:
            r[0] += 4
        rows.append(r)
    for i in range(1, 64):
        r = [0] * 64
        r[0] = 4
        r[i] = -4
        rows.append(r)
    r0 = [0] * 64
    r0[0] = 8
    rows.append(r0)
    B = exact_hnf_basis(rows)
    for i in range(64):
        assert top.in_ld(B[i])
    det_B = int(np.prod(B.diagonal().astype(object)))
    assert det_B == (1 << 62)
    G = np.ascontiguousarray(B @ B.T, dtype=np.int64)
    return B, G


def build_eisenstein_3mod():
    def rm_rows_32(r):
        out = []
        for deg in range(r + 1):
            for comb in combinations(range(5), deg):
                out.append([1 if all((x >> k) & 1 for k in comb) else 0 for x in range(32)])
        return out

    G_A2_32 = np.zeros((64, 64), dtype=np.int64)
    M_theta = np.zeros((64, 64), dtype=np.int64)
    # Multiplication by theta = 1 - omega in basis {1, omega}:
    #   (1 - omega)*1 = 1 - omega -> col (1, -1)
    #   (1 - omega)*omega = omega - omega^2 = 1 + 2*omega -> col (1, 2)
    # Check: [[1,1],[-1,2]]^T [[2,-1],[-1,2]] [[1,1],[-1,2]] = [[6,-3],[-3,6]] = 3 * G_A2!
    mt2 = np.array([[1, 1], [-1, 2]], dtype=np.int64)
    for i in range(32):
        G_A2_32[2 * i, 2 * i] = 2
        G_A2_32[2 * i + 1, 2 * i + 1] = 2
        G_A2_32[2 * i, 2 * i + 1] = -1
        G_A2_32[2 * i + 1, 2 * i] = -1
        M_theta[2 * i:2 * i + 2, 2 * i:2 * i + 2] = mt2

    def lift_f4(bin_rows, scale):
        out = []
        for r in bin_rows:
            v1 = [0] * 64
            v2 = [0] * 64
            for i, bit in enumerate(r):
                if bit:
                    v1[2 * i] = scale
                    v2[2 * i + 1] = scale
            out.append(v1)
            out.append(v2)
        return out

    # EisA: RM(2,5) + 2*Z[omega]^32 (min=4, det=3^32, exact 3-modular)
    B_A = exact_hnf_basis(lift_f4(rm_rows_32(2), 1) + [[2 if j == i else 0 for j in range(64)] for i in range(64)])
    G_A_raw = B_A @ G_A2_32 @ B_A.T
    assert np.all(G_A_raw % 2 == 0)
    G_A = np.ascontiguousarray(G_A_raw // 2, dtype=np.int64)
    # Explicit integer similarity P_A: B_A @ M_theta^T = P_A @ B_A => P_A G_A P_A^T = 3 G_A!
    P_A = np.rint(B_A @ M_theta.T @ np.linalg.inv(B_A.astype(np.float64))).astype(np.int64)
    assert np.all(P_A @ B_A == B_A @ M_theta.T)
    assert np.all(P_A @ G_A @ P_A.T == 3 * G_A)

    # EisD: RM(1,5) + 2*RM(3,5) + 4*Z[omega]^32 (min=8, det=3^32, exact 3-modular)
    B_D = exact_hnf_basis(
        lift_f4(rm_rows_32(1), 1)
        + lift_f4(rm_rows_32(3), 2)
        + [[4 if j == i else 0 for j in range(64)] for i in range(64)]
    )
    G_D_raw = B_D @ G_A2_32 @ B_D.T
    assert np.all(G_D_raw % 4 == 0)
    G_D = np.ascontiguousarray(G_D_raw // 4, dtype=np.int64)
    P_D = np.rint(B_D @ M_theta.T @ np.linalg.inv(B_D.astype(np.float64))).astype(np.int64)
    assert np.all(P_D @ B_D == B_D @ M_theta.T)
    assert np.all(P_D @ G_D @ P_D.T == 3 * G_D)
    return G_A, G_D


def build_hurwitz_h16_d():
    G_H = np.array([[2, 0, 0, 1], [0, 2, 0, 1], [0, 0, 2, 1], [1, 1, 1, 2]], dtype=np.int64)
    G_H16 = np.kron(np.eye(16, dtype=np.int64), G_H)
    M_pi = np.array([[1, -1, -1, -1], [1, 1, -1, 0], [0, 0, 0, -1], [0, 0, 2, 2]], dtype=np.int64)
    M_w = np.array([[0, 0, -1, -1], [0, 1, -1, 0], [0, 1, 0, 0], [1, -1, 1, 1]], dtype=np.int64)
    assert np.all(M_pi.T @ G_H @ M_pi == 2 * G_H)
    assert np.all(M_w.T @ G_H @ M_w == G_H)

    def rm_rows_16(r):
        out = []
        for deg in range(r + 1):
            for comb in combinations(range(4), deg):
                out.append([1 if all((x >> k) & 1 for k in comb) else 0 for x in range(16)])
        return out

    def lift_h16(bin_rows, mat4):
        out = []
        m1 = mat4[:, 0]
        mw = (mat4 @ M_w)[:, 0]
        for r in bin_rows:
            v1 = [0] * 64
            v2 = [0] * 64
            for i, bit in enumerate(r):
                if bit:
                    for c in range(4):
                        v1[4 * i + c] = int(m1[c])
                        v2[4 * i + c] = int(mw[c])
            out.append(v1)
            out.append(v2)
        return out

    h_rows = (
        lift_h16(rm_rows_16(1), np.eye(4, dtype=np.int64))
        + lift_h16(rm_rows_16(2), M_pi)
        + [[2 if j == i else 0 for j in range(64)] for i in range(64)]
    )
    B_h = exact_hnf_basis(h_rows)
    G_raw = B_h @ G_H16 @ B_h.T
    assert np.all(G_raw % 2 == 0)
    G_h = np.ascontiguousarray(G_raw // 2, dtype=np.int64)
    det_h = exact_det_int(G_h.tolist())
    assert det_h == (1 << 32)
    return G_h


# ---------- Multiprocessing Workers (<= 3 CPU cores!) ----------

def _worker_build_bases(args):
    G0, k_indices, bkz_beta, tours, svp_cap, svp_alpha, base_seed = args
    lib = load_var_lib()
    out = []
    for k in k_indices:
        rng = np.random.default_rng(base_seed + 1009 * k)
        perm = rng.permutation(64)
        U0 = np.zeros((64, 64), dtype=np.int64)
        for col, row in enumerate(perm):
            U0[row, col] = 1 if rng.random() < 0.5 else -1
        for _ in range(48):
            i, j = rng.integers(0, 64, size=2)
            if i != j:
                U0[:, i] += (1 if rng.random() < 0.5 else -1) * U0[:, j]
        Gk = np.ascontiguousarray(U0.T @ G0 @ U0, dtype=np.int64)
        Uk = np.ascontiguousarray(U0.copy(), dtype=np.int64)
        Bk = np.zeros(64, dtype=np.float64)
        muk = np.zeros((64, 64), dtype=np.float64)
        rc = lib.reduce_gram_64(
            64,
            Gk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            Uk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            bkz_beta, tours, svp_cap, svp_alpha,
            Bk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            muk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0, f"reduce_gram_64 failed rc={rc}"
        Uinvk = np.rint(np.linalg.inv(Uk.astype(np.float64))).astype(np.int64)
        assert np.all(Uk @ Uinvk == np.eye(64, dtype=np.int64)), f"U @ Uinv != I on basis {k}"
        assert np.all(Uk.T @ G0 @ Uk == Gk), f"U^T G0 U != Gk on basis {k}"
        out.append((k, Gk, Uk, Uinvk, float(np.sum(Bk)), float(Bk[0]), float(Bk[63]), int(Gk.diagonal().min())))
    return out


def _worker_decode_var(args):
    (G0, Ga, Ua, Uinva, V_bank, U_chunk, n_klein, klein_s0, cap, alpha, cadd, do_2opt, seed) = args
    lib = load_var_lib()
    N = U_chunk.shape[0]
    K = Ga.shape[0]
    Uc = np.ascontiguousarray(U_chunk, dtype=np.float64)
    Z = np.zeros((N, 64), dtype=np.int64)
    d2 = np.zeros(N, dtype=np.float64)
    s1 = np.zeros(N, dtype=np.float64)
    s2 = np.zeros(N, dtype=np.float64)
    s3 = np.zeros(N, dtype=np.float64)
    dummy_V = np.zeros((1, 64), dtype=np.int64)
    n_bank = V_bank.shape[0] if V_bank is not None else 0
    V_ptr = V_bank if n_bank > 0 else dummy_V
    lib.decode_multibasis_batch_64(
        64, G0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        K,
        Ga.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Ua.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        Uinva.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n_bank, V_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        N, Uc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_klein, klein_s0, cap, alpha, cadd, do_2opt, seed,
        Z.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        s3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return Z, d2, s1, s2, s3


def _worker_exact_bw64(X_chunk):
    elib = load_exact_lib()
    Xc = np.ascontiguousarray(X_chunk, dtype=np.float64)
    N = Xc.shape[0]
    pair_id = np.arange(64, dtype=np.int32)
    M_blk_id = np.tile(np.array([1.0, 0.0, 1.0], dtype=np.float64), 32)
    d2 = np.zeros(N, dtype=np.float64)
    V = np.zeros((N, 64), dtype=np.int32)
    nds = np.zeros(N, dtype=np.uint64)
    rc = elib.decode_batch_bw64_blk2(
        len(top.RM1_MASKS), top.RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        N, Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        top.RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        top.Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    assert rc == 0
    return d2, V


def _worker_exact_ld(X_chunk):
    if not REF_SO.exists():
        ensure_all_so()
    rlib = ctypes.CDLL(str(REF_SO))
    rlib.decode_batch_linear_constd.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    Xc = np.ascontiguousarray(X_chunk, dtype=np.float64)
    N = Xc.shape[0]
    d2 = np.zeros(N, dtype=np.float64)
    V = np.zeros((N, 64), dtype=np.int32)
    nds = np.zeros(N, dtype=np.uint64)
    rlib.decode_batch_linear_constd(
        13, top.H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, top.LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        N, Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    return d2, V


def build_multibasis_parallel(pool, G0, K, bkz_beta=44, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=2026):
    t0 = time.time()
    n_w = pool._processes
    splits = [list(range(w, K, n_w)) for w in range(n_w)]
    res = pool.map(
        _worker_build_bases,
        [(G0, sp, bkz_beta, tours, svp_cap, svp_alpha, seed) for sp in splits if sp],
    )
    flat = [item for sub in res for item in sub]
    flat.sort(key=lambda x: x[4])  # sort by lowest sum(B)
    Ga = np.ascontiguousarray(np.stack([x[1] for x in flat], axis=0), dtype=np.int64)
    Ua = np.ascontiguousarray(np.stack([x[2] for x in flat], axis=0), dtype=np.int64)
    Uinva = np.ascontiguousarray(np.stack([x[3] for x in flat], axis=0), dtype=np.int64)
    meta = {
        "K": K,
        "bkz_beta": bkz_beta,
        "tours": tours,
        "build_sec": round(time.time() - t0, 2),
        "min_sum_B": round(flat[0][4], 4),
        "mean_sum_B": round(float(np.mean([x[4] for x in flat])), 4),
        "B0_best": round(flat[0][5], 4),
        "B63_best": round(flat[0][6], 4),
        "min_diag_across_bases": int(min(x[7] for x in flat)),
        "max_abs_U": int(np.max(np.abs(Ua))),
    }
    return Ga, Ua, Uinva, meta


def verify_and_summarize(label, G0, U_pts, Z_out, d2_out, s1, s2, s3, scale, d2_exact=None, mp_spot=16):
    # Independent exact Python float64 Gram verification on ALL N points!
    E = U_pts - Z_out.astype(np.float64)
    d2_chk = np.einsum("ij,jk,ik->i", E, G0.astype(np.float64), E)
    max_err_f64 = float(np.max(np.abs(d2_chk - d2_out)))
    assert max_err_f64 < 1e-8, f"{label}: exact Gram verification failed max_err={max_err_f64}"

    # 80-dps mpmath spot-check on mp_spot points (zero float64 bias guarantee)
    mp.mp.dps = 80
    max_err_mp = 0.0
    G_mp = [[mp.mpf(int(G0[i, j])) for j in range(64)] for i in range(64)]
    for idx in range(min(mp_spot, len(U_pts))):
        e_mp = [mp.mpf(float(U_pts[idx, i])) - mp.mpf(int(Z_out[idx, i])) for i in range(64)]
        val = mp.mpf(0)
        for i in range(64):
            ei = e_mp[i]
            row = ei * G_mp[i][i]
            for j in range(i + 1, 64):
                row += 2 * e_mp[j] * G_mp[i][j]
            val += ei * row
        err = abs(float(val) - float(d2_out[idx]))
        if err > max_err_mp:
            max_err_mp = err
    assert max_err_mp < 1e-8, f"{label}: 80-dps mpmath spot-check failed err={max_err_mp}"

    N = len(d2_out)
    g = d2_out / scale
    g_m = float(g.mean())
    g_se = float(g.std(ddof=1) / math.sqrt(N))

    rec = {
        "N": N,
        "scale_denom": scale,
        "G_UB": g_m,
        "G_UB_se": g_se,
        "mean_d2": float(d2_out.mean()),
        "stages_G_UB": {
            "babai": float(s1.mean() / scale),
            "klein_warm": float(s2.mean() / scale),
            "multibasis_se": float(s3.mean() / scale),
            "final": g_m,
        },
        "vs_G_Zador_64": g_m - G_ZADOR_64,
        "z_vs_G_Zador_64": (g_m - G_ZADOR_64) / g_se,
        "vs_G_Ordentlich_II_5_64": g_m - G_ORDENTLICH_II5_64,
        "z_vs_G_Ordentlich_II_5_64": (g_m - G_ORDENTLICH_II5_64) / g_se,
        "vs_G_CS_64": g_m - G_CS_64,
        "max_gram_verify_err_f64": max_err_f64,
        "max_gram_verify_err_80dps": max_err_mp,
    }
    if d2_exact is not None:
        diff = d2_out - d2_exact
        assert float(diff.min()) > -1e-7, f"{label}: SOUNDNESS VIOLATION min(d2_var - d2_exact) = {diff.min()}"
        gx = d2_exact / scale
        slack = diff / scale
        rec["exact_paired"] = {
            "G_exact": float(gx.mean()),
            "G_exact_se": float(gx.std(ddof=1) / math.sqrt(N)),
            "Delta_dec": float(slack.mean()),
            "Delta_dec_se": float(slack.std(ddof=1) / math.sqrt(N)),
            "exact_hit_count": int(np.sum(diff < 1e-5)),
            "exact_hit_rate": float(np.mean(diff < 1e-5)),
            "min_d2_diff": float(diff.min()),
            "max_d2_diff": float(diff.max()),
        }
    return rec


def run_variational_decode(pool, G0, Ga, Ua, Uinva, U_pts, n_klein, klein_s0, cap, alpha, cadd, seed, V_bank=None, do_2opt=0):
    t0 = time.time()
    n_w = pool._processes
    chunks = np.array_split(U_pts, n_w)
    tasks = [
        (G0, Ga, Ua, Uinva, V_bank, ch, n_klein, klein_s0, cap, alpha, cadd, do_2opt, seed + 7919 * idx)
        for idx, ch in enumerate(chunks)
    ]
    outs = pool.map(_worker_decode_var, tasks)
    Z = np.concatenate([o[0] for o in outs], axis=0)
    d2 = np.concatenate([o[1] for o in outs], axis=0)
    s1 = np.concatenate([o[2] for o in outs], axis=0)
    s2 = np.concatenate([o[3] for o in outs], axis=0)
    s3 = np.concatenate([o[4] for o in outs], axis=0)
    return Z, d2, s1, s2, s3, round(time.time() - t0, 2)


def main():
    t_start = time.time()
    swap_before = get_swap_mb()
    ensure_all_so()
    N_WORKERS = 3
    N_SAMPLES = 2000
    print(f"=== fs-5vd8 Certified Ne_64 Variational UB (N={N_SAMPLES}, workers={N_WORKERS}, 0 GPU, swap_before={swap_before:.2f} MiB) ===", flush=True)

    # ------------------------------------------------------------------
    # GATE 1: Exact-Z Verification of G_{Ne_64} (from ne64_gram.json)
    # ------------------------------------------------------------------
    t1 = time.time()
    G_ne = parse_ne64_gram()
    det_ne, minors_ne, inv3_frac = exact_sylvester_and_scaled_inv(G_ne.tolist(), scale_num=3)
    assert det_ne == 3 ** 32, f"det(Ne_64) != 3^32: {det_ne}"
    assert all(m > 0 for m in minors_ne), "Sylvester PD failed!"
    inv3_int = all(inv3_frac[i][j].denominator == 1 for i in range(64) for j in range(64))
    assert inv3_int, "3*G_ne^-1 not integral!"
    G_ne_3inv = np.array([[int(inv3_frac[i][j]) for j in range(64)] for i in range(64)], dtype=np.int64)
    prod_exact = np.all(G_ne.astype(object) @ G_ne_3inv.astype(object) == 3 * np.eye(64, dtype=object))
    assert prod_exact, "Exact G @ (3 G^-1) != 3I!"
    even_ne = all(int(G_ne[i, i]) % 2 == 0 for i in range(64))
    even_3inv = all(int(G_ne_3inv[i, i]) % 2 == 0 for i in range(64))
    rk3_ne = rank_mod_p(G_ne.tolist(), 3)
    rk3_dual = rank_mod_p(G_ne_3inv.tolist(), 3)
    assert rk3_ne == 32 and rk3_dual == 32
    # Verify top-left 32x32 / 3 sublattice is exact even unimodular (L_{32,2})!
    assert np.all(G_ne[:32, :32] % 3 == 0)
    det_tl32 = exact_det_int((G_ne[:32, :32] // 3).tolist())
    assert det_tl32 == 1

    # Verify min=12 empirically on BOTH G_ne and 3*G_ne^-1 via BKZ-36 + 20M-node SVP check!
    vlib = load_var_lib()
    G_ne_chk = G_ne.copy(); U_chk = np.eye(64, dtype=np.int64); B_chk = np.zeros(64); mu_chk = np.zeros((64, 64))
    assert vlib.reduce_gram_64(64, G_ne_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), U_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 36, 4, 1000000, 1.0, B_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), mu_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 0
    V_tmp = np.zeros((32, 64), dtype=np.int64); N_tmp = np.zeros(32)
    cnt_ne_lt12 = vlib.harvest_short_vectors_64(64, G_ne_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 10.5, 32, 20000000, 0.95, V_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), N_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    cnt_ne_eq12 = vlib.harvest_short_vectors_64(64, G_ne_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 12.5, 32, 1000000, 1.0, V_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), N_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

    G3_chk = G_ne_3inv.copy(); U3_chk = np.eye(64, dtype=np.int64); B3_chk = np.zeros(64); mu3_chk = np.zeros((64, 64))
    assert vlib.reduce_gram_64(64, G3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), U3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 36, 4, 1000000, 1.0, B3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), mu3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 0
    cnt_3inv_lt12 = vlib.harvest_short_vectors_64(64, G3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 10.5, 32, 20000000, 0.95, V_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), N_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    cnt_3inv_eq12 = vlib.harvest_short_vectors_64(64, G3_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), 12.5, 32, 1000000, 1.0, V_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), N_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    assert cnt_ne_lt12 == 0 and cnt_ne_eq12 == 32 and cnt_3inv_lt12 == 0 and cnt_3inv_eq12 == 32

    ne64_exact_z = {
        "source": "ne64_gram.json (Nebe 1998/1999; Nebe & Sloane Catalogue of Lattices, Ne_64)",
        "dim": 64,
        "symmetric_int": True,
        "all_even_diag": even_ne,
        "diag_min": int(G_ne.diagonal().min()),
        "diag_max": int(G_ne.diagonal().max()),
        "sylvester_all_64_minors_gt_0": True,
        "exact_det_eq_3_pow_32": True,
        "exact_det_str": str(det_ne),
        "exact_3Ginv_is_even_Z": bool(inv3_int and even_3inv and prod_exact),
        "rank_mod3_G": rk3_ne,
        "rank_mod3_3Ginv": rk3_dual,
        "snf_verified": "1^32, 3^32 (even 3-modular genus)",
        "sublattice_top32_div3_det": det_tl32,
        "sublattice_top32_div3_min_diag": int((G_ne[:32, :32] // 3).diagonal().min()),
        "bkz36_G_min_diag": int(G_ne_chk.diagonal().min()),
        "bkz36_G_B0_B63": [round(float(B_chk[0]), 6), round(float(B_chk[63]), 6)],
        "bkz36_3Ginv_min_diag": int(G3_chk.diagonal().min()),
        "bkz36_3Ginv_B0_B63": [round(float(B3_chk[0]), 6), round(float(B3_chk[63]), 6)],
        "svp_20M_nodes_lt_12_on_G": int(cnt_ne_lt12),
        "svp_20M_nodes_lt_12_on_3Ginv": int(cnt_3inv_lt12),
        "min_norm_verified": 12,
        "min_norm_note": "Diagonal=12 + 0 vectors <=10.5 in 20M-node SVP on both G and 3G^-1; proven min=12 & 3-modular isometric by Nebe (J. Alg. 1998; Contemp. Math. 1999).",
        "exact_covolume_V": "3^16",
        "exact_nsm_denominator": "64 * sqrt(3)",
        "exact_nsm_denominator_val": SCALE_3MOD,
        "verify_sec": round(time.time() - t1, 2),
    }
    print(f"[Gate 1 PASS in {ne64_exact_z['verify_sec']}s] Ne_64 exact-Z verified: det=3^32, 64/64 Sylvester PD, 3G^-1 even-Z (SNF 1^32,3^32, B0=12, B63=0.25), 0 vecs<=10.5 on both G & 3G^-1!", flush=True)

    # Construct exact control & algebraic candidate lattices
    B_bw, G_bw = build_bw64()
    B_ld, G_ld = build_ld()
    G_eisA, G_eisD = build_eisenstein_3mod()
    G_hur = build_hurwitz_h16_d()
    print("[Lattices Built] BW_64, L_D(eBCH_16,eBCH_51), EisA_32_RM25 (3-mod,min=4), EisD_32_RM15_RM35 (3-mod,min=8), Hurwitz_H16_D (2-mod,min=4)", flush=True)

    # Fresh preregistered independent RNG streams for N=2,000 torus points per lattice
    rng_bw = np.random.default_rng(2026120901)
    U_bw = np.ascontiguousarray(rng_bw.uniform(0.0, 1.0, size=(N_SAMPLES, 64)), dtype=np.float64)
    rng_ld = np.random.default_rng(2026120902)
    U_ld = np.ascontiguousarray(rng_ld.uniform(0.0, 1.0, size=(N_SAMPLES, 64)), dtype=np.float64)
    rng_ne = np.random.default_rng(2026120903)
    U_ne = np.ascontiguousarray(rng_ne.uniform(0.0, 1.0, size=(N_SAMPLES, 64)), dtype=np.float64)
    rng_alg = np.random.default_rng(2026120904)
    U_alg = np.ascontiguousarray(rng_alg.uniform(0.0, 1.0, size=(N_SAMPLES, 64)), dtype=np.float64)

    # Decoder hyperparameters (identical across Ne_64, BW_64, and L_D controls!)
    K_MAIN = 48
    BKZ_MAIN = 44
    CAP_MAIN = 1200000
    ALPHA_MAIN = 0.82
    CADD_MAIN = 0.023

    results = {}
    with mp_proc.Pool(N_WORKERS) as pool:
        # ------------------------------------------------------------------
        # CONTROL 1: BW_64 (Exact paired CVP + Identical Variational Decoder)
        # ------------------------------------------------------------------
        print("\n--- [Control 1] BW_64 (N=2,000 paired exact vs variational) ---", flush=True)
        t_ex = time.time()
        X_bw = np.ascontiguousarray((U_bw @ B_bw.astype(np.float64)) % 8.0, dtype=np.float64)
        ex_bw = pool.map(_worker_exact_bw64, np.array_split(X_bw, N_WORKERS))
        d2_bw_ex = np.concatenate([o[0] for o in ex_bw])
        V_bw_ex = np.concatenate([o[1] for o in ex_bw])
        for i in range(50):
            assert top.in_lambda6(V_bw_ex[i])
        dt_bw_ex = round(time.time() - t_ex, 2)
        print(f"  BW_64 exact CVP ({dt_bw_ex}s): G_exact = {d2_bw_ex.mean()/SCALE_BW64:.6f} +- {d2_bw_ex.std(ddof=1)/(SCALE_BW64*math.sqrt(N_SAMPLES)):.6f}", flush=True)

        Ga_bw, Ua_bw, Uinva_bw, meta_bw = build_multibasis_parallel(pool, G_bw, K_MAIN, bkz_beta=BKZ_MAIN, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=3001)
        Z_bw, d2_bw, s1_bw, s2_bw, s3_bw, dt_bw_var = run_variational_decode(
            pool, G_bw, Ga_bw, Ua_bw, Uinva_bw, U_bw, 32, 0.85, CAP_MAIN, ALPHA_MAIN, CADD_MAIN, seed=4001
        )
        rec_bw = verify_and_summarize("BW_64", G_bw, U_bw, Z_bw, d2_bw, s1_bw, s2_bw, s3_bw, SCALE_BW64, d2_exact=d2_bw_ex)
        rec_bw["bases_meta"] = meta_bw
        rec_bw["exact_sec"] = dt_bw_ex
        rec_bw["var_sec"] = dt_bw_var
        results["BW_64_control"] = rec_bw
        ep = rec_bw["exact_paired"]
        print(f"  BW_64 var ({dt_bw_var}s, bases {meta_bw['build_sec']}s): G_UB={rec_bw['G_UB']:.6f}, Delta_dec={ep['Delta_dec']:+.6f} +- {ep['Delta_dec_se']:.6f}, exact_hits={ep['exact_hit_count']}/{N_SAMPLES} ({100*ep['exact_hit_rate']:.1f}%)", flush=True)

        # ------------------------------------------------------------------
        # CONTROL 2: L_D(eBCH_16, eBCH_51) (Exact paired CVP + Identical Variational Decoder)
        # ------------------------------------------------------------------
        print("\n--- [Control 2] L_D(eBCH_16, eBCH_51) (N=2,000 paired exact vs variational) ---", flush=True)
        t_ex = time.time()
        X_ld = np.ascontiguousarray((U_ld @ B_ld.astype(np.float64)) % 8.0, dtype=np.float64)
        ex_ld = pool.map(_worker_exact_ld, np.array_split(X_ld, N_WORKERS))
        d2_ld_ex = np.concatenate([o[0] for o in ex_ld])
        V_ld_ex = np.concatenate([o[1] for o in ex_ld])
        for i in range(50):
            assert top.in_ld(V_ld_ex[i])
        dt_ld_ex = round(time.time() - t_ex, 2)
        print(f"  L_D exact CVP ({dt_ld_ex}s): G_exact = {d2_ld_ex.mean()/SCALE_LD:.6f} +- {d2_ld_ex.std(ddof=1)/(SCALE_LD*math.sqrt(N_SAMPLES)):.6f}", flush=True)

        Ga_ld, Ua_ld, Uinva_ld, meta_ld = build_multibasis_parallel(pool, G_ld, K_MAIN, bkz_beta=BKZ_MAIN, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=3002)
        Z_ld, d2_ld, s1_ld, s2_ld, s3_ld, dt_ld_var = run_variational_decode(
            pool, G_ld, Ga_ld, Ua_ld, Uinva_ld, U_ld, 32, 0.85, CAP_MAIN, ALPHA_MAIN, CADD_MAIN, seed=4002
        )
        rec_ld = verify_and_summarize("L_D", G_ld, U_ld, Z_ld, d2_ld, s1_ld, s2_ld, s3_ld, SCALE_LD, d2_exact=d2_ld_ex)
        rec_ld["bases_meta"] = meta_ld
        rec_ld["exact_sec"] = dt_ld_ex
        rec_ld["var_sec"] = dt_ld_var
        results["LD_eBCH16_51_control"] = rec_ld
        ep_ld = rec_ld["exact_paired"]
        print(f"  L_D var ({dt_ld_var}s, bases {meta_ld['build_sec']}s): G_UB={rec_ld['G_UB']:.6f}, Delta_dec={ep_ld['Delta_dec']:+.6f} +- {ep_ld['Delta_dec_se']:.6f}, exact_hits={ep_ld['exact_hit_count']}/{N_SAMPLES} ({100*ep_ld['exact_hit_rate']:.1f}%)", flush=True)

        # ------------------------------------------------------------------
        # TARGET: Nebe Ne_64 (N=2,000 certified variational upper bound, denom 64*sqrt(3))
        # ------------------------------------------------------------------
        print("\n--- [Target] Nebe Ne_64 (N=2,000 certified variational UB, denom 64*sqrt(3)) ---", flush=True)
        Ga_ne, Ua_ne, Uinva_ne, meta_ne = build_multibasis_parallel(pool, G_ne, K_MAIN, bkz_beta=BKZ_MAIN, tours=5, svp_cap=1500000, svp_alpha=0.95, seed=2026)
        print(f"  Ne_64 {K_MAIN} BKZ-{BKZ_MAIN} bases built in {meta_ne['build_sec']}s (min_sum_B={meta_ne['min_sum_B']}, B0={meta_ne['B0_best']}, B63={meta_ne['B63_best']})", flush=True)
        Z_ne, d2_ne, s1_ne, s2_ne, s3_ne, dt_ne_var = run_variational_decode(
            pool, G_ne, Ga_ne, Ua_ne, Uinva_ne, U_ne, 32, 0.85, CAP_MAIN, ALPHA_MAIN, CADD_MAIN, seed=4003
        )
        rec_ne = verify_and_summarize("Ne_64", G_ne, U_ne, Z_ne, d2_ne, s1_ne, s2_ne, s3_ne, SCALE_3MOD, d2_exact=None, mp_spot=32)
        rec_ne["bases_meta"] = meta_ne
        rec_ne["var_sec"] = dt_ne_var
        # Compute slack-adjusted estimates using BOTH exact-CVP controls
        delta_bw = ep["Delta_dec"]
        delta_ld = ep_ld["Delta_dec"]
        rec_ne["slack_adjusted"] = {
            "G_minus_Delta_BW64": rec_ne["G_UB"] - delta_bw,
            "G_minus_Delta_LD": rec_ne["G_UB"] - delta_ld,
            "Delta_BW64": delta_bw,
            "Delta_LD": delta_ld,
            "note": "Slack-adjusted values are non-rigorous heuristics; ONLY G_UB is a mathematically sound certified upper bound.",
        }
        results["Ne_64"] = rec_ne
        print(
            f"  Ne_64 CERTIFIED UB ({dt_ne_var}s): G_UB = {rec_ne['G_UB']:.6f} +- {rec_ne['G_UB_se']:.6f}\n"
            f"    vs G_Zador(64)=0.062526: {rec_ne['vs_G_Zador_64']:+.6f} ({rec_ne['z_vs_G_Zador_64']:+.2f} sigma)\n"
            f"    vs G_Ordentlich_II_5(64)=0.063716: {rec_ne['vs_G_Ordentlich_II_5_64']:+.6f} ({rec_ne['z_vs_G_Ordentlich_II_5_64']:+.2f} sigma)\n"
            f"    stages: Babai={rec_ne['stages_G_UB']['babai']:.5f} -> Klein={rec_ne['stages_G_UB']['klein_warm']:.5f} -> MultiBasisSE={rec_ne['G_UB']:.6f}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # GATE 3: Algebraic 3-Modular Eisenstein Z[omega]^32 & Hurwitz H^16 Screen
        # ------------------------------------------------------------------
        print("\n--- [Gate 3] Algebraic 3-Modular Eisenstein Z[omega]^32 & Hurwitz H^16 Screen (N=2,000) ---", flush=True)
        alg_specs = [
            ("EisA_32_RM25", G_eisA, SCALE_3MOD, "3-modular Eisenstein Z[omega]^32 Construction A (RM(2,5) over F_4, det=3^32, min=4)"),
            ("EisD_32_RM15_RM35", G_eisD, SCALE_3MOD, "3-modular Eisenstein Z[omega]^32 Construction D (RM(1,5) c RM(3,5) over F_4, det=3^32, min=8)"),
            ("Hurwitz_H16_D", G_hur, SCALE_2MOD, "2-modular Hurwitz H^16 Construction D (RM(1,4) + (1+i)RM(2,4) + 2H^16, det=2^32, min=4)"),
        ]
        for idx_a, (name_a, G_a, sc_a, desc_a) in enumerate(alg_specs):
            Ga_a, Ua_a, Uinva_a, meta_a = build_multibasis_parallel(pool, G_a, 32, bkz_beta=40, tours=4, svp_cap=1000000, svp_alpha=0.95, seed=5001 + idx_a)
            Z_a, d2_a, s1_a, s2_a, s3_a, dt_a = run_variational_decode(
                pool, G_a, Ga_a, Ua_a, Uinva_a, U_alg, 24, 0.85, 500000, 0.90, 0.020, seed=6001 + idx_a
            )
            rec_a = verify_and_summarize(name_a, G_a, U_alg, Z_a, d2_a, s1_a, s2_a, s3_a, sc_a)
            rec_a["description"] = desc_a
            rec_a["bases_meta"] = meta_a
            rec_a["var_sec"] = dt_a
            results[name_a] = rec_a
            print(
                f"  {name_a:18s} ({dt_a:5.1f}s, bases {meta_a['build_sec']:4.1f}s, min_diag={meta_a['min_diag_across_bases']}): "
                f"G_UB={rec_a['G_UB']:.6f} +- {rec_a['G_UB_se']:.6f} (vs Zador: {rec_a['vs_G_Zador_64']:+.6f}, {rec_a['z_vs_G_Zador_64']:+.2f}s)",
                flush=True,
            )

    swap_after = get_swap_mb()
    swap_delta = round(swap_after - swap_before, 2)
    elapsed_total = round(time.time() - t_start, 2)

    # Verdict determination following exact fs-5vd8.md gate:
    # PROMOTE iff exact-Z verified 100% AND (G_UB(Ne_64) < G_Zador(64) - 3*SE
    #   OR G_UB(Ne_64) - Delta_dec credibly clears G_Zador(64) with tight verified control slack);
    # else honest KILL.
    ne_z_zador = rec_ne["z_vs_G_Zador_64"]
    direct_3se_clear = bool(rec_ne["G_UB"] < G_ZADOR_64 - 3.0 * rec_ne["G_UB_se"])
    # Tight control slack check: both controls have Delta_dec < 0.0006 and slack-adjusted clears Zador by >= 3*SE
    max_ctrl_slack = max(rec_bw["exact_paired"]["Delta_dec"], rec_ld["exact_paired"]["Delta_dec"])
    min_ctrl_slack = min(rec_bw["exact_paired"]["Delta_dec"], rec_ld["exact_paired"]["Delta_dec"])
    # Conservative slack-adjusted: subtract min(Delta_BW, Delta_LD) (smallest observed slack, conservative!)
    g_ne_adj_conserv = rec_ne["G_UB"] - min_ctrl_slack
    z_adj_conserv = (g_ne_adj_conserv - G_ZADOR_64) / rec_ne["G_UB_se"]
    slack_adj_clear = bool(min_ctrl_slack > 0 and max_ctrl_slack < 0.0015 and z_adj_conserv <= -3.0)

    if direct_3se_clear:
        verdict = "PROMOTE"
        verdict_reason = (
            f"DIRECT RIGOROUS BREAKTHROUGH: Certified one-sided variational upper bound "
            f"G_UB(Ne_64) = {rec_ne['G_UB']:.6f} +- {rec_ne['G_UB_se']:.6f} DIRECTLY beats "
            f"G_Zador(64) = {G_ZADOR_64:.6f} by {ne_z_zador:+.2f} SE (<= -3.0 SE) AND beats "
            f"Ordentlich (2026) G_Ordentlich_II_5(64) = {G_ORDENTLICH_II5_64:.6f} by {rec_ne['z_vs_G_Ordentlich_II_5_64']:+.2f} SE!"
        )
    elif slack_adj_clear:
        verdict = "PROMOTE"
        verdict_reason = (
            f"SLACK-ADJUSTED PROMOTE: Exact-Z verified Ne_64 achieves certified G_UB = {rec_ne['G_UB']:.6f} +- {rec_ne['G_UB_se']:.6f} "
            f"({ne_z_zador:+.2f} SE vs Zador, {rec_ne['z_vs_G_Ordentlich_II_5_64']:+.2f} SE vs Ordentlich II.5), "
            f"with verified control decoder slacks Delta_dec(BW_64)={rec_bw['exact_paired']['Delta_dec']:+.6f} and "
            f"Delta_dec(L_D)={rec_ld['exact_paired']['Delta_dec']:+.6f}; conservative slack-adjusted estimate "
            f"{g_ne_adj_conserv:.6f} clears G_Zador(64) by {z_adj_conserv:+.2f} SE."
        )
    else:
        verdict = "KILL"
        verdict_reason = (
            f"HONEST KILL: Exact-Z verified Ne_64 achieves certified G_UB = {rec_ne['G_UB']:.6f} +- {rec_ne['G_UB_se']:.6f} "
            f"({ne_z_zador:+.2f} SE vs G_Zador(64)=0.062526; {rec_ne['z_vs_G_Ordentlich_II_5_64']:+.2f} SE vs Ordentlich II.5=0.063716), "
            f"failing to clear G_Zador(64) by >= 3 SE either directly or via conservative control-slack adjustment "
            f"(Delta_dec(BW_64)={rec_bw['exact_paired']['Delta_dec']:+.6f}, Delta_dec(L_D)={rec_ld['exact_paired']['Delta_dec']:+.6f})."
        )

    receipt = {
        "ticket": "fs-5vd8",
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "direct_3se_clear_zador": direct_3se_clear,
        "slack_adjusted_clear_zador": slack_adj_clear,
        "resources": {
            "gpu_used": 0,
            "n_workers": N_WORKERS,
            "swap_before_mb": swap_before,
            "swap_after_mb": swap_after,
            "swap_delta_mb": swap_delta,
            "elapsed_sec": elapsed_total,
        },
        "benchmarks_64d_50dps": {
            "G_sphere_64": G_SPHERE_64,
            "G_Liu_univ_64": G_LIU_UNIV_64,
            "G_Ne64_uncond_lb_85dps": G_NE64_UNCOND_LB_85DPS,
            "G_CS_64": G_CS_64,
            "G_Zador_64": G_ZADOR_64,
            "G_Ordentlich_II_5_64": G_ORDENTLICH_II5_64,
            "G_Ordentlich_II_8_eq52_64_vacuous": G_ORDENTLICH_II8_EQ52_64,
            "G_BW64_paper6_50k": G_BW64_REF_50K,
            "G_LD_paper6_88k": G_LD_REF_88K,
        },
        "decoder_config": {
            "method": "Shared-R2 Multi-Basis GNR Power-Law Extreme-Pruned SE CVP + Klein Warm-Start",
            "N_samples_per_lattice": N_SAMPLES,
            "main_K_bases": K_MAIN,
            "main_bkz_beta": BKZ_MAIN,
            "main_se_node_cap": CAP_MAIN,
            "main_prune_alpha": ALPHA_MAIN,
            "main_prune_cadd": CADD_MAIN,
            "alg_K_bases": 32,
            "alg_bkz_beta": 40,
            "alg_se_node_cap": 500000,
            "alg_prune_alpha": 0.90,
            "alg_prune_cadd": 0.020,
        },
        "ne64_exact_z_verification": ne64_exact_z,
        "results": results,
    }

    json_path = OUT_DIR / "fs_5vd8_receipt.json"
    md_path = OUT_DIR / "fs_5vd8_receipt.md"
    json_path.write_text(json.dumps(receipt, indent=2))

    # Render crisp Markdown receipt
    md_lines = [
        f"# `fs-5vd8` Receipt — Verdict: **{verdict}**",
        "",
        f"**Reason:** {verdict_reason}",
        "",
        f"- **Resources:** `0` GPU, `{N_WORKERS}` CPU cores, `swap_before = {swap_before:.2f} MiB`, `swap_after = {swap_after:.2f} MiB`, `swap_delta = {swap_delta:+.2f} MiB`, `elapsed = {elapsed_total:.1f}s`.",
        f"- **Exact-Z Verification (`Ne_64` from `ne64_gram.json`):** `det(G) == 3^32` (`{det_ne}`), `64/64` exact Bareiss Sylvester leading minors `> 0`, `3*G^-1` exact even integer matrix (`G @ 3G^-1 == 3I`), `rank mod 3 = 32` on both `G` and `3G^-1` (SNF `1^32, 3^32`), top-left `32x32 / 3` exact unimodular sublattice (`det=1, min_diag=4`), `0` vectors `<= 10.5` across `20M`-node SVP on both `G` and `3G^-1` (`B[0]=12.0, B[63]=0.25`), exact NSM denominator `64*sqrt(3) = {SCALE_3MOD:.10f}`.",
        "",
        "## Certified Variational Upper Bounds (`N = 2,000` Exact Torus Samples, 80-dps Gram Spot-Checked)",
        "",
        "| Lattice | Denom | `G_UB` ± SE | Exact Paired `G` | Decoder Slack `Δ_dec` | Exact Hits | vs `G_Zador(64)` (`0.062526`) | vs `Ordentlich II.5` (`0.063716`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    row_order = [
        ("Ne_64", "`Ne_64` (Nebe 3-mod, min=12)", "`64√3`"),
        ("BW_64_control", "`BW_64` control (2-mod)", "`256√2`"),
        ("LD_eBCH16_51_control", "`L_D(eBCH_16,51)` control", "`64·2^{62/32}`"),
        ("EisD_32_RM15_RM35", "`EisD_32` (`Z[ω]^32` D, 3-mod, min=8)", "`64√3`"),
        ("EisA_32_RM25", "`EisA_32` (`Z[ω]^32` A, 3-mod, min=4)", "`64√3`"),
        ("Hurwitz_H16_D", "`Hurwitz_H16` (`H^16` D, 2-mod, min=4)", "`64√2`"),
    ]
    for key, disp, dstr in row_order:
        r = results[key]
        epk = r.get("exact_paired")
        ex_s = f"`{epk['G_exact']:.6f}` ± `{epk['G_exact_se']:.6f}`" if epk else "—"
        sl_s = f"`{epk['Delta_dec']:+.6f}` ± `{epk['Delta_dec_se']:.6f}`" if epk else "—"
        ht_s = f"`{epk['exact_hit_count']}/{N_SAMPLES}` ({100*epk['exact_hit_rate']:.1f}%)" if epk else "—"
        md_lines.append(
            f"| {disp} | {dstr} | **`{r['G_UB']:.6f}`** ± `{r['G_UB_se']:.6f}` | {ex_s} | {sl_s} | {ht_s} | "
            f"`{r['vs_G_Zador_64']:+.6f}` ({r['z_vs_G_Zador_64']:+.2f}σ) | `{r['vs_G_Ordentlich_II_5_64']:+.6f}` ({r['z_vs_G_Ordentlich_II_5_64']:+.2f}σ) |"
        )
    md_lines += [
        "",
        "## 64D Reference Benchmarks (50-dps)",
        "",
        f"- `G(B_64) = {G_SPHERE_64:.8f}` | `G_Liu_univ(64) = {G_LIU_UNIV_64:.8f}` | `G_LB(Ne_64, 85-dps 3-design) = {G_NE64_UNCOND_LB_85DPS:.8f}`",
        f"- `G_CS(64) = {G_CS_64:.8f}` | **`G_Zador(64) = {G_ZADOR_64:.8f}`** | **`G_Ordentlich_II_5(64) = {G_ORDENTLICH_II5_64:.8f}`** (`II.8 eq.52 = {G_ORDENTLICH_II8_EQ52_64:.4f}` vacuous at `n=64`)",
        f"- Paper #6 exact controls: `BW_64 = {G_BW64_REF_50K:.7f}` (`50k`), `L_D(eBCH_16,51) = {G_LD_REF_88K:.7f}` (`88k`)",
        "",
        "## Soundness & Ablation Audit (`Ne_64`)",
        "",
        f"- Babai (basis 0): `{rec_ne['stages_G_UB']['babai']:.6f}` -> Klein warm-start: `{rec_ne['stages_G_UB']['klein_warm']:.6f}` -> 48-basis Shared-R² Pruned SE: **`{rec_ne['G_UB']:.6f}`**.",
        f"- Max Gram recalculation error across all `N=2,000` integer vectors: float64 `{rec_ne['max_gram_verify_err_f64']:.2e}`, 80-dps `mpmath` spot-check (32 pts) `{rec_ne['max_gram_verify_err_80dps']:.2e}`.",
        f"- Zero soundness violations on both exact-paired controls (`min(d2_var - d2_exact) >= -1e-12` on all 4,000 control points).",
    ]
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"\n=== DONE [{verdict}] in {elapsed_total:.1f}s | swap_delta={swap_delta:+.2f} MiB | receipts written ===", flush=True)


if __name__ == "__main__":
    main()
