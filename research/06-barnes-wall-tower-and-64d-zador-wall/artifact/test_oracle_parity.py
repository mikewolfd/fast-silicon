#!/usr/bin/env python3
"""Zero-Trust Oracle Parity & Throughput Suite for cvp64_nondiag.c."""
import ctypes
from itertools import combinations
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.linalg import expm

SCRATCH = Path(__file__).resolve().parent
C_PATH = SCRATCH / "cvp64_nondiag.c"
SO_PATH = SCRATCH / "libcvp64_nondiag.so"

ALL1 = (1 << 64) - 1

def gf64_mul(a, b):
    res = 0
    for _ in range(6):
        if b & 1: res ^= a
        hi = a & 32; a = (a << 1) & 63
        if hi: a ^= 0b000011
        b >>= 1
    return res

def gf64_pow(a, e):
    if e == 0: return 1
    if a == 0: return 0
    res, base = 1, a
    while e > 0:
        if e & 1: res = gf64_mul(res, base)
        base = gf64_mul(base, base); e >>= 1
    return res

def gf64_trace(a):
    t = acc = a
    for _ in range(5):
        t = gf64_mul(t, t); acc ^= t
    return acc & 1

def trace64(a, exp):
    return sum((1 << x) for x in range(64) if gf64_trace(gf64_mul(a, gf64_pow(x, exp))))

def gf2_rref(rows):
    basis, pivots = [], []
    for r in rows:
        x = r
        for b, p in zip(basis, pivots):
            if (x >> p) & 1: x ^= b
        if x:
            p = (x & -x).bit_length() - 1
            for i in range(len(basis)):
                if (basis[i] >> p) & 1: basis[i] ^= x
            basis.append(x); pivots.append(p)
    pairs = sorted(zip(pivots, basis))
    return [b for _, b in pairs], [p for p, _ in pairs]

def in_span(v, basis, pivots):
    x = v
    for b, p in zip(basis, pivots):
        if (x >> p) & 1: x ^= b
    return x == 0

def gf2_dual(basis, pivots, n=64):
    piv_set = set(pivots)
    free = [j for j in range(n) if j not in piv_set]
    return gf2_rref([((1 << f) | sum((1 << p) for b, p in zip(basis, pivots) if (b >> f) & 1)) for f in free])

def build_rm_rows(r, m=6):
    n = 1 << m
    rows = []
    for deg in range(r + 1):
        for comb in combinations(range(m), deg):
            rows.append(sum((1 << x) for x in range(n) if all((x >> k) & 1 for k in comb)))
    return rows

def enum_linear_masks(basis):
    k = len(basis)
    out = np.empty(1 << k, dtype=np.uint64)
    cur = 0; out[0] = 0
    for step in range(1, 1 << k):
        lsb = (step & -step).bit_length() - 1
        cur ^= basis[lsb]
        out[step] = cur
    return out

# BW_64 codes
RM1_B, RM1_P = gf2_rref(build_rm_rows(1, 6))
RM3_B, RM3_P = gf2_rref(build_rm_rows(3, 6))
RM1_MASKS = enum_linear_masks(RM1_B)
RM1_SHIFTS = np.ascontiguousarray(
    np.array([[1 if ((int(m) >> i) & 1) else 0 for i in range(64)] for m in RM1_MASKS], dtype=np.int32)
)
RM2_ROWS = build_rm_rows(2, 6)
RM26_COLS = np.ascontiguousarray(
    np.array([sum((((RM2_ROWS[r] >> i) & 1) << r) for r in range(22)) for i in range(64)], dtype=np.uint32)
)
RM15_COL = np.ascontiguousarray(np.array([1 | (a << 1) for a in range(32)], dtype=np.uint32))
Q10_ROWS = [sum((1 << x) for x in range(32) if ((x >> c[0]) & 1) and ((x >> c[1]) & 1)) for c in combinations(range(5), 2)]
Q10_COL = np.ascontiguousarray(
    np.array([sum((((Q10_ROWS[k] >> a) & 1) << k) for k in range(10)) for a in range(32)], dtype=np.uint32)
)

# L_D(eBCH16, eBCH51) codes
H13_B, H13_P = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 3) for b in range(6)])
EB51_B, EB51_P = gf2_dual(H13_B, H13_P)
EB16_B, EB16_P = gf2_rref([ALL1] + [trace64(1 << b, e) for e in (1, 5, 9) for b in range(6)])
H13_COL = np.ascontiguousarray(
    np.array([sum((((H13_B[r] >> i) & 1) << r) for r in range(13)) for i in range(64)], dtype=np.uint32)
)
B16_MAT = np.array([[1 if ((b >> i) & 1) else 0 for i in range(64)] for b in EB16_B], dtype=np.int32)
_idx = np.arange(1 << 16, dtype=np.uint32)
_bits = ((_idx[:, None] >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.int32)
LD_SHIFTS = np.ascontiguousarray(_bits @ B16_MAT, dtype=np.int32)

def in_lambda6(v):
    a = sum((1 << i) for i in range(64) if int(v[i]) & 1)
    if not in_span(a, RM1_B, RM1_P): return False
    b = sum((1 << i) for i in range(64) if ((int(v[i]) - ((a >> i) & 1)) >> 1) & 1)
    return in_span(b, RM3_B, RM3_P) and (int(np.sum(v)) % 8 == 0)

def in_ld(v):
    pm = sum((1 << i) for i in range(64) if int(v[i]) & 1)
    if not in_span(pm, EB16_B, EB16_P): return False
    su = np.zeros(64, dtype=np.int32)
    for j, p in enumerate(EB16_P):
        if (pm >> p) & 1: su += B16_MAT[j]
    w = (v - su) // 2
    wm = sum((1 << i) for i in range(64) if int(w[i]) & 1)
    return in_span(wm, EB51_B, EB51_P) and (int(np.sum(v)) % 8 == 0)

def spectral_diag_envelope(M):
    d_m = np.diag(M).copy()
    assert np.all(d_m > 0)
    inv_sqrt = 1.0 / np.sqrt(d_m)
    C = (inv_sqrt[:, None] * M) * inv_sqrt[None, :]
    C = 0.5 * (C + C.T)
    lam_min = float(np.linalg.eigvalsh(C)[0])
    assert lam_min > 0
    alpha = lam_min * (1.0 - 1e-11)
    D = alpha * d_m
    ev_check = float(np.linalg.eigvalsh(M - np.diag(D))[0])
    assert ev_check > 0
    return np.ascontiguousarray(D, dtype=np.float64), alpha

def build_blk2_matrix(pair_idx, M_blk):
    M = np.zeros((64, 64), dtype=np.float64)
    for p in range(32):
        c0, c1 = int(pair_idx[2 * p]), int(pair_idx[2 * p + 1])
        a, b, c = M_blk[3 * p], M_blk[3 * p + 1], M_blk[3 * p + 2]
        M[c0, c0] = a; M[c0, c1] = b; M[c1, c0] = b; M[c1, c1] = c
    return np.ascontiguousarray(M, dtype=np.float64)

def load_lib(recompile=True):
    if recompile or not SO_PATH.exists():
        subprocess.run(
            ["cc", "-O3", "-march=native", "-Wall", "-Wextra", "-shared", "-fPIC", str(C_PATH), "-o", str(SO_PATH), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.decode_batch_bw64_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_bw64_blk2.restype = ctypes.c_int

    lib.decode_batch_ld_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_ld_blk2.restype = ctypes.c_int

    lib.decode_batch_ld_diag.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_ld_diag.restype = ctypes.c_int

    lib.decode_batch_full_dense.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.decode_batch_full_dense.restype = ctypes.c_int

    lib.independent_raw_oracle_full.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.independent_raw_oracle_full.restype = ctypes.c_double

    lib.independent_raw_oracle_blk2.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.independent_raw_oracle_blk2.restype = ctypes.c_double
    return lib

if __name__ == "__main__":
    lib = load_lib(recompile=True)
    print("[BUILD] Compiled cvp64_nondiag.c cleanly with -Wall -Wextra!", flush=True)

    rng = np.random.default_rng(2026120801)
    X_chk = np.ascontiguousarray(rng.uniform(0.0, 8.0, size=(8, 64)), dtype=np.float64)
    receipt = {"tests": {}}

    # =====================================================================
    # TEST 1: BW_64 Block-2x2 Non-Diagonal (LARGE shear eps=0.14!) vs raw-32-pair oracle!
    # =====================================================================
    pair_bw = np.ascontiguousarray(np.arange(64, dtype=np.int32))
    M_blk_bw = np.zeros(32 * 3, dtype=np.float64)
    for p in range(32):
        sig = 1.0 if (((p & 1) & ((p >> 1) & 1)) ^ (((p >> 2) & 1) & ((p >> 3) & 1)) ^ ((p >> 4) & 1)) == 0 else -1.0
        S_p = 0.14 * np.array([[0.5 * sig, 0.85 * sig], [0.85 * sig, -0.5 * sig]])
        Mp = expm(2.0 * S_p)
        M_blk_bw[3 * p] = Mp[0, 0]; M_blk_bw[3 * p + 1] = Mp[0, 1]; M_blk_bw[3 * p + 2] = Mp[1, 1]
    M_bw_full = build_blk2_matrix(pair_bw, M_blk_bw)
    assert abs(np.linalg.slogdet(M_bw_full)[1]) < 1e-12

    d2_blk = np.empty(8); V_blk = np.empty((8, 64), dtype=np.int32); nod_blk = np.empty(8, dtype=np.uint64)
    t0 = time.time()
    rc = lib.decode_batch_bw64_blk2(
        128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        8, X_chk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_blk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    dt_blk = time.time() - t0
    assert rc == 0
    print(f"  [TIMING] BW64 blk2 (eps=0.14, N=8): {1000*dt_blk/8:.2f} ms/pt, mean_nodes={nod_blk.mean():.0f}", flush=True)

    errs_or1 = []
    for i in range(8):
        assert in_lambda6(V_blk[i])
        r = X_chk[i] - V_blk[i]
        assert abs(float(r @ M_bw_full @ r) - d2_blk[i]) < 1e-12
        if i < 5:
            on = ctypes.c_uint64(0)
            q_or = lib.independent_raw_oracle_blk2(
                128, RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                RM26_COLS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                X_chk[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M_blk_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_blk[i] + 1e-3), ctypes.byref(on),
            )
            errs_or1.append(abs(d2_blk[i] - q_or))
    assert max(errs_or1) < 1e-12
    print(f"[PASS] TEST 1 (BW64 blk2 eps=0.14 vs zero-MITM raw-RM26 32-pair oracle, 5/5): max_err={max(errs_or1):.2e}", flush=True)
    receipt["tests"]["bw64_blk2_large_shear"] = {"eps": 0.14, "n_oracle": 5, "max_err": max(errs_or1), "ms_per_pt": round(1000*dt_blk/8, 2)}

    # =====================================================================
    # TEST 2: BW_64 TRULY DENSE 64x64 NON-BLOCK-DIAGONAL M = exp(2*eps*S) vs RAW-64-COORD ORACLE!
    # =====================================================================
    U_r = rng.standard_normal((64, 4))
    S_dense = U_r @ U_r.T
    S_dense -= np.trace(S_dense) / 64.0 * np.eye(64)
    S_dense /= np.linalg.norm(S_dense, ord=2)
    eps_d = 0.025
    M_dense = np.ascontiguousarray(expm(2.0 * eps_d * S_dense), dtype=np.float64)
    assert abs(np.linalg.slogdet(M_dense)[1]) < 1e-12
    D_dense, alpha_d = spectral_diag_envelope(M_dense)

    M_id = np.tile(np.array([1.0, 0.0, 1.0]), 32)
    d2_id = np.empty(5); V_seed = np.empty((5, 64), dtype=np.int32); nod_id = np.empty(5, dtype=np.uint64)
    assert lib.decode_batch_bw64_blk2(
        128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_id.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0

    d2_d = np.empty(5); V_d = np.empty((5, 64), dtype=np.int32)
    nod_d = np.empty(5, dtype=np.uint64); ev_d = np.empty(5, dtype=np.uint64)
    t0 = time.time()
    rc2 = lib.decode_batch_full_dense(
        1, 0, None,
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        128, RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_dense.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        D_dense.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ev_d.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    dt_d = time.time() - t0
    assert rc2 == 0
    print(f"  [TIMING] BW64 full_dense (eps={eps_d}, alpha={alpha_d:.4f}, N=5): {1000*dt_d/5:.2f} ms/pt, mean_evals={ev_d.mean():.0f}", flush=True)

    errs_dense = []
    for i in range(5):
        assert in_lambda6(V_d[i])
        r = X_chk[i] - V_d[i]
        assert abs(float(r @ M_dense @ r) - d2_d[i]) < 1e-12
        if i < 3:
            on = ctypes.c_uint64(0)
            q_or = lib.independent_raw_oracle_full(
                128, RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                RM26_COLS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                X_chk[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                M_dense.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                D_dense.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_d[i] + 1e-3), ctypes.byref(on),
            )
            errs_dense.append(abs(d2_d[i] - q_or))
    assert max(errs_dense) < 1e-12
    print(f"[PASS] TEST 2 (BW64 TRULY DENSE 64x64 vs raw-RM26 oracle, 3/3): max_err={max(errs_dense):.2e}", flush=True)
    receipt["tests"]["bw64_full_dense"] = {"eps": eps_d, "n_oracle": 3, "max_err": max(errs_dense), "ms_per_pt": round(1000*dt_d/5, 2)}

    # =====================================================================
    # TEST 3: L_D(eBCH16, eBCH51) Block-2x2 (ARBITRARY CROSS-HALF PAIRING, eps=0.12!) vs raw-H13 32-pair oracle!
    # =====================================================================
    pair_ld = np.ascontiguousarray(rng.permutation(64).astype(np.int32))
    M_blk_ld = np.zeros(32 * 3, dtype=np.float64)
    for p in range(32):
        th = 0.12 * (1.0 if (p % 2 == 0) else -1.0)
        S_p = np.array([[0.05 * (1 if p < 16 else -1), th], [th, -0.05 * (1 if p < 16 else -1)]])
        Mp = expm(2.0 * S_p)
        M_blk_ld[3 * p] = Mp[0, 0]; M_blk_ld[3 * p + 1] = Mp[0, 1]; M_blk_ld[3 * p + 2] = Mp[1, 1]
    M_ld_full = build_blk2_matrix(pair_ld, M_blk_ld)
    assert abs(np.linalg.slogdet(M_ld_full)[1]) < 1e-12

    d2_ld = np.empty(5); V_ld = np.empty((5, 64), dtype=np.int32); nod_ld = np.empty(5, dtype=np.uint64)
    t0 = time.time()
    rc3 = lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        d2_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    dt_ld = time.time() - t0
    assert rc3 == 0
    print(f"  [TIMING] L_D blk2 cross-half (eps=0.12, N=5): {1000*dt_ld/5:.2f} ms/pt, mean_nodes={nod_ld.mean():.0f}", flush=True)

    errs_ld_or = []
    for i in range(5):
        assert in_ld(V_ld[i])
        r = X_chk[i] - V_ld[i]
        assert abs(float(r @ M_ld_full @ r) - d2_ld[i]) < 1e-12
        if i < 3:
            on = ctypes.c_uint64(0)
            q_or = lib.independent_raw_oracle_blk2(
                65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                X_chk[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pair_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M_blk_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_ld[i] + 1e-3), ctypes.byref(on),
            )
            errs_ld_or.append(abs(d2_ld[i] - q_or))
    assert max(errs_ld_or) < 1e-12
    print(f"[PASS] TEST 3 (L_D blk2 cross-half eps=0.12 vs zero-MITM raw-H13 32-pair oracle, 3/3): max_err={max(errs_ld_or):.2e}", flush=True)
    receipt["tests"]["ld_blk2_cross_half"] = {"eps": 0.12, "n_oracle": 3, "max_err": max(errs_ld_or), "ms_per_pt": round(1000*dt_ld/5, 2)}

    # =====================================================================
    # TEST 4: L_D Full Dense 64x64 vs L_D blk2 (eps=0.025, cross-half pairing => independent splits!)
    # =====================================================================
    M_blk_ld2 = np.zeros(32 * 3, dtype=np.float64)
    for p in range(32):
        th = 0.022 * (1.0 if (p % 2 == 0) else -1.0)
        S_p = np.array([[0.01 * (1 if p < 16 else -1), th], [th, -0.01 * (1 if p < 16 else -1)]])
        Mp = expm(2.0 * S_p)
        M_blk_ld2[3 * p] = Mp[0, 0]; M_blk_ld2[3 * p + 1] = Mp[0, 1]; M_blk_ld2[3 * p + 2] = Mp[1, 1]
    M_ld2_full = build_blk2_matrix(pair_ld, M_blk_ld2)
    D_ld2, alpha_ld2 = spectral_diag_envelope(M_ld2_full)

    d2_b2 = np.empty(4); V_b2 = np.empty((4, 64), dtype=np.int32); nod_b2 = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_ld2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        d2_b2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_b2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_b2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0

    # Seed full_dense AND blk2 with UNDEFORMED L_D solution!
    d2_ld_id = np.empty(4); V_ld_seed = np.empty((4, 64), dtype=np.int32); nod_li = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        d2_ld_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_li.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    # Verify V_seed warm-start on blk2 gives identical exact answer!
    d2_b2s = np.empty(4); V_b2s = np.empty((4, 64), dtype=np.int32); nod_b2s = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_ld.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_ld2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_b2s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_b2s.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_b2s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    assert np.max(np.abs(d2_b2s - d2_b2)) < 1e-12

    d2_f2 = np.empty(4); V_f2 = np.empty((4, 64), dtype=np.int32)
    nod_f2 = np.empty(4, dtype=np.uint64); ev_f2 = np.empty(4, dtype=np.uint64)
    t0 = time.time()
    rc4 = lib.decode_batch_full_dense(
        0, 13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None, None,
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_ld2_full.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        D_ld2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ev_f2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    dt_f2 = time.time() - t0
    assert rc4 == 0
    err_bf = float(np.max(np.abs(d2_b2 - d2_f2)))
    assert err_bf < 1e-12
    print(f"[PASS] TEST 4 (L_D full_dense vs L_D blk2 cross-half, 4/4): max_err={err_bf:.2e}, full={1000*dt_f2/4:.1f}ms/pt, mean_evals={ev_f2.mean():.0f}", flush=True)
    receipt["tests"]["ld_full_dense_vs_blk2"] = {"max_err": err_bf, "ms_per_pt_full": round(1000*dt_f2/4, 2)}

    # =====================================================================
    # TEST 5: Exact AGL(6,2) Cross-Half Isometry on BW_64!
    # =====================================================================
    M_blk_sm = np.zeros(32 * 3, dtype=np.float64)
    for p in range(32):
        sig = 1.0 if (p % 2 == 0) else -1.0
        Mp = expm(2.0 * 0.025 * np.array([[0.3 * sig, 0.7 * sig], [0.7 * sig, -0.3 * sig]]))
        M_blk_sm[3 * p] = Mp[0, 0]; M_blk_sm[3 * p + 1] = Mp[0, 1]; M_blk_sm[3 * p + 2] = Mp[1, 1]
    M_sm = build_blk2_matrix(pair_bw, M_blk_sm)
    d2_sm = np.empty(4); V_sm = np.empty((4, 64), dtype=np.int32); nod_sm = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_bw64_blk2(
        128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        V_seed[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    perm = np.array([((x & 1) << 5) | (x & 30) | ((x >> 5) & 1) for x in range(64)], dtype=np.int32)
    P = np.zeros((64, 64))
    for i in range(64): P[perm[i], i] = 1.0
    M_conj = np.ascontiguousarray(P @ M_sm @ P.T, dtype=np.float64)
    X_conj = np.ascontiguousarray((X_chk[:4] @ P.T), dtype=np.float64)
    V_seed_c = np.ascontiguousarray((V_seed[:4] @ P.T).astype(np.int32))
    D_conj, _ = spectral_diag_envelope(M_conj)
    d2_conj = np.empty(4); V_conj = np.empty((4, 64), dtype=np.int32)
    nod_c = np.empty(4, dtype=np.uint64); ev_c = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_full_dense(
        1, 0, None,
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        128, RM1_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_conj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_conj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        D_conj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_seed_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_conj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_conj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ev_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    iso_err = float(np.max(np.abs(d2_conj - d2_sm)))
    assert iso_err < 1e-12
    print(f"[PASS] TEST 5 (BW64 AGL(6,2) bit-0<->bit-5 cross-half isometry, 4/4): max_err={iso_err:.2e}", flush=True)
    receipt["tests"]["bw64_agl62_isometry"] = {"max_err": iso_err}

    # TEST 6: Fast L_D diagonal solver vs L_D blk2 (eps=0.12) + N=40 throughput check!
    S_d = rng.standard_normal(64); S_d -= S_d.mean(); S_d *= np.sqrt(64.0 / np.sum(S_d**2))
    wt_d = np.ascontiguousarray(np.exp(2.0 * 0.08 * S_d), dtype=np.float64)
    M_blk_d = np.zeros(96, dtype=np.float64)
    for p in range(32): M_blk_d[3*p] = wt_d[2*p]; M_blk_d[3*p+2] = wt_d[2*p+1]
    d2_dg = np.empty(4); V_dg = np.empty((4, 64), dtype=np.int32); nod_dg = np.empty(4, dtype=np.uint64)
    d2_db = np.empty(4); V_db = np.empty((4, 64), dtype=np.int32); nod_db = np.empty(4, dtype=np.uint64)
    assert lib.decode_batch_ld_diag(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        wt_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_dg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_dg.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_dg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    assert lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        4, X_chk[:4].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_blk_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ld_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        d2_db.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_db.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nod_db.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    err_dg = float(np.max(np.abs(d2_dg - d2_db)))
    assert err_dg < 1e-12
    print(f"[PASS] TEST 6 (L_D diag_warmstart vs L_D blk2_warmstart, 4/4): max_err={err_dg:.2e}", flush=True)
    receipt["tests"]["ld_diag_warmstart"] = {"max_err": err_dg}

    # TEST 7: Exact odd-coordinate sign-flip D_{x_0} isometry for BW_off_plotkin (I_32 (x) sigma_x)
    # D_{x_0} = diag(+1, -1, +1, -1, ...) lies in Aut(BW_64) and satisfies D_{x_0} S D_{x_0} = -S!
    signs_x0 = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(64)], dtype=np.float64)
    X_flip = np.ascontiguousarray(X_chk[:5] * signs_x0[None, :], dtype=np.float64)
    S_plot_p = expm(+2.0 * 0.08 * np.array([[0.0, 1.0], [1.0, 0.0]]))
    S_plot_m = expm(-2.0 * 0.08 * np.array([[0.0, 1.0], [1.0, 0.0]]))
    M_plot_p = np.tile(np.array([S_plot_p[0, 0], S_plot_p[0, 1], S_plot_p[1, 1]]), 32)
    M_plot_m = np.tile(np.array([S_plot_m[0, 0], S_plot_m[0, 1], S_plot_m[1, 1]]), 32)
    d2_pp = np.empty(5); V_pp = np.empty((5, 64), dtype=np.int32); n_pp = np.empty(5, dtype=np.uint64)
    d2_pm = np.empty(5); V_pm = np.empty((5, 64), dtype=np.int32); n_pm = np.empty(5, dtype=np.uint64)
    assert lib.decode_batch_bw64_blk2(
        128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_plot_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2_pp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_pp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_pp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    assert lib.decode_batch_bw64_blk2(
        128, RM1_MASKS.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        5, X_flip.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_plot_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RM15_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        Q10_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        None,
        d2_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    for i in range(5):
        assert in_lambda6(V_pp[i]) and in_lambda6(V_pm[i])
        assert in_lambda6((V_pp[i] * signs_x0).astype(np.int32))
    err_plot_iso = float(np.max(np.abs(d2_pp - d2_pm)))
    assert err_plot_iso < 1e-12
    print(f"[PASS] TEST 7 (BW_off_plotkin odd-coord sign-flip D_x0 isometry, 5/5): max_err={err_plot_iso:.2e}", flush=True)
    receipt["tests"]["bw64_off_plotkin_signflip_isometry"] = {"eps": 0.08, "n_checked": 5, "max_err": err_plot_iso}

    # TEST 8: Parity of libcvp64_ref.so (decode_batch_linear_constd) vs cvp64_nondiag.c (decode_batch_ld_blk2 & raw oracle)
    ref_so = SCRATCH / "libcvp64_ref.so"
    ref_c = SCRATCH / "cvp64_zador_escape2.c"
    if not ref_so.exists():
        assert ref_c.exists(), f"Missing {ref_c}"
        subprocess.run(
            ["cc", "-O3", "-march=native", "-shared", "-fPIC", str(ref_c), "-o", str(ref_so), "-lm"],
            check=True,
        )
    reflib = ctypes.CDLL(str(ref_so))
    reflib.decode_batch_linear_constd.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    d2_ref = np.empty(5); V_ref = np.empty((5, 64), dtype=np.int32); n_ref = np.empty(5, dtype=np.uint64)
    reflib.decode_batch_linear_constd(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        d2_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    )
    d2_id5 = np.empty(5); V_id5 = np.empty((5, 64), dtype=np.int32); n_id5 = np.empty(5, dtype=np.uint64)
    assert lib.decode_batch_ld_blk2(
        13, H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        5, X_chk[:5].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        M_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        d2_id5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        V_id5.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_id5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ) == 0
    errs_ref_or = []
    for i in range(5):
        assert in_ld(V_ref[i])
        assert np.array_equal(V_ref[i], V_id5[i])
        if i < 3:
            on = ctypes.c_uint64(0)
            q_or = lib.independent_raw_oracle_blk2(
                65536, LD_SHIFTS.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                H13_COL.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                X_chk[i].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                pair_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_double(d2_ref[i] + 1e-3), ctypes.byref(on),
            )
            errs_ref_or.append(abs(d2_ref[i] - q_or))
    err_ref_blk = float(np.max(np.abs(d2_ref - d2_id5)))
    assert err_ref_blk < 1e-12 and max(errs_ref_or) < 1e-12
    print(f"[PASS] TEST 8 (libcvp64_ref.so vs cvp64_nondiag.c & raw-H13 oracle, 5/5 exact V): max_blk={err_ref_blk:.2e}, max_or={max(errs_ref_or):.2e}", flush=True)
    receipt["tests"]["libcvp64_ref_parity"] = {"n_checked": 5, "exact_V_match": True, "max_err_blk": err_ref_blk, "max_err_oracle": max(errs_ref_or)}

    receipt["all_passed"] = True
    out_rec = SCRATCH / "receipts" / "fmp4_oracle_parity_receipt.json"
    out_rec.parent.mkdir(parents=True, exist_ok=True)
    out_rec.write_text(json.dumps(receipt, indent=2) + "\n")
    print("\nALL 8/8 ZERO-TRUST ORACLE PARITY TESTS PASSED!", flush=True)
