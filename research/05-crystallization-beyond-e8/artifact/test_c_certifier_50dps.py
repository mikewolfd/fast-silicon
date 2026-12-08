#!/usr/bin/env python3
"""
Unit tests, 50-dps mpmath.iv containment audit, negative controls, and speed benchmark
for libbw16_cert_iv.dylib!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ctypes
import json
import math
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
import mpmath as mp
from mpmath import iv

OUT_DIR = Path(__file__).resolve().parent
LIB_PATH = OUT_DIR / "libbw16_cert_iv.dylib"


def load_cert_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_vp = ctypes.c_void_p

    lib.bw16_fenv_self_test.argtypes = []
    lib.bw16_fenv_self_test.restype = ctypes.c_int

    lib.bw16_test_cos_sin.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.c_double, c_dp]
    lib.bw16_test_cos_sin.restype = None

    lib.bw16_shells_create.argtypes = [c_i64p, ctypes.c_int, c_i64p, ctypes.c_int]
    lib.bw16_shells_create.restype = c_vp

    lib.bw16_shells_free.argtypes = [c_vp]
    lib.bw16_shells_free.restype = None

    lib.bw16_assemble_blocks_iv.argtypes = [
        c_vp, c_i64p, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, ctypes.c_double,
        c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.bw16_assemble_blocks_iv.restype = ctypes.c_int

    lib.bw16_verify_ball_from_blocks_iv.argtypes = [
        c_i64p, ctypes.c_int64, ctypes.c_int, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp,
    ]
    lib.bw16_verify_ball_from_blocks_iv.restype = ctypes.c_int
    return lib


def dp(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def i64p(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def pack_const_iv(rec):
    c = rec["const_iv_f64"]
    return np.ascontiguousarray(np.array([
        c["twopi"][0], c["twopi"][1],
        c["fourpi2"][0], c["fourpi2"][1],
        c["cvv8"][0], c["cvv8"][1],
        c["cI8"][0], c["cI8"][1],
        c["cvv12"][0], c["cvv12"][1],
        c["cI12"][0], c["cI12"][1],
        c["r12_neg_floor"][0], c["r12_neg_floor"][1],
        c["r0_sq"][0], c["r0_sq"][1],
    ], dtype=np.float64))


def enforce_exact_skew_pt_272(N_in):
    """Project arbitrary 272x272 float64 matrix to EXACT bit-verified symmetric skew-PT subspace (vectorized!)."""
    Ms = 0.5 * (N_in + N_in.T)
    S = 0.5 * (Ms - Ms.reshape(17, 16, 17, 16).transpose(0, 3, 2, 1).reshape(272, 272))
    S4 = S.reshape(17, 16, 17, 16)
    # Extract strictly upper-triangle blocks (a < b) and strictly upper-triangle entries (i < j)
    ab_mask = np.triu(np.ones((17, 17), dtype=bool), k=1)
    ij_mask = np.triu(np.ones((16, 16), dtype=bool), k=1)
    U = np.where(ab_mask[:, None, :, None] & ij_mask[None, :, None, :], S4, 0.0)
    # Build exact bit-negated 4-fold mirror:
    #   (a, i, b, j) = +U
    #   (a, j, b, i) = -U
    #   (b, j, a, i) = +U
    #   (b, i, a, j) = -U
    out = (
        U
        - U.transpose(0, 3, 2, 1)
        + U.transpose(2, 3, 0, 1)
        - U.transpose(2, 1, 0, 3)
    )
    return np.ascontiguousarray(out.reshape(272, 272))


def psd_factor_16(M):
    """Return 16x16 matrix A such that A^T A approximates PSD part of M (and is >= 0 algebraically!)."""
    Ms = 0.5 * (M + M.T)
    ev, U = _safe_eigh(Ms)
    ev_pos = np.maximum(ev, 0.0)
    # A = diag(sqrt(ev_pos)) @ U^T => A^T A = U diag(ev_pos) U^T!
    return np.ascontiguousarray((np.sqrt(ev_pos)[:, None] * U.T))


def partial_transpose_272(M):
    return M.reshape(17, 16, 17, 16).transpose(0, 3, 2, 1).reshape(272, 272)


def proj_skew_pt_272(M):
    Ms = 0.5 * (M + M.T)
    return 0.5 * (Ms - partial_transpose_272(Ms))


# Precompute the exact rank-1-annihilating trace-mode killer K_{(a,i),(b,j)} = d_{ai}d_{bj} - d_{aj}d_{bi}
def build_trace_killer_272():
    K = np.zeros((17, 16, 17, 16), dtype=np.float64)
    for a in range(16):
        for b in range(16):
            if a != b:
                K[a + 1, a, b + 1, b] = 1.0
                K[a + 1, b, b + 1, a] = -1.0
    return K.reshape(272, 272)


TRACE_KILLER = build_trace_killer_272()


_EIGH_JITTER_272 = np.diag(np.linspace(1e-13, 3.7e-13, 272))
_EIGH_JITTER_16 = np.diag(np.linspace(1e-13, 3.7e-13, 16))


def _safe_eigh(M):
    """Untrusted float64 eigh resilient to Apple Accelerate dsyevd degenerate-multiplicity nonconvergence."""
    try:
        return np.linalg.eigh(M)
    except np.linalg.LinAlgError:
        jit = _EIGH_JITTER_272 if M.shape[0] == 272 else _EIGH_JITTER_16
        try:
            return np.linalg.eigh(M + jit)
        except np.linalg.LinAlgError:
            return np.linalg.eigh(M + 100.0 * jit)


def find_witnesses_fast(M0_mid, G_mid, Z_mid, r_f, k0_f, r0_f, use_clip, n_steps=60, early_stop=0.002):
    """
    Fast untrusted float64 witness optimizer (preconditioned by M0^{-1/2} with trace-mode init!).
    Returns (lam_pre, A_Sig, A_Gam, N_raw, Q_inv_chol, steps_used).
    """
    ev0, U0 = _safe_eigh(M0_mid)
    if ev0[0] <= 1e-3:
        return float(ev0[0]), None, None, None, None, 0
    sqrt_M0 = U0 @ (np.sqrt(ev0)[:, None] * U0.T)
    inv_sqrt = U0 @ ((1.0 / np.sqrt(ev0))[:, None] * U0.T)

    Gts = [inv_sqrt @ G_mid[a] @ inv_sqrt for a in range(16)]
    Z_pre = np.einsum("aibj,ip,jq->apbq", Z_mid.reshape(16, 16, 16, 16), inv_sqrt, inv_sqrt, optimize=True).reshape(256, 256)

    H_base = np.zeros((272, 272), dtype=np.float64)
    H_base[:16, :16] = np.eye(16)
    for a in range(16):
        B = 0.5 * r_f * Gts[a]
        H_base[:16, 16 * (a + 1):16 * (a + 2)] = B
        H_base[16 * (a + 1):16 * (a + 2), :16] = B
    H_base[16:, 16:] = 0.5 * (r_f ** 2) * Z_pre

    if use_clip:
        c00_g = (float(np.dot(k0_f, k0_f)) - r0_f ** 2) / (r_f ** 2)
        c0a_g = k0_f / r_f

    # Smart analytic trace-mode initialization!
    # Check Rayleigh quotient of 0.5*r^2*Z_pre on normalized vec(I_16) / 4:
    tr_vec = np.eye(16).reshape(256) / 4.0
    rq_tr = float(tr_vec @ H_base[16:, 16:] @ tr_vec)
    # On tr_vec, K has eigenvalue +15! Shift so trace mode >= +0.5!
    c_tr = max(0.0, (0.5 - rq_tr) / 15.0)
    N = c_tr * TRACE_KILLER

    Sigma = 0.45 * np.eye(16)
    Gamma = (0.10 * np.eye(16)) if use_clip else np.zeros((16, 16))

    def assemble(Sig, Gam, Nmat):
        H = H_base + Nmat
        if use_clip:
            H[:16, :16] -= (Sig + c00_g * Gam)
            for a in range(16):
                H[:16, 16 * (a + 1):16 * (a + 2)] -= c0a_g[a] * Gam
                H[16 * (a + 1):16 * (a + 2), :16] -= c0a_g[a] * Gam
                H[16 * (a + 1):16 * (a + 2), 16 * (a + 1):16 * (a + 2)] += (Sig - Gam)
        else:
            H[:16, :16] -= Sig
            for a in range(16):
                H[16 * (a + 1):16 * (a + 2), 16 * (a + 1):16 * (a + 2)] += Sig
        return H

    best_lam = -1e9
    best_Sig = Sigma.copy()
    best_Gam = Gamma.copy()
    best_N = N.copy()

    m_S = np.zeros((16, 16))
    m_G = np.zeros((16, 16))
    m_N = np.zeros((272, 272))
    beta1 = 0.7

    steps_used = 0
    for it in range(1, n_steps + 1):
        steps_used = it
        H = assemble(Sigma, Gamma, N)
        ev, U = _safe_eigh(H)
        lmin = float(ev[0])
        if lmin > best_lam:
            best_lam = lmin
            best_Sig = Sigma.copy()
            best_Gam = Gamma.copy()
            best_N = N.copy()
            if lmin >= early_stop:
                break
        temp = max(0.002, 0.12 * (0.93 ** it))
        sh = -(ev - lmin) / temp
        w = np.exp(np.maximum(sh, -40.0))
        w /= w.sum()
        act = w > 1e-6
        G = (U[:, act] * w[act][None, :]) @ U[:, act].T

        g_N = proj_skew_pt_272(G)
        g_S = -G[:16, :16].copy()
        for a in range(16):
            g_S += G[16 * (a + 1):16 * (a + 2), 16 * (a + 1):16 * (a + 2)]
        g_S = 0.5 * (g_S + g_S.T)

        gn_N = float(np.linalg.norm(g_N))
        gn_S = float(np.linalg.norm(g_S))
        lr_N = 0.65 * (0.95 ** it)
        lr_S = 0.25 * (0.95 ** it)
        m_N = beta1 * m_N + (1 - beta1) * (g_N / gn_N if gn_N > 1e-12 else g_N)
        m_S = beta1 * m_S + (1 - beta1) * (g_S / gn_S if gn_S > 1e-12 else g_S)
        N = proj_skew_pt_272(N + lr_N * m_N)
        Sigma = Sigma + lr_S * m_S
        es, Us = _safe_eigh(Sigma)
        Sigma = Us @ (np.maximum(es, 0.0)[:, None] * Us.T)

        if use_clip:
            g_Gam = -c00_g * G[:16, :16].copy()
            for a in range(16):
                g_Gam -= c0a_g[a] * (G[:16, 16 * (a + 1):16 * (a + 2)] + G[16 * (a + 1):16 * (a + 2), :16])
                g_Gam -= G[16 * (a + 1):16 * (a + 2), 16 * (a + 1):16 * (a + 2)]
            g_Gam = 0.5 * (g_Gam + g_Gam.T)
            gn_G = float(np.linalg.norm(g_Gam))
            lr_G = 0.15 * (0.95 ** it)
            m_G = beta1 * m_G + (1 - beta1) * (g_Gam / gn_G if gn_G > 1e-12 else g_Gam)
            Gamma = Gamma + lr_G * m_G
            eg, Ug = _safe_eigh(Gamma)
            Gamma = Ug @ (np.maximum(eg, 0.0)[:, None] * Ug.T)

    if best_lam <= 0.0:
        return best_lam, None, None, None, None, steps_used

    # Transform witnesses back to raw u-basis: Sig_raw = P^T Sig P, N_raw = (I17 otimes P^T) N (I17 otimes P)
    Sig_raw = sqrt_M0 @ best_Sig @ sqrt_M0
    A_Sig = psd_factor_16(Sig_raw)
    if use_clip:
        Gam_raw = sqrt_M0 @ best_Gam @ sqrt_M0
        A_Gam = psd_factor_16(Gam_raw)
    else:
        A_Gam = np.zeros((16, 16), dtype=np.float64)

    # Transform N blockwise by sqrt_M0 (P^T = P since symmetric)
    N4 = best_N.reshape(17, 16, 17, 16)
    N_raw4 = np.einsum("ip,apbq,jq->aibj", sqrt_M0, N4, sqrt_M0, optimize=True)
    N_raw = enforce_exact_skew_pt_272(N_raw4.reshape(272, 272))

    # Build raw H_mid in float64 to compute untrusted inverse Cholesky factor Q!
    Sig_act = A_Sig.T @ A_Sig
    Gam_act = A_Gam.T @ A_Gam if use_clip else np.zeros((16, 16))
    H_raw = N_raw.copy()
    H_raw[:16, :16] += M0_mid - Sig_act - (c00_g * Gam_act if use_clip else 0.0)
    for a in range(16):
        B = 0.5 * r_f * G_mid[a] - (c0a_g[a] * Gam_act if use_clip else 0.0)
        H_raw[:16, 16 * (a + 1):16 * (a + 2)] += B
        H_raw[16 * (a + 1):16 * (a + 2), :16] += B
    H_raw[16:, 16:] += 0.5 * (r_f ** 2) * Z_mid
    for a in range(16):
        H_raw[16 * (a + 1):16 * (a + 2), 16 * (a + 1):16 * (a + 2)] += Sig_act - (Gam_act if use_clip else 0.0)
    H_raw = 0.5 * (H_raw + H_raw.T)

    try:
        L = np.linalg.cholesky(H_raw)
        Q = np.ascontiguousarray(np.linalg.inv(L))
    except np.linalg.LinAlgError:
        return -1.0, A_Sig, A_Gam, N_raw, None, steps_used
    return best_lam, A_Sig, A_Gam, N_raw, Q, steps_used


def main():
    iv.dps = 50
    lib = load_cert_lib()
    rec = json.loads((OUT_DIR / "links12_exact_receipt.json").read_text())
    dat = np.load(OUT_DIR / "t8_exact_verified.npz")
    const_iv = pack_const_iv(rec)

    # 1. Hardware directed rounding self-test
    assert lib.bw16_fenv_self_test() == 1, "Hardware directed-rounding self-test FAILED!"
    print("[PASS] 1. Hardware ARM64 directed-rounding self-test passed!")

    # 2. 50-dps mpmath.iv verification of self-contained cos_sin_2pi_dyadic across 500 adversarial inputs!
    twopi_lo, twopi_hi = const_iv[0], const_iv[1]
    out4 = np.zeros(4, dtype=np.float64)
    rng = np.random.default_rng(2026)
    test_Ns = [0, 1, -1, 1 << 16, 1 << 17, (1 << 17) - 1, (1 << 17) + 1, 1 << 18, 1 << 19, (1 << 20) - 1, -(1 << 17), -(1 << 18)]
    test_Ns.extend(rng.integers(-(1 << 24), 1 << 24, size=500).tolist())
    max_w_cs = 0.0
    for N in test_Ns:
        lib.bw16_test_cos_sin(int(N), twopi_lo, twopi_hi, dp(out4))
        ang_iv = iv.mpf(2) * iv.pi * iv.mpf(int(N)) / iv.mpf(1 << 20)
        c_true = iv.cos(ang_iv)
        s_true = iv.sin(ang_iv)
        assert mp.mpf(out4[0]) <= c_true.a and c_true.b <= mp.mpf(out4[1]), f"cos containment failed at N={N}!"
        assert mp.mpf(out4[2]) <= s_true.a and s_true.b <= mp.mpf(out4[3]), f"sin containment failed at N={N}!"
        max_w_cs = max(max_w_cs, out4[1] - out4[0], out4[3] - out4[2])
    print(f"[PASS] 2. Self-contained interval cos/sin verified vs 50-dps mpmath.iv on {len(test_Ns)} dyadic inputs (max width={max_w_cs:.3e})!")

    # 3. Create shells & verify 50-dps containment of bw16_assemble_blocks_iv on a real T_8 orbit!
    rel8 = np.ascontiguousarray(dat["rel8_half"].astype(np.int64))
    rel12 = np.ascontiguousarray(dat["rel12_half"].astype(np.int64))
    sh = lib.bw16_shells_create(i64p(rel8), len(rel8), i64p(rel12), len(rel12))
    assert sh is not None

    k0_num32_all = dat["k0_num32"]
    # Pick a typical Tier-1 orbit (norm ~ 0.65)
    norms = np.linalg.norm(k0_num32_all.astype(np.float64) / 32.0, axis=1)
    oid_t1 = int(np.nonzero((norms > 0.65) & (norms < 0.72))[0][0])
    k0_num = np.ascontiguousarray(k0_num32_all[oid_t1] * (1 << 15), dtype=np.int64)

    M0_lo = np.zeros((16, 16), dtype=np.float64); M0_hi = np.zeros((16, 16), dtype=np.float64)
    G_lo = np.zeros((16, 16, 16), dtype=np.float64); G_hi = np.zeros((16, 16, 16), dtype=np.float64)
    Z_lo = np.zeros((256, 256), dtype=np.float64); Z_hi = np.zeros((256, 256), dtype=np.float64)

    e8_lo = np.ascontiguousarray(dat["R6_41_R8_elo"]); e8_hi = np.ascontiguousarray(dat["R6_41_R8_ehi"])
    o8_lo = np.ascontiguousarray(dat["R6_41_R8_olo"]); o8_hi = np.ascontiguousarray(dat["R6_41_R8_ohi"])
    c8 = float(dat["R6_41_R8_cush"][0])
    e12_lo = np.ascontiguousarray(dat["R6_41_R12_elo"]); e12_hi = np.ascontiguousarray(dat["R6_41_R12_ehi"])
    o12_lo = np.ascontiguousarray(dat["R6_41_R12_olo"]); o12_hi = np.ascontiguousarray(dat["R6_41_R12_ohi"])
    c12 = float(dat["R6_41_R12_cush"][0])

    t_asm1 = time.time()
    rc = lib.bw16_assemble_blocks_iv(
        sh, i64p(k0_num), 1, 41,
        dp(e8_lo), dp(e8_hi), dp(o8_lo), dp(o8_hi), c8,
        dp(e12_lo), dp(e12_hi), dp(o12_lo), dp(o12_hi), c12,
        dp(const_iv), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )
    dt_asm1 = (time.time() - t_asm1) * 1000.0
    assert rc == 0
    assert np.all(M0_lo <= M0_hi) and np.all(G_lo <= G_hi) and np.all(Z_lo <= Z_hi)

    # Independent 50-dps mpmath.iv recomputation of M0 (Tier-1 R8-only) to confirm STRICT containment!
    cvv8_q = Fraction(1086974101216, 1130441437125)
    cI8_q = Fraction(6246414688, 17391406725)
    cI12_q = Fraction(49171027, 177324147000)
    cvv8_iv = iv.mpf(cvv8_q.numerator) / iv.mpf(cvv8_q.denominator)
    cI8_iv = iv.mpf(cI8_q.numerator) / iv.mpf(cI8_q.denominator)
    r12_flr_iv = iv.mpf(2 * 30720) * (iv.mpf(cI12_q.numerator) / iv.mpf(cI12_q.denominator))

    M0_50 = [[iv.mpf(0) for _ in range(16)] for _ in range(16)]
    G0_50 = [[iv.mpf(0) for _ in range(16)] for _ in range(16)]
    sh_50 = r12_flr_iv
    gsh0_50 = iv.mpf(0)
    for vi in range(len(rel8)):
        v = rel8[vi]
        N_dot = int(np.dot(v, k0_num))
        ang = iv.mpf(2) * iv.pi * iv.mpf(N_dot) / iv.mpf(1 << 20)
        w = iv.mpf(1) - iv.cos(ang)
        ds = iv.mpf(2) * iv.pi * iv.sin(ang)
        sh_50 += w * cI8_iv
        if v[0] != 0:
            gsh0_50 += ds * cI8_iv * iv.mpf(int(v[0]))
        nz = np.nonzero(v)[0]
        for i in nz:
            for j in nz:
                M0_50[i][j] += w * cvv8_iv * iv.mpf(int(v[i] * v[j]))
                if v[0] != 0:
                    G0_50[i][j] += ds * cvv8_iv * iv.mpf(int(v[0] * v[i] * v[j]))
    for i in range(16):
        M0_50[i][i] -= sh_50
        G0_50[i][i] -= gsh0_50
        for j in range(16):
            assert mp.mpf(M0_lo[i, j]) <= M0_50[i][j].a and M0_50[i][j].b <= mp.mpf(M0_hi[i, j]), f"M0 containment fail ({i},{j})"
            assert mp.mpf(G_lo[0, i, j]) <= G0_50[i][j].a and G0_50[i][j].b <= mp.mpf(G_hi[0, i, j]), f"G0 containment fail ({i},{j})"
    print(f"[PASS] 3. Exact 50-dps mpmath.iv containment verified for ALL 256 entries of M0 and G_0 (max M0 width={np.max(M0_hi-M0_lo):.3e}, asm={dt_asm1:.2f}ms)!")

    # 4. End-to-end Tier-1 certification + timing!
    r6_num = rec["exact_dyadic_covering_lemmas"]["R6_dyad_num"]
    r6_f = r6_num / float(1 << 20)
    k0_f = k0_num.astype(np.float64) / float(1 << 20)
    t_opt = time.time()
    lam_pre, A_Sig, A_Gam, N_raw, Q, steps = find_witnesses_fast(
        0.5 * (M0_lo + M0_hi), 0.5 * (G_lo + G_hi), 0.5 * (Z_lo + Z_hi), r6_f, k0_f, 0.47, False, n_steps=45, early_stop=0.002
    )
    dt_opt = (time.time() - t_opt) * 1000.0
    t_ver = time.time()
    min_m = ctypes.c_double(0.0)
    max_hr = ctypes.c_double(0.0)
    st = lib.bw16_verify_ball_from_blocks_iv(
        i64p(k0_num), r6_num, 0, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig), dp(A_Gam), dp(N_raw), dp(Q),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    dt_ver = (time.time() - t_ver) * 1000.0
    assert st == 1 and min_m.value > 0.9, f"Tier-1 verification failed: st={st}, margin={min_m.value}"
    print(f"[PASS] 4a. Tier-1 (R8-only) C Rump-Gershgorin PASSED! steps={steps}, lam_pre={lam_pre:+.5f}, C_margin={min_m.value:+.6f}, max_H_rad={max_hr.value:.3e} (asm={dt_asm1:.1f}ms, opt={dt_opt:.1f}ms, ver={dt_ver:.1f}ms)")

    # 4b. Test Tier-2 (Full R8+R12 + Exterior-Ball Clipping near ||k0|| = 0.48)!
    oid_t2 = int(np.nonzero((norms > 0.47) & (norms < 0.52))[0][0])
    k0_num2 = np.ascontiguousarray(k0_num32_all[oid_t2] * (1 << 15), dtype=np.int64)
    k0_f2 = k0_num2.astype(np.float64) / float(1 << 20)
    t_asm2 = time.time()
    rc2 = lib.bw16_assemble_blocks_iv(
        sh, i64p(k0_num2), 0, 41,
        dp(e8_lo), dp(e8_hi), dp(o8_lo), dp(o8_hi), c8,
        dp(e12_lo), dp(e12_hi), dp(o12_lo), dp(o12_hi), c12,
        dp(const_iv), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )
    dt_asm2 = (time.time() - t_asm2) * 1000.0
    assert rc2 == 0
    t_opt2 = time.time()
    lam_pre2, A_Sig2, A_Gam2, N_raw2, Q2, steps2 = find_witnesses_fast(
        0.5 * (M0_lo + M0_hi), 0.5 * (G_lo + G_hi), 0.5 * (Z_lo + Z_hi), r6_f, k0_f2, 0.47, True, n_steps=110, early_stop=0.002
    )
    dt_opt2 = (time.time() - t_opt2) * 1000.0
    t_ver2 = time.time()
    st2 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(k0_num2), r6_num, 1, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig2), dp(A_Gam2), dp(N_raw2), dp(Q2),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    dt_ver2 = (time.time() - t_ver2) * 1000.0
    assert st2 == 1 and min_m.value > 0.5, f"Tier-2 clipped verification failed: st={st2}, margin={min_m.value}"
    print(f"[PASS] 4b. Tier-2 (Full+Clip ||k||={norms[oid_t2]:.4f}) C Rump-Gershgorin PASSED! steps={steps2}, lam_pre={lam_pre2:+.5f}, C_margin={min_m.value:+.6f}, max_H_rad={max_hr.value:.3e} (asm={dt_asm2:.1f}ms, opt={dt_opt2:.1f}ms, ver={dt_ver2:.1f}ms)")

    # 5. Deliberate Negative Controls on C Certifier!
    # NC-1: Corrupt 1 entry of N_raw by 1e-15 (breaks exact skew-PT symmetry) -> MUST return -3!
    N_bad = N_raw2.copy()
    N_bad[0, 17] += 1e-15
    st_nc1 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(k0_num2), r6_num, 1, dp(const_iv),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig2), dp(A_Gam2), dp(N_bad), dp(Q2),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    assert st_nc1 == -3, f"NC-1 failed: got {st_nc1}"

    # NC-2: Shift M0 downward by 1000*I so H is genuinely indefinite -> MUST REJECT (st == 0, margin < 0)!
    M0_lo_bad = M0_lo - 1000.0 * np.eye(16)
    M0_hi_bad = M0_hi - 1000.0 * np.eye(16)
    st_nc2 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(k0_num2), r6_num, 1, dp(const_iv),
        dp(M0_lo_bad), dp(M0_hi_bad), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig2), dp(A_Gam2), dp(N_raw2), dp(Q2),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    assert st_nc2 == 0 and min_m.value < 0.0, f"NC-2 failed: st={st_nc2}, margin={min_m.value}"
    m_nc2 = min_m.value

    # NC-3: Inflate cI -> 2.5 * cI (unstable potential!) -> MUST REJECT!
    const_bad = const_iv.copy()
    const_bad[6] *= 2.5; const_bad[7] *= 2.5
    const_bad[10] *= 2.5; const_bad[11] *= 2.5
    lib.bw16_assemble_blocks_iv(
        sh, i64p(k0_num2), 0, 41,
        dp(e8_lo), dp(e8_hi), dp(o8_lo), dp(o8_hi), c8,
        dp(e12_lo), dp(e12_hi), dp(o12_lo), dp(o12_hi), c12,
        dp(const_bad), dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
    )
    st_nc3 = lib.bw16_verify_ball_from_blocks_iv(
        i64p(k0_num2), r6_num, 1, dp(const_bad),
        dp(M0_lo), dp(M0_hi), dp(G_lo), dp(G_hi), dp(Z_lo), dp(Z_hi),
        dp(A_Sig2), dp(A_Gam2), dp(N_raw2), dp(Q2),
        ctypes.byref(min_m), ctypes.byref(max_hr),
    )
    assert st_nc3 == 0 and min_m.value < 0.0, f"NC-3 failed: st={st_nc3}, margin={min_m.value}"
    m_nc3 = min_m.value

    print(f"[PASS] 5. ALL 3 C-certifier negative controls STRICTLY REJECTED:")
    print(f"          NC-1 (1e-15 skew-PT break): status={st_nc1} (REJECTED)")
    print(f"          NC-2 (indefinite M0-1000I): status={st_nc2}, margin={m_nc2:+.3f} (REJECTED)")
    print(f"          NC-3 (inflated 2.5*cI)    : status={st_nc3}, margin={m_nc3:+.3f} (REJECTED)")

    lib.bw16_shells_free(sh)


if __name__ == "__main__":
    main()
