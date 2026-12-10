#!/usr/bin/env python3
"""
Stage-0 Part A CPU Orbit-Collapse Probe for Ticket fs-55ym ([P4]):
Compress Paper #5 Leech Lambda_24 T_8 certificate (4,951 Co_0 orbits: 301 ball + 4,650 exterior)
via BW16-Half2's EXACT Voronoi directional contraction (|v . delta| <= ||v||^2 / 16 => R4 <= pi/2, R6 <= 3pi/4)
+ exact P=8 finite-phase collapse using the VERBATIM 50-dps exact-dyadic universal envelopes
from scratch/thm_5_bw16_half2/universal_envelopes_50dps.json (ZERO per-orbit trig!).

Runs across ALL 4,951 T_8 orbits (4,650 exterior x 8 zero-MC Dawson-Sankoff polytope vertices)
on <= 4 CPU workers (1 BLAS thread/worker), ZERO GPU, ZERO mlx, ZERO lake/lean!
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import re
import json
import math
import time
import ctypes
import resource
import subprocess
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
import numpy as np

assert "mlx" not in sys.modules

REPO_ROOT = Path(__file__).resolve().parents[4]
ARTIFACT_DIR = REPO_ROOT / "research" / "05-crystallization-beyond-e8" / "artifact"
BW16_DIR = REPO_ROOT / "scratch" / "thm_5_bw16_half2"
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ARTIFACT_DIR))

from leech_golay_fast import build_g24_tables
from certify_leech_ball_11design_50dps import weights_frac

D_ENV = 16384
N_R4 = 98280
R_INT = 0.5        # ||delta_int|| <= 1/2  (exact: delta_int = sqrt(8)*delta, ||delta|| <= sqrt(2)/8)
R_INT_SQ = 0.25    # ||delta_int||^2 <= 1/4
R0_BALL_Q = Fraction(115, 100)
R0_INT_SQ_Q = 8 * (R0_BALL_Q ** 2)  # exact 529/50 = 10.58!
R0_INT_SQ = float(R0_INT_SQ_Q)
MIN_CERT_MARGIN = 1e-4


def swap_used_mib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else -1.0


def peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def build_basis11_and_octads():
    cws, _, _, octads, _, _, _ = build_g24_tables()
    half_cws = [c for c in cws if (c & 1) == 0]
    assert len(half_cws) == 2048
    basis11 = []
    piv = {}
    for m in half_cws:
        x = m
        for p in sorted(piv.keys(), reverse=True):
            if (x >> p) & 1:
                x ^= piv[p]
        if x:
            piv[x.bit_length() - 1] = x
            basis11.append(m)
    assert len(basis11) == 11
    return np.ascontiguousarray(octads, dtype=np.int32), np.ascontiguousarray(basis11, dtype=np.uint32)


def load_bw16_r8_envelopes():
    env_full = json.loads((BW16_DIR / "universal_envelopes_50dps.json").read_text())
    assert int(env_full["D_env"]) == D_ENV
    assert env_full["R8_b_exact"] == "1/4"
    assert env_full["R12_b_exact"] == "3/8"
    env = env_full["R8"]
    d0_m = np.ascontiguousarray([env[str(r)]["min_num"][0] for r in range(8)], dtype=np.int64)
    d1_m = np.ascontiguousarray([env[str(r)]["min_num"][1] for r in range(8)], dtype=np.int64)
    d2_m = np.ascontiguousarray([env[str(r)]["min_num"][2] for r in range(8)], dtype=np.int64)
    d0_p = np.ascontiguousarray([env[str(r)]["max_num"][0] for r in range(8)], dtype=np.int64)
    d1_p = np.ascontiguousarray([env[str(r)]["max_num"][1] for r in range(8)], dtype=np.int64)
    d2_p = np.ascontiguousarray([env[str(r)]["max_num"][2] for r in range(8)], dtype=np.int64)
    return d0_m, d1_m, d2_m, d0_p, d1_p, d2_p


def load_zmc_polytope():
    ds = json.loads((ARTIFACT_DIR / "receipts" / "leech_stage2_dawson_sankoff_50dps_receipt.json").read_text())
    verts_q = []
    verts_f = []
    for v in ds["zero_mc_ds_polytope_vertices"]:
        Wvv4, WI4, _, WI6 = weights_frac(Fraction(v["G"]), Fraction(v["th6"]), Fraction(v["eta6"]))
        D6 = 2 * WI6
        verts_q.append((Wvv4, WI4, D6))
        verts_f.append((float(Wvv4), float(WI4), float(D6)))
    assert len(verts_f) == 8
    v_order = sorted(range(8), key=lambda i: verts_f[i][0] / 6.0 - verts_f[i][1] - verts_f[i][2])

    # Sound 1-box dominance (proves ALL 8 vertices at once!)
    box1_q = (
        min(v[0] for v in verts_q),
        max(v[1] for v in verts_q),
        max(v[2] for v in verts_q),
    )
    box1_f = tuple(float(x) for x in box1_q)

    # Sound 3-box dominance covering {0,4}, {1,5}, {2,3,6,7} (3 checks = proves ALL 8 vertices!)
    groups = ([0, 4], [1, 5], [2, 3, 6, 7])
    boxes3_q = [
        (
            min(verts_q[i][0] for i in g),
            max(verts_q[i][1] for i in g),
            max(verts_q[i][2] for i in g),
        )
        for g in groups
    ]
    # Order tightest first (group {2,3,6,7} first!)
    boxes3_q.sort(key=lambda b: float(b[0]) / 6.0 - float(b[1]) - float(b[2]))
    boxes3_f = [tuple(float(x) for x in b) for b in boxes3_q]
    return verts_q, verts_f, v_order, box1_q, box1_f, boxes3_q, boxes3_f


def fast_congruence_576(Z576, P):
    """Compute (I_24 kron P) Z576 (I_24 kron P) via two contiguous BLAS GEMMs (~0.15 ms!)."""
    # Z576 reshaped (24, 24, 24, 24) indexed (a, i, b, j):
    #   first contract j with P: (a, i, b, q) = Z4 @ P
    #   then contract i with P: transpose to (a, b, q, i) @ P -> (a, b, q, p) -> transpose (a, p, b, q)
    T = Z576.reshape(24, 24, 24, 24) @ P
    T2 = T.transpose(0, 2, 3, 1) @ P
    out = T2.transpose(0, 3, 1, 2).reshape(576, 576)
    return 0.5 * (out + out.T)


def chol_ok(A, shift=0.0):
    B = np.array(0.5 * (A + A.T), dtype=np.float64, copy=True)
    if shift != 0.0:
        B[np.arange(B.shape[0]), np.arange(B.shape[0])] -= shift
    try:
        np.linalg.cholesky(B)
        return True
    except np.linalg.LinAlgError:
        return False


def partial_transpose_600(M):
    return M.reshape(25, 24, 25, 24).transpose(0, 3, 2, 1).reshape(600, 600)


def proj_skew_pt_600(M):
    Ms = 0.5 * (M + M.T)
    return 0.5 * (Ms - partial_transpose_600(Ms))


def build_H_base_600_env(M0, Gs, Z_env, P=None):
    """Build 600x600 H_base in eta = 2*delta_int (||eta|| <= 1) coordinates!
    NOTE: Z_env already includes d2(r) (NO 0.5 factor!), so block (a+1,b+1) is R_INT^2 * Z_env = 0.25 * Z_env,
    and off-diagonal block (0, a+1) is 0.5 * R_INT * G_a = 0.25 * G_a!
    """
    H = np.zeros((600, 600), dtype=np.float64)
    if P is None:
        H[:24, :24] = 0.5 * (M0 + M0.T)
        for a in range(24):
            B = 0.25 * (0.5 * (Gs[a] + Gs[a].T))
            H[:24, 24 * (a + 1):24 * (a + 2)] = B
            H[24 * (a + 1):24 * (a + 2), :24] = B
        H[24:, 24:] = 0.25 * (0.5 * (Z_env + Z_env.T))
    else:
        M0p = P @ M0 @ P
        H[:24, :24] = 0.5 * (M0p + M0p.T)
        for a in range(24):
            Bp = 0.25 * (P @ Gs[a] @ P)
            Bp = 0.5 * (Bp + Bp.T)
            H[:24, 24 * (a + 1):24 * (a + 2)] = Bp
            H[24 * (a + 1):24 * (a + 2), :24] = Bp
        H[24:, 24:] = 0.25 * fast_congruence_576(Z_env, P)
    return H


def test_0step_scalar_600(H_base, S_kill, v0_tr, use_clip, c00_g, c0a_g, I24, scale_ref=1.0):
    """
    Test 0-step 3-scalar witness (Sigma = s*I, Gamma = g*I, N = alpha*S_kill) on H_base!
    ZERO 600D PPT GD steps! Returns (ok, best_margin, (s, g, alpha)).
    """
    # Optimal trace-killer alpha on Z block of H_base!
    Zblk = H_base[24:, 24:]
    alpha = (float(np.trace(Zblk)) / 576.0 - float(v0_tr @ Zblk @ v0_tr)) / 23.0
    H0 = H_base.copy()
    H0[24:, 24:] += alpha * S_kill

    # Scale-aware candidate (s, g) grid (very small: <= 8 Cholesky tests, exits on first PASS!)
    s_grid = [0.45 * scale_ref, 0.60 * scale_ref, 0.30 * scale_ref, 0.75 * scale_ref]
    g_grid = ([0.0, 0.02 * scale_ref, 0.05 * scale_ref, 0.12 * scale_ref] if use_clip else [0.0])

    for g in g_grid:
        for s in s_grid:
            Ht = H0.copy()
            if g != 0.0:
                Ht[:24, :24] -= (s + c00_g * g) * I24
                for a in range(24):
                    cag = c0a_g[a] * g
                    if cag != 0.0:
                        Ht[:24, 24 * (a + 1):24 * (a + 2)] -= cag * I24
                        Ht[24 * (a + 1):24 * (a + 2), :24] -= cag * I24
                    Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (s - g) * I24
            else:
                Ht[:24, :24] -= s * I24
                for a in range(24):
                    Ht[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += s * I24
            # Fast Cholesky test at MIN_CERT_MARGIN * scale_ref!
            req = max(MIN_CERT_MARGIN, MIN_CERT_MARGIN * scale_ref)
            if chol_ok(Ht, shift=req):
                # Refine certified lower bound via binary search on shift (4 Cholesky calls, ~3 ms, exact!)
                lo = req
                hi = 0.5 * scale_ref
                while chol_ok(Ht, shift=hi) and hi < 10.0 * scale_ref:
                    lo = hi
                    hi *= 2.0
                for _ in range(5):
                    mid = 0.5 * (lo + hi)
                    if chol_ok(Ht, shift=mid):
                        lo = mid
                    else:
                        hi = mid
                return True, float(lo), (float(s), float(g), float(alpha))
    return False, -1.0, (0.0, 0.0, float(alpha))


def solve_ppt_600(H_base, use_clip, c00_g, c0a_g, I24, n_steps=65, early_stop=0.015):
    """Fallback 600x600 PPT GD solver ONLY if ALL 0-step tiers fail!"""
    Sigma = 0.5 * I24.copy()
    Gamma = (0.05 * I24.copy()) if use_clip else np.zeros((24, 24))
    N = np.zeros((600, 600), dtype=np.float64)

    def assemble(Sig, Gam, Nmat):
        H = H_base + Nmat
        if use_clip:
            H[:24, :24] -= (Sig + c00_g * Gam)
            for a in range(24):
                H[:24, 24 * (a + 1):24 * (a + 2)] -= c0a_g[a] * Gam
                H[24 * (a + 1):24 * (a + 2), :24] -= c0a_g[a] * Gam
                H[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += (Sig - Gam)
        else:
            H[:24, :24] -= Sig
            for a in range(24):
                H[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)] += Sig
        return 0.5 * (H + H.T)

    best_lam = -1e9
    m_S = np.zeros((24, 24))
    m_G = np.zeros((24, 24))
    m_N = np.zeros((600, 600))
    beta1 = 0.7
    steps = 0
    for it in range(1, n_steps + 1):
        steps = it
        H = assemble(Sigma, Gamma, N)
        ev, U = np.linalg.eigh(H)
        lmin = float(ev[0])
        if lmin > best_lam:
            best_lam = lmin
            if lmin >= early_stop:
                break
        temp = max(0.002, 0.12 * (0.93 ** it))
        sh = -(ev - lmin) / temp
        w = np.exp(np.maximum(sh, -40.0))
        w /= w.sum()
        act = w > 1e-6
        G = (U[:, act] * w[act][None, :]) @ U[:, act].T
        g_N = proj_skew_pt_600(G)
        g_S = -G[:24, :24].copy()
        for a in range(24):
            g_S += G[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)]
        g_S = 0.5 * (g_S + g_S.T)
        gn_N = float(np.linalg.norm(g_N))
        gn_S = float(np.linalg.norm(g_S))
        m_N = beta1 * m_N + (1 - beta1) * (g_N / gn_N if gn_N > 1e-12 else g_N)
        m_S = beta1 * m_S + (1 - beta1) * (g_S / gn_S if gn_S > 1e-12 else g_S)
        N = proj_skew_pt_600(N + 0.85 * (0.95 ** it) * m_N)
        Sigma = Sigma + 0.30 * (0.95 ** it) * m_S
        es, Us = np.linalg.eigh(Sigma)
        Sigma = Us @ (np.maximum(es, 0.0)[:, None] * Us.T)
        if use_clip:
            g_Gam = -c00_g * G[:24, :24].copy()
            for a in range(24):
                g_Gam -= c0a_g[a] * (G[:24, 24 * (a + 1):24 * (a + 2)] + G[24 * (a + 1):24 * (a + 2), :24])
                g_Gam -= G[24 * (a + 1):24 * (a + 2), 24 * (a + 1):24 * (a + 2)]
            g_Gam = 0.5 * (g_Gam + g_Gam.T)
            gn_G = float(np.linalg.norm(g_Gam))
            m_G = beta1 * m_G + (1 - beta1) * (g_Gam / gn_G if gn_G > 1e-12 else g_Gam)
            Gamma = Gamma + 0.20 * (0.95 ** it) * m_G
            eg, Ug = np.linalg.eigh(Gamma)
            Gamma = Ug @ (np.maximum(eg, 0.0)[:, None] * Ug.T)
    return (best_lam >= MIN_CERT_MARGIN), best_lam, steps


# ==============================================================================
# Multiprocessing Worker (<= 4 CPU cores, 1 BLAS thread/worker, ZERO GPU/MLX!)
# ==============================================================================
_W = {}


def _init_worker(octads, basis11, env_tuple, verts_f, v_order, box1_f, boxes3_f):
    lib = ctypes.CDLL(str(OUT_DIR / "libleech_fwht_assemble.dylib"))
    lib.leech_fwht_init.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32)]
    lib.leech_fwht_assemble_int.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.leech_fwht_assemble_int.restype = ctypes.c_int
    lib.expand_Z576_double.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
    ]
    lib.leech_fwht_init(
        octads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        basis11.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )

    I24 = np.eye(24, dtype=np.float64)
    vecI = I24.reshape(576)
    V_II = np.outer(vecI, vecI)
    F_swap = V_II.reshape(24, 24, 24, 24).transpose(0, 3, 2, 1).reshape(576, 576)
    S_kill = V_II - F_swap
    v0_tr = vecI / math.sqrt(24.0)

    _W.update({
        "lib": lib,
        "env": env_tuple,
        "verts_f": verts_f,
        "v_order": v_order,
        "box1_f": box1_f,
        "boxes3_f": boxes3_f,
        "I24": I24,
        "S_kill": S_kill,
        "v0_tr": v0_tr,
        "d2_min_f": float(np.min(env_tuple[2])) / D_ENV,
        "zero_Q": np.zeros((24, 24), dtype=np.int64),
        "Z_buf": np.empty((576, 576), dtype=np.float64),
    })


def _process_chunk(chunk):
    lib = _W["lib"]
    d0_m, d1_m, d2_m, d0_p, d1_p, d2_p = _W["env"]
    verts_f = _W["verts_f"]
    v_order = _W["v_order"]
    box1_f = _W["box1_f"]
    boxes3_f = _W["boxes3_f"]
    I24 = _W["I24"]
    S_kill = _W["S_kill"]
    v0_tr = _W["v0_tr"]
    d2_min_f = _W["d2_min_f"]
    zero_Q = _W["zero_Q"]
    Z_buf = _W["Z_buf"]

    m0_I_arr = np.zeros(1, dtype=np.int64)
    g_I = np.zeros(24, dtype=np.int64)
    Q_I = np.zeros((24, 24), dtype=np.int64)
    M0_vv = np.zeros((24, 24), dtype=np.int64)
    G_vv = np.zeros((24, 24, 24), dtype=np.int64)
    S4 = np.zeros(17550, dtype=np.int64)
    pcnt = np.zeros(8, dtype=np.int64)

    out = []
    for oid, k0_num, kn, orb_sz in chunk:
        k0 = np.ascontiguousarray(k0_num, dtype=np.int64)
        rc = lib.leech_fwht_assemble_int(
            k0.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d0_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d1_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d0_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d1_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            d2_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            m0_I_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            g_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            Q_I.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            M0_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            G_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            pcnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
        assert rc == 0 and int(np.sum(pcnt)) == N_R4

        M0_vv_f = M0_vv.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        m0_I_f = float(m0_I_arr[0]) / (N_R4 * D_ENV)
        G_vv_f = G_vv.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        g_I_f = g_I.astype(np.float64) / (8.0 * N_R4 * D_ENV)
        Q_I_f = Q_I.astype(np.float64) / (64.0 * N_R4 * D_ENV)
        lmax_QI = float(np.linalg.eigvalsh(0.5 * (Q_I_f + Q_I_f.T))[-1])

        # Compute M0 & G for all 8 vertices (tiny 24x24!)
        M0_list = [None] * 8
        Gs_list = [None] * 8
        lmin0_list = [0.0] * 8
        gnorm_list = [0.0] * 8
        min_lmin0 = 1e9
        t1a_min_m = 1e9
        t1b_needed_z = -1e9
        all_m0_pos = True

        for vi in v_order:
            Wvv4, WI4, D6 = verts_f[vi]
            M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
            Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
            M0_list[vi] = M0
            Gs_list[vi] = Gs
            ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
            lmin0_list[vi] = ev0
            min_lmin0 = min(min_lmin0, ev0)
            if ev0 <= 0.0:
                all_m0_pos = False
            G2 = np.zeros((24, 24), dtype=np.float64)
            for G in Gs:
                G2 += G @ G
            gn = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2 + G2.T))[-1])))
            gnorm_list[vi] = gn

            m1a = ev0 - gn * R_INT + (Wvv4 * d2_min_f / (13.0 * 32.0) - WI4 * max(0.0, lmax_QI) * R_INT_SQ)
            t1a_min_m = min(t1a_min_m, m1a)

            rem = ev0 - gn * R_INT - WI4 * max(0.0, lmax_QI) * R_INT_SQ - MIN_CERT_MARGIN
            if rem <= 0.0:
                t1b_needed_z = 1e9
            else:
                req = -rem / (Wvv4 * R_INT_SQ)
                if req > t1b_needed_z:
                    t1b_needed_z = req

        # Tier 1A: Pure 24x24 (0 576x576, 0 600x600!)
        if t1a_min_m >= MIN_CERT_MARGIN:
            out.append((oid, "T1A_pure24", 0, kn, min_lmin0, t1a_min_m, 0, orb_sz, 0, 0.0, 0.0, 0.0))
            continue

        # Expand Z_vv once (0.4 ms in C!)
        lib.expand_Z576_double(
            S4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            zero_Q.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            1.0 / (512.0 * N_R4 * D_ENV),
            0.0,
            Z_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        Z_vv = 0.5 * (Z_buf + Z_buf.T)
        alpha_z = (float(np.trace(Z_vv)) / 576.0 - float(v0_tr @ Z_vv @ v0_tr)) / 23.0
        Z_vv_sh = 0.5 * ((Z_vv + alpha_z * S_kill) + (Z_vv + alpha_z * S_kill).T)

        # Tier 1B: 24x24 + 1 vertex-independent 576x576 Cholesky (Paper #5 Tier-1 analog, 0 PPT steps!)
        if t1b_needed_z < 0.0 and chol_ok(Z_vv_sh, shift=t1b_needed_z):
            # Find actual certified margin via 5-step binary search on lmin(Z_vv_sh)!
            lo_z = t1b_needed_z
            hi_z = 0.0
            for _ in range(5):
                mid = 0.5 * (lo_z + hi_z)
                if chol_ok(Z_vv_sh, shift=mid):
                    lo_z = mid
                else:
                    hi_z = mid
            min_m1b = min(
                lmin0_list[vi] - gnorm_list[vi] * R_INT + (verts_f[vi][0] * min(0.0, lo_z) - verts_f[vi][1] * max(0.0, lmax_QI)) * R_INT_SQ
                for vi in v_order
            )
            out.append((oid, "T1B_24_576", 0, kn, min_lmin0, min_m1b, 0, orb_sz, 1, 0.0, 0.0, float(alpha_z)))
            continue

        # Prepare clip parameters for unpreconditioned / preconditioned 600x600
        use_clip = (kn - (math.sqrt(2.0) / 8.0) < 1.15)
        k0_int = k0_num.astype(np.float64) / 8.0
        c00_g = ((float(np.dot(k0_int, k0_int)) - R0_INT_SQ) / R_INT_SQ) if use_clip else 0.0
        c0a_g = (k0_int / R_INT) if use_clip else None

        # Tier 2A: Preconditioned 24x24 P + 1 vertex-independent 576x576 Z_pre (Paper #5 Tier-2 analog, 0 PPT steps!)
        P = None
        if all_m0_pos:
            vw = v_order[0]
            evw, Uw = np.linalg.eigh(0.5 * (M0_list[vw] + M0_list[vw].T))
            P = Uw @ ((1.0 / np.sqrt(np.maximum(evw, 1e-4)))[:, None] * Uw.T)
            P = 0.5 * (P + P.T)
            P_norm2 = float(1.0 / max(evw[0], 1e-4))
            t2a_ok = True
            t2a_needed_z = -1e9
            lmp_list = [0.0] * 8
            gnp_list = [0.0] * 8
            for vi in v_order:
                Wvv4, WI4, D6 = verts_f[vi]
                Mp = P @ M0_list[vi] @ P
                lmp = float(np.linalg.eigvalsh(0.5 * (Mp + Mp.T))[0])
                G2p = np.zeros((24, 24), dtype=np.float64)
                for G in Gs_list[vi]:
                    Gt = P @ G @ P
                    G2p += Gt @ Gt
                gnp = math.sqrt(max(0.0, float(np.linalg.eigvalsh(0.5 * (G2p + G2p.T))[-1])))
                lmp_list[vi] = lmp
                gnp_list[vi] = gnp
                slack = lmp - gnp * R_INT - WI4 * max(0.0, lmax_QI) * P_norm2 * R_INT_SQ - MIN_CERT_MARGIN
                if slack <= 0.0:
                    t2a_ok = False
                    break
                req = -slack / (Wvv4 * R_INT_SQ)
                if req > t2a_needed_z:
                    t2a_needed_z = req
            if t2a_ok and t2a_needed_z < 0.0:
                Z_pre = fast_congruence_576(Z_vv_sh, P)
                if chol_ok(Z_pre, shift=t2a_needed_z):
                    lo_z = t2a_needed_z
                    hi_z = 0.0
                    for _ in range(5):
                        mid = 0.5 * (lo_z + hi_z)
                        if chol_ok(Z_pre, shift=mid):
                            lo_z = mid
                        else:
                            hi_z = mid
                    min_m2a = min(
                        lmp_list[vi] - gnp_list[vi] * R_INT + verts_f[vi][0] * min(0.0, lo_z) * R_INT_SQ - verts_f[vi][1] * max(0.0, lmax_QI) * P_norm2 * R_INT_SQ
                        for vi in v_order
                    )
                    # Convert preconditioned margin back to physical eigenvalue lower bound via / P_norm2!
                    phys_m2a = min_m2a / P_norm2
                    out.append((oid, "T2A_pre576", 0, kn, min_lmin0, phys_m2a, 0, orb_sz, 1, 0.0, 0.0, float(alpha_z)))
                    continue

        # Tier 2B: UNPRECONDITIONED 0-step 600x600 3-scalar (s, g, alpha) — ZERO P, ZERO nSparse, ZERO PPT GD!
        # Try 1-box first (1 single 600x600 Cholesky proves ALL 8 vertices!), then 3-box, then 8 exact vertices!
        QI_kron = np.kron(Q_I_f, I24)

        def try_unpre_boxes(box_list, tag):
            min_m = 1e9
            last_sga = (0.0, 0.0, 0.0)
            for (Wvv4, WI4, D6) in box_list:
                M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
                ev0 = float(np.linalg.eigvalsh(0.5 * (M0 + M0.T))[0])
                if ev0 <= 0.0 and not use_clip:
                    return False, -1.0, last_sga
                Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
                Z_v = Wvv4 * Z_vv - WI4 * QI_kron
                H_b = build_H_base_600_env(M0, Gs, Z_v, P=None)
                ok_v, m_v, sga = test_0step_scalar_600(H_b, S_kill, v0_tr, use_clip, c00_g, c0a_g, I24, scale_ref=max(ev0, 0.03))
                if not ok_v:
                    return False, -1.0, sga
                min_m = min(min_m, m_v)
                last_sga = sga
            return True, min_m, last_sga

        ok_b1, m_b1, sga_b1 = try_unpre_boxes([box1_f], "T2B_unpre600_1box")
        if ok_b1:
            out.append((oid, "T2B_unpre600_1box", 0, kn, min_lmin0, m_b1, 0, orb_sz, 1, sga_b1[0], sga_b1[1], sga_b1[2]))
            continue

        ok_b3, m_b3, sga_b3 = try_unpre_boxes(boxes3_f, "T2B_unpre600_3box")
        if ok_b3:
            out.append((oid, "T2B_unpre600_3box", 0, kn, min_lmin0, m_b3, 0, orb_sz, 3, sga_b3[0], sga_b3[1], sga_b3[2]))
            continue

        # Tier 2C: PRECONDITIONED 0-step 600x600 3-scalar (s, g, alpha) — ZERO nSparse, ZERO PPT GD!
        if P is not None:
            ok_p3 = True
            min_mp3 = 1e9
            last_sga = (0.0, 0.0, 0.0)
            P_norm2 = float(np.linalg.norm(P, ord=2)) ** 2
            for (Wvv4, WI4, D6) in boxes3_f:
                M0 = Wvv4 * M0_vv_f - (WI4 * m0_I_f + D6) * I24
                Gs = [Wvv4 * G_vv_f[a] - WI4 * g_I_f[a] * I24 for a in range(24)]
                Z_v = Wvv4 * Z_vv - WI4 * QI_kron
                H_b = build_H_base_600_env(M0, Gs, Z_v, P=P)
                ok_v, m_v, sga = test_0step_scalar_600(H_b, S_kill, v0_tr, use_clip, c00_g, c0a_g, I24, scale_ref=1.0)
                if not ok_v:
                    ok_p3 = False
                    break
                min_mp3 = min(min_mp3, m_v / P_norm2)
                last_sga = sga
            if ok_p3:
                out.append((oid, "T2C_pre600_0step_3box", 0, kn, min_lmin0, min_mp3, 0, orb_sz, 3, last_sga[0], last_sga[1], last_sga[2]))
                continue

            # Try exact 8 vertices at preconditioned 0-step!
            ok_p8 = True
            min_mp8 = 1e9
            for vi in v_order:
                Wvv4, WI4, D6 = verts_f[vi]
                Z_v = Wvv4 * Z_vv - WI4 * QI_kron
                H_b = build_H_base_600_env(M0_list[vi], Gs_list[vi], Z_v, P=P)
                ok_v, m_v, sga = test_0step_scalar_600(H_b, S_kill, v0_tr, use_clip, c00_g, c0a_g, I24, scale_ref=1.0)
                if not ok_v:
                    ok_p8 = False
                    break
                min_mp8 = min(min_mp8, m_v / P_norm2)
                last_sga = sga
            if ok_p8:
                out.append((oid, "T2C_pre600_0step_8v", 0, kn, min_lmin0, min_mp8, 0, orb_sz, 8, last_sga[0], last_sga[1], last_sga[2]))
                continue

        # Tier 3: Fallback 600x600 PPT GD (ONLY if all 0-step tiers failed!)
        tot_steps = 0
        min_m3 = 1e9
        all_t3_ok = True
        P_use = P if P is not None else I24
        P_norm2 = float(np.linalg.norm(P_use, ord=2)) ** 2
        for vi in v_order:
            Wvv4, WI4, D6 = verts_f[vi]
            Z_v = Wvv4 * Z_vv - WI4 * QI_kron
            H_b = build_H_base_600_env(M0_list[vi], Gs_list[vi], Z_v, P=P_use)
            ok3, lam3, st3 = solve_ppt_600(H_b, use_clip, c00_g, c0a_g, I24, n_steps=65, early_stop=0.015)
            tot_steps += st3
            if not ok3:
                all_t3_ok = False
            min_m3 = min(min_m3, lam3 / P_norm2)
        if all_t3_ok:
            out.append((oid, "T3_ppt600", 1, kn, min_lmin0, min_m3, tot_steps, orb_sz, 8, 0.0, 0.0, 0.0))
        else:
            out.append((oid, "FAIL", -1, kn, min_lmin0, min_m3, tot_steps, orb_sz, 8, 0.0, 0.0, 0.0))

    return out


def main():
    t0 = time.perf_counter()
    swap0 = swap_used_mib()
    print("=" * 94)
    print("STAGE-0 PART A PROBE (fs-55ym [P4]): LEECH LAMBDA_24 T_8 (4,951 ORBITS) VIA BW16-HALF2 8-PHASE")
    print("=" * 94, flush=True)

    dat = np.load(OUT_DIR / "t8_orbits_cache.npz")
    k0_nums = dat["k0_nums"]
    kn2_nums = dat["kn2_nums"]
    sizes = dat["sizes"]
    norms = dat["norms"]
    is_ball = dat["is_ball"]

    N_tot = len(k0_nums)
    checksum = sum(int(x) for x in sizes)
    assert N_tot == 4951
    assert checksum == 8 ** 24 == 4722366482869645213696

    ball_oids = np.flatnonzero(is_ball)
    ext_oids = np.flatnonzero(~is_ball)
    assert len(ball_oids) == 301 and len(ext_oids) == 4650

    # Verify exact ZERO-SQRT rational inner-ball lemma on ALL 301 ball orbits!
    # With t = 2/11: ||k0 + delta||^2 <= (13/11)||k0||^2 + (13/2)||delta||^2 <= (13/11)*(kn2_num/512) + 13/64 < (115/100)^2!
    max_ball_kn2 = int(np.max(kn2_nums[ball_oids]))
    ball_lhs_max = Fraction(13, 11) * Fraction(max_ball_kn2, 512) + Fraction(13, 64)
    ball_rhs = R0_BALL_Q ** 2
    zero_sqrt_ball_ok = (ball_lhs_max < ball_rhs)
    print(f"[BALL] 301 inner-ball orbits: max kn2_num={max_ball_kn2} (max ||k0||={math.sqrt(max_ball_kn2/512):.6f}), "
          f"zero-sqrt ring bound {float(ball_lhs_max):.7f} < {float(ball_rhs):.7f} => {zero_sqrt_ball_ok}!", flush=True)

    octads, basis11 = build_basis11_and_octads()
    env_tuple = load_bw16_r8_envelopes()
    verts_q, verts_f, v_order, box1_q, box1_f, boxes3_q, boxes3_f = load_zmc_polytope()

    # Dispatch all 4,650 exterior orbits across 4 CPU workers!
    chunk_sz = 32
    tasks = []
    for i0 in range(0, len(ext_oids), chunk_sz):
        sub = ext_oids[i0:i0 + chunk_sz]
        tasks.append([(int(oid), k0_nums[oid], float(norms[oid]), int(sizes[oid])) for oid in sub])

    all_res = []
    done = 0
    t_run = time.perf_counter()
    ctx = get_context("spawn")
    with ctx.Pool(
        processes=4,
        initializer=_init_worker,
        initargs=(octads, basis11, env_tuple, verts_f, v_order, box1_f, boxes3_f),
    ) as pool:
        for ch_res in pool.imap_unordered(_process_chunk, tasks):
            all_res.extend(ch_res)
            done += len(ch_res)
            if done % 512 < chunk_sz or done == len(ext_oids):
                tiers = {}
                st_sum = 0
                for r in all_res:
                    tiers[r[1]] = tiers.get(r[1], 0) + 1
                    st_sum += r[6]
                print(f"  Progress: {done:4d}/{len(ext_oids)} ({100.0*done/len(ext_oids):5.1f}%) | "
                      f"tiers={tiers} | PPT_steps={st_sum} [{time.perf_counter()-t_run:.1f}s]", flush=True)

    all_res.sort(key=lambda r: r[0])
    assert len(all_res) == 4650

    tier_counts = {}
    tier_pts = {}
    tier_min_margin = {}
    total_ppt_steps = 0
    total_600_choleskys_needed = 0
    min_lmin0_all = 1e9
    min_margin_all = 1e9
    worst_margin_rec = None
    fail_oids = []
    t3_oids = []

    for r in all_res:
        oid, tname, is_t3, kn, lm0, marg, st, osz, n_chol, s_v, g_v, al_v = r
        tier_counts[tname] = tier_counts.get(tname, 0) + 1
        tier_pts[tname] = tier_pts.get(tname, 0) + osz
        tier_min_margin[tname] = min(tier_min_margin.get(tname, 1e9), marg)
        total_ppt_steps += st
        if tname.startswith("T2B") or tname.startswith("T2C") or tname.startswith("T3"):
            total_600_choleskys_needed += n_chol
        min_lmin0_all = min(min_lmin0_all, lm0)
        if marg < min_margin_all:
            min_margin_all = marg
            worst_margin_rec = r
        if tname == "FAIL":
            fail_oids.append(oid)
        if tname == "T3_ppt600":
            t3_oids.append((oid, kn, lm0, marg, st))

    ball_pts = sum(int(sizes[i]) for i in ball_oids)
    ext_pts = sum(r[7] for r in all_res)
    assert ball_pts + ext_pts == 8 ** 24

    swap1 = swap_used_mib()
    wall = time.perf_counter() - t0
    print("\n" + "=" * 94)
    print("FULL 4,650-EXTERIOR-ORBIT COLLAPSE RESULTS (VERBATIM BW16-HALF2 8-PHASE UNIVERSAL ENVELOPES):")
    print("=" * 94)
    for k in sorted(tier_counts.keys()):
        print(f"  {k:24s} : {tier_counts[k]:5d} orbits ({100.0*tier_pts[k]/8**24:8.4f}% torus) | min phys margin = {tier_min_margin[k]:+.6f}")
    print(f"  FAIL                     : {len(fail_oids):5d} orbits")
    print(f"  TOTAL 600D PPT GD STEPS  : {total_ppt_steps:,d}  (baseline Paper #5: 4,805 steps!)")
    print(f"  Min lmin(M0_env)         : {min_lmin0_all:+.6f}")
    print(f"  Min certified margin     : {min_margin_all:+.6f} at oid={worst_margin_rec[0]} ({worst_margin_rec[1]}, ||k||={worst_margin_rec[3]:.5f})")
    print(f"  Wall time                : {wall:.2f}s | peak RSS(parent)={peak_rss_mib():.1f} MiB | swap_delta={swap1-swap0:+.1f} MiB")

    # Save per-orbit summary for exact-integer Cholesky bit-width audit!
    summary = {
        "n_t8_orbits": N_tot,
        "exact_checksum_8_24": str(checksum),
        "tier0_ball_orbits": len(ball_oids),
        "zero_sqrt_ball_lemma_ok": zero_sqrt_ball_ok,
        "exterior_orbits": len(ext_oids),
        "tier_counts": tier_counts,
        "tier_min_phys_margin": tier_min_margin,
        "fail_orbits": len(fail_oids),
        "fail_oids": fail_oids,
        "t3_oids": t3_oids,
        "total_600_ppt_steps": total_ppt_steps,
        "total_600_choleskys_needed": total_600_choleskys_needed,
        "min_lmin0_env_all": min_lmin0_all,
        "min_certified_phys_margin_all": min_margin_all,
        "worst_margin_orbit": {
            "oid": worst_margin_rec[0],
            "tier": worst_margin_rec[1],
            "kn": worst_margin_rec[3],
            "lmin0_env": worst_margin_rec[4],
            "phys_margin": worst_margin_rec[5],
        },
        "lowest_20_margin_orbits": [
            {"oid": r[0], "tier": r[1], "kn": r[3], "lmin0_env": r[4], "phys_margin": r[5], "s": r[9], "g": r[10], "alpha": r[11]}
            for r in sorted(all_res, key=lambda x: x[5])[:20]
        ],
        "wall_seconds": round(wall, 2),
        "swap_delta_mib": round(swap1 - swap0, 2),
    }
    (OUT_DIR / "sweep_4650_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Save compact npz of per-orbit classifications + scalar witnesses!
    np.savez_compressed(
        OUT_DIR / "sweep_4650_results.npz",
        oids=np.array([r[0] for r in all_res], dtype=np.int32),
        tiers=np.array([r[1] for r in all_res]),
        kn=np.array([r[3] for r in all_res], dtype=np.float64),
        lmin0=np.array([r[4] for r in all_res], dtype=np.float64),
        margin=np.array([r[5] for r in all_res], dtype=np.float64),
        ppt_steps=np.array([r[6] for r in all_res], dtype=np.int32),
        s_val=np.array([r[9] for r in all_res], dtype=np.float64),
        g_val=np.array([r[10] for r in all_res], dtype=np.float64),
        alpha_val=np.array([r[11] for r in all_res], dtype=np.float64),
    )


if __name__ == "__main__":
    main()
