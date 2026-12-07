#!/usr/bin/env python3
"""
High-Precision Antithetic Exact-CVP Monte Carlo Verification for E_8 L^p Curvature:
  - Part A (Upfront Kill Gate): 100% black-box uniform sampling on R^8 / E_8 (N = 2,000,000,
    t = 0.025) on diag(e^t, e^{-t}, 1^6) E_8 at p = 2, 4, 8.
  - Part B (Bifurcation Verification straddling p_*(E_8) = 141.713725...):
    Exact W(E_8)-uniform + multi-vertex Dirichlet/Beta importance sampling averaged over
    4 disjoint diagonal pairs (0,1), (2,3), (4,5), (6,7) (100% pure exact-CVP, ZERO
    analytic formula injection!) at p in {130, 138, 140, 144, 150, 160, 180}.
"""

import json
import math
import time
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def decode_D8_weighted(y, d_vec):
    """100% EXACT CVP for diag(d_vec) * D_8."""
    u = y / d_vec[None, :]
    f = np.rint(u)
    diff = u - f
    par = (f.astype(np.int64).sum(axis=-1) & 1).astype(bool)
    if np.any(par):
        cost = (d_vec[None, :] ** 2) * (1.0 - 2.0 * np.abs(diff))
        idx = np.argmin(cost, axis=-1)
        step = np.where(diff >= 0.0, 1.0, -1.0)
        rows = np.nonzero(par)[0]
        f[rows, idx[rows]] += step[rows, idx[rows]]
    return f * d_vec[None, :]


def decode_diag_E8_dist2(y, d_vec):
    """100% EXACT CVP squared distance to diag(d_vec) * E_8."""
    p0 = decode_D8_weighted(y, d_vec)
    d2_0 = np.sum((y - p0) ** 2, axis=-1)
    shift = 0.5 * d_vec
    p1 = shift[None, :] + decode_D8_weighted(y - shift[None, :], d_vec)
    d2_1 = np.sum((y - p1) ** 2, axis=-1)
    return np.minimum(d2_0, d2_1)


def build_e8_basis_and_alcove():
    B = np.array([
        [0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.5],
        [1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0],
        [-1.0, 1.0,  0.0,  0.0,  0.0,  0.0,  0.0, 0.0],
        [0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0, 0.0],
        [0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0, 0.0],
        [0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0, 0.0],
        [0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0, 0.0],
        [0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0, 0.0],
    ], dtype=np.float64)
    Omega = np.linalg.inv(B).T
    marks = np.array([2.0, 3.0, 4.0, 6.0, 5.0, 4.0, 3.0, 2.0])
    V_nz = Omega / marks[:, None]
    return B, V_nz


def build_we8_cosets_mod_wd8():
    B, _ = build_e8_basis_and_alcove()
    refls = [np.eye(8) - np.outer(B[i], B[i]) for i in range(8)]

    def frame_key(M):
        rows = []
        for r in range(8):
            row = np.rint(M[r] * 4.0).astype(int)
            for val in row:
                if val != 0:
                    if val < 0:
                        row = -row
                    break
            rows.append(tuple(row.tolist()))
        rows.sort()
        return tuple(rows)

    I8 = np.eye(8)
    visited = {frame_key(I8): I8}
    q = deque([I8])
    while q:
        cur = q.popleft()
        for R in refls:
            nxt = cur @ R
            k = frame_key(nxt)
            if k not in visited:
                visited[k] = nxt
                q.append(nxt)
    assert len(visited) == 135
    return np.array(list(visited.values()), dtype=np.float64)


def load_exact_e8():
    data = json.loads((OUT_DIR / "e8_exact_even_moments.json").read_text())
    M = {d["p"]: Fraction(int(d["num"]), int(d["den"])) for d in data}
    Ep = {p: Fraction(8, 8 + p) * M[p] for p in M}
    cp = {}
    for p in M:
        if p >= 2 and (p - 2) in M:
            cp[p] = Fraction(p, 560) * (8 * M[p - 2] - 9 * M[p])
    return M, Ep, cp


def run_part_a(B, exact_cp):
    print("=" * 94)
    print("PART A: BLACK-BOX UNIFORM ANTITHETIC EXACT-CVP MC FOR E_8 AT p = 2, 4, 8 (KILL GATE)")
    print("=" * 94)
    rng = np.random.default_rng(20260808)
    N_total = 2_000_000
    batch = 100_000
    t_val = 0.025
    dp = np.ones(8); dp[0] = math.exp(t_val); dp[1] = math.exp(-t_val)
    dm = np.ones(8); dm[0] = math.exp(-t_val); dm[1] = math.exp(t_val)
    d0 = np.ones(8)

    ps = [2, 4, 8]
    sums = {p: 0.0 for p in ps}
    sq_sums = {p: 0.0 for p in ps}

    t0 = time.time()
    for _ in range(N_total // batch):
        Z = rng.random((batch, 8)) @ B
        d2_0 = decode_diag_E8_dist2(Z, d0)
        d2_p = decode_diag_E8_dist2(Z * dp[None, :], dp)
        d2_m = decode_diag_E8_dist2(Z * dm[None, :], dm)
        for p in ps:
            hp = p / 2.0
            est = (0.5 * (d2_p ** hp + d2_m ** hp) - (d2_0 ** hp)) / (16.0 * t_val * t_val)
            sums[p] += float(est.sum())
            sq_sums[p] += float((est * est).sum())

    results = {}
    for p in ps:
        mean_c = sums[p] / N_total
        var_c = sq_sums[p] / N_total - mean_c * mean_c
        se_c = math.sqrt(max(0.0, var_c) / N_total)
        pred_c = float(exact_cp[p])
        z = (mean_c - pred_c) / se_c
        results[str(p)] = {
            "p": p, "N": N_total, "t": t_val,
            "c_mc": mean_c, "se": se_c, "c_exact": pred_c, "z_sigma": z,
            "sign_snr": mean_c / se_c,
            "pass_2p5_sigma": abs(z) < 2.5,
        }
        print(
            f"  p={p:2d} (N={N_total:,}, t={t_val}): c_MC = {mean_c:+.8f} +/- {se_c:.8f} "
            f"(SNR={mean_c/se_c:+6.1f}s) | exact = {pred_c:+.8f} | z = {z:+.2f}s "
            f"[{'PASS' if abs(z) < 2.5 else 'FAIL'}]"
        )
    print(f"  Part A wall time: {time.time() - t0:.2f}s")
    return results


def run_part_b(V_nz, cosets, exact_Ep, exact_cp):
    print("\n" + "=" * 94)
    print("PART B: 4-PAIR ANTITHETIC IMPORTANCE-SAMPLED EXACT-CVP MC STRADDLING p_*(E_8) = 141.7137...")
    print("=" * 94)
    rng = np.random.default_rng(20261417)
    N_total = 4_000_000
    batch = 100_000
    t_val = 0.003

    # 4 disjoint coordinate-pair strains: diag(e^t, e^{-t}, 1^6) on pairs (0,1), (2,3), (4,5), (6,7)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    d_pairs = []
    for i, j in pairs:
        dp = np.ones(8); dp[i] = math.exp(t_val); dp[j] = math.exp(-t_val)
        dm = np.ones(8); dm[i] = math.exp(-t_val); dm[j] = math.exp(t_val)
        d_pairs.append((dp, dm))
    d0 = np.ones(8)

    # Defensive multi-vertex Dirichlet mixture on F_0 + radial Beta mixture on u
    f0_comps = [
        (0.08, [1, 1, 1, 1, 1, 1, 1, 1]),
        (0.24, [15, 1, 1, 1, 1, 1, 1, 1]),
        (0.48, [55, 1, 1, 1, 1, 1, 1, 1]),
        (0.10, [1, 15, 1, 1, 1, 1, 1, 1]),
        (0.10, [1, 1, 15, 1, 1, 1, 1, 1]),
    ]
    comp_logC = [
        math.lgamma(sum(a)) - math.lgamma(8) - sum(math.lgamma(ai) for ai in a)
        for _, a in f0_comps
    ]
    f0_weights = [c[0] for c in f0_comps]

    ps = [130, 138, 140, 144, 150, 160, 180]
    sums = {p: 0.0 for p in ps}
    sq_sums = {p: 0.0 for p in ps}
    ep_sums = {p: 0.0 for p in ps}
    ep_sq = {p: 0.0 for p in ps}

    t0 = time.time()
    for b_idx in range(N_total // batch):
        comp_idx = rng.choice(len(f0_comps), size=batch, p=f0_weights)
        G = rng.exponential(scale=1.0, size=(batch, 8))
        for ci, (_, a) in enumerate(f0_comps):
            mask = (comp_idx == ci)
            cnt = int(mask.sum())
            if cnt > 0:
                for j, aj in enumerate(a):
                    if aj > 1:
                        G[mask, j] = rng.gamma(shape=float(aj), scale=1.0, size=cnt)
        T_f0 = G / G.sum(axis=1, keepdims=True)
        logT = np.log(np.maximum(T_f0, 1e-300))
        q_f0 = np.zeros(batch, dtype=np.float64)
        for (w, a), lc in zip(f0_comps, comp_logC):
            lp = lc + sum((aj - 1) * logT[:, j] for j, aj in enumerate(a) if aj > 1)
            q_f0 += w * np.exp(lp)

        u_is_hi = rng.random(batch) < 0.90
        u = np.empty(batch, dtype=np.float64)
        n_hi = int(u_is_hi.sum())
        u[u_is_hi] = rng.beta(150.0, 1.0, size=n_hi)
        u[~u_is_hi] = rng.beta(8.0, 1.0, size=batch - n_hi)
        q_u = 0.10 + 0.90 * (150.0 / 8.0) * (u ** 142.0)
        imp_w = 1.0 / (q_f0 * q_u)

        Z_alc = (T_f0 @ V_nz) * u[:, None]
        # Exact uniform W(E_8) transform
        c_idx = rng.integers(0, 135, size=batch)
        Z = np.einsum("bij,bj->bi", cosets[c_idx], Z_alc)
        perm = np.argsort(rng.random((batch, 8)), axis=1)
        Z = np.take_along_axis(Z, perm, axis=1)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(batch, 8))
        signs[:, 7] = np.prod(signs[:, :7], axis=1)
        Z = Z * signs

        d2_0 = np.sum(Z * Z, axis=1)
        if b_idx == 0:
            chk = decode_diag_E8_dist2(Z[:2000], d0)
            assert np.max(np.abs(d2_0[:2000] - chk)) < 1e-13

        # Average antithetic CVP estimate across all 4 disjoint coordinate pairs!
        acc_est = {p: np.zeros(batch, dtype=np.float64) for p in ps}
        for dp, dm in d_pairs:
            d2_p = decode_diag_E8_dist2(Z * dp[None, :], dp)
            d2_m = decode_diag_E8_dist2(Z * dm[None, :], dm)
            for p in ps:
                hp = p / 2.0
                acc_est[p] += 0.25 * (0.5 * (d2_p ** hp + d2_m ** hp) - (d2_0 ** hp))

        denom = 16.0 * t_val * t_val
        for p in ps:
            est = imp_w * acc_est[p] / denom
            sums[p] += float(est.sum())
            sq_sums[p] += float((est * est).sum())
            w0 = imp_w * (d2_0 ** (p / 2.0))
            ep_sums[p] += float(w0.sum())
            ep_sq[p] += float((w0 * w0).sum())

    results = {}
    for p in ps:
        mean_c = sums[p] / N_total
        var_c = sq_sums[p] / N_total - mean_c * mean_c
        se_c = math.sqrt(max(0.0, var_c) / N_total)
        pred_c = float(exact_cp[p])
        z = (mean_c - pred_c) / se_c
        snr = mean_c / se_c

        mean_e = ep_sums[p] / N_total
        se_e = math.sqrt(max(0.0, ep_sq[p] / N_total - mean_e * mean_e) / N_total)
        ex_e = float(exact_Ep[p])
        z_e = (mean_e - ex_e) / se_e

        results[str(p)] = {
            "p": p, "N": N_total, "t": t_val, "pairs_averaged": 4,
            "E_p_mc": mean_e, "E_p_se": se_e, "E_p_exact": ex_e, "E_p_z": z_e,
            "c_mc": mean_c, "se": se_c, "c_exact": pred_c, "z_sigma": z,
            "sign_snr": snr,
            "pass_2p5_sigma": abs(z) < 2.5,
        }
        print(
            f"  p={p:3d} (t={t_val}): c_MC = {mean_c:+.4e} +/- {se_c:.3e} (SNR={snr:+6.1f}s) | "
            f"exact = {pred_c:+.4e} | z = {z:+.2f}s (E_p z={z_e:+.2f}s) [{'PASS' if abs(z) < 2.5 else 'FAIL'}]"
        )
    print(f"  Part B wall time: {time.time() - t0:.2f}s")
    return results


def main():
    B, V_nz = build_e8_basis_and_alcove()
    cosets = build_we8_cosets_mod_wd8()
    _, exact_Ep, exact_cp = load_exact_e8()
    res_a = run_part_a(B, exact_cp)
    res_b = run_part_b(V_nz, cosets, exact_Ep, exact_cp)
    out = {"part_a_uniform": res_a, "part_b_importance_pstar": res_b}
    (OUT_DIR / "p3_e8_mc_verify_receipt.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved receipt to {OUT_DIR / 'p3_e8_mc_verify_receipt.json'}")


if __name__ == "__main__":
    main()
