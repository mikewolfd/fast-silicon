#!/usr/bin/env python3
"""Phase 1 sanity & falsification probes for Theorems 1, 2, and 3."""
import math
import numpy as np
from scipy.special import comb

rng = np.random.default_rng(42)

print("=== PROBE 1: Theorem 1 Exact Trinary Law & Bounds ===")
def exact_gw_inversion_prob(theta_s, theta_j, phi_sj, D):
    p_plus = (phi_sj + theta_j - theta_s) / (2 * math.pi)
    p_minus = (phi_sj - (theta_j - theta_s)) / (2 * math.pi)
    p_zero = 1.0 - phi_sj / math.pi
    assert p_plus >= -1e-12 and p_minus >= -1e-12 and p_zero >= -1e-12
    # Exact probability via dynamic programming over sum in [-D, D]
    dist = np.zeros(2 * D + 1, dtype=np.float64)
    dist[D] = 1.0
    for _ in range(D):
        nxt = np.zeros_like(dist)
        nxt[1:] += p_plus * dist[:-1]
        nxt += p_zero * dist
        nxt[:-1] += p_minus * dist[1:]
        dist = nxt
    p_exact = dist[:D + 1].sum()  # S_D <= 0
    Z = 1.0 - (math.sqrt(p_plus) - math.sqrt(p_minus)) ** 2
    ub = Z ** D
    if p_minus > 0:
        lb_simple = math.sqrt(p_minus / p_plus) / math.sqrt(2 * D + 3) * (Z ** D)
        rho = 2 * math.sqrt(p_plus * p_minus) / Z
        lb_jensen = math.sqrt(p_minus / p_plus) / math.sqrt(2 * D * rho + 3) * (Z ** D)
    else:
        lb_simple = Z ** D
        lb_jensen = Z ** D
    return p_exact, lb_simple, lb_jensen, ub, Z

# Verify trinary law against Monte Carlo for arbitrary 3D configs
for cfg_idx in range(5):
    q = rng.normal(size=16); q /= np.linalg.norm(q)
    ks = rng.normal(size=16); ks /= np.linalg.norm(ks)
    kj = rng.normal(size=16); kj /= np.linalg.norm(kj)
    if np.dot(q, ks) < np.dot(q, kj):
        ks, kj = kj, ks
    ts = math.acos(np.clip(np.dot(q, ks), -1, 1))
    tj = math.acos(np.clip(np.dot(q, kj), -1, 1))
    phi = math.acos(np.clip(np.dot(ks, kj), -1, 1))
    p_ex, lb_s, lb_j, ub, Z = exact_gw_inversion_prob(ts, tj, phi, 256)
    # Monte Carlo 50k trials of D=256
    G = rng.normal(size=(20000, 256, 16))
    hq = (G @ q) >= 0
    hks = (G @ ks) >= 0
    hkj = (G @ kj) >= 0
    Hs = np.sum(hq != hks, axis=1)
    Hj = np.sum(hq != hkj, axis=1)
    p_mc = np.mean(Hj <= Hs)
    ok = (lb_s <= p_ex + 1e-15) and (lb_j <= p_ex + 1e-15) and (p_ex <= ub + 1e-15)
    print(f"cfg {cfg_idx}: ts={ts:.3f} tj={tj:.3f} phi={phi:.3f} | "
          f"lb_s={lb_s:.3e} <= lb_j={lb_j:.3e} <= exact={p_ex:.3e} (MC={p_mc:.3e}) <= ub={ub:.3e} | OK={ok}")
    assert ok, "Bound violated!"

print("\n=== PROBE 1B: Anisotropy Collapse Across kappa and Query Angle gamma ===")
# u_q, u_s, u_j orthogonal to mu; c_s = 0.45, c_j = 0.0, <u_s, u_j> = 0
cs, cj = 0.45, 0.0
for gamma_name, gamma in [("q perp mu (pi/2)", math.pi/2),
                          ("q at pi/4", math.pi/4),
                          ("q in same cone", None)]:
    print(f"\n-- {gamma_name} --")
    for kappa in [0.0, 1.0, 2.0, 3.0, 5.0, 10.0]:
        g = math.atan2(1.0, kappa) if gamma is None else gamma
        norm_k = math.sqrt(kappa**2 + 1.0)
        cos_ts = (kappa * math.cos(g) + math.sin(g) * cs) / norm_k
        cos_tj = (kappa * math.cos(g) + math.sin(g) * cj) / norm_k
        cos_phi = (kappa**2 + 0.0) / (kappa**2 + 1.0)
        ts = math.acos(np.clip(cos_ts, -1, 1))
        tj = math.acos(np.clip(cos_tj, -1, 1))
        phi = math.acos(np.clip(cos_phi, -1, 1))
        p_ex, lb_s, lb_j, ub, Z = exact_gw_inversion_prob(ts, tj, phi, 256)
        E_gw = 1.0 - Z
        print(f"kappa={kappa:4.1f}: dtheta={tj-ts:.4f} phi={phi:.4f} E_gw={E_gw:.5f} "
              f"P(inv)={p_ex:.4e} E[beats@128K]={131072*p_ex:8.1f}")

print("\n=== PROBE 2: Theorem 2 Spectral Norm of All-k-Subsets & Moment Curve Margin ===")
for N, k in [(10, 2), (10, 5), (12, 3), (12, 6)]:
    from itertools import combinations
    rows = []
    for S in combinations(range(N), k):
        r = -np.ones(N)
        r[list(S)] = 1.0
        rows.append(r)
    A = np.array(rows)
    M = A.shape[0]
    eigs = np.linalg.eigvalsh(A.T @ A)
    l1 = M * (N - 2*k)**2 / N
    l2 = 4 * M * k * (N - k) / (N * (N - 1))
    norm_exact = math.sqrt(max(l1, l2))
    norm_num = math.sqrt(eigs[-1])
    forster_lb = math.sqrt(M * N) / norm_exact
    print(f"N={N}, k={k}, M={M}: ||A||_2 num={norm_num:.4f} formula={norm_exact:.4f} "
          f"Forster LB={forster_lb:.3f}")
    assert abs(norm_num - norm_exact) < 1e-8

# Check exact FP64 random k-tuple linear separability in R^128 with N=65536
d = 128
N_iso = 65536
K_iso = rng.normal(size=(N_iso, d))
K_iso /= np.linalg.norm(K_iso, axis=1, keepdims=True)
print(f"\nRandom isotropic keys N={N_iso}, d={d} (d/(2 ln N) = {d/(2*math.log(N_iso)):.2f}):")
for k_conj in [1, 2, 3, 4, 5, 6, 8, 12]:
    succ = 0
    trials = 50
    for _ in range(trials):
        idx = rng.choice(N_iso, size=k_conj, replace=False)
        # Optimal max-min linear separator on orthonormal-like targets: solve min ||q||^2 s.t. K_S q = 1
        KS = K_iso[idx]
        q_opt = KS.T @ np.linalg.solve(KS @ KS.T, np.ones(k_conj))
        q_opt /= np.linalg.norm(q_opt)
        scores = K_iso @ q_opt
        min_pos = scores[idx].min()
        mask = np.ones(N_iso, dtype=bool); mask[idx] = False
        max_neg = scores[mask].max()
        if min_pos > max_neg:
            succ += 1
    print(f"  k={k_conj:2d}: exact-FP64 linear top-k success = {succ}/{trials} "
          f"(theory sqrt(d/k)/sqrt(2 ln N) = {math.sqrt(d/k_conj)/math.sqrt(2*math.log(N_iso)):.2f})")

print("\n=== PROBE 3: Theorem 3 Exact Variance Comparison (d=128) ===")
def fwht(x):
    """Normalized Fast Walsh-Hadamard Transform along last axis."""
    h = x.copy()
    n = h.shape[-1]
    step = 1
    while step < n:
        h = h.reshape(*h.shape[:-1], n // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = np.stack([a + b, a - b], axis=-2).reshape(*x.shape)
        step *= 2
    return h / math.sqrt(n)

def rand_fwht(X, signs_list):
    Y = X
    for s in signs_list:
        Y = fwht(Y * s)
    return Y

# Optimal 2-bit Gaussian Lloyd-Max levels (unit variance)
a_lm, b_lm, t_lm = 0.45278004, 1.51041761, 0.98159883
lam0 = (b_lm + a_lm) / 2.0
lam1 = (b_lm - a_lm) / 2.0

d = 128
n_trials = 4000
for c_true in [0.0, 0.5, 0.8]:
    # Fixed unit x and q with <q, x> = c_true (test non-Gaussian spiky x too!)
    for x_type in ["isotropic", "spiky_sparse"]:
        if x_type == "isotropic":
            x = rng.normal(size=d); x /= np.linalg.norm(x)
        else:
            x = np.zeros(d); x[0] = 0.9; x[1] = 0.4; x[2:] = 0.01; x /= np.linalg.norm(x)
        w = rng.normal(size=d); w -= np.dot(w, x) * x; w /= np.linalg.norm(w)
        q = c_true * x + math.sqrt(1 - c_true**2) * w

        # 1) Asymmetric Gaussian QJL D=240
        G = rng.normal(size=(n_trials, 240, d))
        est_qjl = math.sqrt(math.pi / 2) / 240 * np.sum((G @ q) * np.sign(G @ x), axis=1)

        # 2) 1-bit RaBitQ via 2-pass Randomized FWHT (18 B/key)
        est_rb1 = np.empty(n_trials)
        # 3) 2-plane RaBitQ 128+112+FP16 (32 B/key)
        est_rb2_112 = np.empty(n_trials)
        # 4) 2-plane RaBitQ 128+120+FP8 (32 B/key)
        est_rb2_120 = np.empty(n_trials)
        # 5) Full 2-bit RaBitQ 256+FP16 (34 B/key)
        est_rb2_128 = np.empty(n_trials)
        # 6) 4-bit query bit-plane XOR+popcount with 2-plane RaBitQ 128+112 (32 B/key)
        est_rb2_112_bq4 = np.empty(n_trials)

        for t in range(n_trials):
            signs = [rng.choice([-1.0, 1.0], size=d) for _ in range(2)]
            rx = rand_fwht(x, signs)
            rq = rand_fwht(q, signs)

            # 1-bit RaBitQ
            s0 = np.where(rx >= 0, 1.0, -1.0)
            c1 = s0 / math.sqrt(d)
            alpha1 = np.dot(c1, rx)
            est_rb1[t] = np.dot(rq, c1) / alpha1

            # 2-bit bit-planes
            s1 = np.where(np.abs(rx) * math.sqrt(d) >= t_lm, 1.0, -1.0)
            # Full 2-bit
            c2_full = (lam0 * s0 + lam1 * (s0 * s1)) / math.sqrt(d)
            c2_full /= np.linalg.norm(c2_full)
            est_rb2_128[t] = np.dot(rq, c2_full) / np.dot(c2_full, rx)

            # Hybrid 128 + 112 (16 coords use 1-bit scale sqrt(2/pi))
            for m, arr in [(112, est_rb2_112), (120, est_rb2_120)]:
                cm = np.empty(d)
                cm[:m] = (lam0 * s0[:m] + lam1 * (s0[:m] * s1[:m])) / math.sqrt(d)
                cm[m:] = math.sqrt(2 / math.pi) * s0[m:] / math.sqrt(d)
                cm /= np.linalg.norm(cm)
                arr[t] = np.dot(rq, cm) / np.dot(cm, rx)
                if m == 112:
                    # 4-bit uniform mid-riser query quantization
                    qmax = np.max(np.abs(rq))
                    delta = qmax / 15.0
                    # quantize to {-15, -13, ..., 15}
                    q_idx = np.clip(np.floor(rq / (2 * delta)), -8, 7) * 2 + 1
                    rq_q4 = q_idx * delta
                    est_rb2_112_bq4[t] = np.dot(rq_q4, cm) / np.dot(cm, rx)

        th_qjl = (math.pi/2 - c_true**2) / 240
        th_rb1 = (math.pi/2 - 1) * (1 - c_true**2) / (d - 1)
        d2_112 = (112/128)*0.11748 + (16/128)*0.36338
        th_rb2_112 = (d2_112 / (1 - d2_112)) * (1 - c_true**2) / (d - 1)
        d2_120 = (120/128)*0.11748 + (8/128)*0.36338
        th_rb2_120 = (d2_120 / (1 - d2_120)) * (1 - c_true**2) / (d - 1)
        th_rb2_128 = (0.11748 / (1 - 0.11748)) * (1 - c_true**2) / (d - 1)
        print(f"c={c_true:.1f} [{x_type:12s}]: "
              f"QJL={np.var(est_qjl):.5f}(th {th_qjl:.5f}) | "
              f"RB1={np.var(est_rb1):.5f}(th {th_rb1:.5f}) | "
              f"RB2_112={np.var(est_rb2_112):.5f}(th {th_rb2_112:.5f}) | "
              f"RB2_112_q4={np.var(est_rb2_112_bq4):.5f} | "
              f"RB2_120={np.var(est_rb2_120):.5f}(th {th_rb2_120:.5f}) | "
              f"RB2_128={np.var(est_rb2_128):.5f}(th {th_rb2_128:.5f})")
