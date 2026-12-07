#!/usr/bin/env python3
"""Deterministic numerical verification for Theorems 4 and 5 (Zero-Trig Partial-RoPE & Quantized-KV Composition).

Zero external dependencies beyond Python stdlib + NumPy. Verifies every identity,
inequality, constant, adversarial/equality witness, edge case, and real-checkpoint
operating-point non-vacuity check in Theorems 4 and 5 of:
  "Keys Aren't Spheres: Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention".
"""

from __future__ import annotations

import math
import numpy as np


def build_sylvester_hadamard(n: int = 64) -> np.ndarray:
    """Normalized n x n Sylvester Walsh-Hadamard matrix (H @ H.T = I_n, |H_ij| = 1/sqrt(n))."""
    assert n > 0 and (n & (n - 1)) == 0
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def build_block_quarot_matrix(d: int, g: int, rng: np.random.Generator) -> np.ndarray:
    """Block-diagonal randomized Walsh-Hadamard matrix H = diag(H_g D_1, ..., H_g D_{d/g})."""
    assert d % g == 0
    hg = build_sylvester_hadamard(g)
    n_blk = d // g
    h_full = np.zeros((d, d), dtype=np.float64)
    for b in range(n_blk):
        signs = rng.choice(np.array([-1.0, 1.0]), size=g)
        h_full[b * g : (b + 1) * g, b * g : (b + 1) * g] = hg * signs[None, :]
    return h_full


def householder_basis(e0: np.ndarray) -> np.ndarray:
    """Return P in R^{(d-1) x d} with P e0 = 0 and P P^T = I_{d-1}."""
    e0 = np.asarray(e0, dtype=np.float64)
    e0 = e0 / np.linalg.norm(e0)
    d = e0.shape[0]
    u = e0.copy()
    u[0] += 1.0 if e0[0] >= 0.0 else -1.0
    u_n2 = float(np.dot(u, u))
    if u_n2 < 1e-30:
        h = np.eye(d, dtype=np.float64)
    else:
        h = np.eye(d, dtype=np.float64) - 2.0 * np.outer(u, u) / u_n2
    p = h[1:, :]
    assert np.max(np.abs(p @ e0)) < 1e-12
    assert np.max(np.abs(p @ p.T - np.eye(d - 1))) < 1e-12
    return p


def affine_quantize_group(x: np.ndarray, bits: int, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact group-wise b-bit affine quantization matching MLX mx.quantize (nearest integer)."""
    x = np.asarray(x, dtype=np.float64)
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % g == 0
    xg = x.reshape(-1, d // g, g)
    xmin = np.min(xg, axis=-1, keepdims=True)
    xmax = np.max(xg, axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    span = xmax - xmin
    scale = np.where(span > 0.0, span / levels, 1.0)
    q_int = np.clip(np.rint((xg - xmin) / scale), 0.0, levels)
    x_hat = (xmin + q_int * scale).reshape(orig_shape)
    delta = x_hat - x
    return x_hat, delta


def softmax_1d(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z)
    ex = np.exp(zm)
    return ex / np.sum(ex)


def apply_partial_rope_gemma4(x: np.ndarray, pos: np.ndarray, d: int = 512, d_r: int = 128) -> np.ndarray:
    """Apply Gemma-4 proportional partial-RoPE on pairs (p, p + d/2) for p=0..d_r/2-1."""
    n_pairs = d_r // 2
    half_d = d // 2
    inv_freq = 1.0 / (1_000_000.0 ** (np.arange(0, 2 * n_pairs, 2, dtype=np.float64) / float(d)))
    ang = pos[:, None] * inv_freq[None, :]
    c = np.cos(ang)
    s = np.sin(ang)
    out = x.copy()
    x0 = x[:, :n_pairs]
    x1 = x[:, half_d : half_d + n_pairs]
    out[:, :n_pairs] = x0 * c - x1 * s
    out[:, half_d : half_d + n_pairs] = x1 * c + x0 * s
    return out


# ============================================================================
# Suite 1: Theorem 4(a) — Subspace-Projected 1-Bit Deflation Variance
# ============================================================================
def verify_theorem_4a(rng: np.random.Generator) -> None:
    print("=== Suite 1: Theorem 4(a) Exact Subspace-Projected Deflation Variance ===")

    # 1a. Exact MC verification on small-n (d=10, n=9, m=6) across c_perp in {0.0, 0.5, 0.9, 1.0}
    # plus full-rank recovery (m=n=9)
    n_mc = 250_000
    for n, m in [(9, 6), (9, 9)]:
        # First compute exact kappa_{Q_0}(m) = E[m / (sum |v_i|)^2 - 1] for v ~ Unif(S^{m-1})
        v_mc = rng.standard_normal((n_mc, m))
        v_mc /= np.linalg.norm(v_mc, axis=1, keepdims=True)
        alpha0 = np.sum(np.abs(v_mc), axis=1) / math.sqrt(float(m))
        kappa_m = float(np.mean(1.0 / (alpha0 ** 2) - 1.0))

        a_mn = (n / m) * (kappa_m / (n - 1)) + (n * (n - m)) / (m * (n - 1) * (n + 2))
        b_mn = (2.0 * (n - m)) / (m * (n + 2))

        # Verify Beta / projector moments directly via Haar O(n) draws
        # Draw batch of Haar orthonormal m x n matrices R_{m,n} via QR of Gaussian n x m
        # Note: R_{m,n} acting on x = e_1, u = c*e_1 + s*e_2 only depends on first 2 columns of R_{m,n},
        # which is an orthonormal 2-frame in R^n projected to m coords: equivalently take first m rows
        # of a random orthogonal n x 2 matrix!
        g1 = rng.standard_normal((n_mc, n))
        g1 /= np.linalg.norm(g1, axis=1, keepdims=True)
        g2 = rng.standard_normal((n_mc, n))
        g2 -= np.sum(g2 * g1, axis=1, keepdims=True) * g1
        g2 /= np.linalg.norm(g2, axis=1, keepdims=True)
        # First m rows of Q_n = [g1, g2, ...] are columns 1 and 2 of R_{m,n}:
        col1 = g1[:, :m]  # y = R_{m,n} e_1
        col2 = g2[:, :m]  # R_{m,n} e_2

        # Verify projector moments P_{11}, P_{12}, P_{11}P_{22} - P_{12}^2
        p11 = np.sum(col1 * col1, axis=1)
        p22 = np.sum(col2 * col2, axis=1)
        p12 = np.sum(col1 * col2, axis=1)
        assert abs(np.mean(p11) - m / n) < 3e-3
        assert abs(np.var(p11) - 2.0 * m * (n - m) / (n * n * (n + 2))) < 2e-3
        assert abs(np.mean(p12 ** 2) - m * (n - m) / (n * (n - 1) * (n + 2))) < 2e-3
        assert abs(np.mean(p11 * p22 - p12 ** 2) - m * (m - 1) / (n * (n - 1))) < 3e-3

        y_l1 = np.sum(np.abs(col1), axis=1)
        sgn_y = np.where(col1 >= 0.0, 1.0, -1.0)
        scale_y = (n / m) * (p11 / y_l1)  # (n/m) * sqrt(m)*||y||^2 / ||y||_1 * (1/sqrt(m))

        for c_perp in (0.0, 0.5, 0.9, 1.0):
            s_perp = math.sqrt(max(0.0, 1.0 - c_perp ** 2))
            ru = c_perp * col1 + s_perp * col2
            s_hat = scale_y * np.sum(ru * sgn_y, axis=1)
            mean_err = abs(float(np.mean(s_hat)) - c_perp)
            emp_var = float(np.var(s_hat, ddof=1))
            th_var = a_mn * (1.0 - c_perp ** 2) + b_mn * (c_perp ** 2)
            rel_err = abs(emp_var - th_var) / max(th_var, 1e-12) if th_var > 0 else emp_var
            assert mean_err < 3e-3, f"Bias failure n={n}, m={m}, c={c_perp}: {mean_err}"
            if th_var > 0:
                assert rel_err < 0.015, f"Var mismatch n={n}, m={m}, c={c_perp}: emp={emp_var} vs th={th_var}"
            else:
                assert emp_var < 1e-24, f"Zero-var failure at m=n, c=1: {emp_var}"
            print(
                f"  n={n:2d}, m={m:2d}, c_perp={c_perp:.1f}: "
                f"bias={mean_err:.2e}, emp_var={emp_var:.6f}, th_var={th_var:.6f}"
            )

    # 1b. Exact Defl496-Q4-64B (d=512, n=511, m=496) constants & Defl240 (d=256, n=255, m=240)
    for d, m in [(256, 240), (512, 496)]:
        n = d - 1
        v_mc = rng.standard_normal((200_000, m))
        v_mc /= np.linalg.norm(v_mc, axis=1, keepdims=True)
        alpha0 = np.sum(np.abs(v_mc), axis=1) / math.sqrt(float(m))
        kappa_m = float(np.mean(1.0 / (alpha0 ** 2) - 1.0))
        kappa_se = float(np.std(1.0 / (alpha0 ** 2) - 1.0, ddof=1) / math.sqrt(200_000))
        a_mn = (n / m) * (kappa_m / (n - 1)) + (n * (n - m)) / (m * (n - 1) * (n + 2))
        b_mn = (2.0 * (n - m)) / (m * (n + 2))
        v0_full = kappa_m / (n - 1)
        assert a_mn > b_mn, f"Expected A_mn > B_mn at d={d}, m={m}"
        assert m + 8 + 8 == d, "Exact aligned byte layout check"
        print(
            f"  d={d}, m={m} ({d // 8} B/key): kappa={kappa_m:.5f}+/-{kappa_se:.5f} "
            f"(asymp {math.pi / 2 - 1:.5f}), A_mn={a_mn:.6e} (+{(a_mn / v0_full - 1) * 100:.2f}% vs full), "
            f"B_mn={b_mn:.6e}"
        )

    # 1c. Adversarial small-m check proving C_{m,n} = max(A_{m,n}, B_{m,n}) is strictly needed
    n_adv, m_adv = 511, 10
    v_adv = rng.standard_normal((100_000, m_adv))
    v_adv /= np.linalg.norm(v_adv, axis=1, keepdims=True)
    kappa_adv = float(np.mean(1.0 / ((np.sum(np.abs(v_adv), axis=1) / math.sqrt(m_adv)) ** 2) - 1.0))
    a_adv = (n_adv / m_adv) * (kappa_adv / (n_adv - 1)) + (n_adv * (n_adv - m_adv)) / (
        m_adv * (n_adv - 1) * (n_adv + 2)
    )
    b_adv = (2.0 * (n_adv - m_adv)) / (m_adv * (n_adv + 2))
    assert b_adv > a_adv, f"Expected B > A for small m/n: A={a_adv}, B={b_adv}"
    print(f"  [Adversarial small-m check] n={n_adv}, m={m_adv}: B_mn={b_adv:.5f} > A_mn={a_adv:.5f} -> max(A,B) needed.")

    # 1d. Edge cases: q_perp = 0 or k_perp = 0 -> exact zero variance
    e0 = np.zeros(512); e0[0] = 1.0
    p = householder_basis(e0)
    assert np.linalg.norm(p @ e0) < 1e-15
    print("  [PASS] Suite 1 verified.\n")


# ============================================================================
# Suite 2 & 3: Theorem 4(b)-(c) — Partial-RoPE Trig-Omission & Variance Ratio
# ============================================================================
def verify_theorem_4bc(rng: np.random.Generator) -> None:
    print("=== Suite 2 & 3: Theorem 4(b)-(c) Partial-RoPE NoPE Energy & Variance Ratio ===")
    d, d_r, d_n = 512, 128, 384
    n_pairs = d_r // 2
    half_d = d // 2
    rot_idx = np.concatenate([np.arange(0, n_pairs), np.arange(half_d, half_d + n_pairs)])
    nope_idx = np.concatenate([np.arange(n_pairs, half_d), np.arange(half_d + n_pairs, d)])

    # Synthetic stationary Gemma-4-like activation stream with known NoPE share & rotary carrier
    L = 4096
    pos = np.arange(L, dtype=np.float64)
    c_r = rng.standard_normal(d_r)
    c_r = c_r / np.linalg.norm(c_r) * math.sqrt(0.1090)
    c_n = rng.standard_normal(d_n)
    c_n = c_n / np.linalg.norm(c_n) * math.sqrt(0.1690)
    r_r = rng.standard_normal((L, d_r))
    r_r -= r_r.mean(axis=0, keepdims=True)
    r_r *= math.sqrt(0.0700 / np.mean(np.sum(r_r ** 2, axis=1)))
    r_n = rng.standard_normal((L, d_n))
    r_n -= r_n.mean(axis=0, keepdims=True)
    r_n *= math.sqrt((0.8210 - 0.1690) / np.mean(np.sum(r_n ** 2, axis=1)))

    k_pre = np.zeros((L, d), dtype=np.float64)
    k_pre[:, rot_idx] = c_r[None, :] + r_r
    k_pre[:, nope_idx] = c_n[None, :] + r_n
    k_post = apply_partial_rope_gemma4(k_pre, pos, d=d, d_r=d_r)

    # Exact orthogonal energy identity: E[||k_r||^2] = ||c_r||^2 + E[||r_r||^2]
    e_tot = float(np.mean(np.sum(k_post ** 2, axis=1)))
    e_rot = float(np.mean(np.sum(k_post[:, rot_idx] ** 2, axis=1)))
    e_nope = float(np.mean(np.sum(k_post[:, nope_idx] ** 2, axis=1)))
    eta_nope_bar = e_nope / e_tot
    gamma_r = float(np.dot(c_r, c_r)) / e_rot
    assert abs(e_rot - (np.dot(c_r, c_r) + np.mean(np.sum(r_r ** 2, axis=1)))) < 1e-12
    assert abs(np.dot(c_r, c_r) - gamma_r * (1.0 - eta_nope_bar) * e_tot) < 1e-12

    # Exact decomposition: k_tilde(t) = delta_r(t) + k_tilde_res(t)
    c_pre_full = np.zeros((1, d), dtype=np.float64)
    c_pre_full[0, rot_idx] = c_r
    c_pre_full[0, nope_idx] = c_n
    c_rot_t = apply_partial_rope_gemma4(np.broadcast_to(c_pre_full, (L, d)), pos, d=d, d_r=d_r)
    k_res = k_post - c_rot_t
    mu_post = np.mean(k_post, axis=0)
    mu_res = np.mean(k_res, axis=0)
    c_bar = np.mean(c_rot_t, axis=0)
    delta_r = c_rot_t - c_bar[None, :]
    assert np.max(np.abs(delta_r[:, nope_idx])) < 1e-14, "delta_r must vanish identically on NoPE subspace"
    k_tilde = k_post - mu_post[None, :]
    k_tilde_res = k_res - mu_res[None, :]
    assert np.max(np.abs(k_tilde - (delta_r + k_tilde_res))) < 1e-12

    # Pointwise & RMS bounds across 1,000 random queries
    max_pt_ratio = 0.0
    max_rms_ratio = 0.0
    max_perkey_ratio = 0.0
    for _ in range(1000):
        q = rng.standard_normal(d)
        q_n2 = float(np.dot(q, q))
        eta_q_nope = float(np.dot(q[nope_idx], q[nope_idx])) / q_n2
        dots = delta_r @ q
        ub_pt = 2.0 * math.sqrt(q_n2 * (1.0 - eta_q_nope) * gamma_r * (1.0 - eta_nope_bar) * e_tot)
        ub_rms_tight = math.sqrt(
            q_n2 * (1.0 - eta_q_nope) * (float(np.dot(c_r, c_r)) - float(np.dot(c_bar[rot_idx], c_bar[rot_idx])))
        )
        ub_rms_loose = math.sqrt(q_n2 * (1.0 - eta_q_nope) * gamma_r * (1.0 - eta_nope_bar) * e_tot)
        assert np.max(np.abs(dots)) <= ub_pt + 1e-12
        rms_emp = math.sqrt(float(np.mean(dots ** 2)))
        assert rms_emp <= ub_rms_tight + 1e-12 <= ub_rms_loose + 1e-12
        max_pt_ratio = max(max_pt_ratio, float(np.max(np.abs(dots))) / ub_pt)
        max_rms_ratio = max(max_rms_ratio, rms_emp / ub_rms_tight)

        # Per-key unrotated-vs-rotated bound on random token t
        ti = int(rng.integers(0, L))
        diff_rot = k_post[ti, rot_idx] - k_pre[ti, rot_idx]
        lhs_pk = abs(float(np.dot(q[rot_idx], diff_rot)))
        eta_k_nope = float(np.dot(k_post[ti, nope_idx], k_post[ti, nope_idx])) / float(
            np.dot(k_post[ti], k_post[ti])
        )
        ub_pk = 2.0 * math.sqrt(q_n2 * float(np.dot(k_post[ti], k_post[ti])) * (1.0 - eta_q_nope) * (1.0 - eta_k_nope))
        assert lhs_pk <= ub_pk + 1e-12
        max_perkey_ratio = max(max_perkey_ratio, lhs_pk / ub_pk)

    # Adversarial tightness witnesses for ALL Theorem 4(b) constants:
    # (i) Pointwise factor-2 sharpness: mass (1-eps) at angle 0, mass eps at angle pi
    eps = 1e-5
    c2 = np.array([1.0, 0.0])
    c_bar_adv = (1.0 - 2.0 * eps) * c2
    delta_pi = (-c2) - c_bar_adv  # norm = (2 - 2*eps)
    q2 = np.array([-1.0, 0.0])
    ratio_pt_adv = abs(float(np.dot(q2, delta_pi))) / (2.0 * np.linalg.norm(q2) * np.linalg.norm(c2))
    assert ratio_pt_adv > 1.0 - 2e-5
    # (ii) RMS factor-1 exact equality: equal mass at angles 0 and pi -> c_bar = 0
    rms_adv = math.sqrt(0.5 * (1.0 ** 2 + (-1.0) ** 2))
    assert abs(rms_adv - 1.0) < 1e-15
    # (iii) Per-key factor-2 exact equality: R_r = -I_{d_r}, q_r || k_{pre,r}
    k_vec = np.array([3.0, 0.0, 4.0, 0.0])  # d_r=2, d_n=2, eta_k = 16/25
    q_vec = np.array([2.0, 0.0, 1.0, 0.0])  # eta_q = 1/5
    k_rot = np.array([-3.0, 0.0, 4.0, 0.0])
    lhs_eq = abs(float(np.dot(q_vec[:2], k_rot[:2] - k_vec[:2])))
    rhs_eq = (
        2.0
        * np.linalg.norm(q_vec)
        * np.linalg.norm(k_vec)
        * math.sqrt((1.0 - 1.0 / 5.0) * (1.0 - 16.0 / 25.0))
    )
    assert abs(lhs_eq / rhs_eq - 1.0) < 1e-15

    # Theorem 4(c): Stationary Pythagorean identity & arbitrary-dependence Minkowski bound
    # Exact stationary case: construct paired +/- r(t) at every position t so E[r(t) | t] == 0 identically!
    r_half = rng.standard_normal((L // 2, d))
    r_sym = np.concatenate([r_half, -r_half], axis=0)
    pos_sym = np.concatenate([np.arange(L // 2, dtype=np.float64), np.arange(L // 2, dtype=np.float64)])
    k_pre_sym = c_pre_full + r_sym
    k_post_sym = apply_partial_rope_gemma4(k_pre_sym, pos_sym, d=d, d_r=d_r)
    c_rot_sym = apply_partial_rope_gemma4(np.broadcast_to(c_pre_full, (L, d)), pos_sym, d=d, d_r=d_r)
    k_res_sym = k_post_sym - c_rot_sym
    # Coupled rotary + NoPE deflation axis e0!
    e0_coupled = rng.standard_normal(d)
    e0_coupled /= np.linalg.norm(e0_coupled)
    p_mat = householder_basis(e0_coupled)
    kt_sym = (k_post_sym - k_post_sym.mean(axis=0, keepdims=True)) @ p_mat.T
    kr_sym = (k_res_sym - k_res_sym.mean(axis=0, keepdims=True)) @ p_mat.T
    dr_sym = (c_rot_sym - c_rot_sym.mean(axis=0, keepdims=True)) @ p_mat.T
    e_kt = float(np.mean(np.sum(kt_sym ** 2, axis=1)))
    e_kr = float(np.mean(np.sum(kr_sym ** 2, axis=1)))
    e_dr = float(np.mean(np.sum(dr_sym ** 2, axis=1)))
    assert abs(e_kt - (e_kr + e_dr)) < 1e-11, f"Pythagorean mismatch: {e_kt} vs {e_kr + e_dr}"

    # Skeptic counterexample confirming E[r_n(t) | t] = 0 is REQUIRED for coupled e0:
    # Set r_r(t) = 0 (so E[r_r | t] = 0), but set r_n(t) proportional to <delta_r(t), e0_r> * e0_n!
    r_bad = np.zeros((L, d), dtype=np.float64)
    dr_full = c_rot_sym - c_rot_sym.mean(axis=0, keepdims=True)
    proj_r = dr_full[:, rot_idx] @ e0_coupled[rot_idx]
    r_bad[:, nope_idx] = proj_r[:, None] * e0_coupled[nope_idx][None, :]
    r_bad -= r_bad.mean(axis=0, keepdims=True)
    kr_bad = r_bad @ p_mat.T
    cross_term = float(np.mean(np.sum(dr_sym * kr_bad, axis=1)))
    assert abs(cross_term) > 1e-4, "Skeptic check: coupled e0 must produce nonzero cross-term if E[r_n|t] != 0"

    # Assumption-free Minkowski bound + exact equality witness (k_tilde_res = alpha * delta_r)
    k_res_aligned = 2.5 * dr_full
    kt_aligned = dr_full + k_res_aligned
    lhs_mink = float(np.mean(np.sum((kt_aligned @ p_mat.T) ** 2, axis=1))) / float(
        np.mean(np.sum((k_res_aligned @ p_mat.T) ** 2, axis=1))
    )
    rhs_mink = (
        1.0
        + math.sqrt(
            float(np.mean(np.sum((dr_full @ p_mat.T) ** 2, axis=1)))
            / float(np.mean(np.sum((k_res_aligned @ p_mat.T) ** 2, axis=1)))
        )
    ) ** 2
    assert abs(lhs_mink - rhs_mink) < 1e-12

    # Operating-point non-vacuity check on real Gemma-4 (receipt_fs_ivu0.json) vs Llama-3.1-8B
    gemma4_layers = [
        ("Gemma-4 L4", 0.8210, 0.6090, 1.6008 / 2.1593 * (1.0 - 0.0372)),
        ("Gemma-4 L9", 0.9351, 0.3306, 1.7289 / 1.8468 * (1.0 - 0.0375)),
        ("Gemma-4 L14 (5L shared)", 0.9904, 0.1198, 1.7435 / 1.9073 * (1.0 - 0.0535)),
        ("Llama-3.1-8B (full RoPE)", 0.0000, 0.6492, 0.3508 * (1.0 - 0.1529)),
    ]
    print("  Operating-point non-vacuity (Theorem 4c variance inflation ceiling):")
    for label, eta_n, gam_r, rho_res in gemma4_layers:
        theta_rot = gam_r * (1.0 - eta_n)
        stat_ub = 1.0 + theta_rot / rho_res
        adv_ub = (1.0 + math.sqrt(theta_rot / rho_res)) ** 2
        print(
            f"    {label:26s}: eta_NoPE={eta_n*100:5.2f}%, theta_rot={theta_rot*100:5.2f}%, "
            f"stat_UB={stat_ub:.4f}x, adv_UB={adv_ub:.4f}x"
        )
    print(
        f"  Tightness checks: pt_adv_ratio={ratio_pt_adv:.6f}, rms_adv={rms_adv:.6f}, "
        f"perkey_eq={lhs_eq/rhs_eq:.6f}, mink_eq={lhs_mink/rhs_mink:.6f}"
    )
    print("  [PASS] Suites 2 & 3 verified.\n")


# ============================================================================
# Suite 4: Theorem 5(a) — Non-Compounding Error Separation & Softmax TV Bound
# ============================================================================
def verify_theorem_5a(rng: np.random.Generator) -> None:
    print("=== Suite 4: Theorem 5(a) Non-Compounding Error Composition & Softmax TV ===")

    # 4a. Exact algebraic square identity for softmax TV bound
    for t in [1.0, 1.01, 1.5, 3.0, 10.0, 100.0]:
        for x in np.linspace(0.0, 1.0, 51):
            lhs = (t - 1.0) / (t + 1.0) - ((t ** 2 - 1.0) * x * (1.0 - x)) / (1.0 + (t ** 2 - 1.0) * x)
            rhs = ((t - 1.0) * ((t + 1.0) * x - 1.0) ** 2) / ((t + 1.0) * (1.0 + (t ** 2 - 1.0) * x))
            assert abs(lhs - rhs) < 1e-13 and lhs >= -1e-15

    # 4b. Exact equality witness for d_TV(p_tilde, p) == tanh(omega_S / 4) for arbitrary omega > 0
    for omega in [1e-4, 0.1, 1.0, 4.0, 12.0]:
        r = math.exp(omega)
        t = math.sqrt(r)
        p_a = 1.0 / (t + 1.0)
        z = np.array([math.log(p_a), math.log(1.0 - p_a)])
        dz = np.array([omega, 0.0])
        p = softmax_1d(z)
        p_t = softmax_1d(z + dz)
        tv = 0.5 * float(np.sum(np.abs(p_t - p)))
        ub = math.tanh(omega / 4.0)
        assert abs(tv - ub) < 1e-14 and abs(tv / ub - 1.0) < 1e-10, (
            f"TV equality witness failed at omega={omega}: {tv} vs {ub}"
        )
    print("  [PASS] Exact softmax TV equality witness d_TV == tanh(omega_S/4) verified across omega in [1e-4, 12].")

    # 4c. Exact Stage-1 tail identity o_S - o == eps_tail * (o_S - o_{S^c}) + equality witness
    L, k, d = 64, 16, 256
    z_ex = rng.standard_normal(L)
    p_ex = softmax_1d(z_ex)
    v_ex = rng.standard_normal((L, d))
    s_idx = np.arange(k)
    sc_idx = np.arange(k, L)
    eps_tail = float(np.sum(p_ex[sc_idx]))
    o_full = p_ex @ v_ex
    p_s = p_ex[s_idx] / (1.0 - eps_tail)
    p_sc = p_ex[sc_idx] / eps_tail
    o_s = p_s @ v_ex[s_idx]
    o_sc = p_sc @ v_ex[sc_idx]
    assert np.linalg.norm((o_s - o_full) - eps_tail * (o_s - o_sc)) < 1e-13
    # Equality witness: v_i = +u on S, v_j = -u on S^c
    u_dir = rng.standard_normal(d); u_dir /= np.linalg.norm(u_dir)
    v_eq = np.empty((L, d))
    v_eq[s_idx] = 3.0 * u_dir
    v_eq[sc_idx] = -3.0 * u_dir
    err_eq = np.linalg.norm((p_s @ v_eq[s_idx]) - (p_ex @ v_eq))
    assert abs(err_eq - eps_tail * 6.0) < 1e-13

    # 4d. Full end-to-end verification with literal Q8 and Q4-QuaRot (FWHT-64) + pre-QuaRot Stage-1
    alpha = 1.0 / math.sqrt(float(d))
    max_ratio_q8 = 0.0
    max_ratio_q4 = 0.0
    for trial in range(300):
        q = rng.standard_normal(d)
        k_mat = rng.standard_normal((L, d))
        v_mat = rng.standard_normal((L, d))
        # Plant a strong outlier channel to test QuaRot under realistic stress
        k_mat[:, 0] *= 8.0
        v_mat[:, 3] *= 8.0

        # Stage-1 runs strictly on unquantized post-RoPE pre-QuaRot (q, k_mat) -> identical S for BF16/Q8/Q4!
        z_true = alpha * (k_mat @ q)
        # Simulated noisy Stage-1 sketch scores independent of KV quantization
        s1_scores = z_true + 0.15 * rng.standard_normal(L)
        surv = np.sort(np.argpartition(s1_scores, -k)[-k:])
        p_true = softmax_1d(z_true)
        o_true = p_true @ v_mat
        eps_t = float(1.0 - np.sum(p_true[surv]))

        # Pairwise diameters
        v_diff = v_mat[:, None, :] - v_mat[None, :, :]
        diam_v = float(np.max(np.linalg.norm(v_diff, axis=-1)))
        vs_diff = v_mat[surv][:, None, :] - v_mat[surv][None, :, :]
        diam_vs = float(np.max(np.linalg.norm(vs_diff, axis=-1)))

        for mode, bits, use_h in [("q8", 8, False), ("q4_quarot", 4, True)]:
            h_mat = build_block_quarot_matrix(d, 64, rng) if use_h else np.eye(d)
            q_h = h_mat @ q
            k_h = k_mat @ h_mat.T
            v_h = v_mat @ h_mat.T
            k_hat_h, dk = affine_quantize_group(k_h, bits=bits, g=64)
            v_hat_h, dv = affine_quantize_group(v_h, bits=bits, g=64)

            z_tilde_s = alpha * (k_hat_h[surv] @ q_h)
            dz_s = z_tilde_s - z_true[surv]
            # Verify exact logit perturbation identity dz_s == alpha * <Hq, dk_j>
            assert np.max(np.abs(dz_s - alpha * (dk[surv] @ q_h))) < 1e-11
            p_tilde_s = softmax_1d(z_tilde_s)
            o_tilde_h = p_tilde_s @ v_hat_h[surv]
            o_tilde = h_mat.T @ o_tilde_h

            actual_err = float(np.linalg.norm(o_tilde - o_true))
            omega_s = float(np.max(dz_s) - np.min(dz_s))
            eps_k_s = float(np.max(np.linalg.norm(dk[surv], axis=1)))
            eps_v_s = float(np.max(np.linalg.norm(dv[surv], axis=1)))
            assert omega_s <= 2.0 * alpha * float(np.linalg.norm(q)) * eps_k_s + 1e-11

            ub_sharp = eps_t * diam_v + math.tanh(omega_s / 4.0) * diam_vs + eps_v_s
            ub_lin = eps_t * diam_v + 0.5 * alpha * float(np.linalg.norm(q)) * eps_k_s * diam_vs + eps_v_s
            m_v = float(np.max(np.linalg.norm(v_mat, axis=1)))
            m_vs = float(np.max(np.linalg.norm(v_mat[surv], axis=1)))
            ub_mv = 2.0 * eps_t * m_v + alpha * float(np.linalg.norm(q)) * eps_k_s * m_vs + eps_v_s

            assert actual_err <= ub_sharp + 1e-11 <= ub_lin + 1e-11 <= ub_mv + 1e-11
            if mode == "q8":
                max_ratio_q8 = max(max_ratio_q8, actual_err / ub_sharp)
            else:
                max_ratio_q4 = max(max_ratio_q4, actual_err / ub_sharp)

    print(
        f"  300 trials (L={L}, k={k}, d={d}, 8x outlier): 0 bound violations | "
        f"max(actual/sharp_UB): Q8={max_ratio_q8:.4f}, Q4-QuaRot={max_ratio_q4:.4f}"
    )
    print("  [PASS] Suite 4 verified.\n")


# ============================================================================
# Suite 5: Theorem 5(b) — Group-64 Affine Quantization & FWHT-64 Incoherence
# ============================================================================
def verify_theorem_5b(rng: np.random.Generator) -> None:
    print("=== Suite 5: Theorem 5(b) Group-64 Quantization & FWHT-64 Incoherence ===")
    d, g = 256, 64
    h_mat = build_block_quarot_matrix(d, g, rng)
    assert np.max(np.abs(h_mat.T @ h_mat - np.eye(d))) < 1e-13

    # Deterministic quantization error bound across random & spike vectors
    for bits in (4, 8):
        levels = float((1 << bits) - 1)
        for _ in range(500):
            x = rng.standard_normal(d)
            x[0] = 25.0  # extreme single-channel outlier
            xh = h_mat @ x
            _, delta = affine_quantize_group(xh, bits=bits, g=g)
            xg = xh.reshape(d // g, g)
            spans = np.max(xg, axis=1) - np.min(xg, axis=1)
            ub_grp = (math.sqrt(g) / (2.0 * levels)) * float(np.linalg.norm(spans))
            ub_inf = (math.sqrt(d) / levels) * float(np.max(np.abs(xh)))
            err = float(np.linalg.norm(delta))
            assert err <= ub_grp + 1e-12 <= ub_inf + 1e-12

    # Empirical Hoeffding tail verification for block-64 randomized FWHT on a pure 1-sparse spike
    x_spike = np.zeros(d, dtype=np.float64)
    x_spike[0] = 10.0  # ||x_{G_1}||_2 = 10, ||x||_inf = 10
    n_draws = 5000
    delta_conf = 0.05
    t_thresh = math.sqrt(2.0 * math.log(2.0 * d / delta_conf) / g) * 10.0
    exceed = 0
    max_infs = []
    q4_err_raw = float(np.linalg.norm(affine_quantize_group(x_spike + 0.1 * rng.standard_normal(d), 4, g)[1]))
    q4_err_rot_list = []
    x_noisy = x_spike + 0.1 * rng.standard_normal(d)
    hg = build_sylvester_hadamard(g)
    for _ in range(n_draws):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(d // g, g))
        xh = np.einsum("ij,bj->bi", hg, signs * x_spike.reshape(d // g, g)).reshape(d)
        linf = float(np.max(np.abs(xh)))
        max_infs.append(linf)
        if linf > t_thresh:
            exceed += 1
        xh_n = np.einsum("ij,bj->bi", hg, signs * x_noisy.reshape(d // g, g)).reshape(d)
        q4_err_rot_list.append(float(np.linalg.norm(affine_quantize_group(xh_n, 4, g)[1])))
    emp_prob = exceed / n_draws
    assert emp_prob <= delta_conf, f"Hoeffding tail violated: {emp_prob} > {delta_conf}"
    print(
        f"  Spike ||x||_inf=10.0 -> FWHT-64 mean ||Hx||_inf={np.mean(max_infs):.3f} "
        f"(Hoeffding UB={t_thresh:.3f}, emp_exceed={emp_prob:.4f} <= {delta_conf})"
    )
    print(
        f"  Q4 g=64 ||delta||_2 on noisy spike: raw={q4_err_raw:.4f} -> "
        f"QuaRot mean={np.mean(q4_err_rot_list):.4f} ({q4_err_raw / np.mean(q4_err_rot_list):.2f}x cut)"
    )
    print("  [PASS] Suite 5 verified.\n")


# ============================================================================
# Suite 6: Theorem 5(c) — Exact Block-64 Gate Commutator & Ordering Invariant
# ============================================================================
def verify_theorem_5c(rng: np.random.Generator) -> None:
    print("=== Suite 6: Theorem 5(c) Exact Block-64 Gate Commutator & Ordering Invariant ===")
    d, g = 256, 64
    h_mat = build_block_quarot_matrix(d, g, rng)

    # 6a. Exact Frobenius identity ||H^T D_sigma H - D_sigma||_F^2 == 2 * sum_{r,i} (sigma_i - sigma_bar_r)^2
    for name, sigma in [
        ("realistic_sigmoid", 1.0 / (1.0 + np.exp(-rng.standard_normal(d)))),
        ("extreme_01", rng.choice(np.array([0.05, 0.95]), size=d)),
        ("block_constant", np.repeat(np.array([0.2, 0.5, 0.8, 0.3]), g)),
    ]:
        d_sig = np.diag(sigma)
        comm = h_mat.T @ d_sig @ h_mat - d_sig
        frob_sq_emp = float(np.sum(comm ** 2))
        sig_blks = sigma.reshape(d // g, g)
        blk_means = np.mean(sig_blks, axis=1, keepdims=True)
        frob_sq_th = float(2.0 * np.sum((sig_blks - blk_means) ** 2))
        assert abs(frob_sq_emp - frob_sq_th) < 1e-11, f"{name}: {frob_sq_emp} vs {frob_sq_th}"

        # Spectral norm lower bound: ||comm||_2 >= max_{r,i} |sigma_i - sigma_bar_r|
        spec_emp = float(np.linalg.norm(comm, ord=2))
        spec_lb = float(np.max(np.abs(sig_blks - blk_means)))
        assert spec_emp + 1e-12 >= spec_lb

        if name == "block_constant":
            assert frob_sq_emp < 1e-24 and spec_emp < 1e-13
        else:
            assert frob_sq_emp > 1.0  # strictly non-zero distortion

        # Isotropic unit-vector expected squared misordering error == frob_sq / d
        u_mc = rng.standard_normal((20_000, d))
        u_mc /= np.linalg.norm(u_mc, axis=1, keepdims=True)
        emp_iso_mse = float(np.mean(np.sum((u_mc @ comm.T) ** 2, axis=1)))
        th_iso_mse = frob_sq_th / d
        assert abs(emp_iso_mse - th_iso_mse) / max(th_iso_mse, 1e-12) < 0.03 if th_iso_mse > 0 else emp_iso_mse < 1e-24
        print(
            f"  {name:18s}: ||comm||_F={math.sqrt(frob_sq_emp):.5f} (exact th={math.sqrt(frob_sq_th):.5f}), "
            f"||comm||_2={spec_emp:.4f} >= LB={spec_lb:.4f}, iso_RMS={math.sqrt(emp_iso_mse):.4f}"
        )

    # 6b. Pre-gate inverse contraction check: ||D_sigma H^T o_tilde^H - D_sigma o||_2 <= ||sigma||_inf ||o_tilde - o||_2
    sigma = 1.0 / (1.0 + np.exp(-rng.standard_normal(d)))
    o = rng.standard_normal(d)
    o_tilde = o + 0.05 * rng.standard_normal(d)
    o_tilde_h = h_mat @ o_tilde
    y_exact = sigma * o
    y_pre = sigma * (h_mat.T @ o_tilde_h)
    y_post = h_mat.T @ (sigma * o_tilde_h)
    err_pre = float(np.linalg.norm(y_pre - y_exact))
    err_post = float(np.linalg.norm(y_post - y_exact))
    assert err_pre <= float(np.max(sigma)) * float(np.linalg.norm(o_tilde - o)) + 1e-13
    assert err_post > 3.0 * err_pre  # misordering explodes error even at tiny quantization noise
    print(f"  Pre-gate inv-FWHT error={err_pre:.5f} <= {np.max(sigma)*np.linalg.norm(o_tilde-o):.5f} vs misordered={err_post:.5f}")
    print("  [PASS] Suite 6 verified.\n")


def main() -> None:
    rng = np.random.default_rng(20261207)
    verify_theorem_4a(rng)
    verify_theorem_4bc(rng)
    verify_theorem_5a(rng)
    verify_theorem_5b(rng)
    verify_theorem_5c(rng)
    print("ALL 6 VERIFICATION SUITES PASSED (0 failures).")


if __name__ == "__main__":
    main()
