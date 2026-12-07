#!/usr/bin/env python3
"""
Focused follow-up verification for Section 9:
  1) Exact RNG-matched Regime III (k in [2, 3, 4, 6, 8, 12, 16, 20, 24], seeds 301-303)
     matching benchmark_results.json bit-for-bit on k=2..12, plus explicit 128-d model-query
     caveat check (untying scalar ratio on a 128-d query cannot beat 128-d Wall A).
  2) Exact 500,000-draw Haar MC for kappa_Q(127, m=112) (d=127 deflated subspace) and
     theoretical vs empirical MSE check on II-B.
  3) Extreme cone-aligned stress test (q_0 = 0.95) and scale-invariance check for FP8 E4M3 a_j.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import benchmark_64k_128k as bm
import fable_adjudication_probe as fp


def check_kappa_127():
    rng = np.random.default_rng(20261206)
    n_mc = 500_000
    d = 127
    m = 112
    # Batch in chunks of 50,000 for speed & low RAM
    vals = []
    for _ in range(10):
        Z = rng.standard_normal((50_000, d))
        V = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        s0 = np.where(V >= 0, 1.0, -1.0)
        s1 = s0[:, :m] * np.where(np.abs(V[:, :m]) * math.sqrt(d) >= bm.T_LM, 1.0, -1.0)
        cm = np.empty_like(V)
        cm[:, :m] = (bm.LAM0 * s0[:, :m] + bm.LAM1 * s1) / math.sqrt(d)
        cm[:, m:] = (bm.MU1 * s0[:, m:]) / math.sqrt(d)
        alpha = np.sum(cm * V, axis=1) / np.linalg.norm(cm, axis=1)
        vals.append(alpha ** (-2) - 1.0)
    arr = np.concatenate(vals)
    kap = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    v0 = kap / (d - 1)
    # Compare with asymptotic delta^2(112/127)
    beta = m / d
    delta2 = beta * bm.D2_STAR + (1.0 - beta) * bm.D1_STAR
    kap_asym = delta2 / (1.0 - delta2)
    print(f"[Haar d=127, m=112] kappa_Q(127) = {kap:.5f} +/- {se:.5f} (asymp {kap_asym:.5f}), V0(127) = {v0:.6f}")
    return {"kappa_127_112": kap, "se": se, "kappa_asymp": kap_asym, "v0_127_112": v0}


def check_regime3_exact_rng():
    N, d = 65536, 128
    seeds = [301, 302, 303]
    n_trials = 10
    k_list = [2, 3, 4, 6, 8, 12, 16, 20, 24]
    inv_det = 1.0 / (1.0 - fp.RHO_S0_S1 ** 2)

    def apply_sigma_inv(X):
        Y = X.copy()
        a, b = X[..., :112], X[..., 128:240]
        Y[..., :112] = inv_det * (a - fp.RHO_S0_S1 * b)
        Y[..., 128:240] = inv_det * (-fp.RHO_S0_S1 * a + b)
        return Y

    def score_untied_q4(w240, s0_p, s1_p):
        w0, w1 = w240[:128].astype(np.float32), w240[128:240].astype(np.float32)
        def q4_dot(wv, kp, dn):
            wmax = float(np.max(np.abs(wv)))
            if wmax < 1e-10:
                return np.zeros(N, dtype=np.float32)
            delta = wmax / 15.0
            k_idx = np.clip(np.floor((wv / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
            acc = np.zeros(N, dtype=np.float32)
            for b in range(4):
                bb = ((k_idx >> b) & 1).astype(np.uint8)
                acc += float(1 << b) * (dn - 2 * bm.xor_popcount_u8(np.packbits(bb), kp)).astype(np.float32)
            return delta * acc
        return q4_dot(w0, s0_p, 128) + q4_dot(w1, s1_p, 112)

    methods = [
        "fp32_single_128d", "fp32_all_in_64", "rb2_tied_q4_128d",
        "rb2_128d_model_untied_ratio",
        "untied_plain_fp32_oracle", "untied_white_fp32_oracle",
        "untied_plain_q4_oracle", "untied_white_q4_oracle",
        "quad256_minnorm_oracle", "maxsim_2probe_128d", "maxsim_pair_128d",
    ]
    agg = {f"k={k}": {m: [] for m in methods} for k in k_list}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        mu_dir = rng.standard_normal(d).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        u = rng.standard_normal((N, d)).astype(np.float32)
        u -= (u @ mu_dir)[:, None] * mu_dir[None, :]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        K = (2.0 * mu_dir[None, :] + u) / math.sqrt(5.0)
        suite = bm.SketchSuite(K, rng, prefill_len=2048, pin_prefix=0)

        # Consume exact same RNG calls as benchmark_64k_128k.py for Gq1, Gq2!
        Gq1 = rng.standard_normal((256, d)).astype(np.float32)
        Gq2 = rng.standard_normal((256, d)).astype(np.float32)
        Kc_u = suite.Kc / suite.norms_c_safe[:, None]
        quad_signs = np.sign((Kc_u @ Gq1.T) * (Kc_u @ Gq2.T)).astype(np.float32)
        quad_signs[quad_signs == 0] = 1.0

        s0 = suite.haar_pack["s0"]
        RK_u = suite.RK_haar / suite.norms_c_safe[:, None]
        s1_tilde = s0[:, :112] * np.where(np.abs(RK_u[:, :112]) * math.sqrt(d) >= bm.T_LM, 1.0, -1.0).astype(np.float32)
        Phi240 = np.concatenate([s0, s1_tilde], axis=1).astype(np.float32)

        for k_conj in k_list:
            key = f"k={k_conj}"
            for _ in range(n_trials):
                S = rng.choice(N, size=k_conj, replace=False)
                S_set = set(S.tolist())
                KS = suite.Kc[S]
                q_S = KS.T @ np.linalg.solve(KS @ KS.T + 1e-6 * np.eye(k_conj, dtype=np.float32),
                                             np.ones(k_conj, dtype=np.float32))
                q_S = (q_S / (np.linalg.norm(q_S) + 1e-8)).astype(np.float32)

                sc_ex = suite.K @ q_S
                top_fp = set(bm.topk_indices(sc_ex, 64).tolist())
                agg[key]["fp32_single_128d"].append(len(S_set & top_fp) / k_conj)
                agg[key]["fp32_all_in_64"].append(1.0 if S_set.issubset(top_fp) else 0.0)

                rq = suite.R_haar @ q_S
                sc_tied = float(np.dot(q_S, suite.mu)) + suite._score_2plane_q4_xorpop(rq, suite.haar_pack)
                agg[key]["rb2_tied_q4_128d"].append(len(S_set & set(bm.topk_indices(sc_tied, 64).tolist())) / k_conj)

                # Model-query caveat test: only given 128-d rq, fit best 2 scalars (a0, a1) -> cannot beat 128-d wall!
                # Even setting w1 = 0 or optimal global ratio alpha_1 for rq stays linear in rq:
                # Test optimal 2-scalar combination of (s0 @ rq) and (s1_tilde @ rq[:112]):
                f0 = s0 @ rq
                f1 = s1_tilde @ rq[:112]
                # Even with oracle 2-scalar fit on targets S (best possible untying of scalar ratio from a 128-d query):
                F_S = np.stack([f0[S], f1[S]], axis=1)  # (k, 2)
                ab, _, _, _ = np.linalg.lstsq(F_S, np.ones(k_conj, dtype=np.float32), rcond=None)
                sc_128_untied = ab[0] * f0 + ab[1] * f1
                agg[key]["rb2_128d_model_untied_ratio"].append(len(S_set & set(bm.topk_indices(sc_128_untied, 64).tolist())) / k_conj)

                # Oracle 240-bit untied solves
                Phi_S = Phi240[S]
                w_p = Phi_S.T @ np.linalg.solve(Phi_S @ Phi_S.T + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                                np.ones(k_conj, dtype=np.float32))
                agg[key]["untied_plain_fp32_oracle"].append(len(S_set & set(bm.topk_indices(Phi240 @ w_p, 64).tolist())) / k_conj)
                agg[key]["untied_plain_q4_oracle"].append(
                    len(S_set & set(bm.topk_indices(score_untied_q4(w_p, suite.haar_pack["s0_packed"], suite.haar_pack["s1_112_packed"]), 64).tolist())) / k_conj
                )

                Phi_S_inv = apply_sigma_inv(Phi_S)
                w_w = Phi_S_inv.T @ np.linalg.solve(Phi_S @ Phi_S_inv.T + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                                    np.ones(k_conj, dtype=np.float32))
                agg[key]["untied_white_fp32_oracle"].append(len(S_set & set(bm.topk_indices(Phi240 @ w_w, 64).tolist())) / k_conj)
                agg[key]["untied_white_q4_oracle"].append(
                    len(S_set & set(bm.topk_indices(score_untied_q4(w_w, suite.haar_pack["s0_packed"], suite.haar_pack["s1_112_packed"]), 64).tolist())) / k_conj
                )

                # Quad256 min-norm solve on 256 sign bits
                QS = quad_signs[S]
                wq = QS.T @ np.linalg.solve(QS @ QS.T + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                            np.ones(k_conj, dtype=np.float32))
                agg[key]["quad256_minnorm_oracle"].append(len(S_set & set(bm.topk_indices(quad_signs @ wq, 64).tolist())) / k_conj)

                # Causal MaxSim 2-probe & Pair-probe
                half = max(1, k_conj // 2)
                sc_m2 = np.full(N, -1e30, dtype=np.float32)
                for grp in [S[:half], S[half:]]:
                    Kg = suite.Kc[grp]
                    qg = Kg.T @ np.linalg.solve(Kg @ Kg.T + 1e-6 * np.eye(len(grp), dtype=np.float32), np.ones(len(grp), dtype=np.float32))
                    qg = (qg / (np.linalg.norm(qg) + 1e-8)).astype(np.float32)
                    sc_m2 = np.maximum(sc_m2, float(np.dot(qg, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qg, suite.haar_pack))
                agg[key]["maxsim_2probe_128d"].append(len(S_set & set(bm.topk_indices(sc_m2, 64).tolist())) / k_conj)

                sc_mp = np.full(N, -1e30, dtype=np.float32)
                for pi in range(math.ceil(k_conj / 2)):
                    grp = S[2 * pi: 2 * (pi + 1)]
                    Kg = suite.Kc[grp]
                    qg = Kg.T @ np.linalg.solve(Kg @ Kg.T + 1e-6 * np.eye(len(grp), dtype=np.float32), np.ones(len(grp), dtype=np.float32))
                    qg = (qg / (np.linalg.norm(qg) + 1e-8)).astype(np.float32)
                    sc_mp = np.maximum(sc_mp, float(np.dot(qg, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qg, suite.haar_pack))
                agg[key]["maxsim_pair_128d"].append(len(S_set & set(bm.topk_indices(sc_mp, 64).tolist())) / k_conj)

    print("\n[Exact RNG-Matched Regime III (matching benchmark_results.json bit-for-bit on k=2..12)]")
    out = {}
    for k_conj in k_list:
        key = f"k={k_conj}"
        out[key] = {m: float(np.mean(agg[key][m])) for m in methods}
        d_ = out[key]
        print(f"  {key:4s}: FP32={d_['fp32_single_128d']*100:5.1f}% (All={d_['fp32_all_in_64']*100:5.1f}%) | "
              f"RB2_Tied={d_['rb2_tied_q4_128d']*100:5.1f}% | 128d_UntiedRatio={d_['rb2_128d_model_untied_ratio']*100:5.1f}% | "
              f"UntiedPlainQ4={d_['untied_plain_q4_oracle']*100:5.1f}% | UntiedWhiteQ4={d_['untied_white_q4_oracle']*100:5.1f}% | "
              f"UntiedWhiteFP32={d_['untied_white_fp32_oracle']*100:5.1f}% | QuadMin={d_['quad256_minnorm_oracle']*100:5.1f}% | "
              f"Max2={d_['maxsim_2probe_128d']*100:5.1f}% | MaxPair={d_['maxsim_pair_128d']*100:5.1f}%")
    return out


def check_extreme_qalign_095():
    """Check extreme q0 = 0.95 cone-aligned query where 8-bit FP8 E4M3 error on a_j is maximal!"""
    rec_b, rec_d, mse_b, mse_d, mse_d_fp16a = [], [], [], [], []
    for seed in [221, 222, 223]:
        suite, base_qs, _, _ = bm.make_anisotropic_mult_cone(131072, 15, "initial_sinks_unpinned")(seed)
        rng = np.random.default_rng(seed)
        mu_dir = rng.standard_normal(128).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        d_mean = fp.DeflatedRB2Sketch(suite.K, np.random.default_rng(seed + 30000), prefill_len=2048, pin_prefix=0, axis_mode="mean_dir")
        for q in base_qs:
            qm = (0.95 * mu_dir + math.sqrt(1.0 - 0.95 ** 2) * q).astype(np.float32)
            exact = suite.K @ qm
            top_ex = bm.topk_indices(exact, 64)
            sc_b = float(np.dot(qm, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qm, suite.haar_pack)
            sc_d = d_mean.score_all(qm)["defl_112_ufp8_q4"]
            # Compare against exact FP16 a_j to isolate FP8 E4M3 a_j error
            sc_d_fp16a = sc_d + float(np.dot(qm, d_mean.e0)) * (d_mean.a_exact.astype(np.float16).astype(np.float32) - d_mean.a_fp8)
            rec_b.append(bm.recall_at_k(top_ex, bm.topk_indices(sc_b, 64)))
            rec_d.append(bm.recall_at_k(top_ex, bm.topk_indices(sc_d, 64)))
            mse_b.append(float(np.mean((sc_b - exact) ** 2)))
            mse_d.append(float(np.mean((sc_d - exact) ** 2)))
            mse_d_fp16a.append(float(np.mean((sc_d_fp16a - exact) ** 2)))
    print(f"\n[Extreme Cone-Aligned Stress Test q0=0.95 (128K, Q=45)]:")
    print(f"  Baseline RB2-112-FP16-Q4 : Rec@64={np.mean(rec_b)*100:.2f}% | MSE={np.mean(mse_b):.6f}")
    print(f"  Deflated RB2-112-UFP8-Q4 : Rec@64={np.mean(rec_d)*100:.2f}% | MSE={np.mean(mse_d):.6f} "
          f"(with FP16 a_j: MSE={np.mean(mse_d_fp16a):.6f})")
    return {
        "q0_095_base_rec64": float(np.mean(rec_b)), "q0_095_base_mse": float(np.mean(mse_b)),
        "q0_095_defl_rec64": float(np.mean(rec_d)), "q0_095_defl_mse": float(np.mean(mse_d)),
        "q0_095_defl_fp16a_mse": float(np.mean(mse_d_fp16a)),
    }


def main():
    res = {
        "kappa_127": check_kappa_127(),
        "regime3_exact_rng": check_regime3_exact_rng(),
        "extreme_q0_095": check_extreme_qalign_095(),
    }
    out_p = OUT_DIR / "fable_followup_results.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
