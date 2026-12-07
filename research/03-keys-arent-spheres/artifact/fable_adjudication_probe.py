#!/usr/bin/env python3
"""
Falsifiable Adjudication Probe for Fable Max's Cross-Model Review of Problem 4.

Tests ALL claims rigorously and causally on exact Problem 4 setups:
  1) Test 1A (Diagnosis): Exact II-B 128K per-query anatomy — needle radius r_star of
     RB2 misses vs hits, GW misses vs hits, Haar vs FWHT gap, and centered axis-energy fraction.
  2) Test 1B (Rank-1 Cone Deflation at EXACT <= 32.0 B/key):
     Literal bit-packed causal Rank-1 Cone Deflation (127 sign + 112 mag + 8-bit a_j + 8-bit w
     = 255 bits <= 32 B/key, plus 127+104+FP16_w+FP8_a = 255 bits) evaluated on:
       - II-B 128K unpinned & pinned (Fable's test: MSE <= 0.00035, Needle@64 >= 95%)
       - II-A 128K multiplicative cone + random sinks
       - Regime I 128K isotropic (regression check)
       - II-C 128K cone-aligned query stress test (q_0 = 0.60, testing 8-bit a_j error)
  3) Test 2 (Untied Plane-1 Query Weights on EXISTING 32 B RB2 cache, 0 extra KV bytes):
     Regime III LIMIT at N=65536, d=128 for k in {6, 8, 12, 16, 20, 24}, comparing:
       - FP32 128-d single-vector linear query
       - Tied RB2 Q4 (128-d query)
       - Untied RB2 240-bit oracle (plain min-norm, analytically whitened min-norm, and
         literal 16-popcount Q4 bit-plane kernel with two independent 4-bit query plane sets)
       - QuadTS 256-bit (original unwhitened sum vs min-norm solve over 256 sign bits)
       - Causal Multi-Query MaxSim (2-probe and ceil(k/2)-probe)
"""
import json
import math
import time
from pathlib import Path
import numpy as np

# Reuse exact generators & helpers from benchmark_64k_128k.py
import sys
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import benchmark_64k_128k as bm

# Exact correlation Cov(s0_r, s1_tilde_r) = E[sgn(|Z| - t*)] = 2*P(|Z| >= t*) - 1
RHO_S0_S1 = 2.0 * (math.erfc(bm.T_LM / math.sqrt(2.0))) - 1.0  # -0.347409...


def quantize_fp8_e4m3_signed(x: np.ndarray) -> np.ndarray:
    """
    Literal IEEE/OCP FP8 E4M3FN encoder/decoder (1 sign + 4 exp bias 7 + 3 mantissa).
    Finite max = 448.0, min normal = 2^-6 = 0.015625, min subnormal = 2^-9 = 0.001953125.
    Returns exact float32 value representable in 8 bits (256 levels).
    """
    x = np.asarray(x, dtype=np.float32)
    sgn = np.where(x < 0, -1.0, 1.0).astype(np.float32)
    ax = np.abs(x)
    ax = np.minimum(ax, 448.0)

    out = np.zeros_like(ax, dtype=np.float32)
    # Subnormal region: ax < 2^-6 -> step 2^-9
    sub = ax < (2.0 ** -6)
    if np.any(sub):
        q_sub = np.round(ax[sub] * (2.0 ** 9)).clip(0, 8)
        out[sub] = q_sub * (2.0 ** -9)
    # Normal region: ax >= 2^-6
    norm = ~sub
    if np.any(norm):
        v = ax[norm]
        exp = np.floor(np.log2(v)).astype(np.int32)
        exp = np.clip(exp, -6, 8)
        mant = np.round((v / (2.0 ** exp) - 1.0) * 8.0)
        # Carry when mant == 8
        carry = mant >= 8.0
        mant[carry] = 0.0
        exp[carry] += 1
        val = (1.0 + mant / 8.0) * (2.0 ** exp)
        val = np.minimum(val, 448.0)
        out[norm] = val
    return sgn * out


def quantize_ufp8_e4m4(x: np.ndarray) -> np.ndarray:
    """
    Literal unsigned FP8 E4M4 (4 exp bias 7 + 4 mantissa, 0 sign bit since w_tilde >= 0).
    Finite max = 2^8 * (1 + 15/16) = 496.0, min normal = 2^-6, min subnormal = 2^-10.
    Max relative error in normal band = 2^-5 = 3.125% (rms ~1.1%).
    """
    ax = np.clip(np.asarray(x, dtype=np.float32), 0.0, 496.0)
    out = np.zeros_like(ax, dtype=np.float32)
    sub = ax < (2.0 ** -6)
    if np.any(sub):
        q_sub = np.round(ax[sub] * (2.0 ** 10)).clip(0, 16)
        out[sub] = q_sub * (2.0 ** -10)
    norm = ~sub
    if np.any(norm):
        v = ax[norm]
        exp = np.clip(np.floor(np.log2(v)).astype(np.int32), -6, 8)
        mant = np.round((v / (2.0 ** exp) - 1.0) * 16.0)
        carry = mant >= 16.0
        mant[carry] = 0.0
        exp[carry] += 1
        val = (1.0 + mant / 16.0) * (2.0 ** exp)
        out[norm] = np.minimum(val, 496.0)
    out[x < 1e-6] = 0.0
    return out


def make_householder_basis(e0: np.ndarray) -> np.ndarray:
    """
    Construct an explicit orthonormal basis P (d-1, d) for e0^perp via Householder reflection
    mapping e0 -> +/- e_first, so P @ e0 = 0 and P @ P.T = I_{d-1}.
    """
    d = len(e0)
    e0 = e0.astype(np.float64)
    e0 /= np.linalg.norm(e0)
    target = np.zeros(d, dtype=np.float64)
    target[0] = -1.0 if e0[0] >= 0 else 1.0
    v = e0 - target
    v /= np.linalg.norm(v)
    H = np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v)
    # Row 0 of H is +/- e0; rows 1..d-1 span e0^perp orthonormally
    P = H[1:, :].astype(np.float32)
    return P


class DeflatedRB2Sketch:
    """
    Causal Rank-1 Cone Deflation at EXACT <= 32.0 B/key (255 bits used):
      k_j = mu_prefill + a_j * e0 + k_perp_j
    where:
      - e0 is learned CAUSALLY from prefill K[pin_prefix:prefill_len]
        ('mean_dir': mu_prefill / ||mu_prefill||_2, 0 extra metadata bytes;
         'top1_pca': top-1 right singular vector of Kc[pin_prefix:prefill_len], 256 B/head FP16)
      - a_j = <k_tilde_j, e0> stored in 8-bit signed FP8 E4M3 (exact 1 byte)
      - k_perp_j in R^{127} rotated by Exact Haar R_127 in O(127) (combined into one 127x128
        orthogonal map R_eff = R_127 @ P, 32 KB FP16 in L1 — ZERO extra rotation cost!)
      - Encodes 127 sign bits + m magnitude bits + w_tilde scale:
          * Mode 'defl_112_log8': 127 + 112 + 8 (Log8 w) + 8 (FP8 a) = 255 bits (EXACT 32.0 B/key)
          * Mode 'defl_112_ufp8': 127 + 112 + 8 (UFP8 E4M4 w) + 8 (FP8 a) = 255 bits (EXACT 32.0 B/key)
          * Mode 'defl_104_fp16': 127 + 104 + 16 (FP16 w) + 8 (FP8 a) = 255 bits (EXACT 32.0 B/key)
    """

    def __init__(self, K: np.ndarray, rng: np.random.Generator, prefill_len: int = 2048,
                 pin_prefix: int = 0, axis_mode: str = "mean_dir"):
        self.N, self.d = K.shape
        assert self.d == 128
        self.K = K.astype(np.float32)
        self.pin_prefix = pin_prefix

        # Causal frozen prefill mean (FP16)
        mu_raw = self.K[pin_prefix:prefill_len].mean(axis=0)
        self.mu = mu_raw.astype(np.float16).astype(np.float32)
        Kc = self.K - self.mu[None, :]

        # Causal Rank-1 axis e0
        if axis_mode == "mean_dir":
            nrm = float(np.linalg.norm(self.mu))
            if nrm > 1e-6:
                e0 = (self.mu / nrm).astype(np.float32)
            else:
                e0 = np.zeros(self.d, dtype=np.float32); e0[0] = 1.0
        elif axis_mode == "top1_pca":
            Kp = Kc[pin_prefix:prefill_len].astype(np.float64)
            # Power iteration (or economy SVD on 2048x128, fast < 2ms)
            _, _, Vt = np.linalg.svd(Kp, full_matrices=False)
            e0 = Vt[0].astype(np.float32)
            e0 /= np.linalg.norm(e0)
        else:
            raise ValueError(axis_mode)
        self.e0 = e0.astype(np.float16).astype(np.float32)
        self.e0 /= np.linalg.norm(self.e0)

        # Orthogonal split: a_j = <Kc, e0>, Kc_perp in R^{127}
        a_exact = Kc @ self.e0
        self.a_fp8 = quantize_fp8_e4m3_signed(a_exact)
        self.a_exact = a_exact

        P = make_householder_basis(self.e0)          # (127, 128)
        R127 = bm.sample_haar_orthogonal(127, rng)   # (127, 127)
        # Single fused 127x128 orthogonal matrix (same 32 KB SRAM as 128x128!)
        self.R_eff = (R127 @ P).astype(np.float32)   # (127, 128), R_eff @ e0 = 0, R_eff @ R_eff.T = I_127

        RK = Kc @ self.R_eff.T                       # (N, 127)
        self.norms_perp = np.linalg.norm(RK, axis=1).astype(np.float32)
        norms_safe = np.maximum(self.norms_perp, 1e-8)
        RK_u = RK / norms_safe[:, None]

        # 127 sign bits (pad dim 127 with 0 in bit-packing so uint8 arrays are 16 bytes)
        s0 = np.where(RK >= 0, 1.0, -1.0).astype(np.float32)       # (N, 127)
        s0_pad = np.zeros((self.N, 128), dtype=np.float32)
        s0_pad[:, :127] = s0
        self.s0_packed = bm.pack_signs_u8(s0_pad)                   # (N, 16)

        mag_bit = np.where(np.abs(RK_u) * math.sqrt(127.0) >= bm.T_LM, 1.0, -1.0).astype(np.float32)
        s1_tilde = s0 * mag_bit
        self.s1_112_packed = bm.pack_signs_u8(s1_tilde[:, :112])    # (N, 14)
        self.s1_104_packed = bm.pack_signs_u8(s1_tilde[:, :104])    # (N, 13)

        self.packs = {}
        for name, m, w_mode in [
            ("defl_112_log8", 112, "log8"),
            ("defl_112_ufp8", 112, "ufp8"),
            ("defl_104_fp16", 104, "fp16"),
        ]:
            cm = np.empty_like(RK_u)
            cm[:, :m] = (bm.LAM0 * s0[:, :m] + bm.LAM1 * s1_tilde[:, :m]) / math.sqrt(127.0)
            cm[:, m:] = (bm.MU1 * s0[:, m:]) / math.sqrt(127.0)
            denom = np.sum(cm * RK, axis=1)
            w_exact = np.where(
                (self.norms_perp > 1e-6) & (denom > 1e-6),
                (self.norms_perp ** 2) / np.maximum(denom, 1e-8),
                0.0,
            )
            if w_mode == "log8":
                wq = bm.quantize_log8_causal(w_exact)
            elif w_mode == "ufp8":
                wq = quantize_ufp8_e4m4(w_exact)
            else:
                wq = bm.quantize_fp16(w_exact)
            self.packs[name] = {"m": m, "c": cm, "w": wq, "s1_packed": self.s1_112_packed if m == 112 else self.s1_104_packed}

    def _score_q4_xorpop(self, rq: np.ndarray, pack: dict) -> np.ndarray:
        """Literal uint8 bit-packed XOR+popcount over 127 sign bits + m mag bits (EXACT 16 uint64 popcounts)."""
        m = pack["m"]
        q_tilde = np.empty(127, dtype=np.float32)
        q_tilde[:m] = bm.LAM0 * rq[:m]
        q_tilde[m:] = bm.MU1 * rq[m:]
        qmax = float(np.max(np.abs(q_tilde)))
        if qmax < 1e-8:
            return np.zeros(self.N, dtype=np.float32)
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((q_tilde / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        acc0 = np.zeros(self.N, dtype=np.float32)
        acc1 = np.zeros(self.N, dtype=np.float32)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(np.uint8)
            # Pad dim 127 with 0; since key bit 127 is also 0, XOR bit 127 = 0 -> popcount is exact on 127 bits!
            bit_b_pad = np.zeros(128, dtype=np.uint8)
            bit_b_pad[:127] = bit_b
            dot0 = (127 - 2 * bm.xor_popcount_u8(np.packbits(bit_b_pad), self.s0_packed)).astype(np.float32)
            dot1 = (m - 2 * bm.xor_popcount_u8(np.packbits(bit_b[:m]), pack["s1_packed"])).astype(np.float32)
            wt = float(1 << b)
            acc0 += wt * dot0
            acc1 += wt * dot1
        return pack["w"] * ((delta / math.sqrt(127.0)) * (acc0 + (bm.LAM1 / bm.LAM0) * acc1))

    def score_all(self, q: np.ndarray) -> dict:
        q = q.astype(np.float32)
        q_mu = float(np.dot(q, self.mu))
        q0 = float(np.dot(q, self.e0))
        rq = self.R_eff @ q  # (127,)
        base = q_mu + q0 * self.a_fp8
        out = {}
        for name, pack in self.packs.items():
            out[name + "_fp32q"] = base + pack["w"] * (pack["c"] @ rq)
            out[name + "_q4"] = base + self._score_q4_xorpop(rq, pack)
        if self.pin_prefix > 0:
            K_pin_fp16 = self.K[:self.pin_prefix].astype(np.float16).astype(np.float32)
            q_fp16 = q.astype(np.float16).astype(np.float32)
            fp16_pin = K_pin_fp16 @ q_fp16
            for k in out:
                out[k][:self.pin_prefix] = fp16_pin
        return out


def run_test1_diagnosis_and_deflation():
    print("=" * 80)
    print("TEST 1A: PER-QUERY ANATOMY OF II-B 128K NEEDLE DROPS (EXACT SEEDS 221-223)")
    print("=" * 80)

    diag_rows = []
    axis_energy_fracs = []
    mean_kc2_list = []
    mean_kperp2_list = []

    for seed in [221, 222, 223]:
        # Replicate make_anisotropic_mult_cone(131072, 15, 'initial_sinks_unpinned') EXACTLY
        # while retaining radii, mu_dir for diagnostic inspection!
        rng = np.random.default_rng(seed)
        N, d, kappa = 131072, 128, 3.0
        mu_dir = rng.standard_normal(d).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        U4 = rng.standard_normal((4, d)).astype(np.float32)
        for r in range(4):
            U4[r] -= np.dot(U4[r], mu_dir) * mu_dir
            for prev in range(r):
                U4[r] -= np.dot(U4[r], U4[prev]) * U4[prev]
            U4[r] /= np.linalg.norm(U4[r])
        ch_scale = np.ones(d, dtype=np.float32); ch_scale[:32] = 3.0
        ch_scale /= math.sqrt(float(np.mean(ch_scale ** 2)))
        bg = rng.standard_normal((N, d)).astype(np.float32) * ch_scale[None, :]
        bg -= (bg @ mu_dir)[:, None] * mu_dir[None, :]
        bg -= (bg @ U4.T) @ U4
        bg /= np.linalg.norm(bg, axis=1, keepdims=True)
        lr = rng.standard_normal((N, 4)).astype(np.float32)
        lr /= np.linalg.norm(lr, axis=1, keepdims=True)
        u = math.sqrt(0.65) * bg + math.sqrt(0.35) * (lr @ U4)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        radii = np.exp(rng.normal(0.0, 0.55, size=N)).astype(np.float32)
        radii[:16] = np.exp(rng.normal(0.0, 0.20, size=16)).astype(np.float32) * 8.0
        K = radii[:, None] * ((kappa * mu_dir[None, :] + u) / math.sqrt(kappa ** 2 + 1.0))

        sketch_rng = np.random.default_rng(seed + 10000)
        suite = bm.SketchSuite(K, sketch_rng, prefill_len=2048, pin_prefix=0)

        # Energy decomposition on non-sink keys (16..N)
        kc_ns = suite.Kc[16:]
        e_axis = float(np.mean((kc_ns @ mu_dir) ** 2))
        e_tot = float(np.mean(np.sum(kc_ns ** 2, axis=1)))
        e_perp = e_tot - e_axis
        axis_energy_fracs.append(e_axis / e_tot)
        mean_kc2_list.append(e_tot)
        mean_kperp2_list.append(e_perp)

        p75, p95 = float(np.percentile(radii[16:], 75)), float(np.percentile(radii[16:], 95))
        cand_needles = np.where((np.arange(N) >= 16) & (radii >= p75) & (radii <= p95))[0]
        q_rng = np.random.default_rng(seed + 20000)
        for qi in range(15):
            star = int(q_rng.choice(cand_needles))
            b_star = bg[star]
            w = q_rng.standard_normal(d).astype(np.float32)
            w -= np.dot(w, mu_dir) * mu_dir
            w -= (w @ U4.T) @ U4
            w -= np.dot(w, b_star) * b_star
            w /= np.linalg.norm(w)
            q = (0.85 * b_star + math.sqrt(1 - 0.85 ** 2) * w).astype(np.float32)
            sc = suite.score_all(q)
            top_ex = bm.topk_indices(sc["exact"], 64)
            top_rh = bm.topk_indices(sc["rabitq_2plane_q4_haar_32B"], 64)
            top_rf = bm.topk_indices(sc["rabitq_2plane_q4_fwht_32B"], 64)
            top_gw = bm.topk_indices(sc["gw_fwht_centered_32B"], 64)
            kc_star_norm = float(suite.norms_c[star])
            cos_c_star = float(sc["exact"][star] / max(kc_star_norm, 1e-8))
            diag_rows.append({
                "seed": seed, "qi": qi, "star": star,
                "r_star": float(radii[star]),
                "kc_norm_star": kc_star_norm,
                "cos_centered_star": cos_c_star,
                "exact_star": float(sc["exact"][star]),
                "exact_cut64": float(sc["exact"][top_ex[-1]]),
                "rb2h_star": float(sc["rabitq_2plane_q4_haar_32B"][star]),
                "rb2h_cut64": float(sc["rabitq_2plane_q4_haar_32B"][top_rh[-1]]),
                "rb2f_star": float(sc["rabitq_2plane_q4_fwht_32B"][star]),
                "rb2f_cut64": float(sc["rabitq_2plane_q4_fwht_32B"][top_rf[-1]]),
                "hit_fp32": int(star in top_ex),
                "hit_rb2_haar": int(star in top_rh),
                "hit_rb2_fwht": int(star in top_rf),
                "hit_gw_cent": int(star in top_gw),
            })

    print(f"Centered energy along mu_dir: {np.mean(axis_energy_fracs)*100:.2f}% "
          f"(mean ||k_tilde||^2 = {np.mean(mean_kc2_list):.4f}, mean ||k_perp||^2 = {np.mean(mean_kperp2_list):.4f}, "
          f"ratio = {np.mean(mean_kc2_list)/np.mean(mean_kperp2_list):.3f}x)")
    print(f"Exact cut64 mean = {np.mean([r['exact_cut64'] for r in diag_rows]):.4f}; "
          f"RB2-Haar cut64 mean = {np.mean([r['rb2h_cut64'] for r in diag_rows]):.4f}; "
          f"RB2-FWHT cut64 mean = {np.mean([r['rb2f_cut64'] for r in diag_rows]):.4f}")

    for label, key in [("RB2-Haar", "hit_rb2_haar"), ("RB2-FWHT", "hit_rb2_fwht"), ("GW-Centered", "hit_gw_cent")]:
        hits = [r for r in diag_rows if r[key] == 1]
        misses = [r for r in diag_rows if r[key] == 0]
        r_hit = [r["r_star"] for r in hits]
        r_mis = [r["r_star"] for r in misses]
        cos_mis = [r["cos_centered_star"] for r in misses]
        print(f"  {label:12s}: Hit {len(hits)}/45 ({len(hits)/45*100:.1f}%) | "
              f"Misses (n={len(misses)}): r_star = {[round(v, 3) for v in sorted(r_mis)]} "
              f"(mean={np.mean(r_mis) if r_mis else float('nan'):.3f}, "
              f"cos_c={[round(v, 3) for v in cos_mis]}) | "
              f"Hits r_star mean={np.mean(r_hit):.3f} [min={min(r_hit):.3f}, max={max(r_hit):.3f}]")

    # Inspect the exact Haar vs FWHT discrepancies
    diff_rows = [r for r in diag_rows if r["hit_rb2_haar"] != r["hit_rb2_fwht"]]
    print(f"  Haar vs FWHT disagreements (n={len(diff_rows)}):")
    for r in diff_rows:
        print(f"    seed={r['seed']} q={r['qi']:2d} r*={r['r_star']:.3f} exact*={r['exact_star']:.3f} "
              f"H_hit={r['hit_rb2_haar']} ({r['rb2h_star']:.3f} vs cut {r['rb2h_cut64']:.3f}) | "
              f"F_hit={r['hit_rb2_fwht']} ({r['rb2f_star']:.3f} vs cut {r['rb2f_cut64']:.3f})")

    # Now evaluate Rank-1 Cone Deflation across II-B (unpinned & pinned), II-A, Regime I, and II-C (cone-aligned)
    print("\n" + "=" * 80)
    print("TEST 1B: CAUSAL RANK-1 CONE DEFLATION AT EXACT 32.0 B/KEY (255 BITS)")
    print("=" * 80)

    def build_II_C_cone_aligned(N: int, n_q: int, q0_align: float = 0.60):
        """Stress test: same II-B 128K multiplicative cone cache, but queries have LARGE q0 = 0.60 along mu_dir!"""
        def build(seed: int):
            base_suite, base_qs, base_needles, info = bm.make_anisotropic_mult_cone(N, n_q, "initial_sinks_unpinned")(seed)
            # Re-extract mu_dir causally via exact generator seed
            rng = np.random.default_rng(seed)
            mu_dir = rng.standard_normal(128).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
            qs = []
            for q in base_qs:
                # Mix q0_align along mu_dir + sqrt(1 - q0_align^2) along original semantic query q (which is perp to mu_dir)
                qm = (q0_align * mu_dir + math.sqrt(1.0 - q0_align ** 2) * q).astype(np.float32)
                qs.append(qm)
            info["regime"] = f"cone_aligned_q0_{q0_align}"
            return base_suite, qs, base_needles, info
        return build

    regimes = [
        ("II-B_unpinned_128k", bm.make_anisotropic_mult_cone(131072, 15, "initial_sinks_unpinned"), [221, 222, 223], 0.10),
        ("II-B_pinned_128k",   bm.make_anisotropic_mult_cone(131072, 15, "initial_sinks_pinned"),   [221, 222, 223], 0.10),
        ("II-A_multcone_128k", bm.make_anisotropic_mult_cone(131072, 15, "random_sinks"),           [211, 212, 213], 0.10),
        ("Regime_I_iso_128k",  bm.make_isotropic(131072, 15),                                       [111, 112, 113], 0.05),
        ("II-C_qalign06_128k", build_II_C_cone_aligned(131072, 15, 0.60),                           [221, 222, 223], 0.10),
    ]

    defl_methods = [
        "baseline_rb2_112_haar_fp32q",
        "baseline_rb2_112_haar_q4",
        "baseline_rb2_120_log8_fp32q",
        "mean_defl_112_log8_fp32q",
        "mean_defl_112_log8_q4",
        "mean_defl_112_ufp8_fp32q",
        "mean_defl_112_ufp8_q4",
        "mean_defl_104_fp16_q4",
        "pca_defl_112_ufp8_q4",
    ]
    all_defl_res = {}

    for rname, build_fn, seeds, temp in regimes:
        rec = {m: [] for m in defl_methods}
        mass = {m: [] for m in defl_methods}
        nhit = {m: [] for m in defl_methods}
        mse = {m: [] for m in defl_methods}
        fp32_hit = []
        defl_cuts = []
        base_cuts = []

        for seed in seeds:
            suite, queries, needles, info = build_fn(seed)
            pin_prefix = suite.pin_prefix
            sl = slice(pin_prefix, suite.N)

            # Build causal deflated sketches with independent deterministic RNG
            d_mean = DeflatedRB2Sketch(suite.K, np.random.default_rng(seed + 30000), prefill_len=2048,
                                       pin_prefix=pin_prefix, axis_mode="mean_dir")
            d_pca = DeflatedRB2Sketch(suite.K, np.random.default_rng(seed + 40000), prefill_len=2048,
                                      pin_prefix=pin_prefix, axis_mode="top1_pca")

            for q, star in zip(queries, needles):
                sc_base = suite.score_all(q)
                sc_dm = d_mean.score_all(q)
                sc_dp = d_pca.score_all(q)
                exact = sc_base["exact"]
                true_top = bm.topk_indices(exact, 64)
                fp32_hit.append(1.0 if star in true_top else 0.0)

                scores_map = {
                    "baseline_rb2_112_haar_fp32q": sc_base["rabitq_2plane_112_haar_32B"],
                    "baseline_rb2_112_haar_q4":    sc_base["rabitq_2plane_q4_haar_32B"],
                    "baseline_rb2_120_log8_fp32q": sc_base["rabitq_2plane_120_log8_haar_32B"],
                    "mean_defl_112_log8_fp32q":    sc_dm["defl_112_log8_fp32q"],
                    "mean_defl_112_log8_q4":       sc_dm["defl_112_log8_q4"],
                    "mean_defl_112_ufp8_fp32q":    sc_dm["defl_112_ufp8_fp32q"],
                    "mean_defl_112_ufp8_q4":       sc_dm["defl_112_ufp8_q4"],
                    "mean_defl_104_fp16_q4":       sc_dm["defl_104_fp16_q4"],
                    "pca_defl_112_ufp8_q4":        sc_dp["defl_112_ufp8_q4"],
                }
                for m, sc in scores_map.items():
                    pt = bm.topk_indices(sc, 64)
                    rec[m].append(bm.recall_at_k(true_top, pt))
                    mass[m].append(bm.attn_mass_ratio(exact, true_top, pt, temp=temp))
                    nhit[m].append(1.0 if star in pt else 0.0)
                    mse[m].append(float(np.mean((sc[sl] - exact[sl]) ** 2)))
                    if m == "baseline_rb2_112_haar_q4":
                        base_cuts.append(float(sc[pt[-1]]))
                    elif m == "mean_defl_112_ufp8_q4":
                        defl_cuts.append(float(sc[pt[-1]]))

        print(f"\n--- {rname} (N=131072, Q=45, FP32 Needle@64={np.mean(fp32_hit)*100:.1f}%, "
              f"cut64 base={np.mean(base_cuts):.3f} -> defl={np.mean(defl_cuts):.3f}) ---")
        r_out = {"fp32_needle_top64_hit": float(np.mean(fp32_hit)), "methods": {}}
        for m in defl_methods:
            rc = float(np.mean(rec[m]))
            rc_se = float(np.std(rec[m], ddof=1) / math.sqrt(len(rec[m])))
            am = float(np.mean(mass[m]))
            nh = float(np.mean(nhit[m]))
            ms = float(np.mean(mse[m]))
            r_out["methods"][m] = {"rec64": rc, "rec64_se": rc_se, "mass64": am, "needle64": nh, "mse": ms}
            print(f"  {m:28s}: Rec@64={rc*100:5.2f}+/-{rc_se*100:4.2f}% | "
                  f"Mass@64={am*100:5.1f}% | Needle@64={nh*100:5.1f}% | MSE={ms:.6f}")
        all_defl_res[rname] = r_out

    return {"diag_summary": {
        "axis_energy_frac": float(np.mean(axis_energy_fracs)),
        "mean_kc2": float(np.mean(mean_kc2_list)),
        "mean_kperp2": float(np.mean(mean_kperp2_list)),
        "diag_rows": diag_rows,
    }, "deflation": all_defl_res}


def run_test2_untied_limit():
    print("\n" + "=" * 80)
    print("TEST 2: UNTIED PLANE-1 QUERY WEIGHTS ON EXISTING 32 B RB2 CACHE (REGIME III LIMIT)")
    print("=" * 80)
    print(f"Analytical Cov(s0_r, s1_tilde_r) = {RHO_S0_S1:.6f}")

    N, d = 65536, 128
    seeds = [301, 302, 303]
    n_trials_per_seed = 10
    k_list = [6, 8, 12, 16, 20, 24]

    # Exact analytical inverse covariance Sigma^{-1} on the 240 stored bits [s0 (128), s1_tilde (112)]:
    # For r < 112: 2x2 block [[1, rho], [rho, 1]]^{-1} = (1 / (1 - rho^2)) [[1, -rho], [-rho, 1]]
    # For 112 <= r < 128: identity 1.
    inv_det = 1.0 / (1.0 - RHO_S0_S1 ** 2)

    def apply_sigma_inv(X: np.ndarray) -> np.ndarray:
        """Apply exact 240x240 Sigma^{-1} to rows of X (..., 240)."""
        Y = X.copy()
        a = X[..., :112]
        b = X[..., 128:240]
        Y[..., :112] = inv_det * (a - RHO_S0_S1 * b)
        Y[..., 128:240] = inv_det * (-RHO_S0_S1 * a + b)
        return Y

    def score_untied_q4_xorpop(w240: np.ndarray, s0_packed: np.ndarray, s1_112_packed: np.ndarray) -> np.ndarray:
        """
        Literal 16-popcount Metal kernel execution with TWO independent 4-bit offset-binary
        query plane arrays: q0[4] (128 dims) and q1[4] (112 dims).
        Uses the EXACT existing 32 B RB2 cache (0 extra KV bytes, same 16 uint64 popcounts!).
        """
        w0 = w240[:128].astype(np.float32)
        w1 = w240[128:240].astype(np.float32)
        N_loc = s0_packed.shape[0]

        def q4_dot(w_vec, k_packed, dim_n):
            wmax = float(np.max(np.abs(w_vec)))
            if wmax < 1e-10:
                return np.zeros(N_loc, dtype=np.float32)
            delta = wmax / 15.0
            k_idx = np.clip(np.floor((w_vec / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
            acc = np.zeros(N_loc, dtype=np.float32)
            for b in range(4):
                bit_b = ((k_idx >> b) & 1).astype(np.uint8)
                dot = (dim_n - 2 * bm.xor_popcount_u8(np.packbits(bit_b), k_packed)).astype(np.float32)
                acc += float(1 << b) * dot
            return delta * acc

        return q4_dot(w0, s0_packed, 128) + q4_dot(w1, s1_112_packed, 112)

    methods = [
        "fp32_single_128d",
        "rb2_tied_q4_128d",
        "rb2_untied_plain_fp32_oracle",
        "rb2_untied_white_fp32_oracle",
        "rb2_untied_plain_q4_xorpop_oracle",
        "rb2_untied_white_q4_xorpop_oracle",
        "quad256_sum_old",
        "quad256_minnorm_bits_oracle",
        "maxsim_2probe_128d_causal",
        "maxsim_pair_128d_causal",
    ]
    agg = {f"k={k}": {m: [] for m in methods} for k in k_list}
    all_in_64 = {f"k={k}": {m: [] for m in ["fp32_single_128d", "rb2_untied_plain_fp32_oracle",
                                             "rb2_untied_white_q4_xorpop_oracle", "quad256_minnorm_bits_oracle"]}
                 for k in k_list}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        mu_dir = rng.standard_normal(d).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        u = rng.standard_normal((N, d)).astype(np.float32)
        u -= (u @ mu_dir)[:, None] * mu_dir[None, :]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        K = (2.0 * mu_dir[None, :] + u) / math.sqrt(5.0)
        suite = bm.SketchSuite(K, rng, prefill_len=2048, pin_prefix=0)

        # Extract the EXACT 240 stored bits from existing RB2-112-FP16 Haar cache
        s0 = suite.haar_pack["s0"]  # (N, 128) in {-1, +1}
        RK = suite.RK_haar
        RK_u = RK / suite.norms_c_safe[:, None]
        s1_tilde = s0[:, :112] * np.where(np.abs(RK_u[:, :112]) * math.sqrt(d) >= bm.T_LM, 1.0, -1.0).astype(np.float32)
        Phi240 = np.concatenate([s0, s1_tilde], axis=1).astype(np.float32)  # (N, 240)

        # Sanity verify exact empirical correlation on cache
        if seed == seeds[0]:
            emp_rho = float(np.mean(s0[:, :112] * s1_tilde))
            print(f"  Seed {seed} empirical mean(s0 * s1_tilde) = {emp_rho:.6f} (theory {RHO_S0_S1:.6f})")

        # QuadTS 256-bit sign codes
        Gq1 = rng.standard_normal((256, d)).astype(np.float32)
        Gq2 = rng.standard_normal((256, d)).astype(np.float32)
        Kc_u = suite.Kc / suite.norms_c_safe[:, None]
        quad_signs = np.sign((Kc_u @ Gq1.T) * (Kc_u @ Gq2.T)).astype(np.float32)
        quad_signs[quad_signs == 0] = 1.0

        for k_conj in k_list:
            key = f"k={k_conj}"
            for _ in range(n_trials_per_seed):
                S = rng.choice(N, size=k_conj, replace=False)
                S_set = set(S.tolist())

                # 1) Single 128-d linear query (min-norm solve in R^128)
                KS = suite.Kc[S]
                q_S = KS.T @ np.linalg.solve(KS @ KS.T + 1e-6 * np.eye(k_conj, dtype=np.float32),
                                             np.ones(k_conj, dtype=np.float32))
                q_S = (q_S / (np.linalg.norm(q_S) + 1e-8)).astype(np.float32)

                sc_exact = suite.K @ q_S
                top_fp32 = set(bm.topk_indices(sc_exact, 64).tolist())
                agg[key]["fp32_single_128d"].append(len(S_set & top_fp32) / k_conj)
                all_in_64[key]["fp32_single_128d"].append(1.0 if S_set.issubset(top_fp32) else 0.0)

                sc_rb2_tied = float(np.dot(q_S, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ q_S, suite.haar_pack)
                agg[key]["rb2_tied_q4_128d"].append(len(S_set & set(bm.topk_indices(sc_rb2_tied, 64).tolist())) / k_conj)

                # 2) Untied 240-bit oracle (plain min-norm solve on Phi240[S])
                Phi_S = Phi240[S]  # (k, 240)
                w_plain = Phi_S.T @ np.linalg.solve(Phi_S @ Phi_S.T + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                                    np.ones(k_conj, dtype=np.float32))
                top_up = set(bm.topk_indices(Phi240 @ w_plain, 64).tolist())
                agg[key]["rb2_untied_plain_fp32_oracle"].append(len(S_set & top_up) / k_conj)
                all_in_64[key]["rb2_untied_plain_fp32_oracle"].append(1.0 if S_set.issubset(top_up) else 0.0)

                sc_up_q4 = score_untied_q4_xorpop(w_plain, suite.haar_pack["s0_packed"], suite.haar_pack["s1_112_packed"])
                agg[key]["rb2_untied_plain_q4_xorpop_oracle"].append(len(S_set & set(bm.topk_indices(sc_up_q4, 64).tolist())) / k_conj)

                # 3) Untied 240-bit oracle (analytically Sigma^{-1}-whitened min-norm solve!)
                Phi_S_inv = apply_sigma_inv(Phi_S)  # (k, 240)
                G_wh = Phi_S @ Phi_S_inv.T
                w_white = Phi_S_inv.T @ np.linalg.solve(G_wh + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                                        np.ones(k_conj, dtype=np.float32))
                top_uw = set(bm.topk_indices(Phi240 @ w_white, 64).tolist())
                agg[key]["rb2_untied_white_fp32_oracle"].append(len(S_set & top_uw) / k_conj)

                sc_uw_q4 = score_untied_q4_xorpop(w_white, suite.haar_pack["s0_packed"], suite.haar_pack["s1_112_packed"])
                top_uw_q4 = set(bm.topk_indices(sc_uw_q4, 64).tolist())
                agg[key]["rb2_untied_white_q4_xorpop_oracle"].append(len(S_set & top_uw_q4) / k_conj)
                all_in_64[key]["rb2_untied_white_q4_xorpop_oracle"].append(1.0 if S_set.issubset(top_uw_q4) else 0.0)

                # 4) Quad256: old sum vs min-norm solve on the 256 stored sign bits
                KS_u = Kc_u[S]
                q_quad_old = np.sum((KS_u @ Gq1.T) * (KS_u @ Gq2.T), axis=0)
                agg[key]["quad256_sum_old"].append(len(S_set & set(bm.topk_indices(quad_signs @ q_quad_old, 64).tolist())) / k_conj)

                QS_bits = quad_signs[S]  # (k, 256)
                w_qbits = QS_bits.T @ np.linalg.solve(QS_bits @ QS_bits.T + 1e-4 * np.eye(k_conj, dtype=np.float32),
                                                      np.ones(k_conj, dtype=np.float32))
                top_qb = set(bm.topk_indices(quad_signs @ w_qbits, 64).tolist())
                agg[key]["quad256_minnorm_bits_oracle"].append(len(S_set & top_qb) / k_conj)
                all_in_64[key]["quad256_minnorm_bits_oracle"].append(1.0 if S_set.issubset(top_qb) else 0.0)

                # 5) Causal Multi-Query MaxSim (2-probe and ceil(k/2)-probe) on 128-d queries
                half = max(1, k_conj // 2)
                sc_m2 = np.full(N, -1e30, dtype=np.float32)
                for grp in [S[:half], S[half:]]:
                    Kg = suite.Kc[grp]
                    qg = Kg.T @ np.linalg.solve(Kg @ Kg.T + 1e-6 * np.eye(len(grp), dtype=np.float32),
                                                np.ones(len(grp), dtype=np.float32))
                    qg = (qg / (np.linalg.norm(qg) + 1e-8)).astype(np.float32)
                    sp = float(np.dot(qg, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qg, suite.haar_pack)
                    sc_m2 = np.maximum(sc_m2, sp)
                agg[key]["maxsim_2probe_128d_causal"].append(len(S_set & set(bm.topk_indices(sc_m2, 64).tolist())) / k_conj)

                n_p = math.ceil(k_conj / 2)
                sc_mp = np.full(N, -1e30, dtype=np.float32)
                for pi in range(n_p):
                    grp = S[2 * pi: 2 * (pi + 1)]
                    Kg = suite.Kc[grp]
                    qg = Kg.T @ np.linalg.solve(Kg @ Kg.T + 1e-6 * np.eye(len(grp), dtype=np.float32),
                                                np.ones(len(grp), dtype=np.float32))
                    qg = (qg / (np.linalg.norm(qg) + 1e-8)).astype(np.float32)
                    sp = float(np.dot(qg, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qg, suite.haar_pack)
                    sc_mp = np.maximum(sc_mp, sp)
                agg[key]["maxsim_pair_128d_causal"].append(len(S_set & set(bm.topk_indices(sc_mp, 64).tolist())) / k_conj)

    res = {}
    for k_conj in k_list:
        key = f"k={k_conj}"
        res[key] = {m: float(np.mean(agg[key][m])) for m in methods}
        res[key]["all_in_64"] = {m: float(np.mean(all_in_64[key][m])) for m in all_in_64[key]}
        d_ = res[key]
        print(f"  {key:4s}: FP32={d_['fp32_single_128d']*100:5.1f}% | RB2_Tied={d_['rb2_tied_q4_128d']*100:5.1f}% | "
              f"UntiedPlainFP32={d_['rb2_untied_plain_fp32_oracle']*100:5.1f}% | "
              f"UntiedWhiteFP32={d_['rb2_untied_white_fp32_oracle']*100:5.1f}% | "
              f"UntiedPlainQ4={d_['rb2_untied_plain_q4_xorpop_oracle']*100:5.1f}% | "
              f"UntiedWhiteQ4={d_['rb2_untied_white_q4_xorpop_oracle']*100:5.1f}% | "
              f"Quad256MinNorm={d_['quad256_minnorm_bits_oracle']*100:5.1f}% | "
              f"Max2={d_['maxsim_2probe_128d_causal']*100:5.1f}% | MaxPair={d_['maxsim_pair_128d_causal']*100:5.1f}%")
    return res


def main():
    t0 = time.time()
    out = {
        "test1": run_test1_diagnosis_and_deflation(),
        "test2": run_test2_untied_limit(),
    }
    out["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = OUT_DIR / "fable_adjudication_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nCompleted Fable adjudication probe in {out['elapsed_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
