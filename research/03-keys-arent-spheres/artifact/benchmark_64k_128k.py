#!/usr/bin/env python3
"""
Upgraded Executable 64K-128K Verification Probe for Problem 4.
Fixes all methodological gaps identified in Phase 5 audit:
  - Benchmarks BOTH Exact Haar O(128) rotation (satisfying Theorem 3 exactly!) AND 2-pass Randomized FWHT.
  - Uses causal prefill-only mean centering (frozen from first 2,048 tokens) and causal fixed-range Log8 scale.
  - Regime II-A: True Theorem 1 multiplicative cone (kappa=3.0) + genuine 35%-energy Rank-4 drift
    + 3x RoPE channel skew + heavy log-normal norms + 0.1% attention sinks.
  - Regime II-B: Same anisotropic LLM cache WITH StreamingLLM initial-sink FP16 pinning (tokens 0..15).
  - Benchmarks RB1-FP16-Q4 (18 B/key pure XOR+popcount) alongside RB2-112-FP16-Q4 (32 B/key).
  - Regime III LIMIT Multi-Constraint: Causal single-pass register fmax(q_mu + q_scale * w * dot)
    with ZERO non-causal full-cache z-scoring, plus full 256-bit QuadTS on unit keys.
  - Multi-seed averaging (3 independent sketch seeds) with explicit standard errors.
"""
import json
import math
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Exact 2-bit Gaussian Lloyd-Max constants (verified to 1e-16 stationarity in symbolic_verify.py)
A_LM = 0.4527800346
B_LM = 1.5104176085
T_LM = 0.9815988216
LAM0 = 0.5 * (B_LM + A_LM)       # 0.9815988216
LAM1 = 0.5 * (B_LM - A_LM)       # 0.5288187869
MU1 = math.sqrt(2.0 / math.pi)   # 0.7978845608
D1_STAR = 1.0 - 2.0 / math.pi    # 0.3633802276
D2_STAR = 0.1174818478           # exact 2-bit Gaussian Lloyd-Max MSE

# Exact finite-d=128 Haar kappa_Q(128) (500k-draw MC in symbolic_verify.py)
KAPPA_128_RB1 = 0.56715
KAPPA_128_112 = 0.17139
KAPPA_128_120 = 0.15061


def sample_haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random orthogonal matrix in O(d) via Mezzadri QR correction."""
    Z = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(Z)
    diag = np.sign(np.diag(R))
    diag[diag == 0] = 1.0
    return (Q * diag[None, :]).astype(np.float32)


def fwht_rows(X: np.ndarray) -> np.ndarray:
    h = X.astype(np.float32, copy=True)
    n = h.shape[-1]
    step = 1
    while step < n:
        h = h.reshape(-1, n // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = np.concatenate([a + b, a - b], axis=2).reshape(X.shape)
        step *= 2
    h *= (1.0 / math.sqrt(n))
    return h


def rand_fwht_rows(X: np.ndarray, signs_list) -> np.ndarray:
    Y = X.astype(np.float32, copy=False)
    for s in signs_list:
        Y = fwht_rows(Y * s)
    return Y


def pack_signs_u8(signs_pm1: np.ndarray) -> np.ndarray:
    return np.packbits((signs_pm1 > 0).astype(np.uint8), axis=1)


def xor_popcount_u8(q_packed: np.ndarray, k_packed: np.ndarray) -> np.ndarray:
    return POPCOUNT_LUT[np.bitwise_xor(k_packed, q_packed[None, :])].sum(axis=1, dtype=np.int32)


def quantize_fp16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 65504.0).astype(np.float16).astype(np.float32)


def quantize_log8_causal(x: np.ndarray, lo: float = 0.05, hi: float = 100.0) -> np.ndarray:
    """Causal fixed-range 8-bit log-uniform scale (no future cache lookahead; ~1.5% max rel err)."""
    lmin, lmax = math.log(lo), math.log(hi)
    x_clamped = np.clip(x, lo, hi)
    q = np.round((np.log(x_clamped) - lmin) / (lmax - lmin) * 255.0).clip(0, 255)
    out = np.exp(lmin + (q / 255.0) * (lmax - lmin)).astype(np.float32)
    out[x < 1e-6] = 0.0
    return out


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    idx = np.argpartition(scores, -k)[-k:]
    return idx[np.argsort(scores[idx])[::-1]]


def recall_at_k(true_top: np.ndarray, pred_top: np.ndarray) -> float:
    return len(set(true_top.tolist()).intersection(pred_top.tolist())) / len(true_top)


def attn_mass_ratio(exact_scores: np.ndarray, true_top: np.ndarray, pred_top: np.ndarray, temp: float) -> float:
    """Fraction of exact top-64 softmax probability mass captured by pred_top at temperature `temp`."""
    scaled = (exact_scores - float(np.max(exact_scores))) / temp
    w = np.exp(np.clip(scaled, -60.0, 0.0))
    return float(np.sum(w[pred_top])) / max(float(np.sum(w[true_top])), 1e-12)


class SketchSuite:
    """Causal <= 32 B/key sketches on K (N, 128), with frozen prefill mean and optional FP16 sink pinning."""

    def __init__(self, K: np.ndarray, rng: np.random.Generator, prefill_len: int = 2048, pin_prefix: int = 0):
        self.N, self.d = K.shape
        assert self.d == 128
        self.K = K.astype(np.float32)
        self.pin_prefix = pin_prefix
        # Causal frozen prefill mean (FP16-quantized 256 B/head, excluding pinned sinks if any)
        mu_raw = self.K[pin_prefix:prefill_len].mean(axis=0)
        self.mu = mu_raw.astype(np.float16).astype(np.float32)
        self.Kc = self.K - self.mu[None, :]
        self.norms_c = np.linalg.norm(self.Kc, axis=1).astype(np.float32)
        self.norms_c_safe = np.maximum(self.norms_c, 1e-8)

        # 1) Naive GW 1-bit (D=256, uncentered, 32 B/key)
        self.G256 = rng.standard_normal((256, self.d)).astype(np.float32)
        self.gw_naive_bits = pack_signs_u8(self.K @ self.G256.T)

        # 2) FWHT-centered symmetric GW (D=256, 32 B/key, no norm)
        self.fwht_s1 = [rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.d) for _ in range(2)]
        self.fwht_s2 = [rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.d) for _ in range(2)]
        self.RK_fwht1 = rand_fwht_rows(self.Kc, self.fwht_s1)
        self.RK_fwht2 = rand_fwht_rows(self.Kc, self.fwht_s2)
        self.gw_fwht_bits = np.concatenate([pack_signs_u8(self.RK_fwht1), pack_signs_u8(self.RK_fwht2)], axis=1)

        # 3) Asymmetric Gaussian QJL (240b + FP16 norm = 32.0 B/key)
        self.G240 = rng.standard_normal((240, self.d)).astype(np.float32)
        self.qjl_signs = np.where((self.Kc @ self.G240.T) >= 0, 1.0, -1.0).astype(np.float32)
        self.qjl_norm_fp16 = quantize_fp16(self.norms_c)

        # 4) Exact Haar O(128) rotation (32 KB shared matrix — satisfies Theorem 3 EXACTLY!)
        self.R_haar = sample_haar_orthogonal(self.d, rng)
        self.RK_haar = self.Kc @ self.R_haar.T

        # Build Haar and FWHT RaBitQ variants (1-bit 18B, 2-plane 112+FP16 32B, 2-plane 120+Log8 32B)
        self.haar_pack = self._build_rot_family(self.RK_haar)
        self.fwht_pack = self._build_rot_family(self.RK_fwht1)

        # 5) Multi-subspace 2x64 Exact Haar RaBitQ (2 x (64 + 56 + Log8) = 32.0 B/key)
        self.R_sub1 = sample_haar_orthogonal(64, rng)
        self.R_sub2 = sample_haar_orthogonal(64, rng)
        self.sub1_c, self.sub1_w = self._build_subspace_2plane(self.Kc[:, :64], self.R_sub1, m=56)
        self.sub2_c, self.sub2_w = self._build_subspace_2plane(self.Kc[:, 64:], self.R_sub2, m=56)

    def _build_rot_family(self, RK: np.ndarray) -> dict:
        RK_u = RK / self.norms_c_safe[:, None]
        s0 = np.where(RK >= 0, 1.0, -1.0).astype(np.float32)
        # 1-bit RaBitQ (18.0 B/key)
        alpha1 = np.sum((s0 / math.sqrt(self.d)) * RK_u, axis=1).clip(1e-4, 1.0)
        w1_fp16 = quantize_fp16(np.where(self.norms_c > 1e-6, self.norms_c / alpha1, 0.0))

        # 2-plane bits
        mag_bit = np.where(np.abs(RK_u) * math.sqrt(self.d) >= T_LM, 1.0, -1.0).astype(np.float32)
        s1_tilde = s0 * mag_bit

        out = {
            "s0": s0,
            "s0_packed": pack_signs_u8(s0),
            "w1_fp16": w1_fp16,
            "s1_112_packed": pack_signs_u8(s1_tilde[:, :112]),
        }
        for m, key_c, key_w, mode in [
            (112, "c112", "w112_fp16", "fp16"),
            (120, "c120", "w120_log8", "log8"),
        ]:
            cm = np.empty_like(RK_u)
            cm[:, :m] = (LAM0 * s0[:, :m] + LAM1 * s1_tilde[:, :m]) / math.sqrt(self.d)
            cm[:, m:] = (MU1 * s0[:, m:]) / math.sqrt(self.d)
            denom = np.sum(cm * RK, axis=1)
            w_exact = np.where((self.norms_c > 1e-6) & (denom > 1e-6), (self.norms_c ** 2) / np.maximum(denom, 1e-8), 0.0)
            out[key_c] = cm
            out[key_w] = quantize_fp16(w_exact) if mode == "fp16" else quantize_log8_causal(w_exact)
        return out

    def _build_subspace_2plane(self, Ksub: np.ndarray, Rsub: np.ndarray, m: int):
        dsub = Ksub.shape[1]
        r_sub = np.linalg.norm(Ksub, axis=1).astype(np.float32)
        r_safe = np.maximum(r_sub, 1e-8)
        RK = Ksub @ Rsub.T
        RK_u = RK / r_safe[:, None]
        s0 = np.where(RK >= 0, 1.0, -1.0).astype(np.float32)
        s1 = s0 * np.where(np.abs(RK_u) * math.sqrt(dsub) >= T_LM, 1.0, -1.0).astype(np.float32)
        cm = np.empty_like(RK_u)
        cm[:, :m] = (LAM0 * s0[:, :m] + LAM1 * s1[:, :m]) / math.sqrt(dsub)
        cm[:, m:] = (MU1 * s0[:, m:]) / math.sqrt(dsub)
        denom = np.sum(cm * RK, axis=1)
        w_exact = np.where((r_sub > 1e-6) & (denom > 1e-6), (r_sub ** 2) / np.maximum(denom, 1e-8), 0.0)
        return cm, quantize_log8_causal(w_exact)

    def _score_1bit_q4_xorpop(self, rq: np.ndarray, pack: dict) -> np.ndarray:
        qmax = float(np.max(np.abs(rq)))
        if qmax < 1e-8:
            return np.zeros(self.N, dtype=np.float32)
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((rq / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        acc0 = np.zeros(self.N, dtype=np.float32)
        for b in range(4):
            q_pack = np.packbits(((k_idx >> b) & 1).astype(np.uint8))
            acc0 += float(1 << b) * (128 - 2 * xor_popcount_u8(q_pack, pack["s0_packed"])).astype(np.float32)
        return pack["w1_fp16"] * ((delta / math.sqrt(self.d)) * acc0)

    def _score_2plane_q4_xorpop(self, rq: np.ndarray, pack: dict) -> np.ndarray:
        q_tilde = np.empty(self.d, dtype=np.float32)
        q_tilde[:112] = LAM0 * rq[:112]
        q_tilde[112:] = MU1 * rq[112:]
        qmax = float(np.max(np.abs(q_tilde)))
        if qmax < 1e-8:
            return np.zeros(self.N, dtype=np.float32)
        delta = qmax / 15.0
        k_idx = np.clip(np.floor((q_tilde / delta + 15.0) * 0.5 + 0.5), 0, 15).astype(np.uint8)
        acc0 = np.zeros(self.N, dtype=np.float32)
        acc1 = np.zeros(self.N, dtype=np.float32)
        for b in range(4):
            bit_b = ((k_idx >> b) & 1).astype(np.uint8)
            dot0 = (128 - 2 * xor_popcount_u8(np.packbits(bit_b), pack["s0_packed"])).astype(np.float32)
            dot1 = (112 - 2 * xor_popcount_u8(np.packbits(bit_b[:112]), pack["s1_112_packed"])).astype(np.float32)
            wt = float(1 << b)
            acc0 += wt * dot0
            acc1 += wt * dot1
        return pack["w112_fp16"] * ((delta / math.sqrt(self.d)) * (acc0 + (LAM1 / LAM0) * acc1))

    def score_all(self, q: np.ndarray) -> dict:
        q = q.astype(np.float32)
        q_mu = float(np.dot(q, self.mu))
        exact = self.K @ q
        scores = {"exact": exact}

        hq_naive = pack_signs_u8((self.G256 @ q)[None, :])[0]
        scores["gw_naive_32B"] = (256 - xor_popcount_u8(hq_naive, self.gw_naive_bits)).astype(np.float32)

        rq_fwht1 = rand_fwht_rows(q[None, :], self.fwht_s1)[0]
        rq_fwht2 = rand_fwht_rows(q[None, :], self.fwht_s2)[0]
        hq_fwht = np.concatenate([pack_signs_u8(rq_fwht1[None, :])[0], pack_signs_u8(rq_fwht2[None, :])[0]])
        scores["gw_fwht_centered_32B"] = (256 - xor_popcount_u8(hq_fwht, self.gw_fwht_bits)).astype(np.float32)

        rq_haar = self.R_haar @ q
        gq = self.G240 @ q
        scores["qjl_asym_32B"] = q_mu + (math.sqrt(math.pi / 2.0) / 240.0) * self.qjl_norm_fp16 * (self.qjl_signs @ gq)
        scores["rabitq_1bit_haar_18B"] = q_mu + self.haar_pack["w1_fp16"] * ((self.haar_pack["s0"] @ rq_haar) / math.sqrt(self.d))
        scores["rabitq_1bit_q4_haar_18B"] = q_mu + self._score_1bit_q4_xorpop(rq_haar, self.haar_pack)
        scores["rabitq_2plane_112_haar_32B"] = q_mu + self.haar_pack["w112_fp16"] * (self.haar_pack["c112"] @ rq_haar)
        scores["rabitq_2plane_q4_haar_32B"] = q_mu + self._score_2plane_q4_xorpop(rq_haar, self.haar_pack)
        scores["rabitq_2plane_q4_fwht_32B"] = q_mu + self._score_2plane_q4_xorpop(rq_fwht1, self.fwht_pack)
        scores["rabitq_2plane_120_log8_haar_32B"] = q_mu + self.haar_pack["w120_log8"] * (self.haar_pack["c120"] @ rq_haar)
        scores["multi_subspace_2x64_haar_32B"] = (
            q_mu + self.sub1_w * (self.sub1_c @ (self.R_sub1 @ q[:64]))
                 + self.sub2_w * (self.sub2_c @ (self.R_sub2 @ q[64:]))
        )

        # If StreamingLLM initial prefix is pinned in FP16, overwrite pinned token scores with FP16-quantized dot products
        if self.pin_prefix > 0:
            K_pin_fp16 = self.K[:self.pin_prefix].astype(np.float16).astype(np.float32)
            q_fp16 = q.astype(np.float16).astype(np.float32)
            fp16_pin = K_pin_fp16 @ q_fp16
            for m, sc in scores.items():
                if not m.startswith("gw_") and m != "exact":
                    sc[:self.pin_prefix] = fp16_pin
        return scores


METHODS = [
    "gw_naive_32B", "gw_fwht_centered_32B", "qjl_asym_32B",
    "rabitq_1bit_haar_18B", "rabitq_1bit_q4_haar_18B",
    "rabitq_2plane_112_haar_32B", "rabitq_2plane_q4_haar_32B",
    "rabitq_2plane_q4_fwht_32B", "rabitq_2plane_120_log8_haar_32B",
    "multi_subspace_2x64_haar_32B",
]


def eval_multi_seed(build_fn, seeds, temp: float):
    """Run across multiple independent sketch seeds and aggregate mean +/- SE."""
    rec = {m: [] for m in METHODS}
    mass = {m: [] for m in METHODS}
    nhit = {m: [] for m in METHODS}
    mse = {m: [] for m in METHODS}
    th_mse = {m: [] for m in ["qjl_asym_32B", "rabitq_1bit_haar_18B", "rabitq_2plane_112_haar_32B", "rabitq_2plane_120_log8_haar_32B"]}
    fp32_hit = []
    meta = {}

    for seed in seeds:
        suite, queries, needles, info = build_fn(seed)
        meta = info
        d = suite.d
        # Exclude pinned prefix from MSE stats if pinning is active
        sl = slice(suite.pin_prefix, suite.N)
        mean_r2 = float(np.mean(suite.norms_c[sl] ** 2))
        for q, star in zip(queries, needles):
            sc = suite.score_all(q)
            true_top = topk_indices(sc["exact"], 64)
            fp32_hit.append(1.0 if star in true_top else 0.0)
            q2 = float(np.dot(q, q))
            c2_vec = ((suite.Kc[sl] @ q) / (suite.norms_c_safe[sl] * math.sqrt(q2) + 1e-12)) ** 2
            r2_vec = suite.norms_c[sl] ** 2
            th_mse["qjl_asym_32B"].append(float(np.mean((math.pi / 2.0 - c2_vec) * r2_vec)) / 240.0 * q2)
            th_mse["rabitq_1bit_haar_18B"].append(KAPPA_128_RB1 * float(np.mean((1.0 - c2_vec) * r2_vec)) / (d - 1) * q2)
            th_mse["rabitq_2plane_112_haar_32B"].append(KAPPA_128_112 * float(np.mean((1.0 - c2_vec) * r2_vec)) / (d - 1) * q2)
            th_mse["rabitq_2plane_120_log8_haar_32B"].append(KAPPA_128_120 * float(np.mean((1.0 - c2_vec) * r2_vec)) / (d - 1) * q2)
            for m in METHODS:
                pred_top = topk_indices(sc[m], 64)
                rec[m].append(recall_at_k(true_top, pred_top))
                mass[m].append(attn_mass_ratio(sc["exact"], true_top, pred_top, temp=temp))
                nhit[m].append(1.0 if star in pred_top else 0.0)
                if not m.startswith("gw_"):
                    mse[m].append(float(np.mean((sc[m][sl] - sc["exact"][sl]) ** 2)))

    n_tot = len(fp32_hit)
    def stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {"mean": float(np.mean(a)), "se": float(np.std(a, ddof=1) / math.sqrt(len(a)))}

    return {
        **meta,
        "n_seeds": len(seeds),
        "n_total_queries": n_tot,
        "temp": temp,
        "fp32_needle_top64_hit": float(np.mean(fp32_hit)),
        "recall_at_64": {m: stats(rec[m]) for m in METHODS},
        "attn_mass_ratio_at_64": {m: stats(mass[m]) for m in METHODS},
        "needle_top64_hit": {m: stats(nhit[m]) for m in METHODS},
        "score_mse": {m: float(np.mean(mse[m])) for m in METHODS if mse[m]},
        "theory_mse": {m: float(np.mean(v)) for m, v in th_mse.items()},
    }


def make_isotropic(N: int, n_q: int):
    def build(seed: int):
        rng = np.random.default_rng(seed)
        d = 128
        K = rng.standard_normal((N, d)).astype(np.float32)
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        suite = SketchSuite(K, rng, prefill_len=2048, pin_prefix=0)
        queries, needles = [], []
        for _ in range(n_q):
            star = int(rng.integers(0, N))
            ks = K[star]
            w = rng.standard_normal(d).astype(np.float32)
            w -= np.dot(w, ks) * ks
            w /= np.linalg.norm(w)
            queries.append((0.45 * ks + math.sqrt(1 - 0.45 ** 2) * w).astype(np.float32))
            needles.append(star)
        return suite, queries, needles, {"N": N, "regime": "isotropic"}
    return build


def make_anisotropic_mult_cone(N: int, n_q: int, mode: str = "random_sinks"):
    """
    True Theorem 1 multiplicative cone k_i = r_i * (kappa * mu + u_i) / sqrt(kappa^2 + 1),
    with genuine 35%-variance Rank-4 drift inside u_i, 3x RoPE channel skew, and log-normal radii.
    Modes:
      - 'random_sinks': 0.1% random-position sinks (3.5x), no pinning.
      - 'initial_sinks_unpinned': 16 initial attention sinks (8x norm at tokens 0..15), no pinning,
        with 100%-FP32-retrievable semantic needle (controlled A/B baseline).
      - 'initial_sinks_pinned': IDENTICAL cache & queries as 'initial_sinks_unpinned', with tokens 0..15 pinned in FP16.
    """
    def build(seed: int):
        rng = np.random.default_rng(seed)
        d = 128
        kappa = 3.0
        mu_dir = rng.standard_normal(d).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        U4 = rng.standard_normal((4, d)).astype(np.float32)
        for r in range(4):
            U4[r] -= np.dot(U4[r], mu_dir) * mu_dir
            for prev in range(r):
                U4[r] -= np.dot(U4[r], U4[prev]) * U4[prev]
            U4[r] /= np.linalg.norm(U4[r])

        ch_scale = np.ones(d, dtype=np.float32)
        ch_scale[:32] = 3.0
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
        if mode == "random_sinks":
            sink_idx = rng.choice(N, size=max(1, N // 1000), replace=False)
            radii[sink_idx] *= 3.5
            pin_prefix = 0
        else:
            radii[:16] = np.exp(rng.normal(0.0, 0.20, size=16)).astype(np.float32) * 8.0
            pin_prefix = 16 if mode == "initial_sinks_pinned" else 0

        K = radii[:, None] * ((kappa * mu_dir[None, :] + u) / math.sqrt(kappa ** 2 + 1.0))
        # Use same RNG state for sketch construction in A/B pinned vs unpinned
        sketch_rng = np.random.default_rng(seed + 10000)
        suite = SketchSuite(K, sketch_rng, prefill_len=2048, pin_prefix=pin_prefix)

        p75, p95 = float(np.percentile(radii[16:], 75)), float(np.percentile(radii[16:], 95))
        cand_needles = np.where((np.arange(N) >= 16) & (radii >= p75) & (radii <= p95))[0]
        q_rng = np.random.default_rng(seed + 20000)
        queries, needles = [], []
        for _ in range(n_q):
            star = int(q_rng.choice(cand_needles))
            if mode == "random_sinks":
                u_star = u[star]
                w = q_rng.standard_normal(d).astype(np.float32)
                w -= np.dot(w, mu_dir) * mu_dir
                w -= np.dot(w, u_star) * u_star
                w /= np.linalg.norm(w)
                u_q = 0.78 * u_star + math.sqrt(1 - 0.78 ** 2) * w
                q = (0.08 * mu_dir + math.sqrt(1 - 0.08 ** 2) * u_q).astype(np.float32)
            else:
                # Query targets semantic component bg[star] (orthogonal to mu & U4) so FP32 Needle@64 ~ 100%
                b_star = bg[star]
                w = q_rng.standard_normal(d).astype(np.float32)
                w -= np.dot(w, mu_dir) * mu_dir
                w -= (w @ U4.T) @ U4
                w -= np.dot(w, b_star) * b_star
                w /= np.linalg.norm(w)
                q = (0.85 * b_star + math.sqrt(1 - 0.85 ** 2) * w).astype(np.float32)
            queries.append(q)
            needles.append(star)
        return suite, queries, needles, {
            "N": N, "kappa": kappa, "rank4_energy_frac": 0.35, "pin_prefix": pin_prefix, "regime": mode,
        }
    return build


def run_regime_limit_causal(N: int, seeds, n_trials_per_seed: int):
    """
    Regime III LIMIT multi-constraint at N=64K, d=128 (multiplicative cone kappa=2.0, unit r_i=1):
    Uses CAUSAL single-pass register fmax(q_mu_p + q_scale_p * w * dot) with ZERO full-cache z-scoring,
    and full 256-bit QuadTS on unit residual keys!
    """
    d = 128
    k_list = [2, 3, 4, 6, 8, 12]
    agg = {f"k={k}": {m: [] for m in [
        "fp32_single_vec", "fp32_all_in_64", "gw_naive_32B",
        "rb2_q4_haar_32B", "rb2_q4_fwht_32B", "quad_ts_256b_32B",
        "maxsim_2probe_causal_32B", "maxsim_pair_causal_32B",
    ]} for k in k_list}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        mu_dir = rng.standard_normal(d).astype(np.float32); mu_dir /= np.linalg.norm(mu_dir)
        u = rng.standard_normal((N, d)).astype(np.float32)
        u -= (u @ mu_dir)[:, None] * mu_dir[None, :]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        K = (2.0 * mu_dir[None, :] + u) / math.sqrt(5.0)
        suite = SketchSuite(K, rng, prefill_len=2048, pin_prefix=0)

        # Full 256-bit Quadratic TensorSketch (exact 32.0 B/key on unit residual keys)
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
                KS = suite.Kc[S]
                q_S = KS.T @ np.linalg.solve(KS @ KS.T + 1e-6 * np.eye(k_conj, dtype=np.float32),
                                             np.ones(k_conj, dtype=np.float32))
                q_S = (q_S / (np.linalg.norm(q_S) + 1e-8)).astype(np.float32)

                sc = suite.score_all(q_S)
                top_fp32 = set(topk_indices(sc["exact"], 64).tolist())
                agg[key]["fp32_single_vec"].append(len(S_set & top_fp32) / k_conj)
                agg[key]["fp32_all_in_64"].append(1.0 if S_set.issubset(top_fp32) else 0.0)
                agg[key]["gw_naive_32B"].append(len(S_set & set(topk_indices(sc["gw_naive_32B"], 64).tolist())) / k_conj)
                agg[key]["rb2_q4_haar_32B"].append(len(S_set & set(topk_indices(sc["rabitq_2plane_q4_haar_32B"], 64).tolist())) / k_conj)
                agg[key]["rb2_q4_fwht_32B"].append(len(S_set & set(topk_indices(sc["rabitq_2plane_q4_fwht_32B"], 64).tolist())) / k_conj)

                # Full 256-bit QuadTS
                KS_u = Kc_u[S]
                q_quad = np.sum((KS_u @ Gq1.T) * (KS_u @ Gq2.T), axis=0)
                agg[key]["quad_ts_256b_32B"].append(len(S_set & set(topk_indices(quad_signs @ q_quad, 64).tolist())) / k_conj)

                # Causal single-pass register fmax (calibrated q_mu + q_scale * w * dot, ZERO z-scoring!)
                # 2 probes
                half = max(1, k_conj // 2)
                sc_m2 = np.full(N, -1e30, dtype=np.float32)
                for grp in [S[:half], S[half:]]:
                    if len(grp) == 0:
                        continue
                    Kg = suite.Kc[grp]
                    qg = Kg.T @ np.linalg.solve(Kg @ Kg.T + 1e-6 * np.eye(len(grp), dtype=np.float32),
                                                np.ones(len(grp), dtype=np.float32))
                    qg = (qg / (np.linalg.norm(qg) + 1e-8)).astype(np.float32)
                    sp = float(np.dot(qg, suite.mu)) + suite._score_2plane_q4_xorpop(suite.R_haar @ qg, suite.haar_pack)
                    sc_m2 = np.maximum(sc_m2, sp)
                agg[key]["maxsim_2probe_causal_32B"].append(len(S_set & set(topk_indices(sc_m2, 64).tolist())) / k_conj)

                # ceil(k/2) pair probes, causal single-pass register fmax (exact Metal shader formula!)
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
                agg[key]["maxsim_pair_causal_32B"].append(len(S_set & set(topk_indices(sc_mp, 64).tolist())) / k_conj)

    return {k: {m: float(np.mean(v)) for m, v in dvals.items()} for k, dvals in agg.items()}


def main():
    t0 = time.time()
    res = {
        "regime_I_64k": eval_multi_seed(make_isotropic(65536, 20), seeds=[101, 102, 103], temp=0.05),
        "regime_I_128k": eval_multi_seed(make_isotropic(131072, 15), seeds=[111, 112, 113], temp=0.05),
        "regime_IIA_mult_cone_64k": eval_multi_seed(make_anisotropic_mult_cone(65536, 20, "random_sinks"), seeds=[201, 202, 203], temp=0.10),
        "regime_IIA_mult_cone_128k": eval_multi_seed(make_anisotropic_mult_cone(131072, 15, "random_sinks"), seeds=[211, 212, 213], temp=0.10),
        "regime_IIB_unpinned_128k": eval_multi_seed(make_anisotropic_mult_cone(131072, 15, "initial_sinks_unpinned"), seeds=[221, 222, 223], temp=0.10),
        "regime_IIB_pinned_128k": eval_multi_seed(make_anisotropic_mult_cone(131072, 15, "initial_sinks_pinned"), seeds=[221, 222, 223], temp=0.10),
        "regime_III_limit_causal_64k": run_regime_limit_causal(65536, seeds=[301, 302, 303], n_trials_per_seed=10),
    }
    res["elapsed_seconds"] = round(time.time() - t0, 2)
    out = OUT_DIR / "benchmark_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Done in {res['elapsed_seconds']}s -> {out}\n")

    for rname in ["regime_I_64k", "regime_I_128k", "regime_IIA_mult_cone_64k",
                  "regime_IIA_mult_cone_128k", "regime_IIB_unpinned_128k", "regime_IIB_pinned_128k"]:
        r = res[rname]
        print(f"=== {rname} (N={r['N']}, Q={r['n_total_queries']} over {r['n_seeds']} seeds, "
              f"temp={r['temp']}, FP32 Needle@64={r['fp32_needle_top64_hit']*100:.1f}%) ===")
        for m in METHODS:
            rc = r["recall_at_64"][m]
            am = r["attn_mass_ratio_at_64"][m]
            nh = r["needle_top64_hit"][m]
            mse_v = r["score_mse"].get(m, float("nan"))
            th_v = r["theory_mse"].get(m, float("nan"))
            th_s = f" (th {th_v:.5f}, {mse_v/th_v:.2f}x)" if not math.isnan(th_v) else ""
            print(f"  {m:30s}: Rec@64={rc['mean']*100:5.2f}+/-{rc['se']*100:4.2f}% | "
                  f"Mass@64={am['mean']*100:5.1f}% | Needle@64={nh['mean']*100:5.1f}% | MSE={mse_v:.5f}{th_s}")

    print("\n=== regime_III_limit_causal_64k (N=65536, d=128, 3 seeds x 10 trials, CAUSAL register fmax) ===")
    for kname, dv in res["regime_III_limit_causal_64k"].items():
        print(f"  {kname:4s}: FP32={dv['fp32_single_vec']*100:5.1f}% (All64={dv['fp32_all_in_64']*100:5.1f}%) "
              f"| GW={dv['gw_naive_32B']*100:5.1f}% | RB2_Haar={dv['rb2_q4_haar_32B']*100:5.1f}% "
              f"| RB2_FWHT={dv['rb2_q4_fwht_32B']*100:5.1f}% | Quad256={dv['quad_ts_256b_32B']*100:5.1f}% "
              f"| Max2={dv['maxsim_2probe_causal_32B']*100:5.1f}% | MaxPair={dv['maxsim_pair_causal_32B']*100:5.1f}%")


if __name__ == "__main__":
    main()
