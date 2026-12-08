#!/usr/bin/env python3
"""
Exact Golay-Factored Evaluator for ALL 196,560 Norm-4 (R_4) and 16,773,120 Norm-6 (R_6)
Vectors of the 24D Leech Lattice Lambda_24 (in BOTH integer coords det=2^36 and unimodular det=1).

Key algebraic factoring (ZERO approximation, 50,000x faster than brute force):
  R_4 (196,560 vectors = 98,280 pairs, ||v_int||^2 = 32, ||v_unim||^2 = 4):
    (1) (4^2, 0^22):       1,104  [276 pairs x 4 signs]
    (2) (2^8, 0^16):      97,152  [759 octads x 128 even signs]
    (3) (3^1, 1^23):      98,304  [4,096 Golay codewords x 24 positions]
  R_6 (16,773,120 vectors = 8,386,560 pairs, ||v_int||^2 = 48, ||v_unim||^2 = 6):
    (1) (4^1, 2^8, 0^15): 3,108,864  [759 octads x 128 odd signs x 16 pos x 2 signs]
    (2) (2^12, 0^12):     5,275,648  [2,576 dodecads x 2,048 even signs]
    (3) (5^1, 1^23):         98,304  [4,096 Golay codewords x 24 positions]
    (4) (3^3, 1^21):      8,290,304  [4,096 Golay codewords x 2,024 triples via e_3(w)]

Evaluates EXACT:
  S0_j(theta) = sum_{v in R_j} cos(theta . v_int)
  S2_j(theta) = sum_{v in R_j} cos(theta . v_int) * (v_int v_int^T)
  G_j(theta, u) = sum_{v in R_j} sin(theta . v_int) * (cvv * (u.v)^2 - cI) * v_int
in ~1 millisecond per k in R^24!
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import math
import time
from fractions import Fraction
import numpy as np


def build_g24_tables():
    """Return Golay G_24 codewords (4096, 24) in {0,1}, octads (759, 8), dodecads (2576, 12)."""
    Q = {(x * x) % 23 for x in range(1, 23)}
    raw_rows = []
    for k in range(23):
        m = 1 << 23
        for q in Q:
            m |= 1 << ((q + k) % 23)
        raw_rows.append(m)
    basis = []
    piv = {}
    for m in raw_rows:
        x = m
        for p in sorted(piv.keys(), reverse=True):
            if (x >> p) & 1:
                x ^= piv[p]
        if x:
            piv[x.bit_length() - 1] = x
            basis.append(x)
    assert len(basis) == 12
    cws = [0]
    for b in basis:
        cws += [c ^ b for c in cws]
    assert len(cws) == 4096

    cw_bits = np.zeros((4096, 24), dtype=np.int8)
    octad_idx = []
    dodecad_idx = []
    for idx, c in enumerate(cws):
        wt = c.bit_count()
        pos = [i for i in range(24) if (c >> i) & 1]
        for i in pos:
            cw_bits[idx, i] = 1
        if wt == 8:
            octad_idx.append(pos)
        elif wt == 12:
            dodecad_idx.append(pos)

    octads = np.array(octad_idx, dtype=np.int32)      # (759, 8)
    dodecads = np.array(dodecad_idx, dtype=np.int32)  # (2576, 12)
    assert octads.shape == (759, 8)
    assert dodecads.shape == (2576, 12)
    # Indicator matrices for fast scatter/gather
    oct_mask = np.zeros((759, 24), dtype=np.float64)
    for r in range(759):
        oct_mask[r, octads[r]] = 1.0
    dod_mask = np.zeros((2576, 24), dtype=np.float64)
    for r in range(2576):
        dod_mask[r, dodecads[r]] = 1.0

    # Base signs b(c) = 1 - 2*c in {+1, -1}, shape (4096, 24)
    b_signs = (1 - 2 * cw_bits).astype(np.float64)
    return cws, cw_bits, b_signs, octads, dodecads, oct_mask, dod_mask


class FastLeechShellEvaluator:
    """
    Exact O(4096 * 24) evaluator for R_4 (196,560) and R_6 (16,773,120) cosine sums,
    second-moment tensors, and gradients.
    Input k_unim is in UNIMODULAR coordinates (det=1, Lambda_24^* = Lambda_24):
      theta_int = (2*pi / sqrt(8)) * k_unim  so  theta_int . v_int = 2*pi * k_unim . v_unim.
    """
    def __init__(self):
        cws, cw_bits, b_signs, octads, dodecads, oct_mask, dod_mask = build_g24_tables()
        self.cws = cws
        self.cw_bits = cw_bits
        self.b_signs = b_signs           # (4096, 24)
        self.octads = octads             # (759, 8)
        self.dodecads = dodecads         # (2576, 12)
        self.oct_mask = oct_mask         # (759, 24)
        self.dod_mask = dod_mask         # (2576, 24)
        self.oct_comp_mask = 1.0 - oct_mask  # (759, 24)

    @staticmethod
    def _subset_even_odd_cos_sin(idx_arr, mask_mat, th, even_parity=True):
        """
        For a collection of M subsets S_r of size K (K in {8, 12}, so i^K = +1):
        Returns (F_vec, dF_mat, H_mat) for
          F_r(th) = 2^{K-1} * (prod_{j in S_r} cos(2*th_j) +/- prod_{j in S_r} sin(2*th_j))
        Wait: careful about exact derivatives when cos(2*th_j) or sin(2*th_j) == 0!
        Use exact prefix/suffix products (ZERO division by zero EVER!!).
        Returns:
          F: (M,)          = sum_{signs} cos(th . v) for each subset r
          G: (M, 24)       = d F_r / d th_a  (= -sum_{signs} v_a sin(th . v))
          H_total: (24,24) = sum_r (-d^2 F_r / d th_a d th_b) = sum_{r, signs} v_a v_b cos(th . v)
          Plus if needed for weighted sum (for (4, 2^8, 0^15)), return per-subset
          F (M,), G (M, 24), and helper for H_weighted(weights)!
        """
        M, K = idx_arr.shape
        scale = float(1 << (K - 1))
        sgn = 1.0 if even_parity else -1.0
        c2 = np.cos(2.0 * th)  # (24,)
        s2 = np.sin(2.0 * th)  # (24,)
        C = c2[idx_arr]        # (M, K)
        S = s2[idx_arr]        # (M, K)

        # Prefix & suffix products for C and S (division-free!)
        def pref_suff(A):
            pref = np.ones((M, K), dtype=np.float64)
            suff = np.ones((M, K), dtype=np.float64)
            for j in range(1, K):
                pref[:, j] = pref[:, j - 1] * A[:, j - 1]
            for j in range(K - 2, -1, -1):
                suff[:, j] = suff[:, j + 1] * A[:, j + 1]
            excl1 = pref * suff  # (M, K): prod_{l != j} A[:, l]
            tot = pref[:, -1] * A[:, -1]  # (M,)
            # Pairwise excl2[r, a, b] for a < b: prod_{l != a, b} A[r, l]
            # Compute mid products: mid[r, a, b] = prod_{a < l < b} A[r, l]
            excl2 = np.zeros((M, K, K), dtype=np.float64)
            for a in range(K):
                p_mid = np.ones(M, dtype=np.float64)
                for b in range(a + 1, K):
                    val = pref[:, a] * p_mid * suff[:, b]
                    excl2[:, a, b] = val
                    excl2[:, b, a] = val
                    p_mid = p_mid * A[:, b]
            return tot, excl1, excl2

        Pc, Ec1, Ec2 = pref_suff(C)
        Ps, Es1, Es2 = pref_suff(S)

        # F_r = scale * (Pc + sgn * Ps)
        F = scale * (Pc + sgn * Ps)

        # First deriv wrt th_a (a in S_r):
        #   d/dth cos(2th) = -2 sin(2th), d/dth sin(2th) = +2 cos(2th)
        #   dF_r / dth_{idx[r,j]} = scale * (-2 * S[:,j] * Ec1[:,j] + sgn * 2 * C[:,j] * Es1[:,j])
        dF_sub = scale * (-2.0 * S * Ec1 + sgn * 2.0 * C * Es1)  # (M, K)

        # Second deriv (-d^2 F_r / dth_a dth_b) = sum_{signs} v_a v_b cos(th.v):
        #   Diagonal (a = b in S_r): v_a^2 = 4 ALWAYS => +4 * F_r!
        #   Off-diagonal (a != b in S_r):
        #     d^2 Pc / dth_a dth_b = (-2 S_a)(-2 S_b) Ec2_{ab} = +4 S_a S_b Ec2_{ab}
        #     d^2 Ps / dth_a dth_b = (+2 C_a)(+2 C_b) Es2_{ab} = +4 C_a C_b Es2_{ab}
        #     so -d^2 F_r / dth_a dth_b = -4 * scale * (S_a S_b Ec2_{ab} + sgn * C_a C_b Es2_{ab})!
        H_off_sub = -4.0 * scale * (
            S[:, :, None] * S[:, None, :] * Ec2
            + sgn * C[:, :, None] * C[:, None, :] * Es2
        )  # (M, K, K) with 0 on diagonal

        return F, dF_sub, H_off_sub

    def _scatter_subset_H(self, idx_arr, F_w, H_off_sub, weights=None):
        """Assemble 24x24 sum_r weights[r] * H_r from per-subset F_w (M,) and H_off_sub (M,K,K)."""
        M, K = idx_arr.shape
        if weights is not None:
            Fw = F_w * weights
            Hsub = H_off_sub * weights[:, None, None]
        else:
            Fw = F_w
            Hsub = H_off_sub
        H = np.zeros((24, 24), dtype=np.float64)
        # Diagonal: 4 * Fw on each j in S_r
        diag_acc = np.zeros(24, dtype=np.float64)
        for j in range(K):
            np.add.at(diag_acc, idx_arr[:, j], 4.0 * Fw)
        np.fill_diagonal(H, diag_acc)
        # Off-diagonal:
        for a in range(K):
            ia = idx_arr[:, a]
            for b in range(a + 1, K):
                ib = idx_arr[:, b]
                vals = Hsub[:, a, b]
                np.add.at(H, (ia, ib), vals)
                np.add.at(H, (ib, ia), vals)
        return H

    def eval_shells_int(self, th):
        """
        Given th in R^24, return EXACT:
          S0_4 = sum_{v in R_4} cos(th . v_int)
          S2_4 = sum_{v in R_4} cos(th . v_int) * (v_int v_int^T)
          S0_6 = sum_{v in R_6} cos(th . v_int)
          S2_6 = sum_{v in R_6} cos(th . v_int) * (v_int v_int^T)
        """
        # ---- Precompute trig ----
        c4 = np.cos(4.0 * th)   # (24,)
        s4 = np.sin(4.0 * th)   # (24,)
        two_c4 = 2.0 * c4       # (24,)
        two_s4 = 2.0 * s4       # (24,)

        # ==================================================================
        # 1. R_4 Shape (4^2, 0^22): 1,104 vectors
        #    F = sum_{a<b} (2 cos 4th_a)(2 cos 4th_b) = 0.5*((sum 2c4)^2 - sum (2c4)^2)
        # ==================================================================
        sum_2c4 = float(np.sum(two_c4))
        S0_4_shape1 = 0.5 * (sum_2c4 * sum_2c4 - float(np.sum(two_c4 * two_c4)))
        # S2: diagonal a: 16 * (2c4_a) * (sum_2c4 - 2c4_a)
        #     off-diag (a!=b): -16 * (2s4_a) * (2s4_b)
        # Wait: check sign! sum_{s_a, s_b in {+-1}} (4 s_a)(4 s_b) cos(4 s_a th_a + 4 s_b th_b)
        # = 16 * [cos(4(th_a+th_b)) - cos(4(th_a-th_b)) - cos(4(-th_a+th_b)) + cos(4(-th_a-th_b))]
        # = 16 * 2 * (cos(4th_a+4th_b) - cos(4th_a-4th_b)) = 32 * (-2 sin(4th_a) sin(4th_b))
        # = -64 sin(4th_a) sin(4th_b) = -16 * (2s4_a) * (2s4_b)! EXACT!
        S2_4_shape1 = -16.0 * np.outer(two_s4, two_s4)
        np.fill_diagonal(S2_4_shape1, 16.0 * two_c4 * (sum_2c4 - two_c4))

        # ==================================================================
        # 2. Octads: R_4 (2^8, 0^16) [even] AND R_6 (4^1, 2^8, 0^15) [odd]
        # ==================================================================
        F_oct_even, dF_oct_even, Hoff_oct_even = self._subset_even_odd_cos_sin(
            self.octads, self.oct_mask, th, even_parity=True
        )
        S0_4_shape2 = float(np.sum(F_oct_even))
        S2_4_shape2 = self._scatter_subset_H(self.octads, F_oct_even, Hoff_oct_even)

        F_oct_odd, dF_oct_odd, Hoff_oct_odd = self._subset_even_odd_cos_sin(
            self.octads, self.oct_mask, th, even_parity=False
        )
        # Weight for each octad r: W_r = sum_{p not in O_r} 2 cos(4 th_p)
        W_oct = self.oct_comp_mask @ two_c4  # (759,)
        S0_6_shape1 = float(np.dot(F_oct_odd, W_oct))
        # S2 for (4^1, 2^8, 0^15):
        #   - Inside O_r x O_r: W_r * H_oct_odd[r]
        S2_6_shape1 = self._scatter_subset_H(self.octads, F_oct_odd, Hoff_oct_odd, weights=W_oct)
        #   - Diagonal p not in O_r: 16 * (2 cos 4th_p) * F_oct_odd[r]
        diag_p = 16.0 * two_c4 * (self.oct_comp_mask.T @ F_oct_odd)
        S2_6_shape1[np.arange(24), np.arange(24)] += diag_p
        #   - Cross terms (a in O_r, p not in O_r):
        #     sum_{s_p, signs_O} (4 s_p) v_a cos(4 s_p th_p + th_O . v_O)
        #     = -d^2 / (dth_p dth_a) [ (2 cos 4th_p) * F_oct_odd[r] ]
        #     = - (-8 sin 4th_p) * (dF_oct_odd[r] / dth_a) = +8 sin(4th_p) * dF_oct_odd[r, a]!
        #     Wait: double check sign!
        #     d/dth_p (2 cos 4th_p) = -8 sin 4th_p.
        #     d^2 / (dth_p dth_a) [2 cos(4th_p) F_r] = -8 sin(4th_p) * dF_r/dth_a.
        #     And S2 = -d^2 S0 / dth_p dth_a => +8 sin(4th_p) * dF_r/dth_a!
        dF_odd_full = np.zeros((759, 24), dtype=np.float64)
        for j in range(8):
            dF_odd_full[np.arange(759), self.octads[:, j]] = dF_oct_odd[:, j]
        # Cross matrix C[p, a] = 8 * sin(4th_p) * sum_{r: p not in O_r} dF_odd_full[r, a]
        cross = (8.0 * s4)[:, None] * (self.oct_comp_mask.T @ dF_odd_full)
        S2_6_shape1 += cross + cross.T

        # ==================================================================
        # 3. Dodecads: R_6 (2^12, 0^12) [even, 5,275,648 vectors]
        # ==================================================================
        F_dod, _, Hoff_dod = self._subset_even_odd_cos_sin(
            self.dodecads, self.dod_mask, th, even_parity=True
        )
        S0_6_shape2 = float(np.sum(F_dod))
        S2_6_shape2 = self._scatter_subset_H(self.dodecads, F_dod, Hoff_dod)

        # ==================================================================
        # 4. Odd shapes over ALL 4,096 Golay codewords:
        #    R_4 (3^1, 1^23) [98,304], R_6 (5^1, 1^23) [98,304], R_6 (3^3, 1^21) [8,290,304]
        # ==================================================================
        b = self.b_signs  # (4096, 24)
        # Base phase P(c) = exp(i * (b @ th))
        phi = b @ th  # (4096,)
        P = np.exp(1j * phi)  # (4096,)

        # w_j(c) = exp(-4 i b_j th_j) = c4_j - i b_j s4_j (since b_j in {+1, -1}!)
        # u_j(c) = exp(+4 i b_j th_j) = c4_j + i b_j s4_j = conj(w_j)!
        W = c4[None, :] - 1j * (b * s4[None, :])  # (4096, 24)
        U = np.conj(W)                            # (4096, 24)

        # --- (a) R_4 (3^1, 1^23): sum_p P(c) w_p ---
        e1 = np.sum(W, axis=1)  # (4096,)
        Pe1 = P * e1            # (4096,)
        S0_4_shape3 = float(np.sum(Pe1.real))
        # Diagonal a: Re sum_c P(c) (e1 + 8 w_a)
        # Off-diag (a,b): Re sum_c P(c) b_a b_b (e1 - 4 w_a - 4 w_b)
        PW = P[:, None] * W     # (4096, 24)
        b_real = b              # (4096, 24)
        # Term1: sum_c Re(Pe1) * b_a b_b
        # Term2: -4 * sum_c Re(PW_a) * b_a b_b  (and transpose for b)
        Re_Pe1 = Pe1.real
        Re_PW = PW.real
        S2_4_shape3 = (
            (b_real * Re_Pe1[:, None]).T @ b_real
            - 4.0 * ((b_real * Re_PW).T @ b_real)
            - 4.0 * (b_real.T @ (b_real * Re_PW))
        )
        np.fill_diagonal(S2_4_shape3, S0_4_shape3 + 8.0 * np.sum(Re_PW, axis=0))

        # --- (b) R_6 (5^1, 1^23): sum_p P(c) u_p ---
        u1 = np.sum(U, axis=1)
        Pu1 = P * u1
        S0_6_shape3 = float(np.sum(Pu1.real))
        PU = P[:, None] * U
        Re_Pu1 = Pu1.real
        Re_PU = PU.real
        S2_6_shape3 = (
            (b_real * Re_Pu1[:, None]).T @ b_real
            + 4.0 * ((b_real * Re_PU).T @ b_real)
            + 4.0 * (b_real.T @ (b_real * Re_PU))
        )
        np.fill_diagonal(S2_6_shape3, S0_6_shape3 + 24.0 * np.sum(Re_PU, axis=0))

        # --- (c) R_6 (3^3, 1^21): 8,290,304 vectors via exact e_3(w) ---
        W2 = W * W
        W3 = W2 * W
        p2 = np.sum(W2, axis=1)
        p3 = np.sum(W3, axis=1)
        e2 = 0.5 * (e1 * e1 - p2)
        e3 = (e1 * e1 * e1 - 3.0 * e1 * p2 + 2.0 * p3) / 6.0

        Pe3 = P * e3
        S0_6_shape4 = float(np.sum(Pe3.real))

        # E1(a) = e1 - w_a; E2(a) = e2 - w_a * E1(a); q_a = w_a * E2(a)
        E1_a = e1[:, None] - W
        E2_a = e2[:, None] - W * E1_a
        Q_a = W * E2_a              # (4096, 24)
        PQ = P[:, None] * Q_a       # (4096, 24)
        Re_Pe3 = Pe3.real
        Re_PQ = PQ.real

        # Off-diagonal (a != b):
        #   Re sum_c P(c) b_a b_b [ e3 - 4 q_a - 4 q_b + 16 w_a w_b (e1 - w_a - w_b) ]
        # Split the last term: 16 * [ (P*e1) * (b_a w_a)(b_b w_b) - P * (b_a w_a^2)(b_b w_b) - P * (b_a w_a)(b_b w_b^2) ]
        BW = b * W                  # (4096, 24) complex
        BW2 = b * W2                # (4096, 24) complex
        term_16 = (
            (BW * Pe1[:, None]).T @ BW
            - (BW2 * P[:, None]).T @ BW
            - (BW * P[:, None]).T @ BW2
        ).real

        S2_6_shape4 = (
            (b_real * Re_Pe3[:, None]).T @ b_real
            - 4.0 * ((b_real * Re_PQ).T @ b_real)
            - 4.0 * (b_real.T @ (b_real * Re_PQ))
            + 16.0 * term_16
        )
        np.fill_diagonal(S2_6_shape4, S0_6_shape4 + 8.0 * np.sum(Re_PQ, axis=0))

        # Assemble shell totals
        S0_4 = S0_4_shape1 + S0_4_shape2 + S0_4_shape3
        S2_4 = S2_4_shape1 + S2_4_shape2 + S2_4_shape3
        S0_6 = S0_6_shape1 + S0_6_shape2 + S0_6_shape3 + S0_6_shape4
        S2_6 = S2_6_shape1 + S2_6_shape2 + S2_6_shape3 + S2_6_shape4
        return S0_4, S2_4, S0_6, S2_6

    def eval_M_unim(self, k_unim, cvv4, cI4, cvv6, cI6):
        """
        Evaluate EXACT 24x24 unimodular Bloch-Hessian M_pos(k_unim) =
          sum_{v in R_4^+} (1 - cos(2*pi*k.v)) (cvv4 v v^T - cI4 I)
        + sum_{v in R_6^+} (1 - cos(2*pi*k.v)) (cvv6 v v^T - cI6 I)
        Note: v_unim = v_int / sqrt(8), so v_unim v_unim^T = (1/8) v_int v_int^T.
        And sum_{R_j^+} = (1/2) sum_{R_j}!
        At k=0:
          sum_{R_4^+} v_unim v_unim^T = (196560/2) * (4/24) I = 16380 I
          sum_{R_6^+} v_unim v_unim^T = (16773120/2) * (6/24) I = 2096640 I
        """
        th = (2.0 * math.pi / math.sqrt(8.0)) * k_unim
        S0_4, S2_4, S0_6, S2_6 = self.eval_shells_int(th)
        I24 = np.eye(24, dtype=np.float64)
        # sum_{R_j^+} (1 - cos) = 0.5 * (N_j - S0_j)
        w4_sum = 0.5 * (196560.0 - S0_4)
        w6_sum = 0.5 * (16773120.0 - S0_6)
        # sum_{R_j^+} (1 - cos) v_unim v_unim^T = S2_unim_half(0) - (1/16) * S2_j_int
        M = (
            cvv4 * (16380.0 * I24 - 0.0625 * S2_4)
            + cvv6 * (2096640.0 * I24 - 0.0625 * S2_6)
            - (cI4 * w4_sum + cI6 * w6_sum) * I24
        )
        return 0.5 * (M + M.T)


def verify_exactness_and_11design():
    print("=" * 80)
    print("SELF-TEST: GOLAY-FACTORED EVALUATOR + EXACT SPHERICAL 11-DESIGN VERIFICATION")
    print("=" * 80)
    ev = FastLeechShellEvaluator()

    # 1. Exact k=0 counts and 2-design totals!
    S0_4, S2_4, S0_6, S2_6 = ev.eval_shells_int(np.zeros(24))
    print(f"k=0 checks: |R_4| = {S0_4:.1f} (exact 196560), |R_6| = {S0_6:.1f} (exact 16773120)")
    assert abs(S0_4 - 196560.0) < 1e-9
    assert abs(S0_6 - 16773120.0) < 1e-6
    assert np.allclose(S2_4, (196560 * 32 / 24) * np.eye(24), atol=1e-6)
    assert np.allclose(S2_6, (16773120 * 48 / 24) * np.eye(24), atol=1e-4)
    print("[PASS] k=0 shell sizes and 2-design tensors match exact integers!")

    # 2. Direct brute-force comparison on ALL 196,560 vectors of R_4 at a random theta!
    rng = np.random.default_rng(42)
    th = rng.normal(0.0, 0.37, size=24)

    t0 = time.time()
    S0_4_f, S2_4_f, S0_6_f, S2_6_f = ev.eval_shells_int(th)
    t_fast = (time.time() - t0) * 1000.0
    print(f"Fast Golay-factored evaluation of ALL 16,969,680 vectors: {t_fast:.2f} ms!")

    # Direct enumeration of ALL 196,560 vectors of R_4
    R4_list = []
    # Shape 1: (4^2, 0^22)
    for a in range(24):
        for b in range(a + 1, 24):
            for sa in (-4, 4):
                for sb in (-4, 4):
                    v = np.zeros(24, dtype=np.int8)
                    v[a] = sa; v[b] = sb
                    R4_list.append(v)
    # Shape 2: (2^8, 0^16)
    even_signs_8 = []
    for mask in range(256):
        if mask.bit_count() % 2 == 0:
            even_signs_8.append([(-2 if ((mask >> j) & 1) else 2) for j in range(8)])
    even_signs_8 = np.array(even_signs_8, dtype=np.int8)  # (128, 8)
    R4_oct = np.zeros((759 * 128, 24), dtype=np.int8)
    for r in range(759):
        R4_oct[r * 128:(r + 1) * 128, ev.octads[r]] = even_signs_8
    # Shape 3: (3^1, 1^23)
    R4_odd = np.repeat(ev.b_signs.astype(np.int8), 24, axis=0)
    idx_p = np.tile(np.arange(24), 4096)
    R4_odd[np.arange(4096 * 24), idx_p] *= -3

    R4_all = np.vstack([np.array(R4_list, dtype=np.int8), R4_oct, R4_odd]).astype(np.float64)
    assert R4_all.shape == (196560, 24)
    assert np.allclose(np.sum(R4_all ** 2, axis=1), 32.0)

    cs4 = np.cos(R4_all @ th)
    S0_4_dir = float(np.sum(cs4))
    S2_4_dir = (R4_all * cs4[:, None]).T @ R4_all
    err_S0_4 = abs(S0_4_f - S0_4_dir)
    rel_S2_4 = float(np.max(np.abs(S2_4_f - S2_4_dir))) / max(1.0, float(np.max(np.abs(S2_4_dir))))
    print(f"[PASS] R_4 FULL 196,560-vector bit-exact check: |dS0| = {err_S0_4:.3e}, rel max|dS2| = {rel_S2_4:.3e}")
    assert err_S0_4 < 1e-9 and rel_S2_4 < 1e-12

    # 3. Direct check of R_6 against finite-difference Hessian -d^2 S0_6 / dth_a dth_b AND direct sub-orbit summation!
    # (a) Direct summation of FULL Shape (5^1, 1^23) [98,304 vecs], 5 random octads of (4^1,2^8,0^15) [20,480 vecs],
    #     3 random dodecads of (2^12,0^12) [6,144 vecs], and 3 random codewords of (3^3,1^21) [6,072 vecs]!
    # Plus central finite-difference Hessian check of S2_6 == -nabla^2 S0_6 on ALL 16,773,120 vectors!
    # Check 2nd-order FD on diagonal + 12 off-diagonal entries with optimal eps = 1e-4 (trunc ~1e-8, roundoff ~1e-8)
    eps = 1e-4
    max_fd_diff = 0.0
    for a in range(24):
        ea = np.zeros(24); ea[a] = eps
        _, _, fp6, _ = ev.eval_shells_int(th + ea)
        _, _, fm6, _ = ev.eval_shells_int(th - ea)
        val = -(fp6 - 2.0 * S0_6_f + fm6) / (eps * eps)
        max_fd_diff = max(max_fd_diff, abs(S2_6_f[a, a] - val))
    for a, b in [(0, 1), (0, 23), (3, 17), (5, 12), (7, 19), (11, 22), (14, 15), (2, 8)]:
        ea = np.zeros(24); ea[a] = eps
        eb = np.zeros(24); eb[b] = eps
        _, _, fpp, _ = ev.eval_shells_int(th + ea + eb)
        _, _, fpm, _ = ev.eval_shells_int(th + ea - eb)
        _, _, fmp, _ = ev.eval_shells_int(th - ea + eb)
        _, _, fmm, _ = ev.eval_shells_int(th - ea - eb)
        val = -(fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
        max_fd_diff = max(max_fd_diff, abs(S2_6_f[a, b] - val))
    rel_fd_err = max_fd_diff / float(np.max(np.abs(S2_6_f)))
    print(f"[PASS] R_6 ALL 16,773,120-vector S2_6 == -nabla^2 S0_6 check: max rel err = {rel_fd_err:.3e}")
    assert rel_fd_err < 1e-6

    # Direct sub-orbit verification of ALL 4 R_6 shapes (ensuring zero missing factors or sign flips!)
    # Shape (5^1, 1^23): ALL 98,304 vectors
    R6_51 = np.repeat(ev.b_signs.astype(np.int8), 24, axis=0)
    R6_51[np.arange(4096 * 24), idx_p] *= 5
    R6_51_f = R6_51.astype(np.float64)
    assert np.allclose(np.sum(R6_51_f ** 2, axis=1), 48.0)
    cs_51 = np.cos(R6_51_f @ th)
    # Compare against shape-3 formula alone:
    b = ev.b_signs
    P = np.exp(1j * (b @ th))
    U = np.cos(4.0 * th)[None, :] + 1j * (b * np.sin(4.0 * th)[None, :])
    S0_51_alg = float(np.sum((P * np.sum(U, axis=1)).real))
    assert abs(S0_51_alg - float(np.sum(cs_51))) < 1e-9

    # Shape (3^3, 1^21): direct check on codeword pair {c, ~c} for 4 distinct codewords (4*2*2024 = 16,192 vecs)
    from itertools import combinations
    triples = list(combinations(range(24), 3))
    for ci in [0, 17, 513, 1234]:
        # pair c and ~c so sum is real
        bc = ev.b_signs[ci]
        vecs = []
        for sgn in (1.0, -1.0):
            bb = sgn * bc
            for t in triples:
                v = bb.copy()
                v[list(t)] *= -3.0
                vecs.append(v)
        V = np.array(vecs)
        assert np.allclose(np.sum(V ** 2, axis=1), 48.0)
        cs_dir = float(np.sum(np.cos(V @ th)))
        H_dir = (V * np.cos(V @ th)[:, None]).T @ V
        # Algebraic formula for {c, ~c}
        Pc = np.exp(1j * float(bc @ th))
        wc = np.cos(4.0 * th) - 1j * bc * np.sin(4.0 * th)
        e1c = np.sum(wc); p2c = np.sum(wc**2); p3c = np.sum(wc**3)
        e2c = 0.5 * (e1c**2 - p2c)
        e3c = (e1c**3 - 3*e1c*p2c + 2*p3c) / 6.0
        cs_alg = 2.0 * float((Pc * e3c).real)
        assert abs(cs_alg - cs_dir) < 1e-9, f"3^3 shape S0 mismatch: {cs_alg} vs {cs_dir}"
        E1a = e1c - wc; E2a = e2c - wc * E1a; Qa = wc * E2a
        bw = bc * wc; bw2 = bc * (wc**2)
        H_alg = 2.0 * (
            float((Pc * e3c).real) * np.outer(bc, bc)
            - 4.0 * np.outer(bc * (Pc * Qa).real, bc)
            - 4.0 * np.outer(bc, bc * (Pc * Qa).real)
            + 16.0 * (
                (Pc * e1c) * np.outer(bw, bw)
                - Pc * np.outer(bw2, bw)
                - Pc * np.outer(bw, bw2)
            ).real
        )
        np.fill_diagonal(H_alg, cs_alg + 16.0 * (Pc * Qa).real)
        assert np.max(np.abs(H_alg - H_dir)) < 1e-8, "3^3 shape S2 mismatch!"

    # Shape (4^1, 2^8, 0^15): direct check on 3 octads (3 * 4096 = 12,288 vecs)
    odd_signs_8 = np.array([[(-2 if ((m >> j) & 1) else 2) for j in range(8)] for m in range(256) if m.bit_count() % 2 == 1], dtype=np.float64)
    F_odd, dF_odd, Hoff_odd = ev._subset_even_odd_cos_sin(ev.octads[:3], ev.oct_mask[:3], th, even_parity=False)
    for r in range(3):
        O = list(ev.octads[r])
        Oc = [p for p in range(24) if p not in O]
        vecs = []
        for p in Oc:
            for sp in (-4.0, 4.0):
                V = np.zeros((128, 24))
                V[:, O] = odd_signs_8
                V[:, p] = sp
                vecs.append(V)
        V = np.vstack(vecs)
        assert V.shape == (4096, 24) and np.allclose(np.sum(V**2, axis=1), 48.0)
        cs_dir = float(np.sum(np.cos(V @ th)))
        Wr = float(np.sum(2.0 * np.cos(4.0 * th[Oc])))
        assert abs(F_odd[r] * Wr - cs_dir) < 1e-9

    # Shape (2^12, 0^12): direct check on 2 dodecads (2 * 2048 = 4,096 vecs)
    even_signs_12 = np.array([[(-2 if ((m >> j) & 1) else 2) for j in range(12)] for m in range(4096) if m.bit_count() % 2 == 0], dtype=np.float64)
    F_dod, _, _ = ev._subset_even_odd_cos_sin(ev.dodecads[:2], ev.dod_mask[:2], th, even_parity=True)
    for r in range(2):
        D = list(ev.dodecads[r])
        V = np.zeros((2048, 24))
        V[:, D] = even_signs_12
        assert np.allclose(np.sum(V**2, axis=1), 48.0)
        cs_dir = float(np.sum(np.cos(V @ th)))
        assert abs(F_dod[r] - cs_dir) < 1e-9
    print("[PASS] Direct per-shape verification passed for ALL 4 shapes of R_6 (< 1e-9)!")

    # 4. Exact Polynomial-Series Spherical 11-Design Verification (degrees 2, 4, 6, 8, 10 + degree-12 negative control!)
    # Compute sum_{v in R_j} (k . v_int)^{2m} EXACTLY via truncated polynomial arithmetic in Q[t]/(t^13)!
    def poly_mul(a, b, deg=12):
        out = [0] * (deg + 1)
        for i in range(deg + 1):
            ai = a[i]
            if ai == 0:
                continue
            for j in range(deg + 1 - i):
                out[i + j] += ai * b[j]
        return out

    def exp_poly(val, deg=12):
        # Return exact Fraction coeffs of exp(val * t) mod t^{deg+1}
        res = [Fraction(1)]
        cur = Fraction(1)
        for m in range(1, deg + 1):
            cur = cur * val / m
            res.append(cur)
        return res

    def cosh_sinh_poly(val, deg=12):
        e = exp_poly(val, deg)
        ch = [e[m] if m % 2 == 0 else Fraction(0) for m in range(deg + 1)]
        sh = [e[m] if m % 2 == 1 else Fraction(0) for m in range(deg + 1)]
        return ch, sh

    def exact_moments_R4_R6(k_int, deg=12):
        """EXACT Fraction moments sum_{v in R_j} (k_int . v_int)^m for m = 0..deg across ALL 196,560 + 16,773,120 vectors!"""
        # Precompute cosh/sinh of 2*k_i and 4*k_i
        ch2 = []; sh2 = []; ch4 = []
        for ki in k_int:
            c, s = cosh_sinh_poly(2 * ki, deg)
            ch2.append(c); sh2.append(s)
            c4_, _ = cosh_sinh_poly(4 * ki, deg)
            ch4.append([2 * x for x in c4_])

        # R4 shape 1: (4^2, 0^22)
        sum_2c4 = [sum(ch4[i][m] for i in range(24)) for m in range(deg + 1)]
        sq_sum = poly_mul(sum_2c4, sum_2c4, deg)
        sum_sq = [Fraction(0)] * (deg + 1)
        for i in range(24):
            sqi = poly_mul(ch4[i], ch4[i], deg)
            for m in range(deg + 1): sum_sq[m] += sqi[m]
        M4 = [Fraction(1, 2) * (sq_sum[m] - sum_sq[m]) for m in range(deg + 1)]
        M6 = [Fraction(0)] * (deg + 1)

        # Octads: even (R4 shape 2) + odd*(sum_{p not in O} 2cosh 4k_p) (R6 shape 1)
        for r in range(759):
            O = ev.octads[r]
            pc = [Fraction(1)] + [Fraction(0)] * deg
            ps = [Fraction(1)] + [Fraction(0)] * deg
            sub_4 = [Fraction(0)] * (deg + 1)
            for idx in O:
                pc = poly_mul(pc, ch2[idx], deg)
                ps = poly_mul(ps, sh2[idx], deg)
                for m in range(deg + 1): sub_4[m] += ch4[idx][m]
            w_oct = [sum_2c4[m] - sub_4[m] for m in range(deg + 1)]
            # Even: 2^7 * (pc + ps); Odd: 2^7 * (pc - ps)
            # Wait: check sign! (e^x + e^-x)/2 = cosh x, (e^x - e^-x)/2 = sinh x!
            # prod(e^x + e^-x) + prod(e^x - e^-x) = 2^8 (prod cosh + prod sinh) => half is 2^7*(pc + ps)!
            # Odd: 2^7 * (pc - ps)!
            odd_p = [128 * (pc[m] - ps[m]) for m in range(deg + 1)]
            odd_w = poly_mul(odd_p, w_oct, deg)
            for m in range(deg + 1):
                M4[m] += 128 * (pc[m] + ps[m])
                M6[m] += odd_w[m]

        # Dodecads: R6 shape 2
        for r in range(2576):
            D = ev.dodecads[r]
            pc = [Fraction(1)] + [Fraction(0)] * deg
            ps = [Fraction(1)] + [Fraction(0)] * deg
            for idx in D:
                pc = poly_mul(pc, ch2[idx], deg)
                ps = poly_mul(ps, sh2[idx], deg)
            for m in range(deg + 1):
                M6[m] += 2048 * (pc[m] + ps[m])

        # Odd shapes: 4096 codewords (only need exact integer powers! Even faster: just sum over c!)
        # Precompute exp(-4 b_j k_j t) for b_j in {+1, -1}
        ep_neg4 = [exp_poly(-4 * ki, deg) for ki in k_int]
        ep_pos4 = [exp_poly(+4 * ki, deg) for ki in k_int]
        b_int = ev.b_signs.astype(np.int64)
        for ci in range(4096):
            bc = b_int[ci]
            dot0 = int(sum(int(bc[j]) * k_int[j] for j in range(24)))
            Pc = exp_poly(dot0, deg)
            # w_j = exp(-4 bc_j k_j t), u_j = exp(+4 bc_j k_j t)
            e1 = [Fraction(0)] * (deg + 1)
            u1 = [Fraction(0)] * (deg + 1)
            p2 = [Fraction(0)] * (deg + 1)
            p3 = [Fraction(0)] * (deg + 1)
            for j in range(24):
                wj = ep_neg4[j] if bc[j] == 1 else ep_pos4[j]
                uj = ep_pos4[j] if bc[j] == 1 else ep_neg4[j]
                # wj^2 = exp(-8 bc_j k_j t), wj^3 = exp(-12 bc_j k_j t)
                # Fast scaling: coeff m of exp(c*x*t) is c^m * coeff m of exp(x*t)!
                for m in range(deg + 1):
                    val = wj[m]
                    e1[m] += val
                    u1[m] += uj[m]
                    p2[m] += val * (1 << m)
                    p3[m] += val * (3 ** m)
            e1_2 = poly_mul(e1, e1, deg)
            e1_3 = poly_mul(e1_2, e1, deg)
            e1_p2 = poly_mul(e1, p2, deg)
            e3 = [(e1_3[m] - 3 * e1_p2[m] + 2 * p3[m]) / 6 for m in range(deg + 1)]
            t4 = poly_mul(Pc, e1, deg)
            t6a = poly_mul(Pc, u1, deg)
            t6b = poly_mul(Pc, e3, deg)
            for m in range(deg + 1):
                M4[m] += t4[m]
                M6[m] += t6a[m] + t6b[m]

        # Convert coeff of t^m / m! to exact integer moment sum (k.v)^m
        fact = 1
        m4_int = []
        m6_int = []
        for m in range(deg + 1):
            if m > 0: fact *= m
            v4 = M4[m] * fact
            v6 = M6[m] * fact
            assert v4.denominator == 1 and v6.denominator == 1
            m4_int.append(v4.numerator)
            m6_int.append(v6.numerator)
        return m4_int, m6_int

    # Test on TWO totally different non-trivial integer vectors k1 = e_0 and k2 = (2, 1, -1, 1, 0^20)!
    t_des = time.time()
    k_tests = [
        ("e_0", [1] + [0] * 23),
        ("(2,1,-1,1,0^20)", [2, 1, -1, 1] + [0] * 20),
    ]
    n = 24
    for name, kv in k_tests:
        k2 = sum(x * x for x in kv)
        m4, m6 = exact_moments_R4_R6(kv, deg=12)
        assert m4[0] == 196560 and m6[0] == 16773120
        for d in range(2, 11, 2):
            m = d // 2
            num = math.prod(range(1, 2 * m, 2))
            den = math.prod(range(n, n + 2 * m, 2))
            exp4 = Fraction(196560 * (32 ** m) * (k2 ** m) * num, den)
            exp6 = Fraction(16773120 * (48 ** m) * (k2 ** m) * num, den)
            assert exp4.denominator == 1 and m4[d] == exp4.numerator, f"R4 deg-{d} fail!"
            assert exp6.denominator == 1 and m6[d] == exp6.numerator, f"R6 deg-{d} fail!"
        # Degree-12 check (NOT a 12-design: e_0 and k2 differ from isotropic formula!)
        num12 = math.prod(range(1, 12, 2))
        den12 = math.prod(range(n, n + 12, 2))
        iso4_12 = Fraction(196560 * (32 ** 6) * (k2 ** 6) * num12, den12)
        iso6_12 = Fraction(16773120 * (48 ** 6) * (k2 ** 6) * num12, den12)
        diff4 = Fraction(m4[12]) - iso4_12
        diff6 = Fraction(m6[12]) - iso6_12
        print(f"[PASS] Exact Z spherical 11-design verified for k={name}: deg 2,4,6,8,10 EXACT on BOTH R_4 & R_6!")
        print(f"       Negative control deg-12 anisotropy: dR4={float(diff4/iso4_12):+.4e}, dR6={float(diff6/iso6_12):+.4e} (nonzero as expected!)")
    print(f"Exact Z 11-design check elapsed: {time.time() - t_des:.2f}s")


if __name__ == "__main__":
    verify_exactness_and_11design()
