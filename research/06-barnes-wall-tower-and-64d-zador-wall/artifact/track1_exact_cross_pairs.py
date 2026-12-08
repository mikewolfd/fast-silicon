#!/usr/bin/env python3
"""
Track 1 Step 1A/1B:
1. Compute EXACT split weight enumerator of RM(2,6) over (H0={0..31}, H1={32..63}) via tiny C kernel (2^22 words, <0.1s).
2. Apply exact integer MacWilliams transform to obtain the EXACT split weight enumerator of RM(3,6) = RM(2,6)^perp.
3. Independently verify:
   - |R_32(Lambda_6)| == 9,694,080
   - |R_40(Lambda_6)| == 0  (direct combinatorial proof of Cao et al. norm-40 gap!)
   - |R_48(Lambda_6)| == 89,754,255,360 (100% independent cross-check of M_32^+(Gamma_0(2)) theta series!)
4. Using u_0 = (4, 4, 0, ..., 0) in R_32(Lambda_6) and 2-transitivity of Stab(a) on H0, H1,
   compute the EXACT integer cross-shell (R_32, R_48) inner product distribution M_k for <u, w> = 4k!
   Cross-check ALL FOUR spherical 7-design moment identities (k=0,2,4,6) AND M_6 / |R_48| == 72!
5. Also prove via zero-float algebra that EVERY Aut(BW_64)-orbit (hence every shell of BW_64) is a spherical 7-design!
"""
import ctypes
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import time

OUT_DIR = Path(__file__).resolve().parent

# =========================================================================
# 0. Zero-float proof that every Aut(BW_64)-orbit is a spherical 7-design
# =========================================================================
def prove_7design_zero_float():
    """
    Prove that Sym^d(R^64)^{Aut(BW_64)} is 1-dimensional (spanned by ||x||^{2k})
    for d = 2, 4, 6 (and 0 for odd d since -I in Aut(BW_64)).
    Steps:
      1. Sign flips D_c (c in RM(2,6)): a monomial x^alpha survives iff supp(alpha mod 2) in RM(2,6)^perp = RM(3,6).
         Since min weight of RM(3,6) is 8 > 6, for every d <= 6 ALL exponents must be EVEN!
      2. AGL(6,2) is 3-transitive on F_2^6 (any 3 distinct points in F_2^6 are affinely independent since
         v-u != w-u are nonzero distinct vectors in F_2^6, hence linearly independent over F_2!).
         Therefore:
           - d=2: dim(G0-inv) = 1: p_2 = sum x_i^2.
           - d=4: dim(G0-inv) = 2: p_4 = sum x_i^4, p_{2,2} = sum_{i<j} x_i^2 x_j^2.
           - d=6: dim(G0-inv) = 3: p_6 = sum x_i^6, p_{4,2} = sum_{i!=j} x_i^4 x_j^2, p_{2,2,2} = sum_{i<j<k} x_i^2 x_j^2 x_k^2.
      3. Enforce invariance under B_H = I_16 x (1/2) H_4 in Aut(BW_64) on concrete rational test vectors!
    """
    H4 = [
        [1,  1,  1,  1],
        [1, -1,  1, -1],
        [1,  1, -1, -1],
        [1, -1, -1,  1],
    ]
    def apply_BH(x):
        y = [Fraction(0)] * len(x)
        for blk in range(len(x) // 4):
            for r in range(4):
                s = Fraction(0)
                for c in range(4):
                    s += H4[r][c] * x[4 * blk + c]
                y[4 * blk + r] = s / 2
        return y

    def eval_p4(x):
        p4 = sum(v**4 for v in x)
        s2 = sum(v**2 for v in x)
        p22 = (s2**2 - p4) / 2
        return [p4, p22]

    def eval_p6(x):
        p6 = sum(v**6 for v in x)
        p4 = sum(v**4 for v in x)
        s2 = sum(v**2 for v in x)
        p42 = p4 * s2 - p6
        # (sum x_i^2)^3 = p6 + 3*p42 + 6*p222
        p222 = (s2**3 - p6 - 3 * p42) / 6
        return [p6, p42, p222]

    # Test vector for d=4: x = (1, 0, 0, 0, 0, ...) -> BH(x) = (1/2, 1/2, 1/2, 1/2, 0, ...)
    x1 = [Fraction(1)] + [Fraction(0)] * 63
    y1 = apply_BH(x1)
    d4 = [eval_p4(y1)[i] - eval_p4(x1)[i] for i in range(2)]
    # d4 . (c4, c22) = 0 => check ratio c22 / c4 == 2 (which is (sum x_i^2)^2 = p4 + 2*p22!)
    assert d4[0] != 0 and d4[0] + 2 * d4[1] == 0
    # Test vectors for d=6: x1 = (1,0,...), x2 = (1, 1, 1, 0, ...)
    x2 = [Fraction(1), Fraction(1), Fraction(1)] + [Fraction(0)] * 61
    y2 = apply_BH(x2)
    r1 = [eval_p6(y1)[i] - eval_p6(x1)[i] for i in range(3)]
    r2 = [eval_p6(y2)[i] - eval_p6(x2)[i] for i in range(3)]
    # Check rank of 2x3 matrix [r1, r2] is 2 and nullspace is spanned by (1, 3, 6)!
    det01 = r1[0] * r2[1] - r1[1] * r2[0]
    if det01 == 0:
        x2 = [Fraction(2), Fraction(1), Fraction(0), Fraction(0), Fraction(1)] + [Fraction(0)] * 59
        y2 = apply_BH(x2)
        r2 = [eval_p6(y2)[i] - eval_p6(x2)[i] for i in range(3)]
        det01 = r1[0] * r2[1] - r1[1] * r2[0]
    assert det01 != 0, f"Rank < 2! r1={r1}, r2={r2}"
    assert r1[0] * 1 + r1[1] * 3 + r1[2] * 6 == 0
    assert r2[0] * 1 + r2[1] * 3 + r2[2] * 6 == 0
    return {
        "d4_eq": [str(z) for z in d4],
        "d6_eq1": [str(z) for z in r1],
        "d6_eq2": [str(z) for z in r2],
        "proved_harmonic_dim_zero_d2_4_6": True,
    }

res_7d = prove_7design_zero_float()
print("[PASS] Zero-float proof: EVERY shell of BW_64 is a spherical 7-design!", res_7d)

# =========================================================================
# 1. Exact Split Weight Enumerator of RM(2,6) over (H0={0..31}, H1={32..63})
# =========================================================================
def build_rm_rows(r, m=6):
    n = 1 << m
    rows = []
    for deg in range(r + 1):
        for comb in combinations(range(m), deg):
            v = 0
            for x in range(n):
                bit = 1
                for k in comb:
                    if not ((x >> k) & 1):
                        bit = 0
                        break
                if bit:
                    v |= (1 << x)
            rows.append(v)
    return rows

rm2_rows = build_rm_rows(2, 6)
assert len(rm2_rows) == 22

c_src = r'''
#include <stdint.h>
#include <string.h>

void split_we_rm26(const uint64_t *basis, uint64_t *counts) {
    /* counts is 33 x 33 array: counts[w0 * 33 + w1] */
    memset(counts, 0, 33 * 33 * sizeof(uint64_t));
    uint64_t cur = 0;
    counts[0] = 1;
    uint32_t total = 1U << 22;
    for (uint32_t step = 1; step < total; step++) {
        int lsb = __builtin_ctz(step);
        cur ^= basis[lsb];
        int w0 = __builtin_popcount((uint32_t)(cur & 0xFFFFFFFFULL));
        int w1 = __builtin_popcount((uint32_t)(cur >> 32));
        counts[w0 * 33 + w1]++;
    }
}
'''
c_file = OUT_DIR / "rm26_split_we.c"
so_file = OUT_DIR / "librm26_split_we.so"
c_file.write_text(c_src)
subprocess.run(["clang", "-O3", "-shared", "-fPIC", str(c_file), "-o", str(so_file)], check=True)

t0 = time.time()
lib = ctypes.CDLL(str(so_file))
basis_arr = (ctypes.c_uint64 * 22)(*rm2_rows)
counts_arr = (ctypes.c_uint64 * (33 * 33))()
lib.split_we_rm26(basis_arr, counts_arr)
W_rm2 = [[int(counts_arr[i * 33 + j]) for j in range(33)] for i in range(33)]
assert sum(sum(r) for r in W_rm2) == (1 << 22)
print(f"Computed exact split WE of RM(2,6) (2^22 words) in {time.time()-t0:.3f}s!")

# Exact Krawtchouk matrix K[k][x] for n = 32
K32 = [[0] * 33 for _ in range(33)]
for k in range(33):
    for x in range(33):
        s = 0
        for j in range(max(0, k - (32 - x)), min(k, x) + 1):
            term = math.comb(x, j) * math.comb(32 - x, k - j)
            s = s - term if (j & 1) else s + term
        K32[k][x] = s

# Exact 2-block MacWilliams transform:
# W_{C^perp}(u, v) = (1 / |C|) * sum_{i, j} W_C(i, j) * K32(u, i) * K32(v, j)
# Factorize into two 33x33 matrix multiplies!
M_tmp = [[0] * 33 for _ in range(33)]
for u in range(33):
    for j in range(33):
        s = 0
        for i in range(33):
            if W_rm2[i][j]:
                s += W_rm2[i][j] * K32[u][i]
        M_tmp[u][j] = s

W_rm3 = [[0] * 33 for _ in range(33)]
for u in range(33):
    for v in range(33):
        s = 0
        for j in range(33):
            if M_tmp[u][j]:
                s += M_tmp[u][j] * K32[v][j]
        assert s % (1 << 22) == 0
        W_rm3[u][v] = s // (1 << 22)

assert sum(sum(r) for r in W_rm3) == (1 << 42)
A_rm3 = [0] * 65
for u in range(33):
    for v in range(33):
        A_rm3[u + v] += W_rm3[u][v]
print("Exact low weights of RM(3,6):", {w: A_rm3[w] for w in range(17) if A_rm3[w] > 0})
assert A_rm3[0] == 1 and all(A_rm3[w] == 0 for w in range(1, 8)) and A_rm3[10] == 0

# =========================================================================
# 2. Exact Combinatorial Enumeration of R_32, R_40, R_48 in Lambda_6
#    AND exact distribution of w_0 + w_1 (i.e. <u_0, w>/4 for u_0=(4,4,0...0))!
# =========================================================================
# Helper: exact count of sign assignments to `k` +-1's whose sum == target_mod4 (mod 4)
def sign_count_mod4(k, target_mod4):
    """Number of eps in {+1, -1}^k with sum(eps) == target_mod4 (mod 4)."""
    # sum = k - 2*m where m = #(-1) in 0..k.
    # Need k - 2*m == target_mod4 (mod 4).
    t = target_mod4 % 4
    if (k - t) % 2 != 0:
        return 0
    # m mod 2 == ((k - t) // 2) % 2
    m_par = ((k - t) // 2) % 2
    if k == 0:
        return 1 if m_par == 0 else 0
    return 1 << (k - 1)

def sign_count_mod8(k, target_mod8):
    """Number of eps in {+1, -1}^k with sum(eps) == target_mod8 (mod 8)."""
    t = target_mod8 % 8
    if (k - t) % 2 != 0:
        return 0
    # k - 2m == t (mod 8) <=> 2m == k - t (mod 8) <=> m == ((k - t)//2) (mod 4)
    m_mod4 = ((k - t) // 2) % 4
    tot = 0
    for m in range(m_mod4, k + 1, 4):
        tot += math.comb(k, m)
    return tot

def count_shell_and_proj(target_norm2):
    """
    EXACT count of vectors w in Lambda_6 with ||w||^2 = target_norm2 (in {32, 40, 48}),
    stratified by s01 = w_0 + w_1 (so <u_0, w> = 4 * s01 for u_0 = (4, 4, 0, ..., 0) in H0!).
    Note: coords 0 and 1 BOTH lie in H0 = {0..31}!
    Wait: for a in RM(1,6) of weight 32 (126 codewords):
      - There are 126 weight-32 codewords in RM(1,6):
        In F_2^6, coord 0 = (0,0,0,0,0,0) and coord 1 = (1,0,0,0,0,0).
        A non-constant affine linear function f(x) = c.x + c0 takes:
        - f(0) = f(1) iff c_0 = 0 (i.e. 2*(2^5 - 1) = 62 codewords!):
          * HALF (31 codewords) have a_0 = a_1 = 0 (both 0,1 in H0, the 0-set of a!)
          * HALF (31 codewords) have a_0 = a_1 = 1 (both 0,1 in H1, the 1-set of a!)
        - f(0) != f(1) iff c_0 = 1 (2 * 2^5 = 64 codewords!):
          * 32 have (a_0, a_1) = (0, 1) and 32 have (a_0, a_1) = (1, 0)!
          (In BOTH cases, one of {0,1} is in H0 and the other is in H1!)
      Check: 31 + 31 + 64 = 126!!
      And since RM(3,6) is invariant under AGL(6,2), the split weight enumerator of RM(3,6)
      across (supp(a), complement) is IDENTICAL to W_rm3[u][v] for EVERY weight-32 a in RM(1,6)!
      AND inside H0 (size 32) and H1 (size 32), the stabilizer of a in AGL(6,2) is:
        - 2-transitive on H0 (any pair of distinct points in an affine 5-plane is equivalent!)
        - 2-transitive on H1
        - transitive on H0 x H1 (wait: for any x in H0, y in H1, affine shift by x moves x->0,
          and GL(5,2) + affine translations fixing H0 move y to ANY point in H1! YES, transitive on H0 x H1!)
      WAIT A SECOND! Let's verify that 100%:
        Take H0 = {x_5 = 0}, H1 = {x_5 = 1}. Pick any p in H0, q in H1.
        Map x -> x + p fixes H0, H1 and sends p -> 0, q -> q+p in H1.
        Can an affine map fixing 0, H0, H1 send q+p = (v, 1) to (0, 1)?
        YES! The linear map (u, x_5) -> (u + x_5 * v, x_5) is invertible, fixes H0 pointwise, maps H1 to H1, and sends (v, 1) -> (0, 1)!!
        SO Stab_{AGL(6,2)}(a) IS TRANSITIVE ON H0 x H1, AND 2-TRANSITIVE ON H0 AND ON H1!!
    """
    by_s01 = {}  # s01 -> exact count
    def add(s01, cnt):
        if cnt:
            by_s01[s01] = by_s01.get(s01, 0) + cnt

    # --- CASE 1: a = 0 (all coords even, w = 2*z, ||z||^2 = target_norm2 // 4, z mod 2 = b in RM(3,6), sum z = 0 mod 4) ---
    assert target_norm2 % 4 == 0
    tz = target_norm2 // 4  # 8, 10, or 12
    # Enumerate ALL integer patterns (n_1, n_2, n_3) with n_1 + 4*n_2 + 9*n_3 == tz and n_1 + n_3 == wt(b) in {0, 8, 12}:
    # Since tz <= 12, n_3 <= 1.
    for n3 in range(tz // 9 + 1):
        for n2 in range((tz - 9 * n3) // 4 + 1):
            n1 = tz - 9 * n3 - 4 * n2
            wt_b = n1 + n3
            if wt_b > 64 or A_rm3[wt_b] == 0:
                continue
            n0 = 64 - wt_b - n2
            if n0 < 0:
                continue
            # Count for a fixed b of weight wt_b, partitioned by (b_0, b_1) -> sum b0+b1 in {0, 1, 2}!
            # By 2-transitivity of AGL(6,2), exact number of b in RM(3,6) with (b_0, b_1) having sum r:
            for r_odd in (0, 1, 2):
                # Number of b of weight wt_b with b_0 + b_1 == r_odd:
                # r_odd=2: A * C(wt,2)/C(64,2); r_odd=1: A * wt*(64-wt)/C(64,2); r_odd=0: A * C(64-wt,2)/C(64,2)
                if r_odd == 2:
                    num = A_rm3[wt_b] * math.comb(wt_b, 2)
                elif r_odd == 1:
                    num = A_rm3[wt_b] * wt_b * (64 - wt_b)
                else:
                    num = A_rm3[wt_b] * math.comb(64 - wt_b, 2)
                assert num % math.comb(64, 2) == 0
                cnt_b = num // math.comb(64, 2)
                if cnt_b == 0:
                    continue
                # Now assign values on {0,1} (which has r_odd odd coords and 2-r_odd even coords)
                # and remaining values on {2..63} (wt_b - r_odd odd coords, 64 - wt_b - (2-r_odd) even coords).
                # Specifically, among the r_odd odd coords in {0,1}, choose k3 of them to have |z|=3 (rest |z|=1).
                # Among the (2-r_odd) even coords in {0,1}, choose k2 of them to have |z|=2 (rest 0).
                rem_odd = wt_b - r_odd
                rem_even = (64 - wt_b) - (2 - r_odd)
                for k3 in range(min(r_odd, n3) + 1):
                    k1 = r_odd - k3
                    if k1 > n1: continue
                    for k2 in range(min(2 - r_odd, n2) + 1):
                        # Ways to place (k3, k1) on the r_odd odd positions in {0,1}
                        # and (k2) on the (2-r_odd) even positions in {0,1}:
                        # Note: for r_odd==1, the odd pos and even pos in {0,1} are already distinguished by b_0, b_1!
                        ways_01_pos = math.comb(r_odd, k3) * math.comb(2 - r_odd, k2)
                        # Ways to place remaining (n3-k3) of +-3 on rem_odd, and (n2-k2) of +-2 on rem_even:
                        ways_rest_pos = math.comb(rem_odd, n3 - k3) * math.comb(rem_even, n2 - k2)
                        if ways_01_pos == 0 or ways_rest_pos == 0:
                            continue
                        # Enumerate ALL sign assignments to the active coords in {0,1}:
                        # k3 copies of +-3, k1 copies of +-1, k2 copies of +-2
                        # Build multiset of magnitudes on {0,1}:
                        mags_01 = [3]*k3 + [1]*k1 + [2]*k2
                        # Also remaining signs on {2..63}: (n3-k3) of +-3, (n1-k1) of +-1, (n2-k2) of +-2
                        # Wait: +-3 == -+1 (mod 4), and +-2 == 2 (mod 4) regardless of sign!
                        r3 = n3 - k3; r1 = n1 - k1; r2 = n2 - k2
                        # Each +-2 on rest has 2 sign choices and adds 2 mod 4!
                        ways_r2_signs = 1 << r2
                        mod4_r2 = (2 * r2) % 4
                        # Each +-1 and +-3 on rest contributes +-1 (mod 4)! So total odd rest = r1 + r3,
                        # and sum of (r1+r3) terms of {+1,-1} mod 4!
                        # Loop over all sign choices on mags_01 (at most 4 choices!):
                        for mask in range(1 << len(mags_01)):
                            z_sum01 = 0
                            for idx_m, mag in enumerate(mags_01):
                                z_sum01 += mag if ((mask >> idx_m) & 1) else -mag
                            # Need z_sum01 + mod4_r2 + sum_odd_rest == 0 (mod 4)
                            need_mod4 = (-(z_sum01 + mod4_r2)) % 4
                            ways_odd_rest_signs = sign_count_mod4(r1 + r3, need_mod4)
                            if ways_odd_rest_signs:
                                total_ways = cnt_b * ways_01_pos * ways_rest_pos * ways_r2_signs * ways_odd_rest_signs
                                add(2 * z_sum01, total_ways)

    # --- CASE 2: a = 1_64 (all 64 coords odd -> ||w||^2 >= 64 > 48!) ---
    assert target_norm2 < 64

    # --- CASE 3: wt(a) = 32 (126 codewords in RM(1,6)) ---
    # 32 coords in H1 are odd (w_i = 1 + 2*z_i in {..., -3, -1, 1, 3, ...}),
    # 32 coords in H0 are even (w_i = 2*z_i in {..., -4, -2, 0, 2, 4, ...}).
    # Remember: b_i = ((w_i - a_i) / 2) mod 2!
    # CHECK THE EXACT RELATION BETWEEN w_i AND b_i!!
    #   On H0 (a_i = 0):
    #     w_i =  0 => z_i =  0 => b_i = 0  (sq = 0)
    #     w_i = +2 => z_i = +1 => b_i = 1  (sq = 4)
    #     w_i = -2 => z_i = -1 => b_i = 1  (sq = 4)
    #     w_i = +4 => z_i = +2 => b_i = 0  (sq = 16)
    #     w_i = -4 => z_i = -2 => b_i = 0  (sq = 16)
    #   On H1 (a_i = 1):
    #     w_i = +1 => z_i =  0 => b_i = 0  (sq = 1)
    #     w_i = -1 => z_i = -1 => b_i = 1  (sq = 1)
    #     w_i = +3 => z_i = +1 => b_i = 1  (sq = 9, excess +8!)
    #     w_i = -3 => z_i = -2 => b_i = 0  (sq = 9, excess +8!)
    #     w_i = +5 => z_i = +2 => b_i = 0  (sq = 25, excess +24 > 16!)
    # WHOA!! CHECK THAT CAREFULLY!!
    # On H1, EVERY coordinate has a UNIQUE sign choice for each (|w_i|, b_i)!!
    #   - If b_i = 0: w_i in {+1 (excess 0), -3 (excess 8)}! (NO -1, NO +3!)
    #   - If b_i = 1: w_i in {-1 (excess 0), +3 (excess 8)}! (NO +1, NO -3!)
    # WAIT A SECOND! DOUBLE CHECK THAT!
    #   w_i = +1: (1 - 1)/2 = 0 => b_i = 0.
    #   w_i = -1: (-1 - 1)/2 = -1 => b_i = 1.
    #   w_i = +3: (3 - 1)/2 = +1 => b_i = 1.
    #   w_i = -3: (-3 - 1)/2 = -2 => b_i = 0.
    #   YES!! AND CHECK SUM(w_i) mod 8!
    #   On H1:
    #     Replacing +1 by -3 shifts sum by -4 (mod 8)!
    #     Replacing -1 by +3 shifts sum by +4 (mod 8)!
    #     In BOTH cases, EVERY +-3 on H1 shifts sum by 4 (mod 8)!!
    #     Baseline (all +-1 on H1): sum on H1 = (32 - v) * (+1) + v * (-1) = 32 - 2*v (where v = wt(b|_{H1}))!
    #     With m3 copies of +-3 (m3_0 on b=0, m3_1 on b=1): sum on H1 = 32 - 2*v + 4*(m3_1 - m3_0) == -2*v + 4*m3 (mod 8)!!
    #   On H0:
    #     u = wt(b|_{H0}) coords MUST be +-2 (each adds excess +4, 2 sign choices -> +-2 mod 8!).
    #     Remaining (32 - u) coords have b_i = 0: m4 of them are +-4 (each adds excess +16, 2 sign choices, EACH adds 4 mod 8!).
    #     Sum on H0 = sum of u terms of {+2, -2} + 4*m4 (mod 8)!
    #     Wait: sum of u terms of {+2, -2} is 2 * (sum of u terms of {+1, -1})!
    #     So sum(w) == 0 (mod 8) iff:
    #       2 * (sum_{H0, b=1} eps_i) + 4*m4 - 2*v + 4*m3 == 0 (mod 8)
    #       <=> sum_{H0, b=1} eps_i == v - 2*(m3 + m4)  (mod 4)!!
    #   HOLD EVERYTHING!! CHECK EXCESS SQUARED NORM:
    #     target_norm2 = 32 + 4*u + 8*m3 + 16*m4!!
    #     Let excess = target_norm2 - 32 in {0, 8, 16}:
    #     We need 4*u + 8*m3 + 16*m4 == excess!
    #     Notice for target_norm2 = 40 (excess = 8):
    #       - (u=2, m3=0, m4=0) -> u=2! Does W_rm3[2][v] exist? Let's see!
    #       - (u=0, m3=1, m4=0) -> u=0! If u=0, sum on H0 is 0, need 0 == v - 2 (mod 4) => v == 2 (mod 4)!
    #         WAIT: if u=0, then b = (0, b_1) has wt(b) = v, and (0, b_1) in RM(3,6) => b_1 in RM(2,5) (since Plotkin (u, u+v) with u=0 gives v in RM(2,5)!)
    #         AND EVERY CODEWORD IN RM(2,5) HAS WEIGHT DIVISIBLE BY 4 (min wt 8, all weights 0 mod 4? Wait: RM(2,5) is doubly even? Check: RM(2,5) has wt(x1 x2) = 8, wt(x1 x2 + x3 x4) = 12, wt(x1 x2 + x3 x4 + x5) = 16 -> ALL weights in RM(2,5) are 0 mod 4!!)
    #         SO v == 0 (mod 4), NEVER 2 (mod 4)!! THAT'S WHY NORM 40 VANISHES!! OH WHAT A GEM!!

    excess = target_norm2 - 32
    assert excess >= 0 and excess % 4 == 0

    # We have 3 types of a (total 126):
    #   type '00': 31 codewords with a_0=0, a_1=0 (both 0,1 in H0)
    #   type '11': 31 codewords with a_0=1, a_1=1 (both 0,1 in H1)
    #   type '01': 64 codewords with one of {0,1} in H0 and one in H1!
    for u in range(excess // 4 + 1):
        rem1 = excess - 4 * u
        for m4 in range(rem1 // 16 + 1):
            rem2 = rem1 - 16 * m4
            if rem2 % 8 != 0:
                continue
            m3 = rem2 // 8
            if u + m4 > 32 or m3 > 32:
                continue
            for v in range(33):
                w_uv = W_rm3[u][v]
                if w_uv == 0:
                    continue
                # Split m3 into m3_0 (on b=0 in H1, size 32-v) and m3_1 (on b=1 in H1, size v)
                # Remember: on H1, a coord with b=0 is +1 (normal) or -3 (if in m3_0);
                # a coord with b=1 is -1 (normal) or +3 (if in m3_1).
                # --- Type '00' (31 codewords: both coords 0,1 in H0!) ---
                for r0 in (0, 1, 2):  # r0 = b_0 + b_1 in H0 (out of u ones and 32-u zeros)
                    if r0 == 2: num0 = w_uv * math.comb(u, 2)
                    elif r0 == 1: num0 = w_uv * u * (32 - u)
                    else: num0 = w_uv * math.comb(32 - u, 2)
                    assert num0 % math.comb(32, 2) == 0
                    cnt_b0 = 31 * (num0 // math.comb(32, 2))
                    if cnt_b0 == 0: continue
                    # On H1, all choices of m3 positions: math.comb(32, m3) (since any coord in H1 can take excess +8 uniquely!)
                    ways_H1 = math.comb(32, m3)
                    # On H0 \ {0,1}: u - r0 positions of +-2, (32 - u) - (2 - r0) positions with b=0
                    # Choose k4 in {0..min(2-r0, m4)} of the b=0 positions in {0,1} to be +-4:
                    rem_u = u - r0
                    rem_z0 = (32 - u) - (2 - r0)
                    for k4 in range(min(2 - r0, m4) + 1):
                        ways_pos0 = math.comb(2 - r0, k4) * math.comb(rem_z0, m4 - k4)
                        if ways_pos0 == 0: continue
                        # Signs on {0,1}: r0 copies of +-2 and k4 copies of +-4
                        mags01 = [2]*r0 + [4]*k4
                        # Remaining +-4 signs on rest of H0: 2^{m4 - k4}
                        ways_r4_signs = 1 << (m4 - k4)
                        # Condition: 2*(eps_sum_01 + eps_sum_rest) + 4*m4 - 2*v + 4*m3 == 0 (mod 8)
                        # Wait: check sign of 4*k4: each +-4 contributes 4 (mod 8) regardless of sign!
                        # So sum(w) mod 8 = s01_2part + 2*eps_sum_rest + 4*m4 - 2*v + 4*m3 == 0 (mod 8)
                        # where s01_2part = sum of the r0 (+-2) terms in {0,1}!
                        # Wait: let's just compute exact s01 = w_0 + w_1 (mod 8) directly:
                        # sum(w) = s01 + 2*eps_sum_rest + 4*(m4 - k4) + (-2*v + 4*m3) (mod 8)!
                        for mask in range(1 << len(mags01)):
                            s01 = 0
                            for idx_m, mag in enumerate(mags01):
                                s01 += mag if ((mask >> idx_m) & 1) else -mag
                            rem_mod8 = (-(s01 + 4*(m4 - k4) - 2*v + 4*m3)) % 8
                            if rem_mod8 % 2 != 0: continue
                            need_mod4 = (rem_mod8 // 2) % 4
                            ways_rest_2 = sign_count_mod4(rem_u, need_mod4)
                            if ways_rest_2:
                                add(s01, cnt_b0 * ways_H1 * ways_pos0 * ways_r4_signs * ways_rest_2)

                # --- Type '11' (31 codewords: both coords 0,1 in H1!) ---
                # On H0, all u positions of +-2 and m4 positions of +-4 are outside {0,1}:
                # Number of valid H0 assignments given (u, m4, v, m3):
                # Need 2*eps_sum_H0 + 4*m4 - 2*v + 4*m3 == 0 (mod 8) <=> eps_sum_H0 == v - 2*(m3 + m4) (mod 4)
                ways_H0_all = math.comb(32 - u, m4) * (1 << m4) * sign_count_mod4(u, (v - 2*(m3 + m4)) % 4)
                if ways_H0_all > 0:
                    for r1 in (0, 1, 2):  # r1 = b_0 + b_1 in H1
                        if r1 == 2: num1 = w_uv * math.comb(v, 2)
                        elif r1 == 1: num1 = w_uv * v * (32 - v)
                        else: num1 = w_uv * math.comb(32 - v, 2)
                        assert num1 % math.comb(32, 2) == 0
                        cnt_b1 = 31 * (num1 // math.comb(32, 2))
                        if cnt_b1 == 0: continue
                        # In {0,1} (inside H1): r1 coords have b=1 (vals: -1 or +3), (2-r1) have b=0 (vals: +1 or -3)
                        # Choose k3_1 in {0..r1} of the b=1 coords to be +3, and k3_0 in {0..(2-r1)} of the b=0 coords to be -3:
                        for k3_1 in range(r1 + 1):
                            for k3_0 in range(2 - r1 + 1):
                                if k3_1 + k3_0 > m3: continue
                                rem_m3 = m3 - k3_1 - k3_0
                                if rem_m3 > 30: continue
                                ways_H1_pos = math.comb(r1, k3_1) * math.comb(2 - r1, k3_0) * math.comb(30, rem_m3)
                                s01 = k3_1 * 3 + (r1 - k3_1) * (-1) + k3_0 * (-3) + (2 - r1 - k3_0) * 1
                                add(s01, cnt_b1 * ways_H0_all * ways_H1_pos)

                # --- Type '01' (64 codewords: one of {0,1} in H0, the other in H1!) ---
                # By transitivity of Stab(a) on H0 x H1, independent fractions u/32 on H0 and v/32 on H1!
                for b_h0 in (0, 1):
                    for b_h1 in (0, 1):
                        num01 = w_uv * (u if b_h0 else 32 - u) * (v if b_h1 else 32 - v)
                        assert num01 % (32 * 32) == 0
                        cnt_b01 = 64 * (num01 // (32 * 32))
                        if cnt_b01 == 0: continue
                        # Coord in H1: if b_h1==1 -> {-1 (j3=0), +3 (j3=1)}; if b_h1==0 -> {+1 (j3=0), -3 (j3=1)}
                        for j3 in (0, 1):
                            if j3 > m3 or (m3 - j3) > 31: continue
                            w_h1 = (3 if b_h1 else -3) if j3 else (-1 if b_h1 else 1)
                            ways_H1_01 = math.comb(31, m3 - j3)
                            # Coord in H0: if b_h0==1 -> {+2, -2}; if b_h0==0 -> {0 (j4=0), +4/-4 (j4=1)}
                            if b_h0 == 1:
                                rem_u = u - 1
                                ways_r4 = math.comb(32 - u, m4) * (1 << m4)
                                for w_h0 in (-2, 2):
                                    # sum(w) mod 8: w_h0 + 2*eps_rest + 4*m4 - 2*v + 4*m3 == 0 (mod 8)
                                    rem_mod8 = (-(w_h0 + 4*m4 - 2*v + 4*m3)) % 8
                                    if rem_mod8 % 2 != 0: continue
                                    ways_rest_2 = sign_count_mod4(rem_u, (rem_mod8 // 2) % 4)
                                    if ways_rest_2:
                                        add(w_h0 + w_h1, cnt_b01 * ways_H1_01 * ways_r4 * ways_rest_2)
                            else:
                                # b_h0 == 0: either j4=0 (w_h0 = 0) or j4=1 (w_h0 = +-4)
                                for j4 in (0, 1):
                                    if j4 > m4 or (m4 - j4) > (31 - u): continue
                                    ways_r4_rest = math.comb(31 - u, m4 - j4) * (1 << (m4 - j4))
                                    w_h0_opts = (-4, 4) if j4 else (0,)
                                    # Note: +-4 contributes 4 mod 8, total 4*m4 mod 8 regardless!
                                    rem_mod8 = (-(4*m4 - 2*v + 4*m3)) % 8
                                    if rem_mod8 % 2 != 0: continue
                                    ways_rest_2 = sign_count_mod4(u, (rem_mod8 // 2) % 4)
                                    if ways_rest_2:
                                        for w_h0 in w_h0_opts:
                                            add(w_h0 + w_h1, cnt_b01 * ways_H1_01 * ways_r4_rest * ways_rest_2)
    return by_s01

for n2 in (32, 40, 48):
    dist = count_shell_and_proj(n2)
    tot = sum(dist.values())
    print(f"\n=== EXACT COMBINATORIAL SHELL ||w||^2 = {n2} in Lambda_6 ===")
    print(f"  Total |R_{n2}| = {tot:,}")
    if n2 == 32:
        assert tot == 9694080, f"Mismatch: {tot}"
        # Check exact R_32 pair counts: <u0, v> = 4*s01 => cos = s01 / 8!
        assert dist[8] == 1 and dist[-8] == 1
        assert dist[4] == 5208 and dist[2] == 666624 and dist[1] == 2097152 and dist[0] == 4156110
        print("  [EXACT MATCH!] Matches tau=9,694,080 and ALL R_32 7-design pair counts (1, 5208, 666624, 2097152, 4156110)!!")
    elif n2 == 40:
        assert tot == 0, f"Expected 0, got {tot}"
        print("  [EXACT MATCH!] Direct combinatorial proof that |R_40(BW_64)| = 0 (Cao et al. norm-40 gap)!!")
    elif n2 == 48:
        assert tot == 89754255360, f"Mismatch vs modular form: {tot}"
        print("  [EXACT MATCH!] Matches M_32^+(Gamma_0(2)) theta series |R_48| = 89,754,255,360 IDENTICALLY!!")
        print("  Exact per-u_0 cross-shell counts n_k = #{w in R_48 : <u_0, w> = 4k}:")
        for k in sorted(dist.keys()):
            if k >= 0:
                assert dist[k] == dist[-k], f"Asymmetry at k={k}"
                print(f"    k = +-{k} (<u,w> = +-{4*k:2d}, ||w-u||^2 = {80-8*k:2d}, cos = {k}/(4*sqrt(6)) = {k/(4*math.sqrt(6)):.6f}): {dist[k]:,}")
        # Verify ALL FOUR spherical 7-design moments!
        # cos^2 = k^2 / 96!
        N48 = tot
        tau = 9694080
        # Check M_6 / N48 == 72!
        assert (tau * dist[6]) % N48 == 0 and (tau * dist[6]) // N48 == 72
        print(f"  [PASS] M_6 / |R_48| = tau * n_6 / |R_48| = {(tau * dist[6]) // N48} == 72 EXACTLY!!")
        # Check 7-design moments of R_48 with respect to fixed u_0 (since R_48 is ALSO a 7-design!):
        for deg, expected_ratio in [(0, Fraction(1, 1)), (2, Fraction(1, 64)), (4, Fraction(3, 64*66)), (6, Fraction(15, 64*66*68))]:
            mom = sum(Fraction(cnt) * (Fraction(k * k, 96) ** (deg // 2)) for k, cnt in dist.items())
            assert mom == expected_ratio * N48, f"7-design moment {deg} failed: {mom} != {expected_ratio * N48}"
        print("  [PASS] ALL FOUR spherical 7-design moments (deg 0, 2, 4, 6) verified IDENTICALLY in exact Q arithmetic!!")
        # Also print the implied exact (R_48, R_48) count at cos=2/3 (k=8, ||w1-w2||^2=32):
        # M_4 = tau * dist[4], so per w in R_48 average count at cos=2/3 is tau * dist[4] / N48!
        avg_48_48_cos23 = Fraction(tau * dist[4], N48)
        print(f"  Exact (R_48, R_48) mean pair count at cos=2/3 (||w1-w2||^2=32): {avg_48_48_cos23} = {float(avg_48_48_cos23):.6f}")
        out_json = {
            "tau_R32": tau,
            "N_R48": N48,
            "N_R56": 10164979630080,
            "R32_R48_per_u": {str(k): dist[k] for k in sorted(dist.keys()) if k >= 0},
            "R32_R48_per_w_avg": {str(k): str(Fraction(tau * dist[k], N48)) for k in sorted(dist.keys()) if k >= 0},
            "R48_R48_cos23_avg": str(avg_48_48_cos23),
            "seven_design_proof": res_7d,
        }
        (OUT_DIR / "bw64_exact_shell_and_cross_pairs.json").write_text(json.dumps(out_json, indent=2))
        print(f"  Saved {OUT_DIR / 'bw64_exact_shell_and_cross_pairs.json'}")
