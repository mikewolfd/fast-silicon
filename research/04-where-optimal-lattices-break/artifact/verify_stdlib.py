#!/usr/bin/env python3
"""
Zero-Dependency, Zero-Float Pure-Stdlib Verifier (`python3 -S`) for Paper #4:
"Where Optimal Lattices Break"

Verifies with ZERO third-party packages and ZERO floating-point arithmetic:
  1. E_8 L^p exact rational moments M_0..M_180 (strict log-convexity, p=2 match
     223/40320, p=4 match 77059/9979200, and exact Q sign flip c_140 > 0 > c_142).
  2. BW_16 Proposition (S_{v12} Strict Isotropy): Stab_{Aut(BW_16)}(v_12) acts
     absolutely irreducibly on v_12^perp (exact Q-rank [16, 60, 99, 129, 135]/136
     via 4 explicit integer matrices in stab_v12_4gens.json).
  3. BW_16 exact rational Voronoi moments: theta_8 + theta_12 == 1, exact parity
     U_pyr == U_Pook_Kolb = 207049815983/4287303820800 (0 discrepancy), exact
     prime-11 cancellation, exact c(BW_16)/sqrt(2) = 4169244829/6052664217600 > 0.
  4. BW_32 exact irreducibility on Sym^2_0(R^32) (dim = 527): RM(2,5) sign flips
     split 496 distinct 1D characters, AGL(5,2) is 2-transitive on all 992 ordered
     pairs, and B_H = I_8 otimes (H_4 / 2) in Aut(BW_32) conjugates diag((-1)^{i_0})
     to pure off-diagonal P_{xor 1}.
  5. L_5 = L_0 + sum_{j=1}^5 Z(2u_j) = sqrt(8)*Lambda_{B+}(eBCH[32,21,6]^perp)^* exact
     GF(32) coset structure (where eBCH[32,21,6]^perp = span{1, Tr(ax), Tr(bx^3)} is
     the Gold-x^3 [32,11,12] dual-BCH code): all 31 nonzero cosets have exact Hamming
     distance d_H = 6 (A_6 = 32), subgroup closure 2*(2u_j) in 4D_32 subset L_0,
     pairwise disjoint cosets, and exact tau = 31,744.
  6. L_5 exact full automorphism group |Aut(L_5)| = 10,158,080 (zero non-monomial
     automorphisms), Gold-x^3 vs narrow-sense eBCH[32,11,12] non-equivalence,
     exact 2-irrep splitting Sym^2_0(R^32) = D_0(31) (+) O(496), exact two-eigenvalue
     Hessian formulas, and 4/4 negative controls (`verify_l5_aut_irreps_stdlib.py`).
  7. Leech Lambda_24 exact p -> inf deep-hole limit (Siegel mass M_24, all 23 Niemeier
     Coxeter-number laws, theta_6^(inf) > 1/12, curvature limit +0.03814 > 0, 3 explicit
     Golay deep-hole exact-CVP checks), exact pure-Q U_12/U_16 harmonic branching tensors
     matching `exact_harmonic_branching_q.json`, and 4/4 negative controls
     (`verify_leech_deep_hole_stdlib.py`).
  8. Narrow-sense sister twin L_5^(x^5) = sqrt(8)*Lambda_{B+}(eBCH_ns[32,11,12])^*:
     exact coset structure, full 2^{21} weight enumerator & all-orders isospectrality
     Theta_{L_5^(x^5)} == Theta_{L_5}, exact |Aut| = 10,158,080 (monomial only),
     Sym^2_0 = D_0(31) (+) O(496), unconditional non-isometry L_5^(x^5) != L_5
     (0 vs 992 global 5-subsets of multiplicity 5), and 5/5 negative controls
     (`verify_l5_x5_sister_stdlib.py`).
"""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def check_e8_lp_moments():
    t0 = time.perf_counter()
    data = json.loads((HERE / "e8_exact_even_moments.json").read_text())
    M = {int(r["p"]): Fraction(int(r["num"]), int(r["den"])) for r in data}
    assert len(M) == 91 and min(M) == 0 and max(M) == 180
    assert M[0] == 1
    assert M[2] == Fraction(929, 1296)
    c2 = Fraction(2, 560) * (8 * M[0] - 9 * M[2])
    c4 = Fraction(4, 560) * (8 * M[2] - 9 * M[4])
    c6 = Fraction(6, 560) * (8 * M[4] - 9 * M[6])
    c8 = Fraction(8, 560) * (8 * M[6] - 9 * M[8])
    c140 = Fraction(140, 560) * (8 * M[138] - 9 * M[140])
    c142 = Fraction(142, 560) * (8 * M[140] - 9 * M[142])
    assert c2 == Fraction(223, 40320)
    assert c4 == Fraction(77059, 9979200)
    assert c6 == Fraction(24383, 2995200)
    assert c8 == Fraction(705948959, 91945854000)
    assert c140 > 0 and c142 < 0
    # Strict monotonicity of M_p / M_{p-2} (Cauchy-Schwarz / log-convexity)
    ratios = [M[p] / M[p - 2] for p in range(2, 182, 2)]
    assert all(ratios[i] < ratios[i + 1] for i in range(len(ratios) - 1))
    assert ratios[69] < Fraction(8, 9) < ratios[70]  # p=140 vs p=142
    dt = time.perf_counter() - t0
    print(f"[PASS 1/8] E_8 exact rational L^p moments (91 moments, c_2=223/40320, c_140>0>c_142) [{dt:.3f}s]")
    return {"moments": len(M), "c2": str(c2), "c140_pos": True, "c142_neg": True, "seconds": round(dt, 4)}


def check_bw16_isotropy_and_moments():
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-S", "-B", str(HERE / "exact_stab_v12_stdlib.py")],
        capture_output=True, text=True, check=True,
    )
    assert "Proposition 4.1(c) CERTIFIED" in res.stdout
    dt_iso = time.perf_counter() - t0

    t1 = time.perf_counter()
    f12 = json.loads((HERE / "f12_exact_moments.json").read_text())
    theta12 = Fraction(f12["theta_12_exact"])
    assert theta12 == Fraction(58176427, 1751349600)
    theta8 = Fraction(f12["theta_8_exact"])
    assert theta8 == 1 - theta12 == Fraction(1693173173, 1751349600)
    Ey12 = Fraction(f12["Ey2_12_int_exact"])
    assert Ey12 == Fraction(245855135, 349058562)
    Ey8 = Fraction(f12["Ey2_8_int_from_pk"])
    assert Ey8 == Fraction(126880298350, 86351831823)
    U_pyr = (theta8 * (2 + Ey8) + theta12 * (3 + Ey12)) / 72
    U_pk = Fraction(207049815983, 4287303820800)
    assert U_pyr == U_pk
    # Prime-11 cancellation check
    t12_term = theta12 * (3 + Ey12)
    t8_term = theta8 * (2 + Ey8)
    assert t12_term.denominator % 11 == 0
    assert U_pk.denominator % 11 == 0
    assert t8_term.denominator % 11 != 0
    # Theorem 2 exact c(BW_16) / sqrt(2)
    # In det=1 coords, rho_bar^2 = (2*theta8 + 3*theta12) / (2*sqrt(2)) = (2 + theta12) * sqrt(2) / 4
    # c(BW_16) = (2*17)/(16*15) * [ (32/(17*18))*rho_bar^2 - G ]
    rho_bar_over_sqrt2 = (2 * theta8 + 3 * theta12) / 4
    c_over_sqrt2 = Fraction(34, 240) * (Fraction(32, 306) * rho_bar_over_sqrt2 - U_pk)
    assert c_over_sqrt2 == Fraction(4169244829, 6052664217600)
    assert c_over_sqrt2 > 0
    dt_mom = time.perf_counter() - t1
    print(f"[PASS 2/8] BW_16 Prop 4.1(c) S_{{v12}} strict isotropy (python3 -S, rank 135/136) [{dt_iso:.3f}s]")
    print(f"[PASS 3/8] BW_16 exact rational moments, U_pyr==U_pk, prime-11 cancel, c>0 [{dt_mom:.3f}s]")
    return {
        "iso_seconds": round(dt_iso, 4),
        "mom_seconds": round(dt_mom, 4),
        "theta_12": str(theta12),
        "c_over_sqrt2": str(c_over_sqrt2),
    }


def _build_rm25():
    rows = [[1] * 32]
    for deg in (1, 2):
        for comb in combinations(range(5), deg):
            rows.append([1 if all((i >> k) & 1 for k in comb) else 0 for i in range(32)])
    return rows


def _in_L0(v, G25):
    p = v[0] & 1
    if any((x & 1) != p for x in v):
        return False
    w = [x - p for x in v]
    b = [(x >> 1) & 1 for x in w]
    for row in G25:
        if sum(a * c for a, c in zip(b, row)) & 1:
            return False
    z = [(x - 2 * c) >> 2 for x, c in zip(w, b)]
    return (sum(z) & 1) == 0


def check_bw32_irreducibility_pure_stdlib():
    t0 = time.perf_counter()
    G25 = _build_rm25()
    gens = [[1] * 32] + [[2 * c for c in row] for row in G25]
    for j in range(1, 32):
        v = [0] * 32
        v[0] = 4
        v[j] = 4
        gens.append(v)
    v8 = [0] * 32
    v8[0] = 8
    gens.append(v8)
    assert all(_in_L0(g, G25) for g in gens)

    # Step 1: RM(2,5) sign flips preserve L_0 and yield 496 distinct nontrivial 1D chars
    for row in G25:
        signs = [1 - 2 * c for c in row]
        for g in gens:
            assert _in_L0([s * x for s, x in zip(signs, g)], G25)
    chars = set()
    for i in range(32):
        for j in range(i + 1, 32):
            ch = tuple(row[i] ^ row[j] for row in G25)
            assert any(ch)
            chars.add(ch)
    assert len(chars) == 496

    # Step 2: AGL(5,2) preserves L_0 and is 2-transitive on all 992 ordered pairs
    agl_gens = [[i ^ (1 << b) for i in range(32)] for b in range(5)]
    for b1 in range(5):
        for b2 in range(5):
            if b1 != b2:
                agl_gens.append([i ^ (((i >> b2) & 1) << b1) for i in range(32)])
    for perm in agl_gens:
        for g in gens:
            assert _in_L0([g[perm[k]] for k in range(32)], G25)
    visited = {(0, 1)}
    q = [(0, 1)]
    while q:
        a, b = q.pop()
        for perm in agl_gens:
            nxt = (perm[a], perm[b])
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    assert len(visited) == 992

    # Step 3: B_H = I_8 otimes (H_4 / 2) is exact orthogonal automorphism of L_0
    # and conjugates diag((-1)^{i_0}) directly to pure off-diagonal P_{xor 1}.
    H4 = [
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
    ]
    for g in gens:
        out = [0] * 32
        for blk in range(8):
            base = 4 * blk
            for r in range(4):
                s = sum(H4[r][c] * g[base + c] for c in range(4))
                assert s % 2 == 0
                out[base + r] = s // 2
        assert _in_L0(out, G25)
    # Check 4x4 block identity: (H4/2) * diag(1,-1,1,-1) * (H4/2)^T == P_{xor 1}
    D4 = [1, -1, 1, -1]
    for r in range(4):
        for c in range(4):
            val = sum(H4[r][k] * D4[k] * H4[c][k] for k in range(4))
            assert val == (4 if c == (r ^ 1) else 0)
    dt = time.perf_counter() - t0
    print(f"[PASS 4/8] BW_32 exact Sym^2_0(R^32) irreducibility (dim=527, pure stdlib) [{dt:.3f}s]")
    return {"dim": 527, "chars": 496, "pairs": 992, "seconds": round(dt, 4)}


def _gf32_mul(a, b):
    res = 0
    for _ in range(5):
        if b & 1:
            res ^= a
        hi = a & 16
        a = (a << 1) & 31
        if hi:
            a ^= 0b00101
        b >>= 1
    return res


def _gf32_pow(a, e):
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = _gf32_mul(res, base)
        base = _gf32_mul(base, base)
        e >>= 1
    return res


def _gf32_trace(a):
    t = a
    acc = a
    for _ in range(4):
        t = _gf32_mul(t, t)
        acc ^= t
    return acc & 1


def check_l5_ebch_structure_pure_stdlib():
    t0 = time.perf_counter()
    G25 = _build_rm25()
    u_gens = [
        [_gf32_trace(_gf32_mul(1 << bit, _gf32_pow(x, 11))) for x in range(32)]
        for bit in range(5)
    ]
    assert [sum(u) for u in u_gens] == [16, 16, 16, 16, 16]
    shifts = []
    for mask in range(32):
        s = [0] * 32
        for b in range(5):
            if (mask >> b) & 1:
                for i in range(32):
                    s[i] += 2 * u_gens[b][i]
        shifts.append(s)
    # Subgroup closure & pairwise disjointness mod L_0
    assert _in_L0(shifts[0], G25)
    for b in range(5):
        assert _in_L0([4 * x for x in u_gens[b]], G25)
    for i in range(32):
        for j in range(i + 1, 32):
            assert not _in_L0([a - b for a, b in zip(shifts[i], shifts[j])], G25)
    for i in range(32):
        for j in range(32):
            diff = [a - b - c for a, b, c in zip(shifts[i], shifts[j], shifts[i ^ j])]
            assert _in_L0(diff, G25)
    # Bit-parallel RM(2,5) codeword enumeration to verify d_H = 6 and A_6 = 32 on all 31 cosets
    G25_masks = [sum(bit << i for i, bit in enumerate(row)) for row in G25]
    cw_masks = [0]
    for m in G25_masks:
        cw_masks.extend([c ^ m for c in cw_masks])
    assert len(cw_masks) == 65536
    u_masks = [sum(bit << i for i, bit in enumerate(u)) for u in u_gens]
    tau_total = 0
    for mask in range(1, 32):
        um = 0
        for b in range(5):
            if (mask >> b) & 1:
                um ^= u_masks[b]
        min_d = 32
        a6 = 0
        for c in cw_masks:
            d = (c ^ um).bit_count()
            if d < min_d:
                min_d = d
                a6 = 1
            elif d == min_d:
                a6 += 1
        assert min_d == 6 and a6 == 32
        tau_total += a6 * 32
    assert tau_total == 31744
    dt = time.perf_counter() - t0
    print(f"[PASS 5/8] L_5 = L_0 + sum Z(2u_j) = sqrt(8)*Lambda_{{B+}}(eBCH[32,21,6]^perp)^* exact index-32 group, 31/31 d_H=6 (A_6=32), tau=31,744 [{dt:.3f}s]")
    return {"index": 32, "cosets_dH6": 31, "A6": 32, "tau": tau_total, "seconds": round(dt, 4)}


def check_l5_aut_and_irreps_pure_stdlib():
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-S", "-B", str(HERE / "verify_l5_aut_irreps_stdlib.py")],
        capture_output=True, text=True, check=True,
    )
    assert "ALL 6 CLASS-A ZERO-FLOAT PURE-STDLIB CHECKS PASSED" in res.stdout
    dt = time.perf_counter() - t0
    print(f"[PASS 6/8] L_5 exact |Aut(L_5)|=10,158,080 (monomial only), Gold-x^3!=ns-eBCH, Sym^2_0=D_0(31)(+)O(496), 4/4 NCs [{dt:.3f}s]")
    return {
        "aut_order": 10158080,
        "irrep_dims": [31, 496],
        "dim_End": 2,
        "monomial_only": True,
        "negative_controls": 4,
        "seconds": round(dt, 4),
    }


def check_leech_deep_hole_and_harmonics_pure_stdlib():
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-S", "-B", str(HERE / "verify_leech_deep_hole_stdlib.py")],
        capture_output=True, text=True, check=True,
    )
    assert "ALL PURE-STDLIB ZERO-FLOAT CHECKS + 4 NEGATIVE CONTROLS PASSED" in res.stdout
    dt = time.perf_counter() - t0
    print(f"[PASS 7/8] Lambda_24 exact p->inf Case A (Siegel M_24, 23 Niemeier, theta_6^(inf)>1/12, +0.03814>0) + pure-Q U_12/U_16 branching, 4/4 NCs [{dt:.3f}s]")
    return {
        "theta6_inf": "775607743029880384086470706/6302523225223689273758408905",
        "curvature_limit": "6009539382269750670558479134/157563080630592231843960222625",
        "explicit_deep_holes_verified": 3,
        "harmonic_branching_json_matched": True,
        "negative_controls": 4,
        "seconds": round(dt, 4),
    }


def check_l5_x5_sister_pure_stdlib():
    t0 = time.perf_counter()
    res = subprocess.run(
        [sys.executable, "-S", "-B", str(HERE / "verify_l5_x5_sister_stdlib.py")],
        capture_output=True, text=True, check=True,
    )
    assert "ALL 6 CLASS-A ZERO-FLOAT PURE-STDLIB CHECKS PASSED" in res.stdout
    dt = time.perf_counter() - t0
    print(f"[PASS 8/8] L_5^(x^5) non-isometric isospectral twin (|Aut|=10,158,080, 0 vs 992 5-subsets, 5/5 NCs) [{dt:.3f}s]")
    return {
        "aut_order": 10158080,
        "irrep_dims": [31, 496],
        "exact_isospectrality": True,
        "non_isometry_proved": True,
        "global_w12_5subset_mult5_ns_vs_gold": [0, 992],
        "negative_controls": 5,
        "seconds": round(dt, 4),
    }


def main():
    t0 = time.perf_counter()
    print("=" * 84)
    print("PAPER #4 ZERO-DEPENDENCY, ZERO-FLOAT PURE-STDLIB VERIFIER (`python3 -S -B`)")
    print("=" * 84)
    receipt = {
        "python_S_zero_third_party": True,
        "e8_lp_moments": check_e8_lp_moments(),
        "bw16_isotropy_and_moments": check_bw16_isotropy_and_moments(),
        "bw32_irreducibility": check_bw32_irreducibility_pure_stdlib(),
        "l5_ebch_structure": check_l5_ebch_structure_pure_stdlib(),
        "l5_aut_and_irreps": check_l5_aut_and_irreps_pure_stdlib(),
        "leech_deep_hole_and_harmonics": check_leech_deep_hole_and_harmonics_pure_stdlib(),
        "l5_x5_sister_twin": check_l5_x5_sister_pure_stdlib(),
    }
    receipt["total_seconds"] = round(time.perf_counter() - t0, 3)
    (HERE / "verify_stdlib_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("=" * 84)
    print(f"ALL 8 ZERO-FLOAT PURE-STDLIB CHECKS PASSED in {receipt['total_seconds']:.3f}s!")
    print("=" * 84)


if __name__ == "__main__":
    main()
