# Reproducibility Artifact — Quantization Locks What Covering Breaks: Local Crystallization of $E_8$ and Strict Lattice Optimality of $BW_{16}$ and $\Lambda_{24}$

This directory is the standalone, CPU-only reproducibility package accompanying `main.tex`. Every verification script resolves paths relative to this directory (`Path(__file__).resolve().parent`).

## Quickest Independent Verification — ALL FOUR THEOREMS (Zero Third-Party Dependencies, ~15 s)

To verify **100% of Theorems 1, 2, 3, and 4** ($E_8$ local crystallization, Universal Multi-Shell Curvature identity, 24D Leech $\Lambda_{24}$ Bonferroni cap bound, and 16D $BW_{16}$ exhaustive Voronoi-1908 + Proposition 4.1 irreducibility) in a single command with **zero third-party packages** and **zero floating-point arithmetic**:

```bash
python3 -S verify_all_stdlib.py
```

Running with `-S` disables `site-packages` completely, proving that only Python standard-library modules (`fractions`, `itertools`, `json`, `multiprocessing`, `os`, `pathlib`, `time`) are used. On 12 CPU cores (`14.51 s` total in the archived receipt `verify_all_stdlib_receipt.json`), `verify_all_stdlib.py` runs:
- **Theorem 1 (`h1_e8_verify_stdlib.py`, `11.66 s`):** all 8 stages below (`7.33 s` symbolic + `0.42 s` vertex + `3.67 s` leaf LDL^T across 46,809 128-bit outward-rounded dyadic checks + $v_8$ negative control).
- **Theorem 2 (`0.000 s`):** exact rational Frobenius-projector curvature identity for $n \in \{2, 8, 16, 24, 32\}$ + $A_2$/$E_8$ checks.
- **Theorem 3 (`0.256 s`):** exact $2^{24}$ Leech coset exhaustion (`16,969,680` facets) + 256-bit (~77-digit) cancellation-free positive-series Bonferroni cap integral certifying $G(\Lambda_{24}) \le 0.067794065493623 < 24/325$ (matching 50-dps `mpmath.iv` to `< 5e-16`), plus negative control rejecting `0.0677`.
- **Theorem 4 (`2.589 s`):** pure-integer HNF basis ($\det = 4096$), exhaustive bit-parallel Voronoi-1908 scan of all `65,535` nonzero cosets (`0.327 s`: `4,320` norm-8 + `61,440` norm-12 = `65,760` facets, `0` norm $\ge 16$), pure-`Fraction` Proposition 4.1(a)–(c) irreducibility proofs (`2.262 s`, including `exact_stab_v12_stdlib.py` in `2.217 s`, proving BOTH $S_{v_8}$ and $S_{v_{12}}$ strictly isotropic), and 256-bit curvature certification, plus negative control rejecting `0.074`.

To run **Theorem 1 alone** (`11.66 s` in archived receipt):

```bash
python3 -S h1_e8_verify_stdlib.py
```

`h1_e8_verify_stdlib.py` verifies all 8 stages of Theorem 1 from first principles:
1. Reconstructs the Bourbaki $E_8$ simple roots, Cartan matrix, even unimodularity, highest root $\theta = (0^6,1,1)$, all 240 roots ($120\,\Phi^+ \cup 120\,\Phi^-$), exact alcove volume $\operatorname{Vol}(\mathcal{A}) = 1/696{,}729{,}600$, covering radius $R_{\text{cov}}(E_8) = 1$, and norm-6 deep-hole gap $\frac{\sqrt{6}}{2} - 1 > 0.22474487$ via pure-integer `isqrt`.
2. Solves the exact `Fraction` Gauss–Jordan linear system ($128$ equations, $36$ unknowns, exact rank $35$, nullspace dimension $1$) proving that $W(E_7)$-invariant symmetric tensors on $\theta^\perp$ are spanned by $I_8 - \frac{1}{2}\theta\theta^\top$.
3. Computes exact rational simplex moments on $\mathcal{A}$ and $F_0$: $G(E_8) = 929/12960$, $A_v = \sqrt{2}/30$ (cross-checked via exact $7 \times 7$ Gram determinant), $\mathbb{E}_{F_0}[\|y\|_2^2] = 281/1296$, $s = 281\sqrt{2}/272160$, pyramid volume check, and $H_v = \frac{1}{544320}(4817\,vv^\top - 562\,I_8)$.
4. Expands and verifies all five spherical $2/4/6$-design polynomial identities identically in $\mathbb{Q}[k_1,\dots,k_8,u_1,\dots,u_8]$ and derives the exact analytic ball-bound coefficients $(12042, 1445, 1124/3, 57804, 1/3)$.
5. Verifies exact $35$-basis independence and $630$-pair bilinear polarization on $\operatorname{Sym}^2_0(\mathbb{R}^8)$, proving $\sum_\Phi (Av)^\top(I_8 - \frac{1}{2}vv^\top)(Av) = 48\operatorname{tr}(A^2)$ and $c(E_8) = 223/40320$.
6. Brackets $\pi$ via Machin's alternating series to width $1\text{ ULP}$ at $2^{-128}$ and certifies the analytic 6-design ball bound $\lambda_{\min}(M(k)) \ge 86{,}620.8986\,\|k\|_2^2$ on $0 < \|k\|_2 \le 11/20$.
7. Replays the exact binary-bisection tree `e8_alcove_cert.json` ($5{,}510$ leaves, exact volume sum $1/696{,}729{,}600$, $309$ ball leaves with exact $\max\|q_j\|_2^2 = 29/96 < 121/400$) and certifies all $46{,}809$ symmetric $8\times 8$ Loewner matrices across the $5{,}201$ exterior leaves via 128-bit exact-integer dyadic outward-rounded $LDL^\top$ (min pivot lower bound `803.57271878 > 0`).
8. Runs a deliberate negative control at alcove vertex $v_8 = (0^6, \frac{1}{2}, \frac{1}{2})$ (exact $\lambda_{\min}(M(v_8)) = 52{,}664$), confirming `mu = 52,663` passes (`D_i.lo = 1.00000000`) and `mu = 52,665` is rejected.

## Live Lean 4 + Mathlib Pure-Kernel Verification

`E8LocalOptimality.lean` (structural framework + frozen Comparator spec), **`E8WeylReduction.lean`** (constructive Conway–Sloane $E_8$ nearest-point reduction + finite $W(E_8)$ Weyl-vector descent discharging `hweyl_reduce_e8` and `inE8_iff_blochForm_zero`), and **`E8UnconditionalCert.lean`** (unconditional pure-kernel discharge of the 180-leaf $E_8$ certificate at the exact frozen spec `r0 = 11/20, c_ball = 86,620, mu = 15,000`, `30.6×` compressed from `5,510` leaves, yielding the **zero-hypothesis** full-$\mathbb{R}^8 \setminus E_8$ strict positive definiteness theorem) compile cleanly under Lean `4.36.0` (`leanprover/lean4:v4.36.0`) and Mathlib `v4.36.0`:

```bash
# In a working copy containing E8LocalOptimality.lean, E8LocalOptimalitySpec.lean,
# E8WeylReduction.lean, E8UnconditionalCert.lean, comparator_challenge.json,
# lean-toolchain, and lakefile.toml:
lake exe cache get
lake build E8LocalOptimality E8LocalOptimalitySpec E8WeylReduction
# Full zero-hypothesis pure-kernel R^8 \ E_8 Bloch-Hessian discharge (~6.7 min unloaded, 5.21 GiB RSS):
lake build E8UnconditionalCert
# Optional external kernel comparator audit (when `comparator`, `lean4export`, `landrun` are on PATH):
# lake env comparator comparator_challenge.json
```

All 9 theorems in `E8LocalOptimality.lean` match `E8LocalOptimalitySpec.lean` verbatim with zero signature drift. `E8WeylReduction.lean` (`1,676` lines, `14.68 s` wall) discharges `hweyl_reduce_e8` and `inE8_iff_blochForm_zero`, and `E8UnconditionalCert.lean` (`8,396` lines) unconditionally discharges Lemma 3.2 (`e8_analytic_ball_bound`), Lemma 3.5 (`ldlt_outward_sound`), `e8_cert_tree_valid_mu15000`, `e8_alcove_coercivity_unconditional_mu15000`, `e8_alcove_strict_pd_unconditional_mu15000`, **`e8_bloch_hessian_spd_unconditional_mu15000`**, and **`e8_bloch_hessian_spd_outside_e8_mu15000`** (`∀ k u, ¬ InE8 k → u ≠ 0 → 0 < blochForm E8PhiPos k u`, **zero remaining hypotheses**) inside Lean 4's pure kernel (`decide +kernel`, zero `native_decide`, zero `sorry`, axioms strictly `[propext, Classical.choice, Quot.sound]`), passing `audit_lean_proof.py --run-lean --vacuity-check` (`0 errors, 0 warnings`). See [`SCOPE.md`](SCOPE.md) for the exact boundary.

## Complete File Manifest

| File | Role | Dependencies |
| :--- | :--- | :--- |
| `verify_all_stdlib.py` | **Unified primary** zero-dependency, zero-float verifier for **ALL FOUR THEOREMS (1–4) + Prop. 4.1(c)** (`14.51 s`, negative controls on Thms 1, 3, 4) | **Python stdlib only (`-S`)** |
| `exact_stab_v12_stdlib.py` | Zero-dependency, zero-float proof of Proposition 4.1(c) ($\operatorname{Stab}(v_{12}) \cong \operatorname{Sp}_6(\mathbb{F}_2)$ irreducible on $v_{12}^\perp$, exact $\mathbb{Q}$-rank `135/136`, proving $S_{v_{12}}$ strictly isotropic) | **Python stdlib only (`-S`)** |
| `stab_v12_4gens.json` | Four exact integer matrices ($4 S_k \in \mathbb{Z}^{16\times 16}$) generating $\operatorname{Stab}_{\operatorname{Aut}(BW_{16})}(v_{12})$ irreducibility | Data artifact |
| `verify_all_stdlib_receipt.json` | Execution receipt emitted by `python3 -S verify_all_stdlib.py` | Generated receipt |
| `e8_alcove_cert.json` | Serialized exact binary-bisection tree (`5,510` leaves, `r0 = 11/20`, `mu = 15000`, `66.4 KB`) | Data artifact |
| `h1_e8_verify_stdlib.py` | Zero-dependency, zero-float end-to-end verifier for 100% of Theorem 1 (8 stages: exact algebra + 128-bit dyadic $LDL^\top$) | **Python stdlib only (`-S`)** |
| `h1_e8_verify_cert.py` | Independent cross-check replay verifier (30–50 dps `mpmath.iv` Interval Cholesky, `221.68 s`) | `mpmath` |
| `h1_e8_symbolic_proof.py` | Independent SymPy cross-check of $E_8$ derivations + index-2 periodic $D_8$ MC sanity check (§3.5) | `sympy`, `mpmath`, `numpy` |
| `h1_e8_generate_cert.py` | Untrusted floating-point generator that builds `e8_alcove_cert.json` | `sympy`, `numpy` |
| `E8LocalOptimality.lean` | **Kernel-verified** Lean 4.36 + Mathlib `v4.36.0` structural formalization (`9` theorems, `0` errors, `[propext, Classical.choice, Quot.sound]`, vacuity-checked) | Lean `4.36.0` + Mathlib `v4.36.0` |
| `E8WeylReduction.lean` | **Kernel-verified** Lean 4.36 affine-Weyl alcove reduction (`1,676` lines, `14.68 s` wall): constructive Conway–Sloane $E_8$ nearest-point optimality, algebraic root classification, finite $W(E_8)$ Weyl-vector descent, Kac-mark alcove inversion (`hweyl_reduce_e8`, `inE8_iff_blochForm_zero`) | Lean `4.36.0` + Mathlib `v4.36.0` |
| `E8UnconditionalCert.lean` | **Zero-hypothesis pure-kernel** Lean 4.36 discharge of full-$\mathbb{R}^8 \setminus E_8$ Bloch-wave positivity (`8,396` lines, `r0=11/20, mu=15000`, Lemma 3.2 + Lemma 3.5 + 180-leaf 1,575-matrix FWHT/`decide +kernel` + `E8WeylReduction` import, zero `native_decide`, zero `sorry`, `5.21 GiB` RSS) | Lean `4.36.0` + Mathlib `v4.36.0` |
| `e8_compact_cert_mu15000.json` | Compressed 180-leaf ($5$ ball + $175$ Loewner) exact rational certificate backing `E8UnconditionalCert.lean` | Data artifact |
| `E8LocalOptimalitySpec.lean` | Frozen `sorry`-stubbed challenge specification matching `E8LocalOptimality.lean` verbatim | Lean `4.36.0` + Mathlib `v4.36.0` |
| `comparator_challenge.json` | `leanprover/comparator` challenge manifest listing all 9 theorems and permitted axioms | `leanprover/comparator` |
| `lean-toolchain` | Pinned Lean toolchain (`leanprover/lean4:v4.36.0`) | Lean 4 / Lake |
| `lakefile.toml` | Pinned Lake manifest targeting Mathlib `v4.36.0` (`E8LocalOptimality` + `E8LocalOptimalitySpec` + `E8WeylReduction` + `E8UnconditionalCert`) | Lean 4 / Lake |
| `lake-manifest.json` | Pinned Lake dependency lockfile for reproducible Mathlib `v4.36.0` builds | Lean 4 / Lake |
| `h2_bw16_leech_optimality.py` | 50-dps outward-rounded Bonferroni cap proof for $\Lambda_{24}$ (Theorem 3), exhaustive Voronoi-1908 classification of $BW_{16}$ (Theorem 4), antithetic strain MC, and 16D periodic probe | `mpmath`, `sympy`, `numpy` |
| `h2_bw16_exact_irred.py` | Exact zero-float symbolic verification of Proposition 4.1 ($\operatorname{Aut}(BW_{16})$ on $\operatorname{Sym}^2_0(\mathbb{R}^{16})$ and $\operatorname{Stab}(v_8)$ on $v_8^\perp$) | `sympy` |
| `h2_exact_irred_receipt.json` | Execution receipt emitted by `h2_bw16_exact_irred.py` | Generated receipt |
| `h3b_32d_highprec.py` | $N = 80{,}000$ certified exact-CVP comparison of $\Lambda(\text{RM}(2,5)) \cong BW_{32}$ vs $\Lambda(\text{QR}_{32})$ (`Conway–Pless C82`) and 4-subset non-isomorphism proof (§5) | `numpy` |
| `h3b_32d_zador_hunt.py` | Initial 32D code search and paired exact-CVP probe (§5) | `numpy` |
| `SCOPE.md` | Explicit Formalization & Verification Scope Card | Documentation |
| `formalization.yaml` | Machine-readable metadata manifest (`v0.4` schema) | Metadata |
| `h1_verify_stdlib_receipt.json` | Execution receipt emitted by `python3 -S h1_e8_verify_stdlib.py` | Generated receipt |

## Reproducing All Theorems & Empirical Cross-Checks

```bash
# 1. Primary zero-dependency end-to-end verifier for ALL FOUR THEOREMS (14.51 s, zero 3rd-party packages):
python3 -S verify_all_stdlib.py

# 2. Independent SymPy cross-check + index-2 periodic D_8 MC sanity check (§3.5, ~18 s):
python3 h1_e8_symbolic_proof.py

# 3. Independent mpmath.iv Interval Cholesky cross-check of Theorem 1 (~222 s):
python3 h1_e8_verify_cert.py

# 4. Exact zero-float algebraic irreducibility of Aut(BW_16) & Stab(v_8) (~0.5 s):
python3 h2_bw16_exact_irred.py

# 5. Theorem 3 (50-dps Bonferroni proof for Lambda_24) + Theorem 4 (BW_16 Voronoi exhaustion) + 16D MC/probes:
python3 h2_bw16_leech_optimality.py

# 6. Section 5 negative 32D result (N = 80,000 certified exact CVP, ~106 s):
python3 h3b_32d_highprec.py
```
