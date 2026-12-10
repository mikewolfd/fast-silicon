# Wave 2B (`fs-bi2s`) — Adversarial Blind Referee Report (Layer D Audit)

**Auditor Role:** Fresh-Context Adversarial Blind Referee (Layer D Semantic & Mathematical Fidelity Audit)  
**Scope:** 5 pure-kernel Lean 4.36 formalization suites (`77` frozen theorems total) across Papers #3, #4, #6, #7, and #8  
**Protocol Executed:** Strict Two-Phase Blind Audit (Phase A/B) followed by Fresh-Context Phase-C Post-Repair Blind Re-Audit — Phase 1 read *only* comment-stripped Lean files in `scratch/thm_4d_lean4/verify/stripped_bi2s/` (0 `lake`/`lean` invocations, 0 source documents touched) and back-translated all 77 signatures + all supporting definitions; Phase 2 compared Phase 1 blind back-translations against ground-truth `.tex` / `.md` / `.py` sources; Phase C re-audited the 3 repaired theorems (`#6`, `#19`, `#74`) and `crcCalibrateRightContSup` blindly from refreshed comment-stripped files before verifying against source papers and Wave 1 (`Thm4D1Spec.lean`).

---

## 1. Executive Verdict & 77/77 Summary Ledger

### Verdict: **`PASS WITH P2 NOTES`** *(Phase-C Post-Repair Sign-Off — all 3 Phase-A/B P1s resolved and verified)*

| Severity | Count | Summary |
| :--- | :---: | :--- |
| **`P0` (Soundness / Math / Vacuity Failure)** | **`0`** | **Zero false statements, zero `0/0` soundness exploits, zero `Nat` underflow bugs, zero `Fin 0` / empty-`Finset` traps, zero sign flips, and zero contradictory hypotheses across all 77 theorems.** |
| **`P1` (Specification Trivialization / Under-Constraint / Severed Proof Chain)** | **`0`** *(3 resolved in Phase C)* | **All 3 Phase-A/B `P1` defects (`P1-1`, `P1-2`, `P1-3`) are fully resolved and verified in Section 5:** `P1-1` (`Paper8OCRDefs.crcCalibrateRightContSup` added and invoked in `split_crc_negative_controls_violate`), `P1-2` (`Paper3CompleteSpec.query_weighted_axis_beats_key_only_witness` now enforces symmetry + PSD on `SigQ, SigK`), and `P1-3` (`Paper3CompleteSpec.wall_b_spherical_cap_covering_floor` now proves $\frac{\pi}{d-1} \le \int_0^\pi (\sin\theta)^{d-2}\,d\theta$ and the normalized cap ratio $\le r^{d-1}/\pi$). |
| **`P2` (Scope-Card Boundaries & Minor Tightening Notes)** | **`12`** | Scope demarcation between proved algebraic/finite cores vs. unformalized continuous/probabilistic/combinatorial steps (`P2-6` narrowed after confirming `Thm4D1Spec.lean:185-238` already formalizes Paper #3 Thm. 5(c)), plus minor definition hygiene (`crcCalibrateLeftCont`/`crcCalibrateRightContSup` ambient `m`, benign `0/0 = 0` boundary in `bhatiaDavisInlierLB`, minor redundant positivity hypothesis, optional universal `e_pc1` strengthening). |

**Bottom Line:** After Phase-C post-repair re-audit, **77/77** Wave 2B theorems pass Layer D semantic and mathematical fidelity verification with **0 `P0`** and **0 `P1`** defects, complementing the 4 mechanical verification layers (77/77 `audit_lean_proof`, 77/77 exhaustive opaque-conclusion vacuity, 77/77 raw kernel `Expr` equality, standard-only axioms, `leanchecker`, `leanchecker-paranoid`, and Rust `nanoda_bin`). Only **12 advisory `P2` / Scope-Card notes** remain for transparent paper/artifact scope documentation.

### Complete 77/77 Theorem Summary Table

| # | Suite | Theorem Name | Phase 1 Blind Status | Phase 2 Source Match | Finding ID(s) |
|---:|---|---|---|---|---|
| 1 | `Paper3Complete` | `gw_exponent_identity_and_bracket` | PASS | Algebraic core of Prop. 2.1 / Lem. A.1(2) | — |
| 2 | `Paper3Complete` | `gw_central_binom_lower_bound` | PASS | Exact induction lemma in Lem. A.1(2) | — |
| 3 | `Paper3Complete` | `gw_cone_chord_angle_identity` | PASS | Exact chord-angle core of Prop. 2.1(b) | — |
| 4 | `Paper3Complete` | `gw_norm_blindness_reversal_and_decay` | PASS | Witness + union-bound limit of Prop. 2.1(c) | `P2-1` |
| 5 | `Paper3Complete` | `query_weighted_axis_orthogonal_factorization` | PASS | Exact finite-sample Cor. 1.1 factorization | — |
| 6 | `Paper3Complete` | `query_weighted_axis_beats_key_only_witness` | **PASS (Phase C)** | Exact Cor. 1.1 witness (sym + PSD enforced) | `P1-2` (resolved) |
| 7 | `Paper3Complete` | `forster_k_subset_gram_eigenvalues` | PASS | Exact eigenvalues & ratio of Thm. 2(a) | `P2-2` |
| 8 | `Paper3Complete` | `gale_cyclic_polytope_realizability` | PASS | Exact separation core of Thm. 2(c) | `P2-3` |
| 9 | `Paper3Complete` | `moment_curve_r4_margin_collapse` | PASS | Exact divided-diff bound of Thm. 2(c) | — |
| 10 | `Paper3Complete` | `mills_ratio_deriv_lt_gaussian` | PASS | Pointwise FTC integrand of Thm. 2(d) | `P2-4` |
| 11 | `Paper3Complete` | `cross_plane_sigma2_inverse_and_psd` | PASS | Exact $2\times 2$ block inverse/SPD of Thm. 3(a) | — |
| 12 | `Paper3Complete` | `gauss_markov_whitened_optimality` | PASS | Exact general Gauss–Markov Thm. 3(b) | — |
| 13 | `Paper3Complete` | `zero_trig_trig_omission_bounds` | PASS | Exact eq. (20) of Thm. 4(b) | — |
| 14 | `Paper3Complete` | `zero_trig_residual_energy_ratios` | PASS | Exact finite-sample eqs. (21)–(22) of Thm. 4(c) | — |
| 15 | `Paper3Complete` | `zero_trig_subspace_variance_collapse` | PASS | Algebraic $(n+2)$-cancel & envelope of Thm. 4(a,c) | `P2-5` |
| 16 | `Paper3Complete` | `softmax_tv_le_tanh_osc_div_four` | PASS | Full sharp TV lemma in App. A.7 | — |
| 17 | `Paper3Complete` | `quant_sketch_noncompounding_error_bound` | PASS | Full exact Thm. 5(a) eq. (23) | `P2-6` |
| 18 | `Paper3Complete` | `group_affine_quantization_l2_bound` | PASS | Full exact Thm. 5(b) eq. (24) | `P2-6` |
| 19 | `Paper3Complete` | `wall_b_spherical_cap_covering_floor` | **PASS (Phase C)** | Full Prop. A.1(b) integral ratio + covering floor | `P1-3` (resolved) |
| 20 | `Paper4Barriers` | `two_half_duality_sum_le_16` | PASS | Full exact Thm. 4A.1 Step 1 | — |
| 21 | `Paper4Barriers` | `flip_cost_lemmas_w3_w4_w5` | PASS | Full exact Thm. 4A.1 Lemmas 2.1–2.3 | — |
| 22 | `Paper4Barriers` | `thm_4a1_pure_w4_covering_radius_le_28` | PASS | Analytic inequalities of Thm. 4A.1 Part 1 | `P2-7` |
| 23 | `Paper4Barriers` | `thm_4a1_sharpened_pure_q_certificate` | PASS | Full exact Thm. 4A.1 Part 2 pure-$\mathbb{Q}$ cert | — |
| 24 | `Paper4Barriers` | `thm_4a1_l5_and_ns_pure_q_bounds` | PASS | Exact $L_5$ & $L_5^{(x^5)}$ rational constants | `P2-7` |
| 25 | `Paper4Barriers` | `thm_4a3_proper_sublattice_floor` | PASS | Monotonicity step of Thm. 4A.3(1) | `P2-8` |
| 26 | `Paper4Barriers` | `thm_4a3_griesmer_trellis_and_seq16_floor` | PASS | Arithmetic & $\cosh$ core of Thm. 4A.3(2) | `P2-8` |
| 27 | `Paper4Barriers` | `aut_symmetrization_w2_dominance` | PASS | Discrete finite-sum Thm. 4A.3(3) | `P2-8` |
| 28 | `Paper4Barriers` | `markov_krein_odd_moment_collapse` | PASS | Full exact Thm. 4A.3(5) pointwise theorem | — |
| 29 | `Paper4Barriers` | `markov_krein_3ball_collapses_to_2ball` | PASS | Full finite-support Thm. 4A.3(5) ($d=1$) | — |
| 30 | `Paper6Alg` | `clifford_A_symmetric_traceless_anticommute` | PASS | Full exact Thm. 4B-iii §3.1 Clifford algebra | — |
| 31 | `Paper6Alg` | `clifford_Sq_involution_traceless_symm` | PASS | Full exact §3.1 $S_q$ involution properties | — |
| 32 | `Paper6Alg` | `clifford_block64_trace_frob_tr4` | PASS | Full exact §3.1 16-block sums | — |
| 33 | `Paper6Alg` | `clifford_exp_closed_form_group_and_ode` | PASS | Full exact §3.1 matrix exp group & ODE | — |
| 34 | `Paper6Alg` | `clifford_exp_exact_unimodular` | PASS | Full exact §3.1 $\det(e^{\varepsilon S_q})=1$ | — |
| 35 | `Paper6Alg` | `clifford_swap_antisymmetry` | PASS | Full exact §3.1 $q \mapsto q+8 \bmod 16$ swap | — |
| 36 | `Paper6Alg` | `antithetic_strain_isometry_and_variance` | PASS | Full exact §3.1 isometry & variance reduction | — |
| 37 | `Paper6Alg` | `eisenstein_ring_and_norm_mult` | PASS | Full exact Thm. 4B-ii §2.1 $\mathbb{Z}[\omega]$ ring | — |
| 38 | `Paper6Alg` | `eisenstein_mod2_frobenius_schur_carry` | PASS | Full exact §2.1 mod-4 Teichmüller carry | — |
| 39 | `Paper6Alg` | `eisenstein_mod_theta3_carry_skips_level1` | PASS | Full exact §2.1 mod-$\theta^3$ carry identity | — |
| 40 | `Paper6Alg` | `eisenstein_coprime_crt_intersection` | PASS | Full exact §2.3 CRT intersection $2L_3 + 3L_4$ | — |
| 41 | `Paper6Alg` | `serre_oesterle_f4_genus_certificate` | PASS | Trig & arithmetic core of §2.2 Thm. 2.1 | `P2-9` |
| 42 | `Paper6Alg` | `bw_trace_zero_strain_curvature_and_quartic` | PASS | Sign equivalence of Paper #6 Thm. 1 + quartic | `P2-9` |
| 43 | `Paper6Alg` | `delta6_hadamard_isometry` | PASS | Exact $\Phi^\top\Phi=2I_{64}$ of Paper #6 Thm. 4(b) | `P2-9` |
| 44 | `Paper6Alg` | `variational_nsm_one_sided_upper_bound` | PASS | Full finite-sample §0.2 variational UB | — |
| 45 | `Paper7MaxSim` | `spherical_cap_chord_identities` | PASS | Full exact E1 Thm. 1 chord identities | — |
| 46 | `Paper7MaxSim` | `spherical_cap_maxsim_upper_bound` | PASS | Full exact E1 Thm. 1 spherical cap bound | — |
| 47 | `Paper7MaxSim` | `spherical_cap_zero_sqrt_predicate_iff` | PASS | Full exact E1 Thm. 1 zero-sqrt predicate | — |
| 48 | `Paper7MaxSim` | `spherical_cap_dominates_all_euclidean_balls` | PASS | Full exact E1 Thm. 2 ball dominance + tangency | — |
| 49 | `Paper7MaxSim` | `ellipsoid_support_bound_sound` | PASS | Full exact T2A Thm. 1 inlier support bound | — |
| 50 | `Paper7MaxSim` | `naive_box_semi_axis_unsound_witness` | PASS | Exact bit-for-bit T2A Prop. 1.1 witness | — |
| 51 | `Paper7MaxSim` | `min_trace_ellipsoid_duality_and_kkt` | PASS | Weak duality + KKT objective of T2A Thm. 1.3 | `P2-10` |
| 52 | `Paper7MaxSim` | `peeled_subspace_oracle_dominates_ellipsoid` | PASS | Fixed-frame T2A Thm. 1.4 dominance | `P2-10` |
| 53 | `Paper7MaxSim` | `gram_le_one_inv_ge_one` | PASS | Full exact T2A Thm. 1.5 PSD inverse lemma | — |
| 54 | `Paper7MaxSim` | `quantized_frame_re_enclosure_sound` | PASS | Full exact T2A Thm. 1.5 re-enclosure | — |
| 55 | `Paper7MaxSim` | `dc_sound_envelopes_and_unsound_trap` | PASS | Full exact T2A Thm. 4.2(2) envelopes & trap | — |
| 56 | `Paper7MaxSim` | `bhatia_davis_variance_inequality` | PASS | Full exact Bhatia–Davis inequality | — |
| 57 | `Paper7MaxSim` | `bhatia_davis_centered_enclosure_lower_bound` | PASS | Full exact T2A Thm. 4.2(3) inner LB | `P2-11` |
| 58 | `Paper7MaxSim` | `single_max_linear_hybrid_impossibility` | PASS | Full exact T2A Thm. 4.2(4) impossibility | — |
| 59 | `Paper7MaxSim` | `dc_maxsim_multi_clause_separation_witness` | PASS | Full exact T2A Thm. 4.2(4) witness | — |
| 60 | `Paper7MaxSim` | `coupon_collector_q4_jensen_and_breakeven` | PASS | Full exact T2A Thm. 2(1)–(4) core | — |
| 61 | `Paper7MaxSim` | `spherical_centroid_norm_variance_and_shortfall` | PASS | Full exact E2 Thm. 1 / T2A Thm. 3(4) | `P2-10` |
| 62 | `Paper7MaxSim` | `popoviciu_spectral_coreset_wall` | PASS | Popoviciu–shift chain of E2 Thm. 4 | `P2-10` |
| 63 | `Paper7MaxSim` | `shifted_lp_self_support_monotone_submodular` | PASS | Full exact E2 Thm. 6 submodularity | — |
| 64 | `Paper8OCR` | `le_cam_silent_recall_floor` | PASS | Full finite-space T2B Thm. 1(1) | `P2-12` |
| 65 | `Paper8OCR` | `emitted_token_blindness_auroc_ceiling` | PASS | Full finite-space T2B Thm. 1(2) | `P2-12` |
| 66 | `Paper8OCR` | `emitted_token_blindness_3point_attainment` | PASS | Full exact T2B Thm. 1(2) 3-pt witness | — |
| 67 | `Paper8OCR` | `emitted_token_blindness_mixture_ceiling` | PASS | Full finite-space T2B Thm. 1(3) | `P2-12` |
| 68 | `Paper8OCR` | `emitted_token_blindness_fpr_and_escalation_floor` | PASS | Full exact T2B Cor. 1.2 (with `hπ1`) | — |
| 69 | `Paper8OCR` | `phi_envelope_boundary_and_monotone` | PASS | Full exact Paper #8 Thm. 1 $\Phi$ properties | — |
| 70 | `Paper8OCR` | `softmax_subset_tv_le_phi_envelope` | PASS | Full exact Paper #8 Thm. 1 sharp TV bound | — |
| 71 | `Paper8OCR` | `single_head_softmax_tv_perturbation` | PASS | Full exact T2B Thm. 1(4) two-leg bound | — |
| 72 | `Paper8OCR` | `gated_attention_output_perturbation_bound` | PASS | Full exact Paper #8 Thm. 1 Step 3 | — |
| 73 | `Paper8OCR` | `split_crc_finite_sample_exchangeable_bound` | PASS | Full exact Paper #8 Thm. 2 finite-sample CRC | `P2-12` |
| 74 | `Paper8OCR` | `split_crc_negative_controls_violate` | **PASS (Phase C)** | Exact `verify_stdlib.py` Neg. Controls 1 & 2 | `P1-1` (resolved) |
| 75 | `Paper8OCR` | `async_ane_overlap_roofline` | PASS | Exact algebraic core of T2B Thm. 2E | `P2-12` |
| 76 | `Paper8OCR` | `raw_multiset_deficit_antitone` | PASS | Full exact T2B Lem. 2.1(1) | — |
| 77 | `Paper8OCR` | `catalan_dyck_subcritical_bound` | PASS | Algebraic Catalan inequality of T2B Lem. 2.2 | `P2-12` |

---

## 2. Phase 1: Per-Suite Strictly Blind Back-Translation & Definition Audit

*Performed strictly on `verify/stripped_bi2s/*Defs.stripped.lean` and `*Spec.stripped.lean` (plus targeted spot checks on `*Proofs.stripped.lean` for flagged witnesses/trivializations) before inspecting any source paper or script.*

### 2.1 Suite 1: `Paper3Complete` (`19` theorems)

**Definitions Audit (`Paper3CompleteDefs.stripped.lean`):**
- `p3Dot`, `p3NormSq`, `p3Norm`: standard Euclidean dot product, squared norm, and $\ell_2$ norm on `Fin d → ℝ`. `p3NormSq ≥ 0` everywhere; `d = 0` yields `0`.
- `p3IsProbDist`: nonnegative, sums to 1 (unused in `Spec`).
- `p3Softmax`: $\exp(z_y)/\sum_{y'} \exp(z_{y'})$; guarded by `[NeZero V]` at every Spec call site so no `0/0`.
- `p3Osc`, `oscOn`: `sup' - inf'` on nonempty `Finset`; guarded by `[NeZero V]` / `hS : S.Nonempty`.
- `p3TVDist`, `tvDistOn`: $\frac{1}{2}\sum |p_y - q_y|$.
- `gwPPlus = (φ + Δθ)/(2π)`, `gwPMinus = (φ - Δθ)/(2π)`, `gwPZero = 1 - φ/π`, `gwExponent = (√p₊ - √p₋)^2`, `gwZ = 1 - gwExponent`. Denominators `2π, π > 0`; under `0 < Δθ ≤ φ ≤ π`, all three probabilities lie in `[0, 1]` and sum to `1`.
- `coneUnit κ μ_hat u = (κ μ_hat + u) / √(κ^2 + 1)`: denominator `≥ 1 > 0`.
- `secondMomentMat`, `quadForm`, `queryWeightedObj`, `perpComponent`: standard matrix/quadratic forms. Note `queryWeightedObj SigQ SigK e = (tr SigQ - eᵀ SigQ e)(tr SigK - eᵀ SigK e)`.
- `forsterKSubsetGram N k M`: diagonal `M`, off-diagonal `M((N-2k)^2 - N)/(N(N-1))`. Denominator nonzero for `N ≥ 2`.
- `galePoly t S x = -∏_{j ∈ S} (x - t j)^2`: for `S = ∅`, evaluates to `-1` (still satisfies theorem 8 cleanly).
- `quarticPoly c0 c1 c2 c3 u4 t = c0 + c1 t + c2 t^2 + c3 t^3 + (1/2) u4 t^4`: explicit factor `1/2` on `u4 t^4`.
- `divDiff4`: standard symmetric 4th divided-difference Lagrange sum; safe under strict ordering `s1 < s2 < s3 < s4 < s5`.
- `sigma2Block`, `sigma2BlockInv`, `whitenedWeight`, `splitDot`, `splitNormSq`, `subspaceVarA`, `subspaceVarB`, `weightedVecSum`, `vecDiamOn`, `restrictedSoftmax`, `tailMass`: all mathematically well-formed; every denominator guarded by positivity/nonemptiness hypotheses in `Spec`.

**Blind Theorem-by-Theorem Audit (`1–19`):**
1. **`gw_exponent_identity_and_bracket`**: For $0 < \Delta\theta \le \phi \le \pi$ and $B \in \mathbb{N}$: proves $Z = p_0 + 2\sqrt{p_+ p_-}$, $E = (\phi - \sqrt{\phi^2 - \Delta\theta^2})/\pi$, $\frac{\Delta\theta^2}{2\pi\phi} \le E \le \frac{\Delta\theta^2}{\pi\phi} \le \frac{\phi}{\pi}$, and $Z^B \le e^{-BE}$. All denominators strictly positive (`φ > 0`), `Z ∈ [0, 1]`, holds at $B = 0$ and $\Delta\theta = \phi = \pi$. **Clean.**
2. **`gw_central_binom_lower_bound`**: For all $m \in \mathbb{N}$, $\frac{1}{4m+1} \le (\binom{2m}{m}/2^{2m})^2$. Holds at $m = 0$ ($1 \le 1$) and all $m \ge 1$. **Clean.**
3. **`gw_cone_chord_angle_identity`**: For unit $\hat\mu, u_1, u_2 \in \mathbb{R}^d$ with $u_1, u_2 \perp \hat\mu$ and any $\kappa \in \mathbb{R}$: `coneUnit` vectors are unit-norm, $1 - v_1 \cdot v_2 = \|u_1 - u_2\|^2/(2(\kappa^2+1))$, $\cos(2\arcsin(\|u_1-u_2\|/(2\sqrt{\kappa^2+1}))) = v_1 \cdot v_2$, and $\frac{2}{\pi}\arcsin(x) \le x$ (convexity of $\arcsin$ on $[0,1]$). Satisfiable for $d \ge 2$. **Clean.**
4. **`gw_norm_blindness_reversal_and_decay`**: Combines (i) existence of unit $q$ and nonzero $k_*, k_{\mathrm{rival}} \in \mathbb{R}^2$ where $q \cdot k_{\mathrm{rival}} < q \cdot k_*$ yet cosine reverses ($q \cdot k_*/\|k_*\| < q \cdot k_{\mathrm{rival}}/\|k_{\mathrm{rival}}\|$), and (ii) for $E_m > 0$ ($m \in \mathrm{Fin}\,k$), $\lim_{B \to \infty} \sum_m e^{-B E_m} = 0$. All norms explicitly positive; note the two conjuncts are decoupled (`P2-1`). **Clean.**
5. **`query_weighted_axis_orthogonal_factorization`**: For unit $e \in \mathbb{R}^d$ and any weighted vector sets $(w_Q, q_i)$, $(w_K, k_j)$, proves $(\sum w_{Q,i} \|q_i^\perp\|^2)(\sum w_{K,j} \|k_j^\perp\|^2) = (\mathrm{tr}\,\Sigma_Q - e^T \Sigma_Q e)(\mathrm{tr}\,\Sigma_K - e^T \Sigma_K e)$. Exact identity. **Clean.**
6. **`query_weighted_axis_beats_key_only_witness`**: Asserts $\exists \Sigma_Q, \Sigma_K \in \mathbb{R}^{2\times 2}$ and unit $e_{\mathrm{opt}}, e_{\mathrm{pc1}}$ such that $e_{\mathrm{pc1}}$ maximizes $v^T \Sigma_K v$ on $S^1$ and `queryWeightedObj SigQ SigK e_opt < queryWeightedObj SigQ SigK e_pc1`. **FLAGGED (`P1-2`):** The frozen `Spec` omits symmetry and PSD constraints on `SigQ` and `SigK`! An adversary can satisfy the Spec with negative-definite *aligned* matrices (`SigQ = diag(-10, -1), SigK = diag(10, 1)` $\implies -100 < -1$). Checking `Paper3CompleteProofs.stripped.lean:511` confirms the proof uses valid SPD matrices `diag(1, 10)` and `diag(10, 8)`, so the defect is purely in the under-constrained frozen Spec.
7. **`forster_k_subset_gram_eigenvalues`**: For $N \ge 2$, $M > 0$, $N \ne 2k$: proves `forsterKSubsetGram N k M` has eigenvalue $\lambda_1 = M(N-2k)^2/N$ on $\mathbf{1}$, eigenvalue $\lambda_2 = 4Mk(N-k)/(N(N-1))$ on $\mathbf{1}^\perp$, and $\sqrt{MN/\lambda_1} = N/|N-2k|$. No `0/0` (`N ≥ 2, M > 0, N ≠ 2k`). **Clean.**
8. **`gale_cyclic_polytope_realizability`**: For injective $t : \mathrm{Fin}\,N \to \mathbb{R}$ and any $S \subseteq \mathrm{Fin}\,N$, `galePoly t S (t j)` is $0$ on $S$, $< 0$ on $S^c$, and strictly separated by some $\tau \in \mathbb{R}$. Works cleanly even for $S = \emptyset$ and $S = \mathrm{univ}$. **Clean.**
9. **`moment_curve_r4_margin_collapse`**: For $s_1 < \dots < s_5$, $|u_4| \le 1$, $\gamma \ge 0$, $N \ge 5$, $s_5 - s_1 \le 8/(N-4)$, and alternating signs $(-\gamma, +\gamma, -\gamma, +\gamma, -\gamma)$ of `quarticPoly`: proves `divDiff4 = u4/2`, $\gamma \le (s_5 - s_1)^4/10$, and $\gamma \le (4096/10)/(N-4)^4$. All denominators strictly nonzero (`N ≥ 5`, distinct ordered `s_i`). **Clean.**
10. **`mills_ratio_deriv_lt_gaussian`**: Pointwise derivative $\frac{d}{dx}(-\frac{x}{x^2+1}e^{-x^2/2}) = \frac{u^4+2u^2-1}{(u^2+1)^2}e^{-u^2/2} < e^{-u^2/2}$ for all $u \in \mathbb{R}$. Denominator $(u^2+1)^2 \ge 1$. **Clean** (note `P2-4`: integrand only, not improper integral).
11. **`cross_plane_sigma2_inverse_and_psd`**: For $|\rho| < 1$, `sigma2Block ρ` is symmetric, has exact two-sided inverse `sigma2BlockInv ρ`, is PSD, and is strictly PD. **Clean.**
12. **`gauss_markov_whitened_optimality`**: For symmetric SPD $\Sigma \in \mathbb{R}^{n\times n}$ with $\Sigma \Sigma^{-1} = I$, $\Phi \in \mathbb{R}^{k\times n}$, $(\Phi \Sigma^{-1} \Phi^T) G_{\mathrm{inv}} = I$, proves $w^* = \Sigma^{-1} \Phi^T G_{\mathrm{inv}} b$ satisfies $\Phi w^* = b$, Pythagorean decomposition $w^T \Sigma w = (w^*)^T \Sigma w^* + (w-w^*)^T \Sigma (w-w^*)$, and strict optimality among all feasible $w$. **Clean.**
13. **`zero_trig_trig_omission_bounds`**: For $q, k_{\mathrm{pre}} \in \mathbb{R}^{d_r} \oplus \mathbb{R}^{d_n}$ and orthogonal $R_r \in O(d_r)$: $|\langle q_r, (R_r - I) k_{\mathrm{pre},r} \rangle| \le 2 \|q_r\|_2 \|k_{\mathrm{pre},r}\|_2$, plus $\|q_r\|^2 \le \|q\|^2$ and $\|k_{\mathrm{pre},r}\|^2 \le \|k_{\mathrm{pre}}\|^2$. Works even for $d_r = 0$ or $d_n = 0$. **Clean.**
14. **`zero_trig_residual_energy_ratios`**: For $w_t \ge 0$ with $\sum w_t \|\mathrm{res}_t\|^2 > 0$: proves Minkowski energy-ratio bound $\le (1 + \sqrt{E_\delta/E_{\mathrm{res}}})^2$, and under zero weighted cross-term proves exact equality $= 1 + E_\delta/E_{\mathrm{res}} \ge 1$. Denominator strictly $> 0$. **Clean.**
15. **`zero_trig_subspace_variance_collapse`**: For $m > 0, n > 1, c_\perp^2 \le 1$: proves the rational identity $\frac{m(mn+m-2) - m(n-m)}{n(n-1)(n+2)} = \frac{m(m-1)}{n(n-1)}$ and the convex-combination bound $A(1-c_\perp^2) + B c_\perp^2 \le \max(A, B)$. Denominators strictly $> 0$. **Clean** (note `P2-5`).
16. **`softmax_tv_le_tanh_osc_div_four`**: For `[NeZero V]` and any $z, \Delta z : \mathrm{Fin}\,V \to \mathbb{R}$, $\mathrm{TV}(\mathrm{softmax}(z + \Delta z), \mathrm{softmax}(z)) \le \tanh(\mathrm{osc}(\Delta z)/4) \le \mathrm{osc}(\Delta z)/4$. Sharp, non-trivial. **Clean.**
17. **`quant_sketch_noncompounding_error_bound`**: For `[NeZero L]`, nonempty $S$, orthogonal $H \in O(d)$, $\alpha > 0$, $\|\delta K_j\| \le \varepsilon_{KS}, \|\delta V_j\| \le \varepsilon_{VS}$ on $S$: proves full three-term $\ell_2$ output error bound `tailMass * diam_univ(V) + tanh(osc_S(Δz)/4) * diam_S(V) + εVS`, plus `tanh(osc_S(Δz)/4) ≤ (α/2) ‖q‖ εKS`. **Clean.**
18. **`group_affine_quantization_l2_bound`**: For $g > 0, b \ge 1, M_\infty \ge 0$, $|x_H(r,i)| \le M_\infty$, $|\delta x(r,i)| \le \mathrm{range}(x_H(r))/(2(2^b-1))$: proves $\sum_{r,i} \delta x(r,i)^2 \le \frac{g}{4(2^b-1)^2}\sum_r \mathrm{range}(x_H(r))^2 \le \frac{Bg}{(2^b-1)^2} M_\infty^2$. Denominators $\ge 1$. **Clean.**
19. **`wall_b_spherical_cap_covering_floor`**: For $d \ge 3, B \in \mathbb{N}, r \in (0, 2)$: proves (i) $\int_0^{2\arcsin(r/2)} (\sin\theta)^{d-2}\, d\theta \le \frac{r^{d-1}}{d-1}$, (ii) $2^B \cdot ((2^{-B/(d-1)})^{d-1}/\pi) = 1/\pi$, and (iii) $1/\pi < 1$. No `Nat` underflow (`d ≥ 3 → d-2 ≥ 1, d-1 ≥ 2`). **FLAGGED (`P1-3`):** Conjunct (i) is mathematically severed from conjuncts (ii)–(iii) because the sphere-normalization integral lower bound $\frac{\pi}{d-1} \le \int_0^\pi (\sin\theta)^{d-2}\, d\theta$ (and normalized cap ratio $\le r^{d-1}/\pi$) is omitted!

---

### 2.2 Suite 2: `Paper4Barriers` (`10` theorems)

**Definitions Audit (`Paper4BarriersDefs.stripped.lean`):**
- `halfDist0 x = min |x| (2 - |x|)`, `halfDist1 x = ||x| - 1|`: exact distances on $[-2, 2]$ to $2\mathbb{Z}$ and $2\mathbb{Z}+1$.
- `flipCost3`, `flipCost4`, `flipCost5`: exact coordinate-flip + parity-repair cost polynomials $4w - 4\sum_{r=1}^w z_r + 8 z_1$ for $w \in \{3, 4, 5\}$.
- `B_gold_cert = 272762386987063 / 10^13`, `B_ns_cert = 135506980222331 / (5 * 10^12)`: exact rational covering-radius ceilings.
- `weightedSecondMoment`, `orbitAvgKernel`: standard finite sums; `orbitAvgKernel` divides by `M : ℝ`, guarded by `hM : 0 < M` in `Spec`.

**Blind Theorem-by-Theorem Audit (`20–29`):**
20. **`two_half_duality_sum_le_16`**: For $X : \mathrm{Fin}\,32 \to [-2, 2]$, `halfDist0 + halfDist1 = 1`, both $\in [0, 1]$, and $\min(\sum \mathrm{halfDist0}, \sum \mathrm{halfDist1}) \le 16$. **Clean.**
21. **`flip_cost_lemmas_w3_w4_w5`**: For $0 \le z_1 \le \dots \le z_5 \le 1$: proves $z_1^2+z_2^2+z_3^2 \le 3(z_2+z_3-z_1)^2$, `flipCost3 ≤ 12 - (4/√3)√(∑_1^3 z^2)`, $\sum_1^4 z_i^2 \le (z_2+z_3+z_4-z_1)^2$, `flipCost4 ≤ 16 - 4√(∑_1^4 z^2)`, and `flipCost5 ≤ 20 - (12/5)∑_1^5 z_i^2`. All 5 inequalities are sharp and algebraically exact. **Clean.**
22. **`thm_4a1_pure_w4_covering_radius_le_28`**: For $0 \le Z_i \le Z_{\max} \le 1$ with $\sum_{i=1}^{32} Z_i \le 16$ and $Q = \sum Z_i^2$: proves all 7 analytic case bounds ($Q \le 16 Z_{\max}$, $w=0,1,2,3,4$ inequalities, and $32 - 4\sqrt{2} < 28$). **Clean.**
23. **`thm_4a1_sharpened_pure_q_certificate`**: For $a \in (0, 1], q_1, q_2 \ge 0, q_1+q_2 \le 16, B \le 28$: if $36 - 16a + a \cdot \frac{15}{16}(28-B)^2 \le B$, then $\min(28 - 4\sqrt{q_1/15}, 20 + q_1 + (1-a)q_2) \le B$. Exact two-case split at $q_1^* = \frac{15}{16}(28-B)^2$. **Clean.**
24. **`thm_4a1_l5_and_ns_pure_q_bounds`**: Instantiates theorem 23 at $a = 9/16$ (`B_gold_cert`) and $a = 108/185$ (`B_ns_cert`), plus $32 - 4\sqrt{2} \le B_{\mathrm{cert}}$ for both. Numerically checked tight to ~13 decimal places. **Clean.**
25. **`thm_4a3_proper_sublattice_floor`**: For $m \ge 2$, $0 < G_{B32} \le G_{\mathrm{sub}}$, proves $2^{1/16} G_{B32} \le m^{1/16} G_{\mathrm{sub}}$. Valid monotonicity lemma (`P2-8` scope note). **Clean.**
26. **`thm_4a3_griesmer_trellis_and_seq16_floor`**: For $d_{\mathrm{past}}, d_{\mathrm{fut}} \le 1$, $G_{B16} > 0$, $e_{\mathrm{fut}} \ge 27$: proves $9 \le 11 - d_{\mathrm{past}} - d_{\mathrm{fut}}$ (no `Nat` underflow!), exact $\cosh$ rewrite of $\frac{1}{2} G_{B16}(2^{(43-e_{\mathrm{fut}})/8} + 2^{e_{\mathrm{fut}}/8})/2^{43/16}$, and lower bound $\ge G_{B16}\cosh(11\ln 2 / 16)$. **Clean.**
27. **`aut_symmetrization_w2_dominance`**: For $M > 0$, $w \ge 0$, uniform second moment $\forall g, \sum w_y S(g,y)^2 = E_2$, and strictly positive orbit-averaged second moment: proves $\mathrm{W2}(\bar{S}) \le E_2$ and $I^2/E_2 \le I^2/\mathrm{W2}(\bar{S})$. No `0/0` (`hM > 0`, `hpos > 0` forces `E2 > 0`). **Clean.**
28. **`markov_krein_odd_moment_collapse`**: For any $q \in \mathbb{R}[X]$ of odd degree $2d+1$ with $q(0)=1$ and $q(n) \ge 0$ for all $n \in \mathbb{N}$: proves $\exists \alpha > 0$ and degree-$2d$ polynomial $r$ with $r(0)=1$, $q = (1 + \alpha X) r$, and $0 \le r(n) \le q(n)$ for all $n \in \mathbb{N}$. Genuinely non-trivial (IVT root in $(-\infty, 0)$ + polynomial division), works for all $d \ge 0$. **Clean.**
29. **`markov_krein_3ball_collapses_to_2ball`**: Specializes theorem 28 ($d=1$) to nonnegative finite expectations $\sum p_i (1 - q(\mathrm{cnt}_i)) \le \sum p_i (1 - r(\mathrm{cnt}_i))$. **Clean.**

---

### 2.3 Suite 3: `Paper6Alg` (`15` theorems)

**Definitions Audit (`Paper6AlgDefs.stripped.lean`):**
- `cliffA1, cliffA2, cliffA3`: explicit $4\times 4$ real symmetric traceless anticommuting involutions ($I_2 \otimes Z, I_2 \otimes X, Y \otimes Y$).
- `blockBit`, `paritySign`, `cliffC1..3`, `cliffSq`, `cliffAq`, `cliffMq`, `swapBlock16`: `swapBlock16` flips bit 3 (`(q + 8) % 16`), negating all three signs `cliffC1..3` and thus `cliffSq`.
- `Eis` ($\mathbb{Z}[\omega]$ with $\omega^2 + \omega + 1 = 0$): checked `Eis.mul` ($a_1 a_2 - b_1 b_2, a_1 b_2 + b_1 a_2 - b_1 b_2$) and `Eis.norm` ($a^2 - ab + b^2 = |a + b\omega|^2$ since $\omega + \bar\omega = -1$). `Eis.theta = ⟨1, 2⟩` satisfies $\theta^2 = \langle -3, 0 \rangle$ and $N(\theta) = 3$. `f4Add`/`f4Mul`/`phiF4` encode $\mathbb{F}_4$ and its Teichmüller lifts $\{0, 1, \omega, -1-\omega\}$; `f3Add`/`f3Mul`/`psiF3` encode $\mathbb{F}_3$ and balanced lifts $\{0, 1, -1\}$. All 100% consistent!
- `empMean`, `empCov`, `empVar`, `bwStrainCurvature`, `bwRhoCritSq`, `hadamard2`, `delta6Phi`, `p6QuadForm`: all clean; denominators guarded by `hN : 0 < N`, `hn : 2 ≤ n`, `hnorm : 0 < normFactor`.

**Blind Theorem-by-Theorem Audit (`30–44`):**
30. **`clifford_A_symmetric_traceless_anticommute`**: Exact symmetry, zero trace, $A_i^2 = I_4$, and pairwise anticommutation of $A_1, A_2, A_3$. **Clean.**
31. **`clifford_Sq_involution_traceless_symm`**: For all $q \in \mathrm{Fin}\,16$: $S_q^T = S_q$, $\mathrm{tr}(S_q)=0$, $S_q^2=I_4$, $\mathrm{tr}(S_q^4)=4$, $\|S_q\|_F^2 = 4$. **Clean.**
32. **`clifford_block64_trace_frob_tr4`**: Sums over all 16 blocks: $\sum \mathrm{tr}(S_q)=0$, $\sum \|S_q\|_F^2 = 64$, $\sum \mathrm{tr}(S_q^4)=64$. **Clean.**
33. **`clifford_exp_closed_form_group_and_ode`**: Proves $A_q(0)=I$, $A_q(\varepsilon)^T = A_q(\varepsilon)$, one-parameter group law $A_q(\varepsilon_1) A_q(\varepsilon_2) = A_q(\varepsilon_1+\varepsilon_2)$, $A_q(\varepsilon)^2 = M_q(\varepsilon)$, $A_q(\varepsilon) A_q(-\varepsilon) = I$, and entrywise ODE $\frac{d}{dt} A_q(t)_{ij}|_\varepsilon = (S_q A_q(\varepsilon))_{ij}$. Uniquely characterizes $\exp(\varepsilon S_q)$. **Clean.**
34. **`clifford_exp_exact_unimodular`**: $\det(A_q(\varepsilon)) = 1$ for all $q \in \mathrm{Fin}\,16$ and $\varepsilon \in \mathbb{R}$. **Clean.**
35. **`clifford_swap_antisymmetry`**: `swapBlock16` is an involution, $S_{\mathrm{swap}(q)} = -S_q$, $A_{\mathrm{swap}(q)}(\varepsilon) = A_q(-\varepsilon)$. **Clean.**
36. **`antithetic_strain_isometry_and_variance`**: For orthogonal $P$ with $P A(\varepsilon) = A(-\varepsilon) P$ and $N > 0$: proves $\|Px - A(-\varepsilon)Pv\|^2 = \|x - A(\varepsilon)v\|^2$, linearity of empirical mean, exact variance formula for $(X+Y)/2$, and $\mathrm{var}((X+Y)/2) \le (\mathrm{var}(X) + \mathrm{var}(Y))/2$. **Clean.**
37. **`eisenstein_ring_and_norm_mult`**: Ring commutativity/distributivity, norm multiplicativity, $\theta^2 = -3$, $N(\theta) = 3$, $N(x) \ge 0$, $N(x) = 0 \iff x = 0$. **Clean.**
38. **`eisenstein_mod2_frobenius_schur_carry`**: For all $a, b \in \mathbb{F}_4$, $\phi(a) + \phi(b) \equiv \phi(a \oplus b) + 2\phi((ab)^2) \pmod{4\mathbb{Z}[\omega]}$. **Clean.**
39. **`eisenstein_mod_theta3_carry_skips_level1`**: For all $a, b \in \mathbb{F}_3$, exact equality in $\mathbb{Z}[\omega]$: $\psi(a) + \psi(b) = \psi(a + b) + \theta^2 \psi(ab(a+b))$. **Clean.**
40. **`eisenstein_coprime_crt_intersection`**: For $\mathbb{Z}$-submodules $L_3, L_4 \subseteq \mathbb{Z}[\omega]^n$ with $3\mathbb{Z}[\omega]^n \subseteq L_3$ and $2\mathbb{Z}[\omega]^n \subseteq L_4$, $x \in L_3 \cap L_4 \iff \exists u \in L_3, v \in L_4, x = 2u + 3v$. **Clean.**
41. **`serre_oesterle_f4_genus_certificate`**: Trigonometric identity $1 + 2(\frac{21}{26}\cos\theta + \frac{28}{65}\cos 2\theta + \frac{8}{65}\cos 3\theta) = \frac{2}{130}(1+\cos\theta)(8\cos\theta+3)^2 \ge 0$ for all $\theta \in \mathbb{R}$, plus $1 + (12 + 281/65)/(137/260) = 4381/137 < 32$. **Clean.**
42. **`bw_trace_zero_strain_curvature_and_quartic`**: For $n \ge 2$, exact sign equivalences (`< 0`, `= 0`) of `bwStrainCurvature n rhoBarSq G` vs `bwRhoCritSq n G`, plus $(1/\sqrt{2})^4 + (1/\sqrt{2})^4 = 1/2$. **Clean.**
43. **`delta6_hadamard_isometry`**: $H_2^T H_2 = 2 I_2$ and $(I_{32} \otimes H_2)^T(I_{32} \otimes H_2) = 2 I_{64}$. **Clean.**
44. **`variational_nsm_one_sided_upper_bound`**: For $N > 0$, `normFactor > 0`, and $\forall i, z \in \mathbb{Z}^d, d_{\mathrm{exact}}(i) \le (u_i - z)^T G_0 (u_i - z)$, any decoder $\hat{z}$ yields an upper bound on the normalized empirical mean. **Clean.**

---

### 2.4 Suite 4: `Paper7MaxSim` (`19` theorems)

**Definitions Audit (`Paper7MaxSimDefs.stripped.lean`):**
- `p7Dot`, `p7NormSq`, `p7Norm`, `supportFn`, `dcScore`, `singleMaxLinearDiff`, `sphericalCapUB`, `IsOrthonormalFrame`, `residualPerp`, `ellipsoidRadius`, `mahalanobisSq`, `oracleInlierBound`, `minTraceDualF`, `minTracePrimalS`, `sampleMeanVec`, `sampleCovMat`: all mathematically exact.
- `bhatiaDavisInlierLB`: divides `∑ sigSq a * (q · U a)^2` by `min (1 + q · μ_bar) AqNorm`. **Edge-case note (`P2-11`):** When `min (1 + q · μ_bar) AqNorm = 0`, Lean evaluates `0 / 0 = 0`; in theorem 57, `min = 0` forces `μ = m_min`, which forces the sample variance (and hence numerator) to `0`, so the `0/0 = 0` convention is mathematically benign and continuous.
- `shiftedGain`: handles `S = ∅` as `0`, which remains monotone and submodular under `hL : ∀ i j, L i j ≤ C`.

**Blind Theorem-by-Theorem Audit (`45–63`):**
45. **`spherical_cap_chord_identities`**: Exact double-angle identities $\cos\alpha = 1 - (2\sin(\alpha/2))^2/2$ and $\sin^2\alpha = (2\sin(\alpha/2))^2(1 - (2\sin(\alpha/2))^2/4)$. **Clean.**
46. **`spherical_cap_maxsim_upper_bound`**: For unit $q, c, v \in \mathbb{R}^d$, $\alpha \in [0, \pi]$, $\cos\alpha \le c \cdot v$: $q \cdot v \le \mathrm{sphericalCapUB}(q \cdot c, \alpha)$. **Clean.**
47. **`spherical_cap_zero_sqrt_predicate_iff`**: For $s \in [-1, 1], \alpha \in [0, \pi], \tau \le 1$: exact iff equivalence between `sphericalCapUB s α < τ` and the zero-sqrt polynomial predicate `s < cos α ∧ 0 < τ - s cos α ∧ (1 - s^2) sin^2 α < (τ - s cos α)^2`. Checked boundary cases $s = \pm 1, \alpha \in \{0, \pi\}, \tau = 1$. **Clean.**
48. **`spherical_cap_dominates_all_euclidean_balls`**: Exact algebraic identity $(1 + \rho^2 - 2\rho\cos\alpha) - (\rho\cos\theta - \cos(\theta-\alpha))^2 = (\rho\sin\theta - \sin(\theta-\alpha))^2 \ge 0$, with exact vanishing at $\rho^* = \sin(\theta-\alpha)/\sin\theta$ whenever $\sin\theta > 0$. **Clean.**
49. **`ellipsoid_support_bound_sound`**: For orthonormal $U$, $\lambda_a > 0$, $\rho_\perp > 0$, unit $q, d_j$, and `mahalanobisSq ≤ 1`: $q \cdot d_j \le \min(1, q \cdot \mu + \mathrm{ellipsoidRadius})$. **Clean.**
50. **`naive_box_semi_axis_unsound_witness`**: Exact unit-vector witness in $\mathbb{R}^3$ (`d1, d2, u1, q`) with $\lambda_1^{\mathrm{box}} = \rho_\perp^{\mathrm{box}} = 1/\sqrt{2}$ where the naive $\mu=0$ ellipsoid bound strictly underestimates $\max(q \cdot d_1, q \cdot d_2)$. *(Phase 1 noted `d1 + d2 ≠ 0` in the proof; Phase 2 verified this matches `THEOREM_T2A.md` Prop. 1.1 verbatim, where $\mu_D$ is any chosen center.)* **Clean.**
51. **`min_trace_ellipsoid_duality_and_kkt`**: For $c_k > 0, P_{jk} \ge 0, p \in \Delta_m, s_k > 0$ primal-feasible: weak duality $(\mathrm{minTraceDualF})^2 \le \sum c_k s_k$ and exact primal-dual identity $\sum c_k s^*_k(p) = (\mathrm{minTraceDualF})^2$. No `0/0`. **Clean.**
52. **`peeled_subspace_oracle_dominates_ellipsoid`**: Sandwich $q \cdot d_j \le \mathrm{oracleInlierBound} \le q \cdot \mu + \mathrm{ellipsoidRadius}$ under orthonormal $U$ and `mahalanobisSq ≤ 1`. **Clean.**
53. **`gram_le_one_inv_ge_one`**: For symmetric PSD $G$ with $G G_{\mathrm{inv}} = I$ and $x^T G x \le \|x\|^2$, proves $\|y\|^2 \le y^T G_{\mathrm{inv}} y$. Sound for all $r \ge 0$. **Clean.**
54. **`quantized_frame_re_enclosure_sound`**: For contraction $\bar{U}$ ($\|\bar{U} x\|^2 \le \|x\|^2$) with $(\bar{U}^T \bar{U}) G_{\mathrm{inv}} = I$, proves exact oblique-projection re-enclosure support bound using theorem 53 to bound $\|q_\perp\|^2 \le 1 - \|\bar{U}^T q\|^2$. **Clean.**
55. **`dc_sound_envelopes_and_unsound_trap`**: For $\alpha > 0$, proves sound DC sandwich $L_+ - \alpha U_- \le h_+ - \alpha h_- \le U_+ - \alpha L_-$ and witness that $U_+ - \alpha U_-$ violates soundness. **Clean.**
56. **`bhatia_davis_variance_inequality`**: For $m > 0$ and $m_{\min} \le X_j \le M$, $\mathrm{Var}(X) \le (M - \bar{X})(\bar{X} - m_{\min})$. **Clean.**
57. **`bhatia_davis_centered_enclosure_lower_bound`**: For $m > 0$, unit $D_j, q$, orthonormal eigenvectors $U_a$ of `sampleCovMat D` with eigenvalues $\sigma_a^2 \ge 0$, and centered lower enclosure $q \cdot \bar\mu - A_q \le q \cdot D_j$: proves $q \cdot \bar\mu \le \mathrm{bhatiaDavisInlierLB} \le \max_j (q \cdot D_j)$. **Clean** (note `P2-11` on `0/0 = 0`).
58. **`single_max_linear_hybrid_impossibility`**: Monotonicity `singleMaxLinearDiff S_clean ≤ singleMaxLinearDiff S_hybrid` for $S_{\mathrm{clean}} \subseteq S_{\mathrm{hybrid}}$. **Clean.**
59. **`dc_maxsim_multi_clause_separation_witness`**: For any $\alpha > 0$, unit witness on $\mathrm{Fin}\,2 \to \mathbb{R}^2$ where single-max linear diff is blind to appending token 1 while `dcScore` drops by exactly $\alpha$. **Clean.**
60. **`coupon_collector_q4_jensen_and_breakeven`**: For $N > 0, \bar{n} > 0$: Jensen $(\frac{1}{N}\sum p_{D,i})^4 \le \frac{1}{N}\sum p_{D,i}^4$, $(3/5)^4 = 81/625$, $1-(1-3/5)^4 = 609/625$, and both DRAM roofline break-even iff equivalences. **Clean.**
61. **`spherical_centroid_norm_variance_and_shortfall`**: For $m > 0$ and unit $D_j$: $\|\bar\mu\|^2 = 1 - \sigma^2$, unnormalized shortfall $= \sigma^2$, and (for $\|\bar\mu\| > 0$) $1 - \|\bar\mu\| = \sigma^2/(1+\|\bar\mu\|) \in [\sigma^2/2, \sigma^2]$. **Clean** (note `P2-10`: `0 < p7Norm` is slightly stronger than needed).
62. **`popoviciu_spectral_coreset_wall`**: For $m > 0$, zero-mean $z \in [-m_-, m_+]$, and any $c_{\mathrm{shift}}$: $\frac{1}{m}\sum z_j^2 \le m_+ m_- \le ((m_+ + m_-)/2)^2$ and $(m_+ + m_-)/2 \le \max(m_+ - c_{\mathrm{shift}}, m_- + c_{\mathrm{shift}})$. **Clean.**
63. **`shifted_lp_self_support_monotone_submodular`**: For $L_{ij} \le C$ and $A \subseteq B$, proves monotonicity and submodularity of `shiftedGain C L`, including $A = \emptyset$. **Clean.**

---

### 2.5 Suite 5: `Paper8OCR` (`14` theorems)

**Definitions Audit (`Paper8OCRDefs.stripped.lean`):**
- `p8IsProbDist`, `p8TVDist`, `p8Softmax`, `p8Norm`, `aurocKernel`, `aurocScore`: exact. Note `aurocKernel x y + aurocKernel y x = 1`.
- `phiBranchF`, `phiBranchG`, `phiEnvelope`: exact two-regime closed-form envelope $\Phi(\alpha, \Delta)$ with zero `0/0` hazards (interior branch requires `0 < α < 1 ∧ 0 < Δ`, guaranteeing `d = e^Δ - e^{-Δ} > 0`, `c0 + d x1 > 0`, `c1 - d y2 > 0`).
- `CRCLambda`, `crcEvalStrictLt`, `crcEvalNonStrictLe`, `crcCalibrateLeftCont`: **Hygiene note (`P2-12`):** `crcCalibrateLeftCont` computes `rhs := (m : ℝ) * α` using the ambient type size `m` instead of `(cal.card + 1) * α` (exact when `cal = Finset.univ.erase k` on `Fin (n + 1)`). Also note `crcCalibrateRightContSup` is absent from `Paper8OCRDefs`!
- `asyncANELatency`, `rawMultisetDeficit`: exact.

**Blind Theorem-by-Theorem Audit (`64–77`):**
64. **`le_cam_silent_recall_floor`**: For prob dists $P_0, Q$ on `Fin N`, $\phi : \mathrm{Fin}\,N \to [0, 1]$, $\mathrm{TV}(Q, P_0) \le \eta$: $\sum Q_i \phi_i \le \min(1, \sum P_{0,i} \phi_i + \eta)$. **Clean.**
65. **`emitted_token_blindness_auroc_ceiling`**: For prob dists $P_0, Q$ on `Fin N`, $\eta \le 1$, $\mathrm{TV}(Q, P_0) \le \eta$: $\mathrm{AUROC}(s, P_0, Q) \le \frac{1}{2} + \eta - \frac{\eta^2}{2}$. Non-trivial and sharp; `p8IsProbDist` rules out `N = 0`. **Clean.**
66. **`emitted_token_blindness_3point_attainment`**: For $\eta \in [0, 1]$, verifies $P_0 = (0, 1-\eta, \eta)$, $Q = (\eta, 1-\eta, 0)$, $s = (2, 1, 0)$ achieve exact $\mathrm{TV} = \eta$ and $\mathrm{AUROC} = \frac{1}{2} + \eta - \frac{\eta^2}{2}$. **Clean.**
67. **`emitted_token_blindness_mixture_ceiling`**: Exact mixture linearity of `aurocScore` and upper bound $\le 1 - \frac{\pi_{\mathrm{sil}}}{2}(1-\eta)^2$ for $\pi_{\mathrm{sil}} \in [0, 1], \eta \le 1$. **Clean.**
68. **`emitted_token_blindness_fpr_and_escalation_floor`**: For $0 < \pi_{\mathrm{sil}} \le 1$, $p_{\mathrm{err}} \in [0, 1]$, $R = (1-\pi_{\mathrm{sil}})\mathrm{TPR}_{\mathrm{vis}} + \pi_{\mathrm{sil}}\mathrm{TPR}_{\mathrm{sil}}$, $\mathrm{TPR}_{\mathrm{vis}} \le 1$, $\mathrm{TPR}_{\mathrm{sil}} \le \beta + \eta$: proves $1 - (1-R)/\pi_{\mathrm{sil}} - \eta \le \beta$ and escalation floor. *(Prover refinement `hπ1 : π_sil ≤ 1` verified necessary and matches $1 - \pi_{\mathrm{sil}} \ge 0$.)* **Clean.**
69. **`phi_envelope_boundary_and_monotone`**: For $0 \le \alpha_1 \le \alpha_2 \le 1, \Delta \ge 0$: proves $\Phi(0,\Delta)=0$, $\Phi(\alpha_1, 0)=0$, $\Phi(1,\Delta)=\tanh(\Delta/2)$, and $\Phi(\alpha_1,\Delta) \le \Phi(\alpha_2,\Delta)$. **Clean.**
70. **`softmax_subset_tv_le_phi_envelope`**: For `[NeZero V]`, subset $S$, $\Delta z = 0$ off $S$, $|\Delta z| \le \Delta$ on $S$: proves $\mathrm{TV}(\mathrm{softmax}(z+\Delta z), \mathrm{softmax}(z)) \le \Phi(\sum_{j\in S} p_j, \Delta)$. **Clean.**
71. **`single_head_softmax_tv_perturbation`**: For `[NeZero V]`, disjoint $P_{\mathrm{miss}}, P_{\mathrm{kept}}$, $\varepsilon_A \le 1$, $\sum_{P_{\mathrm{miss}}} p_0 \le \varepsilon_A$, $|z_1 - z_0| \le \Delta_{\mathrm{miss}}$ on $P_{\mathrm{miss}}$ and $\le \delta_{\mathrm{kept}}$ on $P_{\mathrm{kept}}$ (0 elsewhere): proves $\mathrm{TV}(p_1, p_0) \le \Phi(\varepsilon_A, \Delta_{\mathrm{miss}}) + \tanh(\delta_{\mathrm{kept}}/2)$. Note $\varepsilon_A \ge 0$ is implied by `hmass`. **Clean.**
72. **`gated_attention_output_perturbation_bound`**: For $p_2 \ge 0$, $|g_c| \le \tilde{g}$, $\|v_1(j)\| \le M_V$, $\|v_2(j) - v_1(j)\| \le \Delta_V$ on $S_{\mathrm{vis}}$ (0 off $S_{\mathrm{vis}}$): proves $\|g \odot \sum p_2 v_2 - g \odot \sum p_1 v_1\|_2 \le \tilde{g}((\sum_{S_{\mathrm{vis}}} p_2)\Delta_V + 2 M_V \mathrm{TV}(p_2, p_1))$. **Clean.**
73. **`split_crc_finite_sample_exchangeable_bound`**: For any $n \in \mathbb{N}$, $0 \le l_i \le B$, $\alpha \ge 0$: leave-one-out average risk over `Fin (n + 1)` using `crcCalibrateLeftCont` and `crcEvalStrictLt` is $\le \alpha$. Works cleanly at $n = 0$ and under arbitrary ties; `B ≥ 0` implied by `0 ≤ l 0 ≤ B`. **Clean.**
74. **`split_crc_negative_controls_violate`**:
    - Conjunct 1: evaluates `crcCalibrateLeftCont (univ.erase k) ![0, 1] ![0, 1] (1/4) 0` (omitting $+B$) and proves average risk $> 1/4$. **Genuine negative control.**
    - Conjunct 2: proves `(1 / 2 : ℝ) < (∑ k : Fin 2, crcEvalNonStrictLe (![0, 0] k) (![1, 1] k) (CRCLambda.finite 0)) / 2`. **FLAGGED (`P1-1`):** Hardcodes `CRCLambda.finite 0` without calling *any* calibration function! Inspecting `Paper8OCRProofs.stripped.lean:1144-1146` confirms the proof is literally `rw [Fin.sum_univ_two]; simp [crcEvalNonStrictLe]; norm_num` (reducing to `1/2 < (1 + 1)/2`).
75. **`async_ane_overlap_roofline`**: Exact algebraic specialization ($\eta_{\mathrm{bw}}=0, \gamma_{\mathrm{ane}}=M$), hidden-ANE regime, and strict improvement over sequential $T_{\mathrm{gpu}} + T_{\mathrm{ane}}$. **Clean.**
76. **`raw_multiset_deficit_antitone`**: Antitonicity of $\sum_w \max(0, n_A(w) - n_O(w))$ in $n_O$. **Clean.**
77. **`catalan_dyck_subcritical_bound`**: For $L, p_0 \ge 0, k \ge 2, \Delta \ge 2$: proves $\frac{L}{k} \frac{\binom{2(k-1)}{k-1}}{k} \Delta (\Delta - 1)^{k-2} p_0^k \le \frac{L\Delta}{4 k^2 (\Delta - 1)^2}(4(\Delta - 1) p_0)^k$. Zero `Nat` underflow (`k ≥ 2, Δ ≥ 2`). **Clean.**

---

## 3. Phase 2: Source-vs-Formalization Fidelity Audit & Formalization Scope Cards

### 3.1 Paper #3 (`research/03-keys-arent-spheres/main.tex` vs. `Paper3Complete`)
- **Recorded Prover Refinement Verified:** Alpha-renaming `Σ* → Sig*` is purely syntactic and semantically lossless.
- **High-Fidelity Exact Formalizations:**
  - `softmax_tv_le_tanh_osc_div_four`, `quant_sketch_noncompounding_error_bound`, and `group_affine_quantization_l2_bound` reproduce Theorem 5(a) (eq. 23), App. A.7's sharp $\tanh(\omega/4)$ proof, and Theorem 5(b) (eq. 24) in full generality.
  - `moment_curve_r4_margin_collapse` reproduces Theorem 2(c) (eq. 13, $v(t) = \frac{1}{2}(t, t^2, t^3, t^4)$, $\gamma \le 409.6/(N-4)^4$) bit-for-bit.
  - `cross_plane_sigma2_inverse_and_psd` and `gauss_markov_whitened_optimality` reproduce Theorem 3(a)–(b)'s linear-algebraic core in full generality.
  - `query_weighted_axis_orthogonal_factorization`, `zero_trig_trig_omission_bounds`, and `zero_trig_residual_energy_ratios` match Cor. 1.1 and Theorem 4(b)–(c) (eqs. 20–22) faithfully.
- **Fidelity Defects (Phase A/B — Resolved in Phase C, see Section 5):**
  - **`P1-2` (`query_weighted_axis_beats_key_only_witness`) [RESOLVED]:** Cor. 1.1 concerns second-moment matrices $\Sigma_Q, \Sigma_K \succeq 0$; symmetry and PSD are now enforced in `Paper3CompleteSpec.stripped.lean:59-61`.
  - **`P1-3` (`wall_b_spherical_cap_covering_floor`) [RESOLVED]:** Prop. A.1(b) (`main.tex:971`) uses *both* $\int_0^{\theta_0} \sin^{d-2}\theta\,d\theta \le \frac{r^{d-1}}{d-1}$ *and* $\int_0^\pi \sin^{d-2}\theta\,d\theta \ge \frac{\pi}{d-1}$ to obtain $\sigma_{d-1}(C(v, r)) \le r^{d-1}/\pi$; both conjuncts and the normalized cap ratio are now proved in `Paper3CompleteSpec.stripped.lean:221-225`.
- **Explicit Scope Boundaries (Outside Lean in Wave 2B — Must Be Declared in Scope Card):**
  - Probabilistic GW trinary-law Chernoff / tilted-walk sandwich (Prop. 2.1(a)); exact-Haar orthogonal-matrix unbiasedness, variance, sub-Gaussian MGF, and Lloyd–Max asymptotics (Thm. 1, Lem. A.3; note Thm. 1(b)'s algebraic cone energy split, blow-up identity, and NSR formulas are already formalized in Wave 1 `Thm4D1Spec.lean:149-181`); Forster's balancing lemma (Lem. A.2), Radon/Cover bounds (Thm. 2(b)), Gaussian tail integral & concentration (Thm. 2(d)); numerical $\rho = 2\mathrm{erfc}(t^*/\sqrt{2}) - 1 = -0.347405$ (Thm. 3(a)); Haar-projection Beta moments in Thm. 4(a); and FWHT Rademacher Hoeffding bound (Thm. 5(b) eq. 25). *(Paper #3 Thm. 5(c)'s block-$g$ gate-commutator Frobenius identity eq. 26, vanishing-iff, diagonal entry, and pre-gate contraction are already formalized in Wave 1 `Thm4D1Spec.lean:185-238`.)*

### 3.2 Paper #4 (`scratch/thm_4a_32d_zador/PROOF_THEOREM_4A.md` vs. `Paper4Barriers`)
- **High-Fidelity Exact Formalizations:**
  - `two_half_duality_sum_le_16`, `flip_cost_lemmas_w3_w4_w5`, `thm_4a1_sharpened_pure_q_certificate`, and `thm_4a1_l5_and_ns_pure_q_bounds` match §2 Steps 1–4 of `PROOF_THEOREM_4A.md` exactly (including exact rational weights $a = \frac{12}{5}\cdot\frac{15}{64} = \frac{9}{16}$ for $L_5$ and $a = \frac{12}{5}\cdot\frac{9}{37} = \frac{108}{185}$ for $L_5^{(x^5)}$, and exact rational ceilings $B_{\mathrm{gold}}, B_{\mathrm{ns}}$).
  - `markov_krein_odd_moment_collapse` and `markov_krein_3ball_collapses_to_2ball` fully formalize Theorem 4A.3(5) without weakening.
- **Explicit Scope Boundaries (`P2-7`, `P2-8`):**
  - Exhaustive 2,048-syndrome enumeration of $C_{\mathrm{gold}}, C_{\mathrm{ns}}$ and fractional coverage $\alpha_{\mathrm{gold}}=15/64, \alpha_{\mathrm{ns}}=9/37$ (Thm. 4A.1) live in the zero-float stdlib Python verifier, not in Lean.
  - `thm_4a3_proper_sublattice_floor` and `thm_4a3_griesmer_trellis_and_seq16_floor` formalize only the final algebraic/monotonicity reductions assuming the sphere bound $G(\Lambda') \ge G(B_n)$, Griesmer bound $d_{\mathrm{past}}, d_{\mathrm{fut}} \le 1$, Forney trellis identity, and 55-dps numerical evaluations.
  - `aut_symmetrization_w2_dominance` proves the finite-sum discrete analogue of the torus-integral symmetrization inequality in Thm. 4A.3(3).
  - Theorem 4A.2 (degree-12 harmonic branching & dual-engine interval NSM certification) and Thm. 4A.3(4) (Poisson Charlier integrals) are outside this suite.

### 3.3 Paper #6 (`research/06-barnes-wall-tower-and-64d-zador-wall/main.tex` & `scratch/thm_4b_64d_wall/PROOF_THEOREM_4B.md` vs. `Paper6Alg`)
- **High-Fidelity Exact Formalizations:**
  - All 6 Clifford $\mathrm{Cl}_{3,0}$ theorems (`30–35`) + `antithetic_strain_isometry_and_variance` (`36`) match `PROOF_THEOREM_4B.md §3.1` bit-for-bit (exact $A_1 = I_2 \otimes Z, A_2 = I_2 \otimes X, A_3 = Y \otimes Y$, exact bit-parity signs $c_1, c_2, c_3$, closed-form $\cosh/\sinh$ matrix exponential, $\det = 1$, and $q \mapsto q+8$ swap antisymmetry).
  - All 4 Eisenstein/CRT theorems (`37–40`) match `PROOF_THEOREM_4B.md §2.1 & §2.3` bit-for-bit (including exact Teichmüller mod-4 carry, exact level-1-skipping mod-$\theta^3$ carry, and $L_3 \cap L_4 = 2L_3 + 3L_4$).
  - `variational_nsm_one_sided_upper_bound` (`44`) matches `PROOF_THEOREM_4B.md §0.2` verbatim.
- **Explicit Scope Boundaries (`P2-9`):**
  - `serre_oesterle_f4_genus_certificate` certifies the Fejér–Riesz sum-of-squares positivity and $4381/137 < 32$ evaluation; the Serre–Oesterlé explicit formula and AG-code Riemann–Roch/Clifford bounds stay outside Lean.
  - `bw_trace_zero_strain_curvature_and_quartic` certifies the sign-equivalence of Paper #6 eq. (4) and the quartic splitting identity $(1/\sqrt{2})^4+(1/\sqrt{2})^4 = 1/2$; $\Aut(BW_{2^m})$ irreducibility on $\Sym^2_0(\mathbb{R}^{2^m})$ and Voronoi second-variation calculus stay outside Lean.
  - `delta6_hadamard_isometry` certifies $\Phi^T \Phi = 2 I_{64}$ without constructing the lattices $\Lambda_6, \Delta_6$ themselves.

### 3.4 Paper #7 (`paper07-maxsim/.../verify_stdlib.py` & `scratch/thm_t2a_mvee/THEOREM_T2A.md` vs. `Paper7MaxSim`)
- **High-Fidelity Exact Formalizations:**
  - **Best overall fidelity across all 5 suites (`19/19` PASS, `0` P0, `0` P1).** Every single theorem matches either `verify_stdlib.py` (E1 Thms. 1–2; E2 Thms. 1, 4, 6) or `THEOREM_T2A.md` (Thms. 1, 1.3, 1.4, 1.5, 2, 3(4), 4.2, Prop. 1.1) with exact constants, exact hypotheses, and full generality.
  - Even the Phase-1-flagged `0/0 = 0` convention in `bhatiaDavisInlierLB` (`P2-11`) matches `THEOREM_T2A.md:254`'s explicit `(with 0/0 := 0)` specification, and the Phase-1-flagged uncentered witness in `naive_box_semi_axis_unsound_witness` matches `THEOREM_T2A.md:66` verbatim.
- **Explicit Scope Boundaries (`P2-10`):**
  - Strong duality / Slater's condition / KKT gradient in Thm. 1.3 (`min_trace_ellipsoid_duality_and_kkt` proves weak duality + KKT objective match); frame-change invariance in Thm. 1.4; Courant–Fischer / nullspace dimension argument in E2 Thm. 4 (`popoviciu_spectral_coreset_wall`); and E2 Fact 0 / Thm. 2 (Hörmander–Hausdorff) / Thm. 3 / E1 Thm. 0 (naive ticket disproof) / 50-dps Shannon angle are outside this suite (covered by `verify_stdlib.py`).

### 3.5 Paper #8 (`paper08-gated-vlm/.../verify_stdlib.py` & `scratch/thm_t2b_ocr_cons/THEOREM_T2B_BLINDNESS_AND_CONSERVATION.md` vs. `Paper8OCR`)
- **Recorded Prover Refinement Verified:** Adding `(hπ1 : π_sil ≤ 1)` to `emitted_token_blindness_fpr_and_escalation_floor` matches `THEOREM_T2B` line 32 ($\pi_{\mathrm{sil}} \in (0, 1]$) and is mathematically required (`1 - π_sil ≥ 0`).
- **High-Fidelity Exact Formalizations:**
  - Theorems `64–73` (Le Cam floor, sharp AUROC ceiling + 3-point attainment, mixture ceiling, FPR/escalation floor, full sharp $\Phi(\alpha,\Delta)$ monotonicity and softmax subset TV bound, two-leg single-head softmax TV perturbation, gated attention output perturbation, and full finite-sample Split-CRC under arbitrary ties) are **exceptionally faithful, non-trivial formalizations** matching `THEOREM_T2B` Theorem 1 / Cor. 1.2 and `verify_stdlib.py` Theorems 1–2.
- **Fidelity Defect (Phase A/B — Resolved in Phase C, see Section 5):**
  - **`P1-1` (`split_crc_negative_controls_violate`, conjunct 2) [RESOLVED]:** `crcCalibrateRightContSup` has been added to `Paper8OCRDefs` (`Paper8OCRDefs.stripped.lean:123-137`) mirroring `verify_stdlib.py:119-147` (`_crc_lambda_right_cont_sup`) branch-for-branch, and conjunct 2 of `split_crc_negative_controls_violate` now invokes it directly (`Paper8OCRSpec.stripped.lean:109-112`).
- **Explicit Scope Boundaries (`P2-12`):**
  - Probability laws in `64, 65, 67` are finite-support (`Fin N`) rather than general measurable spaces; `catalan_dyck_subcritical_bound` formalizes the algebraic Catalan bound without the DFS spanning-tree graph count; `async_ane_overlap_roofline` formalizes the algebraic roofline model; SCRC-I-DKW (`verify_stdlib.py:710-800`) and Lemmas 2.1(2)–(3), 2.3, 2.4 are outside this suite.

---

## 4. Itemized P0 / P1 / P2 Findings

### P0 Findings (`0`)
None.

---

### P1 Findings (`0` Open — `3` Phase-A/B Findings Resolved in Phase C)

#### **`P1-1` [RESOLVED IN PHASE C]: `split_crc_negative_controls_violate` Conjunct 2 Trivialized by Hardcoded `CRCLambda.finite 0`**
- **Location:** `Paper8OCRSpec.lean` (`Paper8OCRSpec.stripped.lean:104-112`), `Paper8OCRDefs.lean`, `Paper8OCRProofs.stripped.lean:1144-1146`.
- **Defect:** Conjunct 2 of `split_crc_negative_controls_violate` asserts:
  ```lean
  (1 / 2 : ℝ) <
    (∑ k : Fin 2,
      crcEvalNonStrictLe ((![0, 0] : Fin 2 → ℝ) k) ((![1, 1] : Fin 2 → ℝ) k)
        (CRCLambda.finite 0)) / 2
  ```
  It never invokes *any* calibration function (neither `crcCalibrateLeftCont` nor a right-continuous supremum rule corresponding to `_crc_lambda_right_cont_sup` in `verify_stdlib.py:119-147`). Consequently, conjunct 2 reduces directly to `1/2 < (1 + 1)/2` and fails to prove that Split-CRC calibration breaks under non-strict `≤` evaluation with score ties.
- **Concrete Fix:**
  1. Add `crcCalibrateRightContSup` to `Paper8OCRDefs.lean` mirroring `_crc_lambda_right_cont_sup` (`verify_stdlib.py:119-147`):
     ```lean
     noncomputable def crcCalibrateRightContSup {m : ℕ} (cal : Finset (Fin m))
         (s l : Fin m → ℝ) (α B : ℝ) : CRCLambda :=
       open Classical in
       let rhs := (m : ℝ) * α
       if (∑ i ∈ cal, l i) + B ≤ rhs then CRCLambda.posInf
       else if rhs < B then CRCLambda.negInf
       else
         let viol := (cal.image s).filter (fun u =>
           rhs < (∑ i ∈ cal.filter (fun j => s j ≤ u), l i) + B)
         if h : viol.Nonempty then CRCLambda.finite (viol.min' h)
         else CRCLambda.posInf
     ```
  2. Replace `(CRCLambda.finite 0)` in conjunct 2 of `split_crc_negative_controls_violate` with
     `crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1`
     (which evaluates to `CRCLambda.finite 0` for both `k = 0` and `k = 1`, genuinely certifying the tie-induced violation of `α = 1/2` at `B = 1`!).

#### **`P1-2` [RESOLVED IN PHASE C]: `query_weighted_axis_beats_key_only_witness` Spec Omits Symmetry & PSD Constraints**
- **Location:** `Paper3CompleteSpec.lean` (`Paper3CompleteSpec.stripped.lean:57-61`).
- **Defect:** The frozen existential signature quantifies over arbitrary `SigQ SigK : Matrix (Fin 2) (Fin 2) ℝ` with no requirement that `SigQ` or `SigK` be symmetric or positive semidefinite (i.e., actual second-moment matrices as required by Paper #3 Corollary 1.1).
- **Concrete Adversarial Counterexample Satisfying Current Spec:** Choose **aligned, negative-definite** `SigQ = !![-10, 0; 0, -1]`, `SigK = !![10, 0; 0, 1]`, `e_pc1 = ![1, 0]`, `e_opt = ![0, 1]`. All Spec hypotheses hold (`quadForm SigK v ≤ 10`), and `queryWeightedObj SigQ SigK e_opt = (-10)(10) = -100 < (-1)(1) = queryWeightedObj SigQ SigK e_pc1`—despite `SigQ` not being a covariance/second-moment matrix!
- **Concrete Fix:** Strengthen the frozen signature in `Paper3CompleteSpec.lean` to include symmetry and PSD (already satisfied by the existing proof witness `SigQ = !![1, 0; 0, 10]`, `SigK = !![10, 0; 0, 8]` in `Paper3CompleteProofs.stripped.lean:511`):
  ```lean
  SigQᵀ = SigQ ∧ SigKᵀ = SigK ∧
  (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigQ v) ∧
  (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigK v) ∧
  ```

#### **`P1-3` [RESOLVED IN PHASE C]: `wall_b_spherical_cap_covering_floor` Omits Normalization Denominator $\int_0^\pi \sin^{d-2}\theta\,d\theta \ge \frac{\pi}{d-1}$**
- **Location:** `Paper3CompleteSpec.lean` (`Paper3CompleteSpec.stripped.lean:216-222`).
- **Defect:** The theorem proves (1) $\int_0^{2\arcsin(r/2)} (\sin\theta)^{d-2}\,d\theta \le \frac{r^{d-1}}{d-1}$ and (2)–(3) $2^B \cdot ((2^{-B/(d-1)})^{d-1}/\pi) = 1/\pi < 1$, but omits Paper #3 Prop. A.1(b)'s normalizing denominator inequality $\frac{\pi}{d-1} \le \int_0^\pi (\sin\theta)^{d-2}\,d\theta$ and the resulting normalized spherical cap ratio bound $\frac{\int_0^{2\arcsin(r/2)} (\sin\theta)^{d-2}\,d\theta}{\int_0^\pi (\sin\theta)^{d-2}\,d\theta} \le \frac{r^{d-1}}{\pi}$. As currently frozen, the factor `1 / Real.pi` in conjunct 2 is completely ungrounded in conjunct 1.
- **Concrete Fix:** Add two conjuncts to `wall_b_spherical_cap_covering_floor`:
  ```lean
  Real.pi / ((d - 1 : ℕ) : ℝ) ≤ ∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2) ∧
  (∫ θ in (0 : ℝ)..(2 * Real.arcsin (r / 2)), (Real.sin θ) ^ (d - 2)) /
    (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ≤ r ^ (d - 1) / Real.pi
  ```
  (Elementary ~15-line proof in Lean: split `[0, π]` at `π/2`, apply `Real.mul_le_sin` giving $\sin\theta \ge \frac{2}{\pi}\theta$ on $[0, \pi/2]$ and $\sin(\pi - \theta) = \sin\theta$ on $[\pi/2, \pi]$, integrating $2 \int_0^{\pi/2} (2\theta/\pi)^{d-2}\,d\theta = \frac{\pi}{d-1}$, then divide conjunct 1 by the positive denominator.)

---

### P2 Findings & Scope-Card Notes (`12` — Advisory / Documentation)

1. **`P2-1` (`Paper3CompleteSpec.gw_norm_blindness_reversal_and_decay`):** The 2D reversal witness and the exponential-sum limit are decoupled conjuncts; document in the Scope Card that the probabilistic union bound $\P(k_\star \in \text{top-}k) \le \sum e^{-BE_m}$ remains outside Lean.
2. **`P2-2` (`Paper3CompleteSpec.forster_k_subset_gram_eigenvalues`):** Document that Forster's balancing lemma, the binomial Gram entry derivation, and the regime condition $(N-2k)^2 \ge N$ (ensuring $\lambda_1 = \|A\|_2^2$) remain outside Lean.
3. **`P2-3` (`Paper3CompleteSpec.gale_cyclic_polytope_realizability`):** Degree $\le 2|S|$ (moment-curve linear realizability in $\mathbb{R}^{2k}$) is implicit in `galePoly`'s product definition rather than explicitly stated via `Polynomial.natDegree`.
4. **`P2-4` (`Paper3CompleteSpec.mills_ratio_deriv_lt_gaussian`):** Certifies the pointwise derivative identity/inequality; improper integration to $\bar{\Phi}(t) > \frac{t}{(t^2+1)\sqrt{2\pi}}e^{-t^2/2}$ remains outside Lean.
5. **`P2-5` (`Paper3CompleteSpec.zero_trig_subspace_variance_collapse`):** Certifies the algebraic $(n+2)$-cancellation and convex-combination bound (which holds for arbitrary `subspaceVarA, subspaceVarB`); the Haar-projection Beta-moment derivation of `subspaceVarA/B` remains outside Lean.
6. **`P2-6` (`Paper3CompleteSpec` Thm. 5 scope — updated in Phase C):** Note in Scope Card that Thm. 5(b)'s probabilistic FWHT Rademacher Hoeffding incoherence bound (`main.tex:753-756`, eq. 25) remains outside Lean. By contrast, Thm. 5(c)'s block-$g$ gate-commutator Frobenius identity (`main.tex:758-766`, eq. 26), vanishing-iff condition, diagonal entry, and pre-gate inverse-FWHT contraction / strict sigmoid contraction are **already formally proved in Wave 1 (`Thm4D1Spec.lean:185-238`)** (`sylvester_hadamard_orthogonal_and_flat`, `block_hadamard_gate_commutator`, `block_hadamard_commutator_eq_zero_iff`, `block_hadamard_commutator_diag_entry`, `pre_gate_inverse_fwht_contraction`, `pre_gate_sigmoid_strict_contraction`).
7. **`P2-7` (`Paper4BarriersSpec` Thm. 4A.1 scope):** Note in Scope Card that Lean certifies the analytic case bounds and pure-$\mathbb{Q}$ certificates, while the exhaustive `2,048`-syndrome coset-leader enumeration and fractional weight-5 coverage ($\alpha_{\mathrm{gold}}=15/64, \alpha_{\mathrm{ns}}=9/37$) are certified by zero-float `verify_l5_algebraic_stdlib.py`.
8. **`P2-8` (`Paper4BarriersSpec` Thm. 4A.3 scope):** Note in Scope Card that `thm_4a3_proper_sublattice_floor` and `thm_4a3_griesmer_trellis_and_seq16_floor` formalize the algebraic/monotonicity steps given the sphere bound, Griesmer bound, and Forney trellis identity, and `aut_symmetrization_w2_dominance` is the discrete finite-sum version.
9. **`P2-9` (`Paper6AlgSpec` scope):** Note in Scope Card that `serre_oesterle_f4_genus_certificate`, `bw_trace_zero_strain_curvature_and_quartic`, and `delta6_hadamard_isometry` formalize the algebraic/trigonometric certificates (leaving the Serre–Oesterlé explicit formula, $\Aut(BW_{2^m})$ irreducibility / Voronoi calculus, and $\Phi(\Lambda_6)=\Delta_6$ lattice membership outside Lean).
10. **`P2-10` (`Paper7MaxSimSpec` scope & minor hypothesis):** Note Scope Card boundaries for `min_trace_ellipsoid_duality_and_kkt` (weak duality + KKT objective match), `peeled_subspace_oracle_dominates_ellipsoid` (fixed frame), and `popoviciu_spectral_coreset_wall` (Popoviciu–shift chain without Courant–Fischer). Also, `spherical_centroid_norm_variance_and_shortfall` assumes `0 < p7Norm (sampleMeanVec D)` for conjunct 3 even though it also holds when `p7Norm = 0` (harmless strengthening).
11. **`P2-11` (`Paper7MaxSimDefs.bhatiaDavisInlierLB` `0/0 = 0` convention):** Relies on Lean's `0 / 0 = 0` at the degenerate zero-variance boundary `min (1 + q · μ_bar) AqNorm = 0`. Benign because the hypotheses force the numerator to `0` whenever the denominator vanishes, and matches `THEOREM_T2A.md:254`'s explicit `(with 0/0 := 0)` convention.
12. **`P2-12` (`Paper8OCRDefs` CRC calibration helpers & Scope Card):** Both `crcCalibrateLeftCont` and `crcCalibrateRightContSup` set `rhs := (m : ℝ) * α` using the ambient `Fin m` size rather than `((cal.card + 1 : ℕ) : ℝ) * α` (exact at all leave-one-out call sites `cal = Finset.univ.erase k` on `Fin (n + 1)`, but would silently mis-scale if reused on smaller `cal`). Also note in Scope Card that `64, 65, 67` cover finite-support laws (`Fin N`), `catalan_dyck_subcritical_bound` covers the algebraic Catalan bound (excluding graph DFS counting), and `async_ane_overlap_roofline` covers the algebraic roofline model.

---

## 5. Phase-C Post-Repair Re-Audit & Final Sign-Off

**Auditor Role:** Fresh-Context Phase-C Blind Referee (zero `lake`/`lean` invocations; strictly read-only except this report).  
**Protocol Executed:**
1. **Blind Pass (First):** Read *only* the refreshed comment-stripped files `Paper8OCR{Defs,Spec,Proofs}.stripped.lean` and `Paper3Complete{Defs,Spec,Proofs}.stripped.lean` under `scratch/thm_4d_lean4/verify/stripped_bi2s/`, independently back-translating `crcCalibrateRightContSup` and theorems `#6`, `#19`, `#74` while checking for `0/0` traps, `Nat` subtraction underflow, degenerate edge cases, hardcoded bypasses, and logical gaps.
2. **Ground-Truth Pass (Second):** Cross-checked blind back-translations against Paper #8 `verify_stdlib.py:119-158`, Paper #3 `main.tex` Cor. 1.1 (`lines 244-252`), Prop. A.1(b) (`lines 961-972`), Thm. 5(c) (`lines 758-767`), and Wave 1 `scratch/thm_4d_lean4/lean4/Thm4D1Spec.lean:183-238`.

### 5.1 Verification of `P1-1` (`Paper8OCR` — Row `#74`): **RESOLVED**
- **Stripped Citations:** `Paper8OCRDefs.stripped.lean:123-137` (`crcCalibrateRightContSup`), `Paper8OCRSpec.stripped.lean:104-112`, `Paper8OCRProofs.stripped.lean:1111-1187`.
- **Blind Mathematical Audit:**
  - `crcCalibrateRightContSup` computes `rhs := (m : ℝ) * α` and branches identically to the exact real-line supremum $\sup\{u \in \mathbb{R} : (\sum_{j \in \mathrm{cal} : s_j \le u} l_j) + B \le m\alpha\}$ for any non-negative losses $l_j \ge 0$ and arbitrary score ties:
    1. `(∑ i ∈ cal, l i) + B ≤ rhs` $\implies$ `CRCLambda.posInf` (feasible set is $\mathbb{R}$, $\sup = +\infty$);
    2. `rhs < B` $\implies$ `CRCLambda.negInf` (feasible set is $\emptyset$, $\sup = -\infty$);
    3. Otherwise (`B ≤ rhs < (∑ i ∈ cal, l i) + B`), defines `viol := (cal.image s).filter (fun u => rhs < (∑ i ∈ cal.filter (fun j => s j ≤ u), l i) + B)` and returns `CRCLambda.finite (viol.min' h)` (with `posInf` fallback if `viol = ∅`, unreachable when $l_i \ge 0$). Because the right-continuous cumulative risk jumps at score atoms and stays $\le \mathrm{rhs}$ on $(-\infty, u_{\mathrm{first}})$ and $> \mathrm{rhs}$ on $[u_{\mathrm{first}}, +\infty)$ where $u_{\mathrm{first}} = \min(\mathrm{viol})$, the exact supremum over $\mathbb{R}$ is $u_{\mathrm{first}}$.
  - Zero divisions (no `0/0` hazard), zero `Nat` subtraction, zero hardcoded bypass, and exact tie handling (`cal.image s` deduplicates tied scores).
  - In `Paper8OCRSpec.stripped.lean:109-112`, conjunct 2 of `split_crc_negative_controls_violate` invokes `crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1` inside `crcEvalNonStrictLe` on tied scores `![0, 0]` and valid losses `![1, 1]` ($0 \le l_i \le B = 1$, $\alpha = 1/2$). In `Paper8OCRProofs.stripped.lean:1148-1187`, `hcal_rc` genuinely unfolds `crcCalibrateRightContSup` for both `k : Fin 2`, proves `¬(1 + 1 ≤ 1)`, `¬(1 < 1)`, and `viol = {0}`, yielding `CRCLambda.finite 0`, whence `crcEvalNonStrictLe 0 1 (CRCLambda.finite 0) = 1` for both holdouts and average leave-one-out risk $(1+1)/2 = 1 > 1/2 = \alpha$. Conjunct 1 (`Spec:105-108`, `Proofs:1124-1143`) remains intact.
- **Source Fidelity:** Branch-for-branch exact match with Paper #8 `verify_stdlib.py:119-158` (`_crc_lambda_right_cont_sup` and `_eval_loss_nonstrict_le`).

### 5.2 Verification of `P1-2` (`Paper3Complete` — Row `#6`): **RESOLVED**
- **Stripped Citations:** `Paper3CompleteDefs.stripped.lean:100-105`, `Paper3CompleteSpec.stripped.lean:57-64`, `Paper3CompleteProofs.stripped.lean:506-532`.
- **Blind Mathematical Audit:**
  - The frozen existential Spec (`Paper3CompleteSpec.stripped.lean:57-64`) now enforces symmetry and positive semidefiniteness on both matrices: `SigQᵀ = SigQ ∧ SigKᵀ = SigK ∧ (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigQ v) ∧ (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigK v)`, alongside unit norms (`p3NormSq e_opt = 1 ∧ p3NormSq e_pc1 = 1`), global Rayleigh-quotient maximality of `e_pc1` on `S¹` for `SigK` (`∀ v, p3NormSq v = 1 → quadForm SigK v ≤ quadForm SigK e_pc1`), and strict objective improvement `queryWeightedObj SigQ SigK e_opt < queryWeightedObj SigQ SigK e_pc1`.
  - This completely closes the Phase-A/B negative-definite aligned-matrix exploit: every $2\times 2$ symmetric PSD matrix is a genuine second-moment matrix of real vectors as required by Paper #3 Cor. 1.1 (`main.tex:244-252`).
  - The proof (`Paper3CompleteProofs.stripped.lean:514-532`) constructs strictly PD, misaligned diagonal matrices `SigQ = !![1, 0; 0, 10]` and `SigK = !![10, 0; 0, 8]` (distinct eigenvalues `10 > 8`, unique PC1 up to sign `±![1, 0]`) with `e_opt = ![0, 1]` and `e_pc1 = ![1, 0]`, giving `queryWeightedObj = 1 * 10 = 10 < 80 = 10 * 8`.
  - *Advisory Blind-Audit Note (non-blocking):* At the Spec level alone, existential quantification of `e_pc1` with non-strict `≤` maximality technically permits an isotropic `SigK = I₂` tie-breaking witness (which is still a valid PSD pair where a key-only PC1 loses to `e_opt`, and the actual proof witnesses non-degenerate `diag(10, 8)` with a unique PC1). Universal quantification over all `SigK` top eigenvectors (`∀ e_pc1, p3NormSq e_pc1 = 1 → isMax SigK e_pc1 → ...`) would additionally rule out isotropic tie-breaking in any future tightening.

### 5.3 Verification of `P1-3` (`Paper3Complete` — Row `#19`): **RESOLVED**
- **Stripped Citations:** `Paper3CompleteSpec.stripped.lean:219-228`, `Paper3CompleteProofs.stripped.lean:1789-1937`.
- **Blind Mathematical Audit:**
  - Under `hd : 3 ≤ d`, `hr0 : 0 < r`, `hr2 : r < 2`, there is zero `Nat` subtraction underflow (`d - 2 ≥ 1`, `d - 1 ≥ 2`) and zero `0/0` hazard (`((d - 1 : ℕ) : ℝ) ≥ 2 > 0`, `Real.pi > 0`).
  - All 5 conjuncts of `wall_b_spherical_cap_covering_floor` now form an unbroken analytic chain matching Paper #3 Prop. A.1(b) (`main.tex:966, 971`):
    1. **Numerator upper bound** (`Spec:221-222`, `Proofs:1815-1863`): $\int_0^{2\arcsin(r/2)} (\sin\theta)^{d-2}\,d\theta \le r^{d-1}/(d-1)$ via $\sin\theta = (2\sin(\theta/2))\cos(\theta/2)$, $\cos^{d-2}(\theta/2) \le \cos(\theta/2)$ (using $d - 2 \ge 1$), and FTC on $(2\sin(t/2))^{d-1}/(d-1)$.
    2. **Denominator lower bound** (`Spec:223`, `Proofs:1864-1913`): $\pi/(d-1) \le \int_0^\pi (\sin\theta)^{d-2}\,d\theta$ via $[0,\pi/2] + [\pi/2,\pi]$ split, $\sin(\pi - \theta) = \sin\theta$ symmetry, Jordan's inequality `Real.mul_le_sin` ($\frac{2}{\pi}\theta \le \sin\theta$ on $[0, \pi/2]$), and FTC.
    3. **Normalized spherical cap ratio bound** (`Spec:224-225`, `Proofs:1914-1926`): dividing positive conjunct 1 by positive conjunct 2 cancels $(d - 1)$ identically to give $\frac{\int_0^{2\arcsin(r/2)} (\sin\theta)^{d-2}\,d\theta}{\int_0^\pi (\sin\theta)^{d-2}\,d\theta} \le \frac{r^{d-1}}{\pi}$.
    4. **Covering-number evaluation** (`Spec:226-227`, `Proofs:1928-1935`): $2^B \cdot ((2^{-B/(d-1)})^{d-1}/\pi) = 1/\pi$ (and $r_0 := 2^{-B/(d-1)} \in (0, 1] \subset (0, 2)$ lies inside the universally quantified domain of conjunct 3).
    5. **Strict contradiction** (`Spec:228`, `Proofs:1936-1937`): $1/\pi < 1$ via `Real.pi_gt_three`.

### 5.4 Cross-Wave Check for `P2-6` (`Thm4D1Spec.lean`)
- Verified `scratch/thm_4d_lean4/lean4/Thm4D1Spec.lean:183-238` (Wave 1, Group 5) already formalizes Paper #3 Theorem 5(c) (`main.tex:758-767`) in full generality: `sylvester_hadamard_orthogonal_and_flat`, `block_hadamard_gate_commutator` (exact eq. 26 Frobenius identity), `block_hadamard_commutator_eq_zero_iff`, `block_hadamard_commutator_diag_entry`, `pre_gate_inverse_fwht_contraction`, and `pre_gate_sigmoid_strict_contraction`. `P2-6` and Section 3.1 have been updated accordingly so that only Thm. 5(b) eq. (25) (FWHT Rademacher Hoeffding tail) is listed as outside Lean across Waves 1 + 2B.

### 5.5 Final Phase-C Sign-Off
- **Final Counts:** **`0` P0** / **`0` P1** / **`12` P2** (advisory / Scope-Card documentation).
- **Final Verdict:** **`PASS WITH P2 NOTES`** — all **77/77** Wave 2B (`fs-bi2s`) frozen theorems are semantically sound, non-vacuous, and mathematically faithful to their source claims.
