# Formalization & Verification Scope Card (`thm_4d_lean4`)

**Date:** 2026-12-09  
**Toolchain:** `leanprover/lean4:v4.36.0` (Lake `5.0.0`, cached `Mathlib v4.36.0`)  
**Trusted Computing Base (Proved Suites):** Lean 4.36 kernel (independently cross-checked by `leanchecker`, `leanchecker-paranoid`, and Rust kernel `nanoda_bin 0.4.17`) + standard axioms strictly within `{propext, Classical.choice, Quot.sound}`. **Zero** `sorry` / `admit` in proved suites, **zero** `native_decide` (`Lean.ofReduceBool` / `Lean.trustCompiler`), **zero** custom axioms, **zero** `unsafe` / `implemented_by` / `extern`.

---

## 1. Executive Status Matrix

| Suite | Lean Modules | Proved vs. Frozen | Verification Status |
| :--- | :--- | :--- | :--- |
| **Suite 1 (`4D-1` ML Geometry)** | `Thm4D1Defs.lean`, `Thm4D1Spec.lean`, `Thm4D1Proofs.lean` | **29 proved** (0 `sorry`) | **PASS (All 4 Layers, 0 P0 / 0 P1)** — `29/29` raw kernel `Expr` match, `29/29` axioms standard, `leanchecker` & `leanchecker-paranoid` PASS, `29/29` Layer B vacuity PASS, Layer C numerical PASS, Layer D Blind Referee PASS (`SC-1`–`SC-6` documented below). Untouched in Phase C. |
| **Suite 2 (`D4-LIU` Wave-2 Challenge Spec)** | `D4LiuSpec.lean` + `D4_BLUEPRINT_DAG.md` | **14 defs + 8 frozen Wave-2 `sorry` signatures** | **PASS — FROZEN FOR WAVE 2 (0 P0 / 0 P1)** — compiles cleanly (`8` expected `sorry` stubs), Layer C numerical checks PASS, Layer D Blind Referee confirmed 100% mathematical fidelity (`SC-7` documented below). Untouched in Phase C. |
| **Suite 3 (`4D-2` Half-1 `BW₁₆` Farkas Shard)** | `BW16FarkasShardDefs.lean`, `BW16FarkasShardData.lean`, `BW16FarkasShardSpec.lean`, `BW16FarkasShard.lean` | **3 frozen shard theorems + 1 data theorem + 16 geometric/algebraic soundness theorems** (0 `sorry`) | **PASS (Phase C `P1-1` Resolved)** — formally binds all 100 exact-integer Farkas duals directly to first-principles `BW₁₆ = RM(1,4) + 2 D₁₆` and `F_{v₁₂}(BW₁₆)`; `3/3` raw kernel `Expr` bit-for-bit identical, `31/31` axioms standard, `leanchecker`, `leanchecker-paranoid`, and Rust `nanoda_bin` (`8,012` decls, `0` errors) PASS, `20/20` Layer B vacuity PASS, `7/7` adversarial `P1-1` negative controls rejected (`SC-8` documented below). |
| **Half-2 Gate (`BW₁₆` Exterior Bloch–Hessian)** | `comp/BW16_HALF2_COMPRESSION_GATE.md`, `comp/bw16_half2_compression_gate.json` | **No Lean shard emitted (`KILL`)** | **MANDATORY KILL GATE TRIGGERED** — exact 6-design LP ceiling $r_0^{\max} = 0.476171$ and 2nd-order SDP wall $r_{\mathrm{crit}} \approx 0.118 < 0.1217$ leave $\ge 12{,}922$ exterior leaves ($6.5\times$ over the $\le 2{,}000$ Wave-2 threshold). |

---

## 2. Complete Inventory of Proved & Frozen Declarations

### 2.1 Suite 1 — `Thm4D1Proofs.lean` vs. Frozen `Thm4D1Spec.lean` (29 Proved Theorems)

| # | Theorem | Paper Source | Formalized Mathematical Result |
|---:|---|---|---|
| 1 | `cH_strictMono` | Paper #2 Thm. 1(1) | $c_H(t)$ is strictly increasing on $[0, \infty)$. |
| 2 | `cH_ge_one` | Paper #2 Thm. 1(1) | $\forall t \ge 0,\; 1 \le c_H(t)$. |
| 3 | `cH_lt_linear` | Paper #2 Thm. 1(1) | $\forall t > 0,\; c_H(t) < 1 + t/2$. |
| 4 | `sason_verdu_pointwise_kl_hellinger` | Paper #2 Thm. 1(1) | For $p, q \in \Delta^{V-1}$, $\omega \ge 0$, $\forall y,\, p_y \le e^\omega q_y$: $D_{\mathrm{KL}}(p\|q) \le 2 c_H(\omega) H^2(p,q) \le (2 + \omega) H^2(p,q)$. |
| 5 | `softmax_likelihood_ratio_le_exp_osc` | Paper #2 Thm. 1(1) | For $V \ge 1$, $\forall y,\, p(z)_y \le e^{\mathrm{osc}(\Delta z)} p(z + \Delta z)_y$. |
| 6 | `softmax_kl_le_cH_hellinger` | Paper #2 Thm. 1(1) | $D_{\mathrm{KL}}(p(z)\|p(z+\Delta z)) \le 2 c_H(\mathrm{osc}(\Delta z)) H^2(p(z), p(z+\Delta z))$. |
| 7 | `chordLength_sq_le_two_chordEnergy` | Paper #2 Thm. 1(2) | Cauchy–Schwarz chord bound $L(w, z, dz)^2 \le 2 E_F(w, z, dz)$ on $C^1$ logit paths. |
| 8 | `fisher_rao_chord_bound` | Paper #2 Thm. 1(2) | Full chain $\sum_x w_x D_{\mathrm{KL}}(p(z_0(x))\|p(z_1(x))) \le \frac{1}{2} c_H(\omega_{\max}) d_F(w,z_0,z_1)^2 \le c_H(\omega_{\max}) E_F \le (1 + \frac{1}{2}\omega_{\max}) E_F$ via FTC & Minkowski in `EuclideanSpace`. |
| 9 | `vocab_free_softmax_kl_perturbation` | Paper #2 Lem. 2 | $|D_{\mathrm{KL}}(p\|p(z_0+\Delta z)) - D_{\mathrm{KL}}(p\|p(z_0))| \le \mathrm{osc}(\Delta z) \le \sqrt{2}\|\Delta z\|_2$. |
| 10 | `moe_layer_cake_integral_cap` | Paper #2 Thm. 2 proof | Exact evaluation $\int_0^1 f_{\max}\min(2 B_\eta 2^{-R}, 2\bar\sigma 2^{-R}/u)\,du = 2 f_{\max}\bar\sigma(1 + \ln(B_\eta/\bar\sigma)) 2^{-R}$. |
| 11 | `moe_single_swap_kl_lower_bound` | Paper #2 Thm. 2 proof | Deterministic single-swap lower bound $D_{\mathrm{KL}}(p_{\mathrm{ref}}\|p(z_{\mathrm{pert}})) \ge \delta_{\mathrm{exp}}/2$. |
| 12 | `moe_router_flip_two_sided_scaling` | Paper #2 Thm. 2 core | Two-sided $\Theta(2^{-R})$ sandwich $C_{\mathrm{LB}} 2^{-R} \le \mathrm{KL}_{\mathrm{free}}(R) \le C_{\mathrm{UB}} 2^{-R} + C_{\mathrm{frz}} 2^{-2R}$ and asymptotic flip dominance $(\mathrm{KL}_{\mathrm{free}} - \mathrm{KL}_{\mathrm{frz}})/\mathrm{KL}_{\mathrm{free}} \to 1$. |
| 13 | `qCrit_mem_Ioc` | Paper #2 Eq. (9) | For $p_{\mathrm{det}} \in (\frac{1}{2}, 1]$, $q_{\mathrm{crit}}(p_{\mathrm{det}}) \in (0, \frac{1}{2}]$. |
| 14 | `cot_subcritical_iff_positive_drift` | Paper #2 Thm. 3(2) | $q_F < q_{\mathrm{crit}}(p_{\mathrm{det}}) \iff 1 < 2(1 - q_F) p_{\mathrm{det}}$. |
| 15 | `cot_inflation_exact_solution` | Paper #2 Thm. 3(2) | Exact closed-form solution $E_1 = \frac{1}{2p_b-1}$, $M = \mathrm{cotInflation}(q_F, p_{\mathrm{det}}) \ge 1$ of the subcritical fixed-point equations. |
| 16 | `cot_inflation_satisfies_fixed_point` | Paper #2 Thm. 3(2) | Explicit existence/non-vacuity witness that the closed-form $(E_1, M)$ solves both fixed-point equations with $E_1 > 0, M \ge 1$. |
| 17 | `cot_critical_no_finite_excursion` | Paper #2 Thm. 3(2) | For $q_{\mathrm{crit}} \le q_F < 1$, no real $E_1 > 0$ satisfies $E_1 = 1 + 2(1 - p_b) E_1$. |
| 18 | `cot_supercritical_derailment_prob` | Paper #2 Thm. 3(2) | For $q_{\mathrm{crit}} < q_F < 1$: $0 < p_b < \frac{1}{2}$, quadratic roots $\{1, \frac{p_b}{1-p_b}\}$, and derailment probability $1 - \frac{p_b}{1-p_b} = \frac{1-2p_b}{1-p_b} > 0$. |
| 19 | `renyi2_fisher_trace_bounds` | Paper #2 Lem. 3(1) | $\sum_y p_y(1 - p_y) = 1 - \sum_y p_y^2 \in [1 - p_{y_1},\; 2(1 - p_{y_1})]$. |
| 20 | `renyi2_fisher_quad_bound` | Paper #2 Lem. 3(1) | $\sum_y p_y (\Delta z_y - \mathbb{E}_p[\Delta z])^2 \le (1 - p_{y_1}) (\mathrm{osc}\,\Delta z)^2$. |
| 21 | `cone_pointwise_energy_split` | Paper #3 Thm. 1(b) | Exact pointwise norm decomposition $\|\tilde k\|_2^2 = \frac{\kappa^2(r-\bar r)^2 + r^2}{\kappa^2+1}$ and $\|\tilde k^\perp\|_2^2 = \frac{r^2}{\kappa^2+1}$. |
| 22 | `cone_blowup_identity` | Paper #3 Thm. 1(b) | Finite-distribution variance blow-up ratio $\frac{\mathbb{E}[\|\tilde k\|^2]}{\mathbb{E}[\|\tilde k^\perp\|^2]} = 1 + \kappa^2(1 - \bar r^2 / \mathbb{E}[r^2])$. |
| 23 | `cone_nsr_invariance_vs_blowup` | Paper #3 Thm. 1(b) | Inner-product invariance $\langle q, k\rangle = \langle q, \tilde k\rangle = \langle q, \tilde k^\perp\rangle$ and squared NSR identities for additive centering vs. rank-1 deflation. |
| 24 | `sylvester_hadamard_orthogonal_and_flat` | Paper #3 Thm. 5(b)–(c) | Constructive witness: Sylvester Hadamard $H_{2^s}$ is orthogonal ($H_{2^s}^\top H_{2^s} = I$) and flat ($(H_{2^s})_{ij}^2 = 2^{-s}$) for all $s \in \mathbb{N}$. |
| 25 | `block_hadamard_gate_commutator` | Paper #3 Thm. 5(c) | Exact Frobenius commutator $\|H^\top D_\sigma H - D_\sigma\|_F^2 = 2\sum_r\sum_i(\sigma(r,i)-\bar\sigma_r)^2$ for block-$g$ Rademacher-signed flat orthogonal $H$. |
| 26 | `block_hadamard_commutator_eq_zero_iff` | Paper #3 Thm. 5(c) | $\|H^\top D_\sigma H - D_\sigma\|_F^2 = 0 \iff \sigma$ is constant on every $g$-coordinate block. |
| 27 | `block_hadamard_commutator_diag_entry` | Paper #3 Thm. 5(c) | Exact diagonal entry $(H^\top D_\sigma H - D_\sigma)_{(r,i),(r,i)} = \bar\sigma_r - \sigma(r,i)$. |
| 28 | `pre_gate_inverse_fwht_contraction` | Paper #3 Thm. 5(c) | Pre-gate Lipschitz contraction $\|D_\sigma \tilde o - D_\sigma o\|_2^2 \le M_\sigma^2 \|\tilde o - o\|_2^2$. |
| 29 | `pre_gate_sigmoid_strict_contraction` | Paper #3 Thm. 5(c) | Strict contraction $\|D_\sigma \tilde o - D_\sigma o\|_2^2 < \|\tilde o - o\|_2^2$ for $0 < \sigma_i < 1$ and $\tilde o \ne o$. |

### 2.2 Suite 2 — Frozen Wave-2 Challenge Spec `D4LiuSpec.lean` (14 Defs + 8 `sorry` Signatures)

All 8 signatures below are **intentionally frozen Wave-2 challenge stubs** (`sorry`), audited as mathematically exact against Tianle Liu (`arXiv:2611.00100v2`) and `bw128_zero_mc_lb.py` (see `D4_BLUEPRINT_DAG.md` for the Wave-2 proof plan):
1. `d4_lattice_characterization` — $|\det(\mathrm{D4Basis})| = 2$ and $\Lambda(\mathrm{D4Basis}) = \{x \in \mathbb{Z}^4 : \sum x_i \in 2\mathbb{Z}\}$.
2. `d4_nsm_exact` — `latticeNSM 4 D4Basis = 13 / (120 * √2)`.
3. `liu_theorem_A_d4_global_optimality` — $G_{D_4} \le G(\Lambda)$ for every 4D lattice, with equality iff `IsSimilarLattice D4Basis B`.
4. `ajjanagadde_circular_cone_concavity` — $\Omega \mapsto (g_{\mathrm{cone}}(d, \Omega))^{-d/2}$ is concave on $(0, \omega_{d-1}/2)$ for $d \ge 2$.
5. `minkowski_voronoi_facet_bound` — $2d \le \mathrm{voronoiFacetCount}\ B \le 2(2^d - 1)$ for $d \ge 1, \det B \ne 0$.
6. `liu_theorem_B_facet_lower_bound` — $\mathrm{liuFacetBound}(d, \mathrm{voronoiFacetCount}\ B) \le \mathrm{latticeNSM}\ d\ B$.
7. `liu_theorem_B_universal_lower_bound` — $G_{\mathrm{sphere}}(d) < G_{\mathrm{liu,univ}}(d) \le \mathrm{latticeNSM}\ d\ B$.
8. `liu_theorem_B_recovers_hexagon_2d` — $\mathrm{liuFacetBound}\ 2\ 6 = \frac{5}{36\sqrt{3}}$.

### 2.3 Suite 3 — `BW16FarkasShard*.lean` (Phase C `P1-1` Resolution + 100-Dual Pure-Kernel Shard)

#### Phase C Resolution of Blocking Finding `P1-1`
Prior to Phase C, `BW16FarkasShardDefs.lean` checked Farkas certificates algebraically over arbitrary 16D linear systems `(c.eqs, c.ineqs)` without defining $\mathrm{BW}_{16}$, $v_{12}$, or the $F_{v_{12}}(\mathrm{BW}_{16})$ facet halfspaces. Phase C closes `P1-1` from first principles in `BW16FarkasShardDefs.lean`, `BW16FarkasShardData.lean`, `BW16FarkasShardSpec.lean`, and `BW16FarkasShard.lean`:

1. **First-Principles Barnes–Wall Lattice $\mathrm{BW}_{16} \subset \mathbb{Z}^{16}$:**
   - `rm14Bit` / `rm14Codeword`: 1st-order Reed–Muller code $\mathrm{RM}(1,4) \subset \{0,1\}^{16}$ (`32` affine Boolean codewords over $\mathbb{F}_2^4$).
   - `InD16 q` ($\sum_{i=0}^{15} q_i = 2k$) and `InBW16 w` ($\mathrm{BW}_{16} = \mathrm{RM}(1,4) + 2 D_{16}$, norm-8 minimal vectors, covolume $2^{12} = 4096$).
   - `isInBW16` ($O(1)$ exact integer membership checker) + `isInBW16_sound : ∀ w, isInBW16 w = true → InBW16 w`.
   - `v12BW16 := ⟨-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, 0, 0, 0, 0, 0, 0⟩` with `v12BW16_in_BW16 : InBW16 v12BW16`, `v12BW16_norm_sq : dot16 v12BW16 v12BW16 = 12`, and `BW16FarkasData.v12Normal_eq_v12BW16 : v12Normal = v12BW16`.
2. **Geometric Norm-12 Voronoi Facet $F_{v_{12}}(\mathrm{BW}_{16})$ & Halfspace Bridge:**
   - `InBW16VoronoiFacetF12 y`: $v_{12} \cdot y = 0$ and $\forall w \in \mathrm{BW}_{16},\; w \cdot (y + \frac{1}{2}v_{12}) \le \frac{1}{2}\|w\|^2$.
   - `zero_in_BW16VoronoiFacetF12 : InBW16VoronoiFacetF12 (fun _ => 0)`: explicit first-principles non-emptiness proof certifying the facet center $y = 0$ ($x = v_{12}/2$) belongs to $V(\mathrm{BW}_{16}) \cap H_{v_{12}}$.
   - `IsBW16F12Halfspace N rhs`: exact characterization of the three $\mathrm{BW}_{16}$ neighbor orbits (`W8_6`: $72$, `W8_4`: $378$, `W12_8`: $378$; `828` total) projecting orthogonally onto $v_{12}^\perp$ with RHS `6`.
   - `checkBW16F12Halfspace` + `checkBW16F12Halfspace_sound` + **`isBW16F12Halfspace_valid_on_facet`**: proves unconditionally that every `IsBW16F12Halfspace N rhs` satisfies `dot16R N y ≤ (rhs : ℝ)` for every $y \in F_{v_{12}}(\mathrm{BW}_{16})$.
3. **Polytope-Bound Checkers & Geometric Soundness Bridges:**
   - `checkEqsBW16F12` + `checkEqsBW16F12_sound`: verifies `(v12BW16, 0) ∈ eqs` and every row in `eqs` satisfies `BW16F12FaceConstraint`.
   - `checkBW16F12Binding` + `checkFarkasCert_eq_binding_and_algebraic`: ties every `eqs`, `ineqs`, and `forcedNormal`/`forcedRhs` directly to $F_{v_{12}}(\mathrm{BW}_{16})$.
   - `FarkasCertSound` + `checkParallelEmpty_sound`, `checkEmptyFace_sound`, `checkLowerDimFace_sound`, `checkFarkasCert_sound`: eliminates `c.ineqs` from the geometric conclusions of `EmptyFace` and `LowerDimFace` via `isBW16F12Halfspace_valid_on_facet`, proving directly on `InBW16VoronoiFacetF12` that every certified face is empty or strictly drops dimension with a valid $F_{v_{12}}$ forced halfspace and nullspace witness.
4. **Frozen Shard Theorems (`BW16FarkasShardSpec.lean` & `BW16FarkasShard.lean`):**
   - `bw16_farkas_shard100_all_valid`: `bw16FarkasShard100.length = 100 ∧ bw16FarkasShard100.all checkFarkasCert = true` (pure-kernel `decide +kernel`).
   - `bw16_farkas_shard100_all_f12_bound`: `bw16FarkasShard100.all checkBW16F12Binding = true`.
   - `bw16_farkas_shard100_sound`: `∀ c ∈ bw16FarkasShard100, FarkasCertSound c`.
   - **Adversarial Negative Controls (`7/7` REJECTED via `decide +kernel`):** Referee's toy spoof `x₀ = 0 ∧ x₀ = 1`, missing `(v12BW16, 0)`, perturbed normal `n0 + e₀`, wrong RHS `5`, `v12BW16` as halfspace, non-$\mathrm{BW}_{16}$ vectors, and fake `emptyFace` with non-$F_{v_{12}}$ inequalities are all strictly rejected by `checkBW16F12Binding` and `checkFarkasCert`.

---

## 3. Scope Card Disclosures (`SC-1` through `SC-8`)

Every boundary identified by the Fresh-Context Blind Referee (`4D-Ref`, `verify/BLIND_REFEREE_REPORT.md`) is explicitly recorded below so downstream readers never mistake a scoped formalization for a broader claim.

| ID | Scope Item | Exact Formalization Boundary & What Is NOT Claimed |
| :--- | :--- | :--- |
| **`SC-1`** | `klDiv` totalized real division (`Thm4D1Defs.lean`) | `klDiv p q := ∑ y, p y * Real.log (p y / q y)` inherits Lean's real division (`a / 0 = 0`, `Real.log 0 = 0`), so it agrees with the extended-real KL divergence **only under the absolute-continuity precondition $p \ll q$** (`q y = 0 → p y = 0`). All 5 call sites in `Thm4D1Spec.lean` enforce $p \ll q$ (either via `∀ y, p y ≤ exp ω * q y` or via `q = softmax _ > 0`); callers outside this suite must enforce $p \ll q$ explicitly. |
| **`SC-2`** | Paper #2 Thm. 1 scope (`Thm4D1Defs.lean`, `Thm4D1Spec.lean`) | `fisher_rao_chord_bound` is formalized over **finite discrete context spaces** `(Fin X, w)` (with `hω` quantifying over all `x : Fin X`, including `w x = 0`, rather than `ess sup` on `w x > 0`) and **$C^1$ logit-space paths** (`IsC1LogitPath`), rather than general probability measure spaces or general absolutely continuous (AC) parameter-space curves with non-differentiable kinks (e.g., piecewise-linear ReLU activations). Note that taking the infimum over all $C^1$ logit paths yields a geodesic distance $\le$ the parameter-space infimum, making the lower-bounding LHS stronger. **Not formalized:** Paper #2 Thm. 1(3) (Hilbert Efron–Stein additivity), Thm. 1(4) (box-constrained / discrete KKT allocation), the Taylor expansion $c_H(t) = 1 + t/6 + O(t^2)$, and the $V = 2$ Sason–Verdú sharpness witness. |
| **`SC-3`** | Paper #2 Thm. 2 deterministic interface (`moe_router_flip_two_sided_scaling`) | `moe_router_flip_two_sided_scaling` formalizes the **post-expectation / post-Markov-Tonelli deterministic scaling sandwich** taking abstract functions `KL_free, KL_frz, P_flip : ℝ → ℝ` and hypotheses `h_lb`, `h_ub_split`, `h_pflip`, `h_frz`. Standalone helper lemmas `moe_layer_cake_integral_cap` and `moe_single_swap_kl_lower_bound` are proved separately. **Not formalized:** probability space construction, conditional Markov inequality, Tonelli derivation from Assumptions (A1)–(A4), deterministic Top-$k$ single-swap isolation / flip-necessity order-statistics lemmas, Paley–Zygmund verification of (A4) ($q_0 = 1/24$), and Paper #2 Eq. (8) exact asymptotic constant $\lim_{R\to\infty} 2^R \mathbb{E}[\mathrm{KL}_{\mathrm{free}}(R)] = C_{\mathrm{asymp}}$. |
| **`SC-4`** | Paper #2 Thm. 3(2) & Lem. 3(1) algebraic scope (`cot_*`, `renyi2_*`) | `cot_inflation_exact_solution`, `cot_inflation_satisfies_fixed_point`, `cot_critical_no_finite_excursion`, and `cot_supercritical_derailment_prob` formalize **only the deterministic first-step algebraic fixed-point equations** and root structure of Paper #2 Thm. 3(2), together with Rényi-2 Fisher trace/quadratic bounds (Lem. 3(1)). **Not formalized:** the underlying stochastic Markov chain $(D_n)$, Optional Stopping Theorem on bounded martingales, Monotone Convergence, Wald's identity, $\mathbb{E}[\tau_{1\to 0}] = +\infty$ / null-recurrence at $q_F = q_{\mathrm{crit}}$, selection of the minimal root $p_b/(1-p_b)$ over $1$ for $\mathbb{P}(\tau_{1\to 0} < \infty)$, Paper #2 Thm. 3(1) (horizon compounding, Bretagnolle–Huber, Mill's-ratio greedy survival), and Lem. 3(2)–(3). |
| **`SC-5`** | Paper #3 Thm. 1(b) scope (`cone_*`) | `cone_pointwise_energy_split`, `cone_blowup_identity`, and `cone_nsr_invariance_vs_blowup` formalize Paper #3 Thm. 1(b) over finite discrete distributions with abstract scalar baseline variance parameters $V_{0,\mathrm{mc}}, V_{0,\mathrm{defl}}$ (squared NSR form). **Not formalized:** Haar $O(d-1)$ unbiasedness/variance (Paper #3 Thm. 1(a)), 32 B packing / `Defl240` subspace projection (Thm. 1(c)), and optimal axis Corollary 1 ($e_0^\star$). |
| **`SC-6`** | Paper #3 Thm. 5(c) scope (`sylvester_*`, `block_hadamard_*`, `pre_gate_*`) | Formalizes the Sylvester Hadamard orthogonality/flatness witness, exact Frobenius gate commutator $\|H^\top D_\sigma H - D_\sigma\|_F^2$, block-constant vanishing iff, exact diagonal entry $\bar\sigma_r - \sigma(r,i)$, and pre-gate contraction (squared form). **Not formalized:** explicit spectral-norm corollary $\|H^\top D_\sigma H - D_\sigma\|_2 \ge \max_{r,i}|\sigma(r,i) - \bar\sigma_r|$, explicit $y_{\mathrm{post}} - y_{\mathrm{pre}} = (H^\top D_\sigma H - D_\sigma)\tilde o$ identity, and Paper #3 Thm. 5(a)–(b) (Stage-1/Stage-2 $\tanh(\omega_S/4)$ separation and Rademacher Hoeffding incoherence). |
| **`SC-7`** | Wave-2 `D4LiuSpec.lean` status | `D4LiuSpec.lean` contains **14 verified definitions and 8 frozen `sorry` theorem stubs** targeting Tianle Liu (`arXiv:2611.00100v2`). No Wave-2 proofs are claimed here; `D4_BLUEPRINT_DAG.md` records the proof roadmap. |
| **`SC-8`** | `BW16FarkasShard` 100-dual canary shard boundary & Half-2 `KILL` | `BW16FarkasShard` formally certifies a **100-certificate canary shard** (`14 PARALLEL_EMPTY` + `5 EMPTY_FACE` + `81 LOWER_DIM_FACE`, covering face dimensions `14..4`, support sizes `1..9`, max denominator bits `3`, referencing `164` distinct $F_{v_{12}}$ normals + $v_{12}$) extracted from `comp/bw16_farkas_duals.json` (manifest `comp/bw16_farkas_shard100_manifest.json`). All 100 shard certificates are verified pairwise distinct and bit-for-bit matched to `bw16_farkas_duals.json` externally in Python/Layer C (pairwise distinctness is not asserted inside the Lean `bw16_farkas_shard100_all_valid` predicate). **Not formalized in Lean:** the full `1,007`-dual / `4,427`-orbit BFS pruning tree, the $|\mathrm{Sym}(F_{v_{12}})| = 2{,}903{,}040$ Gram-matrix symmetry group, active-facet strict interior witnesses, and the Half-2 exterior Bloch–Hessian certification (killed by the mandatory 15-minute compression gate in `comp/BW16_HALF2_COMPRESSION_GATE.md`). |

---

## 4. Mechanical Verification Summary (Phase B + Phase C)

- **Suite 1 (`Thm4D1Proofs` — unchanged since Phase B):** `audit_lean_proof.py` PASS (`0` err, `0` warn); `29/29` raw kernel `Expr` alpha-equivalent; `29/29` axioms strictly `[propext, Classical.choice, Quot.sound]`; `leanchecker` (`2.22 GiB` RSS) & `leanchecker-paranoid` (`2.15 GiB` RSS) PASS; `29/29` Layer B isolated vacuity PASS; Layer C numerical falsification PASS (`0` failures across `320,020+` trials); Layer D Blind Referee PASS.
- **Suite 2 (`D4LiuSpec` — unchanged since Phase B):** Compiles cleanly (`8` expected Wave-2 `sorry` stubs), Layer C numerical checks PASS, Layer D Blind Referee PASS — Ready to Freeze.
- **Suite 3 (`BW16FarkasShard` — Phase C re-verified after `P1-1` fix, receipt `verify/phase_c_receipt.json`):**
  - Sequential builds (`-j1`): `BW16FarkasShardDefs` (`6.10 s`, `1.53 GiB` RSS), `BW16FarkasShardData` (`5.76 s`, `1.51 GiB` RSS), `BW16FarkasShardSpec` (`4.21 s`, `1.43 GiB` RSS), `BW16FarkasShard` (`11.08 s`, `1.67 GiB` RSS), all `+0.00 MiB` swap delta.
  - `audit_lean_proof.py --run-lean` (`BW16FarkasShardDefs`, `BW16FarkasShardData`) and `--spec --run-lean --vacuity-check` (`BW16FarkasShard`): **PASS (`0` errors, `0` warnings)**.
  - `#print axioms`: **31/31** declarations strictly within `{propext, Classical.choice, Quot.sound}` (`v12BW16_norm_sq` uses `0` axioms; `0` `sorryAx`, `0` `Lean.ofReduceBool`).
  - Raw kernel `Expr` + `levelParams` diff (`BW16FarkasShardSpec` vs. `BW16FarkasShard`): **3/3 bit-for-bit identical**.
  - Independent kernels: `leanchecker` PASS (`34.15 s`, `1.40 GiB` RSS), `leanchecker-paranoid` PASS (`34.87 s`, `1.35 GiB` RSS), Rust `nanoda_bin` PASS (`8,012` declarations checked, `0` typechecker errors, `16.51 s`, `1.71 GiB` RSS).
  - Isolated Layer B opaque-conclusion vacuity probes: **20/20 PASS** (`0` out-of-span errors, `0` parse/scoping errors).
  - Adversarial `P1-1` negative controls: **7/7 REJECTED** in pure kernel (`decide +kernel`).
  - Updated `BW16FarkasShard*.lean` mirrored to `comp/` and comment-stripped copies regenerated in `verify/stripped/`.


---

## Wave-2 Addendum (`fs-4ojy`, 2026-12-09)

### Newly Proved Pure-Kernel Modules (`0 sorry`, `0 native_decide`, `0 custom axioms`)
1. **Suite A — `BW16FarkasAll1007` (`1,007 / 1,007` exact-$\mathbb{Q}$ $BW_{16}$ $F_{v_{12}}$ Farkas duals across 10 shards `BW16FarkasS00`..`BW16FarkasS09`):**
   - Proves `bw16_farkas_all1007_all_valid` (length `1,007` + all valid), `bw16_farkas_all1007_all_f12_bound` (first-principles `BW_16 = RM(1,4) + 2 D_16` & `F_{v_{12}}` binding), `bw16_farkas_all1007_type_counts` (`14` `PARALLEL_EMPTY`, `5` `EMPTY_FACE`, `988` `LOWER_DIM_FACE`), and `bw16_farkas_all1007_sound` (geometric soundness directly on `InBW16VoronoiFacetF12`).
   - Verified by Lean 4.36 (`decide +kernel`), `leanchecker`, `leanchecker-paranoid`, independent Rust kernel `nanoda_bin` (`623,383` exported NDJSON lines, `0` errors), `audit_lean_proof.py --spec --run-lean --vacuity-check`, and Layer D Blind Referee (`WAVE2_REFEREE_REPORT.md`: `ACCEPT_WITH_SCOPE_NOTES`, `0 P0`, `0 P1`).
   - **Explicit Wave-2 Scope Notes (`A-1`–`A-3`):**
     - `A-1`: Pairwise distinctness (`1,007` unique serialized certificates) and 1-to-1 bijection with `comp/bw16_farkas_duals.json` are mechanically verified in Layer C (`verify_bw16_all1007.py`), not as a Lean `List.Nodup` theorem; distinct BFS `(parent_orbit, candidate_child)` orderings can share unordered constraint sets.
     - `A-2`: Primal interior witnesses (`33,558`), $\operatorname{Sym}(F_{v_{12}})$ orbit completeness (`4,427` orbits), $P_{828} \subseteq F_{v_{12}}$ inclusion, and exact face-lattice moment integration remain in Paper #5's exact-$\mathbb{Q}$ Python verifier (`exact_f12_bfs_farkas.py`), outside `BW16FarkasAll1007`.
     - `A-3`: Under the Layer D read-list protocol, `BW16FarkasShardDefs`, `BW16FarkasNormals`, `BW16FarkasS00`, `BW16FarkasS09`, `BW16FarkasAll1007Data/Spec/All1007` were inspected directly while `S01`–`S08` were verified mechanically across all 3 kernels and Layer C bit-exact parsing.
2. **Suite B — `D4LiuW2M1Proofs` (Tianle Liu `arXiv:2611.00100v2`, Milestone W2-M1 — 4/4 Proved):**
   - Proves `d4_lattice_characterization` (`D4LiuSpec` #1), `d4_nsm_exact` (`D4LiuSpec` #2: exact 4D Lebesgue NSM `13 / (120 * √2)`), `liu_theorem_B_recovers_hexagon_2d` (`D4LiuSpec` #8: `5 / (36 * √3)`), and `minkowski_voronoi_facet_upper_bound` (exact upper half of `D4LiuSpec` #5: `∀ d ≥ 1, ∀ B full-rank, voronoiFacetCount B ≤ 2 * (2 ^ d - 1)`, proving `Finite S` so `Set.ncard` is exact).
   - Verified by Lean 4.36, `audit_lean_proof.py --spec --run-lean --vacuity-check` (`4/4` PASS), raw kernel `Expr` diff (`4/4` vs `D4LiuW2M1Spec`, `3/3` vs `D4LiuSpec`), `leanchecker`, `leanchecker-paranoid`, and Layer D Blind Referee (`WAVE2_REFEREE_REPORT.md`: `ACCEPT_WITH_SCOPE_NOTES`, `0 P0`, `0 P1`).
   - **Remaining Open Signatures (isolated in `D4LiuSpec.lean`):** `liu_theorem_A_d4_global_optimality`, `ajjanagadde_circular_cone_concavity`, lower half (`2 * d ≤ voronoiFacetCount B`) of `minkowski_voronoi_facet_bound`, `liu_theorem_B_facet_lower_bound`, and `liu_theorem_B_universal_lower_bound`.
   - **Explicit Wave-2 Scope Notes (`B-1`–`B-3`):**
     - `B-1`: `coneRadiusOfSolidAngle` is mathematically intended for $d \ge 2$ and $0 \le \Omega < \tfrac{1}{2}\operatorname{Area}(S^{d-1})$ ($m \ge 3$); outside that domain `sSup` returns the Lean junk value `0`.
     - `B-2`: Equivalence of `IsVoronoiRelevant` with $(d-1)$-dimensional geometric facets and Liu's full Theorem A/B lower bounds belong to Milestones W2-M2 and W2-M3.
     - `B-3`: `int_coords_unique` is an unused private helper in `D4LiuW2M1Proofs.lean`, and `hd`/`hdet` in `minkowski_voronoi_facet_upper_bound` are retained in the public signature to match the standard full-rank theorem statement (verified non-vacuous by Layer B).
