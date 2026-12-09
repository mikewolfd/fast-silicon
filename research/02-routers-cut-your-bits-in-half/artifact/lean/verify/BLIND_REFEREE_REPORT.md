# Layer D Blind Referee Audit Report (Comment-Stripped Back-Translation)

**Auditor:** `4D-Ref` (Fresh-Context Adversarial Blind Referee)  
**Epistemic Isolation:** Audited strictly from comment-stripped Lean files in `verify/stripped/` against source research manuscripts (`research/02-routers-cut-your-bits-in-half/main.tex`, `research/03-keys-arent-spheres/main.tex`, `research/05-crystallization-beyond-e8/artifact/exact_f12_bfs_farkas.py`, `research/06-barnes-wall-tower-and-64d-zador-wall/artifact/bw128_zero_mc_lb.py`). No uncommented Lean files, planning docs, or Lean build commands were touched.

---

## Executive Verdict

**VERDICT: `REJECT_NEEDS_PHASE_C_FIX`**

| Suite | Files Audited | `P0_CRITICAL` | `P1_MAJOR` | `P2_MINOR / SCOPE_CARD` | Suite Status |
|---|---|---:|---:|---:|---|
| **Suite 1** | `Thm4D1Defs`, `Thm4D1Spec` (+ proof check in `Thm4D1Proofs`) | 0 | 0 | 6 (`SC-1`–`SC-6`) | **PASS WITH SCOPE NOTES** |
| **Suite 2** | `D4LiuSpec` (14 defs + 8 frozen Wave-2 signatures) | 0 | 0 | 1 (`SC-7`) | **PASS — READY TO FREEZE** |
| **Suite 3** | `BW16FarkasShardDefs`, `BW16FarkasShardSpec`, `BW16FarkasShard` | 0 | **1 (`P1-1`)** | 1 (`SC-8`) | **REJECT — NEEDS PHASE C FIX** |
| **TOTAL** | **All 3 Suites (39 main theorems + 4 soundness bridges)** | **0** | **1** | **8** | **`REJECT_NEEDS_PHASE_C_FIX`** |

### Summary of Blocking Finding (`P1_MAJOR`)
- **`P1-1` (`BW16FarkasShardDefs.lean` + `BW16FarkasShardSpec.lean` — Missing $\mathrm{BW}_{16}$ / $F_{v_{12}}$ Polytope-Membership Binding):**  
  While the algebraic Farkas soundness bridges (`checkParallelEmpty_sound`, `checkEmptyFace_sound`, `checkLowerDimFace_sound`, `checkFarkasCert_sound`) are 100% sound for arbitrary 16D linear systems `(c.eqs, c.ineqs)`, neither `BW16FarkasShardDefs` nor `BW16FarkasShardSpec` defines $\mathrm{BW}_{16}$, $v_{12}$, or the 828 exact $F_{v_{12}}$ facet inequalities ($v_{12} \cdot x = 0$, $N_i \cdot x \le 6$), nor checks that `c.eqs` and `c.ineqs` in `bw16FarkasShard100` actually belong to $F_{v_{12}}(\mathrm{BW}_{16})$. Consequently, `bw16_farkas_shard100_all_valid` and `bw16_farkas_shard100_sound` would hold even if `bw16FarkasShard100` were replaced by 100 copies of an unrelated toy infeasible system (e.g., `x₀ = 0 ∧ x₀ = 1`). See Section 3 for the exact Phase C fix.

---

## Section 1: Suite 1 Audit — `Thm4D1Defs.stripped.lean` & `Thm4D1Spec.stripped.lean` (29 Theorems)

Also inspected `Thm4D1Proofs.stripped.lean` solely to verify that no proof abuses definitions, introduces hidden workarounds, or relies on tautologies. **Result:** All 29 proofs are genuine, non-circular, axiom-clean derivations (`sorry`-free, zero `0/0` exploits).

### 1.1 Definitions Audit (`Thm4D1Defs.stripped.lean`)

| Declaration | Comment-Stripped Back-Translation | Equivalence & Edge-Case Audit | Severity |
|---|---|---|---|
| `IsProbDist p` | $p : \mathrm{Fin}\,V \to \mathbb{R}$ satisfies $\forall y,\, p_y \ge 0$ and $\sum_y p_y = 1$. | Exact match to $p \in \Delta^{V-1}$. Automatically uninhabited for $V = 0$; allows $V = 1$ (harmless; paper assumes $V \ge 2$). | CLEAN |
| `klDiv p q` | $\sum_{y \in \mathrm{Fin}\,V} p_y \ln(p_y / q_y)$. | **Trap check (`SC-1`):** In Lean, `0 * log 0 = 0` is right, **but** if $p_y > 0$ and $q_y = 0$, `p y / 0 = 0` and `Real.log 0 = 0`, returning $0$ instead of $+\infty$. Audited all 5 callers in `Thm4D1Spec`: `sason_verdu_pointwise_kl_hellinger` enforces $p_y \le e^\omega q_y$ (forcing $q_y = 0 \implies p_y = 0$), and the other 4 use $q = \mathrm{softmax}(\cdot) > 0$. **No loophole exploited**, but must be documented in `SCOPE.md`. | `P2_MINOR / SCOPE_CARD` (`SC-1`) |
| `hellingerSq p q` | $\sum_y (\sqrt{p_y} - \sqrt{q_y})^2$. | Exact match to Paper 02 un-halved $H^2(p, q)$ (line 140), matching $2 c_H(\omega) H^2(p, q)$. | CLEAN |
| `logSumExp z`, `softmax z y`, `osc v` | $\psi(z) = \ln\sum_y e^{z_y}$; $p(z)_y = e^{z_y}/\sum_{y'} e^{z_{y'}}$; $\max_y v_y - \min_y v_y$ (for `[NeZero V]`). | Exact match. `[NeZero V]` prevents empty-`Finset` defaults and ensures $\sum e^{z_y} > 0$. | CLEAN |
| `cH t` | $1$ if $t = 0$; else $\frac{e^t(t - 1) + 1}{2(e^{t/2} - 1)^2}$. | Exact match to Paper 02 line 144 ($c_H(t) = \frac{1}{2}\kappa_{1/2}(e^t)$). Denominator nonzero for all $t \ne 0$. | CLEAN |
| `fisherSpeedSq`, `fisherSpeed`, `chordLength`, `chordEnergy` | $v_F^2(t) = \sum_x w_x \mathrm{Var}_{p(z(x,t))}(\dot z(x,t))$; $v_F = \sqrt{v_F^2}$; $L = \int_0^1 v_F(t)\,dt$; $E_F = \frac{1}{2}\int_0^1 v_F^2(t)\,dt$. | Exact discrete-context match to Paper 02 line 140 since $\sum_y p_y(v_y - \mathbb{E}_p[v])^2 = v^\top H_z(p) v$. | CLEAN |
| `IsC1LogitPath z₀ z₁ z dz` | $z(x,0) = z_0(x)$, $z(x,1) = z_1(x)$, $\forall t \in [0,1],\, \frac{d}{dt} z(x,t)_y = dz(x,t)_y$ (`HasDerivAt`), and $dz(x,\cdot)_y$ continuous on $[0,1]$. | Scopes Paper 02's AC parameter-space curves to $C^1$ logit-space paths (`SC-2`). Non-vacuously inhabited for all $(z_0, z_1)$ via linear interpolation. Two-sided `HasDerivAt` at $0,1$ does not change the infimum `geodesicDist` (any $C^1([0,1])$ path extends linearly past $0,1$ with identical derivative on $[0,1]$). | `P2_MINOR / SCOPE_CARD` (`SC-2`) |
| `geodesicDist w z₀ z₁` | $\inf \{ \mathrm{chordLength}(w, z, dz) \mid \mathrm{IsC1LogitPath}(z_0, z_1, z, dz) \}$. | Infimum over all $C^1$ logit paths $\le$ infimum over parameter-space $C^1$ paths; thus $\overline{D}_{\mathrm{KL}} \le \frac{1}{2} c_H d_F^2$ is actually *stronger* on the LHS and exact on the RHS for any $C^1$ chord (`SC-2`). | `P2_MINOR / SCOPE_CARD` (`SC-2`) |
| `qCrit`, `backtrackProb`, `cotInflation` | $q_{\mathrm{crit}} = 1 - \frac{1}{2 p_{\mathrm{det}}}$; $p_b = (1 - q_F) p_{\mathrm{det}}$; $1 + \frac{q_F}{(1 - q_F)(2(1 - q_F)p_{\mathrm{det}} - 1)}$. | Exact match to Paper 02 Eqs. (9)–(10). Division denominators are strictly positive under theorem hypotheses. | CLEAN |
| `renyi2Trace p` | $1 - \sum_y p_y^2$. | Algebraically identical to $1 - e^{-H_2(p)}$ on `IsProbDist p` (since $\sum p_y^2 > 0$), avoiding `exp(-(-log _))`. | CLEAN |
| `dotProd`, `normSq`, `coneKey`, `coneMean`, `coneCentered`, `conePerp` | $\langle u, v\rangle$, $\|v\|_2^2$, $k = \frac{r}{\sqrt{\kappa^2+1}}(\kappa\hat\mu + u)$, $\mu = \frac{\bar r\kappa}{\sqrt{\kappa^2+1}}\hat\mu$, $\tilde k = k - \mu$, $\tilde k^\perp = \tilde k - \langle \tilde k, \hat\mu\rangle \hat\mu$. | Exact match to Paper 03 §2.3 & Thm 1(b) with $e_0 = \hat\mu$. $\kappa^2 + 1 \ge 1 > 0$ unconditionally. | CLEAN |
| `frobeniusNormSq`, `sylvesterUnnorm`, `sylvesterHadamard`, `blockHadamard`, `blockMean` | $\|A\|_F^2$; recursive Sylvester matrix $W_{2^s}$; $H_{2^s} = 2^{-s/2} W_{2^s}$; block-diagonal $\mathrm{diag}(H_g D_1, \dots, H_g D_B)$ with entry $(H_g)_{ij}\xi_{rj}$; block average $\frac{1}{g}\sum_i \sigma(r, i)$. | Exact match to Paper 03 Thm 5(b)–(c). Matrix product order $(H_g D_r)_{ij} = (H_g)_{ij}\xi_{rj}$ verified exact. | CLEAN |

### 1.2 Theorem-by-Theorem Audit (`Thm4D1Spec.stripped.lean`, Theorems 1–29)

#### Group A: Paper 02 Theorem 1(1)–(2) (Singularity-Free Functional RD)

1. **`cH_strictMono`**: $c_H$ is strictly increasing on $[0, \infty)$.
   - *vs. Paper 02 Thm 1(1):* Exact match. Genuinely proved via derivative of $g_{\mathrm{SV}}(u)$ on $(0,1)$ and $(1,\infty)$. **Status: CLEAN.**
2. **`cH_ge_one`**: $\forall t \ge 0,\ 1 \le c_H(t)$.
   - *vs. Paper 02 Thm 1(1):* Exact match ($c_H : [0,\infty) \to [1,\infty)$). **Status: CLEAN.**
3. **`cH_lt_linear`**: $\forall t > 0,\ c_H(t) < 1 + t/2$.
   - *vs. Paper 02 Thm 1(1):* Exact match (strictness requires $t > 0$ since equality holds at $t = 0$). Note: $1 + t/6 + O(t^2)$ expansion not formalized (`SC-2`). **Status: CLEAN.**
4. **`sason_verdu_pointwise_kl_hellinger`**: For $p, q \in \Delta^{V-1}$, $\omega \ge 0$, and $\forall y,\, p_y \le e^\omega q_y$: $D_{\mathrm{KL}}(p\|q) \le 2 c_H(\omega) H^2(p,q) \le (2 + \omega) H^2(p,q)$.
   - *vs. Paper 02 Thm 1(1):* Exact match with $\omega = \ln M$. Hypothesis `hratio` strictly enforces $p \ll q$, eliminating any `klDiv` `0/0` loophole (`SC-1`). Non-vacuous for all $V \ge 1$. Sharpness witness on $V = 2$ not formalized (`SC-2`). **Status: CLEAN.**
5. **`softmax_likelihood_ratio_le_exp_osc`**: For $V \ge 1$ and $z, \Delta z \in \mathbb{R}^V$, $\forall y,\, p(z)_y \le e^{\mathrm{osc}(\Delta z)} p(z + \Delta z)_y$.
   - *vs. Paper 02 Thm 1(1) (line 529):* Exact match. **Status: CLEAN.**
6. **`softmax_kl_le_cH_hellinger`**: $D_{\mathrm{KL}}(p(z) \| p(z + \Delta z)) \le 2 c_H(\mathrm{osc}(\Delta z)) H^2(p(z), p(z + \Delta z))$.
   - *vs. Paper 02 Thm 1(1):* Exact match. **Status: CLEAN.**
7. **`chordLength_sq_le_two_chordEnergy`**: For $w \in \Delta^{X-1}$ and $C^1$ logit path $(z, dz)$, $L(w, z, dz)^2 \le 2 E_F(w, z, dz)$.
   - *vs. Paper 02 Thm 1(2) proof:* Exact Cauchy–Schwarz lemma, genuinely proved via $\int_0^1 (v_F(t) - L)^2 dt \ge 0$. **Status: CLEAN.**
8. **`fisher_rao_chord_bound`**: For $V \ge 1$, $w \in \Delta^{X-1}$, $C^1$ logit path $(z, dz)$ from $z_0$ to $z_1$, and $\omega_{\max} \ge 0$ with $\forall x,\, \mathrm{osc}(z_1(x) - z_0(x)) \le \omega_{\max}$:
   $$\sum_x w_x D_{\mathrm{KL}}(p(z_0(x)) \| p(z_1(x))) \le \tfrac{1}{2} c_H(\omega_{\max}) d_F(w, z_0, z_1)^2 \le c_H(\omega_{\max}) E_F(w, z, dz) \le (1 + \tfrac{1}{2}\omega_{\max}) E_F(w, z, dz).$$
   - *Adversarial proof check:* **Does NOT assume FTC or Minkowski!** `Thm4D1Proofs.stripped.lean` genuinely proves the chain rule for $2\sqrt{p(z(x,t))_y}$, applies `intervalIntegral.integral_eq_sub_of_hasDerivAt` (FTC) and `intervalIntegral.norm_integral_le_integral_norm` (Minkowski) in `EuclideanSpace ℝ (Fin X × Fin V)`, takes `le_csInf` / `csInf_le` for `geodesicDist`, and composes Cauchy–Schwarz + Sason–Verdú.
   - *Discrepancies (`P2_MINOR / SCOPE_CARD`, `SC-2`):*
     1. Scoped to finite discrete contexts `Fin X` (and `hω` ranges over all `x : Fin X`, including `w x = 0`, rather than `ess sup` on `w x > 0`).
     2. Scoped to $C^1$ logit paths (`IsC1LogitPath`) rather than general absolutely continuous (AC) parameter-space curves (e.g., piecewise-smooth ReLU networks).
     3. Paper 02 Theorem 1 Parts (3) (Hilbert Efron–Stein Additivity) and (4) (Box-Constrained & Discrete KKT Allocation) are outside `Thm4D1Spec`.

#### Group B: Paper 02 Lemma 2 & Theorem 2 (MoE Router-Flip Law)

9. **`vocab_free_softmax_kl_perturbation`**: For $V \ge 1$, $p \in \Delta^{V-1}$, $z_0, \Delta z \in \mathbb{R}^V$: $|D_{\mathrm{KL}}(p \| p(z_0 + \Delta z)) - D_{\mathrm{KL}}(p \| p(z_0))| \le \mathrm{osc}(\Delta z) \le \sqrt{2}\|\Delta z\|_2$.
   - *vs. Paper 02 Lemma 2:* **100% exact match**, zero abstraction, zero `0/0` loopholes. **Status: CLEAN.**
10. **`moe_layer_cake_integral_cap`**: For $f_{\max} > 0$, $0 < \bar\sigma \le B_\eta$, $R \in \mathbb{R}$, $a = 2\bar\sigma 2^{-R}$, $b = 2 B_\eta 2^{-R}$: $\int_0^1 f_{\max} \min(b, a/u)\,du = 2 f_{\max}\bar\sigma(1 + \ln(B_\eta/\bar\sigma)) 2^{-R}$.
    - *vs. Paper 02 Thm 2 proof (lines 600–605):* Exact analytic evaluation of the Tonelli layer-cake integral. Note: at $u = 0$, Lean's `a / 0 = 0` affects only a measure-zero singleton and is handled cleanly via `ae` congruence in the proof. **Status: CLEAN.**
11. **`moe_single_swap_kl_lower_bound`**: If $D_{\mathrm{KL}}(p_{\mathrm{ref}}\|p(z_{\mathrm{swap}})) \ge \delta_{\mathrm{exp}}$, $\|z_{\mathrm{pert}} - z_{\mathrm{swap}}\|_2 \le L_z C_\theta 2^{-R}$, and $\sqrt{2} L_z C_\theta 2^{-R} \le \delta_{\mathrm{exp}}/2$, then $D_{\mathrm{KL}}(p_{\mathrm{ref}}\|p(z_{\mathrm{pert}})) \ge \delta_{\mathrm{exp}}/2$.
    - *vs. Paper 02 Thm 2 proof (lines 590–595):* Exact deterministic single-swap lower-bound step. **Status: CLEAN.**
12. **`moe_router_flip_two_sided_scaling`**: Given constants $\delta_{\mathrm{exp}}, q_0, f_{\min}, f_{\max}, a_0, \bar\sigma > 0$, $\bar\sigma \le B_\eta$, $D_{\max}, C_{\mathrm{frz}} \ge 0$, and abstract functions $\mathrm{KL}_{\mathrm{free}}, \mathrm{KL}_{\mathrm{frz}}, P_{\mathrm{flip}} : \mathbb{R} \to \mathbb{R}$ obeying for all $R \ge R_0$:
    - `h_lb`: $\forall \delta \in (0, a_0 2^{-R}),\ \frac{1}{2}\delta_{\mathrm{exp}} q_0 f_{\min}(a_0 2^{-R} - \delta) \le \mathrm{KL}_{\mathrm{free}}(R)$,
    - `h_ub_split`: $\mathrm{KL}_{\mathrm{free}}(R) \le D_{\max} P_{\mathrm{flip}}(R) + \mathrm{KL}_{\mathrm{frz}}(R)$,
    - `h_pflip`: $P_{\mathrm{flip}}(R) \le \int_0^1 f_{\max}\min(2 B_\eta 2^{-R}, 2\bar\sigma 2^{-R}/u)\,du$,
    - `h_frz`: $0 \le \mathrm{KL}_{\mathrm{frz}}(R) \le C_{\mathrm{frz}} 2^{-2R}$,
    concludes $C_{\mathrm{LB}} > 0$, $C_{\mathrm{LB}} 2^{-R} \le \mathrm{KL}_{\mathrm{free}}(R) \le C_{\mathrm{UB}} 2^{-R} + C_{\mathrm{frz}} 2^{-2R}$ for $R \ge R_0$, and $\frac{\mathrm{KL}_{\mathrm{free}}(R) - \mathrm{KL}_{\mathrm{frz}}(R)}{\mathrm{KL}_{\mathrm{free}}(R)} \to 1$ as $R \to \infty$.
    - *Adversarial audit (`P2_MINOR / SCOPE_CARD`, `SC-3`):* Mathematically sound and non-vacuous for realistic parameters (note: at degenerate $D_{\max} = 0$, hypotheses become inconsistent for large $R$, which is harmless since $D_{\max} \ge \delta_{\mathrm{exp}} > 0$ in application). **Critical Scope Card disclosures:**
      1. **Assumes the probabilistic bounds rather than proving them:** `h_lb`, `h_ub_split`, and `h_pflip` are supplied directly as deterministic hypotheses on abstract real functions `ℝ → ℝ` (there is no probability space, conditional Markov inequality, or Tonelli derivation from (A1)–(A4)).
      2. **Disconnected from Top-$k$ router & Theorem 11:** Does not formalize the purely deterministic Top-$k$ single-swap isolation / flip-necessity order-statistics lemmas, and does not invoke `moe_single_swap_kl_lower_bound` (its $\delta_{\mathrm{exp}}/2$ factor is already folded into `h_lb`).
      3. **Omitted parts of Paper 02 Thm 2:** Paley–Zygmund verification of (A4) ($q_0 = 1/24$) and the exact asymptotic limit Eq. (8) ($\lim_{R\to\infty} 2^R \mathbb{E}[\mathrm{KL}_{\mathrm{free}}(R)] = C_{\mathrm{asymp}}$) are not formalized.

#### Group C: Paper 02 Theorem 3(2) & Lemma 3(1) (CoT Inflation & Rényi-2)

13. **`qCrit_mem_Ioc`**: For $p_{\mathrm{det}} \in (\frac{1}{2}, 1]$, $q_{\mathrm{crit}}(p_{\mathrm{det}}) \in (0, \frac{1}{2}]$.
    - *vs. Paper 02 Eq. (9):* Exact match. **Status: CLEAN.**
14. **`cot_subcritical_iff_positive_drift`**: For $p_{\mathrm{det}} > 0$, $q_F < q_{\mathrm{crit}}(p_{\mathrm{det}}) \iff 1 < 2(1 - q_F)p_{\mathrm{det}}$.
    - *vs. Paper 02 line 622:* Exact match ($q_F < q_{\mathrm{crit}} \iff p_b > \frac{1}{2}$). **Status: CLEAN.**
15. **`cot_inflation_exact_solution`**: For $p_{\mathrm{det}} \in (\frac{1}{2}, 1]$, $0 \le q_F < q_{\mathrm{crit}}$, any real $E_1, M$ solving $E_1 = 1 + 2(1 - p_b)E_1$ and $M = (1 - q_F) \cdot 1 + q_F(E_1 + M)$ satisfy $E_1 = \frac{1}{2 p_b - 1}$, $M = \mathrm{cotInflation}(q_F, p_{\mathrm{det}})$, and $M \ge 1$.
    - *vs. Paper 02 Thm 3(2) Eq. (10):* Algebraic solution matches Eq. (10) identically, and non-vacuity is explicitly witnessed by Theorem 16. **Scope Card (`SC-4`, `P2_MINOR / SCOPE_CARD`):** Formalizes ONLY the deterministic first-step algebraic fixed-point equations, NOT the Markov chain $(D_n)$, Optional Stopping Theorem on bounded martingales, Monotone Convergence, or Wald's identity.
16. **`cot_inflation_satisfies_fixed_point`**: Proves the closed-form $E_1 = \frac{1}{2p_b - 1}$ and $M = \mathrm{cotInflation}(q_F, p_{\mathrm{det}})$ satisfy $E_1 > 0$, both fixed-point equations, and $M \ge 1$.
    - *Equivalence audit:* Exact existence/non-vacuity companion to Theorem 15 (`SC-4`). **Status: CLEAN.**
17. **`cot_critical_no_finite_excursion`**: For $p_{\mathrm{det}} > 0$ and $q_{\mathrm{crit}} \le q_F < 1$, there is no real $E_1 > 0$ solving $E_1 = 1 + 2(1 - p_b)E_1$.
    - *Equivalence audit:* Sound algebraic contradiction for finite excursion expectation (note: `hq_lt : q_F < 1` is unused in the proof, harmless). **Scope Card (`SC-4`):** Does not prove $\mathbb{E}[\tau_{1\to 0}] = +\infty$ or null-recurrence at $q_F = q_{\mathrm{crit}}$ on the Markov chain.
18. **`cot_supercritical_derailment_prob`**: For $p_{\mathrm{det}} \in (\frac{1}{2}, 1]$ and $q_{\mathrm{crit}} < q_F < 1$: $0 < p_b < \frac{1}{2}$, $\forall h \in \mathbb{R},\ h = p_b + (1 - p_b) h^2 \iff h = 1 \lor h = \frac{p_b}{1 - p_b}$, and $1 - \frac{p_b}{1 - p_b} = \frac{1 - 2 p_b}{1 - p_b} > 0$.
    - *Equivalence audit:* Exact algebraic root characterization and positive derailment formula (excludes $q_F = 1 \implies p_b = 0$, matching Paper 02's interior supercritical case). **Scope Card (`SC-4`):** Does NOT prove on the Markov chain that the return probability $\mathbb{P}(\tau_{1\to 0} < \infty)$ equals the *minimal* root $p_b/(1 - p_b)$ rather than $1$. Also, Paper 02 Theorem 3 Part (1) (horizon compounding, Bretagnolle–Huber, Mill's-ratio greedy survival) is not formalized.
19. **`renyi2_fisher_trace_bounds`**: For $V \ge 1$, $p \in \Delta^{V-1}$, and $y_1$ maximizing $p$: $\sum_y p_y(1 - p_y) = 1 - \sum_y p_y^2 \in [1 - p_{y_1},\ 2(1 - p_{y_1})]$.
    - *vs. Paper 02 Lemma 3(1):* Exact match to $\mathrm{Tr}(H_z(p)) = 1 - e^{-H_2(p)} \in [q_{\mathrm{res}}, 2 q_{\mathrm{res}}]$. **Status: CLEAN.**
20. **`renyi2_fisher_quad_bound`**: Under the same hypotheses, $\sum_y p_y (\Delta z_y - \sum_{y'} p_{y'} \Delta z_{y'})^2 \le (1 - p_{y_1})(\mathrm{osc}\,\Delta z)^2$.
    - *vs. Paper 02 Lemma 3(1):* Exact match to $\Delta z^\top H_z(p) \Delta z \le q_{\mathrm{res}} \mathrm{osc}(\Delta z)^2$. (Note: `hmax` is not needed in the proof, making the bound hold for any `y₁`, tightest at argmax.) **Scope Card (`SC-4`):** Lemma 3 Parts (2)–(3) (isotropic noise separation and Gaussian Mill's ratio) are not formalized.

#### Group D: Paper 03 Theorem 1(b) (Multiplicative-Cone Blow-Up & NSR Invariance)

21. **`cone_pointwise_energy_split`**: For unit orthogonal $\hat\mu, u \in \mathbb{R}^d$: $\|\tilde k\|_2^2 = \frac{\kappa^2(r - \bar r)^2 + r^2}{\kappa^2 + 1}$ and $\|\tilde k^\perp\|_2^2 = \frac{r^2}{\kappa^2 + 1}$.
    - *vs. Paper 03 Thm 1(b) proof (line 859):* Exact match. Non-vacuous for all $d \ge 2$. **Status: CLEAN.**
22. **`cone_blowup_identity`**: For $w \in \Delta^{N-1}$, unit $\hat\mu$, unit $u_j \perp \hat\mu$, and $E_{r^2} := \sum_j w_j r_j^2 > 0$: $\frac{\sum_j w_j \|\tilde k_j\|_2^2}{\sum_j w_j \|\tilde k_j^\perp\|_2^2} = 1 + \kappa^2(1 - \bar r^2 / E_{r^2})$.
    - *vs. Paper 03 Thm 1(b) Eq. (8):* Exact match for finite discrete distributions; denominator $E_{r^2}/(\kappa^2 + 1) > 0$ prevents `0/0`. **Status: CLEAN.**
23. **`cone_nsr_invariance_vs_blowup`**: For unit orthogonal $\hat\mu, u$, $q \perp \hat\mu$, $\|q\|_2^2 > 0$, $r > 0$, $\langle q, u\rangle \ne 0$: $\langle q, k\rangle = \langle q, \tilde k\rangle = \langle q, \tilde k^\perp\rangle$, and squared NSR identities for additive centering ($V_{0,\mathrm{mc}}(\frac{\kappa^2(1 - \bar r/r)^2 + 1}{c_\perp^2} - 1)$) vs. Rank-1 deflation ($V_{0,\mathrm{defl}}(\frac{1}{c_\perp^2} - 1)$).
    - *vs. Paper 03 Thm 1(b) Eqs. (9)–(10):* Exact match (squared form). `hr : 0 < r` correctly ensures $\widehat{\tilde k^\perp} = u$ and $r \ne 0$; all denominators (`normSq q`, `normSq k_tilde`, `normSq k_perp`, `dotProd q k`, `c_perp`) are strictly nonzero. **Scope Card (`SC-5`, `P2_MINOR / SCOPE_CARD`):** Takes $V_{0,\mathrm{mc}}, V_{0,\mathrm{defl}}$ as abstract scalar parameters; does not formalize Haar $O(d-1)$ unbiasedness/variance (Thm 1(a)), 32 B packing / `Defl240` subspace projection (Thm 1(c)), or Corollary 1 ($e_0^\star$).

#### Group E: Paper 03 Theorem 5(c) (Block-$g$ Hadamard Gate Commutator & Inverse-FWHT Ordering)

24. **`sylvester_hadamard_orthogonal_and_flat`**: For every $s \in \mathbb{N}$, $H_{2^s}^\top H_{2^s} = I_{2^s}$ and $\forall i, j,\, (H_{2^s})_{ij}^2 = 1/2^s$.
    - *vs. Paper 03 Thm 5(b)–(c):* Exact match for all $s \ge 0$. **Status: CLEAN.**
25. **`block_hadamard_gate_commutator`**: For $g > 0$, flat orthogonal $H_g$, Rademacher $\xi_{rj} \in \{\pm 1\}$, $H = \mathrm{diag}(H_g D_r)$: $\|H^\top D_\sigma H - D_\sigma\|_F^2 = 2\sum_r \sum_i (\sigma(r, i) - \bar\sigma_r)^2$.
    - *vs. Paper 03 Thm 5(c) Eq. (24):* Exact match (and strictly more general: holds for any flat orthogonal $H_g$, instantiated at $g = 2^s$ by Theorem 24). `hg : 0 < g` prevents `0/0`. **Status: CLEAN.**
26. **`block_hadamard_commutator_eq_zero_iff`**: Under the same hypotheses, $\|H^\top D_\sigma H - D_\sigma\|_F^2 = 0 \iff \forall r, i, j,\, \sigma(r, i) = \sigma(r, j)$.
    - *vs. Paper 03 Thm 5(c):* Exact match ("vanishing iff $\sigma$ is constant on every $g$-coordinate block"). **Status: CLEAN.**
27. **`block_hadamard_commutator_diag_entry`**: Under $g > 0$, flatness of $H_g$, and $\xi_{rj}^2 = 1$: $(H^\top D_\sigma H - D_\sigma)_{(r,i),(r,i)} = \bar\sigma_r - \sigma(r, i)$.
    - *vs. Paper 03 Thm 5(c) (line 766 & proof line 1061):* Exact diagonal entry formula from the paper's proof. **Scope Card (`SC-6`, `P2_MINOR / SCOPE_CARD`):** Does not explicitly state the 3-line corollary $\|H^\top D_\sigma H - D_\sigma\|_2 \ge \max_{r,i}|\sigma(r,i) - \bar\sigma_r|$ or the identity $y_{\mathrm{post}} - y_{\mathrm{pre}} = (H^\top D_\sigma H - D_\sigma)\tilde o$ (which uses $H H^\top = I$).
28. **`pre_gate_inverse_fwht_contraction`**: If $M_\sigma \ge 0$ and $\forall i,\, |\sigma_i| \le M_\sigma$, then $\|D_\sigma \tilde o - D_\sigma o\|_2^2 \le M_\sigma^2 \|\tilde o - o\|_2^2$ where $\tilde o = H^\top \tilde o^H$.
    - *vs. Paper 03 Thm 5(c):* Exact match (squared form). **Status: CLEAN.**
29. **`pre_gate_sigmoid_strict_contraction`**: If $\forall i,\, 0 < \sigma_i < 1$ and $H^\top \tilde o^H \ne o$, then $\|D_\sigma \tilde o - D_\sigma o\|_2^2 < \|\tilde o - o\|_2^2$.
    - *vs. Paper 03 Thm 5(c):* Exact match. **Scope Card (`SC-6`):** Paper 03 Theorem 5 Parts (a) (Stage-1/Stage-2 additive error separation with $\tanh(\omega_S/4)$) and (b) (group-$g$ quantization & Rademacher Hoeffding incoherence) are outside `Thm4D1Spec`.

---

## Section 2: Suite 2 Audit — `D4LiuSpec.stripped.lean` (14 Defs + 8 Frozen Wave-2 Signatures)

**Result: ZERO `P0_CRITICAL`, ZERO `P1_MAJOR`.** Every single definition and every one of the 8 frozen Wave-2 signatures is mathematically faithful, non-vacuous, free of Lean coercion/underflow/`0/0` traps, and exact against both Tianle Liu's theorems and `bw128_zero_mc_lb.py` lines 105–135.

### 2.1 Definitions Audit (`D4LiuSpec.stripped.lean`)

| Declaration | Comment-Stripped Back-Translation | Mathematical & Trap Audit | Severity |
|---|---|---|---|
| `latticePoints B` | $\{ B z \mid z \in \mathbb{Z}^d \} \subset \mathbb{R}^d$ (in `EuclideanSpace ℝ (Fin d)`). | Columns of $B$ are the basis vectors. Uses `EuclideanSpace` ($\ell_2$ norm, standard Lebesgue `volume`), NOT `Fin d → ℝ` ($\ell_\infty$ sup norm) — critical and correct! | CLEAN |
| `latticeCovolume B` | $|\det B|$. | Exact covolume for nonsingular $B$. | CLEAN |
| `voronoiCell B` | $\{ x \in \mathbb{R}^d \mid \forall v \in \Lambda(B),\ \|x\|_2 \le \|x - v\|_2 \}$. | Exact closed Voronoi cell (boundary has measure 0). | CLEAN |
| `latticeNSM d B` | $\frac{\int_{V(B)} \|x\|_2^2\,dx}{d \cdot |\det B|^{1 + 2/d}}$. | Exact NSM formula $G(\Lambda)$ (sanity-checked: $G(\mathbb{Z}^d) = 1/12$). Every theorem invoking it requires $d \ge 2$ and $\det B \ne 0$ (ensuring $V(B)$ is compact, Bochner-integrable, and denominator $> 0$). | CLEAN |
| `IsSimilarLattice B₁ B₂` | $\exists c > 0,\ Q \in O(d)$ ($Q^\top Q = I_d$) such that $\Lambda(B_2) = c Q \Lambda(B_1)$. | Defined on the point set `latticePoints` (not raw matrices), so properly invariant under unimodular basis changes $B \mapsto B U$ ($U \in GL_d(\mathbb{Z})$) and reflections. | CLEAN |
| `IsVoronoiRelevant B v` | $v \in \Lambda(B) \setminus \{0\}$ and $\exists x \in \mathbb{R}^d$ with $\|x\|_2 = \|x - v\|_2 < \|x - w\|_2$ for all $w \in \Lambda(B) \setminus \{0, v\}$. | Verified mathematically equivalent to $v$ defining a $(d-1)$-dimensional facet of $V(B)$ (and to $\pm v$ being the unique shortest vectors in $v + 2\Lambda$) whenever $\det B \ne 0$. | CLEAN |
| `voronoiFacetCount B` | $\mathrm{ncard}\{ v \mid \mathrm{IsVoronoiRelevant}\ B\ v \}$. | For $\det B \ne 0$, the set is finite ($\le 2(2^d - 1)$), so `Set.ncard` never hits its infinite-set `0` fallback. | CLEAN |
| `D4Basis` | $\begin{pmatrix} 1&0&0&0\\ 1&1&0&0\\ 0&1&1&0\\ 0&0&1&2 \end{pmatrix}$. | Lower triangular, $\det = 2$. Columns $(1,1,0,0), (0,1,1,0), (0,0,1,1), (0,0,0,2)$ generate $\{x \in \mathbb{Z}^4 : \sum x_i \in 2\mathbb{Z}\}$ over $\mathbb{Z}$ (checked explicit integer inverse $z_0 = x_0, z_1 = x_1 - x_0, z_2 = x_2 - x_1 + x_0, z_3 = k - x_0 - x_2$). | CLEAN |
| `G_D4` | $\frac{13}{120\sqrt{2}}$. | Independently verified via exact 384-simplex decomposition of the 24-cell $V(D_4)$: $\mathrm{avg}\|x\|^2 = \frac{13}{30}$, $G(D_4) = \frac{13/30}{4 \cdot 2^{1/2}} = \frac{13}{120\sqrt{2}}$. Exact! | CLEAN |
| `unitBallVol d`, `unitSphereArea d`, `G_sphere d` | $\kappa_d = \frac{\pi^{d/2}}{\Gamma(1+d/2)}$; $\omega_{d-1} = d\kappa_d$; $G(B_d) = \frac{1}{(d+2)\kappa_d^{2/d}}$. | Exact match to `bw128_zero_mc_lb.py` lines 106–110. | CLEAN |
| `coneSolidAngle d r` | $(d-1)\kappa_{d-1}\int_0^{\arctan r} (\sin\theta)^{d-2}\,d\theta$. | Verified via $u = \sin^2\theta$: equals $\frac{1}{2}\omega_{d-1} I_{r^2/(1+r^2)}(\frac{d-1}{2}, \frac{1}{2})$. Thus `coneSolidAngle d r = unitSphereArea d / m` $\iff I_x(\frac{d-1}{2}, \frac{1}{2}) = \frac{2}{m}$ with $r^2 = \frac{x}{1-x}$, matching `bw128_zero_mc_lb.py` lines 117–128 identically! No `Nat` underflow for $d \ge 2$ (`0 ^ 0 = 1` works cleanly at $d = 2$, giving $2\arctan r$). | CLEAN |
| `coneVol d r`, `coneNSMByRadius d r` | $V_r = \frac{\kappa_{d-1} r^{d-1}}{d}$; $G(C_{d,r}) = \frac{1 + \frac{d-1}{d+1}r^2}{(d+2) V_r^{2/d}}$. | Independently derived from $\int_{C_{d,r}} (t^2 + \|y\|^2)\,dt\,dy$; exact match to `bw128_zero_mc_lb.py` lines 129–131 (checked Lean operator precedence). | CLEAN |
| `coneRadiusOfSolidAngle d Ω`, `gCone d Ω` | $r(\Omega) = \sup\{r \ge 0 \mid \mathrm{coneSolidAngle}(d, r) \le \Omega\}$; $g_{\mathrm{cone}}(d, \Omega) = \mathrm{coneNSMByRadius}(d, r(\Omega))$. | For $d \ge 2$ and $\Omega \in (0, \omega_{d-1}/2)$, `coneSolidAngle d` is continuous and strictly increasing from $0$ to $\omega_{d-1}/2$, so the set is $[0, r^*]$ (nonempty, bounded above) and `sSup` recovers the unique $r^* > 0$. | CLEAN |
| `liuFacetBound d m`, `G_liu_univ d` | $m^{-2/d} g_{\mathrm{cone}}(d, \omega_{d-1}/m)$; $G_{\mathrm{liu,univ}}(d) = \mathrm{liuFacetBound}(d, 2(2^d - 1))$. | Exact match to `bw128_zero_mc_lb.py` lines 115–132. For $d \ge 2$ and $m \ge 2d \ge 4$ (or $m = 2(2^d - 1) \ge 6$), $\omega_{d-1}/m \in (0, \omega_{d-1}/2)$ strictly, avoiding any `sSup` blow-up or `0/0`. | CLEAN |

### 2.2 Frozen Wave-2 Theorem Signatures Audit (`D4LiuSpec.stripped.lean`, 8 Theorems)

1. **`d4_lattice_characterization`**: $|\det(\mathrm{D4Basis})| = 2$ and $\Lambda(\mathrm{D4Basis}) = \{x \in \mathbb{Z}^4 : \sum x_i \in 2\mathbb{Z}\}$. **Exact & true.**
2. **`d4_nsm_exact`**: $\mathrm{latticeNSM}\ 4\ \mathrm{D4Basis} = \frac{13}{120\sqrt{2}}$. **Exact & true.**
3. **`liu_theorem_A_d4_global_optimality`**: For every nonsingular $4\times 4$ matrix $B$, $G_{D_4} \le \mathrm{latticeNSM}\ 4\ B$, with equality iff `IsSimilarLattice D4Basis B`. **Exact & true** (Tianle Liu Theorem A).
4. **`ajjanagadde_circular_cone_concavity`**: For $d \ge 2$, $\Omega \mapsto (g_{\mathrm{cone}}(d, \Omega))^{-d/2}$ is concave on $(0, \omega_{d-1}/2)$. **Verified true** (exact sign `-d/2` verified via Hölder conjugate $q/p = d/2$ and explicit differentiation at $d = 2$ and $d = 3$, where $d^2/d\Omega^2 < 0$ everywhere on $(0, \omega_{d-1}/2)$!).
5. **`minkowski_voronoi_facet_bound`**: For $d \ge 1$ and $\det B \ne 0$, $2d \le \mathrm{voronoiFacetCount}\ B \le 2(2^d - 1)$. **Exact & true** (checked $d = 1$ edge case: $2 \le 2 \le 2$).
6. **`liu_theorem_B_facet_lower_bound`**: For $d \ge 2$ and $\det B \ne 0$, $\mathrm{liuFacetBound}(d, \mathrm{voronoiFacetCount}\ B) \le \mathrm{latticeNSM}\ d\ B$. **Exact & true** (recovers exact equality for both $\mathbb{Z}^2$ at $m=4$ and $A_2$ at $m=6$).
7. **`liu_theorem_B_universal_lower_bound`**: For $d \ge 2$ and $\det B \ne 0$, $G_{\mathrm{sphere}}(d) < G_{\mathrm{liu,univ}}(d) \le \mathrm{latticeNSM}\ d\ B$. **Exact & true** (verified strict inequality $G_{\mathrm{sphere}}(d) < \mathrm{liuFacetBound}(d, m)$ for all $d \ge 2, m \ge 3$ by strict Hölder on non-constant $\sec^d\theta$ over $(0, \arctan r)$).
8. **`liu_theorem_B_recovers_hexagon_2d`**: $\mathrm{liuFacetBound}\ 2\ 6 = \frac{5}{36\sqrt{3}}$. **Verified by hand:** $\Omega = \pi/3$, $r = 1/\sqrt{3}$, $V_r = 1/\sqrt{3}$, $g_{\mathrm{cone}} = \frac{10/9}{4/\sqrt{3}} = \frac{5}{6\sqrt{3}}$, $\times 6^{-1} = \frac{5}{36\sqrt{3}}$. **Exact & true.**

**Scope Note (`SC-7`):** All 8 signatures are currently `sorry` placeholders awaiting Wave-2 proof development; mathematically, all 14 definitions and 8 signatures are clean and ready to freeze without changes.

---

## Section 3: Suite 3 Audit — `BW16FarkasShardDefs.stripped.lean`, `BW16FarkasShardSpec.stripped.lean`, `BW16FarkasShard.stripped.lean`

### 3.1 Algebraic Soundness Bridge Audit (`BW16FarkasShardDefs.stripped.lean`)

Every 16-coordinate unrolled helper (`Vec16I`, `zero`, `add`, `smul`, `beq`, `isZero`, `get`, `dot16`, `dot16R`) was checked coordinate-by-coordinate (`c0` through `c15`) — **zero indexing typos**.

| Declaration | Comment-Stripped Back-Translation | Soundness & Equivalence Audit | Severity |
|---|---|---|---|
| `checkParallelEmpty` + `checkParallelEmpty_sound` | Checks `eqs.length = mus.length`, $\sum_k \mu_k a_k = 0 \in \mathbb{Z}^{16}$, $\sum_k \mu_k b_k \ne 0$. Proves $\neg\exists x \in \mathbb{R}^{16},\ \forall (a,b) \in \mathrm{eqs},\ \langle a, x\rangle = b$. | **Algebraically 100% sound.** Matches `exact_f12_bfs_farkas.py` `PARALLEL_EMPTY` after clearing denominators and placing $(N_j, 6)$ into `eqs`. | CLEAN (abstractly); see **`P1-1`** |
| `checkEmptyFace` + `checkEmptyFace_sound` | Checks matching lengths, $\forall r,\, \lambda_r \ge 0$, $\sum \lambda_r a_r + \sum \mu_t c_t = 0$, $\sum \lambda_r b_r + \sum \mu_t d_t < 0$. Proves $\neg\exists x \in \mathbb{R}^{16}$ satisfying all `eqs` and `ineqs`. | **Algebraically 100% sound.** Matches `EMPTY_FACE` / `VERTEX_VIOLATED` in `exact_f12_bfs_farkas.py`. | CLEAN (abstractly); see **`P1-1`** |
| `checkLowerDimFace` + `checkLowerDimFace_sound` | Matches `ineqs = (fn, fr) :: restI`, `lams = lam0 :: restL`; verifies `fn = forcedNormal`, `fr = forcedRhs`, `0 < lam0`, `restL ≥ 0`, vector sum $= 0$, RHS sum $= 0$, `∀ e ∈ eqs, dot16 e.1 nullWitness = 0`, `dot16 forcedNormal nullWitness ≠ 0`. Proves (1) every feasible $x \in \mathbb{R}^{16}$ satisfies $\langle \mathrm{forcedNormal}, x\rangle = \mathrm{forcedRhs}$, AND (2) $\exists w \in \mathbb{R}^{16}$ with $\forall e \in \mathrm{eqs},\ \langle e_1, w\rangle = 0$ and $\langle \mathrm{forcedNormal}, w\rangle \ne 0$. | **Algebraically 100% sound!** Crucial adversarial checks all PASS: (i) enforces `(forcedNormal, forcedRhs)` is genuinely the head of `ineqs` (cannot forge an unrelated normal); (ii) enforces `lam0 > 0` strictly; (iii) dual `nullWitness` $w \in \ker(C_E) \setminus \ker(\mathrm{forcedNormal}^\top)$ genuinely certifies $\mathrm{forcedNormal} \notin \mathrm{rowspace}(C_E)$ over $\mathbb{R}$, defeating trivial self-normal fake duals (Control 1 of `exact_f12_bfs_farkas.py`) and proving strict dimension drop. | CLEAN (abstractly); see **`P1-1`** |
| `checkFarkasCert` + `checkFarkasCert_sound` | Dispatches over the 3 constructors to `FarkasCertSound`. | **Algebraically 100% sound.** | CLEAN (abstractly); see **`P1-1`** |

### 3.2 Blocking Finding — **`P1-1` (`P1_MAJOR`)**: Missing $\mathrm{BW}_{16}$ / $F_{v_{12}}$ Polytope-Membership Binding

- **Files & Declarations:**
  - `BW16FarkasShardDefs.lean`: `checkParallelEmpty`, `checkEmptyFace`, `checkLowerDimFace`, `checkFarkasCert`, `FarkasCertSound`
  - `BW16FarkasShardSpec.lean` & `BW16FarkasShard.lean`: `bw16_farkas_shard100_all_valid`, `bw16_farkas_shard100_sound`
- **Concrete Mathematical Flaw:**
  `bw16_farkas_shard100_all_valid` asserts only `bw16FarkasShard100.length = 100 ∧ bw16FarkasShard100.all checkFarkasCert = true`, and `bw16_farkas_shard100_sound` asserts only `∀ c ∈ bw16FarkasShard100, FarkasCertSound c`.
  **Nowhere in `BW16FarkasShardDefs` or `BW16FarkasShardSpec` is the Barnes–Wall lattice $\mathrm{BW}_{16}$, the norm-12 Voronoi vector $v_{12}$, or the 828 exact $F_{v_{12}}$ facet halfspaces ($v_{12} \cdot x = 0$, $N_i \cdot x \le 6$) defined or checked!**
  - Each certificate `c` carries arbitrary inline lists `c.eqs : List (Vec16I × Int)` and `c.ineqs : List (Vec16I × Int)`.
  - `checkFarkasCert` never checks that `(v12, 0) ∈ c.eqs`, never checks that every other equality/inequality has RHS `6`, and never checks that the normal vectors in `c.eqs` and `c.ineqs` belong to the $F_{v_{12}}(\mathrm{BW}_{16})$ polytope!
  - By contrast, `exact_f12_bfs_farkas.py` (`verify_farkas_certificate_exact`, lines 509–578) binds every certificate row directly to `C_rows_q` (row 0 = `v12` with RHS `0`, rows `1..p-1` from `N_all_list` with RHS `6`) and `support_indices` indexing into the 828 exact `BW_16` facet normals `N_all_list`.
  - Under the current Lean spec, replacing `bw16FarkasShard100` in `BW16FarkasShardData` with 100 copies of a completely fake toy certificate (`ParallelEmptyCert { eqs := [(e₀, 0), (e₀, 1)], mus := [1, -1] }`) would still satisfy BOTH `bw16_farkas_shard100_all_valid` AND `bw16_farkas_shard100_sound` with zero errors!
- **Exact Required Phase C Fix:**
  1. In `BW16FarkasShardDefs.lean`, formally define `v12 : Vec16I` and a decidable predicate `isBW16F12Halfspace (v : Vec16I) (b : Int) : Bool` grounded in a formal definition of $\mathrm{BW}_{16}$ (e.g., defining `inBW16 : Vec16I → Bool` via its standard even-lattice / Reed–Muller $\mathrm{RM}(1,4)$ characterization, proving $v_{12} \in \mathrm{BW}_{16}$ with $\|v_{12}\|^2 = 12$ in the integer scaling used by `exact_f12_bfs_farkas.py`, and verifying that every facet normal $N$ in `c.eqs`/`c.ineqs` with $b = 6$ satisfies $N \cdot v_{12} = 0$ and arises as the exact projected Voronoi halfspace $N \cdot x \le 6$ of a genuine lattice vector $u \in \mathrm{BW}_{16}$ on the hyperplane $v_{12} \cdot x = \frac{1}{2}\|v_{12}\|^2$, i.e., shifted to $v_{12} \cdot y = 0$!).
  2. Define `checkBW16F12Binding (c : FarkasCert) : Bool` verifying:
     - `(v12, 0)` appears in `c.eqs` (using `Vec16I.beq`),
     - every other `(n, b) ∈ c.eqs` satisfies `isBW16F12Halfspace n b = true`,
     - every `(n, b) ∈ c.ineqs` satisfies `isBW16F12Halfspace n b = true` (and in `LowerDimFaceCert`, `isBW16F12Halfspace c.forcedNormal c.forcedRhs = true`).
  3. Prove the semantic soundness lemma linking `isBW16F12Halfspace n b = true` to the actual Voronoi polytope $F_{v_{12}}(\mathrm{BW}_{16}) \subset \mathbb{R}^{16}$ (namely, every $y \in F_{v_{12}}$ satisfies `dot16R v12 y = 0` and `dot16R n y ≤ (b : ℝ)`), and strengthen `bw16_farkas_shard100_all_valid` and `bw16_farkas_shard100_sound` to enforce BOTH `checkFarkasCert` AND `checkBW16F12Binding` (plus its semantic $F_{v_{12}}$ face-pruning corollary)!

### 3.3 Shard Coverage & TCB Scope Note (`SC-8`, `P2_MINOR / SCOPE_CARD`)

- **Shard boundary:** `bw16_farkas_shard100_all_valid` and `bw16_farkas_shard100_sound` certify a 100-certificate shard (`length = 100`), NOT the full 4,427-orbit BFS pruning tree, the symmetry group $|\mathrm{Sym}(F_{v_{12}})| = 2{,}903{,}040$ Gram-matrix preservation, or strict interior witnesses for active facets. (Also note: `checkFarkasCert` does not check that the 100 shard entries are pairwise distinct; adding a distinctness check or documenting shard provenance in `SCOPE.md` is recommended.)
- **Kernel-trust check (Positive):** `BW16FarkasShard.stripped.lean` uses `decide +kernel` (kernel-reduced evaluation), **NOT** `native_decide` — preserving the minimal Lean kernel TCB.

---

## Section 4: Complete Severity Ledger & Scope Card Checklist

| ID | Severity | File / Declarations | Summary | Action Required |
|---|---|---|---|---|
| **`P1-1`** | **`P1_MAJOR`** | `BW16FarkasShardDefs.lean`, `BW16FarkasShardSpec.lean`, `BW16FarkasShard.lean` (`checkFarkasCert`, `FarkasCertSound`, `bw16_farkas_shard100_*`) | Zero formal geometric binding of `c.eqs` / `c.ineqs` to $\mathrm{BW}_{16}$ or $F_{v_{12}}$ ($v_{12} \cdot x = 0$, $N_i \cdot x \le 6$); arbitrary unrelated toy linear systems pass the spec. | **Fix in Phase C** (add formal $\mathrm{BW}_{16}$ / $F_{v_{12}}$ halfspace predicate + semantic Voronoi soundness bridge into `checkFarkasCert` & `bw16_farkas_shard100_sound`). |
| `SC-1` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Defs.lean` (`klDiv`) | `klDiv` uses real division (`p y / 0 = 0`, `log 0 = 0`), requiring $p \ll q$ at call sites; all 5 current callers enforce $p \ll q$ safely. | Document $p \ll q$ precondition in `SCOPE.md`. |
| `SC-2` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Defs.lean`, `Thm4D1Spec.lean` (`fisher_rao_chord_bound`, `cH_*`, `sason_verdu_*`) | Finite discrete context `(Fin X, w)` + $C^1$ logit-space paths (`IsC1LogitPath`) instead of general measure spaces & AC parameter-space curves (e.g. ReLU kinks); Paper 02 Thm 1(3)–(4) (Efron–Stein, KKT), $1 + t/6 + O(t^2)$, and $V=2$ sharpness omitted. | Document exact scope in `SCOPE.md`. |
| `SC-3` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Spec.lean` (`moe_router_flip_two_sided_scaling`) | Assumes post-expectation / post-Markov-Tonelli inequalities (`h_lb`, `h_ub_split`, `h_pflip`) on abstract `ℝ → ℝ` functions; omits probability space, deterministic Top-$k$ swap-isolation / flip-necessity lemmas, Paley–Zygmund ($q_0 = 1/24$), and Eq. (8) ($C_{\mathrm{asymp}}$). | Document exact deterministic-interface scope in `SCOPE.md`. |
| `SC-4` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Spec.lean` (`cot_*`, `renyi2_*`) | Formalizes exact deterministic algebraic fixed-point equations of Paper 02 Thm 3(2) (not Markov chain $(D_n)$, Optional Stopping, Monotone Convergence, Wald's identity, or minimal-root selection) and Lemma 3(1) only; omits Thm 3(1) and Lemma 3(2)–(3). | Document exact algebraic-fixed-point scope in `SCOPE.md`. |
| `SC-5` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Spec.lean` (`cone_*`) | Formalizes Paper 03 Thm 1(b) algebraic blow-up & squared NSR identities over finite discrete distributions with parameterized $V_{0,\mathrm{mc}}, V_{0,\mathrm{defl}}$; omits Haar $O(d-1)$ Thm 1(a), 32 B packing Thm 1(c), and Cor. 1 ($e_0^\star$). | Document exact scope in `SCOPE.md`. |
| `SC-6` | `P2_MINOR / SCOPE_CARD` | `Thm4D1Spec.lean` (`sylvester_*`, `block_hadamard_*`, `pre_gate_*`) | Formalizes Paper 03 Thm 5(c) core Frobenius commutator, vanishing iff, diagonal entry, and pre-gate contraction; omits explicit spectral-norm corollary $\|A\|_2 \ge \max_{r,i}|\sigma(r,i) - \bar\sigma_r|$, $y_{\mathrm{post}} - y_{\mathrm{pre}}$ identity, and Thm 5(a)–(b). | Document exact scope in `SCOPE.md`. |
| `SC-7` | `P2_MINOR / SCOPE_CARD` | `D4LiuSpec.lean` (all 14 defs & 8 frozen signatures) | **Clean audit (0 P0, 0 P1).** Frozen Wave-2 target signatures currently contain `sorry` awaiting Wave-2 proof development; mathematically exact and ready to freeze. | Freeze as-is for Wave 2. |
| `SC-8` | `P2_MINOR / SCOPE_CARD` | `BW16FarkasShardSpec.lean`, `BW16FarkasShard.lean` | Certifies a 100-certificate shard (not full 4,427-orbit BFS tree, symmetry group $|\mathrm{Sym}(F_{v_{12}})| = 2{,}903{,}040$, or active-facet interior witnesses). Uses kernel-safe `decide +kernel` (no `native_decide`). | Document shard boundary in `SCOPE.md` alongside `P1-1` fix. |

---

## Phase C Re-Audit Addendum (`P1-1` Resolution & `SCOPE.md` Audit)

**Re-Audit Scope (Strict Blind Isolation):** Inspected only regenerated comment-stripped Suite 3 files (`verify/stripped/BW16FarkasShardDefs.stripped.lean`, `BW16FarkasShardSpec.stripped.lean`, `BW16FarkasShard.stripped.lean`), source definitions in `probe_f12.py` (lines 19–46) and `exact_f12_bfs_farkas.py` (lines 1415–1428), and `scratch/thm_4d_lean4/SCOPE.md`. No Lean builds run; no uncommented `.lean` files or planning docs read.

### 1. Updated Final Verdict

**UPDATED FINAL VERDICT: `ACCEPT_WITH_SCOPE_NOTES`** (`0 P0_CRITICAL`, `0 P1_MAJOR`, `8 P2_MINOR / SCOPE_CARD` — all 8 accurately disclosed in `SCOPE.md`).

`P1-1` is **COMPLETELY RESOLVED** from first principles — in fact stronger than minimally required, because `FarkasCertSound` now eliminates `c.ineqs` completely via `isBW16F12Halfspace_valid_on_facet` onto the first-principles Voronoi facet `InBW16VoronoiFacetF12`, and `zero_in_BW16VoronoiFacetF12` proves non-vacuity directly from $\mathrm{BW}_{16} = \mathrm{RM}(1,4) + 2 D_{16}$.

### 2. Adversarial Re-Audit of Regenerated Suite 3 Declarations

| Declaration | Comment-Stripped Back-Translation | Adversarial Verification (Parities, Indexing, Geometry, Spoofing) | Status |
|---|---|---|---|
| `rm14Bit`, `rm14Codeword` | Affine Boolean function $a_0 \oplus (a_1 b_0) \oplus (a_2 b_1) \oplus (a_3 b_2) \oplus (a_4 b_3) \in \{0, 1\}$ where $b_k = \lfloor i / 2^k \rfloor \bmod 2$ for $i \in \mathrm{Fin}\,16$. | **Exact bit-for-bit match** to `rm_gen(1, 4)` in `probe_f12.py` lines 19–30 (`vs[k] = (idx >> k) & 1`, constant row + 4 coordinate-bit rows). All 16 slots `0..15` verified. | **PASS** |
| `InD16`, `InBW16` | $D_{16} = \{ q \in \mathbb{Z}^{16} \mid \exists k \in \mathbb{Z},\ \sum_{i=0}^{15} q_i = 2k \}$; $\mathrm{BW}_{16} = \{ c + 2q \mid c \in \mathrm{RM}(1,4),\ q \in D_{16} \}$. | **Verified algebraically identical** to `B16` in `probe_f12.py` lines 38–45: (i) $\mathrm{span}_{\mathbb{Z}}(\{2e_0+2e_j\}_{j=1}^{15} \cup \{4e_j\}_{j=0}^{15}) = 2 D_{16}$; (ii) for any $c, c' \in \mathrm{RM}(1,4)$, $|c \land c'| \in \{0, 4, 8, 16\}$ is always even, so $c + c' = (c \oplus c') + 2(c \land c') \in \mathrm{RM}(1,4) + 2 D_{16}$ (closed lattice); (iii) 32 distinct cosets of $2 D_{16}$ give covolume $2^{17}/2^5 = 2^{12} = 4096$, matching `probe_f12.py` line 45. | **PASS** |
| `isInBW16`, `isInBW16_sound` | Extracts $(a_0,\dots,a_4)$ from parities of `c0, c1, c2, c4, c8` via `(x % 2) != 0`, forms `q = (w - c).divInt 2`, `k = q.coordSum / 2`, checks exact equality `w == c + 2*q` and `q.coordSum == 2*k`. | **Negative-integer mod/div check PASS:** `(z % 2) != 0` is immune to Lean `tmod` vs `emod` sign on negative odd integers; `divInt 2` is exact on even integers (positive or negative); moreover, soundness `isInBW16_sound` relies solely on the exact post-checks `w.beq (c + 2*q)` and `q.coordSum == 2*k`. | **PASS** |
| `v12BW16`, `v12BW16_in_BW16`, `v12BW16_norm_sq` | $v_{12} = (-1, 1, 1, 1, 1, 1, 1, 1, -2, 0, \dots, 0)$, proved `InBW16 v12BW16` and `dot16 v12BW16 v12BW16 = 12` via `decide +kernel`. | **Exact match** to `exact_f12_bfs_farkas.py` line 1415. Verified by hand: $c = (1^8, 0^8) \in \mathrm{RM}(1,4)$ ($a_0=1, a_4=1$), $v_{12} - c = 2(-1, 0^7, -1, 0^7) \in 2 D_{16}$, $\|v_{12}\|^2 = 1 + 7 + 4 = 12$. | **PASS** |
| `InBW16VoronoiFacetF12`, `zero_in_BW16VoronoiFacetF12` | $F_{v_{12}} = \{ y \in \mathbb{R}^{16} \mid v_{12} \cdot y = 0 \land \forall w \in \mathrm{BW}_{16},\ w \cdot (y + \frac{1}{2} v_{12}) \le \frac{1}{2}\|w\|^2 \}$; proves $0 \in F_{v_{12}}$. | **Exact shifted Voronoi facet** $V(\mathrm{BW}_{16}) \cap H_{v_{12}} - \frac{1}{2}v_{12}$. Non-vacuity proof `zero_in_BW16VoronoiFacetF12` is completely airtight: expands $\|w\|^2 - w \cdot v_{12} = w_0(w_0+1) + \sum_{i=1}^7 w_i(w_i-1) + (w_8(w_8+2) + w_9^2 + w_{10}^2 + w_{11}^2) + \sum_{i=12}^{15} w_i^2 \ge 0$, ruling out the sole negative case $(w_8, w_9, w_{10}, w_{11}) = (-1, 0, 0, 0)$ via `rm14Bit_8_11_even_sum` ($c_8+c_9+c_{10}+c_{11}$ is even on the 2D affine subspace $\{8,9,10,11\}$ for all 32 codewords). | **PASS** |
| `IsBW16F12Halfspace`, `checkBW16F12Halfspace`, `checkBW16F12Halfspace_sound`, `isBW16F12Halfspace_valid_on_facet` | `rhs = 6`, $N \cdot v_{12} = 0$, and $\exists w \in \mathrm{BW}_{16}$ in one of the 3 orbits: (`W8_6`: $\|w\|^2=8, w\cdot v_{12}=6, N=6w-3v_{12}$), (`W8_4`: $\|w\|^2=8, w\cdot v_{12}=4, N=3w-v_{12}$), (`W12_8`: $\|w\|^2=12, w\cdot v_{12}=8, N=3w-2v_{12}$). Proves $y \in F_{v_{12}} \implies N \cdot y \le 6$. | **Exact match** to `exact_f12_bfs_farkas.py` lines 1419–1426. Checked independently: because $\min_{u \in \mathrm{BW}_{16}\setminus\{0\}} \|u\|^2 = 8$, *every* norm-8 and norm-12 vector in $\mathrm{BW}_{16}$ is automatically Voronoi-relevant ($\|v - 2u\|^2 \le \|v\|^2 \implies \|v - u\|^2 \le \|v\|^2 - \|u\|^2 \le 4 < 8 \implies u = v$), so `IsBW16F12Halfspace` characterizes the exact 828 normals `N_all` with zero extraneous vectors. `isBW16F12Halfspace_valid_on_facet` rigorously derives $N \cdot y \le 6$ for every $y \in F_{v_{12}}$ in all 3 cases. | **PASS** |
| `BW16F12FaceConstraint`, `checkEqsBW16F12`, `checkBW16F12Binding`, `checkFarkasCert`, `FarkasCertSound` | Enforces `(v12BW16, 0) ∈ c.eqs`, all other rows of `c.eqs` satisfy `IsBW16F12Halfspace`, all `c.ineqs` (and `forcedNormal`/`forcedRhs`) satisfy `IsBW16F12Halfspace`, plus the algebraic Farkas checks. `FarkasCertSound` eliminates `c.ineqs` directly onto `InBW16VoronoiFacetF12`. | **Spoofing audit PASS:** Toy `x₀ = 0 ∧ x₀ = 1`, missing `(v12BW16, 0)`, perturbed/non-$F_{v_{12}}$ normals, wrong RHS, and fake inequalities are ALL strictly blocked by `checkBW16F12Binding` and `checkFarkasCert`. `checkEmptyFace_sound` and `checkLowerDimFace_sound` rigorously bridge every `i ∈ c.ineqs` through `isBW16F12Halfspace_valid_on_facet` to prove infeasibility / forced hyperplane + independent nullspace witness directly on `InBW16VoronoiFacetF12`. | **PASS** |
| `bw16_farkas_shard100_all_valid`, `bw16_farkas_shard100_all_f12_bound`, `bw16_farkas_shard100_sound` | Certifies length 100, `checkFarkasCert`, `checkBW16F12Binding`, and `FarkasCertSound` for every `c ∈ bw16FarkasShard100`. | Spec and implementation match identically; proved using pure-kernel `decide +kernel` (zero `native_decide`). | **PASS** |

### 3. `SCOPE.md` Disclosure Audit (`SC-1`–`SC-8`)

Audited `scratch/thm_4d_lean4/SCOPE.md` against all 8 Scope Card items from Section 4:
- **`SC-1` through `SC-8`: 8/8 accurately, candidly, and non-deceptively disclosed** with explicit "What Is NOT Claimed" / "Not formalized" lists matching every boundary identified in the initial audit.
- Minor precision note (non-blocking): `SCOPE.md` line 81 mentions the Python orbit counts (`72`, `378`, `378`; `828` total) alongside `IsBW16F12Halfspace`; line 108 already clarifies that orbit/BFS enumeration is external and not formalized in Lean, so there is no overclaim.

### 4. Final Disposition

- **Suite 1 (`Thm4D1Defs`, `Thm4D1Spec`, `Thm4D1Proofs`):** **ACCEPTED WITH SCOPE NOTES** (`SC-1`–`SC-6`).
- **Suite 2 (`D4LiuSpec`):** **ACCEPTED — READY TO FREEZE FOR WAVE 2** (`SC-7`).
- **Suite 3 (`BW16FarkasShardDefs`, `BW16FarkasShardSpec`, `BW16FarkasShard`):** **ACCEPTED WITH SCOPE NOTES** (`P1-1` resolved; `SC-8`).
- **Overall Verdict:** **`ACCEPT_WITH_SCOPE_NOTES`**.
