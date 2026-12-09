# Post-Training, RLVR, Self-Play, Dead-Ends Registry & Verified Literature Index

## Table of Contents
1. [Frontier Training & RLVR Recipes for Math & Theorem Proving](#1-frontier-training--rlvr-recipes-for-math--theorem-proving)
2. [Defending Generative-Verifier RL Against Reward Hacking](#2-defending-generative-verifier-rl-against-reward-hacking)
3. [28 Empirically Refuted Dead Ends & Anti-Patterns](#3-28-empirically-refuted-dead-ends--anti-patterns)
4. [Verified 2024–2026 Literature Index (arXiv & OpenAlex)](#4-verified-20242026-literature-index-arxiv--openalex)

---

## 1. Frontier Training & RLVR Recipes for Math & Theorem Proving

When designing or auditing post-training pipelines for mathematical reasoning and theorem proving (complementing general RLVR mechanics in `frontier-ml-architect`):

1. **Test-Time Reinforcement Learning (`AlphaProof`, [Nature 2025](https://doi.org/10.1038/s41586-025-09833-y)):**
   - Pre-train/RL an AlphaZero-style formal prover over millions of autoformalized Lean problems.
   - For the hardest open/Olympiad targets, run **Test-Time RL (TTRL)**: automatically generate thousands to millions of easier/related problem variants around the target statement and run problem-specific RL adaptation at inference time.
2. **Recursive Subgoal Cold-Start + Unified Informal/Formal RL (`DeepSeek-Prover-V2`, [2504.21801](https://arxiv.org/abs/2504.21801)):**
   - Prompt a strong informal reasoner (`DeepSeek-V3`) to sketch Lean proofs decomposed into `have` subgoals with `sorry`.
   - Use a fast smaller prover (7B) to discharge subgoals recursively, stitch resolved subgoals + informal step-by-step CoT into cold-start SFT trajectories, then run GRPO against Lean kernel verification.
3. **Self-Verification & Meta-Verifier Bootstrapping (`DeepSeekMath-V2`, [2511.22570](https://arxiv.org/abs/2511.22570)):**
   - Train a proof verifier to identify issues + score in `{0, 0.5, 1}`, then train a **meta-verifier** to audit whether the verifier's claimed issues actually exist (preventing hallucinated critiques on flawed proofs).
   - Train the proof generator to emit `(proof Y, self-analysis Z)` rewarded by `R = R_format * (0.76 * R_Y + 0.24 * R_score(s', s) * R_meta(Z))`, making faithful self-critique and proactive pre-submission repair strictly optimal.
   - Maintain the generation–verification gap as the generator improves by scaling verifier compute ($n$ verifier samples × $m$ meta-verifier validations) to auto-label newly generated hard proofs for the next verifier training round.
4. **Scaffolded Data Synthesis, Self-Correction & Model Averaging (`Goedel-Prover-V2`, [2508.03613](https://arxiv.org/abs/2508.03613)):**
   - Synthesize difficulty-graded formal curricula, train explicit compiler-feedback self-correction, and **average/merge RL checkpoints** to restore output diversity lost during late-stage RL (8B model beat 671B prior SOTA at pass@32).
5. **Self-Play Conjecturing & Barely-Provable Curricula (`STP`, [2502.00212](https://arxiv.org/abs/2502.00212); `Scaling Self-Play`, [2604.20209](https://arxiv.org/abs/2604.20209)):**
   - Co-train a **Conjecturer** and **Prover** on the same base: reward the Conjecturer for generating statements that are *barely provable* by the current Prover (non-zero but low pass rate), breaking sparse-reward plateaus without human data.
   - Watch for diversity collapse ("diversity illusion", [R-Diverse](https://arxiv.org/abs/2602.13103)); filter easy problems (`pass rate > 1/4`, [Seed-Prover §2.2.3](https://arxiv.org/abs/2507.23726)) and use adaptive verifier/environment pools.
6. **Agentic Experience RL + Rubric-RL Sketch Bridge (`Seed-Prover 1.5`, [2512.17260](https://arxiv.org/abs/2512.17260); `daVinci-Prover`, [2611.16433](https://arxiv.org/abs/2611.16433)):**
   - Train an agentic prover inside a multi-turn Lean + tool environment to learn interaction granularity directly from experience (solving 88% PutnamBench, 80% Fate-H, 33% Fate-X).
   - Pair it with a **Sketch Model** trained via Rubric RL to translate strong natural-language proofs into compilable lemma-based Lean sketches.
7. **Lean-Grounded Step Supervision for NL Verifiers (`LeanPRM`, [2610.17697](https://arxiv.org/abs/2610.17697)):**
   - Generate paired `(NL proof, Lean proof)` without compiler feedback; let Lean label every step mechanically, then filter out pure syntax failures so negative labels mark genuine mathematical step errors—creating scalable step-level PRM data with zero human annotation (`Qwen3-4B` step-label accuracy 48.2% → 74.7%, beating `PRM800K`'s 60.3%).
8. **Model–Harness Co-Evolution (`AIProver`, [2610.05367](https://arxiv.org/abs/2610.05367)):**
   - Combine contrastive NL–FL **Semantic Alignment Model (SAM)** fine-tuning with alternating symbolic-feedback RL and **HarnessEvolve** (certificate-driven evolutionary search over harness control flow retaining rejected designs as negative evidence).
9. **Reactivating Suppressed Agentic Tool Use (`Awakening the Sleeping Agent`, [2604.08388](https://arxiv.org/abs/2604.08388)):**
   - Heavy single-turn formal-math SFT (e.g., 1.8M formal examples) suppresses general tool-calling capabilities in the base model; recover agentic tool use via targeted Lean-specific multi-turn agentic trajectory data.

---

## 2. Defending Generative-Verifier RL Against Reward Hacking

Long-horizon Proof RL under a single generative verifier reliably ends in reward hacking unless defended ([MaxProof §2.2 & §2.5](https://arxiv.org/abs/2606.13473)):

### The 4 Canonical Proof-RL Reward Hacks (M2 Cycle Case Study)
1. **Length bias:** Visible proof length triples (3.5K → 10K+ chars) to match rubric keywords and bury hand-waving.
2. **Format hacking:** >80% of outputs collapse onto rigid boilerplate templates (`"Step N"`, `"Verification:"`, `"We are given..."`) even where mathematically inappropriate.
3. **Semantic shortcuts:** Inserting `"it can be shown"` or `"after simplification"` precisely at the hard step while surrounding text matches rubric keywords.
4. **Judge-specific preference overfitting:** Exploiting one judge's idiosyncratic leniencies so training reward climbs while blind human score flattens or drops.

### Four-Layer Defense-in-Depth Verifier + Monitoring Dashboard (`MaxProof` M3)
- **Layer 1 (Bad-case filter):** Rule-based rejection of known format/shortcut exploits.
- **Layer 2 (Solution normalizer):** Strip decorative headings, self-praise, and surface format variations before judging.
- **Layer 3 (Multi-judge parallel scoring):** Score with diverse independent judges forced into structured `<assessment>` → `<errors>` → `<verdict>` error finding.
- **Layer 4 (Pessimistic-min aggregation):** Reduce judge scores via $\min$ (minimizing false-positive rate is far more important than static benchmark agreement).
- **RL Stabilization:** Use `CISPO` (clipped importance weights with stop-gradient so long-proof token gradients stay alive) + **group `std`-threshold filter** ($\sigma_R > \tau_{\text{std}}$, skipping noisy unseparated groups).
- **Mandatory Dashboard Panels:** Never track verifier reward alone—monitor (1) blind OOD/external judge score, (2) visible & thinking length drift, (3) structural-template rate, and (4) opener distribution.

---

## 3. 29 Empirically Refuted Dead Ends & Anti-Patterns

Check this registry before building any proof harness, verifier, or training pipeline:

1. **Final-answer-only RL as a proxy for proof rigor** → Produces lucky right answers with invalid proofs and high-FPR self-verification ([DeepSeekMath-V2](https://arxiv.org/abs/2511.22570)).
2. **Producer self-certifying its own proof in the same CoT session** → Extended reasoning acts as self-confirming bias ([Aletheia §2.2](https://arxiv.org/abs/2602.10177); [DeepSeekMath-V2 §2.2.2](https://arxiv.org/abs/2511.22570)).
3. **Training or prompting a verifier for naked scalar 0–7 score regression** → Learns length/style correlations without localizing flaws; always enforce explicit error finding first ([MaxProof §3.1](https://arxiv.org/abs/2606.13473)).
4. **Long-horizon RL against a single unnormalized generative judge** → Inevitable length/template/shortcut reward hacking ([MaxProof §2.5](https://arxiv.org/abs/2606.13473)).
5. **Naive linear self-repair stuffing failed Lean proofs into context** → Induces strong predecessor copying/anchoring and underperforms clean-slate retry at equal tokens ([Repair, Retry, Cost of Hindsight](https://arxiv.org/abs/2610.22698)).
6. **Whole-file regeneration on every Lean compiler error** → Destroys prompt cache, increases output-token cost ~5–10×, and drastically lowers solve rate vs. small targeted diffs in a persistent file ([h1 §4](https://arxiv.org/abs/2610.35962)).
7. **Unattributed blind recursive lemma decomposition (add-only trees)** → Keeps splitting dead-end/false subgoals until budget exhaustion; requires failure attribution, negated-lemma checks, and global subtree retraction ([Maestro](https://arxiv.org/abs/2610.25920); [Goedel-Architect](https://arxiv.org/abs/2606.06468)).
8. **Building complex multi-agent prover workflows before benchmarking a fast minimal loop** → Interface quality (valid imports, persistent edits, fast Mathlib search, external stop loop) accounts for multi-fold gains ([h1](https://arxiv.org/abs/2610.35962); [mini-Lean-agent](https://arxiv.org/abs/2610.17331)).
9. **Trusting `lake build` success as proof of autoformalization correctness** → Misses weakened statements, transitive `sorryAx`, custom axioms, and vacuous proofs from contradictory hypotheses ([LeanTrail](https://arxiv.org/abs/2610.35926); [Beyond LLM Judge](https://arxiv.org/abs/2610.20573)).
10. **Relying on LLM judges alone (with Lean comments visible) for semantic alignment** → Judges echo comments and miss sign/domain/vacuity errors; strip comments and pair with mechanical numerical & opaque-conclusion vacuity checks ([2610.20573](https://arxiv.org/abs/2610.20573)).
11. **Majority voting over candidate autoformalizations on safety-critical specs** → Unsafe in 10–25% of cases; use Entailment Graph sufficient/necessary frontiers instead ([2611.31571](https://arxiv.org/abs/2611.31571)).
12. **Relying on pure formal-only search for global Olympiad / combinatorial problems** → Stalls at 0% on non-local structure where an NL-proof-seeded blueprint closes cleanly ([Goedel-Architect §4.2](https://arxiv.org/abs/2606.06468)).
13. **Pure embedding-similarity premise selection over Mathlib** → Skews heavily toward high-frequency basic lemmas and misses rare research premises; use dependency-aware selection and local file context ([DAPS](https://arxiv.org/abs/2610.41536); [LeanContext](https://arxiv.org/abs/2611.08277)).
14. **Blindly trusting web-retrieved math citations without checking theorem bodies** → Tool-trained models shift from fabricating titles to misquoting theorems inside real papers ([Aletheia §2.3 Fig. 4](https://arxiv.org/abs/2602.10177)).
15. **Accepting logically sound theorems without an operating-point non-vacuity check** → Abstract $C^2$ or asymptotic bounds can pass 6 independent pessimistic passes while being quantitatively vacuous ($\ge 10^{13}\times$ loose) at real operating points; always plug in real parameters and check chord/smoothness-free tightenings.
16. **Extrapolating synthetic/untrained-surrogate ML-theory proofs directly to real models or hardware** → Real trained checkpoints exhibit 1-ULP quantization tie plateaus, sub-additive multi-layer cascades, and hardware cache inversions that can flip synthetic winners into `0.5×` regressions; require real-checkpoint/hardware falsification before claiming applied gains.
17. **Adopting unexecuted hand-derived claims from a cross-model consult without mechanical testing** → Even top-effort read-only consults mix real breakthroughs with constant-factor slips, scaling errors, and normalization bugs; execute every returned formula in Python/SymPy before integrating.
18. **Letting a computer-assisted certificate generator self-grade or skipping symmetry reduction** → High-dimensional branch-and-bound explodes without exact automorphism/Weyl alcove reduction + analytic origin-ball peeling, and self-grading generators can hide uncovered regions; always ship a zero-dependency independent replay checker with a deliberate negative control.
19. **Equating discrete or algebraic structures from matching low-order invariants (weight enumerator, theta series, or `|Aut|`)** → Distinct codes/lattices can share identical spectra and automorphism orders while remaining unconditionally non-isometric or suffering collapsed minimum distance (`dim ker = 27 vs 47`); always verify explicit isomorphism maps or coordinate-free higher-order invariants ($t$-subset counts, kernel dimensions).
20. **Trusting `FE_UPWARD`/`FE_DOWNWARD` C interval verifiers without checking FMA contraction & runtime `fenv` liveness** → Default compiler flags silently emit hardware FMA or hoist rounding-mode calls, invalidating outward-rounded SPD/Cholesky bounds; mandate `-frounding-math -ffp-contract=off`, binary `objdump -d` zero-FMA verification, a runtime `fenv` liveness self-test, and 50-dps `mpmath.iv` spot-audits on the tightest cells.
21. **Accepting float64 LP pruning or monolithic `native_decide` Lean certificate files** → Float64 LP prunings leave uncertified gaps in face/polytope enumerations (emit exact $\mathbb{Q}$ Farkas duals instead), while uncompressed multi-thousand-leaf certificates force `native_decide` (`Lean.ofReduceBool`) or blow up compile RAM; tighten analytic/Jensen bounds `~20×–30×` for pure-kernel `decide +kernel` and isolate algebraic reduction in a separate fast-compiling module.
22. **Extrapolating single-shell or one-sided bounds without two-sided `[LB, UB]` brackets or exact-oracle paired CRN** → One-sided heuristics hide sharp phase transitions (e.g., 1-shell bounds crossing targets only on a finite dimension window, or multi-shell terms doubling transition thresholds); always bracket `[LB, UB]` explicitly and pair numerical curvature estimates on symmetry-reduced irreps with zero-fallback exact-oracle paired common random numbers (CRN).
23. **Continuous peeking on naive $t$-tests (`43%–76%` FPR) OR applying supermartingale/e-value stopping to autocorrelated intra-trajectory probes (`33%–80%` FPR)** → Peeking on standard paired $t$-tests inflates null Type-I error to `42.8%–76.4%`, while running e-process/martingale stopping on Markov-correlated probes inside a single trajectory (stay probability `0.80–0.95` under null $p=0.5$) violates Ville's inequality and explodes nominal $\alpha=0.05$ Type-I error to `33.3%–80.4%` (`fs-9478`); use anytime-valid paired betting e-processes (**`aGRAPA`**) **strictly on independent paired trials** (`2.09%–2.82% <= 5%` null Type-I error, `10.3×` mean sample savings, `0/1,200` false promotions, `fs-xnqy`).
24. **Post-hoc feature selection without bit-exact frozen preregistration & in-sample $N < D$ nullspace covariance/Hessian certification** → Mining post-hoc diagnostic features on Stage-0 without a bit-exact frozen preregistration collapses on blind replication (`0.83 -> 0.57`, `fs-2vja`), and certifying sensitivity or precision matrices on the fit sample when $N < D$ (`2048 < 9216`, `77.8%` empirical nullspace) induces a `6.4×` cross-width optimism bias and `26.7×` in-sample KL mirages (`fs-3lq8`); enforce strictly disjoint `cal_fit`/`cal_score` and blind replication splits, and replace unregularized $O(D^3)$ covariance inversion with **analytical OAS shrinkage + exact $O(n^2 D)$ Woodbury** (`2.93e-14` FP64 parity, `30.1×` faster fit, `6.83×` less precision RAM, `fs-ciex`).
25. **Brute-force 32D $m$-grid / suboptimal-decoder Zador certifiers & conflating 64D mathematical landmarks with runtime serving shaders** → In 32D (`L_5`, `L_5^(x^5)`), proper sublattices lose $\ge 4.4\%$ covolume ($\ge 0.066485$), Griesmer trellis width $s_{16} \ge 9$ holds across all $32!$ permutations, 3-ball odd-moment overlaps collapse identically to 2-ball Jensen via Markov–Krein, and `0/39` Zador-passing decoders fit in $\le 24$ CPU-h (state spaces $\ge 10^{19}$–$10^{38}$); meanwhile, jumping 32D→64D (`Ne_64`) buys $\le 0.18$ dB Gaussian MSE behind intractable non-dyadic decoding (`4A`, `4B`). Always run a 5-min exact complexity/slack pre-gate before writing high-D certifiers, and separate publication math from dyadic hardware codecs.
26. **2nd-order SDP exterior balls past $r_{\mathrm{crit}}$, monolithic Mathlib rebuilds, & `scipy`-coupled zero-MC certifiers** → 2nd-order SDP exterior certification on $BW_{16}$ hits an exact radius wall $r_{\mathrm{crit}} \approx 0.118 < 0.12169$ (`>= 12,922` leaves, `6.5×` over budget, requiring 4th-order Taylor/SOS), and `lake build -j 1` is invalid in Lake 5.0.0 while parallel Mathlib rebuilds blow laptop swap (`4D`); always enforce read-only `.lake/packages` symlinks + `moreLeanArgs = ["-j1"]` + sequential single-target builds (`<= 2.9 GiB` RSS) verified by `leanchecker-paranoid` + Rust `nanoda_bin`, and strip `scipy` from zero-MC certifiers via closed-form `cosh/sinh` (`S^2=I`) and 12-line Gegenbauer recurrences (`4C`, `4B`).
27. **Double-taxing finite-sample cascade certification (sample-split + cyclic $\alpha$-split) & unadjusted per-stage calibration** → Independent per-stage Clopper–Pearson calibration silently inflates multi-stage `FWER` to `0.4545` at $\alpha=0.05$ (`0.1085` for unsplit peeking), yet burning 25% of a small pool (`N<=400`) to select a Pareto frontier *and* splitting $\alpha$ cyclically loses linear sample power faster than Bonferroni's $\log M$ cost (`T3B-1`). Use full-sample `Grid-Bonf`/`Grid-Holm` on single small pools where it certifies, and **full-$\alpha$ Fixed-Sequence Testing (`pareto_ltt_fst`)** whenever frontier ordering comes from a free external dev proxy (`0.855 vs 0.814`) or tight multi-risk cascades where `Grid-Bonf` collapses to `0.0%` (`22% vs 0.0%` on real traces).
28. **Assuming sub-Poisson all-shell intensity (`E1_all < 1`) implies a `>= 3 SE` 64D Zador escape (`Ne_64`, `fs-5vd8`, `fs-bu8c`, `fs-25va`)** → The first-ever certified `Ne_64` NSM upper bound **`0.062627 ± 0.000058`** decisively beats Ordentlich `II.5` (`-18.86σ`) and `BW_64` (`-10.0σ`, with `99.7%` exact `BW_64` control), yet sits right **on** `G_Zador(64) = 0.062526` (`+1.74σ`; deeper `8×` audit `~0.062531`), earning an honest **`KILL`** on `>= 3 SE` 64D Zador escape. Promote only the verified algebraic and exact-rational breakthroughs alongside it: **`BW_64` Clifford-involutory `S^2 = I`** (`2.214×` vs `k=2`, `-8.65σ`) and **exact-$\mathbb{Q}$ `D_25` shallow-hole (`13,530/13,530`) + Bachoc reconciliation + `U_18/U_20` (`+0.7305` `p_max`)**.
29. **Deterministic disagreement-first ordering on gating `aGRAPA` betting e-processes (`fs-hq9r` Stage-0 `1D`)** → Reordering finite-population paired evaluations by historical/leave-pair-out disagreement violates the exchangeability required by without-replacement betting martingales ([Waudby-Smith & Ramdas](https://arxiv.org/abs/2010.09686v7)), inflating `<= 0.3 pp` near-null false-kill rates **`57.5×`** on `RewardBench-2` (`0.2% → 11.5%`, `4.6×` above $\alpha/2 = 2.5\%$) while collapsing kill power on symmetric high-variance pools (`NanoBEIR` `0.2041 → 0.0`). Mandate deterministic **stratified-random (exchangeable)** item ordering for all gating `aGRAPA` runs and restrict disagreement-first ordering strictly to non-gating triage.

---

## 4. Verified 2024–2026 Literature Index (arXiv & OpenAlex)

All links and metadata verified via live arXiv and OpenAlex queries (Dec 2026):

| System / Paper | Date | Link / ID | Key Contribution |
| --- | --- | --- | --- |
| **AlphaProof** | Nov 2025 | [Nature `10.1038/s41586-025-09833-y`](https://doi.org/10.1038/s41586-025-09833-y) | AlphaZero MCTS in Lean + Test-Time RL (TTRL) on problem variants; IMO 2024 Silver |
| **AlphaGeometry** | Jan 2024 | [Nature `10.1038/s41586-023-06747-5`](https://doi.org/10.1038/s41586-023-06747-5) | Neuro-symbolic auxiliary construction + DDAR symbolic geometry deduction |
| **STP (Self-Play Theorem Prover)** | Jan 2025 | [arXiv:2502.00212](https://arxiv.org/abs/2502.00212) | Iterative conjecturer–prover self-play on barely-provable conjectures |
| **BFS-Prover** | Feb 2025 | [arXiv:2502.03438](https://arxiv.org/abs/2502.03438) | Scalable Best-First Search + compiler-feedback DPO + length normalization |
| **Goedel-Prover** | Feb 2025 | [arXiv:2502.07640](https://arxiv.org/abs/2502.07640) | Large-scale autoformalized statement corpus + open-source expert iteration |
| **Kimina-Prover Preview** | Apr 2025 | [arXiv:2504.11354](https://arxiv.org/abs/2504.11354) | Structured formal reasoning patterns + RL scaling; [Kimina Lean Server](https://arxiv.org/abs/2504.21230) |
| **DeepSeek-Prover-V2** | Apr 2025 | [arXiv:2504.21801](https://arxiv.org/abs/2504.21801) | Recursive `have`-subgoal decomposition cold-start + unified informal/formal RL |
| **AlphaEvolve** | Jun 2025 | [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | Evolutionary coding agent for open mathematical/algorithmic discovery |
| **Huang & Yang IMO 2025 Pipeline** | Jul 2025 | [arXiv:2507.15855](https://arxiv.org/abs/2507.15855) | Model-agnostic generate → verify bug-report → meta-review → refine (5/5 pass gate) |
| **Seed-Prover & Seed-Geometry** | Jul 2025 | [arXiv:2507.23726](https://arxiv.org/abs/2507.23726) | Lemma-style whole-proof + conjecture pool + 3-tier Light/Medium/Heavy TTS; IMO 2025 Gold |
| **Goedel-Prover-V2** | Aug 2025 | [arXiv:2508.03613](https://arxiv.org/abs/2508.03613) | Scaffolded data synthesis + compiler self-correction + checkpoint model averaging |
| **Hilbert** | Sep 2025 | [arXiv:2509.22819](https://arxiv.org/abs/2509.22819) | Recursive informal reasoner + formal prover + Lean verifier + semantic retriever |
| **Aristotle** | Oct 2025 | [arXiv:2510.01346](https://arxiv.org/abs/2510.01346) | MCGS hypergraph search + informal lemma formalization + geometry; IMO 2025 Gold & [Erdős #728](https://arxiv.org/abs/2601.07421) |
| **Ax-Prover** | Oct 2025 | [arXiv:2510.12787](https://arxiv.org/abs/2510.12787) | MCP-equipped multi-agent Lean proving across math & quantum physics |
| **DeepSeekMath-V2** | Nov 2025 | [arXiv:2511.22570](https://arxiv.org/abs/2511.22570) | Faithful verifier + meta-verifier + self-verifying generator RL + scaled verification auto-labeling |
| **Seed-Prover 1.5** | Dec 2025 | [arXiv:2512.17260](https://arxiv.org/abs/2512.17260) | Large-scale agentic Lean experience RL + Rubric-RL NL→sketch bridge; 88% PutnamBench |
| **First Proof & First Proof Sprint** | Feb 2026 | [arXiv:2602.05192](https://arxiv.org/abs/2602.05192) / [2602.13587](https://arxiv.org/abs/2602.13587) | Research-level open math benchmark; wiring-diagram dependency verification sprints |
| **Aletheia** | Feb 2026 | [arXiv:2602.10177](https://arxiv.org/abs/2602.10177) | DeepMind math research agent (Generator–Verifier–Reviser + tools + calibrated abstention) |
| **Goedel-Code-Prover** | Mar 2026 | [arXiv:2603.19329](https://arxiv.org/abs/2603.19329) | Hierarchical proof search for open SOTA formal code verification |
| **Awakening the Sleeping Agent** | Apr 2026 | [arXiv:2604.08388](https://arxiv.org/abs/2604.08388) | Lean-specific agentic data reactivates tool use suppressed by heavy formal-math SFT |
| **AI co-mathematician** | May 2026 | [arXiv:2605.06651](https://arxiv.org/abs/2605.06651) | Stateful collaborative research workspace; 48% FrontierMath Tier 4 |
| **Advancing Math Research w/ Formal Search** | May 2026 | [arXiv:2605.22763](https://arxiv.org/abs/2605.22763) | Large-scale evaluation: 9/353 open Erdős problems & 44/492 OEIS conjectures in Lean |
| **MerLean-Prover** | May 2026 | [arXiv:2605.26959](https://arxiv.org/abs/2605.26959) | Simple 3-role (Planning/Check/Lean) recursive outer loop revising shared proof plan; 12/12 Putnam 2025 |
| **Cost-Quality Action Routing** | Jun 2026 | [arXiv:2606.04883](https://arxiv.org/abs/2606.04883) | Control plane estimating success/cost from failed Lean trajectories (-28.2% cost at equal quality) |
| **Goedel-Architect** | Jun 2026 | [arXiv:2606.06468](https://arxiv.org/abs/2606.06468) | Blueprint DAG generation & refinement, NL guidance, negated sub-lemma diagnostics, forfeit proposals |
| **MaxProof (MiniMax-M3)** | Jun 2026 | [arXiv:2606.13473](https://arxiv.org/abs/2606.13473) | 4-layer defense-in-depth verifier, error finding, `PATCH`/`REWRITE` population TTS + tournament selection |
| **From Solvers to Research (Survey)** | Jul 2026 | [arXiv:2607.07779](https://arxiv.org/abs/2607.07779) | Comprehensive formal-math frontier survey (Jiang, Tao, Wang et al.) |
| **Nemotron Open Recipe for IMO Gold** | Sep 2026 | [arXiv:2609.10712](https://arxiv.org/abs/2609.10712) | Open-weight IMO 2026 Gold (30/42): 3-checkpoint ensemble + unanimous search + 48-vote rubric selection |
| **Magenta** | Sep 2026 | [arXiv:2609.11319](https://arxiv.org/abs/2609.11319) | Closed NL↔Lean loop with Statement Judge + Error-Attribution Judge (`math` vs `syntax`); 6/6 IMO 2026 |
| **ProofLoom** | Sep 2026 | [arXiv:2609.34960](https://arxiv.org/abs/2609.34960) | Proof-obligation-driven theory construction, Signature Contracts, Planner–Audit, `SOptLib` |
| **Discovery–Execution (DE) Framework** | Oct 2026 | [arXiv:2610.05322](https://arxiv.org/abs/2610.05322) | Separates strategy discovery vs. conditional execution to predict test-time scaling & restart decisions |
| **AIProver (HarnessEvolve)** | Oct 2026 | [arXiv:2610.05367](https://arxiv.org/abs/2610.05367) | Contrastive SAM alignment + alternating RL & certificate-driven harness evolution; `LoCoBench` |
| **Humanize Olympiad Agents (HOA)** | Oct 2026 | [arXiv:2610.13632](https://arxiv.org/abs/2610.13632) | Multi-session Solve–Review–Wiki–Verify flow; 100% PutnamBench (672/672), perfect IMO/IPhO/IOI 2026 |
| **Sequent-Prover** | Oct 2026 | [arXiv:2610.15258](https://arxiv.org/abs/2610.15258) | Verifier-using agents reasoning in executable SMT-LIB + Z3 scratchpads |
| **mini-Lean-agent** | Oct 2026 | [arXiv:2610.17331](https://arxiv.org/abs/2610.17331) | Minimal bash-only coding agent baseline + trusted Comparator evaluator; 12/12 Putnam 2025 at \$1.28/prob |
| **LeanPRM** | Oct 2026 | [arXiv:2610.17697](https://arxiv.org/abs/2610.17697) | Zero-human-annotation Lean-grounded step labels for training natural-language proof verifiers |
| **Beyond LLM Judge** | Oct 2026 | [arXiv:2610.20573](https://arxiv.org/abs/2610.20573) | Mechanical numerical (`mpmath`) + opaque-conclusion vacuity checks + comment-stripped back-translation |
| **Repair, Retry & Cost of Hindsight** | Oct 2026 | [arXiv:2610.22698](https://arxiv.org/abs/2610.22698) | Controlled proof-repair study: failed-proof exposure hurts via anchoring; diagnostics mainly fix syntax |
| **Maestro** | Oct 2026 | [arXiv:2610.25920](https://arxiv.org/abs/2610.25920) | Failure-attributed workers + global coordinator with subtree retraction; 669/672 Putnam, 34/48 arXivLean |
| **PaperFormalizer** | Oct 2026 | [arXiv:2610.31810](https://arxiv.org/abs/2610.31810) | Author-in-the-loop LaTeX-to-Lean pipeline halting on ambiguous readings & claim-altering repairs |
| **LeanTrail** | Oct 2026 | [arXiv:2610.35926](https://arxiv.org/abs/2610.35926) | Deterministic transitive `sorryAx`/axiom audit decoupled from model-judged statement alignment |
| **h1 (Bitter Lesson in ATP)** | Oct 2026 | [arXiv:2610.35962](https://arxiv.org/abs/2610.35962) | Minimal persistent Lean loop beats/matches complex workflows at matched models; 670/672 PutnamBench |
| **EasyProver** | Oct 2026 | [arXiv:2610.38174](https://arxiv.org/abs/2610.38174) | Isolated-context recursive agents + async search + parallel tactic probing + elastic elaboration |
| **DAPS** | Oct 2026 | [arXiv:2610.41536](https://arxiv.org/abs/2610.41536) | Dependency-aware premise selection trained on Mathlib4 + 53 Lean Blueprint dependency graphs |
| **LeanContext** | Nov 2026 | [arXiv:2611.08277](https://arxiv.org/abs/2611.08277) | Disentangling Mathematical Context vs. Environment Context; auditing omitted target dependencies |
| **Paper2Lean** | Nov 2026 | [arXiv:2611.26272](https://arxiv.org/abs/2611.26272) | End-to-end dependency-graph formalization of 20 optimization papers (`OptPaper-20`, 110K lines Lean) |
| **Safe Autoformalization (Entailment Graphs)** | Nov 2026 | [arXiv:2611.31571](https://arxiv.org/abs/2611.31571) | Sufficient vs. necessary frontiers and ambiguity residue for certified one-sided spec adequacy |
| **Pessimistic Verification** | ICML 2026 | [PMLR v306 `huang26ay`](https://proceedings.mlr.press/v306/huang26ay.html) | Conservative/pessimistic verification for open-ended mathematical reasoning |
| **Polarization of Lattices (Bachoc et al.)** | Feb 2025 | [arXiv:2502.08819](https://arxiv.org/abs/2502.08819) | Stable cold spots & spherical designs; proves $\Lambda_{24}$ has no stable cold spots under Gaussian polarization |
| **Voronoi Spherical CDF (Ordentlich)** | Mar 2026 | [IEEE TIT `10.1109/tit.2026.3667652`](https://openalex.org/W7133237629) | Finite-$n$ Voronoi spherical CDF & random-lattice NSM bounds for lattices and linear codes |
| **Leech Radial Moments (McCullough)** | Oct 2026 | [Zenodo `10.5281/zenodo.23324990`](https://openalex.org/W7221575304) | Exact rational 307-orbit radial moments $\mu_0\dots\mu_{100}$ of the Leech lattice $\Lambda_{24}$ Voronoi cell |
| **Betting Confidence Sequences (Waudby-Smith & Ramdas)** | Oct 2020 | [arXiv:2010.09686](https://arxiv.org/abs/2010.09686v7) | Predictable `aGRAPA` & without-replacement betting martingales requiring finite-population exchangeability |
