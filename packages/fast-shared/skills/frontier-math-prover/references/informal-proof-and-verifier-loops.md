# Informal Proof Generation, Self-Verification & Population TTS

## Table of Contents
1. [Core Architecture of 2025–2026 IMO-Gold & Research Proof Pipelines](#1-core-architecture-of-20252026-imo-gold--research-proof-pipelines)
2. [Rigor-First Solver & Honesty Contract](#2-rigor-first-solver--honesty-contract)
3. [Error-Finding Verifier & Bug-Report Contract](#3-error-finding-verifier--bug-report-contract)
4. [Meta-Verification & Critique Filtering](#4-meta-verification--critique-filtering)
5. [Population-Level Test-Time Scaling (`MaxProof` / `Nemotron IMO`)](#5-population-level-test-time-scaling-maxproof--nemotron-imo)
6. [Research-Grade Math & Tool-Grounded Literature Checks (`Aletheia` / `HOA`)](#6-research-grade-math--tool-grounded-literature-checks-aletheia--hoa)
7. [Calibrated Abstention & Autonomy Reporting](#7-calibrated-abstention--autonomy-reporting)

---

## 1. Core Architecture of 2025–2026 IMO-Gold & Research Proof Pipelines

Five independent breakthroughs established the modern natural-language proving stack:

| System | Core Mechanism | Headline Verified Result |
| --- | --- | --- |
| **Huang & Yang** ([2507.15855](https://arxiv.org/abs/2507.15855)) | Model-agnostic 6-step Generate → Self-Improve → Bug-Report Verify → Meta-Review → Refine loop; **5/5 consecutive verifier passes** to accept | IMO 2025 Gold (5/6 = 85.7%) across Gemini 2.5 Pro, Grok-4, and GPT-5 vs. 21–38% baseline best-of-32 |
| **DeepSeekMath-V2** ([2511.22570](https://arxiv.org/abs/2511.22570)) | RL-trained issue-finding verifier (`{0, 0.5, 1}`) + **meta-verifier** reviewing verifier analyses + generator trained to self-audit (`α=0.76` proof + `β=0.24` faithful self-analysis) + scaled verification auto-labeling | IMO 2025 Gold (5/6), CMO 2024 Gold, Putnam 2024 118/120 |
| **Aletheia** ([2602.10177](https://arxiv.org/abs/2602.10177)) | Decoupled Generator–Verifier–Reviser subagents + Gemini Deep Think + web/literature search + calibrated refusal | 95% IMO-ProofBench Advanced (96% conditional accuracy on answered items), 4 autonomous open Erdős resolutions, autonomous arithmetic geometry paper (`Feng26`), 6/10 FirstProof |
| **MaxProof / MiniMax-M3** ([2606.13473](https://arxiv.org/abs/2606.13473)) | Merged 3-capability model (Proof, Verifier, Fixer) + **4-layer defense-in-depth verifier** + population archive + dual `PATCH`/`REWRITE` mutation + pairwise tournament selection | IMO 2025 35/42 Gold, USAMO 2026 36/42 Gold |
| **Nemotron IMO Recipe** ([2609.10712](https://arxiv.org/abs/2609.10712)) | 3-checkpoint diversity ensemble (GA + SFT + RL) × 8 complementary strategy prompts → 16-judgment unanimous search gate → 48-vote reference-free 0–7 IMO rubric selection (ties broken by shorter proof) | Open-weight IMO 2026 Gold (30/42) with zero tools/formal prover |

**Unifying insight:** Single-pass reasoning fails not only from limited thinking budgets, but because an extended reasoning trace acts as misleading self-confirming context ([2602.10177 §2.2](https://arxiv.org/abs/2602.10177)). Stripping the producer's thinking trace and evaluating only the frozen proof artifact under an adversarial error-finding prompt unlocks a sharp generation–verification gap.

---

## 2. Rigor-First Solver & Honesty Contract

Apply these mandatory rules to every natural-language proof generation pass (synthesized from [2507.15855 §3.1](https://arxiv.org/abs/2507.15855) and [2609.10712 §5.1](https://arxiv.org/abs/2609.10712)):

1. **Rigor over answer-hunting:** A correct final answer backed by flawed or gappy reasoning is a failure. State every quantifier, domain bound, division-by-zero check, base case, and boundary case explicitly.
2. **Honesty about completeness:** Never bridge a stuck step with bluffing phrases (`"clearly"`, `"obviously"`, `"it is easy to verify"`, `"after algebraic manipulation"`, `"by symmetry"` without naming the exact symmetry). If stuck, output `PARTIAL` and present only rigorously proved lemmas, resolved cases, or bounds.
3. **Structured two-part output:**
   - **Section 1 — Summary:** Explicit `Verdict` (`COMPLETE` with final answer, or `PARTIAL` naming exact gaps) + high-level proof roadmap (key lemmas & dependencies).
   - **Section 2 — Detailed Proof:** Self-contained, numbered lemmas and step-by-step derivations.
4. **Budget-doubling Self-Improvement pass (Step 2):** For hard problems where single-pass reasoning approaches token/effort saturation, run an immediate continuation pass asking the solver to audit its own draft for hidden edge cases and tighten weak justifications *before* external verification ([2507.15855 §2.2](https://arxiv.org/abs/2507.15855)).
5. **Decorrelated strategy seeds (when sampling $N > 1$ candidates):** Prompt distinct attempts with orthogonal mathematical lenses rather than identical temperature noise ([2609.10712 §5.1](https://arxiv.org/abs/2609.10712)):
   - *Seed A (Lemma-first decomposition):* Break target into 3–5 explicit sub-lemmas before proving any.
   - *Seed B (Small-case & pattern extraction):* Compute $n=1,2,3,4$ explicitly, form invariant/extremal conjecture, then prove.
   - *Seed C (Route comparison):* Compare 2–3 paradigms (algebraic, combinatorial/bijective, analytic/bounding, modular/valuation) and commit to the cleanest.
   - *Seed D (Adversarial / counterexample-first):* Actively try to break the claim or find sharpest equality/extremal cases to uncover the hidden obstruction.

---

## 3. Error-Finding Verifier & Bug-Report Contract

Never ask a verifier for a naked scalar score ("rate 0–7"). Regression objectives let models correlate surface polish and length with high scores without locating flaws ([2606.13473 §3.1](https://arxiv.org/abs/2606.13473)).

### Mandatory Verifier Isolation Rules
- **Fresh session / zero CoT leakage:** Feed ONLY `(Problem Statement, Frozen Candidate Proof)`. Hide the solver's scratchpad, previous attempts, and confidence claims.
- **Normalize surface formatting when comparing candidates:** Strip decorative confidence banners, self-praise, and boilerplate `"Verification:"` sections that exploit judge biases ([2606.13473 §2.2 & §2.5](https://arxiv.org/abs/2606.13473)).

### Structured Error-Finding Output Schema
Require the verifier to emit three tightly coupled blocks in order:

```xml
<assessment>
Paragraph-by-paragraph mathematical check: verify every definition, quantifier,
inequality direction, case split exhaustiveness, induction hypothesis, edge case,
and invoked theorem's exact hypotheses.
</assessment>

<errors>
- [CRITICAL_ERROR | MAJOR_GAP | MINOR_GAP] Location: <lemma/step>
  Claimed step: <exact quote>
  Defect: <concrete logical fallacy, counterexample to intermediate claim, or missing hypothesis>
  Impact: <breaks entire proof | invalidates branch | local patchable omission>
</errors>

<verdict>
<!-- Bound strictly to <errors>:
  COMPLETE (1.0 / 7): <errors> has zero CRITICAL_ERROR and zero MAJOR_GAP
  PARTIAL_SOUND (0.5 / 4-6): sound global strategy, only localized repairable gaps
  FLAWED (0.0 / 0-3): at least one CRITICAL_ERROR or unrepairable MAJOR_GAP -->
</verdict>
```

### Severity Definitions ([2507.15855 §2.3](https://arxiv.org/abs/2507.15855), [2511.22570 §2.1](https://arxiv.org/abs/2511.22570))
- **`CRITICAL_ERROR`:** Demonstrably false claim, counterexample exists to an intermediate step, circular reasoning, invalid quantifier swap, division by potentially zero quantity, or solving an altered/weakened problem.
- **`MAJOR_GAP`:** Non-trivial unproved claim whose omission hides the actual difficulty of the problem (e.g., `"it can be shown that f is convex"` without proof).
- **`MINOR_GAP`:** Routine algebraic expansion or standard well-known step left slightly terse; does not threaten soundness.

### High-Frequency AI-Manuscript Retraction Checklist (Empirically Observed in `openai/math` & Computer-Assisted Audits)
Explicitly run these five targeted audits on every multi-lemma or multi-paper research proof:
1. **Cascading sign errors:** A single flipped sign in a stabilization, cancellation, or second-variation identity can invalidate an entire paper family. Cross-check critical signs both in exact symbolic arithmetic (`SymPy`) and against an independent numerical/Monte Carlo perturbation witness.
2. **Equality vs. strict-inclusion overclaims:** When a proof asserts equality of cones, subspaces, or feasible sets (e.g., `A = B` where only `A ⊂ B` holds), actively probe for a strict-inclusion counterexample and remove unnecessary equality dependencies.
3. **Companion-lemma & citation version drift:** Whenever an intermediate lemma's hypotheses tighten or a supporting result is withdrawn/revised, audit every downstream theorem and cross-reference so no manuscript silently invokes an obsolete or strengthened dependency.
4. **Co-spectral / matching-parameter equivalence collisions:** Never equate two codes, graphs, or lattices solely from matching dimensions, weight enumerators, theta series, or automorphism group orders. Require either an explicit verified isomorphism map or a coordinate-free higher-order invariant check (e.g., $t$-subset multiplicity distributions or kernel dimension $\dim \ker$)—non-isometric twins can share identical low-order spectra yet exhibit radically different minimum distances or local geometry.
5. **Unverified compiler rounding & float64 LP pruning in computer-assisted bounds:** Whenever a proof invokes C/Python interval arithmetic, Cholesky positivity, or LP face pruning, verify that float64 LP decisions are backed by exact $\mathbb{Q}$ Farkas duals and that hardware directed-rounding C verifiers disable FMA contraction (`-frounding-math -ffp-contract=off`), pass a binary zero-FMA `objdump` check, and run a live `fenv` liveness self-test.

### Pessimistic Acceptance Gate
A false positive is far more damaging than a false negative ([2606.13473 §2.2](https://arxiv.org/abs/2606.13473)). Enforce pessimistic aggregation:
- **Standard hard problem:** Run $K_{\text{verify}} \ge 3$ independent verifier passes (diverse prompts or checkpoints when available). Take the **pessimistic minimum** score and union of confirmed critical/major errors.
- **High-stakes / Olympiad-gold bar:** Require **5/5 consecutive clean passes** ([2507.15855 §2.3](https://arxiv.org/abs/2507.15855)) or unanimous multi-judge panel acceptance ([2609.10712 §5.1](https://arxiv.org/abs/2609.10712)).

---

## 4. Meta-Verification & Critique Filtering

Verifiers can hallucinate bogus objections on valid steps ([2511.22570 §2.1.2](https://arxiv.org/abs/2511.22570); [2507.15855 §2.3](https://arxiv.org/abs/2507.15855)). Reviewing whether a *named* issue actually exists is dramatically easier and more reliable than finding errors from scratch:

1. **Meta-check every reported error:** Given `(Problem, Candidate Proof, Claimed Error)`, ask an independent meta-check:
   - *Does this exact claim/step appear in the proof as quoted?*
   - *Is the alleged flaw actually logically invalid (or did the verifier misread an earlier definition/case)?*
   - *Does the severity match the rubric?*
2. **Filter before revising:**
   - Drop confirmed false-positive objections from the bug report so the refiner does not break a valid proof chasing phantom bugs.
   - Even when a verifier misreads an ambiguous but valid step, treat that as a **clarity signal** ("referee confusion rule", [2507.15855 §2.3](https://arxiv.org/abs/2507.15855)) and tighten the exposition so the step becomes unmistakable.

---

## 5. Population-Level Test-Time Scaling (`MaxProof` / `Nemotron IMO`)

When single-thread refinement stalls on a hard competition or research proof, shift from linear self-repair to **population search** ([2606.13473 §5](https://arxiv.org/abs/2606.13473); [2609.10712 §5](https://arxiv.org/abs/2609.10712)):

1. **Initialize diverse population archive $\mathcal{A}$:**
   - Sample $N$ independent candidate proofs across diverse strategy prompts (and distinct models/checkpoints if available—[2609.10712 §5.1](https://arxiv.org/abs/2609.10712) found splitting budget across diverse checkpoints solves problems that doubling attempts of one checkpoint cannot).
   - Score each with $K_{\text{verify}}$ pessimistic-min verifier calls; store `(proof, pessimistic_score, confirmed_critique, 2-line approach+issue summary)`.
2. **Iterative refinement rounds ($r = 1 \dots R$):**
   - **Population-level early stop:** Stop only when $\ge 2$ distinct candidates (or a single candidate across $\ge 5$ independent pessimistic verifier passes) achieve full score, hedging against single-candidate verifier false positives ([2606.13473 Alg. 1](https://arxiv.org/abs/2606.13473)).
   - **Select top-$M$ diverse parents:** Pick highest-fitness candidates whose approach summaries are distinct (prevent diversity collapse onto one broken route).
   - **Apply dual mutation operators:**
     - **`PATCH` (exploitation):** When `pessimistic_score` is high (`PARTIAL_SOUND` / minor-to-localized gap), feed `(Problem, Parent Proof, Meta-Verified Critique)` and perform a surgical repair preserving valid lemmas.
     - **`REWRITE` (exploration):** When a parent contains a `CRITICAL_ERROR` in its core strategy or fails 2 consecutive `PATCH` rounds, drop the broken proof text, pass only `(Problem, 2-line summary of why prior route failed)`, and generate a clean alternative proof.
3. **Final selection under verifier noise (Pairwise Tournament / Rubric Panel):**
   - Never rely on single-judge argmax over tied high scores.
   - Run a **top-$K$ pairwise tournament** (comparing candidate A vs. B in both `(A, B)` and `(B, A)` orders to cancel position bias, $K_{\text{ranker}} \ge 3$ votes per pair; [2606.13473 §5.2](https://arxiv.org/abs/2606.13473)) OR a **reference-free IMO milestone rubric panel** (identify required milestones → score 0–7 → break ties in favor of the **shorter, cleaner proof**; [2609.10712 §5.2](https://arxiv.org/abs/2609.10712)).

---

## 6. Research-Grade Math & Tool-Grounded Literature Checks (`Aletheia` / `HOA`)

Competition problems are self-contained; research math fails silently on **citation hallucination** and **missing domain knowledge** ([2602.10177 §2.3](https://arxiv.org/abs/2602.10177); [2610.13632 §3.3](https://arxiv.org/abs/2610.13632)):

1. **Two-tier citation verification (mandatory for research proofs):**
   - *Existence check:* Verify every cited paper/theorem exists via search/OpenAlex/arXiv before relying on it.
   - *Content check:* Even tool-trained models shift from fabricating titles to **misquoting real papers** (attributing a non-existent theorem to a real author/paper; [2602.10177 Fig. 4](https://arxiv.org/abs/2602.10177)). Always open and verify the exact theorem statement and hypotheses in the cited source, or re-prove the needed lemma self-contained.
2. **Structured domain wiki / working notes:**
   - Maintain a living scratch file / working mathematical memo recording confirmed definitions, verified theorems with provenance, computational counterexamples, and **failed hypotheses** so later sessions do not re-enter refuted paths ([2605.06651](https://arxiv.org/abs/2605.06651); [2610.13632 §3.3](https://arxiv.org/abs/2610.13632)).
3. **Separate "technically correct" from "meaningfully correct":**
   - In Aletheia's 700-problem Erdős audit, 31.5% of candidates were technically valid under a degenerate/unintended reading, while only 6.5% solved the intended mathematical question ([2602.10177 Table 6](https://arxiv.org/abs/2602.10177)). Explicitly audit whether the proof actually addresses the intended reading rather than an edge-case loophole.
4. **Pessimistic-Prover × Optimistic-Challenger Cross-Model Adjudication, Adversarial Numerical Falsification & Quantitative Non-Vacuity:**
   - **Adversarial bound falsification first (`10^5–10^6` trials):** Before spending cycles proving a geometric, spherical-cap, or metric inequality, stress-test it across `10^5–10^6` adversarial random and boundary pairs (collinear, antipodal, near-orthogonal, low-rank) — catching broken bounds like `fs-2s62`'s `39.61%` violation rate in seconds.
   - Independent pessimistic referees excel at finding *logical errors* inside a fixed proof, but routinely miss *quantitative vacuity* (e.g., an abstractly valid $C^2$ remainder bound whose uniform ball encloses a singularity and evaluates to $\ge 10^{13}\times$ the true quantity, or an exact Cauchy–Schwarz $L_2$-ball cascade bound that bloats high-dimensional retrieval sets `~15.5×`) and *hidden model assumptions* (fixed probe units, deterministic schedules, or symmetry assumptions).
   - **Bit-exact frozen preregistration before blind replication:** Whenever a statistical/empirical theorem or diagnostic bound is extracted from Stage-0 data, freeze exact formulas, signs, and thresholds *bit-for-bit* before opening blind replication shards — post-hoc Stage-0 mining routinely collapses on blind replication (`0.83 -> 0.57` in `fs-2vja`).
   - Pairing a pessimistic prover/referee loop with a cross-model **Optimistic Challenger** (read-only audit asking *"which barrier is artificial, which bound is vacuous, and what concrete falsifiable test breaks it?"*) followed by ruthless executable adjudication in Python/SymPy catches blind spots on both sides: genuine breakthroughs get promoted and upgraded, while hand-derived constant/scaling slips from the challenger get killed immediately.
   - For applied-math and ML-theory claims, treat synthetic/untrained-model scripts strictly as algebraic sanity checks—never claim real-world impact until falsified against real trained checkpoints or target hardware (`/mad-scientist`).
   - **2025–2026 Lattice & Packing Prior-Art Anchors (verify before duplicating):** For finite-$n$ random-lattice NSM bounds, cite/benchmark **Ordentlich** (IEEE Trans. IT Mar 2026, [W7133237629](https://openalex.org/W7133237629), `doi:10.1109/tit.2026.3667652`); for exact rational 307-orbit Leech $\Lambda_{24}$ Voronoi radial moments $\mu_0\dots\mu_{100}$, cite/reuse **McCullough** (Oct 2026, [W7221575304](https://openalex.org/W7221575304), `doi:10.5281/zenodo.23324990`) rather than recomputing them; and for Leech shallow-hole / polarization arguments, explicitly reconcile **Bachoc–Moustrou–Vallentin–Zimmermann** ([2502.08819](https://arxiv.org/abs/2502.08819), 2025), who prove $\Lambda_{24}$ has no stable cold spots under Gaussian polarization.

---

## 7. Calibrated Abstention & Autonomy Reporting

Following [Aletheia §2.2 & §6](https://arxiv.org/abs/2602.10177) and [First Proof Sprint](https://arxiv.org/abs/2602.13587), always conclude a mathematical proving run with an explicit status block:

- **Mathematical Status:** `COMPLETE` | `CONDITIONAL (explicit extra hypotheses)` | `PARTIAL (proved lemmas listed, exact remaining gap named)` | `REFUTED (counterexample checked)` | `UNSOLVED`.
- **Verification Ledger:** Number of independent verifier passes, meta-checks run, computational sanity tests executed, and any remaining unverified external citations.
- **Never inflate partial progress into a full proof:** Human expert verification bandwidth is scarce; abstaining cleanly when verification fails preserves trust and makes partial lemmas immediately usable.
