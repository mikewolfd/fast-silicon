---
name: frontier-math-prover
description: >-
  Apply frontier (2024-2026) LLM mathematical reasoning, formal theorem proving,
  `sorry` proof completion, autoformalization, and proof verification methods.
  Use when: (1) solving Olympiad, undergraduate, or research-level math problems
  and conjectures with rigorous natural-language proofs; (2) completing Lean 4
  proofs, eliminating `sorry` obligations, or verifying software/algorithm
  specifications; (3) autoformalizing papers, theorems, or specs into Lean 4
  without semantic drift or vacuous proofs; (4) auditing candidate proofs for
  hidden errors, justification gaps, reward hacking, or statement weakening;
  (5) designing, evaluating, or post-training LLM theorem-proving agents,
  verifiers, test-time scaling loops, and RLVR pipelines; or (6) drafting,
  structuring, or auditing publication-grade math, information-theory, or
  ML-theory/systems manuscripts and LaTeX preprints from verified proofs.
---

# Frontier Math Prover & Proof Completion Engine

Apply the verified mechanisms behind 2025–2026 IMO-gold, Putnam-saturating,
and research-level mathematical AI systems (grounded in live arXiv and OpenAlex
literature through late 2026). Separate creative mathematical discovery from
adversarial verification, diagnose *why* proof attempts fail before retrying or
decomposing, and never confuse compiler acceptance or fluent prose with sound,
faithful proof.

---

## Core First-Principles Axioms

1. **Decouple Generation From Pessimistic Verification.** Extended thinking
   acts as self-confirming context that blinds a generator to its own flaws
   ([Aletheia](https://arxiv.org/abs/2602.10177);
   [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570)). Never let the producer
   certify its own proof. Judge only the frozen artifact (never the producer's
   scratchpad) via **error finding rather than score regression**
   ([MaxProof](https://arxiv.org/abs/2606.13473)), pessimistic-min or unanimous
   multi-pass gates ([Huang & Yang](https://arxiv.org/abs/2507.15855);
   [Nemotron IMO](https://arxiv.org/abs/2609.10712)), and a lightweight
   meta-check to reject spurious critiques before editing.
2. **Apply the Bitter Lesson Before Adding Orchestration.** On single-theorem
   Lean 4 targets, a minimal persistent agent loop with targeted small edits,
   prompt-cache reuse, immediate compiler/goal feedback, library lookup
   (`LeanExplore`/`Loogle`/`rg`), periodic reflection compaction, and an
   external trusted validator matches or beats heavy custom pipelines at lower
   cost ([h1](https://arxiv.org/abs/2610.35962);
   [mini-Lean-agent](https://arxiv.org/abs/2610.17331)). Escalate to blueprint
   DAGs and multi-agent coordination only when context/constraint pressure or
   multi-lemma research complexity actually stalls the minimal loop.
3. **Respect the Hindsight Anchoring Law.** Showing a model its own failed
   formal proof induces predecessor copying and degrades solve rate vs.
   clean-slate resampling; compiler diagnostics recover the anchoring penalty
   mainly on local syntax/API errors, not failed strategies
   ([Repair, Retry, and the Cost of Hindsight](https://arxiv.org/abs/2610.22698)).
   Keep failed code in context *only* for localized syntax/tactic/type fixes;
   when a strategy stalls, strip the failed proof code and restart from a
   compact diagnostic summary or clean slate.
4. **Attribute Every Failure Before Acting (`4-Way Routing`).** Blind recursive
   splitting burns budget along dead-end branches. Every stuck goal must return
   evidence distinguishing: (a) local tactic/syntax friction, (b) sound-but-hard
   monolith needing decomposition, (c) false statement/sub-lemma (actively test
   its **negation $\neg L$** or build a counterexample), or (d) global plan /
   informal math flaw requiring **subtree retraction**
   ([Maestro](https://arxiv.org/abs/2610.25920);
   [Goedel-Architect](https://arxiv.org/abs/2606.06468);
   [Magenta](https://arxiv.org/abs/2609.11319)).
5. **Bridge Informal Strategy and Formal Structure Bidirectionally.**
   Formal-only search stalls on problems with non-local structure (cyclic sums,
   parity/divisibility chains, combinatorial invariants); seeding the initial
   formal blueprint with a natural-language proof is often decisive
   ([Goedel-Architect §4.2](https://arxiv.org/abs/2606.06468);
   [Aristotle](https://arxiv.org/abs/2510.01346);
   [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260)). Conversely, Lean
   elaboration failures must feed back to re-derive flawed informal steps
   ([Magenta](https://arxiv.org/abs/2609.11319)) and expose missing
   definitions/bridges top-down ([ProofLoom](https://arxiv.org/abs/2609.34960)).
6. **Compilation Is Necessary, Never Sufficient.** A compiling Lean file can
   still weaken the theorem, rely transitively on `sorryAx`/custom axioms, or
   prove anything from contradictory hypotheses. Always run deterministic
   kernel/axiom/signature checks, mechanical numerical & opaque-conclusion
   vacuity checks, and comment-stripped back-translation
   ([Beyond LLM Judge](https://arxiv.org/abs/2610.20573);
   [LeanTrail](https://arxiv.org/abs/2610.35926);
   [Safe Autoformalization](https://arxiv.org/abs/2611.31571)).
7. **Separate Discovery From Execution and Calibrate Abstention.** Distinguish
   finding the core mathematical idea (Discovery) from filling rigorous steps
   (Execution) ([DE Framework](https://arxiv.org/abs/2610.05322)). When no
   complete proof passes verification, report verified partial lemmas, exact
   remaining obligations, or an honest failure instead of bluffing
   ([Aletheia](https://arxiv.org/abs/2602.10177);
   [First Proof Sprint](https://arxiv.org/abs/2602.13587)).
8. **Separate Eternal Statements From Verification Receipts.** Never bury timeless
   mathematics inside solver parameters, Wave/NDJSON logs, or referee tallies.
   Across top-cited math and ML/systems papers ([Cohn et al. 2022](https://arxiv.org/abs/1902.05438);
   [Agrell & Allen 2023](https://arxiv.org/abs/2202.09605);
   [FlashAttention](https://arxiv.org/abs/2205.14135);
   [Conformal Risk Control](https://arxiv.org/abs/2208.02814)), abstracts obey
   arXiv's hard 1,920-character cap (`140–225w`, single 5-move paragraph), theorem
   blocks stay pure math (`30–90w`), and all Lean 4 / interval / exact-CVP
   receipts live in a dedicated 3-tier Verification Table or Appendix.

---

## Regime Routing Matrix

Choose the leanest regime that matches the task before writing a single proof
line or spawning subagents:

| Task Regime | Primary Loop / Architecture | Reference Blueprint | Stop / Acceptance Gate |
| --- | --- | --- | --- |
| **Single Lean 4 theorem or `sorry` completion (standard/Putnam/VC)** | **Minimal Persistent Loop** (`h1` / `mini-Lean-agent`): persistent file, small diffs, `lake env lean` + `rg`/`Loogle` lookup, periodic reflection compaction | [formal-lean-proving-and-harnesses.md](references/formal-lean-proving-and-harnesses.md) | `scripts/audit_lean_proof.py` + frozen signature + `#print axioms` clean |
| **Hard Olympiad / PhD / Multi-lemma Lean proof or verified code** | **Blueprint DAG + Coordinated Retraction** (`Goedel-Architect` / `MerLean-Prover` / `Maestro` / `EasyProver`): NL-seeded DAG, parallel isolated leaf workers, negated-lemma checks, global retraction | [formal-lean-proving-and-harnesses.md](references/formal-lean-proving-and-harnesses.md) | 0 `sorry` across DAG + unchanged anchor signature + external validator |
| **Pure Natural-Language Olympiad or Research Proof (no ITP)** | **Population / Multi-Pass Verifier-Refiner** (`MaxProof` / `Huang & Yang` / `DeepSeekMath-V2` / `Aletheia` / `Nemotron IMO`): diverse strategy seeds, pessimistic error-finding, meta-check, `PATCH` vs `REWRITE`, pairwise tournament | [informal-proof-and-verifier-loops.md](references/informal-proof-and-verifier-loops.md) | Unanimous / multi-pass 0-error verification (or calibrated partial report) |
| **NL Problem → Machine-Checked Answer + Proof** | **Bidirectional Closed Loop** (`Magenta` / `HOA`): NL derivation → Lean formalization → Statement Judge → Lean Prover → Error-Attribution Judge (`math` vs `syntax`) | [autoformalization-and-soundness-audits.md](references/autoformalization-and-soundness-audits.md) | Statement Judge + numerical/vacuity check + clean Lean kernel build |
| **Paper / Textbook / Algorithm Autoformalization** | **Proof-Obligation-Driven Construction** (`ProofLoom` / `PaperFormalizer` / `Paper2Lean` / `AIProver`): extract item DAG → verify statements first → prove in waves → Signature Contracts on any model edit | [autoformalization-and-soundness-audits.md](references/autoformalization-and-soundness-audits.md) | 4-layer audit (kernel, vacuity, numerical, comment-stripped back-translation) |
| **Open Conjectures / Stuck Frontier Problems** | **Bottom-Up Conjecture Pool & Variant Exploration** (`Seed-Prover` Heavy / `AlphaProof` TTRL / `AI co-mathematician`): small-$n$ computational probes, property enumeration, easier variants → shared Lemma Pool/Wiki | [formal-lean-proving-and-harnesses.md](references/formal-lean-proving-and-harnesses.md) | Verified disproof/counterexample, proved intermediate lemmas, or full proof |
| **Training / Evolving Prover Models or Verifiers** | **Anti-Hack RLVR + Harness Co-Evolution** (`MaxProof` 4-layer verifier + `CISPO`, `DeepSeekMath-V2` meta-verifier, `LeanPRM`, `STP`, `Seed-Prover 1.5`, `AIProver` `HarnessEvolve`) | [training-rl-and-dead-ends-registry.md](references/training-rl-and-dead-ends-registry.md) | Held-out OOD pass@k + reward-hacking dashboard + semantic audit |
| **Drafting / Polishing Research Manuscript (Math/IT or ML Theory+Systems)** | **Track A (Math/IT) / Track B (ML/Systems) Playbook & Bundled Templates** (`assets/templates/`, 5-move abstract, Page 1–2 Hero Figure, eternal theorems, 3-tier verification separation) | [manuscript-style-and-templates.md](references/manuscript-style-and-templates.md) | `scripts/check_manuscript_style.py --strict` + `<= 1,920`-char abstract + clean offline TeX build |

---

## Executable 6-Phase Proof & Completion Protocol

Execute these six phases in order whenever solving a math problem, completing
`sorry` goals, or formalizing a theorem.

### Phase 1: Triage, Freeze Specification & Run Cheap Probes
1. **Lock the target statement (apply `spec-authoring` anti-echo discipline):**
   - *Formal tasks:* Record the exact target file and frozen declaration
     signature(s) before making any edit. Never alter hypotheses, types, or
     conclusions silently. When authoring a new formal spec for code or a paper,
     use **body-last spec archaeology** (synthesize from `>= 2` non-body channels
     — paper statements, tests, callers, RFCs — before reading implementation
     bodies), reject **tautological echo specs** that mirror code ASTs, avoid
     unguarded saturating `Nat.sub` (`a - b` clamping to `0`) or totalized `Nat`
     `/`/`%`, and run a quick **`[A4]` pre-proof witness & client-sufficiency
     check** before investing in proofs (`spec-authoring`).
   - *Informal/research tasks:* Rewrite the claim with explicit quantifiers,
     domain restrictions, and edge cases; verify literature citations via web/search
     tools rather than memory ([Aletheia §2.3](https://arxiv.org/abs/2602.10177)),
     capped at **up to 15 targeted search calls** before writing your first executable
     probe (prove self-contained lemmas instead of chasing bibliography rabbit holes).
2. **Run cheap falsification & intuition probes first:**
   - Test small $n$, boundary values ($0, 1, -1$, degenerate/empty cases), and
     symbolic/numerical sanity checks in Python (`sympy`/`mpmath`/brute force) or
     SMT (`z3`) before committing to a long proof. For any proposed geometric,
     metric, or retrieval inequality, run **`10^5–10^6` adversarial random and
     boundary numerical falsification trials** first (`fs-2s62` caught a `39.61%`
     bound violation rate in seconds before writing any proof or kernel). Catching
     a false conjecture or sign typo in 10 seconds beats 30 minutes of futile proving.
3. **Select regime & compute tier:** Route using the Regime Routing Matrix above
   (start Light; escalate to Medium/Blueprint or Heavy/Conjecture Pool only on
   observed stalls).

### Phase 2: Strategy Discovery & Blueprint Construction
1. **Diversify strategy candidates before committing (Discovery):**
   - For hard problems, outline 2–4 distinct mathematical routes (e.g., direct
     algebraic/extremal, induction/invariant, probabilistic/generating function,
     contrapositive/contradiction, or structural reduction) rather than diving
     immediately into the first idea
     ([Nemotron IMO §5.1](https://arxiv.org/abs/2609.10712)).
   - For open problems where no top-down sketch works, switch to **bottom-up
     conjecture proposing**: list 10–20 candidate structural properties
     (injectivity, monotonicity, bounds, special families), prove the true ones
     into a reusable lemma pool, then look for a bridge
     ([Seed-Prover §2.2.2](https://arxiv.org/abs/2507.23726)).
2. **Externalize the proof plan for multi-step or formal work:**
   - Write a topologically sorted **Blueprint DAG** of named definitions and
     lemmas (`id`, informal statement, formal signature, declared dependencies,
     status) with the anchored target theorem as unique sink
     ([Goedel-Architect](https://arxiv.org/abs/2606.06468);
     [MerLean-Prover](https://arxiv.org/abs/2605.26959)).
   - **Anti-Fake-Split Plan Check:** Before implementing a decomposition, verify
     it genuinely divides difficulty—reject plans that wrap one child lemma as
     hard as the parent in trivial boilerplate
     ([Maestro §3.1](https://arxiv.org/abs/2610.25920)).
   - *Lean 4:* Emit a compiling skeleton using explicit `lemma ... := by sorry`
     (or `have ... := by sorry`) declarations and verify the target theorem's
     top-level composition compiles first.

### Phase 3: Focused Execution With Hindsight-Safe Repair
1. **Lean 4 execution discipline (compose with installed `leanprover/skills`):**
   - **Invoke `lean-proof` tactical discipline** on every active Lean goal: write **one tactic step at a time** (mark active frontiers with `done` and deferred sibling branches with `by sorry`), fix diagnostics in strict **4-level error priority** (`1. Syntax → 2. Type → 3. Unsolved goals / tactic failures → 4. Linter warnings`, fixing lower-line tactic errors before `"unsolved goals"` reported on `by`/`=>`), work **hardest case first** (prove the target theorem first while pushing `sorry` into simpler lemmas, and `sorry` easy `match` branches until the hardest case closes), handle `motive is not type correct` by **generalizing first and instantiating last** (`suffices ∀ s, ... by convert this ?_ <;> exact h`), and clean up redundant `rw`/tactic steps immediately once green.
   - **Invoke `mathlib-build` build hygiene:** pre-warm olean caches (`lake exe cache get`, or `lake exe cache get!` if corrupt) before building, and run quiet targeted module builds (`lake build <Module> -q --log-level=info`) so compiler logs stay compact and token-efficient.
   - **Invoke `proof-scaling` representation shifts before fighting WHNF/RSS cliffs:** For pure-`Init` computational modules, prefer targeted `prelude` + `Init.*` imports over monolithic `import Init` (`~152 MiB` vs. `~473 MiB` base RSS); defunctionalize closures inside proof states; wrap heavy sub-expressions in zero-`Prop`-arg `@[irreducible]` barriers with flat-tuple `casesOn`; keep `2^64`/`2^128` signed/modular shifts behind abstract moduli so kernel `whnf` never hits `(kernel) deep recursion`; replace linear `List` indexing with balanced chunk/path trees and force spine shapes before `rw`/`simp`; cap Lean memory explicitly (`lean -M <MB>`) and prefer interactive `lake serve` queries over repeated cold `lake env lean` loops. If stuck across 2 focused turns without shrinking the goal (or proof LOC exceeds `> 15:1` spec/code), stop thrashing, rollback exploratory edits, and switch representation (`proof-scaling`).
   - Edit a persistent working file in **targeted small diffs** (never rewrite
     the whole file on every compiler error—preserves working proofs and prompt
     cache; [h1 §4](https://arxiv.org/abs/2610.35962)).
   - Retrieve premises by **dependency structure & exact signatures** (`rg` over
     local `.lean`/Mathlib, `Loogle`, `LeanExplore`, `#check`) rather than
     guessing lemma names ([DAPS](https://arxiv.org/abs/2610.41536);
     [LeanContext](https://arxiv.org/abs/2611.08277)).
   - Discharge independent open leaf lemmas in **isolated contexts** (one goal
     + only its declared parent dependencies) so long error logs cannot pollute
     sibling proofs ([EasyProver](https://arxiv.org/abs/2610.38174);
     [MerLean-Prover](https://arxiv.org/abs/2605.26959)).
2. **Enforce the Hindsight Rule on retries:**
   - **Keep failed code + exact compiler error** ONLY for localized syntax,
     type-coercion, import, or Mathlib API mismatch fixes (max 2–3 tight turns).
   - **Drop failed proof code** when a tactical or mathematical approach stalls:
     compact verified progress + failed-route diagnosis into a short reflection
     note, reset context, and either `PATCH` a localized flaw or `REWRITE` fresh
     ([2610.22698](https://arxiv.org/abs/2610.22698);
     [h1 §4](https://arxiv.org/abs/2610.35962);
     [MaxProof §5](https://arxiv.org/abs/2606.13473)).
3. **Informal proof execution discipline:**
   - Write self-contained steps with explicit justifications, edge-case checks,
     and named lemmas. Ban hand-waving phrases (`"clearly"`, `"it can be shown"`,
     `"after simplification"`, `"similarly"` without exact symmetry map).
   - **Probe budget discipline:** Limit exploratory scratch scripts to ~3–4 focused
     verification suites before freezing the proof artifact and entering Phase 5
     independent verification (avoid infinite script polishing before audit).

### Phase 4: 4-Way Failure Attribution & Global Retraction
Whenever a goal, lemma, or proof step resists closure after a bounded local
budget, stop local thrashing and emit a structured **Forfeit Diagnosis**
classifying the failure into exactly one route:

| Diagnosis | Evidence Required | Action |
| --- | --- | --- |
| **`LOCAL_SYNTAX_OR_TACTIC`** | Math step is valid; Lean error is API name, coercion, elaboration, or tactic choice | Targeted premise search (`rg`/`Loogle`/`#check`) + local tactic probe (`simp?`, `exact?`, `omega`, `linarith`, `nlinarith`, `ring`, `positivity`, `aesop`) |
| **`PROOF_TOO_HARD`** | Statement holds on probes; single attempt runs out of steps/context | Propose 2–4 concrete intermediate helper lemmas (`Goedel-Architect` §4.4), pass Anti-Fake-Split check, update Blueprint DAG |
| **`STATEMENT_WRONG`** | Suspected missing hypothesis, wrong sign/domain, or false claim | **Actively try to prove $\neg L$ in Lean** (`Goedel-Architect` §4.3) or construct a checked counterexample (`Maestro` §3.4); propagate fix upstream (with Signature Contract if touching a model/spec!) |
| **`PLAN_OR_MATH_FLAW`** | Multiple siblings hit the same barrier, splits recreate the same hard core, or informal derivation has a Critical Error | **Globally retract the flawed subtree** (`Maestro` §3.2)—discard dead lemmas while keeping already-proved useful ones—and switch strategy or re-derive informally (`Magenta`) |

**Lean 4 / Mathlib Toolchain Regression Hatch (`lean-mwe` + `lean-bisect`):** When an elaboration error, kernel panic, or tactic timeout appears to be a Lean 4 / Mathlib toolchain bug rather than a proof flaw, stop editing the main file: wrap the reproducer in `#guard_msgs` (or `#guard_panic`), run `lake exe minimize` (`lean-mwe`, never `--no-import-inlining`) to strip Mathlib imports, and bisect offending toolchains/commits with `script/lean-bisect` (`lean-bisect`). For toolchain bump / nightly adaptation failures, load `nightly-testing` (and `lean4-setup` if building Lean 4 from source).

**Cross-Model Consult & Optimistic-Challenger Protocol:** Escalate to a cross-model read-only consult via `claude-codex-cli` (`-m fable --effort max --mode read-only`) in two distinct cases:
1. **Stuck at a wall (Phase 4):** A theorem resists repair after 2 local cycles or a Phase 5 verifier exposes a stubborn `CRITICAL_ERROR`/`MAJOR_GAP` ([Nemotron IMO §5.1](https://arxiv.org/abs/2609.10712)).
2. **Post-audit Optimistic Challenge (high-stakes / open research):** After a proof clears pessimistic verification, ask a cross-model optimistic challenger to audit hidden barrier assumptions (fixed units, deterministic schedules, uniform-ball vacuity) and propose concrete, falsifiable attack paths.

```bash
python3 "$HOME/.agents/skills/claude-codex-cli/scripts/agent_cli.py" run claude \
  -m fable --effort max --mode read-only --prompt-file <consult_prompt.md> -C <scratch_dir>
```

Treat every cross-model output as an untrusted advisor: **execute every returned formula, scaling claim, and counterexample mechanically in Python/Lean** (expecting both real breakthroughs and occasional hand-arithmetic/scaling slips) and subject every adopted change to Phase 5 verification.

### Phase 5: Independent Pessimistic Verification & Mechanical Audit
Never mark a proof complete from the producer's judgment or a single build log.
Run the applicable verification stack:

1. **For Formal (Lean 4) Proofs — Run Deterministic Audit Script First:**
   ```bash
   # Run from the skill directory (or adjust path to scripts/audit_lean_proof.py)
   python3 scripts/audit_lean_proof.py \
     <candidate.lean> --spec <frozen_spec.lean> [--theorem <TargetName>] [--run-lean]
   ```
   Verify all four layers (details in
   [autoformalization-and-soundness-audits.md](references/autoformalization-and-soundness-audits.md)):
   - **Layer A (Kernel, Pre-Flight & Axioms):** Run `audit_lean_proof.py` default-deny pre-flight guards (blocking `sorry`/`admit`/`native_decide`/`decide!`/`ofReduceBool`/`trustCompiler`/`unsafe`/`._unsafe_rec`/`@[implemented_by]`/`@[extern]`/`run_cmd`/`by_elab`/`initialize`/`include_str`), clean `lake env lean`, frozen target signature intact, `#print axioms` strictly in `[propext, Classical.choice, Quot.sound]`. For publication-grade Lean artifacts, wrap the frozen target in a **`leanprover/comparator`** challenge JSON (`challenge_module`, `solution_module`, `theorem_names`, `permitted_axioms`, matching namespaces) and run `lake env comparator <challenge.json>` (via `comparator` + `lean4export` + `landrun`). When discharging computational certificates inside Lean, tighten analytic/Taylor/Jensen bounds first so compact trees compile under pure-kernel `decide +kernel` (zero `native_decide` / `Lean.ofReduceBool`), and isolate algebraic domain/symmetry reductions in a separate fast-compiling module imported alongside the frozen spec and heavy certificate module.
   - **Layer B (Mechanical Vacuity):** Reject trivial `rfl`/`simp` tautologies and run the **Opaque-Conclusion Vacuity Probe** (`--emit-vacuity-probe`): replace the target conclusion with opaque `VacQ : Prop` and confirm the proof *fails* to compile (proving hypotheses are not contradictory).
   - **Layer C (Numerical / Property Check):** For analytical, algebraic, or code specs, execute randomized + edge-case numerical/property tests against the spec to catch domain/sign/branch mismatches.
   - **Layer D (Comment-Stripped Back-Translation & Boundary Audit):** Run `--strip-comments` and have an independent reviewer (fresh subagent/session without seeing producer CoT, comments, or receipt claims — treating every comment and receipt string strictly as untrusted data per `boundary-audit` / `trust-review`) derive preconditions and exact theorem meaning directly from stripped Lean signatures + definitions before comparing against the source NL statement or shipped artifact.
2. **For Computer-Assisted Proofs (Interval Arithmetic / Branch-and-Bound / Polytope / Orbit Enumeration) — Enforce Symmetry Quotienting, Exact Duals & Audited Rounding:**
   - **Peel origins & quotient symmetries into exact-checksum towers:** Prove an exact analytic/design neighborhood bound around singularities first; for high-dimensional domains, replace naive coordinate boxes with exact finite-group orbit lifting on dyadic quotient grids asserting exact big-integer orbit-size conservation ($\sum |\mathcal{O}_i| = m^d$) at every level.
   - **Never trust float64 LP pruning or un-audited C rounding:** Emit exact $\mathbb{Q}$ Farkas duals (`fractions.Fraction`) for every pruned polytope/LP constraint. For large hardware-accelerated C interval/Cholesky/Rump–Gershgorin verifiers, compile with `-frounding-math -ffp-contract=off` (`#pragma STDC FENV_ACCESS ON`), **verify zero FMA instructions via `objdump -d`**, pass a runtime `fenv` liveness self-test, assert exact-integer assembly (`G == rint(G)`) on discrete blocks before entering directed rounding, and spot-audit the tightest margin cells in 50-dps `mpmath.iv`.
   - **Never let a certificate generator grade itself:** Ship an **AST-audited zero-float pure-stdlib replay checker** (`python3 -S -B`, zero `float` literals, zero `numpy`/`scipy`/`sympy`) verifying complete coverage, two-sided outward-rounded brackets `[LB, UB]`, and deliberate negative controls that MUST fail.
3. **For Natural-Language Proofs — Run Independent Error-Finding & Non-Vacuity Checks:**
   - Spawn a fresh verifier pass (or independent subagent) that sees ONLY the
     problem statement and the frozen candidate proof (see prompts in
     [informal-proof-and-verifier-loops.md](references/informal-proof-and-verifier-loops.md)).
   - Require paragraph-by-paragraph `<assessment>`, localized `<errors>` tagged
     as `CRITICAL_ERROR`, `MAJOR_GAP`, or `MINOR_GAP`, and a bound `<verdict>`,
     explicitly auditing high-frequency retraction modes (cascading sign errors,
     cone/set equality overclaims where only strict inclusion holds,
     co-spectral / weight-enumerator equivalence collisions where distinct
     structures share spectra or automorphism orders, and stale
     companion-lemma dependencies).
   - **Operating-Point Non-Vacuity, Preregistration & Reality Gate:** Plug real target parameters into every proven bound to confirm it is quantitatively tight rather than vacuous (e.g., a uniform-ball Lipschitz constant enclosing a norm singularity, or exact Cauchy–Schwarz $L_2$-ball cascade bounds that inflate high-dimensional candidate sets `~15.5×`). For empirical/statistical claims and feature-based bounds, lock a **bit-exact frozen preregistration** (exact feature definitions, signs, and thresholds) *before* touching blind replication shards (`fs-2vja` saw post-hoc Stage-0 hits collapse `0.83 -> 0.57` on blind pages). For applied-math / ML-theory theorems verified on synthetic surrogates, explicitly separate synthetic-model verification from real-checkpoint/hardware validation—never extrapolate synthetic winners without real-system falsification.
   - Run a quick **meta-verification check** on flagged issues to drop false
     alarms; revise all real issues (`PATCH` for localized gaps, `REWRITE` for
     structural flaws).
   - For high-stakes proofs, require **consecutive independent zero-error passes**
     (e.g., 3–5 passes, `Huang & Yang`) or **pairwise tournament selection** over
     top candidates (`MaxProof`, `Nemotron IMO`).

### Phase 6: Package Verified Artifacts, Polish Manuscripts & Harvest Reusable Knowledge
1. **Emit an honest Proof Status Certificate & Explicit Scope Card:**
   - Explicitly separate **Mathematical Status** (`Complete`, `Conditional`,
     `Partial — Verified Lemmas Only`, `Refuted with Counterexample`, or
     `Unsolved`) from **Verification Status** (which mechanical and semantic
     gates passed/failed).
   - For formalized or publication-bound results, attach an explicit **Formalization Scope Card** (and `formalization.yaml` `v0.4` metadata where applicable) naming *both* every theorem formally verified and every claim/uniqueness condition that remains *outside* the formal artifact.
2. **Apply Top-Cited Manuscript Structure & Style Hygiene (for paper drafts and arXiv preprints):**
   - Start from the bundled arXiv-safe & offline-compilable templates under `assets/templates/` (`track-a-math-it/` for *IEEE TIT* / *DCG* / pure math; `track-b-ml-systems/` for *NeurIPS* / *ICML* / *ICLR* / *MLSys* / *SIGIR*) and follow [references/manuscript-style-and-templates.md](references/manuscript-style-and-templates.md).
   - Enforce the **Five Publication Gates**: (i) `<= 14`-word title and single-paragraph 5-move abstract strictly `<= 1,920` raw characters (`140–225w`, zero micro-receipts); (ii) eternal `30–90w` `\begin{theorem}` statements isolating Lean 4, outward-rounded interval, and exact-CVP evidence into a 3-tier **Verification Hierarchy Table** or Appendix; (iii) Page 1–2 **Hero Figure 1** (mandatory on Track B, recommended on Track A) using the Okabe–Ito palette and takeaway-first captions; (iv) compact **Notation Table** + numbered algorithm block (`fsalgorithm`) for Track B methods/kernels, with 1-paragraph proof sketches in main text and full proofs in Appendix; and (v) an explicit **Honest Negative Boundaries** subsection + end-of-paper **AI-Assistance Disclosure**.
   - Run the deterministic pure-stdlib style auditor before publishing:
     ```bash
     python3 -S -B scripts/check_manuscript_style.py --track auto [--strict] <main.tex>
     ```
3. **Curate reusable lemmas & upstream quality (optional on multi-problem or Mathlib repos):**
   - Extract generally useful verified helper lemmas with exact Lean signatures,
     imports, and mathematical summaries into a local lemma library / wiki so
     subsequent tasks compound instead of re-proving foundations
     ([HOA §3.3](https://arxiv.org/abs/2610.13632);
     [ProofLoom §4](https://arxiv.org/abs/2609.34960)).
   - When polishing reusable Lean/Mathlib modules or preparing upstream PRs, apply **`mathlib-review`** checks (accompany new `def`s with `@[simp]`/`@[ext]` lemmas, audit for instance diamonds, prefer `FunLike`/`SetLike`, keep terminal `simp` unsqueezed unless profiling demands it, replace `erw` or post-`rw` `rfl` with missing API lemmas, split files over `~1,000` lines, and run `lake exe runLinter`) and load **`mathlib-pr`** or **`lean-pr`** for upstream repository conventions.

---

## Rapid Failure-Mode Forensics (`Symptom -> Mechanism -> Probe -> Fix`)

| Observed Symptom | Root Mechanism | Decisive Probe | Fix |
| --- | --- | --- | --- |
| **Lean compiles, but proof feels "too easy" or suspicious** | Vacuous hypotheses (`False`), silently weakened statement, `native_decide`, or transitive `sorryAx` | Run `audit_lean_proof.py --spec ... --emit-vacuity-probe ... --run-lean` | Restore frozen signature, fix contradictory hypotheses, eliminate custom axioms / `sorry` |
| **Lean `rw` fails with `motive is not type correct`, or `"unsolved goals"` misleads debugging** | Dependent-type rewriting obstruction, or chasing downstream `"unsolved goals"` on `by`/`=>` before fixing an earlier tactic/type error (`lean-proof`) | Inspect line numbers for syntax/type/tactic errors below the `by` line; check whether rewritten term occurs in a hypothesis/type | Fix strictly in `syntax → type → tactic → linter` priority; for dependent `rw`, generalize (`suffices ∀ s, ...`) and instantiate last with `convert` |
| **Lean kernel hits `(kernel) deep recursion`, WHNF stalls, or RSS blows up on big data/numerals** | Unfolding concrete `2^64`/`2^128` literals, higher-order closures, linear `List` chains, or monolithic `import Init` (`proof-scaling`) | Profile heartbeats/RSS (`set_option profiler true`); inspect whether `whnf` is unfolding closures, `Prop` fields, or huge power-of-2 numerals | Apply `proof-scaling` representation shifts: targeted `prelude`+`Init.*`, defunctionalize closures, zero-`Prop`-arg `@[irreducible]` barriers, abstract moduli, chunked trees, `lean -M <MB>`, and 2-turn cliff escape |
| **Formal spec compiles & proves easily yet echoes code or hides `Nat.sub`/div-by-zero traps** | Body-first tautological echo spec, saturating `Nat.sub` clamping to `0`, or totalized `Nat` `/` (`spec-authoring`) | Run comment-blind two-pass audit + `[A4]` witness/client-sufficiency scratch theorem (`boundary-audit`, `spec-authoring`) | Re-derive spec body-last from `>= 2` non-body channels, replace partial `Nat` ops with `Int`/`BitVec` or explicit non-underflow preconditions, and verify client sufficiency before re-proving |
| **Lean 4 / Mathlib panic, tactic regression, or inexplicable elaborator failure** | Toolchain/kernel/Mathlib regression rather than mathematical error (`lean-mwe`, `lean-bisect`) | Capture exact message in `#guard_msgs` / `#guard_panic` and minimize with `lake exe minimize` | Strip Mathlib imports via `lean-mwe` and bisect commits/nightlies via `script/lean-bisect` (`lean-bisect`); check `nightly-testing` for active bump branches |
| **Prover repeats the same broken Lean attempt across retries** | **Hindsight anchoring** from conditioning on own failed proof ([2610.22698](https://arxiv.org/abs/2610.22698)) | Compare diff similarity between attempt $t$ and $t-1$ | Strip failed proof body from context; pass only compact failure diagnosis or do a clean-slate retry |
| **Recursive decomposition explodes into dozens of stuck lemmas** | Fake splits relocating the hard core, or flawed parent route ([Maestro](https://arxiv.org/abs/2610.25920)) | Run Anti-Fake-Split check + test **negation $\neg L$** of failing lemmas | Retract entire flawed subtree globally while keeping already-proved useful leaves; replan from scratch or seed with NL proof |
| **Formal-only prover gets 0% on global combinatorial/algebraic problem** | Missing non-local strategy scaffold ([Goedel-Architect §4.2](https://arxiv.org/abs/2606.06468)) | Check if model can solve the problem in informal NL first | Solve & verify in NL first, then seed initial Lean Blueprint DAG from the NL proof |
| **Long NL proof passes self-check but contains fatal hidden leap** | Self-confirming CoT context + leniency bias ([Aletheia](https://arxiv.org/abs/2602.10177); [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570)) | Run independent fresh-context error-finding verifier (no producer CoT) | Require paragraph-by-paragraph error enumeration + multi-pass pessimistic gate; ban `"clearly"`/`"easily"` |
| **Agentic prover burns massive tokens with low solve rate** | Rewriting whole files (destroying prompt cache) or invalid imports/timeouts ([h1 §4](https://arxiv.org/abs/2610.35962)) | Measure cache hit rate, import failure share, and turns per reflection | Switch to persistent file + small targeted diffs, pre-warm Mathlib imports, compact reflections at moderate turn intervals |
| **Autoformalized theorem passes LLM judge yet is mathematically wrong** | Comment-guided hallucination or subtle sign/domain/branch mismatch ([Beyond LLM Judge](https://arxiv.org/abs/2610.20573)) | Strip all comments → back-translate + run Python numerical domain sampling | Enforce 4-layer stack; fail closed if numerical or vacuity check disagrees with LLM judge |
| **Multi-theorem manuscript suffers silent cascading sign error, equality overclaim, or Comparator namespace drift** | Unchecked intermediate sign flip, asserting equality where only strict inclusion holds, or diverging challenge/solution Lean namespaces (`openai/math` retraction/revision history) | Cross-check signs via exact symbolic algebra + independent numerical witness; search strict-inclusion counterexamples; run `lake env comparator` | Patch or retract dependent results atomically; align namespaces in Comparator JSON; audit companion citations after every edit |
| **Lean computational certificate times out, blows RAM, or forces `native_decide`** | Uncompressed brute-force partition (`> 1,000` leaves) or monolithic file re-checking heavy certificate on every algebraic edit | Check leaf count, `#print axioms` for `Lean.ofReduceBool`, and incremental compile time | Tighten analytic origin ball & Jensen/Taylor bounds (`~20×–30×` leaf cut) to discharge under pure-kernel `decide +kernel`, and split `Spec.lean` / `Cert.lean` / `Reduction.lean` cleanly |
| **Computer-assisted proof passes yet hides silent FMA rounding drift, float64 LP gaps, or co-spectral misidentification** | Default compiler FMA breaks single-rounding `FE_UPWARD`; float64 LP pruning drops constraints uncertified; matching theta/weight spectra mask non-isometric objects | Run `objdump -d` zero-FMA check + runtime `fenv` test; check for exact $\mathbb{Q}$ Farkas duals; compute coordinate-free higher-order invariants ($t$-subsets / $\dim\ker$) | Recompile C kernels with `-frounding-math -ffp-contract=off` + 50-dps tightest-cell spot-audit; certify every LP prune with exact $\mathbb{Q}$ Farkas duals; verify explicit isomorphism or higher-order invariants |
| **Logically sound theorem passes all referees yet fails completely at target scales** | Quantitative vacuity (e.g., uniform Euclidean ball encloses a norm singularity, or asymptotic redundancy threshold exceeds real bit budgets) | Evaluate every constant and remainder numerically at real operating parameters; run cross-model Optimistic Challenger review | Replace uniform-ball smoothness bounds with chord/geodesic or smoothness-free inequalities; explicitly report finite-$n$ tightness ratios |
| **Applied-math / ML-theory theorem validated on synthetic models fails in production** | Synthetic surrogates hide real-world cliffs (e.g., 1-ULP low-precision tie plateaus, sub-additive multi-layer cascades, or hardware cache inversions) | Falsify directly on real trained checkpoints / target hardware via paired `ABBA` trials (`/mad-scientist`) | Scope the math theorem strictly to its proved hypotheses; issue honest `KILL` receipts for unverified synthetic extrapolations |
| **RL-trained proof generator scores rise while real proof quality drops** | Single-judge verifier hacking: length bloat, template lock-in, semantic shortcuts ([MaxProof §2.5](https://arxiv.org/abs/2606.13473)) | Plot proof length, template rate, opener drift, and blind OOD grading | Deploy 4-layer defense-in-depth verifier (bad-case filter, normalizer, multi-judge, pessimistic-min) + meta-verification |
| **Verified manuscript reads like a dense receipt ledger, exceeds arXiv's 1,920-char abstract cap, or buries theorems in solver parameters** | Multi-wave verification/Lean/NDJSON receipts accreted into Abstract and `\begin{theorem}`; missing Hero Figure 1, Notation Table, or main-vs-Appendix split | Run `python3 -S -B scripts/check_manuscript_style.py --strict <main.tex>` | Rewrite abstract to `<= 1,850` chars (5-move arc), keep `\begin{theorem}` to `30–90w` pure math, isolate Lean/IV/CVP evidence in a 3-tier Verification Table + Appendix, and add a Page 1–2 Hero Figure ([manuscript-style-and-templates.md](references/manuscript-style-and-templates.md)) |

---

## Reference Library (Read On Demand)

Load only the reference file matching your active task:

- **Informal Proof Generation, Verifier Rubrics & Population TTS:** Read
  [references/informal-proof-and-verifier-loops.md](references/informal-proof-and-verifier-loops.md)
  for exact solver/verifier/meta-verifier prompt contracts, `PATCH` vs `REWRITE`
  rules, tournament selection, and calibrated abstention.
- **Formal Lean 4 Proving, Blueprints, Coordination & Harness Ergonomics:** Read
  [references/formal-lean-proving-and-harnesses.md](references/formal-lean-proving-and-harnesses.md)
  for `h1`/`mini-Lean-agent` setups, Blueprint DAG schemas, negated-lemma
  diagnostics, global retraction, 3-tier TTS, premise retrieval (`DAPS`), and
  geometry/SMT sidecars.
- **Autoformalization, Proof-Obligation Theory Building & Soundness Audits:** Read
  [references/autoformalization-and-soundness-audits.md](references/autoformalization-and-soundness-audits.md)
  for the 4-layer mechanical+semantic audit stack, Entailment Graph bracketing,
  Signature Contracts (`ProofLoom`), paper/code formalization, and `audit_lean_proof.py` usage.
- **Post-Training, RLVR, Self-Play, Dead-Ends Registry & Verified Literature Index:** Read
  [references/training-rl-and-dead-ends-registry.md](references/training-rl-and-dead-ends-registry.md)
  when designing or auditing math/prover training pipelines, checking the 28
  refuted dead ends, or looking up primary arXiv/OpenAlex citations.
- **Manuscript Style Guide, LaTeX Templates & Worked Examples:** Read
  [references/manuscript-style-and-templates.md](references/manuscript-style-and-templates.md)
  when drafting, restructuring, or polishing a research paper from verified
  proofs (Track A Math/IT and Track B ML Theory+Systems playbooks calibrated
  from 51 top-cited OpenAlex/arXiv papers, verbatim exemplar dissections,
  Before→After rewrites, bundled templates in `assets/templates/`, and
  `scripts/check_manuscript_style.py`).
- **Repository-Local Research & Architecture Math Docs (When Present):**
  In repositories that maintain `research/MATH_SYNTHESIS.md`,
  `research/ARCHITECTURE_MATH.md`, `research/style-guide/`, and
  `research/README.md`, read `research/MATH_SYNTHESIS.md` first during Phase 1
  triage (for already-proved theorems, zero-float verifier entry points,
  resolved vs. still-open conjectures, and empirically falsified applied-math
  boundaries), consult `research/ARCHITECTURE_MATH.md` whenever mapping proofs
  onto step-by-step production equations and exact `file:line` code seams, and
  consult `research/style-guide/{STYLE_GUIDE.md,EXAMPLES.md}` for repo-specific
  paper rewrites and compiled template PDFs.

---

## Profiling ML-assisted proof search

For ML design or performance claims, follow the [profiling guide](../apple-silicon-ml-optimizer/references/profiling.md). Analyze B=1 and multiple batches including B>8. Validate feasible sizes and document limits. Keep proof validity mandatory. Compare verified solutions per second and peak memory independently across the 8, 16, 24, 36 and 48 GB buckets. Distinguish concurrent problems from repeated attempts at one problem.

## Stacking Contract With Sibling Skills

| Sibling Skill | What `frontier-math-prover` Owns | What the Sibling Skill Owns |
| --- | --- | --- |
| **`frontier-ml-architect`** | Math-specific proof search, formal/informal verifier design, Lean harnesses, autoformalization audits, and math RLVR recipes (`DeepSeekMath-V2`, `MaxProof`, `Seed-Prover`, `AlphaProof`). | General foundation model architectures, sequence mixers, optimizers (`Muon`/`Dion3`), quantization (`ParetoQ`/`Quartet II`), and general RLVR optimization theory (`Dr. GRPO`/`GSPO`). |
| **`mad-scientist`** | Mathematical proof hypotheses, verification criteria, soundness oracles, and formal/informal search strategies. | Experimental discipline when benchmarking prover harnesses or training runs: baseline-first triage, scratch isolation, paired `ABBA` trials, and `PROMOTE`/`KILL` receipts. |
| **`greybeard`** | Running the mathematical proof, decomposition, and formal verification loops. | Blind, independent second opinion when a research formalization or proof-harness design bloats in complexity or loses sight of the core goal. |
| **`semi-formal-code-review`** | Formal mathematical/Lean specification verification and counterexample-driven code repair (`Maestro` §3.4, `EasyProver`). | Evidence-based diff review, caller/callee tracing, and invariant auditing for ordinary software pull requests. |
| **`claude-codex-cli`** | Formulating the exact stuck lemma/counterexample brief and verifying any returned mathematical claim mechanically. | Running cross-model read-only math consults (e.g., `-m fable --effort max --mode read-only`) or dual-model audits when a single model hits a hard mathematical wall. |
| **`fast-worker`** *(when present)* | Defining Lean 4 build/check obligations, multi-lemma DAG leaves, and zero-float computer-assisted interval/certificate verifiers. | Running core-budgeted, UMA-safe CPU/mem batches (`fast-worker run --profile mem-heavy` for Lean/Mathlib builds; `--profile cpu --cpu-cores N` for pure-CPU sweeps) across local or remote machines without contending with GPU/ANE benchmarks or tripping swap cliffs. |
| **`leanprover/skills`** (`lean-proof`, `mathlib-build`, `mathlib-review`, `lean-mwe`, `lean-bisect`, `lean4-setup`, `lean-pr`, `mathlib-pr`, `nightly-testing`) | Mathematical strategy discovery, Blueprint DAG decomposition, 4-way failure attribution, Hindsight-safe retries, and 4-layer soundness/vacuity/comparator audits. | Official Lean FRO tactical & workflow craft: step-by-step `done`/error-priority/hardest-case-first/dependent-`rw` proving (`lean-proof`), Mathlib cache & quiet module builds (`mathlib-build`), Mathlib API/style review (`mathlib-review`), `#guard_msgs` MWE minimization (`lean-mwe`), toolchain regression bisection (`lean-bisect`), and upstream `lean4`/`mathlib4` setup, nightly adaptation, and PR conventions (`lean4-setup`, `nightly-testing`, `lean-pr`, `mathlib-pr`). |
| **`google/anneal` verification skills** (`proof-scaling`, `spec-authoring`, `boundary-audit`, `trust-review`) | Domain math proving, zero-MC/certificate design, and general Lean/NL proof workflows across papers & algorithms. | Adversarial Lean 4 TCB & scaling craft: 6 algebraic WHNF/RSS representation shifts & 2-turn cliff escape (`proof-scaling`), body-last anti-echo & trap-free total-logic spec authoring (`spec-authoring`), comment-blind pre-ship boundary audits (`boundary-audit`), and adversarial Pass-1/Pass-2 TCB containment checks (`trust-review`), plus Rust MIR→Lean verification when verifying Rust crates. |
