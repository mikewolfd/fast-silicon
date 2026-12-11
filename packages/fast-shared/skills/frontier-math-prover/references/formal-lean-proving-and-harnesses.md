# Formal Lean 4 Proving, Blueprints, Coordination & Harnesses

## Table of Contents
1. [Paradigm Evolution: Step-Level vs. Whole-Proof vs. Agentic Loops](#1-paradigm-evolution-step-level-vs-whole-proof-vs-agentic-loops)
2. [Tier 1: The Minimal Persistent Loop (`h1` / `mini-Lean-agent`)](#2-tier-1-the-minimal-persistent-loop-h1--mini-lean-agent)
3. [Tier 2: Blueprint DAGs & Isolated Parallel Proving (`Goedel-Architect` / `MerLean-Prover` / `EasyProver`)](#3-tier-2-blueprint-dags--isolated-parallel-proving-goedel-architect--merlean-prover--easyprover)
4. [Tier 3: Global Coordination, Negated-Lemma Diagnostics & Retraction (`Maestro`)](#4-tier-3-global-coordination-negated-lemma-diagnostics--retraction-maestro)
5. [Hindsight Anchoring Rules: When to Repair vs. Clean-Slate Retry](#5-hindsight-anchoring-rules-when-to-repair-vs-clean-slate-retry)
6. [3-Tier Test-Time Scaling, Conjecture Pools & Cost-Aware Routing](#6-3-tier-test-time-scaling-conjecture-pools--cost-aware-routing)
7. [Premise Selection, Context Engineering & Specialized Sidecars](#7-premise-selection-context-engineering--specialized-sidecars)
8. [Official `leanprover/skills` Companion Routing & Tactical Playbook](#8-official-leanproverskills-companion-routing--tactical-playbook)
9. [Lean 4 Proof Scaling & WHNF Cliff Escape (Adopted From `google/anneal`)](#9-lean-4-proof-scaling--whnf-cliff-escape-adopted-from-googleanneal)

---

## 1. Paradigm Evolution: Step-Level vs. Whole-Proof vs. Agentic Loops

Modern Lean 4 proving spans four regimes (cf. [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260); [Tao et al. Survey](https://arxiv.org/abs/2607.07779)):

| Paradigm | Representative Systems | Strength | Failure Mode |
| --- | --- | --- | --- |
| **Step-level search (MCTS/MCGS/BFS)** | [AlphaProof](https://doi.org/10.1038/s41586-025-09833-y), [Aristotle](https://arxiv.org/abs/2510.01346), [BFS-Prover](https://arxiv.org/abs/2502.03438) | Dense per-tactic state feedback; handles deep tactic chains cleanly (Aristotle merges equivalent states into a hypergraph via MCGS) | Too granular for global strategy; high search overhead without learned value/policy |
| **Whole-proof + subgoal CoT** | [DeepSeek-Prover-V2](https://arxiv.org/abs/2504.21801), [Kimina-Prover](https://arxiv.org/abs/2504.11354), [Goedel-Prover-V2](https://arxiv.org/abs/2508.03613), [Seed-Prover](https://arxiv.org/abs/2507.23726) | High-level mathematical planning in one long CoT; cheap batch verification | Sparse Lean interaction; fragile on long unfamiliar Mathlib APIs |
| **Minimal persistent agent loop** | [h1](https://arxiv.org/abs/2610.35962), [mini-Lean-agent](https://arxiv.org/abs/2610.17331) | Frontier generalist models + fast edit/compile/search loop; massive prompt-cache reuse; 670/672 PutnamBench, 90/100 FATE-X, 6/6 IMO 2026 | Long multi-lemma PhD/research proofs hit context pressure & constraint decay |
| **Coordinated blueprint / workspace agents** | [Goedel-Architect](https://arxiv.org/abs/2606.06468), [MerLean-Prover](https://arxiv.org/abs/2605.26959), [Maestro](https://arxiv.org/abs/2610.25920), [EasyProver](https://arxiv.org/abs/2610.38174), [HOA](https://arxiv.org/abs/2610.13632) | Externalized Blueprint DAG, isolated leaf contexts, failure attribution, global subtree retraction; 669–672/672 PutnamBench, 34/48 arXivLean, 12/12 Putnam 2025 | Overkill for short single-file goals; requires clean failure-attribution discipline |

---

## 2. Tier 1: The Minimal Persistent Loop (`h1` / `mini-Lean-agent`)

Always start here for single-theorem Lean 4 proving or local `sorry` completion before adding heavy multi-agent scaffolding. Empirical findings from [h1](https://arxiv.org/abs/2610.35962) and [mini-Lean-agent](https://arxiv.org/abs/2610.17331) prove **interface ergonomics beat complex workflows** at matched models:

### Six Non-Negotiable Interface Rules
1. **Persistent working file + targeted small edits:** Never ask the model to regenerate the whole `.lean` file after each error. In `h1`, targeted edits in a cached context solved 69/100 Putnam100 problems vs. 18/100 for whole-proof regeneration (`AxProverBase`) at half the cost, and spent 5× less than session-restarting loops (`Humanfia`) ([2610.35962 §4](https://arxiv.org/abs/2610.35962)).
2. **Pre-configured valid imports & scratchpad workflow:** Eliminate avoidable import errors by construction (`42.2%` of `AxProverBase` compilation failures were invalid imports). Keep `import Mathlib` (or the repo's pinned imports) valid up front; test risky tactic sequences in a temporary scratch file or Lean REPL before editing the main file.
3. **Fast, accurate Mathlib lookup:** Give the prover at least one fast lookup mechanism (`rg` over `.lake/packages/mathlib`, `Loogle`, `LeanExplore`, or `#check`/`exact?`/`apply?`). Without library lookup + fragment checking, `h1` dropped from 69 → 49 on Putnam100 and 63 → 49 on FATE-X; any one lookup/REPL tool recovers most of the gain ([2610.35962 §4](https://arxiv.org/abs/2610.35962)).
4. **Immediate compiler + open-goal feedback (`lean-proof` + `mathlib-build`):** Pre-warm Mathlib oleans (`lake exe cache get`, or `cache get!` if corrupt) and compile targeted modules quietly (`lake build <Module> -q --log-level=info` or `lake env lean <file>`). Advance **one tactic step at a time** using `done` on active goals (and `by sorry` on deferred branches), resolve errors strictly in priority order (**syntax → type → tactic error on the lower line → `"unsolved goals"` on `by`/`=>` → linter warnings**), crack the **hardest theorem/branch first** before filling trivial cases, and restore the file cleanly if Lean times out.
5. **Moderate-interval reflection compaction (context hygiene):** Keep context alive across turns to harvest ~10× prompt-cache savings, then reset context before drift sets in (moderate turn window $T$, not every turn and not unbounded). Carry over ONLY:
   - The current compiling working file (with verified sub-lemmas intact),
   - A compact reflection summary: **(a) verified progress, (b) concrete failed approaches & why they failed, (c) confirmed Mathlib lemma names & signatures** ([2610.35962 §2.2 & §4](https://arxiv.org/abs/2610.35962)).
6. **The loop — not the model — decides when to stop:** Never accept the prover's claim of completion. Run an independent external validator (`Comparator`, `SafeVerify`, or `scripts/audit_lean_proof.py`) on every candidate; if rejected, continue iterating with the validator feedback and explicitly deflect premature surrender on hard/open problems.

---

## 3. Tier 2: Blueprint DAGs & Isolated Parallel Proving (`Goedel-Architect` / `MerLean-Prover` / `EasyProver`)

Escalate to Tier 2 when a proof needs $> 3$ non-trivial helper lemmas, spans multiple files, or stalls from context/constraint pressure ([2605.26959 §1](https://arxiv.org/abs/2605.26959)).

### Externalized Blueprint DAG Schema
Keep global state *outside* the prover's prompt inside a single topologically sorted proof plan (e.g., `BLUEPRINT.md` or a Lean file with `LeanArchitect` / explicit `lemma` nodes):

```text
Node ID | Kind (def/lemma/theorem) | Informal Role | Declared Parents | Status
--------+--------------------------+---------------+------------------+--------
L1      | def                      | ...           | []               | PROVED
L2      | lemma                    | ...           | [L1]             | OPEN (sorry)
L3      | lemma                    | ...           | [L1]             | NEGATED (false!)
Target  | theorem (ANCHOR FROZEN)  | ...           | [L2, L3]         | OPEN (sorry)
```

### Execution Rules
1. **Seed the initial blueprint from a verified NL proof on hard problems:** On problems with non-local structure (cyclic sums, parity/divisibility chains, tile counting, IMO/Putnam P3–P6), formal-only runs repeatedly get 0% while seeding the initial blueprint from a strong natural-language proof unlocks convergence ([2606.06468 §4.2](https://arxiv.org/abs/2606.06468)).
2. **Verify blueprint well-formedness first:** Before proving any leaf, compile the skeleton file with `sorry` bodies so every definition parses, every lemma is well-typed, the DAG is acyclic, every node is reachable from the anchored target, and the target theorem's top-level signature matches the frozen spec byte-for-byte.
3. **Strict role separation (`MerLean-Prover` pattern, [2605.26959 §2](https://arxiv.org/abs/2605.26959)):**
   - **Planning role:** Only edits the Blueprint DAG / plan diffs.
   - **Lean worker role:** Receives **only one open node + its declared parent signatures** in an **isolated context** (`EasyProver` §3.1, `Goedel-Architect` §2.2). Closes the node or returns a structured Forfeit Diagnosis.
   - **Read-only Check role:** Independent binary gates answering one question each: *(1) Mathematically sound as stated? (2) Should this stuck node be split? (3) Does the clean build faithfully preserve the anchored target?*
4. **Preserve green nodes across revisions:** When revising the blueprint after a failed node, reuse all already-proved (`PROVED`) nodes whose signatures and dependencies did not change; invalidate only downstream dependents of modified nodes ([2606.06468 Fig. 1](https://arxiv.org/abs/2606.06468); [2605.26959 §2](https://arxiv.org/abs/2605.26959)).

---

## 4. Tier 3: Global Coordination, Negated-Lemma Diagnostics & Retraction (`Maestro`)

Naive divide-and-conquer only ever *adds* child lemmas to failing nodes, trapping provers inside dead-end subtrees. Adopt `Maestro` ([2610.25920 §3](https://arxiv.org/abs/2610.25920)) and `Goedel-Architect` ([2606.06468 §4.3–4.4](https://arxiv.org/abs/2606.06468)) global coordination:

### Mechanism A: Negated Sub-Lemma Diagnostics (`Goedel-Architect` §4.3)
When a sub-lemma $L$ resists proof and looks suspicious (missing hypothesis, wrong boundary, sign error), **explicitly attempt to prove its negation $\neg L$ in Lean** (or exhibit a concrete counterexample via `#eval`/Python).
- In `Goedel-Architect`, formal sub-lemma negations triggered on **292 of 672 PutnamBench problems** (1–4 per problem), converting silent dead ends into localized, machine-checked blueprint repairs!
- Record a 3-part reflection: *(a) diagnosis, (b) verified counterexample killing $L$, (c) exact hypothesis/statement repair*.

### Mechanism B: Structured Forfeits (`Goedel-Architect` §4.4)
When a worker exhausts its local budget without proving or disproving $L$, never return bare `"FAILED"`. Require a 3-part **Forfeit Post-Mortem**:
1. **Classification:** `statement_wrong` (suspect false, could not formally disprove) vs. `proof_too_hard` (believe sound, too monolithic for one shot) vs. `global_plan_flaw` (barrier comes from upstream decomposition).
2. **Forensics:** Exact strategies tried, exact goal state where proof stalled, and missing Mathlib/domain bridge.
3. **Actionable Proposal:** For `proof_too_hard`, propose 2–4 named helper lemmas such that each helper is routine from parents and $L$ becomes routine from helpers.

### Mechanism C: Anti-Fake-Split Plan Judge (`Maestro` §3.1)
Before accepting any lemma decomposition, judge the plan on one question: **does it actually divide the mathematical difficulty?**
- Reject plans where trivial side lemmas surround one child lemma that merely restates the hard core of the parent.
- If 2+ independent decomposition attempts recreate the same hard core, escalate to the global coordinator—the obstruction lies *above* this node.

### Mechanism D: Global Subtree Retraction & Free-Form Exploration (`Maestro` §3.2)
A global coordinator owns the live workspace and may **delete and rewrite entire subtrees in one atomic edit**:
- Drop false/obsolete parent lemmas while salvaging already-proved useful children.
- Hoist a missing fact needed by multiple failing siblings into a single shared lemma.
- When existing diagnoses yield no clear repair, dispatch a **Free-Form Explorer** (read-only over the workspace) to devise a completely different proof route without being forced to follow the current blueprint.
- For **verified code synthesis** (`Maestro` §3.4), if provers produce a checked counterexample to a specification theorem about an implementation, route the counterexample directly back to the **Implementer** to fix the code instead of trying to prove a false spec.

---

## 5. Hindsight Anchoring Rules: When to Repair vs. Clean-Slate Retry

Controlled experiments in [Repair, Retry, and the Cost of Hindsight (2610.22698)](https://arxiv.org/abs/2610.22698) revealed two opposing forces in prompt-based Lean self-repair:
- **Failed-proof exposure hurts:** Showing a model its own failed proof sharply increases predecessor copying and reduces solve rate (on `DeepSeek-Prover-V2-7B`, sequential code+error history trailed memoryless retry by **-50.7 pp** at $k=64$ and **-73.5 pp** at equal token budget; on `Qwen3.6-27B`, code-only dropped pass@4 from 45 → 18/167).
- **Diagnostics mainly recover syntax/API errors:** Pairing the exact compiler diagnostic with the failed proof recovered Qwen's loss primarily on obsolete syntax / unknown-identifier errors (+34.0 pp on Lean 3→4 mismatches), *without* beating clean-slate resampling on conceptual proof failures at equal tokens.

### Operational Decision Rule
- **Keep failed code + compiler diagnostic in context ONLY when:**
  - The error is a localized syntax, import, unknown-identifier, type-coercion, or tactic-argument error inside a largely working proof (e.g., `unknown identifier`, `type mismatch`, `failed to synthesize instance`), OR
  - You are making incremental small-step edits inside an active persistent workspace (`h1`).
- **Wipe failed proof code from context and retry clean (or from compact text reflection) when:**
  - 2–3 diagnostic repair attempts fail to advance the proof state, OR
  - The error is `unsolved goals` / `linarith failed` / `omega failed` / `tactic timeout` indicating a weak or wrong proof strategy, OR
  - Running a specialized whole-proof prover model (`DeepSeek-Prover`, `Goedel-Prover`) in sampling loops.

---

## 6. 3-Tier Test-Time Scaling, Conjecture Pools & Cost-Aware Routing

### Seed-Prover 3-Tier Escalation ([2507.23726 §2.2.4](https://arxiv.org/abs/2507.23726))
Allocate compute progressively instead of running heavy search on every problem:
1. **Light Tier:** Persistent single-file edit/verify loop or iterative whole-proof refinement + self-summarization (solves most standard & routine competition theorems cleanly).
2. **Medium Tier (Inner/Outer Lemma Refinement):** Outer loop maintains the main theorem sketch; whenever a generated helper lemma fails, spawn an **inner loop** dedicated solely to that lemma; inject proved lemmas back into the outer context.
3. **Heavy Tier (Bottom-Up Conjecture Pool):** When top-down sketches fail completely, switch to broad exploration:
   - Prompt a **Proposer** to generate 10–50+ diverse candidate properties of the problem objects (e.g., for functional equations: injectivity, surjectivity, monotonicity, fixed points, $f(0)$, involution, periodicity) *without* trying to solve the full theorem at once.
   - Run Light proving across the conjecture pool in parallel; promote proved non-trivial lemmas into a ranked **Lemma Pool** (ranked by proof difficulty/non-triviality).
   - Feed top proved lemmas back into Medium proving or a second round of conjecturing to bridge to the main theorem.

### Dynamic Continue-vs.-Restart Control Plane ([2606.04883](https://arxiv.org/abs/2606.04883); [2610.05322](https://arxiv.org/abs/2610.05322))
Avoid fixed-step budgets that burn tokens on dead breakdowns:
- Track trajectory health: remaining `sorry` count, whether tactic errors shrink or oscillate, and whether compiler errors shift from strategy/type barriers to routine syntax.
- **Discovery vs. Execution gate (`2610.05322`):** If short-budget attempts consistently stall before reaching a coherent proof skeleton, spend budget on **restarting / diversifying discovery** (new NL strategy or conjecture pool). If the strategy is clear and execution is progressing monotonically, **persist** rather than restarting ([h1 §3.3](https://arxiv.org/abs/2610.35962)).

---

## 7. Premise Selection, Context Engineering & Specialized Sidecars

1. **Dependency-Aware Premise Retrieval (`DAPS` [2610.41536](https://arxiv.org/abs/2610.41536); `LeanContext` [2611.08277](https://arxiv.org/abs/2611.08277)):**
   - Standard semantic/embedding search over Mathlib skews heavily toward high-frequency foundational lemmas and misses rare domain-specific theorems.
   - Prioritize **explicit local file declarations** (`Mathematical Context` — preceding `def`/`lemma`/`structure` statements in the same project/blueprint) and **dependency-graph neighbors** (searching what imports/uses the exact target definitions via `rg` or `Loogle` type-signature queries).
   - Always audit final prompts for omitted target-referenced declarations (`LeanContext` showed prioritizing directly referenced declarations consistently boosts pass rate without changing weights).
2. **Reusable Project Lemma Wiki (`HOA` [2610.13632 §3.3](https://arxiv.org/abs/2610.13632); `ProofLoom` `SOptLib` [2609.34960 §4](https://arxiv.org/abs/2609.34960)):**
   - After closing a hard theorem, extract reusable intermediate lemmas with `(declaration name, exact Lean signature, required imports, 1-line mathematical meaning)` into a project wiki for future proofs.
3. **Domain-Specific Symbolic Sidecars (when Lean tactics hit a wall):**
   - **Euclidean Geometry:** Pure Lean synthetic geometry is verbose. Use dedicated neuro-symbolic forward-chaining engines (AlphaGeometry / [Seed-Geometry](https://arxiv.org/abs/2507.23726 §2.1) with composite actions like isogonal conjugate & similitude centers, or `GeoIR` → Mathlib via [MechGeo](https://arxiv.org/abs/2608.02295)), or coordinate/complex-number bash verified in Lean.
   - **Finite/Decidable/SMT Obligations:** Use an executable SMT-LIB + Z3 scratchpad to test satisfiability, find counterexamples, or check linear/bitvector/algebraic invariants ([Sequent-Prover](https://arxiv.org/abs/2610.15258)), then translate verified witnesses/certificates back into Lean (`omega`, `linarith`, `bv_decide`, `decide`).
   - **High-Throughput Verification Infrastructure:** For large-scale search or RL, isolate Lean execution behind pooled persistent workers with timeouts & memory caps ([Kimina Lean Server](https://arxiv.org/abs/2504.21230); [EasyProver InfiniLean](https://arxiv.org/abs/2610.38174); [Isabelle Pool Server](https://arxiv.org/abs/2611.24788)).
4. **Pure-Kernel Certificate Discharge & 3-Module Spec-Preserving Split:**
   - Never rely on `native_decide` (`Lean.ofReduceBool`) to discharge finite verification trees for publication-grade theorems. Instead, compress the certificate mathematically before writing Lean (tighten the analytic origin-ball radius via higher-order Taylor/design identities and replace coarse piecewise bounds with Jensen-tangent/Loewner sandwiches — cutting tree size `~20×–30×`, e.g., `5,510 -> 180` leaves) so pure-kernel `decide +kernel` closes within minutes and `< 6 GiB` RSS using strictly `[propext, Classical.choice, Quot.sound]`.
   - Split large formalizations into three clean modules: (1) a frozen `Spec.lean` (statement & core definitions, never edited during proof work), (2) a heavy `Cert.lean` (compiled once to discharge finite arithmetic/matrix leaves), and (3) an additive `Reduction.lean` (constructive nearest-point / finite symmetry-orbit maximization / exact rational barycentric reduction into the fundamental domain). Keeping algebraic reduction out of `Cert.lean` cuts edit-compile turnaround from `~8 min` to `15–35 s`.

---

## 8. Official `leanprover/skills` Companion Routing & Tactical Playbook

When the official [`leanprover/skills`](https://github.com/leanprover/skills) suite is installed alongside `frontier-math-prover`, compose the skills rather than duplicating upstream conventions:

| Companion Skill | Trigger / Use Case | Operational Rules Applied |
| --- | --- | --- |
| **`lean-proof`** | Active Lean 4 tactic writing & debugging (Phase 3) | One tactic step at a time (`done` for open active goals, `by sorry` for deferred cases); fix strictly in **Syntax → Type → Tactic/Unsolved goals → Linter** order (fix tactic errors on lower lines before `"unsolved goals"` on `by`/`=>`); prove the target theorem and hardest `match` branch first; resolve dependent-type `motive is not type correct` rewrites by generalizing first (`suffices ∀ s, ... by convert this ?_ <;> exact h`); simplify redundant `rw`/steps immediately once green. |
| **`mathlib-build`** | Building Mathlib or Mathlib-dependent projects (Phase 3) | Run `lake exe cache get` (or `lake exe cache get!` if corrupted) first; compile only touched modules quietly (`lake build <Module> -q --log-level=info`); run `lake exe runLinter` for thorough local validation. |
| **`mathlib-review`** | Polishing reusable Lean libraries or reviewing Mathlib PRs (Phase 5–6) | Ship `@[simp]`/`@[ext]` lemmas with new `def`s; guard against instance diamonds; prefer `FunLike`/`SetLike` and `s.Nonempty` / `hne : x ≠ ⊥` (hypotheses) / `hlt : ⊥ < x` (conclusions); do **not** squeeze terminal `simp` unless profiling shows a bottleneck; treat `erw` or `rfl` after `simp`/`rw` as missing API; split files `> ~1,000` lines. |
| **`lean-mwe`** | Suspected Lean 4 / Mathlib elaborator, tactic, or kernel bug (Phase 4) | Capture exact output in `#guard_msgs` / `#guard_panic`, confirm `lake env lean` passes the guard, and minimize via `lake exe minimize <File.lean>` (with `--resume`, never `--no-import-inlining`) using `mathlib-minimizer` or `lean-minimizer`. |
| **`lean-bisect`** | Pinpointing which Lean 4 commit or nightly broke behavior (Phase 4) | Start from a Mathlib-free MWE (`lean-mwe`) and run `script/lean-bisect <test.lean> [range]` (`--timeout`, `--nightly-only`, `--ignore-messages`) after verifying endpoint divergence. |
| **`lean4-setup`** | Building/testing a local `leanprover/lean4` compiler clone | `cmake --preset release && make -j -C build/release`; link `stage1`/`stage0` via `elan toolchain link`; write new tests in `tests/lean/run/` with `#guard_msgs` and verify via `./test_single.sh`. |
| **`nightly-testing`** | Toolchain bumps & nightly CI breakage | Track `leanprover-community/mathlib4-nightly-testing` (`nightly-testing`, `nightly-with-mathlib`, `bump/v4.X.Y`, `lean-pr-testing-NNNN`) and official branch/tag conventions. |
| **`lean-pr`** / **`mathlib-pr`** | Upstreaming to `leanprover/lean4` or `leanprover-community/mathlib4` | Follow repo-specific commit prefixes (`<type>: <subject>`), `"This PR ..."` release-note lead, `changelog-*` / `t-*` / `easy` labels, `module`+`prelude` rules (`lean4` `src/`), and queueboard/Bors merge workflow. |

---

## 9. Lean 4 Proof Scaling & WHNF Cliff Escape (Adopted From `google/anneal`)

When installed alongside `frontier-math-prover`, compose the four Lean verification skills from [`google/anneal`](https://github.com/google/anneal) (`proof-scaling`, `spec-authoring`, `boundary-audit`, `trust-review`) for large pure-`Init` proofs and adversarial TCB audits:

### Six Algebraic Representation Shifts (`proof-scaling`)
Reach for these structural shifts whenever `whnf` stalls, RSS spikes, or Lean's C++ kernel triggers `(kernel) deep recursion detected`:
1. **Targeted `prelude` + `Init.*` imports (`~152 MiB` vs. `~473 MiB` RSS):** Avoid monolithic `import Init` in pure-computational kernel/certificate modules; import only the minimal `Init.*` modules actually needed.
2. **Defunctionalize closures & higher-order combinators:** Replace captured `fun` closures inside proof-carrying states with compact inductive tags + an explicit `eval` function so kernel unification never reduces massive lambda terms.
3. **Zero-`Prop`-arg `@[irreducible]` barriers + flat-tuple `casesOn`:** Hide large sub-expressions behind `@[irreducible]` wrappers taking data arguments only (no embedded `Prop` proof terms polluting data), and destructure flat product tuples with `casesOn` rather than chained `.1`/`.2` projections.
4. **Abstract-modulus `N` for big power-of-2 arithmetic:** Never unfold `Int.subNatNat (2^128) k` or concrete `2^64`/`2^128` literals inside kernel `whnf`; prove modular/signed identities parametrically over an abstract modulus and instantiate last.
5. **Logarithmic lookup, chunked lists & eager spine forcing:** Replace linear `List` indexing / deeply nested updates with balanced path trees or fixed-size chunks, and force list/tree spine shapes before `rw`/`simp` so `whnf` never unfolds deep payload terms prematurely.
6. **Pure-`Init` certificate dispatch:** Inside Mathlib-free pure-`Init` modules where `omega` or `bv_decide` is unavailable or slow, discharge multi-variable linear `Nat`/`Int` inequalities via compact Farkas cut-step certificates (`rfl` / `decide +kernel`) rather than sprawling tactic scripts.

### Memory Hygiene & 2-Turn Cliff Escape (`proof-scaling` Steps 1 & 5)
- Prefer interactive Lean 4 LSP queries (`lake serve`) for single-tactic checks over repeated cold `lake env lean` loops, and pass `lean -M <MB>` (or `fast-worker --profile mem-heavy --mem-gb <N>`) to enforce hard memory bounds (`0` swaps).
- **Tabu cliff rule:** If a proof stays stuck on the same goal across **2 focused turns** without shrinking the remaining goal (or crosses `> 15:1` proof-to-spec/code LOC), stop adding ad-hoc `simp` rules, roll back exploratory edits, isolate the smallest failing sub-lemma, and switch to a cleaner representation shift above.

### Companion Skill Routing (`google/anneal`)
| Installed Skill | When to Load |
| --- | --- |
| **`proof-scaling`** | Diagnosing Lean RSS, heartbeat timeouts, `(kernel) deep recursion`, WHNF stalls, or choosing `Model + DomainProof` vs. direct execution refinement. |
| **`spec-authoring`** | Writing or auditing frozen formal specs: body-last spec archaeology (`>= 2` non-body channels), anti-echo checks, trap-free total logic (banning unguarded `Nat.sub` / `/` / `%`), client-sufficiency scratch theorems, and `[A4]` pre-proof witness sanity. |
| **`boundary-audit`** | Independent pre-ship blind audit separating what the Lean kernel proved from what actually ships (build flags, FFI, caller contracts, untrusted comments/receipts, three-bucket triage). |
| **`trust-review`** | Adversarial Pass-1/Pass-2 TCB containment review against reward-hacking agents (`sorry`, `native_decide`, `decide!`, `@[implemented_by]`, `@[extern]`, `run_cmd`/`by_elab`/`initialize`, signature weakening, digest binding). |
