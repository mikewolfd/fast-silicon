# Autoformalization, Proof-Obligation Theory Building & Soundness Audits

## Table of Contents
1. [Why Compilation Is Not Correctness](#1-why-compilation-is-not-correctness)
2. [The 4-Layer Faithfulness & Anti-Cheating Audit Stack](#2-the-4-layer-faithfulness--anti-cheating-audit-stack)
3. [Bidirectional NL↔Lean Closed Loop (`Magenta` & `HOA`)](#3-bidirectional-nllean-closed-loop-magenta--hoa)
4. [Safe Autoformalization & Entailment-Graph Bracketing](#4-safe-autoformalization--entailment-graph-bracketing)
5. [Proof-Obligation-Driven Theory Construction & Signature Contracts (`ProofLoom`)](#5-proof-obligation-driven-theory-construction--signature-contracts-proofloom)
6. [Paper-Level & Software Verification Workflows](#6-paper-level--software-verification-workflows)
7. [Using `scripts/audit_lean_proof.py`](#7-using-scriptsaudit_lean_proofpy)

---

## 1. Why Compilation Is Not Correctness

Lean's kernel checks only that a formal term has the stated formal type under the axioms in scope. Across 2025–2026 audits ([Beyond LLM Judge](https://arxiv.org/abs/2610.20573); [LeanTrail](https://arxiv.org/abs/2610.35926); [AIProver](https://arxiv.org/abs/2610.05367); [ProofLoom](https://arxiv.org/abs/2609.34960)), compiling autoformalizations routinely fail silently in five ways:

1. **Transitive `sorryAx` or custom axioms:** The target theorem has no `sorry` in its body, but calls a helper lemma or project `axiom` that does.
2. **Statement drift / weakening:** Hypotheses are silently strengthened (e.g., adding `h : x > 0` when the paper claims all $x \in \mathbb{R}$), conclusions are weakened, or domains/signs/branch cuts are altered.
3. **Vacuous proofs (`False` from hypotheses):** Contradictory hypotheses allow `exfalso` to prove *any* conclusion, passing both Lean compilation and LLM semantic review (documented in DLMF 7.13.5 Fresnel zeros in [2610.20573 §3.3](https://arxiv.org/abs/2610.20573)).
4. **Tautological / circular definitions:** Defining an object by the very property to be proved so `rfl` or `simp` trivially discharges the theorem.
5. **Auxiliary-only coverage:** Compiling many helper lemmas while the paper's central theorem remains unformalized or weakened ([LeanTrail](https://arxiv.org/abs/2610.35926)).

---

## 2. The 4-Layer Faithfulness & Anti-Cheating Audit Stack

Treat verification as a fail-closed stack where **each layer catches failures invisible to the others** ([2610.20573 §3](https://arxiv.org/abs/2610.20573); [2610.35926 §2](https://arxiv.org/abs/2610.35926); [2610.38174 §3.1](https://arxiv.org/abs/2610.38174)):

### Layer 1: Deterministic Kernel, Signature & Transitive Axiom Audit
- **Never expose proof-completeness certification to an LLM.** Run deterministic checks (`Comparator`, `SafeVerify`, or `scripts/audit_lean_proof.py`).
- **Default-deny pre-flight metaprogramming & compiler-override scan (`google/anneal` `THREAT_MODEL.md` / `trust-review`):** Before even trusting Lean's exit code, fail closed on any comment-stripped occurrence of `sorry`, `admit`, `sorryAx`, user `axiom`, `native_decide`, `decide!`, `Lean.ofReduceBool`, `Lean.trustCompiler`, `unsafe`, `._unsafe_rec`, `@[implemented_by]`, `@[extern]`, `run_cmd`, `by_elab`, `initialize`, `builtin_initialize`, or `include_str` (all enforced automatically by `scripts/audit_lean_proof.py`).
- Verify the target theorem signature matches the frozen specification verbatim.
- Run `#print axioms <TargetTheorem>` and verify that **only** Lean's standard foundations appear: `propext`, `Classical.choice`, `Quot.sound` (reject `sorryAx`, `Lean.ofReduceBool` / `native_decide`, `unsafe`, `implemented_by`, or any user `axiom`).
- Trace transitive dependencies across the project so no upstream helper depends on `sorryAx`.
- **Kernel-Level `leanprover/comparator` Challenge Packaging (Publication Gold Standard, adopted from `openai/math`):** When publishing Lean artifacts, freeze the exact target statement in a separate `ComparatorChallenges/<Name>.lean` file paired with a JSON manifest and run `lake env comparator ComparatorChallenges/<Name>.json` (requires `comparator`, `lean4export`, and `landrun` on `PATH`):
  ```json
  {
    "challenge_module": "ComparatorChallenges.TargetTheorem",
    "solution_module": "Project.Proof.TargetTheorem",
    "theorem_names": ["Project.target_theorem"],
    "definition_names": [],
    "permitted_axioms": ["propext", "Quot.sound", "Classical.choice"],
    "enable_nanoda": false
  }
  ```
  - **Namespace drift guard:** Ensure the fully qualified theorem & helper definition namespaces match identically between `challenge_module` and `solution_module` (namespace divergence was a recurring post-release fix in `openai/math`).
  - **Large-library Linux CI note:** Compiling large multi-theorem Lean/Mathlib repositories can hit Linux's `vm.max_map_count` limit; compile small module subsets at a time, or set `GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.arena_max=1` (or build Lean with `-DMMAP=OFF`).

### Layer 2: Mechanical Vacuity & Triviality Audit ([2610.20573 §3.3](https://arxiv.org/abs/2610.20573))
- **Trivial-tactic flag:** Flag any non-trivial claimed theorem closed immediately by `rfl` or bare `simp` (often signals a tautological definition).
- **Opaque-conclusion vacuity test:** Replace the theorem's conclusion with an opaque uninhabited proposition `opaque _AuditVacQ : Prop` while keeping all binders and hypotheses identical, and run Lean on the existing proof body (or attempt to prove `False` from the hypotheses with `aesop`/`omega`/`linarith`/`simp`).
  - If the proof still compiles (or `False` is provable from hypotheses), **reject immediately**: the theorem is vacuous due to contradictory hypotheses.

### Layer 3: Mechanical Numerical & Counterexample Audit ([2610.20573 §3.2](https://arxiv.org/abs/2610.20573); [2610.25920 §3.4](https://arxiv.org/abs/2610.25920))
- Before investing compute in proving a freshly autoformalized statement (or before certifying it), evaluate its mathematical content mechanically in Python (`mpmath` for special/analytic functions, exact `fractions`/`sympy` for algebra, exhaustive/property testing for discrete & code specs):
  - Bind each mathematical definition once to its computational counterpart.
  - Sample interior points, boundary values, edge cases ($0, \pm 1$, empty collections, degenerate parameters), and asymptotic ratios.
  - Any numerical residual failure **vetoes** an LLM semantic approval.
- *Limitation:* Numerical sampling alone cannot catch missing isolated pole exclusions or overly narrow domains—pair it with Layer 4.

### Layer 4: Comment-Stripped Back-Translation & Boundary Audit ([2610.20573 §3.1](https://arxiv.org/abs/2610.20573); [2610.35926 §2](https://arxiv.org/abs/2610.35926); `google/anneal` `boundary-audit` & `spec-authoring`)
- **Mask all comments & proof bodies (treat prose/receipts as untrusted data):** Run `audit_lean_proof.py --strip-comments` so the semantic reviewer sees ONLY exact Lean signatures and referenced local definitions—never comments, docstrings, producer CoT, or receipt summaries as trusted authority.
- **Anti-echo & trap-free spec check (`spec-authoring`):** Confirm the spec was authored body-last (not mirroring implementation AST branch-for-branch), check for unguarded saturating `Nat.sub` (`a - b = 0`) or totalized `Nat` `/` (`x / 0 = 0`) traps, and verify client sufficiency + `[A4]` concrete non-vacuous witnesses before certifying.
- **Two-step back-translation:**
  1. *Translator (fresh context):* Render the comment-stripped Lean code into plain English with explicit fields: `STATEMENT`, `VARIABLES` (with exact types/domains), `CONSTRAINTS` (all hypotheses), and `SYMBOLS` (exact meaning of every Mathlib/local constant used, catching e.g. `Nat` truncated subtraction `a - b` or `Int` division traps!).
  2. *Judge (fresh context):* Compare this plain-English rendering against the original NL statement and assign one of three relations ([LeanTrail](https://arxiv.org/abs/2610.35926)):
     - **`EQUIVALENT`:** Same substantive mathematical result (allowing valid representation change or direct instantiation).
     - **`PARTIAL`:** Material mismatch in hypotheses, domain, parameters, or conclusion.
     - **`NONE`:** Only an auxiliary ingredient or unrelated statement.

---

## 3. Bidirectional NL↔Lean Closed Loop (`Magenta` & `HOA`)

When solving a natural-language math problem with machine-checked certainty ([Magenta](https://arxiv.org/abs/2609.11319); [HOA](https://arxiv.org/abs/2610.13632)):

```text
NL Problem q
  └─► Reasoner R ──► (informal proof c, candidate answer a)
        └─► Formalizer F(q, a) ──► Lean theorem s asserting answer a
              └─► Lean Elaboration V_s(s) + Statement Judge J_s(q, a, s)
                    ├─ [REJECT] ─► Repair formalization s (prevents false certificates!)
                    └─ [ACCEPT, FREEZE s] ─► Lean Prover P(q, c, s) ──► proof π
                          └─► Deterministic Verifier V_p(s, π) (SafeVerify / Comparator)
                                ├─ [PASS] ─► CERTIFIED ANSWER + PROOF
                                └─ [FAIL with error ε] ─► Error-Attribution Judge J_e
                                      ├─ [SYNTAX / TACTIC] ─► Local Lean repair (keep c, a, s fixed)
                                      └─ [MATH ERROR]      ─► Route diagnostic back to Reasoner R to re-derive (c, a)!
```

**Why both judges are essential ([2609.11319 §4.3](https://arxiv.org/abs/2609.11319)):**
- Without the **Statement Judge** (`J_s`), provers certify false answers by formalizing an easier or altered claim.
- Without the **Error-Attribution Judge** (`J_e`), Lean failure loops endlessly trying to prove a mathematically false answer `a` instead of triggering mathematical re-derivation.

---

## 4. Safe Autoformalization & Entailment-Graph Bracketing

For high-assurance specs (security policies, protocol invariants, financial/legal rules, or ambiguous NL theorems), majority vote over candidate formalizations is empirically **unsafe 10–25% of the time** ([Safe Autoformalization, 2611.31571](https://arxiv.org/abs/2611.31571)).

Apply **One-Sided Adequacy Bracketing**:
1. Generate $k \ge 4$ diverse candidate formalizations $\{F_1, \dots, F_k\}$ of the NL statement $S$ in its context.
2. Order candidates by logical strength ($F_i \Rightarrow F_j$) using a solver/prover (Lean/Z3) to build an **Entailment Graph**.
3. Identify two frontiers relative to intended meaning $S$:
   - **Sufficient Frontier** (weakest candidate(s) that entail $S$): **safe to enforce** (any system satisfying it satisfies $S$).
   - **Necessary Frontier** (strongest candidate(s) entailed by $S$): **safe to rely on** (assuming it never over-claims beyond $S$).
4. **Ambiguity Residue:** The logical gap between the sufficient and necessary frontiers pinpoints *exact scenarios* where the NL statement is genuinely ambiguous. Surface those concrete edge cases to the author/user instead of guessing silently ([PaperFormalizer](https://arxiv.org/abs/2610.31810)).

---

## 5. Proof-Obligation-Driven Theory Construction & Signature Contracts (`ProofLoom`)

When formalizing research papers or complex algorithms whose supporting theory does not yet exist in Mathlib ([2609.34960](https://arxiv.org/abs/2609.34960)):

1. **Build top-down from proof obligations, not speculatively bottom-up:**
   - First define the canonical mathematical/algorithmic model (`Model` stage) and the target theorem statement—encoding *only* source assumptions, leaving derived properties as proof obligations.
   - Start proving along the source argument; let failing proof steps expose the exact **dependency frontier** (missing measurability/filtration/bridge lemmas or interface gaps).
2. **Govern every model revision with a Signature Contract (`2609.34960 §3.1`):**
   - Ordinary proving must **never** alter protected definitions or theorem signatures.
   - If a genuine representation blocker requires editing a definition or assumption (e.g., making an implicit measurable structure explicit), emit an explicit **Signature Contract** recording:
     1. Exact declarations to modify (before/after diff),
     2. Source paper passage justifying the change (confirming no new mathematical assumption is smuggled in),
     3. All downstream obligations invalidated by the edit.
   - Require an independent Judge (or human author in `PaperFormalizer` mode) to approve the Signature Contract before refactoring.
3. **Dual Forward Planning + Backward Auditing (`2609.34960 §3.2`):**
   - *Forward Planner* expands source steps into helper lemmas; *Backward Audit* traces actual Lean dependencies back to source steps to prune obsolete branches and catch unnecessarily strong decompositions.

---

## 6. Paper-Level & Software Verification Workflows

- **Paper Formalization (`Extract → Verify → Prove → Audit`, [2610.20573 §4](https://arxiv.org/abs/2610.20573); [2611.26272](https://arxiv.org/abs/2611.26272); [2610.31810](https://arxiv.org/abs/2610.31810)):**
  1. **Extract:** Enumerate every paper item (`def`, `lemma`, `prop`, `theorem`) into a DAG; write each mathematical definition *once* to guarantee downstream consistency.
  2. **Verify statements BEFORE proving:** Run numerical + comment-stripped back-translation checks; log ambiguities in `HUMAN_REVIEW.md` and ask the author before locking any statement with multiple readings.
  3. **Prove in dependency waves:** Discharge leaves in parallel with isolated contexts; log genuinely stuck items in `UNPROVEN.md` (never leave silent `sorry`s).
  4. **Audit coverage (`LeanTrail`) & Publish an Explicit Scope Card (`formalization.yaml` `v0.4`):** Map every paper item to one of 5 auditable states (`Formalized`, `Statement only`, `Partial`, `Auxiliary only`, `Missing`) backed by deterministic transitive dependency certificates. Ship a concise Scope Doc (paired with a `mathlib-initiative/formalization.yaml` `v0.4` catalog entry) that states **both** the exact theorems formally checked *and* any companion claims (e.g., uniqueness, auxiliary corollaries, or numerical bounds) that lie **outside** the formalization.
- **Computer-Assisted Proof Certificate Standard (Generator vs. Audited Replay Checker):**
  - When a theorem relies on branch-and-bound, polytope/face enumeration, orbit lifting, interval arithmetic, or SPD/Cholesky certificates, decouple **certificate generation** from **independent verification** and enforce five hardening gates:
    1. **AST-Audited Pure-Stdlib Tier-1 Core:** Run the zero-float algebraic/rational replay checker under `python3 -S -B` (no site-packages, no `.pyc`) and AST-audit its source for zero `float` literals, floating-point division (`/`), or numeric third-party imports (`numpy`/`scipy`/`sympy`).
    2. **Exact $\mathbb{Q}$ Farkas Duals for LP / Polytope Pruning:** Never trust float64 LP pruning when certifying face lattices or eliminating redundant half-spaces; record an exact rational primal witness or exact $\mathbb{Q}$ Farkas dual (`fractions.Fraction` RREF) for every pruned inequality, plus failing negative controls.
    3. **Zero-FMA Directed-Rounding C Kernels (`FE_UPWARD`/`FE_DOWNWARD`):** When tens of thousands of high-dimensional SPD/Cholesky/Rump–Gershgorin cells outgrow `mpmath.iv`, compile C replay kernels with `-frounding-math -ffp-contract=off` (`#pragma STDC FENV_ACCESS ON`), **inspect `objdump -d` to verify `0` FMA instructions**, execute a runtime `fenv` liveness self-test (e.g., `FE_UPWARD(1/3) - FE_DOWNWARD(1/3) > 0`), assert exact integer equality (`G == rint(G)`) on discrete Gram blocks prior to rounding, and cross-verify the tightest-margin cells in 50-dps `mpmath.iv`.
    4. **Exact Automorphism-Orbit Checksums & Two-Sided `[LB, UB]` Brackets:** Replace naive high-dimensional coordinate boxes with finite-group orbit lifting on dyadic quotient grids asserting exact big-integer conservation ($\sum |\mathcal{O}_i| = m^d$) at every tier, and emit explicit outward-rounded two-sided brackets `[LB, UB]` (certifying both lower-bound wins and upper-bound impossibility ceilings) alongside deliberate negative controls that MUST be rejected.
    5. **Symmetry-Irrep Decomposition + Exact-Oracle Paired CRN (for High-Dimensional Curvature):** Decompose high-dimensional perturbation spaces (`Sym^2_0`) under the exact finite automorphism group (`dim End = r` via exact rational commutant algebra) to collapse hundreds/thousands of directions into `1–2` scalar curvature invariants before applying exact-oracle zero-fallback paired common-random-numbers (CRN) checks.
- **Verified Software / Rust-to-Lean (`EasyProver` [2610.38174](https://arxiv.org/abs/2610.38174); `Goedel-Code-Prover` [2603.19329](https://arxiv.org/abs/2603.19329); `AutoSpec` [2611.37395](https://arxiv.org/abs/2611.37395)):**
  - Account explicitly for fixed-width integer arithmetic/overflow, explicit failure (`Result`/`Option`), casts, and loop invariants.
  - Validate candidate specs with differential/property testing *before* proving so you catch buggy implementations or vacuous postconditions early (`Maestro` §3.4).

---

## 7. Using `scripts/audit_lean_proof.py`

Run the bundled zero-dependency deterministic auditor on every Lean 4 proof before declaring success:

```bash
# Run from the skill directory (or adjust path to scripts/audit_lean_proof.py)

# 1. Static cheat scan + frozen-spec signature verification
python3 scripts/audit_lean_proof.py \
  Candidate.lean --spec OriginalSpec.lean --theorem target_thm

# 2. Full mechanical check (runs `lake env lean`, `#print axioms`, AND opaque-conclusion vacuity probe)
python3 scripts/audit_lean_proof.py \
  Candidate.lean --spec OriginalSpec.lean --theorem target_thm --run-lean --vacuity-check --lake-dir .

# 3. Emit comment-stripped Lean declarations for independent back-translation semantic check
python3 scripts/audit_lean_proof.py \
  Candidate.lean --strip-comments

# 4. Generate an opaque-conclusion vacuity probe file manually
python3 scripts/audit_lean_proof.py \
  Candidate.lean --theorem target_thm --emit-vacuity-probe /tmp/vacuity_probe.lean
```

Exit code `0` means all enabled mechanical checks passed; non-zero exit reports exact line numbers, forbidden tokens, mutated signatures, unexpected axioms, or vacuous compilation.
