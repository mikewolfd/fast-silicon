# Paper #2 Pure-Kernel Lean 4.36 Formalization (`Thm4D1`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization and 4-layer audit receipts for all **20 theorems** supporting **Paper #2 (*Routers Cut Your Bits in Half*)**, packaged alongside the shared `Thm4D1` module (29 frozen theorems total across Papers #2 and #3).

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 20 Paper #2 theorems (`0 sorry`, `0 admit`, `0 native_decide`, `0 Lean.ofReduceBool`, `0` custom axioms).
- **Spec-to-Proof Match:** 100% alpha-equivalent raw Lean kernel `Expr` + identical `levelParams` between frozen `Thm4D1Spec.lean` and `Thm4D1Proofs.lean`.
- **Independent Kernel Verification:** `lake env leanchecker Thm4D1Proofs` **PASS** and `lake env leanchecker-paranoid Thm4D1Proofs` **PASS**.
- **Vacuity & Blind-Referee Audits:** `29/29` opaque-conclusion vacuity probes **PASS**; fresh-context comment-stripped blind referee verdict **ACCEPT** (`0 P0`, `0 P1`). See `verify/AUDIT_4LAYER_RECEIPT.md` and `verify/BLIND_REFEREE_REPORT.md`.

## Paper #2 Theorem Inventory (20 Frozen Theorems)

### Group 1 — Theorem 1 (Sason–Verdú Fisher–Rao Chord Bound, 8 theorems)
1. `cH_strictMono`
2. `cH_ge_one`
3. `cH_lt_linear`
4. `sason_verdu_pointwise_kl_hellinger`
5. `softmax_likelihood_ratio_le_exp_osc`
6. `softmax_kl_le_cH_hellinger`
7. `chordLength_sq_le_two_chordEnergy`
8. `fisher_rao_chord_bound`

### Group 2 — Lemma 1 & Theorem 2 (Discrete-Routing 3 dB/bit Scaling Law, 4 theorems)
9. `vocab_free_softmax_kl_perturbation`
10. `moe_layer_cake_integral_cap`
11. `moe_single_swap_kl_lower_bound`
12. `moe_router_flip_two_sided_scaling`

### Group 3 — Theorem 3 & Lemma 2 (CoT Phase Transition & Rényi-2 Trace, 8 theorems)
13. `qCrit_mem_Ioc`
14. `cot_subcritical_iff_positive_drift`
15. `cot_inflation_exact_solution`
16. `cot_inflation_satisfies_fixed_point`
17. `cot_critical_no_finite_excursion`
18. `cot_supercritical_derailment_prob`
19. `renyi2_fisher_trace_bounds`
20. `renyi2_fisher_quad_bound`

*(Groups 4–5 in `Thm4D1Proofs.lean` contain the 9 complementary theorems for Paper #3.)*

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans (avoids building Mathlib from source)
lake exe cache get

# 2. Build all definitions, frozen spec signatures, and pure-kernel proofs
lake build Thm4D1Proofs

# 3. Replay independent kernel checkers (standard and paranoid)
lake env leanchecker Thm4D1Proofs
lake env leanchecker-paranoid Thm4D1Proofs

# 4. Inspect exact axioms for any Paper #2 theorem
lake env lean -c /dev/null --stdin <<'EOF'
import Thm4D1Proofs
#print axioms fisher_rao_chord_bound
#print axioms moe_router_flip_two_sided_scaling
#print axioms cot_supercritical_derailment_prob
#print axioms renyi2_fisher_quad_bound
EOF
```

## Files

- `Thm4D1Defs.lean`: Core mathematical definitions (`cH`, `klDiv`, `hellingerSq`, `softmax`, `osc`, `chordLength`, `chordEnergy`, `geodesicDist`, `qCrit`, `cotInflation`, `renyi2Trace`, etc.).
- `Thm4D1Spec.lean`: Frozen challenge signatures matching `Thm4D1Proofs.lean` declaration-for-declaration.
- `Thm4D1Proofs.lean`: Complete pure-kernel proofs (`0 sorry`, `0 native_decide`).
- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`: Pinned Lean `v4.36.0` + Mathlib `v4.36.0` build configuration.
- `verify/AUDIT_4LAYER_RECEIPT.md`: 4-layer mechanical soundness receipt (static scan, raw kernel `Expr` diff, `#print axioms`, `leanchecker-paranoid`, vacuity audit, randomized falsification).
- `verify/BLIND_REFEREE_REPORT.md`: Fresh-context comment-stripped back-translation referee report.
