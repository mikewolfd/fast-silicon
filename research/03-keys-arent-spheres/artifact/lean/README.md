# Paper #3 Pure-Kernel Lean 4.36 Formalization (`Thm4D1`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization and 4-layer audit receipts for all **9 theorems** supporting **Paper #3 (*Keys Aren't Spheres*, Theorems 1 & 5)**, packaged alongside the shared `Thm4D1` module (29 frozen theorems total across Papers #2 and #3).

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 9 Paper #3 theorems (`0 sorry`, `0 admit`, `0 native_decide`, `0 Lean.ofReduceBool`, `0` custom axioms).
- **Spec-to-Proof Match:** 100% alpha-equivalent raw Lean kernel `Expr` + identical `levelParams` between frozen `Thm4D1Spec.lean` and `Thm4D1Proofs.lean`.
- **Independent Kernel Verification:** `lake env leanchecker Thm4D1Proofs` **PASS** and `lake env leanchecker-paranoid Thm4D1Proofs` **PASS**.
- **Vacuity & Blind-Referee Audits:** `29/29` opaque-conclusion vacuity probes **PASS**; fresh-context comment-stripped blind referee verdict **ACCEPT** (`0 P0`, `0 P1`). See `verify/AUDIT_4LAYER_RECEIPT.md` and `verify/BLIND_REFEREE_REPORT.md`.

## Paper #3 Theorem Inventory (9 Frozen Theorems)

### Group 4 — Theorem 1 (Rank-1 Multiplicative Cone Blow-Up Identity, 3 theorems)
1. `cone_pointwise_energy_split`
2. `cone_blowup_identity`
3. `cone_nsr_invariance_vs_blowup`

### Group 5 — Theorem 5 (Block-`g` Hadamard Gate Commutator & Contraction, 6 theorems)
4. `sylvester_hadamard_orthogonal_and_flat`
5. `block_hadamard_gate_commutator`
6. `block_hadamard_commutator_eq_zero_iff`
7. `block_hadamard_commutator_diag_entry`
8. `pre_gate_inverse_fwht_contraction`
9. `pre_gate_sigmoid_strict_contraction`

*(Groups 1–3 in `Thm4D1Proofs.lean` contain the 20 complementary theorems for Paper #2.)*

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

# 4. Inspect exact axioms for key Paper #3 theorems
lake env lean -c /dev/null --stdin <<'EOF'
import Thm4D1Proofs
#print axioms cone_blowup_identity
#print axioms cone_nsr_invariance_vs_blowup
#print axioms block_hadamard_gate_commutator
#print axioms pre_gate_sigmoid_strict_contraction
EOF
```

## Files

- `Thm4D1Defs.lean`: Core definitions (`coneKey`, `coneCentered`, `conePerp`, `sylvesterHadamard`, `blockHadamard`, `blockMean`, `frobeniusNormSq`, etc.).
- `Thm4D1Spec.lean`: Frozen challenge signatures matching `Thm4D1Proofs.lean` declaration-for-declaration.
- `Thm4D1Proofs.lean`: Complete pure-kernel proofs (`0 sorry`, `0 native_decide`).
- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`: Pinned Lean `v4.36.0` + Mathlib `v4.36.0` build configuration.
- `verify/AUDIT_4LAYER_RECEIPT.md`: 4-layer mechanical soundness receipt (static scan, raw kernel `Expr` diff, `#print axioms`, `leanchecker-paranoid`, vacuity audit, randomized falsification).
- `verify/BLIND_REFEREE_REPORT.md`: Fresh-context comment-stripped back-translation referee report.
