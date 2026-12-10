# Paper #3 Complete Pure-Kernel Lean 4.36 Suite (`Paper3Complete`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **19 frozen theorems** for Paper #3 (*Keys Aren't Spheres*), complementing the 9 Wave-1A theorems in `../lean/`.

- **Status:** `19/19` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS**.
- **Shared Audit Receipts:** `research/04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper3CompleteProofs && lake env leanchecker-paranoid Paper3CompleteProofs`.
