# Paper #4 Pure-Kernel Barrier Theorems (`Paper4Barriers`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **10 frozen barrier theorems** for Paper #4 (*Where Optimal Lattices Break*).

- **Status:** `10/10` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS**.
- **Shared Audit Receipts:** `../lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper4BarriersProofs && lake env leanchecker-paranoid Paper4BarriersProofs`.
