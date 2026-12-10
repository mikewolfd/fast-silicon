# Paper #8 Pure-Kernel VLM/OCR Theorems (`Paper8OCR`, `fs-bi2s`)

Self-contained Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization of **14 frozen theorems** (Le Cam silent-recall floor, emitted-token blindness AUROC/FPR ceilings, gated-attention softmax TV perturbation, finite-sample exchangeable split-CRC bounds + negative controls, async ANE overlap roofline, Catalan/Dyck subcritical bound) for Paper #8 (*Gated VLMs & Attention Hallucination*).

- **Status:** `14/14` bit-for-bit spec-to-proof kernel match, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanchecker-paranoid` + Rust `nanoda_bin` **PASS**, Blind Referee **PASS**.
- **Shared Audit Receipts:** `research/04-where-optimal-lattices-break/artifact/lean4_bi2s_shared/{verify_bi2s_all5_receipt.json,WAVE2B_REFEREE_REPORT.md}`.
- **Replay:** `lake exe cache get && lake build Paper8OCRProofs && lake env leanchecker-paranoid Paper8OCRProofs`.
