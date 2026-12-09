# Paper #5 Pure-Kernel Lean 4.36 Formalization (`BW16FarkasAll1007` & `D4LiuW2M1Proofs`)

This directory contains the self-contained, pure-kernel Lean 4 (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) formalization and 4-layer audit receipts for two Wave-2 certified theorem suites supporting **Paper #5 (*Crystallization Beyond $E_8$*)**:

1. **Suite A — `BW16FarkasAll1007` (All 1,007 / 1,007 Exact-$\mathbb{Q}$ $BW_{16}$ $F_{v_{12}}$ Farkas Duals):**
   - Formalizes $BW_{16} = \mathrm{RM}(1,4) + 2 D_{16}$, the translated norm-12 Voronoi facet `InBW16VoronoiFacetF12`, its non-vacuity (`zero_in_BW16VoronoiFacetF12`), the 3 exact integer halfspace families (`IsBW16F12Halfspace`), and `FarkasCertSound`.
   - Discharges **all 1,007 Farkas pruning certificates** across 10 shards (`BW16FarkasS00`–`S09`: `14` `PARALLEL_EMPTY` + `5` `EMPTY_FACE` + `988` `LOWER_DIM_FACE`) using pure-kernel `decide +kernel` (`0 sorry`, `0 native_decide`, `0 Lean.ofReduceBool`).
   - Also retains the Wave-1 100-certificate shard (`BW16FarkasShard*.lean`) for continuity.
2. **Suite B — `D4LiuW2M1Proofs` (4 Frozen Milestone W2-M1 Theorems for $D_4$ & Liu's Cone Bound):**
   - `d4_lattice_characterization`: exact $D_4$ column basis, checkerboard lattice characterization, and covolume `2`.
   - `d4_nsm_exact`: genuine 4D Lebesgue integration over the 24-cell Voronoi region via Core + 4-Cap decomposition and 16-orthant symmetry proving $G(D_4) = \frac{13}{120\sqrt{2}}$.
   - `liu_theorem_B_recovers_hexagon_2d`: non-circular evaluation recovering $G(A_2) = \frac{5}{36\sqrt{3}}$.
   - `minkowski_voronoi_facet_upper_bound`: genuine finite-cardinality proof that every full-rank $d$-dimensional lattice has at most $2(2^d - 1)$ Voronoi-relevant vectors.
   - *(Remaining open Wave-2/3 challenge stubs live explicitly separated in `D4LiuSpec.lean`.)*

## Verification Status

- **Axioms:** strictly `[propext, Classical.choice, Quot.sound]` across all 4 frozen `BW16FarkasAll1007` theorems, all 10 shard soundness theorems, and all 4 frozen `D4LiuW2M1Proofs` theorems (`0 sorry`, `0 admit`, `0 native_decide`).
- **Independent Kernel Verification:**
  - `BW16FarkasAll1007`: `leanchecker` **PASS**, `leanchecker-paranoid` **PASS**, AND independent Rust kernel `nanoda_bin 0.4.17` **PASS** across all `623,383` exported NDJSON declarations (`0` errors; see `verify/bw16_all1007_verify_receipt.json`).
  - `D4LiuW2M1Proofs`: `leanchecker` **PASS** and `leanchecker-paranoid` **PASS** (see `verify/d4_w2m1_verify_receipt.json`).
- **Blind-Referee Audit:** Fresh-context comment-stripped back-translation verdict **`ACCEPT_WITH_SCOPE_NOTES`** (`0 P0`, `0 P1`; all 6 scope boundaries documented in `SCOPE.md` and `verify/WAVE2_REFEREE_REPORT.md`).

## Replay Instructions

Prerequisites: `elan` with toolchain `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain` and `lake-manifest.json`). Build shards sequentially on single-core/constrained-RAM hosts (`moreLeanArgs = ["-j1"]`).

```bash
# 1. Fetch cached Mathlib v4.36.0 oleans
lake exe cache get

# 2. Build both Wave-2 pure-kernel suites (sequentially for low RAM)
lake build BW16FarkasAll1007
lake build D4LiuW2M1Proofs

# 3. Replay independent kernel checkers (standard and paranoid)
lake env leanchecker BW16FarkasAll1007
lake env leanchecker-paranoid BW16FarkasAll1007
lake env leanchecker D4LiuW2M1Proofs
lake env leanchecker-paranoid D4LiuW2M1Proofs
```

## Directory Layout

- `BW16FarkasShardDefs.lean`, `BW16FarkasNormals.lean`, `BW16FarkasS00.lean`–`S09.lean`, `BW16FarkasAll1007{Data,Spec,}.lean`: Full 1,007-dual pure-kernel Farkas proof suite.
- `BW16FarkasShard{Defs,Data,Spec,}.lean`: Wave-1 100-dual shard proof suite.
- `D4LiuDefs.lean`, `D4LiuW2M1Spec.lean`, `D4LiuW2M1Proofs.lean`: Complete W2-M1 $D_4$ + Liu cone-bound proofs.
- `D4LiuSpec.lean`: Full Wave-2/3 challenge specification (including explicitly separated open stubs).
- `SCOPE.md`: Exact scope card documenting proved vs. external boundaries.
- `verify/`: Machine-readable build/verify receipts (`bw16_all1007_build_receipt.json`, `bw16_all1007_verify_receipt.json`, `d4_w2m1_verify_receipt.json`) and blind-referee audit (`WAVE2_REFEREE_REPORT.md`).
