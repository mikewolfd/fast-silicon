# Formalization Scope & Epistemic Boundary (`4C-Lean` / Ticket `fs-25va`)

**Date:** 2026-12-09
**Toolchain:** `leanprover/lean4:v4.36.0` + cached Mathlib `v4.36.0` (`fc4f59e577feb1a4956671bc04ac18aaaf8cd842`)
**Entry Points:** `Leech4CSpec.lean` (frozen 12-theorem specification) and `Leech4CProofs.lean` (pure-kernel proof module; zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms).

---

## 1. What Is Proved Unconditionally in Pure Lean 4.36 Kernel

Every claim below is machine-checked directly from first principles inside the Lean 4.36 kernel (and independently replayed by `leanchecker`, `leanchecker-paranoid`, and the independent Rust kernel `nanoda_bin`):

1. **Extended Binary Golay Code $G_{24}$ (`g24_parameters`):**
   Explicit `[I_{12} | J - A]` construction from the 12-vertex icosahedron graph; exact cardinality `|G_{24}| = 4096`, exact octad count `759`, and exact minimum nonzero Hamming weight `d_min(G_{24}) ≥ 8`.
2. **Concrete Scaled Leech Lattice $\Lambda_{24}$ (`leech24_even_unimodular_no_roots`):**
   Concrete additive subgroup `Leech24 ⊆ ℤ^{24}` (`√8 Λ_{24}`): every vector is even (`16 ∣ ‖x‖^2`), every pair has integral scaled inner product (`8 ∣ ⟨x, y⟩`, i.e., $\Lambda \subseteq \Lambda^*$), there are no roots (`x ≠ 0 → ‖x‖^2 ≥ 32`), and the lattice is strictly self-dual / unimodular (`(∀ x ∈ Leech24, 8 ∣ ⟨v, x⟩) → v ∈ Leech24`, i.e., $\Lambda^* \subseteq \Lambda$).
3. **Concrete 48-Vertex $A_1^{24}$ Hole (`deep_hole_A1_24_empty_sphere_and_stab`):**
   Direct lattice-level proof on `Leech24` that `h = (4, 0^{23})` has an empty sphere of squared radius `16` (`= 2` unimodular), attains that radius on an exact 48-vertex cross-polytope (`Nonempty (Fin 48 ≃ { v // IsVertA1_24 v })`), and has full affine stabilizer `AffStabA1_24 ⊆ Leech24 ⋊ LeechAut` bounded by `|AffStabA1_24| ≤ 2^{12} · |M_{24}| = 1,002,795,171,840` (Orbit `#23 A1^24`; global covering radius $\le \sqrt{2}$ is external).
4. **Exact Order of $M_{24} = \mathrm{Aut}(G_{24})$ & All 5 Group I Orbits (`groupI_5orbits_bounds`):**
   Both upper bound (`≤ 759 · 20160 · 16`) and constructive lower bound (`≥ 24·23·22·21·20·48`) give exact `|G24Aut| = 244,823,040`, plus exact pure-kernel upper bounds on `#23`, `#307`, `#306` (`≤ 10,200,960`), `#304` (`≤ 887,040`), and `#299` (`≤ 120,960`).
5. **Constructive Lower Bound on Conway's Group $|\mathrm{Co}_0|$ (`co0_order_ge`):**
   Constructive proof directly on `LeechAut` (`Aut(Leech24)`) exhibiting Conway's block-diagonal involution $\zeta \in \mathrm{LeechAut}$ and 6 explicit words in $\langle \zeta, 2^{12} \rtimes M_{24} \rangle$ hitting all 6 $N$-orbits of coordinate crosses (`1 + 3,542 + 48,576 + 1,457,280 + 4,145,152 + 2,637,824 = 8,292,375`), yielding `|LeechAut| ≥ 8,315,553,613,086,720,000`.
6. **All 16 Remaining Uncounted Stabilizer Upper Bounds Across Groups II–V:**
   - **Group II (`groupII_4orbits_bounds`):** Ternary Golay `[12,6,6]_3` code `G12` (`729` words), `|G12MonAut| ≤ 190,080`, `|G12|·|G12MonAut| ≤ 138,568,320`, `|G12StabPtSign| ≤ 7,920`, `|G12StabSignedPair| ≤ 720` (stabilizer of the unordered signed pair `{(0,+1), (1,+1)}` in `G12MonAut`, $\cong S_6$, matching `#293 a5 a2^10`; plus `#22, #305, #303`).
   - **Group III (`groupIII_4orbits_bounds`):** `ℤ/4ℤ` octacode `O8` (`256` words) & extended Hamming `H8`, `|H8Aut| ≤ 1,344`, `|O8MonAut| ≤ 2,688`, `|O8|·|O8MonAut| ≤ 688,128`, `|O8StabPt| ≤ 336`, `|H8StabPt| ≤ 168` (`#21, #302, #298, #301`).
   - **Group IV (`groupIV_6orbits_bounds`):** Hexacode `H6` (`64` words), `|H6Aut| ≤ 2,160`, `|H6|·|H6Aut| ≤ 138,240`, `|H6Stab1| ≤ 360`, `|H6Stab1Coset| ≤ 120`, `|H6Stab2Set| ≤ 144`, `|AG23Aut| ≤ 432` (`#19, #294, #295, #288, #296, #297`).
   - **Group V (`groupV_2orbits_bounds`):** Direct glue codes `GlueA5_4_D4` (`72 × ≤ 48 ≤ 3,456`, `#18`) and `GlueA4_6` (`125 × ≤ 240 ≤ 30,000`, `#20`).
7. **Unified 21-Orbit Binding, Exact 307-Orbit Volume Sum, and Completeness Squeeze (`all_21_uncounted_bounds_match_census`, `census_307_vol_sum_and_21_share`, `mccullough_prop4_completeness_squeeze`):**
   - Proves all 21 uncounted census entries (`|Aut(diag)| > 10^6` in McCullough Prop. 4) satisfy `uncounted21Bound i ≤ (census307 i).g`.
   - Proves the exact rational identities `∑_{i=0}^{306} svol(i)/g(i) = 74,613 = 24! / |Co_0|` and `(21-orbit sum) / 74,613 = 719 / 162,792` (`≈ 0.441668%`).
   - Proves the completeness squeeze: given any positive orbit-stabilizer sizes `g0 : Fin 307 → ℕ` bounded by `(census307 i).g` on the 286 small orbits, by `uncounted21Bound i` on the 21 large orbits, and satisfying the disjoint-tiling volume upper bound `∑ V_i ≤ 1`, the inequality collapses to **exact equality** `|LeechAut| = 8,315,553,613,086,720,000`, `g0 i = (census307 i).g` for all 307 orbits, and `∑ V_i = 1` (zero missing volume).

---

## 2. Explicit Scope Boundary (Parameterized External Hypotheses)

To maintain complete epistemic honesty, the following geometric-realization bridges are **explicitly parameterized** in `mccullough_prop4_completeness_squeeze` rather than reconstructed from scratch inside Lean:

1. **Shimada's External Coordinate Catalogue (`newcompdataLeechHoles.txt`):**
   McCullough's Zenodo `23324990` archive (CC-BY-4.0) redistributes the 307 hole-orbit invariants `(name, g, svol)` and moment tables, but does **not** redistribute Shimada's external coordinate file (`newcompdataLeechHoles.txt`) listing explicit 24D vertex coordinates for all 307 Leech Delaunay polytopes. Accordingly:
   - Only orbit `#23 (A_1^{24})` is constructed directly as a 48-vertex Delaunay polytope inside `Leech24` (`deep_hole_A1_24_empty_sphere_and_stab`).
   - For the remaining 20 uncounted orbits, Lean proves the exact upper bounds on the concrete glue-code / Steiner-system automorphism groups (`G24Aut`, `G12MonAut`, `O8MonAut`, `H6Aut`, `AG23Aut`, `GlueA5_4_D4Aut`, `GlueA4_6Aut`, and their stabilizers), while `h21 : ∀ i ∈ uncounted21Idx, g0 i ≤ uncounted21Bound i` parameterizes the textbook Conway–Sloane / Borcherds injection of each hole's affine stabilizer into its glue-code / diagram automorphism group.
2. **The 286 Small Orbits (`|Aut(diag)| ≤ 10^6`) & Disjoint Tiling Inequality:**
   In `mccullough_prop4_completeness_squeeze`, `h286` parameterizes the 286 orbits already directly enumerated by McCullough's Python code, and `htiling` parameterizes the geometric fact that the 307 pairwise non-isomorphic Delaunay orbits tile $\mathbb{R}^{24} / \Lambda_{24}$ with total volume $\sum V_i \le 1$ (since $\mathrm{covol}(\Lambda_{24}) = 1$).
3. **What This Eliminates & Exact Epistemic Status:**
   This formalization proves `|Co_0| ≥ 8,315,553,613,086,720,000` unconditionally on `Leech24` (`co0_order_ge`), proves exact equality `|Co_0| = 8,315,553,613,086,720,000` and zero missing volume (`∑ V_i = 1`) conditionally under the Prop. 4 completeness squeeze (`mccullough_prop4_completeness_squeeze`), directly discharges orbit `#23 (A_1^{24})` inside `Leech24`, proves the exact upper bounds on all 20 remaining uncounted glue-code / Steiner-system automorphism groups (including the exact $S_6$ stabilizer `G12StabSignedPair` for `#293 a5 a2^10`, with the Conway–Sloane / Borcherds geometric-to-coding-group injection parameterized in `h21`), and verifies the exact 307-orbit rational volume partition (`74,613` and `719 / 162,792`) without floats.
