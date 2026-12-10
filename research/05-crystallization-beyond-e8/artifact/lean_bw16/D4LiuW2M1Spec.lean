/-
  D4LiuW2M1Spec.lean
  ==================
  Frozen Milestone W2-M1 challenge signatures from `D4LiuSpec.lean` (Tianle Liu,
  `arXiv:2611.00100v2`), discharged unconditionally with `0 sorry` and `0 native_decide`
  in `D4LiuW2M1Proofs.lean`:
    1. `d4_lattice_characterization`      (exact `D4LiuSpec` signature #1)
    2. `d4_nsm_exact`                     (exact `D4LiuSpec` signature #2)
    3. `liu_theorem_B_recovers_hexagon_2d` (exact `D4LiuSpec` signature #8)
    4. `minkowski_voronoi_facet_upper_bound` (exact upper half of `D4LiuSpec` signature #5:
       `voronoiFacetCount B ≤ 2 * (2 ^ d - 1)` for every full-rank `d`-dim lattice!)

  Remaining 5 open Wave-2/3 challenge signatures (`liu_theorem_A_d4_global_optimality`,
  `ajjanagadde_circular_cone_concavity`, lower half of `minkowski_voronoi_facet_bound`,
  `liu_theorem_B_facet_lower_bound`, `liu_theorem_B_universal_lower_bound`) remain
  explicitly separated in `D4LiuSpec.lean`.
-/

import D4LiuDefs

open scoped BigOperators Matrix

theorem d4_lattice_characterization :
    latticeCovolume D4Basis = 2 ∧
    latticePoints D4Basis =
      { x | (∀ i : Fin 4, ∃ n : ℤ, x i = (n : ℝ)) ∧
            ∃ k : ℤ, (∑ i : Fin 4, x i) = 2 * (k : ℝ) } := by sorry

theorem d4_nsm_exact :
    latticeNSM 4 D4Basis = G_D4 := by sorry

theorem liu_theorem_B_recovers_hexagon_2d :
    liuFacetBound 2 6 = 5 / (36 * Real.sqrt 3) := by sorry

theorem minkowski_voronoi_facet_upper_bound (d : ℕ) (hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    voronoiFacetCount B ≤ 2 * (2 ^ d - 1) := by sorry
