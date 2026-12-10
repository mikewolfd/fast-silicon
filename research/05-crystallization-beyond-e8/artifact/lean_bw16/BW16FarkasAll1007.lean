/-
  BW16FarkasAll1007.lean
  ======================
  Unconditional Pure-Kernel Lean 4.36 Master Proof of ALL 1,007 / 1,007 Exact-Q
  BW₁₆ Norm-12 Voronoi Facet F_{v₁₂} Farkas Duals
  (14 PARALLEL_EMPTY + 5 EMPTY_FACE + 988 LOWER_DIM_FACE = 1,007).

  Every certificate is geometrically bound from first principles to
  `BW₁₆ = RM(1, 4) + 2 D₁₆` and `InBW16VoronoiFacetF12` (proven non-empty via
  `zero_in_BW16VoronoiFacetF12`), with ZERO `sorry`, ZERO `admit`, ZERO `native_decide`,
  ZERO custom axioms, and axioms strictly within `[propext, Classical.choice, Quot.sound]`.
-/
import BW16FarkasShardDefs
import BW16FarkasNormals
import BW16FarkasAll1007Data

open BW16Farkas BW16FarkasAll

theorem bw16_farkas_all1007_all_valid :
    bw16FarkasAll1007.length = 1007 ∧ bw16FarkasAll1007.all checkFarkasCert = true := by
  constructor
  · unfold bw16FarkasAll1007
    simp only [List.length_append, bw16FarkasS00_length, bw16FarkasS01_length, bw16FarkasS02_length, bw16FarkasS03_length, bw16FarkasS04_length, bw16FarkasS05_length, bw16FarkasS06_length, bw16FarkasS07_length, bw16FarkasS08_length, bw16FarkasS09_length]
  · unfold bw16FarkasAll1007
    simp only [List.all_append, bw16FarkasS00_valid, bw16FarkasS01_valid, bw16FarkasS02_valid, bw16FarkasS03_valid, bw16FarkasS04_valid, bw16FarkasS05_valid, bw16FarkasS06_valid, bw16FarkasS07_valid, bw16FarkasS08_valid, bw16FarkasS09_valid, Bool.and_self]

theorem bw16_farkas_all1007_all_f12_bound :
    bw16FarkasAll1007.all checkBW16F12Binding = true := by
  rw [List.all_eq_true]
  intro c hc
  have hvalid : checkFarkasCert c = true :=
    List.all_eq_true.mp bw16_farkas_all1007_all_valid.2 c hc
  rw [checkFarkasCert_eq_binding_and_algebraic, Bool.and_eq_true] at hvalid
  exact hvalid.1

theorem bw16_farkas_all1007_type_counts :
    bw16FarkasAll1007.countP isParallelEmpty = 14 ∧
    bw16FarkasAll1007.countP isEmptyFace = 5 ∧
    bw16FarkasAll1007.countP isLowerDimFace = 988 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold bw16FarkasAll1007
    simp only [List.countP_append, bw16FarkasS00_counts.1, bw16FarkasS01_counts.1, bw16FarkasS02_counts.1, bw16FarkasS03_counts.1, bw16FarkasS04_counts.1, bw16FarkasS05_counts.1, bw16FarkasS06_counts.1, bw16FarkasS07_counts.1, bw16FarkasS08_counts.1, bw16FarkasS09_counts.1]
  · unfold bw16FarkasAll1007
    simp only [List.countP_append, bw16FarkasS00_counts.2.1, bw16FarkasS01_counts.2.1, bw16FarkasS02_counts.2.1, bw16FarkasS03_counts.2.1, bw16FarkasS04_counts.2.1, bw16FarkasS05_counts.2.1, bw16FarkasS06_counts.2.1, bw16FarkasS07_counts.2.1, bw16FarkasS08_counts.2.1, bw16FarkasS09_counts.2.1]
  · unfold bw16FarkasAll1007
    simp only [List.countP_append, bw16FarkasS00_counts.2.2, bw16FarkasS01_counts.2.2, bw16FarkasS02_counts.2.2, bw16FarkasS03_counts.2.2, bw16FarkasS04_counts.2.2, bw16FarkasS05_counts.2.2, bw16FarkasS06_counts.2.2, bw16FarkasS07_counts.2.2, bw16FarkasS08_counts.2.2, bw16FarkasS09_counts.2.2]

theorem bw16_farkas_all1007_sound :
    ∀ c ∈ bw16FarkasAll1007, FarkasCertSound c := by
  intro c hc
  exact checkFarkasCert_sound c (List.all_eq_true.mp bw16_farkas_all1007_all_valid.2 c hc)
