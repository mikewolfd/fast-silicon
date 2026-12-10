/-
  Leech4CProofs.lean
  ==================
  Top-level proof module discharging ALL 12 frozen theorem signatures of `Leech4CSpec.lean`
  bit-for-bit in pure-kernel Lean 4.36 (zero `sorry`, zero `admit`, zero `native_decide`,
  zero custom axioms).
-/
import Leech4CDefs
import Leech4C_GolayLeech
import Leech4C_GroupI
import Leech4C_GroupII
import Leech4C_GroupIII
import Leech4C_GroupIV
import Leech4C_GroupV
import Leech4C_Co0
import Leech4C_Closure

open scoped BigOperators
open Leech4C

/-- Pillar 1a: Exact parameters of the extended binary Golay code `G24`:
4096 codewords, 759 octads (weight 8), and minimum nonzero Hamming weight 8. -/
theorem g24_parameters :
    Fintype.card { c : Fin 24 → ZMod 2 // InG24 c } = 4096 ∧
    Fintype.card { c : Fin 24 → ZMod 2 // InG24 c ∧ hammingWeight c = 8 } = 759 ∧
    (∀ c : Fin 24 → ZMod 2, InG24 c → c ≠ 0 → 8 ≤ hammingWeight c) :=
  Leech4C.GolayLeech.g24_parameters

/-- Pillar 1b: Concrete scaled Leech lattice `Leech24` is even (`16 ∣ normSq24 x`),
integral (`8 ∣ dot24 x y`), root-free (`x ≠ 0 → 32 ≤ normSq24 x`), and
self-dual / unimodular (`(∀ x ∈ Leech24, 8 ∣ dot24 v x) → v ∈ Leech24`). -/
theorem leech24_even_unimodular_no_roots :
    (∀ x ∈ Leech24, (16 : ℤ) ∣ normSq24 x) ∧
    (∀ x ∈ Leech24, ∀ y ∈ Leech24, (8 : ℤ) ∣ dot24 x y) ∧
    (∀ x ∈ Leech24, x ≠ 0 → (32 : ℤ) ≤ normSq24 x) ∧
    (∀ v : Fin 24 → ℤ, (∀ x ∈ Leech24, (8 : ℤ) ∣ dot24 v x) → v ∈ Leech24) :=
  Leech4C.GolayLeech.leech24_even_unimodular_no_roots

/-- Pillar 2: Concrete 48-vertex `A_1^{24}` hole at `h = (4, 0, ..., 0)` inside `Leech24`:
empty sphere of squared radius 16 (`= 2` unimodular), exact 48-vertex attainment, and exact
affine stabilizer bound `≤ 1,002,795,171,840 = 2^{12} |M_24|` (Orbit `#23 A1^24`). -/
theorem deep_hole_A1_24_empty_sphere_and_stab :
    (∀ v ∈ Leech24, (16 : ℤ) ≤ normSq24 (v - hA1_24)) ∧
    Nonempty (Fin 48 ≃ { v : Fin 24 → ℤ // IsVertA1_24 v }) ∧
    Fintype.card AffStabA1_24 ≤ 1002795171840 :=
  Leech4C.GroupI.deep_hole_A1_24_empty_sphere_and_stab

/-- Pillar 3 (Group I): Exact pure-kernel order `|Aut(G24)| = |M_24| = 244,823,040` and
all 5 Group I uncounted orbit bounds (`#23, #307, #306, #304, #299`). -/
theorem groupI_5orbits_bounds :
    Fintype.card G24Aut = 244823040 ∧
    Fintype.card AffStabA1_24 ≤ 1002795171840 ∧
    Fintype.card G24Stab1 ≤ 10200960 ∧
    Fintype.card G24Stab2 ≤ 887040 ∧
    Fintype.card G24Stab3 ≤ 120960 :=
  Leech4C.GroupI.groupI_5orbits_bounds

/-- Pillar 4 (Constructive `|Co_0|` Lower Bound): The orthogonal automorphism group of
`Leech24` has order at least `8,315,553,613,086,720,000 = 2^{12} |M_24| · 8,292,375`. -/
theorem co0_order_ge :
    8315553613086720000 ≤ Fintype.card LeechAut :=
  Leech4C.Co0.co0_order_ge

/-- Pillar 5 (Group II — Ternary Golay `G12` / `2.M_12` chain): all 4 orbits
(`#22 A2^12`, `#305 a2^12 a1`, `#303 a3 a2^11`, `#293 a5 a2^10`). -/
theorem groupII_4orbits_bounds :
    Fintype.card { x // InG12 x } = 729 ∧
    Fintype.card G12MonAut ≤ 190080 ∧
    Fintype.card { x // InG12 x } * Fintype.card G12MonAut ≤ 138568320 ∧
    Fintype.card G12StabPtSign ≤ 7920 ∧
    Fintype.card G12StabSignedPair ≤ 720 :=
  Leech4C.GroupII.groupII_4orbits_bounds

/-- Pillar 6 (Group III — `Z/4Z` Octacode `O8` & `H8` / `AGL_3(2)` chain): all 4 orbits
(`#21 A3^8`, `#302 a3^8 a1`, `#298 d4 a3^7`, `#301 a4 a3^7`). -/
theorem groupIII_4orbits_bounds :
    Fintype.card { x // InO8 x } = 256 ∧
    Fintype.card H8Aut ≤ 1344 ∧
    Fintype.card O8MonAut ≤ 2688 ∧
    Fintype.card { x // InO8 x } * Fintype.card O8MonAut ≤ 688128 ∧
    Fintype.card O8StabPt ≤ 336 ∧
    Fintype.card H8StabPt ≤ 168 :=
  Leech4C.GroupIII.groupIII_4orbits_bounds

/-- Pillar 7 (Group IV — Hexacode `H6` / `3.S_6` & Affine Plane `AG(2,3)`): all 6 orbits
(`#19 D4^6`, `#294 d4^6 a1`, `#295 d4^5 a2 a1^3`, `#288 d5 d4^5`, `#296 d4^4 a3 a1^6`, `#297 d4^4 a1^9`). -/
theorem groupIV_6orbits_bounds :
    Fintype.card { x // InH6 x } = 64 ∧
    Fintype.card H6Aut ≤ 2160 ∧
    Fintype.card { x // InH6 x } * Fintype.card H6Aut ≤ 138240 ∧
    Fintype.card H6Stab1 ≤ 360 ∧
    Fintype.card H6Stab1Coset ≤ 120 ∧
    Fintype.card H6Stab2Set ≤ 144 ∧
    Fintype.card AG23Aut ≤ 432 :=
  Leech4C.GroupIV.groupIV_6orbits_bounds

/-- Pillar 8 (Group V — Direct glue codes): both orbits (`#18 A5^4 D4`, `#20 A4^6`). -/
theorem groupV_2orbits_bounds :
    Fintype.card { x // InGlueA5_4_D4 x } = 72 ∧
    Fintype.card GlueA5_4_D4Aut ≤ 48 ∧
    Fintype.card { x // InGlueA5_4_D4 x } * Fintype.card GlueA5_4_D4Aut ≤ 3456 ∧
    Fintype.card { x // InGlueA4_6 x } = 125 ∧
    Fintype.card GlueA4_6Aut ≤ 240 ∧
    Fintype.card { x // InGlueA4_6 x } * Fintype.card GlueA4_6Aut ≤ 30000 :=
  Leech4C.GroupV.groupV_2orbits_bounds

/-- Pillar 9a: Unified binding — ALL 21 uncounted census orbits satisfy `uncounted21Bound i ≤ g(i)`. -/
theorem all_21_uncounted_bounds_match_census :
    uncounted21Idx.card = 21 ∧
    ∀ i ∈ uncounted21Idx, uncounted21Bound i ≤ (census307 i).g :=
  Leech4C.Closure.all_21_uncounted_bounds_match_census

/-- Pillar 9b: Exact 307-orbit volume-sum identity (`74613 = 24! / |Co_0|`) and
exact 21-orbit volume share (`719 / 162792 ≈ 0.441668%`). -/
theorem census_307_vol_sum_and_21_share :
    (∑ i : Fin 307, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) = 74613 ∧
    (∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) / 74613 =
      719 / 162792 :=
  Leech4C.Closure.census_307_vol_sum_and_21_share

/-- Pillar 9c (McCullough Prop. 4 Completeness Squeeze): Combining our proved `co0_order_ge`,
all 21 proved group upper bounds (`uncounted21Bound`), the 286 small-orbit bounds, and the
tiling upper bound `∑ V_i ≤ 1` forces EXACT equality on `|Aut(Leech24)| = 8,315,553,613,086,720,000`,
EXACT equality on ALL 307 stabilizer orders `g0 i = (census307 i).g`, and ZERO missing volume (`∑ V_i = 1`). -/
theorem mccullough_prop4_completeness_squeeze
    (g0 : Fin 307 → ℕ)
    (hg0_pos : ∀ i : Fin 307, 0 < g0 i)
    (h286 : ∀ i : Fin 307, i ∉ uncounted21Idx → g0 i ≤ (census307 i).g)
    (h21 : ∀ i ∈ uncounted21Idx, g0 i ≤ uncounted21Bound i)
    (htiling : (∑ i : Fin 307,
      ((Fintype.card LeechAut : ℚ) / (g0 i : ℚ)) *
      (((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ))) ≤ 1) :
    Fintype.card LeechAut = 8315553613086720000 ∧
    (∀ i : Fin 307, g0 i = (census307 i).g) ∧
    (∑ i : Fin 307,
      ((Fintype.card LeechAut : ℚ) / (g0 i : ℚ)) *
      (((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ))) = 1 :=
  Leech4C.Closure.mccullough_prop4_completeness_squeeze g0 hg0_pos h286 h21 htiling
