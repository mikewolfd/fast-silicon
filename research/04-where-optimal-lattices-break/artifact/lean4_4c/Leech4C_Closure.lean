/-
  Leech4C_Closure.lean
  ====================
  Pure-kernel Lean 4.36 proofs for Pillars 9a, 9b, 9c:
    - `all_21_uncounted_bounds_match_census`: binds all 21 concrete group upper bounds from
      Groups I–V directly to the 21 uncounted entries of `census307`.
    - `census_307_vol_sum_and_21_share`: proves the exact 307-orbit volume-sum identity
      `∑_{i:307} svol(i)/g(i) = 74613 = 24! / |Co_0|` and exact 21-orbit share `719 / 162792`
      via exact `ℕ` common-denominator `D = 8,315,553,613,086,720,000` (`decide +kernel`).
    - `mccullough_prop4_completeness_squeeze`: combines `co0_order_ge`, all 21 proved group
      upper bounds, the 286 small-orbit bounds, and `∑ V_i ≤ 1` to force exact equality on
      `|LeechAut| = 8,315,553,613,086,720,000`, all 307 stabilizer orders `g0 i = (census307 i).g`,
      and `∑ V_i = 1`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Leech4CDefs
import Leech4C_GroupI
import Leech4C_GroupII
import Leech4C_GroupIII
import Leech4C_GroupIV
import Leech4C_GroupV
import Leech4C_Co0

open scoped BigOperators
open Leech4C

namespace Leech4C.Closure

/-! ### Pillar 9a: Unified Binding of All 21 Uncounted Orbits -/

lemma uncounted21Idx_card : uncounted21Idx.card = 21 := by
  decide +kernel

private lemma census307_chunk0 (i : Fin 307) (h : i.val < 64) :
    census307 i = censusChunk0[i.val]'(by rw [censusChunk0_len]; exact h) := by
  simp only [census307, List.get_eq_getElem, census307List]
  have h0 : i.val < censusChunk0.length := by rw [censusChunk0_len]; exact h
  have h01 : i.val < (censusChunk0 ++ censusChunk1).length := by
    simp only [List.length_append, censusChunk0_len, censusChunk1_len]; omega
  have h012 : i.val < ((censusChunk0 ++ censusChunk1) ++ censusChunk2).length := by
    simp only [List.length_append, censusChunk0_len, censusChunk1_len, censusChunk2_len]; omega
  have h0123 : i.val < (((censusChunk0 ++ censusChunk1) ++ censusChunk2) ++ censusChunk3).length := by
    simp only [List.length_append, censusChunk0_len, censusChunk1_len, censusChunk2_len, censusChunk3_len]; omega
  rw [List.getElem_append_left h0123, List.getElem_append_left h012,
      List.getElem_append_left h01, List.getElem_append_left h0]

private lemma census307_chunk4 (i : Fin 307) (h : 256 ≤ i.val) :
    census307 i = censusChunk4[i.val - 256]'(by rw [censusChunk4_len]; omega) := by
  simp only [census307, List.get_eq_getElem, census307List]
  have hlen : (((censusChunk0 ++ censusChunk1) ++ censusChunk2) ++ censusChunk3).length = 256 := by
    simp only [List.length_append, censusChunk0_len, censusChunk1_len, censusChunk2_len, censusChunk3_len]
  rw [List.getElem_append_right (by rw [hlen]; exact h)]
  simp only [hlen]

private lemma census307_g_chunk0 (i : Fin 307) (k N : ℕ) (hk : i.val = k) (hlt : k < 64)
    (heq : (censusChunk0[k]'(by rw [censusChunk0_len]; exact hlt)).g = N) :
    (census307 i).g = N := by
  rw [census307_chunk0 i (by omega)]
  simpa only [hk] using heq

private lemma census307_g_chunk4 (i : Fin 307) (k N : ℕ) (hk : i.val = k) (hge : 256 ≤ k) (hlt : k - 256 < 51)
    (heq : (censusChunk4[k - 256]'(by rw [censusChunk4_len]; exact hlt)).g = N) :
    (census307 i).g = N := by
  rw [census307_chunk4 i (by omega)]
  simpa only [hk] using heq

private lemma card_mul_le_of_fintype {α β : Type*} (i₁ i₂ : Fintype α) (j₁ j₂ : Fintype β) {N : ℕ}
    (h : @Fintype.card α i₂ * @Fintype.card β j₂ ≤ N) :
    @Fintype.card α i₁ * @Fintype.card β j₁ ≤ N := by
  rwa [Subsingleton.elim i₁ i₂, Subsingleton.elim j₁ j₂]

private lemma card_le_of_fintype {α : Type*} (i₁ i₂ : Fintype α) {N : ℕ}
    (h : @Fintype.card α i₂ ≤ N) :
    @Fintype.card α i₁ ≤ N := by
  rwa [Subsingleton.elim i₁ i₂]

theorem all_21_uncounted_bounds_match_census :
    uncounted21Idx.card = 21 ∧
    ∀ i ∈ uncounted21Idx, uncounted21Bound i ≤ (census307 i).g := by
  refine ⟨uncounted21Idx_card, ?_⟩
  have hI   := Leech4C.GroupI.groupI_5orbits_bounds
  have hII  := Leech4C.GroupII.groupII_4orbits_bounds
  have hIII := Leech4C.GroupIII.groupIII_4orbits_bounds
  have hIV  := Leech4C.GroupIV.groupIV_6orbits_bounds
  have hV   := Leech4C.GroupV.groupV_2orbits_bounds
  intro i hi
  simp only [uncounted21Idx, List.mem_toFinset, uncounted21List, List.mem_cons,
    List.not_mem_nil, or_false] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · -- idx 17: #18 A5^4 D4
    rw [census307_g_chunk0 _ 17 3456 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_mul_le_of_fintype _ _ _ _ hV.2.2.1
  · -- idx 18: #19 D4^6
    rw [census307_g_chunk0 _ 18 138240 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_mul_le_of_fintype _ _ _ _ hIV.2.2.1
  · -- idx 19: #20 A4^6
    rw [census307_g_chunk0 _ 19 30000 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_mul_le_of_fintype _ _ _ _ hV.2.2.2.2.2
  · -- idx 20: #21 A3^8
    rw [census307_g_chunk0 _ 20 688128 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_mul_le_of_fintype _ _ _ _ hIII.2.2.2.1
  · -- idx 21: #22 A2^12
    rw [census307_g_chunk0 _ 21 138568320 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_mul_le_of_fintype _ _ _ _ hII.2.2.1
  · -- idx 22: #23 A1^24
    rw [census307_g_chunk0 _ 22 1002795171840 rfl (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hI.2.1
  · -- idx 287: #288 d5 d4^5
    rw [census307_g_chunk4 _ 287 120 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIV.2.2.2.2.1
  · -- idx 292: #293 a5 a2^10
    rw [census307_g_chunk4 _ 292 720 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hII.2.2.2.2
  · -- idx 293: #294 d4^6 a1
    rw [census307_g_chunk4 _ 293 2160 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIV.2.1
  · -- idx 294: #295 d4^5 a2 a1^3
    rw [census307_g_chunk4 _ 294 360 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIV.2.2.2.1
  · -- idx 295: #296 d4^4 a3 a1^6
    rw [census307_g_chunk4 _ 295 144 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIV.2.2.2.2.2.1
  · -- idx 296: #297 d4^4 a1^9
    rw [census307_g_chunk4 _ 296 432 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIV.2.2.2.2.2.2
  · -- idx 297: #298 d4 a3^7
    rw [census307_g_chunk4 _ 297 336 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIII.2.2.2.2.1
  · -- idx 298: #299 d4 a1^21
    rw [census307_g_chunk4 _ 298 120960 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hI.2.2.2.2
  · -- idx 300: #301 a4 a3^7
    rw [census307_g_chunk4 _ 300 168 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIII.2.2.2.2.2
  · -- idx 301: #302 a3^8 a1
    rw [census307_g_chunk4 _ 301 2688 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hIII.2.2.1
  · -- idx 302: #303 a3 a2^11
    rw [census307_g_chunk4 _ 302 7920 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hII.2.2.2.1
  · -- idx 303: #304 a3 a1^22
    rw [census307_g_chunk4 _ 303 887040 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hI.2.2.2.1
  · -- idx 304: #305 a2^12 a1
    rw [census307_g_chunk4 _ 304 190080 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hII.2.1
  · -- idx 305: #306 a2 a1^23
    rw [census307_g_chunk4 _ 305 10200960 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ hI.2.2.1
  · -- idx 306: #307 a1^25
    rw [census307_g_chunk4 _ 306 244823040 rfl (by decide) (by decide) rfl]
    simp only [uncounted21Bound]; exact card_le_of_fintype _ _ (le_of_eq hI.1)

/-! ### Pillar 9b: Exact 307-Orbit Volume Sum (`74613`) & 21-Orbit Share (`719 / 162792`) -/

def co0OrderNat : ℕ := 8315553613086720000

private def allCensusValid : List CensusOrbit → Bool
  | [] => true
  | o :: os => decide (0 < o.g ∧ 0 < o.svol ∧ co0OrderNat % o.g = 0) && allCensusValid os

private def scaledVolSum : List CensusOrbit → ℕ
  | [] => 0
  | o :: os => o.svol * (co0OrderNat / o.g) + scaledVolSum os

private def scaledVol21Sum : List (Fin 307) → ℕ
  | [] => 0
  | i :: is => (census307 i).svol * (co0OrderNat / (census307 i).g) + scaledVol21Sum is

private lemma allCensusValid_check : allCensusValid census307List = true := by
  decide +kernel

private lemma scaledVolSum_check : scaledVolSum census307List = 74613 * co0OrderNat := by
  decide +kernel

private lemma scaledVol21Sum_check :
    scaledVol21Sum uncounted21List * 162792 = 719 * (74613 * co0OrderNat) := by
  decide +kernel

private lemma uncounted21List_nodup : uncounted21List.Nodup := by
  decide +kernel

private lemma allCensusValid_mem {l : List CensusOrbit} (h : allCensusValid l = true)
    {o : CensusOrbit} (ho : o ∈ l) : 0 < o.g ∧ 0 < o.svol ∧ co0OrderNat % o.g = 0 := by
  induction l with
  | nil => cases ho
  | cons a as ih =>
    simp only [allCensusValid, Bool.and_eq_true, decide_eq_true_eq] at h
    rcases List.mem_cons.mp ho with rfl | hmem
    · exact h.1
    · exact ih h.2 hmem

lemma census307_valid (i : Fin 307) :
    0 < (census307 i).g ∧ 0 < (census307 i).svol ∧ co0OrderNat % (census307 i).g = 0 := by
  apply allCensusValid_mem allCensusValid_check
  exact List.get_mem _ _

private lemma rat_div_mul_D (o : CensusOrbit) (hpos : 0 < o.g) (hmod : co0OrderNat % o.g = 0) :
    ((o.svol : ℚ) / (o.g : ℚ)) * (co0OrderNat : ℚ) =
      ((o.svol * (co0OrderNat / o.g) : ℕ) : ℚ) := by
  have hdvd : o.g ∣ co0OrderNat := Nat.dvd_of_mod_eq_zero hmod
  have hmul : o.g * (co0OrderNat / o.g) = co0OrderNat := Nat.mul_div_cancel' hdvd
  have hgnz : (o.g : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hpos)
  have hq : (o.g : ℚ) * ((co0OrderNat / o.g : ℕ) : ℚ) = (co0OrderNat : ℚ) := by
    have h := congrArg (fun n : ℕ => (n : ℚ)) hmul
    simpa only [Nat.cast_mul] using h
  push_cast
  field_simp [hgnz]
  rw [mul_assoc, hq]

private lemma list_rat_sum_mul_D (l : List CensusOrbit) (h : allCensusValid l = true) :
    (l.map (fun o => (o.svol : ℚ) / (o.g : ℚ))).sum * (co0OrderNat : ℚ) =
      (scaledVolSum l : ℚ) := by
  induction l with
  | nil => simp [scaledVolSum]
  | cons a as ih =>
    simp only [allCensusValid, Bool.and_eq_true, decide_eq_true_eq] at h
    simp only [List.map_cons, List.sum_cons, add_mul, scaledVolSum, Nat.cast_add]
    rw [rat_div_mul_D a h.1.1 h.1.2.2, ih h.2]

private lemma fin307_sum_eq_list_map {α : Type*} [AddCommMonoid α] (f : CensusOrbit → α) :
    (∑ i : Fin 307, f (census307 i)) = (census307List.map f).sum := by
  rw [Fin.sum_univ_def]
  have hlen := census307List_len
  have heq : (List.finRange 307).map (fun i : Fin 307 => f (census307 i)) = census307List.map f := by
    apply List.ext_getElem
    · simp [hlen]
    · intro n hn1 hn2
      simp [census307]
  rw [heq]

private lemma list_21_rat_sum_mul_D (l : List (Fin 307)) :
    (l.map (fun i => ((census307 i).svol : ℚ) / ((census307 i).g : ℚ))).sum * (co0OrderNat : ℚ) =
      (scaledVol21Sum l : ℚ) := by
  induction l with
  | nil => simp [scaledVol21Sum]
  | cons a as ih =>
    have hv := census307_valid a
    simp only [List.map_cons, List.sum_cons, add_mul, scaledVol21Sum, Nat.cast_add]
    rw [rat_div_mul_D (census307 a) hv.1 hv.2.2, ih]

theorem census_307_vol_sum_and_21_share :
    (∑ i : Fin 307, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) = 74613 ∧
    (∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) / 74613 =
      719 / 162792 := by
  have hD_ne : (co0OrderNat : ℚ) ≠ 0 := by norm_num [co0OrderNat]
  have htot : (∑ i : Fin 307, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) = 74613 := by
    apply mul_right_cancel₀ hD_ne
    rw [fin307_sum_eq_list_map (fun o => (o.svol : ℚ) / (o.g : ℚ)),
        list_rat_sum_mul_D census307List allCensusValid_check, scaledVolSum_check]
    push_cast; rfl
  refine ⟨htot, ?_⟩
  have h21_list : (∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) =
      (uncounted21List.map (fun i => ((census307 i).svol : ℚ) / ((census307 i).g : ℚ))).sum := by
    rw [uncounted21Idx, List.sum_toFinset _ uncounted21List_nodup]
  have h21_mul : (∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) *
      (co0OrderNat : ℚ) = (scaledVol21Sum uncounted21List : ℚ) := by
    rw [h21_list, list_21_rat_sum_mul_D]
  have h21_eq : ((scaledVol21Sum uncounted21List : ℚ) * 162792) =
      719 * (74613 * (co0OrderNat : ℚ)) := by
    have h := congrArg (fun n : ℕ => (n : ℚ)) scaledVol21Sum_check
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using h
  have h21_val : (∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) *
      162792 = 719 * 74613 := by
    apply mul_right_cancel₀ hD_ne
    calc ((∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) * 162792) *
          (co0OrderNat : ℚ)
        = ((∑ i ∈ uncounted21Idx, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ)) *
          (co0OrderNat : ℚ)) * 162792 := by ring
      _ = (scaledVol21Sum uncounted21List : ℚ) * 162792 := by rw [h21_mul]
      _ = 719 * (74613 * (co0OrderNat : ℚ)) := h21_eq
      _ = (719 * 74613) * (co0OrderNat : ℚ) := by ring
  linarith

/-! ### Pillar 9c: McCullough Prop. 4 Completeness Squeeze -/

private lemma co0_mul_74613_eq_fact24 : co0OrderNat * 74613 = Nat.factorial 24 := by
  decide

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
      (((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ))) = 1 := by
  have hCo0_ge : co0OrderNat ≤ Fintype.card LeechAut := Leech4C.Co0.co0_order_ge
  have hg_le : ∀ i : Fin 307, g0 i ≤ (census307 i).g := by
    intro i
    by_cases hi : i ∈ uncounted21Idx
    · exact (h21 i hi).trans (all_21_uncounted_bounds_match_census.2 i hi)
    · exact h286 i hi
  let lhs : Fin 307 → ℚ := fun i =>
    ((co0OrderNat : ℚ) / ((census307 i).g : ℚ)) * (((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ))
  let rhs : Fin 307 → ℚ := fun i =>
    ((Fintype.card LeechAut : ℚ) / (g0 i : ℚ)) * (((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ))
  have hfact_pos : (0 : ℚ) < (Nat.factorial 24 : ℚ) :=
    Nat.cast_pos.mpr (Nat.factorial_pos 24)
  have hterm_le : ∀ i : Fin 307, lhs i ≤ rhs i := by
    intro i
    have hv := census307_valid i
    have hgi_pos : (0 : ℚ) < ((census307 i).g : ℚ) := Nat.cast_pos.mpr hv.1
    have hg0i_pos : (0 : ℚ) < (g0 i : ℚ) := Nat.cast_pos.mpr (hg0_pos i)
    have hsv_pos : (0 : ℚ) < ((census307 i).svol : ℚ) := Nat.cast_pos.mpr hv.2.1
    have hsvf_nonneg : (0 : ℚ) ≤ ((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ) :=
      le_of_lt (div_pos hsv_pos hfact_pos)
    have hfrac : (co0OrderNat : ℚ) / ((census307 i).g : ℚ) ≤
        (Fintype.card LeechAut : ℚ) / (g0 i : ℚ) := by
      rw [div_le_div_iff₀ hgi_pos hg0i_pos]
      have hnat : co0OrderNat * g0 i ≤ Fintype.card LeechAut * (census307 i).g :=
        Nat.mul_le_mul hCo0_ge (hg_le i)
      simpa only [Nat.cast_mul] using (Nat.cast_le (α := ℚ)).mpr hnat
    exact mul_le_mul_of_nonneg_right hfrac hsvf_nonneg
  have hlhs_sum : ∑ i : Fin 307, lhs i = 1 := by
    have hfact : ((co0OrderNat : ℚ) * 74613) = (Nat.factorial 24 : ℚ) := by
      have h := congrArg (fun n : ℕ => (n : ℚ)) co0_mul_74613_eq_fact24
      simpa only [Nat.cast_mul, Nat.cast_ofNat] using h
    have hrearr : ∑ i : Fin 307, lhs i =
        ((co0OrderNat : ℚ) / (Nat.factorial 24 : ℚ)) *
          ∑ i : Fin 307, ((census307 i).svol : ℚ) / ((census307 i).g : ℚ) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _
      dsimp only [lhs]; ring
    rw [hrearr, census_307_vol_sum_and_21_share.1]
    have hfnz : (Nat.factorial 24 : ℚ) ≠ 0 := ne_of_gt hfact_pos
    rw [div_mul_eq_mul_div, hfact, div_self hfnz]
  have hsum_le : ∑ i : Fin 307, lhs i ≤ ∑ i : Fin 307, rhs i :=
    Finset.sum_le_sum (fun i _ => hterm_le i)
  have hsum_eq : ∑ i : Fin 307, rhs i = 1 := by linarith
  have hsum_eq_lhs : ∑ i : Fin 307, lhs i = ∑ i : Fin 307, rhs i := by linarith
  have hall_eq : ∀ i : Fin 307, lhs i = rhs i := by
    have h := (Finset.sum_eq_sum_iff_of_le (fun i _ => hterm_le i)).mp hsum_eq_lhs
    exact fun i => h i (Finset.mem_univ i)
  have hcross : ∀ i : Fin 307, co0OrderNat * g0 i = Fintype.card LeechAut * (census307 i).g := by
    intro i
    have hv := census307_valid i
    have hgi_ne : ((census307 i).g : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hv.1)
    have hg0i_ne : (g0 i : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt (hg0_pos i))
    have hsvf_ne : ((census307 i).svol : ℚ) / (Nat.factorial 24 : ℚ) ≠ 0 :=
      ne_of_gt (div_pos (Nat.cast_pos.mpr hv.2.1) hfact_pos)
    have h1 := mul_right_cancel₀ hsvf_ne (hall_eq i)
    have h2 : (co0OrderNat : ℚ) * (g0 i : ℚ) = (Fintype.card LeechAut : ℚ) * ((census307 i).g : ℚ) := by
      have hdiv := h1
      field_simp [hgi_ne, hg0i_ne] at hdiv
      linarith
    exact (Nat.cast_inj (R := ℚ)).mp (by simpa only [Nat.cast_mul] using h2)
  have hCo0_eq : Fintype.card LeechAut = co0OrderNat := by
    have h0 := hcross 0
    have h1 : co0OrderNat * g0 0 ≤ Fintype.card LeechAut * g0 0 := Nat.mul_le_mul_right _ hCo0_ge
    have h2 : Fintype.card LeechAut * g0 0 ≤ Fintype.card LeechAut * (census307 0).g :=
      Nat.mul_le_mul_left _ (hg_le 0)
    have heq : co0OrderNat * g0 0 = Fintype.card LeechAut * g0 0 := by omega
    exact (Nat.mul_right_cancel (hg0_pos 0) heq).symm
  have hg_eq : ∀ i : Fin 307, g0 i = (census307 i).g := by
    intro i
    have hi := hcross i
    rw [hCo0_eq] at hi
    exact Nat.mul_left_cancel (by decide : 0 < co0OrderNat) hi
  exact ⟨hCo0_eq, hg_eq, hsum_eq⟩

end Leech4C.Closure
