/-
  Leech4C_GroupIII.lean
  =====================
  Pure-kernel Lean 4.36 proofs for Group III (4 orbits: `#21 A3^8`, `#302 a3^8 a1`,
  `#298 d4 a3^7`, `#301 a4 a3^7`):
    - |O8| = 256 (self-dual Z/4Z octacode)
    - |H8Aut| ≤ 1344 = 8*7*6*4 (affine frame rigidity on extended Hamming code H8)
    - |O8MonAut| ≤ 2688 = 2 * 1344 (mod-2 projection O8MonAut → H8Aut has sign kernel {±1})
    - |O8| * |O8MonAut| ≤ 688128
    - |O8StabPt| ≤ 336 (8 verified cosets from `o8Trans1`)
    - |H8StabPt| ≤ 168 (projected 8 cosets in `H8Aut`)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Leech4CDefs
import Leech4CWitnessData

open scoped BigOperators
open Leech4C

namespace Leech4C.GroupIII

/-! ### Reusable Universal Coset Lower-Bound Lemma -/

/-- If `w : α → G` lands in distinct left cosets of `H ≤ G`, then `|α| * |H| ≤ |G|`. -/
lemma card_mul_le_of_cosets {G : Type*} [Group G] [Fintype G]
    (H : Subgroup G) [Fintype H] {α : Type*} [Fintype α]
    (w : α → G) (hsep : ∀ a b : α, (w a)⁻¹ * w b ∈ H → a = b) :
    Fintype.card α * Fintype.card H ≤ Fintype.card G := by
  let f : α × H → G := fun p => w p.1 * p.2.1
  have hfinj : Function.Injective f := by
    rintro ⟨a, ha⟩ ⟨b, hb⟩ hab
    have hmul : (w a)⁻¹ * w b = ha.1 * hb.1⁻¹ := by
      have h1 : w a * ha.1 = w b * hb.1 := hab
      calc (w a)⁻¹ * w b = (w a)⁻¹ * (w b * hb.1) * hb.1⁻¹ := by
            rw [mul_assoc (w a)⁻¹, mul_assoc (w b), mul_inv_cancel, mul_one]
        _ = (w a)⁻¹ * (w a * ha.1) * hb.1⁻¹ := by rw [← h1]
        _ = ha.1 * hb.1⁻¹ := by rw [← mul_assoc (w a)⁻¹, inv_mul_cancel, one_mul]
    have hmem : (w a)⁻¹ * w b ∈ H := by
      rw [hmul]; exact H.mul_mem ha.2 (H.inv_mem hb.2)
    have heq : a = b := hsep a b hmem
    subst heq
    have h2 : ha.1 = hb.1 := mul_left_cancel hab
    exact Prod.ext rfl (Subtype.ext h2)
  simpa [Fintype.card_prod] using Fintype.card_le_of_injective f hfinj

/-! ### Part 1: Exact Cardinality `|O8| = 256` via Self-Dual Encoding `[I_4 | B]` -/

private def o8Encode (u : Fin 4 → ZMod 4) : Fin 8 → ZMod 4 :=
  fun j => ∑ r : Fin 4, u r * o8GenRow r j

private def o8Decode (c : Fin 8 → ZMod 4) : Fin 4 → ZMod 4 :=
  fun r => c ⟨r.val, by omega⟩

private lemma o8GenRow_left (r j : Fin 4) :
    o8GenRow r ⟨j.val, by omega⟩ = if r = j then 1 else 0 := by
  revert r j; decide +kernel

private lemma o8GenRow_orth (i r : Fin 4) :
    ∑ j : Fin 8, o8GenRow i j * o8GenRow r j = 0 := by
  revert i r; decide +kernel

private lemma o8B_gram_right (k l : Fin 4) :
    ∑ i : Fin 4, o8B i l * o8B i k = if l = k then 3 else 0 := by
  revert k l; decide +kernel

private lemma o8Decode_encode (u : Fin 4 → ZMod 4) : o8Decode (o8Encode u) = u := by
  funext j
  simp only [o8Decode, o8Encode, o8GenRow_left, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

private lemma o8Encode_mem (u : Fin 4 → ZMod 4) : InO8 (o8Encode u) := by
  intro i
  simp only [o8Encode, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro r _
  have hfactor : ∑ j : Fin 8, o8GenRow i j * (u r * o8GenRow r j) =
      u r * ∑ j : Fin 8, o8GenRow i j * o8GenRow r j := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _; ring
  rw [hfactor, o8GenRow_orth, mul_zero]

private lemma o8_eq_encode_of_inO8 {c : Fin 8 → ZMod 4} (hc : InO8 c) :
    c = o8Encode (o8Decode c) := by
  have hsplit : ∀ f : Fin 8 → ZMod 4,
      ∑ j : Fin 8, f j = (∑ r : Fin 4, f ⟨r.val, by omega⟩) +
        (∑ k : Fin 4, f ⟨k.val + 4, by omega⟩) := by
    intro f
    simp only [Fin.sum_univ_eight, Fin.sum_univ_four]
    change f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 =
      (f 0 + f 1 + f 2 + f 3) + (f 4 + f 5 + f 6 + f 7)
    ring
  have hleft : ∀ i : Fin 4, c ⟨i.val, by omega⟩ = -(∑ k : Fin 4, o8B i k * c ⟨k.val + 4, by omega⟩) := by
    intro i
    have hi := hc i
    rw [hsplit] at hi
    have h1 : ∑ r : Fin 4, o8GenRow i ⟨r.val, by omega⟩ * c ⟨r.val, by omega⟩ =
        c ⟨i.val, by omega⟩ := by
      simp only [o8GenRow_left, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ↓reduceIte]
    have h2 : ∑ k : Fin 4, o8GenRow i ⟨k.val + 4, by omega⟩ * c ⟨k.val + 4, by omega⟩ =
        ∑ k : Fin 4, o8B i k * c ⟨k.val + 4, by omega⟩ := by
      apply Finset.sum_congr rfl; intro k _
      have hge : ¬ (k.val + 4 < 4) := by omega
      simp only [o8GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
    rw [h1, h2] at hi
    exact eq_neg_of_add_eq_zero_left hi
  funext j
  by_cases hj : j.val < 4
  · let r : Fin 4 := ⟨j.val, hj⟩
    have hjr : j = ⟨r.val, by omega⟩ := Fin.ext rfl
    rw [hjr]
    exact (congrFun (o8Decode_encode (o8Decode c)) r).symm
  · let k : Fin 4 := ⟨j.val - 4, by omega⟩
    have hjk : j = ⟨k.val + 4, by omega⟩ := Fin.ext (by dsimp [k]; omega)
    rw [hjk]
    simp only [o8Encode, o8Decode]
    have hrow : ∀ i : Fin 4, o8GenRow i ⟨k.val + 4, by omega⟩ = o8B i k := by
      intro i
      have hge : ¬ (k.val + 4 < 4) := by omega
      simp only [o8GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
    simp only [hrow, hleft]
    have hcalc : ∑ i : Fin 4, -(∑ l : Fin 4, o8B i l * c ⟨l.val + 4, by omega⟩) * o8B i k =
        -(∑ l : Fin 4, c ⟨l.val + 4, by omega⟩ * (∑ i : Fin 4, o8B i l * o8B i k)) := by
      simp only [neg_mul, Finset.sum_neg_distrib, Finset.sum_mul]
      rw [Finset.sum_comm]
      congr 1
      apply Finset.sum_congr rfl; intro l _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [hcalc]
    simp only [o8B_gram_right, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have hneg3 : -(c ⟨k.val + 4, by omega⟩ * (3 : ZMod 4)) = c ⟨k.val + 4, by omega⟩ := by
      have : -(3 : ZMod 4) = 1 := by decide +kernel
      calc -(c ⟨k.val + 4, by omega⟩ * (3 : ZMod 4))
          = c ⟨k.val + 4, by omega⟩ * -(3 : ZMod 4) := by ring
        _ = c ⟨k.val + 4, by omega⟩ * 1 := by rw [this]
        _ = c ⟨k.val + 4, by omega⟩ := by ring
    exact hneg3.symm

lemma card_o8 : Fintype.card { x // InO8 x } = 256 := by
  let e : (Fin 4 → ZMod 4) ≃ { x // InO8 x } :=
    { toFun := fun u => ⟨o8Encode u, o8Encode_mem u⟩
      invFun := fun x => o8Decode x.1
      left_inv := o8Decode_encode
      right_inv := fun ⟨c, hc⟩ => Subtype.ext (o8_eq_encode_of_inO8 hc).symm }
  rw [← Fintype.card_congr e, Fintype.card_fun, ZMod.card, Fintype.card_fin]
  decide

/-! ### Part 2: `|H8Aut| ≤ 1344` via Affine Frame Rigidity (`AG(3, 2)`) -/

private def tetIndicator (a b c d : Fin 8) : Fin 8 → ZMod 2 :=
  fun j => if j = a ∨ j = b ∨ j = c ∨ j = d then 1 else 0

private def isH8Tetrad (a b c d : Fin 8) : Bool :=
  decide (a ≠ b ∧ a ≠ c ∧ a ≠ d ∧ b ≠ c ∧ b ≠ d ∧ c ≠ d ∧ InH8 (tetIndicator a b c d))

private def h8Vec (j : Fin 8) : ZMod 2 × ZMod 2 × ZMod 2 :=
  (h8GenRow 1 j, h8GenRow 2 j, h8GenRow 3 j)

private def h8VecInv (v : ZMod 2 × ZMod 2 × ZMod 2) : Fin 8 :=
  match v.1.val, v.2.1.val, v.2.2.val with
  | 0, 0, 0 => 0
  | 1, 0, 0 => 1
  | 0, 1, 0 => 2
  | 0, 0, 1 => 3
  | 1, 1, 1 => 4
  | 0, 1, 1 => 5
  | 1, 0, 1 => 6
  | _, _, _ => 7

private lemma h8VecInv_h8Vec (j : Fin 8) : h8VecInv (h8Vec j) = j := by
  revert j; decide +kernel

private lemma h8Vec_h8VecInv (v : ZMod 2 × ZMod 2 × ZMod 2) : h8Vec (h8VecInv v) = v := by
  revert v; decide +kernel

private def fourthH8 (a b c : Fin 8) : Fin 8 :=
  h8VecInv (h8Vec a + h8Vec b + h8Vec c)

private lemma sum_tetIndicator {f : Fin 8 → ZMod 2} {a b c d : Fin 8}
    (hab : a ≠ b) (hac : a ≠ c) (had : a ≠ d) (hbc : b ≠ c) (hbd : b ≠ d) (hcd : c ≠ d) :
    ∑ j : Fin 8, f j * tetIndicator a b c d j = f a + f b + f c + f d := by
  have hS : Finset.univ.filter (fun j : Fin 8 => j = a ∨ j = b ∨ j = c ∨ j = d) = {a, b, c, d} := by
    ext j; simp
  have h1 : ∑ j : Fin 8, f j * tetIndicator a b c d j =
      ∑ j ∈ ({a, b, c, d} : Finset (Fin 8)), f j := by
    rw [← hS, Finset.sum_filter]
    apply Finset.sum_congr rfl; intro j _
    simp only [tetIndicator]; split_ifs <;> ring
  rw [h1]
  rw [Finset.sum_insert (by simp [hab, hac, had]),
      Finset.sum_insert (by simp [hbc, hbd]),
      Finset.sum_insert (by simp [hcd]),
      Finset.sum_singleton]
  ring

private lemma fourthH8_unique (a b c d : Fin 8) :
    isH8Tetrad a b c d = true → d = fourthH8 a b c := by
  intro h
  simp only [isH8Tetrad, decide_eq_true_eq] at h
  rcases h with ⟨hab, hac, had, hbc, hbd, hcd, hin⟩
  have hr : ∀ r : Fin 4, h8GenRow r a + h8GenRow r b + h8GenRow r c + h8GenRow r d = 0 := by
    intro r; rw [← sum_tetIndicator hab hac had hbc hbd hcd]; exact hin r
  have hz2 : ∀ x y z w : ZMod 2, x + y + z + w = 0 → w = x + y + z := by decide +kernel
  have hveq : h8Vec d = h8Vec a + h8Vec b + h8Vec c := by
    apply Prod.ext
    · exact hz2 _ _ _ _ (hr 1)
    · apply Prod.ext
      · exact hz2 _ _ _ _ (hr 2)
      · exact hz2 _ _ _ _ (hr 3)
  calc d = h8VecInv (h8Vec d) := (h8VecInv_h8Vec d).symm
    _ = h8VecInv (h8Vec a + h8Vec b + h8Vec c) := by rw [hveq]

private lemma fourthH8_ne (a b c : Fin 8)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    fourthH8 a b c ≠ a ∧ fourthH8 a b c ≠ b ∧ fourthH8 a b c ≠ c := by
  have hadd0 : ∀ x : ZMod 2 × ZMod 2 × ZMod 2, x + x = 0 := by decide +kernel
  have hinj : Function.Injective h8Vec := Function.LeftInverse.injective h8VecInv_h8Vec
  have hvf : h8Vec (fourthH8 a b c) = h8Vec a + h8Vec b + h8Vec c := h8Vec_h8VecInv _
  refine ⟨?_, ?_, ?_⟩
  · intro heq
    have h1 : h8Vec b + h8Vec c = 0 := by
      have := congrArg h8Vec heq; rw [hvf] at this
      have h2 : h8Vec a + (h8Vec b + h8Vec c) = h8Vec a + 0 := by
        simpa [add_assoc] using this
      exact add_left_cancel h2
    have hbc' : h8Vec b = h8Vec c := by
      calc h8Vec b = h8Vec b + (h8Vec c + h8Vec c) := by rw [hadd0, add_zero]
        _ = (h8Vec b + h8Vec c) + h8Vec c := by rw [add_assoc]
        _ = h8Vec c := by rw [h1, zero_add]
    exact hbc (hinj hbc')
  · intro heq
    have h1 : h8Vec a + h8Vec c = 0 := by
      have := congrArg h8Vec heq; rw [hvf] at this
      have h2 : h8Vec b + (h8Vec a + h8Vec c) = h8Vec b + 0 := by
        calc h8Vec b + (h8Vec a + h8Vec c) = h8Vec a + h8Vec b + h8Vec c := by
              rcases h8Vec a with ⟨a1, a2, a3⟩; rcases h8Vec b with ⟨b1, b2, b3⟩; rcases h8Vec c with ⟨c1, c2, c3⟩
              refine Prod.ext (by ring) (Prod.ext (by ring) (by ring))
          _ = h8Vec b + 0 := by rw [this, add_zero]
      exact add_left_cancel h2
    have hac' : h8Vec a = h8Vec c := by
      calc h8Vec a = h8Vec a + (h8Vec c + h8Vec c) := by rw [hadd0, add_zero]
        _ = (h8Vec a + h8Vec c) + h8Vec c := by rw [add_assoc]
        _ = h8Vec c := by rw [h1, zero_add]
    exact hac (hinj hac')
  · intro heq
    have h1 : h8Vec a + h8Vec b = 0 := by
      have := congrArg h8Vec heq; rw [hvf] at this
      have h2 : (h8Vec a + h8Vec b) + h8Vec c = 0 + h8Vec c := by simpa using this
      exact add_right_cancel h2
    have hab' : h8Vec a = h8Vec b := by
      calc h8Vec a = h8Vec a + (h8Vec b + h8Vec b) := by rw [hadd0, add_zero]
        _ = (h8Vec a + h8Vec b) + h8Vec b := by rw [add_assoc]
        _ = h8Vec b := by rw [h1, zero_add]
    exact hab (hinj hab')

private lemma isH8Tetrad_fourthH8 (a b c : Fin 8) (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    isH8Tetrad a b c (fourthH8 a b c) = true := by
  have hne := fourthH8_ne a b c hab hac hbc
  simp only [isH8Tetrad, decide_eq_true_eq]
  refine ⟨hab, hac, hne.1.symm, hbc, hne.2.1.symm, hne.2.2.symm, ?_⟩
  intro r
  rw [sum_tetIndicator hab hac hne.1.symm hbc hne.2.1.symm hne.2.2.symm]
  have hvf : h8Vec (fourthH8 a b c) = h8Vec a + h8Vec b + h8Vec c := h8Vec_h8VecInv _
  have h0_sum : ∀ j : Fin 8, h8GenRow 0 j = h8GenRow 1 j + h8GenRow 2 j + h8GenRow 3 j + 1 := by
    decide +kernel
  have hchar2 : ∀ x : ZMod 2, x + x = 0 := by decide +kernel
  have h1 : h8GenRow 1 a + h8GenRow 1 b + h8GenRow 1 c + h8GenRow 1 (fourthH8 a b c) = 0 := by
    have := congrArg Prod.fst hvf
    dsimp [h8Vec] at this
    rw [this]; exact hchar2 _
  have h2 : h8GenRow 2 a + h8GenRow 2 b + h8GenRow 2 c + h8GenRow 2 (fourthH8 a b c) = 0 := by
    have := congrArg (fun t => t.2.1) hvf
    dsimp [h8Vec] at this
    rw [this]; exact hchar2 _
  have h3 : h8GenRow 3 a + h8GenRow 3 b + h8GenRow 3 c + h8GenRow 3 (fourthH8 a b c) = 0 := by
    have := congrArg (fun t => t.2.2) hvf
    dsimp [h8Vec] at this
    rw [this]; exact hchar2 _
  fin_cases r
  · change h8GenRow 0 a + h8GenRow 0 b + h8GenRow 0 c + h8GenRow 0 (fourthH8 a b c) = 0
    simp only [h0_sum]
    have h4 : (1 : ZMod 2) + 1 + 1 + 1 = 0 := by decide
    calc (h8GenRow 1 a + h8GenRow 2 a + h8GenRow 3 a + 1) +
         (h8GenRow 1 b + h8GenRow 2 b + h8GenRow 3 b + 1) +
         (h8GenRow 1 c + h8GenRow 2 c + h8GenRow 3 c + 1) +
         (h8GenRow 1 (fourthH8 a b c) + h8GenRow 2 (fourthH8 a b c) + h8GenRow 3 (fourthH8 a b c) + 1)
        = (h8GenRow 1 a + h8GenRow 1 b + h8GenRow 1 c + h8GenRow 1 (fourthH8 a b c)) +
          (h8GenRow 2 a + h8GenRow 2 b + h8GenRow 2 c + h8GenRow 2 (fourthH8 a b c)) +
          (h8GenRow 3 a + h8GenRow 3 b + h8GenRow 3 c + h8GenRow 3 (fourthH8 a b c)) +
          ((1 : ZMod 2) + 1 + 1 + 1) := by ring
      _ = 0 := by rw [h1, h2, h3, h4]; ring
  · exact h1
  · exact h2
  · exact h3

private lemma frame4_not_tetrad : isH8Tetrad 0 1 2 3 = false := by decide +kernel

private lemma frame4_tetrads :
    isH8Tetrad 0 1 2 7 = true ∧
    isH8Tetrad 0 1 3 6 = true ∧
    isH8Tetrad 0 2 3 5 = true ∧
    isH8Tetrad 1 2 3 4 = true := by decide +kernel

private lemma h8Aut_preserves_tetrad (σ : H8Aut) (a b c d : Fin 8)
    (h : isH8Tetrad a b c d = true) :
    isH8Tetrad (σ.1 a) (σ.1 b) (σ.1 c) (σ.1 d) = true := by
  simp only [isH8Tetrad, decide_eq_true_eq] at h ⊢
  rcases h with ⟨hab, hac, had, hbc, hbd, hcd, hin⟩
  refine ⟨σ.1.injective.ne hab, σ.1.injective.ne hac, σ.1.injective.ne had,
          σ.1.injective.ne hbc, σ.1.injective.ne hbd, σ.1.injective.ne hcd, ?_⟩
  have hfun : tetIndicator (σ.1 a) (σ.1 b) (σ.1 c) (σ.1 d) =
      fun j => tetIndicator a b c d (σ.1.symm j) := by
    funext j
    simp only [tetIndicator]
    have hiff : (j = σ.1 a ∨ j = σ.1 b ∨ j = σ.1 c ∨ j = σ.1 d) ↔
        (σ.1.symm j = a ∨ σ.1.symm j = b ∨ σ.1.symm j = c ∨ σ.1.symm j = d) := by
      simp [Equiv.symm_apply_eq]
    by_cases hp : j = σ.1 a ∨ j = σ.1 b ∨ j = σ.1 c ∨ j = σ.1 d
    · simp [hp, hiff.mp hp]
    · simp [hp, mt hiff.mpr hp]
  rw [hfun]
  exact σ.2 _ hin

private def h8FrameMap (σ : H8Aut) : Fin 8 × Fin 8 × Fin 8 × Fin 8 :=
  (σ.1 0, σ.1 1, σ.1 2, σ.1 3)

private lemma h8FrameMap_inj : Function.Injective h8FrameMap := by
  intro σ₁ σ₂ h
  have h0 : σ₁.1 0 = σ₂.1 0 := congrArg Prod.fst h
  have h1 : σ₁.1 1 = σ₂.1 1 := congrArg (fun t => t.2.1) h
  have h2 : σ₁.1 2 = σ₂.1 2 := congrArg (fun t => t.2.2.1) h
  have h3 : σ₁.1 3 = σ₂.1 3 := congrArg (fun t => t.2.2.2) h
  apply Subtype.ext; ext j
  have hstep : ∀ (x y z w : Fin 8), isH8Tetrad x y z w = true →
      σ₁.1 x = σ₂.1 x → σ₁.1 y = σ₂.1 y → σ₁.1 z = σ₂.1 z → σ₁.1 w = σ₂.1 w := by
    intro x y z w ht hx hy hz
    have e1 := fourthH8_unique _ _ _ _ (h8Aut_preserves_tetrad σ₁ x y z w ht)
    have e2 := fourthH8_unique _ _ _ _ (h8Aut_preserves_tetrad σ₂ x y z w ht)
    rw [e1, e2, hx, hy, hz]
  fin_cases j
  · exact congrArg Fin.val h0
  · exact congrArg Fin.val h1
  · exact congrArg Fin.val h2
  · exact congrArg Fin.val h3
  · exact congrArg Fin.val (hstep 1 2 3 4 frame4_tetrads.2.2.2 h1 h2 h3)
  · exact congrArg Fin.val (hstep 0 2 3 5 frame4_tetrads.2.2.1 h0 h2 h3)
  · exact congrArg Fin.val (hstep 0 1 3 6 frame4_tetrads.2.1 h0 h1 h3)
  · exact congrArg Fin.val (hstep 0 1 2 7 frame4_tetrads.1 h0 h1 h2)

private lemma h8FrameMap_not_tetrad (σ : H8Aut) :
    isH8Tetrad (σ.1 0) (σ.1 1) (σ.1 2) (σ.1 3) = false := by
  by_contra h
  have htrue : isH8Tetrad (σ.1 0) (σ.1 1) (σ.1 2) (σ.1 3) = true := by
    cases hval : isH8Tetrad (σ.1 0) (σ.1 1) (σ.1 2) (σ.1 3)
    · exact absurd hval h
    · rfl
  have hinv := h8Aut_preserves_tetrad σ⁻¹ (σ.1 0) (σ.1 1) (σ.1 2) (σ.1 3) htrue
  have hsimp : (σ⁻¹.1 (σ.1 0), σ⁻¹.1 (σ.1 1), σ⁻¹.1 (σ.1 2), σ⁻¹.1 (σ.1 3)) = (0, 1, 2, 3) := by
    change (σ.1.symm (σ.1 0), σ.1.symm (σ.1 1), σ.1.symm (σ.1 2), σ.1.symm (σ.1 3)) = (0, 1, 2, 3)
    simp
  have h0123 : isH8Tetrad 0 1 2 3 = true := by
    have := congrArg (fun t : Fin 8 × Fin 8 × Fin 8 × Fin 8 => isH8Tetrad t.1 t.2.1 t.2.2.1 t.2.2.2) hsimp
    exact this.symm.trans hinv
  rw [frame4_not_tetrad] at h0123
  exact Bool.false_ne_true h0123

lemma card_h8Aut_le : Fintype.card H8Aut ≤ 1344 := by
  -- Embed H8Aut into the dependent sigma type of valid non-coplanar frames (size 8*7*6*4 = 1344)
  let S1 (a : Fin 8) : Finset (Fin 8) := Finset.univ.erase a
  let S2 (a b : Fin 8) : Finset (Fin 8) := (Finset.univ.erase a).erase b
  let S3 (a b c : Fin 8) : Finset (Fin 8) :=
    (((Finset.univ.erase a).erase b).erase c).erase (fourthH8 a b c)
  let Frame := Σ (a : Fin 8) (b : S1 a) (c : S2 a b.1), S3 a b.1 c.1
  let f : H8Aut → Frame := fun σ =>
    let a := σ.1 0
    let b : S1 a := ⟨σ.1 1, Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide), Finset.mem_univ _⟩⟩
    let c : S2 a b.1 := ⟨σ.1 2, Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide),
      Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩
    let d : S3 a b.1 c.1 := ⟨σ.1 3, by
      refine Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide),
        Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide),
          Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩⟩
      intro heq
      have hnt := h8FrameMap_not_tetrad σ
      have htet : isH8Tetrad (σ.1 0) (σ.1 1) (σ.1 2) (fourthH8 (σ.1 0) (σ.1 1) (σ.1 2)) = true := by
        have hab : σ.1 0 ≠ σ.1 1 := σ.1.injective.ne (by decide)
        have hac : σ.1 0 ≠ σ.1 2 := σ.1.injective.ne (by decide)
        have hbc : σ.1 1 ≠ σ.1 2 := σ.1.injective.ne (by decide)
        exact isH8Tetrad_fourthH8 _ _ _ hab hac hbc
      rw [← heq, hnt] at htet
      exact Bool.false_ne_true htet⟩
    ⟨a, b, c, d⟩
  have hfinj : Function.Injective f := by
    intro σ₁ σ₂ h
    exact h8FrameMap_inj (congrArg (fun x : Frame => (x.1, x.2.1.1, x.2.2.1.1, x.2.2.2.1)) h)
  have hcard : Fintype.card Frame = 1344 := by
    have hS1 : ∀ a : Fin 8, (S1 a).card = 7 := by
      intro a; simp [S1, Finset.card_erase_of_mem]
    have hS2 : ∀ (a : Fin 8) (b : S1 a), (S2 a b.1).card = 6 := by
      intro a b
      have hmem : b.1 ∈ S1 a := b.2
      rw [Finset.card_erase_of_mem hmem, hS1]
    have hS3 : ∀ (a : Fin 8) (b : S1 a) (c : S2 a b.1), (S3 a b.1 c.1).card = 4 := by
      intro a b c
      have hne_ba : b.1 ≠ a := (Finset.mem_erase.mp b.2).1
      have hne_cb : c.1 ≠ b.1 := (Finset.mem_erase.mp c.2).1
      have hne_ca : c.1 ≠ a := (Finset.mem_erase.mp (Finset.mem_erase.mp c.2).2).1
      have hf := fourthH8_ne a b.1 c.1 hne_ba.symm hne_ca.symm hne_cb.symm
      have hc_mem : c.1 ∈ S2 a b.1 := c.2
      have h4_mem : fourthH8 a b.1 c.1 ∈ (S2 a b.1).erase c.1 :=
        Finset.mem_erase.mpr ⟨hf.2.2, Finset.mem_erase.mpr ⟨hf.2.1,
          Finset.mem_erase.mpr ⟨hf.1, Finset.mem_univ _⟩⟩⟩
      change (((S2 a b.1).erase c.1).erase (fourthH8 a b.1 c.1)).card = 4
      rw [Finset.card_erase_of_mem h4_mem, Finset.card_erase_of_mem hc_mem, hS2]
    simp only [Frame, Fintype.card_sigma, Fintype.card_coe]
    simp only [hS3, Finset.sum_const, Finset.card_univ, Fintype.card_coe, hS2, smul_eq_mul,
      hS1, Fintype.card_fin]
  have hle := Fintype.card_le_of_injective f hfinj
  omega

/-! ### Part 3: Mod-2 Projection `O8MonAut → H8Aut` & Sign Kernel `{±1}` (`|O8MonAut| ≤ 2688`) -/

private def mod2Vec (w : Fin 8 → ZMod 4) : Fin 8 → ZMod 2 :=
  fun j => ((w j).val : ZMod 2)

private lemma mod2_hom_add (x y : ZMod 4) : (((x + y).val : ℕ) : ZMod 2) = (x.val : ZMod 2) + (y.val : ZMod 2) := by
  revert x y; decide +kernel

private lemma mod2_hom_mul (x y : ZMod 4) : (((x * y).val : ℕ) : ZMod 2) = (x.val : ZMod 2) * (y.val : ZMod 2) := by
  revert x y; decide +kernel

private lemma mod2_unit (u : (ZMod 4)ˣ) : (((u : ZMod 4).val : ℕ) : ZMod 2) = 1 := by
  revert u; decide +kernel

private lemma mod2_sum {ι : Type*} (s : Finset ι) (f : ι → ZMod 4) :
    (((∑ i ∈ s, f i).val : ℕ) : ZMod 2) = ∑ i ∈ s, ((f i).val : ZMod 2) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, mod2_hom_add, ih]

private lemma inH8_of_inO8 {w : Fin 8 → ZMod 4} (hw : InO8 w) : InH8 (mod2Vec w) := by
  intro i
  have hi := hw i
  have h0 : (((∑ j : Fin 8, o8GenRow i j * w j).val : ℕ) : ZMod 2) = 0 := by rw [hi]; rfl
  rw [mod2_sum] at h0
  simpa only [mod2_hom_mul, h8GenRow, mod2Vec] using h0

private def liftH8ToO8 (c : Fin 8 → ZMod 2) : Fin 8 → ZMod 4 :=
  o8Encode (fun r : Fin 4 => ((c ⟨r.val, by omega⟩).val : ZMod 4))

private lemma h8_eq_mod2_lift {c : Fin 8 → ZMod 2} (hc : InH8 c) :
    mod2Vec (liftH8ToO8 c) = c := by
  have hH8_eq : ∀ c₁ c₂ : Fin 8 → ZMod 2, InH8 c₁ → InH8 c₂ →
      (∀ r : Fin 4, c₁ ⟨r.val, by omega⟩ = c₂ ⟨r.val, by omega⟩) → c₁ = c₂ := by
    intro c₁ c₂ h1 h2 hleft
    have hstep : ∀ d : Fin 8 → ZMod 2, InH8 d →
        (∀ r : Fin 4, d ⟨r.val, by omega⟩ = 0) → d = 0 := by
      intro d hd hdl
      have hsplit : ∀ i : Fin 4, ∑ k : Fin 4, ((o8B i k).val : ZMod 2) * d ⟨k.val + 4, by omega⟩ = 0 := by
        intro i
        have hi := hd i
        have hs : ∑ j : Fin 8, h8GenRow i j * d j =
            (∑ r : Fin 4, h8GenRow i ⟨r.val, by omega⟩ * d ⟨r.val, by omega⟩) +
            (∑ k : Fin 4, h8GenRow i ⟨k.val + 4, by omega⟩ * d ⟨k.val + 4, by omega⟩) := by
          simp only [Fin.sum_univ_eight, Fin.sum_univ_four]
          change h8GenRow i 0 * d 0 + h8GenRow i 1 * d 1 + h8GenRow i 2 * d 2 + h8GenRow i 3 * d 3 +
            h8GenRow i 4 * d 4 + h8GenRow i 5 * d 5 + h8GenRow i 6 * d 6 + h8GenRow i 7 * d 7 =
            (h8GenRow i 0 * d 0 + h8GenRow i 1 * d 1 + h8GenRow i 2 * d 2 + h8GenRow i 3 * d 3) +
            (h8GenRow i 4 * d 4 + h8GenRow i 5 * d 5 + h8GenRow i 6 * d 6 + h8GenRow i 7 * d 7)
          ring
        rw [hs] at hi
        have hz : ∑ r : Fin 4, h8GenRow i ⟨r.val, by omega⟩ * d ⟨r.val, by omega⟩ = 0 := by
          apply Finset.sum_eq_zero; intro r _; rw [hdl r, mul_zero]
        rw [hz, zero_add] at hi
        have hrow : ∀ k : Fin 4, h8GenRow i ⟨k.val + 4, by omega⟩ = ((o8B i k).val : ZMod 2) := by
          intro k; have hge : ¬ (k.val + 4 < 4) := by omega
          simp only [h8GenRow, o8GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
        simpa only [hrow] using hi
      have hB2 : ∀ k l : Fin 4, ∑ i : Fin 4, ((o8B i l).val : ZMod 2) * ((o8B i k).val : ZMod 2) =
          if l = k then 1 else 0 := by decide +kernel
      funext j
      by_cases hj : j.val < 4
      · exact hdl ⟨j.val, hj⟩
      · let k : Fin 4 := ⟨j.val - 4, by omega⟩
        have hjk : j = ⟨k.val + 4, by omega⟩ := Fin.ext (by dsimp [k]; omega)
        rw [hjk]
        have hcomb : ∑ i : Fin 4, ((o8B i k).val : ZMod 2) *
            (∑ l : Fin 4, ((o8B i l).val : ZMod 2) * d ⟨l.val + 4, by omega⟩) = 0 := by
          apply Finset.sum_eq_zero; intro i _; rw [hsplit i, mul_zero]
        have hrearr : ∑ i : Fin 4, ((o8B i k).val : ZMod 2) *
            (∑ l : Fin 4, ((o8B i l).val : ZMod 2) * d ⟨l.val + 4, by omega⟩) =
            ∑ l : Fin 4, d ⟨l.val + 4, by omega⟩ *
              (∑ i : Fin 4, ((o8B i l).val : ZMod 2) * ((o8B i k).val : ZMod 2)) := by
          simp only [Finset.mul_sum]; rw [Finset.sum_comm]
          apply Finset.sum_congr rfl; intro l _
          apply Finset.sum_congr rfl; intro i _; ring
        rw [hrearr] at hcomb
        simpa only [hB2, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
          ↓reduceIte, Pi.zero_apply] using hcomb
    have hdiff : InH8 (c₁ - c₂) := by
      intro i
      simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, h1 i, h2 i, sub_self]
    have hdiff0 := hstep (c₁ - c₂) hdiff (fun r => by simp [hleft r])
    exact sub_eq_zero.mp hdiff0
  apply hH8_eq _ _ (inH8_of_inO8 (o8Encode_mem _)) hc
  intro r
  have hdec := congrFun (o8Decode_encode (fun r : Fin 4 => ((c ⟨r.val, by omega⟩).val : ZMod 4))) r
  change (((o8Decode (liftH8ToO8 c) r).val : ℕ) : ZMod 2) = c ⟨r.val, by omega⟩
  dsimp only [liftH8ToO8]
  rw [hdec]
  have hcast : ∀ z : ZMod 2, ((((z.val : ZMod 4).val : ℕ) : ZMod 2)) = z := by decide +kernel
  exact hcast _

private def o8Proj (g : O8MonAut) : H8Aut :=
  ⟨g.1.perm, by
    intro c hc
    have hmem : InO8 (o8Action g.1 (liftH8ToO8 c)) := g.2 _ (o8Encode_mem _)
    have hmod := inH8_of_inO8 hmem
    have heq : mod2Vec (o8Action g.1 (liftH8ToO8 c)) = fun j => c (g.1.perm.symm j) := by
      funext j
      simp only [mod2Vec, o8Action, mod2_hom_mul, mod2_unit, one_mul]
      exact congrFun (h8_eq_mod2_lift hc) (g.1.perm.symm j)
    rwa [heq] at hmod⟩

private lemma o8_sign_kernel_const {g : O8MonAut} (hp : g.1.perm = 1) :
    ∀ j : Fin 8, g.1.diag j = g.1.diag 0 := by
  have hrow_mem : ∀ r : Fin 4, InO8 (o8GenRow r) := by
    intro r
    have : o8GenRow r = o8Encode (fun k => if k = r then 1 else 0) := by
      funext j; simp [o8Encode]
    rw [this]; exact o8Encode_mem _
  have hsymm1 : ∀ x : Fin 8, ((1 : Equiv.Perm (Fin 8)).symm) x = x := fun _ => rfl
  have hrow_eq : ∀ r : Fin 4, o8Action g.1 (o8GenRow r) =
      o8Encode (fun k => if k = r then (g.1.diag ⟨r.val, by omega⟩ : ZMod 4) else 0) := by
    intro r
    have hmem := g.2 _ (hrow_mem r)
    have heq := o8_eq_encode_of_inO8 hmem
    rw [heq]; congr 1; funext k
    simp only [o8Decode, o8Action, hp, hsymm1, o8GenRow_left]
    by_cases hkr : k = r
    · subst hkr; simp
    · have hrk : r ≠ k := Ne.symm hkr; simp [hkr, hrk]
  have hcoord : ∀ (r k : Fin 4),
      (g.1.diag ⟨k.val + 4, by omega⟩ : ZMod 4) * o8B r k =
      (g.1.diag ⟨r.val, by omega⟩ : ZMod 4) * o8B r k := by
    intro r k
    have hc := congrFun (hrow_eq r) ⟨k.val + 4, by omega⟩
    have hge : ¬ (k.val + 4 < 4) := by omega
    simp only [o8Action, hp, hsymm1, o8Encode, o8GenRow, hge,
      ↓reduceDIte, Nat.add_sub_cancel, Fin.eta, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte] at hc
    exact hc
  have hunit_eq : ∀ u v : (ZMod 4)ˣ, (u : ZMod 4) = (v : ZMod 4) → u = v := fun _ _ h => Units.ext h
  have hcancel1 : ∀ u v : (ZMod 4)ˣ, (u : ZMod 4) * 1 = (v : ZMod 4) * 1 → u = v := by
    intro u v h; apply hunit_eq; simpa using h
  have hcancel3 : ∀ u v : (ZMod 4)ˣ, (u : ZMod 4) * 3 = (v : ZMod 4) * 3 → u = v := by
    intro u v h; revert u v h; decide +kernel
  have h50 : g.1.diag 5 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 1)
  have h60 : g.1.diag 6 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 2)
  have h70 : g.1.diag 7 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 3)
  have h61 : g.1.diag 6 = g.1.diag 1 := hcancel1 _ _ (hcoord 1 2)
  have h41 : g.1.diag 4 = g.1.diag 1 := hcancel1 _ _ (hcoord 1 0)
  have h72 : g.1.diag 7 = g.1.diag 2 := hcancel1 _ _ (hcoord 2 3)
  have h53 : g.1.diag 5 = g.1.diag 3 := hcancel1 _ _ (hcoord 3 1)
  have h10 : g.1.diag 1 = g.1.diag 0 := h61.symm.trans h60
  have h40 : g.1.diag 4 = g.1.diag 0 := h41.trans h10
  have h20 : g.1.diag 2 = g.1.diag 0 := h72.symm.trans h70
  have h30 : g.1.diag 3 = g.1.diag 0 := h53.symm.trans h50
  intro j
  fin_cases j
  · rfl
  · exact h10
  · exact h20
  · exact h30
  · exact h40
  · exact h50
  · exact h60
  · exact h70

lemma card_o8MonAut_le : Fintype.card O8MonAut ≤ 2688 := by
  let f : O8MonAut → H8Aut × (ZMod 4)ˣ := fun g => (o8Proj g, g.1.diag 0)
  have hfinj : Function.Injective f := by
    intro g₁ g₂ h
    have hp : g₁.1.perm = g₂.1.perm := congrArg (fun p => p.1.1) h
    have hd0 : g₁.1.diag 0 = g₂.1.diag 0 := congrArg Prod.snd h
    let q : O8MonAut := g₁⁻¹ * g₂
    have hqp : q.1.perm = 1 := by
      change g₁.1.perm⁻¹ * g₂.1.perm = 1
      rw [hp, inv_mul_cancel]
    have hqc := o8_sign_kernel_const hqp
    have hq0 : q.1.diag (g₁.1.perm.symm 0) = 1 := by
      change (g₁.1.diag (g₁.1.perm (g₁.1.perm.symm 0)))⁻¹ * g₂.1.diag (g₁.1.perm (g₁.1.perm.symm 0)) = 1
      simp [hd0]
    have hqall : ∀ j : Fin 8, q.1.diag j = 1 := by
      intro j
      calc q.1.diag j = q.1.diag 0 := hqc j
        _ = q.1.diag (g₁.1.perm.symm 0) := (hqc _).symm
        _ = 1 := hq0
    have hq1 : q = 1 := by
      apply Subtype.ext; apply MonPerm.ext
      · exact hqp
      · funext j; exact hqall j
    exact inv_mul_eq_one.mp hq1
  have hle := Fintype.card_le_of_injective f hfinj
  rw [Fintype.card_prod] at hle
  have hu : Fintype.card (ZMod 4)ˣ = 2 := by decide +kernel
  have hh8 := card_h8Aut_le
  rw [hu] at hle
  omega

/-! ### Part 4: Point Stabilizers `O8StabPt ≤ 336` & `H8StabPt ≤ 168` via `o8Trans1` -/

private def mkO8WitnessRaw (k : Fin 8) : Array Nat × Array Nat :=
  Leech4C.Witness.o8Trans1.getD k.val (#[], #[])

private def o8WitPermFn (k : Fin 8) (i : Fin 8) : Fin 8 :=
  ⟨(mkO8WitnessRaw k).1.getD i.val 0 % 8, Nat.mod_lt _ (by decide)⟩

private def o8WitDiagFn (k : Fin 8) (i : Fin 8) : (ZMod 4)ˣ :=
  if (mkO8WitnessRaw k).2.getD i.val 1 == 3 then ⟨3, 3, by decide, by decide⟩ else 1

private def o8WitInvFn (k : Fin 8) (j : Fin 8) : Fin 8 :=
  match (List.finRange 8).find? (fun i => (mkO8WitnessRaw k).1.getD i.val 0 == j.val) with
  | some i => i
  | none => 0

private lemma o8WitPerm_left (k : Fin 8) (i : Fin 8) :
    o8WitInvFn k (o8WitPermFn k i) = i := by
  revert k i; decide +kernel

private lemma o8WitPerm_right (k : Fin 8) (j : Fin 8) :
    o8WitPermFn k (o8WitInvFn k j) = j := by
  revert k j; decide +kernel

private def o8WitMon (k : Fin 8) : MonPerm 8 (ZMod 4)ˣ :=
  ⟨⟨o8WitPermFn k, o8WitInvFn k, o8WitPerm_left k, o8WitPerm_right k⟩, o8WitDiagFn k⟩

private lemma o8WitMon_preserves_rows (k : Fin 8) (r : Fin 4) :
    InO8 (o8Action (o8WitMon k) (o8GenRow r)) := by
  revert k r; decide +kernel

private lemma o8Action_linear (g : MonPerm 8 (ZMod 4)ˣ) (u : Fin 4 → ZMod 4) :
    o8Action g (o8Encode u) = fun j => ∑ r : Fin 4, u r * o8Action g (o8GenRow r) j := by
  funext j
  simp only [o8Action, o8Encode, Finset.mul_sum]
  apply Finset.sum_congr rfl; intro r _; ring

private lemma o8WitMon_mem (k : Fin 8) : o8WitMon k ∈ O8MonAut := by
  intro c hc
  rw [o8_eq_encode_of_inO8 hc, o8Action_linear]
  intro i
  have hrearr : ∑ j : Fin 8, o8GenRow i j * (∑ r : Fin 4, o8Decode c r * o8Action (o8WitMon k) (o8GenRow r) j) =
      ∑ r : Fin 4, o8Decode c r * (∑ j : Fin 8, o8GenRow i j * o8Action (o8WitMon k) (o8GenRow r) j) := by
    simp only [Finset.mul_sum]; rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro r _
    apply Finset.sum_congr rfl; intro j _; ring
  rw [hrearr]
  apply Finset.sum_eq_zero; intro r _
  rw [o8WitMon_preserves_rows k r i, mul_zero]

private def o8Wit (k : Fin 8) : O8MonAut := ⟨o8WitMon k, o8WitMon_mem k⟩

private lemma o8Wit_perm0 (k : Fin 8) : (o8Wit k).1.perm 0 = k := by
  revert k; decide +kernel

lemma card_o8StabPt_le : Fintype.card O8StabPt ≤ 336 := by
  have h := card_mul_le_of_cosets O8StabPt o8Wit (by
    intro a b hab
    have h0 : ((o8Wit a)⁻¹ * o8Wit b).1.perm 0 = 0 := hab
    change (o8Wit a).1.perm.symm ((o8Wit b).1.perm 0) = 0 at h0
    rw [o8Wit_perm0 b] at h0
    have h1 := (Equiv.symm_apply_eq (o8Wit a).1.perm).mp h0
    rw [o8Wit_perm0 a] at h1
    exact h1.symm)
  rw [Fintype.card_fin] at h
  have htot := card_o8MonAut_le
  omega

lemma card_h8StabPt_le : Fintype.card H8StabPt ≤ 168 := by
  have h := card_mul_le_of_cosets H8StabPt (fun k : Fin 8 => o8Proj (o8Wit k)) (by
    intro a b hab
    have h0 : ((o8Proj (o8Wit a))⁻¹ * o8Proj (o8Wit b)).1 0 = 0 := hab
    change (o8Wit a).1.perm.symm ((o8Wit b).1.perm 0) = 0 at h0
    rw [o8Wit_perm0 b] at h0
    have h1 := (Equiv.symm_apply_eq (o8Wit a).1.perm).mp h0
    rw [o8Wit_perm0 a] at h1
    exact h1.symm)
  rw [Fintype.card_fin] at h
  have htot := card_h8Aut_le
  omega

/-- Combined Group III theorem matching `Leech4CSpec.groupIII_4orbits_bounds`. -/
theorem groupIII_4orbits_bounds :
    Fintype.card { x // InO8 x } = 256 ∧
    Fintype.card H8Aut ≤ 1344 ∧
    Fintype.card O8MonAut ≤ 2688 ∧
    Fintype.card { x // InO8 x } * Fintype.card O8MonAut ≤ 688128 ∧
    Fintype.card O8StabPt ≤ 336 ∧
    Fintype.card H8StabPt ≤ 168 := by
  have h1 := card_o8
  have h2 := card_h8Aut_le
  have h3 := card_o8MonAut_le
  have h5 := card_o8StabPt_le
  have h6 := card_h8StabPt_le
  refine ⟨h1, h2, h3, ?_, h5, h6⟩
  rw [h1]; omega

end Leech4C.GroupIII
