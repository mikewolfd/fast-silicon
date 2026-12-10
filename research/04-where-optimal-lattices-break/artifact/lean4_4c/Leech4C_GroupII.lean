/-
  Leech4C_GroupII.lean
  ====================
  Pure-kernel Lean 4.36 proofs for Group II (4 orbits: `#22 A2^12`, `#305 a2^12 a1`,
  `#303 a3 a2^11`, `#293 a5 a2^10`):
    - `|G12| = 729` (self-dual `[12, 6, 6]_3` ternary Golay code)
    - `|G12MonAut| ≤ 190080 = 2 * 12*11*10*9*8` via pure-algebraic sign-kernel `{±1}` +
      5-point rigidity using the 5 1-factor involutions `τ_0..τ_4` on `{5,6,7,8,9,10}`
    - `|G12| * |G12MonAut| ≤ 138568320`
    - `|G12StabPtSign| ≤ 7920` (24 verified cosets from `±1 × g12Trans1`)
    - `|G12StabSignedPair| ≤ 720` (unordered signed pair `{(0,+1),(1,+1)}`, `≅ S_6`)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Leech4CDefs
import Leech4CWitnessData

open scoped BigOperators
open Leech4C

namespace Leech4C.GroupII

private lemma card_mul_le_of_cosets {G : Type*} [Group G] [Fintype G]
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

/-! ### Part 1: Exact Cardinality `|G12| = 729` via Self-Dual Encoding `[I_6 | H]` -/

private def g12Encode (u : Fin 6 → ZMod 3) : Fin 12 → ZMod 3 :=
  fun j => ∑ r : Fin 6, u r * g12GenRow r j

private def g12Decode (c : Fin 12 → ZMod 3) : Fin 6 → ZMod 3 :=
  fun r => c ⟨r.val, by omega⟩

private lemma g12GenRow_left (r j : Fin 6) :
    g12GenRow r ⟨j.val, by omega⟩ = if r = j then 1 else 0 := by
  revert r j; decide +kernel

private lemma g12GenRow_orth (i r : Fin 6) :
    ∑ j : Fin 12, g12GenRow i j * g12GenRow r j = 0 := by
  revert i r; decide +kernel

private lemma g12H_gram (k l : Fin 6) :
    ∑ i : Fin 6, g12H i l * g12H i k = if l = k then 2 else 0 := by
  revert k l; decide +kernel

private lemma g12Decode_encode (u : Fin 6 → ZMod 3) : g12Decode (g12Encode u) = u := by
  funext j
  simp only [g12Decode, g12Encode, g12GenRow_left, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

private lemma g12Encode_mem (u : Fin 6 → ZMod 3) : InG12 (g12Encode u) := by
  intro i
  simp only [g12Encode, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero
  intro r _
  have hfactor : ∑ j : Fin 12, g12GenRow i j * (u r * g12GenRow r j) =
      u r * ∑ j : Fin 12, g12GenRow i j * g12GenRow r j := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl; intro j _; ring
  rw [hfactor, g12GenRow_orth, mul_zero]

private lemma sum_fin12_split (f : Fin 12 → ZMod 3) :
    ∑ j : Fin 12, f j = (∑ r : Fin 6, f ⟨r.val, by omega⟩) +
      (∑ k : Fin 6, f ⟨k.val + 6, by omega⟩) := by
  have h12 : ∑ j : Fin 12, f j =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 := by
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
        Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
        Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_one]
    change f 0 + (f 1 + (f 2 + (f 3 + (f 4 + (f 5 + (f 6 + (f 7 + (f 8 + (f 9 + (f 10 + f 11)))))))))) = _
    ring
  have h6a : ∑ r : Fin 6, f ⟨r.val, by omega⟩ = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 := by
    rw [Fin.sum_univ_six]; rfl
  have h6b : ∑ k : Fin 6, f ⟨k.val + 6, by omega⟩ = f 6 + f 7 + f 8 + f 9 + f 10 + f 11 := by
    rw [Fin.sum_univ_six]; rfl
  rw [h12, h6a, h6b]; ring

private lemma g12_left_eq_neg_H_right {c : Fin 12 → ZMod 3} (hc : InG12 c) (i : Fin 6) :
    c ⟨i.val, by omega⟩ = -(∑ k : Fin 6, g12H i k * c ⟨k.val + 6, by omega⟩) := by
  have hi := hc i
  rw [sum_fin12_split] at hi
  have h1 : ∑ r : Fin 6, g12GenRow i ⟨r.val, by omega⟩ * c ⟨r.val, by omega⟩ =
      c ⟨i.val, by omega⟩ := by
    simp only [g12GenRow_left, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte]
  have h2 : ∑ k : Fin 6, g12GenRow i ⟨k.val + 6, by omega⟩ * c ⟨k.val + 6, by omega⟩ =
      ∑ k : Fin 6, g12H i k * c ⟨k.val + 6, by omega⟩ := by
    apply Finset.sum_congr rfl; intro k _
    have hge : ¬ (k.val + 6 < 6) := by omega
    simp only [g12GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
  rw [h1, h2] at hi
  exact eq_neg_of_add_eq_zero_left hi

private lemma g12_eq_encode_of_inG12 {c : Fin 12 → ZMod 3} (hc : InG12 c) :
    c = g12Encode (g12Decode c) := by
  funext j
  by_cases hj : j.val < 6
  · let r : Fin 6 := ⟨j.val, hj⟩
    have hjr : j = ⟨r.val, by omega⟩ := Fin.ext rfl
    rw [hjr]
    exact (congrFun (g12Decode_encode (g12Decode c)) r).symm
  · let k : Fin 6 := ⟨j.val - 6, by omega⟩
    have hjk : j = ⟨k.val + 6, by omega⟩ := Fin.ext (by dsimp [k]; omega)
    rw [hjk]
    simp only [g12Encode, g12Decode]
    have hrow : ∀ i : Fin 6, g12GenRow i ⟨k.val + 6, by omega⟩ = g12H i k := by
      intro i
      have hge : ¬ (k.val + 6 < 6) := by omega
      simp only [g12GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta]
    have hrew : ∑ i : Fin 6, c ⟨i.val, by omega⟩ * g12GenRow i ⟨k.val + 6, by omega⟩ =
        ∑ i : Fin 6, -(∑ l : Fin 6, g12H i l * c ⟨l.val + 6, by omega⟩) * g12H i k := by
      apply Finset.sum_congr rfl; intro i _
      rw [hrow i, g12_left_eq_neg_H_right hc i]
    rw [hrew]
    have hcalc : ∑ i : Fin 6, -(∑ l : Fin 6, g12H i l * c ⟨l.val + 6, by omega⟩) * g12H i k =
        -(∑ l : Fin 6, c ⟨l.val + 6, by omega⟩ * (∑ i : Fin 6, g12H i l * g12H i k)) := by
      simp only [neg_mul, Finset.sum_neg_distrib, Finset.sum_mul]
      apply congrArg Neg.neg
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro l _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [hcalc]
    simp only [g12H_gram, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    have hneg2 : -(c ⟨k.val + 6, by omega⟩ * (2 : ZMod 3)) = c ⟨k.val + 6, by omega⟩ := by
      have : -(2 : ZMod 3) = 1 := by decide
      calc -(c ⟨k.val + 6, by omega⟩ * (2 : ZMod 3))
          = c ⟨k.val + 6, by omega⟩ * -(2 : ZMod 3) := by ring
        _ = c ⟨k.val + 6, by omega⟩ * 1 := by rw [this]
        _ = c ⟨k.val + 6, by omega⟩ := by ring
    exact hneg2.symm

lemma card_g12 : Fintype.card { x // InG12 x } = 729 := by
  let e : (Fin 6 → ZMod 3) ≃ { x // InG12 x } :=
    { toFun := fun u => ⟨g12Encode u, g12Encode_mem u⟩
      invFun := fun x => g12Decode x.1
      left_inv := g12Decode_encode
      right_inv := fun ⟨c, hc⟩ => Subtype.ext (g12_eq_encode_of_inG12 hc).symm }
  rw [← Fintype.card_congr e, Fintype.card_fun, ZMod.card, Fintype.card_fin]
  decide

/-! ### Part 2: Sign Kernel `{±1}` & 5-Point Rigidity (`|G12MonAut| ≤ 190080`) -/

private lemma g12_sign_kernel_const {g : G12MonAut} (hp : g.1.perm = 1) :
    ∀ j : Fin 12, g.1.diag j = g.1.diag 0 := by
  have hsymm1 : ∀ x : Fin 12, ((1 : Equiv.Perm (Fin 12)).symm) x = x := fun _ => rfl
  have hrow_mem : ∀ r : Fin 6, InG12 (g12GenRow r) := by
    intro r
    have : g12GenRow r = g12Encode (fun k => if k = r then 1 else 0) := by
      funext j; simp [g12Encode]
    rw [this]; exact g12Encode_mem _
  have hrow_eq : ∀ r : Fin 6, g12Action g.1 (g12GenRow r) =
      g12Encode (fun k => if k = r then (g.1.diag ⟨r.val, by omega⟩ : ZMod 3) else 0) := by
    intro r
    have hmem := g.2 _ (hrow_mem r)
    rw [g12_eq_encode_of_inG12 hmem]
    congr 1; funext k
    simp only [g12Decode, g12Action, hp, hsymm1, g12GenRow_left]
    by_cases hkr : k = r
    · subst hkr; simp
    · have hrk : r ≠ k := Ne.symm hkr; simp [hkr, hrk]
  have hcoord : ∀ (r k : Fin 6),
      (g.1.diag ⟨k.val + 6, by omega⟩ : ZMod 3) * g12H r k =
      (g.1.diag ⟨r.val, by omega⟩ : ZMod 3) * g12H r k := by
    intro r k
    have hc := congrFun (hrow_eq r) ⟨k.val + 6, by omega⟩
    have hge : ¬ (k.val + 6 < 6) := by omega
    simp only [g12Action, hp, hsymm1, g12Encode, g12GenRow, hge,
      ↓reduceDIte, Nat.add_sub_cancel, Fin.eta, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ↓reduceIte] at hc
    exact hc
  have hcancel1 : ∀ u v : (ZMod 3)ˣ, (u : ZMod 3) * 1 = (v : ZMod 3) * 1 → u = v := by
    intro u v h; apply Units.ext; simpa using h
  have h70 : g.1.diag 7 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 1)
  have h80 : g.1.diag 8 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 2)
  have h90 : g.1.diag 9 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 3)
  have h100 : g.1.diag 10 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 4)
  have h110 : g.1.diag 11 = g.1.diag 0 := hcancel1 _ _ (hcoord 0 5)
  have h81 : g.1.diag 8 = g.1.diag 1 := hcancel1 _ _ (hcoord 1 2)
  have h61 : g.1.diag 6 = g.1.diag 1 := hcancel1 _ _ (hcoord 1 0)
  have h62 : g.1.diag 6 = g.1.diag 2 := hcancel1 _ _ (hcoord 2 0)
  have h63 : g.1.diag 6 = g.1.diag 3 := hcancel1 _ _ (hcoord 3 0)
  have h64 : g.1.diag 6 = g.1.diag 4 := hcancel1 _ _ (hcoord 4 0)
  have h65 : g.1.diag 6 = g.1.diag 5 := hcancel1 _ _ (hcoord 5 0)
  have h10 : g.1.diag 1 = g.1.diag 0 := h81.symm.trans h80
  have h60 : g.1.diag 6 = g.1.diag 0 := h61.trans h10
  have h20 : g.1.diag 2 = g.1.diag 0 := h62.symm.trans h60
  have h30 : g.1.diag 3 = g.1.diag 0 := h63.symm.trans h60
  have h40 : g.1.diag 4 = g.1.diag 0 := h64.symm.trans h60
  have h50 : g.1.diag 5 = g.1.diag 0 := h65.symm.trans h60
  intro j; fin_cases j
  · rfl
  · exact h10
  · exact h20
  · exact h30
  · exact h40
  · exact h50
  · exact h60
  · exact h70
  · exact h80
  · exact h90
  · exact h100
  · exact h110

/-- The 5 fixed-point-free 1-factor involutions `τ_0..τ_4` on `{5, 6, 7, 8, 9, 10}`. -/
private def tauG12 (k : Fin 5) (x : Fin 12) : Fin 12 :=
  match k.val, x.val with
  | 0, 5 => 6  | 0, 6 => 5  | 0, 8 => 9  | 0, 9 => 8  | 0, 7 => 10 | 0, 10 => 7
  | 1, 5 => 7  | 1, 7 => 5  | 1, 6 => 9  | 1, 9 => 6  | 1, 8 => 10 | 1, 10 => 8
  | 2, 5 => 8  | 2, 8 => 5  | 2, 6 => 7  | 2, 7 => 6  | 2, 9 => 10 | 2, 10 => 9
  | 3, 5 => 9  | 3, 9 => 5  | 3, 7 => 8  | 3, 8 => 7  | 3, 6 => 10 | 3, 10 => 6
  | 4, 5 => 10 | 4, 10 => 5 | 4, 6 => 8  | 4, 8 => 6  | 4, 7 => 9  | 4, 9 => 7
  | _, _ => x

private def fin5To12 (j : Fin 5) : Fin 12 := Fin.castLE (by decide) j
private def fin5To6 (j : Fin 5) : Fin 6 := Fin.castLE (by decide) j
private def fin5Shift6 (j : Fin 5) : Fin 12 := ⟨j.val + 6, by omega⟩

private lemma g12_det_pair_check (k m1 m2 : Fin 5) (a b : ZMod 3) :
    m1 ≠ m2 → a ≠ 0 → b ≠ 0 →
    g12H (fin5To6 k) (fin5To6 m1) * a + g12H (fin5To6 k) (fin5To6 m2) * b = 0 →
    g12H 5 (fin5To6 m1) * a + g12H 5 (fin5To6 m2) * b = 0 →
    fin5Shift6 m2 = tauG12 k (fin5Shift6 m1) := by
  have hfin : ∀ (k m1 m2 : Fin 5) (a b : Fin 3),
      m1 ≠ m2 → (a.val : ZMod 3) ≠ 0 → (b.val : ZMod 3) ≠ 0 →
      g12H (fin5To6 k) (fin5To6 m1) * (a.val : ZMod 3) +
        g12H (fin5To6 k) (fin5To6 m2) * (b.val : ZMod 3) = 0 →
      g12H 5 (fin5To6 m1) * (a.val : ZMod 3) + g12H 5 (fin5To6 m2) * (b.val : ZMod 3) = 0 →
      fin5Shift6 m2 = tauG12 k (fin5Shift6 m1) := by decide +kernel
  have ha : ((a.val : ℕ) : ZMod 3) = a := ZMod.natCast_zmod_val a
  have hb : ((b.val : ℕ) : ZMod 3) = b := ZMod.natCast_zmod_val b
  intro h1 h2 h3 h4 h5
  exact hfin k m1 m2 ⟨a.val, ZMod.val_lt a⟩ ⟨b.val, ZMod.val_lt b⟩ h1
    (by simpa [ha] using h2) (by simpa [hb] using h3)
    (by simpa [ha, hb] using h4) (by simpa [ha, hb] using h5)

private lemma g12_unique_H0 {c : Fin 12 → ZMod 3} (hc : InG12 c) (x : Fin 12)
    (hx5 : 5 ≤ x.val)
    (h04 : ∀ j : Fin 5, c (fin5To12 j) ≠ 0)
    (hsupp : ∀ j : Fin 12, 5 ≤ j.val → j ≠ x → c j = 0) :
    x = 11 := by
  by_cases hx5eq : x.val = 5
  · have h0 := g12_left_eq_neg_H_right hc 0
    have hsum0 : ∑ k : Fin 6, g12H 0 k * c ⟨k.val + 6, by omega⟩ = 0 := by
      apply Finset.sum_eq_zero; intro k _
      have hne : (⟨k.val + 6, by omega⟩ : Fin 12) ≠ x := fun h => by
        have := congrArg Fin.val h; dsimp at this; omega
      rw [hsupp ⟨k.val + 6, by omega⟩ (by dsimp; omega) hne, mul_zero]
    rw [hsum0, neg_zero] at h0
    exact absurd h0 (h04 0)
  · let m : Fin 6 := ⟨x.val - 6, by omega⟩
    have hxm : (⟨m.val + 6, by omega⟩ : Fin 12) = x := Fin.ext (by dsimp [m]; omega)
    have hleft_m : ∀ i : Fin 6, c ⟨i.val, by omega⟩ = -(g12H i m * c x) := by
      intro i
      rw [g12_left_eq_neg_H_right hc i]
      congr 1
      have hsingle : ∀ k : Fin 6, k ≠ m → g12H i k * c ⟨k.val + 6, by omega⟩ = 0 := by
        intro k hkm
        have hne : (⟨k.val + 6, by omega⟩ : Fin 12) ≠ x := fun h => by
          apply hkm; apply Fin.ext
          have := congrArg Fin.val (h.trans hxm.symm); dsimp at this; omega
        rw [hsupp ⟨k.val + 6, by omega⟩ (by dsimp; omega) hne, mul_zero]
      rw [Finset.sum_eq_single m (fun k _ hkm => hsingle k hkm) (fun h => absurd (Finset.mem_univ m) h)]
      rw [congrArg c hxm]
    have hdiag0 : ∀ r : Fin 6, g12H r r = 0 := by decide +kernel
    have hcm0 : c ⟨m.val, by omega⟩ = 0 := by rw [hleft_m m, hdiag0 m, zero_mul, neg_zero]
    by_cases hm5 : m.val < 5
    · exact absurd hcm0 (h04 ⟨m.val, hm5⟩)
    · apply Fin.ext; dsimp [m] at hm5; omega

private lemma g12_tau_pair {c : Fin 12 → ZMod 3} (hc : InG12 c) (k : Fin 5) (a b : Fin 12)
    (ha : 5 ≤ a.val ∧ a.val ≤ 10) (hb : 5 ≤ b.val ∧ b.val ≤ 10) (hab : a ≠ b)
    (hck : c (fin5To12 k) = 0)
    (hc11 : c 11 = 0)
    (h04 : ∀ j : Fin 5, j ≠ k → c (fin5To12 j) ≠ 0)
    (hca : c a ≠ 0) (hcb : c b ≠ 0)
    (hsupp : ∀ j : Fin 12, 5 ≤ j.val → j.val ≤ 10 → j ≠ a → j ≠ b → c j = 0) :
    b = tauG12 k a := by
  have hdiag0 : ∀ r : Fin 6, g12H r r = 0 := by decide +kernel
  by_cases ha5 : a.val = 5
  · have ha_eq : a = 5 := Fin.ext ha5
    have hb6 : 6 ≤ b.val := by
      have : b.val ≠ 5 := fun h => hab (Fin.ext (by omega))
      omega
    let m : Fin 5 := ⟨b.val - 6, by omega⟩
    have hbm : fin5Shift6 m = b := Fin.ext (by dsimp [fin5Shift6, m]; omega)
    have hleft_m : ∀ i : Fin 6, c ⟨i.val, by omega⟩ = -(g12H i (fin5To6 m) * c b) := by
      intro i
      rw [g12_left_eq_neg_H_right hc i]
      congr 1
      have hsingle : ∀ l : Fin 6, l ≠ fin5To6 m → g12H i l * c ⟨l.val + 6, by omega⟩ = 0 := by
        intro l hlm
        by_cases hl5 : l.val = 5
        · have hl11 : (⟨l.val + 6, by omega⟩ : Fin 12) = 11 := Fin.ext (by dsimp; omega)
          rw [congrArg c hl11, hc11, mul_zero]
        · have hne_a : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ a := fun h => by
            have := congrArg Fin.val h; dsimp at this; omega
          have hne_b : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ b := fun h => by
            apply hlm; apply Fin.ext
            have := congrArg Fin.val (h.trans hbm.symm); dsimp [fin5Shift6, fin5To6] at this ⊢; omega
          rw [hsupp ⟨l.val + 6, by omega⟩ (by dsimp; omega) (by dsimp; omega) hne_a hne_b, mul_zero]
      rw [Finset.sum_eq_single (fin5To6 m) (fun l _ hlm => hsingle l hlm)
        (fun h => absurd (Finset.mem_univ _) h)]
      have hcb_eq : c ⟨(fin5To6 m).val + 6, by omega⟩ = c b := congrArg c hbm
      rw [hcb_eq]
    have hcm0 : c (fin5To12 m) = 0 := by
      have h := hleft_m (fin5To6 m)
      rw [hdiag0 _, zero_mul, neg_zero] at h; exact h
    have hmk : m = k := by by_contra hne; exact h04 m hne hcm0
    have hbt : b = fin5Shift6 k := by rw [← hbm, hmk]
    have htau : ∀ r : Fin 5, fin5Shift6 r = tauG12 r 5 := by decide +kernel
    rw [ha_eq, hbt]; exact htau k
  · by_cases hb5 : b.val = 5
    · have hb_eq : b = 5 := Fin.ext hb5
      have ha6 : 6 ≤ a.val := by omega
      let m : Fin 5 := ⟨a.val - 6, by omega⟩
      have ham : fin5Shift6 m = a := Fin.ext (by dsimp [fin5Shift6, m]; omega)
      have hleft_m : ∀ i : Fin 6, c ⟨i.val, by omega⟩ = -(g12H i (fin5To6 m) * c a) := by
        intro i
        rw [g12_left_eq_neg_H_right hc i]
        congr 1
        have hsingle : ∀ l : Fin 6, l ≠ fin5To6 m → g12H i l * c ⟨l.val + 6, by omega⟩ = 0 := by
          intro l hlm
          by_cases hl5 : l.val = 5
          · have hl11 : (⟨l.val + 6, by omega⟩ : Fin 12) = 11 := Fin.ext (by dsimp; omega)
            rw [congrArg c hl11, hc11, mul_zero]
          · have hne_b : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ b := fun h => by
              have := congrArg Fin.val h; dsimp at this; omega
            have hne_a : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ a := fun h => by
              apply hlm; apply Fin.ext
              have := congrArg Fin.val (h.trans ham.symm); dsimp [fin5Shift6, fin5To6] at this ⊢; omega
            rw [hsupp ⟨l.val + 6, by omega⟩ (by dsimp; omega) (by dsimp; omega) hne_a hne_b, mul_zero]
        rw [Finset.sum_eq_single (fin5To6 m) (fun l _ hlm => hsingle l hlm)
          (fun h => absurd (Finset.mem_univ _) h)]
        have hca_eq : c ⟨(fin5To6 m).val + 6, by omega⟩ = c a := congrArg c ham
        rw [hca_eq]
      have hcm0 : c (fin5To12 m) = 0 := by
        have h := hleft_m (fin5To6 m)
        rw [hdiag0 _, zero_mul, neg_zero] at h; exact h
      have hmk : m = k := by by_contra hne; exact h04 m hne hcm0
      have hat : a = fin5Shift6 k := by rw [← ham, hmk]
      have htau : ∀ r : Fin 5, 5 = tauG12 r (fin5Shift6 r) := by decide +kernel
      rw [hb_eq, hat]; exact htau k
    · have ha6 : 6 ≤ a.val := by omega
      have hb6 : 6 ≤ b.val := by omega
      have hc5 : c 5 = 0 := hsupp 5 (by decide) (by decide) (fun h => ha5 (congrArg Fin.val h).symm)
        (fun h => hb5 (congrArg Fin.val h).symm)
      let m1 : Fin 5 := ⟨a.val - 6, by omega⟩
      let m2 : Fin 5 := ⟨b.val - 6, by omega⟩
      have ham1 : fin5Shift6 m1 = a := Fin.ext (by dsimp [fin5Shift6, m1]; omega)
      have hbm2 : fin5Shift6 m2 = b := Fin.ext (by dsimp [fin5Shift6, m2]; omega)
      have hm12 : m1 ≠ m2 := fun h => hab (by rw [← ham1, ← hbm2, h])
      have hleft_2 : ∀ i : Fin 6, c ⟨i.val, by omega⟩ =
          -(g12H i (fin5To6 m1) * c a + g12H i (fin5To6 m2) * c b) := by
        intro i
        rw [g12_left_eq_neg_H_right hc i]
        congr 1
        let l1 : Fin 6 := fin5To6 m1
        let l2 : Fin 6 := fin5To6 m2
        have hl12 : l1 ≠ l2 := fun h => hm12 (Fin.ext (congrArg (fun x : Fin 6 => x.val) h))
        have hzero : ∀ l : Fin 6, l ≠ l1 → l ≠ l2 → g12H i l * c ⟨l.val + 6, by omega⟩ = 0 := by
          intro l h1 h2
          by_cases hl5 : l.val = 5
          · have hl11 : (⟨l.val + 6, by omega⟩ : Fin 12) = 11 := Fin.ext (by dsimp; omega)
            rw [congrArg c hl11, hc11, mul_zero]
          · have hne_a : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ a := fun h => by
              apply h1; apply Fin.ext
              have := congrArg Fin.val (h.trans ham1.symm); dsimp [l1, fin5Shift6, fin5To6] at this ⊢; omega
            have hne_b : (⟨l.val + 6, by omega⟩ : Fin 12) ≠ b := fun h => by
              apply h2; apply Fin.ext
              have := congrArg Fin.val (h.trans hbm2.symm); dsimp [l2, fin5Shift6, fin5To6] at this ⊢; omega
            rw [hsupp ⟨l.val + 6, by omega⟩ (by dsimp; omega) (by dsimp; omega) hne_a hne_b, mul_zero]
        have hsum_pair : ∑ l : Fin 6, g12H i l * c ⟨l.val + 6, by omega⟩ =
            ∑ l ∈ ({l1, l2} : Finset (Fin 6)), g12H i l * c ⟨l.val + 6, by omega⟩ := by
          symm
          apply Finset.sum_subset (Finset.subset_univ _)
          intro l _ hlnot
          simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hlnot
          exact hzero l hlnot.1 hlnot.2
        rw [hsum_pair, Finset.sum_pair hl12]
        have hca_eq : c ⟨l1.val + 6, by omega⟩ = c a := congrArg c ham1
        have hcb_eq : c ⟨l2.val + 6, by omega⟩ = c b := congrArg c hbm2
        rw [hca_eq, hcb_eq]
      have heqk : g12H (fin5To6 k) (fin5To6 m1) * c a +
          g12H (fin5To6 k) (fin5To6 m2) * c b = 0 := by
        have h := hleft_2 (fin5To6 k)
        change c (fin5To12 k) = _ at h
        rw [hck] at h; exact neg_eq_zero.mp h.symm
      have heq5 : g12H 5 (fin5To6 m1) * c a +
          g12H 5 (fin5To6 m2) * c b = 0 := by
        have h := hleft_2 5
        change c 5 = _ at h
        rw [hc5] at h; exact neg_eq_zero.mp h.symm
      rw [← ham1, ← hbm2]
      exact g12_det_pair_check k m1 m2 (c a) (c b) hm12 hca hcb heqk heq5

private def mkU6 (a0 a1 a2 a3 a4 a5 : ZMod 3) : Fin 6 → ZMod 3
  | ⟨0, _⟩ => a0 | ⟨1, _⟩ => a1 | ⟨2, _⟩ => a2
  | ⟨3, _⟩ => a3 | ⟨4, _⟩ => a4 | ⟨5, _⟩ => a5

private lemma unit_mul_ne_zero (u : (ZMod 3)ˣ) {z : ZMod 3} (hz : z ≠ 0) : (u : ZMod 3) * z ≠ 0 := by
  have h : ∀ (u : (ZMod 3)ˣ) (a : Fin 3), (a.val : ZMod 3) ≠ 0 → (u : ZMod 3) * (a.val : ZMod 3) ≠ 0 := by
    decide +kernel
  have hz' : ((z.val : ℕ) : ZMod 3) = z := ZMod.natCast_zmod_val z
  simpa [hz'] using h u ⟨z.val, ZMod.val_lt z⟩ (by simpa [hz'] using hz)

private lemma g12_fix5_perm_eq_one (g : G12MonAut)
    (h0 : g.1.perm 0 = 0) (h1 : g.1.perm 1 = 1) (h2 : g.1.perm 2 = 2)
    (h3 : g.1.perm 3 = 3) (h4 : g.1.perm 4 = 4) : g.1.perm = 1 := by
  have hfix : ∀ j : Fin 5, g.1.perm (fin5To12 j) = fin5To12 j := by
    intro j; fin_cases j <;> assumption
  have hfix_symm : ∀ j : Fin 5, g.1.perm.symm (fin5To12 j) = fin5To12 j := by
    intro j; exact (Equiv.symm_apply_eq g.1.perm).mpr (hfix j).symm
  have hge5 : ∀ x : Fin 12, 5 ≤ x.val → 5 ≤ (g.1.perm x).val := by
    intro x hx
    by_contra hlt
    have hlt5 : (g.1.perm x).val < 5 := by omega
    let j : Fin 5 := ⟨(g.1.perm x).val, hlt5⟩
    have hj : g.1.perm x = g.1.perm (fin5To12 j) := by rw [hfix j]; exact Fin.ext rfl
    have hxj := g.1.perm.injective hj
    have := congrArg Fin.val hxj; dsimp [fin5To12, j] at this; omega
  have h11 : g.1.perm 11 = 11 := by
    have hw_04 : ∀ j : Fin 5, g12Encode (mkU6 1 1 2 2 1 0) (fin5To12 j) ≠ 0 := by decide +kernel
    have hw_supp : ∀ j : Fin 12, 5 ≤ j.val → j ≠ 11 → g12Encode (mkU6 1 1 2 2 1 0) j = 0 := by
      decide +kernel
    let c := g12Action g.1 (g12Encode (mkU6 1 1 2 2 1 0))
    have hc : InG12 c := g.2 _ (g12Encode_mem _)
    apply g12_unique_H0 hc (g.1.perm 11) (hge5 11 (by decide))
    · intro j; dsimp [c, g12Action]; rw [hfix_symm j]; exact unit_mul_ne_zero _ (hw_04 j)
    · intro j hj5 hjne
      dsimp [c, g12Action]
      have hs5 : 5 ≤ (g.1.perm.symm j).val := by
        by_contra hlt
        have hlt5 : (g.1.perm.symm j).val < 5 := by omega
        let i : Fin 5 := ⟨(g.1.perm.symm j).val, hlt5⟩
        have hi : g.1.perm.symm j = fin5To12 i := Fin.ext rfl
        have := (Equiv.symm_apply_eq g.1.perm).mp hi
        rw [hfix i] at this
        have := congrArg Fin.val this; dsimp [fin5To12, i] at this; omega
      have hsne : g.1.perm.symm j ≠ 11 := fun h => hjne ((Equiv.symm_apply_eq g.1.perm).mp h)
      rw [hw_supp _ hs5 hsne, mul_zero]
  have h11_symm : g.1.perm.symm 11 = 11 := (Equiv.symm_apply_eq g.1.perm).mpr h11.symm
  have hrem6 : ∀ x : Fin 12, 5 ≤ x.val → x.val ≤ 10 →
      5 ≤ (g.1.perm x).val ∧ (g.1.perm x).val ≤ 10 := by
    intro x hx5 hx10
    refine ⟨hge5 x hx5, ?_⟩
    have hne11 : g.1.perm x ≠ 11 := by
      intro h; rw [← h11] at h
      have := congrArg Fin.val (g.1.perm.injective h); omega
    have hlt12 := (g.1.perm x).isLt
    have hvalne : (g.1.perm x).val ≠ 11 := fun h => hne11 (Fin.ext h)
    omega
  have apply_pair : ∀ (k : Fin 5) (a b : Fin 12) (u : Fin 6 → ZMod 3),
      5 ≤ a.val ∧ a.val ≤ 10 → 5 ≤ b.val ∧ b.val ≤ 10 → a ≠ b →
      g12Encode u (fin5To12 k) = 0 →
      g12Encode u 11 = 0 →
      (∀ j : Fin 5, j ≠ k → g12Encode u (fin5To12 j) ≠ 0) →
      g12Encode u a ≠ 0 → g12Encode u b ≠ 0 →
      (∀ j : Fin 12, 5 ≤ j.val → j.val ≤ 10 → j ≠ a → j ≠ b → g12Encode u j = 0) →
      g.1.perm b = tauG12 k (g.1.perm a) := by
    intro k a b u ha hb hab huk hu11 hu04 hua hub husupp
    let c := g12Action g.1 (g12Encode u)
    have hc : InG12 c := g.2 _ (g12Encode_mem u)
    apply g12_tau_pair hc k (g.1.perm a) (g.1.perm b) (hrem6 a ha.1 ha.2) (hrem6 b hb.1 hb.2)
      (g.1.perm.injective.ne hab)
    · dsimp [c, g12Action]; rw [hfix_symm k, huk, mul_zero]
    · dsimp [c, g12Action]; rw [h11_symm, hu11, mul_zero]
    · intro j hjk; dsimp [c, g12Action]; rw [hfix_symm j]; exact unit_mul_ne_zero _ (hu04 j hjk)
    · dsimp [c, g12Action]; rw [Equiv.symm_apply_apply]; exact unit_mul_ne_zero _ hua
    · dsimp [c, g12Action]; rw [Equiv.symm_apply_apply]; exact unit_mul_ne_zero _ hub
    · intro j hj5 hj10 hja hjb
      dsimp [c, g12Action]
      have hs5 : 5 ≤ (g.1.perm.symm j).val := by
        by_contra hlt
        let i : Fin 5 := ⟨(g.1.perm.symm j).val, by omega⟩
        have := (Equiv.symm_apply_eq g.1.perm).mp (Fin.ext rfl : g.1.perm.symm j = fin5To12 i)
        rw [hfix i] at this; have := congrArg Fin.val this; dsimp [fin5To12, i] at this; omega
      have hs10 : (g.1.perm.symm j).val ≤ 10 := by
        have hne11 : g.1.perm.symm j ≠ 11 := fun h => by
          have := (Equiv.symm_apply_eq g.1.perm).mp h
          rw [h11] at this; have := congrArg Fin.val this; change j.val ≤ 10 at hj10; omega
        have hlt := (g.1.perm.symm j).isLt
        have hvn : (g.1.perm.symm j).val ≠ 11 := fun h => hne11 (Fin.ext h)
        omega
      have hsa : g.1.perm.symm j ≠ a := fun h => hja ((Equiv.symm_apply_eq g.1.perm).mp h)
      have hsb : g.1.perm.symm j ≠ b := fun h => hjb ((Equiv.symm_apply_eq g.1.perm).mp h)
      rw [husupp _ hs5 hs10 hsa hsb, mul_zero]
  have hg6 : g.1.perm 6 = tauG12 0 (g.1.perm 5) :=
    apply_pair 0 5 6 (mkU6 0 1 1 1 1 1) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg7 : g.1.perm 7 = tauG12 1 (g.1.perm 5) :=
    apply_pair 1 5 7 (mkU6 1 0 1 2 2 1) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg8 : g.1.perm 8 = tauG12 2 (g.1.perm 5) :=
    apply_pair 2 5 8 (mkU6 1 1 0 1 2 2) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg9 : g.1.perm 9 = tauG12 3 (g.1.perm 5) :=
    apply_pair 3 5 9 (mkU6 1 2 1 0 1 2) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg10 : g.1.perm 10 = tauG12 4 (g.1.perm 5) :=
    apply_pair 4 5 10 (mkU6 1 2 2 1 0 1) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg67 : g.1.perm 7 = tauG12 2 (g.1.perm 6) :=
    apply_pair 2 6 7 (mkU6 1 2 0 1 1 0) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hg610 : g.1.perm 10 = tauG12 3 (g.1.perm 6) :=
    apply_pair 3 6 10 (mkU6 1 1 1 0 2 0) (by decide) (by decide) (by decide)
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
      (by decide +kernel) (by decide +kernel)
  have hx5_range := hrem6 5 (by decide) (by decide)
  have heq_a : tauG12 1 (g.1.perm 5) = tauG12 2 (tauG12 0 (g.1.perm 5)) := by
    rw [← hg7, ← hg6]; exact hg67
  have heq_b : tauG12 4 (g.1.perm 5) = tauG12 3 (tauG12 0 (g.1.perm 5)) := by
    rw [← hg10, ← hg6]; exact hg610
  have h5 : g.1.perm 5 = 5 := by
    have hcheck : ∀ x : Fin 12, 5 ≤ x.val → x.val ≤ 10 →
        tauG12 1 x = tauG12 2 (tauG12 0 x) →
        tauG12 4 x = tauG12 3 (tauG12 0 x) → x = 5 := by decide +kernel
    exact hcheck (g.1.perm 5) hx5_range.1 hx5_range.2 heq_a heq_b
  ext j; fin_cases j
  · exact congrArg Fin.val h0
  · exact congrArg Fin.val h1
  · exact congrArg Fin.val h2
  · exact congrArg Fin.val h3
  · exact congrArg Fin.val h4
  · exact congrArg Fin.val h5
  · exact congrArg Fin.val (by rw [hg6, h5]; rfl : g.1.perm 6 = 6)
  · exact congrArg Fin.val (by rw [hg7, h5]; rfl : g.1.perm 7 = 7)
  · exact congrArg Fin.val (by rw [hg8, h5]; rfl : g.1.perm 8 = 8)
  · exact congrArg Fin.val (by rw [hg9, h5]; rfl : g.1.perm 9 = 9)
  · exact congrArg Fin.val (by rw [hg10, h5]; rfl : g.1.perm 10 = 10)
  · exact congrArg Fin.val h11

lemma card_g12MonAut_le : Fintype.card G12MonAut ≤ 190080 := by
  let S1 (a : Fin 12) : Finset (Fin 12) := Finset.univ.erase a
  let S2 (a b : Fin 12) : Finset (Fin 12) := (S1 a).erase b
  let S3 (a b c : Fin 12) : Finset (Fin 12) := (S2 a b).erase c
  let S4 (a b c d : Fin 12) : Finset (Fin 12) := (S3 a b c).erase d
  let Frame := (Σ (a : Fin 12) (b : S1 a) (c : S2 a b.1) (d : S3 a b.1 c.1), S4 a b.1 c.1 d.1) × (ZMod 3)ˣ
  let f : G12MonAut → Frame := fun g =>
    let a := g.1.perm 0
    let b : S1 a := ⟨g.1.perm 1, Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide), Finset.mem_univ _⟩⟩
    let c : S2 a b.1 := ⟨g.1.perm 2, Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
      Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩
    let d : S3 a b.1 c.1 := ⟨g.1.perm 3, Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
      Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
        Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩⟩
    let e : S4 a b.1 c.1 d.1 := ⟨g.1.perm 4, Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
      Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
        Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide),
          Finset.mem_erase.mpr ⟨g.1.perm.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩⟩⟩
    (⟨a, b, c, d, e⟩, g.1.diag 0)
  have hfinj : Function.Injective f := by
    intro g₁ g₂ h
    have htup := congrArg (fun x : Frame =>
      (x.1.1, x.1.2.1.1, x.1.2.2.1.1, x.1.2.2.2.1.1, x.1.2.2.2.2.1, x.2)) h
    have h0 : g₁.1.perm 0 = g₂.1.perm 0 := congrArg Prod.fst htup
    have h1 : g₁.1.perm 1 = g₂.1.perm 1 := congrArg (fun t => t.2.1) htup
    have h2 : g₁.1.perm 2 = g₂.1.perm 2 := congrArg (fun t => t.2.2.1) htup
    have h3 : g₁.1.perm 3 = g₂.1.perm 3 := congrArg (fun t => t.2.2.2.1) htup
    have h4 : g₁.1.perm 4 = g₂.1.perm 4 := congrArg (fun t => t.2.2.2.2.1) htup
    have hd0 : g₁.1.diag 0 = g₂.1.diag 0 := congrArg (fun t => t.2.2.2.2.2) htup
    let q : G12MonAut := g₁⁻¹ * g₂
    have hqp : q.1.perm = 1 := g12_fix5_perm_eq_one q
      (by change g₁.1.perm.symm (g₂.1.perm 0) = 0; rw [← h0]; simp)
      (by change g₁.1.perm.symm (g₂.1.perm 1) = 1; rw [← h1]; simp)
      (by change g₁.1.perm.symm (g₂.1.perm 2) = 2; rw [← h2]; simp)
      (by change g₁.1.perm.symm (g₂.1.perm 3) = 3; rw [← h3]; simp)
      (by change g₁.1.perm.symm (g₂.1.perm 4) = 4; rw [← h4]; simp)
    have hqc := g12_sign_kernel_const hqp
    have hq0 : q.1.diag (g₁.1.perm.symm 0) = 1 := by
      change (g₁.1.diag (g₁.1.perm (g₁.1.perm.symm 0)))⁻¹ * g₂.1.diag (g₁.1.perm (g₁.1.perm.symm 0)) = 1
      simp [hd0]
    have hq1 : q = 1 := by
      apply Subtype.ext; apply MonPerm.ext
      · exact hqp
      · funext j
        calc q.1.diag j = q.1.diag 0 := hqc j
          _ = q.1.diag (g₁.1.perm.symm 0) := (hqc _).symm
          _ = 1 := hq0
    exact inv_mul_eq_one.mp hq1
  have hcard : Fintype.card Frame = 190080 := by
    have hS1 : ∀ a : Fin 12, (S1 a).card = 11 := fun a => by simp [S1, Finset.card_erase_of_mem]
    have hS2 : ∀ (a : Fin 12) (b : S1 a), (S2 a b.1).card = 10 := fun a b => by
      rw [Finset.card_erase_of_mem b.2, hS1]
    have hS3 : ∀ (a : Fin 12) (b : S1 a) (c : S2 a b.1), (S3 a b.1 c.1).card = 9 := fun a b c => by
      rw [Finset.card_erase_of_mem c.2, hS2]
    have hS4 : ∀ (a : Fin 12) (b : S1 a) (c : S2 a b.1) (d : S3 a b.1 c.1),
        (S4 a b.1 c.1 d.1).card = 8 := fun a b c d => by
      rw [Finset.card_erase_of_mem d.2, hS3]
    have hu : Fintype.card (ZMod 3)ˣ = 2 := by decide +kernel
    simp only [Frame, Fintype.card_prod, hu, Fintype.card_sigma, Fintype.card_coe]
    simp only [hS4, Finset.sum_const, Finset.card_univ, Fintype.card_coe, hS3, hS2, hS1,
      smul_eq_mul, Fintype.card_fin]
  have hle := Fintype.card_le_of_injective f hfinj
  omega

/-! ### Part 3: Verified Coset Witnesses for `G12StabPtSign ≤ 7920` & `G12StabSignedPair ≤ 720` -/

private def g12ArrPermFn (arr : Array Nat) (i : Fin 12) : Fin 12 :=
  ⟨arr.getD i.val 0 % 12, Nat.mod_lt _ (by decide)⟩

private def g12ArrInvFn (arr : Array Nat) (j : Fin 12) : Fin 12 :=
  match (List.finRange 12).find? (fun i => arr.getD i.val 0 == j.val) with
  | some i => i
  | none => 0

private def g12ArrDiagFn (arr : Array Nat) (i : Fin 12) : (ZMod 3)ˣ :=
  if arr.getD i.val 1 == 2 then ⟨2, 2, by decide, by decide⟩ else 1

private lemma g12Action_linear (g : MonPerm 12 (ZMod 3)ˣ) (u : Fin 6 → ZMod 3) :
    g12Action g (g12Encode u) = fun j => ∑ r : Fin 6, u r * g12Action g (g12GenRow r) j := by
  funext j
  simp only [g12Action, g12Encode, Finset.mul_sum]
  apply Finset.sum_congr rfl; intro r _; ring

private lemma g12Mon_mem_of_rows (g : MonPerm 12 (ZMod 3)ˣ)
    (hrows : ∀ r : Fin 6, InG12 (g12Action g (g12GenRow r))) : g ∈ G12MonAut := by
  intro c hc
  rw [g12_eq_encode_of_inG12 hc, g12Action_linear]
  intro i
  have hrearr : ∑ j : Fin 12, g12GenRow i j * (∑ r : Fin 6, g12Decode c r * g12Action g (g12GenRow r) j) =
      ∑ r : Fin 6, g12Decode c r * (∑ j : Fin 12, g12GenRow i j * g12Action g (g12GenRow r) j) := by
    simp only [Finset.mul_sum]; rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro r _
    apply Finset.sum_congr rfl; intro j _; ring
  rw [hrearr]
  apply Finset.sum_eq_zero; intro r _
  rw [hrows r i, mul_zero]

private def g12Raw1 (k : Fin 12) := Leech4C.Witness.g12Trans1.getD k.val (#[], #[])
private def g12Raw2 (k : Fin 11) := Leech4C.Witness.g12Trans2.getD k.val (#[], #[])

private lemma g12Wit1_left (k : Fin 12) (i : Fin 12) :
    g12ArrInvFn (g12Raw1 k).1 (g12ArrPermFn (g12Raw1 k).1 i) = i := by
  revert k i; decide +kernel

private lemma g12Wit1_right (k : Fin 12) (j : Fin 12) :
    g12ArrPermFn (g12Raw1 k).1 (g12ArrInvFn (g12Raw1 k).1 j) = j := by
  revert k j; decide +kernel

private def g12Wit1Mon (k : Fin 12) : MonPerm 12 (ZMod 3)ˣ :=
  ⟨⟨g12ArrPermFn (g12Raw1 k).1, g12ArrInvFn (g12Raw1 k).1, g12Wit1_left k, g12Wit1_right k⟩,
   g12ArrDiagFn (g12Raw1 k).2⟩

private lemma g12Wit1_rows (k : Fin 12) (r : Fin 6) :
    InG12 (g12Action (g12Wit1Mon k) (g12GenRow r)) := by
  revert k r; decide +kernel

private def g12Wit1 (k : Fin 12) : G12MonAut :=
  ⟨g12Wit1Mon k, g12Mon_mem_of_rows (g12Wit1Mon k) (g12Wit1_rows k)⟩

private def negScalarG12 (u : (ZMod 3)ˣ) : G12MonAut :=
  ⟨⟨1, fun _ => u⟩, by
    intro c hc i
    have hmul : ∑ j : Fin 12, g12GenRow i j * g12Action ⟨1, fun _ => u⟩ c j =
        (u : ZMod 3) * ∑ j : Fin 12, g12GenRow i j * c j := by
      rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _
      change g12GenRow i j * ((u : ZMod 3) * c j) = (u : ZMod 3) * (g12GenRow i j * c j)
      ring
    rw [hmul, hc i, mul_zero]⟩

private lemma g12Wit1_perm0 (k : Fin 12) : (g12Wit1 k).1.perm 0 = k := by
  revert k; decide +kernel

lemma card_g12StabPtSign_le : Fintype.card G12StabPtSign ≤ 7920 := by
  let w24 : Fin 12 × (ZMod 3)ˣ → G12MonAut := fun p => negScalarG12 p.2 * g12Wit1 p.1
  have h := card_mul_le_of_cosets G12StabPtSign w24 (by
    rintro ⟨k₁, s₁⟩ ⟨k₂, s₂⟩ ⟨hp, hd⟩
    have hp' : (g12Wit1 k₁).1.perm.symm ((g12Wit1 k₂).1.perm 0) = 0 := hp
    have hk : k₁ = k₂ := by
      rw [g12Wit1_perm0 k₂] at hp'
      have h1 := (Equiv.symm_apply_eq (g12Wit1 k₁).1.perm).mp hp'
      rw [g12Wit1_perm0 k₁] at h1; exact h1.symm
    subst hk
    have hd' : (s₁ * (g12Wit1 k₁).1.diag k₁)⁻¹ * (s₂ * (g12Wit1 k₁).1.diag k₁) = 1 := by
      have hsymm_eq : ((1 : Equiv.Perm (Fin 12)).symm) (((1 : Equiv.Perm (Fin 12)).symm)
          (((g12Wit1 k₁).1.perm⁻¹).symm 0)) = (g12Wit1 k₁).1.perm 0 := rfl
      have h1 : ((s₁ * (g12Wit1 k₁).1.diag ((g12Wit1 k₁).1.perm 0))⁻¹ *
          (s₂ * (g12Wit1 k₁).1.diag ((g12Wit1 k₁).1.perm 0))) = 1 := by
        simpa [w24, negScalarG12, mul_inv_rev, mul_assoc, hsymm_eq] using hd
      rwa [g12Wit1_perm0] at h1
    have hseq : s₁ * (g12Wit1 k₁).1.diag k₁ = s₂ * (g12Wit1 k₁).1.diag k₁ := inv_mul_eq_one.mp hd'
    exact Prod.ext rfl (mul_right_cancel hseq))
  rw [Fintype.card_prod, Fintype.card_fin] at h
  have hu : Fintype.card (ZMod 3)ˣ = 2 := by decide +kernel
  have htot := card_g12MonAut_le
  rw [hu] at h
  omega

private lemma g12Wit2_left (k : Fin 11) (i : Fin 12) :
    g12ArrInvFn (g12Raw2 k).1 (g12ArrPermFn (g12Raw2 k).1 i) = i := by
  revert k i; decide +kernel

private lemma g12Wit2_right (k : Fin 11) (j : Fin 12) :
    g12ArrPermFn (g12Raw2 k).1 (g12ArrInvFn (g12Raw2 k).1 j) = j := by
  revert k j; decide +kernel

private def g12Wit2Mon (k : Fin 11) : MonPerm 12 (ZMod 3)ˣ :=
  ⟨⟨g12ArrPermFn (g12Raw2 k).1, g12ArrInvFn (g12Raw2 k).1, g12Wit2_left k, g12Wit2_right k⟩,
   g12ArrDiagFn (g12Raw2 k).2⟩

private lemma g12Wit2_rows (k : Fin 11) (r : Fin 6) :
    InG12 (g12Action (g12Wit2Mon k) (g12GenRow r)) := by
  revert k r; decide +kernel

private lemma g12Wit2_fix0 (k : Fin 11) :
    (g12Wit2Mon k).perm 0 = 0 ∧ (g12Wit2Mon k).diag 0 = 1 := by
  revert k; decide +kernel

private lemma g12Wit2_perm1 (k : Fin 11) :
    ((g12Wit2Mon k).perm 1).val = k.val + 1 := by
  revert k; decide +kernel

private def g12Wit2 (k : Fin 11) : G12StabPtSign :=
  ⟨⟨g12Wit2Mon k, g12Mon_mem_of_rows (g12Wit2Mon k) (g12Wit2_rows k)⟩, g12Wit2_fix0 k⟩

private def G12StabTwoPtFix : Subgroup G12StabPtSign where
  carrier := { g | g.1.1.perm 1 = 1 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by change a.1.1.perm (b.1.1.perm 1) = 1; rw [hb, ha]
  inv_mem' {a} ha := by
    change a.1.1.perm.symm 1 = 1
    exact (Equiv.symm_apply_eq a.1.1.perm).mpr ha.symm

private noncomputable instance : Fintype G12StabTwoPtFix :=
  letI := Classical.decPred (· ∈ G12StabTwoPtFix); inferInstance

private lemma card_g12StabTwoPtFix_le : Fintype.card G12StabTwoPtFix ≤ 720 := by
  have h := card_mul_le_of_cosets G12StabTwoPtFix g12Wit2 (by
    intro a b hab
    have h1 : (g12Wit2Mon a).perm.symm ((g12Wit2Mon b).perm 1) = 1 := hab
    have heq := (Equiv.symm_apply_eq (g12Wit2Mon a).perm).mp h1
    have ha := g12Wit2_perm1 a
    have hb := g12Wit2_perm1 b
    have hv := congrArg Fin.val heq
    exact Fin.ext (by omega))
  rw [Fintype.card_fin] at h
  have htot := card_g12StabPtSign_le
  omega

/-- Pointwise stabilizer of `{(0, +1), (1, +1)}` inside `G12StabTwoPtFix` (`≅ A_6`, order 360). -/
private def G12StabOrderedPair : Subgroup G12StabTwoPtFix where
  carrier := { g | g.1.1.1.diag 1 = 1 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by
    change a.1.1.1.diag 1 * b.1.1.1.diag (a.1.1.1.perm.symm 1) = 1
    have h1 : a.1.1.1.perm.symm 1 = 1 := (Equiv.symm_apply_eq a.1.1.1.perm).mpr a.2.symm
    rw [h1, ha, hb, mul_one]
  inv_mem' {a} ha := by
    change (a.1.1.1.diag (a.1.1.1.perm 1))⁻¹ = 1
    rw [a.2, ha, inv_one]

private noncomputable instance : Fintype G12StabOrderedPair :=
  letI := Classical.decPred (· ∈ G12StabOrderedPair); inferInstance

private def g12TauPerm : Array Nat := #[0, 1, 2, 3, 5, 11, 9, 6, 7, 8, 4, 10]
private def g12TauDiag : Array Nat := #[1, 2, 1, 2, 2, 1, 2, 2, 2, 2, 1, 2]

private lemma g12Tau_left (i : Fin 12) :
    g12ArrInvFn g12TauPerm (g12ArrPermFn g12TauPerm i) = i := by
  revert i; decide +kernel

private lemma g12Tau_right (j : Fin 12) :
    g12ArrPermFn g12TauPerm (g12ArrInvFn g12TauPerm j) = j := by
  revert j; decide +kernel

private def g12TauMon : MonPerm 12 (ZMod 3)ˣ :=
  ⟨⟨g12ArrPermFn g12TauPerm, g12ArrInvFn g12TauPerm, g12Tau_left, g12Tau_right⟩,
   g12ArrDiagFn g12TauDiag⟩

private lemma g12Tau_rows (r : Fin 6) : InG12 (g12Action g12TauMon (g12GenRow r)) := by
  revert r; decide +kernel

private lemma g12Tau_fix0 : g12TauMon.perm 0 = 0 ∧ g12TauMon.diag 0 = 1 := by
  decide +kernel

private lemma g12Tau_fix1 : g12TauMon.perm 1 = 1 := by
  decide +kernel

private lemma g12Tau_diag1_ne : g12TauMon.diag 1 ≠ 1 := by
  decide +kernel

private def g12TauNeg1 : G12StabTwoPtFix :=
  ⟨⟨⟨g12TauMon, g12Mon_mem_of_rows g12TauMon g12Tau_rows⟩, g12Tau_fix0⟩, g12Tau_fix1⟩

private lemma two_mul_card_orderedPair_le : 2 * Fintype.card G12StabOrderedPair ≤ 720 := by
  let w2 : Fin 2 → G12StabTwoPtFix := fun b => if b = 0 then 1 else g12TauNeg1
  have h := card_mul_le_of_cosets G12StabOrderedPair w2 (by
    intro a b hab
    fin_cases a <;> fin_cases b
    · rfl
    · exfalso
      have h1 : g12TauNeg1 ∈ G12StabOrderedPair := by simpa [w2] using hab
      exact g12Tau_diag1_ne h1
    · exfalso
      have h1 : g12TauNeg1 ∈ G12StabOrderedPair := by simpa [w2] using hab
      exact g12Tau_diag1_ne h1
    · rfl)
  rw [Fintype.card_fin] at h
  have htot := card_g12StabTwoPtFix_le
  omega

lemma card_g12StabSignedPair_le : Fintype.card G12StabSignedPair ≤ 720 := by
  have hord := two_mul_card_orderedPair_le
  let toOrd : ∀ g : G12StabSignedPair, g.1.1.perm 0 = 0 → G12StabOrderedPair := fun g hg0 =>
    have hcase : g.1.1.perm 0 = 0 ∧ g.1.1.diag 0 = 1 ∧ g.1.1.perm 1 = 1 ∧ g.1.1.diag 1 = 1 := by
      rcases g.2 with h | h
      · exact h
      · exfalso; have := hg0.symm.trans h.1; revert this; decide
    ⟨⟨⟨g.1, ⟨hcase.1, hcase.2.1⟩⟩, hcase.2.2.1⟩, hcase.2.2.2⟩
  by_cases hex : ∃ s : G12StabSignedPair, s.1.1.perm 0 = 1
  · rcases hex with ⟨s, hs1⟩
    have hs_swap : s.1.1.perm 0 = 1 ∧ s.1.1.diag 1 = 1 ∧ s.1.1.perm 1 = 0 ∧ s.1.1.diag 0 = 1 := by
      rcases s.2 with h | h
      · exfalso; have := hs1.symm.trans h.1; revert this; decide
      · exact h
    have hsinv_perm0 : ∀ g : G12StabSignedPair, g.1.1.perm 0 ≠ 0 → (s⁻¹ * g).1.1.perm 0 = 0 := by
      intro g hne
      have hg_swap : g.1.1.perm 0 = 1 ∧ g.1.1.diag 1 = 1 ∧ g.1.1.perm 1 = 0 ∧ g.1.1.diag 0 = 1 := by
        rcases g.2 with h | h
        · exact absurd h.1 hne
        · exact h
      change s.1.1.perm.symm (g.1.1.perm 0) = 0
      rw [hg_swap.1]
      exact (Equiv.symm_apply_eq s.1.1.perm).mpr hs_swap.1.symm
    let _ := Classical.decPred (fun g : G12StabSignedPair => g.1.1.perm 0 = 0)
    let f : G12StabSignedPair → Bool × G12StabOrderedPair := fun g =>
      if h : g.1.1.perm 0 = 0 then (false, toOrd g h)
      else (true, toOrd (s⁻¹ * g) (hsinv_perm0 g h))
    have hfinj : Function.Injective f := by
      intro a b hab
      by_cases ha : a.1.1.perm 0 = 0 <;> by_cases hb : b.1.1.perm 0 = 0
      · simp only [f, ha, hb, ↓reduceDIte, Prod.mk.injEq, true_and] at hab
        have hval := congrArg (fun x : G12StabOrderedPair => x.1.1.1) hab
        exact Subtype.ext hval
      · simp only [f, ha, hb, ↓reduceDIte, Prod.mk.injEq] at hab
        exact absurd hab.1 (by decide)
      · simp only [f, ha, hb, ↓reduceDIte, Prod.mk.injEq] at hab
        exact absurd hab.1 (by decide)
      · simp only [f, ha, hb, ↓reduceDIte, Prod.mk.injEq, true_and] at hab
        have hval : (s⁻¹ * a).1 = (s⁻¹ * b).1 := congrArg (fun x : G12StabOrderedPair => x.1.1.1) hab
        have hmul : s⁻¹ * a = s⁻¹ * b := Subtype.ext hval
        exact mul_left_cancel hmul
    have hle := Fintype.card_le_of_injective f hfinj
    rw [Fintype.card_prod, Fintype.card_bool] at hle
    omega
  · have hall0 : ∀ g : G12StabSignedPair, g.1.1.perm 0 = 0 := by
      intro g
      rcases g.2 with h | h
      · exact h.1
      · exact absurd ⟨g, h.1⟩ hex
    let f : G12StabSignedPair → G12StabOrderedPair := fun g => toOrd g (hall0 g)
    have hfinj : Function.Injective f := fun a b hab =>
      Subtype.ext (congrArg (fun x : G12StabOrderedPair => x.1.1.1) hab)
    have hle := Fintype.card_le_of_injective f hfinj
    omega

/-- Combined Group II theorem matching `Leech4CSpec.groupII_4orbits_bounds`. -/
theorem groupII_4orbits_bounds :
    Fintype.card { x // InG12 x } = 729 ∧
    Fintype.card G12MonAut ≤ 190080 ∧
    Fintype.card { x // InG12 x } * Fintype.card G12MonAut ≤ 138568320 ∧
    Fintype.card G12StabPtSign ≤ 7920 ∧
    Fintype.card G12StabSignedPair ≤ 720 := by
  have h1 := card_g12
  have h2 := card_g12MonAut_le
  have h4 := card_g12StabPtSign_le
  have h5 := card_g12StabSignedPair_le
  refine ⟨h1, h2, ?_, h4, h5⟩
  rw [h1]; omega

end Leech4C.GroupII
