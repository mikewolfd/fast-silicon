/-
  Leech4C_GolayLeech.lean
  =======================
  Pure-kernel Lean 4.36 proofs for Pillars 1a, 1b, and the Leech-lattice half of Pillar 2:
    1. `g24_parameters`: exact `[24, 12, 8]` extended binary Golay code `G24`
       (4096 codewords, 759 octads, minimum nonzero weight 8, doubly-even, self-dual).
    2. `leech24_even_unimodular_no_roots`: concrete scaled Leech lattice `Leech24 ⊆ ℤ^24`
       is even (`16 ∣ normSq24 x`), integral (`8 ∣ dot24 x y`), and root-free (`32 ≤ normSq24 x`).
    3. Concrete 48-vertex `A_1^{24}` deep hole at `hA1_24 = (4, 0^{23})`:
       - Empty sphere: `∀ v ∈ Leech24, 16 ≤ normSq24 (v - hA1_24)`.
       - Exact 48-vertex characterization & injection `AffStabA1_24 ↪ G24 × G24Aut`
         (`Fintype.card AffStabA1_24 ≤ 4096 * Fintype.card G24Aut`).

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Leech4CDefs

open scoped BigOperators
open Leech4C

namespace Leech4C.GolayLeech

/-! ### Part 1: Self-Dual Encoding `[I_12 | J - A]` & Fast Bitmask `G24` Parameters -/

def g24Encode (u : Fin 12 → ZMod 2) : Fin 24 → ZMod 2 :=
  fun j => ∑ r : Fin 12, u r * g24GenRow r j

def g24Decode (c : Fin 24 → ZMod 2) : Fin 12 → ZMod 2 :=
  fun r => c ⟨r.val, by omega⟩

private def icosaB (i j : Fin 12) : ZMod 2 :=
  if icosaAdj i j then 0 else 1

lemma g24GenRow_left (r j : Fin 12) :
    g24GenRow r ⟨j.val, by omega⟩ = if r = j then 1 else 0 := by
  revert r j; decide +kernel

lemma g24GenRow_right (r k : Fin 12) :
    g24GenRow r ⟨k.val + 12, by omega⟩ = icosaB r k := by
  have hge : ¬ (k.val + 12 < 12) := by omega
  simp only [g24GenRow, hge, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta, icosaB]

lemma g24GenRow_orth (i r : Fin 12) :
    ∑ j : Fin 24, g24GenRow i j * g24GenRow r j = 0 := by
  revert i r; decide +kernel

private lemma icosaB_gram (k l : Fin 12) :
    ∑ i : Fin 12, icosaB i l * icosaB i k = if l = k then 1 else 0 := by
  revert k l; decide +kernel

lemma g24Decode_encode (u : Fin 12 → ZMod 2) : g24Decode (g24Encode u) = u := by
  funext j
  simp only [g24Decode, g24Encode, g24GenRow_left, mul_ite, mul_one, mul_zero,
    Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

lemma g24Encode_mem (u : Fin 12 → ZMod 2) : InG24 (g24Encode u) := by
  intro i
  simp only [g24Encode, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero; intro r _
  have hfactor : ∑ j : Fin 24, g24GenRow i j * (u r * g24GenRow r j) =
      u r * ∑ j : Fin 24, g24GenRow i j * g24GenRow r j := by
    rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _; ring
  rw [hfactor, g24GenRow_orth, mul_zero]

private lemma sum_fin24_split {R : Type*} [AddCommMonoid R] (f : Fin 24 → R) :
    ∑ j : Fin 24, f j = (∑ r : Fin 12, f ⟨r.val, by omega⟩) +
      (∑ k : Fin 12, f ⟨k.val + 12, by omega⟩) := by
  let S1 : Finset (Fin 24) := Finset.univ.filter (fun j : Fin 24 => j.val < 12)
  let S2 : Finset (Fin 24) := Finset.univ.filter (fun j : Fin 24 => ¬ j.val < 12)
  have hpart : ∑ j : Fin 24, f j = (∑ j ∈ S1, f j) + (∑ j ∈ S2, f j) :=
    (Finset.sum_filter_add_sum_filter_not Finset.univ (fun j : Fin 24 => j.val < 12) f).symm
  rw [hpart]
  apply congrArg₂ (· + ·)
  · symm
    apply Finset.sum_nbij (fun r : Fin 12 => (⟨r.val, by omega⟩ : Fin 24))
    · intro r _; simp [S1, r.isLt]
    · intro a _ b _ h; exact Fin.ext (congrArg (fun x : Fin 24 => x.val) h)
    · intro j hj; simp only [Finset.mem_coe, S1, Finset.mem_filter, Finset.mem_univ, true_and] at hj
      exact ⟨⟨j.val, hj⟩, Finset.mem_coe.mpr (Finset.mem_univ _), Fin.ext rfl⟩
    · intro _ _; rfl
  · symm
    apply Finset.sum_nbij (fun k : Fin 12 => (⟨k.val + 12, by omega⟩ : Fin 24))
    · intro k _; simp [S2]
    · intro a _ b _ h; exact Fin.ext (by have := congrArg (fun x : Fin 24 => x.val) h; dsimp at this; omega)
    · intro j hj; simp only [Finset.mem_coe, S2, Finset.mem_filter, Finset.mem_univ, true_and] at hj
      have hjlt := j.isLt
      exact ⟨⟨j.val - 12, by omega⟩, Finset.mem_coe.mpr (Finset.mem_univ _), Fin.ext (by dsimp; omega)⟩
    · intro _ _; rfl

lemma g24_eq_encode_of_inG24 {c : Fin 24 → ZMod 2} (hc : InG24 c) :
    c = g24Encode (g24Decode c) := by
  have hneg : ∀ x : ZMod 2, -x = x := by decide +kernel
  have hleft : ∀ i : Fin 12, c ⟨i.val, by omega⟩ = ∑ k : Fin 12, icosaB i k * c ⟨k.val + 12, by omega⟩ := by
    intro i
    have hi := hc i
    rw [sum_fin24_split] at hi
    have h1 : ∑ r : Fin 12, g24GenRow i ⟨r.val, by omega⟩ * c ⟨r.val, by omega⟩ = c ⟨i.val, by omega⟩ := by
      simp only [g24GenRow_left, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
        Finset.mem_univ, ↓reduceIte]
    have h2 : ∑ k : Fin 12, g24GenRow i ⟨k.val + 12, by omega⟩ * c ⟨k.val + 12, by omega⟩ =
        ∑ k : Fin 12, icosaB i k * c ⟨k.val + 12, by omega⟩ := by
      apply Finset.sum_congr rfl; intro k _; rw [g24GenRow_right]
    rw [h1, h2] at hi
    have heq := eq_neg_of_add_eq_zero_left hi
    rwa [hneg] at heq
  funext j
  by_cases hj : j.val < 12
  · let r : Fin 12 := ⟨j.val, hj⟩
    have hjr : j = ⟨r.val, by omega⟩ := Fin.ext rfl
    rw [hjr]
    exact (congrFun (g24Decode_encode (g24Decode c)) r).symm
  · let k : Fin 12 := ⟨j.val - 12, by omega⟩
    have hjk : j = ⟨k.val + 12, by omega⟩ := Fin.ext (by dsimp [k]; omega)
    rw [hjk]
    simp only [g24Encode, g24Decode, g24GenRow_right, hleft]
    have hcalc : ∑ i : Fin 12, (∑ l : Fin 12, icosaB i l * c ⟨l.val + 12, by omega⟩) * icosaB i k =
        ∑ l : Fin 12, c ⟨l.val + 12, by omega⟩ * (∑ i : Fin 12, icosaB i l * icosaB i k) := by
      simp only [Finset.sum_mul]; rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro l _; rw [Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _; ring
    rw [hcalc]
    simp only [icosaB_gram, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
      ↓reduceIte]

lemma g24_self_orth {c₁ c₂ : Fin 24 → ZMod 2} (h₁ : InG24 c₁) (h₂ : InG24 c₂) :
    ∑ j : Fin 24, c₁ j * c₂ j = 0 := by
  rw [g24_eq_encode_of_inG24 h₁]
  simp only [g24Encode, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_eq_zero; intro r _
  have hfactor : ∑ j : Fin 24, g24Decode c₁ r * g24GenRow r j * c₂ j =
      g24Decode c₁ r * ∑ j : Fin 24, g24GenRow r j * c₂ j := by
    rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro j _; ring
  rw [hfactor, h₂ r, mul_zero]

lemma card_g24 : Fintype.card { c : Fin 24 → ZMod 2 // InG24 c } = 4096 := by
  let e : (Fin 12 → ZMod 2) ≃ { c // InG24 c } :=
    { toFun := fun u => ⟨g24Encode u, g24Encode_mem u⟩
      invFun := fun x => g24Decode x.1
      left_inv := g24Decode_encode
      right_inv := fun ⟨c, hc⟩ => Subtype.ext (g24_eq_encode_of_inG24 hc).symm }
  rw [← Fintype.card_congr e, Fintype.card_fun, ZMod.card, Fintype.card_fin]
  decide

/-! ### Fast Pure-Kernel `W24` 12-Level DFS Engine for Weight Enumerator of `G24` -/

structure W24 where
  b0 : Bool
  b1 : Bool
  b2 : Bool
  b3 : Bool
  b4 : Bool
  b5 : Bool
  b6 : Bool
  b7 : Bool
  b8 : Bool
  b9 : Bool
  b10 : Bool
  b11 : Bool
  b12 : Bool
  b13 : Bool
  b14 : Bool
  b15 : Bool
  b16 : Bool
  b17 : Bool
  b18 : Bool
  b19 : Bool
  b20 : Bool
  b21 : Bool
  b22 : Bool
  b23 : Bool
  deriving DecidableEq

def W24.zero : W24 :=
  ⟨false, false, false, false, false, false, false, false, false, false, false, false,
   false, false, false, false, false, false, false, false, false, false, false, false⟩

def W24.xor (x y : W24) : W24 :=
  ⟨Bool.xor x.b0 y.b0, Bool.xor x.b1 y.b1, Bool.xor x.b2 y.b2, Bool.xor x.b3 y.b3,
   Bool.xor x.b4 y.b4, Bool.xor x.b5 y.b5, Bool.xor x.b6 y.b6, Bool.xor x.b7 y.b7,
   Bool.xor x.b8 y.b8, Bool.xor x.b9 y.b9, Bool.xor x.b10 y.b10, Bool.xor x.b11 y.b11,
   Bool.xor x.b12 y.b12, Bool.xor x.b13 y.b13, Bool.xor x.b14 y.b14, Bool.xor x.b15 y.b15,
   Bool.xor x.b16 y.b16, Bool.xor x.b17 y.b17, Bool.xor x.b18 y.b18, Bool.xor x.b19 y.b19,
   Bool.xor x.b20 y.b20, Bool.xor x.b21 y.b21, Bool.xor x.b22 y.b22, Bool.xor x.b23 y.b23⟩

def W24.get (x : W24) (j : Fin 24) : Bool :=
  match j.val with
  | 0 => x.b0 | 1 => x.b1 | 2 => x.b2 | 3 => x.b3 | 4 => x.b4 | 5 => x.b5
  | 6 => x.b6 | 7 => x.b7 | 8 => x.b8 | 9 => x.b9 | 10 => x.b10 | 11 => x.b11
  | 12 => x.b12 | 13 => x.b13 | 14 => x.b14 | 15 => x.b15 | 16 => x.b16 | 17 => x.b17
  | 18 => x.b18 | 19 => x.b19 | 20 => x.b20 | 21 => x.b21 | 22 => x.b22 | _ => x.b23

private def b2n (b : Bool) : Nat := if b then 1 else 0

def W24.wt (x : W24) : Nat :=
  b2n x.b0 + b2n x.b1 + b2n x.b2 + b2n x.b3 + b2n x.b4 + b2n x.b5 +
  b2n x.b6 + b2n x.b7 + b2n x.b8 + b2n x.b9 + b2n x.b10 + b2n x.b11 +
  b2n x.b12 + b2n x.b13 + b2n x.b14 + b2n x.b15 + b2n x.b16 + b2n x.b17 +
  b2n x.b18 + b2n x.b19 + b2n x.b20 + b2n x.b21 + b2n x.b22 + b2n x.b23

def g24RowW24 (r : Fin 12) : W24 :=
  match r.val with
  | 0  => ⟨true, false, false, false, false, false, false, false, false, false, false, false, true, false, false, false, false, false, true, true, true, true, true, true⟩
  | 1  => ⟨false, true, false, false, false, false, false, false, false, false, false, false, false, true, false, true, true, false, false, false, true, true, true, true⟩
  | 2  => ⟨false, false, true, false, false, false, false, false, false, false, false, false, false, false, true, false, true, true, true, false, false, true, true, true⟩
  | 3  => ⟨false, false, false, true, false, false, false, false, false, false, false, false, false, true, false, true, false, true, true, true, false, false, true, true⟩
  | 4  => ⟨false, false, false, false, true, false, false, false, false, false, false, false, false, true, true, false, true, false, true, true, true, false, false, true⟩
  | 5  => ⟨false, false, false, false, false, true, false, false, false, false, false, false, false, false, true, true, false, true, false, true, true, true, false, true⟩
  | 6  => ⟨false, false, false, false, false, false, true, false, false, false, false, false, true, false, true, true, true, false, true, false, true, true, false, false⟩
  | 7  => ⟨false, false, false, false, false, false, false, true, false, false, false, false, true, false, false, true, true, true, false, true, false, true, true, false⟩
  | 8  => ⟨false, false, false, false, false, false, false, false, true, false, false, false, true, true, false, false, true, true, true, false, true, false, true, false⟩
  | 9  => ⟨false, false, false, false, false, false, false, false, false, true, false, false, true, true, true, false, false, true, true, true, false, true, false, false⟩
  | 10 => ⟨false, false, false, false, false, false, false, false, false, false, true, false, true, true, true, true, false, false, false, true, true, false, true, false⟩
  | _  => ⟨false, false, false, false, false, false, false, false, false, false, false, true, true, true, true, true, true, true, false, false, false, false, false, true⟩

lemma g24RowW24_get (r : Fin 12) (j : Fin 24) :
    (g24RowW24 r).get j = decide (g24GenRow r j = 1) := by
  revert r j; decide +kernel

lemma W24.get_xor (x y : W24) (j : Fin 24) :
    (W24.xor x y).get j = Bool.xor (x.get j) (y.get j) := by
  fin_cases j <;> rfl

lemma W24.get_zero (j : Fin 24) : W24.zero.get j = false := by
  fin_cases j <;> rfl

lemma W24.ext_get {x y : W24} (h : ∀ j : Fin 24, x.get j = y.get j) : x = y := by
  cases x; cases y
  have h0 := h 0; have h1 := h 1; have h2 := h 2; have h3 := h 3
  have h4 := h 4; have h5 := h 5; have h6 := h 6; have h7 := h 7
  have h8 := h 8; have h9 := h 9; have h10 := h 10; have h11 := h 11
  have h12 := h 12; have h13 := h 13; have h14 := h 14; have h15 := h 15
  have h16 := h 16; have h17 := h 17; have h18 := h 18; have h19 := h 19
  have h20 := h 20; have h21 := h 21; have h22 := h 22; have h23 := h 23
  dsimp [W24.get] at h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20 h21 h22 h23
  subst_vars; rfl

lemma W24.wt_eq_card (x : W24) :
    x.wt = (Finset.univ.filter (fun j : Fin 24 => x.get j = true)).card := by
  rw [Finset.card_filter, Fin.sum_univ_def]
  have hfr : List.finRange 24 =
      [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨5, by decide⟩,
       ⟨6, by decide⟩, ⟨7, by decide⟩, ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
       ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩, ⟨16, by decide⟩, ⟨17, by decide⟩,
       ⟨18, by decide⟩, ⟨19, by decide⟩, ⟨20, by decide⟩, ⟨21, by decide⟩, ⟨22, by decide⟩, ⟨23, by decide⟩] := by
    decide +kernel
  change x.wt = ((List.finRange 24).map fun j => if x.get j = true then 1 else 0).sum
  rw [hfr]
  have hb : ∀ b : Bool, (if b = true then (1 : ℕ) else 0) = b2n b := by decide +kernel
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, hb, W24.wt, W24.get]
  omega

def g24WordFrom : (k : Nat) → W24 → (Fin 12 → ZMod 2) → W24
  | 0, acc, _ => acc
  | k + 1, acc, u =>
    if h : k < 12 then
      let acc' := if u ⟨k, h⟩ = 1 then W24.xor acc (g24RowW24 ⟨k, h⟩) else acc
      g24WordFrom k acc' u
    else g24WordFrom k acc u

def g24WordW24 (u : Fin 12 → ZMod 2) : W24 := g24WordFrom 12 W24.zero u

def natToU12 (m : Nat) : Fin 12 → ZMod 2 :=
  fun r => if (m / (2 ^ r.val)) % 2 == 1 then 1 else 0

def g24WordMaskW24 (m : Nat) : W24 := g24WordW24 (natToU12 m)

def g24DfsAll (P : W24 → Bool) : Nat → W24 → Bool
  | 0, acc => P acc
  | k + 1, acc =>
    if h : k < 12 then
      g24DfsAll P k acc && g24DfsAll P k (W24.xor acc (g24RowW24 ⟨k, h⟩))
    else g24DfsAll P k acc

def g24DfsCount (P : W24 → Bool) : Nat → W24 → Nat
  | 0, acc => if P acc then 1 else 0
  | k + 1, acc =>
    if h : k < 12 then
      g24DfsCount P k acc + g24DfsCount P k (W24.xor acc (g24RowW24 ⟨k, h⟩))
    else g24DfsCount P k acc

private lemma zmod2_eq_one_iff_ne_zero (x : ZMod 2) : x = 1 ↔ x ≠ 0 := by
  revert x; decide +kernel

private lemma bool_xor_zmod2 (a b : Bool) :
    ((if Bool.xor a b then (1 : ZMod 2) else 0) : ZMod 2) =
    (if a then 1 else 0) + (if b then 1 else 0) := by
  revert a b; decide +kernel

private lemma g24WordFrom_get :
    ∀ (k : Nat) (_hk : k ≤ 12) (acc : W24) (u : Fin 12 → ZMod 2) (j : Fin 24),
      (if (g24WordFrom k acc u).get j then (1 : ZMod 2) else 0) =
      (if acc.get j then (1 : ZMod 2) else 0) +
        ∑ r ∈ Finset.univ.filter (fun r : Fin 12 => r.val < k), u r * g24GenRow r j
  | 0, _, acc, u, j => by
    simp only [g24WordFrom, Nat.not_lt_zero, Finset.filter_false, Finset.sum_empty, add_zero]
    rfl
  | k + 1, hk, acc, u, j => by
    have hk12 : k < 12 := by omega
    simp only [g24WordFrom, hk12, ↓reduceDIte]
    rw [g24WordFrom_get k (by omega)]
    let rk : Fin 12 := ⟨k, hk12⟩
    have hfilt : Finset.univ.filter (fun r : Fin 12 => r.val < k + 1) =
        insert rk (Finset.univ.filter (fun r : Fin 12 => r.val < k)) := by
      ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, rk]
      constructor
      · intro hlt
        by_cases heq : r.val = k
        · exact Or.inl (Fin.ext heq)
        · exact Or.inr (by omega)
      · rintro (rfl | hlt)
        · exact Nat.lt_succ_self k
        · omega
    have hnotmem : rk ∉ Finset.univ.filter (fun r : Fin 12 => r.val < k) := by
      simp [rk]
    rw [hfilt, Finset.sum_insert hnotmem]
    by_cases hu : u ⟨k, hk12⟩ = 1
    · change (if (if u ⟨k, hk12⟩ = 1 then W24.xor acc (g24RowW24 ⟨k, hk12⟩) else acc).get j = true then (1 : ZMod 2) else 0) + _ = _
      simp only [hu, ↓reduceIte, W24.get_xor, bool_xor_zmod2, g24RowW24_get, rk, one_mul]
      have hg : (if decide (g24GenRow ⟨k, hk12⟩ j = 1) = true then (1 : ZMod 2) else 0) = g24GenRow ⟨k, hk12⟩ j := by
        generalize g24GenRow ⟨k, hk12⟩ j = v; revert v; decide +kernel
      rw [hg]; ring
    · have hu0 : u ⟨k, hk12⟩ = 0 := by
        generalize u ⟨k, hk12⟩ = v at hu ⊢; revert v hu; decide +kernel
      change (if (if u ⟨k, hk12⟩ = 1 then W24.xor acc (g24RowW24 ⟨k, hk12⟩) else acc).get j = true then (1 : ZMod 2) else 0) + _ = _
      simp only [hu0, zero_ne_one, ↓reduceIte, rk, zero_mul, zero_add]

lemma g24WordW24_get (u : Fin 12 → ZMod 2) (j : Fin 24) :
    (g24WordW24 u).get j = decide (g24Encode u j = 1) := by
  have h := g24WordFrom_get 12 (le_refl 12) W24.zero u j
  have hfilt : Finset.univ.filter (fun r : Fin 12 => r.val < 12) = Finset.univ := by
    ext r; simp
  rw [W24.get_zero, hfilt] at h
  simp only [Bool.false_eq_true, ↓reduceIte, zero_add] at h
  change (if (g24WordW24 u).get j = true then (1 : ZMod 2) else 0) = g24Encode u j at h
  generalize (g24WordW24 u).get j = b at h ⊢
  generalize g24Encode u j = v at h ⊢
  revert b v h; decide +kernel

lemma g24WordW24_wt (u : Fin 12 → ZMod 2) :
    (g24WordW24 u).wt = hammingWeight (g24Encode u) := by
  rw [W24.wt_eq_card, hammingWeight]
  congr 1; ext j
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, g24WordW24_get,
    decide_eq_true_eq, zmod2_eq_one_iff_ne_zero]

lemma g24DfsAll_spec (P : W24 → Bool) :
    ∀ (k : Nat) (acc : W24), g24DfsAll P k acc = true →
      ∀ (u : Fin 12 → ZMod 2), P (g24WordFrom k acc u) = true
  | 0, acc, h, _ => h
  | k + 1, acc, h, u => by
    by_cases hk : k < 12
    · simp only [g24DfsAll, hk, ↓reduceDIte, Bool.and_eq_true] at h
      simp only [g24WordFrom, hk, ↓reduceDIte]
      split_ifs
      · exact g24DfsAll_spec P k _ h.2 u
      · exact g24DfsAll_spec P k _ h.1 u
    · simp only [g24DfsAll, hk, ↓reduceDIte] at h
      simp only [g24WordFrom, hk, ↓reduceDIte]
      exact g24DfsAll_spec P k acc h u

private lemma g24WordFrom_congr :
    ∀ (k : Nat) (acc : W24) (u v : Fin 12 → ZMod 2),
      (∀ r : Fin 12, r.val < k → u r = v r) →
      g24WordFrom k acc u = g24WordFrom k acc v
  | 0, _, _, _, _ => rfl
  | k + 1, acc, u, v, huv => by
    by_cases hk : k < 12
    · simp only [g24WordFrom, hk, ↓reduceDIte]
      have hk_eq : u ⟨k, hk⟩ = v ⟨k, hk⟩ := huv ⟨k, hk⟩ (by dsimp; omega)
      rw [hk_eq]
      exact g24WordFrom_congr k _ u v (fun r hr => huv r (by omega))
    · simp only [g24WordFrom, hk, ↓reduceDIte]
      exact g24WordFrom_congr k acc u v (fun r hr => huv r (by omega))

private def padU (k : Nat) (u : Fin k → ZMod 2) : Fin 12 → ZMod 2 :=
  fun r => if h : r.val < k then u ⟨r.val, h⟩ else 0

private lemma g24DfsCount_eq (P : W24 → Bool) :
    ∀ (k : Nat) (_hk : k ≤ 12) (acc : W24),
      g24DfsCount P k acc =
        (Finset.univ.filter (fun u : Fin k → ZMod 2 => P (g24WordFrom k acc (padU k u)) = true)).card
  | 0, _, acc => by
    simp only [g24DfsCount, g24WordFrom]
    have hcard1 : (Finset.univ : Finset (Fin 0 → ZMod 2)).card = 1 := by
      rw [Finset.card_univ, Fintype.card_fun, Fintype.card_fin]; decide
    by_cases hP : P acc = true
    · simp [hP]
    · simp [hP]
  | k + 1, hk, acc => by
    have hk12 : k < 12 := by omega
    simp only [g24DfsCount, hk12, ↓reduceDIte]
    rw [g24DfsCount_eq P k (by omega) acc, g24DfsCount_eq P k (by omega) (W24.xor acc (g24RowW24 ⟨k, hk12⟩))]
    let S := Finset.univ.filter (fun u : Fin (k + 1) → ZMod 2 => P (g24WordFrom (k + 1) acc (padU (k + 1) u)) = true)
    let S0 := S.filter (fun u => u ⟨k, by omega⟩ = 0)
    let S1 := S.filter (fun u => ¬ u ⟨k, by omega⟩ = 0)
    have hpart : S.card = S0.card + S1.card := (Finset.card_filter_add_card_filter_not _).symm
    rw [hpart]
    apply congrArg₂ (· + ·)
    · apply Finset.card_nbij (fun (u : Fin k → ZMod 2) (i : Fin (k + 1)) =>
        if h : i.val < k then u ⟨i.val, h⟩ else 0)
      · intro u hu
        simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hu
        simp only [Finset.mem_coe, S0, S, Finset.mem_filter, Finset.mem_univ, true_and]
        refine ⟨?_, by simp⟩
        have hstep : g24WordFrom (k + 1) acc (padU (k + 1) (fun i : Fin (k + 1) => if h : i.val < k then u ⟨i.val, h⟩ else 0)) =
            g24WordFrom k acc (padU k u) := by
          simp only [g24WordFrom, hk12, ↓reduceDIte]
          have hpadk : padU (k + 1) (fun i : Fin (k + 1) => if h : i.val < k then u ⟨i.val, h⟩ else 0) ⟨k, hk12⟩ = 0 := by
            simp [padU]
          rw [hpadk]; simp only [zero_ne_one, ↓reduceIte]
          exact g24WordFrom_congr k acc _ _ (fun r hr => by simp only [padU, hr, Nat.lt_succ_of_lt hr, ↓reduceDIte])
        rw [hstep]; exact hu
      · intro u₁ _ u₂ _ h
        funext i
        have hi := congrFun h ⟨i.val, by omega⟩
        simpa [i.isLt] using hi
      · intro v hv
        simp only [Finset.mem_coe, S0, S, Finset.mem_filter, Finset.mem_univ, true_and] at hv
        let u : Fin k → ZMod 2 := fun i => v ⟨i.val, by omega⟩
        refine ⟨u, ?_, ?_⟩
        · simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and]
          have hstep : g24WordFrom (k + 1) acc (padU (k + 1) v) = g24WordFrom k acc (padU k u) := by
            simp only [g24WordFrom, hk12, ↓reduceDIte]
            have hpadk : padU (k + 1) v ⟨k, hk12⟩ = 0 := by
              simp only [padU, lt_add_iff_pos_right, zero_lt_one, ↓reduceDIte]; exact hv.2
            rw [hpadk]; simp only [zero_ne_one, ↓reduceIte]
            exact g24WordFrom_congr k acc _ _ (fun r hr => by simp only [padU, u, hr, Nat.lt_succ_of_lt hr, ↓reduceDIte])
          rw [← hstep]; exact hv.1
        · funext i
          by_cases hi : i.val < k
          · simp [u, hi]
          · have hilt := i.isLt
            have hik : i = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext (by dsimp; omega)
            rw [hik, hv.2]; simp
    · apply Finset.card_nbij (fun (u : Fin k → ZMod 2) (i : Fin (k + 1)) =>
        if h : i.val < k then u ⟨i.val, h⟩ else 1)
      · intro u hu
        simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hu
        simp only [Finset.mem_coe, S1, S, Finset.mem_filter, Finset.mem_univ, true_and]
        refine ⟨?_, by simp⟩
        have hstep : g24WordFrom (k + 1) acc (padU (k + 1) (fun i : Fin (k + 1) => if h : i.val < k then u ⟨i.val, h⟩ else 1)) =
            g24WordFrom k (W24.xor acc (g24RowW24 ⟨k, hk12⟩)) (padU k u) := by
          simp only [g24WordFrom, hk12, ↓reduceDIte]
          have hpadk : padU (k + 1) (fun i : Fin (k + 1) => if h : i.val < k then u ⟨i.val, h⟩ else 1) ⟨k, hk12⟩ = 1 := by
            simp [padU]
          rw [hpadk]; simp only [↓reduceIte]
          exact g24WordFrom_congr k _ _ _ (fun r hr => by simp only [padU, hr, Nat.lt_succ_of_lt hr, ↓reduceDIte])
        rw [hstep]; exact hu
      · intro u₁ _ u₂ _ h
        funext i
        have hi := congrFun h ⟨i.val, by omega⟩
        simpa [i.isLt] using hi
      · intro v hv
        simp only [Finset.mem_coe, S1, S, Finset.mem_filter, Finset.mem_univ, true_and] at hv
        have hvk1 : v ⟨k, by omega⟩ = 1 := (zmod2_eq_one_iff_ne_zero _).mpr hv.2
        let u : Fin k → ZMod 2 := fun i => v ⟨i.val, by omega⟩
        refine ⟨u, ?_, ?_⟩
        · simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and]
          have hstep : g24WordFrom (k + 1) acc (padU (k + 1) v) =
              g24WordFrom k (W24.xor acc (g24RowW24 ⟨k, hk12⟩)) (padU k u) := by
            simp only [g24WordFrom, hk12, ↓reduceDIte]
            have hpadk : padU (k + 1) v ⟨k, hk12⟩ = 1 := by
              simp only [padU, lt_add_iff_pos_right, zero_lt_one, ↓reduceDIte]; exact hvk1
            rw [hpadk]; simp only [↓reduceIte]
            exact g24WordFrom_congr k _ _ _ (fun r hr => by simp only [padU, u, hr, Nat.lt_succ_of_lt hr, ↓reduceDIte])
          rw [← hstep]; exact hv.1
        · funext i
          by_cases hi : i.val < k
          · simp [u, hi]
          · have hilt := i.isLt
            have hik : i = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext (by dsimp; omega)
            rw [hik, hvk1]; simp

private lemma g24_count_wt8_raw :
    g24DfsCount (fun w => w.wt == 8) 12 W24.zero = 759 := by
  decide +kernel

private lemma g24_min_wt8_raw :
    g24DfsAll (fun w => (w == W24.zero) || decide (8 ≤ w.wt)) 12 W24.zero = true := by
  decide +kernel

private lemma g24_div4_raw :
    g24DfsAll (fun w => w.wt % 4 == 0) 12 W24.zero = true := by
  decide +kernel

lemma g24_four_dvd_wt {c : Fin 24 → ZMod 2} (hc : InG24 c) : 4 ∣ hammingWeight c := by
  rw [g24_eq_encode_of_inG24 hc, ← g24WordW24_wt]
  have h := g24DfsAll_spec _ 12 W24.zero g24_div4_raw (g24Decode c)
  simp only [beq_iff_eq] at h
  exact Nat.dvd_of_mod_eq_zero h

lemma g24_min_wt {c : Fin 24 → ZMod 2} (hc : InG24 c) (hne : c ≠ 0) : 8 ≤ hammingWeight c := by
  rw [g24_eq_encode_of_inG24 hc, ← g24WordW24_wt]
  have hwne : g24WordW24 (g24Decode c) ≠ W24.zero := by
    intro h0; apply hne
    rw [g24_eq_encode_of_inG24 hc]
    funext j
    have hj := g24WordW24_get (g24Decode c) j
    rw [h0, W24.get_zero] at hj
    have hne1 : g24Encode (g24Decode c) j ≠ 1 := by
      intro h1; rw [h1] at hj; exact Bool.false_ne_true hj
    change g24Encode (g24Decode c) j = 0
    generalize g24Encode (g24Decode c) j = v at hne1 ⊢
    revert v hne1; decide +kernel
  have h := g24DfsAll_spec _ 12 W24.zero g24_min_wt8_raw (g24Decode c)
  simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  exact h.resolve_left hwne

lemma card_g24_octads :
    Fintype.card { c : Fin 24 → ZMod 2 // InG24 c ∧ hammingWeight c = 8 } = 759 := by
  have hpad : ∀ u : Fin 12 → ZMod 2, padU 12 u = u := fun u => by
    funext r; simp [padU, r.isLt]
  let S := Finset.univ.filter (fun u : Fin 12 → ZMod 2 =>
    ((g24WordFrom 12 W24.zero (padU 12 u)).wt == 8) = true)
  let e : S ≃ { c : Fin 24 → ZMod 2 // InG24 c ∧ hammingWeight c = 8 } :=
    { toFun := fun u => ⟨g24Encode u.1, g24Encode_mem u.1, by
        have hu := (Finset.mem_filter.mp u.2).2
        simp only [hpad, beq_iff_eq] at hu
        rw [← g24WordW24_wt]; exact hu⟩
      invFun := fun c => ⟨g24Decode c.1, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
        simp only [hpad, beq_iff_eq]
        change (g24WordW24 (g24Decode c.1)).wt = 8
        rw [g24WordW24_wt, ← g24_eq_encode_of_inG24 c.2.1]; exact c.2.2⟩⟩
      left_inv := fun ⟨u, _⟩ => Subtype.ext (g24Decode_encode u)
      right_inv := fun ⟨c, hc⟩ => Subtype.ext (g24_eq_encode_of_inG24 hc.1).symm }
  rw [← Fintype.card_congr e, Fintype.card_coe]
  have hcnt := g24DfsCount_eq (fun w => w.wt == 8) 12 (le_refl 12) W24.zero
  rw [g24_count_wt8_raw] at hcnt
  exact hcnt.symm

/-- Pillar 1a matching `Leech4CSpec.g24_parameters`. -/
theorem g24_parameters :
    Fintype.card { c : Fin 24 → ZMod 2 // InG24 c } = 4096 ∧
    Fintype.card { c : Fin 24 → ZMod 2 // InG24 c ∧ hammingWeight c = 8 } = 759 ∧
    (∀ c : Fin 24 → ZMod 2, InG24 c → c ≠ 0 → 8 ≤ hammingWeight c) :=
  ⟨card_g24, card_g24_octads, fun _ hc hne => g24_min_wt hc hne⟩

/-! ### Part 2: `leech24_even_unimodular_no_roots` (Pure `ℤ` Algebra) -/

private lemma zmod2_val_int (a : ℤ) :
    ((a : ZMod 2).val : ℤ) = a % 2 := by
  have h2 : a = 2 * (a / 2) + a % 2 := (Int.mul_ediv_add_emod a 2).symm
  have h2z : (2 : ZMod 2) = 0 := by decide
  have hmod : a % 2 = 0 ∨ a % 2 = 1 := by omega
  rcases hmod with h0 | h1
  · have : (a : ZMod 2) = 0 := by rw [h2, h0]; simp [h2z]
    rw [this, h0]; rfl
  · have : (a : ZMod 2) = 1 := by rw [h2, h1]; simp [h2z]
    rw [this, h1]; rfl

private lemma hammingWeight_eq_sum_val (c : Fin 24 → ZMod 2) :
    (hammingWeight c : ℤ) = ∑ i : Fin 24, ((c i).val : ℤ) := by
  rw [hammingWeight, Finset.card_filter]
  push_cast
  apply Finset.sum_congr rfl; intro i _
  generalize c i = v; revert v; decide +kernel

lemma leech24_decomp {x : Fin 24 → ℤ} (hx : x ∈ Leech24) :
    ∃ (m : Fin 2) (c : Fin 24 → ZMod 2) (q : Fin 24 → ℤ),
      InG24 c ∧
      (∀ i : Fin 24, x i = (m.val : ℤ) + 2 * ((c i).val : ℤ) + 4 * q i) ∧
      ((∑ i : Fin 24, q i) - (m.val : ℤ)) % 2 = 0 := by
  rcases hx with ⟨m, hm, hc, hs⟩
  let c : Fin 24 → ZMod 2 := fun i => (((x i - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)
  let q : Fin 24 → ℤ := fun i => ((x i - (m.val : ℤ)) / 2) / 2
  refine ⟨m, c, q, hc, ?_, ?_⟩
  · intro i
    have hmi := hm i
    have hci : ((c i).val : ℤ) = ((x i - (m.val : ℤ)) / 2) % 2 := zmod2_val_int _
    have hmlt := m.isLt
    dsimp [q]; omega
  · have hsum_x : ∑ i : Fin 24, x i =
        24 * (m.val : ℤ) + 2 * (hammingWeight c : ℤ) + 4 * (∑ i : Fin 24, q i) := by
      have hpt : ∀ i : Fin 24, x i = (m.val : ℤ) + 2 * ((c i).val : ℤ) + 4 * q i := by
        intro i
        have hmi := hm i
        have hci : ((c i).val : ℤ) = ((x i - (m.val : ℤ)) / 2) % 2 := zmod2_val_int _
        have hmlt := m.isLt
        dsimp [q]; omega
      calc ∑ i : Fin 24, x i
          = ∑ i : Fin 24, ((m.val : ℤ) + 2 * ((c i).val : ℤ) + 4 * q i) :=
            Finset.sum_congr rfl (fun i _ => hpt i)
        _ = (∑ _i : Fin 24, (m.val : ℤ)) + (∑ i : Fin 24, 2 * ((c i).val : ℤ)) +
            (∑ i : Fin 24, 4 * q i) := by simp [Finset.sum_add_distrib]
        _ = 24 * (m.val : ℤ) + 2 * (hammingWeight c : ℤ) + 4 * (∑ i : Fin 24, q i) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Finset.mul_sum,
                ← Finset.mul_sum, hammingWeight_eq_sum_val]; simp
    rcases g24_four_dvd_wt hc with ⟨w, hw⟩
    rw [hsum_x, hw] at hs
    have hmlt := m.isLt
    omega

private lemma leech24_even (x : Fin 24 → ℤ) (hx : x ∈ Leech24) : (16 : ℤ) ∣ normSq24 x := by
  rcases leech24_decomp hx with ⟨m, c, q, hc, hpt, hqm⟩
  rcases g24_four_dvd_wt hc with ⟨w, hw⟩
  have hci01 : ∀ i : Fin 24, ((c i).val : ℤ) * ((c i).val : ℤ) = ((c i).val : ℤ) := by
    intro i; generalize c i = v; revert v; decide +kernel
  have hnorm : normSq24 x =
      24 * ((m.val : ℤ) * (m.val : ℤ)) + 4 * (hammingWeight c : ℤ) +
      4 * (m.val : ℤ) * (hammingWeight c : ℤ) + 8 * (m.val : ℤ) * (∑ i : Fin 24, q i) +
      16 * (∑ i : Fin 24, (q i * q i + ((c i).val : ℤ) * q i)) := by
    rw [normSq24]
    have hterm : ∀ i : Fin 24, x i * x i =
        (m.val : ℤ) * (m.val : ℤ) + 4 * ((c i).val : ℤ) + 4 * (m.val : ℤ) * ((c i).val : ℤ) +
        8 * (m.val : ℤ) * q i + 16 * (q i * q i + ((c i).val : ℤ) * q i) := by
      intro i; rw [hpt i]
      have hsq := hci01 i
      nlinarith
    calc ∑ i : Fin 24, x i * x i
        = ∑ i : Fin 24, ((m.val : ℤ) * (m.val : ℤ) + 4 * ((c i).val : ℤ) +
            4 * (m.val : ℤ) * ((c i).val : ℤ) + 8 * (m.val : ℤ) * q i +
            16 * (q i * q i + ((c i).val : ℤ) * q i)) :=
          Finset.sum_congr rfl (fun i _ => hterm i)
      _ = (∑ _i : Fin 24, (m.val : ℤ) * (m.val : ℤ)) +
          (∑ i : Fin 24, 4 * ((c i).val : ℤ)) +
          (∑ i : Fin 24, 4 * (m.val : ℤ) * ((c i).val : ℤ)) +
          (∑ i : Fin 24, 8 * (m.val : ℤ) * q i) +
          (∑ i : Fin 24, 16 * (q i * q i + ((c i).val : ℤ) * q i)) := by
          simp [Finset.sum_add_distrib]
      _ = _ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
              ← hammingWeight_eq_sum_val]
          simp
  rw [hnorm, hw]
  have hmlt := m.isLt
  have hmod : (24 * ((m.val : ℤ) * (m.val : ℤ)) + 4 * ((4 * w : ℕ) : ℤ) +
      4 * (m.val : ℤ) * ((4 * w : ℕ) : ℤ) + 8 * (m.val : ℤ) * (∑ i : Fin 24, q i) +
      16 * (∑ i : Fin 24, (q i * q i + ((c i).val : ℤ) * q i))) % 16 = 0 := by
    have hm01 : (m.val : ℤ) = 0 ∨ (m.val : ℤ) = 1 := by omega
    rcases hm01 with h0 | h1
    · rw [h0]; push_cast; omega
    · rw [h1] at hqm ⊢; push_cast; omega
  exact Int.dvd_of_emod_eq_zero hmod

private lemma leech24_integral (x : Fin 24 → ℤ) (hx : x ∈ Leech24)
    (y : Fin 24 → ℤ) (hy : y ∈ Leech24) : (8 : ℤ) ∣ dot24 x y := by
  rcases leech24_decomp hx with ⟨mx, cx, qx, hcx, hptx, hqmx⟩
  rcases leech24_decomp hy with ⟨my, cy, qy, hcy, hpty, hqmy⟩
  rcases g24_four_dvd_wt hcx with ⟨wx, hwx⟩
  rcases g24_four_dvd_wt hcy with ⟨wy, hwy⟩
  have horth2 : (2 : ℤ) ∣ ∑ i : Fin 24, ((cx i).val : ℤ) * ((cy i).val : ℤ) := by
    have h0 := g24_self_orth hcx hcy
    have hcast : (((∑ i : Fin 24, ((cx i).val : ℤ) * ((cy i).val : ℤ)) : ℤ) : ZMod 2) = 0 := by
      rw [Int.cast_sum]
      have hterm : ∀ i : Fin 24, ((((cx i).val : ℤ) * ((cy i).val : ℤ) : ℤ) : ZMod 2) = cx i * cy i := by
        intro i; rw [Int.cast_mul]
        have h1 : (((cx i).val : ℤ) : ZMod 2) = cx i := by generalize cx i = v; revert v; decide +kernel
        have h2 : (((cy i).val : ℤ) : ZMod 2) = cy i := by generalize cy i = v; revert v; decide +kernel
        rw [h1, h2]
      rw [Finset.sum_congr rfl (fun i _ => hterm i)]
      exact h0
    have hmod : (∑ i : Fin 24, ((cx i).val : ℤ) * ((cy i).val : ℤ)) % 2 = 0 := by
      rw [← zmod2_val_int, hcast]; rfl
    exact Int.dvd_of_emod_eq_zero hmod
  rcases horth2 with ⟨kcd, hkcd⟩
  have hdot : dot24 x y =
      24 * ((mx.val : ℤ) * (my.val : ℤ)) +
      2 * (mx.val : ℤ) * (hammingWeight cy : ℤ) +
      2 * (my.val : ℤ) * (hammingWeight cx : ℤ) +
      4 * (∑ i : Fin 24, ((cx i).val : ℤ) * ((cy i).val : ℤ)) +
      4 * (mx.val : ℤ) * (∑ i : Fin 24, qy i) +
      4 * (my.val : ℤ) * (∑ i : Fin 24, qx i) +
      8 * (∑ i : Fin 24, (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i)) := by
    rw [dot24]
    have hterm : ∀ i : Fin 24, x i * y i =
        (mx.val : ℤ) * (my.val : ℤ) +
        2 * (mx.val : ℤ) * ((cy i).val : ℤ) +
        2 * (my.val : ℤ) * ((cx i).val : ℤ) +
        4 * (((cx i).val : ℤ) * ((cy i).val : ℤ)) +
        4 * (mx.val : ℤ) * qy i +
        4 * (my.val : ℤ) * qx i +
        8 * (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i) := by
      intro i; rw [hptx i, hpty i]; ring
    calc ∑ i : Fin 24, x i * y i
        = ∑ i : Fin 24, ((mx.val : ℤ) * (my.val : ℤ) +
            2 * (mx.val : ℤ) * ((cy i).val : ℤ) +
            2 * (my.val : ℤ) * ((cx i).val : ℤ) +
            4 * (((cx i).val : ℤ) * ((cy i).val : ℤ)) +
            4 * (mx.val : ℤ) * qy i +
            4 * (my.val : ℤ) * qx i +
            8 * (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i)) :=
          Finset.sum_congr rfl (fun i _ => hterm i)
      _ = (∑ _i : Fin 24, (mx.val : ℤ) * (my.val : ℤ)) +
          (∑ i : Fin 24, 2 * (mx.val : ℤ) * ((cy i).val : ℤ)) +
          (∑ i : Fin 24, 2 * (my.val : ℤ) * ((cx i).val : ℤ)) +
          (∑ i : Fin 24, 4 * (((cx i).val : ℤ) * ((cy i).val : ℤ))) +
          (∑ i : Fin 24, 4 * (mx.val : ℤ) * qy i) +
          (∑ i : Fin 24, 4 * (my.val : ℤ) * qx i) +
          (∑ i : Fin 24, 8 * (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i)) := by
          simp only [Finset.sum_add_distrib]
      _ = _ := by
          have hc0 : ∑ _i : Fin 24, (mx.val : ℤ) * (my.val : ℤ) = 24 * ((mx.val : ℤ) * (my.val : ℤ)) := by
            simp
          have hc1 : ∑ i : Fin 24, 2 * (mx.val : ℤ) * ((cy i).val : ℤ) =
              2 * (mx.val : ℤ) * (hammingWeight cy : ℤ) := by
            rw [← Finset.mul_sum, ← hammingWeight_eq_sum_val]
          have hc2 : ∑ i : Fin 24, 2 * (my.val : ℤ) * ((cx i).val : ℤ) =
              2 * (my.val : ℤ) * (hammingWeight cx : ℤ) := by
            rw [← Finset.mul_sum, ← hammingWeight_eq_sum_val]
          have hc3 : ∑ i : Fin 24, 4 * (((cx i).val : ℤ) * ((cy i).val : ℤ)) =
              4 * ∑ i : Fin 24, ((cx i).val : ℤ) * ((cy i).val : ℤ) := by
            rw [← Finset.mul_sum]
          have hc4 : ∑ i : Fin 24, 4 * (mx.val : ℤ) * qy i =
              4 * (mx.val : ℤ) * ∑ i : Fin 24, qy i := by
            rw [← Finset.mul_sum]
          have hc5 : ∑ i : Fin 24, 4 * (my.val : ℤ) * qx i =
              4 * (my.val : ℤ) * ∑ i : Fin 24, qx i := by
            rw [← Finset.mul_sum]
          have hc6 : ∑ i : Fin 24, 8 * (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i) =
              8 * ∑ i : Fin 24, (((cx i).val : ℤ) * qy i + ((cy i).val : ℤ) * qx i + 2 * qx i * qy i) := by
            rw [← Finset.mul_sum]
          rw [hc0, hc1, hc2, hc3, hc4, hc5, hc6]
  rw [hdot, hwx, hwy, hkcd]
  have hx01 : (mx.val : ℤ) = 0 ∨ (mx.val : ℤ) = 1 := by have := mx.isLt; omega
  have hy01 : (my.val : ℤ) = 0 ∨ (my.val : ℤ) = 1 := by have := my.isLt; omega
  apply Int.dvd_of_emod_eq_zero
  rcases hx01 with h0x | h1x <;> rcases hy01 with h0y | h1y
  · rw [h0x] at hqmx ⊢; rw [h0y] at hqmy ⊢; push_cast; omega
  · rw [h0x] at hqmx ⊢; rw [h1y] at hqmy ⊢; push_cast; omega
  · rw [h1x] at hqmx ⊢; rw [h0y] at hqmy ⊢; push_cast; omega
  · rw [h1x] at hqmx ⊢; rw [h1y] at hqmy ⊢; push_cast; omega

private lemma int_sq_ge_one {a : ℤ} (ha : a ≠ 0) : (1 : ℤ) ≤ a * a := by
  rcases (by omega : 1 ≤ a ∨ a ≤ -1) with h | h <;> nlinarith

private lemma sum_sq_eq_one_exists_unique {f : Fin 24 → ℤ} (hsum : ∑ i : Fin 24, f i * f i = 1) :
    ∃ j : Fin 24, (f j = 1 ∨ f j = -1) ∧ ∀ i : Fin 24, i ≠ j → f i = 0 := by
  have hne0 : ∃ j : Fin 24, f j ≠ 0 := by
    by_contra hall
    push Not at hall
    have : ∑ i : Fin 24, f i * f i = 0 := Finset.sum_eq_zero (fun i _ => by simp [hall i])
    omega
  rcases hne0 with ⟨j, hj⟩
  have hj_sq : 1 ≤ f j * f j := int_sq_ge_one hj
  have hrest_nonneg : 0 ≤ ∑ i ∈ Finset.univ.erase j, f i * f i :=
    Finset.sum_nonneg (fun i _ => mul_self_nonneg _)
  have hsplit : ∑ i : Fin 24, f i * f i = f j * f j + ∑ i ∈ Finset.univ.erase j, f i * f i :=
    (Finset.add_sum_erase Finset.univ (fun i => f i * f i) (Finset.mem_univ j)).symm
  have hj_eq1 : f j * f j = 1 := by omega
  have hrest0 : ∑ i ∈ Finset.univ.erase j, f i * f i = 0 := by omega
  refine ⟨j, ?_, ?_⟩
  · have : (f j - 1) * (f j + 1) = 0 := by nlinarith
    rcases mul_eq_zero.mp this with h1 | h2 <;> omega
  · intro i hij
    have hsq0 : f i * f i = 0 := by
      have hle : f i * f i ≤ ∑ k ∈ Finset.univ.erase j, f k * f k :=
        Finset.single_le_sum (fun k _ => mul_self_nonneg _) (Finset.mem_erase.mpr ⟨hij, Finset.mem_univ _⟩)
      have hge := mul_self_nonneg (f i)
      omega
    exact mul_self_eq_zero.mp hsq0

private lemma leech24_no_roots (x : Fin 24 → ℤ) (hx : x ∈ Leech24) (hne : x ≠ 0) :
    (32 : ℤ) ≤ normSq24 x := by
  have heven := leech24_even x hx
  have hpos : 0 < normSq24 x := by
    have hex : ∃ j : Fin 24, x j ≠ 0 := by
      by_contra hall; push Not at hall; exact hne (funext hall)
    rcases hex with ⟨j, hj⟩
    have h1 : 1 ≤ x j * x j := int_sq_ge_one hj
    have hle : x j * x j ≤ normSq24 x :=
      Finset.single_le_sum (fun i _ => mul_self_nonneg _) (Finset.mem_univ j)
    omega
  rcases heven with ⟨k, hk⟩
  by_contra hlt
  have hk1 : normSq24 x = 16 := by omega
  rcases leech24_decomp hx with ⟨m, c, q, hc, hpt, hqm⟩
  have hm01 : m.val = 0 ∨ m.val = 1 := by have := m.isLt; omega
  rcases hm01 with hm0 | hm1
  · -- m = 0: x_i = 2 c_i + 4 q_i
    by_cases hc0 : c = 0
    · -- x_i = 4 q_i and 2 | sum q_i
      have hxq : ∀ i : Fin 24, x i = 4 * q i := fun i => by
        rw [hpt i, hm0, hc0]; simp
      have hqsq : ∑ i : Fin 24, q i * q i = 1 := by
        have h16 : normSq24 x = 16 * ∑ i : Fin 24, q i * q i := by
          rw [normSq24, Finset.mul_sum]
          apply Finset.sum_congr rfl; intro i _; rw [hxq i]; ring
        omega
      rcases sum_sq_eq_one_exists_unique hqsq with ⟨j, hj1, hrest⟩
      have hsumq : ∑ i : Fin 24, q i = q j :=
        Finset.sum_eq_single j (fun i _ hij => hrest i hij) (fun h => absurd (Finset.mem_univ j) h)
      rw [hsumq, hm0] at hqm
      rcases hj1 with h1 | h1 <;> omega
    · -- c != 0 => wt(c) >= 8, each coord with c_i != 0 has x_i^2 >= 4 => normSq >= 32
      have hwt := g24_min_wt hc hc0
      let S := Finset.univ.filter (fun i : Fin 24 => c i ≠ 0)
      have hge4 : ∀ i ∈ S, (4 : ℤ) ≤ x i * x i := by
        intro i hi
        simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hi
        have hci : ((c i).val : ℤ) = 1 := by
          have : c i = 1 := (zmod2_eq_one_iff_ne_zero _).mpr hi
          rw [this]; rfl
        have hxi := hpt i
        rw [hm0, hci] at hxi
        have hne0 : x i ≠ 0 := by omega
        have habs : 2 ≤ x i ∨ x i ≤ -2 := by omega
        rcases habs with h2 | h2 <;> nlinarith
      have hsum_ge : (4 : ℤ) * (S.card : ℤ) ≤ ∑ i ∈ S, x i * x i := by
        calc (4 : ℤ) * (S.card : ℤ) = ∑ _i ∈ S, (4 : ℤ) := by simp [mul_comm]
          _ ≤ ∑ i ∈ S, x i * x i := Finset.sum_le_sum hge4
      have hsub : ∑ i ∈ S, x i * x i ≤ normSq24 x :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) (fun i _ _ => mul_self_nonneg _)
      change S.card ≥ 8 at hwt
      omega
  · -- m = 1: every x_i is odd, so x_i^2 >= 1 => normSq >= 24 > 16
    have hge1 : ∀ i : Fin 24, (1 : ℤ) ≤ x i * x i := by
      intro i; have hxi := hpt i; rw [hm1] at hxi
      have hci : ((c i).val : ℤ) = 0 ∨ ((c i).val : ℤ) = 1 := by
        generalize c i = v; revert v; decide +kernel
      have hne0 : x i ≠ 0 := by rcases hci with h | h <;> omega
      exact int_sq_ge_one hne0
    have hge24 : (24 : ℤ) ≤ normSq24 x := by
      calc (24 : ℤ) = ∑ _i : Fin 24, (1 : ℤ) := by simp
        _ ≤ ∑ i : Fin 24, x i * x i := Finset.sum_le_sum (fun i _ => hge1 i)
    omega

/-! ### Part 3: Concrete `A_1^{24}` Deep Hole Empty Sphere & `AffStabA1_24 ↪ G24 × G24Aut` -/

lemma deep_hole_A1_24_empty_sphere (v : Fin 24 → ℤ) (hv : v ∈ Leech24) :
    (16 : ℤ) ≤ normSq24 (v - hA1_24) := by
  rcases leech24_decomp hv with ⟨m, c, q, hc, hpt, hqm⟩
  have hm01 : m.val = 0 ∨ m.val = 1 := by have := m.isLt; omega
  rcases hm01 with hm0 | hm1
  · by_cases hc0 : c = 0
    · have hvq : ∀ i : Fin 24, v i = 4 * q i := fun i => by rw [hpt i, hm0, hc0]; simp
      let r : Fin 24 → ℤ := fun i => if i = 0 then q 0 - 1 else q i
      have hdiff : ∀ i : Fin 24, (v - hA1_24) i = 4 * r i := by
        intro i; simp only [Pi.sub_apply, hvq i, hA1_24, r]
        split_ifs with h0
        · subst h0; ring
        · ring
      have hnorm16 : normSq24 (v - hA1_24) = 16 * ∑ i : Fin 24, r i * r i := by
        rw [normSq24, Finset.mul_sum]
        apply Finset.sum_congr rfl; intro i _; rw [hdiff i]; ring
      have hr_pos : 1 ≤ ∑ i : Fin 24, r i * r i := by
        by_contra hlt
        have hnonneg : 0 ≤ ∑ i : Fin 24, r i * r i := Finset.sum_nonneg (fun i _ => mul_self_nonneg _)
        have hsum0 : ∑ i : Fin 24, r i * r i = 0 := by omega
        have hr0 : ∀ i : Fin 24, r i = 0 := fun i => by
          have hle : r i * r i ≤ ∑ k : Fin 24, r k * r k :=
            Finset.single_le_sum (fun k _ => mul_self_nonneg _) (Finset.mem_univ i)
          have hge := mul_self_nonneg (r i)
          exact mul_self_eq_zero.mp (by omega)
        have hq0 : q 0 = 1 := by have := hr0 0; simp [r] at this; omega
        have hqi : ∀ i : Fin 24, i ≠ 0 → q i = 0 := fun i hi => by
          have := hr0 i; simp [r, hi] at this; exact this
        have hsumq : ∑ i : Fin 24, q i = 1 := by
          rw [Finset.sum_eq_single 0 (fun i _ hi => hqi i hi) (fun h => absurd (Finset.mem_univ 0) h), hq0]
        rw [hsumq, hm0] at hqm; omega
      omega
    · have hwt := g24_min_wt hc hc0
      let S := Finset.univ.filter (fun i : Fin 24 => c i ≠ 0)
      have hge4 : ∀ i ∈ S, (4 : ℤ) ≤ (v - hA1_24) i * (v - hA1_24) i := by
        intro i hi
        simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hi
        have hci : ((c i).val : ℤ) = 1 := by
          have : c i = 1 := (zmod2_eq_one_iff_ne_zero _).mpr hi
          rw [this]; rfl
        have hvi := hpt i; rw [hm0, hci] at hvi
        have hdif : (v - hA1_24) i % 4 = 2 := by
          simp only [Pi.sub_apply, hA1_24]; split_ifs <;> omega
        have habs : 2 ≤ (v - hA1_24) i ∨ (v - hA1_24) i ≤ -2 := by omega
        rcases habs with h2 | h2 <;> nlinarith
      have hsum_ge : (4 : ℤ) * (S.card : ℤ) ≤ ∑ i ∈ S, (v - hA1_24) i * (v - hA1_24) i := by
        calc (4 : ℤ) * (S.card : ℤ) = ∑ _i ∈ S, (4 : ℤ) := by simp [mul_comm]
          _ ≤ _ := Finset.sum_le_sum hge4
      have hsub : ∑ i ∈ S, (v - hA1_24) i * (v - hA1_24) i ≤ normSq24 (v - hA1_24) :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) (fun i _ _ => mul_self_nonneg _)
      change S.card ≥ 8 at hwt
      omega
  · have hge1 : ∀ i : Fin 24, (1 : ℤ) ≤ (v - hA1_24) i * (v - hA1_24) i := by
      intro i
      have hvi := hpt i; rw [hm1] at hvi
      have hci : ((c i).val : ℤ) = 0 ∨ ((c i).val : ℤ) = 1 := by
        generalize c i = z; revert z; decide +kernel
      have hne0 : (v - hA1_24) i ≠ 0 := by
        simp only [Pi.sub_apply, hA1_24]
        rcases hci with h | h <;> split_ifs <;> omega
      exact int_sq_ge_one hne0
    have hge24 : (24 : ℤ) ≤ normSq24 (v - hA1_24) := by
      calc (24 : ℤ) = ∑ _i : Fin 24, (1 : ℤ) := by simp
        _ ≤ _ := Finset.sum_le_sum (fun i _ => hge1 i)
    omega

private def vertA1 (j : Fin 24) (sgn : Fin 2) : Fin 24 → ℤ :=
  fun i => hA1_24 i + if i = j then (if sgn = 0 then 4 else -4) else 0

private lemma vertA1_mem_leech (j : Fin 24) (sgn : Fin 2) : vertA1 j sgn ∈ Leech24 := by
  refine ⟨0, ?_, ?_, ?_⟩
  · intro i; simp only [vertA1, hA1_24]; split_ifs <;> decide
  · have hz : (fun i : Fin 24 => (((vertA1 j sgn i - 0) / 2 : ℤ) : ZMod 2)) = (0 : Fin 24 → ZMod 2) := by
      funext i; simp only [vertA1, hA1_24, Pi.zero_apply]; split_ifs <;> decide
    simpa only [Fin.val_zero, Nat.cast_zero] using hz.symm ▸ inG24_zero
  · have hsum : ∑ i : Fin 24, vertA1 j sgn i = 4 + (if sgn = 0 then 4 else -4) := by
      simp only [vertA1, Finset.sum_add_distrib]
      have h1 : ∑ i : Fin 24, hA1_24 i = 4 := by simp [hA1_24]
      have h2 : ∑ i : Fin 24, (if i = j then (if sgn = 0 then (4 : ℤ) else -4) else 0) =
          if sgn = 0 then 4 else -4 := by simp
      rw [h1, h2]
    rw [hsum]; fin_cases sgn <;> decide

private lemma vertA1_isVert (j : Fin 24) (sgn : Fin 2) : IsVertA1_24 (vertA1 j sgn) := by
  refine ⟨vertA1_mem_leech j sgn, ?_⟩
  have hdiff : ∀ i : Fin 24, (vertA1 j sgn i - hA1_24 i) * (vertA1 j sgn i - hA1_24 i) =
      if i = j then 16 else 0 := by
    intro i; simp only [vertA1, add_sub_cancel_left]
    split_ifs <;> norm_num
  change ∑ i : Fin 24, (vertA1 j sgn i - hA1_24 i) * (vertA1 j sgn i - hA1_24 i) = 16
  simp [hdiff]

private lemma isVertA1_24_iff (v : Fin 24 → ℤ) :
    IsVertA1_24 v ↔ ∃ (j : Fin 24) (sgn : Fin 2), v = vertA1 j sgn := by
  constructor
  · rintro ⟨hv, hnorm⟩
    rcases leech24_decomp hv with ⟨m, c, q, hc, hpt, hqm⟩
    have hm01 : m.val = 0 ∨ m.val = 1 := by have := m.isLt; omega
    rcases hm01 with hm0 | hm1
    · by_cases hc0 : c = 0
      · have hvq : ∀ i : Fin 24, v i = 4 * q i := fun i => by rw [hpt i, hm0, hc0]; simp
        let r : Fin 24 → ℤ := fun i => if i = 0 then q 0 - 1 else q i
        have hdiff : ∀ i : Fin 24, (v - hA1_24) i = 4 * r i := by
          intro i; simp only [Pi.sub_apply, hvq i, hA1_24, r]
          split_ifs with h0
          · subst h0; ring
          · ring
        have hr_sum1 : ∑ i : Fin 24, r i * r i = 1 := by
          have h16 : normSq24 (v - hA1_24) = 16 * ∑ i : Fin 24, r i * r i := by
            rw [normSq24, Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; rw [hdiff i]; ring
          omega
        rcases sum_sq_eq_one_exists_unique hr_sum1 with ⟨j, hj1, hrest⟩
        rcases hj1 with hpos | hneg
        · refine ⟨j, 0, funext fun i => ?_⟩
          have hd := hdiff i
          simp only [Pi.sub_apply] at hd
          by_cases hij : i = j
          · subst hij; simp only [vertA1, ↓reduceIte]; omega
          · have hr0 := hrest i hij; simp only [vertA1, hij, ↓reduceIte, add_zero]; omega
        · refine ⟨j, 1, funext fun i => ?_⟩
          have hd := hdiff i
          simp only [Pi.sub_apply] at hd
          by_cases hij : i = j
          · subst hij; simp only [vertA1, ↓reduceIte, Fin.one_eq_zero_iff, Nat.reduceEqDiff]; omega
          · have hr0 := hrest i hij; simp only [vertA1, hij, ↓reduceIte, add_zero]; omega
      · exfalso
        have hwt := g24_min_wt hc hc0
        let S := Finset.univ.filter (fun i : Fin 24 => c i ≠ 0)
        have hge4 : ∀ i ∈ S, (4 : ℤ) ≤ (v - hA1_24) i * (v - hA1_24) i := by
          intro i hi
          simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hi
          have hci : ((c i).val : ℤ) = 1 := by
            have : c i = 1 := (zmod2_eq_one_iff_ne_zero _).mpr hi
            rw [this]; rfl
          have hvi := hpt i; rw [hm0, hci] at hvi
          have hdif : (v - hA1_24) i % 4 = 2 := by
            simp only [Pi.sub_apply, hA1_24]; split_ifs <;> omega
          have habs : 2 ≤ (v - hA1_24) i ∨ (v - hA1_24) i ≤ -2 := by omega
          rcases habs with h2 | h2 <;> nlinarith
        have hsum_ge : (4 : ℤ) * (S.card : ℤ) ≤ normSq24 (v - hA1_24) :=
          le_trans (by calc (4 : ℤ) * (S.card : ℤ) = ∑ _i ∈ S, (4 : ℤ) := by simp [mul_comm]
                            _ ≤ ∑ i ∈ S, (v - hA1_24) i * (v - hA1_24) i := Finset.sum_le_sum hge4)
            (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ S) (fun i _ _ => mul_self_nonneg _))
        change S.card ≥ 8 at hwt
        omega
    · exfalso
      have hge1 : ∀ i : Fin 24, (1 : ℤ) ≤ (v - hA1_24) i * (v - hA1_24) i := by
        intro i; have hvi := hpt i; rw [hm1] at hvi
        have hci : ((c i).val : ℤ) = 0 ∨ ((c i).val : ℤ) = 1 := by
          generalize c i = z; revert z; decide +kernel
        have hne0 : (v - hA1_24) i ≠ 0 := by
          simp only [Pi.sub_apply, hA1_24]
          rcases hci with h | h <;> split_ifs <;> omega
        exact int_sq_ge_one hne0
      have hge24 : (24 : ℤ) ≤ normSq24 (v - hA1_24) := by
        calc (24 : ℤ) = ∑ _i : Fin 24, (1 : ℤ) := by simp
          _ ≤ _ := Finset.sum_le_sum (fun i _ => hge1 i)
      omega
  · rintro ⟨j, sgn, rfl⟩; exact vertA1_isVert j sgn

private lemma vertA1_inj : Function.Injective (fun p : Fin 24 × Fin 2 => vertA1 p.1 p.2) := by
  rintro ⟨j₁, s₁⟩ ⟨j₂, s₂⟩ h
  have hj := congrFun h j₁
  by_cases hjj : j₁ = j₂
  · subst hjj
    simp only [vertA1, ↓reduceIte, add_right_inj] at hj
    fin_cases s₁ <;> fin_cases s₂ <;> simp_all
  · simp only [vertA1, ↓reduceIte, hjj, add_zero] at hj
    fin_cases s₁ <;> omega

lemma card_vertA1_24 : Nonempty (Fin 48 ≃ { v : Fin 24 → ℤ // IsVertA1_24 v }) := by
  have hbij : Function.Bijective
      (fun p : Fin 24 × Fin 2 => (⟨vertA1 p.1 p.2, vertA1_isVert p.1 p.2⟩ : { v // IsVertA1_24 v })) := by
    refine ⟨fun a b h => vertA1_inj (congrArg Subtype.val h), fun ⟨v, hv⟩ => ?_⟩
    rcases (isVertA1_24_iff v).mp hv with ⟨j, s, rfl⟩
    exact ⟨(j, s), rfl⟩
  let e1 : Fin 24 × Fin 2 ≃ { v : Fin 24 → ℤ // IsVertA1_24 v } := Equiv.ofBijective _ hbij
  let e0 : Fin 48 ≃ Fin 24 × Fin 2 := (finProdFinEquiv (m := 24) (n := 2)).symm
  exact ⟨e0.trans e1⟩

private lemma affStab_fixes_barycenter (g : AffStabA1_24) :
    (2 : ℤ) • g.trans + g.rot.toAddEquiv (e8Leech 0) = e8Leech 0 := by
  -- Every vertex pairs with its antipode to sum to e8Leech 0; g bijects the 48 vertices!
  let V : Fin 24 × Fin 2 → Leech24 := fun p => ⟨vertA1 p.1 p.2, vertA1_mem_leech p.1 p.2⟩
  let act : Fin 24 × Fin 2 → Leech24 := fun p => g.trans + g.rot.toAddEquiv (V p)
  have hact_mem : ∀ p : Fin 24 × Fin 2, ∃ q : Fin 24 × Fin 2, act p = V q := by
    intro p
    have h1 := g.preserves (V p) (vertA1_isVert p.1 p.2)
    rcases (isVertA1_24_iff _).mp h1 with ⟨j, s, hjs⟩
    exact ⟨(j, s), Subtype.ext hjs⟩
  choose f hf using hact_mem
  have hfinj : Function.Injective f := by
    intro p₁ p₂ h
    have hV : act p₁ = act p₂ := by rw [hf p₁, hf p₂, h]
    have hr : g.rot.toAddEquiv (V p₁) = g.rot.toAddEquiv (V p₂) := add_left_cancel hV
    have hVp : V p₁ = V p₂ := g.rot.toAddEquiv.injective hr
    exact vertA1_inj (congrArg Subtype.val hVp)
  have hfbij : Function.Bijective f := Finite.injective_iff_bijective.mp hfinj
  have hsum_V : ∑ p : Fin 24 × Fin 2, V p = (24 : ℤ) • e8Leech 0 := by
    apply Subtype.ext; funext i
    let eval_i : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) i).comp Leech24.subtype
    change eval_i (∑ p : Fin 24 × Fin 2, V p) = ((24 : ℤ) • e8Leech 0).1 i
    rw [map_sum]
    have hpair : ∑ p : Fin 24 × Fin 2, eval_i (V p) =
        ∑ j : Fin 24, (vertA1 j 0 i + vertA1 j 1 i) := by
      rw [Fintype.sum_prod_type]
      apply Finset.sum_congr rfl; intro j _
      rw [Fin.sum_univ_two]; rfl
    rw [hpair]
    have hanti : ∀ j : Fin 24, vertA1 j 0 i + vertA1 j 1 i = e8Vec 0 i := by
      intro j; simp only [vertA1, hA1_24, e8Vec]; split_ifs <;> omega
    simp only [hanti, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    change (24 : ℕ) • e8Vec 0 i = (24 : ℤ) * e8Vec 0 i
    simp
  have hsum_act : ∑ p : Fin 24 × Fin 2, act p = ∑ p : Fin 24 × Fin 2, V p := by
    calc ∑ p : Fin 24 × Fin 2, act p
        = ∑ p : Fin 24 × Fin 2, V (f p) := Finset.sum_congr rfl (fun p _ => hf p)
      _ = ∑ q : Fin 24 × Fin 2, V q := Fintype.sum_bijective f hfbij _ _ (fun _ => rfl)
  have hsum_lhs : ∑ p : Fin 24 × Fin 2, act p =
      (48 : ℤ) • g.trans + (24 : ℤ) • g.rot.toAddEquiv (e8Leech 0) := by
    calc ∑ p : Fin 24 × Fin 2, act p
        = (∑ _p : Fin 24 × Fin 2, g.trans) + ∑ p : Fin 24 × Fin 2, g.rot.toAddEquiv (V p) :=
          Finset.sum_add_distrib
      _ = (48 : ℤ) • g.trans + g.rot.toAddEquiv (∑ p : Fin 24 × Fin 2, V p) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
              Fintype.card_fin, ← map_sum]
          rfl
      _ = (48 : ℤ) • g.trans + (24 : ℤ) • g.rot.toAddEquiv (e8Leech 0) := by
          rw [hsum_V, map_zsmul]
  rw [hsum_lhs, hsum_V] at hsum_act
  apply Subtype.ext; funext i
  have hi := congrArg (fun z : Leech24 => z.1 i) hsum_act
  simp only [AddSubgroup.coe_add, AddSubgroup.coe_zsmul, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hi ⊢
  omega

private lemma affStab_rot_monomial (g : AffStabA1_24) (j : Fin 24) :
    ∃ (k : Fin 24) (s : Fin 2),
      g.rot.toAddEquiv (e8Leech j) = if s = 0 then e8Leech k else -e8Leech k := by
  let v : Leech24 := ⟨vertA1 j 0, vertA1_mem_leech j 0⟩
  have h1 := g.preserves v (vertA1_isVert j 0)
  rcases (isVertA1_24_iff _).mp h1 with ⟨k, s, hks⟩
  have h2v : (2 : ℤ) • v = e8Leech 0 + e8Leech j := by
    apply Subtype.ext; funext i
    simp only [AddSubgroup.coe_zsmul, AddSubgroup.coe_add, Pi.smul_apply, Pi.add_apply,
      smul_eq_mul, v, vertA1, hA1_24, e8Leech, e8Vec]
    split_ifs <;> omega
  have hbary := affStab_fixes_barycenter g
  have h2img : (2 : ℤ) • g.trans + (2 : ℤ) • g.rot.toAddEquiv v =
      e8Leech 0 + (if s = 0 then e8Leech k else -e8Leech k) := by
    apply Subtype.ext; funext i
    have hksi := congrFun hks i
    simp only [AddSubgroup.coe_add, AddSubgroup.coe_zsmul, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul] at hksi ⊢
    change 2 * g.trans.1 i + 2 * (g.rot.toAddEquiv v).1 i = _
    have h2' : 2 * (g.trans.1 i + (g.rot.toAddEquiv v).1 i) = 2 * vertA1 k s i := by rw [hksi]
    have hvert2 : 2 * vertA1 k s i = e8Vec 0 i + (if s = 0 then e8Vec k i else -e8Vec k i) := by
      simp only [vertA1, hA1_24, e8Vec]; split_ifs <;> omega
    have hneg_ite : ((if s = 0 then e8Leech k else -e8Leech k) : Leech24).1 i =
        if s = 0 then e8Vec k i else -e8Vec k i := by
      split_ifs <;> rfl
    rw [hneg_ite]
    have hlin : 2 * g.trans.1 i + 2 * (g.rot.toAddEquiv v).1 i = 2 * (g.trans.1 i + (g.rot.toAddEquiv v).1 i) := by ring
    change 2 * g.trans.1 i + 2 * (g.rot.toAddEquiv v).1 i = e8Vec 0 i + _
    rw [hlin, h2', hvert2]
  refine ⟨k, s, ?_⟩
  have hrot2v : (2 : ℤ) • g.rot.toAddEquiv v = g.rot.toAddEquiv (e8Leech 0) + g.rot.toAddEquiv (e8Leech j) := by
    rw [← map_zsmul, h2v, map_add]
  rw [hrot2v, ← add_assoc, hbary] at h2img
  exact add_left_cancel h2img

lemma leech24_two_smul_g24 {c : Fin 24 → ZMod 2} (hc : InG24 c) :
    (fun i : Fin 24 => (2 : ℤ) * ((c i).val : ℤ)) ∈ Leech24 := by
  refine ⟨0, ?_, ?_, ?_⟩
  · intro i; change (2 * ((c i).val : ℤ)) % 2 = 0; omega
  · have heq : (fun i : Fin 24 => (((2 * ((c i).val : ℤ) - 0) / 2 : ℤ) : ZMod 2)) = c := by
      funext i; generalize c i = v; revert v; decide +kernel
    simpa only [Fin.val_zero, Nat.cast_zero] using heq.symm ▸ hc
  · have hsum : ∑ i : Fin 24, (2 : ℤ) * ((c i).val : ℤ) = 2 * (hammingWeight c : ℤ) := by
      rw [← Finset.mul_sum, hammingWeight_eq_sum_val]
    rcases g24_four_dvd_wt hc with ⟨w, hw⟩
    rw [hsum, hw]; push_cast; omega

def w1Vec : Fin 24 → ℤ := fun i => if i = 0 then -3 else 1

lemma w1Vec_mem : w1Vec ∈ Leech24 := by
  refine ⟨1, ?_, ?_, ?_⟩
  · intro i; simp only [w1Vec]; split_ifs <;> decide
  · have hz : (fun i : Fin 24 => (((w1Vec i - 1) / 2 : ℤ) : ZMod 2)) = (0 : Fin 24 → ZMod 2) := by
      funext i; simp only [w1Vec, Pi.zero_apply]; split_ifs <;> decide
    simpa only [Fin.val_one, Nat.cast_one] using hz.symm ▸ inG24_zero
  · have hsum : ∑ i : Fin 24, w1Vec i = 20 := by decide +kernel
    rw [hsum]; decide

private lemma g24GenRow_mem (r : Fin 12) : InG24 (g24GenRow r) :=
  fun i => g24GenRow_orth i r

private lemma g24GenRow_sum_val (r : Fin 12) :
    (∑ j : Fin 24, ((g24GenRow r j).val : ℤ)) = 8 := by
  revert r; decide +kernel

/-- True self-duality / unimodularity (`Λ^* ⊆ Λ`) of the scaled Leech lattice `Leech24`. -/
lemma leech24_self_dual (v : Fin 24 → ℤ)
    (hdual : ∀ x ∈ Leech24, (8 : ℤ) ∣ dot24 v x) : v ∈ Leech24 := by
  let m : Fin 2 := ⟨(v 0 % 2).toNat, by omega⟩
  have hm0 : v 0 % 2 = (m.val : ℤ) := by dsimp [m]; omega
  have hmod2 : ∀ j : Fin 24, v j % 2 = (m.val : ℤ) := by
    intro j
    by_cases hj : j = 0
    · subst hj; exact hm0
    · have hdot : dot24 v (vertA1 j 0) = 4 * v 0 + 4 * v j := by
        have hterm : ∀ i : Fin 24, v i * vertA1 j 0 i =
            (if i = 0 then 4 * v 0 else 0) + (if i = j then 4 * v j else 0) := by
          intro i
          simp only [vertA1, hA1_24, ↓reduceIte]
          by_cases h0 : i = 0 <;> by_cases hij : i = j
          · exact absurd (h0.symm.trans hij) (Ne.symm hj)
          · subst h0; simp [hij]; ring
          · subst hij; simp [h0]; ring
          · simp [h0, hij]
        simp only [dot24, hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      rcases hdual (vertA1 j 0) (vertA1_mem_leech j 0) with ⟨k, hk⟩
      rw [hdot] at hk
      omega
  have hG24 : InG24 (fun j => (((v j - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) := by
    intro r
    let xr : Fin 24 → ℤ := fun j => 2 * ((g24GenRow r j).val : ℤ)
    have hxr_mem : xr ∈ Leech24 := leech24_two_smul_g24 (g24GenRow_mem r)
    rcases hdual xr hxr_mem with ⟨k, hk⟩
    have hdecomp : dot24 v xr =
        2 * (m.val : ℤ) * (∑ j : Fin 24, ((g24GenRow r j).val : ℤ)) +
        4 * (∑ j : Fin 24, ((g24GenRow r j).val : ℤ) * ((v j - (m.val : ℤ)) / 2)) := by
      simp only [dot24, xr, Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl; intro j _
      have hvj : v j = (m.val : ℤ) + 2 * ((v j - (m.val : ℤ)) / 2) := by
        have := hmod2 j; omega
      conv_lhs => rw [hvj]
      ring
    rw [g24GenRow_sum_val r] at hdecomp
    have hsum_even : (2 : ℤ) ∣ ∑ j : Fin 24, ((g24GenRow r j).val : ℤ) * ((v j - (m.val : ℤ)) / 2) := by
      refine ⟨k - 2 * (m.val : ℤ), ?_⟩
      linarith
    rcases hsum_even with ⟨t, ht⟩
    have hcast : ((∑ j : Fin 24, ((g24GenRow r j).val : ℤ) * ((v j - (m.val : ℤ)) / 2) : ℤ) : ZMod 2) = 0 := by
      rw [ht]; push_cast
      have h2 : (2 : ZMod 2) = 0 := by decide
      rw [h2, zero_mul]
    rw [Int.cast_sum] at hcast
    convert hcast using 1
    apply Finset.sum_congr rfl; intro j _
    rw [Int.cast_mul, Int.cast_natCast, ZMod.natCast_zmod_val]
  have hsum8 : (∑ j : Fin 24, v j) % 8 = 4 * (m.val : ℤ) := by
    have hdot : dot24 v w1Vec = (∑ j : Fin 24, v j) - 4 * v 0 := by
      have hterm : ∀ j : Fin 24, v j * w1Vec j = v j - if j = 0 then 4 * v 0 else 0 := by
        intro j; simp only [w1Vec]; split_ifs with h0
        · subst h0; ring
        · ring
      simp only [dot24, hterm, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rcases hdual w1Vec w1Vec_mem with ⟨k, hk⟩
    rw [hdot] at hk
    have hm_lt : m.val < 2 := m.isLt
    omega
  exact ⟨m, hmod2, hG24, hsum8⟩

/-- Pillar 1b matching `Leech4CSpec.leech24_even_unimodular_no_roots`. -/
theorem leech24_even_unimodular_no_roots :
    (∀ x ∈ Leech24, (16 : ℤ) ∣ normSq24 x) ∧
    (∀ x ∈ Leech24, ∀ y ∈ Leech24, (8 : ℤ) ∣ dot24 x y) ∧
    (∀ x ∈ Leech24, x ≠ 0 → (32 : ℤ) ≤ normSq24 x) ∧
    (∀ v : Fin 24 → ℤ, (∀ x ∈ Leech24, (8 : ℤ) ∣ dot24 v x) → v ∈ Leech24) :=
  ⟨leech24_even, leech24_integral, leech24_no_roots, leech24_self_dual⟩

lemma leech24_eight_smul_local (x : Leech24) :
    (8 : ℤ) • x = ∑ j : Fin 24, x.1 j • e8Leech j := by
  apply Subtype.ext; funext i
  let eval_i : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) i).comp Leech24.subtype
  have hsum : (∑ j : Fin 24, x.1 j • e8Leech j).1 i = ∑ j : Fin 24, x.1 j * e8Vec j i := by
    change eval_i (∑ j : Fin 24, x.1 j • e8Leech j) = _
    rw [map_sum]; apply Finset.sum_congr rfl; intro j _
    change (x.1 j • e8Leech j).1 i = x.1 j * e8Vec j i; simp [e8Leech]
  rw [AddSubgroup.coe_zsmul, Pi.smul_apply, smul_eq_mul, hsum]
  have h1 : ∀ j : Fin 24, x.1 j * e8Vec j i = if j = i then 8 * x.1 i else 0 := by
    intro j; simp only [e8Vec]
    by_cases h : i = j
    · subst h; simp [mul_comm]
    · have h' : j ≠ i := Ne.symm h; simp [h, h']
  simp [h1]

/-- Pure-algebraic bound: every affine stabilizer of the concrete `A_1^{24}` deep hole
maps injectively into `G24 × G24Aut`. -/
lemma affStabA1_24_card_le :
    Fintype.card AffStabA1_24 ≤ 4096 * Fintype.card G24Aut := by
  -- Extract (σ, s) for every g : AffStabA1_24 via `affStab_rot_monomial`
  have hmon : ∀ g : AffStabA1_24, ∃ (σ : Equiv.Perm (Fin 24)) (s : Fin 24 → Fin 2),
      (∀ j : Fin 24, g.rot.toAddEquiv (e8Leech j) = if s j = 0 then e8Leech (σ j) else -e8Leech (σ j)) ∧
      σ ∈ G24Aut ∧
      InG24 (fun j : Fin 24 => if s j = 0 then (0 : ZMod 2) else 1) := by
    intro g
    choose p s hps using affStab_rot_monomial g
    have hpinj : Function.Injective p := by
      intro j₁ j₂ h
      have h1 := hps j₁; have h2 := hps j₂; rw [h] at h1
      by_cases hs : s j₁ = s j₂
      · rw [hs] at h1
        have heq := g.rot.toAddEquiv.injective (h1.trans h2.symm)
        have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
        by_contra hne
        simp [e8Leech, e8Vec, hne] at hv
      · have hneg : g.rot.toAddEquiv (e8Leech j₁) = -g.rot.toAddEquiv (e8Leech j₂) := by
          rw [h1, h2]
          have hfin2 : ∀ x : Fin 2, x = 0 ∨ x = 1 := fun x => by
            have := x.isLt; rcases (by omega : x.val = 0 ∨ x.val = 1) with hv | hv
            · exact Or.inl (Fin.ext hv)
            · exact Or.inr (Fin.ext hv)
          rcases hfin2 (s j₁) with hs1 | hs1 <;> rcases hfin2 (s j₂) with hs2 | hs2 <;> simp_all
        rw [← map_neg] at hneg
        have heq := g.rot.toAddEquiv.injective hneg
        have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
        by_contra hne
        simp [e8Leech, e8Vec, hne] at hv
    let σ : Equiv.Perm (Fin 24) := Equiv.ofBijective p (Finite.injective_iff_bijective.mp hpinj)
    have hσ_eq : ∀ j, σ j = p j := fun _ => rfl
    have happly : ∀ (x : Leech24) (k : Fin 24),
        (g.rot.toAddEquiv x).1 k =
        (if s (σ.symm k) = 0 then (1 : ℤ) else -1) * x.1 (σ.symm k) := by
      intro x k
      have h8 : (8 : ℤ) • g.rot.toAddEquiv x =
          ∑ j : Fin 24, x.1 j • g.rot.toAddEquiv (e8Leech j) := by
        rw [← map_zsmul, leech24_eight_smul_local, map_sum]
        apply Finset.sum_congr rfl; intro j _; rw [map_zsmul]
      let eval_k : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) k).comp Leech24.subtype
      have hk := congrArg eval_k h8
      rw [map_sum] at hk
      have hterm : ∀ j : Fin 24, eval_k (x.1 j • g.rot.toAddEquiv (e8Leech j)) =
          if j = σ.symm k then 8 * ((if s j = 0 then (1 : ℤ) else -1) * x.1 j) else 0 := by
        intro j
        change x.1 j * (g.rot.toAddEquiv (e8Leech j)).1 k = _
        rw [hps j]
        have hkj : (k = p j) ↔ (j = σ.symm k) := by
          rw [← hσ_eq j, eq_comm (a := j), Equiv.symm_apply_eq, eq_comm]
        by_cases h : j = σ.symm k
        · have hkp : k = p j := hkj.mpr h
          have h1 : (if j = σ.symm k then 8 * ((if s j = 0 then (1 : ℤ) else -1) * x.1 j) else 0) =
              8 * ((if s j = 0 then (1 : ℤ) else -1) * x.1 j) := by
            rw [ite_eq_left_iff]; intro hn; exact absurd h hn
          rw [h1, hkp]; split_ifs <;> simp [e8Leech, e8Vec] <;> ring
        · have hkp : k ≠ p j := mt hkj.mp h
          have h1 : (if j = σ.symm k then 8 * ((if s j = 0 then (1 : ℤ) else -1) * x.1 j) else 0) = 0 := by
            rw [ite_eq_right_iff]; intro hp; exact absurd hp h
          rw [h1]; split_ifs <;> simp [e8Leech, e8Vec, hkp]
      simp only [hterm, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hk
      change 8 * (g.rot.toAddEquiv x).1 k = _ at hk
      omega
    have hσ_mem : σ ∈ G24Aut := by
      intro c hc
      let x : Leech24 := ⟨fun i => 2 * ((c i).val : ℤ), leech24_two_smul_g24 hc⟩
      rcases (g.rot.toAddEquiv x).2 with ⟨m, hm, hgc, _⟩
      have hm0 : m.val = 0 := by
        have h0 := hm 0
        rw [happly x 0] at h0
        dsimp [x] at h0
        split_ifs at h0 <;> (have := m.isLt; omega)
      have heq : (fun k : Fin 24 => ((((g.rot.toAddEquiv x).1 k - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) =
          fun k : Fin 24 => c (σ.symm k) := by
        funext k
        rw [happly x k, hm0]
        dsimp [x]
        generalize c (σ.symm k) = v
        split_ifs <;> (revert v; decide +kernel)
      rwa [heq] at hgc
    have hs_mem : InG24 (fun j : Fin 24 => if s j = 0 then (0 : ZMod 2) else 1) := by
      let w1 : Leech24 := ⟨w1Vec, w1Vec_mem⟩
      rcases (g.rot.toAddEquiv w1).2 with ⟨m, hm, hgc, _⟩
      have hm1 : m.val = 1 := by
        have h0 := hm 0
        rw [happly w1 0] at h0
        dsimp [w1, w1Vec] at h0
        have := m.isLt
        split_ifs at h0 <;> omega
      have heq : (fun k : Fin 24 => ((((g.rot.toAddEquiv w1).1 k - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) =
          fun k : Fin 24 => if s (σ.symm k) = 0 then (0 : ZMod 2) else 1 := by
        funext k
        rw [happly w1 k, hm1]
        dsimp [w1, w1Vec]
        split_ifs <;> decide
      rw [heq] at hgc
      have hinv := G24Aut.inv_mem hσ_mem _ hgc
      have hsimp : (fun j : Fin 24 => (if s (σ.symm (σ⁻¹.symm j)) = 0 then (0 : ZMod 2) else 1)) =
          fun j : Fin 24 => if s j = 0 then (0 : ZMod 2) else 1 := by
        funext j
        have hss : σ.symm (σ⁻¹.symm j) = j := by change σ.symm (σ j) = j; simp
        rw [hss]
      rwa [hsimp] at hinv
    exact ⟨σ, s, hps, hσ_mem, hs_mem⟩
  choose σ s hps hσ_mem hs_mem using hmon
  let embed : AffStabA1_24 → { c : Fin 24 → ZMod 2 // InG24 c } × G24Aut :=
    fun g => (⟨fun j => if s g j = 0 then 0 else 1, hs_mem g⟩, ⟨σ g, hσ_mem g⟩)
  have hinj : Function.Injective embed := by
    intro g₁ g₂ h
    have hσ_eq : σ g₁ = σ g₂ := congrArg (fun p => p.2.1) h
    have hs_eq : ∀ j : Fin 24, s g₁ j = s g₂ j := by
      intro j
      have hj := congrFun (congrArg (fun p => p.1.1) h) j
      dsimp [embed] at hj
      have hfin2 : ∀ x : Fin 2, x = 0 ∨ x = 1 := fun x => by
        have := x.isLt; rcases (by omega : x.val = 0 ∨ x.val = 1) with hv | hv
        · exact Or.inl (Fin.ext hv)
        · exact Or.inr (Fin.ext hv)
      rcases hfin2 (s g₁ j) with hs1 | hs1 <;> rcases hfin2 (s g₂ j) with hs2 | hs2 <;> simp_all
    have hrot_basis : ∀ j : Fin 24, g₁.rot.toAddEquiv (e8Leech j) = g₂.rot.toAddEquiv (e8Leech j) := by
      intro j; rw [hps g₁ j, hps g₂ j, hσ_eq, hs_eq j]
    have hrot_eq : g₁.rot = g₂.rot := by
      apply leechAutToBox_injective
      funext j i; apply Subtype.ext
      exact congrArg (fun z : Leech24 => z.1 i) (hrot_basis j)
    have htrans_eq : g₁.trans = g₂.trans := by
      have hb1 := affStab_fixes_barycenter g₁
      have hb2 := affStab_fixes_barycenter g₂
      rw [hrot_eq] at hb1
      have h2t : (2 : ℤ) • g₁.trans = (2 : ℤ) • g₂.trans := add_right_cancel (hb1.trans hb2.symm)
      apply Subtype.ext; funext i
      have hi := congrArg (fun z : Leech24 => z.1 i) h2t
      simp only [AddSubgroup.coe_zsmul, Pi.smul_apply, smul_eq_mul] at hi
      omega
    exact AffStabA1_24.ext htrans_eq hrot_eq
  have hle := Fintype.card_le_of_injective embed hinj
  rw [Fintype.card_prod, card_g24] at hle
  exact hle

end Leech4C.GolayLeech
