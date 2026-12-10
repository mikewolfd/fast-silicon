/-
  Leech4C_GroupIV.lean
  ====================
  Pure-kernel Lean 4.36 proofs for Group IV (6 orbits):
    - `#19 D4^6`        (`|H6| * |H6Aut| ≤ 64 * 2160 = 138240`)
    - `#294 d4^6 a1`    (`|H6Aut| ≤ 2160 = 720 * 3`, kernel of `H6Aut → S_6` is `A_3`)
    - `#295 d4^5 a2 a1^3` (`|H6Stab1| ≤ 360` via 6 cosets from `h6Trans18`)
    - `#288 d5 d4^5`    (`|H6Stab1Coset| ≤ 120` via 18 cosets from `h6Trans18`)
    - `#296 d4^4 a3 a1^6` (`|H6Stab2Set| ≤ 144` via 15 cosets from `h6Trans15`)
    - `#297 d4^4 a1^9`  (`|AG23Aut| ≤ 432 = 9 * 8 * 6` via 3-point affine frame rigidity)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Leech4CDefs
import Leech4CWitnessData

open scoped BigOperators
open Leech4C

namespace Leech4C.GroupIV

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

/-! ### Part 1: Exact Hexacode Size `|H6| = 64` -/

lemma card_h6 : Fintype.card { x // InH6 x } = 64 := by
  let e : (Fin 4 × Fin 4 × Fin 4) ≃ { x // InH6 x } :=
    { toFun := fun p => ⟨h6Encode p.1 p.2.1 p.2.2, rfl⟩
      invFun := fun x => (x.1 0, x.1 1, x.1 2)
      left_inv := fun ⟨_, _, _⟩ => rfl
      right_inv := fun ⟨w, hw⟩ => Subtype.ext hw.symm }
  rw [← Fintype.card_congr e]
  decide +kernel

/-! ### Part 2: Pure-Algebraic Bound `|H6Aut| ≤ 2160 = 720 * 3` -/

private lemma s3ActF4_ext {p q : Equiv.Perm (Fin 3)} (h : ∀ x : Fin 4, s3ActF4 p x = s3ActF4 q x) :
    p = q := by
  ext i
  have hi := h ⟨i.val + 1, by omega⟩
  have hne : (⟨i.val + 1, by omega⟩ : Fin 4).val ≠ 0 := by simp
  simp only [s3ActF4, hne, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta] at hi
  have hv := congrArg Fin.val hi
  dsimp only at hv
  omega

private lemma s3_linear_fix0_eq_one (p : Equiv.Perm (Fin 3))
    (hlin : s3ActF4 p 2 = f4Mul 2 (s3ActF4 p 1)) (h0 : p 0 = 0) : p = 1 := by
  revert p hlin h0; decide +kernel

private lemma h6_ker_const_and_linear {g : H6Aut} (hp : g.1.perm = 1) :
    (∀ j : Fin 6, g.1.diag j = g.1.diag 0) ∧
    s3ActF4 (g.1.diag 0) 2 = f4Mul 2 (s3ActF4 (g.1.diag 0) 1) := by
  have hsymm1 : ∀ k : Fin 6, ((1 : Equiv.Perm (Fin 6)).symm) k = k := fun _ => rfl
  have hact : ∀ (w : Fin 6 → Fin 4) (k : Fin 6), h6Action g.1 w k = s3ActF4 (g.1.diag k) (w k) := by
    intro w k; simp [h6Action, hp, hsymm1]
  have h1 : ∀ x : Fin 4, h6Action g.1 (h6Encode x 0 0) = h6Encode (s3ActF4 (g.1.diag 0) x) 0 0 := by
    intro x
    have hmem : InH6 (h6Action g.1 (h6Encode x 0 0)) := g.2 _ rfl
    rw [hmem]
    have h0 : h6Action g.1 (h6Encode x 0 0) 0 = s3ActF4 (g.1.diag 0) x := hact _ 0
    have h1' : h6Action g.1 (h6Encode x 0 0) 1 = 0 := by rw [hact _ 1]; rfl
    have h2' : h6Action g.1 (h6Encode x 0 0) 2 = 0 := by rw [hact _ 2]; rfl
    rw [h0, h1', h2']
  have hd30 : g.1.diag 3 = g.1.diag 0 := by
    apply s3ActF4_ext; intro x
    have h3 := congrFun (h1 x) 3
    have hf : ∀ y : Fin 4, h6Encode y 0 0 3 = y := by decide +kernel
    simpa [hact, hf] using h3
  have hd40 : g.1.diag 4 = g.1.diag 0 := by
    apply s3ActF4_ext; intro x
    have h4 := congrFun (h1 x) 4
    have hf : ∀ y : Fin 4, h6Encode y 0 0 4 = y := by decide +kernel
    simpa [hact, hf] using h4
  have hd50 : g.1.diag 5 = g.1.diag 0 := by
    apply s3ActF4_ext; intro x
    have h5 := congrFun (h1 x) 5
    have hf : ∀ y : Fin 4, h6Encode y 0 0 5 = y := by decide +kernel
    simpa [hact, hf] using h5
  have h2 : ∀ x : Fin 4, h6Action g.1 (h6Encode 0 x 0) = h6Encode 0 (s3ActF4 (g.1.diag 1) x) 0 := by
    intro x
    have hmem : InH6 (h6Action g.1 (h6Encode 0 x 0)) := g.2 _ rfl
    rw [hmem]
    have h0' : h6Action g.1 (h6Encode 0 x 0) 0 = 0 := by rw [hact _ 0]; rfl
    have h1' : h6Action g.1 (h6Encode 0 x 0) 1 = s3ActF4 (g.1.diag 1) x := hact _ 1
    have h2' : h6Action g.1 (h6Encode 0 x 0) 2 = 0 := by rw [hact _ 2]; rfl
    rw [h0', h1', h2']
  have hd10 : g.1.diag 1 = g.1.diag 0 := by
    apply s3ActF4_ext; intro x
    have h3 := congrFun (h2 x) 3
    have hf : ∀ y : Fin 4, h6Encode 0 y 0 3 = y := by decide +kernel
    have h3' : s3ActF4 (g.1.diag 3) x = s3ActF4 (g.1.diag 1) x := by
      simpa [hact, hf] using h3
    rw [hd30] at h3'; exact h3'.symm
  have h3 : ∀ x : Fin 4, h6Action g.1 (h6Encode 0 0 x) = h6Encode 0 0 (s3ActF4 (g.1.diag 2) x) := by
    intro x
    have hmem : InH6 (h6Action g.1 (h6Encode 0 0 x)) := g.2 _ rfl
    rw [hmem]
    have h0' : h6Action g.1 (h6Encode 0 0 x) 0 = 0 := by rw [hact _ 0]; rfl
    have h1' : h6Action g.1 (h6Encode 0 0 x) 1 = 0 := by rw [hact _ 1]; rfl
    have h2' : h6Action g.1 (h6Encode 0 0 x) 2 = s3ActF4 (g.1.diag 2) x := hact _ 2
    rw [h0', h1', h2']
  have hd20 : g.1.diag 2 = g.1.diag 0 := by
    apply s3ActF4_ext; intro x
    have h3c := congrFun (h3 x) 3
    have hf : ∀ y : Fin 4, h6Encode 0 0 y 3 = y := by decide +kernel
    have h3' : s3ActF4 (g.1.diag 3) x = s3ActF4 (g.1.diag 2) x := by
      simpa [hact, hf] using h3c
    rw [hd30] at h3'; exact h3'.symm
  have hlin : s3ActF4 (g.1.diag 0) 2 = f4Mul 2 (s3ActF4 (g.1.diag 0) 1) := by
    have h4 := congrFun (h2 1) 4
    have hf4 : ∀ y : Fin 4, h6Encode 0 y 0 4 = f4Mul 2 y := by decide +kernel
    have hm21 : f4Mul 2 1 = 2 := rfl
    have h4' : s3ActF4 (g.1.diag 4) 2 = f4Mul 2 (s3ActF4 (g.1.diag 1) 1) := by
      simpa [hact, hf4, hm21] using h4
    rwa [hd40, hd10] at h4'
  refine ⟨fun j => ?_, hlin⟩
  fin_cases j
  · rfl
  · exact hd10
  · exact hd20
  · exact hd30
  · exact hd40
  · exact hd50

lemma card_h6Aut_le : Fintype.card H6Aut ≤ 2160 := by
  let f : H6Aut → Equiv.Perm (Fin 6) × Fin 3 := fun g => (g.1.perm, g.1.diag 0 0)
  have hfinj : Function.Injective f := by
    intro g₁ g₂ h
    have hp : g₁.1.perm = g₂.1.perm := congrArg Prod.fst h
    have hd0 : g₁.1.diag 0 0 = g₂.1.diag 0 0 := congrArg Prod.snd h
    let q : H6Aut := g₁⁻¹ * g₂
    have hqp : q.1.perm = 1 := by
      change g₁.1.perm⁻¹ * g₂.1.perm = 1
      rw [hp, inv_mul_cancel]
    have ⟨hqconst, hqlin⟩ := h6_ker_const_and_linear hqp
    have hq00 : q.1.diag (g₁.1.perm.symm 0) 0 = 0 := by
      change ((g₁.1.diag (g₁.1.perm (g₁.1.perm.symm 0)))⁻¹ * g₂.1.diag (g₁.1.perm (g₁.1.perm.symm 0))) 0 = 0
      simp only [Equiv.apply_symm_apply, Equiv.Perm.mul_apply, Equiv.Perm.inv_def, ← hd0,
        Equiv.symm_apply_apply]
    have hq0fix : q.1.diag 0 0 = 0 := by
      rw [← hqconst (g₁.1.perm.symm 0)]; exact hq00
    have hq0_one : q.1.diag 0 = 1 := s3_linear_fix0_eq_one (q.1.diag 0) hqlin hq0fix
    have hq1 : q = 1 := by
      apply Subtype.ext; apply MonPerm.ext
      · exact hqp
      · funext j; rw [hqconst j, hq0_one]; rfl
    exact inv_mul_eq_one.mp hq1
  have hle := Fintype.card_le_of_injective f hfinj
  rw [Fintype.card_prod, Fintype.card_perm, Fintype.card_fin, Fintype.card_fin] at hle
  have h720 : Nat.factorial 6 * 3 = 2160 := by decide
  omega

/-! ### Part 3: Verified Coset Witnesses for `H6Stab1`, `H6Stab1Coset`, `H6Stab2Set` -/

private def s3Fwd (idx : Nat) (i : Fin 3) : Fin 3 :=
  match idx, i.val with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 2
  | 1, 0 => 1 | 1, 1 => 2 | 1, 2 => 0
  | 2, 0 => 2 | 2, 1 => 0 | 2, 2 => 1
  | 3, 0 => 0 | 3, 1 => 2 | 3, 2 => 1
  | 4, 0 => 1 | 4, 1 => 0 | 4, 2 => 2
  | 5, 0 => 2 | 5, 1 => 1 | 5, 2 => 0
  | _, _ => i

private def s3Bwd (idx : Nat) (i : Fin 3) : Fin 3 :=
  match idx, i.val with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 2
  | 1, 0 => 2 | 1, 1 => 0 | 1, 2 => 1
  | 2, 0 => 1 | 2, 1 => 2 | 2, 2 => 0
  | 3, 0 => 0 | 3, 1 => 2 | 3, 2 => 1
  | 4, 0 => 1 | 4, 1 => 0 | 4, 2 => 2
  | 5, 0 => 2 | 5, 1 => 1 | 5, 2 => 0
  | _, _ => i

private lemma s3Bwd_s3Fwd (idx : Fin 6) (i : Fin 3) : s3Bwd idx.val (s3Fwd idx.val i) = i := by
  revert idx i; decide +kernel

private lemma s3Fwd_s3Bwd (idx : Fin 6) (i : Fin 3) : s3Fwd idx.val (s3Bwd idx.val i) = i := by
  revert idx i; decide +kernel

private def s3FromIdx (idx : Nat) : Equiv.Perm (Fin 3) :=
  if h : idx < 6 then
    ⟨s3Fwd idx, s3Bwd idx, s3Bwd_s3Fwd ⟨idx, h⟩, s3Fwd_s3Bwd ⟨idx, h⟩⟩
  else 1

private lemma s3ActF4_f4Add (p : Equiv.Perm (Fin 3)) (x y : Fin 4) :
    s3ActF4 p (f4Add x y) = f4Add (s3ActF4 p x) (s3ActF4 p y) := by
  revert p x y; decide +kernel

private lemma f4Add_comm (x y : Fin 4) : f4Add x y = f4Add y x := by revert x y; decide +kernel
private lemma f4Add_assoc (x y z : Fin 4) : f4Add (f4Add x y) z = f4Add x (f4Add y z) := by
  revert x y z; decide +kernel
private lemma f4Mul_f4Add (c x y : Fin 4) : f4Mul c (f4Add x y) = f4Add (f4Mul c x) (f4Mul c y) := by
  revert c x y; decide +kernel

private lemma f4Add_interchange (a b c d : Fin 4) :
    f4Add (f4Add a b) (f4Add c d) = f4Add (f4Add a c) (f4Add b d) := by
  rw [f4Add_assoc, ← f4Add_assoc b c d, f4Add_comm b c, f4Add_assoc c b d, ← f4Add_assoc]

private lemma f4Add_interchange3 (x y z x' y' z' : Fin 4) :
    f4Add (f4Add (f4Add x y) z) (f4Add (f4Add x' y') z') =
    f4Add (f4Add (f4Add x x') (f4Add y y')) (f4Add z z') := by
  rw [f4Add_interchange (f4Add x y) z (f4Add x' y') z', f4Add_interchange x y x' y']

private lemma h6Encode_f4Add (a₁ b₁ c₁ a₂ b₂ c₂ : Fin 4) (j : Fin 6) :
    f4Add (h6Encode a₁ b₁ c₁ j) (h6Encode a₂ b₂ c₂ j) =
    h6Encode (f4Add a₁ a₂) (f4Add b₁ b₂) (f4Add c₁ c₂) j := by
  fin_cases j
  · rfl
  · rfl
  · rfl
  · simp only [h6Encode, f4Add_interchange3]
  · simp only [h6Encode, f4Mul_f4Add, f4Add_interchange3]
  · simp only [h6Encode, f4Mul_f4Add, f4Add_interchange3]

private lemma inH6_f4Add {w₁ w₂ : Fin 6 → Fin 4} (h₁ : InH6 w₁) (h₂ : InH6 w₂) :
    InH6 (fun j => f4Add (w₁ j) (w₂ j)) := by
  funext j
  conv_lhs => rw [h₁, h₂]
  exact h6Encode_f4Add (w₁ 0) (w₁ 1) (w₁ 2) (w₂ 0) (w₂ 1) (w₂ 2) j

private lemma h6Action_f4Add (g : MonPerm 6 (Equiv.Perm (Fin 3))) (w₁ w₂ : Fin 6 → Fin 4) :
    h6Action g (fun j => f4Add (w₁ j) (w₂ j)) =
    fun j => f4Add (h6Action g w₁ j) (h6Action g w₂ j) := by
  funext j; simp only [h6Action, s3ActF4_f4Add]

private lemma inH6_of_6basis (g : MonPerm 6 (Equiv.Perm (Fin 3)))
    (h1 : InH6 (h6Action g (h6Encode 1 0 0)))
    (h2 : InH6 (h6Action g (h6Encode 2 0 0)))
    (h3 : InH6 (h6Action g (h6Encode 0 1 0)))
    (h4 : InH6 (h6Action g (h6Encode 0 2 0)))
    (h5 : InH6 (h6Action g (h6Encode 0 0 1)))
    (h6 : InH6 (h6Action g (h6Encode 0 0 2))) :
    g ∈ H6Aut := by
  have h0 : InH6 (h6Action g (h6Encode 0 0 0)) := by
    have hz : h6Action g (h6Encode 0 0 0) = h6Encode 0 0 0 := by
      funext j
      have : h6Encode 0 0 0 (g.perm.symm j) = 0 := by generalize g.perm.symm j = k; fin_cases k <;> rfl
      have h0j : h6Encode 0 0 0 j = 0 := by fin_cases j <;> rfl
      simp [h6Action, this, h0j, s3ActF4]
    rw [hz]; rfl
  have ha : ∀ a : Fin 4, InH6 (h6Action g (h6Encode a 0 0)) := by
    intro a; fin_cases a
    · exact h0
    · exact h1
    · exact h2
    · change InH6 (h6Action g (h6Encode 3 0 0))
      have : h6Encode 3 0 0 = fun j => f4Add (h6Encode 1 0 0 j) (h6Encode 2 0 0 j) := by
        funext j; exact (h6Encode_f4Add 1 0 0 2 0 0 j).symm
      rw [this, h6Action_f4Add]; exact inH6_f4Add h1 h2
  have hb : ∀ b : Fin 4, InH6 (h6Action g (h6Encode 0 b 0)) := by
    intro b; fin_cases b
    · exact h0
    · exact h3
    · exact h4
    · change InH6 (h6Action g (h6Encode 0 3 0))
      have : h6Encode 0 3 0 = fun j => f4Add (h6Encode 0 1 0 j) (h6Encode 0 2 0 j) := by
        funext j; exact (h6Encode_f4Add 0 1 0 0 2 0 j).symm
      rw [this, h6Action_f4Add]; exact inH6_f4Add h3 h4
  have hc : ∀ c : Fin 4, InH6 (h6Action g (h6Encode 0 0 c)) := by
    intro c; fin_cases c
    · exact h0
    · exact h5
    · exact h6
    · change InH6 (h6Action g (h6Encode 0 0 3))
      have : h6Encode 0 0 3 = fun j => f4Add (h6Encode 0 0 1 j) (h6Encode 0 0 2 j) := by
        funext j; exact (h6Encode_f4Add 0 0 1 0 0 2 j).symm
      rw [this, h6Action_f4Add]; exact inH6_f4Add h5 h6
  intro w hw
  rw [hw]
  have hdecomp : h6Encode (w 0) (w 1) (w 2) =
      fun j => f4Add (f4Add (h6Encode (w 0) 0 0 j) (h6Encode 0 (w 1) 0 j)) (h6Encode 0 0 (w 2) j) := by
    funext j
    have hstep1 := h6Encode_f4Add (w 0) 0 0 0 (w 1) 0 j
    have hstep2 := h6Encode_f4Add (f4Add (w 0) 0) (f4Add 0 (w 1)) (f4Add 0 0) 0 0 (w 2) j
    have hz0 : ∀ x : Fin 4, f4Add x 0 = x := by decide +kernel
    have h0z : ∀ x : Fin 4, f4Add 0 x = x := by decide +kernel
    rw [hstep1, hstep2, hz0, h0z, hz0, hz0, hz0, h0z]
  rw [hdecomp, h6Action_f4Add, h6Action_f4Add]
  exact inH6_f4Add (inH6_f4Add (ha (w 0)) (hb (w 1))) (hc (w 2))

private def h6ArrPermFn (arr : Array Nat) (i : Fin 6) : Fin 6 :=
  ⟨arr.getD i.val 0 % 6, Nat.mod_lt _ (by decide)⟩

private def h6ArrInvFn (arr : Array Nat) (j : Fin 6) : Fin 6 :=
  match (List.finRange 6).find? (fun i => arr.getD i.val 0 == j.val) with
  | some i => i
  | none => 0

private def h6Raw18 (k : Fin 18) := Leech4C.Witness.h6Trans18.getD k.val (0, 1, #[], #[])
private def h6Raw15 (k : Fin 15) := Leech4C.Witness.h6Trans15.getD k.val (0, 1, #[], #[])

private lemma h6Wit18_left (k : Fin 18) (i : Fin 6) :
    h6ArrInvFn (h6Raw18 k).2.2.1 (h6ArrPermFn (h6Raw18 k).2.2.1 i) = i := by
  revert k i; decide +kernel

private lemma h6Wit18_right (k : Fin 18) (j : Fin 6) :
    h6ArrPermFn (h6Raw18 k).2.2.1 (h6ArrInvFn (h6Raw18 k).2.2.1 j) = j := by
  revert k j; decide +kernel

private def h6Wit18Mon (k : Fin 18) : MonPerm 6 (Equiv.Perm (Fin 3)) :=
  ⟨⟨h6ArrPermFn (h6Raw18 k).2.2.1, h6ArrInvFn (h6Raw18 k).2.2.1,
    h6Wit18_left k, h6Wit18_right k⟩,
   fun j => s3FromIdx ((h6Raw18 k).2.2.2.getD j.val 0)⟩

private lemma h6Wit18_mem (k : Fin 18) : h6Wit18Mon k ∈ H6Aut := by
  apply inH6_of_6basis
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel

private def h6Wit18 (k : Fin 18) : H6Aut := ⟨h6Wit18Mon k, h6Wit18_mem k⟩

private lemma h6Wit18_img (k : Fin 18) :
    ((h6Wit18 k).1.perm 0).val = k.val / 3 ∧
    ((h6Wit18 k).1.diag ((h6Wit18 k).1.perm 0) 0).val = k.val % 3 := by
  revert k; decide +kernel

lemma card_h6Stab1Coset_le : Fintype.card H6Stab1Coset ≤ 120 := by
  have h := card_mul_le_of_cosets H6Stab1Coset h6Wit18 (by
    intro a b hab
    rcases hab with ⟨hp, hd⟩
    have hp' : (h6Wit18 a).1.perm.symm ((h6Wit18 b).1.perm 0) = 0 := hp
    have hpeq : (h6Wit18 b).1.perm 0 = (h6Wit18 a).1.perm 0 :=
      (Equiv.symm_apply_eq (h6Wit18 a).1.perm).mp hp'
    have hdiv : a.val / 3 = b.val / 3 := by
      have ha := (h6Wit18_img a).1
      have hb := (h6Wit18_img b).1
      have := congrArg Fin.val hpeq
      omega
    have hd' : ((h6Wit18 a).1.diag ((h6Wit18 a).1.perm 0)).symm
        ((h6Wit18 b).1.diag ((h6Wit18 a).1.perm 0) 0) = 0 := hd
    have hdeq : (h6Wit18 b).1.diag ((h6Wit18 b).1.perm 0) 0 =
        (h6Wit18 a).1.diag ((h6Wit18 a).1.perm 0) 0 := by
      have h1 : (h6Wit18 b).1.diag ((h6Wit18 a).1.perm 0) 0 =
          (h6Wit18 a).1.diag ((h6Wit18 a).1.perm 0) 0 :=
        (Equiv.symm_apply_eq _).mp hd'
      conv_lhs at h1 => rw [← hpeq]
      exact h1
    have hmod : a.val % 3 = b.val % 3 := by
      have ha := (h6Wit18_img a).2
      have hb := (h6Wit18_img b).2
      have := congrArg Fin.val hdeq
      omega
    exact Fin.ext (by omega))
  rw [Fintype.card_fin] at h
  have htot := card_h6Aut_le
  omega

lemma card_h6Stab1_le : Fintype.card H6Stab1 ≤ 360 := by
  let w6 : Fin 6 → H6Aut := fun j => h6Wit18 ⟨3 * j.val, by omega⟩
  have h := card_mul_le_of_cosets H6Stab1 w6 (by
    intro a b hab
    have hp' : (w6 a).1.perm.symm ((w6 b).1.perm 0) = 0 := hab
    have hpeq : (w6 b).1.perm 0 = (w6 a).1.perm 0 :=
      (Equiv.symm_apply_eq (w6 a).1.perm).mp hp'
    have ha : ((w6 a).1.perm 0).val = a.val := by
      have h1 := (h6Wit18_img ⟨3 * a.val, by omega⟩).1
      dsimp [w6] at h1 ⊢; omega
    have hb : ((w6 b).1.perm 0).val = b.val := by
      have h1 := (h6Wit18_img ⟨3 * b.val, by omega⟩).1
      dsimp [w6] at h1 ⊢; omega
    have hv := congrArg Fin.val hpeq
    exact Fin.ext (by omega))
  rw [Fintype.card_fin] at h
  have htot := card_h6Aut_le
  omega

private lemma h6Wit15_left (k : Fin 15) (i : Fin 6) :
    h6ArrInvFn (h6Raw15 k).2.2.1 (h6ArrPermFn (h6Raw15 k).2.2.1 i) = i := by
  revert k i; decide +kernel

private lemma h6Wit15_right (k : Fin 15) (j : Fin 6) :
    h6ArrPermFn (h6Raw15 k).2.2.1 (h6ArrInvFn (h6Raw15 k).2.2.1 j) = j := by
  revert k j; decide +kernel

private def h6Wit15Mon (k : Fin 15) : MonPerm 6 (Equiv.Perm (Fin 3)) :=
  ⟨⟨h6ArrPermFn (h6Raw15 k).2.2.1, h6ArrInvFn (h6Raw15 k).2.2.1,
    h6Wit15_left k, h6Wit15_right k⟩,
   fun j => s3FromIdx ((h6Raw15 k).2.2.2.getD j.val 0)⟩

private lemma h6Wit15_mem (k : Fin 15) : h6Wit15Mon k ∈ H6Aut := by
  apply inH6_of_6basis
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel
  · revert k; decide +kernel

private def h6Wit15 (k : Fin 15) : H6Aut := ⟨h6Wit15Mon k, h6Wit15_mem k⟩

private lemma h6Wit15_pair_disj (a b : Fin 15) :
    ((h6Wit15 b).1.perm 0 = (h6Wit15 a).1.perm 0 ∨ (h6Wit15 b).1.perm 0 = (h6Wit15 a).1.perm 1) →
    ((h6Wit15 b).1.perm 1 = (h6Wit15 a).1.perm 0 ∨ (h6Wit15 b).1.perm 1 = (h6Wit15 a).1.perm 1) →
    a = b := by
  revert a b; decide +kernel

lemma card_h6Stab2Set_le : Fintype.card H6Stab2Set ≤ 144 := by
  have h := card_mul_le_of_cosets H6Stab2Set h6Wit15 (by
    intro a b hab
    have h0 := hab 0 (by simp)
    have h1 := hab 1 (by simp)
    simp only [Finset.mem_insert, Finset.mem_singleton] at h0 h1
    change (h6Wit15 a).1.perm.symm ((h6Wit15 b).1.perm 0) = 0 ∨
      (h6Wit15 a).1.perm.symm ((h6Wit15 b).1.perm 0) = 1 at h0
    change (h6Wit15 a).1.perm.symm ((h6Wit15 b).1.perm 1) = 0 ∨
      (h6Wit15 a).1.perm.symm ((h6Wit15 b).1.perm 1) = 1 at h1
    rw [Equiv.symm_apply_eq, Equiv.symm_apply_eq] at h0 h1
    exact h6Wit15_pair_disj a b h0 h1)
  rw [Fintype.card_fin] at h
  have htot := card_h6Aut_le
  omega

/-! ### Part 4: Affine Plane `AG(2, 3)` Rigidity (`|AG23Aut| ≤ 432 = 9 * 8 * 6`) -/

private abbrev AGPt := ZMod 3 × ZMod 3

private def thirdAGPt (p q : AGPt) : AGPt := (-(p.1 + q.1), -(p.2 + q.2))

private lemma ag23_line_iff_triple (L : Finset AGPt) :
    IsAG23Line L ↔ ∃ p q : AGPt, p ≠ q ∧ L = {p, q, thirdAGPt p q} := by
  constructor
  · rintro ⟨a, b, c, hne, rfl⟩
    have hall : ∀ (a b c : ZMod 3), (a ≠ 0 ∨ b ≠ 0) →
        ∃ p q : AGPt, p ≠ q ∧
          Finset.univ.filter (fun pt : AGPt => a * pt.1 + b * pt.2 = c) =
          {p, q, thirdAGPt p q} := by
      decide +kernel
    exact hall a b c hne
  · rintro ⟨p, q, hpq, rfl⟩
    have hall : ∀ p q : AGPt, p ≠ q →
        ∃ a b c : ZMod 3, (a ≠ 0 ∨ b ≠ 0) ∧
          ({p, q, thirdAGPt p q} : Finset AGPt) =
          Finset.univ.filter (fun pt : AGPt => a * pt.1 + b * pt.2 = c) := by
      decide +kernel
    exact hall p q hpq

private lemma thirdAGPt_ne (p q : AGPt) (hpq : p ≠ q) :
    thirdAGPt p q ≠ p ∧ thirdAGPt p q ≠ q := by
  revert p q hpq; decide +kernel

private lemma ag23_line_third_unique (p q r : AGPt) (hpq : p ≠ q)
    (hL : IsAG23Line {p, q, r}) : r = thirdAGPt p q := by
  rcases hL with ⟨a, b, c, _, heq⟩
  have hmem : ∀ x : AGPt, x ∈ ({p, q, r} : Finset AGPt) → a * x.1 + b * x.2 = c := by
    intro x hx; rw [heq, Finset.mem_filter] at hx; exact hx.2
  have hp := hmem p (by simp)
  have hq := hmem q (by simp)
  have ht_on : a * (thirdAGPt p q).1 + b * (thirdAGPt p q).2 = c := by
    have h3 : (3 : ZMod 3) = 0 := by decide
    dsimp [thirdAGPt]
    calc a * -(p.1 + q.1) + b * -(p.2 + q.2)
        = -((a * p.1 + b * p.2) + (a * q.1 + b * q.2)) := by ring
      _ = -(c + c) := by rw [hp, hq]
      _ = c - (3 : ZMod 3) * c := by ring
      _ = c := by rw [h3, zero_mul, sub_zero]
  have ht_mem : thirdAGPt p q ∈ ({p, q, r} : Finset AGPt) := by
    rw [heq, Finset.mem_filter]
    exact ⟨Finset.mem_univ _, ht_on⟩
  simp only [Finset.mem_insert, Finset.mem_singleton] at ht_mem
  have htn := thirdAGPt_ne p q hpq
  rcases ht_mem with h1 | h2 | h3
  · exact absurd h1 htn.1
  · exact absurd h2 htn.2
  · exact h3.symm

private lemma ag23Aut_map_third (σ : AG23Aut) (p q : AGPt) (hpq : p ≠ q) :
    σ.1 (thirdAGPt p q) = thirdAGPt (σ.1 p) (σ.1 q) := by
  have hL : IsAG23Line {p, q, thirdAGPt p q} := (ag23_line_iff_triple _).mpr ⟨p, q, hpq, rfl⟩
  have himg : IsAG23Line (({p, q, thirdAGPt p q} : Finset AGPt).image σ.1) := σ.2 _ hL
  have heq : ({p, q, thirdAGPt p q} : Finset AGPt).image σ.1 =
      {σ.1 p, σ.1 q, σ.1 (thirdAGPt p q)} := by
    simp [Finset.image_insert, Finset.image_singleton]
  rw [heq] at himg
  exact ag23_line_third_unique (σ.1 p) (σ.1 q) (σ.1 (thirdAGPt p q))
    (σ.1.injective.ne hpq) himg

private lemma ag23Frame_inj :
    Function.Injective (fun σ : AG23Aut => (σ.1 (0, 0), σ.1 (1, 0), σ.1 (0, 1))) := by
  intro σ₁ σ₂ h
  have h00 : σ₁.1 (0, 0) = σ₂.1 (0, 0) := congrArg Prod.fst h
  have h10 : σ₁.1 (1, 0) = σ₂.1 (1, 0) := congrArg (fun t => t.2.1) h
  have h01 : σ₁.1 (0, 1) = σ₂.1 (0, 1) := congrArg (fun t => t.2.2) h
  have hstep : ∀ p q : AGPt, p ≠ q → σ₁.1 p = σ₂.1 p → σ₁.1 q = σ₂.1 q →
      σ₁.1 (thirdAGPt p q) = σ₂.1 (thirdAGPt p q) := by
    intro p q hpq hp hq
    rw [ag23Aut_map_third σ₁ p q hpq, ag23Aut_map_third σ₂ p q hpq, hp, hq]
  have h20 : σ₁.1 (2, 0) = σ₂.1 (2, 0) := hstep (0, 0) (1, 0) (by decide) h00 h10
  have h02 : σ₁.1 (0, 2) = σ₂.1 (0, 2) := hstep (0, 0) (0, 1) (by decide) h00 h01
  have h22 : σ₁.1 (2, 2) = σ₂.1 (2, 2) := hstep (1, 0) (0, 1) (by decide) h10 h01
  have h11 : σ₁.1 (1, 1) = σ₂.1 (1, 1) := hstep (2, 0) (0, 2) (by decide) h20 h02
  have h21 : σ₁.1 (2, 1) = σ₂.1 (2, 1) := hstep (1, 0) (0, 2) (by decide) h10 h02
  have h12 : σ₁.1 (1, 2) = σ₂.1 (1, 2) := hstep (2, 0) (0, 1) (by decide) h20 h01
  apply Subtype.ext; ext ⟨x, y⟩
  · fin_cases x <;> fin_cases y
    · exact congrArg Prod.fst h00
    · exact congrArg Prod.fst h01
    · exact congrArg Prod.fst h02
    · exact congrArg Prod.fst h10
    · exact congrArg Prod.fst h11
    · exact congrArg Prod.fst h12
    · exact congrArg Prod.fst h20
    · exact congrArg Prod.fst h21
    · exact congrArg Prod.fst h22
  · fin_cases x <;> fin_cases y
    · exact congrArg Prod.snd h00
    · exact congrArg Prod.snd h01
    · exact congrArg Prod.snd h02
    · exact congrArg Prod.snd h10
    · exact congrArg Prod.snd h11
    · exact congrArg Prod.snd h12
    · exact congrArg Prod.snd h20
    · exact congrArg Prod.snd h21
    · exact congrArg Prod.snd h22

lemma card_ag23Aut_le : Fintype.card AG23Aut ≤ 432 := by
  let S1 (a : AGPt) : Finset AGPt := Finset.univ.erase a
  let S2 (a b : AGPt) : Finset AGPt := ((Finset.univ.erase a).erase b).erase (thirdAGPt a b)
  let Frame := Σ (a : AGPt) (b : S1 a), S2 a b.1
  let f : AG23Aut → Frame := fun σ =>
    let a := σ.1 (0, 0)
    let b : S1 a := ⟨σ.1 (1, 0), Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide), Finset.mem_univ _⟩⟩
    let c : S2 a b.1 := ⟨σ.1 (0, 1), by
      refine Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide),
        Finset.mem_erase.mpr ⟨σ.1.injective.ne (by decide), Finset.mem_univ _⟩⟩⟩
      intro heq
      have ht := ag23Aut_map_third σ (0, 0) (1, 0) (by decide)
      have h20 : thirdAGPt (0, 0) (1, 0) = (2, 0) := by decide
      rw [h20] at ht
      have hbad : σ.1 (0, 1) = σ.1 (2, 0) := heq.trans ht.symm
      exact absurd (σ.1.injective hbad) (by decide)⟩
    ⟨a, b, c⟩
  have hfinj : Function.Injective f := by
    intro σ₁ σ₂ h
    exact ag23Frame_inj (congrArg (fun x : Frame => (x.1, x.2.1.1, x.2.2.1)) h)
  have hcard : Fintype.card Frame = 432 := by
    have hP : (Finset.univ : Finset AGPt).card = 9 := by decide +kernel
    have hS1 : ∀ a : AGPt, (S1 a).card = 8 := by
      intro a; simp [S1, Finset.card_erase_of_mem, hP]
    have hS2 : ∀ (a : AGPt) (b : S1 a), (S2 a b.1).card = 6 := by
      intro a b
      have hba : b.1 ≠ a := (Finset.mem_erase.mp b.2).1
      have htn := thirdAGPt_ne a b.1 hba.symm
      have ht_mem : thirdAGPt a b.1 ∈ (S1 a).erase b.1 :=
        Finset.mem_erase.mpr ⟨htn.2, Finset.mem_erase.mpr ⟨htn.1, Finset.mem_univ _⟩⟩
      change (((S1 a).erase b.1).erase (thirdAGPt a b.1)).card = 6
      rw [Finset.card_erase_of_mem ht_mem, Finset.card_erase_of_mem b.2, hS1]
    simp only [Frame, Fintype.card_sigma, Fintype.card_coe]
    simp only [hS2, Finset.sum_const, Finset.card_univ, Fintype.card_coe, hS1, smul_eq_mul, hP]
  have hle := Fintype.card_le_of_injective f hfinj
  omega

/-- Combined Group IV theorem matching `Leech4CSpec.groupIV_6orbits_bounds`. -/
theorem groupIV_6orbits_bounds :
    Fintype.card { x // InH6 x } = 64 ∧
    Fintype.card H6Aut ≤ 2160 ∧
    Fintype.card { x // InH6 x } * Fintype.card H6Aut ≤ 138240 ∧
    Fintype.card H6Stab1 ≤ 360 ∧
    Fintype.card H6Stab1Coset ≤ 120 ∧
    Fintype.card H6Stab2Set ≤ 144 ∧
    Fintype.card AG23Aut ≤ 432 := by
  have h1 := card_h6
  have h2 := card_h6Aut_le
  have h4 := card_h6Stab1_le
  have h5 := card_h6Stab1Coset_le
  have h6 := card_h6Stab2Set_le
  have h7 := card_ag23Aut_le
  refine ⟨h1, h2, ?_, h4, h5, h6, h7⟩
  rw [h1]; omega

end Leech4C.GroupIV
