/-
  Leech4C_GroupI.lean
  ===================
  Pure-kernel Lean 4.36 proofs for Group I (`M_24` chain: `#23, #307, #306, #304, #299`)
  and Pillar 2 (`deep_hole_A1_24_empty_sphere_and_stab`):
    - Exact upper bound `|G24Aut| ≤ 759 * 20160 * 16 = 244,823,040`:
        * 759 octads (`O0 = {0, 6, 7, 8, 9, 10, 11, 12}`),
        * 8 separating octads kill `Stab_pt(O0 ∪ {1})` → `|Ker(StabO0 → Perm O0)| ≤ 16`,
        * 3-octad empty-intersection certificate across all 16 choices of `r1 = σ 1 ∈ C0`
          excludes `swap(0, 6)` from `Im(StabO0 → Perm O0)` → Lagrange gives `|Im| ≤ 20160`.
    - Exact lower bound `244,823,040 ≤ |G24Aut|`:
        * 5-transitivity chain `g24Chain0..4` (`24*23*22*21*20 = 5,100,480`) ×
          48 distinct verified elements of `Stab_pt({0,1,2,3,4})` in `g24Stab5Perms`.
    - Exact Group I stabilizer bounds:
        * `|AffStabA1_24| ≤ 4096 * 244823040 = 1,002,795,171,840` (`#23 A1^24`)
        * `|G24Aut| = 244,823,040` (`#307 a1^25`)
        * `|G24Stab1| ≤ 10,200,960` (`#306 a2 a1^23`)
        * `|G24Stab2| ≤ 887,040` (`#304 a3 a1^22`)
        * `|G24Stab3| ≤ 120,960` (`#299 d4 a1^21`)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.GroupTheory.Index
import Leech4CDefs
import Leech4CWitnessData
import Leech4C_GolayLeech

open scoped BigOperators
open Leech4C
open Leech4C.GolayLeech

namespace Leech4C.GroupI

/-! ### Reusable Group Cardinality Helpers -/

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

lemma card_le_of_fiber_subgroup {G : Type*} [Group G] [Fintype G]
    (H : Subgroup G) [Fintype H] {β : Type*} [Fintype β]
    (f : G → β) (hfiber : ∀ g₁ g₂ : G, f g₁ = f g₂ → g₁⁻¹ * g₂ ∈ H) :
    Fintype.card G ≤ Fintype.card β * Fintype.card H := by
  classical
  have hex : ∀ g : G, ∃ r : G, f r = f g := fun g => ⟨g, rfl⟩
  let rep : β → G := fun b => if h : ∃ r : G, f r = b then Classical.choose h else 1
  have hrep : ∀ g : G, f (rep (f g)) = f g := by
    intro g; dsimp [rep]
    have h : ∃ r : G, f r = f g := ⟨g, rfl⟩
    simp only [h, ↓reduceDIte]; exact Classical.choose_spec h
  let emb : G → β × H := fun g => (f g, ⟨(rep (f g))⁻¹ * g, hfiber _ _ (hrep g)⟩)
  have hinj : Function.Injective emb := by
    intro g₁ g₂ h
    have hf : f g₁ = f g₂ := congrArg Prod.fst h
    have hk : (rep (f g₁))⁻¹ * g₁ = (rep (f g₂))⁻¹ * g₂ := congrArg (fun p => p.2.1) h
    rw [hf] at hk
    exact mul_left_cancel hk
  simpa [Fintype.card_prod] using Fintype.card_le_of_injective emb hinj

/-! ### Part 1: Octad Uniqueness of 5 Points & Exact `|G24Aut| ≤ 244,823,040` -/

/-- Convenience: Golay codeword from 12-bit mask `m`. -/
def g24Code (m : Nat) : Fin 24 → ZMod 2 := g24Encode (natToU12 m)

lemma g24Code_mem (m : Nat) : InG24 (g24Code m) := g24Encode_mem _

lemma g24Code_eq_one_iff (m : Nat) (j : Fin 24) :
    g24Code m j = 1 ↔ (g24WordMaskW24 m).get j = true := by
  rw [g24Code, g24WordMaskW24, g24WordW24_get, decide_eq_true_eq]

lemma g24Code_ne_zero_iff (m : Nat) (j : Fin 24) :
    g24Code m j ≠ 0 ↔ (g24WordMaskW24 m).get j = true := by
  rw [← g24Code_eq_one_iff]
  generalize g24Code m j = v; revert v; decide +kernel

lemma g24Code_wt (m : Nat) : hammingWeight (g24Code m) = (g24WordMaskW24 m).wt :=
  (g24WordW24_wt (natToU12 m)).symm

/-- Two octads of `G24` sharing at least 5 support points are identical (since `d_min = 8`). -/
lemma g24_octad_unique_of_5 {c₁ c₂ : Fin 24 → ZMod 2}
    (h₁ : InG24 c₁) (hw₁ : hammingWeight c₁ = 8)
    (h₂ : InG24 c₂) (hw₂ : hammingWeight c₂ = 8)
    (S : Finset (Fin 24)) (hS5 : 5 ≤ S.card)
    (hS₁ : ∀ j ∈ S, c₁ j ≠ 0) (hS₂ : ∀ j ∈ S, c₂ j ≠ 0) : c₁ = c₂ := by
  by_contra hne
  have hsum_mem : InG24 (c₁ + c₂) := inG24_add h₁ h₂
  have hsum_ne : c₁ + c₂ ≠ 0 := by
    intro h0; apply hne; funext j
    have hj := congrFun h0 j
    simp only [Pi.add_apply, Pi.zero_apply] at hj
    generalize c₁ j = a at hj; generalize c₂ j = b at hj
    revert a b hj; decide +kernel
  have hwt8 : 8 ≤ hammingWeight (c₁ + c₂) := g24_min_wt hsum_mem hsum_ne
  let A₁ := Finset.univ.filter (fun j : Fin 24 => c₁ j ≠ 0)
  let A₂ := Finset.univ.filter (fun j : Fin 24 => c₂ j ≠ 0)
  let D := Finset.univ.filter (fun j : Fin 24 => (c₁ + c₂) j ≠ 0)
  have hsub : D ⊆ (A₁ \ S) ∪ (A₂ \ S) := by
    intro j hj
    simp only [D, Finset.mem_filter, Finset.mem_univ, true_and, Pi.add_apply] at hj
    by_cases hjS : j ∈ S
    · exfalso
      have ha : c₁ j = 1 := by
        have := hS₁ j hjS; generalize c₁ j = v at this ⊢; revert v this; decide +kernel
      have hb : c₂ j = 1 := by
        have := hS₂ j hjS; generalize c₂ j = v at this ⊢; revert v this; decide +kernel
      rw [ha, hb] at hj; exact hj (by decide)
    · have hor : c₁ j ≠ 0 ∨ c₂ j ≠ 0 := by
        by_contra hboth; push Not at hboth; rw [hboth.1, hboth.2, add_zero] at hj; exact hj rfl
      rcases hor with h1' | h2'
      · exact Finset.mem_union_left _ (Finset.mem_sdiff.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1'⟩, hjS⟩)
      · exact Finset.mem_union_right _ (Finset.mem_sdiff.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, h2'⟩, hjS⟩)
  have hS_sub₁ : S ⊆ A₁ := fun j hj => Finset.mem_filter.mpr ⟨Finset.mem_univ _, hS₁ j hj⟩
  have hS_sub₂ : S ⊆ A₂ := fun j hj => Finset.mem_filter.mpr ⟨Finset.mem_univ _, hS₂ j hj⟩
  have hcard_le : D.card ≤ (A₁ \ S).card + (A₂ \ S).card :=
    (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
  rw [Finset.card_sdiff_of_subset hS_sub₁, Finset.card_sdiff_of_subset hS_sub₂] at hcard_le
  change A₁.card = 8 at hw₁
  change A₂.card = 8 at hw₂
  change 8 ≤ D.card at hwt8
  omega

/-- Base octad `O0 = {0, 6, 7, 8, 9, 10, 11, 12}` (12-bit mask `4033 = 1 + 2^6+..+2^11`). -/
def o0Mask12 : Nat := 4033

def o0Code : Fin 24 → ZMod 2 := g24Code o0Mask12

lemma o0Code_wt : hammingWeight o0Code = 8 := by
  rw [o0Code, g24Code_wt]; decide +kernel

def o0PtsFinset : Finset (Fin 24) := {0, 6, 7, 8, 9, 10, 11, 12}

lemma o0Code_iff_mem (j : Fin 24) : o0Code j ≠ 0 ↔ j ∈ o0PtsFinset := by
  rw [o0Code, g24Code_ne_zero_iff]
  revert j; decide +kernel

/-- Action of `σ ∈ G24Aut` preserves Hamming weight. -/
lemma hammingWeight_perm (σ : Equiv.Perm (Fin 24)) (c : Fin 24 → ZMod 2) :
    hammingWeight (fun j => c (σ.symm j)) = hammingWeight c := by
  simp only [hammingWeight]
  apply Finset.card_nbij (fun j : Fin 24 => σ.symm j)
  · intro j hj; simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢; exact hj
  · intro a _ b _ h; exact σ.symm.injective h
  · intro j hj; simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hj
    exact ⟨σ j, by simp [hj], by simp⟩

/-- Stabilizer of the base octad `O0` inside `G24Aut`. -/
def G24StabO0 : Subgroup G24Aut where
  carrier := { σ | ∀ j : Fin 24, o0Code (σ.1.symm j) = o0Code j }
  one_mem' _ := rfl
  mul_mem' {a b} ha hb j := by
    change o0Code (b.1.symm (a.1.symm j)) = o0Code j
    rw [hb, ha]
  inv_mem' {a} ha j := by
    change o0Code (a.1 j) = o0Code j
    have := ha (a.1 j)
    simpa using this.symm

noncomputable instance : Fintype G24StabO0 :=
  letI := Classical.decPred (· ∈ G24StabO0); inferInstance

private lemma card_g24Aut_le_759_mul_stabO0 :
    Fintype.card G24Aut ≤ 759 * Fintype.card G24StabO0 := by
  let Octads := { c : Fin 24 → ZMod 2 // InG24 c ∧ hammingWeight c = 8 }
  let f : G24Aut → Octads := fun σ =>
    ⟨fun j => o0Code (σ.1.symm j), σ.2 o0Code (g24Code_mem _), by
      rw [hammingWeight_perm]; exact o0Code_wt⟩
  have hle := card_le_of_fiber_subgroup G24StabO0 f (by
    intro σ₁ σ₂ h j
    have hj := congrFun (congrArg Subtype.val h) (σ₁.1 j)
    dsimp [f] at hj
    change o0Code (σ₂.1.symm (σ₁.1 j)) = o0Code j
    simpa using hj.symm)
  rwa [card_g24_octads] at hle

/-- Restriction homomorphism `G24StabO0 →* Equiv.Perm o0PtsFinset`. -/
private def resO0Perm (σ : G24StabO0) : Equiv.Perm o0PtsFinset where
  toFun x := ⟨σ.1.1 x.1, by
    rw [← o0Code_iff_mem]
    have h1 := σ.2 (σ.1.1 x.1)
    simp only [Equiv.symm_apply_apply] at h1
    rw [← h1]; exact (o0Code_iff_mem x.1).mpr x.2⟩
  invFun x := ⟨σ.1.1.symm x.1, by
    rw [← o0Code_iff_mem, σ.2 x.1]
    exact (o0Code_iff_mem x.1).mpr x.2⟩
  left_inv x := Subtype.ext (by simp)
  right_inv x := Subtype.ext (by simp)

private def resO0Hom : G24StabO0 →* Equiv.Perm o0PtsFinset where
  toFun := resO0Perm
  map_one' := by ext x; rfl
  map_mul' _ _ := by ext x; rfl

/-- Pointwise stabilizer of `O0` inside `G24StabO0`. -/
def G24FixO0 : Subgroup G24StabO0 := resO0Hom.ker

noncomputable instance : Fintype G24FixO0 :=
  letI := Classical.decPred (· ∈ G24FixO0); inferInstance

/-- The 8 separating octads (12-bit masks) meeting `O0` in 4 pts and containing `r0 = 1`. -/
private def sep8Masks : List Nat := [3866, 1954, 1862, 3458, 2467, 3219, 3143, 1423]

private lemma sep8_valid :
    ∀ m ∈ sep8Masks,
      (g24WordMaskW24 m).wt = 8 ∧
      (g24WordMaskW24 m).get 1 = true ∧
      (o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 m).get j)).card = 4 := by
  decide +kernel

private lemma sep8_separates (x y : Fin 24)
    (hx : x ∉ o0PtsFinset) (hy : y ∉ o0PtsFinset)
    (hx1 : x ≠ 1) (hy1 : y ≠ 1) (hxy : x ≠ y) :
    ∃ m ∈ sep8Masks, (g24WordMaskW24 m).get x ≠ (g24WordMaskW24 m).get y := by
  revert x y hx hy hx1 hy1 hxy; decide +kernel

private lemma g24FixO0_fix1_eq_one (σ : G24FixO0) (h1 : σ.1.1.1 1 = 1) : σ = 1 := by
  have hfixO0 : ∀ j ∈ o0PtsFinset, σ.1.1.1 j = j := by
    intro j hj
    have := congrArg (fun p : Equiv.Perm o0PtsFinset => (p ⟨j, hj⟩).1) σ.2
    exact this
  have hfixOct : ∀ m ∈ sep8Masks, ∀ j : Fin 24, g24Code m (σ.1.1.1.symm j) = g24Code m j := by
    intro m hm
    obtain ⟨hwt, hbit1, hcard4⟩ := sep8_valid m hm
    let S4 := o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 m).get j)
    let S5 := insert (1 : Fin 24) S4
    have h1not : (1 : Fin 24) ∉ S4 := by
      intro hmem; exact (by decide +kernel : (1 : Fin 24) ∉ o0PtsFinset) (Finset.mem_filter.mp hmem).1
    have hS5_card : S5.card = 5 := by rw [Finset.card_insert_of_notMem h1not, hcard4]
    have hS5_fix : ∀ j ∈ S5, σ.1.1.1.symm j = j := by
      intro j hj
      simp only [S5, Finset.mem_insert] at hj
      rcases hj with rfl | hj4
      · exact (Equiv.symm_apply_eq _).mpr h1.symm
      · exact (Equiv.symm_apply_eq _).mpr (hfixO0 j (Finset.mem_filter.mp hj4).1).symm
    have hS5_mem : ∀ j ∈ S5, g24Code m j ≠ 0 := by
      intro j hj
      rw [g24Code_ne_zero_iff]
      simp only [S5, Finset.mem_insert] at hj
      rcases hj with rfl | hj4
      · exact hbit1
      · exact (Finset.mem_filter.mp hj4).2
    have heq := g24_octad_unique_of_5
      (σ.1.1.2 (g24Code m) (g24Code_mem m)) (by rw [hammingWeight_perm, g24Code_wt, hwt])
      (g24Code_mem m) (by rw [g24Code_wt, hwt])
      S5 (by omega)
      (fun j hj => by rw [hS5_fix j hj]; exact hS5_mem j hj)
      hS5_mem
    exact congrFun heq
  apply Subtype.ext; apply Subtype.ext; apply Subtype.ext; ext x
  by_cases hxO0 : x ∈ o0PtsFinset
  · exact congrArg Fin.val (hfixO0 x hxO0)
  · by_cases hx1 : x = 1
    · subst hx1; exact congrArg Fin.val h1
    · by_contra hne_val
      have hne : σ.1.1.1 x ≠ x := fun h => hne_val (congrArg Fin.val h)
      have hyO0 : σ.1.1.1 x ∉ o0PtsFinset := by
        intro hmem
        have hback := hfixO0 (σ.1.1.1 x) hmem
        exact hxO0 (by rw [← σ.1.1.1.injective hback]; exact hmem)
      have hy1 : σ.1.1.1 x ≠ 1 := fun h => hx1 (σ.1.1.1.injective (h.trans h1.symm))
      obtain ⟨m, hm, hsep⟩ := sep8_separates x (σ.1.1.1 x) hxO0 hyO0 hx1 hy1 hne.symm
      have hpres := hfixOct m hm (σ.1.1.1 x)
      simp only [Equiv.symm_apply_apply] at hpres
      have hiff : (g24WordMaskW24 m).get x = true ↔ (g24WordMaskW24 m).get (σ.1.1.1 x) = true := by
        rw [← g24Code_ne_zero_iff, ← g24Code_ne_zero_iff, hpres]
      have heq_b : (g24WordMaskW24 m).get x = (g24WordMaskW24 m).get (σ.1.1.1 x) :=
        Bool.eq_iff_iff.mpr hiff
      exact hsep heq_b

lemma card_g24FixO0_le : Fintype.card G24FixO0 ≤ 16 := by
  let C0 : Finset (Fin 24) := Finset.univ.filter (fun j : Fin 24 => j ∉ o0PtsFinset)
  let f : G24FixO0 → C0 := fun σ => ⟨σ.1.1.1 1, by
    simp only [C0, Finset.mem_filter, Finset.mem_univ, true_and]
    intro hmem
    have hfix : σ.1.1.1 (σ.1.1.1 1) = σ.1.1.1 1 :=
      congrArg (fun p : Equiv.Perm o0PtsFinset => (p ⟨σ.1.1.1 1, hmem⟩).1) σ.2
    have h1 := σ.1.1.1.injective hfix
    have h1mem : (1 : Fin 24) ∈ o0PtsFinset := by rw [← h1]; exact hmem
    exact (by decide +kernel : (1 : Fin 24) ∉ o0PtsFinset) h1mem⟩
  have hinj : Function.Injective f := by
    intro a b h
    have h1 : a.1.1.1 1 = b.1.1.1 1 := congrArg Subtype.val h
    have hab1 : (a⁻¹ * b).1.1.1 1 = 1 := by
      change a.1.1.1.symm (b.1.1.1 1) = 1
      rw [← h1]; simp
    exact inv_mul_eq_one.mp (g24FixO0_fix1_eq_one (a⁻¹ * b) hab1)
  have hle := Fintype.card_le_of_injective f hinj
  have hC0 : Fintype.card C0 = 16 := by rw [Fintype.card_coe]; decide +kernel
  omega

/-- The transposition `swap(0, 6)` inside `Equiv.Perm o0PtsFinset`. -/
private def swap06O0 : Equiv.Perm o0PtsFinset :=
  Equiv.swap ⟨0, by decide +kernel⟩ ⟨6, by decide +kernel⟩

/-- For every `r1 ∈ C0` (`16` choices), the triple of octads `(2518, 1862, 3143)` through `{1, 2}`
maps under `swap(0, 6)` + `1 ↦ r1` to 3 octads `(ua', ub', uc')` with empty intersection on `C0 \ {r1}`! -/
private def swap06Witness (r1 : Fin 24) : Nat × Nat × Nat :=
  match r1.val with
  | 1  => (2467, 1795, 3143)
  | 2  => (2437, 1829, 3143)
  | 3  => (2457, 1801, 3161)
  | 4  => (2457, 1809, 3161)
  | 5  => (2467, 1829, 3169)
  | 13 => (2467, 1829, 3143)
  | 14 => (2433, 1809, 3137)
  | 15 => (2457, 1809, 3137)
  | 16 => (2433, 1801, 3161)
  | 17 => (2433, 1801, 3137)
  | 18 => (2437, 1795, 3143)
  | 19 => (2467, 1795, 3169)
  | 20 => (2457, 1801, 3137)
  | 21 => (2437, 1795, 3169)
  | 22 => (2433, 1809, 3161)
  | _  => (2437, 1829, 3169)

private def swap06Fn (j : Fin 24) : Fin 24 :=
  if j = 0 then 6 else if j = 6 then 0 else j

private def swap06CheckBool (r1 : Fin 24) : Bool :=
  let w := swap06Witness r1
  let wa := g24WordMaskW24 2518
  let wb := g24WordMaskW24 1862
  let wc := g24WordMaskW24 3143
  let wa' := g24WordMaskW24 w.1
  let wb' := g24WordMaskW24 w.2.1
  let wc' := g24WordMaskW24 w.2.2
  let o0l : List (Fin 24) := [0, 6, 7, 8, 9, 10, 11, 12]
  (wa.wt == 8) && (wb.wt == 8) && (wc.wt == 8) &&
  (wa'.wt == 8) && (wb'.wt == 8) && (wc'.wt == 8) &&
  wa.get 1 && wa.get 2 && wb.get 1 && wb.get 2 && wc.get 1 && wc.get 2 &&
  wa'.get r1 && wb'.get r1 && wc'.get r1 &&
  ((o0l.filter (fun j => wa.get j)).length == 4) &&
  ((o0l.filter (fun j => wb.get j)).length == 4) &&
  ((o0l.filter (fun j => wc.get j)).length == 4) &&
  o0l.all (fun j => !wa.get j || wa'.get (swap06Fn j)) &&
  o0l.all (fun j => !wb.get j || wb'.get (swap06Fn j)) &&
  o0l.all (fun j => !wc.get j || wc'.get (swap06Fn j)) &&
  (List.finRange 24).all (fun y => (o0l.contains y) || (y == r1) || !(wa'.get y && wb'.get y && wc'.get y))

private lemma swap06_all_bool :
    (List.finRange 24).all (fun r1 => ([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)).contains r1 || swap06CheckBool r1) = true := by
  decide +kernel

private lemma o0_card4_of_list (w : W24)
    (h : (([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)).filter (fun j => w.get j)).length = 4) :
    (o0PtsFinset.filter (fun j : Fin 24 => w.get j)).card = 4 := by
  have heq : o0PtsFinset = ([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)).toFinset := by decide +kernel
  have hnd : ([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)).Nodup := by decide +kernel
  rw [heq, ← List.toFinset_filter, List.toFinset_card_of_nodup (hnd.filter _)]
  exact h

private lemma swap06_witness_check (r1 : Fin 24) (hr1 : r1 ∉ o0PtsFinset) :
    (g24WordMaskW24 2518).wt = 8 ∧ (g24WordMaskW24 1862).wt = 8 ∧ (g24WordMaskW24 3143).wt = 8 ∧
    (g24WordMaskW24 (swap06Witness r1).1).wt = 8 ∧
    (g24WordMaskW24 (swap06Witness r1).2.1).wt = 8 ∧
    (g24WordMaskW24 (swap06Witness r1).2.2).wt = 8 ∧
    (g24WordMaskW24 2518).get 1 = true ∧ (g24WordMaskW24 2518).get 2 = true ∧
    (g24WordMaskW24 1862).get 1 = true ∧ (g24WordMaskW24 1862).get 2 = true ∧
    (g24WordMaskW24 3143).get 1 = true ∧ (g24WordMaskW24 3143).get 2 = true ∧
    (g24WordMaskW24 (swap06Witness r1).1).get r1 = true ∧
    (g24WordMaskW24 (swap06Witness r1).2.1).get r1 = true ∧
    (g24WordMaskW24 (swap06Witness r1).2.2).get r1 = true ∧
    (o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 2518).get j)).card = 4 ∧
    (o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 1862).get j)).card = 4 ∧
    (o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 3143).get j)).card = 4 ∧
    (∀ j ∈ o0PtsFinset, (g24WordMaskW24 2518).get j = true → (g24WordMaskW24 (swap06Witness r1).1).get (swap06Fn j) = true) ∧
    (∀ j ∈ o0PtsFinset, (g24WordMaskW24 1862).get j = true → (g24WordMaskW24 (swap06Witness r1).2.1).get (swap06Fn j) = true) ∧
    (∀ j ∈ o0PtsFinset, (g24WordMaskW24 3143).get j = true → (g24WordMaskW24 (swap06Witness r1).2.2).get (swap06Fn j) = true) ∧
    (∀ y : Fin 24, y ∉ o0PtsFinset → y ≠ r1 →
      ¬ ((g24WordMaskW24 (swap06Witness r1).1).get y = true ∧
         (g24WordMaskW24 (swap06Witness r1).2.1).get y = true ∧
         (g24WordMaskW24 (swap06Witness r1).2.2).get y = true)) := by
  have hmem_iff : ∀ x : Fin 24, (([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)).contains x = true) ↔ x ∈ o0PtsFinset := by
    decide +kernel
  have hmem_list : ∀ x : Fin 24, x ∈ ([0, 6, 7, 8, 9, 10, 11, 12] : List (Fin 24)) ↔ x ∈ o0PtsFinset := by
    decide +kernel
  have hchk0 := List.all_eq_true.mp swap06_all_bool r1 (List.mem_finRange r1)
  have hchk : swap06CheckBool r1 = true := by
    rcases Bool.or_eq_true _ _ |>.mp hchk0 with hin | hok
    · exact absurd ((hmem_iff r1).mp hin) hr1
    · exact hok
  unfold swap06CheckBool at hchk; dsimp only at hchk
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, h15⟩, h16⟩, h17⟩, h18⟩, h19⟩, h20⟩, h21⟩, h22⟩
  refine ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15,
    o0_card4_of_list _ h16, o0_card4_of_list _ h17, o0_card4_of_list _ h18, ?_, ?_, ?_, ?_⟩
  · intro j hj hbit
    rcases h19 j ((hmem_list j).mpr hj) with hfalse | hok
    · rw [hbit] at hfalse; exact absurd hfalse (by decide)
    · exact hok
  · intro j hj hbit
    rcases h20 j ((hmem_list j).mpr hj) with hfalse | hok
    · rw [hbit] at hfalse; exact absurd hfalse (by decide)
    · exact hok
  · intro j hj hbit
    rcases h21 j ((hmem_list j).mpr hj) with hfalse | hok
    · rw [hbit] at hfalse; exact absurd hfalse (by decide)
    · exact hok
  · intro y hyO0 hyr1 ⟨ha, hb, hc⟩
    rcases h22 y (List.mem_finRange y) with (hyc | hyr) | hfalse
    · exact hyO0 ((hmem_iff y).mp hyc)
    · exact hyr1 hyr
    · simp only [ha, hb, hc, Bool.and_true] at hfalse; exact absurd hfalse (by decide)

private lemma swap06_not_in_resO0 : swap06O0 ∉ Subgroup.map resO0Hom ⊤ := by
  rintro ⟨σ, _, hσ⟩
  have hσO0 : ∀ j ∈ o0PtsFinset, σ.1.1 j = swap06Fn j := by
    intro j hj
    have h1 := congrArg (fun p : Equiv.Perm o0PtsFinset => (p ⟨j, hj⟩).1) hσ
    change σ.1.1 j = (swap06O0 ⟨j, hj⟩).1 at h1
    rw [h1]
    have hcheck : ∀ x : o0PtsFinset, (swap06O0 x).1 = swap06Fn x.1 := by decide +kernel
    exact hcheck ⟨j, hj⟩
  let r1 : Fin 24 := σ.1.1 1
  have hr1 : r1 ∉ o0PtsFinset := by
    intro hmem
    have hin : σ.1.1.symm r1 ∈ o0PtsFinset := ((resO0Perm σ).symm ⟨r1, hmem⟩).2
    have h1in : (1 : Fin 24) ∈ o0PtsFinset := by simpa [r1] using hin
    exact (by decide +kernel : (1 : Fin 24) ∉ o0PtsFinset) h1in
  have hw := swap06_witness_check r1 hr1
  set ua' := (swap06Witness r1).1
  set ub' := (swap06Witness r1).2.1
  set uc' := (swap06Witness r1).2.2
  rcases hw with ⟨hw_a, hw_b, hw_c, hw_a', hw_b', hw_c',
    ha1, ha2, hb1, hb2, hc1, hc2, ha'r1, hb'r1, hc'r1,
    hca4, hcb4, hcc4, hma, hmb, hmc, hempty⟩
  have himg_eq : ∀ (u u' : Nat),
      (g24WordMaskW24 u).wt = 8 → (g24WordMaskW24 u').wt = 8 →
      (g24WordMaskW24 u).get 1 = true → (g24WordMaskW24 u').get r1 = true →
      (o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 u).get j)).card = 4 →
      (∀ j ∈ o0PtsFinset, (g24WordMaskW24 u).get j = true → (g24WordMaskW24 u').get (swap06Fn j) = true) →
      (fun j : Fin 24 => g24Code u (σ.1.1.symm j)) = g24Code u' := by
    intro u u' hwu hwu' hu1 hu'r1 hcard4 hmap
    let S4 := o0PtsFinset.filter (fun j : Fin 24 => (g24WordMaskW24 u).get j)
    let S5 := insert r1 (S4.image σ.1.1)
    have hr1not : r1 ∉ S4.image σ.1.1 := by
      intro hmem; rcases Finset.mem_image.mp hmem with ⟨j, hj, hjeq⟩
      have h1j : j = 1 := σ.1.1.injective hjeq
      subst h1j
      exact (by decide +kernel : (1 : Fin 24) ∉ o0PtsFinset) (Finset.mem_filter.mp hj).1
    have hS5_card : S5.card = 5 := by
      rw [Finset.card_insert_of_notMem hr1not, Finset.card_image_of_injective _ σ.1.1.injective, hcard4]
    apply g24_octad_unique_of_5
      (σ.1.2 (g24Code u) (g24Code_mem u)) (by rw [hammingWeight_perm, g24Code_wt, hwu])
      (g24Code_mem u') (by rw [g24Code_wt, hwu'])
      S5 (by omega)
    · intro j hj
      rw [g24Code_ne_zero_iff]
      simp only [S5, Finset.mem_insert, Finset.mem_image] at hj
      rcases hj with rfl | ⟨k, hk, rfl⟩
      · simpa [r1] using hu1
      · simpa using (Finset.mem_filter.mp hk).2
    · intro j hj
      rw [g24Code_ne_zero_iff]
      simp only [S5, Finset.mem_insert, Finset.mem_image] at hj
      rcases hj with rfl | ⟨k, hk, rfl⟩
      · exact hu'r1
      · rcases Finset.mem_filter.mp hk with ⟨hkO0, hkbit⟩
        rw [hσO0 k hkO0]
        exact hmap k hkO0 hkbit
  have hEa := himg_eq 2518 ua' hw_a hw_a' ha1 ha'r1 hca4 hma
  have hEb := himg_eq 1862 ub' hw_b hw_b' hb1 hb'r1 hcb4 hmb
  have hEc := himg_eq 3143 uc' hw_c hw_c' hc1 hc'r1 hcc4 hmc
  let y : Fin 24 := σ.1.1 2
  have hyO0 : y ∉ o0PtsFinset := by
    intro hmem
    have hin : σ.1.1.symm y ∈ o0PtsFinset := ((resO0Perm σ).symm ⟨y, hmem⟩).2
    have h2in : (2 : Fin 24) ∈ o0PtsFinset := by simpa [y] using hin
    exact (by decide +kernel : (2 : Fin 24) ∉ o0PtsFinset) h2in
  have hyr1 : y ≠ r1 := fun h => absurd (σ.1.1.injective h) (by decide)
  have hya : (g24WordMaskW24 ua').get y = true := by
    rw [← g24Code_ne_zero_iff, ← congrFun hEa y]; simp only [y, Equiv.symm_apply_apply]
    rw [g24Code_ne_zero_iff]; exact ha2
  have hyb : (g24WordMaskW24 ub').get y = true := by
    rw [← g24Code_ne_zero_iff, ← congrFun hEb y]; simp only [y, Equiv.symm_apply_apply]
    rw [g24Code_ne_zero_iff]; exact hb2
  have hyc : (g24WordMaskW24 uc').get y = true := by
    rw [← g24Code_ne_zero_iff, ← congrFun hEc y]; simp only [y, Equiv.symm_apply_apply]
    rw [g24Code_ne_zero_iff]; exact hc2
  exact hempty y hyO0 hyr1 ⟨hya, hyb, hyc⟩

lemma card_g24StabO0_le : Fintype.card G24StabO0 ≤ 322560 := by
  let Im : Subgroup (Equiv.Perm o0PtsFinset) := Subgroup.map resO0Hom ⊤
  have : Fintype Im := Fintype.ofFinite Im
  have hperm8 : Fintype.card (Equiv.Perm o0PtsFinset) = 40320 := by
    rw [Fintype.card_perm, Fintype.card_coe]
    have h8 : o0PtsFinset.card = 8 := by decide +kernel
    rw [h8]; decide
  have hcos2 := card_mul_le_of_cosets Im (fun b : Fin 2 => if b = 0 then 1 else swap06O0) (by
    intro a b hab
    have hswap_inv : swap06O0⁻¹ = swap06O0 := Equiv.symm_swap _ _
    fin_cases a <;> fin_cases b
    · rfl
    · exfalso; simp only [Fin.zero_eta, ↓reduceIte, inv_one, one_mul, Fin.mk_one, Fin.one_eq_zero_iff,
        Nat.reduceEqDiff] at hab
      exact swap06_not_in_resO0 hab
    · exfalso; simp only [Fin.mk_one, Fin.one_eq_zero_iff, Nat.reduceEqDiff, ↓reduceIte,
        Fin.zero_eta, mul_one, hswap_inv] at hab
      exact swap06_not_in_resO0 hab
    · rfl)
  rw [Fintype.card_fin, hperm8] at hcos2
  have hIm_le : Fintype.card Im ≤ 20160 := by omega
  let f : G24StabO0 → Im := fun σ => ⟨resO0Hom σ, ⟨σ, trivial, rfl⟩⟩
  have hle := card_le_of_fiber_subgroup G24FixO0 f (by
    intro a b h
    have heq : resO0Hom a = resO0Hom b := congrArg Subtype.val h
    change resO0Hom (a⁻¹ * b) = 1
    rw [map_mul, map_inv, heq, inv_mul_cancel])
  have hker := card_g24FixO0_le
  nlinarith

lemma card_g24Aut_le : Fintype.card G24Aut ≤ 244823040 := by
  have h1 := card_g24Aut_le_759_mul_stabO0
  have h2 := card_g24StabO0_le
  omega

/-! ### Part 2: Exact Lower Bound `244,823,040 ≤ |G24Aut|` via 5-Transitivity + `48` `Stab_5` Perms -/

def g24ArrPermFn (arr : Array Nat) (i : Fin 24) : Fin 24 :=
  ⟨arr.getD i.val 0 % 24, Nat.mod_lt _ (by decide)⟩

def g24ArrInvFn (arr : Array Nat) (j : Fin 24) : Fin 24 :=
  match (List.finRange 24).find? (fun i => arr.getD i.val 0 == j.val) with
  | some i => i
  | none => 0

/-- Check if a permutation `σ : Equiv.Perm (Fin 24)` preserves all 12 generator rows of `G24`. -/
lemma g24Aut_mem_of_rows (σ : Equiv.Perm (Fin 24))
    (hrows : ∀ r : Fin 12, InG24 (fun j => g24GenRow r (σ.symm j))) : σ ∈ G24Aut := by
  intro c hc
  rw [g24_eq_encode_of_inG24 hc]
  intro i
  have hrearr : ∑ j : Fin 24, g24GenRow i j * (∑ r : Fin 12, g24Decode c r * g24GenRow r (σ.symm j)) =
      ∑ r : Fin 12, g24Decode c r * (∑ j : Fin 24, g24GenRow i j * g24GenRow r (σ.symm j)) := by
    simp only [Finset.mul_sum]; rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro r _
    apply Finset.sum_congr rfl; intro j _; ring
  change ∑ j : Fin 24, g24GenRow i j * g24Encode (g24Decode c) (σ.symm j) = 0
  simp only [g24Encode]
  rw [hrearr]
  apply Finset.sum_eq_zero; intro r _
  rw [hrows r i, mul_zero]

private def mkG24PermChecked (arr : Array Nat)
    (hl : ∀ i : Fin 24, g24ArrInvFn arr (g24ArrPermFn arr i) = i)
    (hr : ∀ j : Fin 24, g24ArrPermFn arr (g24ArrInvFn arr j) = j) : Equiv.Perm (Fin 24) :=
  ⟨g24ArrPermFn arr, g24ArrInvFn arr, hl, hr⟩

/-- Fast `W24` dot-product parity (24 flat Bool ops, zero List/Array traversal). -/
private def W24.dotParity (x y : W24) : Bool :=
  Bool.xor (x.b0 && y.b0) (Bool.xor (x.b1 && y.b1) (Bool.xor (x.b2 && y.b2) (Bool.xor (x.b3 && y.b3)
  (Bool.xor (x.b4 && y.b4) (Bool.xor (x.b5 && y.b5) (Bool.xor (x.b6 && y.b6) (Bool.xor (x.b7 && y.b7)
  (Bool.xor (x.b8 && y.b8) (Bool.xor (x.b9 && y.b9) (Bool.xor (x.b10 && y.b10) (Bool.xor (x.b11 && y.b11)
  (Bool.xor (x.b12 && y.b12) (Bool.xor (x.b13 && y.b13) (Bool.xor (x.b14 && y.b14) (Bool.xor (x.b15 && y.b15)
  (Bool.xor (x.b16 && y.b16) (Bool.xor (x.b17 && y.b17) (Bool.xor (x.b18 && y.b18) (Bool.xor (x.b19 && y.b19)
  (Bool.xor (x.b20 && y.b20) (Bool.xor (x.b21 && y.b21) (Bool.xor (x.b22 && y.b22) (x.b23 && y.b23)))))))))))))))))))))))

private def W24.pullback (f : Fin 24 → Fin 24) (w : W24) : W24 :=
  ⟨w.get (f 0), w.get (f 1), w.get (f 2), w.get (f 3), w.get (f 4), w.get (f 5),
   w.get (f 6), w.get (f 7), w.get (f 8), w.get (f 9), w.get (f 10), w.get (f 11),
   w.get (f 12), w.get (f 13), w.get (f 14), w.get (f 15), w.get (f 16), w.get (f 17),
   w.get (f 18), w.get (f 19), w.get (f 20), w.get (f 21), w.get (f 22), w.get (f 23)⟩

private def arrToFin24List (arr : Array Nat) : List (Fin 24) :=
  (List.finRange 24).map (g24ArrPermFn arr)

/-- Fast `W24` row check: pulls back each of the 12 rows ONCE and runs 144 flat `W24.dotParity` checks! -/
def checkArrG24AutBool (arr : Array Nat) : Bool :=
  let inv := g24ArrInvFn arr
  let fwd := g24ArrPermFn arr
  (List.finRange 24).all (fun i => inv (fwd i) == i && fwd (inv i) == i) &&
  (List.finRange 12).all (fun i =>
    let pi := W24.pullback fwd (g24RowW24 i)
    (List.finRange 12).all (fun r => !W24.dotParity pi (g24RowW24 r)))

private def b2z (b : Bool) : ZMod 2 := if b then 1 else 0

private lemma b2z_xor (a b : Bool) : b2z (Bool.xor a b) = b2z a + b2z b := by
  revert a b; decide +kernel

private lemma b2z_and (a b : Bool) : b2z (a && b) = b2z a * b2z b := by
  revert a b; decide +kernel

private lemma W24.dotParity_eq_sum (x y : W24) :
    b2z (W24.dotParity x y) = ∑ j : Fin 24, b2z (x.get j) * b2z (y.get j) := by
  rw [Fin.sum_univ_def]
  have hfr : List.finRange 24 =
      [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨5, by decide⟩,
       ⟨6, by decide⟩, ⟨7, by decide⟩, ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
       ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩, ⟨16, by decide⟩, ⟨17, by decide⟩,
       ⟨18, by decide⟩, ⟨19, by decide⟩, ⟨20, by decide⟩, ⟨21, by decide⟩, ⟨22, by decide⟩, ⟨23, by decide⟩] := by
    decide +kernel
  rw [hfr]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    W24.dotParity, b2z_xor, b2z_and, W24.get]

private lemma W24.pullback_get (f : Fin 24 → Fin 24) (w : W24) (j : Fin 24) :
    (W24.pullback f w).get j = w.get (f j) := by
  fin_cases j <;> rfl

lemma mkG24AutOfBool (arr : Array Nat) (hok : checkArrG24AutBool arr = true) :
    ∃ σ : G24Aut, ∀ i : Fin 24, σ.1 i = g24ArrPermFn arr i := by
  unfold checkArrG24AutBool at hok
  dsimp only at hok
  rcases Bool.and_eq_true _ _ |>.mp hok with ⟨hbij0, hrows0⟩
  have hbij : ∀ i ∈ List.finRange 24,
      g24ArrInvFn arr (g24ArrPermFn arr i) = i ∧ g24ArrPermFn arr (g24ArrInvFn arr i) = i := by
    intro i hi
    have h := List.all_eq_true.mp hbij0 i hi
    rcases Bool.and_eq_true _ _ |>.mp h with ⟨h1, h2⟩
    exact ⟨beq_iff_eq.mp h1, beq_iff_eq.mp h2⟩
  have hrows : ∀ i : Fin 12, ∀ r : Fin 12,
      W24.dotParity (W24.pullback (g24ArrPermFn arr) (g24RowW24 i)) (g24RowW24 r) = false := by
    intro i r
    have hi := List.all_eq_true.mp hrows0 i (List.mem_finRange i)
    have hri := List.all_eq_true.mp hi r (List.mem_finRange r)
    cases hval : W24.dotParity (W24.pullback (g24ArrPermFn arr) (g24RowW24 i)) (g24RowW24 r)
    · rfl
    · rw [hval] at hri; exact absurd hri (by decide)
  have hl : ∀ i : Fin 24, g24ArrInvFn arr (g24ArrPermFn arr i) = i :=
    fun i => (hbij i (List.mem_finRange i)).1
  have hr : ∀ j : Fin 24, g24ArrPermFn arr (g24ArrInvFn arr j) = j :=
    fun j => (hbij j (List.mem_finRange j)).2
  let σ : Equiv.Perm (Fin 24) := ⟨g24ArrPermFn arr, g24ArrInvFn arr, hl, hr⟩
  have hmem : σ ∈ G24Aut := by
    apply g24Aut_mem_of_rows σ
    intro r i
    have hdp := W24.dotParity_eq_sum (W24.pullback (g24ArrPermFn arr) (g24RowW24 i)) (g24RowW24 r)
    rw [hrows i r] at hdp
    have hb2z : ∀ (q : Fin 12) (j : Fin 24), b2z ((g24RowW24 q).get j) = g24GenRow q j := by
      intro q j; rw [g24RowW24_get q j]
      generalize g24GenRow q j = v; revert v; decide +kernel
    have hsum_fwd : ∑ j : Fin 24, g24GenRow i (σ j) * g24GenRow r j = 0 := by
      have hterm : ∀ j : Fin 24,
          b2z ((W24.pullback (g24ArrPermFn arr) (g24RowW24 i)).get j) * b2z ((g24RowW24 r).get j) =
          g24GenRow i (σ j) * g24GenRow r j := by
        intro j; rw [W24.pullback_get, hb2z, hb2z]; rfl
      rw [Finset.sum_congr rfl (fun j _ => hterm j)] at hdp
      exact hdp.symm
    have hcomp : ∑ j : Fin 24, g24GenRow i j * g24GenRow r (σ.symm j) =
        ∑ j : Fin 24, g24GenRow i (σ j) * g24GenRow r j := by
      rw [← Equiv.sum_comp σ (fun j => g24GenRow i j * g24GenRow r (σ.symm j))]
      apply Finset.sum_congr rfl; intro j _; simp
    rw [hcomp]; exact hsum_fwd
  exact ⟨⟨σ, hmem⟩, fun _ => rfl⟩

-- Check all 24 + 23 + 22 + 21 + 20 + 48 witnesses in one fast kernel check!
private lemma chain0_all_ok :
    ∀ k : Fin 24,
      let p := Leech4C.Witness.g24Chain0.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧ g24ArrPermFn p.2 0 = k := by
  decide +kernel

private lemma chain1_all_ok :
    ∀ k : Fin 23,
      let p := Leech4C.Witness.g24Chain1.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧ g24ArrPermFn p.2 0 = 0 ∧
      (g24ArrPermFn p.2 1).val = k.val + 1 := by
  decide +kernel

private lemma chain2_all_ok :
    ∀ k : Fin 22,
      let p := Leech4C.Witness.g24Chain2.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧ g24ArrPermFn p.2 0 = 0 ∧
      g24ArrPermFn p.2 1 = 1 ∧ (g24ArrPermFn p.2 2).val = k.val + 2 := by
  decide +kernel

private lemma chain3_all_ok :
    ∀ k : Fin 21,
      let p := Leech4C.Witness.g24Chain3.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧ g24ArrPermFn p.2 0 = 0 ∧
      g24ArrPermFn p.2 1 = 1 ∧ g24ArrPermFn p.2 2 = 2 ∧
      (g24ArrPermFn p.2 3).val = k.val + 3 := by
  decide +kernel

private lemma chain4_all_ok :
    ∀ k : Fin 20,
      let p := Leech4C.Witness.g24Chain4.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧ g24ArrPermFn p.2 0 = 0 ∧
      g24ArrPermFn p.2 1 = 1 ∧ g24ArrPermFn p.2 2 = 2 ∧
      g24ArrPermFn p.2 3 = 3 ∧ (g24ArrPermFn p.2 4).val = k.val + 4 := by
  decide +kernel

private lemma stab5_all_ok :
    (∀ k : Fin 48,
      let a := Leech4C.Witness.g24Stab5Perms.getD k.val #[]
      checkArrG24AutBool a = true ∧
      g24ArrPermFn a 0 = 0 ∧ g24ArrPermFn a 1 = 1 ∧ g24ArrPermFn a 2 = 2 ∧
      g24ArrPermFn a 3 = 3 ∧ g24ArrPermFn a 4 = 4) ∧
    (∀ k₁ k₂ : Fin 48, k₁ ≠ k₂ →
      ∃ i : Fin 24,
        g24ArrPermFn (Leech4C.Witness.g24Stab5Perms.getD k₁.val #[]) i ≠
        g24ArrPermFn (Leech4C.Witness.g24Stab5Perms.getD k₂.val #[]) i) := by
  decide +kernel

/-- Pointwise stabilizer chain `S_0 = G24Aut ≥ S_1 ≥ S_2 ≥ S_3 ≥ S_4 ≥ S_5`. -/
def G24PtStab (m : Nat) : Subgroup G24Aut where
  carrier := { σ | ∀ j : Fin 24, j.val < m → σ.1 j = j }
  one_mem' _ _ := rfl
  mul_mem' {a b} ha hb j hj := by change a.1 (b.1 j) = j; rw [hb j hj, ha j hj]
  inv_mem' {a} ha j hj := by
    change a.1.symm j = j
    exact (Equiv.symm_apply_eq a.1).mpr (ha j hj).symm

noncomputable instance (m : Nat) : Fintype (G24PtStab m) :=
  letI := Classical.decPred (· ∈ G24PtStab m); inferInstance

lemma card_ptStab5_ge_48 : 48 ≤ Fintype.card (G24PtStab 5) := by
  choose σ hσ using fun k : Fin 48 => mkG24AutOfBool _ (stab5_all_ok.1 k).1
  let f : Fin 48 → G24PtStab 5 := fun k => ⟨σ k, by
    intro j hj
    rw [hσ k j]
    have hfix := (stab5_all_ok.1 k).2
    have hcases : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 := by
      have := j.isLt; rcases Nat.lt_or_ge j.val 5 with _ | _
      · match j with
        | ⟨0, _⟩ => exact Or.inl rfl
        | ⟨1, _⟩ => exact Or.inr (Or.inl rfl)
        | ⟨2, _⟩ => exact Or.inr (Or.inr (Or.inl rfl))
        | ⟨3, _⟩ => exact Or.inr (Or.inr (Or.inr (Or.inl rfl)))
        | ⟨4, _⟩ => exact Or.inr (Or.inr (Or.inr (Or.inr rfl)))
      · omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl
    · exact hfix.1
    · exact hfix.2.1
    · exact hfix.2.2.1
    · exact hfix.2.2.2.1
    · exact hfix.2.2.2.2⟩
  have hinj : Function.Injective f := by
    intro k₁ k₂ h
    by_contra hne
    obtain ⟨i, hi⟩ := stab5_all_ok.2 k₁ k₂ hne
    have heq : (σ k₁).1 i = (σ k₂).1 i := congrArg (fun x : G24PtStab 5 => x.1.1 i) h
    rw [hσ k₁ i, hσ k₂ i] at heq
    exact hi heq
  simpa [Fintype.card_fin] using Fintype.card_le_of_injective f hinj

private lemma card_ptStab_step {m : Nat} (hm : m < 24) {n : Nat} (_hn : n = 24 - m)
    (w : Fin n → G24PtStab m)
    (himg : ∀ k : Fin n, ((w k).1.1 ⟨m, hm⟩).val = k.val + m) :
    n * Fintype.card (G24PtStab (m + 1)) ≤ Fintype.card (G24PtStab m) := by
  let H : Subgroup (G24PtStab m) :=
    { carrier := { x | x.1.1 ⟨m, hm⟩ = ⟨m, hm⟩ }
      one_mem' := rfl
      mul_mem' := fun {a b} ha hb => by change a.1.1 (b.1.1 ⟨m, hm⟩) = ⟨m, hm⟩; rw [hb, ha]
      inv_mem' := fun {a} ha => by
        change a.1.1.symm ⟨m, hm⟩ = ⟨m, hm⟩; exact (Equiv.symm_apply_eq a.1.1).mpr ha.symm }
  have : Fintype H := Fintype.ofFinite H
  have hcos := card_mul_le_of_cosets H w (by
    intro a b hab
    have h1 : (w a).1.1.symm ((w b).1.1 ⟨m, hm⟩) = ⟨m, hm⟩ := hab
    have heq := (Equiv.symm_apply_eq (w a).1.1).mp h1
    have hv := congrArg Fin.val heq
    rw [himg b, himg a] at hv
    exact Fin.ext (by omega))
  rw [Fintype.card_fin] at hcos
  have hH_eq : Fintype.card H = Fintype.card (G24PtStab (m + 1)) := by
    let e : H ≃ G24PtStab (m + 1) :=
      { toFun := fun x => ⟨x.1.1, fun j hj => by
          by_cases hlt : j.val < m
          · exact x.1.2 j hlt
          · have hjm : j = ⟨m, hm⟩ := Fin.ext (by dsimp; omega)
            rw [hjm]; exact x.2⟩
        invFun := fun x => ⟨⟨x.1, fun j hj => x.2 j (by omega)⟩, x.2 ⟨m, hm⟩ (by dsimp; omega)⟩
        left_inv := fun ⟨⟨_, _⟩, _⟩ => rfl
        right_inv := fun ⟨_, _⟩ => rfl }
    exact Fintype.card_congr e
  rwa [hH_eq] at hcos

private lemma card_ptStab0_eq : Fintype.card (G24PtStab 0) = Fintype.card G24Aut := by
  let e : G24PtStab 0 ≃ G24Aut :=
    { toFun := fun x => x.1
      invFun := fun x => ⟨x, fun _ h => absurd h (Nat.not_lt_zero _)⟩
      left_inv := fun ⟨_, _⟩ => rfl
      right_inv := fun _ => rfl }
  exact Fintype.card_congr e

lemma card_chain_bounds :
    24 * Fintype.card (G24PtStab 1) ≤ Fintype.card G24Aut ∧
    23 * Fintype.card (G24PtStab 2) ≤ Fintype.card (G24PtStab 1) ∧
    22 * Fintype.card (G24PtStab 3) ≤ Fintype.card (G24PtStab 2) ∧
    21 * Fintype.card (G24PtStab 4) ≤ Fintype.card (G24PtStab 3) ∧
    20 * Fintype.card (G24PtStab 5) ≤ Fintype.card (G24PtStab 4) := by
  -- Step 0: 24 * |S1| <= |G24Aut|
  have h0 : 24 * Fintype.card (G24PtStab 1) ≤ Fintype.card G24Aut := by
    choose σ hσ using fun k : Fin 24 => mkG24AutOfBool _ (chain0_all_ok k).1
    have hs := card_ptStab_step (m := 0) (by decide) (n := 24) rfl
      (fun k => ⟨σ k, fun _ h => absurd h (Nat.not_lt_zero _)⟩)
      (fun k => by change ((σ k).1 0).val = k.val + 0; rw [hσ k 0, (chain0_all_ok k).2]; omega)
    rwa [card_ptStab0_eq] at hs
  -- Step 1: 23 * |S2| <= |S1|
  have h1 : 23 * Fintype.card (G24PtStab 2) ≤ Fintype.card (G24PtStab 1) := by
    choose σ hσ using fun k : Fin 23 => mkG24AutOfBool _ (chain1_all_ok k).1
    exact card_ptStab_step (m := 1) (by decide) (n := 23) rfl
      (fun k => ⟨σ k, fun j hj => by
        have h0' : j = 0 := Fin.ext (by omega)
        rw [h0', hσ k 0]; exact (chain1_all_ok k).2.1⟩)
      (fun k => by change ((σ k).1 1).val = k.val + 1; rw [hσ k 1]; exact (chain1_all_ok k).2.2)
  -- Step 2: 22 * |S3| <= |S2|
  have h2 : 22 * Fintype.card (G24PtStab 3) ≤ Fintype.card (G24PtStab 2) := by
    choose σ hσ using fun k : Fin 22 => mkG24AutOfBool _ (chain2_all_ok k).1
    exact card_ptStab_step (m := 2) (by decide) (n := 22) rfl
      (fun k => ⟨σ k, fun j hj => by
        rcases (by omega : j.val = 0 ∨ j.val = 1) with hv | hv
        · have hj0 : j = 0 := Fin.ext hv; rw [hj0, hσ k 0]; exact (chain2_all_ok k).2.1
        · have hj1 : j = 1 := Fin.ext hv; rw [hj1, hσ k 1]; exact (chain2_all_ok k).2.2.1⟩)
      (fun k => by change ((σ k).1 2).val = k.val + 2; rw [hσ k 2]; exact (chain2_all_ok k).2.2.2)
  -- Step 3: 21 * |S4| <= |S3|
  have h3 : 21 * Fintype.card (G24PtStab 4) ≤ Fintype.card (G24PtStab 3) := by
    choose σ hσ using fun k : Fin 21 => mkG24AutOfBool _ (chain3_all_ok k).1
    exact card_ptStab_step (m := 3) (by decide) (n := 21) rfl
      (fun k => ⟨σ k, fun j hj => by
        rcases (by omega : j.val = 0 ∨ j.val = 1 ∨ j.val = 2) with hv | hv | hv
        · have hj0 : j = 0 := Fin.ext hv; rw [hj0, hσ k 0]; exact (chain3_all_ok k).2.1
        · have hj1 : j = 1 := Fin.ext hv; rw [hj1, hσ k 1]; exact (chain3_all_ok k).2.2.1
        · have hj2 : j = 2 := Fin.ext hv; rw [hj2, hσ k 2]; exact (chain3_all_ok k).2.2.2.1⟩)
      (fun k => by change ((σ k).1 3).val = k.val + 3; rw [hσ k 3]; exact (chain3_all_ok k).2.2.2.2)
  -- Step 4: 20 * |S5| <= |S4|
  have h4 : 20 * Fintype.card (G24PtStab 5) ≤ Fintype.card (G24PtStab 4) := by
    choose σ hσ using fun k : Fin 20 => mkG24AutOfBool _ (chain4_all_ok k).1
    exact card_ptStab_step (m := 4) (by decide) (n := 20) rfl
      (fun k => ⟨σ k, fun j hj => by
        rcases (by omega : j.val = 0 ∨ j.val = 1 ∨ j.val = 2 ∨ j.val = 3) with hv | hv | hv | hv
        · have hj0 : j = 0 := Fin.ext hv; rw [hj0, hσ k 0]; exact (chain4_all_ok k).2.1
        · have hj1 : j = 1 := Fin.ext hv; rw [hj1, hσ k 1]; exact (chain4_all_ok k).2.2.1
        · have hj2 : j = 2 := Fin.ext hv; rw [hj2, hσ k 2]; exact (chain4_all_ok k).2.2.2.1
        · have hj3 : j = 3 := Fin.ext hv; rw [hj3, hσ k 3]; exact (chain4_all_ok k).2.2.2.2.1⟩)
      (fun k => by change ((σ k).1 4).val = k.val + 4; rw [hσ k 4]; exact (chain4_all_ok k).2.2.2.2.2)
  exact ⟨h0, h1, h2, h3, h4⟩

lemma card_g24Aut_eq : Fintype.card G24Aut = 244823040 := by
  have hle := card_g24Aut_le
  have ⟨h0, h1, h2, h3, h4⟩ := card_chain_bounds
  have h5 := card_ptStab5_ge_48
  omega

/-! ### Part 3: Group I Stabilizer Bounds (`#23, #306, #304, #299`) & Pillar 2 -/

lemma card_affStabA1_24_le : Fintype.card AffStabA1_24 ≤ 1002795171840 := by
  have h := affStabA1_24_card_le
  rw [card_g24Aut_eq] at h
  omega

lemma card_g24Stab1_le : Fintype.card G24Stab1 ≤ 10200960 := by
  have h0 := card_chain_bounds.1
  rw [card_g24Aut_eq] at h0
  have heq : Fintype.card G24Stab1 = Fintype.card (G24PtStab 1) := by
    let e : G24Stab1 ≃ G24PtStab 1 :=
      { toFun := fun x => ⟨x.1, fun j hj => by have : j = 0 := Fin.ext (by omega); rw [this]; exact x.2⟩
        invFun := fun x => ⟨x.1, x.2 0 (by decide)⟩
        left_inv := fun ⟨_, _⟩ => rfl
        right_inv := fun ⟨_, _⟩ => rfl }
    exact Fintype.card_congr e
  omega

lemma card_g24Stab2_le : Fintype.card G24Stab2 ≤ 887040 := by
  have ⟨h0, h1, _, _, _⟩ := card_chain_bounds
  rw [card_g24Aut_eq] at h0
  have hpt2 : Fintype.card (G24PtStab 2) ≤ 443520 := by omega
  let H : Subgroup G24Stab2 :=
    { carrier := { x | x.1.1 0 = 0 ∧ x.1.1 1 = 1 }
      one_mem' := ⟨rfl, rfl⟩
      mul_mem' := fun {a b} ha hb =>
        ⟨by change a.1.1 (b.1.1 0) = 0; rw [hb.1, ha.1],
         by change a.1.1 (b.1.1 1) = 1; rw [hb.2, ha.2]⟩
      inv_mem' := fun {a} ha =>
        ⟨by change a.1.1.symm 0 = 0; exact (Equiv.symm_apply_eq a.1.1).mpr ha.1.symm,
         by change a.1.1.symm 1 = 1; exact (Equiv.symm_apply_eq a.1.1).mpr ha.2.symm⟩ }
  have : Fintype H := Fintype.ofFinite H
  let f : G24Stab2 → Fin 2 := fun x => if x.1.1 0 = 0 then 0 else 1
  have hle := card_le_of_fiber_subgroup H f (by
    intro a b hab
    have ha0 := a.2 0 (by simp)
    have ha1 := a.2 1 (by simp)
    have hb0 := b.2 0 (by simp)
    have hb1 := b.2 1 (by simp)
    simp only [Finset.mem_insert, Finset.mem_singleton] at ha0 ha1 hb0 hb1
    have h0eq : a.1.1 0 = b.1.1 0 := by
      dsimp [f] at hab
      rcases ha0 with ha0 | ha0 <;> rcases hb0 with hb0 | hb0 <;> simp_all
    have h1eq : a.1.1 1 = b.1.1 1 := by
      have ha_ne : a.1.1 1 ≠ a.1.1 0 := a.1.1.injective.ne (by decide)
      have hb_ne : b.1.1 1 ≠ b.1.1 0 := b.1.1.injective.ne (by decide)
      rcases ha0 with ha0 | ha0 <;> rcases ha1 with ha1 | ha1 <;>
        rcases hb0 with hb0 | hb0 <;> rcases hb1 with hb1 | hb1 <;> simp_all
    refine ⟨?_, ?_⟩
    · change a.1.1.symm (b.1.1 0) = 0; rw [← h0eq]; simp
    · change a.1.1.symm (b.1.1 1) = 1; rw [← h1eq]; simp)
  have hH_le : Fintype.card H ≤ Fintype.card (G24PtStab 2) := by
    let emb : H → G24PtStab 2 := fun x => ⟨x.1.1, fun j hj => by
      rcases (by omega : j.val = 0 ∨ j.val = 1) with hv | hv
      · have hj0 : j = 0 := Fin.ext hv; rw [hj0]; exact x.2.1
      · have hj1 : j = 1 := Fin.ext hv; rw [hj1]; exact x.2.2⟩
    have hinj : Function.Injective emb := fun a b h =>
      Subtype.ext (Subtype.ext (congrArg (fun p : G24PtStab 2 => p.1) h))
    exact Fintype.card_le_of_injective emb hinj
  rw [Fintype.card_fin] at hle
  omega

lemma card_g24Stab3_le : Fintype.card G24Stab3 ≤ 120960 := by
  have ⟨h0, h1, h2, _, _⟩ := card_chain_bounds
  rw [card_g24Aut_eq] at h0
  have hpt3 : Fintype.card (G24PtStab 3) ≤ 20160 := by omega
  let H : Subgroup G24Stab3 :=
    { carrier := { x | x.1.1 0 = 0 ∧ x.1.1 1 = 1 ∧ x.1.1 2 = 2 }
      one_mem' := ⟨rfl, rfl, rfl⟩
      mul_mem' := fun {a b} ha hb =>
        ⟨by change a.1.1 (b.1.1 0) = 0; rw [hb.1, ha.1],
         by change a.1.1 (b.1.1 1) = 1; rw [hb.2.1, ha.2.1],
         by change a.1.1 (b.1.1 2) = 2; rw [hb.2.2, ha.2.2]⟩
      inv_mem' := fun {a} ha =>
        ⟨by change a.1.1.symm 0 = 0; exact (Equiv.symm_apply_eq a.1.1).mpr ha.1.symm,
         by change a.1.1.symm 1 = 1; exact (Equiv.symm_apply_eq a.1.1).mpr ha.2.1.symm,
         by change a.1.1.symm 2 = 2; exact (Equiv.symm_apply_eq a.1.1).mpr ha.2.2.symm⟩ }
  have : Fintype H := Fintype.ofFinite H
  let S3 : Finset (Fin 24) := {0, 1, 2}
  let res3 : G24Stab3 → Equiv.Perm S3 := fun x =>
    { toFun := fun p => ⟨x.1.1 p.1, x.2 p.1 p.2⟩
      invFun := fun p => ⟨x.1.1.symm p.1, (G24Stab3.inv_mem x.2) p.1 p.2⟩
      left_inv := fun _ => Subtype.ext (by simp)
      right_inv := fun _ => Subtype.ext (by simp) }
  have hle := card_le_of_fiber_subgroup H res3 (by
    intro a b hab
    have hpt : ∀ p : S3, a.1.1 p.1 = b.1.1 p.1 := fun p =>
      congrArg (fun q : Equiv.Perm S3 => (q p).1) hab
    have h0' := hpt ⟨0, by simp [S3]⟩
    have h1' := hpt ⟨1, by simp [S3]⟩
    have h2' := hpt ⟨2, by simp [S3]⟩
    refine ⟨?_, ?_, ?_⟩
    · change a.1.1.symm (b.1.1 0) = 0; rw [← h0']; simp
    · change a.1.1.symm (b.1.1 1) = 1; rw [← h1']; simp
    · change a.1.1.symm (b.1.1 2) = 2; rw [← h2']; simp)
  have hH_le : Fintype.card H ≤ Fintype.card (G24PtStab 3) := by
    let emb : H → G24PtStab 3 := fun x => ⟨x.1.1, fun j hj => by
      rcases (by omega : j.val = 0 ∨ j.val = 1 ∨ j.val = 2) with hv | hv | hv
      · have hj0 : j = 0 := Fin.ext hv; rw [hj0]; exact x.2.1
      · have hj1 : j = 1 := Fin.ext hv; rw [hj1]; exact x.2.2.1
      · have hj2 : j = 2 := Fin.ext hv; rw [hj2]; exact x.2.2.2⟩
    have hinj : Function.Injective emb := fun a b h =>
      Subtype.ext (Subtype.ext (congrArg (fun p : G24PtStab 3 => p.1) h))
    exact Fintype.card_le_of_injective emb hinj
  have hS3 : Fintype.card (Equiv.Perm S3) = 6 := by
    rw [Fintype.card_perm, Fintype.card_coe]
    have h3 : S3.card = 3 := by decide +kernel
    rw [h3]; decide
  rw [hS3] at hle
  omega

/-- Pillar 2 matching `Leech4CSpec.deep_hole_A1_24_empty_sphere_and_stab`. -/
theorem deep_hole_A1_24_empty_sphere_and_stab :
    (∀ v ∈ Leech24, (16 : ℤ) ≤ normSq24 (v - hA1_24)) ∧
    Nonempty (Fin 48 ≃ { v : Fin 24 → ℤ // IsVertA1_24 v }) ∧
    Fintype.card AffStabA1_24 ≤ 1002795171840 :=
  ⟨deep_hole_A1_24_empty_sphere, card_vertA1_24, card_affStabA1_24_le⟩

/-- Pillar 3 matching `Leech4CSpec.groupI_5orbits_bounds`. -/
theorem groupI_5orbits_bounds :
    Fintype.card G24Aut = 244823040 ∧
    Fintype.card AffStabA1_24 ≤ 1002795171840 ∧
    Fintype.card G24Stab1 ≤ 10200960 ∧
    Fintype.card G24Stab2 ≤ 887040 ∧
    Fintype.card G24Stab3 ≤ 120960 :=
  ⟨card_g24Aut_eq, card_affStabA1_24_le, card_g24Stab1_le, card_g24Stab2_le, card_g24Stab3_le⟩

end Leech4C.GroupI
