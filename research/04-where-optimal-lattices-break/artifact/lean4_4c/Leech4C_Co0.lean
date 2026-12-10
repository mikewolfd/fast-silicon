/-
  Leech4C_Co0.lean
  ================
  Pure-kernel Lean 4.36 constructive proof of Pillar 4 (`co0_order_ge`):
    `8,315,553,613,086,720,000 ≤ Fintype.card LeechAut`

  Proof architecture (Conway's 6 cross-orbit counting theorem, completely constructive on `Leech24`):
    1. Monomial subgroup `NSubgroup = { g ∈ LeechAut | g(X_0) = X_0 }` where `X_0 = { ±8 e_j }`:
       - Every `(c, σ) ∈ G24 × G24Aut` defines an automorphism `monAut c σ ∈ NSubgroup` →
         `|NSubgroup| ≥ 4096 * 244,823,040 = 1,002,795,171,840`.
       - Every `g ∈ NSubgroup` acts by coordinate permutation + signs → preserves `absCount a v`.
    2. Conway's block-diagonal involution `zetaAut ∈ LeechAut` on the 6 sextet tetrads:
       - Linear, involutive, norm-preserving via exact integer `zeta2Vec` (`2 * zeta`).
       - Preserves `Leech24` via exact 37-generator `ℤ`-span decomposition + single `decide +kernel`.
    3. 6 explicit words `w0..w5 : LeechAut` in `{zetaAut, P_rot, P_01, S_row0}` generating 6 crosses
       `X_0..X_5` distinguished by mutually exclusive `NSubgroup`-invariant predicates `hasShape k`
       with exact multiplicities `(48, 48, 16, 32, 6, 48)` (`0` in all other crosses).
    4. Double-counting (`|OrbVec v_k| ≤ m_k * |OrbCross w_k|`) + `G24Aut` stabilizer bounds +
       `G24` sign-rank lower bounds yield exact lower bounds on all 6 `NSubgroup`-orbits of crosses:
       `1 + 3,542 + 48,576 + 1,457,280 + 4,145,152 + 2,637,824 = 8,292,375`.
    5. Disjoint union of the 6 cross orbits × `|NSubgroup| ≥ 1,002,795,171,840` yields
       `8,292,375 * 1,002,795,171,840 = 8,315,553,613,086,720,000 ≤ Fintype.card LeechAut`.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Card
import Leech4CDefs
import Leech4CWitnessData
import Leech4C_GolayLeech
import Leech4C_GroupI

open scoped BigOperators
open Leech4C
open Leech4C.GolayLeech
open Leech4C.GroupI

namespace Leech4C.Co0

/-! ### Part 1: Standard Cross `X_0`, Monomial Subgroup `NSubgroup`, and `|NSubgroup| ≥ 2^12 |M_24|` -/

/-- The 48-vector coordinate cross `crossOf f = { ± f(8 e_j) | j : Fin 24 }`. -/
def crossOf (f : LeechAut) : Finset Leech24 :=
  Finset.univ.image (fun p : Fin 24 × Fin 2 =>
    if p.2 = 0 then f.toAddEquiv (e8Leech p.1) else -f.toAddEquiv (e8Leech p.1))

lemma crossOf_mul (a b : LeechAut) :
    crossOf (a * b) = (crossOf b).image a.toAddEquiv := by
  ext x
  simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨⟨j, s⟩, rfl⟩
    refine ⟨if s = 0 then b.toAddEquiv (e8Leech j) else -b.toAddEquiv (e8Leech j), ⟨⟨j, s⟩, rfl⟩, ?_⟩
    by_cases hs : s = 0
    · simp only [hs, ↓reduceIte]; rfl
    · simp only [hs, ↓reduceIte, map_neg]; rfl
  · rintro ⟨y, ⟨⟨j, s⟩, rfl⟩, rfl⟩
    refine ⟨⟨j, s⟩, ?_⟩
    by_cases hs : s = 0
    · simp only [hs, ↓reduceIte]; rfl
    · simp only [hs, ↓reduceIte, map_neg]; rfl

/-- The monomial subgroup `N = Stab_{Co_0}(X_0)` fixing the standard coordinate cross `X_0`. -/
def NSubgroup : Subgroup LeechAut where
  carrier := { g | crossOf g = crossOf 1 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by
    change crossOf (a * b) = crossOf 1
    rw [crossOf_mul, hb]
    have h1 : (crossOf 1).image a.toAddEquiv = crossOf (a * 1) := (crossOf_mul a 1).symm
    rw [h1, mul_one]; exact ha
  inv_mem' {a} ha := by
    change crossOf a⁻¹ = crossOf 1
    have h1 : (crossOf a⁻¹).image a.toAddEquiv = crossOf 1 := by
      rw [← crossOf_mul, mul_inv_cancel]
    have h2 : (crossOf 1).image a.toAddEquiv = crossOf 1 := by
      rw [← crossOf_mul, mul_one]; exact ha
    ext x
    constructor
    · intro hx
      have hmem : a.toAddEquiv x ∈ crossOf 1 := h1 ▸ Finset.mem_image_of_mem _ hx
      rw [← h2] at hmem
      rcases Finset.mem_image.mp hmem with ⟨y, hy, hyx⟩
      exact a.toAddEquiv.injective hyx ▸ hy
    · intro hx
      have hmem : a.toAddEquiv x ∈ crossOf 1 := h2 ▸ Finset.mem_image_of_mem _ hx
      rw [← h1] at hmem
      rcases Finset.mem_image.mp hmem with ⟨y, hy, hyx⟩
      exact a.toAddEquiv.injective hyx ▸ hy

noncomputable instance : Fintype NSubgroup := Fintype.ofFinite NSubgroup

/-- Coordinate-level monomial transformation `(c, σ)` on `ℤ^24`:
negate coordinates in `supp(c)` after permuting by `σ`. -/
def monVec (c : Fin 24 → ZMod 2) (σ : Equiv.Perm (Fin 24)) (x : Fin 24 → ℤ) : Fin 24 → ℤ :=
  fun j => (if c j = 0 then (1 : ℤ) else -1) * x (σ.symm j)

private lemma monVec_mem_leech (c : Fin 24 → ZMod 2) (hc : InG24 c)
    (σ : G24Aut) (x : Fin 24 → ℤ) (hx : x ∈ Leech24) :
    monVec c σ.1 x ∈ Leech24 := by
  rcases leech24_decomp hx with ⟨m, d, q, hd, hpt, hqm⟩
  have hm01 : (m.val : ℤ) = 0 ∨ (m.val : ℤ) = 1 := by have := m.isLt; omega
  have hd_perm : InG24 (fun j => d (σ.1.symm j)) := σ.2 d hd
  refine ⟨m, ?_, ?_, ?_⟩
  · intro j
    have hxj := hpt (σ.1.symm j)
    dsimp only [monVec]
    have hdc : ((d (σ.1.symm j)).val : ℤ) = 0 ∨ ((d (σ.1.symm j)).val : ℤ) = 1 := by
      generalize d (σ.1.symm j) = v; revert v; decide +kernel
    rcases hm01 with hm0 | hm1 <;> rcases hdc with h0 | h1 <;> split_ifs <;> omega
  · have heq : (fun j : Fin 24 => (((monVec c σ.1 x j - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) =
        (fun j => d (σ.1.symm j)) + (if m.val = 0 then (0 : Fin 24 → ZMod 2) else c) := by
      funext j
      have hxj := hpt (σ.1.symm j)
      dsimp only [monVec, Pi.add_apply]
      have hdiv_pos : (x (σ.1.symm j) - (m.val : ℤ)) / 2 = ((d (σ.1.symm j)).val : ℤ) + 2 * q (σ.1.symm j) := by
        omega
      have hdiv_neg : (-x (σ.1.symm j) - (m.val : ℤ)) / 2 =
          -(m.val : ℤ) - ((d (σ.1.symm j)).val : ℤ) - 2 * q (σ.1.symm j) := by
        omega
      have h2z : ((2 : ℤ) : ZMod 2) = 0 := by decide
      have hzval : ∀ v : ZMod 2, (((v.val : ℤ) : ZMod 2)) = v := by decide +kernel
      have hzneg : ∀ v : ZMod 2, -v = v := by decide +kernel
      by_cases hcj : c j = 0
      · simp only [hcj, ↓reduceIte, one_mul, hdiv_pos, Int.cast_add, Int.cast_mul, h2z, zero_mul,
          add_zero, hzval]
        split_ifs <;> simp [hcj]
      · have hcj1 : c j = 1 := by generalize c j = v at hcj ⊢; revert v hcj; decide +kernel
        simp only [hcj, ↓reduceIte, neg_one_mul, hdiv_neg, Int.cast_sub, Int.cast_neg, Int.cast_mul,
          h2z, zero_mul, sub_zero, hzval, hzneg]
        rcases hm01 with hm0 | hm1
        · have hm0n : m.val = 0 := by omega
          simp only [hm0n, ↓reduceIte, Pi.zero_apply, Nat.cast_zero, Int.cast_zero, zero_sub, hzneg, add_zero]
        · have hm1n : m.val ≠ 0 := by omega
          simp only [hm1, hm1n, ↓reduceIte, Int.cast_one, hcj1, sub_eq_add_neg, hzneg, add_comm]
    rw [heq]
    split_ifs
    · simpa using hd_perm
    · exact inG24_add hd_perm hc
  · -- ∑ monVec c σ x = ∑ x - 2 * ∑_{c j ≠ 0} x (σ.symm j) ≡ ∑ x ≡ 4 m (mod 8)
    have hsplit : ∑ j : Fin 24, monVec c σ.1 x j =
        (∑ j : Fin 24, x (σ.1.symm j)) - 2 * ∑ j : Fin 24, ((c j).val : ℤ) * x (σ.1.symm j) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro j _
      dsimp only [monVec]
      by_cases hcj : c j = 0
      · simp [hcj]
      · have hcj1 : c j = 1 := by generalize c j = v at hcj ⊢; revert v hcj; decide +kernel
        rw [ite_eq_right_iff.mpr (fun hp => absurd hp hcj), hcj1]
        change (-1) * x (σ.1.symm j) = x (σ.1.symm j) - 2 * (1 * x (σ.1.symm j)); ring
    have hperm_sum : ∑ j : Fin 24, x (σ.1.symm j) = ∑ j : Fin 24, x j :=
      Equiv.sum_comp σ.1.symm x
    have hx_sum : (∑ j : Fin 24, x j) % 8 = 4 * (m.val : ℤ) := by
      rcases hx with ⟨m', hm', _, hs'⟩
      have hm_eq : m' = m := by
        have h0 := hm' 0; have h0' := hpt 0
        have hdc : ((d 0).val : ℤ) = 0 ∨ ((d 0).val : ℤ) = 1 := by generalize d 0 = v; revert v; decide +kernel
        have := m'.isLt; have := m.isLt
        apply Fin.ext; rcases hdc with h | h <;> omega
      rw [← hm_eq]; exact hs'
    -- Show 4 ∣ ∑ j, c_j * x_{σ.symm j}
    have hdiv4 : (4 : ℤ) ∣ ∑ j : Fin 24, ((c j).val : ℤ) * x (σ.1.symm j) := by
      have hexp : ∑ j : Fin 24, ((c j).val : ℤ) * x (σ.1.symm j) =
          (m.val : ℤ) * (∑ j : Fin 24, ((c j).val : ℤ)) +
          2 * (∑ j : Fin 24, ((c j).val : ℤ) * ((d (σ.1.symm j)).val : ℤ)) +
          4 * (∑ j : Fin 24, ((c j).val : ℤ) * q (σ.1.symm j)) := by
        rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl; intro j _
        rw [hpt (σ.1.symm j)]; ring
      have hwt4 : (4 : ℤ) ∣ ∑ j : Fin 24, ((c j).val : ℤ) := by
        rcases g24_four_dvd_wt hc with ⟨w, hw⟩
        have hsumc : (hammingWeight c : ℤ) = ∑ j : Fin 24, ((c j).val : ℤ) := by
          rw [hammingWeight, Finset.card_filter]; push_cast
          apply Finset.sum_congr rfl; intro j _
          generalize c j = v; revert v; decide +kernel
        rw [← hsumc, hw]; exact ⟨(w : ℤ), by push_cast; ring⟩
      have horth2 : (2 : ℤ) ∣ ∑ j : Fin 24, ((c j).val : ℤ) * ((d (σ.1.symm j)).val : ℤ) := by
        have h0 := g24_self_orth hc hd_perm
        have hcast : (((∑ j : Fin 24, ((c j).val : ℤ) * ((d (σ.1.symm j)).val : ℤ)) : ℤ) : ZMod 2) = 0 := by
          rw [Int.cast_sum]
          have hterm : ∀ j : Fin 24,
              ((((c j).val : ℤ) * ((d (σ.1.symm j)).val : ℤ) : ℤ) : ZMod 2) = c j * d (σ.1.symm j) := by
            intro j; rw [Int.cast_mul]
            have h1 : (((c j).val : ℤ) : ZMod 2) = c j := by generalize c j = v; revert v; decide +kernel
            have h2 : (((d (σ.1.symm j)).val : ℤ) : ZMod 2) = d (σ.1.symm j) := by
              generalize d (σ.1.symm j) = v; revert v; decide +kernel
            rw [h1, h2]
          rw [Finset.sum_congr rfl (fun j _ => hterm j)]
          exact h0
        have hmod : (∑ j : Fin 24, ((c j).val : ℤ) * ((d (σ.1.symm j)).val : ℤ)) % 2 = 0 := by
          have hval : ∀ a : ℤ, ((a : ZMod 2).val : ℤ) = a % 2 := fun a => by
            have h2 : a = 2 * (a / 2) + a % 2 := (Int.mul_ediv_add_emod a 2).symm
            have h2z : (2 : ZMod 2) = 0 := by decide
            rcases (by omega : a % 2 = 0 ∨ a % 2 = 1) with h0 | h1
            · have : (a : ZMod 2) = 0 := by rw [h2, h0]; simp [h2z]
              rw [this, h0]; rfl
            · have : (a : ZMod 2) = 1 := by rw [h2, h1]; simp [h2z]
              rw [this, h1]; rfl
          rw [← hval, hcast]; rfl
        exact Int.dvd_of_emod_eq_zero hmod
      rw [hexp]
      rcases hwt4 with ⟨kw, hkw⟩
      rcases horth2 with ⟨ko, hko⟩
      rw [hkw, hko]
      exact ⟨(m.val : ℤ) * kw + ko + ∑ j : Fin 24, ((c j).val : ℤ) * q (σ.1.symm j), by ring⟩
    rcases hdiv4 with ⟨k4, hk4⟩
    rw [hsplit, hperm_sum, hk4]
    omega

/-- Constructive monomial automorphism `monAut c σ : LeechAut` for `c ∈ G24` and `σ ∈ G24Aut`. -/
def monAut (c : { c : Fin 24 → ZMod 2 // InG24 c }) (σ : G24Aut) : LeechAut where
  toAddEquiv :=
    { toFun := fun x => ⟨monVec c.1 σ.1 x.1, monVec_mem_leech c.1 c.2 σ x.1 x.2⟩
      invFun := fun x => ⟨monVec (fun j => c.1 (σ.1 j)) σ.1⁻¹ x.1, by
        have hc' : InG24 (fun j => c.1 (σ.1 j)) := (G24Aut.inv_mem σ.2) c.1 c.2
        exact monVec_mem_leech _ hc' σ⁻¹ x.1 x.2⟩
      left_inv := fun x => by
        apply Subtype.ext; funext j
        change (if c.1 (σ.1 j) = 0 then (1 : ℤ) else -1) *
          ((if c.1 (σ.1 j) = 0 then (1 : ℤ) else -1) * x.1 (σ.1.symm (σ.1 j))) = x.1 j
        simp only [Equiv.symm_apply_apply]; split_ifs <;> ring
      right_inv := fun x => by
        apply Subtype.ext; funext j
        change (if c.1 j = 0 then (1 : ℤ) else -1) *
          ((if c.1 (σ.1 (σ.1.symm j)) = 0 then (1 : ℤ) else -1) * x.1 (σ.1 (σ.1.symm j))) = x.1 j
        simp only [Equiv.apply_symm_apply]; split_ifs <;> ring
      map_add' := fun x y => by
        apply Subtype.ext; funext j
        change (if c.1 j = 0 then (1 : ℤ) else -1) * (x.1 (σ.1.symm j) + y.1 (σ.1.symm j)) =
          (if c.1 j = 0 then (1 : ℤ) else -1) * x.1 (σ.1.symm j) +
          (if c.1 j = 0 then (1 : ℤ) else -1) * y.1 (σ.1.symm j)
        ring }
  map_normSq := fun x => by
    change ∑ j : Fin 24, monVec c.1 σ.1 x.1 j * monVec c.1 σ.1 x.1 j = ∑ j : Fin 24, x.1 j * x.1 j
    have hterm : ∀ j : Fin 24, monVec c.1 σ.1 x.1 j * monVec c.1 σ.1 x.1 j = x.1 (σ.1.symm j) * x.1 (σ.1.symm j) := by
      intro j; dsimp only [monVec]; split_ifs <;> ring
    rw [Finset.sum_congr rfl (fun j _ => hterm j)]
    exact Equiv.sum_comp σ.1.symm (fun i => x.1 i * x.1 i)

lemma monAut_apply_e8 (c : { c : Fin 24 → ZMod 2 // InG24 c }) (σ : G24Aut) (j : Fin 24) :
    (monAut c σ).toAddEquiv (e8Leech j) =
      if c.1 (σ.1 j) = 0 then e8Leech (σ.1 j) else -e8Leech (σ.1 j) := by
  apply Subtype.ext; funext i
  change (if c.1 i = 0 then (1 : ℤ) else -1) * e8Vec j (σ.1.symm i) = _
  by_cases hi : i = σ.1 j
  · subst hi
    simp only [Equiv.symm_apply_apply, e8Vec, ↓reduceIte]
    split_ifs <;> simp [e8Leech, e8Vec]
  · have hne : σ.1.symm i ≠ j := fun h => hi ((Equiv.symm_apply_eq σ.1).mp h)
    simp only [e8Vec, hne, ↓reduceIte, mul_zero]
    split_ifs <;> simp [e8Leech, e8Vec, hi]

private lemma leechAut_one_apply (x : Leech24) : (1 : LeechAut).toAddEquiv x = x := rfl

lemma monAut_mem_N (c : { c : Fin 24 → ZMod 2 // InG24 c }) (σ : G24Aut) :
    monAut c σ ∈ NSubgroup := by
  change crossOf (monAut c σ) = crossOf 1
  ext x
  simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and, leechAut_one_apply]
  constructor
  · rintro ⟨⟨j, s⟩, rfl⟩
    rw [monAut_apply_e8]
    by_cases hc : c.1 (σ.1 j) = 0
    · simp only [hc, ↓reduceIte]
      refine ⟨⟨σ.1 j, s⟩, ?_⟩
      by_cases hs : s = 0 <;> simp [hs]
    · simp only [hc, ↓reduceIte]
      refine ⟨⟨σ.1 j, if s = 0 then 1 else 0⟩, ?_⟩
      by_cases hs : s = 0 <;> simp [hs]
  · rintro ⟨⟨k, s⟩, rfl⟩
    let j := σ.1.symm k
    have hkj : σ.1 j = k := Equiv.apply_symm_apply σ.1 k
    by_cases hc : c.1 k = 0
    · refine ⟨⟨j, s⟩, ?_⟩
      rw [monAut_apply_e8, hkj, ite_eq_left_iff.mpr (fun hn => absurd hc hn)]
    · refine ⟨⟨j, if s = 0 then 1 else 0⟩, ?_⟩
      rw [monAut_apply_e8, hkj, ite_eq_right_iff.mpr (fun hp => absurd hp hc)]
      by_cases hs : s = 0 <;> simp [hs]

lemma card_NSubgroup_ge : 1002795171840 ≤ Fintype.card NSubgroup := by
  let f : { c : Fin 24 → ZMod 2 // InG24 c } × G24Aut → NSubgroup :=
    fun p => ⟨monAut p.1 p.2, monAut_mem_N p.1 p.2⟩
  have hinj : Function.Injective f := by
    rintro ⟨c₁, σ₁⟩ ⟨c₂, σ₂⟩ h
    have haut : monAut c₁ σ₁ = monAut c₂ σ₂ := congrArg Subtype.val h
    have hσ : σ₁ = σ₂ := by
      apply Subtype.ext; ext j
      have he := congrArg (fun g : LeechAut => g.toAddEquiv (e8Leech j)) haut
      rw [monAut_apply_e8, monAut_apply_e8] at he
      have hv := congrArg (fun z : Leech24 => z.1 (σ₁.1 j)) he
      by_contra hne
      have hne' : σ₁.1 j ≠ σ₂.1 j := fun h' => hne (congrArg Fin.val h')
      split_ifs at hv <;> simp [e8Leech, e8Vec, hne'] at hv
    subst hσ
    have hc : c₁ = c₂ := by
      apply Subtype.ext; funext k
      let j := σ₁.1.symm k
      have he := congrArg (fun g : LeechAut => g.toAddEquiv (e8Leech j)) haut
      rw [monAut_apply_e8, monAut_apply_e8, Equiv.apply_symm_apply] at he
      have hv := congrArg (fun z : Leech24 => z.1 k) he
      by_cases h1 : c₁.1 k = 0 <;> by_cases h2 : c₂.1 k = 0
      · rw [h1, h2]
      · simp [h1, h2, e8Leech, e8Vec] at hv
      · simp [h1, h2, e8Leech, e8Vec] at hv
      · have a1 : c₁.1 k = 1 := by generalize c₁.1 k = v at h1 ⊢; revert v h1; decide +kernel
        have a2 : c₂.1 k = 1 := by generalize c₂.1 k = v at h2 ⊢; revert v h2; decide +kernel
        rw [a1, a2]
    exact Prod.ext hc rfl
  have hle := Fintype.card_le_of_injective f hinj
  rw [Fintype.card_prod, card_g24, card_g24Aut_eq] at hle
  omega

/-- Every `g ∈ NSubgroup` acts by coordinate permutation + signs on `Leech24`. -/
lemma NSubgroup_monomial (g : NSubgroup) :
    ∃ (σ : Equiv.Perm (Fin 24)) (s : Fin 24 → Fin 2),
      ∀ (x : Leech24) (k : Fin 24),
        (g.1.toAddEquiv x).1 k = (if s k = 0 then (1 : ℤ) else -1) * x.1 (σ.symm k) := by
  have he8 : ∀ j : Fin 24, ∃ (k : Fin 24) (t : Fin 2),
      g.1.toAddEquiv (e8Leech j) = if t = 0 then e8Leech k else -e8Leech k := by
    intro j
    have hmem : g.1.toAddEquiv (e8Leech j) ∈ crossOf g.1 := by
      simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and]
      exact ⟨⟨j, 0⟩, by simp⟩
    rw [g.2] at hmem
    simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and, leechAut_one_apply] at hmem
    rcases hmem with ⟨⟨k, t⟩, hkt⟩
    exact ⟨k, t, hkt.symm⟩
  choose p t hpt using he8
  have hpinj : Function.Injective p := by
    intro j₁ j₂ h
    have h1 := hpt j₁; have h2 := hpt j₂; rw [h] at h1
    have hfin2 : ∀ z : Fin 2, z = 0 ∨ z = 1 := fun z => by
      have := z.isLt; rcases (by omega : z.val = 0 ∨ z.val = 1) with hv | hv
      · exact Or.inl (Fin.ext hv)
      · exact Or.inr (Fin.ext hv)
    rcases hfin2 (t j₁) with ht1 | ht1 <;> rcases hfin2 (t j₂) with ht2 | ht2
    · rw [ht1] at h1; rw [ht2] at h2
      have heq := g.1.toAddEquiv.injective (h1.trans h2.symm)
      by_contra hne
      have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
      simp [e8Leech, e8Vec, hne] at hv
    · rw [ht1] at h1; rw [ht2] at h2
      have hneg : g.1.toAddEquiv (e8Leech j₁) = g.1.toAddEquiv (-e8Leech j₂) := by
        rw [map_neg, h1, h2]; simp
      have heq := g.1.toAddEquiv.injective hneg
      by_contra hne
      have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
      simp [e8Leech, e8Vec, hne] at hv
    · rw [ht1] at h1; rw [ht2] at h2
      have hneg : g.1.toAddEquiv (e8Leech j₁) = g.1.toAddEquiv (-e8Leech j₂) := by
        rw [map_neg, h1, h2]; simp
      have heq := g.1.toAddEquiv.injective hneg
      by_contra hne
      have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
      simp [e8Leech, e8Vec, hne] at hv
    · rw [ht1] at h1; rw [ht2] at h2
      have heq := g.1.toAddEquiv.injective (h1.trans h2.symm)
      by_contra hne
      have hv := congrArg (fun z : Leech24 => z.1 j₁) heq
      simp [e8Leech, e8Vec, hne] at hv
  let σ : Equiv.Perm (Fin 24) := Equiv.ofBijective p (Finite.injective_iff_bijective.mp hpinj)
  refine ⟨σ, fun k => t (σ.symm k), ?_⟩
  intro x k
  have h8 : (8 : ℤ) • g.1.toAddEquiv x =
      ∑ j : Fin 24, x.1 j • g.1.toAddEquiv (e8Leech j) := by
    rw [← map_zsmul, leech24_eight_smul_local, map_sum]
    apply Finset.sum_congr rfl; intro j _; rw [map_zsmul]
  let eval_k : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) k).comp Leech24.subtype
  have hk := congrArg eval_k h8
  rw [map_sum] at hk
  have hterm : ∀ j : Fin 24, eval_k (x.1 j • g.1.toAddEquiv (e8Leech j)) =
      if j = σ.symm k then 8 * ((if t j = 0 then (1 : ℤ) else -1) * x.1 j) else 0 := by
    intro j
    change x.1 j * (g.1.toAddEquiv (e8Leech j)).1 k = _
    rw [hpt j]
    have hkj : (k = p j) ↔ (j = σ.symm k) := by
      have : σ j = p j := rfl
      rw [← this, eq_comm (a := j), Equiv.symm_apply_eq, eq_comm]
    by_cases h : j = σ.symm k
    · have hkp : k = p j := hkj.mpr h
      have h1 : (if j = σ.symm k then 8 * ((if t j = 0 then (1 : ℤ) else -1) * x.1 j) else 0) =
          8 * ((if t j = 0 then (1 : ℤ) else -1) * x.1 j) := by
        rw [ite_eq_left_iff]; intro hn; exact absurd h hn
      rw [h1, hkp]; split_ifs <;> simp [e8Leech, e8Vec] <;> ring
    · have hkp : k ≠ p j := mt hkj.mp h
      have h1 : (if j = σ.symm k then 8 * ((if t j = 0 then (1 : ℤ) else -1) * x.1 j) else 0) = 0 := by
        rw [ite_eq_right_iff]; intro hp; exact absurd hp h
      rw [h1]; split_ifs <;> simp [e8Leech, e8Vec, hkp]
  simp only [hterm, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hk
  change 8 * (g.1.toAddEquiv x).1 k = _ at hk
  dsimp only
  omega

/-- Number of coordinates of `v` with absolute value `a`. -/
def absCount (a : ℤ) (v : Fin 24 → ℤ) : ℕ :=
  (Finset.univ.filter (fun i : Fin 24 => |v i| = a)).card

lemma absCount_neg (a : ℤ) (v : Fin 24 → ℤ) : absCount a (-v) = absCount a v := by
  simp only [absCount, Pi.neg_apply, abs_neg]

lemma absCount_NSubgroup (g : NSubgroup) (a : ℤ) (x : Leech24) :
    absCount a (g.1.toAddEquiv x).1 = absCount a x.1 := by
  rcases NSubgroup_monomial g with ⟨σ, s, hact⟩
  simp only [absCount]
  apply Finset.card_nbij (fun k : Fin 24 => σ.symm k)
  · intro k hk
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hk ⊢
    rw [hact x k] at hk
    split_ifs at hk <;> simpa using hk
  · intro k₁ _ k₂ _ h; exact σ.symm.injective h
  · intro j hj
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hj
    refine ⟨σ j, ?_, Equiv.symm_apply_apply σ j⟩
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and]
    rw [hact x (σ j), Equiv.symm_apply_apply]
    split_ifs <;> simpa using hj

/-- The 6 mutually exclusive `NSubgroup`-invariant shape predicates distinguishing crosses `X_0..X_5`. -/
def hasShape (k : Fin 6) (v : Fin 24 → ℤ) : Prop :=
  match k.val with
  | 0 => absCount 8 v = 1
  | 1 => absCount 4 v = 4
  | 2 => absCount 6 v = 1
  | 3 => absCount 4 v = 2
  | 4 => absCount 5 v = 1
  | _ => absCount 4 v = 1

instance (k : Fin 6) (v : Fin 24 → ℤ) : Decidable (hasShape k v) := by
  unfold hasShape; split <;> infer_instance

lemma hasShape_neg (k : Fin 6) (v : Fin 24 → ℤ) : hasShape k (-v) ↔ hasShape k v := by
  fin_cases k <;> simp [hasShape, absCount_neg]

lemma hasShape_NSubgroup (k : Fin 6) (g : NSubgroup) (x : Leech24) :
    hasShape k (g.1.toAddEquiv x).1 ↔ hasShape k x.1 := by
  fin_cases k <;> simp [hasShape, absCount_NSubgroup]

/-! ### Part 2: Conway's Block-Diagonal Involution `zetaAut : LeechAut` -/

/-- `2 * ζ(x)` as a direct 24-branch linear integer map (no division, instant `dsimp` reduction). -/
def zeta2Vec (x : Fin 24 → ℤ) (i : Fin 24) : ℤ :=
  match i.val with
  | 0  => x 0 - x 6 - x 7 - x 8
  | 1  => x 14 + x 15 + x 18 - x 1
  | 2  => x 13 + x 17 + x 20 - x 2
  | 3  => x 5 + x 16 + x 23 - x 3
  | 4  => x 19 + x 21 + x 22 - x 4
  | 5  => x 3 + x 16 + x 23 - x 5
  | 6  => x 6 - x 0 - x 7 - x 8
  | 7  => x 7 - x 0 - x 6 - x 8
  | 8  => x 8 - x 0 - x 6 - x 7
  | 9  => x 10 + x 11 + x 12 - x 9
  | 10 => x 9 + x 11 + x 12 - x 10
  | 11 => x 9 + x 10 + x 12 - x 11
  | 12 => x 9 + x 10 + x 11 - x 12
  | 13 => x 2 + x 17 + x 20 - x 13
  | 14 => x 1 + x 15 + x 18 - x 14
  | 15 => x 1 + x 14 + x 18 - x 15
  | 16 => x 3 + x 5 + x 23 - x 16
  | 17 => x 2 + x 13 + x 20 - x 17
  | 18 => x 1 + x 14 + x 15 - x 18
  | 19 => x 4 + x 21 + x 22 - x 19
  | 20 => x 2 + x 13 + x 17 - x 20
  | 21 => x 4 + x 19 + x 22 - x 21
  | 22 => x 4 + x 19 + x 21 - x 22
  | _  => x 3 + x 5 + x 16 - x 23

/-- Conway's involution `ζ(x) = zeta2Vec(x) / 2`. -/
def zetaVec (x : Fin 24 → ℤ) (i : Fin 24) : ℤ := zeta2Vec x i / 2

private lemma zeta2Vec_add (x y : Fin 24 → ℤ) (i : Fin 24) :
    zeta2Vec (x + y) i = zeta2Vec x i + zeta2Vec y i := by
  fin_cases i <;> (simp only [zeta2Vec, Pi.add_apply]; ring)

private lemma zeta2Vec_smul (k : ℤ) (x : Fin 24 → ℤ) (i : Fin 24) :
    zeta2Vec (fun j => k * x j) i = k * zeta2Vec x i := by
  fin_cases i <;> (simp only [zeta2Vec]; ring)

private lemma zeta2Vec_0  (x : Fin 24 → ℤ) : zeta2Vec x 0  = x 0 - x 6 - x 7 - x 8 := rfl
private lemma zeta2Vec_1  (x : Fin 24 → ℤ) : zeta2Vec x 1  = x 14 + x 15 + x 18 - x 1 := rfl
private lemma zeta2Vec_2  (x : Fin 24 → ℤ) : zeta2Vec x 2  = x 13 + x 17 + x 20 - x 2 := rfl
private lemma zeta2Vec_3  (x : Fin 24 → ℤ) : zeta2Vec x 3  = x 5 + x 16 + x 23 - x 3 := rfl
private lemma zeta2Vec_4  (x : Fin 24 → ℤ) : zeta2Vec x 4  = x 19 + x 21 + x 22 - x 4 := rfl
private lemma zeta2Vec_5  (x : Fin 24 → ℤ) : zeta2Vec x 5  = x 3 + x 16 + x 23 - x 5 := rfl
private lemma zeta2Vec_6  (x : Fin 24 → ℤ) : zeta2Vec x 6  = x 6 - x 0 - x 7 - x 8 := rfl
private lemma zeta2Vec_7  (x : Fin 24 → ℤ) : zeta2Vec x 7  = x 7 - x 0 - x 6 - x 8 := rfl
private lemma zeta2Vec_8  (x : Fin 24 → ℤ) : zeta2Vec x 8  = x 8 - x 0 - x 6 - x 7 := rfl
private lemma zeta2Vec_9  (x : Fin 24 → ℤ) : zeta2Vec x 9  = x 10 + x 11 + x 12 - x 9 := rfl
private lemma zeta2Vec_10 (x : Fin 24 → ℤ) : zeta2Vec x 10 = x 9 + x 11 + x 12 - x 10 := rfl
private lemma zeta2Vec_11 (x : Fin 24 → ℤ) : zeta2Vec x 11 = x 9 + x 10 + x 12 - x 11 := rfl
private lemma zeta2Vec_12 (x : Fin 24 → ℤ) : zeta2Vec x 12 = x 9 + x 10 + x 11 - x 12 := rfl
private lemma zeta2Vec_13 (x : Fin 24 → ℤ) : zeta2Vec x 13 = x 2 + x 17 + x 20 - x 13 := rfl
private lemma zeta2Vec_14 (x : Fin 24 → ℤ) : zeta2Vec x 14 = x 1 + x 15 + x 18 - x 14 := rfl
private lemma zeta2Vec_15 (x : Fin 24 → ℤ) : zeta2Vec x 15 = x 1 + x 14 + x 18 - x 15 := rfl
private lemma zeta2Vec_16 (x : Fin 24 → ℤ) : zeta2Vec x 16 = x 3 + x 5 + x 23 - x 16 := rfl
private lemma zeta2Vec_17 (x : Fin 24 → ℤ) : zeta2Vec x 17 = x 2 + x 13 + x 20 - x 17 := rfl
private lemma zeta2Vec_18 (x : Fin 24 → ℤ) : zeta2Vec x 18 = x 1 + x 14 + x 15 - x 18 := rfl
private lemma zeta2Vec_19 (x : Fin 24 → ℤ) : zeta2Vec x 19 = x 4 + x 21 + x 22 - x 19 := rfl
private lemma zeta2Vec_20 (x : Fin 24 → ℤ) : zeta2Vec x 20 = x 2 + x 13 + x 17 - x 20 := rfl
private lemma zeta2Vec_21 (x : Fin 24 → ℤ) : zeta2Vec x 21 = x 4 + x 19 + x 22 - x 21 := rfl
private lemma zeta2Vec_22 (x : Fin 24 → ℤ) : zeta2Vec x 22 = x 4 + x 19 + x 21 - x 22 := rfl
private lemma zeta2Vec_23 (x : Fin 24 → ℤ) : zeta2Vec x 23 = x 3 + x 5 + x 16 - x 23 := rfl

private lemma zeta2Vec_invol (x : Fin 24 → ℤ) (i : Fin 24) :
    zeta2Vec (zeta2Vec x) i = 4 * x i := by
  have hi : i ∈ ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] : List (Fin 24)) := by
    have hfr : List.finRange 24 =
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] := by
      decide +kernel
    rw [← hfr]; exact List.mem_finRange i
  simp at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                 rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · simp only [zeta2Vec_0, zeta2Vec_6, zeta2Vec_7, zeta2Vec_8]; ring
  · simp only [zeta2Vec_1, zeta2Vec_14, zeta2Vec_15, zeta2Vec_18]; ring
  · simp only [zeta2Vec_2, zeta2Vec_13, zeta2Vec_17, zeta2Vec_20]; ring
  · simp only [zeta2Vec_3, zeta2Vec_5, zeta2Vec_16, zeta2Vec_23]; ring
  · simp only [zeta2Vec_4, zeta2Vec_19, zeta2Vec_21, zeta2Vec_22]; ring
  · simp only [zeta2Vec_3, zeta2Vec_5, zeta2Vec_16, zeta2Vec_23]; ring
  · simp only [zeta2Vec_0, zeta2Vec_6, zeta2Vec_7, zeta2Vec_8]; ring
  · simp only [zeta2Vec_0, zeta2Vec_6, zeta2Vec_7, zeta2Vec_8]; ring
  · simp only [zeta2Vec_0, zeta2Vec_6, zeta2Vec_7, zeta2Vec_8]; ring
  · simp only [zeta2Vec_9, zeta2Vec_10, zeta2Vec_11, zeta2Vec_12]; ring
  · simp only [zeta2Vec_9, zeta2Vec_10, zeta2Vec_11, zeta2Vec_12]; ring
  · simp only [zeta2Vec_9, zeta2Vec_10, zeta2Vec_11, zeta2Vec_12]; ring
  · simp only [zeta2Vec_9, zeta2Vec_10, zeta2Vec_11, zeta2Vec_12]; ring
  · simp only [zeta2Vec_2, zeta2Vec_13, zeta2Vec_17, zeta2Vec_20]; ring
  · simp only [zeta2Vec_1, zeta2Vec_14, zeta2Vec_15, zeta2Vec_18]; ring
  · simp only [zeta2Vec_1, zeta2Vec_14, zeta2Vec_15, zeta2Vec_18]; ring
  · simp only [zeta2Vec_3, zeta2Vec_5, zeta2Vec_16, zeta2Vec_23]; ring
  · simp only [zeta2Vec_2, zeta2Vec_13, zeta2Vec_17, zeta2Vec_20]; ring
  · simp only [zeta2Vec_1, zeta2Vec_14, zeta2Vec_15, zeta2Vec_18]; ring
  · simp only [zeta2Vec_4, zeta2Vec_19, zeta2Vec_21, zeta2Vec_22]; ring
  · simp only [zeta2Vec_2, zeta2Vec_13, zeta2Vec_17, zeta2Vec_20]; ring
  · simp only [zeta2Vec_4, zeta2Vec_19, zeta2Vec_21, zeta2Vec_22]; ring
  · simp only [zeta2Vec_4, zeta2Vec_19, zeta2Vec_21, zeta2Vec_22]; ring
  · simp only [zeta2Vec_3, zeta2Vec_5, zeta2Vec_16, zeta2Vec_23]; ring

private lemma even_tetrad_neg {a b c d m : ℤ}
    (ha : a % 2 = m) (hb : b % 2 = m) (hc : c % 2 = m) (hd : d % 2 = m) :
    (a - b - c - d) % 2 = 0 := by omega

private lemma even_tetrad_pos {a b c d m : ℤ}
    (ha : a % 2 = m) (hb : b % 2 = m) (hc : c % 2 = m) (hd : d % 2 = m) :
    (a + b + c - d) % 2 = 0 := by omega

private lemma zeta2Vec_even_of_parity {x : Fin 24 → ℤ} {m : Fin 2}
    (hm : ∀ i : Fin 24, x i % 2 = (m.val : ℤ)) (i : Fin 24) :
    zeta2Vec x i % 2 = 0 := by
  fin_cases i <;> simp only [zeta2Vec] <;>
    first | exact even_tetrad_neg (hm _) (hm _) (hm _) (hm _)
          | exact even_tetrad_pos (hm _) (hm _) (hm _) (hm _)

private lemma two_mul_zetaVec {x : Fin 24 → ℤ} (hx : x ∈ Leech24) (i : Fin 24) :
    2 * zetaVec x i = zeta2Vec x i := by
  rcases hx with ⟨m, hm, _, _⟩
  have hev := zeta2Vec_even_of_parity hm i
  dsimp only [zetaVec]; omega

private lemma tetrad4_neg_normSq (a b c d : ℤ) :
    (a - b - c - d) * (a - b - c - d) + (b - a - c - d) * (b - a - c - d) +
    (c - a - b - d) * (c - a - b - d) + (d - a - b - c) * (d - a - b - c) =
    4 * (a * a + b * b + c * c + d * d) := by ring

private lemma tetrad4_pos_normSq (a b c d : ℤ) :
    (b + c + d - a) * (b + c + d - a) + (a + c + d - b) * (a + c + d - b) +
    (a + b + d - c) * (a + b + d - c) + (a + b + c - d) * (a + b + c - d) =
    4 * (a * a + b * b + c * c + d * d) := by ring

private lemma normSq24_zeta2Vec (x : Fin 24 → ℤ) :
    normSq24 (zeta2Vec x) = 4 * normSq24 x := by
  simp only [normSq24, Fin.sum_univ_def]
  have hfr : List.finRange 24 =
      [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] := by
    decide +kernel
  rw [hfr]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
  have e0 : zeta2Vec x 0 = x 0 - x 6 - x 7 - x 8 := rfl
  have e1 : zeta2Vec x 1 = x 14 + x 15 + x 18 - x 1 := rfl
  have e2 : zeta2Vec x 2 = x 13 + x 17 + x 20 - x 2 := rfl
  have e3 : zeta2Vec x 3 = x 5 + x 16 + x 23 - x 3 := rfl
  have e4 : zeta2Vec x 4 = x 19 + x 21 + x 22 - x 4 := rfl
  have e5 : zeta2Vec x 5 = x 3 + x 16 + x 23 - x 5 := rfl
  have e6 : zeta2Vec x 6 = x 6 - x 0 - x 7 - x 8 := rfl
  have e7 : zeta2Vec x 7 = x 7 - x 0 - x 6 - x 8 := rfl
  have e8 : zeta2Vec x 8 = x 8 - x 0 - x 6 - x 7 := rfl
  have e9 : zeta2Vec x 9 = x 10 + x 11 + x 12 - x 9 := rfl
  have e10 : zeta2Vec x 10 = x 9 + x 11 + x 12 - x 10 := rfl
  have e11 : zeta2Vec x 11 = x 9 + x 10 + x 12 - x 11 := rfl
  have e12 : zeta2Vec x 12 = x 9 + x 10 + x 11 - x 12 := rfl
  have e13 : zeta2Vec x 13 = x 2 + x 17 + x 20 - x 13 := rfl
  have e14 : zeta2Vec x 14 = x 1 + x 15 + x 18 - x 14 := rfl
  have e15 : zeta2Vec x 15 = x 1 + x 14 + x 18 - x 15 := rfl
  have e16 : zeta2Vec x 16 = x 3 + x 5 + x 23 - x 16 := rfl
  have e17 : zeta2Vec x 17 = x 2 + x 13 + x 20 - x 17 := rfl
  have e18 : zeta2Vec x 18 = x 1 + x 14 + x 15 - x 18 := rfl
  have e19 : zeta2Vec x 19 = x 4 + x 21 + x 22 - x 19 := rfl
  have e20 : zeta2Vec x 20 = x 2 + x 13 + x 17 - x 20 := rfl
  have e21 : zeta2Vec x 21 = x 4 + x 19 + x 22 - x 21 := rfl
  have e22 : zeta2Vec x 22 = x 4 + x 19 + x 21 - x 22 := rfl
  have e23 : zeta2Vec x 23 = x 3 + x 5 + x 16 - x 23 := rfl
  rw [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11,
      e12, e13, e14, e15, e16, e17, e18, e19, e20, e21, e22, e23]
  have t0 := tetrad4_neg_normSq (x 0) (x 6) (x 7) (x 8)
  have t1 := tetrad4_pos_normSq (x 9) (x 10) (x 11) (x 12)
  have t2 := tetrad4_pos_normSq (x 1) (x 14) (x 15) (x 18)
  have t3 := tetrad4_pos_normSq (x 2) (x 13) (x 17) (x 20)
  have t4 := tetrad4_pos_normSq (x 4) (x 19) (x 21) (x 22)
  have t5 := tetrad4_pos_normSq (x 3) (x 5) (x 16) (x 23)
  linarith

/-- The 37 explicit `ℤ`-generators of `Leech24`: `w1`, `2 g24GenRow r` (`12`), `4 e_j - 4 e_0` (`23`), `8 e_0`. -/
def gen37Vec (k : Fin 37) (i : Fin 24) : ℤ :=
  if k.val = 0 then w1Vec i
  else if h1 : k.val ≤ 12 then
    if (g24RowW24 ⟨k.val - 1, by omega⟩).get i then 2 else 0
  else if k.val ≤ 35 then
    if i.val = k.val - 12 then 4 else if i = 0 then -4 else 0
  else e8Vec 0 i

/-- Fast boolean membership checker for `Leech24` using `g24RowW24` (zero `icosaAdj` calls!). -/
def checkInLeechBool (x : Fin 24 → ℤ) : Bool :=
  let m : ℤ := x 0 % 2
  (m == 0 || m == 1) &&
  (List.finRange 24).all (fun i => x i % 2 == m) &&
  (List.finRange 12).all (fun r =>
    let p := (List.finRange 24).foldl (fun acc j =>
      if (g24RowW24 r).get j && (((x j - m) / 2) % 2 != 0) then !acc else acc) false
    !p) &&
  (((List.finRange 24).map x).sum % 8 == 4 * m)

private def b2zCo0 (b : Bool) : ZMod 2 := if b then 1 else 0

private lemma foldl_parity_zmod2_co0 (l : List (Fin 24)) (f : Fin 24 → ZMod 2) (init : Bool) :
    b2zCo0 (l.foldl (fun acc j => if f j == (1 : ZMod 2) then !acc else acc) init) =
    b2zCo0 init + (l.map f).sum := by
  induction l generalizing init with
  | nil => simp
  | cons a as ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    rw [ih]
    generalize f a = v
    generalize (as.map f).sum = s
    cases init <;> (revert v s; decide +kernel)

private lemma inLeech24_of_checkBool (x : Fin 24 → ℤ) (h : checkInLeechBool x = true) :
    x ∈ Leech24 := by
  unfold checkInLeechBool at h
  dsimp only at h
  rcases Bool.and_eq_true _ _ |>.mp h with ⟨h123, hsum⟩
  rcases Bool.and_eq_true _ _ |>.mp h123 with ⟨h12, hpar⟩
  rcases Bool.and_eq_true _ _ |>.mp h12 with ⟨hm01, hallm⟩
  have hm_lt : (x 0 % 2).toNat < 2 := by
    rcases Bool.or_eq_true _ _ |>.mp hm01 with h0 | h1
    · have := beq_iff_eq.mp h0; omega
    · have := beq_iff_eq.mp h1; omega
  let m : Fin 2 := ⟨(x 0 % 2).toNat, hm_lt⟩
  have hm_eq : (m.val : ℤ) = x 0 % 2 := by
    dsimp [m]
    rcases Bool.or_eq_true _ _ |>.mp hm01 with h0 | h1
    · have := beq_iff_eq.mp h0; omega
    · have := beq_iff_eq.mp h1; omega
  refine ⟨m, ?_, ?_, ?_⟩
  · intro i
    have hi := beq_iff_eq.mp (List.all_eq_true.mp hallm i (List.mem_finRange i))
    rw [hm_eq]; exact hi
  · intro r
    have hr0 := List.all_eq_true.mp hpar r (List.mem_finRange r)
    have hr : (List.finRange 24).foldl (fun acc j =>
        if (g24RowW24 r).get j && (((x j - x 0 % 2) / 2) % 2 != 0) then !acc else acc) false = false := by
      cases hv : (List.finRange 24).foldl (fun acc j =>
          if (g24RowW24 r).get j && (((x j - x 0 % 2) / 2) % 2 != 0) then !acc else acc) false
      · rfl
      · rw [hv] at hr0; exact absurd hr0 (by decide)
    have hp := foldl_parity_zmod2_co0 (List.finRange 24)
      (fun j => g24GenRow r j * (((x j - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) false
    have hpred : ∀ j : Fin 24,
        (g24GenRow r j * (((x j - (m.val : ℤ)) / 2 : ℤ) : ZMod 2) == (1 : ZMod 2)) =
        ((g24RowW24 r).get j && (((x j - x 0 % 2) / 2) % 2 != 0)) := by
      intro j
      rw [g24RowW24_get r j, hm_eq]
      have hz2 : ∀ a : ℤ, (((a : ZMod 2) == (1 : ZMod 2)) = (a % 2 != 0)) := fun a => by
        have h2 : a = 2 * (a / 2) + a % 2 := (Int.mul_ediv_add_emod a 2).symm
        have h2z : (2 : ZMod 2) = 0 := by decide
        rcases (by omega : a % 2 = 0 ∨ a % 2 = 1) with h0 | h1
        · have : (a : ZMod 2) = 0 := by rw [h2, h0]; simp [h2z]
          rw [this, h0]; decide
        · have : (a : ZMod 2) = 1 := by rw [h2, h1]; simp [h2z]
          rw [this, h1]; decide
      generalize g24GenRow r j = g
      generalize ((x j - x 0 % 2) / 2) = a
      have ha := hz2 a
      generalize (a : ZMod 2) = az at ha ⊢
      by_cases hmod : a % 2 = 0
      · simp only [hmod, bne_self_eq_false, Bool.and_false] at ha ⊢
        have haz : az = 0 := by revert az ha; decide +kernel
        rw [haz, mul_zero]; decide
      · have hmod1 : (a % 2 != 0) = true := by simp [hmod]
        simp only [hmod1, Bool.and_true] at ha ⊢
        have haz : az = 1 := by revert az ha; decide +kernel
        rw [haz, mul_one]; revert g; decide +kernel
    simp only [hpred] at hp
    rw [hr] at hp
    change (0 : ZMod 2) = 0 + _ at hp
    rw [zero_add] at hp
    rw [Fin.sum_univ_def]
    exact hp.symm
  · have hs := beq_iff_eq.mp hsum
    rw [Fin.sum_univ_def, hm_eq]; exact hs

private lemma zeta_gen37_check :
    ∀ k : Fin 37, checkInLeechBool (zetaVec (gen37Vec k)) = true := by
  decide +kernel

private lemma gen37_parity_even :
    ∀ k : Fin 37, ∀ i : Fin 24, zeta2Vec (gen37Vec k) i % 2 = 0 := by
  decide +kernel

private lemma g24GenRow_mem (r : Fin 12) : InG24 (g24GenRow r) := by
  have heq : g24GenRow r = g24Encode (fun k => if k = r then 1 else 0) := by
    funext j; simp [g24Encode]
  rw [heq]; exact g24Encode_mem _

private lemma g24GenRow_wt_dvd4 : ∀ r : Fin 12, 4 ∣ hammingWeight (g24GenRow r) := fun r =>
  g24_four_dvd_wt (g24GenRow_mem r)

private lemma finRange37_split :
    List.finRange 37 =
      [⟨0, by decide⟩] ++
      ((List.finRange 12).map fun r : Fin 12 => ⟨r.val + 1, by omega⟩) ++
      ((List.finRange 23).map fun j : Fin 23 => ⟨j.val + 13, by omega⟩) ++
      [⟨36, by decide⟩] := by
  decide +kernel

private lemma zetaVec_mem_leech (x : Fin 24 → ℤ) (hx : x ∈ Leech24) :
    zetaVec x ∈ Leech24 := by
  -- Express x = ∑_{k : Fin 37} coeff k • gen37Vec k, then apply linearity of zeta2Vec!
  rcases leech24_decomp hx with ⟨m, c, q, hc, hpt, hqm⟩
  let u : Fin 12 → ZMod 2 := g24Decode c
  have hcu : c = g24Encode u := g24_eq_encode_of_inG24 hc
  let row2 : Fin 12 → Fin 24 → ℤ := fun r i => if (g24RowW24 r).get i then 2 else 0
  have hrow2_eq : ∀ r i, row2 r i = 2 * ((g24GenRow r i).val : ℤ) := by
    intro r i; dsimp only [row2]; rw [g24RowW24_get]
    generalize g24GenRow r i = v; revert v; decide +kernel
  -- Define t i = (2 c_i - ∑_r u_r * row2 r i) / 4
  let diff : Fin 24 → ℤ := fun i =>
    2 * ((c i).val : ℤ) - ∑ r : Fin 12, ((u r).val : ℤ) * row2 r i
  have hdiff4 : ∀ i : Fin 24, 4 ∣ diff i := by
    intro i
    have hhalf : diff i = 2 * (((c i).val : ℤ) - ∑ r : Fin 12, ((u r).val : ℤ) * ((g24GenRow r i).val : ℤ)) := by
      dsimp only [diff]
      have hs : ∑ r : Fin 12, ((u r).val : ℤ) * row2 r i =
          2 * ∑ r : Fin 12, ((u r).val : ℤ) * ((g24GenRow r i).val : ℤ) := by
        rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro r _; rw [hrow2_eq]; ring
      rw [hs]; ring
    have hcast : (((((c i).val : ℤ) - ∑ r : Fin 12, ((u r).val : ℤ) * ((g24GenRow r i).val : ℤ)) : ℤ) : ZMod 2) = 0 := by
      rw [Int.cast_sub, Int.cast_sum]
      have h1 : (((c i).val : ℤ) : ZMod 2) = c i := by generalize c i = v; revert v; decide +kernel
      have h2 : ∀ r : Fin 12, ((((u r).val : ℤ) * ((g24GenRow r i).val : ℤ) : ℤ) : ZMod 2) = u r * g24GenRow r i := by
        intro r; rw [Int.cast_mul]
        have ha : (((u r).val : ℤ) : ZMod 2) = u r := by generalize u r = v; revert v; decide +kernel
        have hb : (((g24GenRow r i).val : ℤ) : ZMod 2) = g24GenRow r i := by
          generalize g24GenRow r i = v; revert v; decide +kernel
        rw [ha, hb]
      rw [h1, Finset.sum_congr rfl (fun r _ => h2 r)]
      have hci : c i = ∑ r : Fin 12, u r * g24GenRow r i := congrFun hcu i
      rw [hci, sub_self]
    have hmod2 : (((c i).val : ℤ) - ∑ r : Fin 12, ((u r).val : ℤ) * ((g24GenRow r i).val : ℤ)) % 2 = 0 := by
      have hval : ∀ a : ℤ, ((a : ZMod 2).val : ℤ) = a % 2 := fun a => by
        have h2 : a = 2 * (a / 2) + a % 2 := (Int.mul_ediv_add_emod a 2).symm
        have h2z : (2 : ZMod 2) = 0 := by decide
        rcases (by omega : a % 2 = 0 ∨ a % 2 = 1) with h0 | h1
        · have : (a : ZMod 2) = 0 := by rw [h2, h0]; simp [h2z]
          rw [this, h0]; rfl
        · have : (a : ZMod 2) = 1 := by rw [h2, h1]; simp [h2z]
          rw [this, h1]; rfl
      rw [← hval, hcast]; rfl
    rcases Int.dvd_of_emod_eq_zero hmod2 with ⟨k, hk⟩
    rw [hhalf, hk]; exact ⟨k, by ring⟩
  let t : Fin 24 → ℤ := fun i => diff i / 4
  have ht4 : ∀ i : Fin 24, 4 * t i = diff i := fun i => by
    rcases hdiff4 i with ⟨k, hk⟩; dsimp only [t]; omega
  -- Show 2 ∣ ∑ t i (since 4 ∣ wt(c) and 4 ∣ wt(row r))
  have ht_sum_even : (∑ i : Fin 24, t i) % 2 = 0 := by
    have h4sum : 4 * ∑ i : Fin 24, t i = ∑ i : Fin 24, diff i := by
      rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; exact ht4 i
    have hdiff_sum : ∑ i : Fin 24, diff i =
        2 * (hammingWeight c : ℤ) - ∑ r : Fin 12, ((u r).val : ℤ) * (2 * (hammingWeight (g24GenRow r) : ℤ)) := by
      dsimp only [diff]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hcwt : ∑ i : Fin 24, ((c i).val : ℤ) = (hammingWeight c : ℤ) := by
        rw [hammingWeight, Finset.card_filter]; push_cast
        apply Finset.sum_congr rfl; intro i _; generalize c i = v; revert v; decide +kernel
      rw [hcwt]
      apply congrArg (2 * (hammingWeight c : ℤ) - ·)
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro r _
      rw [← Finset.mul_sum]
      apply congrArg (((u r).val : ℤ) * ·)
      have hrwt : ∑ i : Fin 24, row2 r i = 2 * (hammingWeight (g24GenRow r) : ℤ) := by
        rw [hammingWeight, Finset.card_filter]; push_cast; rw [Finset.mul_sum]
        apply Finset.sum_congr rfl; intro i _
        rw [hrow2_eq]; generalize g24GenRow r i = v; revert v; decide +kernel
      exact hrwt
    have hdiv8 : (8 : ℤ) ∣ ∑ i : Fin 24, diff i := by
      rw [hdiff_sum]
      apply dvd_sub
      · rcases g24_four_dvd_wt hc with ⟨w, hw⟩
        exact ⟨(w : ℤ), by rw [hw]; push_cast; ring⟩
      · apply Finset.dvd_sum; intro r _
        rcases g24GenRow_wt_dvd4 r with ⟨w, hw⟩
        exact ⟨((u r).val : ℤ) * (w : ℤ), by rw [hw]; push_cast; ring⟩
    rcases hdiv8 with ⟨k8, hk8⟩
    omega
  let s : Fin 24 → ℤ := fun i => q i + (if i = 0 then (m.val : ℤ) else 0) + t i
  have hs_even : (∑ i : Fin 24, s i) % 2 = 0 := by
    have hsum : ∑ i : Fin 24, s i = (∑ i : Fin 24, q i) + (m.val : ℤ) + (∑ i : Fin 24, t i) := by
      simp only [s, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [hsum]; omega
  let K : ℤ := (∑ i : Fin 24, s i) / 2
  have hK : 2 * K = ∑ i : Fin 24, s i := by dsimp only [K]; omega
  let coeff : Fin 37 → ℤ := fun k =>
    if k.val = 0 then (m.val : ℤ)
    else if h1 : k.val ≤ 12 then ((u ⟨k.val - 1, by omega⟩).val : ℤ)
    else if h2 : k.val ≤ 35 then s ⟨k.val - 12, by omega⟩
    else K
  have hdecomp : ∀ i : Fin 24, x i = ∑ k : Fin 37, coeff k * gen37Vec k i := by
    intro i
    -- Split Fin 37 into {0}, {1..12}, {13..35}, {36}
    have hsum37 : ∑ k : Fin 37, coeff k * gen37Vec k i =
        (m.val : ℤ) * w1Vec i +
        (∑ r : Fin 12, ((u r).val : ℤ) * row2 r i) +
        (∑ j : Fin 23, s ⟨j.val + 1, by omega⟩ * (if i.val = j.val + 1 then (4 : ℤ) else if i = 0 then -4 else 0)) +
        K * e8Vec 0 i := by
      have hsplit : ∀ f : Fin 37 → ℤ,
          ∑ k : Fin 37, f k = f 0 + (∑ r : Fin 12, f ⟨r.val + 1, by omega⟩) +
            (∑ j : Fin 23, f ⟨j.val + 13, by omega⟩) + f ⟨36, by decide⟩ := by
        intro f
        simp only [Fin.sum_univ_def]
        rw [finRange37_split]
        simp only [List.map_append, List.map_cons, List.map_nil, List.map_map,
          List.sum_append, List.sum_cons, List.sum_nil, add_zero]
        rfl
      rw [hsplit]
      have ht0 : coeff 0 * gen37Vec 0 i = (m.val : ℤ) * w1Vec i := by simp [coeff, gen37Vec]
      have ht1 : ∀ r : Fin 12,
          coeff ⟨r.val + 1, by omega⟩ * gen37Vec ⟨r.val + 1, by omega⟩ i =
            ((u r).val : ℤ) * row2 r i := by
        intro r
        have hlt := r.isLt
        have hne0 : ¬ (r.val + 1 = 0) := by omega
        have hle12 : r.val + 1 ≤ 12 := by omega
        simp only [coeff, gen37Vec, hne0, ↓reduceIte, hle12, ↓reduceDIte, Nat.add_sub_cancel, Fin.eta, row2]
      have ht2 : ∀ j : Fin 23,
          coeff ⟨j.val + 13, by omega⟩ * gen37Vec ⟨j.val + 13, by omega⟩ i =
            s ⟨j.val + 1, by omega⟩ * (if i.val = j.val + 1 then (4 : ℤ) else if i = 0 then -4 else 0) := by
        intro j
        have hlt := j.isLt
        have hne0 : ¬ (j.val + 13 = 0) := by omega
        have hgt12 : ¬ (j.val + 13 ≤ 12) := by omega
        have hle35 : j.val + 13 ≤ 35 := by omega
        have hsub : j.val + 13 - 12 = j.val + 1 := by omega
        simp only [coeff, gen37Vec, hne0, ↓reduceIte, hgt12, ↓reduceDIte, hle35, hsub]
      have ht3 : coeff ⟨36, by decide⟩ * gen37Vec ⟨36, by decide⟩ i = K * e8Vec 0 i := by
        simp [coeff, gen37Vec]
      rw [ht0, ht3, Finset.sum_congr rfl (fun r _ => ht1 r), Finset.sum_congr rfl (fun j _ => ht2 j)]
    rw [hsum37]
    -- Compute the `Fin 23` sum at coordinate `i`!
    have h4s : (∑ j : Fin 23, s ⟨j.val + 1, by omega⟩ *
        (if i.val = j.val + 1 then (4 : ℤ) else if i = 0 then -4 else 0)) + K * e8Vec 0 i = 4 * s i := by
      by_cases hi0 : i = 0
      · subst hi0
        have hterm : ∀ j : Fin 23,
            s ⟨j.val + 1, by omega⟩ * (if (0 : Fin 24).val = j.val + 1 then (4 : ℤ) else if (0 : Fin 24) = 0 then -4 else 0) =
              -4 * s ⟨j.val + 1, by omega⟩ := by
          intro j; simp; ring
        rw [Finset.sum_congr rfl (fun j _ => hterm j), ← Finset.mul_sum]
        have hs_split : ∑ k : Fin 24, s k = s 0 + ∑ j : Fin 23, s ⟨j.val + 1, by omega⟩ := by
          rw [Fin.sum_univ_succ]; rfl
        simp only [e8Vec, ↓reduceIte]
        linarith [hK, hs_split]
      · have hipos : 0 < i.val := Nat.pos_of_ne_zero (fun h => hi0 (Fin.ext h))
        let j0 : Fin 23 := ⟨i.val - 1, by have := i.isLt; omega⟩
        have hterm : ∀ j : Fin 23,
            s ⟨j.val + 1, by omega⟩ * (if i.val = j.val + 1 then (4 : ℤ) else if i = 0 then -4 else 0) =
              if j = j0 then 4 * s i else 0 := by
          intro j
          by_cases hjj : j = j0
          · subst hjj
            have heq : i.val = j0.val + 1 := by dsimp [j0]; omega
            have hfin : (⟨j0.val + 1, by omega⟩ : Fin 24) = i := Fin.ext heq.symm
            simp only [↓reduceIte, heq, hfin]; ring
          · have hne : i.val ≠ j.val + 1 := by
              intro heq; apply hjj; apply Fin.ext; dsimp [j0]; omega
            simp [hjj, hne, hi0]
        rw [Finset.sum_congr rfl (fun j _ => hterm j), Finset.sum_ite_eq',
            ite_eq_left_iff.mpr (fun h => absurd (Finset.mem_univ j0) h)]
        simp [e8Vec, hi0]
    have hx_pt := hpt i
    have hdiff_i := ht4 i
    dsimp only [diff, s, w1Vec] at hdiff_i h4s ⊢
    by_cases hi0 : i = 0
    · subst hi0; simp only [↓reduceIte] at h4s ⊢; linarith
    · simp only [hi0, ↓reduceIte, add_zero] at h4s ⊢; linarith
  -- Now zetaVec x = ∑ k, coeff k • zetaVec (gen37Vec k) ∈ Leech24!
  let zGen : Fin 37 → Leech24 := fun k =>
    ⟨zetaVec (gen37Vec k), inLeech24_of_checkBool _ (zeta_gen37_check k)⟩
  have heq_vec : zetaVec x = (∑ k : Fin 37, coeff k • zGen k).1 := by
    funext i
    have h2lhs := two_mul_zetaVec hx i
    let eval_i : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) i).comp Leech24.subtype
    have hrhs_val : (∑ k : Fin 37, coeff k • zGen k).1 i = ∑ k : Fin 37, coeff k * zetaVec (gen37Vec k) i := by
      change eval_i (∑ k : Fin 37, coeff k • zGen k) = _
      rw [map_sum]; apply Finset.sum_congr rfl; intro k _
      change (coeff k • zGen k).1 i = _; simp [zGen]
    have h2rhs : 2 * (∑ k : Fin 37, coeff k * zetaVec (gen37Vec k) i) =
        ∑ k : Fin 37, coeff k * zeta2Vec (gen37Vec k) i := by
      rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro k _
      have hev := gen37_parity_even k i
      have h2k : 2 * (zeta2Vec (gen37Vec k) i / 2) = zeta2Vec (gen37Vec k) i := by omega
      calc 2 * (coeff k * zetaVec (gen37Vec k) i)
          = coeff k * (2 * (zeta2Vec (gen37Vec k) i / 2)) := by dsimp only [zetaVec]; ring
        _ = coeff k * zeta2Vec (gen37Vec k) i := by rw [h2k]
    have hlin : zeta2Vec x i = ∑ k : Fin 37, coeff k * zeta2Vec (gen37Vec k) i := by
      have hx_fun : x = fun j => ∑ k : Fin 37, coeff k * gen37Vec k j := funext hdecomp
      rw [hx_fun]
      fin_cases i <;>
        (dsimp only [zeta2Vec]
         simp only [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
         apply Finset.sum_congr rfl; intro k _; ring)
    rw [hrhs_val]; omega
  rw [heq_vec]; exact (∑ k : Fin 37, coeff k • zGen k).2

/-- Conway's involution `ζ : LeechAut` (`ζ² = 1`). -/
def zetaAut : LeechAut where
  toAddEquiv :=
    { toFun := fun x => ⟨zetaVec x.1, zetaVec_mem_leech x.1 x.2⟩
      invFun := fun x => ⟨zetaVec x.1, zetaVec_mem_leech x.1 x.2⟩
      left_inv := fun x => by
        apply Subtype.ext; funext i
        change zetaVec (zetaVec x.1) i = x.1 i
        have h1 := two_mul_zetaVec (zetaVec_mem_leech x.1 x.2) i
        have h2 : zeta2Vec (zetaVec x.1) i * 2 = zeta2Vec (zeta2Vec x.1) i := by
          have hfun : (fun j => 2 * zetaVec x.1 j) = zeta2Vec x.1 := funext (two_mul_zetaVec x.2)
          rw [← hfun, zeta2Vec_smul]; ring
        have h3 := zeta2Vec_invol x.1 i
        omega
      right_inv := fun x => by
        apply Subtype.ext; funext i
        change zetaVec (zetaVec x.1) i = x.1 i
        have h1 := two_mul_zetaVec (zetaVec_mem_leech x.1 x.2) i
        have h2 : zeta2Vec (zetaVec x.1) i * 2 = zeta2Vec (zeta2Vec x.1) i := by
          have hfun : (fun j => 2 * zetaVec x.1 j) = zeta2Vec x.1 := funext (two_mul_zetaVec x.2)
          rw [← hfun, zeta2Vec_smul]; ring
        have h3 := zeta2Vec_invol x.1 i
        omega
      map_add' := fun x y => by
        apply Subtype.ext; funext i
        have h1 := two_mul_zetaVec (Leech24.add_mem x.2 y.2) i
        have h2 := two_mul_zetaVec x.2 i
        have h3 := two_mul_zetaVec y.2 i
        have h4 := zeta2Vec_add x.1 y.1 i
        change zetaVec (x.1 + y.1) i = zetaVec x.1 i + zetaVec y.1 i
        omega }
  map_normSq := fun x => by
    have h4 : 4 * normSq24 (zetaVec x.1) = normSq24 (zeta2Vec x.1) := by
      rw [normSq24, normSq24, Finset.mul_sum]
      apply Finset.sum_congr rfl; intro i _
      have h2 := two_mul_zetaVec x.2 i
      rw [← h2]; ring
    have hnorm := normSq24_zeta2Vec x.1
    change normSq24 (zetaVec x.1) = normSq24 x.1
    omega

/-! ### Part 3: The 6 Explicit Cross Words `w0..w5 : LeechAut` & Exact Shape Counts -/

private def arrP_rot : Array Nat :=
  #[0, 2, 3, 4, 5, 1, 7, 8, 9, 10, 6, 11, 12, 14, 15, 16, 17, 13, 19, 20, 21, 22, 18, 23]

private def arrP_01 : Array Nat :=
  #[1, 0, 2, 3, 4, 5, 6, 7, 10, 21, 8, 23, 13, 12, 17, 16, 15, 14, 19, 18, 20, 9, 22, 11]

private lemma arrP_rot_ok : checkArrG24AutBool arrP_rot = true := by decide +kernel
private lemma arrP_01_ok : checkArrG24AutBool arrP_01 = true := by decide +kernel

private def permFromArr (arr : Array Nat)
    (hl : ∀ i : Fin 24, g24ArrInvFn arr (g24ArrPermFn arr i) = i)
    (hr : ∀ j : Fin 24, g24ArrPermFn arr (g24ArrInvFn arr j) = j) : Equiv.Perm (Fin 24) :=
  ⟨g24ArrPermFn arr, g24ArrInvFn arr, hl, hr⟩

private lemma mkG24AutExact (arr : Array Nat) (hok : checkArrG24AutBool arr = true) :
    ∃ (σ : G24Aut), (∀ i : Fin 24, σ.1 i = g24ArrPermFn arr i) ∧
      (∀ j : Fin 24, σ.1.symm j = g24ArrInvFn arr j) := by
  obtain ⟨σ, hσ⟩ := mkG24AutOfBool arr hok
  have hbij : ∀ i : Fin 24, g24ArrPermFn arr (g24ArrInvFn arr i) = i := by
    unfold checkArrG24AutBool at hok; dsimp only at hok
    have h1 := (Bool.and_eq_true _ _ |>.mp hok).1
    intro i; exact beq_iff_eq.mp (Bool.and_eq_true _ _ |>.mp (List.all_eq_true.mp h1 i (List.mem_finRange i))).2
  refine ⟨σ, hσ, fun j => ?_⟩
  apply σ.1.injective
  rw [Equiv.apply_symm_apply, hσ, hbij]

private noncomputable def g24P_rot : G24Aut := (mkG24AutExact arrP_rot arrP_rot_ok).choose
private noncomputable def g24P_01 : G24Aut := (mkG24AutExact arrP_01 arrP_01_ok).choose

private lemma g24P_rot_symm (j : Fin 24) : g24P_rot.1.symm j = g24ArrInvFn arrP_rot j :=
  (mkG24AutExact arrP_rot arrP_rot_ok).choose_spec.2 j

private lemma g24P_01_symm (j : Fin 24) : g24P_01.1.symm j = g24ArrInvFn arrP_01 j :=
  (mkG24AutExact arrP_01 arrP_01_ok).choose_spec.2 j

private noncomputable def autP_rot : LeechAut := monAut ⟨0, inG24_zero⟩ g24P_rot
private noncomputable def autP_01 : LeechAut := monAut ⟨0, inG24_zero⟩ g24P_01
private def autS_row0 : LeechAut := monAut ⟨g24GenRow 0, g24GenRow_mem 0⟩ 1

private noncomputable def wordAut (k : Fin 6) : LeechAut :=
  match k.val with
  | 0 => 1
  | 1 => zetaAut
  | 2 => zetaAut * autP_rot * zetaAut
  | 3 => zetaAut * autP_01 * zetaAut
  | 4 => zetaAut * autP_01 * zetaAut * autP_rot * zetaAut
  | _ => zetaAut * autS_row0 * autP_01 * zetaAut * autP_01 * zetaAut * autP_rot * zetaAut

-- Flat 24-integer vector `V24` to avoid exponential call-by-name expansion in nested `zetaVec`!
private structure V24 where
  x0 : ℤ
  x1 : ℤ
  x2 : ℤ
  x3 : ℤ
  x4 : ℤ
  x5 : ℤ
  x6 : ℤ
  x7 : ℤ
  x8 : ℤ
  x9 : ℤ
  x10 : ℤ
  x11 : ℤ
  x12 : ℤ
  x13 : ℤ
  x14 : ℤ
  x15 : ℤ
  x16 : ℤ
  x17 : ℤ
  x18 : ℤ
  x19 : ℤ
  x20 : ℤ
  x21 : ℤ
  x22 : ℤ
  x23 : ℤ

private def V24.get (v : V24) (j : Fin 24) : ℤ :=
  match j.val with
  | 0 => v.x0 | 1 => v.x1 | 2 => v.x2 | 3 => v.x3 | 4 => v.x4 | 5 => v.x5
  | 6 => v.x6 | 7 => v.x7 | 8 => v.x8 | 9 => v.x9 | 10 => v.x10 | 11 => v.x11
  | 12 => v.x12 | 13 => v.x13 | 14 => v.x14 | 15 => v.x15 | 16 => v.x16 | 17 => v.x17
  | 18 => v.x18 | 19 => v.x19 | 20 => v.x20 | 21 => v.x21 | 22 => v.x22 | _ => v.x23

private def V24.ofFn (f : Fin 24 → ℤ) : V24 :=
  ⟨f 0, f 1, f 2, f 3, f 4, f 5, f 6, f 7, f 8, f 9, f 10, f 11,
   f 12, f 13, f 14, f 15, f 16, f 17, f 18, f 19, f 20, f 21, f 22, f 23⟩

private def permV24_rot (v : V24) : V24 :=
  ⟨v.x0, v.x5, v.x1, v.x2, v.x3, v.x4, v.x10, v.x6, v.x7, v.x8, v.x9, v.x11,
   v.x12, v.x17, v.x13, v.x14, v.x15, v.x16, v.x22, v.x18, v.x19, v.x20, v.x21, v.x23⟩

private def permV24_01 (v : V24) : V24 :=
  ⟨v.x1, v.x0, v.x2, v.x3, v.x4, v.x5, v.x6, v.x7, v.x10, v.x21, v.x8, v.x23,
   v.x13, v.x12, v.x17, v.x16, v.x15, v.x14, v.x19, v.x18, v.x20, v.x9, v.x22, v.x11⟩

private def signRow0V24 (v : V24) : V24 :=
  ⟨-v.x0, v.x1, v.x2, v.x3, v.x4, v.x5, v.x6, v.x7, v.x8, v.x9, v.x10, v.x11,
   -v.x12, v.x13, v.x14, v.x15, v.x16, v.x17, -v.x18, -v.x19, -v.x20, -v.x21, -v.x22, -v.x23⟩

private def zetaV24 (v : V24) : V24 :=
  ⟨(v.x0 - v.x6 - v.x7 - v.x8) / 2,
   (v.x14 + v.x15 + v.x18 - v.x1) / 2,
   (v.x13 + v.x17 + v.x20 - v.x2) / 2,
   (v.x5 + v.x16 + v.x23 - v.x3) / 2,
   (v.x19 + v.x21 + v.x22 - v.x4) / 2,
   (v.x3 + v.x16 + v.x23 - v.x5) / 2,
   (v.x6 - v.x0 - v.x7 - v.x8) / 2,
   (v.x7 - v.x0 - v.x6 - v.x8) / 2,
   (v.x8 - v.x0 - v.x6 - v.x7) / 2,
   (v.x10 + v.x11 + v.x12 - v.x9) / 2,
   (v.x9 + v.x11 + v.x12 - v.x10) / 2,
   (v.x9 + v.x10 + v.x12 - v.x11) / 2,
   (v.x9 + v.x10 + v.x11 - v.x12) / 2,
   (v.x2 + v.x17 + v.x20 - v.x13) / 2,
   (v.x1 + v.x15 + v.x18 - v.x14) / 2,
   (v.x1 + v.x14 + v.x18 - v.x15) / 2,
   (v.x3 + v.x5 + v.x23 - v.x16) / 2,
   (v.x2 + v.x13 + v.x20 - v.x17) / 2,
   (v.x1 + v.x14 + v.x15 - v.x18) / 2,
   (v.x4 + v.x21 + v.x22 - v.x19) / 2,
   (v.x2 + v.x13 + v.x17 - v.x20) / 2,
   (v.x4 + v.x19 + v.x22 - v.x21) / 2,
   (v.x4 + v.x19 + v.x21 - v.x22) / 2,
   (v.x3 + v.x5 + v.x16 - v.x23) / 2⟩

private def evalWordV24 (k : Fin 6) (v : V24) : V24 :=
  match k.val with
  | 0 => v
  | 1 => zetaV24 v
  | 2 => zetaV24 (permV24_rot (zetaV24 v))
  | 3 => zetaV24 (permV24_01 (zetaV24 v))
  | 4 => zetaV24 (permV24_01 (zetaV24 (permV24_rot (zetaV24 v))))
  | _ => zetaV24 (signRow0V24 (permV24_01 (zetaV24 (permV24_01 (zetaV24 (permV24_rot (zetaV24 v)))))))

private def evalWord (k : Fin 6) (v : Fin 24 → ℤ) : Fin 24 → ℤ :=
  (evalWordV24 k (V24.ofFn v)).get

private lemma V24.ofFn_get (v : Fin 24 → ℤ) (j : Fin 24) : (V24.ofFn v).get j = v j := by
  fin_cases j <;> rfl

private lemma zetaV24_get (v : V24) (j : Fin 24) :
    (zetaV24 v).get j = zetaVec v.get j := by
  fin_cases j <;> rfl

private lemma permV24_rot_get (v : V24) (j : Fin 24) :
    (permV24_rot v).get j = v.get (g24ArrInvFn arrP_rot j) := by
  fin_cases j <;> rfl

private lemma permV24_01_get (v : V24) (j : Fin 24) :
    (permV24_01 v).get j = v.get (g24ArrInvFn arrP_01 j) := by
  fin_cases j <;> rfl

private lemma signRow0V24_get (v : V24) (j : Fin 24) :
    (signRow0V24 v).get j = if (g24RowW24 0).get j then -v.get j else v.get j := by
  fin_cases j <;> simp [signRow0V24, V24.get, g24RowW24, W24.get]

private lemma autP_rot_apply_V24 (x : Leech24) (v : V24) (hv : x.1 = v.get) :
    (autP_rot.toAddEquiv x).1 = (permV24_rot v).get := by
  funext j
  change (if (0 : ZMod 2) = 0 then (1 : ℤ) else -1) * x.1 (g24P_rot.1.symm j) = (permV24_rot v).get j
  rw [g24P_rot_symm, hv, permV24_rot_get]; simp

private lemma autP_01_apply_V24 (x : Leech24) (v : V24) (hv : x.1 = v.get) :
    (autP_01.toAddEquiv x).1 = (permV24_01 v).get := by
  funext j
  change (if (0 : ZMod 2) = 0 then (1 : ℤ) else -1) * x.1 (g24P_01.1.symm j) = (permV24_01 v).get j
  rw [g24P_01_symm, hv, permV24_01_get]; simp

private lemma autS_row0_apply_V24 (x : Leech24) (v : V24) (hv : x.1 = v.get) :
    (autS_row0.toAddEquiv x).1 = (signRow0V24 v).get := by
  funext j
  change (if g24GenRow 0 j = 0 then (1 : ℤ) else -1) * x.1 j = (signRow0V24 v).get j
  rw [hv, signRow0V24_get, g24RowW24_get 0 j]
  have hsgn : ∀ c : ZMod 2, (if c = 0 then (1 : ℤ) else -1) = if decide (c = 1) = true then -1 else 1 := by
    decide +kernel
  rw [hsgn (g24GenRow 0 j)]
  split_ifs <;> ring

private lemma zetaAut_apply_V24 (x : Leech24) (v : V24) (hv : x.1 = v.get) :
    (zetaAut.toAddEquiv x).1 = (zetaV24 v).get := by
  funext j; change zetaVec x.1 j = (zetaV24 v).get j; rw [hv, zetaV24_get]

private lemma wordAut_apply (k : Fin 6) (x : Leech24) :
    ((wordAut k).toAddEquiv x).1 = evalWord k x.1 := by
  have h0 : x.1 = (V24.ofFn x.1).get := funext fun j => (V24.ofFn_get x.1 j).symm
  fin_cases k
  · exact h0
  · exact zetaAut_apply_V24 x _ h0
  · exact zetaAut_apply_V24 _ _ (autP_rot_apply_V24 _ _ (zetaAut_apply_V24 x _ h0))
  · exact zetaAut_apply_V24 _ _ (autP_01_apply_V24 _ _ (zetaAut_apply_V24 x _ h0))
  · exact zetaAut_apply_V24 _ _ (autP_01_apply_V24 _ _ (zetaAut_apply_V24 _ _
      (autP_rot_apply_V24 _ _ (zetaAut_apply_V24 x _ h0))))
  · exact zetaAut_apply_V24 _ _ (autS_row0_apply_V24 _ _ (autP_01_apply_V24 _ _
      (zetaAut_apply_V24 _ _ (autP_01_apply_V24 _ _ (zetaAut_apply_V24 _ _
      (autP_rot_apply_V24 _ _ (zetaAut_apply_V24 x _ h0)))))))

/-- Fast integer shape check directly on flat `V24` (ZERO lambda re-evaluation!). -/
private def absCountV24 (a : ℤ) (v : V24) : ℕ :=
  let c (x : ℤ) : ℕ := if |x| = a then 1 else 0
  c v.x0 + c v.x1 + c v.x2 + c v.x3 + c v.x4 + c v.x5 +
  c v.x6 + c v.x7 + c v.x8 + c v.x9 + c v.x10 + c v.x11 +
  c v.x12 + c v.x13 + c v.x14 + c v.x15 + c v.x16 + c v.x17 +
  c v.x18 + c v.x19 + c v.x20 + c v.x21 + c v.x22 + c v.x23

private lemma absCountV24_eq (a : ℤ) (v : V24) : absCountV24 a v = absCount a v.get := by
  rw [absCount, Finset.card_filter, Fin.sum_univ_def]
  have hfr : List.finRange 24 =
      [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨5, by decide⟩,
       ⟨6, by decide⟩, ⟨7, by decide⟩, ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
       ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩, ⟨16, by decide⟩, ⟨17, by decide⟩,
       ⟨18, by decide⟩, ⟨19, by decide⟩, ⟨20, by decide⟩, ⟨21, by decide⟩, ⟨22, by decide⟩, ⟨23, by decide⟩] := by
    decide +kernel
  rw [hfr]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, V24.get, absCountV24]
  omega

private def hasShapeV24 (k : Fin 6) (v : V24) : Bool :=
  match k.val with
  | 0 => absCountV24 8 v == 1
  | 1 => absCountV24 4 v == 4
  | 2 => absCountV24 6 v == 1
  | 3 => absCountV24 4 v == 2
  | 4 => absCountV24 5 v == 1
  | _ => absCountV24 4 v == 1

private def hasShapeFast (k : Fin 6) (v : Fin 24 → ℤ) : Bool :=
  hasShapeV24 k (V24.ofFn v)

private lemma hasShapeV24_iff (k : Fin 6) (v : V24) :
    hasShapeV24 k v = true ↔ hasShape k v.get := by
  fin_cases k <;> simp [hasShapeV24, hasShape, absCountV24_eq]

private lemma hasShapeFast_iff (k : Fin 6) (v : Fin 24 → ℤ) :
    hasShapeFast k v = true ↔ hasShape k v := by
  have h0 : v = (V24.ofFn v).get := funext fun j => (V24.ofFn_get v j).symm
  conv_rhs => rw [h0]
  exact hasShapeV24_iff k (V24.ofFn v)

private def shapeTargetCount (k : Fin 6) : ℕ :=
  match k.val with
  | 0 => 24
  | 1 => 24
  | 2 => 8
  | 3 => 16
  | 4 => 3
  | _ => 24

private def shapeRepIdx (k : Fin 6) : Fin 24 :=
  match k.val with
  | 4 => 6
  | _ => 0

-- Verify ALL 6 cross words on flat `V24` (ZERO exponential blowup!):
private lemma cross_shapes_verified_v24 :
    (∀ k : Fin 6,
      ((List.finRange 24).filter (fun j => hasShapeV24 k (evalWordV24 k (V24.ofFn (e8Vec j))))).length =
        shapeTargetCount k) ∧
    (∀ k m : Fin 6, k ≠ m →
      ∀ j : Fin 24, hasShapeV24 k (evalWordV24 m (V24.ofFn (e8Vec j))) = false) ∧
    (∀ k : Fin 6, hasShapeV24 k (evalWordV24 k (V24.ofFn (e8Vec (shapeRepIdx k)))) = true) := by
  decide +kernel

private lemma V24.ofFn_get_eq (v : V24) : V24.ofFn v.get = v := by
  cases v; rfl

private lemma cross_shapes_verified :
    (∀ k : Fin 6,
      ((List.finRange 24).filter (fun j => hasShapeFast k (evalWord k (e8Vec j)))).length =
        shapeTargetCount k) ∧
    (∀ k m : Fin 6, k ≠ m →
      ∀ j : Fin 24, hasShapeFast k (evalWord m (e8Vec j)) = false) ∧
    (∀ k : Fin 6, hasShapeFast k (evalWord k (e8Vec (shapeRepIdx k))) = true) := by
  have heq : ∀ (k m : Fin 6) (j : Fin 24),
      hasShapeFast k (evalWord m (e8Vec j)) = hasShapeV24 k (evalWordV24 m (V24.ofFn (e8Vec j))) := by
    intro k m j; simp only [hasShapeFast, evalWord, V24.ofFn_get_eq]
  simp only [heq]
  exact cross_shapes_verified_v24

private lemma crossOf_filter_shape_card_le (k : Fin 6) :
    ((crossOf (wordAut k)).filter (fun x : Leech24 => hasShape k x.1)).card ≤
      2 * shapeTargetCount k := by
  let S : Finset (Fin 24 × Fin 2) :=
    Finset.univ.filter (fun p : Fin 24 × Fin 2 => hasShape k (evalWord k (e8Vec p.1)))
  let f : Fin 24 × Fin 2 → Leech24 := fun p =>
    if p.2 = 0 then (wordAut k).toAddEquiv (e8Leech p.1) else -(wordAut k).toAddEquiv (e8Leech p.1)
  have hsub : (crossOf (wordAut k)).filter (fun x : Leech24 => hasShape k x.1) ⊆ S.image f := by
    intro x hx
    simp only [Finset.mem_filter, crossOf, Finset.mem_image, Finset.mem_univ, true_and] at hx
    rcases hx with ⟨⟨⟨j, s⟩, rfl⟩, hsh⟩
    refine Finset.mem_image.mpr ⟨(j, s), ?_, rfl⟩
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and]
    by_cases hs : s = 0
    · simp only [hs, ↓reduceIte] at hsh; rwa [wordAut_apply] at hsh
    · simp only [hs, ↓reduceIte] at hsh
      change hasShape k (-((wordAut k).toAddEquiv (e8Leech j)).1) at hsh
      rw [hasShape_neg, wordAut_apply] at hsh; exact hsh
  have hScard : S.card = 2 * shapeTargetCount k := by
    let P : Finset (Fin 24) := Finset.univ.filter (fun j : Fin 24 => hasShape k (evalWord k (e8Vec j)))
    have hprod : S = P ×ˢ (Finset.univ : Finset (Fin 2)) := by
      ext ⟨j, s⟩; simp [S, P]
    rw [hprod, Finset.card_product, Finset.card_univ, Fintype.card_fin]
    have hPcard : P.card = shapeTargetCount k := by
      have hc := cross_shapes_verified.1 k
      rw [← hc]
      simp only [P, Finset.card_filter, Fin.sum_univ_def]
      have hlen : ∀ l : List (Fin 24),
          (l.map (fun j => if hasShape k (evalWord k (e8Vec j)) then 1 else 0)).sum =
          (l.filter (fun j => hasShapeFast k (evalWord k (e8Vec j)))).length := by
        intro l; induction l with
        | nil => rfl
        | cons x xs ih =>
          simp only [List.map_cons, List.sum_cons, List.filter_cons]
          by_cases hx : hasShape k (evalWord k (e8Vec x))
          · have hxf : hasShapeFast k (evalWord k (e8Vec x)) = true := (hasShapeFast_iff k _).mpr hx
            simp [hx, hxf, ih]; omega
          · have hxf : hasShapeFast k (evalWord k (e8Vec x)) = false := by
              cases h : hasShapeFast k (evalWord k (e8Vec x))
              · rfl
              · exact absurd ((hasShapeFast_iff k _).mp h) hx
            simp [hx, hxf, ih]
      exact hlen (List.finRange 24)
    rw [hPcard]; ring
  exact (Finset.card_le_card hsub).trans (Finset.card_image_le.trans (le_of_eq hScard))

/-! ### Part 4: Master Double-Counting & Product-Orbit Lower Bound Lemmas -/

/-- `NSubgroup`-orbit of cross `crossOf w`. -/
noncomputable def orbCross (w : LeechAut) : Finset (Finset Leech24) :=
  Finset.univ.image (fun g : NSubgroup => (crossOf w).image g.1.toAddEquiv)

/-- `NSubgroup`-orbit of a single lattice vector `v : Leech24`. -/
noncomputable def orbVec (v : Leech24) : Finset Leech24 :=
  Finset.univ.image (fun g : NSubgroup => g.1.toAddEquiv v)

private lemma e8Leech_val (j : Fin 24) : (e8Leech j).1 = e8Vec j := rfl

/-- The 6 cross orbits `orbCross (wordAut k)` are pairwise disjoint! -/
lemma orbCross_disjoint {k m : Fin 6} (hkm : k ≠ m) :
    Disjoint (orbCross (wordAut k)) (orbCross (wordAut m)) := by
  rw [Finset.disjoint_left]
  intro X hXk hXm
  rcases Finset.mem_image.mp hXk with ⟨g₁, _, rfl⟩
  rcases Finset.mem_image.mp hXm with ⟨g₂, _, hEq⟩
  -- Pick the witness vector `v_k ∈ crossOf (wordAut k)` with `hasShape k v_k`
  let j0 := shapeRepIdx k
  let vk : Leech24 := (wordAut k).toAddEquiv (e8Leech j0)
  have hvk_mem : vk ∈ crossOf (wordAut k) := by
    simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and]
    exact ⟨(j0, 0), by simp [vk]⟩
  have hvk_sh : hasShape k vk.1 := by
    have h := (hasShapeFast_iff k _).mp (cross_shapes_verified.2.2 k)
    simpa [vk, j0, wordAut_apply, e8Leech_val] using h
  have hg1vk : g₁.1.toAddEquiv vk ∈ (crossOf (wordAut k)).image g₁.1.toAddEquiv :=
    Finset.mem_image_of_mem _ hvk_mem
  rw [← hEq] at hg1vk
  rcases Finset.mem_image.mp hg1vk with ⟨y, hy_mem, hy_eq⟩
  have hy_sh : hasShape k y.1 := by
    have h1 : hasShape k (g₁.1.toAddEquiv vk).1 := (hasShape_NSubgroup k g₁ vk).mpr hvk_sh
    rw [← hy_eq] at h1
    exact (hasShape_NSubgroup k g₂ y).mp h1
  simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and] at hy_mem
  rcases hy_mem with ⟨⟨j, s⟩, rfl⟩
  have hy_sh' : hasShape k (evalWord m (e8Vec j)) := by
    by_cases hs : s = 0
    · simp only [hs, ↓reduceIte] at hy_sh; rwa [wordAut_apply] at hy_sh
    · simp only [hs, ↓reduceIte] at hy_sh
      change hasShape k (-((wordAut m).toAddEquiv (e8Leech j)).1) at hy_sh
      rw [hasShape_neg, wordAut_apply] at hy_sh; exact hy_sh
  have hfalse := cross_shapes_verified.2.1 k m hkm j
  have htrue := (hasShapeFast_iff k _).mpr hy_sh'
  rw [hfalse] at htrue; exact Bool.false_ne_true htrue

/-- Master 8-line double-counting inequality: `|orbVec v| ≤ (2 * shapeTargetCount k) * |orbCross (wordAut k)|`. -/
lemma card_orbVec_le_mul_orbCross (k : Fin 6) :
    (orbVec ((wordAut k).toAddEquiv (e8Leech (shapeRepIdx k)))).card ≤
      (2 * shapeTargetCount k) * (orbCross (wordAut k)).card := by
  let v : Leech24 := (wordAut k).toAddEquiv (e8Leech (shapeRepIdx k))
  have hv_mem : v ∈ crossOf (wordAut k) := by
    simp only [crossOf, Finset.mem_image, Finset.mem_univ, true_and]
    exact ⟨(shapeRepIdx k, 0), by simp [v]⟩
  have hv_sh : hasShape k v.1 := by
    have h := (hasShapeFast_iff k _).mp (cross_shapes_verified.2.2 k)
    simpa [v, wordAut_apply, e8Leech_val] using h
  have hsub : orbVec v ⊆ (orbCross (wordAut k)).biUnion (fun X => X.filter (fun x => hasShape k x.1)) := by
    intro u hu
    rcases Finset.mem_image.mp hu with ⟨g, _, rfl⟩
    refine Finset.mem_biUnion.mpr ⟨(crossOf (wordAut k)).image g.1.toAddEquiv,
      Finset.mem_image_of_mem _ (Finset.mem_univ g), ?_⟩
    exact Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ hv_mem, (hasShape_NSubgroup k g v).mpr hv_sh⟩
  have hcard_each : ∀ X ∈ orbCross (wordAut k),
      (X.filter (fun x : Leech24 => hasShape k x.1)).card ≤ 2 * shapeTargetCount k := by
    intro X hX
    rcases Finset.mem_image.mp hX with ⟨g, _, rfl⟩
    have hbij : (((crossOf (wordAut k)).image g.1.toAddEquiv).filter (fun x => hasShape k x.1)).card =
        ((crossOf (wordAut k)).filter (fun x => hasShape k x.1)).card := by
      apply Finset.card_nbij (fun y => g.1.toAddEquiv.symm y)
      · intro y hy
        simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_image] at hy ⊢
        rcases hy with ⟨⟨x, hx, rfl⟩, hsh⟩
        refine ⟨by simpa using hx, ?_⟩
        simpa using (hasShape_NSubgroup k g x).mp hsh
      · intro a _ b _ h; exact g.1.toAddEquiv.symm.injective h
      · intro x hx
        simp only [Finset.mem_coe, Finset.mem_filter] at hx
        refine ⟨g.1.toAddEquiv x, ?_, by simp⟩
        simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_image]
        exact ⟨⟨x, hx.1, rfl⟩, (hasShape_NSubgroup k g x).mpr hx.2⟩
    rw [hbij]; exact crossOf_filter_shape_card_le k
  calc (orbVec v).card
      ≤ ((orbCross (wordAut k)).biUnion (fun X => X.filter (fun x => hasShape k x.1))).card :=
        Finset.card_le_card hsub
    _ ≤ ∑ X ∈ orbCross (wordAut k), (X.filter (fun x => hasShape k x.1)).card :=
        Finset.card_biUnion_le
    _ ≤ ∑ _X ∈ orbCross (wordAut k), (2 * shapeTargetCount k) :=
        Finset.sum_le_sum hcard_each
    _ = (2 * shapeTargetCount k) * (orbCross (wordAut k)).card := by
        simp [mul_comm]

/-- Unified product-orbit lower bound: given a subgroup `H ≤ G24Aut` containing the absolute-value
stabilizer of `v` and an injective family of `|B|` sign words on `supp(v)`, we get
`|B| * |G24Aut| ≤ |orbVec v| * |H|`. -/
lemma orbit_vec_card_ge (v : Leech24)
    (H : Subgroup G24Aut) [Fintype H]
    (hH : ∀ σ : G24Aut, (∀ j : Fin 24, |v.1 (σ.1.symm j)| = |v.1 j|) → σ ∈ H)
    {B : Type*} [Fintype B]
    (signWord : B → { c : Fin 24 → ZMod 2 // InG24 c })
    (hsign : ∀ b₁ b₂ : B,
      (∀ j : Fin 24, v.1 j ≠ 0 → (signWord b₁).1 j = (signWord b₂).1 j) → b₁ = b₂) :
    Fintype.card B * Fintype.card G24Aut ≤ (orbVec v).card * Fintype.card H := by
  classical
  let absPat : G24Aut → (Fin 24 → ℤ) := fun σ j => |v.1 (σ.1.symm j)|
  let AbsOrb : Finset (Fin 24 → ℤ) := Finset.univ.image absPat
  -- Step 1: |G24Aut| ≤ |AbsOrb| * |H|
  have hAbs : Fintype.card G24Aut ≤ AbsOrb.card * Fintype.card H := by
    let f : G24Aut → AbsOrb := fun σ => ⟨absPat σ, Finset.mem_image_of_mem _ (Finset.mem_univ σ)⟩
    have hle := card_le_of_fiber_subgroup H f (by
      intro σ₁ σ₂ h
      apply hH
      intro j
      have hj := congrFun (congrArg Subtype.val h) (σ₁.1 j)
      dsimp only [f, absPat] at hj
      change |v.1 (σ₂.1.symm (σ₁.1 j))| = |v.1 j|
      simpa using hj.symm)
    simpa only [Fintype.card_coe] using hle
  -- Step 2: |B| * |AbsOrb| ≤ |orbVec v|
  have hrep_ex : ∀ y : AbsOrb, ∃ σ : G24Aut, absPat σ = y.1 := fun y => by
    rcases Finset.mem_image.mp y.2 with ⟨σ, _, hσ⟩; exact ⟨σ, hσ⟩
  choose rep hrep using hrep_ex
  let emb : B × AbsOrb → orbVec v := fun p =>
    let g1 : NSubgroup := ⟨monAut ⟨0, inG24_zero⟩ (rep p.2), monAut_mem_N _ _⟩
    let g2 : NSubgroup := ⟨monAut (signWord p.1) 1, monAut_mem_N _ _⟩
    ⟨(g1 * g2).1.toAddEquiv v, Finset.mem_image_of_mem _ (Finset.mem_univ (g1 * g2))⟩
  have hemb_inj : Function.Injective emb := by
    rintro ⟨b₁, y₁⟩ ⟨b₂, y₂⟩ h
    have hvec := congrArg Subtype.val h
    have hval : ∀ (b : B) (y : AbsOrb) (j : Fin 24),
        (emb (b, y)).1.1 j =
          (if (signWord b).1 ((rep y).1.symm j) = 0 then (1 : ℤ) else -1) * v.1 ((rep y).1.symm j) := by
      intro b y j
      change (if (0 : ZMod 2) = 0 then (1 : ℤ) else -1) *
        ((if (signWord b).1 ((rep y).1.symm j) = 0 then (1 : ℤ) else -1) * v.1 ((rep y).1.symm j)) = _
      simp
    have hy : y₁ = y₂ := by
      apply Subtype.ext; funext j
      rw [← hrep y₁, ← hrep y₂]
      have hj := congrArg (fun z : Leech24 => |z.1 j|) hvec
      rw [hval b₁ y₁ j, hval b₂ y₂ j] at hj
      dsimp only [absPat]
      split_ifs at hj <;> simpa using hj
    subst hy
    have hb : b₁ = b₂ := by
      apply hsign b₁ b₂
      intro k hvk
      let j := (rep y₁).1 k
      have hj := congrArg (fun z : Leech24 => z.1 j) hvec
      rw [hval b₁ y₁ j, hval b₂ y₁ j] at hj
      have hsym : (rep y₁).1.symm j = k := Equiv.symm_apply_apply _ k
      rw [hsym] at hj
      by_cases h1 : (signWord b₁).1 k = 0 <;> by_cases h2 : (signWord b₂).1 k = 0
      · rw [h1, h2]
      · simp only [h1, h2, ↓reduceIte, one_mul, neg_one_mul] at hj; omega
      · simp only [h1, h2, ↓reduceIte, one_mul, neg_one_mul] at hj; omega
      · have a1 : (signWord b₁).1 k = 1 := by generalize (signWord b₁).1 k = z at h1 ⊢; revert z h1; decide +kernel
        have a2 : (signWord b₂).1 k = 1 := by generalize (signWord b₂).1 k = z at h2 ⊢; revert z h2; decide +kernel
        rw [a1, a2]
    exact Prod.ext hb rfl
  have hBOrb : Fintype.card B * AbsOrb.card ≤ (orbVec v).card := by
    have hle := Fintype.card_le_of_injective emb hemb_inj
    simpa only [Fintype.card_prod, Fintype.card_coe] using hle
  calc Fintype.card B * Fintype.card G24Aut
      ≤ Fintype.card B * (AbsOrb.card * Fintype.card H) := Nat.mul_le_mul_left _ hAbs
    _ = (Fintype.card B * AbsOrb.card) * Fintype.card H := by ring
    _ ≤ (orbVec v).card * Fintype.card H := Nat.mul_le_mul_right _ hBOrb

/-- Generic `GF(2)` linear-independence helper for sign bases: if `invM * G_sub = I_d` on
coordinates `cols` inside `supp(v)`, then `u : Fin d → ZMod 2 ↦ ∑ b, u b * row (rows b)`
is injective on `supp(v)`. -/
private lemma signBasis_of_inv {d : ℕ} (v : Fin 24 → ℤ)
    (rows : Fin d → Fin 12) (cols : Fin d → Fin 24) (invM : Fin d → Fin d → ZMod 2)
    (hcols : ∀ c : Fin d, v (cols c) ≠ 0)
    (hinv : ∀ a b : Fin d, ∑ c : Fin d, invM a c * b2zCo0 ((g24RowW24 (rows b)).get (cols c)) = if a = b then 1 else 0) :
    ∃ signWord : (Fin d → ZMod 2) → { c : Fin 24 → ZMod 2 // InG24 c },
      ∀ u₁ u₂ : Fin d → ZMod 2,
        (∀ j : Fin 24, v j ≠ 0 → (signWord u₁).1 j = (signWord u₂).1 j) → u₁ = u₂ := by
  have hinv' : ∀ a b : Fin d, ∑ c : Fin d, invM a c * g24GenRow (rows b) (cols c) = if a = b then 1 else 0 := by
    intro a b
    have hb2z : ∀ (q : Fin 12) (j : Fin 24), b2zCo0 ((g24RowW24 q).get j) = g24GenRow q j := by
      intro q j; rw [g24RowW24_get q j]; generalize g24GenRow q j = z; revert z; decide +kernel
    simpa only [hb2z] using hinv a b
  let enc : (Fin d → ZMod 2) → Fin 24 → ZMod 2 := fun u j =>
    ∑ b : Fin d, u b * g24GenRow (rows b) j
  have henc_mem : ∀ u : Fin d → ZMod 2, InG24 (enc u) := by
    intro u i
    dsimp only [enc]
    have hrearr : ∑ j : Fin 24, g24GenRow i j * ∑ b : Fin d, u b * g24GenRow (rows b) j =
        ∑ b : Fin d, u b * ∑ j : Fin 24, g24GenRow i j * g24GenRow (rows b) j := by
      simp only [Finset.mul_sum]; rw [Finset.sum_comm]
      apply Finset.sum_congr rfl; intro b _; apply Finset.sum_congr rfl; intro j _; ring
    rw [hrearr]
    apply Finset.sum_eq_zero; intro b _
    rw [g24GenRow_mem (rows b) i, mul_zero]
  refine ⟨fun u => ⟨enc u, henc_mem u⟩, ?_⟩
  intro u₁ u₂ h
  funext a
  have hrec : ∀ u : Fin d → ZMod 2, ∑ c : Fin d, invM a c * enc u (cols c) = u a := by
    intro u; dsimp only [enc]
    simp only [Finset.mul_sum]; rw [Finset.sum_comm]
    have h1 : ∀ b : Fin d, ∑ c : Fin d, invM a c * (u b * g24GenRow (rows b) (cols c)) =
        u b * ∑ c : Fin d, invM a c * g24GenRow (rows b) (cols c) := by
      intro b; rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro c _; ring
    rw [Finset.sum_congr rfl (fun b _ => h1 b)]
    simp only [hinv' a, mul_ite, mul_one, mul_zero]
    rw [Finset.sum_ite_eq Finset.univ a]; simp
  rw [← hrec u₁, ← hrec u₂]
  apply Finset.sum_congr rfl; intro c _
  have hc := h (cols c) (hcols c)
  dsimp only at hc
  rw [hc]

/-- Helper: conjugate a subgroup `H ≤ G24Aut` by `g : G24Aut` preserving cardinality. -/
private lemma card_conj_eq (H K : Subgroup G24Aut) [Fintype H] [Fintype K]
    (g : G24Aut) (hconj : ∀ σ : G24Aut, σ ∈ H ↔ g⁻¹ * σ * g ∈ K) :
    Fintype.card H = Fintype.card K := by
  let e : H ≃ K :=
    { toFun := fun x => ⟨g⁻¹ * x.1 * g, (hconj x.1).mp x.2⟩
      invFun := fun y => ⟨g * y.1 * g⁻¹, (hconj _).mpr (by simp [mul_assoc])⟩
      left_inv := fun ⟨x, _⟩ => Subtype.ext (by simp [mul_assoc])
      right_inv := fun ⟨y, _⟩ => Subtype.ext (by simp [mul_assoc]) }
  exact Fintype.card_congr e

/-! ### Part 5: The 5 Non-Trivial Cross Orbit Lower Bounds (`X_1..X_5`) -/

/-! #### Orbit 1 (`X_1`): `|OrbCross(w1)| ≥ 3,542` -/

private def arrP_T0 : Array Nat :=
  #[0, 6, 7, 8, 9, 10, 1, 16, 23, 17, 3, 12, 22, 13, 21, 18, 15, 2, 4, 20, 14, 19, 5, 11]

private lemma arrP_T0_ok :
    checkArrG24AutBool arrP_T0 = true ∧
    g24ArrPermFn arrP_T0 0 = 0 ∧ g24ArrPermFn arrP_T0 1 = 6 ∧
    g24ArrPermFn arrP_T0 2 = 7 ∧ g24ArrPermFn arrP_T0 3 = 8 := by
  decide +kernel

private def t0Finset : Finset (Fin 24) := {0, 6, 7, 8}
private def s0123Finset : Finset (Fin 24) := {0, 1, 2, 3}

private def StabS0123 : Subgroup G24Aut where
  carrier := { σ | ∀ x ∈ s0123Finset, σ.1 x ∈ s0123Finset }
  one_mem' := fun _ hx => hx
  mul_mem' := fun {a b} ha hb x hx => ha _ (hb x hx)
  inv_mem' := fun {a} ha x hx => by
    have hsub : Finset.image a.1 s0123Finset ⊆ s0123Finset := by
      intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact ha z hz
    have hcard : (Finset.image a.1 s0123Finset).card = s0123Finset.card :=
      Finset.card_image_of_injective _ a.1.injective
    have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
    rw [← heq] at hx
    rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
    have : a.1.symm x = z := by rw [← hza]; simp
    simpa [this] using hz

private noncomputable instance : Fintype StabS0123 := Fintype.ofFinite StabS0123

private lemma card_stab_s0123_le : Fintype.card StabS0123 ≤ 23040 := by
  let K : Subgroup StabS0123 :=
    { carrier := { σ | ∀ x ∈ s0123Finset, σ.1.1 x = x }
      one_mem' := fun _ _ => rfl
      mul_mem' := fun {a b} ha hb x hx => by change a.1.1 (b.1.1 x) = x; rw [hb x hx, ha x hx]
      inv_mem' := fun {a} ha x hx => by
        change a.1.1.symm x = x; exact (Equiv.symm_apply_eq a.1.1).mpr (ha x hx).symm }
  have : Fintype K := Fintype.ofFinite K
  let res4 : StabS0123 → Equiv.Perm s0123Finset := fun σ =>
    { toFun := fun p => ⟨σ.1.1 p.1, σ.2 p.1 p.2⟩
      invFun := fun p => ⟨σ.1.1.symm p.1, (StabS0123.inv_mem σ.2) p.1 p.2⟩
      left_inv := fun _ => Subtype.ext (by simp)
      right_inv := fun _ => Subtype.ext (by simp) }
  have hle := card_le_of_fiber_subgroup K res4 (by
    intro a b hab x hx
    have hpt : a.1.1 x = b.1.1 x := congrArg (fun q : Equiv.Perm s0123Finset => (q ⟨x, hx⟩).1) hab
    change a.1.1.symm (b.1.1 x) = x; rw [← hpt]; simp)
  have hperm4 : Fintype.card (Equiv.Perm s0123Finset) = 24 := by
    rw [Fintype.card_perm, Fintype.card_coe]
    have h4 : s0123Finset.card = 4 := by decide +kernel
    rw [h4]; decide
  have hK_le : Fintype.card K ≤ Fintype.card (G24PtStab 4) := by
    let emb : K → G24PtStab 4 := fun x => ⟨x.1.1, fun j hj => by
      have hmem : j ∈ s0123Finset := by
        rcases (by omega : j.val = 0 ∨ j.val = 1 ∨ j.val = 2 ∨ j.val = 3) with hv | hv | hv | hv
        · have hj0 : j = 0 := Fin.ext hv; rw [hj0]; decide
        · have hj1 : j = 1 := Fin.ext hv; rw [hj1]; decide
        · have hj2 : j = 2 := Fin.ext hv; rw [hj2]; decide
        · have hj3 : j = 3 := Fin.ext hv; rw [hj3]; decide
      exact x.2 j hmem⟩
    have hinj : Function.Injective emb := fun a b h =>
      Subtype.ext (Subtype.ext (congrArg (fun p : G24PtStab 4 => p.1) h))
    exact Fintype.card_le_of_injective emb hinj
  have ⟨h0, h1, h2, h3, _⟩ := card_chain_bounds
  rw [card_g24Aut_eq] at h0
  have hpt4 : Fintype.card (G24PtStab 4) ≤ 960 := by omega
  rw [hperm4] at hle
  omega

private lemma card_orbCross1_ge : 3542 ≤ (orbCross (wordAut 1)).card := by
  let v1 : Leech24 := (wordAut 1).toAddEquiv (e8Leech (shapeRepIdx 1))
  let H1 : Subgroup G24Aut :=
    { carrier := { σ | ∀ x ∈ t0Finset, σ.1 x ∈ t0Finset }
      one_mem' := fun _ hx => hx
      mul_mem' := fun {a b} ha hb x hx => ha _ (hb x hx)
      inv_mem' := fun {a} ha x hx => by
        have hsub : Finset.image a.1 t0Finset ⊆ t0Finset := by
          intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact ha z hz
        have hcard : (Finset.image a.1 t0Finset).card = t0Finset.card :=
          Finset.card_image_of_injective _ a.1.injective
        have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
        rw [← heq] at hx
        rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
        have : a.1.symm x = z := by rw [← hza]; simp
        simpa [this] using hz }
  have : Fintype H1 := Fintype.ofFinite H1
  have hH1_card : Fintype.card H1 ≤ 23040 := by
    obtain ⟨g, hg, _⟩ := mkG24AutExact arrP_T0 arrP_T0_ok.1
    have hg_map : ∀ x : Fin 24, x ∈ s0123Finset ↔ g.1 x ∈ t0Finset := by
      have h0 : g.1 0 = 0 := by rw [hg]; exact arrP_T0_ok.2.1
      have h1 : g.1 1 = 6 := by rw [hg]; exact arrP_T0_ok.2.2.1
      have h2 : g.1 2 = 7 := by rw [hg]; exact arrP_T0_ok.2.2.2.1
      have h3 : g.1 3 = 8 := by rw [hg]; exact arrP_T0_ok.2.2.2.2
      intro x
      constructor
      · intro hx; simp only [s0123Finset, Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with rfl | rfl | rfl | rfl <;> simp [h0, h1, h2, h3, t0Finset]
      · intro hx; simp only [t0Finset, Finset.mem_insert, Finset.mem_singleton] at hx
        rcases hx with hx | hx | hx | hx
        · have : x = 0 := g.1.injective (hx.trans h0.symm); simp [this, s0123Finset]
        · have : x = 1 := g.1.injective (hx.trans h1.symm); simp [this, s0123Finset]
        · have : x = 2 := g.1.injective (hx.trans h2.symm); simp [this, s0123Finset]
        · have : x = 3 := g.1.injective (hx.trans h3.symm); simp [this, s0123Finset]
    have heq := card_conj_eq H1 StabS0123 g (by
      intro σ
      constructor
      · intro hσ x hx
        have hgx : g.1 x ∈ t0Finset := (hg_map x).mp hx
        have hsgx : σ.1 (g.1 x) ∈ t0Finset := hσ _ hgx
        have := (hg_map (g.1.symm (σ.1 (g.1 x)))).mpr (by simpa using hsgx)
        exact this
      · intro hσ y hy
        let x := g.1.symm y
        have hgx : g.1 x = y := Equiv.apply_symm_apply _ y
        have hx : x ∈ s0123Finset := (hg_map x).mpr (by rwa [hgx])
        have hkx : g.1.symm (σ.1 (g.1 x)) ∈ s0123Finset := hσ x hx
        have := (hg_map _).mp hkx
        simpa [hgx] using this)
    rw [heq]; exact card_stab_s0123_le
  have hv1_abs : ∀ j : Fin 24, |v1.1 j| = 4 ↔ j ∈ t0Finset := by
    have h : ∀ j : Fin 24, |evalWord 1 (e8Vec (shapeRepIdx 1)) j| = 4 ↔ j ∈ t0Finset := by decide +kernel
    intro j; simpa only [v1, wordAut_apply, e8Leech_val] using h j
  let rows1 : Fin 4 → Fin 12 := ![0, 6, 7, 8]
  let cols1 : Fin 4 → Fin 24 := ![0, 6, 7, 8]
  let inv1 : Fin 4 → Fin 4 → ZMod 2 := fun a b => if a = b then 1 else 0
  obtain ⟨signW, hsign⟩ := signBasis_of_inv v1.1 rows1 cols1 inv1
    (by intro c; have h : ∀ c : Fin 4, evalWord 1 (e8Vec (shapeRepIdx 1)) (cols1 c) ≠ 0 := by decide +kernel
        simpa only [v1, wordAut_apply, e8Leech_val] using h c)
    (by decide +kernel)
  have horb := orbit_vec_card_ge v1 H1 (by
    intro σ hσ x hx
    have h1 := hσ (σ.1 x)
    simp only [Equiv.symm_apply_apply] at h1
    exact (hv1_abs (σ.1 x)).mp (h1.symm.trans ((hv1_abs x).mpr hx))) signW hsign
  have hB : Fintype.card (Fin 4 → ZMod 2) = 16 := by
    rw [Fintype.card_fun, ZMod.card, Fintype.card_fin]; decide
  rw [hB, card_g24Aut_eq] at horb
  have hdc := card_orbVec_le_mul_orbCross 1
  change (orbVec v1).card ≤ 2 * 24 * (orbCross (wordAut 1)).card at hdc
  have hvec : 170016 ≤ (orbVec v1).card := by nlinarith
  omega

/-! #### Orbit 2 (`X_2`): `|OrbCross(w2)| ≥ 48,576` -/

private def stabO0_8Arr : Array (Nat × Array Nat) := #[
  (0, #[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]),
  (6, #[6, 1, 21, 23, 20, 5, 0, 7, 8, 9, 10, 12, 11, 22, 14, 18, 16, 19, 15, 17, 4, 2, 13, 3]),
  (7, #[7, 1, 21, 13, 3, 2, 0, 6, 8, 9, 10, 11, 12, 4, 15, 18, 17, 19, 14, 16, 22, 5, 23, 20]),
  (8, #[8, 1, 13, 21, 3, 22, 0, 6, 7, 9, 10, 12, 11, 17, 18, 15, 4, 20, 14, 5, 2, 16, 23, 19]),
  (9, #[9, 1, 22, 18, 20, 13, 0, 6, 7, 8, 10, 11, 12, 17, 21, 2, 23, 3, 5, 14, 15, 16, 4, 19]),
  (10, #[10, 1, 4, 18, 13, 20, 0, 6, 7, 8, 9, 12, 11, 2, 19, 17, 3, 23, 16, 14, 15, 5, 22, 21]),
  (11, #[11, 1, 17, 14, 16, 3, 0, 6, 7, 8, 9, 10, 12, 5, 20, 23, 19, 4, 22, 15, 18, 21, 13, 2]),
  (12, #[12, 1, 23, 15, 22, 19, 0, 6, 7, 8, 9, 11, 10, 21, 3, 4, 20, 17, 13, 18, 14, 2, 16, 5])
]

private lemma stabO0_8_ok :
    (∀ k : Fin 8,
      let p := stabO0_8Arr.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧
      (∀ j : Fin 24, j ∈ o0PtsFinset → g24ArrPermFn p.2 j ∈ o0PtsFinset) ∧
      (g24ArrPermFn p.2 0).val = p.1) ∧
    (∀ k₁ k₂ : Fin 8, k₁ ≠ k₂ →
      (stabO0_8Arr.getD k₁.val (0, #[])).1 ≠ (stabO0_8Arr.getD k₂.val (0, #[])).1) := by
  decide +kernel

private lemma g24Aut_mem_stabO0_of_pts (σ : G24Aut)
    (h : ∀ j ∈ o0PtsFinset, σ.1 j ∈ o0PtsFinset) : σ ∈ G24StabO0 := by
  have hsub : Finset.image σ.1 o0PtsFinset ⊆ o0PtsFinset := by
    intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact h z hz
  have hcard : (Finset.image σ.1 o0PtsFinset).card = o0PtsFinset.card :=
    Finset.card_image_of_injective _ σ.1.injective
  have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
  intro j
  have hiff : o0Code (σ.1.symm j) ≠ 0 ↔ o0Code j ≠ 0 := by
    rw [o0Code_iff_mem, o0Code_iff_mem]
    constructor
    · intro h1; have := h _ h1; simpa using this
    · intro h2; rw [← heq] at h2; rcases Finset.mem_image.mp h2 with ⟨z, hz, hzj⟩
      have : σ.1.symm j = z := by rw [← hzj]; simp
      rwa [this]
  generalize o0Code (σ.1.symm j) = a at hiff ⊢
  generalize o0Code j = b at hiff ⊢
  revert a b hiff; decide +kernel

private lemma card_orbCross2_ge : 48576 ≤ (orbCross (wordAut 2)).card := by
  let v2 : Leech24 := (wordAut 2).toAddEquiv (e8Leech (shapeRepIdx 2))
  let H2 : Subgroup G24Aut :=
    { carrier := { σ | σ ∈ G24StabO0 ∧ σ.1 0 = 0 }
      one_mem' := ⟨G24StabO0.one_mem, rfl⟩
      mul_mem' := fun {a b} ha hb => ⟨G24StabO0.mul_mem ha.1 hb.1, by change a.1 (b.1 0) = 0; rw [hb.2, ha.2]⟩
      inv_mem' := fun {a} ha => ⟨G24StabO0.inv_mem ha.1, by
        change a.1.symm 0 = 0; exact (Equiv.symm_apply_eq a.1).mpr ha.2.symm⟩ }
  have : Fintype H2 := Fintype.ofFinite H2
  have hH2_card : Fintype.card H2 ≤ 40320 := by
    let H2' : Subgroup G24StabO0 :=
      { carrier := { σ | σ.1.1 0 = 0 }
        one_mem' := rfl
        mul_mem' := fun {a b} ha hb => by change a.1.1 (b.1.1 0) = 0; rw [hb, ha]
        inv_mem' := fun {a} ha => by
          change a.1.1.symm 0 = 0; exact (Equiv.symm_apply_eq a.1.1).mpr ha.symm }
    have : Fintype H2' := Fintype.ofFinite H2'
    choose σ hσ _ using fun k : Fin 8 => mkG24AutExact _ (stabO0_8_ok.1 k).1
    let w : Fin 8 → G24StabO0 := fun k =>
      ⟨σ k, g24Aut_mem_stabO0_of_pts (σ k) (fun j hj => by rw [hσ k j]; exact (stabO0_8_ok.1 k).2.1 j hj)⟩
    have hcos := card_mul_le_of_cosets H2' w (by
      intro a b hab
      by_contra hne
      have h1 : (σ a).1.symm ((σ b).1 0) = 0 := hab
      have h2 := (Equiv.symm_apply_eq (σ a).1).mp h1
      have hv := congrArg Fin.val h2
      rw [hσ b 0, hσ a 0, (stabO0_8_ok.1 b).2.2, (stabO0_8_ok.1 a).2.2] at hv
      exact stabO0_8_ok.2 a b hne hv.symm)
    rw [Fintype.card_fin] at hcos
    have htot := card_g24StabO0_le
    have heq : Fintype.card H2 = Fintype.card H2' := by
      let e : H2 ≃ H2' :=
        { toFun := fun x => ⟨⟨x.1, x.2.1⟩, x.2.2⟩
          invFun := fun x => ⟨x.1.1, ⟨x.1.2, x.2⟩⟩
          left_inv := fun ⟨_, _⟩ => rfl
          right_inv := fun ⟨⟨_, _⟩, _⟩ => rfl }
      exact Fintype.card_congr e
    omega
  have hv2_6 : ∀ j : Fin 24, |v2.1 j| = 6 ↔ j = 0 := by
    have h : ∀ j : Fin 24, |evalWord 2 (e8Vec (shapeRepIdx 2)) j| = 6 ↔ j = 0 := by decide +kernel
    intro j; simpa only [v2, wordAut_apply, e8Leech_val] using h j
  have hv2_nz : ∀ j : Fin 24, |v2.1 j| ≠ 0 ↔ j ∈ o0PtsFinset := by
    have h : ∀ j : Fin 24, |evalWord 2 (e8Vec (shapeRepIdx 2)) j| ≠ 0 ↔ j ∈ o0PtsFinset := by decide +kernel
    intro j; simpa only [v2, wordAut_apply, e8Leech_val] using h j
  let rows2 : Fin 7 → Fin 12 := ![0, 6, 7, 8, 9, 10, 11]
  let cols2 : Fin 7 → Fin 24 := ![0, 6, 7, 8, 9, 10, 11]
  let inv2 : Fin 7 → Fin 7 → ZMod 2 := fun a b => if a = b then 1 else 0
  obtain ⟨signW, hsign⟩ := signBasis_of_inv v2.1 rows2 cols2 inv2
    (by intro c; have h : ∀ c : Fin 7, evalWord 2 (e8Vec (shapeRepIdx 2)) (cols2 c) ≠ 0 := by decide +kernel
        simpa only [v2, wordAut_apply, e8Leech_val] using h c)
    (by decide +kernel)
  have horb := orbit_vec_card_ge v2 H2 (by
    intro σ hσ
    refine ⟨g24Aut_mem_stabO0_of_pts σ (fun j hj => ?_), ?_⟩
    · have h1 := hσ (σ.1 j); simp only [Equiv.symm_apply_apply] at h1
      exact (hv2_nz (σ.1 j)).mp (h1.symm ▸ (hv2_nz j).mpr hj)
    · have h1 := hσ (σ.1 0); simp only [Equiv.symm_apply_apply] at h1
      exact (hv2_6 (σ.1 0)).mp (h1.symm.trans ((hv2_6 0).mpr rfl))) signW hsign
  have hB : Fintype.card (Fin 7 → ZMod 2) = 128 := by
    rw [Fintype.card_fun, ZMod.card, Fintype.card_fin]; decide
  rw [hB, card_g24Aut_eq] at horb
  have hdc := card_orbVec_le_mul_orbCross 2
  change (orbVec v2).card ≤ 2 * 8 * (orbCross (wordAut 2)).card at hdc
  have hvec : 777216 ≤ (orbVec v2).card := by nlinarith
  omega

/-! #### Orbit 3 (`X_3`): `|OrbCross(w3)| ≥ 1,457,280` -/

private def fixO0_16Arr : Array (Nat × Array Nat) := #[
  (1, #[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]),
  (2, #[0, 2, 1, 22, 16, 21, 6, 7, 8, 9, 10, 11, 12, 18, 20, 17, 4, 15, 13, 23, 14, 5, 3, 19]),
  (3, #[0, 3, 22, 1, 13, 15, 6, 7, 8, 9, 10, 11, 12, 4, 23, 5, 18, 21, 16, 20, 19, 17, 2, 14]),
  (4, #[0, 4, 16, 13, 1, 20, 6, 7, 8, 9, 10, 11, 12, 3, 21, 19, 2, 23, 22, 15, 5, 14, 18, 17]),
  (5, #[0, 5, 21, 15, 20, 1, 6, 7, 8, 9, 10, 11, 12, 19, 16, 3, 14, 22, 23, 13, 4, 2, 17, 18]),
  (13, #[0, 13, 18, 4, 3, 19, 6, 7, 8, 9, 10, 11, 12, 1, 17, 20, 22, 14, 2, 5, 15, 23, 16, 21]),
  (14, #[0, 14, 20, 23, 21, 16, 6, 7, 8, 9, 10, 11, 12, 17, 1, 18, 5, 13, 15, 22, 2, 4, 19, 3]),
  (15, #[0, 15, 17, 5, 19, 3, 6, 7, 8, 9, 10, 11, 12, 20, 18, 1, 23, 2, 14, 4, 13, 22, 21, 16]),
  (16, #[0, 16, 4, 18, 2, 14, 6, 7, 8, 9, 10, 11, 12, 22, 5, 23, 1, 19, 3, 17, 21, 20, 13, 15]),
  (17, #[0, 17, 15, 21, 23, 22, 6, 7, 8, 9, 10, 11, 12, 14, 13, 2, 19, 1, 20, 16, 18, 3, 5, 4]),
  (18, #[0, 18, 13, 16, 22, 23, 6, 7, 8, 9, 10, 11, 12, 2, 15, 14, 3, 20, 1, 21, 17, 19, 4, 5]),
  (19, #[0, 19, 23, 20, 15, 13, 6, 7, 8, 9, 10, 11, 12, 5, 22, 4, 17, 16, 21, 1, 3, 18, 14, 2]),
  (20, #[0, 20, 14, 19, 5, 4, 6, 7, 8, 9, 10, 11, 12, 15, 2, 13, 21, 18, 17, 3, 1, 16, 23, 22]),
  (21, #[0, 21, 5, 17, 14, 2, 6, 7, 8, 9, 10, 11, 12, 23, 4, 22, 20, 3, 19, 18, 16, 1, 15, 13]),
  (22, #[0, 22, 3, 2, 18, 17, 6, 7, 8, 9, 10, 11, 12, 16, 19, 21, 13, 5, 4, 14, 23, 15, 1, 20]),
  (23, #[0, 23, 19, 14, 17, 18, 6, 7, 8, 9, 10, 11, 12, 21, 3, 16, 15, 4, 5, 2, 22, 13, 20, 1])
]

private def arrP_O3 : Array Nat :=
  #[1, 0, 8, 23, 6, 19, 9, 10, 11, 18, 15, 12, 14, 3, 22, 17, 7, 13, 5, 20, 4, 21, 16, 2]

private def o3Finset : Finset (Fin 24) := {1, 9, 10, 11, 12, 14, 15, 18}

private lemma fixO0_16_ok :
    (∀ k : Fin 16,
      let p := fixO0_16Arr.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧
      (∀ j : Fin 24, j ∈ o0PtsFinset → g24ArrPermFn p.2 j ∈ o0PtsFinset) ∧
      (g24ArrPermFn p.2 1).val = p.1) ∧
    (∀ k₁ k₂ : Fin 16, k₁ ≠ k₂ →
      (fixO0_16Arr.getD k₁.val (0, #[])).1 ≠ (fixO0_16Arr.getD k₂.val (0, #[])).1) := by
  decide +kernel

private lemma stabO0r0_15_ok :
    (∀ k : Fin 15,
      let p := Leech4C.Witness.g24StabO0r0_15.getD k.val (0, #[])
      checkArrG24AutBool p.2 = true ∧
      (∀ j : Fin 24, j ∈ o0PtsFinset → g24ArrPermFn p.2 j ∈ o0PtsFinset) ∧
      g24ArrPermFn p.2 1 = 1 ∧
      (g24ArrPermFn p.2 2).val = p.1) ∧
    (∀ k₁ k₂ : Fin 15, k₁ ≠ k₂ →
      (Leech4C.Witness.g24StabO0r0_15.getD k₁.val (0, #[])).1 ≠
      (Leech4C.Witness.g24StabO0r0_15.getD k₂.val (0, #[])).1) := by
  decide +kernel

private lemma arrP_O3_ok :
    checkArrG24AutBool arrP_O3 = true ∧
    (∀ j : Fin 24, j ∈ o0PtsFinset ↔ g24ArrPermFn arrP_O3 j ∈ o3Finset) ∧
    g24ArrPermFn arrP_O3 1 = 0 ∧ g24ArrPermFn arrP_O3 2 = 8 := by
  decide +kernel

private def StabO0_12 : Subgroup G24Aut where
  carrier := { σ | σ ∈ G24StabO0 ∧ (σ.1 1 = 1 ∧ σ.1 2 = 2 ∨ σ.1 1 = 2 ∧ σ.1 2 = 1) }
  one_mem' := ⟨G24StabO0.one_mem, Or.inl ⟨rfl, rfl⟩⟩
  mul_mem' := fun {a b} ha hb => ⟨G24StabO0.mul_mem ha.1 hb.1, by
    rcases ha.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;> rcases hb.2 with ⟨hb1, hb2⟩ | ⟨hb1, hb2⟩
    · exact Or.inl ⟨by change a.1 (b.1 1) = 1; rw [hb1, ha1], by change a.1 (b.1 2) = 2; rw [hb2, ha2]⟩
    · exact Or.inr ⟨by change a.1 (b.1 1) = 2; rw [hb1, ha2], by change a.1 (b.1 2) = 1; rw [hb2, ha1]⟩
    · exact Or.inr ⟨by change a.1 (b.1 1) = 2; rw [hb1, ha1], by change a.1 (b.1 2) = 1; rw [hb2, ha2]⟩
    · exact Or.inl ⟨by change a.1 (b.1 1) = 1; rw [hb1, ha2], by change a.1 (b.1 2) = 2; rw [hb2, ha1]⟩⟩
  inv_mem' := fun {a} ha => ⟨G24StabO0.inv_mem ha.1, by
    rcases ha.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩
    · exact Or.inl ⟨(Equiv.symm_apply_eq a.1).mpr ha1.symm, (Equiv.symm_apply_eq a.1).mpr ha2.symm⟩
    · exact Or.inr ⟨(Equiv.symm_apply_eq a.1).mpr ha2.symm, (Equiv.symm_apply_eq a.1).mpr ha1.symm⟩⟩

private noncomputable instance : Fintype StabO0_12 := Fintype.ofFinite StabO0_12

private lemma card_stab_O0_12set_le : Fintype.card StabO0_12 ≤ 2688 := by
  -- Step A: 16 * |Stab(O0, 1)| ≤ |G24StabO0| ≤ 322560 → |Stab(O0, 1)| ≤ 20160
  let S1 : Subgroup G24StabO0 :=
    { carrier := { σ | σ.1.1 1 = 1 }
      one_mem' := rfl
      mul_mem' := fun {a b} ha hb => by change a.1.1 (b.1.1 1) = 1; rw [hb, ha]
      inv_mem' := fun {a} ha => by
        change a.1.1.symm 1 = 1; exact (Equiv.symm_apply_eq a.1.1).mpr ha.symm }
  have : Fintype S1 := Fintype.ofFinite S1
  have hS1_le : Fintype.card S1 ≤ 20160 := by
    choose σ hσ _ using fun k : Fin 16 => mkG24AutExact _ (fixO0_16_ok.1 k).1
    let w : Fin 16 → G24StabO0 := fun k =>
      ⟨σ k, g24Aut_mem_stabO0_of_pts (σ k) (fun j hj => by rw [hσ k j]; exact (fixO0_16_ok.1 k).2.1 j hj)⟩
    have hcos := card_mul_le_of_cosets S1 w (by
      intro a b hab
      by_contra hne
      have h1 : (σ a).1.symm ((σ b).1 1) = 1 := hab
      have h2 := (Equiv.symm_apply_eq (σ a).1).mp h1
      have hv := congrArg Fin.val h2
      rw [hσ b 1, hσ a 1, (fixO0_16_ok.1 b).2.2, (fixO0_16_ok.1 a).2.2] at hv
      exact fixO0_16_ok.2 a b hne hv.symm)
    rw [Fintype.card_fin] at hcos
    have htot := card_g24StabO0_le
    omega
  -- Step B: 15 * |Stab(O0, 1, 2)| ≤ |Stab(O0, 1)| ≤ 20160 → |Stab(O0, 1, 2)| ≤ 1344
  let S12 : Subgroup S1 :=
    { carrier := { σ | σ.1.1.1 2 = 2 }
      one_mem' := rfl
      mul_mem' := fun {a b} ha hb => by change a.1.1.1 (b.1.1.1 2) = 2; rw [hb, ha]
      inv_mem' := fun {a} ha => by
        change a.1.1.1.symm 2 = 2; exact (Equiv.symm_apply_eq a.1.1.1).mpr ha.symm }
  have : Fintype S12 := Fintype.ofFinite S12
  have hS12_le : Fintype.card S12 ≤ 1344 := by
    choose σ hσ _ using fun k : Fin 15 => mkG24AutExact _ (stabO0r0_15_ok.1 k).1
    let w : Fin 15 → S1 := fun k =>
      ⟨⟨σ k, g24Aut_mem_stabO0_of_pts (σ k) (fun j hj => by rw [hσ k j]; exact (stabO0r0_15_ok.1 k).2.1 j hj)⟩,
        by change (σ k).1 1 = 1; rw [hσ k 1]; exact (stabO0r0_15_ok.1 k).2.2.1⟩
    have hcos := card_mul_le_of_cosets S12 w (by
      intro a b hab
      by_contra hne
      have h1 : (σ a).1.symm ((σ b).1 2) = 2 := hab
      have h2 := (Equiv.symm_apply_eq (σ a).1).mp h1
      have hv := congrArg Fin.val h2
      rw [hσ b 2, hσ a 2, (stabO0r0_15_ok.1 b).2.2.2, (stabO0r0_15_ok.1 a).2.2.2] at hv
      exact stabO0r0_15_ok.2 a b hne hv.symm)
    rw [Fintype.card_fin] at hcos
    omega
  -- Step C: StabO0_12 has index ≤ 2 over S12
  let K : Subgroup StabO0_12 :=
    { carrier := { σ | σ.1.1 1 = 1 ∧ σ.1.1 2 = 2 }
      one_mem' := ⟨rfl, rfl⟩
      mul_mem' := fun {a b} ha hb =>
        ⟨by change a.1.1 (b.1.1 1) = 1; rw [hb.1, ha.1], by change a.1.1 (b.1.1 2) = 2; rw [hb.2, ha.2]⟩
      inv_mem' := fun {a} ha =>
        ⟨(Equiv.symm_apply_eq a.1.1).mpr ha.1.symm, (Equiv.symm_apply_eq a.1.1).mpr ha.2.symm⟩ }
  have : Fintype K := Fintype.ofFinite K
  let f : StabO0_12 → Fin 2 := fun σ => if σ.1.1 1 = 1 then 0 else 1
  have hle := card_le_of_fiber_subgroup K f (by
    intro a b hab
    rcases a.2.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;> rcases b.2.2 with ⟨hb1, hb2⟩ | ⟨hb1, hb2⟩
    · refine ⟨by change a.1.1.symm (b.1.1 1) = 1; rw [hb1]; exact (Equiv.symm_apply_eq a.1.1).mpr ha1.symm,
              by change a.1.1.symm (b.1.1 2) = 2; rw [hb2]; exact (Equiv.symm_apply_eq a.1.1).mpr ha2.symm⟩
    · exfalso; dsimp only [f] at hab; simp [ha1, hb1] at hab
    · exfalso; dsimp only [f] at hab; simp [ha1, hb1] at hab
    · refine ⟨by change a.1.1.symm (b.1.1 1) = 1; rw [hb1]; exact (Equiv.symm_apply_eq a.1.1).mpr ha1.symm,
              by change a.1.1.symm (b.1.1 2) = 2; rw [hb2]; exact (Equiv.symm_apply_eq a.1.1).mpr ha2.symm⟩)
  have hK_le : Fintype.card K ≤ Fintype.card S12 := by
    let emb : K → S12 := fun x => ⟨⟨⟨x.1.1, x.1.2.1⟩, x.2.1⟩, x.2.2⟩
    have hinj : Function.Injective emb := fun a b h =>
      Subtype.ext (Subtype.ext (congrArg (fun p : S12 => p.1.1.1) h))
    exact Fintype.card_le_of_injective emb hinj
  rw [Fintype.card_fin] at hle
  omega

private def invM3 : Fin 9 → Fin 9 → ZMod 2 := fun a c =>
  match a.val, c.val with
  | 0, 0 => 1
  | 1, 1 => 1
  | 2, 0 | 2, 2 | 2, 6 | 2, 7 => 1
  | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 6 | 3, 8 => 1
  | 4, 0 | 4, 2 | 4, 3 | 4, 4 | 4, 5 | 4, 6 => 1
  | 5, 2 => 1
  | 6, 3 => 1
  | 7, 4 => 1
  | 8, 5 => 1
  | _, _ => 0

private lemma card_orbCross3_ge : 1457280 ≤ (orbCross (wordAut 3)).card := by
  let v3 : Leech24 := (wordAut 3).toAddEquiv (e8Leech (shapeRepIdx 3))
  let H3 : Subgroup G24Aut :=
    { carrier := { σ | (∀ x ∈ o3Finset, σ.1 x ∈ o3Finset) ∧
        (σ.1 0 = 0 ∧ σ.1 8 = 8 ∨ σ.1 0 = 8 ∧ σ.1 8 = 0) }
      one_mem' := ⟨fun _ hx => hx, Or.inl ⟨rfl, rfl⟩⟩
      mul_mem' := fun {a b} ha hb => ⟨fun x hx => ha.1 _ (hb.1 x hx), by
        rcases ha.2 with ⟨ha0, ha8⟩ | ⟨ha0, ha8⟩ <;> rcases hb.2 with ⟨hb0, hb8⟩ | ⟨hb0, hb8⟩
        · exact Or.inl ⟨by change a.1 (b.1 0) = 0; rw [hb0, ha0], by change a.1 (b.1 8) = 8; rw [hb8, ha8]⟩
        · exact Or.inr ⟨by change a.1 (b.1 0) = 8; rw [hb0, ha8], by change a.1 (b.1 8) = 0; rw [hb8, ha0]⟩
        · exact Or.inr ⟨by change a.1 (b.1 0) = 8; rw [hb0, ha0], by change a.1 (b.1 8) = 0; rw [hb8, ha8]⟩
        · exact Or.inl ⟨by change a.1 (b.1 0) = 0; rw [hb0, ha8], by change a.1 (b.1 8) = 8; rw [hb8, ha0]⟩⟩
      inv_mem' := fun {a} ha => ⟨fun x hx => by
        have hsub : Finset.image a.1 o3Finset ⊆ o3Finset := by
          intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact ha.1 z hz
        have hcard : (Finset.image a.1 o3Finset).card = o3Finset.card :=
          Finset.card_image_of_injective _ a.1.injective
        have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
        rw [← heq] at hx; rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
        have : a.1.symm x = z := by rw [← hza]; simp
        simpa [this] using hz, by
        rcases ha.2 with ⟨ha0, ha8⟩ | ⟨ha0, ha8⟩
        · exact Or.inl ⟨(Equiv.symm_apply_eq a.1).mpr ha0.symm, (Equiv.symm_apply_eq a.1).mpr ha8.symm⟩
        · exact Or.inr ⟨(Equiv.symm_apply_eq a.1).mpr ha8.symm, (Equiv.symm_apply_eq a.1).mpr ha0.symm⟩⟩ }
  have : Fintype H3 := Fintype.ofFinite H3
  have hH3_card : Fintype.card H3 ≤ 2688 := by
    obtain ⟨g, hg, _⟩ := mkG24AutExact arrP_O3 arrP_O3_ok.1
    have hg_map : ∀ j : Fin 24, j ∈ o0PtsFinset ↔ g.1 j ∈ o3Finset := by
      intro j; rw [hg j]; exact arrP_O3_ok.2.1 j
    have hg1 : g.1 1 = 0 := by rw [hg]; exact arrP_O3_ok.2.2.1
    have hg2 : g.1 2 = 8 := by rw [hg]; exact arrP_O3_ok.2.2.2
    have heq := card_conj_eq H3 StabO0_12 g (by
      intro σ
      constructor
      · rintro ⟨ho3, h08⟩
        refine ⟨g24Aut_mem_stabO0_of_pts _ (fun j hj => ?_), ?_⟩
        · have hgj : g.1 j ∈ o3Finset := (hg_map j).mp hj
          have hsg : σ.1 (g.1 j) ∈ o3Finset := ho3 _ hgj
          exact (hg_map _).mpr (by simpa using hsg)
        · rcases h08 with ⟨h0, h8⟩ | ⟨h0, h8⟩
          · exact Or.inl ⟨by change g.1.symm (σ.1 (g.1 1)) = 1; rw [hg1, h0, ← hg1]; simp,
                          by change g.1.symm (σ.1 (g.1 2)) = 2; rw [hg2, h8, ← hg2]; simp⟩
          · exact Or.inr ⟨by change g.1.symm (σ.1 (g.1 1)) = 2; rw [hg1, h0, ← hg2]; simp,
                          by change g.1.symm (σ.1 (g.1 2)) = 1; rw [hg2, h8, ← hg1]; simp⟩
      · rintro ⟨ho0, h12⟩
        refine ⟨fun y hy => ?_, ?_⟩
        · let j := g.1.symm y
          have hgj : g.1 j = y := Equiv.apply_symm_apply _ y
          have hj : j ∈ o0PtsFinset := (hg_map j).mpr (by rwa [hgj])
          have hkj : g.1.symm (σ.1 (g.1 j)) ∈ o0PtsFinset := by
            rw [← o0Code_iff_mem]
            have h1 := ho0 (g.1.symm (σ.1 (g.1 j)))
            change o0Code (g.1.symm (σ.1.symm (g.1 (g.1.symm (σ.1 (g.1 j)))))) = _ at h1
            simp only [Equiv.apply_symm_apply, Equiv.symm_apply_apply] at h1
            rw [← h1]; exact (o0Code_iff_mem j).mpr hj
          have := (hg_map _).mp hkj
          simpa [hgj] using this
        · rcases h12 with ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact Or.inl ⟨by have := congrArg g.1 h1; simpa [hg1] using this,
                          by have := congrArg g.1 h2; simpa [hg2] using this⟩
          · exact Or.inr ⟨by have := congrArg g.1 h1; simpa [hg1, hg2] using this,
                          by have := congrArg g.1 h2; simpa [hg1, hg2] using this⟩)
    rw [heq]; exact card_stab_O0_12set_le
  have hv3_4 : ∀ j : Fin 24, |v3.1 j| = 4 ↔ j = 0 ∨ j = 8 := by
    have h : ∀ j : Fin 24, |evalWord 3 (e8Vec (shapeRepIdx 3)) j| = 4 ↔ j = 0 ∨ j = 8 := by decide +kernel
    intro j; simpa only [v3, wordAut_apply, e8Leech_val] using h j
  have hv3_2 : ∀ j : Fin 24, |v3.1 j| = 2 ↔ j ∈ o3Finset := by
    have h : ∀ j : Fin 24, |evalWord 3 (e8Vec (shapeRepIdx 3)) j| = 2 ↔ j ∈ o3Finset := by decide +kernel
    intro j; simpa only [v3, wordAut_apply, e8Leech_val] using h j
  let rows3 : Fin 9 → Fin 12 := ![0, 1, 2, 3, 6, 8, 9, 10, 11]
  let cols3 : Fin 9 → Fin 24 := ![0, 1, 8, 9, 10, 11, 12, 14, 15]
  obtain ⟨signW, hsign⟩ := signBasis_of_inv v3.1 rows3 cols3 invM3
    (by intro c; have h : ∀ c : Fin 9, evalWord 3 (e8Vec (shapeRepIdx 3)) (cols3 c) ≠ 0 := by decide +kernel
        simpa only [v3, wordAut_apply, e8Leech_val] using h c)
    (by decide +kernel)
  have horb := orbit_vec_card_ge v3 H3 (by
    intro σ hσ
    refine ⟨fun x hx => ?_, ?_⟩
    · have h1 := hσ (σ.1 x); simp only [Equiv.symm_apply_apply] at h1
      exact (hv3_2 (σ.1 x)).mp (h1.symm.trans ((hv3_2 x).mpr hx))
    · have h0 : σ.1 0 = 0 ∨ σ.1 0 = 8 := by
        have h1 := hσ (σ.1 0); simp only [Equiv.symm_apply_apply] at h1
        exact (hv3_4 (σ.1 0)).mp (h1.symm.trans ((hv3_4 0).mpr (Or.inl rfl)))
      have h8 : σ.1 8 = 0 ∨ σ.1 8 = 8 := by
        have h1 := hσ (σ.1 8); simp only [Equiv.symm_apply_apply] at h1
        exact (hv3_4 (σ.1 8)).mp (h1.symm.trans ((hv3_4 8).mpr (Or.inr rfl)))
      have hne : σ.1 0 ≠ σ.1 8 := σ.1.injective.ne (by decide)
      rcases h0 with h0 | h0 <;> rcases h8 with h8 | h8
      · exact absurd (h0.trans h8.symm) hne
      · exact Or.inl ⟨h0, h8⟩
      · exact Or.inr ⟨h0, h8⟩
      · exact absurd (h0.trans h8.symm) hne) signW hsign
  have hB : Fintype.card (Fin 9 → ZMod 2) = 512 := by
    rw [Fintype.card_fun, ZMod.card, Fintype.card_fin]; decide
  rw [hB, card_g24Aut_eq] at horb
  have hdc := card_orbVec_le_mul_orbCross 3
  change (orbVec v3).card ≤ 2 * 16 * (orbCross (wordAut 3)).card at hdc
  have hvec : 46632960 ≤ (orbVec v3).card := by nlinarith
  omega

/-! #### Orbit 4 (`X_4`): `|OrbCross(w4)| ≥ 4,145,152` -/

private def arrP_T4 : Array Nat :=
  #[8, 0, 7, 1, 2, 3, 4, 15, 6, 11, 18, 10, 21, 13, 12, 17, 23, 5, 16, 19, 9, 20, 14, 22]

private lemma arrP_T4_ok :
    checkArrG24AutBool arrP_T4 = true ∧
    g24ArrPermFn arrP_T4 0 = 8 ∧ g24ArrPermFn arrP_T4 1 = 0 ∧ g24ArrPermFn arrP_T4 2 = 7 := by
  decide +kernel

private lemma card_orbCross4_ge : 4145152 ≤ (orbCross (wordAut 4)).card := by
  let v4 : Leech24 := (wordAut 4).toAddEquiv (e8Leech (shapeRepIdx 4))
  let H4 : Subgroup G24Aut :=
    { carrier := { σ | σ.1 8 = 8 ∧ (σ.1 0 = 0 ∧ σ.1 7 = 7 ∨ σ.1 0 = 7 ∧ σ.1 7 = 0) }
      one_mem' := ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩
      mul_mem' := fun {a b} ha hb => ⟨by change a.1 (b.1 8) = 8; rw [hb.1, ha.1], by
        rcases ha.2 with ⟨ha0, ha7⟩ | ⟨ha0, ha7⟩ <;> rcases hb.2 with ⟨hb0, hb7⟩ | ⟨hb0, hb7⟩
        · exact Or.inl ⟨by change a.1 (b.1 0) = 0; rw [hb0, ha0], by change a.1 (b.1 7) = 7; rw [hb7, ha7]⟩
        · exact Or.inr ⟨by change a.1 (b.1 0) = 7; rw [hb0, ha7], by change a.1 (b.1 7) = 0; rw [hb7, ha0]⟩
        · exact Or.inr ⟨by change a.1 (b.1 0) = 7; rw [hb0, ha0], by change a.1 (b.1 7) = 0; rw [hb7, ha7]⟩
        · exact Or.inl ⟨by change a.1 (b.1 0) = 0; rw [hb0, ha7], by change a.1 (b.1 7) = 7; rw [hb7, ha0]⟩⟩
      inv_mem' := fun {a} ha => ⟨(Equiv.symm_apply_eq a.1).mpr ha.1.symm, by
        rcases ha.2 with ⟨ha0, ha7⟩ | ⟨ha0, ha7⟩
        · exact Or.inl ⟨(Equiv.symm_apply_eq a.1).mpr ha0.symm, (Equiv.symm_apply_eq a.1).mpr ha7.symm⟩
        · exact Or.inr ⟨(Equiv.symm_apply_eq a.1).mpr ha7.symm, (Equiv.symm_apply_eq a.1).mpr ha0.symm⟩⟩ }
  have : Fintype H4 := Fintype.ofFinite H4
  have hH4_card : Fintype.card H4 ≤ 40320 := by
    obtain ⟨g, hg, _⟩ := mkG24AutExact arrP_T4 arrP_T4_ok.1
    have hg0 : g.1 0 = 8 := by rw [hg]; exact arrP_T4_ok.2.1
    have hg1 : g.1 1 = 0 := by rw [hg]; exact arrP_T4_ok.2.2.1
    have hg2 : g.1 2 = 7 := by rw [hg]; exact arrP_T4_ok.2.2.2
    let K : Subgroup G24Aut :=
      { carrier := { σ | σ.1 0 = 0 ∧ (σ.1 1 = 1 ∧ σ.1 2 = 2 ∨ σ.1 1 = 2 ∧ σ.1 2 = 1) }
        one_mem' := ⟨rfl, Or.inl ⟨rfl, rfl⟩⟩
        mul_mem' := fun {a b} ha hb => ⟨by change a.1 (b.1 0) = 0; rw [hb.1, ha.1], by
          rcases ha.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;> rcases hb.2 with ⟨hb1, hb2⟩ | ⟨hb1, hb2⟩
          · exact Or.inl ⟨by change a.1 (b.1 1) = 1; rw [hb1, ha1], by change a.1 (b.1 2) = 2; rw [hb2, ha2]⟩
          · exact Or.inr ⟨by change a.1 (b.1 1) = 2; rw [hb1, ha2], by change a.1 (b.1 2) = 1; rw [hb2, ha1]⟩
          · exact Or.inr ⟨by change a.1 (b.1 1) = 2; rw [hb1, ha1], by change a.1 (b.1 2) = 1; rw [hb2, ha2]⟩
          · exact Or.inl ⟨by change a.1 (b.1 1) = 1; rw [hb1, ha2], by change a.1 (b.1 2) = 2; rw [hb2, ha1]⟩⟩
        inv_mem' := fun {a} ha => ⟨(Equiv.symm_apply_eq a.1).mpr ha.1.symm, by
          rcases ha.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩
          · exact Or.inl ⟨(Equiv.symm_apply_eq a.1).mpr ha1.symm, (Equiv.symm_apply_eq a.1).mpr ha2.symm⟩
          · exact Or.inr ⟨(Equiv.symm_apply_eq a.1).mpr ha2.symm, (Equiv.symm_apply_eq a.1).mpr ha1.symm⟩⟩ }
    have : Fintype K := Fintype.ofFinite K
    have heq := card_conj_eq H4 K g (by
      intro σ
      constructor
      · rintro ⟨h8, h07⟩
        refine ⟨by change g.1.symm (σ.1 (g.1 0)) = 0; rw [hg0, h8, ← hg0]; simp, ?_⟩
        rcases h07 with ⟨h0, h7⟩ | ⟨h0, h7⟩
        · exact Or.inl ⟨by change g.1.symm (σ.1 (g.1 1)) = 1; rw [hg1, h0, ← hg1]; simp,
                        by change g.1.symm (σ.1 (g.1 2)) = 2; rw [hg2, h7, ← hg2]; simp⟩
        · exact Or.inr ⟨by change g.1.symm (σ.1 (g.1 1)) = 2; rw [hg1, h0, ← hg2]; simp,
                        by change g.1.symm (σ.1 (g.1 2)) = 1; rw [hg2, h7, ← hg1]; simp⟩
      · rintro ⟨h0, h12⟩
        refine ⟨by have := congrArg g.1 h0; simpa [hg0] using this, ?_⟩
        rcases h12 with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact Or.inl ⟨by have := congrArg g.1 h1; simpa [hg1] using this,
                        by have := congrArg g.1 h2; simpa [hg2] using this⟩
        · exact Or.inr ⟨by have := congrArg g.1 h1; simpa [hg1, hg2] using this,
                        by have := congrArg g.1 h2; simpa [hg1, hg2] using this⟩)
    rw [heq]
    let P : Subgroup K :=
      { carrier := { σ | σ.1.1 1 = 1 ∧ σ.1.1 2 = 2 }
        one_mem' := ⟨rfl, rfl⟩
        mul_mem' := fun {a b} ha hb =>
          ⟨by change a.1.1 (b.1.1 1) = 1; rw [hb.1, ha.1], by change a.1.1 (b.1.1 2) = 2; rw [hb.2, ha.2]⟩
        inv_mem' := fun {a} ha =>
          ⟨(Equiv.symm_apply_eq a.1.1).mpr ha.1.symm, (Equiv.symm_apply_eq a.1.1).mpr ha.2.symm⟩ }
    have : Fintype P := Fintype.ofFinite P
    let f : K → Fin 2 := fun σ => if σ.1.1 1 = 1 then 0 else 1
    have hle := card_le_of_fiber_subgroup P f (by
      intro a b hab
      rcases a.2.2 with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;> rcases b.2.2 with ⟨hb1, hb2⟩ | ⟨hb1, hb2⟩
      · refine ⟨by change a.1.1.symm (b.1.1 1) = 1; rw [hb1]; exact (Equiv.symm_apply_eq a.1.1).mpr ha1.symm,
                by change a.1.1.symm (b.1.1 2) = 2; rw [hb2]; exact (Equiv.symm_apply_eq a.1.1).mpr ha2.symm⟩
      · exfalso; dsimp only [f] at hab; simp [ha1, hb1] at hab
      · exfalso; dsimp only [f] at hab; simp [ha1, hb1] at hab
      · refine ⟨by change a.1.1.symm (b.1.1 1) = 1; rw [hb1]; exact (Equiv.symm_apply_eq a.1.1).mpr ha1.symm,
                by change a.1.1.symm (b.1.1 2) = 2; rw [hb2]; exact (Equiv.symm_apply_eq a.1.1).mpr ha2.symm⟩)
    have hP_le : Fintype.card P ≤ Fintype.card (G24PtStab 3) := by
      let emb : P → G24PtStab 3 := fun x => ⟨x.1.1, fun j hj => by
        rcases (by omega : j.val = 0 ∨ j.val = 1 ∨ j.val = 2) with hv | hv | hv
        · have hj0 : j = 0 := Fin.ext hv; rw [hj0]; exact x.1.2.1
        · have hj1 : j = 1 := Fin.ext hv; rw [hj1]; exact x.2.1
        · have hj2 : j = 2 := Fin.ext hv; rw [hj2]; exact x.2.2⟩
      have hinj : Function.Injective emb := fun a b h =>
        Subtype.ext (Subtype.ext (congrArg (fun p : G24PtStab 3 => p.1) h))
      exact Fintype.card_le_of_injective emb hinj
    have ⟨h0, h1, h2, _, _⟩ := card_chain_bounds
    rw [card_g24Aut_eq] at h0
    have hpt3 : Fintype.card (G24PtStab 3) ≤ 20160 := by omega
    rw [Fintype.card_fin] at hle
    omega
  have hv4_5 : ∀ j : Fin 24, |v4.1 j| = 5 ↔ j = 8 := by
    have h : ∀ j : Fin 24, |evalWord 4 (e8Vec (shapeRepIdx 4)) j| = 5 ↔ j = 8 := by decide +kernel
    intro j; simpa only [v4, wordAut_apply, e8Leech_val] using h j
  have hv4_3 : ∀ j : Fin 24, |v4.1 j| = 3 ↔ j = 0 ∨ j = 7 := by
    have h : ∀ j : Fin 24, |evalWord 4 (e8Vec (shapeRepIdx 4)) j| = 3 ↔ j = 0 ∨ j = 7 := by decide +kernel
    intro j; simpa only [v4, wordAut_apply, e8Leech_val] using h j
  have hv4_all_nz : ∀ j : Fin 24, v4.1 j ≠ 0 := by
    have h : ∀ j : Fin 24, evalWord 4 (e8Vec (shapeRepIdx 4)) j ≠ 0 := by decide +kernel
    intro j; simpa only [v4, wordAut_apply, e8Leech_val] using h j
  have horb := orbit_vec_card_ge v4 H4 (by
    intro σ hσ
    refine ⟨?_, ?_⟩
    · have h1 := hσ (σ.1 8); simp only [Equiv.symm_apply_apply] at h1
      exact (hv4_5 (σ.1 8)).mp (h1.symm.trans ((hv4_5 8).mpr rfl))
    · have h0 : σ.1 0 = 0 ∨ σ.1 0 = 7 := by
        have h1 := hσ (σ.1 0); simp only [Equiv.symm_apply_apply] at h1
        exact (hv4_3 (σ.1 0)).mp (h1.symm.trans ((hv4_3 0).mpr (Or.inl rfl)))
      have h7 : σ.1 7 = 0 ∨ σ.1 7 = 7 := by
        have h1 := hσ (σ.1 7); simp only [Equiv.symm_apply_apply] at h1
        exact (hv4_3 (σ.1 7)).mp (h1.symm.trans ((hv4_3 7).mpr (Or.inr rfl)))
      have hne : σ.1 0 ≠ σ.1 7 := σ.1.injective.ne (by decide)
      rcases h0 with h0 | h0 <;> rcases h7 with h7 | h7
      · exact absurd (h0.trans h7.symm) hne
      · exact Or.inl ⟨h0, h7⟩
      · exact Or.inr ⟨h0, h7⟩
      · exact absurd (h0.trans h7.symm) hne)
    (id : { c : Fin 24 → ZMod 2 // InG24 c } → { c : Fin 24 → ZMod 2 // InG24 c })
    (fun c₁ c₂ h => Subtype.ext (funext fun j => h j (hv4_all_nz j)))
  rw [card_g24, card_g24Aut_eq] at horb
  have hdc := card_orbVec_le_mul_orbCross 4
  change (orbVec v4).card ≤ 2 * 3 * (orbCross (wordAut 4)).card at hdc
  have hvec : 24870912 ≤ (orbVec v4).card := by nlinarith
  omega

/-! #### Orbit 5 (`X_5`): `|OrbCross(w5)| ≥ 2,637,824` (Zero-DFS `D_5` Stabilizer Bound `≤ 7,920`!) -/

private def d5Finset : Finset (Fin 24) := {1, 2, 3, 4, 5, 8, 11, 13, 16, 17, 19, 21}
private def d5cFinset : Finset (Fin 24) := {0, 6, 7, 9, 10, 12, 14, 15, 18, 20, 22, 23}
private def rem6Finset : Finset (Fin 24) := {14, 15, 18, 20, 22, 23}

/-- The 4 involutions `τ_0..τ_3` on `rem6` induced by the 12 octads meeting `D5c` in 6 points. -/
private def tauRem6 (k : Fin 4) (x : Fin 24) : Fin 24 :=
  match k.val, x.val with
  | 0, 14 => 23 | 0, 23 => 14 | 0, 15 => 18 | 0, 18 => 15 | 0, 20 => 22 | 0, 22 => 20
  | 1, 14 => 15 | 1, 15 => 14 | 1, 18 => 22 | 1, 22 => 18 | 1, 20 => 23 | 1, 23 => 20
  | 2, 14 => 18 | 2, 18 => 14 | 2, 15 => 20 | 2, 20 => 15 | 2, 22 => 23 | 2, 23 => 22
  | 3, 14 => 22 | 3, 22 => 14 | 3, 15 => 23 | 3, 23 => 15 | 3, 18 => 20 | 3, 20 => 18
  | _, _ => x

/-- Explicit octad 12-bit mask `O_{k, x}` containing `fix4(k) ∪ {x, tauRem6 k x}` inside `D5c`. -/
private def octTauMask (k : Fin 4) (x : Fin 24) : Nat :=
  match k.val, x.val with
  | 0, 14 | 0, 23 => 1611
  | 0, 15 | 0, 18 => 1633
  | 0, 20 | 0, 22 => 1605
  | 1, 14 | 1, 15 => 1728
  | 1, 18 | 1, 22 => 1746
  | 1, 20 | 1, 23 => 1760
  | 2, 14 | 2, 18 => 1669
  | 2, 15 | 2, 20 => 1667
  | 2, 22 | 2, 23 => 1665
  | 3, 14 | 3, 22 => 1249
  | 3, 15 | 3, 23 => 1237
  | _, _ => 1225

private def fix4Set (k : Fin 4) : Finset (Fin 24) :=
  match k.val with
  | 0 => {0, 6, 9, 10}
  | 1 => {7, 6, 9, 10}
  | 2 => {7, 0, 9, 10}
  | _ => {7, 0, 6, 10}

private def oct62Masks : List Nat := [4033, 581, 1161, 1105, 744, 451, 1669, 1624]

private lemma d5_check1 :
    ∀ j ∈ d5cFinset, (g24WordMaskW24 4033).get j = true ↔ j ∈ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24)) := by
  decide +kernel

private lemma d5_check2a :
    ∀ k : Fin 4, ∀ x ∈ rem6Finset,
      (g24WordMaskW24 (octTauMask k x)).wt = 8 ∧
      tauRem6 k x ∈ rem6Finset ∧
      tauRem6 k x ≠ x := by
  decide +kernel

private lemma d5_check2b :
    ∀ k : Fin 4, ∀ x ∈ rem6Finset, ∀ j ∈ d5cFinset,
      (g24WordMaskW24 (octTauMask k x)).get j = true ↔
        j ∈ fix4Set k ∨ j = x ∨ j = tauRem6 k x := by
  decide +kernel

private lemma d5_check3 :
    ∀ y ∈ rem6Finset,
      tauRem6 2 y = tauRem6 0 (tauRem6 1 y) →
      tauRem6 3 y = tauRem6 1 (tauRem6 2 y) → y = 14 := by
  decide +kernel

private lemma d5_check4 :
    ∀ m ∈ oct62Masks,
      (g24WordMaskW24 m).wt = 8 ∧
      5 ≤ (d5cFinset.filter (fun j : Fin 24 => (g24WordMaskW24 m).get j)).card := by
  decide +kernel

private lemma d5_check5 :
    ∀ a ∈ d5Finset, ∀ b ∈ d5Finset, a ≠ b →
      ∃ m ∈ oct62Masks, (g24WordMaskW24 m).get a ≠ (g24WordMaskW24 m).get b := by
  decide +kernel

private lemma d5_octad_checks :
    (∀ j ∈ d5cFinset, (g24WordMaskW24 4033).get j = true ↔ j ∈ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24))) ∧
    (∀ k : Fin 4, ∀ x ∈ rem6Finset,
      (g24WordMaskW24 (octTauMask k x)).wt = 8 ∧
      tauRem6 k x ∈ rem6Finset ∧
      tauRem6 k x ≠ x ∧
      (∀ j ∈ d5cFinset, (g24WordMaskW24 (octTauMask k x)).get j = true ↔
        j ∈ fix4Set k ∨ j = x ∨ j = tauRem6 k x)) ∧
    (∀ y ∈ rem6Finset,
      tauRem6 2 y = tauRem6 0 (tauRem6 1 y) →
      tauRem6 3 y = tauRem6 1 (tauRem6 2 y) → y = 14) ∧
    (∀ m ∈ oct62Masks,
      (g24WordMaskW24 m).wt = 8 ∧
      5 ≤ (d5cFinset.filter (fun j : Fin 24 => (g24WordMaskW24 m).get j)).card) ∧
    (∀ a ∈ d5Finset, ∀ b ∈ d5Finset, a ≠ b →
      ∃ m ∈ oct62Masks, (g24WordMaskW24 m).get a ≠ (g24WordMaskW24 m).get b) :=
  ⟨d5_check1, fun k x hx => ⟨(d5_check2a k x hx).1, (d5_check2a k x hx).2.1, (d5_check2a k x hx).2.2, d5_check2b k x hx⟩,
   d5_check3, d5_check4, d5_check5⟩

private lemma rem6_sub_d5c : ∀ x ∈ rem6Finset, x ∈ d5cFinset := by decide +kernel
private lemma rem6_disj_six : ∀ x ∈ rem6Finset, x ∉ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24)) := by decide +kernel
private lemma fix4_sub_d5c : ∀ (k : Fin 4) (j : Fin 24), j ∈ fix4Set k → j ∈ d5cFinset := by decide +kernel
private lemma zmod2_eq_one_of_ne_zero {v : ZMod 2} (h : v ≠ 0) : v = 1 := by revert v h; decide +kernel

private lemma d5c_codeword_prop :
    (∀ j : Fin 24, (g24WordMaskW24 2366).get j = true ↔ j ∈ d5Finset) ∧
    (∀ j : Fin 24, j ∈ d5Finset ↔ j ∉ d5cFinset) := by
  decide +kernel

/-- Pure-algebraic proof: if `σ ∈ G24Aut` stabilizes `D5` and fixes `{7, 0, 6, 9, 10}`, then `σ = 1`! -/
private lemma stabD5_fix5_eq_one (σ : G24Aut)
    (hD5 : ∀ j ∈ d5Finset, σ.1 j ∈ d5Finset)
    (h7 : σ.1 7 = 7) (h0 : σ.1 0 = 0) (h6 : σ.1 6 = 6) (h9 : σ.1 9 = 9) (h10 : σ.1 10 = 10) :
    σ = 1 := by
  have hD5c : ∀ j ∈ d5cFinset, σ.1 j ∈ d5cFinset := by
    intro j hj
    have hnot : j ∉ d5Finset := fun h => (d5c_codeword_prop.2 j).mp h hj
    have hsub : Finset.image σ.1 d5Finset ⊆ d5Finset := by
      intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact hD5 z hz
    have hcard : (Finset.image σ.1 d5Finset).card = d5Finset.card :=
      Finset.card_image_of_injective _ σ.1.injective
    have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
    by_contra hnotc
    have hin : σ.1 j ∈ d5Finset := (d5c_codeword_prop.2 (σ.1 j)).mpr hnotc
    rw [← heq] at hin
    rcases Finset.mem_image.mp hin with ⟨z, hz, hzj⟩
    exact hnot (σ.1.injective hzj ▸ hz)
  have hfix5 : ∀ j ∈ ({7, 0, 6, 9, 10} : Finset (Fin 24)), σ.1 j = j := by
    intro j hj; simp only [Finset.mem_insert, Finset.mem_singleton] at hj
    rcases hj with rfl | rfl | rfl | rfl | rfl <;> assumption
  -- Step 1: O0 (4033) contains {7, 0, 6, 9, 10} (5 pts) → σ fixes O0 → σ fixes 12!
  have hfixO0 : (fun j => g24Code 4033 (σ.1.symm j)) = g24Code 4033 := by
    apply g24_octad_unique_of_5
      (σ.2 _ (g24Code_mem 4033)) (by rw [hammingWeight_perm]; exact o0Code_wt)
      (g24Code_mem 4033) o0Code_wt ({7, 0, 6, 9, 10} : Finset (Fin 24)) (by decide +kernel)
    · intro j hj
      rw [g24Code_ne_zero_iff]
      have hsym : σ.1.symm j = j := (Equiv.symm_apply_eq σ.1).mpr (hfix5 j hj).symm
      rw [hsym]
      have h1 : ∀ j ∈ ({7, 0, 6, 9, 10} : Finset (Fin 24)), (g24WordMaskW24 4033).get j = true := by decide +kernel
      exact h1 j hj
    · intro j hj
      rw [g24Code_ne_zero_iff]
      have h1 : ∀ j ∈ ({7, 0, 6, 9, 10} : Finset (Fin 24)), (g24WordMaskW24 4033).get j = true := by decide +kernel
      exact h1 j hj
  have h12 : σ.1 12 = 12 := by
    have hmem : σ.1 12 ∈ d5cFinset := hD5c 12 (by decide +kernel)
    have hbit : (g24WordMaskW24 4033).get (σ.1 12) = true := by
      rw [← g24Code_ne_zero_iff, ← congrFun hfixO0 (σ.1 12), Equiv.symm_apply_apply, g24Code_ne_zero_iff]
      decide +kernel
    have h6set := (d5_octad_checks.1 (σ.1 12) hmem).mp hbit
    simp only [Finset.mem_insert, Finset.mem_singleton] at h6set
    rcases h6set with heq | heq | heq | heq | heq | heq
    · exact absurd (σ.1.injective (heq.trans h7.symm)) (by decide)
    · exact absurd (σ.1.injective (heq.trans h0.symm)) (by decide)
    · exact absurd (σ.1.injective (heq.trans h6.symm)) (by decide)
    · exact absurd (σ.1.injective (heq.trans h9.symm)) (by decide)
    · exact absurd (σ.1.injective (heq.trans h10.symm)) (by decide)
    · exact heq
  -- Step 2: σ preserves rem6 and commutes with tauRem6 k for k = 0..3!
  have hrem6 : ∀ x ∈ rem6Finset, σ.1 x ∈ rem6Finset := by
    intro x hx
    have hxc : σ.1 x ∈ d5cFinset := hD5c x (rem6_sub_d5c x hx)
    have hnot6 : σ.1 x ∉ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24)) := by
      intro hmem; simp only [Finset.mem_insert, Finset.mem_singleton] at hmem
      have hxn : x ∉ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24)) := rem6_disj_six x hx
      rcases hmem with heq | heq | heq | heq | heq | heq
      · exact hxn (by rw [σ.1.injective (heq.trans h7.symm)]; decide)
      · exact hxn (by rw [σ.1.injective (heq.trans h0.symm)]; decide)
      · exact hxn (by rw [σ.1.injective (heq.trans h6.symm)]; decide)
      · exact hxn (by rw [σ.1.injective (heq.trans h9.symm)]; decide)
      · exact hxn (by rw [σ.1.injective (heq.trans h10.symm)]; decide)
      · exact hxn (by rw [σ.1.injective (heq.trans h12.symm)]; decide)
    have hiff : ∀ y ∈ d5cFinset, y ∉ ({7, 0, 6, 9, 10, 12} : Finset (Fin 24)) → y ∈ rem6Finset := by decide +kernel
    exact hiff (σ.1 x) hxc hnot6
  have hcomm : ∀ (k : Fin 4) (x : Fin 24), x ∈ rem6Finset → σ.1 (tauRem6 k x) = tauRem6 k (σ.1 x) := by
    intro k x hx
    have hsx : σ.1 x ∈ rem6Finset := hrem6 x hx
    have hck1 := d5_octad_checks.2.1 k x hx
    have hck2 := d5_octad_checks.2.1 k (σ.1 x) hsx
    let m1 := octTauMask k x
    let m2 := octTauMask k (σ.1 x)
    let S5 := insert (σ.1 x) (fix4Set k)
    have hfix4_sub : ∀ j ∈ fix4Set k, σ.1 j = j := by
      intro j hj
      have hsub : ∀ (k : Fin 4) (j : Fin 24), j ∈ fix4Set k → j ∈ ({7, 0, 6, 9, 10} : Finset (Fin 24)) := by
        decide +kernel
      exact hfix5 j (hsub k j hj)
    have hS5_card : S5.card = 5 := by
      have h4card : ∀ k : Fin 4, (fix4Set k).card = 4 := by decide +kernel
      have hnot : σ.1 x ∉ fix4Set k := by
        have h : ∀ (k : Fin 4) (y : Fin 24), y ∈ rem6Finset → y ∉ fix4Set k := by decide +kernel
        exact h k (σ.1 x) hsx
      rw [Finset.card_insert_of_notMem hnot, h4card k]
    have hoct_eq : (fun j => g24Code m1 (σ.1.symm j)) = g24Code m2 := by
      apply g24_octad_unique_of_5
        (σ.2 _ (g24Code_mem m1)) (by rw [hammingWeight_perm, g24Code_wt]; exact hck1.1)
        (g24Code_mem m2) (by rw [g24Code_wt]; exact hck2.1)
        S5 (by omega)
      · intro j hj
        rw [g24Code_ne_zero_iff]
        simp only [S5, Finset.mem_insert] at hj
        rcases hj with rfl | hj4
        · simp only [Equiv.symm_apply_apply]
          exact (hck1.2.2.2 x (rem6_sub_d5c x hx)).mpr (Or.inr (Or.inl rfl))
        · have hsym : σ.1.symm j = j := (Equiv.symm_apply_eq σ.1).mpr (hfix4_sub j hj4).symm
          rw [hsym]
          exact (hck1.2.2.2 j (fix4_sub_d5c k j hj4)).mpr (Or.inl hj4)
      · intro j hj
        rw [g24Code_ne_zero_iff]
        simp only [S5, Finset.mem_insert] at hj
        rcases hj with rfl | hj4
        · exact (hck2.2.2.2 (σ.1 x) (rem6_sub_d5c (σ.1 x) hsx)).mpr (Or.inr (Or.inl rfl))
        · exact (hck2.2.2.2 j (fix4_sub_d5c k j hj4)).mpr (Or.inl hj4)
    have ht_rem : tauRem6 k x ∈ rem6Finset := hck1.2.1
    have hst_rem : σ.1 (tauRem6 k x) ∈ rem6Finset := hrem6 _ ht_rem
    have hst_c : σ.1 (tauRem6 k x) ∈ d5cFinset := rem6_sub_d5c _ hst_rem
    have ht_c : tauRem6 k x ∈ d5cFinset := rem6_sub_d5c _ ht_rem
    have hbit : (g24WordMaskW24 m2).get (σ.1 (tauRem6 k x)) = true := by
      rw [← g24Code_ne_zero_iff, ← congrFun hoct_eq (σ.1 (tauRem6 k x)), Equiv.symm_apply_apply, g24Code_ne_zero_iff]
      exact (hck1.2.2.2 _ ht_c).mpr (Or.inr (Or.inr rfl))
    rcases (hck2.2.2.2 _ hst_c).mp hbit with h4 | hxeq | hteq
    · exfalso
      have hdisj : ∀ (k : Fin 4) (y : Fin 24), y ∈ rem6Finset → y ∉ fix4Set k := by decide +kernel
      exact hdisj k _ hst_rem h4
    · exfalso; exact hck1.2.2.1 (σ.1.injective hxeq)
    · exact hteq
  -- Step 3: σ 14 = 14 → σ fixes all of rem6 → σ fixes all 12 pts of D5c!
  have h14 : σ.1 14 = 14 := by
    have hs14 : σ.1 14 ∈ rem6Finset := hrem6 14 (by decide +kernel)
    apply d5_octad_checks.2.2.1 (σ.1 14) hs14
    · have h1 := hcomm 2 14 (by decide +kernel)
      have h2 := hcomm 1 14 (by decide +kernel)
      have h3 := hcomm 0 15 (by decide +kernel)
      have ht1 : tauRem6 1 14 = 15 := by decide
      have ht2 : tauRem6 2 14 = 18 := by decide
      have ht3 : tauRem6 0 15 = 18 := by decide
      rw [ht2] at h1; rw [ht1] at h2; rw [ht3] at h3
      rw [← h2, ← h3, h1]
    · have h1 := hcomm 3 14 (by decide +kernel)
      have h2 := hcomm 2 14 (by decide +kernel)
      have h3 := hcomm 1 18 (by decide +kernel)
      have ht1 : tauRem6 3 14 = 22 := by decide
      have ht2 : tauRem6 2 14 = 18 := by decide
      have ht3 : tauRem6 1 18 = 22 := by decide
      rw [ht1] at h1; rw [ht2] at h2; rw [ht3] at h3
      rw [← h2, ← h3, h1]
  have h15 : σ.1 15 = 15 := by
    have h := hcomm 1 14 (by decide +kernel); rw [h14] at h; simpa [tauRem6] using h
  have h18 : σ.1 18 = 18 := by
    have h := hcomm 2 14 (by decide +kernel); rw [h14] at h; simpa [tauRem6] using h
  have h22 : σ.1 22 = 22 := by
    have h := hcomm 3 14 (by decide +kernel); rw [h14] at h; simpa [tauRem6] using h
  have h23 : σ.1 23 = 23 := by
    have h := hcomm 0 14 (by decide +kernel); rw [h14] at h; simpa [tauRem6] using h
  have h20 : σ.1 20 = 20 := by
    have h := hcomm 0 22 (by decide +kernel); rw [h22] at h; simpa [tauRem6] using h
  have hfixD5c : ∀ j ∈ d5cFinset, σ.1 j = j := by
    intro j hj
    simp only [d5cFinset, Finset.mem_insert, Finset.mem_singleton] at hj
    rcases hj with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> assumption
  -- Step 4: The 8 oct62 octads each meet D5c in ≥ 5 pts → σ fixes all 8 → separates all pairs in D5 → σ = 1!
  have hfixOct62 : ∀ m ∈ oct62Masks, ∀ j : Fin 24, g24Code m (σ.1.symm j) = g24Code m j := by
    intro m hm
    obtain ⟨hwt, h5⟩ := d5_octad_checks.2.2.2.1 m hm
    let S := d5cFinset.filter (fun j : Fin 24 => (g24WordMaskW24 m).get j)
    have heq := g24_octad_unique_of_5
      (σ.2 _ (g24Code_mem m)) (by rw [hammingWeight_perm, g24Code_wt, hwt])
      (g24Code_mem m) (by rw [g24Code_wt, hwt]) S h5
      (fun j hj => by
        have hj' := Finset.mem_filter.mp hj
        have hsym : σ.1.symm j = j := (Equiv.symm_apply_eq σ.1).mpr (hfixD5c j hj'.1).symm
        rw [hsym, g24Code_ne_zero_iff]; exact hj'.2)
      (fun j hj => by rw [g24Code_ne_zero_iff]; exact (Finset.mem_filter.mp hj).2)
    exact congrFun heq
  apply Subtype.ext; ext x
  by_cases hxc : x ∈ d5cFinset
  · exact congrArg Fin.val (hfixD5c x hxc)
  · have hx5 : x ∈ d5Finset := (d5c_codeword_prop.2 x).mpr hxc
    have hsx5 : σ.1 x ∈ d5Finset := hD5 x hx5
    by_contra hne_val
    have hne : x ≠ σ.1 x := fun h => hne_val (congrArg Fin.val h.symm)
    obtain ⟨m, hm, hsep⟩ := d5_octad_checks.2.2.2.2 x hx5 (σ.1 x) hsx5 hne
    have hpres := hfixOct62 m hm (σ.1 x)
    simp only [Equiv.symm_apply_apply] at hpres
    have hiff : (g24WordMaskW24 m).get x = true ↔ (g24WordMaskW24 m).get (σ.1 x) = true := by
      rw [← g24Code_ne_zero_iff, ← g24Code_ne_zero_iff, hpres]
    exact hsep (Bool.eq_iff_iff.mpr hiff)

private lemma card_orbCross5_ge : 2637824 ≤ (orbCross (wordAut 5)).card := by
  let v5 : Leech24 := (wordAut 5).toAddEquiv (e8Leech (shapeRepIdx 5))
  let H5 : Subgroup G24Aut :=
    { carrier := { σ | (∀ j ∈ d5Finset, σ.1 j ∈ d5Finset) ∧ σ.1 7 = 7 }
      one_mem' := ⟨fun _ hj => hj, rfl⟩
      mul_mem' := fun {a b} ha hb => ⟨fun j hj => ha.1 _ (hb.1 j hj), by change a.1 (b.1 7) = 7; rw [hb.2, ha.2]⟩
      inv_mem' := fun {a} ha => ⟨fun j hj => by
        have hsub : Finset.image a.1 d5Finset ⊆ d5Finset := by
          intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact ha.1 z hz
        have hcard : (Finset.image a.1 d5Finset).card = d5Finset.card :=
          Finset.card_image_of_injective _ a.1.injective
        have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
        rw [← heq] at hj; rcases Finset.mem_image.mp hj with ⟨z, hz, hza⟩
        have : a.1.symm j = z := by rw [← hza]; simp
        simpa [this] using hz, (Equiv.symm_apply_eq a.1).mpr ha.2.symm⟩ }
  have : Fintype H5 := Fintype.ofFinite H5
  -- Bound |H5| ≤ 11 * 10 * 9 * 8 = 7920 via ordered distinct 4-tuples in D5c \ {7}
  have hH5_card : Fintype.card H5 ≤ 7920 := by
    let S11 : Finset (Fin 24) := d5cFinset.erase 7
    let Tup4 := Σ (a : S11) (b : S11.erase a.1) (c : (S11.erase a.1).erase b.1),
      ((S11.erase a.1).erase b.1).erase c.1
    have hD5c_mem : ∀ (σ : H5) (x : Fin 24), x ∈ S11 → σ.1.1 x ∈ S11 := by
      intro σ x hx
      have hxc : x ∈ d5cFinset := Finset.mem_of_mem_erase hx
      have hx7 : x ≠ 7 := (Finset.mem_erase.mp hx).1
      have hnot5 : x ∉ d5Finset := fun h => (d5c_codeword_prop.2 x).mp h hxc
      have hsub : Finset.image σ.1.1 d5Finset ⊆ d5Finset := by
        intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact σ.2.1 z hz
      have hcard : (Finset.image σ.1.1 d5Finset).card = d5Finset.card :=
        Finset.card_image_of_injective _ σ.1.1.injective
      have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
      have hsxc : σ.1.1 x ∈ d5cFinset := by
        by_contra hnotc
        have hin : σ.1.1 x ∈ d5Finset := (d5c_codeword_prop.2 (σ.1.1 x)).mpr hnotc
        rw [← heq] at hin
        rcases Finset.mem_image.mp hin with ⟨z, hz, hzx⟩
        exact hnot5 (σ.1.1.injective hzx ▸ hz)
      have hsx7 : σ.1.1 x ≠ 7 := fun h => hx7 (σ.1.1.injective (h.trans σ.2.2.symm))
      exact Finset.mem_erase.mpr ⟨hsx7, hsxc⟩
    let emb : H5 → Tup4 := fun σ =>
      let a : S11 := ⟨σ.1.1 0, hD5c_mem σ 0 (by decide +kernel)⟩
      let b : S11.erase a.1 := ⟨σ.1.1 6, Finset.mem_erase.mpr
        ⟨σ.1.1.injective.ne (by decide), hD5c_mem σ 6 (by decide +kernel)⟩⟩
      let c : (S11.erase a.1).erase b.1 := ⟨σ.1.1 9, Finset.mem_erase.mpr
        ⟨σ.1.1.injective.ne (by decide), Finset.mem_erase.mpr
          ⟨σ.1.1.injective.ne (by decide), hD5c_mem σ 9 (by decide +kernel)⟩⟩⟩
      let d : ((S11.erase a.1).erase b.1).erase c.1 := ⟨σ.1.1 10, Finset.mem_erase.mpr
        ⟨σ.1.1.injective.ne (by decide), Finset.mem_erase.mpr
          ⟨σ.1.1.injective.ne (by decide), Finset.mem_erase.mpr
            ⟨σ.1.1.injective.ne (by decide), hD5c_mem σ 10 (by decide +kernel)⟩⟩⟩⟩
      ⟨a, b, c, d⟩
    have hinj : Function.Injective emb := by
      intro σ₁ σ₂ h
      have h0 : σ₁.1.1 0 = σ₂.1.1 0 := congrArg (fun t : Tup4 => t.1.1) h
      have h6 : σ₁.1.1 6 = σ₂.1.1 6 := congrArg (fun t : Tup4 => t.2.1.1) h
      have h9 : σ₁.1.1 9 = σ₂.1.1 9 := congrArg (fun t : Tup4 => t.2.2.1.1) h
      have h10 : σ₁.1.1 10 = σ₂.1.1 10 := congrArg (fun t : Tup4 => t.2.2.2.1) h
      have hquot : σ₁⁻¹ * σ₂ = 1 := by
        apply Subtype.ext
        apply stabD5_fix5_eq_one (σ₁⁻¹ * σ₂).1 (σ₁⁻¹ * σ₂).2.1 (σ₁⁻¹ * σ₂).2.2
        · change σ₁.1.1.symm (σ₂.1.1 0) = 0; rw [← h0]; simp
        · change σ₁.1.1.symm (σ₂.1.1 6) = 6; rw [← h6]; simp
        · change σ₁.1.1.symm (σ₂.1.1 9) = 9; rw [← h9]; simp
        · change σ₁.1.1.symm (σ₂.1.1 10) = 10; rw [← h10]; simp
      exact inv_mul_eq_one.mp hquot
    have hTup : Fintype.card Tup4 = 7920 := by
      have h11 : S11.card = 11 := by decide +kernel
      have h10 : ∀ a : S11, (S11.erase a.1).card = 10 := fun a => by
        rw [Finset.card_erase_of_mem a.2, h11]
      have h9 : ∀ (a : S11) (b : S11.erase a.1), ((S11.erase a.1).erase b.1).card = 9 := fun a b => by
        rw [Finset.card_erase_of_mem b.2, h10 a]
      have h8 : ∀ (a : S11) (b : S11.erase a.1) (c : (S11.erase a.1).erase b.1),
          (((S11.erase a.1).erase b.1).erase c.1).card = 8 := fun a b c => by
        rw [Finset.card_erase_of_mem c.2, h9 a b]
      simp only [Tup4, Fintype.card_sigma, Fintype.card_coe, h8, h9, h10, h11,
        Finset.sum_const, Finset.card_univ, smul_eq_mul]
    exact (Fintype.card_le_of_injective emb hinj).trans (le_of_eq hTup)
  -- Sign-rank 12 on D5 ∪ {7} via pure d_min(G24) = 8 argument!
  have hv5_4 : ∀ j : Fin 24, |v5.1 j| = 4 ↔ j = 7 := by
    have h : ∀ j : Fin 24, |evalWord 5 (e8Vec (shapeRepIdx 5)) j| = 4 ↔ j = 7 := by decide +kernel
    intro j; simpa only [v5, wordAut_apply, e8Leech_val] using h j
  have hv5_2 : ∀ j : Fin 24, |v5.1 j| = 2 ↔ j ∈ d5Finset := by
    have h : ∀ j : Fin 24, |evalWord 5 (e8Vec (shapeRepIdx 5)) j| = 2 ↔ j ∈ d5Finset := by decide +kernel
    intro j; simpa only [v5, wordAut_apply, e8Leech_val] using h j
  have hv5_nz : ∀ j : Fin 24, j ∈ d5Finset ∨ j = 7 → v5.1 j ≠ 0 := by
    intro j hj
    rcases hj with h5 | rfl
    · have := (hv5_2 j).mpr h5; intro h0; rw [h0] at this; norm_num at this
    · have := (hv5_4 7).mpr rfl; intro h0; rw [h0] at this; norm_num at this
  have hsign5 : ∀ c₁ c₂ : { c : Fin 24 → ZMod 2 // InG24 c },
      (∀ j : Fin 24, v5.1 j ≠ 0 → c₁.1 j = c₂.1 j) → c₁ = c₂ := by
    intro c₁ c₂ h
    apply Subtype.ext
    by_contra hne
    let d : Fin 24 → ZMod 2 := c₁.1 + c₂.1
    have hd_mem : InG24 d := inG24_add c₁.2 c₂.2
    have hd_ne : d ≠ 0 := by
      intro h0; apply hne; funext j
      have hj := congrFun h0 j; simp only [d, Pi.add_apply, Pi.zero_apply] at hj
      generalize c₁.1 j = a at hj; generalize c₂.1 j = b at hj; revert a b hj; decide +kernel
    have hsupp : Finset.univ.filter (fun j : Fin 24 => d j ≠ 0) ⊆ d5cFinset.erase 7 := by
      intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
      have hv0 : v5.1 j = 0 := by
        by_contra hnz
        have heq := h j hnz
        have : d j = 0 := by
          dsimp only [d, Pi.add_apply]; rw [heq]; generalize c₂.1 j = a; revert a; decide +kernel
        exact hj this
      have hnot5 : j ∉ d5Finset := fun h5 => hv5_nz j (Or.inl h5) hv0
      have hnot7 : j ≠ 7 := fun h7 => hv5_nz j (Or.inr h7) hv0
      exact Finset.mem_erase.mpr ⟨hnot7, (d5c_codeword_prop.2 j).not.mp hnot5 |> not_not.mp⟩
    have hwt_le : hammingWeight d ≤ 11 := by
      have h11 : (d5cFinset.erase 7).card = 11 := by decide +kernel
      exact (Finset.card_le_card hsupp).trans (le_of_eq h11)
    have hwt_ge : 8 ≤ hammingWeight d := g24_min_wt hd_mem hd_ne
    have hwt_div4 : 4 ∣ hammingWeight d := g24_four_dvd_wt hd_mem
    have hwt8 : hammingWeight d = 8 := by rcases hwt_div4 with ⟨w, hw⟩; omega
    -- Now d5c is also a codeword (`1 + g24Code 2366`), so `d + d5c ∈ G24` has weight `12 - 8 = 4 < 8`!
    let d5cCode : Fin 24 → ZMod 2 := (fun _ => (1 : ZMod 2)) + g24Code 2366
    have hd5c_mem : InG24 d5cCode := inG24_add inG24_ones (g24Code_mem 2366)
    have hd5c_iff : ∀ j : Fin 24, d5cCode j ≠ 0 ↔ j ∈ d5cFinset := by
      intro j
      have h1 := g24Code_ne_zero_iff 2366 j
      have h2 := d5c_codeword_prop.1 j
      have h3 := d5c_codeword_prop.2 j
      dsimp only [d5cCode, Pi.add_apply]
      generalize g24Code 2366 j = v at h1 ⊢
      have hv_iff : v ≠ 0 ↔ j ∉ d5cFinset := by rw [h1, h2, h3]
      by_cases hjc : j ∈ d5cFinset
      · have hv0 : v = 0 := by by_contra hnz; exact (hv_iff.mp hnz) hjc
        simp [hv0, hjc]
      · have hv1 : v = 1 := zmod2_eq_one_of_ne_zero (hv_iff.mpr hjc)
        have h11 : (1 : ZMod 2) + 1 = 0 := by decide
        simp [hv1, hjc, h11]
    let e : Fin 24 → ZMod 2 := d + d5cCode
    have he_mem : InG24 e := inG24_add hd_mem hd5c_mem
    have he_supp : Finset.univ.filter (fun j : Fin 24 => e j ≠ 0) =
        d5cFinset \ (Finset.univ.filter (fun j : Fin 24 => d j ≠ 0)) := by
      ext j; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_sdiff, e, Pi.add_apply]
      have hsub_d5c : d j ≠ 0 → j ∈ d5cFinset := fun hdj =>
        Finset.mem_of_mem_erase (hsupp (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hdj⟩))
      rw [← hd5c_iff j]
      by_cases hdj : d j = 0 <;> by_cases hcj : d5cCode j = 0
      · simp [hdj, hcj]
      · simp [hdj, hcj]
      · exfalso; exact ((hd5c_iff j).mpr (hsub_d5c hdj)) hcj
      · have h1 : d j = 1 := zmod2_eq_one_of_ne_zero hdj
        have h2 : d5cCode j = 1 := zmod2_eq_one_of_ne_zero hcj
        have h11 : (1 : ZMod 2) + 1 = 0 := by decide
        simp [h1, h2, h11]
    have hsub_all : Finset.univ.filter (fun j : Fin 24 => d j ≠ 0) ⊆ d5cFinset :=
      hsupp.trans (Finset.erase_subset 7 d5cFinset)
    have he_wt : hammingWeight e = 4 := by
      change (Finset.univ.filter (fun j : Fin 24 => e j ≠ 0)).card = 4
      rw [he_supp, Finset.card_sdiff_of_subset hsub_all]
      have h12 : d5cFinset.card = 12 := by decide +kernel
      change d5cFinset.card - hammingWeight d = 4
      omega
    have he_ne : e ≠ 0 := by
      intro h0; have : hammingWeight e = 0 := by rw [h0]; simp [hammingWeight]
      omega
    have he_ge8 := g24_min_wt he_mem he_ne
    omega
  have horb := orbit_vec_card_ge v5 H5 (by
    intro σ hσ
    refine ⟨fun j hj => ?_, ?_⟩
    · have h1 := hσ (σ.1 j); simp only [Equiv.symm_apply_apply] at h1
      exact (hv5_2 (σ.1 j)).mp (h1.symm.trans ((hv5_2 j).mpr hj))
    · have h1 := hσ (σ.1 7); simp only [Equiv.symm_apply_apply] at h1
      exact (hv5_4 (σ.1 7)).mp (h1.symm.trans ((hv5_4 7).mpr rfl))) id hsign5
  rw [card_g24, card_g24Aut_eq] at horb
  have hdc := card_orbVec_le_mul_orbCross 5
  change (orbVec v5).card ≤ 2 * 24 * (orbCross (wordAut 5)).card at hdc
  have hvec : 126615552 ≤ (orbVec v5).card := by nlinarith
  omega

/-! ### Part 6: Combine All 6 Disjoint Cross Orbits × `|NSubgroup|` → `|Co_0| ≥ 8,315,553,613,086,720,000` -/

/-- Pillar 4 matching `Leech4CSpec.co0_order_ge`. -/
theorem co0_order_ge : 8315553613086720000 ≤ Fintype.card LeechAut := by
  classical
  let AllCross : Finset (Finset Leech24) := Finset.univ.biUnion (fun k : Fin 6 => orbCross (wordAut k))
  have hcard_union : AllCross.card = ∑ k : Fin 6, (orbCross (wordAut k)).card :=
    Finset.card_biUnion (fun k _ m _ hkm => orbCross_disjoint hkm)
  have h0 : 1 ≤ (orbCross (wordAut 0)).card := by
    have hmem : (crossOf (wordAut 0)).image (1 : NSubgroup).1.toAddEquiv ∈ orbCross (wordAut 0) :=
      Finset.mem_image_of_mem _ (Finset.mem_univ 1)
    exact Finset.card_pos.mpr ⟨_, hmem⟩
  have hAll_ge : 8292375 ≤ AllCross.card := by
    rw [hcard_union, Fin.sum_univ_six]
    have h1 := card_orbCross1_ge
    have h2 := card_orbCross2_ge
    have h3 := card_orbCross3_ge
    have h4 := card_orbCross4_ge
    have h5 := card_orbCross5_ge
    omega
  -- Every X ∈ AllCross equals `crossOf f` for some `f : LeechAut`
  have hex : ∀ X : AllCross, ∃ f : LeechAut, crossOf f = X.1 := by
    intro X
    rcases Finset.mem_biUnion.mp X.2 with ⟨k, _, hk⟩
    rcases Finset.mem_image.mp hk with ⟨g, _, hg⟩
    refine ⟨g.1 * wordAut k, ?_⟩
    rw [crossOf_mul]; exact hg
  choose rep hrep using hex
  have hcos := card_mul_le_of_cosets NSubgroup rep (by
    intro X₁ X₂ hmem
    have h1 : crossOf ((rep X₁)⁻¹ * rep X₂) = crossOf 1 := hmem
    have h2 : crossOf (rep X₂) = crossOf (rep X₁) := by
      have hm := crossOf_mul (rep X₁) ((rep X₁)⁻¹ * rep X₂)
      rw [← mul_assoc, mul_inv_cancel, one_mul] at hm
      rw [hm, h1, ← crossOf_mul, mul_one]
    exact Subtype.ext (by rw [← hrep X₁, ← hrep X₂, h2]))
  rw [Fintype.card_coe] at hcos
  have hN := card_NSubgroup_ge
  calc (8315553613086720000 : ℕ) = 8292375 * 1002795171840 := by decide
    _ ≤ AllCross.card * Fintype.card NSubgroup := Nat.mul_le_mul hAll_ge hN
    _ ≤ Fintype.card LeechAut := hcos

end Leech4C.Co0
