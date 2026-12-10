/-
  Leech4CDefs.lean
  ================
  Shared pure-mathematical definitions for Theorem 4C (`4C-Lean`, Lean 4.36):
    1. Generic monomial permutation group `MonPerm n R` (reused across Groups II–V).
    2. Extended binary Golay code `G24` ([24, 12, 8] from icosahedron `[I_12 | J - A]`)
       and its automorphism group `G24Aut` (`M_24`) + point/subset stabilizers (Group I).
    3. Concrete scaled even unimodular Leech lattice `Leech24 ⊆ ℤ^24`, its full orthogonal
       automorphism group `LeechAut` (`Co_0`) with `Group` and `Fintype` instances, and the
       concrete 48-vertex `A_1^{24}` deep hole `hA1_24` with its affine stabilizer `AffStabA1_24`.
    4. Group II: Ternary Golay code `G12` ([12, 6, 6]_3), `G12MonAut` (`2.M_12`), and stabilizers.
    5. Group III: Z/4Z octacode `O8`, extended Hamming code `H8`, `O8MonAut`, `H8Aut`, and stabilizers.
    6. Group IV: Hexacode `H6` ([6, 3, 4]_4), full outer automorphism group `H6Aut` (`3.S_6`),
       stabilizers, and affine plane `AG(2, 3)` (`AG23Aut`).
    7. Group V: Exact Niemeier glue codes `GlueA5_4_D4` (order 72) and `GlueA4_6` (order 125)
       and their outer automorphism groups `GlueA5_4_D4Aut` and `GlueA4_6Aut`.
    8. Exact binding `uncounted21Bound` linking all 21 uncounted census entries in `Leech4CCensusData`
       directly to the cardinalities of the above concrete groups.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Rat.Defs
import Mathlib.Data.Int.Interval
import Mathlib.GroupTheory.Perm.Basic
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.GroupTheory.GroupAction.Basic
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Card
import Mathlib.Algebra.GroupWithZero.Units.Fintype
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Leech4CCensusData

open scoped BigOperators

namespace Leech4C

private lemma perm_symm_one {α : Type*} (x : α) : ((1 : Equiv.Perm α).symm) x = x := rfl
private lemma perm_symm_mul {α : Type*} (a b : Equiv.Perm α) (x : α) :
    (a * b).symm x = b.symm (a.symm x) := rfl
private lemma perm_symm_inv {α : Type*} (a : Equiv.Perm α) (x : α) :
    (a⁻¹).symm x = a x := rfl

/-! ### 1. Generic Monomial Permutation Group `MonPerm n R` -/

/-- Monomial transformations `(σ, s)` on `Fin n` with diagonal entries in a group `R`.
Left action on vectors `v : Fin n → M`: `((σ, s) • v) j = s j • v (σ.symm j)`. -/
@[ext]
structure MonPerm (n : ℕ) (R : Type*) where
  perm : Equiv.Perm (Fin n)
  diag : Fin n → R

instance {n : ℕ} {R : Type*} [DecidableEq R] : DecidableEq (MonPerm n R) :=
  fun a b =>
    if h1 : a.perm = b.perm then
      if h2 : a.diag = b.diag then isTrue (MonPerm.ext h1 h2)
      else isFalse (fun h => h2 (congrArg MonPerm.diag h))
    else isFalse (fun h => h1 (congrArg MonPerm.perm h))

def monPermEquiv (n : ℕ) (R : Type*) :
    MonPerm n R ≃ Equiv.Perm (Fin n) × (Fin n → R) where
  toFun g := (g.perm, g.diag)
  invFun p := ⟨p.1, p.2⟩
  left_inv := fun ⟨_, _⟩ => rfl
  right_inv := fun ⟨_, _⟩ => rfl

instance {n : ℕ} {R : Type*} [Fintype R] : Fintype (MonPerm n R) :=
  Fintype.ofEquiv (Equiv.Perm (Fin n) × (Fin n → R)) (monPermEquiv n R).symm

instance {n : ℕ} {R : Type*} [Group R] : Group (MonPerm n R) where
  one := ⟨1, fun _ => 1⟩
  mul a b := ⟨a.perm * b.perm, fun j => a.diag j * b.diag (a.perm.symm j)⟩
  inv a := ⟨a.perm⁻¹, fun j => (a.diag (a.perm j))⁻¹⟩
  mul_assoc a b c := by
    apply MonPerm.ext
    · exact mul_assoc a.perm b.perm c.perm
    · funext j; exact mul_assoc (a.diag j) (b.diag (a.perm.symm j)) (c.diag (b.perm.symm (a.perm.symm j)))
  one_mul a := by
    apply MonPerm.ext
    · exact one_mul a.perm
    · funext j; exact one_mul (a.diag j)
  mul_one a := by
    apply MonPerm.ext
    · exact mul_one a.perm
    · funext j; exact mul_one (a.diag j)
  inv_mul_cancel a := by
    apply MonPerm.ext
    · exact inv_mul_cancel a.perm
    · funext j
      change (a.diag (a.perm j))⁻¹ * a.diag (a.perm j) = 1
      exact inv_mul_cancel (a.diag (a.perm j))

@[simp] lemma MonPerm.one_perm {n : ℕ} {R : Type*} [Group R] :
    (1 : MonPerm n R).perm = 1 := rfl
@[simp] lemma MonPerm.one_diag {n : ℕ} {R : Type*} [Group R] (j : Fin n) :
    (1 : MonPerm n R).diag j = 1 := rfl
@[simp] lemma MonPerm.mul_perm {n : ℕ} {R : Type*} [Group R] (a b : MonPerm n R) :
    (a * b).perm = a.perm * b.perm := rfl
@[simp] lemma MonPerm.mul_diag {n : ℕ} {R : Type*} [Group R] (a b : MonPerm n R) (j : Fin n) :
    (a * b).diag j = a.diag j * b.diag (a.perm.symm j) := rfl
@[simp] lemma MonPerm.inv_perm {n : ℕ} {R : Type*} [Group R] (a : MonPerm n R) :
    a⁻¹.perm = a.perm⁻¹ := rfl
@[simp] lemma MonPerm.inv_diag {n : ℕ} {R : Type*} [Group R] (a : MonPerm n R) (j : Fin n) :
    a⁻¹.diag j = (a.diag (a.perm j))⁻¹ := rfl

lemma card_monPerm {n : ℕ} {R : Type*} [Fintype R] :
    Fintype.card (MonPerm n R) = Nat.factorial n * (Fintype.card R) ^ n := by
  rw [Fintype.card_congr (monPermEquiv n R), Fintype.card_prod, Fintype.card_perm,
      Fintype.card_fun, Fintype.card_fin]

/-- Helper: Hamming weight of a finite vector. -/
def hammingWeight {n : ℕ} {α : Type*} [Zero α] [DecidableEq α] (c : Fin n → α) : ℕ :=
  (Finset.univ.filter fun i => c i ≠ 0).card

/-! ### 2. Extended Binary Golay Code `G24` & Group I (`M_24` Chain) -/

/-- Adjacency matrix of the 12-vertex icosahedron (vertex 0, pentagons 1..5 and 6..10, vertex 11). -/
def icosaAdj (i j : Fin 12) : Bool :=
  let a := i.val; let b := j.val
  let e := fun x y => (a == x && b == y) || (a == y && b == x)
  (List.range 5).any fun k =>
    let k1 := (k + 1) % 5
    e 0 (1 + k) || e 11 (6 + k) ||
    e (1 + k) (1 + k1) || e (6 + k) (6 + k1) ||
    e (1 + k) (6 + k) || e (1 + k) (6 + k1)

/-- `[I_12 | J - A]` generator matrix of the extended binary Golay code `G24`. -/
def g24GenRow (i : Fin 12) (j : Fin 24) : ZMod 2 :=
  if h : j.val < 12 then
    if i.val = j.val then 1 else 0
  else
    if icosaAdj i ⟨j.val - 12, by omega⟩ then 0 else 1

/-- Parity-check membership in the self-dual `[24, 12, 8]` extended binary Golay code `G24`. -/
def InG24 (c : Fin 24 → ZMod 2) : Prop :=
  ∀ i : Fin 12, ∑ j : Fin 24, g24GenRow i j * c j = 0

instance : DecidablePred InG24 := fun _ => inferInstanceAs (Decidable (∀ _ : Fin 12, _))

lemma inG24_zero : InG24 (0 : Fin 24 → ZMod 2) := by
  intro i; simp

lemma inG24_add {c₁ c₂ : Fin 24 → ZMod 2} (h₁ : InG24 c₁) (h₂ : InG24 c₂) :
    InG24 (c₁ + c₂) := by
  intro i
  simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib, h₁ i, h₂ i, add_zero]

lemma inG24_ones : InG24 (fun _ => (1 : ZMod 2)) := by
  decide +kernel

/-- Automorphism group `Aut(G24) ≅ M_24` as a subgroup of `S_24`. -/
def G24Aut : Subgroup (Equiv.Perm (Fin 24)) where
  carrier := { σ | ∀ c : Fin 24 → ZMod 2, InG24 c → InG24 (fun j => c (σ.symm j)) }
  one_mem' _ hc := hc
  mul_mem' {σ τ} hσ hτ c hc := by
    have h1 := hσ (fun j => c (τ.symm j)) (hτ c hc)
    simpa only [perm_symm_mul] using h1
  inv_mem' {σ} hσ c hc := by
    let f : { x : Fin 24 → ZMod 2 // InG24 x } → { x : Fin 24 → ZMod 2 // InG24 x } :=
      fun x => ⟨fun j => x.1 (σ.symm j), hσ x.1 x.2⟩
    have hfinj : Function.Injective f := by
      intro x y hxy
      ext j
      have := congrArg (fun z : { x // InG24 x } => z.1 (σ j)) hxy
      simpa [f] using this
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨c, hc⟩
    have heq : (fun j => c (σ⁻¹.symm j)) = y.1 := by
      funext j
      rw [perm_symm_inv]
      have := congrArg (fun z : { x // InG24 x } => z.1 (σ j)) hy
      simpa [f] using this.symm
    rw [heq]; exact y.2

noncomputable instance : Fintype G24Aut :=
  letI := Classical.decPred (· ∈ G24Aut)
  inferInstance

/-- Orbit `#306 (a2 a1^23)`: 1-point stabilizer in `G24Aut`. -/
def G24Stab1 : Subgroup G24Aut where
  carrier := { σ | σ.1 (0 : Fin 24) = 0 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by change a.1 (b.1 0) = 0; rw [hb, ha]
  inv_mem' {a} ha := by
    change a.1.symm 0 = 0
    exact (Equiv.symm_apply_eq a.1).mpr ha.symm

/-- Orbit `#304 (a3 a1^22)`: 2-set stabilizer `{0, 1}` in `G24Aut`. -/
def G24Stab2 : Subgroup G24Aut where
  carrier := { σ | ∀ x : Fin 24, x ∈ ({0, 1} : Finset (Fin 24)) → σ.1 x ∈ ({0, 1} : Finset (Fin 24)) }
  one_mem' _ hx := hx
  mul_mem' {a b} ha hb x hx := ha (b.1 x) (hb x hx)
  inv_mem' {a} ha x hx := by
    have hsub : Finset.image a.1 ({0, 1} : Finset (Fin 24)) ⊆ {0, 1} := by
      intro y hy
      rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩
      exact ha z hz
    have hcard : (Finset.image a.1 ({0, 1} : Finset (Fin 24))).card = ({0, 1} : Finset (Fin 24)).card :=
      Finset.card_image_of_injective _ a.1.injective
    have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
    rw [← heq] at hx
    rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
    have : a.1.symm x = z := by rw [← hza]; simp
    simpa [this] using hz

/-- Orbit `#299 (d4 a1^21)`: 3-set stabilizer `{0, 1, 2}` in `G24Aut`. -/
def G24Stab3 : Subgroup G24Aut where
  carrier := { σ | ∀ x : Fin 24, x ∈ ({0, 1, 2} : Finset (Fin 24)) → σ.1 x ∈ ({0, 1, 2} : Finset (Fin 24)) }
  one_mem' _ hx := hx
  mul_mem' {a b} ha hb x hx := ha (b.1 x) (hb x hx)
  inv_mem' {a} ha x hx := by
    have hsub : Finset.image a.1 ({0, 1, 2} : Finset (Fin 24)) ⊆ {0, 1, 2} := by
      intro y hy
      rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩
      exact ha z hz
    have hcard : (Finset.image a.1 ({0, 1, 2} : Finset (Fin 24))).card = ({0, 1, 2} : Finset (Fin 24)).card :=
      Finset.card_image_of_injective _ a.1.injective
    have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
    rw [← heq] at hx
    rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
    have : a.1.symm x = z := by rw [← hza]; simp
    simpa [this] using hz

noncomputable instance : Fintype G24Stab1 := letI := Classical.decPred (· ∈ G24Stab1); inferInstance
noncomputable instance : Fintype G24Stab2 := letI := Classical.decPred (· ∈ G24Stab2); inferInstance
noncomputable instance : Fintype G24Stab3 := letI := Classical.decPred (· ∈ G24Stab3); inferInstance

/-! ### 3. Concrete Scaled Leech Lattice `Leech24`, `LeechAut` (`Co_0`), and Concrete `A_1^{24}` Deep Hole -/

def normSq24 (x : Fin 24 → ℤ) : ℤ := ∑ i : Fin 24, x i * x i

def dot24 (x y : Fin 24 → ℤ) : ℤ := ∑ i : Fin 24, x i * y i

/-- Membership in the Leech lattice `Λ_24` scaled by `√8` inside `ℤ^24` (minimal squared norm 32):
`x_i ≡ m (mod 2)`, `{i : (x_i - m)/2 ≡ 1 (mod 2)} ∈ G24`, and `∑ x_i ≡ 4m (mod 8)`. -/
def InLeech24 (x : Fin 24 → ℤ) : Prop :=
  ∃ m : Fin 2,
    (∀ i : Fin 24, x i % 2 = (m.val : ℤ)) ∧
    InG24 (fun i => (((x i - (m.val : ℤ)) / 2 : ℤ) : ZMod 2)) ∧
    (∑ i : Fin 24, x i) % 8 = 4 * (m.val : ℤ)

private lemma leech24_zero_mem : InLeech24 (0 : Fin 24 → ℤ) := by
  refine ⟨0, ?_, ?_, ?_⟩
  · intro i; simp
  · have h0 : (fun _ : Fin 24 => (((0 - 0 : ℤ) / 2 : ℤ) : ZMod 2)) = (0 : Fin 24 → ZMod 2) := by
      funext i; simp
    simpa only [Pi.zero_apply, Fin.val_zero, Nat.cast_zero] using h0.symm ▸ inG24_zero
  · simp

private lemma leech24_add_mem {x y : Fin 24 → ℤ} (hx : InLeech24 x) (hy : InLeech24 y) :
    InLeech24 (x + y) := by
  rcases hx with ⟨mx, hmx, hgx, hsx⟩
  rcases hy with ⟨my, hmy, hgy, hsy⟩
  let mxy : Fin 2 := ⟨(mx.val + my.val) % 2, Nat.mod_lt _ (by decide)⟩
  let q : ℤ := ((mx.val + my.val) / 2 : ℕ)
  have hm_eq : (mx.val : ℤ) + (my.val : ℤ) = (mxy.val : ℤ) + 2 * q := by
    have h := Nat.mod_add_div (mx.val + my.val) 2
    dsimp [mxy, q]; omega
  refine ⟨mxy, ?_, ?_, ?_⟩
  · intro i
    have hi1 := hmx i; have hi2 := hmy i
    change (x i + y i) % 2 = (mxy.val : ℤ)
    have : mxy.val < 2 := mxy.isLt
    omega
  · have hfun : (fun i => ((((x + y) i - (mxy.val : ℤ)) / 2 : ℤ) : ZMod 2)) =
        (fun i => (((x i - (mx.val : ℤ)) / 2 : ℤ) : ZMod 2)) +
        (fun i => (((y i - (my.val : ℤ)) / 2 : ℤ) : ZMod 2)) +
        (fun _ => (q : ZMod 2)) := by
      funext i
      have hi1 := hmx i; have hi2 := hmy i
      have hdiv : ((x i + y i) - (mxy.val : ℤ)) / 2 =
          (x i - (mx.val : ℤ)) / 2 + (y i - (my.val : ℤ)) / 2 + q := by omega
      simp only [Pi.add_apply, hdiv, Int.cast_add]
    rw [hfun]
    have hq : InG24 (fun _ => (q : ZMod 2)) := by
      have hq01 : q = 0 ∨ q = 1 := by dsimp [q]; omega
      rcases hq01 with hq0 | hq1
      · rw [hq0]; exact inG24_zero
      · rw [hq1]; simpa using inG24_ones
    exact inG24_add (inG24_add hgx hgy) hq
  · have hsum : ∑ i : Fin 24, (x + y) i = (∑ i : Fin 24, x i) + (∑ i : Fin 24, y i) := by
      simp [Finset.sum_add_distrib]
    rw [hsum]
    have : mxy.val < 2 := mxy.isLt
    omega

private lemma leech24_neg_mem {x : Fin 24 → ℤ} (hx : InLeech24 x) : InLeech24 (-x) := by
  rcases hx with ⟨mx, hmx, hgx, hsx⟩
  refine ⟨mx, ?_, ?_, ?_⟩
  · intro i
    have hi := hmx i; have := mx.isLt
    change (-x i) % 2 = (mx.val : ℤ); omega
  · have hfun : (fun i => (((-x i - (mx.val : ℤ)) / 2 : ℤ) : ZMod 2)) =
        (fun i => (((x i - (mx.val : ℤ)) / 2 : ℤ) : ZMod 2)) +
        (fun _ => ((mx.val : ℤ) : ZMod 2)) := by
      funext i
      have hi := hmx i; have := mx.isLt
      have h1 : (-x i - (mx.val : ℤ)) / 2 = -((x i - (mx.val : ℤ)) / 2) - (mx.val : ℤ) := by omega
      simp only [Pi.add_apply, h1, Int.cast_sub, Int.cast_neg]
      have h2 : ∀ a : ZMod 2, -a = a := by decide +kernel
      rw [sub_eq_add_neg, h2, h2]
    change InG24 (fun i => (((-x i - (mx.val : ℤ)) / 2 : ℤ) : ZMod 2))
    rw [hfun]
    have hm : InG24 (fun _ => ((mx.val : ℤ) : ZMod 2)) := by
      fin_cases mx
      · exact inG24_zero
      · simpa using inG24_ones
    exact inG24_add hgx hm
  · have hsum : ∑ i : Fin 24, (-x) i = -(∑ i : Fin 24, x i) := by
      simp [Finset.sum_neg_distrib]
    rw [hsum]
    have := mx.isLt
    omega

/-- The scaled Leech lattice `√8 Λ_24` as an explicit additive subgroup of `ℤ^24`. -/
def Leech24 : AddSubgroup (Fin 24 → ℤ) where
  carrier := { x | InLeech24 x }
  zero_mem' := leech24_zero_mem
  add_mem' := leech24_add_mem
  neg_mem' := leech24_neg_mem

/-- The standard norm-64 coordinate frame vectors `8 e_j ∈ Leech24`. -/
def e8Vec (j : Fin 24) : Fin 24 → ℤ := fun i => if i = j then 8 else 0

lemma e8Vec_mem (j : Fin 24) : e8Vec j ∈ Leech24 := by
  refine ⟨0, ?_, ?_, ?_⟩
  · intro i; simp only [e8Vec]; split_ifs <;> decide
  · have h0 : (fun i : Fin 24 => (((e8Vec j i - 0) / 2 : ℤ) : ZMod 2)) = (0 : Fin 24 → ZMod 2) := by
      funext i; simp only [e8Vec, Pi.zero_apply]; split_ifs <;> decide
    simpa only [Fin.val_zero, Nat.cast_zero] using h0.symm ▸ inG24_zero
  · have hsum : ∑ i : Fin 24, e8Vec j i = 8 := by
      simp [e8Vec]
    rw [hsum]; decide

def e8Leech (j : Fin 24) : Leech24 := ⟨e8Vec j, e8Vec_mem j⟩

lemma normSq24_e8 (j : Fin 24) : normSq24 (e8Vec j) = 64 := by
  have hmul : ∀ i : Fin 24, e8Vec j i * e8Vec j i = if i = j then 64 else 0 := by
    intro i; simp only [e8Vec]; split_ifs <;> norm_num
  simp [normSq24, hmul]

/-- Full orthogonal automorphism group `Aut(Λ_24) = Co_0`: additive automorphisms of `Leech24`
preserving squared Euclidean norm. -/
@[ext]
structure LeechAut where
  toAddEquiv : Leech24 ≃+ Leech24
  map_normSq : ∀ x : Leech24, normSq24 (toAddEquiv x).1 = normSq24 x.1

instance : Group LeechAut where
  one := ⟨AddEquiv.refl _, fun _ => rfl⟩
  mul a b := ⟨b.toAddEquiv.trans a.toAddEquiv, fun x => by
    change normSq24 (a.toAddEquiv (b.toAddEquiv x)).1 = normSq24 x.1
    rw [a.map_normSq, b.map_normSq]⟩
  inv a := ⟨a.toAddEquiv.symm, fun x => by
    have h := a.map_normSq (a.toAddEquiv.symm x)
    simpa using h.symm⟩
  mul_assoc a b c := by ext x i; rfl
  one_mul a := by ext x i; rfl
  mul_one a := by ext x i; rfl
  inv_mul_cancel a := by
    ext x i
    change (a.toAddEquiv.symm (a.toAddEquiv x)).1 i = x.1 i
    simp

private lemma leech24_eight_smul (x : Leech24) :
    (8 : ℤ) • x = ∑ j : Fin 24, x.1 j • e8Leech j := by
  apply Subtype.ext
  funext i
  let eval_i : Leech24 →+ ℤ := (Pi.evalAddMonoidHom (fun _ : Fin 24 => ℤ) i).comp Leech24.subtype
  have hsum : (∑ j : Fin 24, x.1 j • e8Leech j).1 i = ∑ j : Fin 24, x.1 j * e8Vec j i := by
    change eval_i (∑ j : Fin 24, x.1 j • e8Leech j) = _
    rw [map_sum]
    apply Finset.sum_congr rfl
    intro j _
    change (x.1 j • e8Leech j).1 i = x.1 j * e8Vec j i
    simp [e8Leech]
  rw [AddSubgroup.coe_zsmul, Pi.smul_apply, smul_eq_mul, hsum]
  have h1 : ∀ j : Fin 24, x.1 j * e8Vec j i = if j = i then 8 * x.1 i else 0 := by
    intro j; simp only [e8Vec]
    by_cases h : i = j
    · subst h; simp [mul_comm]
    · have h' : j ≠ i := Ne.symm h; simp [h, h']
  simp [h1]

private lemma normSq24_coord_le_eight {v : Fin 24 → ℤ} (h : normSq24 v = 64) (i : Fin 24) :
    v i ∈ Finset.Icc (-8 : ℤ) 8 := by
  have hsq : v i * v i ≤ normSq24 v := by
    have hnonneg : ∀ j ∈ (Finset.univ : Finset (Fin 24)), 0 ≤ v j * v j :=
      fun j _ => mul_self_nonneg (v j)
    exact Finset.single_le_sum hnonneg (Finset.mem_univ i)
  rw [h] at hsq
  rw [Finset.mem_Icc]
  constructor <;> nlinarith

/-- Every `f : LeechAut` is uniquely determined by the 24×24 integer matrix `f(8 e_j)_i ∈ [-8, 8]`. -/
def leechAutToBox (f : LeechAut) : Fin 24 → Fin 24 → Finset.Icc (-8 : ℤ) 8 :=
  fun j i => ⟨(f.toAddEquiv (e8Leech j)).1 i,
    normSq24_coord_le_eight (by rw [f.map_normSq]; exact normSq24_e8 j) i⟩

lemma leechAutToBox_injective : Function.Injective leechAutToBox := by
  intro f g hfg
  have hbasis : ∀ j : Fin 24, f.toAddEquiv (e8Leech j) = g.toAddEquiv (e8Leech j) := by
    intro j; apply Subtype.ext; funext i
    exact congrArg (fun M => (M j i).1) hfg
  apply LeechAut.ext
  ext x i
  have hx8 : (8 : ℤ) • (f.toAddEquiv x) = (8 : ℤ) • (g.toAddEquiv x) := by
    rw [← map_zsmul, ← map_zsmul, leech24_eight_smul, map_sum, map_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [map_zsmul, map_zsmul, hbasis j]
  have hci : ((8 : ℤ) • (f.toAddEquiv x)).1 i = ((8 : ℤ) • (g.toAddEquiv x)).1 i :=
    congrArg (fun z : Leech24 => z.1 i) hx8
  simp only [AddSubgroup.coe_zsmul, Pi.smul_apply, smul_eq_mul] at hci
  omega

noncomputable instance : Fintype LeechAut :=
  Fintype.ofInjective leechAutToBox leechAutToBox_injective

/-- Concrete `A_1^{24}` deep hole center `h = (4, 0, ..., 0)` (squared radius 16 in `√8 Λ_24`,
corresponding to squared covering radius `16/8 = 2` unimodular). -/
def hA1_24 : Fin 24 → ℤ := fun i => if i = 0 then 4 else 0

/-- Vertices of the concrete 48-vertex `A_1^{24}` deep hole centered at `hA1_24`. -/
def IsVertA1_24 (v : Fin 24 → ℤ) : Prop :=
  InLeech24 v ∧ normSq24 (v - hA1_24) = 16

/-- Exact affine stabilizer of the concrete `A_1^{24}` deep hole inside `Leech24 ⋊ LeechAut`. -/
@[ext]
structure AffStabA1_24 where
  trans : Leech24
  rot : LeechAut
  preserves : ∀ v : Leech24, IsVertA1_24 v.1 → IsVertA1_24 (trans.1 + (rot.toAddEquiv v).1)

private lemma zero_isVertA1_24 : IsVertA1_24 (0 : Fin 24 → ℤ) :=
  ⟨leech24_zero_mem, by decide +kernel⟩

private lemma affStabA1_24_trans_eq (g : AffStabA1_24) :
    ∀ i : Fin 24, g.trans.1 i ∈ Finset.Icc (-8 : ℤ) 8 := by
  have h0 : IsVertA1_24 (g.trans.1 + (g.rot.toAddEquiv 0).1) :=
    g.preserves 0 zero_isVertA1_24
  have h0' : normSq24 (g.trans.1 - hA1_24) = 16 := by
    have hz : (g.rot.toAddEquiv 0).1 = 0 := by simp
    simpa [hz] using h0.2
  intro i
  have hsq : (g.trans.1 i - hA1_24 i) * (g.trans.1 i - hA1_24 i) ≤ (16 : ℤ) := by
    rw [← h0']
    exact Finset.single_le_sum (f := fun j : Fin 24 => (g.trans.1 j - hA1_24 j) * (g.trans.1 j - hA1_24 j))
      (fun j _ => mul_self_nonneg _) (Finset.mem_univ i)
  have hh : -4 ≤ hA1_24 i ∧ hA1_24 i ≤ 4 := by
    simp only [hA1_24]; split_ifs <;> omega
  rw [Finset.mem_Icc]
  constructor <;> nlinarith

def affStabToProd (g : AffStabA1_24) : (Fin 24 → Finset.Icc (-8 : ℤ) 8) × LeechAut :=
  (fun i => ⟨g.trans.1 i, affStabA1_24_trans_eq g i⟩, g.rot)

lemma affStabToProd_injective : Function.Injective affStabToProd := by
  intro a b hab
  apply AffStabA1_24.ext
  · apply Subtype.ext; funext i
    exact congrArg (fun p => (p.1 i).1) hab
  · exact congrArg Prod.snd hab

noncomputable instance : Fintype AffStabA1_24 :=
  Fintype.ofInjective affStabToProd affStabToProd_injective

/-! ### 4. Group II: Ternary Golay Code `G12` (`2.M_12` Chain: Orbits `#22, #305, #303, #293`) -/

def g12H (i j : Fin 6) : ZMod 3 :=
  match i.val, j.val with
  | 0, 0 => 0 | 0, 1 => 1 | 0, 2 => 1 | 0, 3 => 1 | 0, 4 => 1 | 0, 5 => 1
  | 1, 0 => 1 | 1, 1 => 0 | 1, 2 => 1 | 1, 3 => 2 | 1, 4 => 2 | 1, 5 => 1
  | 2, 0 => 1 | 2, 1 => 1 | 2, 2 => 0 | 2, 3 => 1 | 2, 4 => 2 | 2, 5 => 2
  | 3, 0 => 1 | 3, 1 => 2 | 3, 2 => 1 | 3, 3 => 0 | 3, 4 => 1 | 3, 5 => 2
  | 4, 0 => 1 | 4, 1 => 2 | 4, 2 => 2 | 4, 3 => 1 | 4, 4 => 0 | 4, 5 => 1
  | 5, 0 => 1 | 5, 1 => 1 | 5, 2 => 2 | 5, 3 => 2 | 5, 4 => 1 | 5, 5 => 0
  | _, _ => 0

def g12GenRow (i : Fin 6) (j : Fin 12) : ZMod 3 :=
  if h : j.val < 6 then
    if i.val = j.val then 1 else 0
  else
    g12H i ⟨j.val - 6, by omega⟩

/-- Self-dual `[12, 6, 6]_3` ternary Golay code `G12` (`729` codewords). -/
def InG12 (c : Fin 12 → ZMod 3) : Prop :=
  ∀ i : Fin 6, ∑ j : Fin 12, g12GenRow i j * c j = 0

instance : DecidablePred InG12 := fun _ => inferInstanceAs (Decidable (∀ _ : Fin 6, _))

def g12Action (g : MonPerm 12 (ZMod 3)ˣ) (c : Fin 12 → ZMod 3) : Fin 12 → ZMod 3 :=
  fun j => (g.diag j : ZMod 3) * c (g.perm.symm j)

lemma g12Action_one (c : Fin 12 → ZMod 3) : g12Action 1 c = c := by
  funext j; simp [g12Action, perm_symm_one]

lemma g12Action_mul (a b : MonPerm 12 (ZMod 3)ˣ) (c : Fin 12 → ZMod 3) :
    g12Action (a * b) c = g12Action a (g12Action b c) := by
  funext j; simp [g12Action, perm_symm_mul, mul_assoc]

/-- Monomial automorphism group `MonAut(G12) ≅ 2.M_12` (Orbit `#305`; `729 ×` gives Orbit `#22`). -/
def G12MonAut : Subgroup (MonPerm 12 (ZMod 3)ˣ) where
  carrier := { g | ∀ c : Fin 12 → ZMod 3, InG12 c → InG12 (g12Action g c) }
  one_mem' c hc := by simpa [g12Action_one] using hc
  mul_mem' {a b} ha hb c hc := by rw [g12Action_mul]; exact ha _ (hb c hc)
  inv_mem' {a} ha c hc := by
    let f : { x : Fin 12 → ZMod 3 // InG12 x } → { x : Fin 12 → ZMod 3 // InG12 x } :=
      fun x => ⟨g12Action a x.1, ha x.1 x.2⟩
    have hfinj : Function.Injective f := by
      intro x y hxy
      apply Subtype.ext
      have h1 : g12Action a⁻¹ (g12Action a x.1) = g12Action a⁻¹ (g12Action a y.1) :=
        congrArg (fun z : { x // InG12 x } => g12Action a⁻¹ z.1) hxy
      simpa [← g12Action_mul, g12Action_one] using h1
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨c, hc⟩
    have heq : g12Action a⁻¹ c = y.1 := by
      have h1 := congrArg (fun z : { x // InG12 x } => g12Action a⁻¹ z.1) hy
      simpa [f, ← g12Action_mul, g12Action_one] using h1.symm
    rw [heq]; exact y.2

/-- Orbit `#303 (a3 a2^11)`: 1-point + sign stabilizer in `G12MonAut` (`≤ 7920`). -/
def G12StabPtSign : Subgroup G12MonAut where
  carrier := { g | g.1.perm 0 = 0 ∧ g.1.diag 0 = 1 }
  one_mem' := ⟨rfl, rfl⟩
  mul_mem' {a b} ha hb := by
    refine ⟨?_, ?_⟩
    · change a.1.perm (b.1.perm 0) = 0; rw [hb.1, ha.1]
    · change a.1.diag 0 * b.1.diag (a.1.perm.symm 0) = 1
      have h0 : a.1.perm.symm 0 = 0 := (Equiv.symm_apply_eq a.1.perm).mpr ha.1.symm
      rw [h0, ha.2, hb.2, mul_one]
  inv_mem' {a} ha := by
    refine ⟨?_, ?_⟩
    · change a.1.perm.symm 0 = 0; exact (Equiv.symm_apply_eq a.1.perm).mpr ha.1.symm
    · change (a.1.diag (a.1.perm 0))⁻¹ = 1; rw [ha.1, ha.2, inv_one]

/-- Orbit `#293 (a5 a2^10)`: stabilizer of the unordered signed pair `{(0, +1), (1, +1)}`
in `G12MonAut` (`≅ S_6`, order `720`). -/
def G12StabSignedPair : Subgroup G12MonAut where
  carrier := { g |
    (g.1.perm 0 = 0 ∧ g.1.diag 0 = 1 ∧ g.1.perm 1 = 1 ∧ g.1.diag 1 = 1) ∨
    (g.1.perm 0 = 1 ∧ g.1.diag 1 = 1 ∧ g.1.perm 1 = 0 ∧ g.1.diag 0 = 1) }
  one_mem' := Or.inl ⟨rfl, rfl, rfl, rfl⟩
  mul_mem' {a b} ha hb := by
    have hinv : ∀ (p : Equiv.Perm (Fin 12)) (x y : Fin 12), p x = y → p.symm y = x :=
      fun p x y h => (Equiv.symm_apply_eq p).mpr h.symm
    rcases ha with ⟨ha0, had0, ha1, had1⟩ | ⟨ha0, had1, ha1, had0⟩ <;>
    rcases hb with ⟨hb0, hbd0, hb1, hbd1⟩ | ⟨hb0, hbd1, hb1, hbd0⟩
    · left
      refine ⟨?_, ?_, ?_, ?_⟩
      · change a.1.perm (b.1.perm 0) = 0; rw [hb0, ha0]
      · change a.1.diag 0 * b.1.diag (a.1.perm.symm 0) = 1
        rw [hinv _ 0 0 ha0, had0, hbd0, mul_one]
      · change a.1.perm (b.1.perm 1) = 1; rw [hb1, ha1]
      · change a.1.diag 1 * b.1.diag (a.1.perm.symm 1) = 1
        rw [hinv _ 1 1 ha1, had1, hbd1, mul_one]
    · right
      refine ⟨?_, ?_, ?_, ?_⟩
      · change a.1.perm (b.1.perm 0) = 1; rw [hb0, ha1]
      · change a.1.diag 1 * b.1.diag (a.1.perm.symm 1) = 1
        rw [hinv _ 1 1 ha1, had1, hbd1, mul_one]
      · change a.1.perm (b.1.perm 1) = 0; rw [hb1, ha0]
      · change a.1.diag 0 * b.1.diag (a.1.perm.symm 0) = 1
        rw [hinv _ 0 0 ha0, had0, hbd0, mul_one]
    · right
      refine ⟨?_, ?_, ?_, ?_⟩
      · change a.1.perm (b.1.perm 0) = 1; rw [hb0, ha0]
      · change a.1.diag 1 * b.1.diag (a.1.perm.symm 1) = 1
        rw [hinv _ 0 1 ha0, had1, hbd0, mul_one]
      · change a.1.perm (b.1.perm 1) = 0; rw [hb1, ha1]
      · change a.1.diag 0 * b.1.diag (a.1.perm.symm 0) = 1
        rw [hinv _ 1 0 ha1, had0, hbd1, mul_one]
    · left
      refine ⟨?_, ?_, ?_, ?_⟩
      · change a.1.perm (b.1.perm 0) = 0; rw [hb0, ha1]
      · change a.1.diag 0 * b.1.diag (a.1.perm.symm 0) = 1
        rw [hinv _ 1 0 ha1, had0, hbd1, mul_one]
      · change a.1.perm (b.1.perm 1) = 1; rw [hb1, ha0]
      · change a.1.diag 1 * b.1.diag (a.1.perm.symm 1) = 1
        rw [hinv _ 0 1 ha0, had1, hbd0, mul_one]
  inv_mem' {a} ha := by
    have hinv : ∀ (p : Equiv.Perm (Fin 12)) (x y : Fin 12), p x = y → p.symm y = x :=
      fun p x y h => (Equiv.symm_apply_eq p).mpr h.symm
    rcases ha with ⟨ha0, had0, ha1, had1⟩ | ⟨ha0, had1, ha1, had0⟩
    · left
      refine ⟨hinv _ 0 0 ha0, ?_, hinv _ 1 1 ha1, ?_⟩
      · change (a.1.diag (a.1.perm 0))⁻¹ = 1; rw [ha0, had0, inv_one]
      · change (a.1.diag (a.1.perm 1))⁻¹ = 1; rw [ha1, had1, inv_one]
    · right
      refine ⟨hinv _ 1 0 ha1, ?_, hinv _ 0 1 ha0, ?_⟩
      · change (a.1.diag (a.1.perm 1))⁻¹ = 1; rw [ha1, had0, inv_one]
      · change (a.1.diag (a.1.perm 0))⁻¹ = 1; rw [ha0, had1, inv_one]

noncomputable instance : Fintype G12MonAut := letI := Classical.decPred (· ∈ G12MonAut); inferInstance
noncomputable instance : Fintype G12StabPtSign := letI := Classical.decPred (· ∈ G12StabPtSign); inferInstance
noncomputable instance : Fintype G12StabSignedPair := letI := Classical.decPred (· ∈ G12StabSignedPair); inferInstance

/-! ### 5. Group III: `Z/4Z` Octacode `O8` & Extended Hamming `H8` (`AGL_3(2)` Chain: `#21, #302, #298, #301`) -/

def o8B (i j : Fin 4) : ZMod 4 :=
  match i.val, j.val with
  | 0, 0 => 2 | 0, 1 => 1 | 0, 2 => 1 | 0, 3 => 1
  | 1, 0 => 1 | 1, 1 => 2 | 1, 2 => 1 | 1, 3 => 3
  | 2, 0 => 1 | 2, 1 => 3 | 2, 2 => 2 | 2, 3 => 1
  | 3, 0 => 1 | 3, 1 => 1 | 3, 2 => 3 | 3, 3 => 2
  | _, _ => 0

def o8GenRow (i : Fin 4) (j : Fin 8) : ZMod 4 :=
  if h : j.val < 4 then
    if i.val = j.val then 1 else 0
  else
    o8B i ⟨j.val - 4, by omega⟩

def h8GenRow (i : Fin 4) (j : Fin 8) : ZMod 2 :=
  ((o8GenRow i j).val : ZMod 2)

/-- Self-dual `Z/4Z` octacode `O8` (`256` codewords). -/
def InO8 (c : Fin 8 → ZMod 4) : Prop :=
  ∀ i : Fin 4, ∑ j : Fin 8, o8GenRow i j * c j = 0

/-- Self-dual `[8, 4, 4]_2` extended Hamming code `H8` (`16` codewords). -/
def InH8 (c : Fin 8 → ZMod 2) : Prop :=
  ∀ i : Fin 4, ∑ j : Fin 8, h8GenRow i j * c j = 0

instance : DecidablePred InO8 := fun _ => inferInstanceAs (Decidable (∀ _ : Fin 4, _))
instance : DecidablePred InH8 := fun _ => inferInstanceAs (Decidable (∀ _ : Fin 4, _))

def o8Action (g : MonPerm 8 (ZMod 4)ˣ) (c : Fin 8 → ZMod 4) : Fin 8 → ZMod 4 :=
  fun j => (g.diag j : ZMod 4) * c (g.perm.symm j)

lemma o8Action_one (c : Fin 8 → ZMod 4) : o8Action 1 c = c := by
  funext j; simp [o8Action, perm_symm_one]

lemma o8Action_mul (a b : MonPerm 8 (ZMod 4)ˣ) (c : Fin 8 → ZMod 4) :
    o8Action (a * b) c = o8Action a (o8Action b c) := by
  funext j; simp [o8Action, perm_symm_mul, mul_assoc]

/-- `Aut(H8) ≅ AGL_3(2)` (`|H8Aut| = 1344`). -/
def H8Aut : Subgroup (Equiv.Perm (Fin 8)) where
  carrier := { σ | ∀ c : Fin 8 → ZMod 2, InH8 c → InH8 (fun j => c (σ.symm j)) }
  one_mem' _ hc := hc
  mul_mem' {a b} ha hb c hc := by simpa only [perm_symm_mul] using ha _ (hb c hc)
  inv_mem' {a} ha c hc := by
    let f : { x : Fin 8 → ZMod 2 // InH8 x } → { x : Fin 8 → ZMod 2 // InH8 x } :=
      fun x => ⟨fun j => x.1 (a.symm j), ha x.1 x.2⟩
    have hfinj : Function.Injective f := by
      intro x y hxy; ext j
      simpa [f] using congrArg (fun z : { x // InH8 x } => z.1 (a j)) hxy
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨c, hc⟩
    have heq : (fun j => c (a⁻¹.symm j)) = y.1 := by
      funext j; rw [perm_symm_inv]
      simpa [f] using (congrArg (fun z : { x // InH8 x } => z.1 (a j)) hy).symm
    rw [heq]; exact y.2

/-- Monomial automorphism group `MonAut(O8)` (Orbit `#302`: `≤ 2688`; `256 ×` gives Orbit `#21`: `≤ 688128`). -/
def O8MonAut : Subgroup (MonPerm 8 (ZMod 4)ˣ) where
  carrier := { g | ∀ c : Fin 8 → ZMod 4, InO8 c → InO8 (o8Action g c) }
  one_mem' c hc := by simpa [o8Action_one] using hc
  mul_mem' {a b} ha hb c hc := by rw [o8Action_mul]; exact ha _ (hb c hc)
  inv_mem' {a} ha c hc := by
    let f : { x : Fin 8 → ZMod 4 // InO8 x } → { x : Fin 8 → ZMod 4 // InO8 x } :=
      fun x => ⟨o8Action a x.1, ha x.1 x.2⟩
    have hfinj : Function.Injective f := by
      intro x y hxy; apply Subtype.ext
      have h1 := congrArg (fun z : { x // InO8 x } => o8Action a⁻¹ z.1) hxy
      simpa [f, ← o8Action_mul, o8Action_one] using h1
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨c, hc⟩
    have heq : o8Action a⁻¹ c = y.1 := by
      have h1 := congrArg (fun z : { x // InO8 x } => o8Action a⁻¹ z.1) hy
      simpa [f, ← o8Action_mul, o8Action_one] using h1.symm
    rw [heq]; exact y.2

/-- Orbit `#298 (d4 a3^7)`: 1-point stabilizer in `O8MonAut` (`≤ 336`). -/
def O8StabPt : Subgroup O8MonAut where
  carrier := { g | g.1.perm 0 = 0 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by change a.1.perm (b.1.perm 0) = 0; rw [hb, ha]
  inv_mem' {a} ha := by
    change a.1.perm.symm 0 = 0
    exact (Equiv.symm_apply_eq a.1.perm).mpr ha.symm

/-- Orbit `#301 (a4 a3^7)`: 1-point stabilizer in `H8Aut` (`≤ 168`). -/
def H8StabPt : Subgroup H8Aut where
  carrier := { σ | σ.1 0 = 0 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by change a.1 (b.1 0) = 0; rw [hb, ha]
  inv_mem' {a} ha := by
    change a.1.symm 0 = 0
    exact (Equiv.symm_apply_eq a.1).mpr ha.symm

noncomputable instance : Fintype H8Aut := letI := Classical.decPred (· ∈ H8Aut); inferInstance
noncomputable instance : Fintype O8MonAut := letI := Classical.decPred (· ∈ O8MonAut); inferInstance
noncomputable instance : Fintype O8StabPt := letI := Classical.decPred (· ∈ O8StabPt); inferInstance
noncomputable instance : Fintype H8StabPt := letI := Classical.decPred (· ∈ H8StabPt); inferInstance

/-! ### 6. Group IV: Hexacode `H6` (`3.S_6`) & Affine Plane `AG(2, 3)` (`#19, #294, #295, #288, #296, #297`) -/

/-- Addition in `F_4 = {0, 1, ω, ω^2}` (represented as `Fin 4`, bitwise XOR). -/
def f4Add (x y : Fin 4) : Fin 4 :=
  match x.val, y.val with
  | 0, _ => y | _, 0 => x
  | 1, 1 => 0 | 1, 2 => 3 | 1, 3 => 2
  | 2, 1 => 3 | 2, 2 => 0 | 2, 3 => 1
  | 3, 1 => 2 | 3, 2 => 1 | 3, 3 => 0
  | _, _ => 0

/-- Multiplication in `F_4`. -/
def f4Mul (x y : Fin 4) : Fin 4 :=
  match x.val, y.val with
  | 0, _ => 0 | _, 0 => 0
  | 1, _ => y | _, 1 => x
  | 2, 2 => 3 | 2, 3 => 1
  | 3, 2 => 1 | 3, 3 => 2
  | _, _ => 0

/-- Action of `S_3 = Equiv.Perm (Fin 3)` on `F_4 = {0, 1, 2, 3}` fixing `0` (exact `Out(D_4)`). -/
def s3ActF4 (p : Equiv.Perm (Fin 3)) (x : Fin 4) : Fin 4 :=
  if h : x.val = 0 then 0
  else ⟨(p ⟨x.val - 1, by omega⟩).val + 1, by omega⟩

lemma s3ActF4_one (x : Fin 4) : s3ActF4 1 x = x := by
  revert x; decide +kernel

lemma s3ActF4_mul (p q : Equiv.Perm (Fin 3)) (x : Fin 4) :
    s3ActF4 (p * q) x = s3ActF4 p (s3ActF4 q x) := by
  by_cases h : x.val = 0
  · simp [s3ActF4, h]
  · simp only [s3ActF4, h, ↓reduceDIte, Nat.add_eq_zero_iff, one_ne_zero, and_false,
      Nat.add_sub_cancel, Equiv.Perm.mul_apply, Fin.eta]

/-- Hexacode `H6` (`[6, 3, 4]_4`, 64 codewords): `w` generated by `[I_3 | [[1,1,1],[1,ω,ω^2],[1,ω^2,ω]]]`. -/
def h6Encode (a b c : Fin 4) : Fin 6 → Fin 4
  | ⟨0, _⟩ => a
  | ⟨1, _⟩ => b
  | ⟨2, _⟩ => c
  | ⟨3, _⟩ => f4Add (f4Add a b) c
  | ⟨4, _⟩ => f4Add (f4Add a (f4Mul 2 b)) (f4Mul 3 c)
  | ⟨5, _⟩ => f4Add (f4Add a (f4Mul 3 b)) (f4Mul 2 c)

def InH6 (w : Fin 6 → Fin 4) : Prop :=
  w = h6Encode (w 0) (w 1) (w 2)

instance : DecidablePred InH6 := fun _ => inferInstanceAs (Decidable (_ = _))

def h6Action (g : MonPerm 6 (Equiv.Perm (Fin 3))) (w : Fin 6 → Fin 4) : Fin 6 → Fin 4 :=
  fun j => s3ActF4 (g.diag j) (w (g.perm.symm j))

lemma h6Action_one (w : Fin 6 → Fin 4) : h6Action 1 w = w := by
  funext j; simp [h6Action, perm_symm_one, s3ActF4_one]

lemma h6Action_mul (a b : MonPerm 6 (Equiv.Perm (Fin 3))) (w : Fin 6 → Fin 4) :
    h6Action (a * b) w = h6Action a (h6Action b w) := by
  funext j; simp [h6Action, perm_symm_mul, s3ActF4_mul]

/-- Full `(S_3)^6 ⋊ S_6` automorphism group preserving the hexacode `H6` (`|H6Aut| = 2160 = 3.S_6`).
Covers Orbit `#294 (d4^6 a1)`, and `64 ×` covers Orbit `#19 (D4^6)`. -/
def H6Aut : Subgroup (MonPerm 6 (Equiv.Perm (Fin 3))) where
  carrier := { g | ∀ w : Fin 6 → Fin 4, InH6 w → InH6 (h6Action g w) }
  one_mem' w hw := by simpa [h6Action_one] using hw
  mul_mem' {a b} ha hb w hw := by rw [h6Action_mul]; exact ha _ (hb w hw)
  inv_mem' {a} ha w hw := by
    let f : { x : Fin 6 → Fin 4 // InH6 x } → { x : Fin 6 → Fin 4 // InH6 x } :=
      fun x => ⟨h6Action a x.1, ha x.1 x.2⟩
    have hfinj : Function.Injective f := by
      intro x y hxy; apply Subtype.ext
      have h1 := congrArg (fun z : { x // InH6 x } => h6Action a⁻¹ z.1) hxy
      simpa [f, ← h6Action_mul, h6Action_one] using h1
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨w, hw⟩
    have heq : h6Action a⁻¹ w = y.1 := by
      have h1 := congrArg (fun z : { x // InH6 x } => h6Action a⁻¹ z.1) hy
      simpa [f, ← h6Action_mul, h6Action_one] using h1.symm
    rw [heq]; exact y.2

/-- Orbit `#295 (d4^5 a2 a1^3)`: 1-point stabilizer in `H6Aut` (`≤ 360`). -/
def H6Stab1 : Subgroup H6Aut where
  carrier := { g | g.1.perm 0 = 0 }
  one_mem' := rfl
  mul_mem' {a b} ha hb := by change a.1.perm (b.1.perm 0) = 0; rw [hb, ha]
  inv_mem' {a} ha := by
    change a.1.perm.symm 0 = 0
    exact (Equiv.symm_apply_eq a.1.perm).mpr ha.symm

/-- Orbit `#288 (d5 d4^5)`: 1-point + fixed nonzero coset `1` stabilizer in `H6Aut` (`≤ 120`). -/
def H6Stab1Coset : Subgroup H6Aut where
  carrier := { g | g.1.perm 0 = 0 ∧ g.1.diag 0 0 = 0 }
  one_mem' := ⟨rfl, rfl⟩
  mul_mem' {a b} ha hb := by
    refine ⟨?_, ?_⟩
    · change a.1.perm (b.1.perm 0) = 0; rw [hb.1, ha.1]
    · change (a.1.diag 0) ((b.1.diag (a.1.perm.symm 0)) 0) = 0
      have h0 : a.1.perm.symm 0 = 0 := (Equiv.symm_apply_eq a.1.perm).mpr ha.1.symm
      rw [h0, hb.2, ha.2]
  inv_mem' {a} ha := by
    refine ⟨?_, ?_⟩
    · change a.1.perm.symm 0 = 0; exact (Equiv.symm_apply_eq a.1.perm).mpr ha.1.symm
    · change (a.1.diag (a.1.perm 0)).symm 0 = 0
      rw [ha.1]; exact (Equiv.symm_apply_eq (a.1.diag 0)).mpr ha.2.symm

/-- Orbit `#296 (d4^4 a3 a1^6)`: 2-set stabilizer `{0, 1}` in `H6Aut` (`≤ 144`). -/
def H6Stab2Set : Subgroup H6Aut where
  carrier := { g | ∀ x : Fin 6, x ∈ ({0, 1} : Finset (Fin 6)) → g.1.perm x ∈ ({0, 1} : Finset (Fin 6)) }
  one_mem' _ hx := hx
  mul_mem' {a b} ha hb x hx := ha (b.1.perm x) (hb x hx)
  inv_mem' {a} ha x hx := by
    have hsub : Finset.image a.1.perm ({0, 1} : Finset (Fin 6)) ⊆ {0, 1} := by
      intro y hy; rcases Finset.mem_image.mp hy with ⟨z, hz, rfl⟩; exact ha z hz
    have hcard : (Finset.image a.1.perm ({0, 1} : Finset (Fin 6))).card = ({0, 1} : Finset (Fin 6)).card :=
      Finset.card_image_of_injective _ a.1.perm.injective
    have heq := Finset.eq_of_subset_of_card_le hsub (le_of_eq hcard.symm)
    rw [← heq] at hx
    rcases Finset.mem_image.mp hx with ⟨z, hz, hza⟩
    have : a.1.perm.symm x = z := by rw [← hza]; simp
    simpa [this] using hz

/-- Affine line predicate on the affine plane `AG(2, 3) = (ZMod 3)^2`:
`L = {p | a*p.1 + b*p.2 = c}` with `(a, b) ≠ (0, 0)`. -/
def IsAG23Line (L : Finset (ZMod 3 × ZMod 3)) : Prop :=
  ∃ a b c : ZMod 3, (a ≠ 0 ∨ b ≠ 0) ∧
    L = Finset.univ.filter (fun p : ZMod 3 × ZMod 3 => a * p.1 + b * p.2 = c)

/-- Orbit `#297 (d4^4 a1^9)`: collineation group `Aut(AG(2, 3)) ≅ AGL_2(3)` (`|AG23Aut| = 432`). -/
def AG23Aut : Subgroup (Equiv.Perm (ZMod 3 × ZMod 3)) where
  carrier := { σ | ∀ L : Finset (ZMod 3 × ZMod 3), IsAG23Line L → IsAG23Line (L.image σ) }
  one_mem' L hL := by simpa using hL
  mul_mem' {a b} ha hb L hL := by
    have h1 := ha (L.image b) (hb L hL)
    simpa [Finset.image_image] using h1
  inv_mem' {a} ha L hL := by
    let _ := Classical.decPred IsAG23Line
    let f : { X : Finset (ZMod 3 × ZMod 3) // IsAG23Line X } →
        { X : Finset (ZMod 3 × ZMod 3) // IsAG23Line X } :=
      fun X => ⟨X.1.image a, ha X.1 X.2⟩
    have hfinj : Function.Injective f := by
      intro X Y hXY; apply Subtype.ext
      have h1 := congrArg (fun Z : { X // IsAG23Line X } => Z.1.image a.symm) hXY
      simpa [f, Finset.image_image] using h1
    obtain ⟨Y, hY⟩ := Finite.surjective_of_injective hfinj ⟨L, hL⟩
    have heq : L.image a.symm = Y.1 := by
      have h1 := congrArg (fun Z : { X // IsAG23Line X } => Z.1.image a.symm) hY
      simpa [f, Finset.image_image] using h1.symm
    change IsAG23Line (L.image a.symm)
    rw [heq]; exact Y.2

noncomputable instance : Fintype H6Aut := letI := Classical.decPred (· ∈ H6Aut); inferInstance
noncomputable instance : Fintype H6Stab1 := letI := Classical.decPred (· ∈ H6Stab1); inferInstance
noncomputable instance : Fintype H6Stab1Coset := letI := Classical.decPred (· ∈ H6Stab1Coset); inferInstance
noncomputable instance : Fintype H6Stab2Set := letI := Classical.decPred (· ∈ H6Stab2Set); inferInstance
noncomputable instance : Fintype AG23Aut := letI := Classical.decPred (· ∈ AG23Aut); inferInstance

/-! ### 7. Group V: Direct Glue Codes `#18 (A5^4 D4)` & `#20 (A4^6)` -/

/-- Exact glue code for Niemeier lattice `A5^4 D4` inside `(ZMod 6)^4 × Fin 4` (order 72):
generated by `(2,2,2,0; 0)`, `(0,2,4,2; 0)`, `(3,3,0,0; 1)`, `(3,0,3,0; 2)`, `(3,0,0,3; 3)`. -/
def glue18Encode (a b : ZMod 3) (c d e : ZMod 2) : (Fin 4 → ZMod 6) × Fin 4 :=
  let v : Fin 4 → ZMod 6 := fun i =>
    match i with
    | ⟨0, _⟩ => 2 * (a.val : ZMod 6) + 3 * ((c.val + d.val + e.val : ℕ) : ZMod 6)
    | ⟨1, _⟩ => 2 * ((a.val + b.val : ℕ) : ZMod 6) + 3 * (c.val : ZMod 6)
    | ⟨2, _⟩ => 2 * ((a.val + 2 * b.val : ℕ) : ZMod 6) + 3 * (d.val : ZMod 6)
    | ⟨3, _⟩ => 2 * (b.val : ZMod 6) + 3 * (e.val : ZMod 6)
  let d4 : Fin 4 :=
    f4Add (f4Add (if c = 1 then 1 else 0) (if d = 1 then 2 else 0)) (if e = 1 then 3 else 0)
  (v, d4)

def InGlueA5_4_D4 (x : (Fin 4 → ZMod 6) × Fin 4) : Prop :=
  ∃ (a b : ZMod 3) (c d e : ZMod 2), x = glue18Encode a b c d e

instance : DecidablePred InGlueA5_4_D4 :=
  fun _ => inferInstanceAs (Decidable (∃ (_ _ : ZMod 3) (_ _ _ : ZMod 2), _))

/-- Sign element in `(ZMod 3)ˣ ≅ {±1}` acting as `±1` on `ZMod 6` or `ZMod 5`. -/
def unitSign6 (u : (ZMod 3)ˣ) : ZMod 6 := if (u : ZMod 3) = 1 then 1 else 5

lemma unitSign6_one : unitSign6 1 = 1 := rfl
lemma unitSign6_mul (u v : (ZMod 3)ˣ) : unitSign6 (u * v) = unitSign6 u * unitSign6 v := by
  revert u v; decide +kernel

def glue18Action (g : MonPerm 4 (ZMod 3)ˣ × Equiv.Perm (Fin 3))
    (x : (Fin 4 → ZMod 6) × Fin 4) : (Fin 4 → ZMod 6) × Fin 4 :=
  (fun j => unitSign6 (g.1.diag j) * x.1 (g.1.perm.symm j), s3ActF4 g.2 x.2)

lemma glue18Action_one (x : (Fin 4 → ZMod 6) × Fin 4) : glue18Action 1 x = x := by
  rcases x with ⟨v, d⟩
  apply Prod.ext
  · funext j; simp [glue18Action, perm_symm_one, unitSign6_one]
  · simp [glue18Action, s3ActF4_one]

lemma glue18Action_mul (a b : MonPerm 4 (ZMod 3)ˣ × Equiv.Perm (Fin 3))
    (x : (Fin 4 → ZMod 6) × Fin 4) :
    glue18Action (a * b) x = glue18Action a (glue18Action b x) := by
  rcases x with ⟨v, d⟩
  apply Prod.ext
  · funext j; simp [glue18Action, perm_symm_mul, unitSign6_mul, mul_assoc]
  · simp [glue18Action, s3ActF4_mul]

/-- Orbit `#18 (A5^4 D4)`: exact outer automorphism group preserving `GlueA5_4_D4` (`≤ 48`; `72 × 48 = 3456`). -/
def GlueA5_4_D4Aut : Subgroup (MonPerm 4 (ZMod 3)ˣ × Equiv.Perm (Fin 3)) where
  carrier := { g | ∀ x, InGlueA5_4_D4 x → InGlueA5_4_D4 (glue18Action g x) }
  one_mem' x hx := by simpa [glue18Action_one] using hx
  mul_mem' {a b} ha hb x hx := by rw [glue18Action_mul]; exact ha _ (hb x hx)
  inv_mem' {a} ha x hx := by
    let f : { y // InGlueA5_4_D4 y } → { y // InGlueA5_4_D4 y } :=
      fun y => ⟨glue18Action a y.1, ha y.1 y.2⟩
    have hfinj : Function.Injective f := by
      intro u v huv; apply Subtype.ext
      have h1 := congrArg (fun z : { y // InGlueA5_4_D4 y } => glue18Action a⁻¹ z.1) huv
      simpa [f, ← glue18Action_mul, glue18Action_one] using h1
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨x, hx⟩
    have heq : glue18Action a⁻¹ x = y.1 := by
      have h1 := congrArg (fun z : { y // InGlueA5_4_D4 y } => glue18Action a⁻¹ z.1) hy
      simpa [f, ← glue18Action_mul, glue18Action_one] using h1.symm
    rw [heq]; exact y.2

/-- Exact `[6, 3, 4]_5` MDS glue code for Niemeier lattice `A4^6` inside `(ZMod 5)^6` (order 125). -/
def glue20GenRow (i : Fin 3) (j : Fin 6) : ZMod 5 :=
  match i.val, j.val with
  | 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 4 | 0, 4 => 4 | 0, 5 => 1
  | 1, 0 => 1 | 1, 1 => 1 | 1, 2 => 0 | 1, 3 => 1 | 1, 4 => 4 | 1, 5 => 4
  | 2, 0 => 1 | 2, 1 => 4 | 2, 2 => 1 | 2, 3 => 0 | 2, 4 => 1 | 2, 5 => 4
  | _, _ => 0

def InGlueA4_6 (w : Fin 6 → ZMod 5) : Prop :=
  ∃ a b c : ZMod 5, w = fun j => a * glue20GenRow 0 j + b * glue20GenRow 1 j + c * glue20GenRow 2 j

instance : DecidablePred InGlueA4_6 := fun _ => inferInstanceAs (Decidable (∃ (_ _ _ : ZMod 5), _))

def unitSign5 (u : (ZMod 3)ˣ) : ZMod 5 := if (u : ZMod 3) = 1 then 1 else 4

lemma unitSign5_one : unitSign5 1 = 1 := rfl
lemma unitSign5_mul (u v : (ZMod 3)ˣ) : unitSign5 (u * v) = unitSign5 u * unitSign5 v := by
  revert u v; decide +kernel

def glue20Action (g : MonPerm 6 (ZMod 3)ˣ) (w : Fin 6 → ZMod 5) : Fin 6 → ZMod 5 :=
  fun j => unitSign5 (g.diag j) * w (g.perm.symm j)

lemma glue20Action_one (w : Fin 6 → ZMod 5) : glue20Action 1 w = w := by
  funext j; simp [glue20Action, perm_symm_one, unitSign5_one]

lemma glue20Action_mul (a b : MonPerm 6 (ZMod 3)ˣ) (w : Fin 6 → ZMod 5) :
    glue20Action (a * b) w = glue20Action a (glue20Action b w) := by
  funext j; simp [glue20Action, perm_symm_mul, unitSign5_mul, mul_assoc]

/-- Orbit `#20 (A4^6)`: exact outer automorphism group preserving `GlueA4_6` (`≤ 240`; `125 × 240 = 30000`). -/
def GlueA4_6Aut : Subgroup (MonPerm 6 (ZMod 3)ˣ) where
  carrier := { g | ∀ w, InGlueA4_6 w → InGlueA4_6 (glue20Action g w) }
  one_mem' w hw := by simpa [glue20Action_one] using hw
  mul_mem' {a b} ha hb w hw := by rw [glue20Action_mul]; exact ha _ (hb w hw)
  inv_mem' {a} ha w hw := by
    let f : { y // InGlueA4_6 y } → { y // InGlueA4_6 y } :=
      fun y => ⟨glue20Action a y.1, ha y.1 y.2⟩
    have hfinj : Function.Injective f := by
      intro u v huv; apply Subtype.ext
      have h1 := congrArg (fun z : { y // InGlueA4_6 y } => glue20Action a⁻¹ z.1) huv
      simpa [f, ← glue20Action_mul, glue20Action_one] using h1
    obtain ⟨y, hy⟩ := Finite.surjective_of_injective hfinj ⟨w, hw⟩
    have heq : glue20Action a⁻¹ w = y.1 := by
      have h1 := congrArg (fun z : { y // InGlueA4_6 y } => glue20Action a⁻¹ z.1) hy
      simpa [f, ← glue20Action_mul, glue20Action_one] using h1.symm
    rw [heq]; exact y.2

noncomputable instance : Fintype GlueA5_4_D4Aut := letI := Classical.decPred (· ∈ GlueA5_4_D4Aut); inferInstance
noncomputable instance : Fintype GlueA4_6Aut := letI := Classical.decPred (· ∈ GlueA4_6Aut); inferInstance

/-! ### 8. Direct Binding of All 21 Uncounted Census Entries to Concrete Group Cardinalities -/

/-- For each of the 21 uncounted census indices (`|Aut(diag)| > 10^6` in McCullough Prop. 4),
returns the exact cardinality of its concrete glue-code / lattice automorphism group. -/
noncomputable def uncounted21Bound (i : Fin 307) : ℕ :=
  match i.val with
  | 17  => Fintype.card { x // InGlueA5_4_D4 x } * Fintype.card GlueA5_4_D4Aut   -- #18 A5^4 D4
  | 18  => Fintype.card { x // InH6 x } * Fintype.card H6Aut                     -- #19 D4^6
  | 19  => Fintype.card { x // InGlueA4_6 x } * Fintype.card GlueA4_6Aut         -- #20 A4^6
  | 20  => Fintype.card { x // InO8 x } * Fintype.card O8MonAut                  -- #21 A3^8
  | 21  => Fintype.card { x // InG12 x } * Fintype.card G12MonAut                -- #22 A2^12
  | 22  => Fintype.card AffStabA1_24                                             -- #23 A1^24 (direct Leech24!)
  | 287 => Fintype.card H6Stab1Coset                                             -- #288 d5 d4^5
  | 292 => Fintype.card G12StabSignedPair                                        -- #293 a5 a2^10 (S_6)
  | 293 => Fintype.card H6Aut                                                    -- #294 d4^6 a1
  | 294 => Fintype.card H6Stab1                                                  -- #295 d4^5 a2 a1^3
  | 295 => Fintype.card H6Stab2Set                                               -- #296 d4^4 a3 a1^6
  | 296 => Fintype.card AG23Aut                                                  -- #297 d4^4 a1^9
  | 297 => Fintype.card O8StabPt                                                 -- #298 d4 a3^7
  | 298 => Fintype.card G24Stab3                                                 -- #299 d4 a1^21
  | 300 => Fintype.card H8StabPt                                                 -- #301 a4 a3^7
  | 301 => Fintype.card O8MonAut                                                 -- #302 a3^8 a1
  | 302 => Fintype.card G12StabPtSign                                            -- #303 a3 a2^11
  | 303 => Fintype.card G24Stab2                                                 -- #304 a3 a1^22
  | 304 => Fintype.card G12MonAut                                                -- #305 a2^12 a1
  | 305 => Fintype.card G24Stab1                                                 -- #306 a2 a1^23
  | 306 => Fintype.card G24Aut                                                   -- #307 a1^25
  | _   => (census307 i).g

end Leech4C
