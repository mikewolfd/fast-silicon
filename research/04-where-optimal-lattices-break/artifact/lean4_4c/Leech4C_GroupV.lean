/-
  Leech4C_GroupV.lean
  ===================
  Pure-kernel Lean 4.36 proofs for Group V (2 deep-hole orbits):
    - Orbit `#18 (A5^4 D4)`: |GlueA5_4_D4| = 72, |GlueA5_4_D4Aut| ≤ 48, product ≤ 3456.
    - Orbit `#20 (A4^6)`:    |GlueA4_6| = 125, |GlueA4_6Aut| ≤ 240, product ≤ 30000.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/
import Leech4CDefs

open scoped BigOperators
open Leech4C

namespace Leech4C.GroupV

/-! ### Reusable Cardinality Helper -/

lemma card_le_of_finset_embed {α β : Type*} [Fintype α] [DecidableEq β]
    (f : α → β) (hf : Function.Injective f) (S : Finset β) (hS : ∀ a : α, f a ∈ S) :
    Fintype.card α ≤ S.card := by
  let g : α → S := fun a => ⟨f a, hS a⟩
  have hg : Function.Injective g := fun a₁ a₂ h => hf (congrArg Subtype.val h)
  simpa [Fintype.card_coe] using Fintype.card_le_of_injective g hg

/-! ### Part 1: Orbit `#18 (A5^4 D4)` — Exact Glue Code (72) & Outer Automorphism Group (≤ 48) -/

private def decodeGlue18 (x : (Fin 4 → ZMod 6) × Fin 4) :
    ZMod 3 × ZMod 3 × ZMod 2 × ZMod 2 × ZMod 2 :=
  let v := x.1
  (((2 * (v 0).val : ℕ) : ZMod 3),
   ((2 * (v 3).val : ℕ) : ZMod 3),
   (((v 1).val : ℕ) : ZMod 2),
   (((v 2).val : ℕ) : ZMod 2),
   (((v 3).val : ℕ) : ZMod 2))

private lemma decodeGlue18_encode (p : ZMod 3 × ZMod 3 × ZMod 2 × ZMod 2 × ZMod 2) :
    decodeGlue18 (glue18Encode p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2) = p := by
  rcases p with ⟨a, b, c, d, e⟩
  revert a b c d e
  decide +kernel

private lemma inGlue18_iff_decode (x : (Fin 4 → ZMod 6) × Fin 4) :
    InGlueA5_4_D4 x ↔
      let p := decodeGlue18 x
      x = glue18Encode p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2 := by
  constructor
  · rintro ⟨a, b, c, d, e, rfl⟩
    have hd := decodeGlue18_encode (a, b, c, d, e)
    dsimp only at hd ⊢
    rw [hd]
  · intro hx
    let p := decodeGlue18 x
    exact ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2, hx⟩

lemma card_glueA5_4_D4 : Fintype.card { x // InGlueA5_4_D4 x } = 72 := by
  let e : ZMod 3 × ZMod 3 × ZMod 2 × ZMod 2 × ZMod 2 ≃ { x // InGlueA5_4_D4 x } :=
    { toFun := fun p => ⟨glue18Encode p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2,
        ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2, rfl⟩⟩
      invFun := fun x => decodeGlue18 x.1
      left_inv := decodeGlue18_encode
      right_inv := fun ⟨x, hx⟩ => by
        apply Subtype.ext
        exact ((inGlue18_iff_decode x).mp hx).symm }
  rw [← Fintype.card_congr e]
  decide +kernel

private def checkGlue18Raw (v0 v1 v2 v3 d4 : Nat) : Bool :=
  let a := (2 * v0) % 3
  let b := (2 * v3) % 3
  let c := v1 % 2
  let d := v2 % 2
  let e := v3 % 2
  let u0 := (2 * a + 3 * (c + d + e)) % 6
  let u1 := (2 * (a + b) + 3 * c) % 6
  let u2 := (2 * (a + 2 * b) + 3 * d) % 6
  let u3 := (2 * b + 3 * e) % 6
  let ud := (if c == 1 then 1 else 0) ^^^ (if d == 1 then 2 else 0) ^^^ (if e == 1 then 3 else 0)
  v0 == u0 && v1 == u1 && v2 == u2 && v3 == u3 && d4 == ud

private lemma checkGlue18Raw_of_inGlue18 (x : (Fin 4 → ZMod 6) × Fin 4)
    (hx : InGlueA5_4_D4 x) :
    checkGlue18Raw (x.1 0).val (x.1 1).val (x.1 2).val (x.1 3).val x.2.val = true := by
  rcases hx with ⟨a, b, c, d, e, rfl⟩
  revert a b c d e
  decide +kernel

private def gens18 : List (Nat × Nat × Nat × Nat × Nat) :=
  [(2, 2, 2, 0, 0), (0, 2, 4, 2, 0), (3, 3, 0, 0, 1), (3, 0, 3, 0, 2), (3, 0, 0, 3, 3)]

private lemma gens18_mem :
    InGlueA5_4_D4 (glue18Encode 1 0 0 0 0) ∧
    InGlueA5_4_D4 (glue18Encode 0 1 0 0 0) ∧
    InGlueA5_4_D4 (glue18Encode 0 0 1 0 0) ∧
    InGlueA5_4_D4 (glue18Encode 0 0 0 1 0) ∧
    InGlueA5_4_D4 (glue18Encode 0 0 0 0 1) :=
  ⟨⟨1,0,0,0,0,rfl⟩, ⟨0,1,0,0,0,rfl⟩, ⟨0,0,1,0,0,rfl⟩, ⟨0,0,0,1,0,rfl⟩, ⟨0,0,0,0,1,rfl⟩⟩

private def perms4 : List (Nat × Nat × Nat × Nat) :=
  [(0,1,2,3),(0,1,3,2),(0,2,1,3),(0,2,3,1),(0,3,1,2),(0,3,2,1),
   (1,0,2,3),(1,0,3,2),(1,2,0,3),(1,2,3,0),(1,3,0,2),(1,3,2,0),
   (2,0,1,3),(2,0,3,1),(2,1,0,3),(2,1,3,0),(2,3,0,1),(2,3,1,0),
   (3,0,1,2),(3,0,2,1),(3,1,0,2),(3,1,2,0),(3,2,0,1),(3,2,1,0)]

private def perms3 : List (Nat × Nat × Nat) :=
  [(1,2,3),(1,3,2),(2,1,3),(2,3,1),(3,1,2),(3,2,1)]

private def signs4 : List (Nat × Nat × Nat × Nat) :=
  let b := [1, 5]
  b.flatMap fun s0 => b.flatMap fun s1 => b.flatMap fun s2 => b.map fun s3 => (s0, s1, s2, s3)

private def eval4 (v : Nat × Nat × Nat × Nat × Nat) (idx : Nat) : Nat :=
  match idx with
  | 0 => v.1
  | 1 => v.2.1
  | 2 => v.2.2.1
  | _ => v.2.2.2.1

private def evalS3 (p3 : Nat × Nat × Nat) (d : Nat) : Nat :=
  match d with
  | 0 => 0
  | 1 => p3.1
  | 2 => p3.2.1
  | _ => p3.2.2

private def checkAut18 (p4 : Nat × Nat × Nat × Nat) (s4 : Nat × Nat × Nat × Nat)
    (p3 : Nat × Nat × Nat) : Bool :=
  gens18.all fun v =>
    checkGlue18Raw
      ((s4.1 * eval4 v p4.1) % 6)
      ((s4.2.1 * eval4 v p4.2.1) % 6)
      ((s4.2.2.1 * eval4 v p4.2.2.1) % 6)
      ((s4.2.2.2 * eval4 v p4.2.2.2) % 6)
      (evalS3 p3 v.2.2.2.2)

private def validAut18List : List ((Nat × Nat × Nat × Nat) × (Nat × Nat × Nat × Nat) × (Nat × Nat × Nat)) :=
  (perms4.flatMap fun p4 => signs4.flatMap fun s4 => perms3.map fun p3 => (p4, s4, p3)).filter
    fun t => checkAut18 t.1 t.2.1 t.2.2

private lemma validAut18List_length : validAut18List.length = 48 := by
  decide +kernel

private def aut18Encode (g : GlueA5_4_D4Aut) :
    (Nat × Nat × Nat × Nat) × (Nat × Nat × Nat × Nat) × (Nat × Nat × Nat) :=
  let p := g.1.1.perm.symm
  let s := fun j => (unitSign6 (g.1.1.diag j)).val
  let q := g.1.2
  (((p 0).val, (p 1).val, (p 2).val, (p 3).val),
   (s 0, s 1, s 2, s 3),
   ((q 0).val + 1, (q 1).val + 1, (q 2).val + 1))

private lemma unitSign6_inj : Function.Injective (fun u : (ZMod 3)ˣ => (unitSign6 u).val) := by
  decide +kernel

private lemma aut18Encode_inj : Function.Injective aut18Encode := by
  intro g₁ g₂ h
  apply Subtype.ext
  apply Prod.ext
  · apply MonPerm.ext
    · apply Equiv.symm_bijective.injective
      ext j; fin_cases j
      · exact congrArg (fun t => t.1.1) h
      · exact congrArg (fun t => t.1.2.1) h
      · exact congrArg (fun t => t.1.2.2.1) h
      · exact congrArg (fun t => t.1.2.2.2) h
    · funext j; apply unitSign6_inj; fin_cases j
      · exact congrArg (fun t => t.2.1.1) h
      · exact congrArg (fun t => t.2.1.2.1) h
      · exact congrArg (fun t => t.2.1.2.2.1) h
      · exact congrArg (fun t => t.2.1.2.2.2) h
  · ext j; fin_cases j
    · have hq := congrArg (fun t => t.2.2.1) h; dsimp [aut18Encode] at hq
      change (g₁.1.2 0).val = (g₂.1.2 0).val; omega
    · have hq := congrArg (fun t => t.2.2.2.1) h; dsimp [aut18Encode] at hq
      change (g₁.1.2 1).val = (g₂.1.2 1).val; omega
    · have hq := congrArg (fun t => t.2.2.2.2) h; dsimp [aut18Encode] at hq
      change (g₁.1.2 2).val = (g₂.1.2 2).val; omega

private lemma perm4_mem_perms4 (p : Equiv.Perm (Fin 4)) :
    ((p 0).val, (p 1).val, (p 2).val, (p 3).val) ∈ perms4 := by
  revert p; decide +kernel

private lemma perm3_mem_perms3 (q : Equiv.Perm (Fin 3)) :
    ((q 0).val + 1, (q 1).val + 1, (q 2).val + 1) ∈ perms3 := by
  revert q; decide +kernel

private lemma sign4_mem_signs4 (d : Fin 4 → (ZMod 3)ˣ) :
    ((unitSign6 (d 0)).val, (unitSign6 (d 1)).val,
     (unitSign6 (d 2)).val, (unitSign6 (d 3)).val) ∈ signs4 := by
  revert d; decide +kernel

private lemma aut18Encode_mem_valid (g : GlueA5_4_D4Aut) :
    aut18Encode g ∈ validAut18List := by
  rw [validAut18List, List.mem_filter]
  refine ⟨?_, ?_⟩
  · simp only [List.mem_flatMap, List.mem_map]
    exact ⟨_, perm4_mem_perms4 g.1.1.perm.symm, _, sign4_mem_signs4 g.1.1.diag,
      _, perm3_mem_perms3 g.1.2, rfl⟩
  · have h0 := checkGlue18Raw_of_inGlue18 _ (g.2 _ gens18_mem.1)
    have h1 := checkGlue18Raw_of_inGlue18 _ (g.2 _ gens18_mem.2.1)
    have h2 := checkGlue18Raw_of_inGlue18 _ (g.2 _ gens18_mem.2.2.1)
    have h3 := checkGlue18Raw_of_inGlue18 _ (g.2 _ gens18_mem.2.2.2.1)
    have h4 := checkGlue18Raw_of_inGlue18 _ (g.2 _ gens18_mem.2.2.2.2)
    have hmul : ∀ (u : (ZMod 3)ˣ) (z : ZMod 6),
        (unitSign6 u * z).val = ((unitSign6 u).val * z.val) % 6 := by
      intro u z; revert u z; decide +kernel
    have hs3 : ∀ (q : Equiv.Perm (Fin 3)) (d : Fin 4),
        (s3ActF4 q d).val = evalS3 ((q 0).val + 1, (q 1).val + 1, (q 2).val + 1) d.val := by
      intro q d; revert q d; decide +kernel
    have hev0 : ∀ i : Fin 4, ((glue18Encode 1 0 0 0 0).1 i).val = eval4 (2, 2, 2, 0, 0) i.val := by
      intro i; fin_cases i <;> rfl
    have hev1 : ∀ i : Fin 4, ((glue18Encode 0 1 0 0 0).1 i).val = eval4 (0, 2, 4, 2, 0) i.val := by
      intro i; fin_cases i <;> rfl
    have hev2 : ∀ i : Fin 4, ((glue18Encode 0 0 1 0 0).1 i).val = eval4 (3, 3, 0, 0, 1) i.val := by
      intro i; fin_cases i <;> rfl
    have hev3 : ∀ i : Fin 4, ((glue18Encode 0 0 0 1 0).1 i).val = eval4 (3, 0, 3, 0, 2) i.val := by
      intro i; fin_cases i <;> rfl
    have hev4 : ∀ i : Fin 4, ((glue18Encode 0 0 0 0 1).1 i).val = eval4 (3, 0, 0, 3, 3) i.val := by
      intro i; fin_cases i <;> rfl
    simp only [glue18Action, hmul, hs3, hev0] at h0
    simp only [glue18Action, hmul, hs3, hev1] at h1
    simp only [glue18Action, hmul, hs3, hev2] at h2
    simp only [glue18Action, hmul, hs3, hev3] at h3
    simp only [glue18Action, hmul, hs3, hev4] at h4
    simp only [checkAut18, gens18, aut18Encode, List.all_cons, List.all_nil, Bool.and_true,
      Bool.and_eq_true]
    exact ⟨h0, h1, h2, h3, h4⟩

lemma card_glueA5_4_D4Aut_le : Fintype.card GlueA5_4_D4Aut ≤ 48 := by
  have h1 := card_le_of_finset_embed aut18Encode aut18Encode_inj validAut18List.toFinset
    (fun g => List.mem_toFinset.mpr (aut18Encode_mem_valid g))
  have h2 : validAut18List.toFinset.card ≤ validAut18List.length := List.toFinset_card_le _
  have h3 := validAut18List_length
  omega

/-! ### Part 2: Orbit `#20 (A4^6)` — Exact `[6, 3, 4]_5` MDS Glue Code (125) & Automorphisms (≤ 240) -/

private def glue20Encode (a b c : ZMod 5) : Fin 6 → ZMod 5 :=
  fun j => a * glue20GenRow 0 j + b * glue20GenRow 1 j + c * glue20GenRow 2 j

private def decodeGlue20 (w : Fin 6 → ZMod 5) : ZMod 5 × ZMod 5 × ZMod 5 :=
  let b := w 0 - w 2
  let c := b - w 1
  let a := w 2 - c
  (a, b, c)

private lemma decodeGlue20_encode (p : ZMod 5 × ZMod 5 × ZMod 5) :
    decodeGlue20 (glue20Encode p.1 p.2.1 p.2.2) = p := by
  rcases p with ⟨a, b, c⟩
  revert a b c
  decide +kernel

private lemma inGlue20_iff_decode (w : Fin 6 → ZMod 5) :
    InGlueA4_6 w ↔
      let p := decodeGlue20 w
      w = glue20Encode p.1 p.2.1 p.2.2 := by
  constructor
  · rintro ⟨a, b, c, rfl⟩
    change glue20Encode a b c =
      glue20Encode (decodeGlue20 (glue20Encode a b c)).1
        (decodeGlue20 (glue20Encode a b c)).2.1
        (decodeGlue20 (glue20Encode a b c)).2.2
    rw [decodeGlue20_encode (a, b, c)]
  · intro hw
    let p := decodeGlue20 w
    exact ⟨p.1, p.2.1, p.2.2, hw⟩

lemma card_glueA4_6 : Fintype.card { x // InGlueA4_6 x } = 125 := by
  let e : ZMod 5 × ZMod 5 × ZMod 5 ≃ { x // InGlueA4_6 x } :=
    { toFun := fun p => ⟨glue20Encode p.1 p.2.1 p.2.2, ⟨p.1, p.2.1, p.2.2, rfl⟩⟩
      invFun := fun x => decodeGlue20 x.1
      left_inv := decodeGlue20_encode
      right_inv := fun ⟨x, hx⟩ => by
        apply Subtype.ext
        exact ((inGlue20_iff_decode x).mp hx).symm }
  rw [← Fintype.card_congr e]
  decide +kernel

private def insertEverywhere (x : Nat) : List Nat → List (List Nat)
  | [] => [[x]]
  | y :: ys => (x :: y :: ys) :: (insertEverywhere x ys).map (y :: ·)

private def permsList : List Nat → List (List Nat)
  | [] => [[]]
  | x :: xs => (permsList xs).flatMap (insertEverywhere x)

private def perms6 : List (List Nat) := permsList [0, 1, 2, 3, 4, 5]

private def g20RowNat (r j : Nat) : Nat :=
  match r, j with
  | 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 4 | 0, 4 => 4 | 0, 5 => 1
  | 1, 0 => 1 | 1, 1 => 1 | 1, 2 => 0 | 1, 3 => 1 | 1, 4 => 4 | 1, 5 => 4
  | 2, 0 => 1 | 2, 1 => 4 | 2, 2 => 1 | 2, 3 => 0 | 2, 4 => 1 | 2, 5 => 4
  | _, _ => 0

private def solveCoord20 (pk t0k t1k t2k : Nat) : Option Nat :=
  let ok1 := (g20RowNat 0 pk % 5 == t0k) && (g20RowNat 1 pk % 5 == t1k) && (g20RowNat 2 pk % 5 == t2k)
  let ok4 := ((4 * g20RowNat 0 pk) % 5 == t0k) && ((4 * g20RowNat 1 pk) % 5 == t1k) && ((4 * g20RowNat 2 pk) % 5 == t2k)
  if ok1 then some 1 else if ok4 then some 4 else none

private def forcedSign20 (p : List Nat) (s1 s2 : Nat) : Option (Nat × Nat × Nat) :=
  match p with
  | [p0, p1, p2, p3, p4, p5] =>
    let target (r : Nat) : Nat × Nat × Nat :=
      let x0 := g20RowNat r p0 % 5
      let x1 := (s1 * g20RowNat r p1) % 5
      let x2 := (s2 * g20RowNat r p2) % 5
      let b := (x0 + 5 - x2) % 5
      let c := (b + 5 - x1) % 5
      let a := (x2 + 5 - c) % 5
      ((4 * a + b) % 5, (4 * a + 4 * b + c) % 5, (a + 4 * b + 4 * c) % 5)
    let t0 := target 0; let t1 := target 1; let t2 := target 2
    match solveCoord20 p3 t0.1 t1.1 t2.1, solveCoord20 p4 t0.2.1 t1.2.1 t2.2.1,
          solveCoord20 p5 t0.2.2 t1.2.2 t2.2.2 with
    | some s3, some s4, some s5 => some (s3, s4, s5)
    | _, _, _ => none
  | _ => none

private def validAut20Half : List (List Nat × Nat × Nat) :=
  (perms6.flatMap fun p => [1, 4].flatMap fun s1 => [1, 4].map fun s2 => (p, s1, s2)).filter
    fun t => (forcedSign20 t.1 t.2.1 t.2.2).isSome

private lemma validAut20Half_length : validAut20Half.length = 120 := by
  decide +kernel

private lemma mem_insertEverywhere_erase (x : Nat) :
    ∀ (l : List Nat), x ∈ l → l ∈ insertEverywhere x (l.erase x)
  | [], h => by simp at h
  | y :: ys, h => by
    by_cases hxy : y = x
    · subst hxy; cases ys <;> simp [insertEverywhere, List.erase_cons_head]
    · have hmem : x ∈ ys := by
        simp only [List.mem_cons] at h
        rcases h with rfl | h'
        · exact absurd rfl hxy
        · exact h'
      have ih := mem_insertEverywhere_erase x ys hmem
      have herase : (y :: ys).erase x = y :: ys.erase x :=
        List.erase_cons_tail (by simp [hxy])
      rw [herase]
      simp only [insertEverywhere, List.mem_cons, List.mem_map]
      exact Or.inr ⟨ys, ih, rfl⟩

private lemma mem_permsList :
    ∀ (s l : List Nat), s.Nodup → l.Nodup → (∀ a, a ∈ l ↔ a ∈ s) → l ∈ permsList s
  | [], l, _, _, hiff => by
    cases l with
    | nil => simp [permsList]
    | cons a as => exfalso; exact List.not_mem_nil ((hiff a).mp (List.mem_cons_self ..))
  | x :: xs, l, hs, hl, hiff => by
    simp only [permsList, List.mem_flatMap]
    have hx : x ∈ l := (hiff x).mpr (List.mem_cons_self ..)
    have hxs_nodup : xs.Nodup := (List.nodup_cons.mp hs).2
    have hx_nmem : x ∉ xs := (List.nodup_cons.mp hs).1
    refine ⟨l.erase x, mem_permsList xs (l.erase x) hxs_nodup (hl.erase x) ?_,
      mem_insertEverywhere_erase x l hx⟩
    intro a
    rw [hl.mem_erase_iff, hiff a, List.mem_cons]
    constructor
    · rintro ⟨hne, rfl | ha⟩
      · exact absurd rfl hne
      · exact ha
    · intro ha
      exact ⟨fun h => hx_nmem (h ▸ ha), Or.inr ha⟩

private lemma perm6_mem_perms6 (p : Equiv.Perm (Fin 6)) :
    [(p 0).val, (p 1).val, (p 2).val, (p 3).val, (p 4).val, (p 5).val] ∈ perms6 := by
  have hs : ([0, 1, 2, 3, 4, 5] : List Nat).Nodup := by decide +kernel
  have hne : ∀ i j : Fin 6, i ≠ j → (p i).val ≠ (p j).val :=
    fun i j hij h => hij (p.injective (Fin.ext h))
  have hl : ([(p 0).val, (p 1).val, (p 2).val, (p 3).val, (p 4).val, (p 5).val]).Nodup := by
    simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or,
      not_false_eq_true, List.nodup_nil, and_true]
    refine ⟨⟨hne 0 1 (by decide), hne 0 2 (by decide), hne 0 3 (by decide),
             hne 0 4 (by decide), hne 0 5 (by decide)⟩,
            ⟨hne 1 2 (by decide), hne 1 3 (by decide), hne 1 4 (by decide), hne 1 5 (by decide)⟩,
            ⟨hne 2 3 (by decide), hne 2 4 (by decide), hne 2 5 (by decide)⟩,
            ⟨hne 3 4 (by decide), hne 3 5 (by decide)⟩,
            hne 4 5 (by decide)⟩
  apply mem_permsList [0, 1, 2, 3, 4, 5] _ hs hl
  intro a
  constructor
  · intro ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha ⊢
    rcases ha with rfl | rfl | rfl | rfl | rfl | rfl
    · have := (p 0).isLt; omega
    · have := (p 1).isLt; omega
    · have := (p 2).isLt; omega
    · have := (p 3).isLt; omega
    · have := (p 4).isLt; omega
    · have := (p 5).isLt; omega
  · intro ha
    have hlt : a < 6 := by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ha; omega
    obtain ⟨i, hi⟩ : ∃ i : Fin 6, (p i).val = a := ⟨p.symm ⟨a, hlt⟩, by simp⟩
    fin_cases i <;> simp [← hi]

private lemma unitSign5_inj : Function.Injective (fun u : (ZMod 3)ˣ => (unitSign5 u).val) := by
  decide +kernel

private lemma unitSign5_vals (u : (ZMod 3)ˣ) : (unitSign5 u).val = 1 ∨ (unitSign5 u).val = 4 := by
  revert u; decide +kernel

private def negDiag20 (u : (ZMod 3)ˣ) : MonPerm 6 (ZMod 3)ˣ := ⟨1, fun _ => u⟩

private lemma negDiag20_mem (u : (ZMod 3)ˣ) : negDiag20 u ∈ GlueA4_6Aut := by
  intro w ⟨a, b, c, hw⟩
  refine ⟨unitSign5 u * a, unitSign5 u * b, unitSign5 u * c, ?_⟩
  funext j
  change unitSign5 u * w j = _
  rw [hw]; ring

private lemma glue20_forced_exact (g : GlueA4_6Aut) (h0 : g.1.diag 0 = 1) :
    forcedSign20
      [(g.1.perm.symm 0).val, (g.1.perm.symm 1).val, (g.1.perm.symm 2).val,
       (g.1.perm.symm 3).val, (g.1.perm.symm 4).val, (g.1.perm.symm 5).val]
      (unitSign5 (g.1.diag 1)).val (unitSign5 (g.1.diag 2)).val =
    some ((unitSign5 (g.1.diag 3)).val, (unitSign5 (g.1.diag 4)).val, (unitSign5 (g.1.diag 5)).val) := by
  have hr : ∀ r : Fin 3, InGlueA4_6 (glue20Action g.1 (glue20GenRow r)) := by
    intro r
    apply g.2
    fin_cases r
    · exact ⟨1, 0, 0, by funext j; simp⟩
    · exact ⟨0, 1, 0, by funext j; simp⟩
    · exact ⟨0, 0, 1, by funext j; simp⟩
  have hdec : ∀ r : Fin 3,
      let w := glue20Action g.1 (glue20GenRow r)
      let p := decodeGlue20 w
      (w 3).val = (glue20Encode p.1 p.2.1 p.2.2 3).val ∧
      (w 4).val = (glue20Encode p.1 p.2.1 p.2.2 4).val ∧
      (w 5).val = (glue20Encode p.1 p.2.1 p.2.2 5).val := by
    intro r
    have h := (inGlue20_iff_decode _).mp (hr r)
    exact ⟨congrArg ZMod.val (congrFun h 3), congrArg ZMod.val (congrFun h 4), congrArg ZMod.val (congrFun h 5)⟩
  have hrowNat : ∀ (r : Fin 3) (j : Fin 6), (glue20GenRow r j).val = g20RowNat r.val j.val := by
    decide +kernel
  have hmul5 : ∀ (u : (ZMod 3)ˣ) (z : ZMod 5), (unitSign5 u * z).val = ((unitSign5 u).val * z.val) % 5 := by
    intro u z; revert u z; decide +kernel
  have haux : ∀ (z0 z1 z2 : ZMod 5),
      let b := (z0.val + 5 - z2.val) % 5
      let c := (b + 5 - z1.val) % 5
      let a := (z2.val + 5 - c) % 5
      (glue20Encode (z2 - ((z0 - z2) - z1)) (z0 - z2) ((z0 - z2) - z1) 3).val = (4 * a + b) % 5 ∧
      (glue20Encode (z2 - ((z0 - z2) - z1)) (z0 - z2) ((z0 - z2) - z1) 4).val = (4 * a + 4 * b + c) % 5 ∧
      (glue20Encode (z2 - ((z0 - z2) - z1)) (z0 - z2) ((z0 - z2) - z1) 5).val = (a + 4 * b + 4 * c) % 5 := by
    decide +kernel
  have htgt : ∀ (r : Fin 3),
      let x0 := g20RowNat r.val (g.1.perm.symm 0).val % 5
      let x1 := ((unitSign5 (g.1.diag 1)).val * g20RowNat r.val (g.1.perm.symm 1).val) % 5
      let x2 := ((unitSign5 (g.1.diag 2)).val * g20RowNat r.val (g.1.perm.symm 2).val) % 5
      let b := (x0 + 5 - x2) % 5
      let c := (b + 5 - x1) % 5
      let a := (x2 + 5 - c) % 5
      (unitSign5 (g.1.diag 3) * glue20GenRow r (g.1.perm.symm 3)).val = (4 * a + b) % 5 ∧
      (unitSign5 (g.1.diag 4) * glue20GenRow r (g.1.perm.symm 4)).val = (4 * a + 4 * b + c) % 5 ∧
      (unitSign5 (g.1.diag 5) * glue20GenRow r (g.1.perm.symm 5)).val = (a + 4 * b + 4 * c) % 5 := by
    intro r
    have hw0 : (glue20Action g.1 (glue20GenRow r) 0).val = g20RowNat r.val (g.1.perm.symm 0).val % 5 := by
      have hlt : g20RowNat r.val (g.1.perm.symm 0).val < 5 := by
        rw [← hrowNat]; exact ZMod.val_lt _
      simp [glue20Action, h0, unitSign5_one, hrowNat, Nat.mod_eq_of_lt hlt]
    have hw1 : (glue20Action g.1 (glue20GenRow r) 1).val =
        ((unitSign5 (g.1.diag 1)).val * g20RowNat r.val (g.1.perm.symm 1).val) % 5 := by
      simp [glue20Action, hmul5, hrowNat]
    have hw2 : (glue20Action g.1 (glue20GenRow r) 2).val =
        ((unitSign5 (g.1.diag 2)).val * g20RowNat r.val (g.1.perm.symm 2).val) % 5 := by
      simp [glue20Action, hmul5, hrowNat]
    have hsp := haux (glue20Action g.1 (glue20GenRow r) 0)
                     (glue20Action g.1 (glue20GenRow r) 1)
                     (glue20Action g.1 (glue20GenRow r) 2)
    have hd := hdec r
    dsimp only [decodeGlue20] at hd
    rw [← hd.1, ← hd.2.1, ← hd.2.2] at hsp
    rw [hw0, hw1, hw2] at hsp
    simpa only [glue20Action] using hsp
  have hsolve : ∀ (j : Fin 6) (u : (ZMod 3)ˣ) (t0k t1k t2k : Nat),
      (unitSign5 u * glue20GenRow 0 j).val = t0k →
      (unitSign5 u * glue20GenRow 1 j).val = t1k →
      (unitSign5 u * glue20GenRow 2 j).val = t2k →
      solveCoord20 j.val t0k t1k t2k = some (unitSign5 u).val := by
    intro j u t0k t1k t2k e0 e1 e2
    subst e0; subst e1; subst e2
    revert j u; decide +kernel
  have hs3 := hsolve (g.1.perm.symm 3) (g.1.diag 3) _ _ _ (htgt 0).1 (htgt 1).1 (htgt 2).1
  have hs4 := hsolve (g.1.perm.symm 4) (g.1.diag 4) _ _ _ (htgt 0).2.1 (htgt 1).2.1 (htgt 2).2.1
  have hs5 := hsolve (g.1.perm.symm 5) (g.1.diag 5) _ _ _ (htgt 0).2.2 (htgt 1).2.2 (htgt 2).2.2
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two] at hs3 hs4 hs5
  dsimp only [forcedSign20]
  rw [hs3, hs4, hs5]

private def aut20Encode (g : GlueA4_6Aut) : (ZMod 3)ˣ × (List Nat × Nat × Nat) :=
  let u := g.1.diag 0
  let gn : GlueA4_6Aut := ⟨negDiag20 u⁻¹ * g.1, GlueA4_6Aut.mul_mem (negDiag20_mem u⁻¹) g.2⟩
  (u,
   ([(gn.1.perm.symm 0).val, (gn.1.perm.symm 1).val, (gn.1.perm.symm 2).val,
     (gn.1.perm.symm 3).val, (gn.1.perm.symm 4).val, (gn.1.perm.symm 5).val],
    (unitSign5 (gn.1.diag 1)).val,
    (unitSign5 (gn.1.diag 2)).val))

private lemma negDiag20_mul_diag0 (g : GlueA4_6Aut) :
    (negDiag20 (g.1.diag 0)⁻¹ * g.1).diag 0 = 1 := by
  change (g.1.diag 0)⁻¹ * g.1.diag 0 = 1
  exact inv_mul_cancel _

private lemma aut20Encode_inj : Function.Injective aut20Encode := by
  intro g₁ g₂ h
  have hu : g₁.1.diag 0 = g₂.1.diag 0 := congrArg Prod.fst h
  let u := g₁.1.diag 0
  let gn₁ : GlueA4_6Aut := ⟨negDiag20 u⁻¹ * g₁.1, GlueA4_6Aut.mul_mem (negDiag20_mem u⁻¹) g₁.2⟩
  let gn₂ : GlueA4_6Aut := ⟨negDiag20 u⁻¹ * g₂.1, GlueA4_6Aut.mul_mem (negDiag20_mem u⁻¹) g₂.2⟩
  have hgn0_1 : gn₁.1.diag 0 = 1 := negDiag20_mul_diag0 g₁
  have hgn0_2 : gn₂.1.diag 0 = 1 := by
    change (g₁.1.diag 0)⁻¹ * g₂.1.diag 0 = 1; rw [hu]; exact inv_mul_cancel _
  have hsnd : ([(gn₁.1.perm.symm 0).val, (gn₁.1.perm.symm 1).val, (gn₁.1.perm.symm 2).val,
      (gn₁.1.perm.symm 3).val, (gn₁.1.perm.symm 4).val, (gn₁.1.perm.symm 5).val],
      (unitSign5 (gn₁.1.diag 1)).val, (unitSign5 (gn₁.1.diag 2)).val) =
      ([(gn₂.1.perm.symm 0).val, (gn₂.1.perm.symm 1).val, (gn₂.1.perm.symm 2).val,
      (gn₂.1.perm.symm 3).val, (gn₂.1.perm.symm 4).val, (gn₂.1.perm.symm 5).val],
      (unitSign5 (gn₂.1.diag 1)).val, (unitSign5 (gn₂.1.diag 2)).val) := by
    have h2 := congrArg Prod.snd h
    simpa [aut20Encode, gn₁, gn₂, u, hu] using h2
  have hf1 := glue20_forced_exact gn₁ hgn0_1
  have hf2 := glue20_forced_exact gn₂ hgn0_2
  have hp_eq : [(gn₁.1.perm.symm 0).val, (gn₁.1.perm.symm 1).val, (gn₁.1.perm.symm 2).val,
      (gn₁.1.perm.symm 3).val, (gn₁.1.perm.symm 4).val, (gn₁.1.perm.symm 5).val] =
      [(gn₂.1.perm.symm 0).val, (gn₂.1.perm.symm 1).val, (gn₂.1.perm.symm 2).val,
      (gn₂.1.perm.symm 3).val, (gn₂.1.perm.symm 4).val, (gn₂.1.perm.symm 5).val] :=
    congrArg Prod.fst hsnd
  have hs1_eq : (unitSign5 (gn₁.1.diag 1)).val = (unitSign5 (gn₂.1.diag 1)).val :=
    congrArg (fun t => t.2.1) hsnd
  have hs2_eq : (unitSign5 (gn₁.1.diag 2)).val = (unitSign5 (gn₂.1.diag 2)).val :=
    congrArg (fun t => t.2.2) hsnd
  rw [hp_eq, hs1_eq, hs2_eq, hf2] at hf1
  injection hf1 with hs345
  have hgn_eq : gn₁.1 = gn₂.1 := by
    apply MonPerm.ext
    · apply Equiv.symm_bijective.injective
      ext j
      simp only [List.cons.injEq] at hp_eq
      fin_cases j
      · exact hp_eq.1
      · exact hp_eq.2.1
      · exact hp_eq.2.2.1
      · exact hp_eq.2.2.2.1
      · exact hp_eq.2.2.2.2.1
      · exact hp_eq.2.2.2.2.2.1
    · funext j; apply unitSign5_inj
      fin_cases j
      · change (unitSign5 (gn₁.1.diag 0)).val = (unitSign5 (gn₂.1.diag 0)).val
        rw [hgn0_1, hgn0_2]
      · exact hs1_eq
      · exact hs2_eq
      · exact (congrArg Prod.fst hs345).symm
      · exact (congrArg (fun t => t.2.1) hs345).symm
      · exact (congrArg (fun t => t.2.2) hs345).symm
  apply Subtype.ext
  exact mul_left_cancel hgn_eq

lemma card_glueA4_6Aut_le : Fintype.card GlueA4_6Aut ≤ 240 := by
  let S : Finset ((ZMod 3)ˣ × (List Nat × Nat × Nat)) :=
    Finset.univ ×ˢ validAut20Half.toFinset
  have hmem : ∀ g : GlueA4_6Aut, aut20Encode g ∈ S := by
    intro g
    rw [Finset.mem_product]
    refine ⟨Finset.mem_univ _, List.mem_toFinset.mpr ?_⟩
    rw [validAut20Half, List.mem_filter]
    let u := g.1.diag 0
    let gn : GlueA4_6Aut := ⟨negDiag20 u⁻¹ * g.1, GlueA4_6Aut.mul_mem (negDiag20_mem u⁻¹) g.2⟩
    have hgn0 : gn.1.diag 0 = 1 := negDiag20_mul_diag0 g
    refine ⟨?_, ?_⟩
    · simp only [aut20Encode, List.mem_flatMap, List.mem_map]
      refine ⟨_, perm6_mem_perms6 gn.1.perm.symm, _, ?_, _, ?_, rfl⟩
      · change (unitSign5 (gn.1.diag 1)).val ∈ [1, 4]
        rcases unitSign5_vals (gn.1.diag 1) with h | h <;> simp [h]
      · change (unitSign5 (gn.1.diag 2)).val ∈ [1, 4]
        rcases unitSign5_vals (gn.1.diag 2) with h | h <;> simp [h]
    · dsimp only [aut20Encode]
      rw [glue20_forced_exact gn hgn0]
      rfl
  have h1 := card_le_of_finset_embed aut20Encode aut20Encode_inj S hmem
  have hS : S.card ≤ 2 * 120 := by
    rw [Finset.card_product]
    have hu : (Finset.univ : Finset (ZMod 3)ˣ).card = 2 := by decide +kernel
    have hv : validAut20Half.toFinset.card ≤ 120 :=
      (List.toFinset_card_le _).trans (le_of_eq validAut20Half_length)
    rw [hu]; omega
  omega

/-- Combined Group V theorem matching `Leech4CSpec.groupV_2orbits_bounds`. -/
theorem groupV_2orbits_bounds :
    Fintype.card { x // InGlueA5_4_D4 x } = 72 ∧
    Fintype.card GlueA5_4_D4Aut ≤ 48 ∧
    Fintype.card { x // InGlueA5_4_D4 x } * Fintype.card GlueA5_4_D4Aut ≤ 3456 ∧
    Fintype.card { x // InGlueA4_6 x } = 125 ∧
    Fintype.card GlueA4_6Aut ≤ 240 ∧
    Fintype.card { x // InGlueA4_6 x } * Fintype.card GlueA4_6Aut ≤ 30000 := by
  have h1 := card_glueA5_4_D4
  have h2 := card_glueA5_4_D4Aut_le
  have h4 := card_glueA4_6
  have h5 := card_glueA4_6Aut_le
  refine ⟨h1, h2, ?_, h4, h5, ?_⟩
  · rw [h1]; omega
  · rw [h4]; omega

end Leech4C.GroupV
