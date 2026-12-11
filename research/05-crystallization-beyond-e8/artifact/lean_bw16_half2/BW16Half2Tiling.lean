/-
  BW16Half2Tiling.lean
  ====================
  Pure-kernel Lean 4.36 proof of:
    1. Reciprocal lattice `BW₁₆^* = (1/4) Φ(BW₁₆)` translation invariance of `blochHessianQuad`.
    2. Exact `Aut(BW₁₆)` (`M4 / 4`) orthogonality, lattice/dual/Voronoi preservation,
       and `blochHessianQuad` invariance via `List.Perm` + shell exhaustiveness (`H2-0`).
    3. Exact `B16` / `H_M1` basis theory and 5-level `L₅ = (1/16) BW₁₆` spanning-forest
       orbit descent (`1 → 3 → 6 → 17 → 60 → 538` orbits) onto
       `bw16L5InnerBallOrbits` (`9`) ++ `bw16L5ExteriorOrbits` (`529`).
    4. Master exterior reduction `bw16_half2_master_exterior_psd_abstract` closing `H2-4`
       from any proof of positivity on the 529 canonical exterior orbits.
-/
import BW16Half2Defs
import BW16Half2InnerBallData
import BW16Half2Shells
import BW16Half2CoveringRadius
import BW16Half2TilingData
import Mathlib.Tactic.IntervalCases

namespace BW16Half2

open Tiling

/-! ### 1. Basic `Vec16I` & `InBW16` / `InBW16Dual` Algebra + `BW₁₆^*` Translation Invariance -/

private theorem vec16I_get_eval (v : Vec16I) :
    v.get 0 = v.c0 ∧ v.get 1 = v.c1 ∧ v.get 2 = v.c2 ∧ v.get 3 = v.c3 ∧
    v.get 4 = v.c4 ∧ v.get 5 = v.c5 ∧ v.get 6 = v.c6 ∧ v.get 7 = v.c7 ∧
    v.get 8 = v.c8 ∧ v.get 9 = v.c9 ∧ v.get 10 = v.c10 ∧ v.get 11 = v.c11 ∧
    v.get 12 = v.c12 ∧ v.get 13 = v.c13 ∧ v.get 14 = v.c14 ∧ v.get 15 = v.c15 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem vec16I_smul_add_right (a : Int) (u v : Vec16I) :
    Vec16I.smul a (Vec16I.add u v) = Vec16I.add (Vec16I.smul a u) (Vec16I.smul a v) := by
  cases u; cases v; unfold Vec16I.smul Vec16I.add; congr 1 <;> ring

private theorem vec16I_smul_mul (a b : Int) (v : Vec16I) :
    Vec16I.smul a (Vec16I.smul b v) = Vec16I.smul (a * b) v := by
  cases v; unfold Vec16I.smul; congr 1 <;> ring

private theorem vec16I_sub_add (p1 q1 p2 q2 : Vec16I) :
    Vec16I.sub (Vec16I.add p1 p2) (Vec16I.add q1 q2) =
      Vec16I.add (Vec16I.sub p1 q1) (Vec16I.sub p2 q2) := by
  cases p1; cases q1; cases p2; cases q2; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring

private theorem vec16I_sub_smul (a : Int) (p q : Vec16I) :
    Vec16I.sub (Vec16I.smul a p) (Vec16I.smul a q) = Vec16I.smul a (Vec16I.sub p q) := by
  cases p; cases q; unfold Vec16I.sub Vec16I.smul; congr 1 <;> ring

private theorem vec16I_sub_add_cancel (a b : Vec16I) :
    Vec16I.sub (Vec16I.add a b) a = b := by
  cases a; cases b; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring

private theorem vec16I_sub_add_right (a b c : Vec16I) :
    Vec16I.sub a (Vec16I.add b c) = Vec16I.sub (Vec16I.sub a b) c := by
  cases a; cases b; cases c; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring

private theorem divExactVec_sub_of_coord {x y : Vec16I} {d : Int}
    (h : ∀ i : Fin 16, (x.get i - y.get i) % d = 0) :
    divExactVec (Vec16I.sub x y) d = true := by
  cases x; cases y; unfold divExactVec Vec16I.sub
  simp only [Bool.and_eq_true, beq_iff_eq]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h 0, h 1⟩, h 2⟩, h 3⟩, h 4⟩, h 5⟩, h 6⟩, h 7⟩,
    h 8⟩, h 9⟩, h 10⟩, h 11⟩, h 12⟩, h 13⟩, h 14⟩, h 15⟩

private def eUnit (i : Nat) : Vec16I :=
  ⟨if i==0 then 1 else 0, if i==1 then 1 else 0, if i==2 then 1 else 0, if i==3 then 1 else 0,
   if i==4 then 1 else 0, if i==5 then 1 else 0, if i==6 then 1 else 0, if i==7 then 1 else 0,
   if i==8 then 1 else 0, if i==9 then 1 else 0, if i==10 then 1 else 0, if i==11 then 1 else 0,
   if i==12 then 1 else 0, if i==13 then 1 else 0, if i==14 then 1 else 0, if i==15 then 1 else 0⟩

private theorem vec16I_eq_lincomb (v : Vec16I) :
    v =
      Vec16I.add (Vec16I.smul v.c0 (eUnit 0)) (Vec16I.add (Vec16I.smul v.c1 (eUnit 1))
      (Vec16I.add (Vec16I.smul v.c2 (eUnit 2)) (Vec16I.add (Vec16I.smul v.c3 (eUnit 3))
      (Vec16I.add (Vec16I.smul v.c4 (eUnit 4)) (Vec16I.add (Vec16I.smul v.c5 (eUnit 5))
      (Vec16I.add (Vec16I.smul v.c6 (eUnit 6)) (Vec16I.add (Vec16I.smul v.c7 (eUnit 7))
      (Vec16I.add (Vec16I.smul v.c8 (eUnit 8)) (Vec16I.add (Vec16I.smul v.c9 (eUnit 9))
      (Vec16I.add (Vec16I.smul v.c10 (eUnit 10)) (Vec16I.add (Vec16I.smul v.c11 (eUnit 11))
      (Vec16I.add (Vec16I.smul v.c12 (eUnit 12)) (Vec16I.add (Vec16I.smul v.c13 (eUnit 13))
      (Vec16I.add (Vec16I.smul v.c14 (eUnit 14)) (Vec16I.smul v.c15 (eUnit 15)))))))))))))))) := by
  have h0 : eUnit 0 = ⟨1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h1 : eUnit 1 = ⟨0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h2 : eUnit 2 = ⟨0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h3 : eUnit 3 = ⟨0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h4 : eUnit 4 = ⟨0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h5 : eUnit 5 = ⟨0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h6 : eUnit 6 = ⟨0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0⟩ := rfl
  have h7 : eUnit 7 = ⟨0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0⟩ := rfl
  have h8 : eUnit 8 = ⟨0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0⟩ := rfl
  have h9 : eUnit 9 = ⟨0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0⟩ := rfl
  have h10 : eUnit 10 = ⟨0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0⟩ := rfl
  have h11 : eUnit 11 = ⟨0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0⟩ := rfl
  have h12 : eUnit 12 = ⟨0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0⟩ := rfl
  have h13 : eUnit 13 = ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0⟩ := rfl
  have h14 : eUnit 14 = ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0⟩ := rfl
  have h15 : eUnit 15 = ⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1⟩ := rfl
  cases v
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  unfold Vec16I.add Vec16I.smul; congr 1 <;> ring

private theorem linear_eq_smul_of_basis (f : Vec16I → Vec16I) (d : Int)
    (hadd : ∀ u v, f (Vec16I.add u v) = Vec16I.add (f u) (f v))
    (hsmul : ∀ a u, f (Vec16I.smul a u) = Vec16I.smul a (f u))
    (hbas : ∀ i, i < 16 → f (eUnit i) = Vec16I.smul d (eUnit i))
    (c : Vec16I) : f c = Vec16I.smul d c := by
  conv_lhs => rw [vec16I_eq_lincomb c]
  conv_rhs => rw [vec16I_eq_lincomb c]
  simp only [hadd, hsmul, vec16I_smul_add_right]
  rw [hbas 0 (by omega), hbas 1 (by omega), hbas 2 (by omega), hbas 3 (by omega),
      hbas 4 (by omega), hbas 5 (by omega), hbas 6 (by omega), hbas 7 (by omega),
      hbas 8 (by omega), hbas 9 (by omega), hbas 10 (by omega), hbas 11 (by omega),
      hbas 12 (by omega), hbas 13 (by omega), hbas 14 (by omega), hbas 15 (by omega)]
  simp only [vec16I_smul_mul, Int.mul_comm _ d]

private theorem dot16_comm (u v : Vec16I) : dot16 u v = dot16 v u := by
  cases u; cases v; unfold dot16; ring

private theorem dot16_add_left (u v w : Vec16I) :
    dot16 (Vec16I.add u v) w = dot16 u w + dot16 v w := by
  cases u; cases v; cases w; unfold dot16 Vec16I.add; ring

private theorem dot16_add_right (u v w : Vec16I) :
    dot16 u (Vec16I.add v w) = dot16 u v + dot16 u w := by
  cases u; cases v; cases w; unfold dot16 Vec16I.add; ring

private theorem dot16_smul_left (a : Int) (u v : Vec16I) :
    dot16 (Vec16I.smul a u) v = a * dot16 u v := by
  cases u; cases v; unfold dot16 Vec16I.smul; ring

private theorem dot16_smul_right (a : Int) (u v : Vec16I) :
    dot16 u (Vec16I.smul a v) = a * dot16 u v := by
  cases u; cases v; unfold dot16 Vec16I.smul; ring

private theorem phiVec16_zero :
    phiVec16 ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ =
      ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ := by
  decide +kernel

private theorem phiVec16_add (u v : Vec16I) :
    phiVec16 (Vec16I.add u v) = Vec16I.add (phiVec16 u) (phiVec16 v) := by
  cases u; cases v; unfold phiVec16 Vec16I.add; dsimp only; congr 1 <;> ring

private theorem phiVec16_smul (a : Int) (u : Vec16I) :
    phiVec16 (Vec16I.smul a u) = Vec16I.smul a (phiVec16 u) := by
  cases u; unfold phiVec16 Vec16I.smul; dsimp only; congr 1 <;> ring

private theorem phiVec16_neg (u : Vec16I) :
    phiVec16 (Vec16I.neg u) = Vec16I.neg (phiVec16 u) :=
  phiVec16_smul (-1) u

private theorem vec16I_smul_zero (v : Vec16I) :
    Vec16I.smul 0 v = ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ := by
  cases v; unfold Vec16I.smul; simp

private theorem vec16I_smul_add_left (a b : Int) (v : Vec16I) :
    Vec16I.smul (a + b) v = Vec16I.add (Vec16I.smul a v) (Vec16I.smul b v) := by
  cases v; unfold Vec16I.smul Vec16I.add; congr 1 <;> ring

private theorem vec16I_smul_neg_left (a : Int) (v : Vec16I) :
    Vec16I.smul (-a) v = Vec16I.neg (Vec16I.smul a v) := by
  cases v; unfold Vec16I.neg Vec16I.smul; congr 1 <;> ring

private theorem vec16I_smul_one (v : Vec16I) : Vec16I.smul 1 v = v := by
  cases v; unfold Vec16I.smul; simp

private theorem vec16I_add_zero_left (v : Vec16I) :
    Vec16I.add ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ v = v := by
  cases v; unfold Vec16I.add; simp

private theorem vec16I_add_zero_right (v : Vec16I) :
    Vec16I.add v ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ = v := by
  cases v; unfold Vec16I.add; simp

theorem InBW16.smul (a : Int) {v : Vec16I} (hv : InBW16 v) : InBW16 (Vec16I.smul a v) := by
  have hnat : ∀ n : Nat, InBW16 (Vec16I.smul (Int.ofNat n) v) := by
    intro n
    induction n with
    | zero => rw [show Int.ofNat 0 = 0 from rfl, vec16I_smul_zero]; exact InBW16.zero
    | succ m ih =>
      rw [show Int.ofNat (m + 1) = Int.ofNat m + 1 from rfl, vec16I_smul_add_left, vec16I_smul_one]
      exact ih.add hv
  cases a with
  | ofNat n => exact hnat n
  | negSucc n =>
    rw [show Int.negSucc n = -(Int.ofNat (n + 1)) by simp [Int.negSucc_eq, Int.ofNat_eq_natCast],
        vec16I_smul_neg_left]
    exact (hnat (n + 1)).neg

private theorem rm14_dot_even (a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool) :
    dot16 (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4) % 2 = 0 := by
  revert a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  decide +kernel

/-- Every pair of `BW₁₆` vectors has an even integer inner product (`BW₁₆` is an even lattice). -/
theorem inBW16_dot_even {u v : Vec16I} (hu : InBW16 u) (hv : InBW16 v) :
    ∃ m : Int, dot16 u v = 2 * m := by
  rcases hu with ⟨a0, a1, a2, a3, a4, q, _, rfl⟩
  rcases hv with ⟨b0, b1, b2, b3, b4, r, _, rfl⟩
  have hcd := rm14_dot_even a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  rw [dot16_add_left, dot16_add_right, dot16_add_right,
      dot16_smul_left, dot16_smul_left, dot16_smul_right, dot16_smul_right]
  refine ⟨dot16 (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4) / 2 +
      dot16 (rm14Codeword a0 a1 a2 a3 a4) r + dot16 q (rm14Codeword b0 b1 b2 b3 b4) +
      2 * dot16 q r, ?_⟩
  have hdiv := Int.mul_ediv_add_emod
    (dot16 (rm14Codeword a0 a1 a2 a3 a4) (rm14Codeword b0 b1 b2 b3 b4)) 2
  omega

private theorem rm14_dot_phi_mod4 (a0 a1 a2 a3 a4 b0 b1 b2 b3 b4 : Bool) :
    dot16 (rm14Codeword a0 a1 a2 a3 a4) (phiVec16 (rm14Codeword b0 b1 b2 b3 b4)) % 4 = 0 := by
  revert a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  decide +kernel

private theorem rm14_phi_const_mod2 (a0 a1 a2 a3 a4 : Bool) :
    let p := phiVec16 (rm14Codeword a0 a1 a2 a3 a4)
    let k : Int := if a1 then 1 else 0
    (p.c0 - k) % 2 = 0 ∧ (p.c1 - k) % 2 = 0 ∧ (p.c2 - k) % 2 = 0 ∧ (p.c3 - k) % 2 = 0 ∧
    (p.c4 - k) % 2 = 0 ∧ (p.c5 - k) % 2 = 0 ∧ (p.c6 - k) % 2 = 0 ∧ (p.c7 - k) % 2 = 0 ∧
    (p.c8 - k) % 2 = 0 ∧ (p.c9 - k) % 2 = 0 ∧ (p.c10 - k) % 2 = 0 ∧ (p.c11 - k) % 2 = 0 ∧
    (p.c12 - k) % 2 = 0 ∧ (p.c13 - k) % 2 = 0 ∧ (p.c14 - k) % 2 = 0 ∧ (p.c15 - k) % 2 = 0 := by
  revert a0 a1 a2 a3 a4
  decide +kernel

private theorem dot16_phi_adj (u v : Vec16I) :
    dot16 u (phiVec16 v) =
      (u.c0 + u.c1) * v.c0 + (u.c1 - u.c0) * v.c1 +
      (u.c2 + u.c3) * v.c2 + (u.c3 - u.c2) * v.c3 +
      (u.c4 + u.c5) * v.c4 + (u.c5 - u.c4) * v.c5 +
      (u.c6 + u.c7) * v.c6 + (u.c7 - u.c6) * v.c7 +
      (u.c8 + u.c9) * v.c8 + (u.c9 - u.c8) * v.c9 +
      (u.c10 + u.c11) * v.c10 + (u.c11 - u.c10) * v.c11 +
      (u.c12 + u.c13) * v.c12 + (u.c13 - u.c12) * v.c13 +
      (u.c14 + u.c15) * v.c14 + (u.c15 - u.c14) * v.c15 := by
  cases u; cases v; unfold dot16 phiVec16; ring

private theorem rm14_phiAdj_const_mod2 (a0 a1 a2 a3 a4 : Bool) :
    let u := rm14Codeword a0 a1 a2 a3 a4
    let k : Int := if a1 then 1 else 0
    (u.c0 + u.c1 - k) % 2 = 0 ∧ (u.c1 - u.c0 - k) % 2 = 0 ∧
    (u.c2 + u.c3 - k) % 2 = 0 ∧ (u.c3 - u.c2 - k) % 2 = 0 ∧
    (u.c4 + u.c5 - k) % 2 = 0 ∧ (u.c5 - u.c4 - k) % 2 = 0 ∧
    (u.c6 + u.c7 - k) % 2 = 0 ∧ (u.c7 - u.c6 - k) % 2 = 0 ∧
    (u.c8 + u.c9 - k) % 2 = 0 ∧ (u.c9 - u.c8 - k) % 2 = 0 ∧
    (u.c10 + u.c11 - k) % 2 = 0 ∧ (u.c11 - u.c10 - k) % 2 = 0 ∧
    (u.c12 + u.c13 - k) % 2 = 0 ∧ (u.c13 - u.c12 - k) % 2 = 0 ∧
    (u.c14 + u.c15 - k) % 2 = 0 ∧ (u.c15 - u.c14 - k) % 2 = 0 := by
  revert a0 a1 a2 a3 a4
  decide +kernel

private theorem dot16_constMod2_even (w q : Vec16I) (k : Int)
    (hq : ∃ t : Int, q.coordSum = 2 * t)
    (hw : (w.c0 - k) % 2 = 0 ∧ (w.c1 - k) % 2 = 0 ∧ (w.c2 - k) % 2 = 0 ∧ (w.c3 - k) % 2 = 0 ∧
          (w.c4 - k) % 2 = 0 ∧ (w.c5 - k) % 2 = 0 ∧ (w.c6 - k) % 2 = 0 ∧ (w.c7 - k) % 2 = 0 ∧
          (w.c8 - k) % 2 = 0 ∧ (w.c9 - k) % 2 = 0 ∧ (w.c10 - k) % 2 = 0 ∧ (w.c11 - k) % 2 = 0 ∧
          (w.c12 - k) % 2 = 0 ∧ (w.c13 - k) % 2 = 0 ∧ (w.c14 - k) % 2 = 0 ∧ (w.c15 - k) % 2 = 0) :
    dot16 w q % 2 = 0 := by
  rcases hq with ⟨t, ht⟩
  rcases hw with ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  have hid : dot16 w q =
      (w.c0 - k) * q.c0 + (w.c1 - k) * q.c1 + (w.c2 - k) * q.c2 + (w.c3 - k) * q.c3 +
      (w.c4 - k) * q.c4 + (w.c5 - k) * q.c5 + (w.c6 - k) * q.c6 + (w.c7 - k) * q.c7 +
      (w.c8 - k) * q.c8 + (w.c9 - k) * q.c9 + (w.c10 - k) * q.c10 + (w.c11 - k) * q.c11 +
      (w.c12 - k) * q.c12 + (w.c13 - k) * q.c13 + (w.c14 - k) * q.c14 + (w.c15 - k) * q.c15 +
      k * q.coordSum := by
    unfold dot16 Vec16I.coordSum; ring
  have hmul : ∀ a b : Int, a % 2 = 0 → (a * b) % 2 = 0 := fun a b ha => by
    rw [Int.mul_emod, ha]; simp
  rw [hid, ht]
  have e0 := hmul _ q.c0 h0; have e1 := hmul _ q.c1 h1
  have e2 := hmul _ q.c2 h2; have e3 := hmul _ q.c3 h3
  have e4 := hmul _ q.c4 h4; have e5 := hmul _ q.c5 h5
  have e6 := hmul _ q.c6 h6; have e7 := hmul _ q.c7 h7
  have e8 := hmul _ q.c8 h8; have e9 := hmul _ q.c9 h9
  have e10 := hmul _ q.c10 h10; have e11 := hmul _ q.c11 h11
  have e12 := hmul _ q.c12 h12; have e13 := hmul _ q.c13 h13
  have e14 := hmul _ q.c14 h14; have e15 := hmul _ q.c15 h15
  have ek : (k * (2 * t)) % 2 = 0 := by
    rw [show k * (2 * t) = (k * t) * 2 by ring]; exact Int.mul_emod_left _ _
  have hadd : ∀ a b : Int, a % 2 = 0 → b % 2 = 0 → (a + b) % 2 = 0 := fun a b ha hb => by omega
  exact hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _
    (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ (hadd _ _ e0 e1) e2) e3)
    e4) e5) e6) e7) e8) e9) e10) e11) e12) e13) e14) e15) ek

/-- Exact dual-lattice integrality: `∀ v p ∈ BW₁₆, v · Φ(p) ∈ 4 ℤ`, so `v · (Φ(p)/4) ∈ ℤ`. -/
theorem inBW16_dot_phi_div4 {v p : Vec16I} (hv : InBW16 v) (hp : InBW16 p) :
    ∃ m : Int, dot16 v (phiVec16 p) = 4 * m := by
  rcases hv with ⟨a0, a1, a2, a3, a4, q, hq, rfl⟩
  rcases hp with ⟨b0, b1, b2, b3, b4, r, hr, rfl⟩
  rw [phiVec16_add, phiVec16_smul, dot16_add_left, dot16_add_right, dot16_add_right,
      dot16_smul_left, dot16_smul_left, dot16_smul_right, dot16_smul_right]
  have h1 := rm14_dot_phi_mod4 a0 a1 a2 a3 a4 b0 b1 b2 b3 b4
  have h2 : dot16 (rm14Codeword a0 a1 a2 a3 a4) (phiVec16 r) % 2 = 0 := by
    let u := rm14Codeword a0 a1 a2 a3 a4
    let w : Vec16I :=
      ⟨u.c0 + u.c1, u.c1 - u.c0, u.c2 + u.c3, u.c3 - u.c2,
       u.c4 + u.c5, u.c5 - u.c4, u.c6 + u.c7, u.c7 - u.c6,
       u.c8 + u.c9, u.c9 - u.c8, u.c10 + u.c11, u.c11 - u.c10,
       u.c12 + u.c13, u.c13 - u.c12, u.c14 + u.c15, u.c15 - u.c14⟩
    have heq : dot16 u (phiVec16 r) = dot16 w r := by
      rw [dot16_phi_adj]; unfold dot16 w; ring
    rw [show dot16 (rm14Codeword a0 a1 a2 a3 a4) (phiVec16 r) = dot16 w r from heq]
    exact dot16_constMod2_even w r (if a1 then 1 else 0) hr (rm14_phiAdj_const_mod2 a0 a1 a2 a3 a4)
  have h3 : dot16 q (phiVec16 (rm14Codeword b0 b1 b2 b3 b4)) % 2 = 0 := by
    rw [dot16_comm]
    exact dot16_constMod2_even _ q (if b1 then 1 else 0) hq (rm14_phi_const_mod2 b0 b1 b2 b3 b4)
  refine ⟨dot16 (rm14Codeword a0 a1 a2 a3 a4) (phiVec16 (rm14Codeword b0 b1 b2 b3 b4)) / 4 +
      dot16 (rm14Codeword a0 a1 a2 a3 a4) (phiVec16 r) / 2 +
      dot16 q (phiVec16 (rm14Codeword b0 b1 b2 b3 b4)) / 2 +
      dot16 q (phiVec16 r), ?_⟩
  omega

theorem InBW16Dual.zero : InBW16Dual (fun _ => 0) := by
  refine ⟨⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩, InBW16.zero, fun i => ?_⟩
  rw [phiVec16_zero]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> simp [Vec16I.get]

theorem InBW16Dual.add {y1 y2 : Fin 16 → ℝ} (h1 : InBW16Dual y1) (h2 : InBW16Dual y2) :
    InBW16Dual (fun i => y1 i + y2 i) := by
  rcases h1 with ⟨p1, hp1, hy1⟩
  rcases h2 with ⟨p2, hp2, hy2⟩
  refine ⟨Vec16I.add p1 p2, hp1.add hp2, fun i => ?_⟩
  dsimp only
  rw [hy1 i, hy2 i, phiVec16_add]
  have hg : ((Vec16I.add (phiVec16 p1) (phiVec16 p2)).get i : ℝ) =
      ((phiVec16 p1).get i : ℝ) + ((phiVec16 p2).get i : ℝ) := by
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> simp [Vec16I.add, Vec16I.get]
  rw [hg]; ring

theorem InBW16Dual.neg {y : Fin 16 → ℝ} (h : InBW16Dual y) :
    InBW16Dual (fun i => -y i) := by
  rcases h with ⟨p, hp, hy⟩
  refine ⟨Vec16I.neg p, hp.neg, fun i => ?_⟩
  dsimp only
  rw [hy i, phiVec16_neg]
  have hg : ((Vec16I.neg (phiVec16 p)).get i : ℝ) = -((phiVec16 p).get i : ℝ) := by
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> simp [Vec16I.neg, Vec16I.smul, Vec16I.get]
  rw [hg]; ring

private theorem dot16R_add_right (v : Vec16I) (x y : Fin 16 → ℝ) :
    dot16R v (fun i => x i + y i) = dot16R v x + dot16R v y := by
  unfold dot16R; dsimp only; ring

private theorem dot16R_of_vec_div (v w : Vec16I) (d : ℝ) :
    dot16R v (fun i => (w.get i : ℝ) / d) = (dot16 v w : ℝ) / d := by
  have hw := vec16I_get_eval w
  unfold dot16R dot16
  simp only [hw, Int.cast_add, Int.cast_mul]; ring

private theorem foldl_add_congr {α : Type} (l : List α) (f g : α → ℝ) (init : ℝ)
    (h : ∀ x ∈ l, f x = g x) :
    l.foldl (fun acc x => acc + f x) init = l.foldl (fun acc x => acc + g x) init := by
  induction l generalizing init with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.foldl_cons]
    rw [h a (List.mem_cons_self ..)]
    exact ih _ (fun x hx => h x (List.mem_cons_of_mem _ hx))

private theorem foldl_add_shift {α : Type} (l : List α) (f : α → ℝ) (init : ℝ) :
    l.foldl (fun acc x => acc + f x) init = init + l.foldl (fun acc x => acc + f x) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons a tl ih =>
    simp only [List.foldl_cons, zero_add]
    rw [ih (init + f a), ih (f a)]
    ring

private theorem foldl_add_perm {α : Type} {l1 l2 : List α} (hp : l1.Perm l2) (f : α → ℝ) :
    l1.foldl (fun acc x => acc + f x) 0 = l2.foldl (fun acc x => acc + f x) 0 := by
  induction hp with
  | nil => rfl
  | cons a _ ih =>
    simp only [List.foldl_cons, zero_add]
    rw [foldl_add_shift _ f (f a), foldl_add_shift _ f (f a), ih]
  | swap a b l =>
    simp only [List.foldl_cons, zero_add]
    rw [foldl_add_shift l f (f b + f a), foldl_add_shift l f (f a + f b)]
    ring
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem foldl_add_map {α β : Type} (l : List α) (φ : α → β) (f : β → ℝ) (init : ℝ) :
    l.foldl (fun acc x => acc + f (φ x)) init = (l.map φ).foldl (fun acc y => acc + f y) init := by
  induction l generalizing init with
  | nil => rfl
  | cons a tl ih => simp only [List.map_cons, List.foldl_cons]; exact ih _

private theorem shellBlochQuad_add_dual (vecs : List Vec16I) (hbw : ∀ v ∈ vecs, InBW16 v)
    (cvv cI : ℝ) (k u y : Fin 16 → ℝ) (hy : InBW16Dual y) :
    shellBlochQuad vecs cvv cI (fun i => k i + y i) u = shellBlochQuad vecs cvv cI k u := by
  rcases hy with ⟨p, hp, hyp⟩
  unfold shellBlochQuad
  apply foldl_add_congr
  intro v hv
  have hdot : dot16R v (fun i => k i + y i) = dot16R v k + (dot16 v (phiVec16 p) : ℝ) / 4 := by
    rw [dot16R_add_right]
    have hyfun : y = (fun i => ((phiVec16 p).get i : ℝ) / 4) := funext hyp
    rw [hyfun, dot16R_of_vec_div]
  rcases inBW16_dot_phi_div4 (hbw v hv) hp with ⟨m, hm⟩
  have hcos : Real.cos (2 * Real.pi * dot16R v (fun i => k i + y i)) =
      Real.cos (2 * Real.pi * dot16R v k) := by
    rw [hdot, hm]
    have harg : 2 * Real.pi * (dot16R v k + ((4 * m : Int) : ℝ) / 4) =
        2 * Real.pi * dot16R v k + (m : ℝ) * (2 * Real.pi) := by
      push_cast; ring
    rw [harg]
    exact Real.cos_add_int_mul_two_pi (2 * Real.pi * dot16R v k) m
  rw [hcos]

/-- Exact periodicity of `blochHessianQuad` under reciprocal lattice shifts `BW₁₆^* = (1/4) Φ(BW₁₆)`. -/
theorem blochHessianQuad_add_dual (k u y : Fin 16 → ℝ) (hy : InBW16Dual y) :
    blochHessianQuad bw16R8Half bw16R12Half (fun i => k i + y i) u =
      blochHessianQuad bw16R8Half bw16R12Half k u := by
  have hshells := bw16_half2_canonical_shells_exact
  unfold blochHessianQuad
  rw [shellBlochQuad_add_dual bw16R8Half (fun v hv => (hshells.1.2.2.1 v hv).1) _ _ k u y hy,
      shellBlochQuad_add_dual bw16R12Half (fun v hv => (hshells.2.2.2.1 v hv).1) _ _ k u y hy]

/-! ### 2. `B16` Basis & `H_M1` Sublattice Characterization (`basis_and_hm1_ok`) -/

private theorem mulRowMat16_add (u v : Vec16I) (M : TVec16 Vec16I) :
    mulRowMat16 (Vec16I.add u v) M = Vec16I.add (mulRowMat16 u M) (mulRowMat16 v M) := by
  cases u; cases v; unfold mulRowMat16 Vec16I.add; dsimp only; congr 1 <;> ring

private theorem mulRowMat16_sub (u v : Vec16I) (M : TVec16 Vec16I) :
    mulRowMat16 (Vec16I.sub u v) M = Vec16I.sub (mulRowMat16 u M) (mulRowMat16 v M) := by
  cases u; cases v; unfold mulRowMat16 Vec16I.sub; dsimp only; congr 1 <;> ring

private theorem mulRowMat16_smul (a : Int) (u : Vec16I) (M : TVec16 Vec16I) :
    mulRowMat16 (Vec16I.smul a u) M = Vec16I.smul a (mulRowMat16 u M) := by
  cases u; unfold mulRowMat16 Vec16I.smul; dsimp only; congr 1 <;> ring

private theorem mulRowMat16_eq_lincomb (v : Vec16I) (M : TVec16 Vec16I) :
    mulRowMat16 v M =
      Vec16I.add (Vec16I.smul v.c0 M.e0) (Vec16I.add (Vec16I.smul v.c1 M.e1)
      (Vec16I.add (Vec16I.smul v.c2 M.e2) (Vec16I.add (Vec16I.smul v.c3 M.e3)
      (Vec16I.add (Vec16I.smul v.c4 M.e4) (Vec16I.add (Vec16I.smul v.c5 M.e5)
      (Vec16I.add (Vec16I.smul v.c6 M.e6) (Vec16I.add (Vec16I.smul v.c7 M.e7)
      (Vec16I.add (Vec16I.smul v.c8 M.e8) (Vec16I.add (Vec16I.smul v.c9 M.e9)
      (Vec16I.add (Vec16I.smul v.c10 M.e10) (Vec16I.add (Vec16I.smul v.c11 M.e11)
      (Vec16I.add (Vec16I.smul v.c12 M.e12) (Vec16I.add (Vec16I.smul v.c13 M.e13)
      (Vec16I.add (Vec16I.smul v.c14 M.e14) (Vec16I.smul v.c15 M.e15))))))))))))))) := by
  cases v
  unfold mulRowMat16 Vec16I.add Vec16I.smul Vec16I.getNat
  dsimp only
  congr 1 <;> simp only [Int.add_assoc]

private theorem divExactVec_spec {v : Vec16I} {d : Int} (h : divExactVec v d = true) :
    Vec16I.smul d (v.divInt d) = v := by
  cases v with
  | mk c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 =>
    unfold divExactVec at h
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    unfold Vec16I.smul Vec16I.divInt
    have hstep : ∀ x : Int, x % d = 0 → d * (x / d) = x := fun x hx => by
      have := Int.mul_ediv_add_emod x d; omega
    congr 1 <;> apply hstep <;>
      first | exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
            | exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.1.2
            | exact h.1.1.1.1.1.2
            | exact h.1.1.1.1.2
            | exact h.1.1.1.2
            | exact h.1.1.2
            | exact h.1.2
            | exact h.2

private theorem divExactVec_of_smul (d : Int) (v : Vec16I) :
    divExactVec (Vec16I.smul d v) d = true := by
  cases v; unfold divExactVec Vec16I.smul
  simp only [Bool.and_eq_true, beq_iff_eq, Int.mul_emod_right, and_self]

private theorem divExactVec_add {u v : Vec16I} {d : Int}
    (hu : divExactVec u d = true) (hv : divExactVec v d = true) :
    divExactVec (Vec16I.add u v) d = true := by
  have h1 := divExactVec_spec hu
  have h2 := divExactVec_spec hv
  have h3 : Vec16I.add u v = Vec16I.smul d (Vec16I.add (u.divInt d) (v.divInt d)) := by
    rw [vec16I_smul_add_right, h1, h2]
  rw [h3]
  exact divExactVec_of_smul d _

private theorem divExactVec_smul (a : Int) {v : Vec16I} {d : Int}
    (hv : divExactVec v d = true) :
    divExactVec (Vec16I.smul a v) d = true := by
  have h1 := divExactVec_spec hv
  have h2 : Vec16I.smul a v = Vec16I.smul d (Vec16I.smul a (v.divInt d)) := by
    rw [vec16I_smul_mul, Int.mul_comm d a, ← vec16I_smul_mul, h1]
  rw [h2]
  exact divExactVec_of_smul d _

private theorem vec16I_smul_inj {d : Int} (hd : d ≠ 0) {u v : Vec16I}
    (h : Vec16I.smul d u = Vec16I.smul d v) : u = v := by
  cases u; cases v; unfold Vec16I.smul at h
  injection h with h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
  congr 1 <;> exact Int.eq_of_mul_eq_mul_left hd (by assumption)

private theorem b16Rows_inBW16 (i : Nat) (hi : i < 16) : InBW16 (B16Rows.get i) := by
  have h := basis_and_hm1_ok
  unfold checkBasisAndHM1 at h
  simp only [Bool.and_eq_true] at h
  have hok := List.all_eq_true.mp h.1.1.1.1.1 i (List.mem_range.mpr hi)
  exact isInBW16_sound _ hok

theorem mulVecB16_inBW16 (c : Vec16I) : InBW16 (mulVecB16 c) := by
  unfold mulVecB16
  rw [mulRowMat16_eq_lincomb]
  have hb := b16Rows_inBW16
  exact (InBW16.smul c.c0 (hb 0 (by omega))).add (
        (InBW16.smul c.c1 (hb 1 (by omega))).add (
        (InBW16.smul c.c2 (hb 2 (by omega))).add (
        (InBW16.smul c.c3 (hb 3 (by omega))).add (
        (InBW16.smul c.c4 (hb 4 (by omega))).add (
        (InBW16.smul c.c5 (hb 5 (by omega))).add (
        (InBW16.smul c.c6 (hb 6 (by omega))).add (
        (InBW16.smul c.c7 (hb 7 (by omega))).add (
        (InBW16.smul c.c8 (hb 8 (by omega))).add (
        (InBW16.smul c.c9 (hb 9 (by omega))).add (
        (InBW16.smul c.c10 (hb 10 (by omega))).add (
        (InBW16.smul c.c11 (hb 11 (by omega))).add (
        (InBW16.smul c.c12 (hb 12 (by omega))).add (
        (InBW16.smul c.c13 (hb 13 (by omega))).add (
        (InBW16.smul c.c14 (hb 14 (by omega))).add
        (InBW16.smul c.c15 (hb 15 (by omega)))))))))))))))))

theorem mulVecB16Inv4_mulVecB16 (c : Vec16I) :
    mulVecB16Inv4 (mulVecB16 c) = Vec16I.smul 4 c :=
  linear_eq_smul_of_basis (fun x => mulVecB16Inv4 (mulVecB16 x)) 4
    (fun u v => by unfold mulVecB16Inv4 mulVecB16; rw [mulRowMat16_add, mulRowMat16_add])
    (fun a u => by unfold mulVecB16Inv4 mulVecB16; rw [mulRowMat16_smul, mulRowMat16_smul])
    (fun i hi => by interval_cases i <;> decide +kernel) c

theorem mulVecB16_mulVecB16Inv4 (v : Vec16I) :
    mulVecB16 (mulVecB16Inv4 v) = Vec16I.smul 4 v :=
  linear_eq_smul_of_basis (fun x => mulVecB16 (mulVecB16Inv4 x)) 4
    (fun u v => by unfold mulVecB16 mulVecB16Inv4; rw [mulRowMat16_add, mulRowMat16_add])
    (fun a u => by unfold mulVecB16 mulVecB16Inv4; rw [mulRowMat16_smul, mulRowMat16_smul])
    (fun i hi => by interval_cases i <;> decide +kernel) v

private def d16Gen (i : Nat) : Vec16I :=
  ⟨if i==0 then 4 else 2, if i==1 then 2 else 0, if i==2 then 2 else 0, if i==3 then 2 else 0,
   if i==4 then 2 else 0, if i==5 then 2 else 0, if i==6 then 2 else 0, if i==7 then 2 else 0,
   if i==8 then 2 else 0, if i==9 then 2 else 0, if i==10 then 2 else 0, if i==11 then 2 else 0,
   if i==12 then 2 else 0, if i==13 then 2 else 0, if i==14 then 2 else 0, if i==15 then 2 else 0⟩

private theorem d16Gen_div4 (i : Nat) (hi : i < 16) :
    divExactVec (mulVecB16Inv4 (d16Gen i)) 4 = true := by
  have h := basis_and_hm1_ok
  unfold checkBasisAndHM1 at h
  simp only [Bool.and_eq_true] at h
  exact List.all_eq_true.mp h.2 i (List.mem_range.mpr hi)

private theorem rm14_div4 (a0 a1 a2 a3 a4 : Bool) :
    divExactVec (mulVecB16Inv4 (rm14Codeword a0 a1 a2 a3 a4)) 4 = true := by
  have h := basis_and_hm1_ok
  unfold checkBasisAndHM1 at h
  simp only [Bool.and_eq_true] at h
  have hrm := h.1.2
  have h0 := List.all_eq_true.mp hrm a0 (by cases a0 <;> simp)
  have h1 := List.all_eq_true.mp h0 a1 (by cases a1 <;> simp)
  have h2 := List.all_eq_true.mp h1 a2 (by cases a2 <;> simp)
  have h3 := List.all_eq_true.mp h2 a3 (by cases a3 <;> simp)
  exact List.all_eq_true.mp h3 a4 (by cases a4 <;> simp)

theorem exists_B16_coords {w : Vec16I} (hw : InBW16 w) :
    ∃ c : Vec16I, w = mulVecB16 c := by
  rcases hw with ⟨a0, a1, a2, a3, a4, q, ⟨k, hk⟩, rfl⟩
  have h2q : Vec16I.smul 2 q =
      Vec16I.add (Vec16I.smul (k - (q.c1 + q.c2 + q.c3 + q.c4 + q.c5 + q.c6 + q.c7 +
        q.c8 + q.c9 + q.c10 + q.c11 + q.c12 + q.c13 + q.c14 + q.c15)) (d16Gen 0)) (
      Vec16I.add (Vec16I.smul q.c1 (d16Gen 1)) (Vec16I.add (Vec16I.smul q.c2 (d16Gen 2)) (
      Vec16I.add (Vec16I.smul q.c3 (d16Gen 3)) (Vec16I.add (Vec16I.smul q.c4 (d16Gen 4)) (
      Vec16I.add (Vec16I.smul q.c5 (d16Gen 5)) (Vec16I.add (Vec16I.smul q.c6 (d16Gen 6)) (
      Vec16I.add (Vec16I.smul q.c7 (d16Gen 7)) (Vec16I.add (Vec16I.smul q.c8 (d16Gen 8)) (
      Vec16I.add (Vec16I.smul q.c9 (d16Gen 9)) (Vec16I.add (Vec16I.smul q.c10 (d16Gen 10)) (
      Vec16I.add (Vec16I.smul q.c11 (d16Gen 11)) (Vec16I.add (Vec16I.smul q.c12 (d16Gen 12)) (
      Vec16I.add (Vec16I.smul q.c13 (d16Gen 13)) (Vec16I.add (Vec16I.smul q.c14 (d16Gen 14))
        (Vec16I.smul q.c15 (d16Gen 15)))))))))))))))) := by
    have g0 : d16Gen 0 = ⟨4,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g1 : d16Gen 1 = ⟨2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g2 : d16Gen 2 = ⟨2,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g3 : d16Gen 3 = ⟨2,0,0,2,0,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g4 : d16Gen 4 = ⟨2,0,0,0,2,0,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g5 : d16Gen 5 = ⟨2,0,0,0,0,2,0,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g6 : d16Gen 6 = ⟨2,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0⟩ := rfl
    have g7 : d16Gen 7 = ⟨2,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0⟩ := rfl
    have g8 : d16Gen 8 = ⟨2,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0⟩ := rfl
    have g9 : d16Gen 9 = ⟨2,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0⟩ := rfl
    have g10 : d16Gen 10 = ⟨2,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0⟩ := rfl
    have g11 : d16Gen 11 = ⟨2,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0⟩ := rfl
    have g12 : d16Gen 12 = ⟨2,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0⟩ := rfl
    have g13 : d16Gen 13 = ⟨2,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0⟩ := rfl
    have g14 : d16Gen 14 = ⟨2,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0⟩ := rfl
    have g15 : d16Gen 15 = ⟨2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2⟩ := rfl
    cases q; unfold Vec16I.coordSum at hk; dsimp only at hk
    rw [g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15]
    unfold Vec16I.smul Vec16I.add; dsimp only
    congr 1 <;> linarith
  have hdiv2q : divExactVec (mulVecB16Inv4 (Vec16I.smul 2 q)) 4 = true := by
    rw [h2q]
    unfold mulVecB16Inv4
    simp only [mulRowMat16_add, mulRowMat16_smul]
    have hg := d16Gen_div4
    exact divExactVec_add (divExactVec_smul _ (hg 0 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 1 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 2 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 3 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 4 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 5 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 6 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 7 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 8 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 9 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 10 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 11 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 12 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 13 (by omega))) (
      divExactVec_add (divExactVec_smul _ (hg 14 (by omega)))
        (divExactVec_smul _ (hg 15 (by omega)))))))))))))))))
  have hdivW : divExactVec (mulVecB16Inv4 (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q))) 4 = true := by
    unfold mulVecB16Inv4
    rw [mulRowMat16_add]
    exact divExactVec_add (rm14_div4 a0 a1 a2 a3 a4) hdiv2q
  refine ⟨(mulVecB16Inv4 (Vec16I.add (rm14Codeword a0 a1 a2 a3 a4) (Vec16I.smul 2 q))).divInt 4, ?_⟩
  apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
  rw [← mulVecB16_mulVecB16Inv4]
  unfold mulVecB16
  rw [← mulRowMat16_smul, divExactVec_spec hdivW]

/-- Exact integer inverse `2 * H_M1⁻¹` (`HM1Inv2Rows * HM1Rows = HM1Rows * HM1Inv2Rows = 2 * I`). -/
def HM1Inv2Rows : TVec16 Vec16I := ⟨
  ⟨2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, -1, -1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, -1, 0, 0, -1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, -1, 0, -1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, -1, 0, 0, 0, 0, 0, 0, -1, 2, 0, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 2, 0, 0, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, 2, 0, 0, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0⟩,
  ⟨0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, -1, 0, -1, -1, 2⟩
⟩

def mulVecHM1Inv2 (v : Vec16I) : Vec16I := mulRowMat16 v HM1Inv2Rows

theorem mulVecHM1_mulVecHM1Inv2 (v : Vec16I) :
    mulVecHM1 (mulVecHM1Inv2 v) = Vec16I.smul 2 v :=
  linear_eq_smul_of_basis (fun x => mulVecHM1 (mulVecHM1Inv2 x)) 2
    (fun u v => by unfold mulVecHM1 mulVecHM1Inv2; rw [mulRowMat16_add, mulRowMat16_add])
    (fun a u => by unfold mulVecHM1 mulVecHM1Inv2; rw [mulRowMat16_smul, mulRowMat16_smul])
    (fun i hi => by interval_cases i <;> decide +kernel) v

private def checkPhiB16InHM1 : Bool :=
  (List.range 16).all fun i =>
    let v := phiVec16 (B16Rows.get i)
    let c4 := mulVecB16Inv4 v
    let c := c4.divInt 4
    let q2 := mulVecHM1Inv2 c
    divExactVec c4 4 && divExactVec q2 2

private theorem phiB16_in_hm1_ok : checkPhiB16InHM1 = true := by decide +kernel

theorem mulVecB16_mulVecHM1_inPhi (q : Vec16I) :
    ∃ p : Vec16I, InBW16 p ∧ mulVecB16 (mulVecHM1 q) = phiVec16 p := by
  have h := basis_and_hm1_ok
  unfold checkBasisAndHM1 at h
  simp only [Bool.and_eq_true] at h
  have hhm := h.1.1.2
  have hrow : ∀ i, i < 16 → InBW16 (HM1PhiPre.get i) ∧
      mulVecB16 (HM1Rows.get i) = phiVec16 (HM1PhiPre.get i) := by
    intro i hi
    have hiok := List.all_eq_true.mp hhm i (List.mem_range.mpr hi)
    simp only [Bool.and_eq_true] at hiok
    exact ⟨isInBW16_sound _ hiok.1, Vec16I.eq_of_beq hiok.2⟩
  refine ⟨mulRowMat16 q HM1PhiPre, ?_, ?_⟩
  · rw [mulRowMat16_eq_lincomb]
    exact (InBW16.smul q.c0 (hrow 0 (by omega)).1).add (
      (InBW16.smul q.c1 (hrow 1 (by omega)).1).add (
      (InBW16.smul q.c2 (hrow 2 (by omega)).1).add (
      (InBW16.smul q.c3 (hrow 3 (by omega)).1).add (
      (InBW16.smul q.c4 (hrow 4 (by omega)).1).add (
      (InBW16.smul q.c5 (hrow 5 (by omega)).1).add (
      (InBW16.smul q.c6 (hrow 6 (by omega)).1).add (
      (InBW16.smul q.c7 (hrow 7 (by omega)).1).add (
      (InBW16.smul q.c8 (hrow 8 (by omega)).1).add (
      (InBW16.smul q.c9 (hrow 9 (by omega)).1).add (
      (InBW16.smul q.c10 (hrow 10 (by omega)).1).add (
      (InBW16.smul q.c11 (hrow 11 (by omega)).1).add (
      (InBW16.smul q.c12 (hrow 12 (by omega)).1).add (
      (InBW16.smul q.c13 (hrow 13 (by omega)).1).add (
      (InBW16.smul q.c14 (hrow 14 (by omega)).1).add
        (InBW16.smul q.c15 (hrow 15 (by omega)).1)))))))))))))))
  · unfold mulVecB16 mulVecHM1
    rw [mulRowMat16_eq_lincomb q HM1Rows, mulRowMat16_eq_lincomb q HM1PhiPre]
    simp only [mulRowMat16_add, mulRowMat16_smul, phiVec16_add, phiVec16_smul]
    change Vec16I.add (Vec16I.smul q.c0 (mulVecB16 (HM1Rows.get 0)))
      (Vec16I.add (Vec16I.smul q.c1 (mulVecB16 (HM1Rows.get 1)))
      (Vec16I.add (Vec16I.smul q.c2 (mulVecB16 (HM1Rows.get 2)))
      (Vec16I.add (Vec16I.smul q.c3 (mulVecB16 (HM1Rows.get 3)))
      (Vec16I.add (Vec16I.smul q.c4 (mulVecB16 (HM1Rows.get 4)))
      (Vec16I.add (Vec16I.smul q.c5 (mulVecB16 (HM1Rows.get 5)))
      (Vec16I.add (Vec16I.smul q.c6 (mulVecB16 (HM1Rows.get 6)))
      (Vec16I.add (Vec16I.smul q.c7 (mulVecB16 (HM1Rows.get 7)))
      (Vec16I.add (Vec16I.smul q.c8 (mulVecB16 (HM1Rows.get 8)))
      (Vec16I.add (Vec16I.smul q.c9 (mulVecB16 (HM1Rows.get 9)))
      (Vec16I.add (Vec16I.smul q.c10 (mulVecB16 (HM1Rows.get 10)))
      (Vec16I.add (Vec16I.smul q.c11 (mulVecB16 (HM1Rows.get 11)))
      (Vec16I.add (Vec16I.smul q.c12 (mulVecB16 (HM1Rows.get 12)))
      (Vec16I.add (Vec16I.smul q.c13 (mulVecB16 (HM1Rows.get 13)))
      (Vec16I.add (Vec16I.smul q.c14 (mulVecB16 (HM1Rows.get 14)))
      (Vec16I.smul q.c15 (mulVecB16 (HM1Rows.get 15))))))))))))))))) = _
    rw [(hrow 0 (by omega)).2, (hrow 1 (by omega)).2, (hrow 2 (by omega)).2, (hrow 3 (by omega)).2,
        (hrow 4 (by omega)).2, (hrow 5 (by omega)).2, (hrow 6 (by omega)).2, (hrow 7 (by omega)).2,
        (hrow 8 (by omega)).2, (hrow 9 (by omega)).2, (hrow 10 (by omega)).2, (hrow 11 (by omega)).2,
        (hrow 12 (by omega)).2, (hrow 13 (by omega)).2, (hrow 14 (by omega)).2, (hrow 15 (by omega)).2]
    rfl

theorem phiVec16_inBW16_coords {p : Vec16I} (hp : InBW16 p) :
    ∃ q : Vec16I, phiVec16 p = mulVecB16 (mulVecHM1 q) := by
  have hrow : ∀ i, i < 16 → ∃ qi : Vec16I, phiVec16 (B16Rows.get i) = mulVecB16 (mulVecHM1 qi) := by
    intro i hi
    have hok := List.all_eq_true.mp phiB16_in_hm1_ok i (List.mem_range.mpr hi)
    simp only [Bool.and_eq_true] at hok
    let v := phiVec16 (B16Rows.get i)
    let c := (mulVecB16Inv4 v).divInt 4
    let q := (mulVecHM1Inv2 c).divInt 2
    refine ⟨q, ?_⟩
    have hc : mulVecB16 c = v := by
      apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
      rw [← mulVecB16_mulVecB16Inv4 v]
      unfold mulVecB16
      rw [← mulRowMat16_smul]
      exact congrArg (fun x => mulRowMat16 x B16Rows) (divExactVec_spec hok.1)
    have hq : mulVecHM1 q = c := by
      apply vec16I_smul_inj (by omega : (2 : Int) ≠ 0)
      rw [← mulVecHM1_mulVecHM1Inv2 c]
      unfold mulVecHM1
      rw [← mulRowMat16_smul]
      exact congrArg (fun x => mulRowMat16 x HM1Rows) (divExactVec_spec hok.2)
    rw [hq, hc]
  rcases exists_B16_coords hp with ⟨c, rfl⟩
  rcases hrow 0 (by omega) with ⟨q0, h0⟩; rcases hrow 1 (by omega) with ⟨q1, h1⟩
  rcases hrow 2 (by omega) with ⟨q2, h2⟩; rcases hrow 3 (by omega) with ⟨q3, h3⟩
  rcases hrow 4 (by omega) with ⟨q4, h4⟩; rcases hrow 5 (by omega) with ⟨q5, h5⟩
  rcases hrow 6 (by omega) with ⟨q6, h6⟩; rcases hrow 7 (by omega) with ⟨q7, h7⟩
  rcases hrow 8 (by omega) with ⟨q8, h8⟩; rcases hrow 9 (by omega) with ⟨q9, h9⟩
  rcases hrow 10 (by omega) with ⟨q10, h10⟩; rcases hrow 11 (by omega) with ⟨q11, h11⟩
  rcases hrow 12 (by omega) with ⟨q12, h12⟩; rcases hrow 13 (by omega) with ⟨q13, h13⟩
  rcases hrow 14 (by omega) with ⟨q14, h14⟩; rcases hrow 15 (by omega) with ⟨q15, h15⟩
  refine ⟨Vec16I.add (Vec16I.smul c.c0 q0) (Vec16I.add (Vec16I.smul c.c1 q1)
    (Vec16I.add (Vec16I.smul c.c2 q2) (Vec16I.add (Vec16I.smul c.c3 q3)
    (Vec16I.add (Vec16I.smul c.c4 q4) (Vec16I.add (Vec16I.smul c.c5 q5)
    (Vec16I.add (Vec16I.smul c.c6 q6) (Vec16I.add (Vec16I.smul c.c7 q7)
    (Vec16I.add (Vec16I.smul c.c8 q8) (Vec16I.add (Vec16I.smul c.c9 q9)
    (Vec16I.add (Vec16I.smul c.c10 q10) (Vec16I.add (Vec16I.smul c.c11 q11)
    (Vec16I.add (Vec16I.smul c.c12 q12) (Vec16I.add (Vec16I.smul c.c13 q13)
    (Vec16I.add (Vec16I.smul c.c14 q14) (Vec16I.smul c.c15 q15))))))))))))))), ?_⟩
  unfold mulVecB16 mulVecHM1
  rw [mulRowMat16_eq_lincomb c B16Rows]
  simp only [phiVec16_add, phiVec16_smul, mulRowMat16_add, mulRowMat16_smul]
  change Vec16I.add (Vec16I.smul c.c0 (phiVec16 (B16Rows.get 0)))
    (Vec16I.add (Vec16I.smul c.c1 (phiVec16 (B16Rows.get 1)))
    (Vec16I.add (Vec16I.smul c.c2 (phiVec16 (B16Rows.get 2)))
    (Vec16I.add (Vec16I.smul c.c3 (phiVec16 (B16Rows.get 3)))
    (Vec16I.add (Vec16I.smul c.c4 (phiVec16 (B16Rows.get 4)))
    (Vec16I.add (Vec16I.smul c.c5 (phiVec16 (B16Rows.get 5)))
    (Vec16I.add (Vec16I.smul c.c6 (phiVec16 (B16Rows.get 6)))
    (Vec16I.add (Vec16I.smul c.c7 (phiVec16 (B16Rows.get 7)))
    (Vec16I.add (Vec16I.smul c.c8 (phiVec16 (B16Rows.get 8)))
    (Vec16I.add (Vec16I.smul c.c9 (phiVec16 (B16Rows.get 9)))
    (Vec16I.add (Vec16I.smul c.c10 (phiVec16 (B16Rows.get 10)))
    (Vec16I.add (Vec16I.smul c.c11 (phiVec16 (B16Rows.get 11)))
    (Vec16I.add (Vec16I.smul c.c12 (phiVec16 (B16Rows.get 12)))
    (Vec16I.add (Vec16I.smul c.c13 (phiVec16 (B16Rows.get 13)))
    (Vec16I.add (Vec16I.smul c.c14 (phiVec16 (B16Rows.get 14)))
    (Vec16I.smul c.c15 (phiVec16 (B16Rows.get 15))))))))))))))))) = _
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  rfl

private theorem isInPhiBW16_sound {v : Vec16I} (h : isInPhiBW16 v = true) :
    ∃ p : Vec16I, InBW16 p ∧ v = phiVec16 p := by
  unfold isInPhiBW16 at h
  simp only [Bool.and_eq_true] at h
  let p2 : Vec16I :=
    ⟨v.c0 + v.c1, v.c1 - v.c0, v.c2 + v.c3, v.c3 - v.c2,
     v.c4 + v.c5, v.c5 - v.c4, v.c6 + v.c7, v.c7 - v.c6,
     v.c8 + v.c9, v.c9 - v.c8, v.c10 + v.c11, v.c11 - v.c10,
     v.c12 + v.c13, v.c13 - v.c12, v.c14 + v.c15, v.c15 - v.c14⟩
  refine ⟨p2.divInt 2, isInBW16_sound _ h.2, ?_⟩
  apply vec16I_smul_inj (by omega : (2 : Int) ≠ 0)
  rw [← phiVec16_smul, divExactVec_spec h.1]
  cases v; dsimp only [p2]; unfold phiVec16 Vec16I.smul; dsimp only; congr 1 <;> ring

/-! ### 3. `Aut(BW₁₆)` Action (`checkAutEntry`) & `blochHessianQuad` Invariance -/

def colOf16 (m : TVec16 Vec16I) (c : Nat) : Vec16I :=
  ⟨m.e0.getNat c, m.e1.getNat c, m.e2.getNat c, m.e3.getNat c,
   m.e4.getNat c, m.e5.getNat c, m.e6.getNat c, m.e7.getNat c,
   m.e8.getNat c, m.e9.getNat c, m.e10.getNat c, m.e11.getNat c,
   m.e12.getNat c, m.e13.getNat c, m.e14.getNat c, m.e15.getNat c⟩

noncomputable def applyAutR (m : TVec16 Vec16I) (x : Fin 16 → ℝ) : Fin 16 → ℝ :=
  fun i => dot16R (m.get i.val) x / 4

noncomputable def applyAutTR (m : TVec16 Vec16I) (x : Fin 16 → ℝ) : Fin 16 → ℝ :=
  fun i => dot16R (colOf16 m i.val) x / 4

private theorem dot16R_smul_right (v : Vec16I) (a : ℝ) (x : Fin 16 → ℝ) :
    dot16R v (fun i => a * x i) = a * dot16R v x := by
  unfold dot16R; dsimp only; ring

private theorem dot16R_div_right (v : Vec16I) (x : Fin 16 → ℝ) (d : ℝ) :
    dot16R v (fun i => x i / d) = dot16R v x / d := by
  unfold dot16R; dsimp only; ring

private theorem dot16R_of_vec (v w : Vec16I) :
    dot16R v (fun i => (w.get i : ℝ)) = (dot16 v w : ℝ) := by
  have hw := vec16I_get_eval w
  unfold dot16R dot16
  simp only [hw, Int.cast_add, Int.cast_mul]

private theorem inner16R_add_left (x1 x2 y : Fin 16 → ℝ) :
    inner16R (fun i => x1 i + x2 i) y = inner16R x1 y + inner16R x2 y := by
  unfold inner16R; dsimp only; ring

private theorem inner16R_smul_left (a : ℝ) (x y : Fin 16 → ℝ) :
    inner16R (fun i => a * x i) y = a * inner16R x y := by
  unfold inner16R; dsimp only; ring

private theorem inner16R_div_left (x y : Fin 16 → ℝ) (d : ℝ) :
    inner16R (fun i => x i / d) y = inner16R x y / d := by
  unfold inner16R; dsimp only; ring

private theorem inner16R_of_vec_left (v : Vec16I) (y : Fin 16 → ℝ) :
    inner16R (fun i => (v.get i : ℝ)) y = dot16R v y := by
  cases v; unfold inner16R dot16R Vec16I.get; dsimp only; rfl

private theorem vec16I_get_eq_getNat (v : Vec16I) (i : Fin 16) : v.get i = v.getNat i.val := by
  rcases i with ⟨iv, hiv⟩; interval_cases iv <;> rfl

private theorem applyAutTR_eq_lincomb (m : TVec16 Vec16I) (x : Fin 16 → ℝ) :
    applyAutTR m x = fun c =>
      (x 0 * ((m.e0.get c : ℝ)) + x 1 * ((m.e1.get c : ℝ)) + x 2 * ((m.e2.get c : ℝ)) +
       x 3 * ((m.e3.get c : ℝ)) + x 4 * ((m.e4.get c : ℝ)) + x 5 * ((m.e5.get c : ℝ)) +
       x 6 * ((m.e6.get c : ℝ)) + x 7 * ((m.e7.get c : ℝ)) + x 8 * ((m.e8.get c : ℝ)) +
       x 9 * ((m.e9.get c : ℝ)) + x 10 * ((m.e10.get c : ℝ)) + x 11 * ((m.e11.get c : ℝ)) +
       x 12 * ((m.e12.get c : ℝ)) + x 13 * ((m.e13.get c : ℝ)) + x 14 * ((m.e14.get c : ℝ)) +
       x 15 * ((m.e15.get c : ℝ))) / 4 := by
  funext c
  unfold applyAutTR colOf16 dot16R
  simp only [← vec16I_get_eq_getNat]
  ring

private theorem applyAutR_eq_lincomb (m : TVec16 Vec16I) (x : Fin 16 → ℝ) :
    applyAutR m x = fun c =>
      (x 0 * (((colOf16 m 0).get c : ℝ)) + x 1 * (((colOf16 m 1).get c : ℝ)) +
       x 2 * (((colOf16 m 2).get c : ℝ)) + x 3 * (((colOf16 m 3).get c : ℝ)) +
       x 4 * (((colOf16 m 4).get c : ℝ)) + x 5 * (((colOf16 m 5).get c : ℝ)) +
       x 6 * (((colOf16 m 6).get c : ℝ)) + x 7 * (((colOf16 m 7).get c : ℝ)) +
       x 8 * (((colOf16 m 8).get c : ℝ)) + x 9 * (((colOf16 m 9).get c : ℝ)) +
       x 10 * (((colOf16 m 10).get c : ℝ)) + x 11 * (((colOf16 m 11).get c : ℝ)) +
       x 12 * (((colOf16 m 12).get c : ℝ)) + x 13 * (((colOf16 m 13).get c : ℝ)) +
       x 14 * (((colOf16 m 14).get c : ℝ)) + x 15 * (((colOf16 m 15).get c : ℝ))) / 4 := by
  funext c
  unfold applyAutR colOf16 dot16R
  rcases c with ⟨cv, hcv⟩
  interval_cases cv <;> (simp only [TVec16.get, Vec16I.get, Vec16I.getNat]; ring)

private theorem inner16R_applyAutTR_left (m : TVec16 Vec16I) (x y : Fin 16 → ℝ) :
    inner16R (applyAutTR m x) y = inner16R x (applyAutR m y) := by
  have hget : m.get (0 : Fin 16).val = m.e0 ∧ m.get (1 : Fin 16).val = m.e1 ∧
      m.get (2 : Fin 16).val = m.e2 ∧ m.get (3 : Fin 16).val = m.e3 ∧
      m.get (4 : Fin 16).val = m.e4 ∧ m.get (5 : Fin 16).val = m.e5 ∧
      m.get (6 : Fin 16).val = m.e6 ∧ m.get (7 : Fin 16).val = m.e7 ∧
      m.get (8 : Fin 16).val = m.e8 ∧ m.get (9 : Fin 16).val = m.e9 ∧
      m.get (10 : Fin 16).val = m.e10 ∧ m.get (11 : Fin 16).val = m.e11 ∧
      m.get (12 : Fin 16).val = m.e12 ∧ m.get (13 : Fin 16).val = m.e13 ∧
      m.get (14 : Fin 16).val = m.e14 ∧ m.get (15 : Fin 16).val = m.e15 :=
    ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  rw [applyAutTR_eq_lincomb, inner16R_div_left]
  simp only [inner16R_add_left, inner16R_smul_left, inner16R_of_vec_left]
  unfold inner16R applyAutR
  simp only [hget]
  ring

private theorem dot16R_applyAutTR (m : TVec16 Vec16I) (r : Vec16I) (x : Fin 16 → ℝ) :
    dot16R r (applyAutTR m x) =
      ((dot16 r m.e0 : ℝ) * x 0 + (dot16 r m.e1 : ℝ) * x 1 + (dot16 r m.e2 : ℝ) * x 2 +
       (dot16 r m.e3 : ℝ) * x 3 + (dot16 r m.e4 : ℝ) * x 4 + (dot16 r m.e5 : ℝ) * x 5 +
       (dot16 r m.e6 : ℝ) * x 6 + (dot16 r m.e7 : ℝ) * x 7 + (dot16 r m.e8 : ℝ) * x 8 +
       (dot16 r m.e9 : ℝ) * x 9 + (dot16 r m.e10 : ℝ) * x 10 + (dot16 r m.e11 : ℝ) * x 11 +
       (dot16 r m.e12 : ℝ) * x 12 + (dot16 r m.e13 : ℝ) * x 13 + (dot16 r m.e14 : ℝ) * x 14 +
       (dot16 r m.e15 : ℝ) * x 15) / 4 := by
  rw [applyAutTR_eq_lincomb, dot16R_div_right]
  simp only [dot16R_add_right, dot16R_smul_right, dot16R_of_vec]
  ring

private theorem dot16R_applyAutR_vec (m : TVec16 Vec16I) (r : Vec16I) (x : Fin 16 → ℝ) :
    dot16R r (applyAutR m x) =
      ((dot16 r (colOf16 m 0) : ℝ) * x 0 + (dot16 r (colOf16 m 1) : ℝ) * x 1 +
       (dot16 r (colOf16 m 2) : ℝ) * x 2 + (dot16 r (colOf16 m 3) : ℝ) * x 3 +
       (dot16 r (colOf16 m 4) : ℝ) * x 4 + (dot16 r (colOf16 m 5) : ℝ) * x 5 +
       (dot16 r (colOf16 m 6) : ℝ) * x 6 + (dot16 r (colOf16 m 7) : ℝ) * x 7 +
       (dot16 r (colOf16 m 8) : ℝ) * x 8 + (dot16 r (colOf16 m 9) : ℝ) * x 9 +
       (dot16 r (colOf16 m 10) : ℝ) * x 10 + (dot16 r (colOf16 m 11) : ℝ) * x 11 +
       (dot16 r (colOf16 m 12) : ℝ) * x 12 + (dot16 r (colOf16 m 13) : ℝ) * x 13 +
       (dot16 r (colOf16 m 14) : ℝ) * x 14 + (dot16 r (colOf16 m 15) : ℝ) * x 15) / 4 := by
  rw [applyAutR_eq_lincomb, dot16R_div_right]
  simp only [dot16R_add_right, dot16R_smul_right, dot16R_of_vec]
  ring

private theorem checkOrtho16_rows {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    dot16 (m.get i) (m.get j) = if i = j then 16 else 0 := by
  unfold checkOrtho16 at h
  simp only [Bool.and_eq_true] at h
  have hle : ∀ a b, a < 16 → b < 16 → a ≤ b →
      dot16 (m.get a) (m.get b) = if a = b then 16 else 0 := by
    intro a b ha hb hab
    have h1 := List.all_eq_true.mp h.1 a (List.mem_range.mpr ha)
    have h2 := List.all_eq_true.mp h1 (b - a) (List.mem_range.mpr (by omega))
    simp only [beq_iff_eq] at h2
    rw [show a + (b - a) = b by omega] at h2
    by_cases heq : a = b
    · subst heq; simp at h2 ⊢; exact h2
    · have hne : b - a ≠ 0 := by omega
      simp [hne, heq] at h2 ⊢; exact h2
  rcases Nat.le_total i j with hij | hji
  · exact hle i j hi hj hij
  · rw [dot16_comm, hle j i hj hi hji]
    by_cases heq : i = j <;> simp [heq, eq_comm]

private theorem checkOrtho16_cols {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    dot16 (colOf16 m i) (colOf16 m j) = if i = j then 16 else 0 := by
  unfold checkOrtho16 at h
  simp only [Bool.and_eq_true] at h
  have hle : ∀ a b, a < 16 → b < 16 → a ≤ b →
      dot16 (colOf16 m a) (colOf16 m b) = if a = b then 16 else 0 := by
    intro a b ha hb hab
    have h1 := List.all_eq_true.mp h.2 a (List.mem_range.mpr ha)
    have h2 := List.all_eq_true.mp h1 (b - a) (List.mem_range.mpr (by omega))
    simp only [beq_iff_eq] at h2
    rw [show a + (b - a) = b by omega] at h2
    by_cases heq : a = b
    · subst heq; simp at h2 ⊢; exact h2
    · have hne : b - a ≠ 0 := by omega
      simp [hne, heq] at h2 ⊢; exact h2
  rcases Nat.le_total i j with hij | hji
  · exact hle i j hi hj hij
  · rw [dot16_comm, hle j i hj hi hji]
    by_cases heq : i = j <;> simp [heq, eq_comm]

private theorem applyAutR_applyAutTR {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (x : Fin 16 → ℝ) : applyAutR m (applyAutTR m x) = x := by
  funext i
  unfold applyAutR
  rw [dot16R_applyAutTR]
  have hr := checkOrtho16_rows h i.val
  have h0 := hr 0 i.isLt (by omega); have h1 := hr 1 i.isLt (by omega)
  have h2 := hr 2 i.isLt (by omega); have h3 := hr 3 i.isLt (by omega)
  have h4 := hr 4 i.isLt (by omega); have h5 := hr 5 i.isLt (by omega)
  have h6 := hr 6 i.isLt (by omega); have h7 := hr 7 i.isLt (by omega)
  have h8 := hr 8 i.isLt (by omega); have h9 := hr 9 i.isLt (by omega)
  have h10 := hr 10 i.isLt (by omega); have h11 := hr 11 i.isLt (by omega)
  have h12 := hr 12 i.isLt (by omega); have h13 := hr 13 i.isLt (by omega)
  have h14 := hr 14 i.isLt (by omega); have h15 := hr 15 i.isLt (by omega)
  change ((dot16 (m.get i.val) (m.get 0) : ℝ) * x 0 + (dot16 (m.get i.val) (m.get 1) : ℝ) * x 1 +
    (dot16 (m.get i.val) (m.get 2) : ℝ) * x 2 + (dot16 (m.get i.val) (m.get 3) : ℝ) * x 3 +
    (dot16 (m.get i.val) (m.get 4) : ℝ) * x 4 + (dot16 (m.get i.val) (m.get 5) : ℝ) * x 5 +
    (dot16 (m.get i.val) (m.get 6) : ℝ) * x 6 + (dot16 (m.get i.val) (m.get 7) : ℝ) * x 7 +
    (dot16 (m.get i.val) (m.get 8) : ℝ) * x 8 + (dot16 (m.get i.val) (m.get 9) : ℝ) * x 9 +
    (dot16 (m.get i.val) (m.get 10) : ℝ) * x 10 + (dot16 (m.get i.val) (m.get 11) : ℝ) * x 11 +
    (dot16 (m.get i.val) (m.get 12) : ℝ) * x 12 + (dot16 (m.get i.val) (m.get 13) : ℝ) * x 13 +
    (dot16 (m.get i.val) (m.get 14) : ℝ) * x 14 + (dot16 (m.get i.val) (m.get 15) : ℝ) * x 15) / 4 / 4 = x i
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> (norm_num; ring)

private theorem applyAutTR_applyAutR {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (x : Fin 16 → ℝ) : applyAutTR m (applyAutR m x) = x := by
  funext i
  unfold applyAutTR
  rw [dot16R_applyAutR_vec]
  have hc := checkOrtho16_cols h i.val
  have h0 := hc 0 i.isLt (by omega); have h1 := hc 1 i.isLt (by omega)
  have h2 := hc 2 i.isLt (by omega); have h3 := hc 3 i.isLt (by omega)
  have h4 := hc 4 i.isLt (by omega); have h5 := hc 5 i.isLt (by omega)
  have h6 := hc 6 i.isLt (by omega); have h7 := hc 7 i.isLt (by omega)
  have h8 := hc 8 i.isLt (by omega); have h9 := hc 9 i.isLt (by omega)
  have h10 := hc 10 i.isLt (by omega); have h11 := hc 11 i.isLt (by omega)
  have h12 := hc 12 i.isLt (by omega); have h13 := hc 13 i.isLt (by omega)
  have h14 := hc 14 i.isLt (by omega); have h15 := hc 15 i.isLt (by omega)
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> (norm_num; ring)

private theorem inner16R_applyAutR {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (x y : Fin 16 → ℝ) : inner16R (applyAutR m x) (applyAutR m y) = inner16R x y := by
  have h1 := inner16R_applyAutTR_left m (applyAutR m x) y
  rw [applyAutTR_applyAutR h] at h1
  exact h1.symm

private theorem normSqR_applyAutR {m : TVec16 Vec16I} (h : checkOrtho16 m = true)
    (x : Fin 16 → ℝ) : normSqR (applyAutR m x) = normSqR x :=
  inner16R_applyAutR h x x

private theorem applyAutR_add (m : TVec16 Vec16I) (x y : Fin 16 → ℝ) :
    applyAutR m (fun i => x i + y i) = fun i => applyAutR m x i + applyAutR m y i := by
  funext i; unfold applyAutR; rw [dot16R_add_right]; ring

private theorem applyAutR_sub (m : TVec16 Vec16I) (x y : Fin 16 → ℝ) :
    applyAutR m (fun i => x i - y i) = fun i => applyAutR m x i - applyAutR m y i := by
  funext i; unfold applyAutR dot16R; dsimp only; ring

private theorem applyAutR_of_vec (m : TVec16 Vec16I) (v : Vec16I) :
    applyAutR m (fun i => (v.get i : ℝ)) = fun i => ((applyM4 m v).get i : ℝ) / 4 := by
  funext i
  unfold applyAutR
  rw [dot16R_of_vec]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> rfl

private theorem applyAutTR_of_vec (m : TVec16 Vec16I) (v : Vec16I) :
    applyAutTR m (fun i => (v.get i : ℝ)) = fun i => ((applyM4T m v).get i : ℝ) / 4 := by
  funext i
  unfold applyAutTR
  rw [dot16R_of_vec]
  have hcol : dot16 (colOf16 m i.val) v = (applyM4T m v).get i := by
    unfold applyM4T mulRowMat16 colOf16 dot16
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> (simp only [Vec16I.get]; ring)
  rw [hcol]

private theorem applyM4_add (m : TVec16 Vec16I) (u v : Vec16I) :
    applyM4 m (Vec16I.add u v) = Vec16I.add (applyM4 m u) (applyM4 m v) := by
  unfold applyM4; simp only [dot16_add_right]; rfl

private theorem applyM4_smul (m : TVec16 Vec16I) (a : Int) (v : Vec16I) :
    applyM4 m (Vec16I.smul a v) = Vec16I.smul a (applyM4 m v) := by
  unfold applyM4; simp only [dot16_smul_right]; rfl

private theorem applyM4T_add (m : TVec16 Vec16I) (u v : Vec16I) :
    applyM4T m (Vec16I.add u v) = Vec16I.add (applyM4T m u) (applyM4T m v) :=
  mulRowMat16_add u v m

private theorem applyM4T_smul (m : TVec16 Vec16I) (a : Int) (v : Vec16I) :
    applyM4T m (Vec16I.smul a v) = Vec16I.smul a (applyM4T m v) :=
  mulRowMat16_smul a v m

private theorem divInt_add_exact {u v : Vec16I} {d : Int} (hd : d ≠ 0)
    (hu : divExactVec u d = true) (hv : divExactVec v d = true) :
    (Vec16I.add u v).divInt d = Vec16I.add (u.divInt d) (v.divInt d) := by
  apply vec16I_smul_inj hd
  rw [divExactVec_spec (divExactVec_add hu hv), vec16I_smul_add_right,
      divExactVec_spec hu, divExactVec_spec hv]

private theorem divInt_smul_exact (a : Int) {v : Vec16I} {d : Int} (hd : d ≠ 0)
    (hv : divExactVec v d = true) :
    (Vec16I.smul a v).divInt d = Vec16I.smul a (v.divInt d) := by
  apply vec16I_smul_inj hd
  rw [divExactVec_spec (divExactVec_smul a hv), vec16I_smul_mul,
      Int.mul_comm d a, ← vec16I_smul_mul, divExactVec_spec hv]

private theorem autEntry_parts {e : AutEntry} (he : checkAutEntry e = true) :
    let m := unpackM4 e.m4
    (∀ i, i < 16 → checkA8RowValid (e.a8.get i) = true) ∧
    checkOrtho16 m = true ∧
    (∀ i, i < 16 →
      let b := B16Rows.get i
      let mb := applyM4 m b
      let mtb := applyM4T m b
      let mpb := applyM4 m (phiVec16 b)
      let mtpb := applyM4T m (phiVec16 b)
      let wb := mb.divInt 4
      let ub := mulVecB16 (unpackA8Row (e.a8.get i))
      divExactVec mb 4 = true ∧ InBW16 wb ∧
      divExactVec mtb 4 = true ∧ InBW16 (mtb.divInt 4) ∧
      divExactVec mpb 4 = true ∧ (∃ p, InBW16 p ∧ mpb.divInt 4 = phiVec16 p) ∧
      divExactVec mtpb 4 = true ∧ (∃ p, InBW16 p ∧ mtpb.divInt 4 = phiVec16 p) ∧
      divExactVec (mulVecB16Inv4 (Vec16I.sub wb ub)) 32 = true) := by
  unfold checkAutEntry at he
  simp only [Bool.and_eq_true] at he
  refine ⟨fun i hi => List.all_eq_true.mp he.1.1 i (List.mem_range.mpr hi),
    he.1.2, fun i hi => ?_⟩
  have hb := List.all_eq_true.mp he.2 i (List.mem_range.mpr hi)
  simp only [Bool.and_eq_true] at hb
  exact ⟨hb.1.1.1.1.1.1.1.1, isInBW16_sound _ hb.1.1.1.1.1.1.1.2,
    hb.1.1.1.1.1.1.2, isInBW16_sound _ hb.1.1.1.1.1.2,
    hb.1.1.1.1.2, isInPhiBW16_sound hb.1.1.1.2,
    hb.1.1.2, isInPhiBW16_sound hb.1.2,
    hb.2⟩

private theorem aut_preserves_BW16 {e : AutEntry} (he : checkAutEntry e = true)
    {w : Vec16I} (hw : InBW16 w) :
    let m := unpackM4 e.m4
    divExactVec (applyM4 m w) 4 = true ∧ InBW16 ((applyM4 m w).divInt 4) := by
  rcases autEntry_parts he with ⟨_, _, hbas⟩
  rcases exists_B16_coords hw with ⟨c, rfl⟩
  let m := unpackM4 e.m4
  have hlin : applyM4 m (mulVecB16 c) =
      Vec16I.add (Vec16I.smul c.c0 (applyM4 m (B16Rows.get 0)))
      (Vec16I.add (Vec16I.smul c.c1 (applyM4 m (B16Rows.get 1)))
      (Vec16I.add (Vec16I.smul c.c2 (applyM4 m (B16Rows.get 2)))
      (Vec16I.add (Vec16I.smul c.c3 (applyM4 m (B16Rows.get 3)))
      (Vec16I.add (Vec16I.smul c.c4 (applyM4 m (B16Rows.get 4)))
      (Vec16I.add (Vec16I.smul c.c5 (applyM4 m (B16Rows.get 5)))
      (Vec16I.add (Vec16I.smul c.c6 (applyM4 m (B16Rows.get 6)))
      (Vec16I.add (Vec16I.smul c.c7 (applyM4 m (B16Rows.get 7)))
      (Vec16I.add (Vec16I.smul c.c8 (applyM4 m (B16Rows.get 8)))
      (Vec16I.add (Vec16I.smul c.c9 (applyM4 m (B16Rows.get 9)))
      (Vec16I.add (Vec16I.smul c.c10 (applyM4 m (B16Rows.get 10)))
      (Vec16I.add (Vec16I.smul c.c11 (applyM4 m (B16Rows.get 11)))
      (Vec16I.add (Vec16I.smul c.c12 (applyM4 m (B16Rows.get 12)))
      (Vec16I.add (Vec16I.smul c.c13 (applyM4 m (B16Rows.get 13)))
      (Vec16I.add (Vec16I.smul c.c14 (applyM4 m (B16Rows.get 14)))
        (Vec16I.smul c.c15 (applyM4 m (B16Rows.get 15))))))))))))))))) := by
    unfold mulVecB16; rw [mulRowMat16_eq_lincomb]; simp only [applyM4_add, applyM4_smul]; rfl
  have hd : ∀ i, i < 16 → divExactVec (applyM4 m (B16Rows.get i)) 4 = true :=
    fun i hi => (hbas i hi).1
  have hb : ∀ i, i < 16 → InBW16 ((applyM4 m (B16Rows.get i)).divInt 4) :=
    fun i hi => (hbas i hi).2.1
  have hstep : ∀ (a : Int) (u v : Vec16I),
      divExactVec u 4 = true → InBW16 (u.divInt 4) →
      divExactVec v 4 = true → InBW16 (v.divInt 4) →
      divExactVec (Vec16I.add (Vec16I.smul a u) v) 4 = true ∧
        InBW16 ((Vec16I.add (Vec16I.smul a u) v).divInt 4) := by
    intro a u v hdu hbu hdv hbv
    have hda := divExactVec_smul a hdu
    refine ⟨divExactVec_add hda hdv, ?_⟩
    rw [divInt_add_exact (by omega) hda hdv, divInt_smul_exact a (by omega) hdu]
    exact (InBW16.smul a hbu).add hbv
  have hlast : divExactVec (Vec16I.smul c.c15 (applyM4 m (B16Rows.get 15))) 4 = true ∧
      InBW16 ((Vec16I.smul c.c15 (applyM4 m (B16Rows.get 15))).divInt 4) := by
    refine ⟨divExactVec_smul _ (hd 15 (by omega)), ?_⟩
    rw [divInt_smul_exact _ (by omega) (hd 15 (by omega))]
    exact InBW16.smul _ (hb 15 (by omega))
  change divExactVec (applyM4 m (mulVecB16 c)) 4 = true ∧ InBW16 ((applyM4 m (mulVecB16 c)).divInt 4)
  rw [hlin]
  have s14 := hstep c.c14 _ _ (hd 14 (by omega)) (hb 14 (by omega)) hlast.1 hlast.2
  have s13 := hstep c.c13 _ _ (hd 13 (by omega)) (hb 13 (by omega)) s14.1 s14.2
  have s12 := hstep c.c12 _ _ (hd 12 (by omega)) (hb 12 (by omega)) s13.1 s13.2
  have s11 := hstep c.c11 _ _ (hd 11 (by omega)) (hb 11 (by omega)) s12.1 s12.2
  have s10 := hstep c.c10 _ _ (hd 10 (by omega)) (hb 10 (by omega)) s11.1 s11.2
  have s9 := hstep c.c9 _ _ (hd 9 (by omega)) (hb 9 (by omega)) s10.1 s10.2
  have s8 := hstep c.c8 _ _ (hd 8 (by omega)) (hb 8 (by omega)) s9.1 s9.2
  have s7 := hstep c.c7 _ _ (hd 7 (by omega)) (hb 7 (by omega)) s8.1 s8.2
  have s6 := hstep c.c6 _ _ (hd 6 (by omega)) (hb 6 (by omega)) s7.1 s7.2
  have s5 := hstep c.c5 _ _ (hd 5 (by omega)) (hb 5 (by omega)) s6.1 s6.2
  have s4 := hstep c.c4 _ _ (hd 4 (by omega)) (hb 4 (by omega)) s5.1 s5.2
  have s3 := hstep c.c3 _ _ (hd 3 (by omega)) (hb 3 (by omega)) s4.1 s4.2
  have s2 := hstep c.c2 _ _ (hd 2 (by omega)) (hb 2 (by omega)) s3.1 s3.2
  have s1 := hstep c.c1 _ _ (hd 1 (by omega)) (hb 1 (by omega)) s2.1 s2.2
  exact hstep c.c0 _ _ (hd 0 (by omega)) (hb 0 (by omega)) s1.1 s1.2

private theorem autT_preserves_BW16 {e : AutEntry} (he : checkAutEntry e = true)
    {w : Vec16I} (hw : InBW16 w) :
    let m := unpackM4 e.m4
    divExactVec (applyM4T m w) 4 = true ∧ InBW16 ((applyM4T m w).divInt 4) := by
  rcases autEntry_parts he with ⟨_, _, hbas⟩
  rcases exists_B16_coords hw with ⟨c, rfl⟩
  let m := unpackM4 e.m4
  have hlin : applyM4T m (mulVecB16 c) =
      Vec16I.add (Vec16I.smul c.c0 (applyM4T m (B16Rows.get 0)))
      (Vec16I.add (Vec16I.smul c.c1 (applyM4T m (B16Rows.get 1)))
      (Vec16I.add (Vec16I.smul c.c2 (applyM4T m (B16Rows.get 2)))
      (Vec16I.add (Vec16I.smul c.c3 (applyM4T m (B16Rows.get 3)))
      (Vec16I.add (Vec16I.smul c.c4 (applyM4T m (B16Rows.get 4)))
      (Vec16I.add (Vec16I.smul c.c5 (applyM4T m (B16Rows.get 5)))
      (Vec16I.add (Vec16I.smul c.c6 (applyM4T m (B16Rows.get 6)))
      (Vec16I.add (Vec16I.smul c.c7 (applyM4T m (B16Rows.get 7)))
      (Vec16I.add (Vec16I.smul c.c8 (applyM4T m (B16Rows.get 8)))
      (Vec16I.add (Vec16I.smul c.c9 (applyM4T m (B16Rows.get 9)))
      (Vec16I.add (Vec16I.smul c.c10 (applyM4T m (B16Rows.get 10)))
      (Vec16I.add (Vec16I.smul c.c11 (applyM4T m (B16Rows.get 11)))
      (Vec16I.add (Vec16I.smul c.c12 (applyM4T m (B16Rows.get 12)))
      (Vec16I.add (Vec16I.smul c.c13 (applyM4T m (B16Rows.get 13)))
      (Vec16I.add (Vec16I.smul c.c14 (applyM4T m (B16Rows.get 14)))
        (Vec16I.smul c.c15 (applyM4T m (B16Rows.get 15))))))))))))))))) := by
    unfold mulVecB16; rw [mulRowMat16_eq_lincomb]; simp only [applyM4T_add, applyM4T_smul]; rfl
  have hd : ∀ i, i < 16 → divExactVec (applyM4T m (B16Rows.get i)) 4 = true :=
    fun i hi => (hbas i hi).2.2.1
  have hb : ∀ i, i < 16 → InBW16 ((applyM4T m (B16Rows.get i)).divInt 4) :=
    fun i hi => (hbas i hi).2.2.2.1
  have hstep : ∀ (a : Int) (u v : Vec16I),
      divExactVec u 4 = true → InBW16 (u.divInt 4) →
      divExactVec v 4 = true → InBW16 (v.divInt 4) →
      divExactVec (Vec16I.add (Vec16I.smul a u) v) 4 = true ∧
        InBW16 ((Vec16I.add (Vec16I.smul a u) v).divInt 4) := by
    intro a u v hdu hbu hdv hbv
    have hda := divExactVec_smul a hdu
    refine ⟨divExactVec_add hda hdv, ?_⟩
    rw [divInt_add_exact (by omega) hda hdv, divInt_smul_exact a (by omega) hdu]
    exact (InBW16.smul a hbu).add hbv
  have hlast : divExactVec (Vec16I.smul c.c15 (applyM4T m (B16Rows.get 15))) 4 = true ∧
      InBW16 ((Vec16I.smul c.c15 (applyM4T m (B16Rows.get 15))).divInt 4) := by
    refine ⟨divExactVec_smul _ (hd 15 (by omega)), ?_⟩
    rw [divInt_smul_exact _ (by omega) (hd 15 (by omega))]
    exact InBW16.smul _ (hb 15 (by omega))
  change divExactVec (applyM4T m (mulVecB16 c)) 4 = true ∧ InBW16 ((applyM4T m (mulVecB16 c)).divInt 4)
  rw [hlin]
  have s14 := hstep c.c14 _ _ (hd 14 (by omega)) (hb 14 (by omega)) hlast.1 hlast.2
  have s13 := hstep c.c13 _ _ (hd 13 (by omega)) (hb 13 (by omega)) s14.1 s14.2
  have s12 := hstep c.c12 _ _ (hd 12 (by omega)) (hb 12 (by omega)) s13.1 s13.2
  have s11 := hstep c.c11 _ _ (hd 11 (by omega)) (hb 11 (by omega)) s12.1 s12.2
  have s10 := hstep c.c10 _ _ (hd 10 (by omega)) (hb 10 (by omega)) s11.1 s11.2
  have s9 := hstep c.c9 _ _ (hd 9 (by omega)) (hb 9 (by omega)) s10.1 s10.2
  have s8 := hstep c.c8 _ _ (hd 8 (by omega)) (hb 8 (by omega)) s9.1 s9.2
  have s7 := hstep c.c7 _ _ (hd 7 (by omega)) (hb 7 (by omega)) s8.1 s8.2
  have s6 := hstep c.c6 _ _ (hd 6 (by omega)) (hb 6 (by omega)) s7.1 s7.2
  have s5 := hstep c.c5 _ _ (hd 5 (by omega)) (hb 5 (by omega)) s6.1 s6.2
  have s4 := hstep c.c4 _ _ (hd 4 (by omega)) (hb 4 (by omega)) s5.1 s5.2
  have s3 := hstep c.c3 _ _ (hd 3 (by omega)) (hb 3 (by omega)) s4.1 s4.2
  have s2 := hstep c.c2 _ _ (hd 2 (by omega)) (hb 2 (by omega)) s3.1 s3.2
  have s1 := hstep c.c1 _ _ (hd 1 (by omega)) (hb 1 (by omega)) s2.1 s2.2
  exact hstep c.c0 _ _ (hd 0 (by omega)) (hb 0 (by omega)) s1.1 s1.2

private theorem aut_preserves_PhiBW16 {e : AutEntry} (he : checkAutEntry e = true)
    {p : Vec16I} (hp : InBW16 p) :
    let m := unpackM4 e.m4
    divExactVec (applyM4 m (phiVec16 p)) 4 = true ∧
      ∃ p' : Vec16I, InBW16 p' ∧ (applyM4 m (phiVec16 p)).divInt 4 = phiVec16 p' := by
  rcases autEntry_parts he with ⟨_, _, hbas⟩
  rcases exists_B16_coords hp with ⟨c, rfl⟩
  let m := unpackM4 e.m4
  have hlin : applyM4 m (phiVec16 (mulVecB16 c)) =
      Vec16I.add (Vec16I.smul c.c0 (applyM4 m (phiVec16 (B16Rows.get 0))))
      (Vec16I.add (Vec16I.smul c.c1 (applyM4 m (phiVec16 (B16Rows.get 1))))
      (Vec16I.add (Vec16I.smul c.c2 (applyM4 m (phiVec16 (B16Rows.get 2))))
      (Vec16I.add (Vec16I.smul c.c3 (applyM4 m (phiVec16 (B16Rows.get 3))))
      (Vec16I.add (Vec16I.smul c.c4 (applyM4 m (phiVec16 (B16Rows.get 4))))
      (Vec16I.add (Vec16I.smul c.c5 (applyM4 m (phiVec16 (B16Rows.get 5))))
      (Vec16I.add (Vec16I.smul c.c6 (applyM4 m (phiVec16 (B16Rows.get 6))))
      (Vec16I.add (Vec16I.smul c.c7 (applyM4 m (phiVec16 (B16Rows.get 7))))
      (Vec16I.add (Vec16I.smul c.c8 (applyM4 m (phiVec16 (B16Rows.get 8))))
      (Vec16I.add (Vec16I.smul c.c9 (applyM4 m (phiVec16 (B16Rows.get 9))))
      (Vec16I.add (Vec16I.smul c.c10 (applyM4 m (phiVec16 (B16Rows.get 10))))
      (Vec16I.add (Vec16I.smul c.c11 (applyM4 m (phiVec16 (B16Rows.get 11))))
      (Vec16I.add (Vec16I.smul c.c12 (applyM4 m (phiVec16 (B16Rows.get 12))))
      (Vec16I.add (Vec16I.smul c.c13 (applyM4 m (phiVec16 (B16Rows.get 13))))
      (Vec16I.add (Vec16I.smul c.c14 (applyM4 m (phiVec16 (B16Rows.get 14))))
        (Vec16I.smul c.c15 (applyM4 m (phiVec16 (B16Rows.get 15)))))))))))))))))) := by
    unfold mulVecB16; rw [mulRowMat16_eq_lincomb]
    simp only [phiVec16_add, phiVec16_smul, applyM4_add, applyM4_smul]; rfl
  have hd : ∀ i, i < 16 → divExactVec (applyM4 m (phiVec16 (B16Rows.get i))) 4 = true :=
    fun i hi => (hbas i hi).2.2.2.2.1
  have hb : ∀ i, i < 16 → ∃ p', InBW16 p' ∧ (applyM4 m (phiVec16 (B16Rows.get i))).divInt 4 = phiVec16 p' :=
    fun i hi => (hbas i hi).2.2.2.2.2.1
  have hstep : ∀ (a : Int) (u v : Vec16I),
      divExactVec u 4 = true → (∃ p1, InBW16 p1 ∧ u.divInt 4 = phiVec16 p1) →
      divExactVec v 4 = true → (∃ p2, InBW16 p2 ∧ v.divInt 4 = phiVec16 p2) →
      divExactVec (Vec16I.add (Vec16I.smul a u) v) 4 = true ∧
        (∃ p3, InBW16 p3 ∧ (Vec16I.add (Vec16I.smul a u) v).divInt 4 = phiVec16 p3) := by
    intro a u v hdu ⟨p1, hp1, hu1⟩ hdv ⟨p2, hp2, hv2⟩
    have hda := divExactVec_smul a hdu
    refine ⟨divExactVec_add hda hdv, Vec16I.add (Vec16I.smul a p1) p2, (InBW16.smul a hp1).add hp2, ?_⟩
    rw [divInt_add_exact (by omega) hda hdv, divInt_smul_exact a (by omega) hdu,
        hu1, hv2, phiVec16_add, phiVec16_smul]
  have hlast : divExactVec (Vec16I.smul c.c15 (applyM4 m (phiVec16 (B16Rows.get 15)))) 4 = true ∧
      ∃ p', InBW16 p' ∧ (Vec16I.smul c.c15 (applyM4 m (phiVec16 (B16Rows.get 15)))).divInt 4 = phiVec16 p' := by
    rcases hb 15 (by omega) with ⟨p15, hp15, heq15⟩
    refine ⟨divExactVec_smul _ (hd 15 (by omega)), Vec16I.smul c.c15 p15, InBW16.smul _ hp15, ?_⟩
    rw [divInt_smul_exact _ (by omega) (hd 15 (by omega)), heq15, phiVec16_smul]
  change divExactVec (applyM4 m (phiVec16 (mulVecB16 c))) 4 = true ∧
    ∃ p', InBW16 p' ∧ (applyM4 m (phiVec16 (mulVecB16 c))).divInt 4 = phiVec16 p'
  rw [hlin]
  have s14 := hstep c.c14 _ _ (hd 14 (by omega)) (hb 14 (by omega)) hlast.1 hlast.2
  have s13 := hstep c.c13 _ _ (hd 13 (by omega)) (hb 13 (by omega)) s14.1 s14.2
  have s12 := hstep c.c12 _ _ (hd 12 (by omega)) (hb 12 (by omega)) s13.1 s13.2
  have s11 := hstep c.c11 _ _ (hd 11 (by omega)) (hb 11 (by omega)) s12.1 s12.2
  have s10 := hstep c.c10 _ _ (hd 10 (by omega)) (hb 10 (by omega)) s11.1 s11.2
  have s9 := hstep c.c9 _ _ (hd 9 (by omega)) (hb 9 (by omega)) s10.1 s10.2
  have s8 := hstep c.c8 _ _ (hd 8 (by omega)) (hb 8 (by omega)) s9.1 s9.2
  have s7 := hstep c.c7 _ _ (hd 7 (by omega)) (hb 7 (by omega)) s8.1 s8.2
  have s6 := hstep c.c6 _ _ (hd 6 (by omega)) (hb 6 (by omega)) s7.1 s7.2
  have s5 := hstep c.c5 _ _ (hd 5 (by omega)) (hb 5 (by omega)) s6.1 s6.2
  have s4 := hstep c.c4 _ _ (hd 4 (by omega)) (hb 4 (by omega)) s5.1 s5.2
  have s3 := hstep c.c3 _ _ (hd 3 (by omega)) (hb 3 (by omega)) s4.1 s4.2
  have s2 := hstep c.c2 _ _ (hd 2 (by omega)) (hb 2 (by omega)) s3.1 s3.2
  have s1 := hstep c.c1 _ _ (hd 1 (by omega)) (hb 1 (by omega)) s2.1 s2.2
  exact hstep c.c0 _ _ (hd 0 (by omega)) (hb 0 (by omega)) s1.1 s1.2

private theorem autT_preserves_PhiBW16 {e : AutEntry} (he : checkAutEntry e = true)
    {p : Vec16I} (hp : InBW16 p) :
    let m := unpackM4 e.m4
    divExactVec (applyM4T m (phiVec16 p)) 4 = true ∧
      ∃ p' : Vec16I, InBW16 p' ∧ (applyM4T m (phiVec16 p)).divInt 4 = phiVec16 p' := by
  rcases autEntry_parts he with ⟨_, _, hbas⟩
  rcases exists_B16_coords hp with ⟨c, rfl⟩
  let m := unpackM4 e.m4
  have hlin : applyM4T m (phiVec16 (mulVecB16 c)) =
      Vec16I.add (Vec16I.smul c.c0 (applyM4T m (phiVec16 (B16Rows.get 0))))
      (Vec16I.add (Vec16I.smul c.c1 (applyM4T m (phiVec16 (B16Rows.get 1))))
      (Vec16I.add (Vec16I.smul c.c2 (applyM4T m (phiVec16 (B16Rows.get 2))))
      (Vec16I.add (Vec16I.smul c.c3 (applyM4T m (phiVec16 (B16Rows.get 3))))
      (Vec16I.add (Vec16I.smul c.c4 (applyM4T m (phiVec16 (B16Rows.get 4))))
      (Vec16I.add (Vec16I.smul c.c5 (applyM4T m (phiVec16 (B16Rows.get 5))))
      (Vec16I.add (Vec16I.smul c.c6 (applyM4T m (phiVec16 (B16Rows.get 6))))
      (Vec16I.add (Vec16I.smul c.c7 (applyM4T m (phiVec16 (B16Rows.get 7))))
      (Vec16I.add (Vec16I.smul c.c8 (applyM4T m (phiVec16 (B16Rows.get 8))))
      (Vec16I.add (Vec16I.smul c.c9 (applyM4T m (phiVec16 (B16Rows.get 9))))
      (Vec16I.add (Vec16I.smul c.c10 (applyM4T m (phiVec16 (B16Rows.get 10))))
      (Vec16I.add (Vec16I.smul c.c11 (applyM4T m (phiVec16 (B16Rows.get 11))))
      (Vec16I.add (Vec16I.smul c.c12 (applyM4T m (phiVec16 (B16Rows.get 12))))
      (Vec16I.add (Vec16I.smul c.c13 (applyM4T m (phiVec16 (B16Rows.get 13))))
      (Vec16I.add (Vec16I.smul c.c14 (applyM4T m (phiVec16 (B16Rows.get 14))))
        (Vec16I.smul c.c15 (applyM4T m (phiVec16 (B16Rows.get 15)))))))))))))))))) := by
    unfold mulVecB16; rw [mulRowMat16_eq_lincomb]
    simp only [phiVec16_add, phiVec16_smul, applyM4T_add, applyM4T_smul]; rfl
  have hd : ∀ i, i < 16 → divExactVec (applyM4T m (phiVec16 (B16Rows.get i))) 4 = true :=
    fun i hi => (hbas i hi).2.2.2.2.2.2.1
  have hb : ∀ i, i < 16 → ∃ p', InBW16 p' ∧ (applyM4T m (phiVec16 (B16Rows.get i))).divInt 4 = phiVec16 p' :=
    fun i hi => (hbas i hi).2.2.2.2.2.2.2.1
  have hstep : ∀ (a : Int) (u v : Vec16I),
      divExactVec u 4 = true → (∃ p1, InBW16 p1 ∧ u.divInt 4 = phiVec16 p1) →
      divExactVec v 4 = true → (∃ p2, InBW16 p2 ∧ v.divInt 4 = phiVec16 p2) →
      divExactVec (Vec16I.add (Vec16I.smul a u) v) 4 = true ∧
        (∃ p3, InBW16 p3 ∧ (Vec16I.add (Vec16I.smul a u) v).divInt 4 = phiVec16 p3) := by
    intro a u v hdu ⟨p1, hp1, hu1⟩ hdv ⟨p2, hp2, hv2⟩
    have hda := divExactVec_smul a hdu
    refine ⟨divExactVec_add hda hdv, Vec16I.add (Vec16I.smul a p1) p2, (InBW16.smul a hp1).add hp2, ?_⟩
    rw [divInt_add_exact (by omega) hda hdv, divInt_smul_exact a (by omega) hdu,
        hu1, hv2, phiVec16_add, phiVec16_smul]
  have hlast : divExactVec (Vec16I.smul c.c15 (applyM4T m (phiVec16 (B16Rows.get 15)))) 4 = true ∧
      ∃ p', InBW16 p' ∧ (Vec16I.smul c.c15 (applyM4T m (phiVec16 (B16Rows.get 15)))).divInt 4 = phiVec16 p' := by
    rcases hb 15 (by omega) with ⟨p15, hp15, heq15⟩
    refine ⟨divExactVec_smul _ (hd 15 (by omega)), Vec16I.smul c.c15 p15, InBW16.smul _ hp15, ?_⟩
    rw [divInt_smul_exact _ (by omega) (hd 15 (by omega)), heq15, phiVec16_smul]
  change divExactVec (applyM4T m (phiVec16 (mulVecB16 c))) 4 = true ∧
    ∃ p', InBW16 p' ∧ (applyM4T m (phiVec16 (mulVecB16 c))).divInt 4 = phiVec16 p'
  rw [hlin]
  have s14 := hstep c.c14 _ _ (hd 14 (by omega)) (hb 14 (by omega)) hlast.1 hlast.2
  have s13 := hstep c.c13 _ _ (hd 13 (by omega)) (hb 13 (by omega)) s14.1 s14.2
  have s12 := hstep c.c12 _ _ (hd 12 (by omega)) (hb 12 (by omega)) s13.1 s13.2
  have s11 := hstep c.c11 _ _ (hd 11 (by omega)) (hb 11 (by omega)) s12.1 s12.2
  have s10 := hstep c.c10 _ _ (hd 10 (by omega)) (hb 10 (by omega)) s11.1 s11.2
  have s9 := hstep c.c9 _ _ (hd 9 (by omega)) (hb 9 (by omega)) s10.1 s10.2
  have s8 := hstep c.c8 _ _ (hd 8 (by omega)) (hb 8 (by omega)) s9.1 s9.2
  have s7 := hstep c.c7 _ _ (hd 7 (by omega)) (hb 7 (by omega)) s8.1 s8.2
  have s6 := hstep c.c6 _ _ (hd 6 (by omega)) (hb 6 (by omega)) s7.1 s7.2
  have s5 := hstep c.c5 _ _ (hd 5 (by omega)) (hb 5 (by omega)) s6.1 s6.2
  have s4 := hstep c.c4 _ _ (hd 4 (by omega)) (hb 4 (by omega)) s5.1 s5.2
  have s3 := hstep c.c3 _ _ (hd 3 (by omega)) (hb 3 (by omega)) s4.1 s4.2
  have s2 := hstep c.c2 _ _ (hd 2 (by omega)) (hb 2 (by omega)) s3.1 s3.2
  have s1 := hstep c.c1 _ _ (hd 1 (by omega)) (hb 1 (by omega)) s2.1 s2.2
  exact hstep c.c0 _ _ (hd 0 (by omega)) (hb 0 (by omega)) s1.1 s1.2

private theorem vec16I_smul4_get_R {u v : Vec16I} (h : Vec16I.smul 4 u = v) (i : Fin 16) :
    (v.get i : ℝ) = 4 * (u.get i : ℝ) := by
  rw [← h]; rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [Vec16I.smul, Vec16I.get]

private theorem autT_preserves_InBW16Dual {e : AutEntry} (he : checkAutEntry e = true)
    {y : Fin 16 → ℝ} (hy : InBW16Dual y) :
    InBW16Dual (applyAutTR (unpackM4 e.m4) y) := by
  rcases hy with ⟨p, hp, hy⟩
  rcases autT_preserves_PhiBW16 he hp with ⟨hdiv, p', hp', hphi⟩
  refine ⟨p', hp', fun i => ?_⟩
  have hyfun : y = fun j => ((phiVec16 p).get j : ℝ) / 4 := funext hy
  rw [hyfun]
  have hsc : applyAutTR (unpackM4 e.m4) (fun j => ((phiVec16 p).get j : ℝ) / 4) i =
      applyAutTR (unpackM4 e.m4) (fun j => ((phiVec16 p).get j : ℝ)) i / 4 := by
    unfold applyAutTR; rw [dot16R_div_right]
  rw [hsc, applyAutTR_of_vec]
  dsimp only
  have hg := vec16I_smul4_get_R (divExactVec_spec hdiv) i
  rw [hg, hphi]; ring

private theorem aut_preserves_InVoronoiL5 {e : AutEntry} (he : checkAutEntry e = true)
    {δ : Fin 16 → ℝ} (hV : InVoronoiL5 δ) :
    InVoronoiL5 (applyAutR (unpackM4 e.m4) δ) := by
  rcases autEntry_parts he with ⟨_, hortho, _⟩
  let m := unpackM4 e.m4
  intro w hw
  rcases autT_preserves_BW16 he hw with ⟨hdiv, hw'⟩
  let w' := (applyM4T m w).divInt 4
  have h1 := hV w' hw'
  have h4 := divExactVec_spec hdiv
  have hw_eq : applyAutR m (fun i => (w'.get i : ℝ) / 16) = fun i => (w.get i : ℝ) / 16 := by
    have htr : applyAutTR m (fun i => (w.get i : ℝ) / 16) = fun i => (w'.get i : ℝ) / 16 := by
      funext i
      have hsc : applyAutTR m (fun j => (w.get j : ℝ) / 16) i =
          applyAutTR m (fun j => (w.get j : ℝ)) i / 16 := by
        unfold applyAutTR; rw [dot16R_div_right]; ring
      rw [hsc, applyAutTR_of_vec]
      dsimp only
      have hg : ((applyM4T m w).get i : ℝ) = 4 * (w'.get i : ℝ) := by
        have : applyM4T m w = Vec16I.smul 4 w' := h4.symm
        rw [this]
        rcases i with ⟨iv, hiv⟩
        interval_cases iv <;> simp [Vec16I.smul, Vec16I.get]
      rw [hg]; ring
    rw [← htr, applyAutR_applyAutTR hortho]
  have hsub : applyAutR m (fun i => δ i - (w'.get i : ℝ) / 16) =
      fun i => applyAutR m δ i - (w.get i : ℝ) / 16 := by
    rw [applyAutR_sub, hw_eq]
  rw [← normSqR_applyAutR hortho δ, ← normSqR_applyAutR hortho (fun i => δ i - (w'.get i : ℝ) / 16),
      hsub] at h1
  exact h1

private theorem list_perm_of_nodup_subset_length {α : Type} [DecidableEq α] :
    ∀ (l1 l2 : List α), l1.Nodup → (∀ x ∈ l1, x ∈ l2) → l1.length = l2.length → l1.Perm l2
  | [], l2, _, _, hlen => by
    cases l2 with
    | nil => exact List.Perm.nil
    | cons _ _ => simp at hlen
  | a :: t1, l2, hnd, hsub, hlen => by
    rw [List.nodup_cons] at hnd
    have ha : a ∈ l2 := hsub a (List.mem_cons_self ..)
    have hperm2 : l2.Perm (a :: l2.erase a) := List.perm_cons_erase ha
    have hsub' : ∀ x ∈ t1, x ∈ l2.erase a := by
      intro x hx
      have hne : x ≠ a := fun heq => hnd.1 (heq ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem _ hx))
    have hlen' : t1.length = (l2.erase a).length := by
      have hl := hperm2.length_eq
      simp only [List.length_cons] at hlen hl
      omega
    have iht := list_perm_of_nodup_subset_length t1 (l2.erase a) hnd.2 hsub' hlen'
    exact (List.Perm.cons a iht).trans hperm2.symm

private theorem shellBlochQuad_applyAutR {e : AutEntry} (he : checkAutEntry e = true)
    (L : List Vec16I) (normSq len : Nat)
    (hsh : IsExactHalfShell L normSq len)
    (hexh : ∀ v : Vec16I, InBW16 v → dot16 v v = (normSq : Int) → v ∈ L ∨ Vec16I.neg v ∈ L)
    (cvv cI : ℝ) (k u : Fin 16 → ℝ) :
    let m := unpackM4 e.m4
    shellBlochQuad L cvv cI (applyAutR m k) (applyAutR m u) = shellBlochQuad L cvv cI k u := by
  rcases autEntry_parts he with ⟨_, hortho, _⟩
  let m := unpackM4 e.m4
  let φ : Vec16I → Vec16I := fun v =>
    let v' := (applyM4T m v).divInt 4
    if v' ∈ L then v' else Vec16I.neg v'
  have himg : ∀ v ∈ L,
      let v' := (applyM4T m v).divInt 4
      divExactVec (applyM4T m v) 4 = true ∧ InBW16 v' ∧ dot16 v' v' = (normSq : Int) ∧
        (φ v = v' ∨ φ v = Vec16I.neg v') ∧ φ v ∈ L := by
    intro v hv
    have hvw := hsh.2.2.1 v hv
    rcases autT_preserves_BW16 he hvw.1 with ⟨hdiv, hbw'⟩
    let v' := (applyM4T m v).divInt 4
    have h4 := divExactVec_spec hdiv
    have hvec_eq : applyAutTR m (fun i => (v.get i : ℝ)) = fun i => (v'.get i : ℝ) := by
      funext i; rw [applyAutTR_of_vec]; dsimp only
      have hg : ((applyM4T m v).get i : ℝ) = 4 * (v'.get i : ℝ) := by
        have : applyM4T m v = Vec16I.smul 4 v' := h4.symm
        rw [this]; rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [Vec16I.smul, Vec16I.get]
      rw [hg]; ring
    have hnormR : (dot16 v' v' : ℝ) = (dot16 v v : ℝ) := by
      have hn1 : normSqR (fun i => (v'.get i : ℝ)) = (dot16 v' v' : ℝ) := by
        unfold normSqR; rw [inner16R_of_vec_left, dot16R_of_vec]
      have hn2 : normSqR (fun i => (v.get i : ℝ)) = (dot16 v v : ℝ) := by
        unfold normSqR; rw [inner16R_of_vec_left, dot16R_of_vec]
      rw [← hn1, ← hn2, ← hvec_eq]
      have htr : normSqR (applyAutTR m (fun i => (v.get i : ℝ))) = normSqR (fun i => (v.get i : ℝ)) := by
        rw [← normSqR_applyAutR hortho (applyAutTR m _), applyAutR_applyAutTR hortho]
      exact htr
    have hnorm : dot16 v' v' = (normSq : Int) := by
      have hi : dot16 v' v' = dot16 v v := by exact_mod_cast hnormR
      rw [hi, hvw.2]
    have hmem : v' ∈ L ∨ Vec16I.neg v' ∈ L := hexh v' hbw' hnorm
    refine ⟨hdiv, hbw', hnorm, ?_, ?_⟩
    · dsimp only [φ, v']; split <;> simp
    · change (if v' ∈ L then v' else Vec16I.neg v') ∈ L
      by_cases hc : v' ∈ L
      · simp only [hc, ↓reduceIte]
      · simp only [hc, ↓reduceIte]
        rcases hmem with h1 | h2
        · exact absurd h1 hc
        · exact h2
  have hinj : ∀ v1 ∈ L, ∀ v2 ∈ L, φ v1 = φ v2 → v1 = v2 := by
    intro v1 hv1 v2 hv2 heq
    have hi1 := himg v1 hv1
    have hi2 := himg v2 hv2
    let v1' := (applyM4T m v1).divInt 4
    let v2' := (applyM4T m v2).divInt 4
    have hveq : ∀ v, InBW16 v → divExactVec (applyM4T m v) 4 = true →
        applyAutTR m (fun i => (v.get i : ℝ)) = fun i => (((applyM4T m v).divInt 4).get i : ℝ) := by
      intro v _ hdiv
      have h4 := divExactVec_spec hdiv
      funext i; rw [applyAutTR_of_vec]; dsimp only
      have hg := vec16I_smul4_get_R h4 i
      rw [hg]; ring
    have hneg_neg : ∀ v : Vec16I, Vec16I.neg (Vec16I.neg v) = v := fun v => by
      cases v; unfold Vec16I.neg Vec16I.smul; congr 1 <;> ring
    have hcase : v1' = v2' ∨ v1' = Vec16I.neg v2' := by
      dsimp only [v1', v2']
      rcases hi1.2.2.2.1 with h1 | h1 <;> rcases hi2.2.2.2.1 with h2 | h2
      · left; rw [← h1, ← h2, heq]
      · right; rw [← h1, ← h2, heq]
      · right; rw [← hneg_neg ((applyM4T m v1).divInt 4), ← h1, heq, h2]
      · left; rw [← hneg_neg ((applyM4T m v1).divInt 4), ← h1, heq, h2, hneg_neg]
    have hvec1 := hveq v1 (hsh.2.2.1 v1 hv1).1 hi1.1
    have hvec2 := hveq v2 (hsh.2.2.1 v2 hv2).1 hi2.1
    rcases hcase with hpos | hneg
    · have hreal : (fun i => (v1.get i : ℝ)) = (fun i => (v2.get i : ℝ)) := by
        dsimp only [v1', v2'] at hpos
        rw [← applyAutR_applyAutTR hortho (fun i => (v1.get i : ℝ)),
            ← applyAutR_applyAutTR hortho (fun i => (v2.get i : ℝ)),
            hvec1, hvec2, hpos]
      cases v1; cases v2
      have hci : ∀ i : Fin 16, ((Vec16I.mk _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).get i : ℝ) = _ :=
        fun i => congrFun hreal i
      congr 1
      · exact_mod_cast congrFun hreal 0
      · exact_mod_cast congrFun hreal 1
      · exact_mod_cast congrFun hreal 2
      · exact_mod_cast congrFun hreal 3
      · exact_mod_cast congrFun hreal 4
      · exact_mod_cast congrFun hreal 5
      · exact_mod_cast congrFun hreal 6
      · exact_mod_cast congrFun hreal 7
      · exact_mod_cast congrFun hreal 8
      · exact_mod_cast congrFun hreal 9
      · exact_mod_cast congrFun hreal 10
      · exact_mod_cast congrFun hreal 11
      · exact_mod_cast congrFun hreal 12
      · exact_mod_cast congrFun hreal 13
      · exact_mod_cast congrFun hreal 14
      · exact_mod_cast congrFun hreal 15
    · exfalso
      have hreal : (fun i => (v1.get i : ℝ)) = (fun i => ((Vec16I.neg v2).get i : ℝ)) := by
        have htr_neg : applyAutTR m (fun i => ((Vec16I.neg v2).get i : ℝ)) =
            fun i => ((Vec16I.neg v2').get i : ℝ) := by
          have hfn : (fun i => ((Vec16I.neg v2).get i : ℝ)) = fun i => (-1 : ℝ) * (v2.get i : ℝ) := by
            funext i; rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [Vec16I.neg, Vec16I.smul, Vec16I.get]
          rw [hfn]
          funext i; unfold applyAutTR
          rw [dot16R_smul_right]
          have h2i := congrFun hvec2 i
          unfold applyAutTR at h2i
          have : (-1 : ℝ) * dot16R (colOf16 m i.val) (fun i => (v2.get i : ℝ)) / 4 =
              (-1 : ℝ) * (v2'.get i : ℝ) := by rw [← h2i]; ring
          rw [this]
          rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [Vec16I.neg, Vec16I.smul, Vec16I.get]
        dsimp only [v1', v2'] at hneg
        rw [← applyAutR_applyAutTR hortho (fun i => (v1.get i : ℝ)),
            ← applyAutR_applyAutTR hortho (fun i => ((Vec16I.neg v2).get i : ℝ)),
            hvec1, htr_neg, hneg]
      have hv1eq : v1 = Vec16I.neg v2 := by
        cases v1; cases v2; unfold Vec16I.neg Vec16I.smul at hreal ⊢
        congr 1
        · exact_mod_cast congrFun hreal 0
        · exact_mod_cast congrFun hreal 1
        · exact_mod_cast congrFun hreal 2
        · exact_mod_cast congrFun hreal 3
        · exact_mod_cast congrFun hreal 4
        · exact_mod_cast congrFun hreal 5
        · exact_mod_cast congrFun hreal 6
        · exact_mod_cast congrFun hreal 7
        · exact_mod_cast congrFun hreal 8
        · exact_mod_cast congrFun hreal 9
        · exact_mod_cast congrFun hreal 10
        · exact_mod_cast congrFun hreal 11
        · exact_mod_cast congrFun hreal 12
        · exact_mod_cast congrFun hreal 13
        · exact_mod_cast congrFun hreal 14
        · exact_mod_cast congrFun hreal 15
      rw [hv1eq] at hv1
      exact hsh.2.2.2 v2 hv2 hv1
  have hnd_map : (L.map φ).Nodup := by
    rw [List.nodup_map_iff_inj_on hsh.2.1]
    exact fun x hx y hy hxy => hinj x hx y hy hxy
  have hperm : (L.map φ).Perm L :=
    list_perm_of_nodup_subset_length (L.map φ) L hnd_map
      (fun y hy => by rcases List.mem_map.mp hy with ⟨v, hv, rfl⟩; exact (himg v hv).2.2.2.2)
      (by simp)
  let term (k' u' : Fin 16 → ℝ) (v : Vec16I) : ℝ :=
    (1 - Real.cos (2 * Real.pi * dot16R v k')) * (cvv * (dot16R v u') ^ 2 - cI * normSqR u')
  have hterm_eq : ∀ v ∈ L, term (applyAutR m k) (applyAutR m u) v = term k u (φ v) := by
    intro v hv
    have hi := himg v hv
    let v' := (applyM4T m v).divInt 4
    have h4 := divExactVec_spec hi.1
    have hdot_aut : ∀ x : Fin 16 → ℝ, dot16R v (applyAutR m x) = dot16R v' x := by
      intro x
      rw [← inner16R_of_vec_left, ← inner16R_applyAutTR_left]
      have htr : applyAutTR m (fun i => (v.get i : ℝ)) = fun i => (v'.get i : ℝ) := by
        funext i; rw [applyAutTR_of_vec]; dsimp only
        have hg : ((applyM4T m v).get i : ℝ) = 4 * (v'.get i : ℝ) := by
          have : applyM4T m v = Vec16I.smul 4 v' := h4.symm
          rw [this]; rcases i with ⟨iv, hiv⟩; interval_cases iv <;> simp [Vec16I.smul, Vec16I.get]
        rw [hg]; ring
      rw [htr, inner16R_of_vec_left]
    have hterm_neg : term k u (Vec16I.neg v') = term k u v' := by
      dsimp only [term]
      have hdn : ∀ x : Fin 16 → ℝ, dot16R (Vec16I.neg v') x = -dot16R v' x := fun x => by
        unfold dot16R Vec16I.neg Vec16I.smul; simp only [Int.cast_mul, Int.cast_neg, Int.cast_one]; ring
      rw [hdn k, hdn u]
      have harg : 2 * Real.pi * (-dot16R v' k) = -(2 * Real.pi * dot16R v' k) := by ring
      rw [harg, Real.cos_neg]; ring
    dsimp only [term]
    rw [hdot_aut k, hdot_aut u, normSqR_applyAutR hortho u]
    rcases hi.2.2.2.1 with hpos | hneg
    · rw [hpos]
    · rw [hneg]; exact hterm_neg.symm
  unfold shellBlochQuad
  change L.foldl (fun acc v => acc + term (applyAutR m k) (applyAutR m u) v) 0 =
    L.foldl (fun acc v => acc + term k u v) 0
  rw [foldl_add_congr L _ _ 0 hterm_eq]
  rw [foldl_add_map L φ (term k u) 0]
  exact foldl_add_perm hperm (term k u)

/-- Exact `Aut(BW₁₆)` invariance of the transcendental half-shell Bloch Hessian `blochHessianQuad`. -/
theorem blochHessianQuad_applyAutR {e : AutEntry} (he : checkAutEntry e = true)
    (k u : Fin 16 → ℝ) :
    let m := unpackM4 e.m4
    blochHessianQuad bw16R8Half bw16R12Half (applyAutR m k) (applyAutR m u) =
      blochHessianQuad bw16R8Half bw16R12Half k u := by
  have hsh := bw16_half2_canonical_shells_exact
  dsimp only
  unfold blochHessianQuad
  rw [shellBlochQuad_applyAutR he bw16R8Half 8 2160 hsh.1 bw16R8Half_exhaustive _ _ k u,
      shellBlochQuad_applyAutR he bw16R12Half 12 30720 hsh.2 bw16R12Half_exhaustive _ _ k u]

/-! ### 4. Pure-`Nat` SWAR Mod-8 & 5-Level Quotient Algebra (`ModSubLat`, `redLevel`, `shifts0..4`) -/

/-- The 5 nested sublattices of `ℤ¹⁶` (`B16`-coordinates):
    `H_M1 ⊃ 2 ℤ¹⁶ ⊃ 2 H_M1 ⊃ 4 ℤ¹⁶ ⊃ 4 H_M1 ⊃ 8 ℤ¹⁶`. -/
def ModSubLat (level : Nat) (x y : Vec16I) : Prop :=
  match level with
  | 0 => ∃ q : Vec16I, Vec16I.sub x y = mulVecHM1 q
  | 1 => ∃ q : Vec16I, Vec16I.sub x y = Vec16I.smul 2 q
  | 2 => ∃ q : Vec16I, Vec16I.sub x y = Vec16I.smul 2 (mulVecHM1 q)
  | 3 => ∃ q : Vec16I, Vec16I.sub x y = Vec16I.smul 4 q
  | _ => ∃ q : Vec16I, Vec16I.sub x y = Vec16I.smul 4 (mulVecHM1 q)

private theorem vec16I_sub_self (x : Vec16I) :
    Vec16I.sub x x = ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ := by
  cases x; unfold Vec16I.sub; simp

private theorem vec16I_sub_symm (x y : Vec16I) :
    Vec16I.sub y x = Vec16I.neg (Vec16I.sub x y) := by
  cases x; cases y; unfold Vec16I.sub Vec16I.neg Vec16I.smul; congr 1 <;> ring

private theorem vec16I_sub_trans (x y z : Vec16I) :
    Vec16I.sub x z = Vec16I.add (Vec16I.sub x y) (Vec16I.sub y z) := by
  cases x; cases y; cases z; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring

private def p3_1 : Nat := 8
private def p3_2 : Nat := 64
private def p3_3 : Nat := 512
private def p3_4 : Nat := 4096
private def p3_5 : Nat := 32768
private def p3_6 : Nat := 262144
private def p3_7 : Nat := 2097152
private def p3_8 : Nat := 16777216
private def p3_9 : Nat := 134217728
private def p3_10 : Nat := 1073741824
private def p3_11 : Nat := 8589934592
private def p3_12 : Nat := 68719476736
private def p3_13 : Nat := 549755813888
private def p3_14 : Nat := 4398046511104
private def p3_15 : Nat := 35184372088832

private def p10_1 : Nat := Nat.pow 2 10
private def p10_2 : Nat := Nat.pow 2 20
private def p10_3 : Nat := Nat.pow 2 30
private def p10_4 : Nat := Nat.pow 2 40
private def p10_5 : Nat := Nat.pow 2 50
private def p10_6 : Nat := Nat.pow 2 60
private def p10_7 : Nat := Nat.pow 2 70
private def p10_8 : Nat := Nat.pow 2 80
private def p10_9 : Nat := Nat.pow 2 90
private def p10_10 : Nat := Nat.pow 2 100
private def p10_11 : Nat := Nat.pow 2 110
private def p10_12 : Nat := Nat.pow 2 120
private def p10_13 : Nat := Nat.pow 2 130
private def p10_14 : Nat := Nat.pow 2 140
private def p10_15 : Nat := Nat.pow 2 150

private theorem packVec16Mod8_eq (v : Vec16I) :
    packVec16Mod8 v =
      let m (z : Int) : Nat := ((z % 8 + 8) % 8).toNat
      m v.c0 + m v.c1 * p3_1 + m v.c2 * p3_2 + m v.c3 * p3_3 +
      m v.c4 * p3_4 + m v.c5 * p3_5 + m v.c6 * p3_6 + m v.c7 * p3_7 +
      m v.c8 * p3_8 + m v.c9 * p3_9 + m v.c10 * p3_10 + m v.c11 * p3_11 +
      m v.c12 * p3_12 + m v.c13 * p3_13 + m v.c14 * p3_14 + m v.c15 * p3_15 := rfl

private theorem unpackVec16Mod8_eq (w : Nat) :
    unpackVec16Mod8 w =
      ⟨Int.ofNat (w % 8), Int.ofNat ((w / p3_1) % 8), Int.ofNat ((w / p3_2) % 8), Int.ofNat ((w / p3_3) % 8),
       Int.ofNat ((w / p3_4) % 8), Int.ofNat ((w / p3_5) % 8), Int.ofNat ((w / p3_6) % 8), Int.ofNat ((w / p3_7) % 8),
       Int.ofNat ((w / p3_8) % 8), Int.ofNat ((w / p3_9) % 8), Int.ofNat ((w / p3_10) % 8), Int.ofNat ((w / p3_11) % 8),
       Int.ofNat ((w / p3_12) % 8), Int.ofNat ((w / p3_13) % 8), Int.ofNat ((w / p3_14) % 8), Int.ofNat ((w / p3_15) % 8)⟩ := rfl

private theorem add48Mod8_eq (a b : Nat) :
    add48Mod8 a b =
      ((a % 8 + b % 8) % 8) +
      (((a / p3_1) % 8 + (b / p3_1) % 8) % 8) * p3_1 +
      (((a / p3_2) % 8 + (b / p3_2) % 8) % 8) * p3_2 +
      (((a / p3_3) % 8 + (b / p3_3) % 8) % 8) * p3_3 +
      (((a / p3_4) % 8 + (b / p3_4) % 8) % 8) * p3_4 +
      (((a / p3_5) % 8 + (b / p3_5) % 8) % 8) * p3_5 +
      (((a / p3_6) % 8 + (b / p3_6) % 8) % 8) * p3_6 +
      (((a / p3_7) % 8 + (b / p3_7) % 8) % 8) * p3_7 +
      (((a / p3_8) % 8 + (b / p3_8) % 8) % 8) * p3_8 +
      (((a / p3_9) % 8 + (b / p3_9) % 8) % 8) * p3_9 +
      (((a / p3_10) % 8 + (b / p3_10) % 8) % 8) * p3_10 +
      (((a / p3_11) % 8 + (b / p3_11) % 8) % 8) * p3_11 +
      (((a / p3_12) % 8 + (b / p3_12) % 8) % 8) * p3_12 +
      (((a / p3_13) % 8 + (b / p3_13) % 8) % 8) * p3_13 +
      (((a / p3_14) % 8 + (b / p3_14) % 8) % 8) * p3_14 +
      (((a / p3_15) % 8 + (b / p3_15) % 8) % 8) * p3_15 := rfl

private theorem unpackA8Row_eq (w : Nat) :
    unpackA8Row w =
      ⟨Int.ofNat (w % 1024), Int.ofNat ((w / p10_1) % 1024), Int.ofNat ((w / p10_2) % 1024), Int.ofNat ((w / p10_3) % 1024),
       Int.ofNat ((w / p10_4) % 1024), Int.ofNat ((w / p10_5) % 1024), Int.ofNat ((w / p10_6) % 1024), Int.ofNat ((w / p10_7) % 1024),
       Int.ofNat ((w / p10_8) % 1024), Int.ofNat ((w / p10_9) % 1024), Int.ofNat ((w / p10_10) % 1024), Int.ofNat ((w / p10_11) % 1024),
       Int.ofNat ((w / p10_12) % 1024), Int.ofNat ((w / p10_13) % 1024), Int.ofNat ((w / p10_14) % 1024), Int.ofNat (w / p10_15)⟩ := rfl

private theorem checkA8RowValid_eq (w : Nat) :
    checkA8RowValid w =
      (decide (w % 1024 < 8) && decide ((w / p10_1) % 1024 < 8) && decide ((w / p10_2) % 1024 < 8) && decide ((w / p10_3) % 1024 < 8) &&
       decide ((w / p10_4) % 1024 < 8) && decide ((w / p10_5) % 1024 < 8) && decide ((w / p10_6) % 1024 < 8) && decide ((w / p10_7) % 1024 < 8) &&
       decide ((w / p10_8) % 1024 < 8) && decide ((w / p10_9) % 1024 < 8) && decide ((w / p10_10) % 1024 < 8) && decide ((w / p10_11) % 1024 < 8) &&
       decide ((w / p10_12) % 1024 < 8) && decide ((w / p10_13) % 1024 < 8) && decide ((w / p10_14) % 1024 < 8) && decide (w / p10_15 < 8)) := rfl

private theorem mulVecA8Mod8_eq (v48 : Nat) (a8 : TVec16 Nat) :
    mulVecA8Mod8 v48 a8 =
      let s : Nat :=
        (v48 % 8) * a8.e0 + ((v48 / p3_1) % 8) * a8.e1 + ((v48 / p3_2) % 8) * a8.e2 + ((v48 / p3_3) % 8) * a8.e3 +
        ((v48 / p3_4) % 8) * a8.e4 + ((v48 / p3_5) % 8) * a8.e5 + ((v48 / p3_6) % 8) * a8.e6 + ((v48 / p3_7) % 8) * a8.e7 +
        ((v48 / p3_8) % 8) * a8.e8 + ((v48 / p3_9) % 8) * a8.e9 + ((v48 / p3_10) % 8) * a8.e10 + ((v48 / p3_11) % 8) * a8.e11 +
        ((v48 / p3_12) % 8) * a8.e12 + ((v48 / p3_13) % 8) * a8.e13 + ((v48 / p3_14) % 8) * a8.e14 + ((v48 / p3_15) % 8) * a8.e15
      (s % 8) + ((s / p10_1) % 8) * p3_1 + ((s / p10_2) % 8) * p3_2 + ((s / p10_3) % 8) * p3_3 +
      ((s / p10_4) % 8) * p3_4 + ((s / p10_5) % 8) * p3_5 + ((s / p10_6) % 8) * p3_6 + ((s / p10_7) % 8) * p3_7 +
      ((s / p10_8) % 8) * p3_8 + ((s / p10_9) % 8) * p3_9 + ((s / p10_10) % 8) * p3_10 + ((s / p10_11) % 8) * p3_11 +
      ((s / p10_12) % 8) * p3_12 + ((s / p10_13) % 8) * p3_13 + ((s / p10_14) % 8) * p3_14 + ((s / p10_15) % 8) * p3_15 := rfl

private theorem mulA8RowMod8_eq (rowA : Nat) (b : TVec16 Nat) :
    mulA8RowMod8 rowA b =
      let s : Nat :=
        (rowA % 1024) * b.e0 + ((rowA / p10_1) % 1024) * b.e1 + ((rowA / p10_2) % 1024) * b.e2 + ((rowA / p10_3) % 1024) * b.e3 +
        ((rowA / p10_4) % 1024) * b.e4 + ((rowA / p10_5) % 1024) * b.e5 + ((rowA / p10_6) % 1024) * b.e6 + ((rowA / p10_7) % 1024) * b.e7 +
        ((rowA / p10_8) % 1024) * b.e8 + ((rowA / p10_9) % 1024) * b.e9 + ((rowA / p10_10) % 1024) * b.e10 + ((rowA / p10_11) % 1024) * b.e11 +
        ((rowA / p10_12) % 1024) * b.e12 + ((rowA / p10_13) % 1024) * b.e13 + ((rowA / p10_14) % 1024) * b.e14 + (rowA / p10_15) * b.e15
      (s % 8) + ((s / p10_1) % 8) * p10_1 + ((s / p10_2) % 8) * p10_2 + ((s / p10_3) % 8) * p10_3 +
      ((s / p10_4) % 8) * p10_4 + ((s / p10_5) % 8) * p10_5 + ((s / p10_6) % 8) * p10_6 + ((s / p10_7) % 8) * p10_7 +
      ((s / p10_8) % 8) * p10_8 + ((s / p10_9) % 8) * p10_9 + ((s / p10_10) % 8) * p10_10 + ((s / p10_11) % 8) * p10_11 +
      ((s / p10_12) % 8) * p10_12 + ((s / p10_13) % 8) * p10_13 + ((s / p10_14) % 8) * p10_14 + ((s / p10_15) % 8) * p10_15 := rfl

private theorem redModHM1Scale_eq (v48 sc : Nat) :
    redModHM1Scale v48 sc =
      let x0 := v48 % 8; let x1 := (v48 / p3_1) % 8; let x2 := (v48 / p3_2) % 8; let x3 := (v48 / p3_3) % 8
      let x4 := (v48 / p3_4) % 8; let x5 := (v48 / p3_5) % 8; let x6 := (v48 / p3_6) % 8; let x7 := (v48 / p3_7) % 8
      let x8 := (v48 / p3_8) % 8; let x9 := (v48 / p3_9) % 8; let x10 := (v48 / p3_10) % 8; let x11 := (v48 / p3_11) % 8
      let x12 := (v48 / p3_12) % 8; let x13 := (v48 / p3_13) % 8; let x14 := (v48 / p3_14) % 8; let x15 := (v48 / p3_15) % 8
      let q15 := x15 / (1 * sc)
      let x7 := (x7 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
      let x11 := (x11 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
      let x13 := (x13 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
      let x14 := (x14 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
      let x15 := (x15 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
      let q14 := x14 / (2 * sc)
      let x14 := (x14 + 8 * q14 - (q14 * (2 * sc)) % 8) % 8
      let q13 := x13 / (2 * sc)
      let x13 := (x13 + 8 * q13 - (q13 * (2 * sc)) % 8) % 8
      let q12 := x12 / (1 * sc)
      let x4 := (x4 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
      let x8 := (x8 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
      let x12 := (x12 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
      let q11 := x11 / (2 * sc)
      let x11 := (x11 + 8 * q11 - (q11 * (2 * sc)) % 8) % 8
      let q10 := x10 / (1 * sc)
      let x2 := (x2 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
      let x8 := (x8 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
      let x10 := (x10 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
      let q9 := x9 / (1 * sc)
      let x1 := (x1 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
      let x8 := (x8 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
      let x9 := (x9 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
      let q8 := x8 / (2 * sc)
      let x8 := (x8 + 8 * q8 - (q8 * (2 * sc)) % 8) % 8
      let q7 := x7 / (2 * sc)
      let x7 := (x7 + 8 * q7 - (q7 * (2 * sc)) % 8) % 8
      let q6 := x6 / (1 * sc)
      let x2 := (x2 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
      let x4 := (x4 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
      let x6 := (x6 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
      let q5 := x5 / (1 * sc)
      let x1 := (x1 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
      let x4 := (x4 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
      let x5 := (x5 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
      let q4 := x4 / (2 * sc)
      let x4 := (x4 + 8 * q4 - (q4 * (2 * sc)) % 8) % 8
      let q3 := x3 / (1 * sc)
      let x1 := (x1 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
      let x2 := (x2 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
      let x3 := (x3 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
      let q2 := x2 / (2 * sc)
      let x2 := (x2 + 8 * q2 - (q2 * (2 * sc)) % 8) % 8
      let q1 := x1 / (2 * sc)
      let x1 := (x1 + 8 * q1 - (q1 * (2 * sc)) % 8) % 8
      let q0 := x0 / (1 * sc)
      let x0 := (x0 + 8 * q0 - (q0 * (1 * sc)) % 8) % 8
      x0 + x1 * p3_1 + x2 * p3_2 + x3 * p3_3 + x4 * p3_4 + x5 * p3_5 + x6 * p3_6 + x7 * p3_7 +
      x8 * p3_8 + x9 * p3_9 + x10 * p3_10 + x11 * p3_11 + x12 * p3_12 + x13 * p3_13 + x14 * p3_14 + x15 * p3_15 := rfl

private theorem redModMod48_eq (v48 m : Nat) :
    redModMod48 v48 m =
      ((v48 % 8) % m) + (((v48 / p3_1) % 8) % m) * p3_1 + (((v48 / p3_2) % 8) % m) * p3_2 + (((v48 / p3_3) % 8) % m) * p3_3 +
      (((v48 / p3_4) % 8) % m) * p3_4 + (((v48 / p3_5) % 8) % m) * p3_5 + (((v48 / p3_6) % 8) % m) * p3_6 + (((v48 / p3_7) % 8) % m) * p3_7 +
      (((v48 / p3_8) % 8) % m) * p3_8 + (((v48 / p3_9) % 8) % m) * p3_9 + (((v48 / p3_10) % 8) % m) * p3_10 + (((v48 / p3_11) % 8) % m) * p3_11 +
      (((v48 / p3_12) % 8) % m) * p3_12 + (((v48 / p3_13) % 8) % m) * p3_13 + (((v48 / p3_14) % 8) % m) * p3_14 + (((v48 / p3_15) % 8) % m) * p3_15 := rfl

private theorem modSubLat_refl (level : Nat) (x : Vec16I) : ModSubLat level x x := by
  have hz : mulVecHM1 ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ =
      ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩ := by decide +kernel
  unfold ModSubLat
  match level with
  | 0 => exact ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by rw [vec16I_sub_self, hz]⟩
  | 1 => exact ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by rw [vec16I_sub_self]; rfl⟩
  | 2 => exact ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by rw [vec16I_sub_self, hz]; rfl⟩
  | 3 => exact ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by rw [vec16I_sub_self]; rfl⟩
  | _ + 4 => exact ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by rw [vec16I_sub_self, hz]; rfl⟩

private theorem modSubLat_symm {level : Nat} {x y : Vec16I} (h : ModSubLat level x y) :
    ModSubLat level y x := by
  unfold ModSubLat at h ⊢
  match level with
  | 0 =>
    rcases h with ⟨q, hq⟩
    refine ⟨Vec16I.neg q, ?_⟩
    rw [vec16I_sub_symm, hq]; unfold mulVecHM1 Vec16I.neg; rw [mulRowMat16_smul]
  | 1 =>
    rcases h with ⟨q, hq⟩
    refine ⟨Vec16I.neg q, ?_⟩
    rw [vec16I_sub_symm, hq]; cases q; unfold Vec16I.neg Vec16I.smul; congr 1 <;> ring
  | 2 =>
    rcases h with ⟨q, hq⟩
    refine ⟨Vec16I.neg q, ?_⟩
    rw [vec16I_sub_symm, hq]; unfold mulVecHM1 Vec16I.neg; rw [mulRowMat16_smul, vec16I_smul_mul, vec16I_smul_mul]; rfl
  | 3 =>
    rcases h with ⟨q, hq⟩
    refine ⟨Vec16I.neg q, ?_⟩
    rw [vec16I_sub_symm, hq]; cases q; unfold Vec16I.neg Vec16I.smul; congr 1 <;> ring
  | _ + 4 =>
    rcases h with ⟨q, hq⟩
    refine ⟨Vec16I.neg q, ?_⟩
    rw [vec16I_sub_symm, hq]; unfold mulVecHM1 Vec16I.neg; rw [mulRowMat16_smul, vec16I_smul_mul, vec16I_smul_mul]; rfl

private theorem modSubLat_trans {level : Nat} {x y z : Vec16I}
    (h1 : ModSubLat level x y) (h2 : ModSubLat level y z) : ModSubLat level x z := by
  unfold ModSubLat at h1 h2 ⊢
  match level with
  | 0 =>
    rcases h1 with ⟨q1, hq1⟩; rcases h2 with ⟨q2, hq2⟩
    refine ⟨Vec16I.add q1 q2, ?_⟩
    rw [vec16I_sub_trans x y z, hq1, hq2]; unfold mulVecHM1; rw [mulRowMat16_add]
  | 1 =>
    rcases h1 with ⟨q1, hq1⟩; rcases h2 with ⟨q2, hq2⟩
    refine ⟨Vec16I.add q1 q2, ?_⟩
    rw [vec16I_sub_trans x y z, hq1, hq2, vec16I_smul_add_right]
  | 2 =>
    rcases h1 with ⟨q1, hq1⟩; rcases h2 with ⟨q2, hq2⟩
    refine ⟨Vec16I.add q1 q2, ?_⟩
    rw [vec16I_sub_trans x y z, hq1, hq2]; unfold mulVecHM1
    rw [mulRowMat16_add, vec16I_smul_add_right]
  | 3 =>
    rcases h1 with ⟨q1, hq1⟩; rcases h2 with ⟨q2, hq2⟩
    refine ⟨Vec16I.add q1 q2, ?_⟩
    rw [vec16I_sub_trans x y z, hq1, hq2, vec16I_smul_add_right]
  | _ + 4 =>
    rcases h1 with ⟨q1, hq1⟩; rcases h2 with ⟨q2, hq2⟩
    refine ⟨Vec16I.add q1 q2, ?_⟩
    rw [vec16I_sub_trans x y z, hq1, hq2]; unfold mulVecHM1
    rw [mulRowMat16_add, vec16I_smul_add_right]

private theorem modSubLat_of_mod8 (level : Nat) {x y : Vec16I}
    (h8 : ∃ t : Vec16I, Vec16I.sub x y = Vec16I.smul 8 t) : ModSubLat level x y := by
  rcases h8 with ⟨t, ht⟩
  unfold ModSubLat
  match level with
  | 0 =>
    refine ⟨Vec16I.smul 4 (mulVecHM1Inv2 t), ?_⟩
    unfold mulVecHM1; rw [mulRowMat16_smul, show mulRowMat16 (mulVecHM1Inv2 t) HM1Rows =
      mulVecHM1 (mulVecHM1Inv2 t) from rfl, mulVecHM1_mulVecHM1Inv2, vec16I_smul_mul, ht]
    rfl
  | 1 =>
    refine ⟨Vec16I.smul 4 t, ?_⟩; rw [vec16I_smul_mul, ht]; rfl
  | 2 =>
    refine ⟨Vec16I.smul 2 (mulVecHM1Inv2 t), ?_⟩
    unfold mulVecHM1; rw [mulRowMat16_smul, show mulRowMat16 (mulVecHM1Inv2 t) HM1Rows =
      mulVecHM1 (mulVecHM1Inv2 t) from rfl, mulVecHM1_mulVecHM1Inv2, vec16I_smul_mul,
      vec16I_smul_mul, ht]
    rfl
  | 3 =>
    refine ⟨Vec16I.smul 2 t, ?_⟩; rw [vec16I_smul_mul, ht]; rfl
  | _ + 4 =>
    refine ⟨mulVecHM1Inv2 t, ?_⟩
    rw [mulVecHM1_mulVecHM1Inv2, vec16I_smul_mul, ht]; rfl

private theorem mod8_of_coord_mod8 {x y : Vec16I}
    (h : ∀ i : Fin 16, (x.get i - y.get i) % 8 = 0) :
    ∃ t : Vec16I, Vec16I.sub x y = Vec16I.smul 8 t :=
  ⟨(Vec16I.sub x y).divInt 8, (divExactVec_spec (divExactVec_sub_of_coord h)).symm⟩

private def packBase8 (f : Fin 16 → Nat) : Nat :=
  f 0 + f 1 * p3_1 + f 2 * p3_2 + f 3 * p3_3 +
  f 4 * p3_4 + f 5 * p3_5 + f 6 * p3_6 + f 7 * p3_7 +
  f 8 * p3_8 + f 9 * p3_9 + f 10 * p3_10 + f 11 * p3_11 +
  f 12 * p3_12 + f 13 * p3_13 + f 14 * p3_14 + f 15 * p3_15

private theorem p3_pow_eq :
    p3_1 = 8 ^ 1 ∧ p3_2 = 8 ^ 2 ∧ p3_3 = 8 ^ 3 ∧ p3_4 = 8 ^ 4 ∧
    p3_5 = 8 ^ 5 ∧ p3_6 = 8 ^ 6 ∧ p3_7 = 8 ^ 7 ∧ p3_8 = 8 ^ 8 ∧
    p3_9 = 8 ^ 9 ∧ p3_10 = 8 ^ 10 ∧ p3_11 = 8 ^ 11 ∧ p3_12 = 8 ^ 12 ∧
    p3_13 = 8 ^ 13 ∧ p3_14 = 8 ^ 14 ∧ p3_15 = 8 ^ 15 := by decide +kernel

private theorem packBase8_lane (f : Fin 16 → Nat) (hf : ∀ i, f i < 8) (j : Fin 16) :
    (packBase8 f / 8 ^ j.val) % 8 = f j := by
  have hrec : ∀ (n : Nat) (g : Nat → Nat), (∀ k, k < n → g k < 8) →
      ∀ j, j < n →
        (((List.range n).foldl (fun acc k => acc + g k * 8 ^ k) 0) / 8 ^ j) % 8 = g j := by
    intro n
    induction n with
    | zero => intro _ _ j hj; omega
    | succ m ih =>
      intro g hg j hj
      have hfold : (List.range (m + 1)).foldl (fun acc k => acc + g k * 8 ^ k) 0 =
          (List.range m).foldl (fun acc k => acc + g k * 8 ^ k) 0 + g m * 8 ^ m := by
        rw [List.range_succ, List.foldl_append]; simp
      rw [hfold]
      have hlt : (List.range m).foldl (fun acc k => acc + g k * 8 ^ k) 0 < 8 ^ m := by
        clear ih hj hfold
        induction m with
        | zero => simp
        | succ r ihr =>
          rw [List.range_succ, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
          have h1 := ihr (fun k hk => hg k (by omega))
          have h2 := hg r (by omega)
          have h3 : 8 ^ (r + 1) = 8 ^ r * 8 := Nat.pow_succ ..
          nlinarith
      by_cases hjm : j = m
      · subst hjm
        rw [Nat.add_mul_div_right _ _ (by positivity : 0 < 8 ^ j),
            Nat.div_eq_of_lt hlt, Nat.zero_add, Nat.mod_eq_of_lt (hg j (by omega))]
      · have hjm' : j < m := by omega
        have hpow : 8 ^ m = 8 ^ (m - j) * 8 ^ j := by
          rw [← Nat.pow_add, Nat.sub_add_cancel (by omega)]
        have hmul8 : 8 ∣ 8 ^ (m - j) := by
          have : m - j = (m - j - 1) + 1 := by omega
          rw [this, Nat.pow_succ]; exact Nat.dvd_mul_left 8 _
        rw [hpow, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (by positivity : 0 < 8 ^ j)]
        rcases hmul8 with ⟨q, hq⟩
        rw [hq, show g m * (8 * q) = (g m * q) * 8 by ring, Nat.add_mul_mod_self_right]
        exact ih g (fun k hk => hg k (by omega)) j hjm'
  let g (k : Nat) : Nat := if h : k < 16 then f ⟨k, h⟩ else 0
  have hg : ∀ k (hk : k < 16), g k = f ⟨k, hk⟩ := fun k hk => by dsimp only [g]; simp only [hk, dite_true]
  have h16 := hrec 16 g (fun k hk => by rw [hg k hk]; exact hf ⟨k, hk⟩) j.val j.isLt
  rw [hg j.val j.isLt] at h16
  have hp := p3_pow_eq
  have heq : (List.range 16).foldl (fun acc k => acc + g k * 8 ^ k) 0 = packBase8 f := by
    have hr : List.range 16 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] := rfl
    rw [hr,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_nil, Nat.pow_zero, Nat.mul_one, Nat.zero_add]
    rw [show g 0 = f 0 from rfl, show g 1 = f 1 from rfl, show g 2 = f 2 from rfl, show g 3 = f 3 from rfl,
        show g 4 = f 4 from rfl, show g 5 = f 5 from rfl, show g 6 = f 6 from rfl, show g 7 = f 7 from rfl,
        show g 8 = f 8 from rfl, show g 9 = f 9 from rfl, show g 10 = f 10 from rfl, show g 11 = f 11 from rfl,
        show g 12 = f 12 from rfl, show g 13 = f 13 from rfl, show g 14 = f 14 from rfl, show g 15 = f 15 from rfl]
    unfold packBase8
    rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
  rwa [heq] at h16

private theorem unpackVec16Mod8_packBase8
    (a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 : Nat)
    (h0 : a0 < 8) (h1 : a1 < 8) (h2 : a2 < 8) (h3 : a3 < 8)
    (h4 : a4 < 8) (h5 : a5 < 8) (h6 : a6 < 8) (h7 : a7 < 8)
    (h8 : a8 < 8) (h9 : a9 < 8) (h10 : a10 < 8) (h11 : a11 < 8)
    (h12 : a12 < 8) (h13 : a13 < 8) (h14 : a14 < 8) (h15 : a15 < 8) :
    unpackVec16Mod8 (a0 + a1 * p3_1 + a2 * p3_2 + a3 * p3_3 + a4 * p3_4 + a5 * p3_5 + a6 * p3_6 + a7 * p3_7 +
      a8 * p3_8 + a9 * p3_9 + a10 * p3_10 + a11 * p3_11 + a12 * p3_12 + a13 * p3_13 + a14 * p3_14 + a15 * p3_15) =
      ⟨Int.ofNat a0, Int.ofNat a1, Int.ofNat a2, Int.ofNat a3, Int.ofNat a4, Int.ofNat a5, Int.ofNat a6, Int.ofNat a7,
       Int.ofNat a8, Int.ofNat a9, Int.ofNat a10, Int.ofNat a11, Int.ofNat a12, Int.ofNat a13, Int.ofNat a14, Int.ofNat a15⟩ := by
  let f : Fin 16 → Nat := fun j =>
    match j.val with
    | 0 => a0 | 1 => a1 | 2 => a2 | 3 => a3 | 4 => a4 | 5 => a5 | 6 => a6 | 7 => a7
    | 8 => a8 | 9 => a9 | 10 => a10 | 11 => a11 | 12 => a12 | 13 => a13 | 14 => a14 | _ => a15
  have hf : ∀ j : Fin 16, f j < 8 := fun j => by
    rcases j with ⟨jv, hjv⟩; interval_cases jv <;> assumption
  have hl := packBase8_lane f hf
  have hp := p3_pow_eq
  have e0 : packBase8 f % 8 = a0 := by
    have h : (packBase8 f / 8 ^ 0) % 8 = a0 := hl 0
    rw [Nat.pow_zero, Nat.div_one] at h
    exact h
  have e1 : (packBase8 f / p3_1) % 8 = a1 := by rw [hp.1]; exact hl 1
  have e2 : (packBase8 f / p3_2) % 8 = a2 := by rw [hp.2.1]; exact hl 2
  have e3 : (packBase8 f / p3_3) % 8 = a3 := by rw [hp.2.2.1]; exact hl 3
  have e4 : (packBase8 f / p3_4) % 8 = a4 := by rw [hp.2.2.2.1]; exact hl 4
  have e5 : (packBase8 f / p3_5) % 8 = a5 := by rw [hp.2.2.2.2.1]; exact hl 5
  have e6 : (packBase8 f / p3_6) % 8 = a6 := by rw [hp.2.2.2.2.2.1]; exact hl 6
  have e7 : (packBase8 f / p3_7) % 8 = a7 := by rw [hp.2.2.2.2.2.2.1]; exact hl 7
  have e8 : (packBase8 f / p3_8) % 8 = a8 := by rw [hp.2.2.2.2.2.2.2.1]; exact hl 8
  have e9 : (packBase8 f / p3_9) % 8 = a9 := by rw [hp.2.2.2.2.2.2.2.2.1]; exact hl 9
  have e10 : (packBase8 f / p3_10) % 8 = a10 := by rw [hp.2.2.2.2.2.2.2.2.2.1]; exact hl 10
  have e11 : (packBase8 f / p3_11) % 8 = a11 := by rw [hp.2.2.2.2.2.2.2.2.2.2.1]; exact hl 11
  have e12 : (packBase8 f / p3_12) % 8 = a12 := by rw [hp.2.2.2.2.2.2.2.2.2.2.2.1]; exact hl 12
  have e13 : (packBase8 f / p3_13) % 8 = a13 := by rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hl 13
  have e14 : (packBase8 f / p3_14) % 8 = a14 := by rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1]; exact hl 14
  have e15 : (packBase8 f / p3_15) % 8 = a15 := by rw [hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]; exact hl 15
  have hfeq : packBase8 f = a0 + a1 * p3_1 + a2 * p3_2 + a3 * p3_3 + a4 * p3_4 + a5 * p3_5 + a6 * p3_6 + a7 * p3_7 +
      a8 * p3_8 + a9 * p3_9 + a10 * p3_10 + a11 * p3_11 + a12 * p3_12 + a13 * p3_13 + a14 * p3_14 + a15 * p3_15 := by
    unfold packBase8
    rw [show f 0 = a0 from rfl, show f 1 = a1 from rfl, show f 2 = a2 from rfl, show f 3 = a3 from rfl,
        show f 4 = a4 from rfl, show f 5 = a5 from rfl, show f 6 = a6 from rfl, show f 7 = a7 from rfl,
        show f 8 = a8 from rfl, show f 9 = a9 from rfl, show f 10 = a10 from rfl, show f 11 = a11 from rfl,
        show f 12 = a12 from rfl, show f 13 = a13 from rfl, show f 14 = a14 from rfl, show f 15 = a15 from rfl]
  rw [← hfeq, unpackVec16Mod8_eq, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]

private theorem unpackVec16Mod8_packVec16Mod8 (x : Vec16I) :
    unpackVec16Mod8 (packVec16Mod8 x) =
      let m (z : Int) : Int := Int.ofNat ((z % 8 + 8) % 8).toNat
      ⟨m x.c0, m x.c1, m x.c2, m x.c3, m x.c4, m x.c5, m x.c6, m x.c7,
       m x.c8, m x.c9, m x.c10, m x.c11, m x.c12, m x.c13, m x.c14, m x.c15⟩ := by
  have hm : ∀ z : Int, ((z % 8 + 8) % 8).toNat < 8 := fun z => by omega
  rw [packVec16Mod8_eq]
  exact unpackVec16Mod8_packBase8 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (hm x.c0) (hm x.c1) (hm x.c2) (hm x.c3) (hm x.c4) (hm x.c5) (hm x.c6) (hm x.c7)
    (hm x.c8) (hm x.c9) (hm x.c10) (hm x.c11) (hm x.c12) (hm x.c13) (hm x.c14) (hm x.c15)

private theorem vec16I_mod8_of_pack_eq {x y : Vec16I}
    (h : packVec16Mod8 x = packVec16Mod8 y) :
    ∃ t : Vec16I, Vec16I.sub x y = Vec16I.smul 8 t := by
  have hu : unpackVec16Mod8 (packVec16Mod8 x) = unpackVec16Mod8 (packVec16Mod8 y) :=
    congrArg unpackVec16Mod8 h
  rw [unpackVec16Mod8_packVec16Mod8, unpackVec16Mod8_packVec16Mod8] at hu
  apply mod8_of_coord_mod8
  intro i
  have hi : (unpackVec16Mod8 (packVec16Mod8 x)).get i = (unpackVec16Mod8 (packVec16Mod8 y)).get i := by
    rw [h]
  rw [unpackVec16Mod8_packVec16Mod8, unpackVec16Mod8_packVec16Mod8] at hi
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> (
    simp only [Vec16I.get, Int.ofNat_eq_natCast] at hi ⊢
    omega)

private theorem unpackVec16Mod8_pack_mod8 (x : Vec16I) :
    ∃ t : Vec16I, Vec16I.sub x (unpackVec16Mod8 (packVec16Mod8 x)) = Vec16I.smul 8 t := by
  apply mod8_of_coord_mod8
  intro i
  rw [unpackVec16Mod8_packVec16Mod8]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> (simp only [Vec16I.get, Int.ofNat_eq_natCast]; omega)

private theorem add48Mod8_spec (a b : Nat) :
    ∃ t : Vec16I,
      Vec16I.sub (Vec16I.add (unpackVec16Mod8 a) (unpackVec16Mod8 b))
        (unpackVec16Mod8 (add48Mod8 a b)) = Vec16I.smul 8 t := by
  have hadd : unpackVec16Mod8 (add48Mod8 a b) =
      ⟨Int.ofNat ((a % 8 + b % 8) % 8), Int.ofNat (((a / p3_1) % 8 + (b / p3_1) % 8) % 8),
       Int.ofNat (((a / p3_2) % 8 + (b / p3_2) % 8) % 8), Int.ofNat (((a / p3_3) % 8 + (b / p3_3) % 8) % 8),
       Int.ofNat (((a / p3_4) % 8 + (b / p3_4) % 8) % 8), Int.ofNat (((a / p3_5) % 8 + (b / p3_5) % 8) % 8),
       Int.ofNat (((a / p3_6) % 8 + (b / p3_6) % 8) % 8), Int.ofNat (((a / p3_7) % 8 + (b / p3_7) % 8) % 8),
       Int.ofNat (((a / p3_8) % 8 + (b / p3_8) % 8) % 8), Int.ofNat (((a / p3_9) % 8 + (b / p3_9) % 8) % 8),
       Int.ofNat (((a / p3_10) % 8 + (b / p3_10) % 8) % 8), Int.ofNat (((a / p3_11) % 8 + (b / p3_11) % 8) % 8),
       Int.ofNat (((a / p3_12) % 8 + (b / p3_12) % 8) % 8), Int.ofNat (((a / p3_13) % 8 + (b / p3_13) % 8) % 8),
       Int.ofNat (((a / p3_14) % 8 + (b / p3_14) % 8) % 8), Int.ofNat (((a / p3_15) % 8 + (b / p3_15) % 8) % 8)⟩ := by
    rw [add48Mod8_eq]
    exact unpackVec16Mod8_packBase8 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
  apply mod8_of_coord_mod8
  intro i
  rw [hadd, unpackVec16Mod8_eq, unpackVec16Mod8_eq]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv <;> (simp only [Vec16I.add, Vec16I.get, Int.ofNat_eq_natCast]; omega)

private theorem p10_pow_eq :
    p10_1 = 1024 ∧ p10_2 = 1024 ^ 2 ∧ p10_3 = 1024 ^ 3 ∧ p10_4 = 1024 ^ 4 ∧
    p10_5 = 1024 ^ 5 ∧ p10_6 = 1024 ^ 6 ∧ p10_7 = 1024 ^ 7 ∧ p10_8 = 1024 ^ 8 ∧
    p10_9 = 1024 ^ 9 ∧ p10_10 = 1024 ^ 10 ∧ p10_11 = 1024 ^ 11 ∧ p10_12 = 1024 ^ 12 ∧
    p10_13 = 1024 ^ 13 ∧ p10_14 = 1024 ^ 14 ∧ p10_15 = 1024 ^ 15 := by decide +kernel

private theorem div_mod_expand_base10 (w : Nat) : ∀ n : Nat,
    w = (List.range n).foldl (fun acc k => acc + ((w / 1024 ^ k) % 1024) * 1024 ^ k) 0 +
        (w / 1024 ^ n) * 1024 ^ n
  | 0 => by simp
  | m + 1 => by
    have ih := div_mod_expand_base10 w m
    rw [List.range_succ, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
    have hstep : w / 1024 ^ m = (w / 1024 ^ m) % 1024 + (w / 1024 ^ (m + 1)) * 1024 := by
      have h1 := Nat.div_add_mod (w / 1024 ^ m) 1024
      rw [Nat.div_div_eq_div_mul, ← Nat.pow_succ, Nat.mul_comm, Nat.add_comm] at h1
      exact h1.symm
    have hmul : (w / 1024 ^ m) * 1024 ^ m =
        ((w / 1024 ^ m) % 1024) * 1024 ^ m + (w / 1024 ^ (m + 1)) * 1024 ^ (m + 1) := by
      conv_lhs => rw [hstep]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm 1024 (1024 ^ m), ← Nat.pow_succ]
    conv_lhs => rw [ih, hmul]
    exact (Nat.add_assoc _ _ _).symm

private theorem unpackA8_eq_lane10 {w : Nat} (_hw : checkA8RowValid w = true) :
    w = (w % 1024) + ((w / p10_1) % 1024) * p10_1 + ((w / p10_2) % 1024) * p10_2 +
        ((w / p10_3) % 1024) * p10_3 + ((w / p10_4) % 1024) * p10_4 + ((w / p10_5) % 1024) * p10_5 +
        ((w / p10_6) % 1024) * p10_6 + ((w / p10_7) % 1024) * p10_7 + ((w / p10_8) % 1024) * p10_8 +
        ((w / p10_9) % 1024) * p10_9 + ((w / p10_10) % 1024) * p10_10 + ((w / p10_11) % 1024) * p10_11 +
        ((w / p10_12) % 1024) * p10_12 + ((w / p10_13) % 1024) * p10_13 +
        ((w / p10_14) % 1024) * p10_14 + (w / p10_15) * p10_15 := by
  have hp := p10_pow_eq
  rcases hp with ⟨e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15⟩
  rw [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]
  have h15 := div_mod_expand_base10 w 15
  have hr : List.range 15 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14] := rfl
  rw [hr,
    List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
    List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
    List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
    List.foldl_nil, Nat.pow_zero, Nat.div_one, Nat.mul_one, Nat.pow_one, Nat.zero_add] at h15
  exact h15

private def packBase10 (f : Fin 16 → Nat) : Nat :=
  f 0 + f 1 * 1024 + f 2 * 1024 ^ 2 + f 3 * 1024 ^ 3 +
  f 4 * 1024 ^ 4 + f 5 * 1024 ^ 5 + f 6 * 1024 ^ 6 + f 7 * 1024 ^ 7 +
  f 8 * 1024 ^ 8 + f 9 * 1024 ^ 9 + f 10 * 1024 ^ 10 + f 11 * 1024 ^ 11 +
  f 12 * 1024 ^ 12 + f 13 * 1024 ^ 13 + f 14 * 1024 ^ 14 + f 15 * 1024 ^ 15

private theorem packBase10_add (f g : Fin 16 → Nat) :
    packBase10 f + packBase10 g = packBase10 (fun c => f c + g c) := by
  unfold packBase10
  have h : ∀ B : Nat,
      (f 0 + f 1 * B + f 2 * B ^ 2 + f 3 * B ^ 3 + f 4 * B ^ 4 + f 5 * B ^ 5 + f 6 * B ^ 6 + f 7 * B ^ 7 +
       f 8 * B ^ 8 + f 9 * B ^ 9 + f 10 * B ^ 10 + f 11 * B ^ 11 + f 12 * B ^ 12 + f 13 * B ^ 13 +
       f 14 * B ^ 14 + f 15 * B ^ 15) +
      (g 0 + g 1 * B + g 2 * B ^ 2 + g 3 * B ^ 3 + g 4 * B ^ 4 + g 5 * B ^ 5 + g 6 * B ^ 6 + g 7 * B ^ 7 +
       g 8 * B ^ 8 + g 9 * B ^ 9 + g 10 * B ^ 10 + g 11 * B ^ 11 + g 12 * B ^ 12 + g 13 * B ^ 13 +
       g 14 * B ^ 14 + g 15 * B ^ 15) =
      (f 0 + g 0) + (f 1 + g 1) * B + (f 2 + g 2) * B ^ 2 + (f 3 + g 3) * B ^ 3 +
      (f 4 + g 4) * B ^ 4 + (f 5 + g 5) * B ^ 5 + (f 6 + g 6) * B ^ 6 + (f 7 + g 7) * B ^ 7 +
      (f 8 + g 8) * B ^ 8 + (f 9 + g 9) * B ^ 9 + (f 10 + g 10) * B ^ 10 + (f 11 + g 11) * B ^ 11 +
      (f 12 + g 12) * B ^ 12 + (f 13 + g 13) * B ^ 13 + (f 14 + g 14) * B ^ 14 + (f 15 + g 15) * B ^ 15 :=
    fun B => by ring
  exact h 1024

private theorem packBase10_mul (k : Nat) (f : Fin 16 → Nat) :
    k * packBase10 f = packBase10 (fun c => k * f c) := by
  unfold packBase10
  have h : ∀ B : Nat,
      k * (f 0 + f 1 * B + f 2 * B ^ 2 + f 3 * B ^ 3 + f 4 * B ^ 4 + f 5 * B ^ 5 + f 6 * B ^ 6 + f 7 * B ^ 7 +
           f 8 * B ^ 8 + f 9 * B ^ 9 + f 10 * B ^ 10 + f 11 * B ^ 11 + f 12 * B ^ 12 + f 13 * B ^ 13 +
           f 14 * B ^ 14 + f 15 * B ^ 15) =
      (k * f 0) + (k * f 1) * B + (k * f 2) * B ^ 2 + (k * f 3) * B ^ 3 +
      (k * f 4) * B ^ 4 + (k * f 5) * B ^ 5 + (k * f 6) * B ^ 6 + (k * f 7) * B ^ 7 +
      (k * f 8) * B ^ 8 + (k * f 9) * B ^ 9 + (k * f 10) * B ^ 10 + (k * f 11) * B ^ 11 +
      (k * f 12) * B ^ 12 + (k * f 13) * B ^ 13 + (k * f 14) * B ^ 14 + (k * f 15) * B ^ 15 :=
    fun B => by ring
  exact h 1024

private theorem packBase10_lane (f : Fin 16 → Nat) (hf : ∀ i, f i < 1024) (j : Fin 16) :
    (packBase10 f / 1024 ^ j.val) % 1024 = f j := by
  have hrec : ∀ (n : Nat) (g : Nat → Nat), (∀ k, k < n → g k < 1024) →
      ∀ j, j < n →
        (((List.range n).foldl (fun acc k => acc + g k * 1024 ^ k) 0) / 1024 ^ j) % 1024 = g j := by
    intro n
    induction n with
    | zero => intro _ _ j hj; omega
    | succ m ih =>
      intro g hg j hj
      have hfold : (List.range (m + 1)).foldl (fun acc k => acc + g k * 1024 ^ k) 0 =
          (List.range m).foldl (fun acc k => acc + g k * 1024 ^ k) 0 + g m * 1024 ^ m := by
        rw [List.range_succ, List.foldl_append]; simp
      rw [hfold]
      have hlt : (List.range m).foldl (fun acc k => acc + g k * 1024 ^ k) 0 < 1024 ^ m := by
        clear ih hj hfold
        induction m with
        | zero => simp
        | succ r ihr =>
          rw [List.range_succ, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
          have h1 := ihr (fun k hk => hg k (by omega))
          have h2 := hg r (by omega)
          have h3 : 1024 ^ (r + 1) = 1024 ^ r * 1024 := Nat.pow_succ ..
          nlinarith
      by_cases hjm : j = m
      · subst hjm
        rw [Nat.add_mul_div_right _ _ (by positivity : 0 < 1024 ^ j),
            Nat.div_eq_of_lt hlt, Nat.zero_add, Nat.mod_eq_of_lt (hg j (by omega))]
      · have hjm' : j < m := by omega
        have hpow : 1024 ^ m = 1024 ^ (m - j) * 1024 ^ j := by
          rw [← Nat.pow_add, Nat.sub_add_cancel (by omega)]
        have hmul1024 : 1024 ∣ 1024 ^ (m - j) := by
          have : m - j = (m - j - 1) + 1 := by omega
          rw [this, Nat.pow_succ]; exact Nat.dvd_mul_left 1024 _
        rw [hpow, ← Nat.mul_assoc, Nat.add_mul_div_right _ _ (by positivity : 0 < 1024 ^ j)]
        rcases hmul1024 with ⟨q, hq⟩
        rw [hq, show g m * (1024 * q) = (g m * q) * 1024 by ring, Nat.add_mul_mod_self_right]
        exact ih g (fun k hk => hg k (by omega)) j hjm'
  let g (k : Nat) : Nat := if h : k < 16 then f ⟨k, h⟩ else 0
  have hg : ∀ k (hk : k < 16), g k = f ⟨k, hk⟩ := fun k hk => by dsimp only [g]; simp only [hk, dite_true]
  have h16 := hrec 16 g (fun k hk => by rw [hg k hk]; exact hf ⟨k, hk⟩) j.val j.isLt
  rw [hg j.val j.isLt] at h16
  have heq : (List.range 16).foldl (fun acc k => acc + g k * 1024 ^ k) 0 = packBase10 f := by
    have hr : List.range 16 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] := rfl
    rw [hr,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_nil, Nat.pow_zero, Nat.mul_one, Nat.pow_one, Nat.zero_add]
    rw [show g 0 = f 0 from rfl, show g 1 = f 1 from rfl, show g 2 = f 2 from rfl, show g 3 = f 3 from rfl,
        show g 4 = f 4 from rfl, show g 5 = f 5 from rfl, show g 6 = f 6 from rfl, show g 7 = f 7 from rfl,
        show g 8 = f 8 from rfl, show g 9 = f 9 from rfl, show g 10 = f 10 from rfl, show g 11 = f 11 from rfl,
        show g 12 = f 12 from rfl, show g 13 = f 13 from rfl, show g 14 = f 14 from rfl, show g 15 = f 15 from rfl]
    rfl
  rwa [heq] at h16

private theorem packBase10_lane_nat (f : Fin 16 → Nat) (hf : ∀ i, f i < 1024) (k : Nat) (hk : k < 16) :
    (packBase10 f / 1024 ^ k) % 1024 = f ⟨k, hk⟩ :=
  packBase10_lane f hf ⟨k, hk⟩

private theorem packBase10_top (f : Fin 16 → Nat) (hf : ∀ i, f i < 1024) :
    packBase10 f / 1024 ^ 15 = f 15 := by
  have hlt : ∀ (n : Nat) (g : Nat → Nat), (∀ k, k < n → g k < 1024) →
      (List.range n).foldl (fun acc k => acc + g k * 1024 ^ k) 0 < 1024 ^ n := by
    intro n
    induction n with
    | zero => intro _ _; simp
    | succ r ihr =>
      intro g hg
      rw [List.range_succ, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
      have h1 := ihr g (fun k hk => hg k (by omega))
      have h2 := hg r (by omega)
      have h3 : 1024 ^ (r + 1) = 1024 ^ r * 1024 := Nat.pow_succ ..
      nlinarith
  let g (k : Nat) : Nat := if h : k < 16 then f ⟨k, h⟩ else 0
  have hg : ∀ k (hk : k < 16), g k = f ⟨k, hk⟩ := fun k hk => by dsimp only [g]; simp only [hk, dite_true]
  have h15 := hlt 15 g (fun k hk => by rw [hg k (by omega)]; exact hf ⟨k, by omega⟩)
  have heq : (List.range 15).foldl (fun acc k => acc + g k * 1024 ^ k) 0 =
      f 0 + f 1 * 1024 + f 2 * 1024 ^ 2 + f 3 * 1024 ^ 3 +
      f 4 * 1024 ^ 4 + f 5 * 1024 ^ 5 + f 6 * 1024 ^ 6 + f 7 * 1024 ^ 7 +
      f 8 * 1024 ^ 8 + f 9 * 1024 ^ 9 + f 10 * 1024 ^ 10 + f 11 * 1024 ^ 11 +
      f 12 * 1024 ^ 12 + f 13 * 1024 ^ 13 + f 14 * 1024 ^ 14 := by
    have hr : List.range 15 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14] := rfl
    rw [hr,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons, List.foldl_cons,
      List.foldl_nil, Nat.pow_zero, Nat.mul_one, Nat.pow_one, Nat.zero_add]
    rw [show g 0 = f 0 from rfl, show g 1 = f 1 from rfl, show g 2 = f 2 from rfl, show g 3 = f 3 from rfl,
        show g 4 = f 4 from rfl, show g 5 = f 5 from rfl, show g 6 = f 6 from rfl, show g 7 = f 7 from rfl,
        show g 8 = f 8 from rfl, show g 9 = f 9 from rfl, show g 10 = f 10 from rfl, show g 11 = f 11 from rfl,
        show g 12 = f 12 from rfl, show g 13 = f 13 from rfl, show g 14 = f 14 from rfl]
  rw [heq] at h15
  unfold packBase10
  rw [Nat.add_mul_div_right _ _ (by positivity : 0 < 1024 ^ 15), Nat.div_eq_of_lt h15, Nat.zero_add]

private theorem vec16I_get_fin (v : Vec16I) :
    v.get 0 = v.c0 ∧ v.get 1 = v.c1 ∧ v.get 2 = v.c2 ∧ v.get 3 = v.c3 ∧
    v.get 4 = v.c4 ∧ v.get 5 = v.c5 ∧ v.get 6 = v.c6 ∧ v.get 7 = v.c7 ∧
    v.get 8 = v.c8 ∧ v.get 9 = v.c9 ∧ v.get 10 = v.c10 ∧ v.get 11 = v.c11 ∧
    v.get 12 = v.c12 ∧ v.get 13 = v.c13 ∧ v.get 14 = v.c14 ∧ v.get 15 = v.c15 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem mulRowMat16_get (v : Vec16I) (A : TVec16 Vec16I) (c : Fin 16) :
    (mulRowMat16 v A).get c =
      v.get 0 * (A.get (0 : Fin 16).val).get c + v.get 1 * (A.get (1 : Fin 16).val).get c +
      v.get 2 * (A.get (2 : Fin 16).val).get c + v.get 3 * (A.get (3 : Fin 16).val).get c +
      v.get 4 * (A.get (4 : Fin 16).val).get c + v.get 5 * (A.get (5 : Fin 16).val).get c +
      v.get 6 * (A.get (6 : Fin 16).val).get c + v.get 7 * (A.get (7 : Fin 16).val).get c +
      v.get 8 * (A.get (8 : Fin 16).val).get c + v.get 9 * (A.get (9 : Fin 16).val).get c +
      v.get 10 * (A.get (10 : Fin 16).val).get c + v.get 11 * (A.get (11 : Fin 16).val).get c +
      v.get 12 * (A.get (12 : Fin 16).val).get c + v.get 13 * (A.get (13 : Fin 16).val).get c +
      v.get 14 * (A.get (14 : Fin 16).val).get c + v.get 15 * (A.get (15 : Fin 16).val).get c := by
  rcases c with ⟨cv, hcv⟩
  interval_cases cv <;> rfl

private theorem mulRowMat16_get_of_nat (v : Vec16I) (A : TVec16 Vec16I) (f : Fin 16 → Fin 16 → Nat)
    (h : ∀ r c : Fin 16, v.get r * (A.get r.val).get c = Int.ofNat (f r c)) (c : Fin 16) :
    (mulRowMat16 v A).get c = Int.ofNat (
      f 0 c + f 1 c + f 2 c + f 3 c + f 4 c + f 5 c + f 6 c + f 7 c +
      f 8 c + f 9 c + f 10 c + f 11 c + f 12 c + f 13 c + f 14 c + f 15 c) := by
  rw [mulRowMat16_get, h 0 c, h 1 c, h 2 c, h 3 c, h 4 c, h 5 c, h 6 c, h 7 c,
      h 8 c, h 9 c, h 10 c, h 11 c, h 12 c, h 13 c, h 14 c, h 15 c]
  simp only [Int.ofNat_eq_natCast, Nat.cast_add]

private theorem unpackA8Row_lt8 {w : Nat} (hw : checkA8RowValid w = true) (j : Fin 16) :
    ((unpackA8Row w).get j).toNat < 8 ∧ 0 ≤ (unpackA8Row w).get j := by
  rw [checkA8RowValid_eq] at hw
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hw
  rw [unpackA8Row_eq]
  rcases j with ⟨jv, hjv⟩
  interval_cases jv <;> (simp only [Vec16I.get, Int.ofNat_eq_natCast, Int.toNat_natCast]; exact ⟨by omega, Int.natCast_nonneg _⟩)

private theorem unpackA8Row_eq_packBase10 {w : Nat} (hw : checkA8RowValid w = true) :
    w = packBase10 (fun j => ((unpackA8Row w).get j).toNat) := by
  have heq := unpackA8_eq_lane10 hw
  rcases p10_pow_eq with ⟨e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15⟩
  have hg := vec16I_get_fin (unpackA8Row w)
  unfold packBase10
  dsimp only
  rw [hg.1, hg.2.1, hg.2.2.1, hg.2.2.2.1, hg.2.2.2.2.1, hg.2.2.2.2.2.1,
      hg.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.2.1,
      hg.2.2.2.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hg.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hg.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
  simp only [unpackA8Row_eq, Int.ofNat_eq_natCast, Int.toNat_natCast]
  conv_lhs => rw [heq]
  have hm : ∀ {a b c : Nat}, b = c → a * b = a * c := fun h => congrArg _ h
  rw [hm e1, hm e2, hm e3, hm e4, hm e5, hm e6, hm e7, hm e8,
      hm e9, hm e10, hm e11, hm e12, hm e13, hm e14, hm e15]

private def unpackA8Mat (a8 : TVec16 Nat) : TVec16 Vec16I :=
  ⟨unpackA8Row a8.e0, unpackA8Row a8.e1, unpackA8Row a8.e2, unpackA8Row a8.e3,
   unpackA8Row a8.e4, unpackA8Row a8.e5, unpackA8Row a8.e6, unpackA8Row a8.e7,
   unpackA8Row a8.e8, unpackA8Row a8.e9, unpackA8Row a8.e10, unpackA8Row a8.e11,
   unpackA8Row a8.e12, unpackA8Row a8.e13, unpackA8Row a8.e14, unpackA8Row a8.e15⟩

private theorem mulVecA8Mod8_spec (v48 : Nat) (a8 : TVec16 Nat)
    (hvalid : ∀ i, i < 16 → checkA8RowValid (a8.get i) = true) :
    ∃ t : Vec16I,
      Vec16I.sub (mulRowMat16 (unpackVec16Mod8 v48) (unpackA8Mat a8))
        (unpackVec16Mod8 (mulVecA8Mod8 v48 a8)) = Vec16I.smul 8 t := by
  let v := unpackVec16Mod8 v48
  let A := unpackA8Mat a8
  let vN (r : Fin 16) : Nat := (v.get r).toNat
  let aN (r c : Fin 16) : Nat := ((A.get r.val).get c).toNat
  let colSum (c : Fin 16) : Nat :=
    vN 0 * aN 0 c + vN 1 * aN 1 c + vN 2 * aN 2 c + vN 3 * aN 3 c +
    vN 4 * aN 4 c + vN 5 * aN 5 c + vN 6 * aN 6 c + vN 7 * aN 7 c +
    vN 8 * aN 8 c + vN 9 * aN 9 c + vN 10 * aN 10 c + vN 11 * aN 11 c +
    vN 12 * aN 12 c + vN 13 * aN 13 c + vN 14 * aN 14 c + vN 15 * aN 15 c
  have hv_lt : ∀ r : Fin 16, vN r < 8 := by
    intro r; rcases r with ⟨rv, hrv⟩
    interval_cases rv <;> (simp only [vN, v, unpackVec16Mod8_eq, Vec16I.get, Int.ofNat_eq_natCast, Int.toNat_natCast]; omega)
  have ha_lt : ∀ r c : Fin 16, aN r c < 8 := by
    intro r c
    have hvr := hvalid r.val r.isLt
    have hlt := (unpackA8Row_lt8 hvr c).1
    rcases r with ⟨rv, hrv⟩
    interval_cases rv <;> exact hlt
  have hcol_lt : ∀ c : Fin 16, colSum c < 1024 := by
    intro c
    have hb : ∀ r : Fin 16, vN r * aN r c ≤ 49 := fun r => by
      have h1 := hv_lt r; have h2 := ha_lt r c; nlinarith
    have := hb 0; have := hb 1; have := hb 2; have := hb 3
    have := hb 4; have := hb 5; have := hb 6; have := hb 7
    have := hb 8; have := hb 9; have := hb 10; have := hb 11
    have := hb 12; have := hb 13; have := hb 14; have := hb 15
    dsimp only [colSum]; omega
  let s : Nat :=
    (v48 % 8) * a8.e0 + ((v48 / p3_1) % 8) * a8.e1 + ((v48 / p3_2) % 8) * a8.e2 + ((v48 / p3_3) % 8) * a8.e3 +
    ((v48 / p3_4) % 8) * a8.e4 + ((v48 / p3_5) % 8) * a8.e5 + ((v48 / p3_6) % 8) * a8.e6 + ((v48 / p3_7) % 8) * a8.e7 +
    ((v48 / p3_8) % 8) * a8.e8 + ((v48 / p3_9) % 8) * a8.e9 + ((v48 / p3_10) % 8) * a8.e10 + ((v48 / p3_11) % 8) * a8.e11 +
    ((v48 / p3_12) % 8) * a8.e12 + ((v48 / p3_13) % 8) * a8.e13 + ((v48 / p3_14) % 8) * a8.e14 + ((v48 / p3_15) % 8) * a8.e15
  have hs_eq : s = packBase10 colSum := by
    have hr : ∀ i : Fin 16, a8.get i.val = packBase10 (aN i) := by
      intro i
      have := unpackA8Row_eq_packBase10 (hvalid i.val i.isLt)
      rcases i with ⟨iv, hiv⟩; interval_cases iv <;> exact this
    have e0 : a8.e0 = packBase10 (aN 0) := hr 0
    have e1 : a8.e1 = packBase10 (aN 1) := hr 1
    have e2 : a8.e2 = packBase10 (aN 2) := hr 2
    have e3 : a8.e3 = packBase10 (aN 3) := hr 3
    have e4 : a8.e4 = packBase10 (aN 4) := hr 4
    have e5 : a8.e5 = packBase10 (aN 5) := hr 5
    have e6 : a8.e6 = packBase10 (aN 6) := hr 6
    have e7 : a8.e7 = packBase10 (aN 7) := hr 7
    have e8 : a8.e8 = packBase10 (aN 8) := hr 8
    have e9 : a8.e9 = packBase10 (aN 9) := hr 9
    have e10 : a8.e10 = packBase10 (aN 10) := hr 10
    have e11 : a8.e11 = packBase10 (aN 11) := hr 11
    have e12 : a8.e12 = packBase10 (aN 12) := hr 12
    have e13 : a8.e13 = packBase10 (aN 13) := hr 13
    have e14 : a8.e14 = packBase10 (aN 14) := hr 14
    have e15 : a8.e15 = packBase10 (aN 15) := hr 15
    have hvN : ∀ r : Fin 16, vN r = (v48 / match r.val with
        | 0 => 1 | 1 => p3_1 | 2 => p3_2 | 3 => p3_3 | 4 => p3_4 | 5 => p3_5 | 6 => p3_6 | 7 => p3_7
        | 8 => p3_8 | 9 => p3_9 | 10 => p3_10 | 11 => p3_11 | 12 => p3_12 | 13 => p3_13 | 14 => p3_14 | _ => p3_15) % 8 := by
      intro r; rcases r with ⟨rv, hrv⟩
      interval_cases rv <;> simp only [vN, v, unpackVec16Mod8_eq, Vec16I.get, Int.ofNat_eq_natCast, Int.toNat_natCast, Nat.div_one]
    have v0 : v48 % 8 = vN 0 := by have h : vN 0 = (v48 / 1) % 8 := hvN 0; rw [Nat.div_one] at h; exact h.symm
    have v1 : (v48 / p3_1) % 8 = vN 1 := (hvN 1).symm
    have v2 : (v48 / p3_2) % 8 = vN 2 := (hvN 2).symm
    have v3 : (v48 / p3_3) % 8 = vN 3 := (hvN 3).symm
    have v4 : (v48 / p3_4) % 8 = vN 4 := (hvN 4).symm
    have v5 : (v48 / p3_5) % 8 = vN 5 := (hvN 5).symm
    have v6 : (v48 / p3_6) % 8 = vN 6 := (hvN 6).symm
    have v7 : (v48 / p3_7) % 8 = vN 7 := (hvN 7).symm
    have v8 : (v48 / p3_8) % 8 = vN 8 := (hvN 8).symm
    have v9 : (v48 / p3_9) % 8 = vN 9 := (hvN 9).symm
    have v10 : (v48 / p3_10) % 8 = vN 10 := (hvN 10).symm
    have v11 : (v48 / p3_11) % 8 = vN 11 := (hvN 11).symm
    have v12 : (v48 / p3_12) % 8 = vN 12 := (hvN 12).symm
    have v13 : (v48 / p3_13) % 8 = vN 13 := (hvN 13).symm
    have v14 : (v48 / p3_14) % 8 = vN 14 := (hvN 14).symm
    have v15 : (v48 / p3_15) % 8 = vN 15 := (hvN 15).symm
    dsimp only [s]
    rw [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15,
        e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15]
    simp only [packBase10_mul, packBase10_add]
    rfl
  have hp := p10_pow_eq
  have hslane : ∀ c : Fin 16, (s / 1024 ^ c.val) % 8 = colSum c % 8 := by
    intro c
    have hl := packBase10_lane colSum hcol_lt c
    rw [← hs_eq] at hl
    have hmod8 : ((s / 1024 ^ c.val) % 1024) % 8 = (s / 1024 ^ c.val) % 8 := by omega
    rw [← hmod8, hl]
  have hcol_int : ∀ c : Fin 16, (mulRowMat16 v A).get c = Int.ofNat (colSum c) :=
    mulRowMat16_get_of_nat v A (fun r c => vN r * aN r c) (fun r c => by
      have ha0 : 0 ≤ (A.get r.val).get c := by
        have := (unpackA8Row_lt8 (hvalid r.val r.isLt) c).2
        rcases r with ⟨rv, hrv⟩; interval_cases rv <;> exact this
      have hv0 : 0 ≤ v.get r := by
        rcases r with ⟨rv, hrv⟩
        interval_cases rv <;> (simp only [v, unpackVec16Mod8_eq, Vec16I.get, Int.ofNat_eq_natCast]; omega)
      dsimp only [vN, aN]
      simp only [Int.ofNat_eq_natCast, Nat.cast_mul, Int.toNat_of_nonneg hv0, Int.toNat_of_nonneg ha0])
  apply mod8_of_coord_mod8
  intro c
  rw [hcol_int c]
  have hmc : (unpackVec16Mod8 (mulVecA8Mod8 v48 a8)).get c = Int.ofNat (colSum c % 8) := by
    rw [mulVecA8Mod8_eq]
    dsimp only
    have hsdef : (v48 % 8) * a8.e0 + ((v48 / p3_1) % 8) * a8.e1 + ((v48 / p3_2) % 8) * a8.e2 + ((v48 / p3_3) % 8) * a8.e3 +
      ((v48 / p3_4) % 8) * a8.e4 + ((v48 / p3_5) % 8) * a8.e5 + ((v48 / p3_6) % 8) * a8.e6 + ((v48 / p3_7) % 8) * a8.e7 +
      ((v48 / p3_8) % 8) * a8.e8 + ((v48 / p3_9) % 8) * a8.e9 + ((v48 / p3_10) % 8) * a8.e10 + ((v48 / p3_11) % 8) * a8.e11 +
      ((v48 / p3_12) % 8) * a8.e12 + ((v48 / p3_13) % 8) * a8.e13 + ((v48 / p3_14) % 8) * a8.e14 + ((v48 / p3_15) % 8) * a8.e15 = s := rfl
    rw [hsdef, unpackVec16Mod8_packBase8 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))]
    rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    rcases c with ⟨cv, hcv⟩
    have hsc := hslane ⟨cv, hcv⟩
    interval_cases cv
    · simp only [Vec16I.get]; rw [Nat.pow_zero, Nat.div_one] at hsc; exact congrArg Int.ofNat hsc
    · simp only [Vec16I.get]; rw [Nat.pow_one] at hsc; exact congrArg Int.ofNat hsc
    all_goals (simp only [Vec16I.get]; exact congrArg Int.ofNat hsc)
  rw [hmc]
  simp only [Int.ofNat_eq_natCast]
  omega

/-- Exact `B16`-coordinate action of an `AutEntry`:
    `applyAutB16 e c` satisfies `mulVecB16 (applyAutB16 e c) = (applyM4 m (mulVecB16 c)).divInt 4`. -/
def applyAutB16 (e : AutEntry) (c : Vec16I) : Vec16I :=
  (mulVecB16Inv4 ((applyM4 (unpackM4 e.m4) (mulVecB16 c)).divInt 4)).divInt 4

private theorem applyAutB16_spec {e : AutEntry} (he : checkAutEntry e = true) (c : Vec16I) :
    mulVecB16 (applyAutB16 e c) = (applyM4 (unpackM4 e.m4) (mulVecB16 c)).divInt 4 := by
  have hbw := (aut_preserves_BW16 he (mulVecB16_inBW16 c)).2
  rcases exists_B16_coords hbw with ⟨c', hc'⟩
  unfold applyAutB16
  rw [hc', mulVecB16Inv4_mulVecB16]
  have hdiv : (Vec16I.smul 4 c').divInt 4 = c' := by
    apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
    exact divExactVec_spec (divExactVec_of_smul 4 c')
  rw [hdiv]

private theorem mulVecB16_add (a b : Vec16I) :
    mulVecB16 (Vec16I.add a b) = Vec16I.add (mulVecB16 a) (mulVecB16 b) :=
  mulRowMat16_add a b B16Rows

private theorem mulVecB16_sub (a b : Vec16I) :
    mulVecB16 (Vec16I.sub a b) = Vec16I.sub (mulVecB16 a) (mulVecB16 b) :=
  mulRowMat16_sub a b B16Rows

private theorem mulVecB16_smul (k : Int) (a : Vec16I) :
    mulVecB16 (Vec16I.smul k a) = Vec16I.smul k (mulVecB16 a) :=
  mulRowMat16_smul k a B16Rows

private theorem applyAutB16_add {e : AutEntry} (he : checkAutEntry e = true) (c1 c2 : Vec16I) :
    applyAutB16 e (Vec16I.add c1 c2) = Vec16I.add (applyAutB16 e c1) (applyAutB16 e c2) := by
  apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
  rw [← mulVecB16Inv4_mulVecB16, ← mulVecB16Inv4_mulVecB16, applyAutB16_spec he,
      mulVecB16_add c1 c2, applyM4_add,
      divInt_add_exact (by omega)
        (aut_preserves_BW16 he (mulVecB16_inBW16 c1)).1
        (aut_preserves_BW16 he (mulVecB16_inBW16 c2)).1,
      ← applyAutB16_spec he c1, ← applyAutB16_spec he c2, ← mulVecB16_add]

private theorem applyAutB16_sub {e : AutEntry} (he : checkAutEntry e = true) (c1 c2 : Vec16I) :
    applyAutB16 e (Vec16I.sub c1 c2) = Vec16I.sub (applyAutB16 e c1) (applyAutB16 e c2) := by
  have hsub : ∀ u v : Vec16I, Vec16I.add (Vec16I.sub u v) v = u := fun u v => by
    cases u; cases v; unfold Vec16I.add Vec16I.sub; congr 1 <;> ring
  have h := applyAutB16_add he (Vec16I.sub c1 c2) c2
  rw [hsub] at h
  have : ∀ x y z : Vec16I, x = Vec16I.add y z → y = Vec16I.sub x z := fun x y z heq => by
    rw [heq]; cases y; cases z; unfold Vec16I.add Vec16I.sub; congr 1 <;> ring
  exact this _ _ _ h

private theorem applyAutB16_smul {e : AutEntry} (he : checkAutEntry e = true) (a : Int) (c : Vec16I) :
    applyAutB16 e (Vec16I.smul a c) = Vec16I.smul a (applyAutB16 e c) := by
  apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
  rw [← mulVecB16Inv4_mulVecB16, ← mulVecB16Inv4_mulVecB16, applyAutB16_spec he,
      mulVecB16_smul a c, applyM4_smul,
      divInt_smul_exact a (by omega) (aut_preserves_BW16 he (mulVecB16_inBW16 c)).1,
      ← applyAutB16_spec he c, ← mulVecB16_smul]

private theorem applyAutB16_preserves_HM1 {e : AutEntry} (he : checkAutEntry e = true) (q : Vec16I) :
    ∃ q' : Vec16I, applyAutB16 e (mulVecHM1 q) = mulVecHM1 q' := by
  rcases mulVecB16_mulVecHM1_inPhi q with ⟨p, hp, hphi⟩
  rcases aut_preserves_PhiBW16 he hp with ⟨_, p', hp', hphi'⟩
  rcases phiVec16_inBW16_coords hp' with ⟨q', hq'⟩
  refine ⟨q', ?_⟩
  apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
  rw [← mulVecB16Inv4_mulVecB16, ← mulVecB16Inv4_mulVecB16, applyAutB16_spec he, hphi, hphi', hq']

private theorem applyAutB16_preserves_ModSubLat {e : AutEntry} (he : checkAutEntry e = true)
    (level : Nat) {x y : Vec16I} (h : ModSubLat level x y) :
    ModSubLat level (applyAutB16 e x) (applyAutB16 e y) := by
  unfold ModSubLat at h ⊢
  rw [← applyAutB16_sub he]
  match level with
  | 0 => rcases h with ⟨q, hq⟩; rw [hq]; exact applyAutB16_preserves_HM1 he q
  | 1 => rcases h with ⟨q, hq⟩; rw [hq, applyAutB16_smul he]; exact ⟨_, rfl⟩
  | 2 =>
    rcases h with ⟨q, hq⟩; rw [hq, applyAutB16_smul he]
    rcases applyAutB16_preserves_HM1 he q with ⟨q', hq'⟩; exact ⟨q', by rw [hq']⟩
  | 3 => rcases h with ⟨q, hq⟩; rw [hq, applyAutB16_smul he]; exact ⟨_, rfl⟩
  | _ + 4 =>
    rcases h with ⟨q, hq⟩; rw [hq, applyAutB16_smul he]
    rcases applyAutB16_preserves_HM1 he q with ⟨q', hq'⟩; exact ⟨q', by rw [hq']⟩

private theorem applyAutB16_mod8_eq_mulA8 {e : AutEntry} (he : checkAutEntry e = true) (v48 : Nat) :
    ∃ t : Vec16I,
      Vec16I.sub (applyAutB16 e (unpackVec16Mod8 v48))
        (unpackVec16Mod8 (mulVecA8Mod8 v48 e.a8)) = Vec16I.smul 8 t := by
  rcases autEntry_parts he with ⟨ha8, _, hbas⟩
  have hrow : ∀ i, i < 16 → ∃ ti : Vec16I,
      Vec16I.sub (applyAutB16 e (let e_i : Vec16I :=
        ⟨if i==0 then 1 else 0, if i==1 then 1 else 0, if i==2 then 1 else 0, if i==3 then 1 else 0,
         if i==4 then 1 else 0, if i==5 then 1 else 0, if i==6 then 1 else 0, if i==7 then 1 else 0,
         if i==8 then 1 else 0, if i==9 then 1 else 0, if i==10 then 1 else 0, if i==11 then 1 else 0,
         if i==12 then 1 else 0, if i==13 then 1 else 0, if i==14 then 1 else 0, if i==15 then 1 else 0⟩; e_i))
        (unpackA8Row (e.a8.get i)) = Vec16I.smul 8 ti := by
    intro i hi
    have hdiv32 := (hbas i hi).2.2.2.2.2.2.2.2
    let e_i : Vec16I :=
      ⟨if i==0 then 1 else 0, if i==1 then 1 else 0, if i==2 then 1 else 0, if i==3 then 1 else 0,
       if i==4 then 1 else 0, if i==5 then 1 else 0, if i==6 then 1 else 0, if i==7 then 1 else 0,
       if i==8 then 1 else 0, if i==9 then 1 else 0, if i==10 then 1 else 0, if i==11 then 1 else 0,
       if i==12 then 1 else 0, if i==13 then 1 else 0, if i==14 then 1 else 0, if i==15 then 1 else 0⟩
    have hei_b16 : mulVecB16 e_i = B16Rows.get i := by
      dsimp only [e_i]; interval_cases i <;> decide +kernel
    have h32 := divExactVec_spec hdiv32
    refine ⟨(mulVecB16Inv4 (Vec16I.sub ((applyM4 (unpackM4 e.m4) (B16Rows.get i)).divInt 4)
      (mulVecB16 (unpackA8Row (e.a8.get i))))).divInt 32, ?_⟩
    apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
    rw [← mulVecB16Inv4_mulVecB16]
    unfold mulVecB16
    rw [mulRowMat16_sub]
    change mulVecB16Inv4 (Vec16I.sub (mulVecB16 (applyAutB16 e e_i))
      (mulVecB16 (unpackA8Row (e.a8.get i)))) = _
    rw [applyAutB16_spec he e_i, hei_b16, ← h32, vec16I_smul_mul]
    rfl
  let u := unpackVec16Mod8 v48
  have hu_basis : ∀ (i : Nat), i < 16 → ∃ ti,
      Vec16I.sub (applyAutB16 e
        ⟨if i==0 then 1 else 0, if i==1 then 1 else 0, if i==2 then 1 else 0, if i==3 then 1 else 0,
         if i==4 then 1 else 0, if i==5 then 1 else 0, if i==6 then 1 else 0, if i==7 then 1 else 0,
         if i==8 then 1 else 0, if i==9 then 1 else 0, if i==10 then 1 else 0, if i==11 then 1 else 0,
         if i==12 then 1 else 0, if i==13 then 1 else 0, if i==14 then 1 else 0, if i==15 then 1 else 0⟩)
        ((unpackA8Mat e.a8).get i) = Vec16I.smul 8 ti := fun i hi => by
    rcases hrow i hi with ⟨ti, hti⟩
    refine ⟨ti, ?_⟩
    interval_cases i <;> exact hti
  rcases hu_basis 0 (by omega) with ⟨t0, h0⟩; rcases hu_basis 1 (by omega) with ⟨t1, h1⟩
  rcases hu_basis 2 (by omega) with ⟨t2, h2⟩; rcases hu_basis 3 (by omega) with ⟨t3, h3⟩
  rcases hu_basis 4 (by omega) with ⟨t4, h4⟩; rcases hu_basis 5 (by omega) with ⟨t5, h5⟩
  rcases hu_basis 6 (by omega) with ⟨t6, h6⟩; rcases hu_basis 7 (by omega) with ⟨t7, h7⟩
  rcases hu_basis 8 (by omega) with ⟨t8, h8⟩; rcases hu_basis 9 (by omega) with ⟨t9, h9⟩
  rcases hu_basis 10 (by omega) with ⟨t10, h10⟩; rcases hu_basis 11 (by omega) with ⟨t11, h11⟩
  rcases hu_basis 12 (by omega) with ⟨t12, h12⟩; rcases hu_basis 13 (by omega) with ⟨t13, h13⟩
  rcases hu_basis 14 (by omega) with ⟨t14, h14⟩; rcases hu_basis 15 (by omega) with ⟨t15, h15⟩
  have hmod_mul : ∃ t : Vec16I,
      Vec16I.sub (applyAutB16 e u) (mulRowMat16 u (unpackA8Mat e.a8)) = Vec16I.smul 8 t := by
    let eB (i : Nat) : Vec16I :=
      ⟨if i==0 then 1 else 0, if i==1 then 1 else 0, if i==2 then 1 else 0, if i==3 then 1 else 0,
       if i==4 then 1 else 0, if i==5 then 1 else 0, if i==6 then 1 else 0, if i==7 then 1 else 0,
       if i==8 then 1 else 0, if i==9 then 1 else 0, if i==10 then 1 else 0, if i==11 then 1 else 0,
       if i==12 then 1 else 0, if i==13 then 1 else 0, if i==14 then 1 else 0, if i==15 then 1 else 0⟩
    have hu_dec : ∀ w : Vec16I, w =
        Vec16I.add (Vec16I.smul w.c0 (eB 0)) (Vec16I.add (Vec16I.smul w.c1 (eB 1))
        (Vec16I.add (Vec16I.smul w.c2 (eB 2)) (Vec16I.add (Vec16I.smul w.c3 (eB 3))
        (Vec16I.add (Vec16I.smul w.c4 (eB 4)) (Vec16I.add (Vec16I.smul w.c5 (eB 5))
        (Vec16I.add (Vec16I.smul w.c6 (eB 6)) (Vec16I.add (Vec16I.smul w.c7 (eB 7))
        (Vec16I.add (Vec16I.smul w.c8 (eB 8)) (Vec16I.add (Vec16I.smul w.c9 (eB 9))
        (Vec16I.add (Vec16I.smul w.c10 (eB 10)) (Vec16I.add (Vec16I.smul w.c11 (eB 11))
        (Vec16I.add (Vec16I.smul w.c12 (eB 12)) (Vec16I.add (Vec16I.smul w.c13 (eB 13))
        (Vec16I.add (Vec16I.smul w.c14 (eB 14)) (Vec16I.smul w.c15 (eB 15)))))))))))))))) := fun w => by
      cases w; simp [Vec16I.add, Vec16I.smul, eB]
    have hstep : ∀ (a : Int) (x1 y1 x2 y2 s1 s2 : Vec16I),
        Vec16I.sub x1 y1 = Vec16I.smul 8 s1 → Vec16I.sub x2 y2 = Vec16I.smul 8 s2 →
        Vec16I.sub (Vec16I.add (Vec16I.smul a x1) x2) (Vec16I.add (Vec16I.smul a y1) y2) =
          Vec16I.smul 8 (Vec16I.add (Vec16I.smul a s1) s2) := by
      intro a x1 y1 x2 y2 s1 s2 hx1 hx2
      have hsub_add : ∀ p1 q1 p2 q2 : Vec16I,
          Vec16I.sub (Vec16I.add p1 p2) (Vec16I.add q1 q2) =
            Vec16I.add (Vec16I.sub p1 q1) (Vec16I.sub p2 q2) := by
        intro p1 q1 p2 q2; cases p1; cases q1; cases p2; cases q2; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring
      have hsub_smul : ∀ p q : Vec16I,
          Vec16I.sub (Vec16I.smul a p) (Vec16I.smul a q) = Vec16I.smul a (Vec16I.sub p q) := by
        intro p q; cases p; cases q; unfold Vec16I.sub Vec16I.smul; congr 1 <;> ring
      rw [hsub_add, hsub_smul, hx1, hx2, vec16I_smul_add_right, vec16I_smul_mul, vec16I_smul_mul]
      rw [Int.mul_comm a 8]
    have hlast : Vec16I.sub (Vec16I.smul u.c15 (applyAutB16 e (eB 15)))
        (Vec16I.smul u.c15 ((unpackA8Mat e.a8).get 15)) = Vec16I.smul 8 (Vec16I.smul u.c15 t15) := by
      rw [vec16I_sub_smul, h15, vec16I_smul_mul, vec16I_smul_mul, Int.mul_comm u.c15 8]
    have happ : applyAutB16 e u =
        Vec16I.add (Vec16I.smul u.c0 (applyAutB16 e (eB 0))) (Vec16I.add (Vec16I.smul u.c1 (applyAutB16 e (eB 1)))
        (Vec16I.add (Vec16I.smul u.c2 (applyAutB16 e (eB 2))) (Vec16I.add (Vec16I.smul u.c3 (applyAutB16 e (eB 3)))
        (Vec16I.add (Vec16I.smul u.c4 (applyAutB16 e (eB 4))) (Vec16I.add (Vec16I.smul u.c5 (applyAutB16 e (eB 5)))
        (Vec16I.add (Vec16I.smul u.c6 (applyAutB16 e (eB 6))) (Vec16I.add (Vec16I.smul u.c7 (applyAutB16 e (eB 7)))
        (Vec16I.add (Vec16I.smul u.c8 (applyAutB16 e (eB 8))) (Vec16I.add (Vec16I.smul u.c9 (applyAutB16 e (eB 9)))
        (Vec16I.add (Vec16I.smul u.c10 (applyAutB16 e (eB 10))) (Vec16I.add (Vec16I.smul u.c11 (applyAutB16 e (eB 11)))
        (Vec16I.add (Vec16I.smul u.c12 (applyAutB16 e (eB 12))) (Vec16I.add (Vec16I.smul u.c13 (applyAutB16 e (eB 13)))
        (Vec16I.add (Vec16I.smul u.c14 (applyAutB16 e (eB 14))) (Vec16I.smul u.c15 (applyAutB16 e (eB 15))))))))))))))))) := by
      conv_lhs => rw [hu_dec u]
      simp only [applyAutB16_add he, applyAutB16_smul he]
    rw [happ, mulRowMat16_eq_lincomb u (unpackA8Mat e.a8)]
    exact ⟨_, hstep u.c0 _ _ _ _ _ _ h0 (hstep u.c1 _ _ _ _ _ _ h1 (hstep u.c2 _ _ _ _ _ _ h2
      (hstep u.c3 _ _ _ _ _ _ h3 (hstep u.c4 _ _ _ _ _ _ h4 (hstep u.c5 _ _ _ _ _ _ h5
      (hstep u.c6 _ _ _ _ _ _ h6 (hstep u.c7 _ _ _ _ _ _ h7 (hstep u.c8 _ _ _ _ _ _ h8
      (hstep u.c9 _ _ _ _ _ _ h9 (hstep u.c10 _ _ _ _ _ _ h10 (hstep u.c11 _ _ _ _ _ _ h11
      (hstep u.c12 _ _ _ _ _ _ h12 (hstep u.c13 _ _ _ _ _ _ h13 (hstep u.c14 _ _ _ _ _ _ h14
      hlast))))))))))))))⟩
  rcases hmod_mul with ⟨ta, hta⟩
  rcases mulVecA8Mod8_spec v48 e.a8 ha8 with ⟨tb, htb⟩
  refine ⟨Vec16I.add ta tb, ?_⟩
  rw [vec16I_sub_trans _ (mulRowMat16 u (unpackA8Mat e.a8)) _, hta, htb, vec16I_smul_add_right]

private theorem stepMod8_int (x q h : Nat) :
    ((Int.ofNat ((x + 8 * q - (q * h) % 8) % 8)) - (Int.ofNat x - Int.ofNat q * Int.ofNat h)) % 8 = 0 := by
  simp only [Int.ofNat_eq_natCast]
  by_cases hq : q = 0
  · subst hq; simp
  · have hge : (q * h) % 8 ≤ 8 * q := by omega
    have hsub : ((x + 8 * q - (q * h) % 8 : Nat) : Int) = (x : Int) + 8 * (q : Int) - ((q * h) % 8 : Nat) := by
      omega
    omega

private theorem mod8_zero_of_eq_zero {a b : Int} (h : a = b) (hb : b % 8 = 0) : a % 8 = 0 := by
  rw [h]; exact hb

private theorem mod8_zero_neg {a : Int} (ha : a % 8 = 0) : (-a) % 8 = 0 := by omega

private theorem mod8_zero_add {a b : Int} (ha : a % 8 = 0) (hb : b % 8 = 0) : (a + b) % 8 = 0 := by omega

private theorem mulVecHM1_coords (q : Vec16I) :
    mulVecHM1 q =
      ⟨q.c0, q.c9 + q.c5 + q.c3 + 2 * q.c1, q.c10 + q.c6 + q.c3 + 2 * q.c2, q.c3,
       q.c12 + q.c6 + q.c5 + 2 * q.c4, q.c5, q.c6, q.c15 + 2 * q.c7,
       q.c12 + q.c10 + q.c9 + 2 * q.c8, q.c9, q.c10, q.c15 + 2 * q.c11,
       q.c12, q.c15 + 2 * q.c13, q.c15 + 2 * q.c14, q.c15⟩ := by
  cases q; simp only [mulVecHM1, mulRowMat16, HM1Rows, Vec16I.getNat]; congr 1 <;> ring

private theorem mod8_chain1 (x y q sc : Nat)
    (h1 : (Int.ofNat y - (Int.ofNat x - Int.ofNat q * Int.ofNat (1 * sc))) % 8 = 0) :
    (Int.ofNat x - Int.ofNat y - Int.ofNat sc * Int.ofNat q) % 8 = 0 := by
  refine mod8_zero_of_eq_zero ?_ (mod8_zero_neg h1)
  simp only [Int.ofNat_eq_natCast, Nat.cast_mul, Nat.cast_one]; ring

private theorem mod8_chain2 (x x1 y q1 q2 sc : Nat)
    (h1 : (Int.ofNat x1 - (Int.ofNat x - Int.ofNat q1 * Int.ofNat (1 * sc))) % 8 = 0)
    (h2 : (Int.ofNat y - (Int.ofNat x1 - Int.ofNat q2 * Int.ofNat (2 * sc))) % 8 = 0) :
    (Int.ofNat x - Int.ofNat y - Int.ofNat sc * (Int.ofNat q1 + 2 * Int.ofNat q2)) % 8 = 0 := by
  refine mod8_zero_of_eq_zero ?_ (mod8_zero_neg (mod8_zero_add h1 h2))
  simp only [Int.ofNat_eq_natCast, Nat.cast_mul, Nat.cast_one, Nat.cast_ofNat]; ring

private theorem mod8_chain4 (x x1 x2 x3 y q1 q2 q3 q4 sc : Nat)
    (h1 : (Int.ofNat x1 - (Int.ofNat x - Int.ofNat q1 * Int.ofNat (1 * sc))) % 8 = 0)
    (h2 : (Int.ofNat x2 - (Int.ofNat x1 - Int.ofNat q2 * Int.ofNat (1 * sc))) % 8 = 0)
    (h3 : (Int.ofNat x3 - (Int.ofNat x2 - Int.ofNat q3 * Int.ofNat (1 * sc))) % 8 = 0)
    (h4 : (Int.ofNat y - (Int.ofNat x3 - Int.ofNat q4 * Int.ofNat (2 * sc))) % 8 = 0) :
    (Int.ofNat x - Int.ofNat y - Int.ofNat sc * (Int.ofNat q1 + Int.ofNat q2 + Int.ofNat q3 + 2 * Int.ofNat q4)) % 8 = 0 := by
  refine mod8_zero_of_eq_zero ?_ (mod8_zero_neg (mod8_zero_add (mod8_zero_add (mod8_zero_add h1 h2) h3) h4))
  simp only [Int.ofNat_eq_natCast, Nat.cast_mul, Nat.cast_one, Nat.cast_ofNat]; ring

private theorem redModHM1Scale_mod_spec (v48 sc : Nat) :
    ∃ q t : Vec16I,
      Vec16I.sub (unpackVec16Mod8 v48) (unpackVec16Mod8 (redModHM1Scale v48 sc)) =
        Vec16I.add (Vec16I.smul (Int.ofNat sc) (mulVecHM1 q)) (Vec16I.smul 8 t) := by
  rw [redModHM1Scale_eq]
  dsimp only
  set x0 := v48 % 8; set x1 := (v48 / p3_1) % 8; set x2 := (v48 / p3_2) % 8; set x3 := (v48 / p3_3) % 8
  set x4 := (v48 / p3_4) % 8; set x5 := (v48 / p3_5) % 8; set x6 := (v48 / p3_6) % 8; set x7 := (v48 / p3_7) % 8
  set x8 := (v48 / p3_8) % 8; set x9 := (v48 / p3_9) % 8; set x10 := (v48 / p3_10) % 8; set x11 := (v48 / p3_11) % 8
  set x12 := (v48 / p3_12) % 8; set x13 := (v48 / p3_13) % 8; set x14 := (v48 / p3_14) % 8; set x15 := (v48 / p3_15) % 8
  set q15 := x15 / (1 * sc)
  set x7_1 := (x7 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
  set x11_1 := (x11 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
  set x13_1 := (x13 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
  set x14_1 := (x14 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
  set x15_1 := (x15 + 8 * q15 - (q15 * (1 * sc)) % 8) % 8
  set q14 := x14_1 / (2 * sc)
  set x14_2 := (x14_1 + 8 * q14 - (q14 * (2 * sc)) % 8) % 8
  set q13 := x13_1 / (2 * sc)
  set x13_2 := (x13_1 + 8 * q13 - (q13 * (2 * sc)) % 8) % 8
  set q12 := x12 / (1 * sc)
  set x4_1 := (x4 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
  set x8_1 := (x8 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
  set x12_1 := (x12 + 8 * q12 - (q12 * (1 * sc)) % 8) % 8
  set q11 := x11_1 / (2 * sc)
  set x11_2 := (x11_1 + 8 * q11 - (q11 * (2 * sc)) % 8) % 8
  set q10 := x10 / (1 * sc)
  set x2_1 := (x2 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
  set x8_2 := (x8_1 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
  set x10_1 := (x10 + 8 * q10 - (q10 * (1 * sc)) % 8) % 8
  set q9 := x9 / (1 * sc)
  set x1_1 := (x1 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
  set x8_3 := (x8_2 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
  set x9_1 := (x9 + 8 * q9 - (q9 * (1 * sc)) % 8) % 8
  set q8 := x8_3 / (2 * sc)
  set x8_4 := (x8_3 + 8 * q8 - (q8 * (2 * sc)) % 8) % 8
  set q7 := x7_1 / (2 * sc)
  set x7_2 := (x7_1 + 8 * q7 - (q7 * (2 * sc)) % 8) % 8
  set q6 := x6 / (1 * sc)
  set x2_2 := (x2_1 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
  set x4_2 := (x4_1 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
  set x6_1 := (x6 + 8 * q6 - (q6 * (1 * sc)) % 8) % 8
  set q5 := x5 / (1 * sc)
  set x1_2 := (x1_1 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
  set x4_3 := (x4_2 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
  set x5_1 := (x5 + 8 * q5 - (q5 * (1 * sc)) % 8) % 8
  set q4 := x4_3 / (2 * sc)
  set x4_4 := (x4_3 + 8 * q4 - (q4 * (2 * sc)) % 8) % 8
  set q3 := x3 / (1 * sc)
  set x1_3 := (x1_2 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
  set x2_3 := (x2_2 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
  set x3_1 := (x3 + 8 * q3 - (q3 * (1 * sc)) % 8) % 8
  set q2 := x2_3 / (2 * sc)
  set x2_4 := (x2_3 + 8 * q2 - (q2 * (2 * sc)) % 8) % 8
  set q1 := x1_3 / (2 * sc)
  set x1_4 := (x1_3 + 8 * q1 - (q1 * (2 * sc)) % 8) % 8
  set q0 := x0 / (1 * sc)
  set x0_1 := (x0 + 8 * q0 - (q0 * (1 * sc)) % 8) % 8
  let qVec : Vec16I :=
    ⟨Int.ofNat q0, Int.ofNat q1, Int.ofNat q2, Int.ofNat q3, Int.ofNat q4, Int.ofNat q5, Int.ofNat q6, Int.ofNat q7,
     Int.ofNat q8, Int.ofNat q9, Int.ofNat q10, Int.ofNat q11, Int.ofNat q12, Int.ofNat q13, Int.ofNat q14, Int.ofNat q15⟩
  refine ⟨qVec, ?_⟩
  have hpacked : unpackVec16Mod8 (x0_1 + x1_4 * p3_1 + x2_4 * p3_2 + x3_1 * p3_3 + x4_4 * p3_4 +
      x5_1 * p3_5 + x6_1 * p3_6 + x7_2 * p3_7 + x8_4 * p3_8 + x9_1 * p3_9 + x10_1 * p3_10 +
      x11_2 * p3_11 + x12_1 * p3_12 + x13_2 * p3_13 + x14_2 * p3_14 + x15_1 * p3_15) =
      ⟨Int.ofNat x0_1, Int.ofNat x1_4, Int.ofNat x2_4, Int.ofNat x3_1, Int.ofNat x4_4, Int.ofNat x5_1, Int.ofNat x6_1, Int.ofNat x7_2,
       Int.ofNat x8_4, Int.ofNat x9_1, Int.ofNat x10_1, Int.ofNat x11_2, Int.ofNat x12_1, Int.ofNat x13_2, Int.ofNat x14_2, Int.ofNat x15_1⟩ :=
    unpackVec16Mod8_packBase8 x0_1 x1_4 x2_4 x3_1 x4_4 x5_1 x6_1 x7_2 x8_4 x9_1 x10_1 x11_2 x12_1 x13_2 x14_2 x15_1
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
  rw [hpacked]
  suffices h8 : ∃ t : Vec16I,
      Vec16I.sub (Vec16I.sub (unpackVec16Mod8 v48)
        ⟨Int.ofNat x0_1, Int.ofNat x1_4, Int.ofNat x2_4, Int.ofNat x3_1, Int.ofNat x4_4, Int.ofNat x5_1, Int.ofNat x6_1, Int.ofNat x7_2,
         Int.ofNat x8_4, Int.ofNat x9_1, Int.ofNat x10_1, Int.ofNat x11_2, Int.ofNat x12_1, Int.ofNat x13_2, Int.ofNat x14_2, Int.ofNat x15_1⟩)
        (Vec16I.smul (Int.ofNat sc) (mulVecHM1 qVec)) = Vec16I.smul 8 t by
    rcases h8 with ⟨t, ht⟩
    refine ⟨t, ?_⟩
    have : ∀ a b c : Vec16I, Vec16I.sub a b = c → a = Vec16I.add b c := fun a b c h => by
      rw [← h]; cases a; cases b; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring
    exact this _ _ _ ht
  apply mod8_of_coord_mod8
  intro i
  have hu_x : unpackVec16Mod8 v48 =
      ⟨Int.ofNat x0, Int.ofNat x1, Int.ofNat x2, Int.ofNat x3, Int.ofNat x4, Int.ofNat x5, Int.ofNat x6, Int.ofNat x7,
       Int.ofNat x8, Int.ofNat x9, Int.ofNat x10, Int.ofNat x11, Int.ofNat x12, Int.ofNat x13, Int.ofNat x14, Int.ofNat x15⟩ :=
    unpackVec16Mod8_eq v48
  rw [hu_x, mulVecHM1_coords]
  rcases i with ⟨iv, hiv⟩
  interval_cases iv
  · exact mod8_chain1 x0 x0_1 q0 sc (stepMod8_int x0 q0 (1 * sc))
  · exact mod8_chain4 x1 x1_1 x1_2 x1_3 x1_4 q9 q5 q3 q1 sc
      (stepMod8_int x1 q9 (1 * sc)) (stepMod8_int x1_1 q5 (1 * sc))
      (stepMod8_int x1_2 q3 (1 * sc)) (stepMod8_int x1_3 q1 (2 * sc))
  · exact mod8_chain4 x2 x2_1 x2_2 x2_3 x2_4 q10 q6 q3 q2 sc
      (stepMod8_int x2 q10 (1 * sc)) (stepMod8_int x2_1 q6 (1 * sc))
      (stepMod8_int x2_2 q3 (1 * sc)) (stepMod8_int x2_3 q2 (2 * sc))
  · exact mod8_chain1 x3 x3_1 q3 sc (stepMod8_int x3 q3 (1 * sc))
  · exact mod8_chain4 x4 x4_1 x4_2 x4_3 x4_4 q12 q6 q5 q4 sc
      (stepMod8_int x4 q12 (1 * sc)) (stepMod8_int x4_1 q6 (1 * sc))
      (stepMod8_int x4_2 q5 (1 * sc)) (stepMod8_int x4_3 q4 (2 * sc))
  · exact mod8_chain1 x5 x5_1 q5 sc (stepMod8_int x5 q5 (1 * sc))
  · exact mod8_chain1 x6 x6_1 q6 sc (stepMod8_int x6 q6 (1 * sc))
  · exact mod8_chain2 x7 x7_1 x7_2 q15 q7 sc
      (stepMod8_int x7 q15 (1 * sc)) (stepMod8_int x7_1 q7 (2 * sc))
  · exact mod8_chain4 x8 x8_1 x8_2 x8_3 x8_4 q12 q10 q9 q8 sc
      (stepMod8_int x8 q12 (1 * sc)) (stepMod8_int x8_1 q10 (1 * sc))
      (stepMod8_int x8_2 q9 (1 * sc)) (stepMod8_int x8_3 q8 (2 * sc))
  · exact mod8_chain1 x9 x9_1 q9 sc (stepMod8_int x9 q9 (1 * sc))
  · exact mod8_chain1 x10 x10_1 q10 sc (stepMod8_int x10 q10 (1 * sc))
  · exact mod8_chain2 x11 x11_1 x11_2 q15 q11 sc
      (stepMod8_int x11 q15 (1 * sc)) (stepMod8_int x11_1 q11 (2 * sc))
  · exact mod8_chain1 x12 x12_1 q12 sc (stepMod8_int x12 q12 (1 * sc))
  · exact mod8_chain2 x13 x13_1 x13_2 q15 q13 sc
      (stepMod8_int x13 q15 (1 * sc)) (stepMod8_int x13_1 q13 (2 * sc))
  · exact mod8_chain2 x14 x14_1 x14_2 q15 q14 sc
      (stepMod8_int x14 q15 (1 * sc)) (stepMod8_int x14_1 q14 (2 * sc))
  · exact mod8_chain1 x15 x15_1 q15 sc (stepMod8_int x15 q15 (1 * sc))

private theorem redLevel_modSubLat (level v48 : Nat) :
    ModSubLat level (unpackVec16Mod8 v48) (unpackVec16Mod8 (redLevel level v48)) := by
  have hhm : ∀ sc : Nat, (sc = 1 ∨ sc = 2 ∨ sc = 4) →
      ∀ lv, (sc = 1 ∧ lv = 0 ∨ sc = 2 ∧ lv = 2 ∨ sc = 4 ∧ lv = 4) →
      ModSubLat lv (unpackVec16Mod8 v48) (unpackVec16Mod8 (redModHM1Scale v48 sc)) := by
    intro sc _ lv hpair
    rcases redModHM1Scale_mod_spec v48 sc with ⟨q, t, hqt⟩
    have h8 : ModSubLat lv (Vec16I.add (unpackVec16Mod8 (redModHM1Scale v48 sc))
        (Vec16I.smul (Int.ofNat sc) (mulVecHM1 q)))
        (unpackVec16Mod8 v48) := by
      apply modSubLat_symm
      apply modSubLat_of_mod8 lv
      refine ⟨t, ?_⟩
      have : ∀ a b c d : Vec16I, Vec16I.sub a b = Vec16I.add c d →
          Vec16I.sub a (Vec16I.add b c) = d := fun a b c d h => by
        cases a; cases b; cases c; cases d
        simp only [Vec16I.sub, Vec16I.add, Vec16I.mk.injEq] at h ⊢
        rcases h with ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
        exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega,
               by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩
      exact this _ _ _ _ hqt
    have hq : ModSubLat lv (Vec16I.add (unpackVec16Mod8 (redModHM1Scale v48 sc))
        (Vec16I.smul (Int.ofNat sc) (mulVecHM1 q)))
        (unpackVec16Mod8 (redModHM1Scale v48 sc)) := by
      have hsub : Vec16I.sub (Vec16I.add (unpackVec16Mod8 (redModHM1Scale v48 sc))
          (Vec16I.smul (Int.ofNat sc) (mulVecHM1 q)))
          (unpackVec16Mod8 (redModHM1Scale v48 sc)) =
          Vec16I.smul (Int.ofNat sc) (mulVecHM1 q) :=
        vec16I_sub_add_cancel _ _
      rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact ⟨q, by rw [hsub, show Int.ofNat 1 = 1 from rfl, vec16I_smul_one]⟩
      · exact ⟨q, by rw [hsub]; rfl⟩
      · exact ⟨q, by rw [hsub]; rfl⟩
    exact modSubLat_trans (modSubLat_symm h8) hq
  have hmodm : ∀ m : Nat, m = 2 ∨ m = 4 →
      ∀ lv, (m = 2 ∧ lv = 1 ∨ m = 4 ∧ lv = 3) →
      ModSubLat lv (unpackVec16Mod8 v48) (unpackVec16Mod8 (redModMod48 v48 m)) := by
    intro m hm lv hpair
    have hm_lt : ∀ a : Nat, (a % 8) % m < 8 := fun a => by
      rcases hm with rfl | rfl <;> omega
    have hred_eq : unpackVec16Mod8 (redModMod48 v48 m) =
        ⟨Int.ofNat ((v48 % 8) % m), Int.ofNat (((v48 / p3_1) % 8) % m),
         Int.ofNat (((v48 / p3_2) % 8) % m), Int.ofNat (((v48 / p3_3) % 8) % m),
         Int.ofNat (((v48 / p3_4) % 8) % m), Int.ofNat (((v48 / p3_5) % 8) % m),
         Int.ofNat (((v48 / p3_6) % 8) % m), Int.ofNat (((v48 / p3_7) % 8) % m),
         Int.ofNat (((v48 / p3_8) % 8) % m), Int.ofNat (((v48 / p3_9) % 8) % m),
         Int.ofNat (((v48 / p3_10) % 8) % m), Int.ofNat (((v48 / p3_11) % 8) % m),
         Int.ofNat (((v48 / p3_12) % 8) % m), Int.ofNat (((v48 / p3_13) % 8) % m),
         Int.ofNat (((v48 / p3_14) % 8) % m), Int.ofNat (((v48 / p3_15) % 8) % m)⟩ := by
      rw [redModMod48_eq]
      exact unpackVec16Mod8_packBase8 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _)
        (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _) (hm_lt _)
    have hd : divExactVec (Vec16I.sub (unpackVec16Mod8 v48) (unpackVec16Mod8 (redModMod48 v48 m))) (Int.ofNat m) = true := by
      apply divExactVec_sub_of_coord
      intro i
      rw [hred_eq, unpackVec16Mod8_eq]
      rcases i with ⟨iv, hiv⟩
      interval_cases iv <;> (
        simp only [Vec16I.get, Int.ofNat_eq_natCast]
        rcases hpair with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> omega)
    have hsp := divExactVec_spec hd
    rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact ⟨_, hsp.symm⟩
    · exact ⟨_, hsp.symm⟩
  match level with
  | 0 => exact hhm 1 (Or.inl rfl) 0 (Or.inl ⟨rfl, rfl⟩)
  | 1 => exact hmodm 2 (Or.inl rfl) 1 (Or.inl ⟨rfl, rfl⟩)
  | 2 => exact hhm 2 (Or.inr (Or.inl rfl)) 2 (Or.inr (Or.inl ⟨rfl, rfl⟩))
  | 3 => exact hmodm 4 (Or.inr rfl) 3 (Or.inr ⟨rfl, rfl⟩)
  | 4 => exact hhm 4 (Or.inr (Or.inr rfl)) 4 (Or.inr (Or.inr ⟨rfl, rfl⟩))
  | k + 5 =>
    unfold ModSubLat redLevel
    have h4 := hhm 4 (Or.inr (Or.inr rfl)) 4 (Or.inr (Or.inr ⟨rfl, rfl⟩))
    exact h4

private def checkShifts0Spec : Bool :=
  (List.range 256).all fun idx =>
    let b (k : Nat) : Nat := (idx / (2 ^ k)) % 2
    getShift 0 idx ==
      b 0 * p3_1 + b 1 * p3_2 + b 2 * p3_4 + b 3 * p3_7 +
      b 4 * p3_8 + b 5 * p3_11 + b 6 * p3_13 + b 7 * p3_14

private def checkShifts1Spec : Bool :=
  (List.range 256).all fun idx =>
    let b (k : Nat) : Int := Int.ofNat ((idx / (2 ^ k)) % 2)
    let q0 : Vec16I := ⟨b 0, 0, 0, b 1, 0, b 2, b 3, 0, 0, b 4, b 5, 0, b 6, 0, 0, b 7⟩
    divExactVec (Vec16I.sub (mulVecHM1 q0) (unpackVec16Mod8 (getShift 1 idx))) 2

private def checkShiftsScaleSpec : Bool :=
  (List.range 256).all fun idx =>
    (unpackVec16Mod8 (getShift 2 idx)).beq (Vec16I.smul 2 (unpackVec16Mod8 (getShift 0 idx))) &&
    (unpackVec16Mod8 (getShift 3 idx)).beq (Vec16I.smul 2 (unpackVec16Mod8 (getShift 1 idx))) &&
    (unpackVec16Mod8 (getShift 4 idx)).beq (Vec16I.smul 4 (unpackVec16Mod8 (getShift 0 idx)))

private theorem shifts0_spec_ok : checkShifts0Spec = true := by decide +kernel
private theorem shifts1_spec_ok : checkShifts1Spec = true := by decide +kernel
private theorem shiftsScale_spec_ok : checkShiftsScaleSpec = true := by decide +kernel

private theorem bits8_unpack (b0 b1 b2 b3 b4 b5 b6 b7 : Nat)
    (h0 : b0 < 2) (h1 : b1 < 2) (h2 : b2 < 2) (h3 : b3 < 2)
    (h4 : b4 < 2) (h5 : b5 < 2) (h6 : b6 < 2) (h7 : b7 < 2) :
    let idx := b0 + 2 * b1 + 4 * b2 + 8 * b3 + 16 * b4 + 32 * b5 + 64 * b6 + 128 * b7
    idx < 256 ∧
    (idx / 2 ^ 0) % 2 = b0 ∧ (idx / 2 ^ 1) % 2 = b1 ∧ (idx / 2 ^ 2) % 2 = b2 ∧ (idx / 2 ^ 3) % 2 = b3 ∧
    (idx / 2 ^ 4) % 2 = b4 ∧ (idx / 2 ^ 5) % 2 = b5 ∧ (idx / 2 ^ 6) % 2 = b6 ∧ (idx / 2 ^ 7) % 2 = b7 := by
  dsimp only
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

private theorem pack8_drop_zeros (a1 a2 a4 a7 a8 a11 a13 a14 p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 : Nat) :
    0 + a1 * p1 + a2 * p2 + 0 * p3 + a4 * p4 + 0 * p5 + 0 * p6 + a7 * p7 +
    a8 * p8 + 0 * p9 + 0 * p10 + a11 * p11 + 0 * p12 + a13 * p13 + a14 * p14 + 0 * p15 =
    a1 * p1 + a2 * p2 + a4 * p4 + a7 * p7 + a8 * p8 + a11 * p11 + a13 * p13 + a14 * p14 := by ring

private theorem exists_shift0 (y : Vec16I) :
    ∃ idx : Nat, idx < 256 ∧ ModSubLat 0 y (unpackVec16Mod8 (getShift 0 idx)) := by
  let v48 := packVec16Mod8 y
  have hv_red := redLevel_modSubLat 0 v48
  have hy_v : ModSubLat 0 y (unpackVec16Mod8 v48) :=
    modSubLat_of_mod8 0 (unpackVec16Mod8_pack_mod8 y)
  have hmod : ModSubLat 0 y (unpackVec16Mod8 (redModHM1Scale v48 1)) :=
    modSubLat_trans hy_v hv_red
  -- Extract the 8 bits of `redModHM1Scale v48 1` on `d2Cols` (and `0` on `d1Cols`)
  have hbits : ∃ idx : Nat, idx < 256 ∧ redModHM1Scale v48 1 = getShift 0 idx := by
    rw [redModHM1Scale_eq]
    dsimp only
    set x0 := v48 % 8; set x1 := (v48 / p3_1) % 8; set x2 := (v48 / p3_2) % 8; set x3 := (v48 / p3_3) % 8
    set x4 := (v48 / p3_4) % 8; set x5 := (v48 / p3_5) % 8; set x6 := (v48 / p3_6) % 8; set x7 := (v48 / p3_7) % 8
    set x8 := (v48 / p3_8) % 8; set x9 := (v48 / p3_9) % 8; set x10 := (v48 / p3_10) % 8; set x11 := (v48 / p3_11) % 8
    set x12 := (v48 / p3_12) % 8; set x13 := (v48 / p3_13) % 8; set x14 := (v48 / p3_14) % 8; set x15 := (v48 / p3_15) % 8
    set q15 := x15 / (1 * 1)
    set x7_1 := (x7 + 8 * q15 - (q15 * (1 * 1)) % 8) % 8
    set x11_1 := (x11 + 8 * q15 - (q15 * (1 * 1)) % 8) % 8
    set x13_1 := (x13 + 8 * q15 - (q15 * (1 * 1)) % 8) % 8
    set x14_1 := (x14 + 8 * q15 - (q15 * (1 * 1)) % 8) % 8
    set x15_1 := (x15 + 8 * q15 - (q15 * (1 * 1)) % 8) % 8
    set q14 := x14_1 / (2 * 1)
    set x14_2 := (x14_1 + 8 * q14 - (q14 * (2 * 1)) % 8) % 8
    set q13 := x13_1 / (2 * 1)
    set x13_2 := (x13_1 + 8 * q13 - (q13 * (2 * 1)) % 8) % 8
    set q12 := x12 / (1 * 1)
    set x4_1 := (x4 + 8 * q12 - (q12 * (1 * 1)) % 8) % 8
    set x8_1 := (x8 + 8 * q12 - (q12 * (1 * 1)) % 8) % 8
    set x12_1 := (x12 + 8 * q12 - (q12 * (1 * 1)) % 8) % 8
    set q11 := x11_1 / (2 * 1)
    set x11_2 := (x11_1 + 8 * q11 - (q11 * (2 * 1)) % 8) % 8
    set q10 := x10 / (1 * 1)
    set x2_1 := (x2 + 8 * q10 - (q10 * (1 * 1)) % 8) % 8
    set x8_2 := (x8_1 + 8 * q10 - (q10 * (1 * 1)) % 8) % 8
    set x10_1 := (x10 + 8 * q10 - (q10 * (1 * 1)) % 8) % 8
    set q9 := x9 / (1 * 1)
    set x1_1 := (x1 + 8 * q9 - (q9 * (1 * 1)) % 8) % 8
    set x8_3 := (x8_2 + 8 * q9 - (q9 * (1 * 1)) % 8) % 8
    set x9_1 := (x9 + 8 * q9 - (q9 * (1 * 1)) % 8) % 8
    set q8 := x8_3 / (2 * 1)
    set x8_4 := (x8_3 + 8 * q8 - (q8 * (2 * 1)) % 8) % 8
    set q7 := x7_1 / (2 * 1)
    set x7_2 := (x7_1 + 8 * q7 - (q7 * (2 * 1)) % 8) % 8
    set q6 := x6 / (1 * 1)
    set x2_2 := (x2_1 + 8 * q6 - (q6 * (1 * 1)) % 8) % 8
    set x4_2 := (x4_1 + 8 * q6 - (q6 * (1 * 1)) % 8) % 8
    set x6_1 := (x6 + 8 * q6 - (q6 * (1 * 1)) % 8) % 8
    set q5 := x5 / (1 * 1)
    set x1_2 := (x1_1 + 8 * q5 - (q5 * (1 * 1)) % 8) % 8
    set x4_3 := (x4_2 + 8 * q5 - (q5 * (1 * 1)) % 8) % 8
    set x5_1 := (x5 + 8 * q5 - (q5 * (1 * 1)) % 8) % 8
    set q4 := x4_3 / (2 * 1)
    set x4_4 := (x4_3 + 8 * q4 - (q4 * (2 * 1)) % 8) % 8
    set q3 := x3 / (1 * 1)
    set x1_3 := (x1_2 + 8 * q3 - (q3 * (1 * 1)) % 8) % 8
    set x2_3 := (x2_2 + 8 * q3 - (q3 * (1 * 1)) % 8) % 8
    set x3_1 := (x3 + 8 * q3 - (q3 * (1 * 1)) % 8) % 8
    set q2 := x2_3 / (2 * 1)
    set x2_4 := (x2_3 + 8 * q2 - (q2 * (2 * 1)) % 8) % 8
    set q1 := x1_3 / (2 * 1)
    set x1_4 := (x1_3 + 8 * q1 - (q1 * (2 * 1)) % 8) % 8
    set q0 := x0 / (1 * 1)
    set x0_1 := (x0 + 8 * q0 - (q0 * (1 * 1)) % 8) % 8
    have hz1 : ∀ a : Nat, a < 8 → (a + 8 * (a / (1 * 1)) - ((a / (1 * 1)) * (1 * 1)) % 8) % 8 = 0 :=
      fun a ha => by omega
    have hb2 : ∀ a : Nat, a < 8 → (a + 8 * (a / (2 * 1)) - ((a / (2 * 1)) * (2 * 1)) % 8) % 8 < 2 :=
      fun a ha => by omega
    have z0 : x0_1 = 0 := hz1 x0 (Nat.mod_lt _ (by decide))
    have z3 : x3_1 = 0 := hz1 x3 (Nat.mod_lt _ (by decide))
    have z5 : x5_1 = 0 := hz1 x5 (Nat.mod_lt _ (by decide))
    have z6 : x6_1 = 0 := hz1 x6 (Nat.mod_lt _ (by decide))
    have z9 : x9_1 = 0 := hz1 x9 (Nat.mod_lt _ (by decide))
    have z10 : x10_1 = 0 := hz1 x10 (Nat.mod_lt _ (by decide))
    have z12 : x12_1 = 0 := hz1 x12 (Nat.mod_lt _ (by decide))
    have z15 : x15_1 = 0 := hz1 x15 (Nat.mod_lt _ (by decide))
    have c1 : x1_4 < 2 := hb2 x1_3 (Nat.mod_lt _ (by decide))
    have c2 : x2_4 < 2 := hb2 x2_3 (Nat.mod_lt _ (by decide))
    have c4 : x4_4 < 2 := hb2 x4_3 (Nat.mod_lt _ (by decide))
    have c7 : x7_2 < 2 := hb2 x7_1 (Nat.mod_lt _ (by decide))
    have c8 : x8_4 < 2 := hb2 x8_3 (Nat.mod_lt _ (by decide))
    have c11 : x11_2 < 2 := hb2 x11_1 (Nat.mod_lt _ (by decide))
    have c13 : x13_2 < 2 := hb2 x13_1 (Nat.mod_lt _ (by decide))
    have c14 : x14_2 < 2 := hb2 x14_1 (Nat.mod_lt _ (by decide))
    let idx := x1_4 + 2 * x2_4 + 4 * x4_4 + 8 * x7_2 + 16 * x8_4 + 32 * x11_2 + 64 * x13_2 + 128 * x14_2
    rcases bits8_unpack x1_4 x2_4 x4_4 x7_2 x8_4 x11_2 x13_2 x14_2 c1 c2 c4 c7 c8 c11 c13 c14 with
      ⟨hidx, e0, e1, e2, e3, e4, e5, e6, e7⟩
    refine ⟨idx, hidx, ?_⟩
    have hsh := List.all_eq_true.mp shifts0_spec_ok idx (List.mem_range.mpr hidx)
    simp only [beq_iff_eq] at hsh
    rw [hsh, z0, z3, z5, z6, z9, z10, z12, z15, e0, e1, e2, e3, e4, e5, e6, e7]
    exact pack8_drop_zeros x1_4 x2_4 x4_4 x7_2 x8_4 x11_2 x13_2 x14_2
      p3_1 p3_2 p3_3 p3_4 p3_5 p3_6 p3_7 p3_8 p3_9 p3_10 p3_11 p3_12 p3_13 p3_14 p3_15
  rcases hbits with ⟨idx, hidx, heq⟩
  exact ⟨idx, hidx, by rwa [← heq]⟩

private theorem exists_shift1 (q : Vec16I) :
    ∃ idx : Nat, idx < 256 ∧ ModSubLat 1 (mulVecHM1 q) (unpackVec16Mod8 (getShift 1 idx)) := by
  let bit (z : Int) : Nat := ((z % 2 + 2) % 2).toNat
  have hbit_lt : ∀ z : Int, bit z < 2 := fun z => by dsimp only [bit]; omega
  let b0 := bit q.c0; let b1 := bit q.c3; let b2 := bit q.c5; let b3 := bit q.c6
  let b4 := bit q.c9; let b5 := bit q.c10; let b6 := bit q.c12; let b7 := bit q.c15
  let idx := b0 + 2 * b1 + 4 * b2 + 8 * b3 + 16 * b4 + 32 * b5 + 64 * b6 + 128 * b7
  rcases bits8_unpack b0 b1 b2 b3 b4 b5 b6 b7
    (hbit_lt q.c0) (hbit_lt q.c3) (hbit_lt q.c5) (hbit_lt q.c6)
    (hbit_lt q.c9) (hbit_lt q.c10) (hbit_lt q.c12) (hbit_lt q.c15) with
    ⟨hidx, e0, e1, e2, e3, e4, e5, e6, e7⟩
  refine ⟨idx, hidx, ?_⟩
  have hsh := List.all_eq_true.mp shifts1_spec_ok idx (List.mem_range.mpr hidx)
  let q0 : Vec16I := ⟨Int.ofNat ((idx / 2 ^ 0) % 2), 0, 0, Int.ofNat ((idx / 2 ^ 1) % 2),
    0, Int.ofNat ((idx / 2 ^ 2) % 2), Int.ofNat ((idx / 2 ^ 3) % 2), 0,
    0, Int.ofNat ((idx / 2 ^ 4) % 2), Int.ofNat ((idx / 2 ^ 5) % 2), 0,
    Int.ofNat ((idx / 2 ^ 6) % 2), 0, 0, Int.ofNat ((idx / 2 ^ 7) % 2)⟩
  have hq0_sh : ModSubLat 1 (mulVecHM1 q0) (unpackVec16Mod8 (getShift 1 idx)) :=
    ⟨_, (divExactVec_spec hsh).symm⟩
  have hq_q0 : ModSubLat 1 (mulVecHM1 q) (mulVecHM1 q0) := by
    have hpar : ∀ z : Int, (z - Int.ofNat (bit z)) % 2 = 0 := fun z => by
      dsimp only [bit]; simp only [Int.ofNat_eq_natCast]; omega
    have hdiv2 : divExactVec (Vec16I.sub (mulVecHM1 q) (mulVecHM1 q0)) 2 = true := by
      have p0 := hpar q.c0; have p3 := hpar q.c3; have p5 := hpar q.c5; have p6 := hpar q.c6
      have p9 := hpar q.c9; have p10 := hpar q.c10; have p12 := hpar q.c12; have p15 := hpar q.c15
      rw [mulVecHM1_coords q, mulVecHM1_coords q0]
      dsimp only [q0]
      rw [e0, e1, e2, e3, e4, e5, e6, e7]
      dsimp only [b0, b1, b2, b3, b4, b5, b6, b7]
      unfold divExactVec Vec16I.sub
      dsimp only
      simp only [Bool.and_eq_true, beq_iff_eq, Int.ofNat_eq_natCast] at p0 p3 p5 p6 p9 p10 p12 p15 ⊢
      clear hidx e0 e1 e2 e3 e4 e5 e6 e7 hsh hq0_sh q0 idx
      refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨by omega, by omega⟩, by omega⟩, by omega⟩, by omega⟩,
        by omega⟩, by omega⟩, by omega⟩, by omega⟩, by omega⟩, by omega⟩, by omega⟩,
        by omega⟩, by omega⟩, by omega⟩, by omega⟩
    exact ⟨_, (divExactVec_spec hdiv2).symm⟩
  exact modSubLat_trans hq_q0 hq0_sh

private def LevelPrev (level rep48 : Nat) (x : Vec16I) : Prop :=
  match level with
  | 0 => rep48 = 0
  | 1 => ModSubLat 0 x (unpackVec16Mod8 rep48)
  | 2 => ModSubLat 1 x (unpackVec16Mod8 rep48)
  | 3 => ModSubLat 2 x (unpackVec16Mod8 rep48)
  | _ => ModSubLat 3 x (unpackVec16Mod8 rep48)

private theorem exists_level_shift (level : Nat) (rep48 : Nat) (x : Vec16I)
    (hprev : LevelPrev level rep48 x) :
    ∃ idx : Nat, idx < 256 ∧
      ModSubLat level x (unpackVec16Mod8 (add48Mod8 rep48 (getShift level idx))) := by
  have hadd_mod : ∀ (lv r s : Nat) (u : Vec16I),
      ModSubLat lv (Vec16I.sub u (unpackVec16Mod8 r)) (unpackVec16Mod8 s) →
      ModSubLat lv u (unpackVec16Mod8 (add48Mod8 r s)) := by
    intro lv r s u hsub
    have hshift : ModSubLat lv u (Vec16I.add (unpackVec16Mod8 r) (unpackVec16Mod8 s)) := by
      have hid : Vec16I.sub u (Vec16I.add (unpackVec16Mod8 r) (unpackVec16Mod8 s)) =
          Vec16I.sub (Vec16I.sub u (unpackVec16Mod8 r)) (unpackVec16Mod8 s) :=
        vec16I_sub_add_right _ _ _
      unfold ModSubLat at hsub ⊢
      match lv with
      | 0 => rwa [hid]
      | 1 => rwa [hid]
      | 2 => rwa [hid]
      | 3 => rwa [hid]
      | _ + 4 => rwa [hid]
    exact modSubLat_trans hshift (modSubLat_of_mod8 lv (add48Mod8_spec r s))
  unfold LevelPrev at hprev
  match level with
  | 0 =>
    subst hprev
    rcases exists_shift0 x with ⟨idx, hidx, h0⟩
    refine ⟨idx, hidx, hadd_mod 0 0 (getShift 0 idx) x ?_⟩
    have hz : Vec16I.sub x (unpackVec16Mod8 0) = x := by
      cases x; unfold Vec16I.sub unpackVec16Mod8; simp
    rwa [hz]
  | 1 =>
    rcases hprev with ⟨q, hq⟩
    rcases exists_shift1 q with ⟨idx, hidx, h1⟩
    refine ⟨idx, hidx, hadd_mod 1 rep48 (getShift 1 idx) x ?_⟩
    rwa [hq]
  | 2 =>
    rcases hprev with ⟨y, hy⟩
    rcases exists_shift0 y with ⟨idx, hidx, ⟨q, hq⟩⟩
    refine ⟨idx, hidx, hadd_mod 2 rep48 (getShift 2 idx) x ?_⟩
    have hsc := List.all_eq_true.mp shiftsScale_spec_ok idx (List.mem_range.mpr hidx)
    simp only [Bool.and_eq_true] at hsc
    have h2eq := Vec16I.eq_of_beq hsc.1.1
    rw [hy, h2eq]
    refine ⟨q, ?_⟩
    rw [vec16I_sub_smul, hq]
  | 3 =>
    rcases hprev with ⟨q, hq⟩
    rcases exists_shift1 q with ⟨idx, hidx, ⟨r, hr⟩⟩
    refine ⟨idx, hidx, hadd_mod 3 rep48 (getShift 3 idx) x ?_⟩
    have hsc := List.all_eq_true.mp shiftsScale_spec_ok idx (List.mem_range.mpr hidx)
    simp only [Bool.and_eq_true] at hsc
    have h3eq := Vec16I.eq_of_beq hsc.1.2
    rw [hq, h3eq]
    refine ⟨r, ?_⟩
    rw [vec16I_sub_smul, hr, vec16I_smul_mul]; rfl
  | n + 4 =>
    rcases hprev with ⟨y, hy⟩
    rcases exists_shift0 y with ⟨idx, hidx, ⟨q, hq⟩⟩
    refine ⟨idx, hidx, hadd_mod (n + 4) rep48 (getShift (n + 4) idx) x ?_⟩
    have hsc := List.all_eq_true.mp shiftsScale_spec_ok idx (List.mem_range.mpr hidx)
    simp only [Bool.and_eq_true] at hsc
    have h4eq := Vec16I.eq_of_beq hsc.2
    have hg4 : getShift (n + 4) idx = getShift 4 idx := by unfold getShift; rfl
    rw [hy, hg4, h4eq]
    refine ⟨q, ?_⟩
    rw [vec16I_sub_smul, hq]

/-! ### 5. Base Generators, Pure-`Nat` `A8` Product DAG, Composed `AutMap` & 5-Level Spanning Forest -/

private theorem eqTVec16Nat_eq {a b : TVec16 Nat} (h : eqTVec16Nat a b = true) : a = b := by
  cases a; cases b
  unfold eqTVec16Nat at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩,
    h8⟩, h9⟩, h10⟩, h11⟩, h12⟩, h13⟩, h14⟩, h15⟩
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]

private theorem baseGen_parts {idx : Nat} (hidx : idx < baseGenLen) :
    checkAutEntry (getBaseAut idx) = true ∧
    getBaseInv idx < baseGenLen ∧
    checkM4Transpose (getBaseAut idx).m4 (getBaseAut (getBaseInv idx)).m4 = true ∧
    (getBaseAut idx).a8 = getPoolA8 idx := by
  have h := baseGens_all_ok idx hidx
  unfold checkBaseGen at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, eqTVec16Nat_eq h.2⟩

private theorem applyAutTR_of_m4Transpose {m1 m2 : TVec16 Nat}
    (ht : checkM4Transpose m1 m2 = true) (x : Fin 16 → ℝ) :
    applyAutTR (unpackM4 m2) x = applyAutR (unpackM4 m1) x := by
  unfold checkM4Transpose at ht
  have hrc : ∀ r c, r < 16 → c < 16 →
      ((unpackM4 m1).get r).getNat c = ((unpackM4 m2).get c).getNat r := by
    intro r c hr hc
    have h1 := List.all_eq_true.mp ht r (List.mem_range.mpr hr)
    have h2 := List.all_eq_true.mp h1 c (List.mem_range.mpr hc)
    exact beq_iff_eq.mp h2
  funext i
  unfold applyAutTR applyAutR
  congr 1
  have hvec : colOf16 (unpackM4 m2) i.val = (unpackM4 m1).get i.val := by
    have hget : ∀ c, c < 16 → (colOf16 (unpackM4 m2) i.val).getNat c = ((unpackM4 m1).get i.val).getNat c := by
      intro c hc
      have h := (hrc i.val c i.isLt hc).symm
      interval_cases c <;> exact h
    cases hv : (unpackM4 m1).get i.val
    unfold colOf16
    congr 1
    · have := hget 0 (by omega); rw [hv] at this; exact this
    · have := hget 1 (by omega); rw [hv] at this; exact this
    · have := hget 2 (by omega); rw [hv] at this; exact this
    · have := hget 3 (by omega); rw [hv] at this; exact this
    · have := hget 4 (by omega); rw [hv] at this; exact this
    · have := hget 5 (by omega); rw [hv] at this; exact this
    · have := hget 6 (by omega); rw [hv] at this; exact this
    · have := hget 7 (by omega); rw [hv] at this; exact this
    · have := hget 8 (by omega); rw [hv] at this; exact this
    · have := hget 9 (by omega); rw [hv] at this; exact this
    · have := hget 10 (by omega); rw [hv] at this; exact this
    · have := hget 11 (by omega); rw [hv] at this; exact this
    · have := hget 12 (by omega); rw [hv] at this; exact this
    · have := hget 13 (by omega); rw [hv] at this; exact this
    · have := hget 14 (by omega); rw [hv] at this; exact this
    · have := hget 15 (by omega); rw [hv] at this; exact this
  rw [hvec]

private theorem applyAutB16_baseInv_left {idx : Nat} (hidx : idx < baseGenLen) (c : Vec16I) :
    applyAutB16 (getBaseAut (getBaseInv idx)) (applyAutB16 (getBaseAut idx) c) = c := by
  rcases baseGen_parts hidx with ⟨hOk, hInvLt, hTrans, _⟩
  rcases baseGen_parts hInvLt with ⟨hInvOk, _, _, _⟩
  let e := getBaseAut idx
  let eInv := getBaseAut (getBaseInv idx)
  let m := unpackM4 e.m4
  let mInv := unpackM4 eInv.m4
  have hreal_step : ∀ (e' : AutEntry) (he' : checkAutEntry e' = true) (u : Vec16I),
      (fun i => ((mulVecB16 (applyAutB16 e' u)).get i : ℝ)) =
        applyAutR (unpackM4 e'.m4) (fun i => ((mulVecB16 u).get i : ℝ)) := by
    intro e' he' u
    funext i
    rw [applyAutR_of_vec]
    dsimp only
    have hdiv := (aut_preserves_BW16 he' (mulVecB16_inBW16 u)).1
    have h4 := divExactVec_spec hdiv
    rw [applyAutB16_spec he' u]
    have hg := vec16I_smul4_get_R h4 i
    rw [hg]; ring
  have hreal : (fun i => ((mulVecB16 (applyAutB16 eInv (applyAutB16 e c))).get i : ℝ)) =
      (fun i => ((mulVecB16 c).get i : ℝ)) := by
    rw [hreal_step eInv hInvOk, hreal_step e hOk, ← applyAutTR_of_m4Transpose hTrans,
        applyAutR_applyAutTR (autEntry_parts hInvOk).2.1]
  have hb16 : mulVecB16 (applyAutB16 eInv (applyAutB16 e c)) = mulVecB16 c := by
    cases h1 : mulVecB16 (applyAutB16 eInv (applyAutB16 e c))
    cases h2 : mulVecB16 c
    rw [h1, h2] at hreal
    congr 1
    · exact_mod_cast congrFun hreal 0
    · exact_mod_cast congrFun hreal 1
    · exact_mod_cast congrFun hreal 2
    · exact_mod_cast congrFun hreal 3
    · exact_mod_cast congrFun hreal 4
    · exact_mod_cast congrFun hreal 5
    · exact_mod_cast congrFun hreal 6
    · exact_mod_cast congrFun hreal 7
    · exact_mod_cast congrFun hreal 8
    · exact_mod_cast congrFun hreal 9
    · exact_mod_cast congrFun hreal 10
    · exact_mod_cast congrFun hreal 11
    · exact_mod_cast congrFun hreal 12
    · exact_mod_cast congrFun hreal 13
    · exact_mod_cast congrFun hreal 14
    · exact_mod_cast congrFun hreal 15
  apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
  rw [← mulVecB16Inv4_mulVecB16, ← mulVecB16Inv4_mulVecB16, hb16]

private theorem mulA8RowMod8_valid (rowA : Nat) (b : TVec16 Nat) :
    checkA8RowValid (mulA8RowMod8 rowA b) = true := by
  rw [mulA8RowMod8_eq]
  dsimp only
  set s :=
    (rowA % 1024) * b.e0 + ((rowA / p10_1) % 1024) * b.e1 + ((rowA / p10_2) % 1024) * b.e2 + ((rowA / p10_3) % 1024) * b.e3 +
    ((rowA / p10_4) % 1024) * b.e4 + ((rowA / p10_5) % 1024) * b.e5 + ((rowA / p10_6) % 1024) * b.e6 + ((rowA / p10_7) % 1024) * b.e7 +
    ((rowA / p10_8) % 1024) * b.e8 + ((rowA / p10_9) % 1024) * b.e9 + ((rowA / p10_10) % 1024) * b.e10 + ((rowA / p10_11) % 1024) * b.e11 +
    ((rowA / p10_12) % 1024) * b.e12 + ((rowA / p10_13) % 1024) * b.e13 + ((rowA / p10_14) % 1024) * b.e14 + (rowA / p10_15) * b.e15
  let f : Fin 16 → Nat := fun j =>
    match j.val with
    | 0 => s % 8 | 1 => (s / p10_1) % 8 | 2 => (s / p10_2) % 8 | 3 => (s / p10_3) % 8
    | 4 => (s / p10_4) % 8 | 5 => (s / p10_5) % 8 | 6 => (s / p10_6) % 8 | 7 => (s / p10_7) % 8
    | 8 => (s / p10_8) % 8 | 9 => (s / p10_9) % 8 | 10 => (s / p10_10) % 8 | 11 => (s / p10_11) % 8
    | 12 => (s / p10_12) % 8 | 13 => (s / p10_13) % 8 | 14 => (s / p10_14) % 8 | _ => (s / p10_15) % 8
  have hf_lt8 : ∀ j : Fin 16, f j < 8 := fun j => by
    rcases j with ⟨jv, hjv⟩; interval_cases jv <;> exact Nat.mod_lt _ (by omega)
  have hf_lt : ∀ j : Fin 16, f j < 1024 := fun j => Nat.lt_trans (hf_lt8 j) (by omega)
  have hp := p10_pow_eq
  have hpb :
      (s % 8) + ((s / p10_1) % 8) * p10_1 + ((s / p10_2) % 8) * p10_2 + ((s / p10_3) % 8) * p10_3 +
      ((s / p10_4) % 8) * p10_4 + ((s / p10_5) % 8) * p10_5 + ((s / p10_6) % 8) * p10_6 + ((s / p10_7) % 8) * p10_7 +
      ((s / p10_8) % 8) * p10_8 + ((s / p10_9) % 8) * p10_9 + ((s / p10_10) % 8) * p10_10 + ((s / p10_11) % 8) * p10_11 +
      ((s / p10_12) % 8) * p10_12 + ((s / p10_13) % 8) * p10_13 + ((s / p10_14) % 8) * p10_14 + ((s / p10_15) % 8) * p10_15 =
      packBase10 f := by
    unfold packBase10
    rw [show f 0 = s % 8 from rfl, show f 1 = (s / p10_1) % 8 from rfl,
        show f 2 = (s / p10_2) % 8 from rfl, show f 3 = (s / p10_3) % 8 from rfl,
        show f 4 = (s / p10_4) % 8 from rfl, show f 5 = (s / p10_5) % 8 from rfl,
        show f 6 = (s / p10_6) % 8 from rfl, show f 7 = (s / p10_7) % 8 from rfl,
        show f 8 = (s / p10_8) % 8 from rfl, show f 9 = (s / p10_9) % 8 from rfl,
        show f 10 = (s / p10_10) % 8 from rfl, show f 11 = (s / p10_11) % 8 from rfl,
        show f 12 = (s / p10_12) % 8 from rfl, show f 13 = (s / p10_13) % 8 from rfl,
        show f 14 = (s / p10_14) % 8 from rfl, show f 15 = (s / p10_15) % 8 from rfl]
    conv_lhs =>
      rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    conv_rhs =>
      rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
  have htop : packBase10 f / 1024 ^ 15 = f 15 := packBase10_top f hf_lt
  rw [hpb, checkA8RowValid_eq]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
      hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2, htop]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, hf_lt8 15⟩
  · have h := packBase10_lane_nat f hf_lt 0 (by decide)
    rw [Nat.pow_zero, Nat.div_one] at h; rw [h]; exact hf_lt8 0
  · have h := packBase10_lane_nat f hf_lt 1 (by decide)
    rw [Nat.pow_one] at h; rw [h]; exact hf_lt8 1
  · rw [packBase10_lane_nat f hf_lt 2 (by decide)]; exact hf_lt8 2
  · rw [packBase10_lane_nat f hf_lt 3 (by decide)]; exact hf_lt8 3
  · rw [packBase10_lane_nat f hf_lt 4 (by decide)]; exact hf_lt8 4
  · rw [packBase10_lane_nat f hf_lt 5 (by decide)]; exact hf_lt8 5
  · rw [packBase10_lane_nat f hf_lt 6 (by decide)]; exact hf_lt8 6
  · rw [packBase10_lane_nat f hf_lt 7 (by decide)]; exact hf_lt8 7
  · rw [packBase10_lane_nat f hf_lt 8 (by decide)]; exact hf_lt8 8
  · rw [packBase10_lane_nat f hf_lt 9 (by decide)]; exact hf_lt8 9
  · rw [packBase10_lane_nat f hf_lt 10 (by decide)]; exact hf_lt8 10
  · rw [packBase10_lane_nat f hf_lt 11 (by decide)]; exact hf_lt8 11
  · rw [packBase10_lane_nat f hf_lt 12 (by decide)]; exact hf_lt8 12
  · rw [packBase10_lane_nat f hf_lt 13 (by decide)]; exact hf_lt8 13
  · rw [packBase10_lane_nat f hf_lt 14 (by decide)]; exact hf_lt8 14

private theorem mulA8RowMod8_spec {rowA : Nat} {b : TVec16 Nat}
    (ha : checkA8RowValid rowA = true)
    (hb : ∀ i, i < 16 → checkA8RowValid (b.get i) = true) :
    ∃ t : Vec16I,
      Vec16I.sub (mulRowMat16 (unpackA8Row rowA) (unpackA8Mat b))
        (unpackA8Row (mulA8RowMod8 rowA b)) = Vec16I.smul 8 t := by
  let v48 := packVec16Mod8 (unpackA8Row rowA)
  rw [checkA8RowValid_eq] at ha
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ha
  have hu_eq : unpackVec16Mod8 v48 = unpackA8Row rowA := by
    dsimp only [v48]
    rw [unpackVec16Mod8_packVec16Mod8, unpackA8Row_eq]
    have hnorm : ∀ d : Nat, d < 8 → ((Int.ofNat d % 8 + 8) % 8).toNat = d := fun d hd => by
      simp only [Int.ofNat_eq_natCast]; omega
    dsimp only
    rw [hnorm _ ha.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.1.2,
        hnorm _ ha.1.1.1.1.2,
        hnorm _ ha.1.1.1.2,
        hnorm _ ha.1.1.2,
        hnorm _ ha.1.2,
        hnorm _ ha.2]
  have hres_eq : unpackVec16Mod8 (mulVecA8Mod8 v48 b) = unpackA8Row (mulA8RowMod8 rowA b) := by
    have hdv : (v48 % 8) = rowA % 1024 ∧
        ((v48 / p3_1) % 8) = (rowA / p10_1) % 1024 ∧
        ((v48 / p3_2) % 8) = (rowA / p10_2) % 1024 ∧
        ((v48 / p3_3) % 8) = (rowA / p10_3) % 1024 ∧
        ((v48 / p3_4) % 8) = (rowA / p10_4) % 1024 ∧
        ((v48 / p3_5) % 8) = (rowA / p10_5) % 1024 ∧
        ((v48 / p3_6) % 8) = (rowA / p10_6) % 1024 ∧
        ((v48 / p3_7) % 8) = (rowA / p10_7) % 1024 ∧
        ((v48 / p3_8) % 8) = (rowA / p10_8) % 1024 ∧
        ((v48 / p3_9) % 8) = (rowA / p10_9) % 1024 ∧
        ((v48 / p3_10) % 8) = (rowA / p10_10) % 1024 ∧
        ((v48 / p3_11) % 8) = (rowA / p10_11) % 1024 ∧
        ((v48 / p3_12) % 8) = (rowA / p10_12) % 1024 ∧
        ((v48 / p3_13) % 8) = (rowA / p10_13) % 1024 ∧
        ((v48 / p3_14) % 8) = (rowA / p10_14) % 1024 ∧
        ((v48 / p3_15) % 8) = rowA / p10_15 := by
      rw [unpackVec16Mod8_eq, unpackA8Row_eq] at hu_eq
      injection hu_eq with h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15
      exact ⟨Int.ofNat.inj h0, Int.ofNat.inj h1, Int.ofNat.inj h2, Int.ofNat.inj h3,
        Int.ofNat.inj h4, Int.ofNat.inj h5, Int.ofNat.inj h6, Int.ofNat.inj h7,
        Int.ofNat.inj h8, Int.ofNat.inj h9, Int.ofNat.inj h10, Int.ofNat.inj h11,
        Int.ofNat.inj h12, Int.ofNat.inj h13, Int.ofNat.inj h14, Int.ofNat.inj h15⟩
    rcases hdv with ⟨d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15⟩
    rw [mulVecA8Mod8_eq, mulA8RowMod8_eq]
    dsimp only
    rw [d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15]
    set s :=
      (rowA % 1024) * b.e0 + ((rowA / p10_1) % 1024) * b.e1 + ((rowA / p10_2) % 1024) * b.e2 + ((rowA / p10_3) % 1024) * b.e3 +
      ((rowA / p10_4) % 1024) * b.e4 + ((rowA / p10_5) % 1024) * b.e5 + ((rowA / p10_6) % 1024) * b.e6 + ((rowA / p10_7) % 1024) * b.e7 +
      ((rowA / p10_8) % 1024) * b.e8 + ((rowA / p10_9) % 1024) * b.e9 + ((rowA / p10_10) % 1024) * b.e10 + ((rowA / p10_11) % 1024) * b.e11 +
      ((rowA / p10_12) % 1024) * b.e12 + ((rowA / p10_13) % 1024) * b.e13 + ((rowA / p10_14) % 1024) * b.e14 + (rowA / p10_15) * b.e15
    let f : Fin 16 → Nat := fun j =>
      match j.val with
      | 0 => s % 8 | 1 => (s / p10_1) % 8 | 2 => (s / p10_2) % 8 | 3 => (s / p10_3) % 8
      | 4 => (s / p10_4) % 8 | 5 => (s / p10_5) % 8 | 6 => (s / p10_6) % 8 | 7 => (s / p10_7) % 8
      | 8 => (s / p10_8) % 8 | 9 => (s / p10_9) % 8 | 10 => (s / p10_10) % 8 | 11 => (s / p10_11) % 8
      | 12 => (s / p10_12) % 8 | 13 => (s / p10_13) % 8 | 14 => (s / p10_14) % 8 | _ => (s / p10_15) % 8
    have hf_lt8 : ∀ j : Fin 16, f j < 8 := fun j => by
      rcases j with ⟨jv, hjv⟩; interval_cases jv <;> exact Nat.mod_lt _ (by omega)
    have hf_lt : ∀ j : Fin 16, f j < 1024 := fun j => Nat.lt_trans (hf_lt8 j) (by omega)
    have hp := p10_pow_eq
    have hpb :
        (s % 8) + ((s / p10_1) % 8) * p10_1 + ((s / p10_2) % 8) * p10_2 + ((s / p10_3) % 8) * p10_3 +
        ((s / p10_4) % 8) * p10_4 + ((s / p10_5) % 8) * p10_5 + ((s / p10_6) % 8) * p10_6 + ((s / p10_7) % 8) * p10_7 +
        ((s / p10_8) % 8) * p10_8 + ((s / p10_9) % 8) * p10_9 + ((s / p10_10) % 8) * p10_10 + ((s / p10_11) % 8) * p10_11 +
        ((s / p10_12) % 8) * p10_12 + ((s / p10_13) % 8) * p10_13 + ((s / p10_14) % 8) * p10_14 + ((s / p10_15) % 8) * p10_15 =
        packBase10 f := by
      unfold packBase10
      rw [show f 0 = s % 8 from rfl, show f 1 = (s / p10_1) % 8 from rfl,
          show f 2 = (s / p10_2) % 8 from rfl, show f 3 = (s / p10_3) % 8 from rfl,
          show f 4 = (s / p10_4) % 8 from rfl, show f 5 = (s / p10_5) % 8 from rfl,
          show f 6 = (s / p10_6) % 8 from rfl, show f 7 = (s / p10_7) % 8 from rfl,
          show f 8 = (s / p10_8) % 8 from rfl, show f 9 = (s / p10_9) % 8 from rfl,
          show f 10 = (s / p10_10) % 8 from rfl, show f 11 = (s / p10_11) % 8 from rfl,
          show f 12 = (s / p10_12) % 8 from rfl, show f 13 = (s / p10_13) % 8 from rfl,
          show f 14 = (s / p10_14) % 8 from rfl, show f 15 = (s / p10_15) % 8 from rfl]
      conv_lhs =>
        rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
      conv_rhs =>
        rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
            hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2]
    have htop : packBase10 f / 1024 ^ 15 = f 15 := packBase10_top f hf_lt
    rw [hpb, unpackVec16Mod8_packBase8 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega))
      (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)) (Nat.mod_lt _ (by omega)),
      unpackA8Row_eq]
    have e0 : packBase10 f % 1024 = f 0 := by
      have h := packBase10_lane_nat f hf_lt 0 (by decide)
      rw [Nat.pow_zero, Nat.div_one] at h; exact h
    have e1 : (packBase10 f / 1024) % 1024 = f 1 := by
      have h := packBase10_lane_nat f hf_lt 1 (by decide)
      rw [Nat.pow_one] at h; exact h
    have e2 := packBase10_lane_nat f hf_lt 2 (by decide)
    have e3 := packBase10_lane_nat f hf_lt 3 (by decide)
    have e4 := packBase10_lane_nat f hf_lt 4 (by decide)
    have e5 := packBase10_lane_nat f hf_lt 5 (by decide)
    have e6 := packBase10_lane_nat f hf_lt 6 (by decide)
    have e7 := packBase10_lane_nat f hf_lt 7 (by decide)
    have e8 := packBase10_lane_nat f hf_lt 8 (by decide)
    have e9 := packBase10_lane_nat f hf_lt 9 (by decide)
    have e10 := packBase10_lane_nat f hf_lt 10 (by decide)
    have e11 := packBase10_lane_nat f hf_lt 11 (by decide)
    have e12 := packBase10_lane_nat f hf_lt 12 (by decide)
    have e13 := packBase10_lane_nat f hf_lt 13 (by decide)
    have e14 := packBase10_lane_nat f hf_lt 14 (by decide)
    conv_rhs =>
      rw [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2.1, hp.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.1,
          hp.2.2.2.2.2.2.2.2.2.2.2.2.2.1, hp.2.2.2.2.2.2.2.2.2.2.2.2.2.2,
          htop, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14]
    rfl
  rcases mulVecA8Mod8_spec v48 b hb with ⟨t, ht⟩
  rw [hu_eq, hres_eq] at ht
  exact ⟨t, ht⟩

/-- A composed element of `Aut(BW₁₆)` represented as a list of valid base-generator indices `< baseGenLen`.
    Composition order: `applyAutMapR (mid :: rest) x = applyAutR (getBaseAut mid) (applyAutMapR rest x)`. -/
abbrev AutMap := List Nat

def AutMapValid (g : AutMap) : Prop := ∀ mid ∈ g, mid < baseGenLen

noncomputable def applyAutMapR (g : AutMap) (x : Fin 16 → ℝ) : Fin 16 → ℝ :=
  match g with
  | [] => x
  | mid :: rest => applyAutR (unpackM4 (getBaseAut mid).m4) (applyAutMapR rest x)

noncomputable def applyAutMapTR (g : AutMap) (x : Fin 16 → ℝ) : Fin 16 → ℝ :=
  match g with
  | [] => x
  | mid :: rest => applyAutMapTR rest (applyAutTR (unpackM4 (getBaseAut mid).m4) x)

def applyAutMapB16 (g : AutMap) (c : Vec16I) : Vec16I :=
  match g with
  | [] => c
  | mid :: rest => applyAutB16 (getBaseAut mid) (applyAutMapB16 rest c)

def invAutMap (g : AutMap) : AutMap := (g.map getBaseInv).reverse

private theorem applyAutMapR_append (g1 g2 : AutMap) (x : Fin 16 → ℝ) :
    applyAutMapR (g1 ++ g2) x = applyAutMapR g1 (applyAutMapR g2 x) := by
  induction g1 with
  | nil => rfl
  | cons mid rest ih => simp only [List.cons_append, applyAutMapR, ih]

private theorem applyAutMapB16_append (g1 g2 : AutMap) (c : Vec16I) :
    applyAutMapB16 (g1 ++ g2) c = applyAutMapB16 g1 (applyAutMapB16 g2 c) := by
  induction g1 with
  | nil => rfl
  | cons mid rest ih => simp only [List.cons_append, applyAutMapB16, ih]

private theorem autMapValid_append {g1 g2 : AutMap} (h1 : AutMapValid g1) (h2 : AutMapValid g2) :
    AutMapValid (g1 ++ g2) := by
  intro m hm
  rcases List.mem_append.mp hm with ha | hb
  · exact h1 m ha
  · exact h2 m hb

private theorem invAutMap_valid {g : AutMap} (hg : AutMapValid g) :
    AutMapValid (invAutMap g) := by
  intro m hm
  unfold invAutMap at hm
  rw [List.mem_reverse, List.mem_map] at hm
  rcases hm with ⟨k, hk, rfl⟩
  exact (baseGen_parts (hg k hk)).2.1

private theorem applyAutMapB16_inv {g : AutMap} (hg : AutMapValid g) (c : Vec16I) :
    applyAutMapB16 (invAutMap g) (applyAutMapB16 g c) = c := by
  induction g generalizing c with
  | nil => rfl
  | cons mid rest ih =>
    have hmid := hg mid (List.mem_cons_self ..)
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    unfold invAutMap
    simp only [List.map_cons, List.reverse_cons, applyAutMapB16_append, applyAutMapB16]
    rw [applyAutB16_baseInv_left hmid]
    exact ih hrest c

private theorem applyAutMapB16_preserves_ModSubLat {g : AutMap} (hg : AutMapValid g)
    (level : Nat) {x y : Vec16I} (h : ModSubLat level x y) :
    ModSubLat level (applyAutMapB16 g x) (applyAutMapB16 g y) := by
  induction g with
  | nil => exact h
  | cons mid rest ih =>
    have hmid := (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    exact applyAutB16_preserves_ModSubLat hmid level (ih hrest)

private theorem applyAutMapB16_mod8 {g : AutMap} (hg : AutMapValid g)
    {x y : Vec16I} (h8 : ∃ t : Vec16I, Vec16I.sub x y = Vec16I.smul 8 t) :
    ∃ t : Vec16I, Vec16I.sub (applyAutMapB16 g x) (applyAutMapB16 g y) = Vec16I.smul 8 t := by
  rcases h8 with ⟨t, ht⟩
  induction g generalizing t with
  | nil => exact ⟨t, ht⟩
  | cons mid rest ih =>
    have hmid := (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    rcases ih hrest t ht with ⟨t', ht'⟩
    refine ⟨applyAutB16 (getBaseAut mid) t', ?_⟩
    simp only [applyAutMapB16]
    rw [← applyAutB16_sub hmid, ht', applyAutB16_smul hmid]

private theorem applyAutMapR_applyAutMapTR {g : AutMap} (hg : AutMapValid g) (x : Fin 16 → ℝ) :
    applyAutMapR g (applyAutMapTR g x) = x := by
  induction g generalizing x with
  | nil => rfl
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    simp only [applyAutMapR, applyAutMapTR]
    rw [ih hrest, applyAutR_applyAutTR (autEntry_parts hmid).2.1]

private theorem normSqR_applyAutMapR {g : AutMap} (hg : AutMapValid g) (x : Fin 16 → ℝ) :
    normSqR (applyAutMapR g x) = normSqR x := by
  induction g with
  | nil => rfl
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    simp only [applyAutMapR]
    rw [normSqR_applyAutR (autEntry_parts hmid).2.1, ih hrest]

private theorem applyAutMapR_add (g : AutMap) (x y : Fin 16 → ℝ) :
    applyAutMapR g (fun i => x i + y i) = fun i => applyAutMapR g x i + applyAutMapR g y i := by
  induction g with
  | nil => rfl
  | cons mid rest ih => simp only [applyAutMapR, ih, applyAutR_add]

private theorem applyAutMapR_sub (g : AutMap) (x y : Fin 16 → ℝ) :
    applyAutMapR g (fun i => x i - y i) = fun i => applyAutMapR g x i - applyAutMapR g y i := by
  induction g with
  | nil => rfl
  | cons mid rest ih => simp only [applyAutMapR, ih, applyAutR_sub]

private theorem autMap_preserves_InVoronoiL5 {g : AutMap} (hg : AutMapValid g)
    {δ : Fin 16 → ℝ} (hV : InVoronoiL5 δ) :
    InVoronoiL5 (applyAutMapR g δ) := by
  induction g with
  | nil => exact hV
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    exact aut_preserves_InVoronoiL5 hmid (ih hrest)

private theorem autMapT_preserves_InBW16Dual {g : AutMap} (hg : AutMapValid g)
    {y : Fin 16 → ℝ} (hy : InBW16Dual y) :
    InBW16Dual (applyAutMapTR g y) := by
  induction g generalizing y with
  | nil => exact hy
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    exact ih hrest (autT_preserves_InBW16Dual hmid hy)

private theorem blochHessianQuad_applyAutMapR {g : AutMap} (hg : AutMapValid g)
    (k u : Fin 16 → ℝ) :
    blochHessianQuad bw16R8Half bw16R12Half (applyAutMapR g k) (applyAutMapR g u) =
      blochHessianQuad bw16R8Half bw16R12Half k u := by
  induction g with
  | nil => rfl
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    simp only [applyAutMapR]
    rw [blochHessianQuad_applyAutR hmid, ih hrest]

private theorem applyAutMapR_mulVecB16_div16 {g : AutMap} (hg : AutMapValid g) (c : Vec16I) :
    applyAutMapR g (fun i => ((mulVecB16 c).get i : ℝ) / 16) =
      fun i => ((mulVecB16 (applyAutMapB16 g c)).get i : ℝ) / 16 := by
  induction g with
  | nil => rfl
  | cons mid rest ih =>
    have hmid : checkAutEntry (getBaseAut mid) = true :=
      (baseGen_parts (hg mid (List.mem_cons_self ..))).1
    have hrest : AutMapValid rest := fun m hm => hg m (List.mem_cons_of_mem _ hm)
    simp only [applyAutMapR, applyAutMapB16]
    rw [ih hrest]
    let c' := applyAutMapB16 rest c
    let e := getBaseAut mid
    let m := unpackM4 e.m4
    funext i
    have hsc : applyAutR m (fun j => ((mulVecB16 c').get j : ℝ) / 16) i =
        applyAutR m (fun j => ((mulVecB16 c').get j : ℝ)) i / 16 := by
      unfold applyAutR; rw [dot16R_div_right]; ring
    rw [hsc, applyAutR_of_vec]
    dsimp only
    have hdiv := (aut_preserves_BW16 hmid (mulVecB16_inBW16 c')).1
    have h4 := divExactVec_spec hdiv
    have hg4 := vec16I_smul4_get_R h4 i
    rw [hg4, ← applyAutB16_spec hmid c']
    dsimp only [e, c']
    ring

private theorem mod8_trans {x y z : Vec16I}
    (h1 : ∃ t, Vec16I.sub x y = Vec16I.smul 8 t)
    (h2 : ∃ t, Vec16I.sub y z = Vec16I.smul 8 t) :
    ∃ t, Vec16I.sub x z = Vec16I.smul 8 t := by
  rcases h1 with ⟨t1, ht1⟩; rcases h2 with ⟨t2, ht2⟩
  exact ⟨Vec16I.add t1 t2, by rw [vec16I_sub_trans x y z, ht1, ht2, vec16I_smul_add_right]⟩

private theorem mod8_symm {x y : Vec16I}
    (h : ∃ t, Vec16I.sub x y = Vec16I.smul 8 t) :
    ∃ t, Vec16I.sub y x = Vec16I.smul 8 t := by
  rcases h with ⟨t, ht⟩
  refine ⟨Vec16I.neg t, ?_⟩
  rw [vec16I_sub_symm, ht]; cases t; unfold Vec16I.neg Vec16I.smul; congr 1 <;> ring

private theorem mulRowMat16_mod8 {x y : Vec16I} (M : TVec16 Vec16I)
    (h : ∃ t, Vec16I.sub x y = Vec16I.smul 8 t) :
    ∃ t, Vec16I.sub (mulRowMat16 x M) (mulRowMat16 y M) = Vec16I.smul 8 t := by
  rcases h with ⟨t, ht⟩
  exact ⟨mulRowMat16 t M, by rw [← mulRowMat16_sub, ht, mulRowMat16_smul]⟩

/-- Strong induction over the topological pure-`Nat` `A8` binary-product DAG (`0 .. autPoolLen - 1`):
    every pool index `idx < autPoolLen` is a valid mod-8 matrix realized by a composed `AutMap`
    of the 39 verified base generators! -/
private theorem poolIdx_spec (idx : Nat) (hidx : idx < autPoolLen) :
    (∀ r, r < 16 → checkA8RowValid ((getPoolA8 idx).get r) = true) ∧
    ∃ g : AutMap, AutMapValid g ∧
      ∀ v48 : Nat, ∃ t : Vec16I,
        Vec16I.sub (applyAutMapB16 g (unpackVec16Mod8 v48))
          (unpackVec16Mod8 (mulVecA8Mod8 v48 (getPoolA8 idx))) = Vec16I.smul 8 t := by
  induction idx using Nat.strongRecOn with
  | ind n ih =>
    by_cases hbase : n < baseGenLen
    · rcases baseGen_parts hbase with ⟨hOk, _, _, hA8⟩
      refine ⟨?_, [n], fun m hm => by simp at hm; rw [hm]; exact hbase, fun v48 => ?_⟩
      · intro r hr; rw [← hA8]; exact (autEntry_parts hOk).1 r hr
      · rw [← hA8]; exact applyAutB16_mod8_eq_mulA8 hOk v48
    · have hdag := poolDag_all_ok n (by omega) hidx
      unfold checkPoolDagEntry at hdag
      rcases hpair : getPoolDag n with ⟨l, r⟩
      rw [hpair] at hdag
      dsimp only at hdag
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hdag
      rcases hdag with ⟨⟨hl_lt, hr_lt⟩, hmul⟩
      rcases ih l hl_lt (Nat.lt_trans hl_lt hidx) with ⟨hl_val, g_l, hg_l, hmod_l⟩
      rcases ih r hr_lt (Nat.lt_trans hr_lt hidx) with ⟨hr_val, g_r, hg_r, hmod_r⟩
      unfold checkA8Mul at hmul
      simp only [Bool.and_eq_true, beq_iff_eq] at hmul
      have hrow_eq : ∀ i, i < 16 →
          mulA8RowMod8 ((getPoolA8 l).get i) (getPoolA8 r) = (getPoolA8 n).get i := by
        intro i hi
        interval_cases i
        · exact hmul.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
        · exact hmul.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.1.2
        · exact hmul.1.1.1.1.1.2
        · exact hmul.1.1.1.1.2
        · exact hmul.1.1.1.2
        · exact hmul.1.1.2
        · exact hmul.1.2
        · exact hmul.2
      have hn_val : ∀ i, i < 16 → checkA8RowValid ((getPoolA8 n).get i) = true := by
        intro i hi; rw [← hrow_eq i hi]; exact mulA8RowMod8_valid _ _
      refine ⟨hn_val, g_r ++ g_l, autMapValid_append hg_r hg_l, fun v48 => ?_⟩
      let Al := getPoolA8 l
      let Ar := getPoolA8 r
      let An := getPoolA8 n
      let u := unpackVec16Mod8 v48
      let w48 := mulVecA8Mod8 v48 Al
      rw [applyAutMapB16_append]
      -- Chain: g_r(g_l(u)) ≡ g_r(w48) ≡ w48 * Ar ≡ (u * Al) * Ar ≡ u * An ≡ mulVecA8Mod8 v48 An (mod 8)
      have s1 : ∃ t, Vec16I.sub (applyAutMapB16 g_r (applyAutMapB16 g_l u))
          (applyAutMapB16 g_r (unpackVec16Mod8 w48)) = Vec16I.smul 8 t :=
        applyAutMapB16_mod8 hg_r (hmod_l v48)
      have s2 : ∃ t, Vec16I.sub (applyAutMapB16 g_r (unpackVec16Mod8 w48))
          (unpackVec16Mod8 (mulVecA8Mod8 w48 Ar)) = Vec16I.smul 8 t :=
        hmod_r w48
      have s3 : ∃ t, Vec16I.sub (unpackVec16Mod8 (mulVecA8Mod8 w48 Ar))
          (mulRowMat16 (unpackVec16Mod8 w48) (unpackA8Mat Ar)) = Vec16I.smul 8 t :=
        mod8_symm (mulVecA8Mod8_spec w48 Ar hr_val)
      have s4 : ∃ t, Vec16I.sub (mulRowMat16 (unpackVec16Mod8 w48) (unpackA8Mat Ar))
          (mulRowMat16 (mulRowMat16 u (unpackA8Mat Al)) (unpackA8Mat Ar)) = Vec16I.smul 8 t :=
        mulRowMat16_mod8 (unpackA8Mat Ar) (mod8_symm (mulVecA8Mod8_spec v48 Al hl_val))
      have s5 : ∃ t, Vec16I.sub (mulRowMat16 (mulRowMat16 u (unpackA8Mat Al)) (unpackA8Mat Ar))
          (mulRowMat16 u (unpackA8Mat An)) = Vec16I.smul 8 t := by
        have hrm : ∀ i, i < 16 → ∃ ti,
            Vec16I.sub (mulRowMat16 ((unpackA8Mat Al).get i) (unpackA8Mat Ar))
              ((unpackA8Mat An).get i) = Vec16I.smul 8 ti := by
          intro i hi
          have hsp := mulA8RowMod8_spec (hl_val i hi) hr_val
          rw [hrow_eq i hi] at hsp
          interval_cases i <;> exact hsp
        rcases hrm 0 (by omega) with ⟨t0, h0⟩; rcases hrm 1 (by omega) with ⟨t1, h1⟩
        rcases hrm 2 (by omega) with ⟨t2, h2⟩; rcases hrm 3 (by omega) with ⟨t3, h3⟩
        rcases hrm 4 (by omega) with ⟨t4, h4⟩; rcases hrm 5 (by omega) with ⟨t5, h5⟩
        rcases hrm 6 (by omega) with ⟨t6, h6⟩; rcases hrm 7 (by omega) with ⟨t7, h7⟩
        rcases hrm 8 (by omega) with ⟨t8, h8⟩; rcases hrm 9 (by omega) with ⟨t9, h9⟩
        rcases hrm 10 (by omega) with ⟨t10, h10⟩; rcases hrm 11 (by omega) with ⟨t11, h11⟩
        rcases hrm 12 (by omega) with ⟨t12, h12⟩; rcases hrm 13 (by omega) with ⟨t13, h13⟩
        rcases hrm 14 (by omega) with ⟨t14, h14⟩; rcases hrm 15 (by omega) with ⟨t15, h15⟩
        have hstep : ∀ (a : Int) (x1 y1 x2 y2 s1 s2 : Vec16I),
            Vec16I.sub x1 y1 = Vec16I.smul 8 s1 → Vec16I.sub x2 y2 = Vec16I.smul 8 s2 →
            Vec16I.sub (Vec16I.add (Vec16I.smul a x1) x2) (Vec16I.add (Vec16I.smul a y1) y2) =
              Vec16I.smul 8 (Vec16I.add (Vec16I.smul a s1) s2) := by
          intro a x1 y1 x2 y2 s1 s2 hx1 hx2
          have hsub_add : ∀ p1 q1 p2 q2 : Vec16I,
              Vec16I.sub (Vec16I.add p1 p2) (Vec16I.add q1 q2) =
                Vec16I.add (Vec16I.sub p1 q1) (Vec16I.sub p2 q2) := by
            intro p1 q1 p2 q2; cases p1; cases q1; cases p2; cases q2; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring
          have hsub_smul : ∀ p q : Vec16I,
              Vec16I.sub (Vec16I.smul a p) (Vec16I.smul a q) = Vec16I.smul a (Vec16I.sub p q) := by
            intro p q; cases p; cases q; unfold Vec16I.sub Vec16I.smul; congr 1 <;> ring
          rw [hsub_add, hsub_smul, hx1, hx2, vec16I_smul_add_right, vec16I_smul_mul, vec16I_smul_mul, Int.mul_comm a 8]
        have hlast : Vec16I.sub (Vec16I.smul u.c15 (mulRowMat16 ((unpackA8Mat Al).get 15) (unpackA8Mat Ar)))
            (Vec16I.smul u.c15 ((unpackA8Mat An).get 15)) = Vec16I.smul 8 (Vec16I.smul u.c15 t15) := by
          rw [vec16I_sub_smul, h15, vec16I_smul_mul, vec16I_smul_mul, Int.mul_comm u.c15 8]
        rw [mulRowMat16_eq_lincomb u (unpackA8Mat Al), mulRowMat16_eq_lincomb u (unpackA8Mat An)]
        simp only [mulRowMat16_add, mulRowMat16_smul]
        exact ⟨_, hstep u.c0 _ _ _ _ _ _ h0 (hstep u.c1 _ _ _ _ _ _ h1 (hstep u.c2 _ _ _ _ _ _ h2
          (hstep u.c3 _ _ _ _ _ _ h3 (hstep u.c4 _ _ _ _ _ _ h4 (hstep u.c5 _ _ _ _ _ _ h5
          (hstep u.c6 _ _ _ _ _ _ h6 (hstep u.c7 _ _ _ _ _ _ h7 (hstep u.c8 _ _ _ _ _ _ h8
          (hstep u.c9 _ _ _ _ _ _ h9 (hstep u.c10 _ _ _ _ _ _ h10 (hstep u.c11 _ _ _ _ _ _ h11
          (hstep u.c12 _ _ _ _ _ _ h12 (hstep u.c13 _ _ _ _ _ _ h13 (hstep u.c14 _ _ _ _ _ _ h14
          hlast))))))))))))))⟩
      have s6 : ∃ t, Vec16I.sub (mulRowMat16 u (unpackA8Mat An))
          (unpackVec16Mod8 (mulVecA8Mod8 v48 An)) = Vec16I.smul 8 t :=
        mulVecA8Mod8_spec v48 An hn_val
      exact mod8_trans s1 (mod8_trans s2 (mod8_trans s3 (mod8_trans s4 (mod8_trans s5 s6))))

private theorem applyPathMod8_spec (path : List Nat) (hp : checkPathValid path = true) :
    ∃ g : AutMap, AutMapValid g ∧
      ∀ v48 : Nat, ∃ t : Vec16I,
        Vec16I.sub (applyAutMapB16 g (unpackVec16Mod8 v48))
          (unpackVec16Mod8 (applyPathMod8 v48 path)) = Vec16I.smul 8 t := by
  induction path with
  | nil =>
    exact ⟨[], (fun _ h => (List.not_mem_nil h).elim), fun v48 =>
      ⟨⟨0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0⟩, by simp only [applyAutMapB16, applyPathMod8]; rw [vec16I_sub_self]; rfl⟩⟩
  | cons mid rest ih =>
    unfold checkPathValid at hp
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
    rcases (poolIdx_spec mid hp.1).2 with ⟨g_mid, hg_mid, hmid_a8⟩
    rcases ih hp.2 with ⟨g_rest, hg_rest, hrest_a8⟩
    refine ⟨g_rest ++ g_mid, autMapValid_append hg_rest hg_mid, fun v48 => ?_⟩
    rw [applyAutMapB16_append, applyPathMod8]
    have s1 := applyAutMapB16_mod8 hg_rest (hmid_a8 v48)
    have s2 := hrest_a8 (mulVecA8Mod8 v48 (getPoolA8 mid))
    exact mod8_trans s1 s2

private theorem checkNodeForest_cell {level rep48 nextLen : Nat} {nf : NodeForest}
    (h : checkNodeForest level rep48 nextLen nf = true) (idx : Nat) (hidx : idx < 256) :
    checkForestCell level rep48 nextLen nf idx = true := by
  have haux : ∀ n, checkNodeForestAux level rep48 nextLen nf n = true →
      ∀ k, k < n → checkForestCell level rep48 nextLen nf k = true := by
    intro n
    induction n with
    | zero => intro _ k hk; omega
    | succ m ih =>
      intro hn k hk
      unfold checkNodeForestAux at hn
      simp only [Bool.and_eq_true] at hn
      by_cases hkm : k = m
      · subst hkm; exact hn.1
      · exact ih hn.2 k (by omega)
  exact haux 256 h idx hidx

private theorem forest_descent {level rep48 nextLen : Nat} {nf : NodeForest}
    (hnf : checkNodeForest level rep48 nextLen nf = true) :
    ∀ (bound idx : Nat) (x : Vec16I),
      idx < 256 →
      entryDepth (getForestEntry nf idx) ≤ bound →
      ModSubLat level x (unpackVec16Mod8 (add48Mod8 rep48 (getShift level idx))) →
      ∃ (g : AutMap) (nextU : Nat),
        AutMapValid g ∧ nextU < nextLen ∧
        ModSubLat level (applyAutMapB16 g x) (unpackVec16Mod8 (getRep (level + 1) nextU)) := by
  intro bound
  induction bound with
  | zero =>
    intro idx x hidx hdep hmod
    have hcell := checkNodeForest_cell hnf idx hidx
    unfold checkForestCell at hcell
    dsimp only at hcell
    set e := getForestEntry nf idx
    by_cases heven : e % 2 = 0
    · simp only [beq_iff_eq, heven, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hcell
      refine ⟨[], (e / 2) % 1024, (fun _ h => (List.not_mem_nil h).elim), hcell.1, ?_⟩
      have hred := redLevel_modSubLat level (add48Mod8 rep48 (getShift level idx))
      rw [hcell.2] at hred
      exact modSubLat_trans hmod hred
    · simp only [beq_iff_eq, heven, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hcell
      unfold entryDepth at hdep
      simp only [beq_iff_eq, heven, ↓reduceIte] at hdep
      have hlt := hcell.1.2
      omega
  | succ b ih =>
    intro idx x hidx hdep hmod
    have hcell := checkNodeForest_cell hnf idx hidx
    unfold checkForestCell at hcell
    dsimp only at hcell
    set e := getForestEntry nf idx
    by_cases heven : e % 2 = 0
    · simp only [beq_iff_eq, heven, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hcell
      refine ⟨[], (e / 2) % 1024, (fun _ h => (List.not_mem_nil h).elim), hcell.1, ?_⟩
      have hred := redLevel_modSubLat level (add48Mod8 rep48 (getShift level idx))
      rw [hcell.2] at hred
      exact modSubLat_trans hmod hred
    · simp only [beq_iff_eq, heven, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hcell
      unfold entryDepth at hdep
      simp only [beq_iff_eq, heven, ↓reduceIte] at hdep
      set pc := (e / 2) % 1024
      set mid := (e / 2048) % 4096
      have hpc : pc < 256 := hcell.1.1.1
      have hmid_lt : mid < autPoolLen := hcell.1.1.2
      have hlt := hcell.1.2
      have hpdep : entryDepth (getForestEntry nf pc) ≤ b := by omega
      rcases (poolIdx_spec mid hmid_lt).2 with ⟨g_mid, hg_mid, hmid_a8⟩
      let x' := applyAutMapB16 g_mid x
      let pt := add48Mod8 rep48 (getShift level idx)
      let tgt := add48Mod8 rep48 (getShift level pc)
      have h1 : ModSubLat level x' (applyAutMapB16 g_mid (unpackVec16Mod8 pt)) :=
        applyAutMapB16_preserves_ModSubLat hg_mid level hmod
      have h2 : ModSubLat level (applyAutMapB16 g_mid (unpackVec16Mod8 pt))
          (unpackVec16Mod8 (mulVecA8Mod8 pt (getPoolA8 mid))) :=
        modSubLat_of_mod8 level (hmid_a8 pt)
      have h3 : ModSubLat level (unpackVec16Mod8 (mulVecA8Mod8 pt (getPoolA8 mid)))
          (unpackVec16Mod8 (redLevel level (mulVecA8Mod8 pt (getPoolA8 mid)))) :=
        redLevel_modSubLat level _
      have h4 : ModSubLat level (unpackVec16Mod8 tgt) (unpackVec16Mod8 (redLevel level tgt)) :=
        redLevel_modSubLat level tgt
      rw [hcell.2] at h3
      have hx'_tgt : ModSubLat level x' (unpackVec16Mod8 tgt) :=
        modSubLat_trans (modSubLat_trans (modSubLat_trans h1 h2) h3) (modSubLat_symm h4)
      rcases ih pc x' hpc hpdep hx'_tgt with ⟨g_rest, nextU, hg_rest, hnu, hfinal⟩
      refine ⟨g_rest ++ g_mid, nextU, autMapValid_append hg_rest hg_mid, hnu, ?_⟩
      rwa [applyAutMapB16_append]

private theorem checkForestSlice_get {level nextLen : Nat} {reps : List Nat} {fs : List NodeForest}
    (h : checkForestSlice level nextLen reps fs = true) (u : Nat) (hu : u < reps.length) :
    ∃ nf : NodeForest, checkNodeForest level (reps.getD u 0) nextLen nf = true := by
  induction reps generalizing fs u with
  | nil => simp at hu
  | cons r rs ih =>
    cases fs with
    | nil => unfold checkForestSlice at h; simp at h
    | cons nf nfs =>
      unfold checkForestSlice at h
      simp only [Bool.and_eq_true] at h
      cases u with
      | zero => exact ⟨nf, h.1⟩
      | succ u' =>
        simp only [List.length_cons] at hu
        exact ih h.2 u' (by omega)

private theorem level_step {level nextLen : Nat} {reps : List Nat} {fs : List NodeForest}
    (hslice : checkForestSlice level nextLen reps fs = true)
    (hrep_eq : ∀ u, u < reps.length → getRep level u = reps.getD u 0)
    (u : Nat) (hu : u < reps.length) (x : Vec16I)
    (hprev : LevelPrev level (getRep level u) x) :
    ∃ (g : AutMap) (nextU : Nat),
      AutMapValid g ∧ nextU < nextLen ∧
      ModSubLat level (applyAutMapB16 g x) (unpackVec16Mod8 (getRep (level + 1) nextU)) := by
  rcases checkForestSlice_get hslice u hu with ⟨nf, hnf⟩
  rw [← hrep_eq u hu] at hnf
  rcases exists_level_shift level (getRep level u) x hprev with ⟨idx, hidx, hmod⟩
  exact forest_descent hnf (entryDepth (getForestEntry nf idx)) idx x hidx (le_refl _) hmod

private theorem checkRootToCanon_get (u : Nat) (hu : u < 538) :
    ∃ (cid : Nat) (path : List Nat), cid < 538 ∧ checkPathValid path = true ∧
      redLevel 4 (applyPathMod8 (get2048 canon538B16Mod8 cid) path) = getRep 5 u := by
  have hgo : ∀ (start : Nat) (l : List (Nat × List Nat)),
      checkRootToCanon.go start l = true →
      ∀ k, k < l.length →
        let pair := l.getD k (0, [])
        pair.1 < 538 ∧ checkPathValid pair.2 = true ∧
        redLevel 4 (applyPathMod8 (get2048 canon538B16Mod8 pair.1) pair.2) = getRep 5 (start + k) := by
    intro start l
    induction l generalizing start with
    | nil => intro _ k hk; simp at hk
    | cons pair rest ih =>
      intro h k hk
      rcases pair with ⟨cid, path⟩
      unfold checkRootToCanon.go at h
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      cases k with
      | zero =>
        simp only [List.getD, List.getElem?_cons_zero, Option.getD_some, Nat.add_zero]
        exact ⟨h.1.1.1, h.1.1.2, h.1.2⟩
      | succ k' =>
        simp only [List.length_cons] at hk
        have hrec := ih (start + 1) h.2 k' (by omega)
        simp only [List.getD, List.getElem?_cons_succ]
        rw [show start + 1 + k' = start + (k' + 1) by omega] at hrec
        exact hrec
  have hlen : rootToCanon.length = 538 := by decide +kernel
  have hres := hgo 0 rootToCanon rootToCanon_ok u (by omega)
  simp only [Nat.zero_add] at hres
  exact ⟨(rootToCanon.getD u (0, [])).1, (rootToCanon.getD u (0, [])).2, hres.1, hres.2.1, hres.2.2⟩

private theorem checkCanon538Coords_get (cid : Nat) (hcid : cid < 538) :
    ∃ k0 : Vec16I, k0 ∈ canon538K0 ∧
      let p := k0.divInt 2
      let c := (mulVecB16Inv4 p).divInt 4
      Vec16I.smul 2 p = k0 ∧ mulVecB16 c = p ∧
      redLevel 4 (packVec16Mod8 c) = get2048 canon538B16Mod8 cid := by
  have hgo : ∀ (start : Nat) (l : List Vec16I),
      checkCanon538Coords.go start l = true →
      ∀ k, k < l.length →
        ∃ k0 : Vec16I, k0 ∈ l ∧
          let p := k0.divInt 2
          let c := (mulVecB16Inv4 p).divInt 4
          Vec16I.smul 2 p = k0 ∧ mulVecB16 c = p ∧
          redLevel 4 (packVec16Mod8 c) = get2048 canon538B16Mod8 (start + k) := by
    intro start l
    induction l generalizing start with
    | nil => intro _ k hk; simp at hk
    | cons k0 rest ih =>
      intro h k hk
      unfold checkCanon538Coords.go at h
      simp only [Bool.and_eq_true, beq_iff_eq] at h
      cases k with
      | zero =>
        refine ⟨k0, List.mem_cons_self .., divExactVec_spec h.1.1.1, ?_, by simpa using h.1.2⟩
        apply vec16I_smul_inj (by omega : (4 : Int) ≠ 0)
        rw [← mulVecB16_mulVecB16Inv4 (k0.divInt 2)]
        unfold mulVecB16
        rw [← mulRowMat16_smul]
        exact congrArg (fun x => mulRowMat16 x B16Rows) (divExactVec_spec h.1.1.2)
      | succ k' =>
        simp only [List.length_cons] at hk
        rcases ih (start + 1) h.2 k' (by omega) with ⟨k1, hk1, h1, h2, h3⟩
        rw [show start + 1 + k' = start + (k' + 1) by omega] at h3
        exact ⟨k1, List.mem_cons_of_mem _ hk1, h1, h2, h3⟩
  have hlen : canon538K0.length = 538 := by decide +kernel
  rcases hgo 0 canon538K0 canon538_coords_ok cid (by omega) with ⟨k0, hk0, h1, h2, h3⟩
  simp only [Nat.zero_add] at h3
  exact ⟨k0, hk0, h1, h2, h3⟩

/-- **Complete 538-Orbit `L₅ = (1/16) BW₁₆` Tiling Reduction Theorem:**
    Every `L₅` lattice point `p/16` (`p ∈ BW₁₆`) is mapped by a valid `Aut(BW₁₆)` isometry `g`
    modulo `BW₁₆^* = (1/4) Φ(BW₁₆)` to one of the 538 canonical orbit centers `k₀/32`
    (`k₀ ∈ canon538K0 = bw16L5InnerBallOrbits ++ bw16L5ExteriorOrbits`). -/
theorem bw16_half2_orbit_tiling_exists {p : Vec16I} (hp : InBW16 p) :
    ∃ (g : AutMap) (k0 : Vec16I) (y_dual : Fin 16 → ℝ),
      AutMapValid g ∧ k0 ∈ canon538K0 ∧ InBW16Dual y_dual ∧
      applyAutMapR g (fun i => (p.get i : ℝ) / 16) =
        fun i => (k0.get i : ℝ) / 32 + y_dual i := by
  rcases exists_B16_coords hp with ⟨c0, rfl⟩
  have hr0_len : R0List.length = 1 := rfl
  have hr1_len : R1List.length = 3 := rfl
  have hr2_len : R2List.length = 6 := rfl
  have hr3_len : R3List.length = 17 := by decide +kernel
  have hr4_len : R4List.length = 60 := by decide +kernel
  -- Level 0 -> 1
  rcases level_step forest0_ok (fun u hu => by
      have : u = 0 := by omega
      subst this; rfl) 0 (by omega) c0 rfl with ⟨g0, u1, hg0, hu1, hc1⟩
  -- Level 1 -> 2
  rcases level_step forest1_ok (fun _ _ => rfl) u1 (by omega) (applyAutMapB16 g0 c0) hc1 with
    ⟨g1, u2, hg1, hu2, hc2⟩
  -- Level 2 -> 3
  rcases level_step forest2_ok (fun _ _ => rfl) u2 (by omega) (applyAutMapB16 g1 (applyAutMapB16 g0 c0)) hc2 with
    ⟨g2, u3, hg2, hu3, hc3⟩
  -- Level 3 -> 4
  rcases level_step forest3_ok (fun _ _ => rfl) u3 (by omega)
    (applyAutMapB16 g2 (applyAutMapB16 g1 (applyAutMapB16 g0 c0))) hc3 with
    ⟨g3, u4, hg3, hu4, hc4⟩
  -- Level 4 -> 5
  rcases level_step forest4_ok (fun _ _ => rfl) u4 (by omega)
    (applyAutMapB16 g3 (applyAutMapB16 g2 (applyAutMapB16 g1 (applyAutMapB16 g0 c0)))) hc4 with
    ⟨g4, u5, hg4, hu5, hc5⟩
  -- Level 5 root u5 <- canonical orbit cid via forward path g_c, then apply invAutMap g_c!
  rcases checkRootToCanon_get u5 hu5 with ⟨cid, path, hcid, hpath_ok, hrc_eq⟩
  rcases applyPathMod8_spec path hpath_ok with ⟨g_c, hg_c, hgc_a8⟩
  rcases checkCanon538Coords_get cid hcid with ⟨k0, hk0_mem, hk0_2p, hc_can_eq, hc_can_red⟩
  let g_p : AutMap := g4 ++ g3 ++ g2 ++ g1 ++ g0
  have hg_p : AutMapValid g_p :=
    autMapValid_append (autMapValid_append (autMapValid_append (autMapValid_append hg4 hg3) hg2) hg1) hg0
  let g_all : AutMap := invAutMap g_c ++ g_p
  have hg_all : AutMapValid g_all := autMapValid_append (invAutMap_valid hg_c) hg_p
  let c5 := applyAutMapB16 g_p c0
  have hc5_mod : ModSubLat 4 c5 (unpackVec16Mod8 (getRep 5 u5)) := by
    dsimp only [c5, g_p]
    simp only [applyAutMapB16_append]
    exact hc5
  let c_can := (mulVecB16Inv4 (k0.divInt 2)).divInt 4
  have hgc_can_mod : ModSubLat 4 (applyAutMapB16 g_c c_can) (unpackVec16Mod8 (getRep 5 u5)) := by
    have h0 : ModSubLat 4 c_can (unpackVec16Mod8 (packVec16Mod8 c_can)) :=
      modSubLat_of_mod8 4 (unpackVec16Mod8_pack_mod8 c_can)
    have h1 : ModSubLat 4 (unpackVec16Mod8 (packVec16Mod8 c_can))
        (unpackVec16Mod8 (redLevel 4 (packVec16Mod8 c_can))) :=
      redLevel_modSubLat 4 _
    rw [hc_can_red] at h1
    have h2 : ModSubLat 4 (applyAutMapB16 g_c c_can)
        (applyAutMapB16 g_c (unpackVec16Mod8 (get2048 canon538B16Mod8 cid))) :=
      applyAutMapB16_preserves_ModSubLat hg_c 4 (modSubLat_trans h0 h1)
    have h3 : ModSubLat 4 (applyAutMapB16 g_c (unpackVec16Mod8 (get2048 canon538B16Mod8 cid)))
        (unpackVec16Mod8 (applyPathMod8 (get2048 canon538B16Mod8 cid) path)) :=
      modSubLat_of_mod8 4 (hgc_a8 (get2048 canon538B16Mod8 cid))
    have h4 : ModSubLat 4 (unpackVec16Mod8 (applyPathMod8 (get2048 canon538B16Mod8 cid) path))
        (unpackVec16Mod8 (redLevel 4 (applyPathMod8 (get2048 canon538B16Mod8 cid) path))) :=
      redLevel_modSubLat 4 _
    rw [hrc_eq] at h4
    exact modSubLat_trans (modSubLat_trans h2 h3) h4
  let c_fin := applyAutMapB16 g_all c0
  have hmod_fin : ModSubLat 4 c_fin c_can := by
    have hsame : ModSubLat 4 c5 (applyAutMapB16 g_c c_can) :=
      modSubLat_trans hc5_mod (modSubLat_symm hgc_can_mod)
    have hinv := applyAutMapB16_preserves_ModSubLat (invAutMap_valid hg_c) 4 hsame
    rw [applyAutMapB16_inv hg_c] at hinv
    have hcf : c_fin = applyAutMapB16 (invAutMap g_c) c5 := by
      dsimp only [c_fin, g_all, c5]; rw [applyAutMapB16_append]
    rwa [hcf]
  rcases hmod_fin with ⟨q, hq⟩
  rcases mulVecB16_mulVecHM1_inPhi q with ⟨p_dual, hp_dual, hphi_dual⟩
  let y_dual : Fin 16 → ℝ := fun i => ((phiVec16 p_dual).get i : ℝ) / 4
  refine ⟨g_all, k0, y_dual, hg_all, hk0_mem, ⟨p_dual, hp_dual, fun _ => rfl⟩, ?_⟩
  rw [applyAutMapR_mulVecB16_div16 hg_all c0]
  have hvec_rel : mulVecB16 c_fin = Vec16I.add (k0.divInt 2) (Vec16I.smul 4 (phiVec16 p_dual)) := by
    have hsub_b16 : Vec16I.sub (mulVecB16 c_fin) (mulVecB16 c_can) =
        Vec16I.smul 4 (phiVec16 p_dual) := by
      rw [← mulVecB16_sub, hq, mulVecB16_smul, hphi_dual]
    rw [hc_can_eq] at hsub_b16
    have : ∀ a b c : Vec16I, Vec16I.sub a b = c → a = Vec16I.add b c := fun a b c h => by
      rw [← h]; cases a; cases b; unfold Vec16I.sub Vec16I.add; congr 1 <;> ring
    exact this _ _ _ hsub_b16
  funext i
  change ((mulVecB16 c_fin).get i : ℝ) / 16 = (k0.get i : ℝ) / 32 + ((phiVec16 p_dual).get i : ℝ) / 4
  rw [hvec_rel]
  have hcoord_add : ((Vec16I.add (k0.divInt 2) (Vec16I.smul 4 (phiVec16 p_dual))).get i : ℝ) =
      ((k0.divInt 2).get i : ℝ) + 4 * ((phiVec16 p_dual).get i : ℝ) := by
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> (simp only [Vec16I.add, Vec16I.smul, Vec16I.get]; push_cast; ring)
  have hcoord_k0 : (k0.get i : ℝ) = 2 * ((k0.divInt 2).get i : ℝ) := by
    conv_lhs => rw [← hk0_2p]
    rcases i with ⟨iv, hiv⟩
    interval_cases iv <;> (simp only [Vec16I.smul, Vec16I.get]; push_cast; ring)
  rw [hcoord_add, hcoord_k0]
  ring

theorem canon538K0_eq_append :
    canon538K0 = bw16L5InnerBallOrbits ++ bw16L5ExteriorOrbits := by
  decide +kernel

/-- **Abstract Master Exterior Bloch-Hessian PSD Reduction (`H2-4` Core, `bhq`-parameterized):**
    Reduces the global 16D exterior Bloch-Hessian positivity theorem for ALL `k ∈ ℝ¹⁶`
    at distance `≥ 47/100` from `BW₁₆^*` directly to positivity on the 529 canonical
    exterior `L₅ = (1/16) BW₁₆` Voronoi orbits in `bw16L5ExteriorOrbits`. -/
theorem bw16_half2_master_exterior_psd_abstract_eq
    (horbit : ∀ k0 ∈ bw16L5ExteriorOrbits, ∀ (δ u : Fin 16 → ℝ),
      InVoronoiL5 δ →
      normSqR δ ≤ (3 : ℝ) / 128 →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => (k0.get i : ℝ) / 32 + δ i) →
      normSqR u > 0 →
      ∀ q : ℝ, blochHessianQuad bw16R8Half bw16R12Half (fun i => (k0.get i : ℝ) / 32 + δ i) u = q → 0 < q)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0)
    (bhq : ℝ)
    (hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq) :
    0 < bhq := by
  -- 1. Decompose `k = p/16 + δ` with `p ∈ BW₁₆` and `δ ∈ V(L₅)`.
  rcases exists_voronoiL5_closest k with ⟨p, hp, hV⟩
  let δ : Fin 16 → ℝ := fun i => k i - (p.get i : ℝ) / 16
  have hk_decomp : k = fun i => (p.get i : ℝ) / 16 + δ i := by
    funext i; dsimp only [δ]; ring
  -- 2. Map `p/16` by `g ∈ Aut(BW₁₆)` modulo `BW₁₆^*` onto one of the 538 canonical centers.
  rcases bw16_half2_orbit_tiling_exists hp with ⟨g, k0, y_dual, hg, hk0_mem, hy_dual, hgp⟩
  let δ' : Fin 16 → ℝ := applyAutMapR g δ
  let u' : Fin 16 → ℝ := applyAutMapR g u
  let k' : Fin 16 → ℝ := fun i => (k0.get i : ℝ) / 32 + δ' i
  have hgk : applyAutMapR g k = fun i => k' i + y_dual i := by
    rw [hk_decomp, applyAutMapR_add, hgp]
    funext i; dsimp only [k', δ']; ring
  -- 3. Transport `InVoronoiL5`, covering-radius bound `‖δ'‖² ≤ 3/128`, `‖u'‖² > 0`, and exterior bound.
  have hV' : InVoronoiL5 δ' := autMap_preserves_InVoronoiL5 hg hV
  have hδ' : normSqR δ' ≤ (3 : ℝ) / 128 := inVoronoiL5_normSqR_le_3_128 hV'
  have hu' : normSqR u' > 0 := by rw [normSqR_applyAutMapR hg]; exact hu
  have hk'_ext : ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => (k0.get i : ℝ) / 32 + δ' i) := by
    let y : Fin 16 → ℝ := applyAutMapTR g y_dual
    have hy : InBW16Dual y := autMapT_preserves_InBW16Dual hg hy_dual
    have hgy : applyAutMapR g (fun i => k i - y i) = fun i => (k0.get i : ℝ) / 32 + δ' i := by
      rw [applyAutMapR_sub, hgk, applyAutMapR_applyAutMapTR hg]
      funext i; dsimp only [k']; ring
    rw [← hgy, normSqR_applyAutMapR hg]
    exact hk_ext y hy
  -- 4. Exclude the 9 inner-ball orbits via Theorem H2-2 (`bw16_half2_inner_ball_9_orbits`).
  rw [canon538K0_eq_append, List.mem_append] at hk0_mem
  rcases hk0_mem with hk0_in | hk0_ext
  · exfalso
    have hlt := bw16_half2_inner_ball_9_orbits k0 hk0_in δ' hδ'
    linarith
  -- 5. Apply exterior orbit positivity and transport back by `Aut(BW₁₆)` + `BW₁₆^*` invariance!
  have heq : blochHessianQuad bw16R8Half bw16R12Half (fun i => (k0.get i : ℝ) / 32 + δ' i) u' = bhq := by
    rw [← hbhq, ← blochHessianQuad_applyAutMapR hg k u, hgk, blochHessianQuad_add_dual k' u' y_dual hy_dual]
  exact horbit k0 hk0_ext δ' u' hV' hδ' hk'_ext hu' bhq heq

/-- **Abstract Master Exterior Bloch-Hessian PSD Reduction (`H2-4` Core):** -/
theorem bw16_half2_master_exterior_psd_abstract
    (horbit : ∀ k0 ∈ bw16L5ExteriorOrbits, ∀ (δ u : Fin 16 → ℝ),
      InVoronoiL5 δ →
      normSqR δ ≤ (3 : ℝ) / 128 →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => (k0.get i : ℝ) / 32 + δ i) →
      normSqR u > 0 →
      ∀ q : ℝ, blochHessianQuad bw16R8Half bw16R12Half (fun i => (k0.get i : ℝ) / 32 + δ i) u = q → 0 < q)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0) :
    0 < blochHessianQuad bw16R8Half bw16R12Half k u := by
  generalize hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq
  exact bw16_half2_master_exterior_psd_abstract_eq horbit k u hk_ext hu bhq hbhq

end BW16Half2
