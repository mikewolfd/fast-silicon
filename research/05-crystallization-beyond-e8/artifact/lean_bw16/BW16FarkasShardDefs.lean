/-
  BW16FarkasShardDefs.lean
  ========================
  Pure-kernel Lean 4.36 definitions, first-principles Barnes–Wall lattice `BW₁₆ = RM(1,4) + 2 D₁₆`,
  norm-12 Voronoi facet `F_{v₁₂}(BW₁₆)` geometric binding, decidable exact-integer Farkas
  certificate checkers, and unconditional geometric soundness bridge theorems over `Fin 16 → ℝ`:
    - `ParallelEmptyCert` : `F_{v₁₂}(BW₁₆)` face constraints with empty affine hull
    - `EmptyFaceCert`     : `F_{v₁₂}(BW₁₆)` candidate face empty (`¬ ∃ y ∈ F_{v₁₂}(BW₁₆), eqs`)
    - `LowerDimFaceCert`  : strict dimension drop on `F_{v₁₂}(BW₁₆)` via forced `F_{v₁₂}`
                            halfspace + explicit orthogonal nullspace witness
                            (`forcedNormal ∉ rowspace(eqs)`)

  Minimal Mathlib imports (zero `Mathlib.Tactic` umbrella, zero `Finset`, zero `native_decide`,
  zero `sorry`, zero custom axioms) to keep compilation RSS well under 2 GiB.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.Ring.Cast
import Mathlib.Data.Int.Cast.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BW16Farkas

/-- Flat 16-dimensional integer vector for fast pure-kernel `decide +kernel` reduction. -/
structure Vec16I where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
  c4 : Int
  c5 : Int
  c6 : Int
  c7 : Int
  c8 : Int
  c9 : Int
  c10 : Int
  c11 : Int
  c12 : Int
  c13 : Int
  c14 : Int
  c15 : Int

def Vec16I.zero : Vec16I :=
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def Vec16I.add (u v : Vec16I) : Vec16I :=
  ⟨u.c0 + v.c0, u.c1 + v.c1, u.c2 + v.c2, u.c3 + v.c3,
   u.c4 + v.c4, u.c5 + v.c5, u.c6 + v.c6, u.c7 + v.c7,
   u.c8 + v.c8, u.c9 + v.c9, u.c10 + v.c10, u.c11 + v.c11,
   u.c12 + v.c12, u.c13 + v.c13, u.c14 + v.c14, u.c15 + v.c15⟩

def Vec16I.sub (u v : Vec16I) : Vec16I :=
  ⟨u.c0 - v.c0, u.c1 - v.c1, u.c2 - v.c2, u.c3 - v.c3,
   u.c4 - v.c4, u.c5 - v.c5, u.c6 - v.c6, u.c7 - v.c7,
   u.c8 - v.c8, u.c9 - v.c9, u.c10 - v.c10, u.c11 - v.c11,
   u.c12 - v.c12, u.c13 - v.c13, u.c14 - v.c14, u.c15 - v.c15⟩

def Vec16I.smul (a : Int) (v : Vec16I) : Vec16I :=
  ⟨a * v.c0, a * v.c1, a * v.c2, a * v.c3,
   a * v.c4, a * v.c5, a * v.c6, a * v.c7,
   a * v.c8, a * v.c9, a * v.c10, a * v.c11,
   a * v.c12, a * v.c13, a * v.c14, a * v.c15⟩

def Vec16I.divInt (v : Vec16I) (d : Int) : Vec16I :=
  ⟨v.c0 / d, v.c1 / d, v.c2 / d, v.c3 / d,
   v.c4 / d, v.c5 / d, v.c6 / d, v.c7 / d,
   v.c8 / d, v.c9 / d, v.c10 / d, v.c11 / d,
   v.c12 / d, v.c13 / d, v.c14 / d, v.c15 / d⟩

def Vec16I.coordSum (v : Vec16I) : Int :=
  v.c0 + v.c1 + v.c2 + v.c3 + v.c4 + v.c5 + v.c6 + v.c7 +
  v.c8 + v.c9 + v.c10 + v.c11 + v.c12 + v.c13 + v.c14 + v.c15

def Vec16I.beq (u v : Vec16I) : Bool :=
  ((u.c0 == v.c0 && u.c1 == v.c1) && (u.c2 == v.c2 && u.c3 == v.c3)) &&
  ((u.c4 == v.c4 && u.c5 == v.c5) && (u.c6 == v.c6 && u.c7 == v.c7)) &&
  ((u.c8 == v.c8 && u.c9 == v.c9) && (u.c10 == v.c10 && u.c11 == v.c11)) &&
  ((u.c12 == v.c12 && u.c13 == v.c13) && (u.c14 == v.c14 && u.c15 == v.c15))

def Vec16I.isZero (v : Vec16I) : Bool :=
  v.beq Vec16I.zero

def Vec16I.get (v : Vec16I) (i : Fin 16) : Int :=
  match i.val with
  | 0 => v.c0 | 1 => v.c1 | 2 => v.c2 | 3 => v.c3
  | 4 => v.c4 | 5 => v.c5 | 6 => v.c6 | 7 => v.c7
  | 8 => v.c8 | 9 => v.c9 | 10 => v.c10 | 11 => v.c11
  | 12 => v.c12 | 13 => v.c13 | 14 => v.c14 | _ => v.c15

/-- Exact 16-dimensional integer dot product. -/
def dot16 (u v : Vec16I) : Int :=
  u.c0 * v.c0 + u.c1 * v.c1 + u.c2 * v.c2 + u.c3 * v.c3 +
  u.c4 * v.c4 + u.c5 * v.c5 + u.c6 * v.c6 + u.c7 * v.c7 +
  u.c8 * v.c8 + u.c9 * v.c9 + u.c10 * v.c10 + u.c11 * v.c11 +
  u.c12 * v.c12 + u.c13 * v.c13 + u.c14 * v.c14 + u.c15 * v.c15

/-- Real-valued 16-dimensional inner product of an integer normal `v` with `x : Fin 16 → ℝ`. -/
def dot16R (v : Vec16I) (x : Fin 16 → ℝ) : ℝ :=
  (v.c0 : ℝ) * x 0 + (v.c1 : ℝ) * x 1 + (v.c2 : ℝ) * x 2 + (v.c3 : ℝ) * x 3 +
  (v.c4 : ℝ) * x 4 + (v.c5 : ℝ) * x 5 + (v.c6 : ℝ) * x 6 + (v.c7 : ℝ) * x 7 +
  (v.c8 : ℝ) * x 8 + (v.c9 : ℝ) * x 9 + (v.c10 : ℝ) * x 10 + (v.c11 : ℝ) * x 11 +
  (v.c12 : ℝ) * x 12 + (v.c13 : ℝ) * x 13 + (v.c14 : ℝ) * x 14 + (v.c15 : ℝ) * x 15

/-- Weighted integer linear combination of normal vectors over parallel lists. -/
def linCombVec : List (Vec16I × Int) → List Int → Vec16I
  | (v, _) :: cs, m :: ms => Vec16I.add (Vec16I.smul m v) (linCombVec cs ms)
  | _, _ => Vec16I.zero

/-- Weighted integer linear combination of right-hand sides over parallel lists. -/
def linCombRhs : List (Vec16I × Int) → List Int → Int
  | (_, b) :: cs, m :: ms => m * b + linCombRhs cs ms
  | _, _ => 0

/-! ### Elementary Algebraic Lemmas -/

theorem Vec16I.eq_of_beq {u v : Vec16I} (h : u.beq v = true) : u = v := by
  cases u
  cases v
  unfold Vec16I.beq at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  have h0 := h.1.1.1
  have h1 := h.1.1.2
  have h2 := h.1.2
  have h3 := h.2
  simp only [h0.1.1, h0.1.2, h0.2.1, h0.2.2,
             h1.1.1, h1.1.2, h1.2.1, h1.2.2,
             h2.1.1, h2.1.2, h2.2.1, h2.2.2,
             h3.1.1, h3.1.2, h3.2.1, h3.2.2]

theorem Vec16I.eq_zero_of_isZero {v : Vec16I} (h : v.isZero = true) : v = Vec16I.zero :=
  Vec16I.eq_of_beq h

theorem dot16R_zero (x : Fin 16 → ℝ) : dot16R Vec16I.zero x = 0 := by
  unfold dot16R Vec16I.zero
  simp only [Int.cast_zero, zero_mul, add_zero]

theorem dot16R_zero_vec (u : Vec16I) : dot16R u (fun _ => (0 : ℝ)) = 0 := by
  unfold dot16R
  ring

theorem dot16R_add (u v : Vec16I) (x : Fin 16 → ℝ) :
    dot16R (Vec16I.add u v) x = dot16R u x + dot16R v x := by
  unfold dot16R Vec16I.add
  simp only [Int.cast_add]
  ring

theorem dot16R_smul (a : Int) (v : Vec16I) (x : Fin 16 → ℝ) :
    dot16R (Vec16I.smul a v) x = (a : ℝ) * dot16R v x := by
  unfold dot16R Vec16I.smul
  simp only [Int.cast_mul]
  ring

theorem dot16R_of_vec16 (u w : Vec16I) :
    dot16R u (fun i => (w.get i : ℝ)) = (dot16 u w : ℝ) := by
  have h :
      (u.c0 : ℝ) * (w.get 0 : ℝ) + (u.c1 : ℝ) * (w.get 1 : ℝ) +
      (u.c2 : ℝ) * (w.get 2 : ℝ) + (u.c3 : ℝ) * (w.get 3 : ℝ) +
      (u.c4 : ℝ) * (w.get 4 : ℝ) + (u.c5 : ℝ) * (w.get 5 : ℝ) +
      (u.c6 : ℝ) * (w.get 6 : ℝ) + (u.c7 : ℝ) * (w.get 7 : ℝ) +
      (u.c8 : ℝ) * (w.get 8 : ℝ) + (u.c9 : ℝ) * (w.get 9 : ℝ) +
      (u.c10 : ℝ) * (w.get 10 : ℝ) + (u.c11 : ℝ) * (w.get 11 : ℝ) +
      (u.c12 : ℝ) * (w.get 12 : ℝ) + (u.c13 : ℝ) * (w.get 13 : ℝ) +
      (u.c14 : ℝ) * (w.get 14 : ℝ) + (u.c15 : ℝ) * (w.get 15 : ℝ) =
      (u.c0 : ℝ) * (w.c0 : ℝ) + (u.c1 : ℝ) * (w.c1 : ℝ) +
      (u.c2 : ℝ) * (w.c2 : ℝ) + (u.c3 : ℝ) * (w.c3 : ℝ) +
      (u.c4 : ℝ) * (w.c4 : ℝ) + (u.c5 : ℝ) * (w.c5 : ℝ) +
      (u.c6 : ℝ) * (w.c6 : ℝ) + (u.c7 : ℝ) * (w.c7 : ℝ) +
      (u.c8 : ℝ) * (w.c8 : ℝ) + (u.c9 : ℝ) * (w.c9 : ℝ) +
      (u.c10 : ℝ) * (w.c10 : ℝ) + (u.c11 : ℝ) * (w.c11 : ℝ) +
      (u.c12 : ℝ) * (w.c12 : ℝ) + (u.c13 : ℝ) * (w.c13 : ℝ) +
      (u.c14 : ℝ) * (w.c14 : ℝ) + (u.c15 : ℝ) * (w.c15 : ℝ) := rfl
  unfold dot16R dot16
  rw [h]
  simp only [Int.cast_add, Int.cast_mul]

theorem dot16R_add_half (u v : Vec16I) (y : Fin 16 → ℝ) :
    dot16R u (fun i => y i + (v.get i : ℝ) / 2) = dot16R u y + (dot16 u v : ℝ) / 2 := by
  have h :
      (u.c0 : ℝ) * (y 0 + (v.get 0 : ℝ) / 2) + (u.c1 : ℝ) * (y 1 + (v.get 1 : ℝ) / 2) +
      (u.c2 : ℝ) * (y 2 + (v.get 2 : ℝ) / 2) + (u.c3 : ℝ) * (y 3 + (v.get 3 : ℝ) / 2) +
      (u.c4 : ℝ) * (y 4 + (v.get 4 : ℝ) / 2) + (u.c5 : ℝ) * (y 5 + (v.get 5 : ℝ) / 2) +
      (u.c6 : ℝ) * (y 6 + (v.get 6 : ℝ) / 2) + (u.c7 : ℝ) * (y 7 + (v.get 7 : ℝ) / 2) +
      (u.c8 : ℝ) * (y 8 + (v.get 8 : ℝ) / 2) + (u.c9 : ℝ) * (y 9 + (v.get 9 : ℝ) / 2) +
      (u.c10 : ℝ) * (y 10 + (v.get 10 : ℝ) / 2) + (u.c11 : ℝ) * (y 11 + (v.get 11 : ℝ) / 2) +
      (u.c12 : ℝ) * (y 12 + (v.get 12 : ℝ) / 2) + (u.c13 : ℝ) * (y 13 + (v.get 13 : ℝ) / 2) +
      (u.c14 : ℝ) * (y 14 + (v.get 14 : ℝ) / 2) + (u.c15 : ℝ) * (y 15 + (v.get 15 : ℝ) / 2) =
      (u.c0 : ℝ) * (y 0 + (v.c0 : ℝ) / 2) + (u.c1 : ℝ) * (y 1 + (v.c1 : ℝ) / 2) +
      (u.c2 : ℝ) * (y 2 + (v.c2 : ℝ) / 2) + (u.c3 : ℝ) * (y 3 + (v.c3 : ℝ) / 2) +
      (u.c4 : ℝ) * (y 4 + (v.c4 : ℝ) / 2) + (u.c5 : ℝ) * (y 5 + (v.c5 : ℝ) / 2) +
      (u.c6 : ℝ) * (y 6 + (v.c6 : ℝ) / 2) + (u.c7 : ℝ) * (y 7 + (v.c7 : ℝ) / 2) +
      (u.c8 : ℝ) * (y 8 + (v.c8 : ℝ) / 2) + (u.c9 : ℝ) * (y 9 + (v.c9 : ℝ) / 2) +
      (u.c10 : ℝ) * (y 10 + (v.c10 : ℝ) / 2) + (u.c11 : ℝ) * (y 11 + (v.c11 : ℝ) / 2) +
      (u.c12 : ℝ) * (y 12 + (v.c12 : ℝ) / 2) + (u.c13 : ℝ) * (y 13 + (v.c13 : ℝ) / 2) +
      (u.c14 : ℝ) * (y 14 + (v.c14 : ℝ) / 2) + (u.c15 : ℝ) * (y 15 + (v.c15 : ℝ) / 2) := rfl
  unfold dot16R dot16
  rw [h]
  simp only [Int.cast_add, Int.cast_mul]
  ring

theorem int_cast_ne_zero_real {n : Int} (hn : n ≠ 0) : (n : ℝ) ≠ 0 := by
  intro h
  cases Int.lt_or_gt_of_ne hn with
  | inl hlt =>
    have hR : (n : ℝ) < 0 := Int.cast_lt_zero.mpr hlt
    linarith
  | inr hgt =>
    have hR : (0 : ℝ) < (n : ℝ) := Int.cast_pos.mpr hgt
    linarith

theorem dot16R_linCombVec_eq (cs : List (Vec16I × Int)) (ms : List Int) (x : Fin 16 → ℝ)
    (hlen : cs.length = ms.length)
    (heq : ∀ e ∈ cs, dot16R e.1 x = (e.2 : ℝ)) :
    dot16R (linCombVec cs ms) x = (linCombRhs cs ms : ℝ) := by
  induction cs generalizing ms with
  | nil =>
    cases ms with
    | nil => simp only [linCombVec, linCombRhs, dot16R_zero, Int.cast_zero]
    | cons m ms => simp at hlen
  | cons hd cs ih =>
    cases ms with
    | nil => simp at hlen
    | cons m ms =>
      cases hd with
      | mk v b =>
        simp only [linCombVec, linCombRhs, dot16R_add, dot16R_smul, Int.cast_add, Int.cast_mul]
        have hhead : dot16R v x = (b : ℝ) := heq (v, b) (List.Mem.head cs)
        have hlen' : cs.length = ms.length := by
          simp only [List.length_cons] at hlen
          omega
        have htail : dot16R (linCombVec cs ms) x = (linCombRhs cs ms : ℝ) :=
          ih ms hlen' (fun e he => heq e (List.Mem.tail (v, b) he))
        rw [hhead, htail]

theorem dot16R_linCombVec_le (cs : List (Vec16I × Int)) (ls : List Int) (x : Fin 16 → ℝ)
    (hlen : cs.length = ls.length)
    (hnn : ∀ l ∈ ls, (0 : Int) ≤ l)
    (hineq : ∀ i ∈ cs, dot16R i.1 x ≤ (i.2 : ℝ)) :
    dot16R (linCombVec cs ls) x ≤ (linCombRhs cs ls : ℝ) := by
  induction cs generalizing ls with
  | nil =>
    cases ls with
    | nil =>
      simp only [linCombVec, linCombRhs, dot16R_zero, Int.cast_zero]
      linarith
    | cons l ls => simp at hlen
  | cons hd cs ih =>
    cases ls with
    | nil => simp at hlen
    | cons l ls =>
      cases hd with
      | mk v b =>
        simp only [linCombVec, linCombRhs, dot16R_add, dot16R_smul, Int.cast_add, Int.cast_mul]
        have hl : (0 : ℝ) ≤ (l : ℝ) := Int.cast_nonneg (hnn l (List.Mem.head ls))
        have hhead : dot16R v x ≤ (b : ℝ) := hineq (v, b) (List.Mem.head cs)
        have hterm : (l : ℝ) * dot16R v x ≤ (l : ℝ) * (b : ℝ) :=
          mul_le_mul_of_nonneg_left hhead hl
        have hlen' : cs.length = ls.length := by
          simp only [List.length_cons] at hlen
          omega
        have htail : dot16R (linCombVec cs ls) x ≤ (linCombRhs cs ls : ℝ) :=
          ih ls hlen'
            (fun l' hl' => hnn l' (List.Mem.tail l hl'))
            (fun i hi => hineq i (List.Mem.tail (v, b) hi))
        linarith

/-! ### First-Principles Barnes–Wall Lattice `BW₁₆` and Norm-12 Voronoi Facet `F_{v₁₂}(BW₁₆)` -/

/-- Affine Boolean codeword bit for the 1st-order Reed–Muller code `RM(1, 4) ⊂ {0, 1}^{16}`
    at coordinate `i : Fin 16` with binary digits `(b0, b1, b2, b3)` of `i.val`. -/
def rm14Bit (a₀ a₁ a₂ a₃ a₄ : Bool) (i : Fin 16) : Int :=
  let b0 := i.val % 2 == 1
  let b1 := (i.val / 2) % 2 == 1
  let b2 := (i.val / 4) % 2 == 1
  let b3 := (i.val / 8) % 2 == 1
  if xor a₀ (xor (a₁ && b0) (xor (a₂ && b1) (xor (a₃ && b2) (a₄ && b3)))) then 1 else 0

/-- The 16-coordinate `{0, 1}` codeword of `RM(1, 4)` for Boolean coefficients `(a₀, a₁, a₂, a₃, a₄)`. -/
def rm14Codeword (a₀ a₁ a₂ a₃ a₄ : Bool) : Vec16I :=
  ⟨rm14Bit a₀ a₁ a₂ a₃ a₄ 0,  rm14Bit a₀ a₁ a₂ a₃ a₄ 1,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 2,  rm14Bit a₀ a₁ a₂ a₃ a₄ 3,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 4,  rm14Bit a₀ a₁ a₂ a₃ a₄ 5,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 6,  rm14Bit a₀ a₁ a₂ a₃ a₄ 7,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 8,  rm14Bit a₀ a₁ a₂ a₃ a₄ 9,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 10, rm14Bit a₀ a₁ a₂ a₃ a₄ 11,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 12, rm14Bit a₀ a₁ a₂ a₃ a₄ 13,
   rm14Bit a₀ a₁ a₂ a₃ a₄ 14, rm14Bit a₀ a₁ a₂ a₃ a₄ 15⟩

/-- The checkerboard lattice `D₁₆ = { q ∈ ℤ¹⁶ : ∑ qᵢ ∈ 2ℤ }`. -/
def InD16 (q : Vec16I) : Prop :=
  ∃ k : Int, q.coordSum = 2 * k

/-- First-principles Barnes–Wall lattice `BW₁₆ = RM(1, 4) + 2 D₁₆ ⊂ ℤ¹⁶`
    (norm-8 minimal vectors, covolume `2¹² = 4096`). -/
def InBW16 (w : Vec16I) : Prop :=
  ∃ (a₀ a₁ a₂ a₃ a₄ : Bool) (q : Vec16I),
    InD16 q ∧ w = Vec16I.add (rm14Codeword a₀ a₁ a₂ a₃ a₄) (Vec16I.smul 2 q)

/-- Exact O(1) decidable membership checker for `BW₁₆ = RM(1, 4) + 2 D₁₆`. -/
def isInBW16 (w : Vec16I) : Bool :=
  let a₀ := (w.c0 % 2) != 0
  let a₁ := xor a₀ ((w.c1 % 2) != 0)
  let a₂ := xor a₀ ((w.c2 % 2) != 0)
  let a₃ := xor a₀ ((w.c4 % 2) != 0)
  let a₄ := xor a₀ ((w.c8 % 2) != 0)
  let c := rm14Codeword a₀ a₁ a₂ a₃ a₄
  let q := (Vec16I.sub w c).divInt 2
  let k := q.coordSum / 2
  w.beq (Vec16I.add c (Vec16I.smul 2 q)) && (q.coordSum == 2 * k)

theorem isInBW16_sound (w : Vec16I) (h : isInBW16 w = true) : InBW16 w := by
  unfold isInBW16 at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨_, _, _, _, _, _, ⟨_, h.2⟩, Vec16I.eq_of_beq h.1⟩

/-- The canonical norm-12 Voronoi-relevant vector `v₁₂ ∈ BW₁₆` (`‖v₁₂‖² = 12`). -/
def v12BW16 : Vec16I :=
  ⟨(-1), 1, 1, 1, 1, 1, 1, 1, (-2), 0, 0, 0, 0, 0, 0, 0⟩

theorem v12BW16_in_BW16 : InBW16 v12BW16 :=
  isInBW16_sound v12BW16 (by decide +kernel)

theorem v12BW16_norm_sq : dot16 v12BW16 v12BW16 = 12 := by
  decide +kernel

/-- The centered 15-dimensional norm-12 Voronoi facet `F_{v₁₂}(BW₁₆) ⊂ v₁₂^⊥ ⊂ ℝ¹⁶`:
    `y ∈ F_{v₁₂}(BW₁₆)` iff `v₁₂ · y = 0` and `x = y + (1/2) v₁₂` satisfies every Voronoi
    bisector inequality `w · x ≤ ‖w‖² / 2` over all `w ∈ BW₁₆`. -/
def InBW16VoronoiFacetF12 (y : Fin 16 → ℝ) : Prop :=
  dot16R v12BW16 y = 0 ∧
  ∀ w : Vec16I, InBW16 w →
    dot16R w (fun i => y i + (v12BW16.get i : ℝ) / 2) ≤ (dot16 w w : ℝ) / 2

private theorem int_mul_sub_one_nonneg (z : Int) : (0 : Int) ≤ z * (z - 1) := by
  have h : z ≤ 0 ∨ 1 ≤ z := by omega
  rcases h with hle | hge
  · exact mul_nonneg_of_nonpos_of_nonpos hle (by omega)
  · exact mul_nonneg (by omega) (by omega)

private theorem int_mul_add_one_nonneg (z : Int) : (0 : Int) ≤ z * (z + 1) := by
  have h : z ≤ -1 ∨ 0 ≤ z := by omega
  rcases h with hle | hge
  · exact mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
  · exact mul_nonneg hge (by omega)

private theorem int_sq_ge_one_of_ne_zero {z : Int} (hz : z ≠ 0) : (1 : Int) ≤ z * z := by
  have h : z ≤ -1 ∨ 1 ≤ z := by omega
  rcases h with hle | hge
  · have hpos : (1 : Int) ≤ -z := by omega
    have hmul : (1 : Int) * 1 ≤ (-z) * (-z) := mul_le_mul hpos hpos (by omega) (by omega)
    linarith
  · have hmul : (1 : Int) * 1 ≤ z * z := mul_le_mul hge hge (by omega) (by omega)
    linarith

private theorem rm14Bit_8_11_even_sum (a₀ a₁ a₂ a₃ a₄ : Bool) :
    (rm14Bit a₀ a₁ a₂ a₃ a₄ 8 + rm14Bit a₀ a₁ a₂ a₃ a₄ 9 +
     rm14Bit a₀ a₁ a₂ a₃ a₄ 10 + rm14Bit a₀ a₁ a₂ a₃ a₄ 11) % 2 = 0 := by
  revert a₀ a₁ a₂ a₃ a₄
  decide +kernel

/-- Explicit non-emptiness witness: the facet center `y = 0` (corresponding to `x = v₁₂ / 2`)
    lies in the true Voronoi facet `F_{v₁₂}(BW₁₆)`. -/
theorem zero_in_BW16VoronoiFacetF12 : InBW16VoronoiFacetF12 (fun _ => (0 : ℝ)) := by
  constructor
  · exact dot16R_zero_vec v12BW16
  · intro w hw
    rw [dot16R_add_half, dot16R_zero_vec, zero_add]
    have hdiff_id :
        dot16 w w - dot16 w v12BW16 =
          w.c0 * (w.c0 + 1) +
          w.c1 * (w.c1 - 1) + w.c2 * (w.c2 - 1) + w.c3 * (w.c3 - 1) +
          w.c4 * (w.c4 - 1) + w.c5 * (w.c5 - 1) + w.c6 * (w.c6 - 1) + w.c7 * (w.c7 - 1) +
          (w.c8 * (w.c8 + 2) + w.c9 * w.c9 + w.c10 * w.c10 + w.c11 * w.c11) +
          w.c12 * w.c12 + w.c13 * w.c13 + w.c14 * w.c14 + w.c15 * w.c15 := by
      unfold dot16 v12BW16
      ring
    have h8_11 : (0 : Int) ≤ w.c8 * (w.c8 + 2) + w.c9 * w.c9 + w.c10 * w.c10 + w.c11 * w.c11 := by
      by_cases h8 : w.c8 = -1
      · by_cases h9 : w.c9 = 0
        · by_cases h10 : w.c10 = 0
          · by_cases h11 : w.c11 = 0
            · rcases hw with ⟨a₀, a₁, a₂, a₃, a₄, q, _, hwEq⟩
              have hc8 : w.c8 = rm14Bit a₀ a₁ a₂ a₃ a₄ 8 + 2 * q.c8 := congrArg Vec16I.c8 hwEq
              have hc9 : w.c9 = rm14Bit a₀ a₁ a₂ a₃ a₄ 9 + 2 * q.c9 := congrArg Vec16I.c9 hwEq
              have hc10 : w.c10 = rm14Bit a₀ a₁ a₂ a₃ a₄ 10 + 2 * q.c10 := congrArg Vec16I.c10 hwEq
              have hc11 : w.c11 = rm14Bit a₀ a₁ a₂ a₃ a₄ 11 + 2 * q.c11 := congrArg Vec16I.c11 hwEq
              have hsum := rm14Bit_8_11_even_sum a₀ a₁ a₂ a₃ a₄
              exfalso
              omega
            · have := int_sq_ge_one_of_ne_zero h11
              have h9s := mul_self_nonneg w.c9
              have h10s := mul_self_nonneg w.c10
              rw [h8]; linarith
          · have := int_sq_ge_one_of_ne_zero h10
            have h9s := mul_self_nonneg w.c9
            have h11s := mul_self_nonneg w.c11
            rw [h8]; linarith
        · have := int_sq_ge_one_of_ne_zero h9
          have h10s := mul_self_nonneg w.c10
          have h11s := mul_self_nonneg w.c11
          rw [h8]; linarith
      · have h8_nonneg : (0 : Int) ≤ w.c8 * (w.c8 + 2) := by
          have hcase : w.c8 ≤ -2 ∨ 0 ≤ w.c8 := by omega
          rcases hcase with hle | hge
          · exact mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
          · exact mul_nonneg hge (by omega)
        have h9s := mul_self_nonneg w.c9
        have h10s := mul_self_nonneg w.c10
        have h11s := mul_self_nonneg w.c11
        linarith
    have h0 := int_mul_add_one_nonneg w.c0
    have h1 := int_mul_sub_one_nonneg w.c1
    have h2 := int_mul_sub_one_nonneg w.c2
    have h3 := int_mul_sub_one_nonneg w.c3
    have h4 := int_mul_sub_one_nonneg w.c4
    have h5 := int_mul_sub_one_nonneg w.c5
    have h6 := int_mul_sub_one_nonneg w.c6
    have h7 := int_mul_sub_one_nonneg w.c7
    have h12 := mul_self_nonneg w.c12
    have h13 := mul_self_nonneg w.c13
    have h14 := mul_self_nonneg w.c14
    have h15 := mul_self_nonneg w.c15
    have hint : dot16 w v12BW16 ≤ dot16 w w := by linarith
    have hreal : (dot16 w v12BW16 : ℝ) ≤ (dot16 w w : ℝ) := Int.cast_le.mpr hint
    linarith

/-- Exact geometric characterization of the `F_{v₁₂}(BW₁₆)` facet-defining halfspaces
    `N · y ≤ 6` (72 from `W8_6`, 378 from `W8_4`, 378 from `W12_8` = 828 total),
    each arising from an explicit neighbor `w ∈ BW₁₆` projected orthogonally onto `v₁₂^⊥`. -/
def IsBW16F12Halfspace (N : Vec16I) (rhs : Int) : Prop :=
  rhs = 6 ∧ dot16 N v12BW16 = 0 ∧
  ∃ w : Vec16I, InBW16 w ∧
    ((dot16 w w = 8 ∧ dot16 w v12BW16 = 6 ∧
      N = Vec16I.add (Vec16I.smul 6 w) (Vec16I.smul (-3) v12BW16)) ∨
     (dot16 w w = 8 ∧ dot16 w v12BW16 = 4 ∧
      N = Vec16I.add (Vec16I.smul 3 w) (Vec16I.smul (-1) v12BW16)) ∨
     (dot16 w w = 12 ∧ dot16 w v12BW16 = 8 ∧
      N = Vec16I.add (Vec16I.smul 3 w) (Vec16I.smul (-2) v12BW16)))

def checkBW16F12Class (N : Vec16I) (mulV12 divK negV12 targetNorm targetDot : Int) : Bool :=
  let w := (Vec16I.add N (Vec16I.smul mulV12 v12BW16)).divInt divK
  N.beq (Vec16I.add (Vec16I.smul divK w) (Vec16I.smul negV12 v12BW16)) &&
  (dot16 w w == targetNorm) && (dot16 w v12BW16 == targetDot) && isInBW16 w

def checkBW16F12Halfspace (N : Vec16I) (rhs : Int) : Bool :=
  (rhs == 6) &&
  (dot16 N v12BW16 == 0) &&
  (checkBW16F12Class N 3 6 (-3) 8 6 ||
   checkBW16F12Class N 1 3 (-1) 8 4 ||
   checkBW16F12Class N 2 3 (-2) 12 8)

theorem checkBW16F12Halfspace_sound (N : Vec16I) (rhs : Int)
    (h : checkBW16F12Halfspace N rhs = true) :
    IsBW16F12Halfspace N rhs := by
  unfold checkBW16F12Halfspace at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
  refine ⟨h.1.1, h.1.2, ?_⟩
  rcases h.2 with (h1 | h2) | h3
  · unfold checkBW16F12Class at h1
    simp only [Bool.and_eq_true, beq_iff_eq] at h1
    exact ⟨_, isInBW16_sound _ h1.2, Or.inl ⟨h1.1.1.2, h1.1.2, Vec16I.eq_of_beq h1.1.1.1⟩⟩
  · unfold checkBW16F12Class at h2
    simp only [Bool.and_eq_true, beq_iff_eq] at h2
    exact ⟨_, isInBW16_sound _ h2.2, Or.inr (Or.inl ⟨h2.1.1.2, h2.1.2, Vec16I.eq_of_beq h2.1.1.1⟩)⟩
  · unfold checkBW16F12Class at h3
    simp only [Bool.and_eq_true, beq_iff_eq] at h3
    exact ⟨_, isInBW16_sound _ h3.2, Or.inr (Or.inr ⟨h3.1.1.2, h3.1.2, Vec16I.eq_of_beq h3.1.1.1⟩)⟩

/-- Geometric Voronoi Inequality Bridge: every `F_{v₁₂}(BW₁₆)` halfspace `N · y ≤ rhs`
    holds unconditionally for every point `y ∈ F_{v₁₂}(BW₁₆)`. -/
theorem isBW16F12Halfspace_valid_on_facet (N : Vec16I) (rhs : Int)
    (h : IsBW16F12Halfspace N rhs) (y : Fin 16 → ℝ) (hy : InBW16VoronoiFacetF12 y) :
    dot16R N y ≤ (rhs : ℝ) := by
  rcases h with ⟨hrhs, _, w, hwBW, hcases⟩
  have hwy := hy.2 w hwBW
  rw [dot16R_add_half] at hwy
  have hv12 : dot16R v12BW16 y = 0 := hy.1
  subst hrhs
  rcases hcases with ⟨hn, hd, hN⟩ | ⟨hn, hd, hN⟩ | ⟨hn, hd, hN⟩
  · rw [hN, dot16R_add, dot16R_smul, dot16R_smul, hv12]
    rw [hn, hd] at hwy
    simp only [Int.cast_ofNat, Int.cast_neg] at hwy ⊢
    linarith
  · rw [hN, dot16R_add, dot16R_smul, dot16R_smul, hv12]
    rw [hn, hd] at hwy
    simp only [Int.cast_ofNat, Int.cast_neg, Int.cast_one] at hwy ⊢
    linarith
  · rw [hN, dot16R_add, dot16R_smul, dot16R_smul, hv12]
    rw [hn, hd] at hwy
    simp only [Int.cast_ofNat, Int.cast_neg] at hwy ⊢
    linarith

/-- A valid equality constraint defining a candidate face of `F_{v₁₂}(BW₁₆)`:
    either the facet hyperplane `(v₁₂, 0)` or a true `F_{v₁₂}(BW₁₆)` halfspace boundary. -/
def BW16F12FaceConstraint (e : Vec16I × Int) : Prop :=
  (e.1 = v12BW16 ∧ e.2 = 0) ∨ IsBW16F12Halfspace e.1 e.2

def isV12Eq (e : Vec16I × Int) : Bool :=
  (e.2 == 0) && e.1.beq v12BW16

def checkEqsBW16F12 (eqs : List (Vec16I × Int)) : Bool :=
  eqs.any isV12Eq &&
  eqs.all (fun e => isV12Eq e || checkBW16F12Halfspace e.1 e.2)

theorem isV12Eq_sound (e : Vec16I × Int) (h : isV12Eq e = true) :
    e.1 = v12BW16 ∧ e.2 = 0 := by
  unfold isV12Eq at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨Vec16I.eq_of_beq h.2, h.1⟩

theorem checkEqsBW16F12_sound (eqs : List (Vec16I × Int)) (h : checkEqsBW16F12 eqs = true) :
    (∀ e ∈ eqs, BW16F12FaceConstraint e) ∧ (v12BW16, (0 : Int)) ∈ eqs := by
  unfold checkEqsBW16F12 at h
  simp only [Bool.and_eq_true, List.any_eq_true, List.all_eq_true, Bool.or_eq_true] at h
  constructor
  · intro e heMem
    rcases h.2 e heMem with hV12 | hHalf
    · exact Or.inl (isV12Eq_sound e hV12)
    · exact Or.inr (checkBW16F12Halfspace_sound e.1 e.2 hHalf)
  · rcases h.1 with ⟨e, heMem, heV12⟩
    have ⟨h1, h2⟩ := isV12Eq_sound e heV12
    cases e
    simp only at h1 h2
    subst h1
    subst h2
    exact heMem

/-! ### Certificate Structures, Decidable Checkers, and Geometric `F_{v₁₂}(BW₁₆)` Soundness Bridges -/

/-- Certificate proving a system of `F_{v₁₂}(BW₁₆)` equalities has empty affine hull. -/
structure ParallelEmptyCert where
  eqs : List (Vec16I × Int)
  mus : List Int

/-- Certificate proving a candidate face of `F_{v₁₂}(BW₁₆)` is empty. -/
structure EmptyFaceCert where
  eqs : List (Vec16I × Int)
  ineqs : List (Vec16I × Int)
  mus : List Int
  lams : List Int

/-- Certificate proving a candidate face of `F_{v₁₂}(BW₁₆)` drops dimension strictly:
    every point in the face satisfies `dot16R forcedNormal y = forcedRhs`, and
    `nullWitness` is orthogonal to every equality normal yet non-orthogonal to `forcedNormal`. -/
structure LowerDimFaceCert where
  eqs : List (Vec16I × Int)
  ineqs : List (Vec16I × Int)
  mus : List Int
  lams : List Int
  forcedNormal : Vec16I
  forcedRhs : Int
  nullWitness : Vec16I

/-- Tagged union of all three exact Farkas pruning certificate types. -/
inductive FarkasCert where
  | parallelEmpty (c : ParallelEmptyCert)
  | emptyFace (c : EmptyFaceCert)
  | lowerDimFace (c : LowerDimFaceCert)

def checkParallelEmptyAlgebraic (c : ParallelEmptyCert) : Bool :=
  (c.eqs.length == c.mus.length) &&
  (linCombVec c.eqs c.mus).isZero &&
  (linCombRhs c.eqs c.mus != 0)

def checkEmptyFaceAlgebraic (c : EmptyFaceCert) : Bool :=
  (c.eqs.length == c.mus.length) &&
  (c.ineqs.length == c.lams.length) &&
  (c.lams.all fun l => decide (0 ≤ l)) &&
  (Vec16I.add (linCombVec c.ineqs c.lams) (linCombVec c.eqs c.mus)).isZero &&
  decide (linCombRhs c.ineqs c.lams + linCombRhs c.eqs c.mus < 0)

def checkLowerDimFaceAlgebraic (c : LowerDimFaceCert) : Bool :=
  match c.ineqs, c.lams with
  | (fn, fr) :: restI, lam0 :: restL =>
    fn.beq c.forcedNormal &&
    (fr == c.forcedRhs) &&
    decide (0 < lam0) &&
    (c.eqs.length == c.mus.length) &&
    (restI.length == restL.length) &&
    (restL.all fun l => decide (0 ≤ l)) &&
    (Vec16I.add (linCombVec ((fn, fr) :: restI) (lam0 :: restL)) (linCombVec c.eqs c.mus)).isZero &&
    (linCombRhs ((fn, fr) :: restI) (lam0 :: restL) + linCombRhs c.eqs c.mus == 0) &&
    (c.eqs.all fun e => dot16 e.1 c.nullWitness == 0) &&
    (dot16 c.forcedNormal c.nullWitness != 0)
  | _, _ => false

def checkFarkasCertAlgebraic : FarkasCert → Bool
  | .parallelEmpty c => checkParallelEmptyAlgebraic c
  | .emptyFace c => checkEmptyFaceAlgebraic c
  | .lowerDimFace c => checkLowerDimFaceAlgebraic c

/-- Exact polytope-membership binding checker tying every equality, inequality, and forced
    constraint of a certificate directly to `F_{v₁₂}(BW₁₆)`. -/
def checkBW16F12Binding : FarkasCert → Bool
  | .parallelEmpty c => checkEqsBW16F12 c.eqs
  | .emptyFace c =>
      checkEqsBW16F12 c.eqs &&
      c.ineqs.all (fun i => checkBW16F12Halfspace i.1 i.2)
  | .lowerDimFace c =>
      checkEqsBW16F12 c.eqs &&
      c.ineqs.all (fun i => checkBW16F12Halfspace i.1 i.2) &&
      checkBW16F12Halfspace c.forcedNormal c.forcedRhs

def checkParallelEmpty (c : ParallelEmptyCert) : Bool :=
  checkEqsBW16F12 c.eqs && checkParallelEmptyAlgebraic c

def checkEmptyFace (c : EmptyFaceCert) : Bool :=
  checkEqsBW16F12 c.eqs &&
  c.ineqs.all (fun i => checkBW16F12Halfspace i.1 i.2) &&
  checkEmptyFaceAlgebraic c

def checkLowerDimFace (c : LowerDimFaceCert) : Bool :=
  checkEqsBW16F12 c.eqs &&
  c.ineqs.all (fun i => checkBW16F12Halfspace i.1 i.2) &&
  checkBW16F12Halfspace c.forcedNormal c.forcedRhs &&
  checkLowerDimFaceAlgebraic c

def checkFarkasCert : FarkasCert → Bool
  | .parallelEmpty c => checkParallelEmpty c
  | .emptyFace c => checkEmptyFace c
  | .lowerDimFace c => checkLowerDimFace c

theorem checkFarkasCert_eq_binding_and_algebraic (c : FarkasCert) :
    checkFarkasCert c = (checkBW16F12Binding c && checkFarkasCertAlgebraic c) := by
  cases c <;> rfl

/-- Geometric `F_{v₁₂}(BW₁₆)` soundness statement for each Farkas certificate kind:
    binds every face equality and forced constraint to `F_{v₁₂}(BW₁₆)` and proves
    face emptiness or strict dimension drop directly on `InBW16VoronoiFacetF12`. -/
def FarkasCertSound : FarkasCert → Prop
  | .parallelEmpty c =>
      (∀ e ∈ c.eqs, BW16F12FaceConstraint e) ∧
      (v12BW16, (0 : Int)) ∈ c.eqs ∧
      ¬ ∃ y : Fin 16 → ℝ, ∀ e ∈ c.eqs, dot16R e.1 y = (e.2 : ℝ)
  | .emptyFace c =>
      (∀ eq ∈ c.eqs, BW16F12FaceConstraint eq) ∧
      (v12BW16, (0 : Int)) ∈ c.eqs ∧
      ¬ ∃ y : Fin 16 → ℝ,
        InBW16VoronoiFacetF12 y ∧
        ∀ eq ∈ c.eqs, dot16R eq.1 y = (eq.2 : ℝ)
  | .lowerDimFace c =>
      (∀ eq ∈ c.eqs, BW16F12FaceConstraint eq) ∧
      (v12BW16, (0 : Int)) ∈ c.eqs ∧
      IsBW16F12Halfspace c.forcedNormal c.forcedRhs ∧
      (∀ y : Fin 16 → ℝ,
        InBW16VoronoiFacetF12 y →
        (∀ eq ∈ c.eqs, dot16R eq.1 y = (eq.2 : ℝ)) →
        dot16R c.forcedNormal y = (c.forcedRhs : ℝ)) ∧
      (∃ w : Fin 16 → ℝ,
        (∀ eq ∈ c.eqs, dot16R eq.1 w = 0) ∧
        dot16R c.forcedNormal w ≠ 0)

theorem checkParallelEmptyAlgebraic_sound (c : ParallelEmptyCert)
    (h : checkParallelEmptyAlgebraic c = true) :
    ¬ ∃ x : Fin 16 → ℝ, ∀ e ∈ c.eqs, dot16R e.1 x = (e.2 : ℝ) := by
  unfold checkParallelEmptyAlgebraic at h
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at h
  have hlen := h.1.1
  have hvec := h.1.2
  have hrhs := h.2
  intro hxEx
  cases hxEx with
  | intro x hx =>
    have h1 : dot16R (linCombVec c.eqs c.mus) x = (linCombRhs c.eqs c.mus : ℝ) :=
      dot16R_linCombVec_eq c.eqs c.mus x hlen hx
    rw [Vec16I.eq_zero_of_isZero hvec, dot16R_zero] at h1
    exact int_cast_ne_zero_real hrhs h1.symm

theorem checkEmptyFaceAlgebraic_sound (c : EmptyFaceCert)
    (h : checkEmptyFaceAlgebraic c = true) :
    ¬ ∃ x : Fin 16 → ℝ,
      (∀ e ∈ c.eqs, dot16R e.1 x = (e.2 : ℝ)) ∧
      (∀ i ∈ c.ineqs, dot16R i.1 x ≤ (i.2 : ℝ)) := by
  unfold checkEmptyFaceAlgebraic at h
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  have hlenE := h.1.1.1.1
  have hlenI := h.1.1.1.2
  have hnn := h.1.1.2
  have hvec := h.1.2
  have hrhs := h.2
  intro hxEx
  cases hxEx with
  | intro x hx =>
    have hE : dot16R (linCombVec c.eqs c.mus) x = (linCombRhs c.eqs c.mus : ℝ) :=
      dot16R_linCombVec_eq c.eqs c.mus x hlenE hx.1
    have hI : dot16R (linCombVec c.ineqs c.lams) x ≤ (linCombRhs c.ineqs c.lams : ℝ) :=
      dot16R_linCombVec_le c.ineqs c.lams x hlenI hnn hx.2
    have hsum0 : dot16R (linCombVec c.ineqs c.lams) x + dot16R (linCombVec c.eqs c.mus) x = 0 := by
      rw [← dot16R_add, Vec16I.eq_zero_of_isZero hvec, dot16R_zero]
    have hrhsR : ((linCombRhs c.ineqs c.lams + linCombRhs c.eqs c.mus : Int) : ℝ) < 0 :=
      Int.cast_lt_zero.mpr hrhs
    rw [Int.cast_add] at hrhsR
    linarith

theorem checkLowerDimFaceAlgebraic_sound (c : LowerDimFaceCert)
    (h : checkLowerDimFaceAlgebraic c = true) :
    (∀ x : Fin 16 → ℝ,
      (∀ e ∈ c.eqs, dot16R e.1 x = (e.2 : ℝ)) →
      (∀ i ∈ c.ineqs, dot16R i.1 x ≤ (i.2 : ℝ)) →
      dot16R c.forcedNormal x = (c.forcedRhs : ℝ)) ∧
    (∃ w : Fin 16 → ℝ,
      (∀ e ∈ c.eqs, dot16R e.1 w = 0) ∧
      dot16R c.forcedNormal w ≠ 0) := by
  cases hi : c.ineqs with
  | nil => simp [checkLowerDimFaceAlgebraic, hi] at h
  | cons hdI restI =>
    cases hdI with
    | mk fn fr =>
      cases hl : c.lams with
      | nil => simp [checkLowerDimFaceAlgebraic, hi, hl] at h
      | cons lam0 restL =>
        simp only [checkLowerDimFaceAlgebraic, hi, hl, Bool.and_eq_true, beq_iff_eq, bne_iff_ne,
          List.all_eq_true, decide_eq_true_eq] at h
        have hfnEq : fn = c.forcedNormal := Vec16I.eq_of_beq h.1.1.1.1.1.1.1.1.1
        have hfr : fr = c.forcedRhs := h.1.1.1.1.1.1.1.1.2
        have hlam0 : (0 : Int) < lam0 := h.1.1.1.1.1.1.1.2
        have hlenE : c.eqs.length = c.mus.length := h.1.1.1.1.1.1.2
        have hlenR : restI.length = restL.length := h.1.1.1.1.1.2
        have hnnR : ∀ l ∈ restL, (0 : Int) ≤ l := h.1.1.1.1.2
        have hvec := h.1.1.1.2
        have hrhs := h.1.1.2
        have hnullE := h.1.2
        have hnullF := h.2
        subst hfnEq
        subst hfr
        constructor
        · intro x hxE hxI
          have hxHead : dot16R c.forcedNormal x ≤ (c.forcedRhs : ℝ) :=
            hxI (c.forcedNormal, c.forcedRhs) (List.Mem.head restI)
          have hxRest : ∀ i ∈ restI, dot16R i.1 x ≤ (i.2 : ℝ) :=
            fun i hi' => hxI i (List.Mem.tail (c.forcedNormal, c.forcedRhs) hi')
          have hE : dot16R (linCombVec c.eqs c.mus) x = (linCombRhs c.eqs c.mus : ℝ) :=
            dot16R_linCombVec_eq c.eqs c.mus x hlenE hxE
          have hR : dot16R (linCombVec restI restL) x ≤ (linCombRhs restI restL : ℝ) :=
            dot16R_linCombVec_le restI restL x hlenR hnnR hxRest
          have hsum0 :
              (lam0 : ℝ) * dot16R c.forcedNormal x + dot16R (linCombVec restI restL) x +
                dot16R (linCombVec c.eqs c.mus) x = 0 := by
            have hv := Vec16I.eq_zero_of_isZero hvec
            have h0 :
                dot16R (Vec16I.add
                  (linCombVec ((c.forcedNormal, c.forcedRhs) :: restI) (lam0 :: restL))
                  (linCombVec c.eqs c.mus)) x = 0 := by
              rw [hv, dot16R_zero]
            simp only [linCombVec, dot16R_add, dot16R_smul] at h0
            exact h0
          have hrhs0 :
              (lam0 : ℝ) * (c.forcedRhs : ℝ) + (linCombRhs restI restL : ℝ) +
                (linCombRhs c.eqs c.mus : ℝ) = 0 := by
            have hr :
                ((linCombRhs ((c.forcedNormal, c.forcedRhs) :: restI) (lam0 :: restL) +
                  linCombRhs c.eqs c.mus : Int) : ℝ) = 0 := by
              rw [hrhs, Int.cast_zero]
            simp only [linCombRhs, Int.cast_add, Int.cast_mul] at hr
            exact hr
          have hlam0R : (0 : ℝ) < (lam0 : ℝ) := Int.cast_pos.mpr hlam0
          cases lt_or_eq_of_le hxHead with
          | inl hlt =>
            have hprod_lt :
                (lam0 : ℝ) * dot16R c.forcedNormal x < (lam0 : ℝ) * (c.forcedRhs : ℝ) :=
              mul_lt_mul_of_pos_left hlt hlam0R
            linarith
          | inr heq => exact heq
        · refine ⟨fun i => (c.nullWitness.get i : ℝ), ?_, ?_⟩
          · intro e he
            rw [dot16R_of_vec16, hnullE e he, Int.cast_zero]
          · rw [dot16R_of_vec16]
            exact int_cast_ne_zero_real hnullF

theorem checkParallelEmpty_sound (c : ParallelEmptyCert) (h : checkParallelEmpty c = true) :
    (∀ e ∈ c.eqs, BW16F12FaceConstraint e) ∧
    (v12BW16, (0 : Int)) ∈ c.eqs ∧
    ¬ ∃ y : Fin 16 → ℝ, ∀ e ∈ c.eqs, dot16R e.1 y = (e.2 : ℝ) := by
  unfold checkParallelEmpty at h
  simp only [Bool.and_eq_true] at h
  have ⟨hAll, hMem⟩ := checkEqsBW16F12_sound c.eqs h.1
  exact ⟨hAll, hMem, checkParallelEmptyAlgebraic_sound c h.2⟩

theorem checkEmptyFace_sound (c : EmptyFaceCert) (h : checkEmptyFace c = true) :
    (∀ eq ∈ c.eqs, BW16F12FaceConstraint eq) ∧
    (v12BW16, (0 : Int)) ∈ c.eqs ∧
    ¬ ∃ y : Fin 16 → ℝ,
      InBW16VoronoiFacetF12 y ∧
      ∀ eq ∈ c.eqs, dot16R eq.1 y = (eq.2 : ℝ) := by
  unfold checkEmptyFace at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  have ⟨hAll, hMem⟩ := checkEqsBW16F12_sound c.eqs h.1.1
  refine ⟨hAll, hMem, ?_⟩
  intro ⟨y, hyFacet, hyEqs⟩
  have hyIneqs : ∀ i ∈ c.ineqs, dot16R i.1 y ≤ (i.2 : ℝ) := fun i hi =>
    isBW16F12Halfspace_valid_on_facet i.1 i.2
      (checkBW16F12Halfspace_sound i.1 i.2 (h.1.2 i hi)) y hyFacet
  exact checkEmptyFaceAlgebraic_sound c h.2 ⟨y, hyEqs, hyIneqs⟩

theorem checkLowerDimFace_sound (c : LowerDimFaceCert) (h : checkLowerDimFace c = true) :
    (∀ eq ∈ c.eqs, BW16F12FaceConstraint eq) ∧
    (v12BW16, (0 : Int)) ∈ c.eqs ∧
    IsBW16F12Halfspace c.forcedNormal c.forcedRhs ∧
    (∀ y : Fin 16 → ℝ,
      InBW16VoronoiFacetF12 y →
      (∀ eq ∈ c.eqs, dot16R eq.1 y = (eq.2 : ℝ)) →
      dot16R c.forcedNormal y = (c.forcedRhs : ℝ)) ∧
    (∃ w : Fin 16 → ℝ,
      (∀ eq ∈ c.eqs, dot16R eq.1 w = 0) ∧
      dot16R c.forcedNormal w ≠ 0) := by
  unfold checkLowerDimFace at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  have ⟨hAll, hMem⟩ := checkEqsBW16F12_sound c.eqs h.1.1.1
  have hForced : IsBW16F12Halfspace c.forcedNormal c.forcedRhs :=
    checkBW16F12Halfspace_sound c.forcedNormal c.forcedRhs h.1.2
  have ⟨hForceAlg, hNull⟩ := checkLowerDimFaceAlgebraic_sound c h.2
  refine ⟨hAll, hMem, hForced, ?_, hNull⟩
  intro y hyFacet hyEqs
  have hyIneqs : ∀ i ∈ c.ineqs, dot16R i.1 y ≤ (i.2 : ℝ) := fun i hi =>
    isBW16F12Halfspace_valid_on_facet i.1 i.2
      (checkBW16F12Halfspace_sound i.1 i.2 (h.1.1.2 i hi)) y hyFacet
  exact hForceAlg y hyEqs hyIneqs

theorem checkFarkasCert_sound (c : FarkasCert) (h : checkFarkasCert c = true) :
    FarkasCertSound c := by
  cases c with
  | parallelEmpty c => exact checkParallelEmpty_sound c h
  | emptyFace c => exact checkEmptyFace_sound c h
  | lowerDimFace c => exact checkLowerDimFace_sound c h

end BW16Farkas
