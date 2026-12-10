/-
  LeechT8Defs.lean
  ================
  First-principles pure-kernel Lean 4.36 mathematical definitions and algebraic soundness
  theorems for Paper #5 Leech Lattice `Λ₂₄ = (1/√8) Λ₂₄^int` on `T₈ = (1/8) Λ₂₄`:
    1. Exact 24D real inner products, `InLeechInt.neg`, even-integral divisibility
       (`8 ∣ v · w`, `16 ∣ v · v`), and exact `P = 8` finite-phase collapse (`2π(v·k₀) ∈ (π/4)ℤ`).
    2. First-principles Voronoi cell `V(T₈) = (1/8) V(Λ₂₄)` and directional caps
       (`|v · δ| ≤ 1/4` on `R₄`, `|v · δ| ≤ 3/8` on `R₆`).
    3. Universal 20-envelope soundness predicate (`UniversalEnvelopesSound`) matching `BW₁₆`-Half2
       verbatim, plus exact phase reflection symmetry `one_sub_cos_phase_reflect`.
    4. Exact zero-sqrt Cauchy-Schwarz inner-ball theorem (`923/704 < (115/100)² = 529/400`).
    5. Exact 3-box zero-MC Dawson-Sankoff polytope dominance covering all 8 rational vertices.
    6. Exact transcendental half-shell Bloch Hessian `blochHessianQuad_Leech` over all 98,280
       vectors of `R₄⁺` (each proved in `Λ₂₄^int` with `dot24 v v = 32`).
    7. Generic `n`-dimensional symmetric Cholesky-Gershgorin positivity (`n = 24, 576, 600`),
       600D lifting `lift600`, Ball/Clip S-procedure bounds, and rank-1 skew-PT nullspace `N_A`.
-/
import LeechT8Core
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Order.Ring.Cast
import Mathlib.Data.Int.Cast.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace LeechT8

/-! ### 1. Exact 24D Real Inner Products & `Λ₂₄ = (1/√8) Λ₂₄^int` Even-Integral Lemmas -/

def dot24R (v : Vec24I) (x : Fin 24 → ℝ) : ℝ :=
  (v.c0 : ℝ) * x 0 + (v.c1 : ℝ) * x 1 + (v.c2 : ℝ) * x 2 + (v.c3 : ℝ) * x 3 +
  (v.c4 : ℝ) * x 4 + (v.c5 : ℝ) * x 5 + (v.c6 : ℝ) * x 6 + (v.c7 : ℝ) * x 7 +
  (v.c8 : ℝ) * x 8 + (v.c9 : ℝ) * x 9 + (v.c10 : ℝ) * x 10 + (v.c11 : ℝ) * x 11 +
  (v.c12 : ℝ) * x 12 + (v.c13 : ℝ) * x 13 + (v.c14 : ℝ) * x 14 + (v.c15 : ℝ) * x 15 +
  (v.c16 : ℝ) * x 16 + (v.c17 : ℝ) * x 17 + (v.c18 : ℝ) * x 18 + (v.c19 : ℝ) * x 19 +
  (v.c20 : ℝ) * x 20 + (v.c21 : ℝ) * x 21 + (v.c22 : ℝ) * x 22 + (v.c23 : ℝ) * x 23

def inner24R (x y : Fin 24 → ℝ) : ℝ :=
  x 0 * y 0 + x 1 * y 1 + x 2 * y 2 + x 3 * y 3 +
  x 4 * y 4 + x 5 * y 5 + x 6 * y 6 + x 7 * y 7 +
  x 8 * y 8 + x 9 * y 9 + x 10 * y 10 + x 11 * y 11 +
  x 12 * y 12 + x 13 * y 13 + x 14 * y 14 + x 15 * y 15 +
  x 16 * y 16 + x 17 * y 17 + x 18 * y 18 + x 19 * y 19 +
  x 20 * y 20 + x 21 * y 21 + x 22 * y 22 + x 23 * y 23

def normSq24R (x : Fin 24 → ℝ) : ℝ := inner24R x x

theorem normSq24R_nonneg (x : Fin 24 → ℝ) : 0 ≤ normSq24R x := by
  unfold normSq24R inner24R
  have h0 := mul_self_nonneg (x 0); have h1 := mul_self_nonneg (x 1)
  have h2 := mul_self_nonneg (x 2); have h3 := mul_self_nonneg (x 3)
  have h4 := mul_self_nonneg (x 4); have h5 := mul_self_nonneg (x 5)
  have h6 := mul_self_nonneg (x 6); have h7 := mul_self_nonneg (x 7)
  have h8 := mul_self_nonneg (x 8); have h9 := mul_self_nonneg (x 9)
  have h10 := mul_self_nonneg (x 10); have h11 := mul_self_nonneg (x 11)
  have h12 := mul_self_nonneg (x 12); have h13 := mul_self_nonneg (x 13)
  have h14 := mul_self_nonneg (x 14); have h15 := mul_self_nonneg (x 15)
  have h16 := mul_self_nonneg (x 16); have h17 := mul_self_nonneg (x 17)
  have h18 := mul_self_nonneg (x 18); have h19 := mul_self_nonneg (x 19)
  have h20 := mul_self_nonneg (x 20); have h21 := mul_self_nonneg (x 21)
  have h22 := mul_self_nonneg (x 22); have h23 := mul_self_nonneg (x 23)
  linarith

noncomputable def sqrt8 : ℝ := Real.sqrt 8

theorem sqrt8_sq : sqrt8 ^ 2 = 8 := by
  unfold sqrt8
  exact Real.sq_sqrt (by norm_num)

theorem sqrt8_pos : 0 < sqrt8 := by
  unfold sqrt8
  exact Real.sqrt_pos.mpr (by norm_num)

theorem sqrt8_ne_zero : sqrt8 ≠ 0 := ne_of_gt sqrt8_pos

/-- Unimodular Leech lattice vector `v / √8 ∈ Λ₂₄` for `v ∈ Λ₂₄^int`. -/
noncomputable def unimVec (v : Vec24I) : Fin 24 → ℝ :=
  fun i => (v.get i : ℝ) / sqrt8

/-- `T₈ = (1/8) Λ₂₄` grid point `k₀ / (8√8)` for `k₀ ∈ Λ₂₄^int`. -/
noncomputable def t8Point (k0 : Vec24I) : Fin 24 → ℝ :=
  fun i => (k0.get i : ℝ) / (8 * sqrt8)

theorem inner24R_unimVec (v : Vec24I) (x : Fin 24 → ℝ) :
    inner24R (unimVec v) x = dot24R v x / sqrt8 := by
  have h1 : ∀ (a : Int) (b : ℝ), (a : ℝ) / sqrt8 * b = ((a : ℝ) * b) / sqrt8 := fun a b => by ring
  have hadd : ∀ {x1 y1 x2 y2 : ℝ},
      x1 = y1 / sqrt8 → x2 = y2 / sqrt8 → x1 + x2 = (y1 + y2) / sqrt8 := by
    intro _ _ _ _ ha hb; rw [ha, hb, add_div]
  unfold inner24R unimVec dot24R
  let s := h1 v.c0 (x 0)
  let s := hadd s (h1 v.c1 (x 1)); let s := hadd s (h1 v.c2 (x 2)); let s := hadd s (h1 v.c3 (x 3))
  let s := hadd s (h1 v.c4 (x 4)); let s := hadd s (h1 v.c5 (x 5)); let s := hadd s (h1 v.c6 (x 6))
  let s := hadd s (h1 v.c7 (x 7)); let s := hadd s (h1 v.c8 (x 8)); let s := hadd s (h1 v.c9 (x 9))
  let s := hadd s (h1 v.c10 (x 10)); let s := hadd s (h1 v.c11 (x 11)); let s := hadd s (h1 v.c12 (x 12))
  let s := hadd s (h1 v.c13 (x 13)); let s := hadd s (h1 v.c14 (x 14)); let s := hadd s (h1 v.c15 (x 15))
  let s := hadd s (h1 v.c16 (x 16)); let s := hadd s (h1 v.c17 (x 17)); let s := hadd s (h1 v.c18 (x 18))
  let s := hadd s (h1 v.c19 (x 19)); let s := hadd s (h1 v.c20 (x 20)); let s := hadd s (h1 v.c21 (x 21))
  let s := hadd s (h1 v.c22 (x 22)); let s := hadd s (h1 v.c23 (x 23))
  exact s

theorem inner24R_unimVec_t8Point (v k0 : Vec24I) :
    inner24R (unimVec v) (t8Point k0) = (dot24 v k0 : ℝ) / 64 := by
  have hne : sqrt8 ≠ 0 := sqrt8_ne_zero
  have h1 : ∀ a b : Int,
      ((a : ℝ) / sqrt8) * ((b : ℝ) / (8 * sqrt8)) = ((a * b : Int) : ℝ) / 64 := by
    intro a b; push_cast; field_simp [hne]; rw [sqrt8_sq]; ring
  have hadd : ∀ {x1 y1 x2 y2 : ℝ},
      x1 = y1 / 64 → x2 = y2 / 64 → x1 + x2 = (y1 + y2) / 64 := by
    intros; linarith
  unfold inner24R unimVec t8Point dot24
  simp only [Vec24I.get, Int.cast_add]
  let s := h1 v.c0 k0.c0
  let s := hadd s (h1 v.c1 k0.c1); let s := hadd s (h1 v.c2 k0.c2); let s := hadd s (h1 v.c3 k0.c3)
  let s := hadd s (h1 v.c4 k0.c4); let s := hadd s (h1 v.c5 k0.c5); let s := hadd s (h1 v.c6 k0.c6)
  let s := hadd s (h1 v.c7 k0.c7); let s := hadd s (h1 v.c8 k0.c8); let s := hadd s (h1 v.c9 k0.c9)
  let s := hadd s (h1 v.c10 k0.c10); let s := hadd s (h1 v.c11 k0.c11); let s := hadd s (h1 v.c12 k0.c12)
  let s := hadd s (h1 v.c13 k0.c13); let s := hadd s (h1 v.c14 k0.c14); let s := hadd s (h1 v.c15 k0.c15)
  let s := hadd s (h1 v.c16 k0.c16); let s := hadd s (h1 v.c17 k0.c17); let s := hadd s (h1 v.c18 k0.c18)
  let s := hadd s (h1 v.c19 k0.c19); let s := hadd s (h1 v.c20 k0.c20); let s := hadd s (h1 v.c21 k0.c21)
  let s := hadd s (h1 v.c22 k0.c22); let s := hadd s (h1 v.c23 k0.c23)
  exact s

theorem t8Point_normSq (k0 : Vec24I) :
    normSq24R (t8Point k0) = (dot24 k0 k0 : ℝ) / 512 := by
  have hne : sqrt8 ≠ 0 := sqrt8_ne_zero
  have h1 : ∀ a : Int,
      ((a : ℝ) / (8 * sqrt8)) * ((a : ℝ) / (8 * sqrt8)) = ((a * a : Int) : ℝ) / 512 := by
    intro a; push_cast; field_simp [hne]; rw [sqrt8_sq]; ring
  have hadd : ∀ {x1 y1 x2 y2 : ℝ},
      x1 = y1 / 512 → x2 = y2 / 512 → x1 + x2 = (y1 + y2) / 512 := by
    intros; linarith
  unfold normSq24R inner24R t8Point dot24
  simp only [Vec24I.get, Int.cast_add]
  let s := h1 k0.c0
  let s := hadd s (h1 k0.c1); let s := hadd s (h1 k0.c2); let s := hadd s (h1 k0.c3)
  let s := hadd s (h1 k0.c4); let s := hadd s (h1 k0.c5); let s := hadd s (h1 k0.c6)
  let s := hadd s (h1 k0.c7); let s := hadd s (h1 k0.c8); let s := hadd s (h1 k0.c9)
  let s := hadd s (h1 k0.c10); let s := hadd s (h1 k0.c11); let s := hadd s (h1 k0.c12)
  let s := hadd s (h1 k0.c13); let s := hadd s (h1 k0.c14); let s := hadd s (h1 k0.c15)
  let s := hadd s (h1 k0.c16); let s := hadd s (h1 k0.c17); let s := hadd s (h1 k0.c18)
  let s := hadd s (h1 k0.c19); let s := hadd s (h1 k0.c20); let s := hadd s (h1 k0.c21)
  let s := hadd s (h1 k0.c22); let s := hadd s (h1 k0.c23)
  exact s

private theorem Vec24I.coordSum_neg (v : Vec24I) :
    (Vec24I.neg v).coordSum = -v.coordSum := by
  unfold Vec24I.neg Vec24I.smul Vec24I.coordSum
  ring

private theorem Vec24I.get_neg (v : Vec24I) (i : Fin 24) :
    (Vec24I.neg v).get i = -v.get i := by
  rcases i with ⟨k, hk⟩
  match k, hk with
  | 0, _ => exact Int.neg_one_mul v.c0
  | 1, _ => exact Int.neg_one_mul v.c1
  | 2, _ => exact Int.neg_one_mul v.c2
  | 3, _ => exact Int.neg_one_mul v.c3
  | 4, _ => exact Int.neg_one_mul v.c4
  | 5, _ => exact Int.neg_one_mul v.c5
  | 6, _ => exact Int.neg_one_mul v.c6
  | 7, _ => exact Int.neg_one_mul v.c7
  | 8, _ => exact Int.neg_one_mul v.c8
  | 9, _ => exact Int.neg_one_mul v.c9
  | 10, _ => exact Int.neg_one_mul v.c10
  | 11, _ => exact Int.neg_one_mul v.c11
  | 12, _ => exact Int.neg_one_mul v.c12
  | 13, _ => exact Int.neg_one_mul v.c13
  | 14, _ => exact Int.neg_one_mul v.c14
  | 15, _ => exact Int.neg_one_mul v.c15
  | 16, _ => exact Int.neg_one_mul v.c16
  | 17, _ => exact Int.neg_one_mul v.c17
  | 18, _ => exact Int.neg_one_mul v.c18
  | 19, _ => exact Int.neg_one_mul v.c19
  | 20, _ => exact Int.neg_one_mul v.c20
  | 21, _ => exact Int.neg_one_mul v.c21
  | 22, _ => exact Int.neg_one_mul v.c22
  | 23, _ => exact Int.neg_one_mul v.c23
  | _ + 24, hk => exact absurd hk (by omega)

/-- Negation closes `Λ₂₄^int`: if `v ∈ Λ₂₄^int`, then `-v ∈ Λ₂₄^int`. -/
theorem InLeechInt.neg {v : Vec24I} (hv : InLeechInt v) : InLeechInt (Vec24I.neg v) := by
  rcases hv with ⟨m, c, q, hc, hcoords, ⟨kv, hsum⟩⟩
  cases m with
  | false =>
    refine ⟨false, c, Vec24I.ofFn (fun i => -(if c i then (1 : Int) else 0) - q.get i), hc, ?_, ⟨-kv, ?_⟩⟩
    · intro i
      rw [Vec24I.get_neg, Vec24I.get_ofFn, hcoords i]
      simp only [Bool.false_eq_true, ↓reduceIte]
      ring
    · rw [Vec24I.coordSum_neg]
      simp only [Bool.false_eq_true, ↓reduceIte] at hsum ⊢
      linarith
  | true =>
    refine ⟨true, fun i => !(c i), Vec24I.ofFn (fun i => -1 - q.get i), golay_complement hc, ?_, ⟨-kv - 1, ?_⟩⟩
    · intro i
      rw [Vec24I.get_neg, Vec24I.get_ofFn, hcoords i]
      cases hci : c i <;> simp [hci] <;> ring
    · rw [Vec24I.coordSum_neg]
      simp only [↓reduceIte] at hsum ⊢
      linarith

/-- First-principles integrality of `Λ₂₄ = (1/√8) Λ₂₄^int`:
    for EVERY `v, w ∈ Λ₂₄^int`, `8 ∣ (v · w)` (so `(v/√8) · (w/√8) ∈ ℤ`!). -/
theorem inLeechInt_dot_dvd_8 {v w : Vec24I} (hv : InLeechInt v) (hw : InLeechInt w) :
    ∃ q : Int, dot24 v w = 8 * q := by
  rcases hv with ⟨mv, cv, qv, hcv, hvc, ⟨kv, hvs⟩⟩
  rcases hw with ⟨mw, cw, qw, hcw, hwc, ⟨kw, hws⟩⟩
  have hsd := golay_self_dual hcv hcw
  have hsd_int : (boolDot24 cv cw : Int) = 2 * ((boolDot24 cv cw / 2 : Nat) : Int) := by
    have hdiv := Nat.div_add_mod (boolDot24 cv cw) 2
    omega
  set Mv : Int := if mv then 1 else 0
  set Mw : Int := if mw then 1 else 0
  have hcoord : ∀ i : Fin 24,
      ∃ r : Int,
        v.get i * w.get i - Mv * w.get i - Mw * v.get i + Mv * Mw -
          4 * (if cv i && cw i then (1 : Int) else 0) = 8 * r := by
    intro i
    refine ⟨(if cv i then (1 : Int) else 0) * qw.get i +
            qv.get i * (if cw i then (1 : Int) else 0) + 2 * qv.get i * qw.get i, ?_⟩
    rw [hvc i, hwc i]
    cases h1 : cv i <;> cases h2 : cw i <;> simp [h1, h2] <;> ring
  have hcomb : ∀ {a1 b1 c1 d1 e1 a2 b2 c2 d2 e2 : Int},
      (∃ r1 : Int, a1 - Mv * b1 - Mw * c1 + d1 - 4 * e1 = 8 * r1) →
      (∃ r2 : Int, a2 - Mv * b2 - Mw * c2 + d2 - 4 * e2 = 8 * r2) →
      (∃ r : Int, (a1 + a2) - Mv * (b1 + b2) - Mw * (c1 + c2) + (d1 + d2) - 4 * (e1 + e2) = 8 * r) := by
    rintro _ _ _ _ _ _ _ _ _ _ ⟨r1, h1⟩ ⟨r2, h2⟩
    exact ⟨r1 + r2, by linarith⟩
  let s := hcoord 0
  let s := hcomb s (hcoord 1); let s := hcomb s (hcoord 2); let s := hcomb s (hcoord 3)
  let s := hcomb s (hcoord 4); let s := hcomb s (hcoord 5); let s := hcomb s (hcoord 6)
  let s := hcomb s (hcoord 7); let s := hcomb s (hcoord 8); let s := hcomb s (hcoord 9)
  let s := hcomb s (hcoord 10); let s := hcomb s (hcoord 11); let s := hcomb s (hcoord 12)
  let s := hcomb s (hcoord 13); let s := hcomb s (hcoord 14); let s := hcomb s (hcoord 15)
  let s := hcomb s (hcoord 16); let s := hcomb s (hcoord 17); let s := hcomb s (hcoord 18)
  let s := hcomb s (hcoord 19); let s := hcomb s (hcoord 20); let s := hcomb s (hcoord 21)
  let s := hcomb s (hcoord 22); let s := hcomb s (hcoord 23)
  rcases s with ⟨rTot, hrTot⟩
  have hbi : ∀ b : Bool, ((if b then (1 : Nat) else 0 : Nat) : Int) = if b then (1 : Int) else 0 := by
    intro b; cases b <;> rfl
  have hbd : (boolDot24 cv cw : Int) =
      (if cv 0 && cw 0 then 1 else 0) + (if cv 1 && cw 1 then 1 else 0) +
      (if cv 2 && cw 2 then 1 else 0) + (if cv 3 && cw 3 then 1 else 0) +
      (if cv 4 && cw 4 then 1 else 0) + (if cv 5 && cw 5 then 1 else 0) +
      (if cv 6 && cw 6 then 1 else 0) + (if cv 7 && cw 7 then 1 else 0) +
      (if cv 8 && cw 8 then 1 else 0) + (if cv 9 && cw 9 then 1 else 0) +
      (if cv 10 && cw 10 then 1 else 0) + (if cv 11 && cw 11 then 1 else 0) +
      (if cv 12 && cw 12 then 1 else 0) + (if cv 13 && cw 13 then 1 else 0) +
      (if cv 14 && cw 14 then 1 else 0) + (if cv 15 && cw 15 then 1 else 0) +
      (if cv 16 && cw 16 then 1 else 0) + (if cv 17 && cw 17 then 1 else 0) +
      (if cv 18 && cw 18 then 1 else 0) + (if cv 19 && cw 19 then 1 else 0) +
      (if cv 20 && cw 20 then 1 else 0) + (if cv 21 && cw 21 then 1 else 0) +
      (if cv 22 && cw 22 then 1 else 0) + (if cv 23 && cw 23 then 1 else 0) := by
    unfold boolDot24
    simp only [Nat.cast_add, hbi]
    rfl
  change dot24 v w - Mv * w.coordSum - Mw * v.coordSum +
      (Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw +
       Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw +
       Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw +
       Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw + Mv * Mw) -
      4 * ((if cv 0 && cw 0 then 1 else 0) + (if cv 1 && cw 1 then 1 else 0) +
           (if cv 2 && cw 2 then 1 else 0) + (if cv 3 && cw 3 then 1 else 0) +
           (if cv 4 && cw 4 then 1 else 0) + (if cv 5 && cw 5 then 1 else 0) +
           (if cv 6 && cw 6 then 1 else 0) + (if cv 7 && cw 7 then 1 else 0) +
           (if cv 8 && cw 8 then 1 else 0) + (if cv 9 && cw 9 then 1 else 0) +
           (if cv 10 && cw 10 then 1 else 0) + (if cv 11 && cw 11 then 1 else 0) +
           (if cv 12 && cw 12 then 1 else 0) + (if cv 13 && cw 13 then 1 else 0) +
           (if cv 14 && cw 14 then 1 else 0) + (if cv 15 && cw 15 then 1 else 0) +
           (if cv 16 && cw 16 then 1 else 0) + (if cv 17 && cw 17 then 1 else 0) +
           (if cv 18 && cw 18 then 1 else 0) + (if cv 19 && cw 19 then 1 else 0) +
           (if cv 20 && cw 20 then 1 else 0) + (if cv 21 && cw 21 then 1 else 0) +
           (if cv 22 && cw 22 then 1 else 0) + (if cv 23 && cw 23 then 1 else 0)) = 8 * rTot at hrTot
  rw [← hbd] at hrTot
  change v.coordSum - 4 * Mv = 8 * kv at hvs
  change w.coordSum - 4 * Mw = 8 * kw at hws
  have hvs' : v.coordSum = 8 * kv + 4 * Mv := by linarith
  have hws' : w.coordSum = 8 * kw + 4 * Mw := by linarith
  have hMvW : Mv * w.coordSum = 8 * (Mv * kw) + 4 * (Mv * Mw) := by rw [hws']; ring
  have hMwV : Mw * v.coordSum = 8 * (Mw * kv) + 4 * (Mv * Mw) := by rw [hvs']; ring
  refine ⟨Mv * kw + Mw * kv - 2 * Mv * Mw + ((boolDot24 cv cw / 2 : Nat) : Int) + rTot, ?_⟩
  linarith [hrTot, hMvW, hMwV, hsd_int]

/-- First-principles evenness of `Λ₂₄ = (1/√8) Λ₂₄^int`:
    for EVERY `v ∈ Λ₂₄^int`, `16 ∣ (v · v)` (so `‖v/√8‖² ∈ 2ℤ`!). -/
theorem inLeechInt_normSq_dvd_16 {v : Vec24I} (hv : InLeechInt v) :
    ∃ q : Int, dot24 v v = 16 * q := by
  rcases hv with ⟨mv, cv, qv, hcv, hvc, ⟨kv, hvs⟩⟩
  have hwt := golay_weight_dvd_4 hcv
  have hwt_int : (boolWeight24 cv : Int) = 4 * ((boolWeight24 cv / 4 : Nat) : Int) := by
    have hdiv := Nat.div_add_mod (boolWeight24 cv) 4
    omega
  set Mv : Int := if mv then 1 else 0
  have hcoord : ∀ i : Fin 24,
      ∃ r : Int,
        v.get i * v.get i - 2 * Mv * v.get i + Mv * Mv -
          4 * (if cv i then (1 : Int) else 0) = 16 * r := by
    intro i
    refine ⟨(if cv i then (1 : Int) else 0) * qv.get i + qv.get i * qv.get i, ?_⟩
    rw [hvc i]
    cases h1 : cv i <;> simp [h1] <;> ring
  have hcomb : ∀ {a1 b1 d1 e1 a2 b2 d2 e2 : Int},
      (∃ r1 : Int, a1 - 2 * Mv * b1 + d1 - 4 * e1 = 16 * r1) →
      (∃ r2 : Int, a2 - 2 * Mv * b2 + d2 - 4 * e2 = 16 * r2) →
      (∃ r : Int, (a1 + a2) - 2 * Mv * (b1 + b2) + (d1 + d2) - 4 * (e1 + e2) = 16 * r) := by
    rintro _ _ _ _ _ _ _ _ ⟨r1, h1⟩ ⟨r2, h2⟩
    exact ⟨r1 + r2, by linarith⟩
  let s := hcoord 0
  let s := hcomb s (hcoord 1); let s := hcomb s (hcoord 2); let s := hcomb s (hcoord 3)
  let s := hcomb s (hcoord 4); let s := hcomb s (hcoord 5); let s := hcomb s (hcoord 6)
  let s := hcomb s (hcoord 7); let s := hcomb s (hcoord 8); let s := hcomb s (hcoord 9)
  let s := hcomb s (hcoord 10); let s := hcomb s (hcoord 11); let s := hcomb s (hcoord 12)
  let s := hcomb s (hcoord 13); let s := hcomb s (hcoord 14); let s := hcomb s (hcoord 15)
  let s := hcomb s (hcoord 16); let s := hcomb s (hcoord 17); let s := hcomb s (hcoord 18)
  let s := hcomb s (hcoord 19); let s := hcomb s (hcoord 20); let s := hcomb s (hcoord 21)
  let s := hcomb s (hcoord 22); let s := hcomb s (hcoord 23)
  rcases s with ⟨rTot, hrTot⟩
  have hbi : ∀ b : Bool, ((if b then (1 : Nat) else 0 : Nat) : Int) = if b then (1 : Int) else 0 := by
    intro b; cases b <;> rfl
  have hbw : (boolWeight24 cv : Int) =
      (if cv 0 then 1 else 0) + (if cv 1 then 1 else 0) + (if cv 2 then 1 else 0) + (if cv 3 then 1 else 0) +
      (if cv 4 then 1 else 0) + (if cv 5 then 1 else 0) + (if cv 6 then 1 else 0) + (if cv 7 then 1 else 0) +
      (if cv 8 then 1 else 0) + (if cv 9 then 1 else 0) + (if cv 10 then 1 else 0) + (if cv 11 then 1 else 0) +
      (if cv 12 then 1 else 0) + (if cv 13 then 1 else 0) + (if cv 14 then 1 else 0) + (if cv 15 then 1 else 0) +
      (if cv 16 then 1 else 0) + (if cv 17 then 1 else 0) + (if cv 18 then 1 else 0) + (if cv 19 then 1 else 0) +
      (if cv 20 then 1 else 0) + (if cv 21 then 1 else 0) + (if cv 22 then 1 else 0) + (if cv 23 then 1 else 0) := by
    unfold boolWeight24
    simp only [Nat.cast_add, hbi]
    rfl
  change dot24 v v - 2 * Mv * v.coordSum +
      (Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv +
       Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv +
       Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv +
       Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv + Mv * Mv) -
      4 * ((if cv 0 then 1 else 0) + (if cv 1 then 1 else 0) + (if cv 2 then 1 else 0) + (if cv 3 then 1 else 0) +
           (if cv 4 then 1 else 0) + (if cv 5 then 1 else 0) + (if cv 6 then 1 else 0) + (if cv 7 then 1 else 0) +
           (if cv 8 then 1 else 0) + (if cv 9 then 1 else 0) + (if cv 10 then 1 else 0) + (if cv 11 then 1 else 0) +
           (if cv 12 then 1 else 0) + (if cv 13 then 1 else 0) + (if cv 14 then 1 else 0) + (if cv 15 then 1 else 0) +
           (if cv 16 then 1 else 0) + (if cv 17 then 1 else 0) + (if cv 18 then 1 else 0) + (if cv 19 then 1 else 0) +
           (if cv 20 then 1 else 0) + (if cv 21 then 1 else 0) + (if cv 22 then 1 else 0) + (if cv 23 then 1 else 0)) = 16 * rTot at hrTot
  rw [← hbw] at hrTot
  change v.coordSum - 4 * Mv = 8 * kv at hvs
  have hvs' : v.coordSum = 8 * kv + 4 * Mv := by linarith
  have h2MvV : 2 * Mv * v.coordSum = 16 * (Mv * kv) + 8 * (Mv * Mv) := by rw [hvs']; ring
  refine ⟨Mv * kv - Mv * Mv + ((boolWeight24 cv / 4 : Nat) : Int) + rTot, ?_⟩
  linarith [hrTot, h2MvV, hwt_int]

/-- EXACT `P = 8` FINITE-PHASE COLLAPSE:
    For EVERY `v, k0 ∈ Λ₂₄^int`, `2π * (v/√8 · k₀/(8√8)) ∈ (π/4)ℤ`, and for EVERY shift `y : ℝ`:
    `1 - cos(2π(v·k₀ + y)) = 1 - cos((phase8 v k0) * π/4 + 2πy)`. -/
theorem phase8_exact_multiple {v k0 : Vec24I} (hv : InLeechInt v) (hk0 : InLeechInt k0) :
    ∃ q : Int, 2 * Real.pi * inner24R (unimVec v) (t8Point k0) = (q : ℝ) * (Real.pi / 4) := by
  rcases inLeechInt_dot_dvd_8 hv hk0 with ⟨q, hq⟩
  refine ⟨q, ?_⟩
  rw [inner24R_unimVec_t8Point, hq]
  push_cast
  ring

theorem phase8_collapse {v k0 : Vec24I} (hv : InLeechInt v) (hk0 : InLeechInt k0) (y : ℝ) :
    1 - Real.cos (2 * Real.pi * (inner24R (unimVec v) (t8Point k0) + y)) =
      1 - Real.cos (((phase8 v k0).val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) := by
  rcases inLeechInt_dot_dvd_8 hv hk0 with ⟨q, hq⟩
  have hdiv : dot24 v k0 / 8 = q := by
    rw [hq]; omega
  have hmod_nn : 0 ≤ q % 8 := Int.emod_nonneg q (by decide)
  have hrem_eq : ((phase8 v k0).val : Int) = q % 8 := by
    unfold phase8
    dsimp only
    rw [hdiv]
    exact Int.toNat_of_nonneg hmod_nn
  have hq_decomp : q = 8 * (q / 8) + ((phase8 v k0).val : Int) := by
    rw [hrem_eq]
    exact (Int.mul_ediv_add_emod q 8).symm
  have hang :
      2 * Real.pi * (inner24R (unimVec v) (t8Point k0) + y) =
        (((phase8 v k0).val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) +
          ((q / 8 : Int) : ℝ) * (2 * Real.pi) := by
    conv => lhs; rw [inner24R_unimVec_t8Point, hq, hq_decomp]
    push_cast
    ring
  rw [hang, Real.cos_add_int_mul_two_pi]

/-! ### 2. First-Principles `V(T₈) = (1/8) V(Λ₂₄)` Voronoi Cell & Directional Caps -/

/-- The centered Voronoi cell `V(T₈) = (1/8) V(Λ₂₄)` around `0 ∈ T₈`:
    `δ ∈ V(T₈)` iff `0` is a closest point of `T₈ = (1/8) Λ₂₄` to `δ`. -/
def InVoronoiT8 (δ : Fin 24 → ℝ) : Prop :=
  ∀ w : Vec24I, InLeechInt w →
    normSq24R δ ≤ normSq24R (fun i => δ i - t8Point w i)

/-- Exact algebraic expansion `‖δ - w/(8√8)‖² = ‖δ‖² - (1/4)(v_unim · δ) + ‖w‖² / 512`. -/
theorem normSq24R_sub_t8 (δ : Fin 24 → ℝ) (w : Vec24I) :
    normSq24R (fun i => δ i - t8Point w i) =
      normSq24R δ - inner24R (unimVec w) δ / 4 + (dot24 w w : ℝ) / 512 := by
  have hne : sqrt8 ≠ 0 := sqrt8_ne_zero
  have h1 : ∀ (d : ℝ) (c : Int),
      (d - (c : ℝ) / (8 * sqrt8)) * (d - (c : ℝ) / (8 * sqrt8)) =
        d * d - ((c : ℝ) / sqrt8 * d) / 4 + ((c * c : Int) : ℝ) / 512 := by
    intro d c; push_cast; field_simp [hne]; ring_nf; rw [sqrt8_sq]; ring
  have hadd : ∀ {a1 b1 c1 d1 a2 b2 c2 d2 : ℝ},
      a1 = b1 - c1 / 4 + d1 / 512 → a2 = b2 - c2 / 4 + d2 / 512 →
      a1 + a2 = (b1 + b2) - (c1 + c2) / 4 + (d1 + d2) / 512 := by
    intros; linarith
  unfold normSq24R inner24R t8Point unimVec dot24
  simp only [Vec24I.get, Int.cast_add]
  let s := h1 (δ 0) w.c0
  let s := hadd s (h1 (δ 1) w.c1); let s := hadd s (h1 (δ 2) w.c2); let s := hadd s (h1 (δ 3) w.c3)
  let s := hadd s (h1 (δ 4) w.c4); let s := hadd s (h1 (δ 5) w.c5); let s := hadd s (h1 (δ 6) w.c6)
  let s := hadd s (h1 (δ 7) w.c7); let s := hadd s (h1 (δ 8) w.c8); let s := hadd s (h1 (δ 9) w.c9)
  let s := hadd s (h1 (δ 10) w.c10); let s := hadd s (h1 (δ 11) w.c11); let s := hadd s (h1 (δ 12) w.c12)
  let s := hadd s (h1 (δ 13) w.c13); let s := hadd s (h1 (δ 14) w.c14); let s := hadd s (h1 (δ 15) w.c15)
  let s := hadd s (h1 (δ 16) w.c16); let s := hadd s (h1 (δ 17) w.c17); let s := hadd s (h1 (δ 18) w.c18)
  let s := hadd s (h1 (δ 19) w.c19); let s := hadd s (h1 (δ 20) w.c20); let s := hadd s (h1 (δ 21) w.c21)
  let s := hadd s (h1 (δ 22) w.c22); let s := hadd s (h1 (δ 23) w.c23)
  exact s

/-- THE KEY VORONOI DIRECTIONAL CAP LEMMA FOR LEECH `T₈`:
    For EVERY `δ ∈ V(T₈)` and EVERY `v ∈ Λ₂₄^int`, `|(v/√8) · δ| ≤ ‖v‖² / 128 = ‖v/√8‖² / 16`.
    In particular: `|v_unim · δ| ≤ 1/4` for `v ∈ R₄` (`‖v‖² = 32`) and `≤ 3/8` for `v ∈ R₆` (`‖v‖² = 48`). -/
theorem inVoronoiT8_abs_dot_le {δ : Fin 24 → ℝ} (hV : InVoronoiT8 δ)
    {v : Vec24I} (hv : InLeechInt v) :
    |inner24R (unimVec v) δ| ≤ (dot24 v v : ℝ) / 128 := by
  have hpos : inner24R (unimVec v) δ ≤ (dot24 v v : ℝ) / 128 := by
    have h1 := hV v hv
    rw [normSq24R_sub_t8] at h1
    linarith
  have hneg : -(inner24R (unimVec v) δ) ≤ (dot24 v v : ℝ) / 128 := by
    have h2 := hV (Vec24I.neg v) hv.neg
    rw [normSq24R_sub_t8] at h2
    have hdotNeg : inner24R (unimVec (Vec24I.neg v)) δ = -inner24R (unimVec v) δ := by
      rw [inner24R_unimVec, inner24R_unimVec]
      have hd : dot24R (Vec24I.neg v) δ = -dot24R v δ := by
        unfold dot24R Vec24I.neg Vec24I.smul
        simp only [Int.cast_mul, Int.cast_neg, Int.cast_one]
        ring
      rw [hd]; ring
    have hnormNeg : dot24 (Vec24I.neg v) (Vec24I.neg v) = dot24 v v := by
      unfold dot24 Vec24I.neg Vec24I.smul
      ring
    rw [hdotNeg, hnormNeg] at h2
    linarith
  exact abs_le.mpr ⟨by linarith, hpos⟩

theorem inVoronoiT8_r4_cap {δ : Fin 24 → ℝ} (hV : InVoronoiT8 δ)
    {v : Vec24I} (hv : InLeechInt v) (h32 : dot24 v v = 32) :
    |inner24R (unimVec v) δ| ≤ (1 : ℝ) / 4 := by
  have h := inVoronoiT8_abs_dot_le hV hv
  rw [h32] at h
  norm_num at h ⊢
  exact h

theorem inVoronoiT8_r6_cap {δ : Fin 24 → ℝ} (hV : InVoronoiT8 δ)
    {v : Vec24I} (hv : InLeechInt v) (h48 : dot24 v v = 48) :
    |inner24R (unimVec v) δ| ≤ (3 : ℝ) / 8 := by
  have h := inVoronoiT8_abs_dot_le hV hv
  rw [h48] at h
  norm_num at h ⊢
  exact h

/-! ### 3. Universal 20-Envelope Soundness Predicate (Identical to `BW₁₆`-Half2) -/

noncomputable def QuadEnv.evalR (q : QuadEnv) (y : ℝ) : ℝ :=
  ((q.d0 : ℝ) + (q.d1 : ℝ) * y + (q.d2 : ℝ) * y ^ 2) / (D_ENV : ℝ)

theorem one_sub_cos_phase_reflect (r : Nat) (hr : r ≤ 8) (y : ℝ) :
    1 - Real.cos (((8 - r : Nat) : ℝ) * Real.pi / 4 + 2 * Real.pi * y) =
      1 - Real.cos ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * (-y)) := by
  have hcast : ((8 - r : Nat) : ℝ) = (8 : ℝ) - (r : ℝ) := by
    rw [Nat.cast_sub hr, Nat.cast_ofNat]
  have hang : ((8 - r : Nat) : ℝ) * Real.pi / 4 + 2 * Real.pi * y =
      2 * Real.pi - ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * (-y)) := by
    rw [hcast]; ring
  rw [hang, Real.cos_two_pi_sub]

/-- Exact soundness predicate for all 20 universal 1D quadratic envelopes (`R₄` and `R₆`). -/
def UniversalEnvelopesSound : Prop :=
  (∀ (r : Fin 8) (y : ℝ), |y| ≤ (1 : ℝ) / 4 →
    (envR4Min r).evalR y ≤ 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR4Max r).evalR y) ∧
  (∀ (r : Fin 8) (y : ℝ), |y| ≤ (3 : ℝ) / 8 →
    (envR6Min r).evalR y ≤ 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR6Max r).evalR y)

/-! ### 4. Zero-Sqrt Cauchy-Schwarz Inner-Ball Coverage (`923/704 < (115/100)² = 529/400`) -/

/-- Exact zero-sqrt Cauchy-Schwarz bound (`t = 2/11`):
    if `‖k₀‖² ≤ 15/16` (`480/512`) and `‖δ‖² ≤ 1/32` (`(√2/8)²`),
    then `‖k₀ + δ‖² ≤ (13/11)‖k₀‖² + (13/2)‖δ‖² ≤ 923/704 < (115/100)² = 529/400`. -/
theorem innerBall_cover_of_normSq_le_15_16 (k0 δ : Fin 24 → ℝ)
    (hk0 : normSq24R k0 ≤ (15 : ℝ) / 16)
    (hδ : normSq24R δ ≤ (1 : ℝ) / 32) :
    normSq24R (fun i => k0 i + δ i) < ((115 : ℝ) / 100) ^ 2 := by
  have hsq : 0 ≤ normSq24R (fun i => 2 * k0 i - 11 * δ i) := normSq24R_nonneg _
  have hid :
      22 * normSq24R (fun i => k0 i + δ i) + normSq24R (fun i => 2 * k0 i - 11 * δ i) =
        26 * normSq24R k0 + 143 * normSq24R δ := by
    unfold normSq24R inner24R
    dsimp only
    ring
  linarith

theorem innerBall_cover_of_dot24_le_480 (k0 : Vec24I) (δ : Fin 24 → ℝ)
    (hkn : dot24 k0 k0 ≤ 480)
    (hδ : normSq24R δ ≤ (1 : ℝ) / 32) :
    normSq24R (fun i => t8Point k0 i + δ i) < ((115 : ℝ) / 100) ^ 2 := by
  apply innerBall_cover_of_normSq_le_15_16 (t8Point k0) δ _ hδ
  rw [t8Point_normSq]
  have hknR : (dot24 k0 k0 : ℝ) ≤ (480 : ℝ) := by exact_mod_cast hkn
  linarith

/-! ### 5. Zero-MC Dawson-Sankoff Polytope 3-Box Dominance (All 8 Rational Vertices) -/

def InDSBox (b : DSBox) (Wvv4 WI4 Δ6 : ℝ) : Prop :=
  (b.wvvLo : ℝ) / (D_C : ℝ) ≤ Wvv4 ∧
  0 ≤ WI4 ∧ WI4 ≤ (b.wiHi : ℝ) / (D_C : ℝ) ∧
  Δ6 ≤ (b.d6ScHi : ℝ) / ((N_R4 : ℝ) * (D_C : ℝ))

/-- All 8 exact rational extreme vertices of Paper #5's zero-MC Dawson-Sankoff polytope `P_zero_mc`. -/
noncomputable def zmcPolytopeVerts : List (ℝ × ℝ × ℝ) := [
  ((773053527 : ℝ) / 500000000,   (23053527 : ℝ) / 125000000,  0),
  ((16088231121 : ℝ) / 11500000000, (494231121 : ℝ) / 2875000000, 0),
  ((16232231121 : ℝ) / 11500000000, (465731121 : ℝ) / 2875000000, (43 : ℝ) / 2875),
  ((16055981121 : ℝ) / 11500000000, (461981121 : ℝ) / 2875000000, (43 : ℝ) / 2875),
  ((17796427431 : ℝ) / 11500000000, (546427431 : ℝ) / 2875000000, 0),
  ((700192497 : ℝ) / 500000000,   (22192497 : ℝ) / 125000000,  0),
  ((16248427431 : ℝ) / 11500000000, (481927431 : ℝ) / 2875000000, (43 : ℝ) / 2875),
  ((16072177431 : ℝ) / 11500000000, (478177431 : ℝ) / 2875000000, (43 : ℝ) / 2875)
]

theorem zmc_3box_covers_all_8_vertices :
    ∀ v ∈ zmcPolytopeVerts,
      InDSBox dsBox0 v.1 v.2.1 v.2.2 ∨
      InDSBox dsBox1 v.1 v.2.1 v.2.2 ∨
      InDSBox dsBox2 v.1 v.2.1 v.2.2 := by
  intro v hv
  simp only [zmcPolytopeVerts, List.mem_cons, List.not_mem_nil, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · right; right; unfold InDSBox dsBox2 D_C N_R4; norm_num
  · right; left;  unfold InDSBox dsBox1 D_C N_R4; norm_num
  · left;         unfold InDSBox dsBox0 D_C N_R4; norm_num
  · left;         unfold InDSBox dsBox0 D_C N_R4; norm_num
  · right; right; unfold InDSBox dsBox2 D_C N_R4; norm_num
  · right; left;  unfold InDSBox dsBox1 D_C N_R4; norm_num
  · left;         unfold InDSBox dsBox0 D_C N_R4; norm_num
  · left;         unfold InDSBox dsBox0 D_C N_R4; norm_num

/-- Sound dyadic exterior clip threshold: `677 / 64 < 8 * (115 / 100)² = 529 / 50`. -/
theorem clip_sq_dyadic_lt : (R0_CLIP_NUM64 : ℝ) / 64 < 8 * ((115 : ℝ) / 100) ^ 2 := by
  unfold R0_CLIP_NUM64; norm_num

/-! ### 6. Finite Sums, Transcendental Bloch Hessian `blochHessianQuad_Leech` & `R₄⁺` Membership -/

def sumFin (n : Nat) (f : Fin n → ℝ) : ℝ :=
  match n with
  | 0 => 0
  | m + 1 => sumFin m (fun i => f ⟨i.val, by omega⟩) + f ⟨m, by omega⟩

def sumFinInt (n : Nat) (f : Fin n → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => sumFinInt m (fun i => f ⟨i.val, by omega⟩) + f ⟨m, by omega⟩

theorem sumFinInt_cast (n : Nat) (f : Fin n → Int) :
    (sumFinInt n f : ℝ) = sumFin n (fun i => (f i : ℝ)) := by
  induction n with
  | zero => simp [sumFinInt, sumFin]
  | succ m ih =>
    unfold sumFinInt sumFin
    rw [Int.cast_add, ih]

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => unfold sumFin; rw [ih, add_zero]

theorem sumFin_nonneg {n : Nat} {f : Fin n → ℝ} (hf : ∀ i, 0 ≤ f i) : 0 ≤ sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    have h1 := ih (fun i => hf ⟨i.val, by omega⟩)
    have h2 := hf ⟨m, by omega⟩
    linarith

theorem sumFin_le {n : Nat} {f g : Fin n → ℝ} (h : ∀ i, f i ≤ g i) :
    sumFin n f ≤ sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    have h1 := ih (fun i => h ⟨i.val, by omega⟩)
    have h2 := h ⟨m, by omega⟩
    linarith

theorem sumFin_add (n : Nat) (f g : Fin n → ℝ) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih]
    ring

theorem sumFin_sub (n : Nat) (f g : Fin n → ℝ) :
    sumFin n (fun i => f i - g i) = sumFin n f - sumFin n g := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih]
    ring

theorem sumFin_mul_left (n : Nat) (c : ℝ) (f : Fin n → ℝ) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih]
    ring

theorem sumFin_mul_right (n : Nat) (f : Fin n → ℝ) (c : ℝ) :
    sumFin n (fun i => f i * c) = sumFin n f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    rw [ih]
    ring

theorem sumFin_comm (m n : Nat) (f : Fin m → Fin n → ℝ) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
      sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero => simp [sumFin, sumFin_zero]
  | succ k ih =>
    simp only [sumFin]
    rw [ih, ← sumFin_add]

theorem sumFin_congr {n : Nat} {f g : Fin n → ℝ} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun i => h ⟨i.val, by omega⟩), h ⟨m, by omega⟩]

theorem sumFin_single (n : Nat) (j : Fin n) (val : ℝ) :
    sumFin n (fun i => if i == j then val else 0) = val := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ m ih =>
    simp only [sumFin]
    by_cases hjm : j.val = m
    · have hjEq : j = ⟨m, by omega⟩ := Fin.ext hjm
      have hzero : sumFin m (fun i => if (⟨i.val, by omega⟩ : Fin (m + 1)) == j then val else 0) = 0 := by
        trans sumFin m (fun _ => 0)
        · apply sumFin_congr
          intro i
          have hne : (⟨i.val, by omega⟩ : Fin (m + 1)) ≠ j := by
            intro heq; have := congrArg Fin.val heq; dsimp only at this; omega
          simp [hne]
        · exact sumFin_zero m
      rw [hzero, zero_add]
      simp [hjEq]
    · have hjlt : j.val < m := by omega
      have hne : (⟨m, by omega⟩ : Fin (m + 1)) ≠ j := by
        intro heq; have := congrArg Fin.val heq; dsimp only at this; omega
      have hlast : (if (⟨m, by omega⟩ : Fin (m + 1)) == j then val else 0) = 0 := by
        simp [hne]
      rw [hlast, add_zero]
      have hsub : sumFin m (fun i => if (⟨i.val, by omega⟩ : Fin (m + 1)) == j then val else 0) =
          sumFin m (fun i => if i == ⟨j.val, hjlt⟩ then val else 0) := by
        apply sumFin_congr
        intro i
        by_cases hij : i.val = j.val
        · have h1 : (⟨i.val, by omega⟩ : Fin (m + 1)) = j := Fin.ext hij
          have h2 : i = ⟨j.val, hjlt⟩ := Fin.ext hij
          simp [h1, h2]
        · have h1 : (⟨i.val, by omega⟩ : Fin (m + 1)) ≠ j := fun h => hij (congrArg Fin.val h)
          have h2 : i ≠ ⟨j.val, hjlt⟩ := fun h => hij (congrArg Fin.val h)
          simp [h1, h2]
      rw [hsub]
      exact ih ⟨j.val, hjlt⟩

theorem sumFin_24_eq (f : Fin 24 → ℝ) :
    sumFin 24 f =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 +
      f 8 + f 9 + f 10 + f 11 + f 12 + f 13 + f 14 + f 15 +
      f 16 + f 17 + f 18 + f 19 + f 20 + f 21 + f 22 + f 23 := by
  simp only [sumFin, zero_add]
  rfl

theorem dot24R_eq_sumFin (v : Vec24I) (x : Fin 24 → ℝ) :
    dot24R v x = sumFin 24 (fun i => (v.get i : ℝ) * x i) := by
  rw [sumFin_24_eq]
  rfl

theorem inner24R_eq_sumFin (x y : Fin 24 → ℝ) :
    inner24R x y = sumFin 24 (fun i => x i * y i) := by
  rw [sumFin_24_eq]
  rfl

theorem sumFin_zero_eq (f : Fin 0 → ℝ) : sumFin 0 f = 0 := rfl

theorem sumFin_succ_eq (n : Nat) (f : Fin (n + 1) → ℝ) :
    sumFin (n + 1) f = sumFin n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩ := rfl

theorem sumFinInt_zero_eq (f : Fin 0 → Int) : sumFinInt 0 f = 0 := rfl

theorem sumFinInt_succ_eq (n : Nat) (f : Fin (n + 1) → Int) :
    sumFinInt (n + 1) f = sumFinInt n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩ := rfl

attribute [irreducible] sumFin

/-- Single half-shell vector contribution `(1 - cos(2π(v_unim · k))) * (W_vv4 (v_unim · u)² - W_I4 ‖u‖²)`. -/
noncomputable def vecBlochTerm (Wvv4 WI4 : ℝ) (k u : Fin 24 → ℝ) (v : Vec24I) : ℝ :=
  (1 - Real.cos (2 * Real.pi * inner24R (unimVec v) k)) *
    (Wvv4 * (inner24R (unimVec v) u) ^ 2 - WI4 * normSq24R u)

/-- Shape 1 contribution (`552` vectors: `a < b < 24`, `posB ∈ {false, true}`). -/
noncomputable def shape1BlochSum (Wvv4 WI4 : ℝ) (k u : Fin 24 → ℝ) : ℝ :=
  sumFin 24 (fun a =>
    sumFin 24 (fun b =>
      if a.val < b.val then
        vecBlochTerm Wvv4 WI4 k u (shape1Vec a.val b.val false) +
        vecBlochTerm Wvv4 WI4 k u (shape1Vec a.val b.val true)
      else 0))

/-- Shape 2 contribution (`759 × 64 = 48,576` octad vectors). -/
noncomputable def shape2BlochSum (Wvv4 WI4 : ℝ) (k u : Fin 24 → ℝ) : ℝ :=
  leechOctads.foldl (fun acc o =>
    acc + sumFin 64 (fun s => vecBlochTerm Wvv4 WI4 k u (shape2Vec o s.val))) 0

/-- Shape 3 contribution (`2048 × 24 = 49,152` half-Golay vectors). -/
noncomputable def shape3BlochSum (Wvv4 WI4 : ℝ) (k u : Fin 24 → ℝ) : ℝ :=
  sumFin 2048 (fun h =>
    sumFin 24 (fun p => vecBlochTerm Wvv4 WI4 k u (shape3Vec h.val p.val)))

/-- Exact transcendental Bloch-Hessian quadratic form `uᵀ M_Leech(k) u` on `R₄⁺` (`98,280` vectors)
    with the global zero-MC `R₆` Dawson-Sankoff floor `-Δ₆ ‖u‖²`. -/
noncomputable def blochHessianQuad_Leech (Wvv4 WI4 Δ6 : ℝ) (k u : Fin 24 → ℝ) : ℝ :=
  (shape1BlochSum Wvv4 WI4 k u + shape2BlochSum Wvv4 WI4 k u + shape3BlochSum Wvv4 WI4 k u) /
    (N_R4 : ℝ) - Δ6 * normSq24R u

/-! ### 7. Exact Membership & Norm-32 Proofs for ALL 98,280 Vectors of `R₄⁺` -/

theorem shape1Vec_inLeech_norm32 (a b : Fin 24) (hab : a.val < b.val) (posB : Bool) :
    InLeechInt (shape1Vec a.val b.val posB) ∧
    dot24 (shape1Vec a.val b.val posB) (shape1Vec a.val b.val posB) = 32 := by
  have hzeroGol : InGolay24 (fun _ => false) := by
    refine ⟨⟨0, by decide⟩, ?_⟩
    intro i; rcases i with ⟨k, hk⟩
    match k, hk with
    | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl
    | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl
    | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl
    | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl
    | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl
    | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl
    | _ + 24, hk => exact absurd hk (by omega)
  have hsum : (shape1Vec a.val b.val posB).coordSum = if posB then 8 else 0 := by
    revert a b hab posB; decide +kernel
  have hnorm : dot24 (shape1Vec a.val b.val posB) (shape1Vec a.val b.val posB) = 32 := by
    revert a b hab posB; decide +kernel
  refine ⟨?_, hnorm⟩
  refine ⟨false, fun _ => false,
    Vec24I.ofFn (fun i => if i.val == a.val then 1 else if i.val == b.val then (if posB then 1 else -1) else 0),
    hzeroGol, ?_, ?_⟩
  · intro i
    unfold shape1Vec
    rw [Vec24I.get_ofFn, Vec24I.get_ofFn]
    by_cases ha : i.val = a.val
    · simp [ha]
    · by_cases hb : i.val = b.val
      · cases posB <;> simp [ha, hb]
      · simp [hb]
  · refine ⟨if posB then 1 else 0, ?_⟩
    rw [hsum]; cases posB <;> decide

private theorem octadSlotSign_sq (s t : Nat) : octadSlotSign s t * octadSlotSign s t = 1 := by
  have hpm : ∀ b : Bool, (if b then (-1 : Int) else 1) * (if b then (-1 : Int) else 1) = 1 := by
    intro b; cases b <;> rfl
  match t with
  | 0 => rfl
  | 1 => exact hpm _
  | 2 => exact hpm _
  | 3 => exact hpm _
  | 4 => exact hpm _
  | 5 => exact hpm _
  | 6 => exact hpm _
  | _ + 7 => exact hpm _

private theorem octadSlotSign_sum_dvd_4 (s : Fin 64) :
    ∃ k : Int,
      (octadSlotSign s.val 0 + octadSlotSign s.val 1 + octadSlotSign s.val 2 + octadSlotSign s.val 3 +
       octadSlotSign s.val 4 + octadSlotSign s.val 5 + octadSlotSign s.val 6 + octadSlotSign s.val 7) = 4 * k := by
  have hmod :
      (octadSlotSign s.val 0 + octadSlotSign s.val 1 + octadSlotSign s.val 2 + octadSlotSign s.val 3 +
       octadSlotSign s.val 4 + octadSlotSign s.val 5 + octadSlotSign s.val 6 + octadSlotSign s.val 7) % 4 = 0 := by
    revert s; decide +kernel
  exact ⟨(octadSlotSign s.val 0 + octadSlotSign s.val 1 + octadSlotSign s.val 2 + octadSlotSign s.val 3 +
          octadSlotSign s.val 4 + octadSlotSign s.val 5 + octadSlotSign s.val 6 + octadSlotSign s.val 7) / 4, by omega⟩

private theorem bitAt_octad_iff (o : Octad8)
    (hinc : o.i0 < o.i1 ∧ o.i1 < o.i2 ∧ o.i2 < o.i3 ∧ o.i3 < o.i4 ∧
            o.i4 < o.i5 ∧ o.i5 < o.i6 ∧ o.i6 < o.i7 ∧ o.i7 < 24)
    (j : Fin 24) :
    bitAt o.toMask j.val =
      (j.val == o.i0 || j.val == o.i1 || j.val == o.i2 || j.val == o.i3 ||
       j.val == o.i4 || j.val == o.i5 || j.val == o.i6 || j.val == o.i7) := by
  -- Direct arithmetic decomposition of `o.toMask / 2^j % 2` via the 8 distinct powers of 2
  have hpow : ∀ x : Nat, x < 24 → pow2_24 x = 2 ^ x := by
    intro x hx
    match x, hx with
    | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl
    | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl
    | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl
    | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl
    | _ + 24, hx => exact absurd hx (by omega)
  rcases hinc with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hdiv2 : ∀ x y : Nat, x < y → 2 ^ y = 2 * 2 ^ (y - x - 1) * 2 ^ x := by
    intro x y hxy
    have : y = (y - x - 1) + 1 + x := by omega
    conv => lhs; rw [this]
    rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
    ring
  -- Helper: `((a + b) / p) % 2` when `a < p` and `2*p ∣ b`
  have hsum_mod : ∀ (lo hi p : Nat), lo < p → (2 * p) ∣ hi →
      ((lo + hi) / p) % 2 = 0 ∧ ((lo + p + hi) / p) % 2 = 1 := by
    intro lo hi p hlo ⟨q, hq⟩
    have hp : 0 < p := by omega
    subst hq
    constructor
    · have : (lo + 2 * p * q) / p = 2 * q := by
        rw [show lo + 2 * p * q = lo + p * (2 * q) by ring, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hlo, Nat.zero_add]
      rw [this]; omega
    · have : (lo + p + 2 * p * q) / p = 2 * q + 1 := by
        rw [show lo + p + 2 * p * q = lo + p * (2 * q + 1) by ring, Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hlo, Nat.zero_add]
      rw [this]; omega
  -- Helper: sum of strictly increasing powers `< j` is `< 2^j`, and powers `> j` are divisible by `2 * 2^j`
  have hpow_ge_dvd : ∀ a j : Nat, j < a → (2 * 2 ^ j) ∣ 2 ^ a := by
    intro a j hja
    exact ⟨2 ^ (a - j - 1), by rw [hdiv2 j a hja]; ring⟩
  have hpow_lt_sum : ∀ a b : Nat, a < b → 2 ^ a + 2 ^ a ≤ 2 ^ b := by
    intro a b hab
    have : 2 ^ (a + 1) ≤ 2 ^ b := Nat.pow_le_pow_right (by decide) hab
    rw [Nat.pow_succ] at this; omega
  unfold bitAt Octad8.toMask
  rw [hpow o.i0 (by omega), hpow o.i1 (by omega), hpow o.i2 (by omega), hpow o.i3 (by omega),
      hpow o.i4 (by omega), hpow o.i5 (by omega), hpow o.i6 (by omega), hpow o.i7 (by omega),
      hpow j.val j.isLt]
  -- Cleanly characterize any strictly increasing sum of powers `< k` as `< 2^k`
  have hlt1 : ∀ x0 k, x0 < k → 2 ^ x0 < 2 ^ k := fun x0 k h => Nat.pow_lt_pow_right (by decide) h
  have hlt2 : ∀ x0 x1 k, x0 < x1 → x1 < k → 2 ^ x0 + 2 ^ x1 < 2 ^ k := by
    intro x0 x1 k h0 h1
    have := hlt1 x0 x1 h0; have := hpow_lt_sum x1 k h1; omega
  have hlt3 : ∀ x0 x1 x2 k, x0 < x1 → x1 < x2 → x2 < k → 2 ^ x0 + 2 ^ x1 + 2 ^ x2 < 2 ^ k := by
    intro x0 x1 x2 k h0 h1 h2
    have := hlt2 x0 x1 x2 h0 h1; have := hpow_lt_sum x2 k h2; omega
  have hlt4 : ∀ x0 x1 x2 x3 k, x0 < x1 → x1 < x2 → x2 < x3 → x3 < k →
      2 ^ x0 + 2 ^ x1 + 2 ^ x2 + 2 ^ x3 < 2 ^ k := by
    intro x0 x1 x2 x3 k h0 h1 h2 h3
    have := hlt3 x0 x1 x2 x3 h0 h1 h2; have := hpow_lt_sum x3 k h3; omega
  have hlt5 : ∀ x0 x1 x2 x3 x4 k, x0 < x1 → x1 < x2 → x2 < x3 → x3 < x4 → x4 < k →
      2 ^ x0 + 2 ^ x1 + 2 ^ x2 + 2 ^ x3 + 2 ^ x4 < 2 ^ k := by
    intro x0 x1 x2 x3 x4 k h0 h1 h2 h3 h4
    have := hlt4 x0 x1 x2 x3 x4 h0 h1 h2 h3; have := hpow_lt_sum x4 k h4; omega
  have hlt6 : ∀ x0 x1 x2 x3 x4 x5 k, x0 < x1 → x1 < x2 → x2 < x3 → x3 < x4 → x4 < x5 → x5 < k →
      2 ^ x0 + 2 ^ x1 + 2 ^ x2 + 2 ^ x3 + 2 ^ x4 + 2 ^ x5 < 2 ^ k := by
    intro x0 x1 x2 x3 x4 x5 k h0 h1 h2 h3 h4 h5
    have := hlt5 x0 x1 x2 x3 x4 x5 h0 h1 h2 h3 h4; have := hpow_lt_sum x5 k h5; omega
  have hlt7 : ∀ x0 x1 x2 x3 x4 x5 x6 k, x0 < x1 → x1 < x2 → x2 < x3 → x3 < x4 → x4 < x5 → x5 < x6 → x6 < k →
      2 ^ x0 + 2 ^ x1 + 2 ^ x2 + 2 ^ x3 + 2 ^ x4 + 2 ^ x5 + 2 ^ x6 < 2 ^ k := by
    intro x0 x1 x2 x3 x4 x5 x6 k h0 h1 h2 h3 h4 h5 h6
    have := hlt6 x0 x1 x2 x3 x4 x5 x6 h0 h1 h2 h3 h4 h5; have := hpow_lt_sum x6 k h6; omega
  have hlt8 : ∀ x0 x1 x2 x3 x4 x5 x6 x7 k, x0 < x1 → x1 < x2 → x2 < x3 → x3 < x4 → x4 < x5 → x5 < x6 → x6 < x7 → x7 < k →
      2 ^ x0 + 2 ^ x1 + 2 ^ x2 + 2 ^ x3 + 2 ^ x4 + 2 ^ x5 + 2 ^ x6 + 2 ^ x7 < 2 ^ k := by
    intro x0 x1 x2 x3 x4 x5 x6 x7 k h0 h1 h2 h3 h4 h5 h6 h7
    have := hlt7 x0 x1 x2 x3 x4 x5 x6 x7 h0 h1 h2 h3 h4 h5 h6; have := hpow_lt_sum x7 k h7; omega
  set M := 2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7
  have hpos : 0 < 2 ^ j.val := Nat.pow_pos (by decide)
  by_cases c0 : j.val < o.i0
  · have hd : (2 * 2 ^ j.val) ∣ M := by
      repeat apply Nat.dvd_add
      all_goals apply hpow_ge_dvd; omega
    have hmod := (hsum_mod 0 M (2 ^ j.val) hpos hd).1
    rw [Nat.zero_add] at hmod
    have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
               j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
    rw [hmod]; simp [hne]
  · by_cases e0 : j.val = o.i0
    · have hM : M = 0 + 2 ^ j.val + (2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
        rw [e0]; omega
      have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
        repeat apply Nat.dvd_add
        all_goals apply hpow_ge_dvd; omega
      have hmod := (hsum_mod 0 _ (2 ^ j.val) hpos hd).2
      rw [← hM] at hmod; rw [hmod]; simp [e0]
    · by_cases c1 : j.val < o.i1
      · have hM : M = 2 ^ o.i0 + (2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by omega
        have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
          repeat apply Nat.dvd_add
          all_goals apply hpow_ge_dvd; omega
        have hmod := (hsum_mod (2 ^ o.i0) _ (2 ^ j.val) (hlt1 o.i0 j.val (by omega)) hd).1
        rw [← hM] at hmod
        have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                   j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
        rw [hmod]; simp [hne]
      · by_cases e1 : j.val = o.i1
        · have hM : M = 2 ^ o.i0 + 2 ^ j.val + (2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
            rw [e1]; omega
          have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
            repeat apply Nat.dvd_add
            all_goals apply hpow_ge_dvd; omega
          have hmod := (hsum_mod (2 ^ o.i0) _ (2 ^ j.val) (hlt1 o.i0 j.val (by omega)) hd).2
          rw [← hM] at hmod; rw [hmod]; simp [e1]
        · by_cases c2 : j.val < o.i2
          · have hM : M = (2 ^ o.i0 + 2 ^ o.i1) + (2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by omega
            have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
              repeat apply Nat.dvd_add
              all_goals apply hpow_ge_dvd; omega
            have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1) _ (2 ^ j.val) (hlt2 o.i0 o.i1 j.val h01 (by omega)) hd).1
            rw [← hM] at hmod
            have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                       j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
            rw [hmod]; simp [hne]
          · by_cases e2 : j.val = o.i2
            · have hM : M = (2 ^ o.i0 + 2 ^ o.i1) + 2 ^ j.val + (2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                rw [e2]; omega
              have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                repeat apply Nat.dvd_add
                all_goals apply hpow_ge_dvd; omega
              have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1) _ (2 ^ j.val) (hlt2 o.i0 o.i1 j.val h01 (by omega)) hd).2
              rw [← hM] at hmod; rw [hmod]; simp [e2]
            · by_cases c3 : j.val < o.i3
              · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2) + (2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by omega
                have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                  repeat apply Nat.dvd_add
                  all_goals apply hpow_ge_dvd; omega
                have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2) _ (2 ^ j.val) (hlt3 o.i0 o.i1 o.i2 j.val h01 h12 (by omega)) hd).1
                rw [← hM] at hmod
                have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                           j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                rw [hmod]; simp [hne]
              · by_cases e3 : j.val = o.i3
                · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2) + 2 ^ j.val + (2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                    rw [e3]; omega
                  have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                    repeat apply Nat.dvd_add
                    all_goals apply hpow_ge_dvd; omega
                  have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2) _ (2 ^ j.val) (hlt3 o.i0 o.i1 o.i2 j.val h01 h12 (by omega)) hd).2
                  rw [← hM] at hmod; rw [hmod]; simp [e3]
                · by_cases c4 : j.val < o.i4
                  · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3) + (2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by omega
                    have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                      repeat apply Nat.dvd_add
                      all_goals apply hpow_ge_dvd; omega
                    have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3) _ (2 ^ j.val) (hlt4 o.i0 o.i1 o.i2 o.i3 j.val h01 h12 h23 (by omega)) hd).1
                    rw [← hM] at hmod
                    have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                               j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                    rw [hmod]; simp [hne]
                  · by_cases e4 : j.val = o.i4
                    · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3) + 2 ^ j.val + (2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                        rw [e4]; omega
                      have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                        repeat apply Nat.dvd_add
                        all_goals apply hpow_ge_dvd; omega
                      have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3) _ (2 ^ j.val) (hlt4 o.i0 o.i1 o.i2 o.i3 j.val h01 h12 h23 (by omega)) hd).2
                      rw [← hM] at hmod; rw [hmod]; simp [e4]
                    · by_cases c5 : j.val < o.i5
                      · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4) + (2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by omega
                        have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i5 + 2 ^ o.i6 + 2 ^ o.i7) := by
                          repeat apply Nat.dvd_add
                          all_goals apply hpow_ge_dvd; omega
                        have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4) _ (2 ^ j.val) (hlt5 o.i0 o.i1 o.i2 o.i3 o.i4 j.val h01 h12 h23 h34 (by omega)) hd).1
                        rw [← hM] at hmod
                        have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                                   j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                        rw [hmod]; simp [hne]
                      · by_cases e5 : j.val = o.i5
                        · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4) + 2 ^ j.val + (2 ^ o.i6 + 2 ^ o.i7) := by
                            rw [e5]; omega
                          have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i6 + 2 ^ o.i7) := by
                            repeat apply Nat.dvd_add
                            all_goals apply hpow_ge_dvd; omega
                          have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4) _ (2 ^ j.val) (hlt5 o.i0 o.i1 o.i2 o.i3 o.i4 j.val h01 h12 h23 h34 (by omega)) hd).2
                          rw [← hM] at hmod; rw [hmod]; simp [e5]
                        · by_cases c6 : j.val < o.i6
                          · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5) + (2 ^ o.i6 + 2 ^ o.i7) := by omega
                            have hd : (2 * 2 ^ j.val) ∣ (2 ^ o.i6 + 2 ^ o.i7) := by
                              repeat apply Nat.dvd_add
                              all_goals apply hpow_ge_dvd; omega
                            have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5) _ (2 ^ j.val) (hlt6 o.i0 o.i1 o.i2 o.i3 o.i4 o.i5 j.val h01 h12 h23 h34 h45 (by omega)) hd).1
                            rw [← hM] at hmod
                            have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                                       j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                            rw [hmod]; simp [hne]
                          · by_cases e6 : j.val = o.i6
                            · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5) + 2 ^ j.val + 2 ^ o.i7 := by
                                rw [e6]
                              have hd : (2 * 2 ^ j.val) ∣ 2 ^ o.i7 := hpow_ge_dvd o.i7 j.val (by omega)
                              have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5) _ (2 ^ j.val) (hlt6 o.i0 o.i1 o.i2 o.i3 o.i4 o.i5 j.val h01 h12 h23 h34 h45 (by omega)) hd).2
                              rw [← hM] at hmod; rw [hmod]; simp [e6]
                            · by_cases c7 : j.val < o.i7
                              · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6) + 2 ^ o.i7 := by omega
                                have hd : (2 * 2 ^ j.val) ∣ 2 ^ o.i7 := hpow_ge_dvd o.i7 j.val (by omega)
                                have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6) _ (2 ^ j.val) (hlt7 o.i0 o.i1 o.i2 o.i3 o.i4 o.i5 o.i6 j.val h01 h12 h23 h34 h45 h56 (by omega)) hd).1
                                rw [← hM] at hmod
                                have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                                           j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                                rw [hmod]; simp [hne]
                              · by_cases e7 : j.val = o.i7
                                · have hM : M = (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6) + 2 ^ j.val + 0 := by
                                    rw [e7]; omega
                                  have hmod := (hsum_mod (2 ^ o.i0 + 2 ^ o.i1 + 2 ^ o.i2 + 2 ^ o.i3 + 2 ^ o.i4 + 2 ^ o.i5 + 2 ^ o.i6) 0 (2 ^ j.val) (hlt7 o.i0 o.i1 o.i2 o.i3 o.i4 o.i5 o.i6 j.val h01 h12 h23 h34 h45 h56 (by omega)) (Nat.dvd_zero _)).2
                                  rw [← hM] at hmod; rw [hmod]; simp [e7]
                                · have hM : M = M + 0 := by omega
                                  have hmod := (hsum_mod M 0 (2 ^ j.val) (hlt8 o.i0 o.i1 o.i2 o.i3 o.i4 o.i5 o.i6 o.i7 j.val h01 h12 h23 h34 h45 h56 h67 (by omega)) (Nat.dvd_zero _)).1
                                  rw [← hM] at hmod
                                  have hne : j.val ≠ o.i0 ∧ j.val ≠ o.i1 ∧ j.val ≠ o.i2 ∧ j.val ≠ o.i3 ∧
                                             j.val ≠ o.i4 ∧ j.val ≠ o.i5 ∧ j.val ≠ o.i6 ∧ j.val ≠ o.i7 := by omega
                                  rw [hmod]; simp [hne]

private theorem sumFin24_octad_val (o : Octad8)
    (hinc : o.i0 < o.i1 ∧ o.i1 < o.i2 ∧ o.i2 < o.i3 ∧ o.i3 < o.i4 ∧
            o.i4 < o.i5 ∧ o.i5 < o.i6 ∧ o.i6 < o.i7 ∧ o.i7 < 24)
    (w0 w1 w2 w3 w4 w5 w6 w7 : Int) :
    sumFinInt 24 (fun i =>
      if i.val == o.i0 then w0 else if i.val == o.i1 then w1 else
      if i.val == o.i2 then w2 else if i.val == o.i3 then w3 else
      if i.val == o.i4 then w4 else if i.val == o.i5 then w5 else
      if i.val == o.i6 then w6 else if i.val == o.i7 then w7 else 0) =
      w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 := by
  -- Use real cast + sumFin_single 8 times!
  have hcast : ∀ (x y : Int), (x : ℝ) = (y : ℝ) → x = y := fun _ _ h => Int.cast_injective h
  apply hcast
  rw [sumFinInt_cast]
  rcases hinc with ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hsplit : ∀ i : Fin 24,
      ((if i.val == o.i0 then w0 else if i.val == o.i1 then w1 else
        if i.val == o.i2 then w2 else if i.val == o.i3 then w3 else
        if i.val == o.i4 then w4 else if i.val == o.i5 then w5 else
        if i.val == o.i6 then w6 else if i.val == o.i7 then w7 else 0 : Int) : ℝ) =
      (if i == ⟨o.i0, by omega⟩ then (w0 : ℝ) else 0) +
      (if i == ⟨o.i1, by omega⟩ then (w1 : ℝ) else 0) +
      (if i == ⟨o.i2, by omega⟩ then (w2 : ℝ) else 0) +
      (if i == ⟨o.i3, by omega⟩ then (w3 : ℝ) else 0) +
      (if i == ⟨o.i4, by omega⟩ then (w4 : ℝ) else 0) +
      (if i == ⟨o.i5, by omega⟩ then (w5 : ℝ) else 0) +
      (if i == ⟨o.i6, by omega⟩ then (w6 : ℝ) else 0) +
      (if i == ⟨o.i7, by omega⟩ then (w7 : ℝ) else 0) := by
    intro i
    by_cases e0 : i.val = o.i0
    · have hEq : (i == ⟨o.i0, by omega⟩) = true := beq_iff_eq.mpr (Fin.ext e0)
      have hn : i ≠ ⟨o.i1, by omega⟩ ∧ i ≠ ⟨o.i2, by omega⟩ ∧ i ≠ ⟨o.i3, by omega⟩ ∧ i ≠ ⟨o.i4, by omega⟩ ∧
                i ≠ ⟨o.i5, by omega⟩ ∧ i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
      simp [e0, hEq, hn]
    · have hn0 : i ≠ ⟨o.i0, by omega⟩ := fun h => e0 (congrArg Fin.val h)
      simp only [e0, hn0, beq_iff_eq, ↓reduceIte, zero_add]
      by_cases e1 : i.val = o.i1
      · have hEq : i = ⟨o.i1, by omega⟩ := Fin.ext e1
        have hn : i ≠ ⟨o.i2, by omega⟩ ∧ i ≠ ⟨o.i3, by omega⟩ ∧ i ≠ ⟨o.i4, by omega⟩ ∧
                  i ≠ ⟨o.i5, by omega⟩ ∧ i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
        simp only [e1, hn, ↓reduceIte, add_zero, zero_add]
        simp [hEq]
      · have hn1 : i ≠ ⟨o.i1, by omega⟩ := fun h => e1 (congrArg Fin.val h)
        simp only [e1, hn1, ↓reduceIte, zero_add]
        by_cases e2 : i.val = o.i2
        · have hEq : i = ⟨o.i2, by omega⟩ := Fin.ext e2
          have hn : i ≠ ⟨o.i3, by omega⟩ ∧ i ≠ ⟨o.i4, by omega⟩ ∧
                    i ≠ ⟨o.i5, by omega⟩ ∧ i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
            refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
          simp only [e2, hn, ↓reduceIte, add_zero, zero_add]
          simp [hEq]
        · have hn2 : i ≠ ⟨o.i2, by omega⟩ := fun h => e2 (congrArg Fin.val h)
          simp only [e2, hn2, ↓reduceIte, zero_add]
          by_cases e3 : i.val = o.i3
          · have hEq : i = ⟨o.i3, by omega⟩ := Fin.ext e3
            have hn : i ≠ ⟨o.i4, by omega⟩ ∧ i ≠ ⟨o.i5, by omega⟩ ∧ i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
              refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
            simp only [e3, hn, ↓reduceIte, add_zero, zero_add]
            simp [hEq]
          · have hn3 : i ≠ ⟨o.i3, by omega⟩ := fun h => e3 (congrArg Fin.val h)
            simp only [e3, hn3, ↓reduceIte, zero_add]
            by_cases e4 : i.val = o.i4
            · have hEq : i = ⟨o.i4, by omega⟩ := Fin.ext e4
              have hn : i ≠ ⟨o.i5, by omega⟩ ∧ i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
                refine ⟨?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
              simp only [e4, hn, ↓reduceIte, add_zero, zero_add]
              simp [hEq]
            · have hn4 : i ≠ ⟨o.i4, by omega⟩ := fun h => e4 (congrArg Fin.val h)
              simp only [e4, hn4, ↓reduceIte, zero_add]
              by_cases e5 : i.val = o.i5
              · have hEq : i = ⟨o.i5, by omega⟩ := Fin.ext e5
                have hn : i ≠ ⟨o.i6, by omega⟩ ∧ i ≠ ⟨o.i7, by omega⟩ := by
                  refine ⟨?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp only at this; omega)
                simp only [e5, hn, ↓reduceIte, add_zero, zero_add]
                simp [hEq]
              · have hn5 : i ≠ ⟨o.i5, by omega⟩ := fun h => e5 (congrArg Fin.val h)
                simp only [e5, hn5, ↓reduceIte, zero_add]
                by_cases e6 : i.val = o.i6
                · have hEq : i = ⟨o.i6, by omega⟩ := Fin.ext e6
                  have hn : i ≠ ⟨o.i7, by omega⟩ := by
                    intro h; have := congrArg Fin.val h; dsimp only at this; omega
                  simp only [e6, hn, ↓reduceIte, add_zero, zero_add]
                  simp [hEq]
                · have hn6 : i ≠ ⟨o.i6, by omega⟩ := fun h => e6 (congrArg Fin.val h)
                  simp only [e6, hn6, ↓reduceIte, zero_add]
                  by_cases e7 : i.val = o.i7
                  · have hEq : i = ⟨o.i7, by omega⟩ := Fin.ext e7
                    simp only [e7, ↓reduceIte]
                    simp [hEq]
                  · have hn7 : i ≠ ⟨o.i7, by omega⟩ := fun h => e7 (congrArg Fin.val h)
                    simp [e7, hn7]
  rw [sumFin_congr hsplit]
  repeat rw [sumFin_add]
  repeat rw [sumFin_single]
  push_cast
  ring

private theorem Vec24I.coordSum_eq_sumFinInt (v : Vec24I) :
    v.coordSum = sumFinInt 24 (fun i => v.get i) := by
  simp only [sumFinInt, zero_add]
  rfl

private theorem dot24_eq_sumFinInt (u v : Vec24I) :
    dot24 u v = sumFinInt 24 (fun i => u.get i * v.get i) := by
  simp only [sumFinInt, zero_add]
  rfl

attribute [irreducible] sumFinInt

theorem shape2Vec_inLeech_norm32 {o : Octad8} (ho : o.isValidGolayOctad = true) (s : Fin 64) :
    InLeechInt (shape2Vec o s.val) ∧ dot24 (shape2Vec o s.val) (shape2Vec o s.val) = 32 := by
  unfold Octad8.isValidGolayOctad at ho
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ho
  rcases ho with ⟨⟨⟨⟨⟨⟨⟨⟨h01, h12⟩, h23⟩, h34⟩, h45⟩, h56⟩, h67⟩, h7lt⟩, hgol⟩
  have hinc : o.i0 < o.i1 ∧ o.i1 < o.i2 ∧ o.i2 < o.i3 ∧ o.i3 < o.i4 ∧
              o.i4 < o.i5 ∧ o.i5 < o.i6 ∧ o.i6 < o.i7 ∧ o.i7 < 24 :=
    ⟨h01, h12, h23, h34, h45, h56, h67, h7lt⟩
  have hGol : InGolay24 (fun j => bitAt o.toMask j.val) := isInGolay24_sound _ hgol
  have hsum : (shape2Vec o s.val).coordSum =
      2 * (octadSlotSign s.val 0 + octadSlotSign s.val 1 + octadSlotSign s.val 2 + octadSlotSign s.val 3 +
           octadSlotSign s.val 4 + octadSlotSign s.val 5 + octadSlotSign s.val 6 + octadSlotSign s.val 7) := by
    rw [Vec24I.coordSum_eq_sumFinInt]
    have hfn : (fun i : Fin 24 => (shape2Vec o s.val).get i) = (fun i : Fin 24 =>
        if i.val == o.i0 then 2 * octadSlotSign s.val 0
        else if i.val == o.i1 then 2 * octadSlotSign s.val 1
        else if i.val == o.i2 then 2 * octadSlotSign s.val 2
        else if i.val == o.i3 then 2 * octadSlotSign s.val 3
        else if i.val == o.i4 then 2 * octadSlotSign s.val 4
        else if i.val == o.i5 then 2 * octadSlotSign s.val 5
        else if i.val == o.i6 then 2 * octadSlotSign s.val 6
        else if i.val == o.i7 then 2 * octadSlotSign s.val 7
        else 0) := by
      funext i; unfold shape2Vec; exact Vec24I.get_ofFn _ i
    rw [hfn, sumFin24_octad_val o hinc]; ring
  have hnorm : dot24 (shape2Vec o s.val) (shape2Vec o s.val) = 32 := by
    rw [dot24_eq_sumFinInt]
    have hfn : (fun i : Fin 24 => (shape2Vec o s.val).get i * (shape2Vec o s.val).get i) = (fun i : Fin 24 =>
        if i.val == o.i0 then 4 else if i.val == o.i1 then 4 else
        if i.val == o.i2 then 4 else if i.val == o.i3 then 4 else
        if i.val == o.i4 then 4 else if i.val == o.i5 then 4 else
        if i.val == o.i6 then 4 else if i.val == o.i7 then 4 else 0) := by
      funext i
      unfold shape2Vec; rw [Vec24I.get_ofFn]
      have h2sq : ∀ t, (2 * octadSlotSign s.val t) * (2 * octadSlotSign s.val t) = 4 := by
        intro t
        have hsq := octadSlotSign_sq s.val t
        have h4 : (2 * octadSlotSign s.val t) * (2 * octadSlotSign s.val t) = 4 * (octadSlotSign s.val t * octadSlotSign s.val t) := by ring
        rw [h4, hsq]; rfl
      by_cases e0 : i.val = o.i0
      · simp [e0, h2sq]
      · simp only [e0, beq_iff_eq, ↓reduceIte]
        by_cases e1 : i.val = o.i1
        · simp [e1, h2sq]
        · simp only [e1, beq_iff_eq, ↓reduceIte]
          by_cases e2 : i.val = o.i2
          · simp [e2, h2sq]
          · simp only [e2, beq_iff_eq, ↓reduceIte]
            by_cases e3 : i.val = o.i3
            · simp [e3, h2sq]
            · simp only [e3, beq_iff_eq, ↓reduceIte]
              by_cases e4 : i.val = o.i4
              · simp [e4, h2sq]
              · simp only [e4, beq_iff_eq, ↓reduceIte]
                by_cases e5 : i.val = o.i5
                · simp [e5, h2sq]
                · simp only [e5, beq_iff_eq, ↓reduceIte]
                  by_cases e6 : i.val = o.i6
                  · simp [e6, h2sq]
                  · simp only [e6, beq_iff_eq, ↓reduceIte]
                    by_cases e7 : i.val = o.i7
                    · simp [e7, h2sq]
                    · simp [e7]
    rw [hfn, sumFin24_octad_val o hinc]
    rfl
  refine ⟨?_, hnorm⟩
  refine ⟨false, fun j => bitAt o.toMask j.val,
    Vec24I.ofFn (fun i =>
      if i.val == o.i0 then (if octadSlotSign s.val 0 == -1 then -1 else 0)
      else if i.val == o.i1 then (if octadSlotSign s.val 1 == -1 then -1 else 0)
      else if i.val == o.i2 then (if octadSlotSign s.val 2 == -1 then -1 else 0)
      else if i.val == o.i3 then (if octadSlotSign s.val 3 == -1 then -1 else 0)
      else if i.val == o.i4 then (if octadSlotSign s.val 4 == -1 then -1 else 0)
      else if i.val == o.i5 then (if octadSlotSign s.val 5 == -1 then -1 else 0)
      else if i.val == o.i6 then (if octadSlotSign s.val 6 == -1 then -1 else 0)
      else if i.val == o.i7 then (if octadSlotSign s.val 7 == -1 then -1 else 0)
      else 0), hGol, ?_, ?_⟩
  · intro i
    unfold shape2Vec
    rw [Vec24I.get_ofFn, Vec24I.get_ofFn]
    dsimp only
    simp only [bitAt_octad_iff o hinc i]
    have hsign_val : ∀ t, octadSlotSign s.val t = 1 ∨ octadSlotSign s.val t = -1 := by
      have hpm : ∀ b : Bool, (if b then (-1 : Int) else 1) = 1 ∨ (if b then (-1 : Int) else 1) = -1 := by
        intro b; cases b <;> simp
      intro t; match t with
      | 0 => left; rfl
      | 1 => exact hpm _
      | 2 => exact hpm _
      | 3 => exact hpm _
      | 4 => exact hpm _
      | 5 => exact hpm _
      | 6 => exact hpm _
      | _ + 7 => exact hpm _
    by_cases e0 : i.val = o.i0
    · have ht0 : (i.val == o.i0) = true := beq_iff_eq.mpr e0
      simp only [ht0, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
      rcases hsign_val 0 with h | h <;> simp [h]
    · have hf0 : (i.val == o.i0) = false := beq_false_of_ne e0
      simp only [hf0, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
      by_cases e1 : i.val = o.i1
      · have ht1 : (i.val == o.i1) = true := beq_iff_eq.mpr e1
        simp only [ht1, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
        rcases hsign_val 1 with h | h <;> simp [h]
      · have hf1 : (i.val == o.i1) = false := beq_false_of_ne e1
        simp only [hf1, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
        by_cases e2 : i.val = o.i2
        · have ht2 : (i.val == o.i2) = true := beq_iff_eq.mpr e2
          simp only [ht2, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
          rcases hsign_val 2 with h | h <;> simp [h]
        · have hf2 : (i.val == o.i2) = false := beq_false_of_ne e2
          simp only [hf2, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
          by_cases e3 : i.val = o.i3
          · have ht3 : (i.val == o.i3) = true := beq_iff_eq.mpr e3
            simp only [ht3, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
            rcases hsign_val 3 with h | h <;> simp [h]
          · have hf3 : (i.val == o.i3) = false := beq_false_of_ne e3
            simp only [hf3, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
            by_cases e4 : i.val = o.i4
            · have ht4 : (i.val == o.i4) = true := beq_iff_eq.mpr e4
              simp only [ht4, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
              rcases hsign_val 4 with h | h <;> simp [h]
            · have hf4 : (i.val == o.i4) = false := beq_false_of_ne e4
              simp only [hf4, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
              by_cases e5 : i.val = o.i5
              · have ht5 : (i.val == o.i5) = true := beq_iff_eq.mpr e5
                simp only [ht5, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
                rcases hsign_val 5 with h | h <;> simp [h]
              · have hf5 : (i.val == o.i5) = false := beq_false_of_ne e5
                simp only [hf5, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
                by_cases e6 : i.val = o.i6
                · have ht6 : (i.val == o.i6) = true := beq_iff_eq.mpr e6
                  simp only [ht6, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
                  rcases hsign_val 6 with h | h <;> simp [h]
                · have hf6 : (i.val == o.i6) = false := beq_false_of_ne e6
                  simp only [hf6, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
                  by_cases e7 : i.val = o.i7
                  · have ht7 : (i.val == o.i7) = true := beq_iff_eq.mpr e7
                    simp only [ht7, Bool.true_or, Bool.or_true, Bool.false_eq_true, ↓reduceIte]
                    rcases hsign_val 7 with h | h <;> simp [h]
                  · have hf7 : (i.val == o.i7) = false := beq_false_of_ne e7
                    simp only [hf7, Bool.false_eq_true, Bool.false_or, Bool.or_false, ↓reduceIte]
                    rfl
  · rcases octadSlotSign_sum_dvd_4 s with ⟨k, hk⟩
    refine ⟨k, ?_⟩
    rw [hsum, hk]
    simp only [Bool.false_eq_true, ↓reduceIte]
    ring

theorem shape3Vec_inLeech_norm32 (h : Fin 2048) (p : Fin 24) :
    InLeechInt (shape3Vec h.val p.val) ∧ dot24 (shape3Vec h.val p.val) (shape3Vec h.val p.val) = 32 := by
  let c : Fin 24 → Bool := fun i => golayGenBit (2 * h.val) i.val
  have hGol : InGolay24 c := ⟨⟨2 * h.val, by omega⟩, fun _ => rfl⟩
  have hwt := golay_weight_dvd_4 hGol
  have hnorm : dot24 (shape3Vec h.val p.val) (shape3Vec h.val p.val) = 32 := by
    have hcast : ∀ (x y : Int), (x : ℝ) = (y : ℝ) → x = y := fun _ _ h => Int.cast_injective h
    apply hcast
    rw [dot24_eq_sumFinInt, sumFinInt_cast]
    have hpt : ∀ i : Fin 24,
        (((shape3Vec h.val p.val).get i * (shape3Vec h.val p.val).get i : Int) : ℝ) =
          (1 : ℝ) + (if i == p then (8 : ℝ) else 0) := by
      intro i
      unfold shape3Vec halfGolaySign
      rw [Vec24I.get_ofFn]
      by_cases hip : i.val = p.val
      · have heq : i = p := Fin.ext hip
        cases hg : golayGenBit (2 * h.val) i.val <;> simp [hip, heq, hg] <;> norm_num
      · have hne : i ≠ p := fun heq => hip (congrArg Fin.val heq)
        cases hg : golayGenBit (2 * h.val) i.val <;> simp [hip, hne, hg]
    rw [sumFin_congr hpt, sumFin_add, sumFin_single]
    have h24 : sumFin 24 (fun _ => (1 : ℝ)) = 24 := by rw [sumFin_24_eq]; norm_num
    rw [h24]; norm_num
  refine ⟨?_, hnorm⟩
  refine ⟨true, c,
    Vec24I.ofFn (fun i =>
      if i.val == p.val then (if c i then 0 else -1)
      else (if c i then -1 else 0)), hGol, ?_, ?_⟩
  · intro i
    unfold shape3Vec halfGolaySign
    rw [Vec24I.get_ofFn, Vec24I.get_ofFn]
    dsimp only [c]
    by_cases hip : i.val = p.val
    · have heq : i = p := Fin.ext hip
      subst heq
      rcases Bool.eq_false_or_eq_true (golayGenBit (2 * h.val) i.val) with hg | hg <;> simp [hg]
    · rcases Bool.eq_false_or_eq_true (golayGenBit (2 * h.val) i.val) with hg | hg <;> simp [hip, hg]
  · -- `coordSum = 24 - 2*wt(c) - 4*(1 - 2*c_p) = 4 + 16 - 2*wt(c) + 8*c_p`
    have hsum : (shape3Vec h.val p.val).coordSum =
        20 - 2 * (boolWeight24 c : Int) + 8 * (if c p then (1 : Int) else 0) := by
      have hcast : ∀ (x y : Int), (x : ℝ) = (y : ℝ) → x = y := fun _ _ h => Int.cast_injective h
      apply hcast
      rw [Vec24I.coordSum_eq_sumFinInt, sumFinInt_cast]
      have hpt : ∀ i : Fin 24,
          (((shape3Vec h.val p.val).get i : Int) : ℝ) =
            ((1 : ℝ) - 2 * (if c i then (1 : ℝ) else 0)) +
            (if i == p then (-4 + 8 * (if c p then (1 : ℝ) else 0)) else 0) := by
        intro i
        unfold shape3Vec halfGolaySign
        rw [Vec24I.get_ofFn]
        dsimp only [c]
        by_cases hip : i.val = p.val
        · have heq : i = p := Fin.ext hip
          subst heq
          rcases Bool.eq_false_or_eq_true (golayGenBit (2 * h.val) i.val) with hg | hg <;> simp [hg] <;> ring
        · have hne : i ≠ p := fun heq => hip (congrArg Fin.val heq)
          rcases Bool.eq_false_or_eq_true (golayGenBit (2 * h.val) i.val) with hg | hg <;> simp [hip, hne, hg] <;> ring
      rw [sumFin_congr hpt, sumFin_add, sumFin_single, sumFin_sub]
      have h24 : sumFin 24 (fun _ => (1 : ℝ)) = 24 := by rw [sumFin_24_eq]; norm_num
      have hwtR : sumFin 24 (fun i => 2 * (if c i then (1 : ℝ) else 0)) = 2 * (boolWeight24 c : ℝ) := by
        rw [sumFin_mul_left, sumFin_24_eq]
        congr 1
        unfold boolWeight24
        have hc0 : ∀ b : Bool, ((if b then (1 : Nat) else 0 : Nat) : ℝ) = if b then (1 : ℝ) else 0 := by
          intro b; cases b <;> simp
        simp only [Nat.cast_add, hc0]
        rfl
      rw [h24, hwtR]
      cases c p <;> simp <;> ring
    refine ⟨2 - ((boolWeight24 c / 4 : Nat) : Int) + (if c p then 1 else 0), ?_⟩
    rw [hsum]
    have : (boolWeight24 c : Int) = 4 * ((boolWeight24 c / 4 : Nat) : Int) := by
      have hdiv := Nat.div_add_mod (boolWeight24 c) 4
      omega
    simp only [↓reduceIte]
    linarith

/-! ### 8. Generic `n`-D Symmetric Cholesky-Gershgorin Positivity, 600D Lifting & S-Procedure -/

def quadFinR (n : Nat) (M : Fin n → Fin n → Int) (x : Fin n → ℝ) : ℝ :=
  sumFin n (fun i => sumFin n (fun j => (M i j : ℝ) * x i * x j))

theorem abs_amgm_pair (e a b : ℝ) : -|e| * (a ^ 2 + b ^ 2) ≤ 2 * e * a * b := by
  have h1 : 0 ≤ |e| * (a - b) ^ 2 := mul_nonneg (abs_nonneg e) (sq_nonneg _)
  have h2 : 0 ≤ |e| * (a + b) ^ 2 := mul_nonneg (abs_nonneg e) (sq_nonneg _)
  rcases le_or_gt 0 e with he | he
  · rw [abs_of_nonneg he] at h2 ⊢; nlinarith
  · rw [abs_of_neg he] at h1 ⊢; nlinarith

/-- Generic `n`-dimensional exact-integer Cholesky + Symmetric Gershgorin certificate predicate:
    works uniformly for `n = 24`, `576`, and `600`! -/
def IsCholeskyGershgorinCert (n : Nat) (H R : Fin n → Fin n → Int) (shift : Nat) : Prop :=
  (∀ p q : Fin n, H p q = H q p) ∧
  ∀ i : Fin n,
    let E (p q : Fin n) : Int :=
      H p q - sumFinInt n (fun k => R k p * R k q) * (shift : Int)
    let offAbs : Int :=
      sumFinInt n (fun j => if j == i then 0 else (Int.natAbs (E i j) : Int))
    offAbs < E i i

/-- PURE-KERNEL SYMMETRIC CHOLESKY-GERSHGORIN POSITIVITY THEOREM (any dimension `n`):
    If `H` is symmetric and `E = H - shift * (Rᵀ R)` is strictly diagonally dominant on every row,
    then `xᵀ H x ≥ ∑ xᵢ² > 0` for every nonzero `x : Fin n → ℝ`! -/
theorem cholesky_gershgorin_pos {n : Nat} {H R : Fin n → Fin n → Int} {shift : Nat}
    (hcert : IsCholeskyGershgorinCert n H R shift)
    (x : Fin n → ℝ) (hx : 0 < sumFin n (fun i => (x i) ^ 2)) :
    0 < quadFinR n H x := by
  rcases hcert with ⟨hHsym, hdom⟩
  let E : Fin n → Fin n → Int := fun p q =>
    H p q - sumFinInt n (fun k => R k p * R k q) * (shift : Int)
  have hEsym : ∀ p q : Fin n, E p q = E q p := by
    intro p q
    dsimp only [E]
    rw [hHsym p q]
    have hdot : sumFinInt n (fun k => R k p * R k q) = sumFinInt n (fun k => R k q * R k p) := by
      have hcast : ∀ a b : Int, (a : ℝ) = (b : ℝ) → a = b := fun _ _ h => Int.cast_injective h
      apply hcast
      rw [sumFinInt_cast, sumFinInt_cast]
      apply sumFin_congr; intro k; push_cast; ring
    rw [hdot]
  -- 1. Decompose `xᵀ H x = shift * ‖R x‖² + xᵀ E x`
  have hdecomp :
      quadFinR n H x =
        (shift : ℝ) * sumFin n (fun k => (sumFin n (fun p => (R k p : ℝ) * x p)) ^ 2) +
        quadFinR n E x := by
    have hRTR :
        sumFin n (fun p => sumFin n (fun q =>
          ((sumFinInt n (fun k => R k p * R k q) * (shift : Int) : Int) : ℝ) * x p * x q)) =
        (shift : ℝ) * sumFin n (fun k => (sumFin n (fun p => (R k p : ℝ) * x p)) ^ 2) := by
      have h1 : ∀ p q : Fin n,
          ((sumFinInt n (fun k => R k p * R k q) * (shift : Int) : Int) : ℝ) * x p * x q =
          sumFin n (fun k => (shift : ℝ) * (((R k p : ℝ) * x p) * ((R k q : ℝ) * x q))) := by
        intro p q
        rw [Int.cast_mul, sumFinInt_cast, ← sumFin_mul_right, ← sumFin_mul_right, ← sumFin_mul_right]
        apply sumFin_congr; intro k; push_cast; ring
      have hstep1 :
          sumFin n (fun p => sumFin n (fun q =>
            ((sumFinInt n (fun k => R k p * R k q) * (shift : Int) : Int) : ℝ) * x p * x q)) =
          sumFin n (fun p => sumFin n (fun q =>
            sumFin n (fun k => (shift : ℝ) * (((R k p : ℝ) * x p) * ((R k q : ℝ) * x q))))) := by
        apply sumFin_congr; intro p; apply sumFin_congr; intro q; exact h1 p q
      rw [hstep1]
      -- Swap `k` to the outermost sum
      have hsw1 : ∀ p : Fin n,
          sumFin n (fun q => sumFin n (fun k => (shift : ℝ) * (((R k p : ℝ) * x p) * ((R k q : ℝ) * x q)))) =
          sumFin n (fun k => sumFin n (fun q => (shift : ℝ) * (((R k p : ℝ) * x p) * ((R k q : ℝ) * x q)))) :=
        fun p => sumFin_comm n n _
      rw [sumFin_congr hsw1, sumFin_comm]
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro k
      have hpull : ∀ p : Fin n,
          sumFin n (fun q => (shift : ℝ) * (((R k p : ℝ) * x p) * ((R k q : ℝ) * x q))) =
          ((shift : ℝ) * ((R k p : ℝ) * x p)) * sumFin n (fun q => (R k q : ℝ) * x q) := by
        intro p
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro q; ring
      rw [sumFin_congr hpull, sumFin_mul_right, sumFin_mul_left]
      ring
    unfold quadFinR
    rw [← hRTR]
    rw [← sumFin_add]
    apply sumFin_congr; intro p
    rw [← sumFin_add]
    apply sumFin_congr; intro q
    dsimp only [E]
    push_cast
    ring
  have hRtR_nn : 0 ≤ (shift : ℝ) * sumFin n (fun k => (sumFin n (fun p => (R k p : ℝ) * x p)) ^ 2) :=
    mul_nonneg (Nat.cast_nonneg shift) (sumFin_nonneg (fun k => sq_nonneg _))
  -- 2. Prove `quadFinR n E x ≥ sumFin n (fun i => (x i)^2)` by symmetric AM-GM Gershgorin!
  have hE_lb : sumFin n (fun i => (x i) ^ 2) ≤ quadFinR n E x := by
    -- Split `E i j * x i * x j` into diagonal + off-diagonal
    have h2E :
        2 * quadFinR n E x =
          sumFin n (fun i => 2 * (E i i : ℝ) * (x i) ^ 2) +
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else 2 * (E i j : ℝ) * x i * x j)) := by
      unfold quadFinR
      rw [← sumFin_mul_left, ← sumFin_add]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      have hdiag : 2 * (E i i : ℝ) * (x i) ^ 2 =
          sumFin n (fun j => if j == i then 2 * (E i j : ℝ) * x i * x j else 0) := by
        have hcon : (fun j : Fin n => if j == i then 2 * (E i j : ℝ) * x i * x j else 0) =
            (fun j : Fin n => if j == i then 2 * (E i i : ℝ) * (x i) ^ 2 else 0) := by
          funext j
          by_cases hji : j = i
          · subst hji; simp; ring
          · simp [hji]
        rw [hcon, sumFin_single]
      rw [hdiag, ← sumFin_add]
      apply sumFin_congr; intro j
      by_cases hji : j = i
      · subst hji; simp; ring
      · simp [hji]; ring
    have hoff_ge :
        sumFin n (fun i => sumFin n (fun j =>
          if j == i then 0 else -|(E i j : ℝ)| * ((x i) ^ 2 + (x j) ^ 2))) ≤
        sumFin n (fun i => sumFin n (fun j =>
          if j == i then 0 else 2 * (E i j : ℝ) * x i * x j)) := by
      apply sumFin_le; intro i
      apply sumFin_le; intro j
      by_cases hji : j = i
      · simp [hji]
      · simp only [hji, beq_iff_eq, ↓reduceIte]
        exact abs_amgm_pair (E i j : ℝ) (x i) (x j)
    have hoff_symm :
        sumFin n (fun i => sumFin n (fun j =>
          if j == i then 0 else -|(E i j : ℝ)| * ((x i) ^ 2 + (x j) ^ 2))) =
        sumFin n (fun i => -2 * (sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|)) * (x i) ^ 2) := by
      have hsplit :
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else -|(E i j : ℝ)| * ((x i) ^ 2 + (x j) ^ 2))) =
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else -|(E i j : ℝ)| * (x i) ^ 2)) +
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else -|(E i j : ℝ)| * (x j) ^ 2)) := by
        rw [← sumFin_add]
        apply sumFin_congr; intro i
        rw [← sumFin_add]
        apply sumFin_congr; intro j
        by_cases hji : j = i <;> simp [hji] <;> ring
      rw [hsplit]
      -- Transpose the second double sum using `hEsym`!
      have hsec :
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else -|(E i j : ℝ)| * (x j) ^ 2)) =
          sumFin n (fun i => sumFin n (fun j =>
            if j == i then 0 else -|(E i j : ℝ)| * (x i) ^ 2)) := by
        rw [sumFin_comm]
        apply sumFin_congr; intro j
        apply sumFin_congr; intro i
        have hbeq : (j == i) = (i == j) := by
          by_cases h : i = j
          · subst h; simp
          · simp [h, Ne.symm h]
        rw [hbeq, hEsym i j]
      rw [hsec, ← sumFin_add]
      apply sumFin_congr; intro i
      have hrow :
          sumFin n (fun j => if j == i then 0 else -|(E i j : ℝ)| * (x i) ^ 2) =
          -(sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|)) * (x i) ^ 2 := by
        rw [show -(sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|)) * (x i) ^ 2 =
              (-((x i) ^ 2)) * sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|) by ring,
            ← sumFin_mul_left]
        apply sumFin_congr; intro j
        by_cases hji : j = i <;> simp [hji] <;> ring
      rw [hrow]; ring
    have hrow_dom : ∀ i : Fin n,
        2 * (x i) ^ 2 ≤
          2 * (E i i : ℝ) * (x i) ^ 2 +
            (-2 * (sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|)) * (x i) ^ 2) := by
      intro i
      have hi := hdom i
      dsimp only at hi
      have hi_ge : (1 : Int) ≤ E i i - sumFinInt n (fun j => if j == i then 0 else (Int.natAbs (E i j) : Int)) := by
        dsimp only [E]; omega
      have hi_R : (1 : ℝ) ≤ (E i i : ℝ) - sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|) := by
        have h1 : (1 : ℝ) ≤ ((E i i - sumFinInt n (fun j => if j == i then 0 else (Int.natAbs (E i j) : Int)) : Int) : ℝ) := by
          exact_mod_cast hi_ge
        rw [Int.cast_sub, sumFinInt_cast] at h1
        have habs : ∀ j : Fin n,
            (Int.cast (if j == i then (0 : Int) else (Int.natAbs (E i j) : Int)) : ℝ) =
            if j == i then 0 else |(E i j : ℝ)| := by
          intro j
          by_cases hji : j = i
          · simp [hji]
          · simp only [hji, beq_iff_eq, ↓reduceIte, Int.cast_natCast, Int.natCast_natAbs, Int.cast_abs]
        rw [sumFin_congr habs] at h1
        exact h1
      have hx2 : 0 ≤ (x i) ^ 2 := sq_nonneg (x i)
      nlinarith
    have h2lb : 2 * sumFin n (fun i => (x i) ^ 2) ≤ 2 * quadFinR n E x := by
      rw [h2E]
      have h1 : 2 * sumFin n (fun i => (x i) ^ 2) ≤
          sumFin n (fun i => 2 * (E i i : ℝ) * (x i) ^ 2 +
            (-2 * (sumFin n (fun j => if j == i then 0 else |(E i j : ℝ)|)) * (x i) ^ 2)) := by
        rw [← sumFin_mul_left]
        exact sumFin_le hrow_dom
      rw [sumFin_add, ← hoff_symm] at h1
      linarith
    linarith
  linarith

/-- Lift `(u, η) ∈ ℝ²⁴ × ℝ²⁴` to `x = (u, η₀ u, …, η₂₃ u) ∈ ℝ⁶⁰⁰`. -/
def lift600 (u η : Fin 24 → ℝ) (idx : Fin 600) : ℝ :=
  if h : idx.val < 24 then
    u ⟨idx.val, h⟩
  else
    let a : Fin 24 := ⟨(idx.val - 24) / 24, by omega⟩
    let i : Fin 24 := ⟨(idx.val - 24) % 24, by omega⟩
    η a * u i

private theorem sumFin_ge_prefix (N : Nat) (hN : 24 ≤ N) (f : Fin N → ℝ) (hf : ∀ p, 0 ≤ f p) :
    sumFin 24 (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt hN⟩) ≤ sumFin N f := by
  have hgen : ∀ (d : Nat) (g : Fin (24 + d) → ℝ), (∀ p, 0 ≤ g p) →
      sumFin 24 (fun i => g ⟨i.val, by omega⟩) ≤ sumFin (24 + d) g := by
    intro d
    induction d with
    | zero =>
      intro g _
      apply le_of_eq
      exact sumFin_congr (fun _ => rfl)
    | succ k ih =>
      intro g hg
      have hstep :
          sumFin (24 + (k + 1)) g =
          sumFin (24 + k) (fun p => g ⟨p.val, by omega⟩) + g ⟨24 + k, by omega⟩ :=
        sumFin_succ_eq (24 + k) g
      rw [hstep]
      exact le_add_of_le_of_nonneg (ih (fun p => g ⟨p.val, by omega⟩) (fun p => hg _)) (hg _)
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hN
  exact hgen d f hf

private theorem sumFin_pos_of_prefix_pos (N : Nat) (hN : 24 ≤ N) (f : Fin N → ℝ)
    (hf : ∀ p, 0 ≤ f p) (h24 : 0 < sumFin 24 (fun i => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt hN⟩)) :
    0 < sumFin N f :=
  lt_of_lt_of_le h24 (sumFin_ge_prefix N hN f hf)

theorem lift600_normSq_pos {u : Fin 24 → ℝ} (hu : 0 < normSq24R u) (η : Fin 24 → ℝ) :
    0 < sumFin 600 (fun p => (lift600 u η p) ^ 2) := by
  refine sumFin_pos_of_prefix_pos 600 (by omega) (fun p => (lift600 u η p) ^ 2) (fun _ => sq_nonneg _) ?_
  have h24 : sumFin 24 (fun i => (lift600 u η ⟨i.val, Nat.lt_of_lt_of_le i.isLt (by omega)⟩) ^ 2) =
      normSq24R u := by
    unfold normSq24R
    rw [inner24R_eq_sumFin]
    apply sumFin_congr; intro i
    unfold lift600; simp [i.isLt]; ring
  rw [h24]; exact hu

/-- Exact rank-1 skew-PT trace-killer nullspace identity:
    for EVERY `A : Fin 24 → Fin 24 → Int` and EVERY `u, η : Fin 24 → ℝ`,
    `∑_{a,b,i,j} (η_a u_i)(η_b u_j)(A_{a,i} A_{b,j} - A_{b,i} A_{a,j}) = 0` IDENTICALLY! -/
theorem skewPT_NA_quad_zero (A : Fin 24 → Fin 24 → Int) (u η : Fin 24 → ℝ) :
    sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
      ((A a i * A b j - A b i * A a j : Int) : ℝ) * (η a * u i) * (η b * u j))))) = 0 := by
  have hsplit :
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        ((A a i * A b j - A b i * A a j : Int) : ℝ) * (η a * u i) * (η b * u j))))) =
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        (A a i : ℝ) * (A b j : ℝ) * (η a * u i) * (η b * u j))))) -
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j))))) := by
    rw [← sumFin_sub]; apply sumFin_congr; intro a
    rw [← sumFin_sub]; apply sumFin_congr; intro i
    rw [← sumFin_sub]; apply sumFin_congr; intro b
    rw [← sumFin_sub]; apply sumFin_congr; intro j
    push_cast; ring
  rw [hsplit]
  -- Both quadruple sums equal `(∑_{a,i} A_{a,i} η_a u_i)²`!
  have hswap :
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j))))) =
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        (A a i : ℝ) * (A b j : ℝ) * (η a * u i) * (η b * u j))))) := by
    -- Swap `i` with `b`, then `a` with `b`, then `b` with `i` (i.e. swap indices `a ↔ b`!)
    calc
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
          (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j)))))
        = sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
          (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j))))) := by
          apply sumFin_congr; intro a; exact sumFin_comm 24 24 _
      _ = sumFin 24 (fun b => sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j))))) := sumFin_comm 24 24 _
      _ = sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun a => sumFin 24 (fun j =>
          (A b i : ℝ) * (A a j : ℝ) * (η a * u i) * (η b * u j))))) := by
          apply sumFin_congr; intro b; exact sumFin_comm 24 24 _
      _ = sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
          (A a i : ℝ) * (A b j : ℝ) * (η a * u i) * (η b * u j))))) := by
          apply sumFin_congr; intro a; apply sumFin_congr; intro i
          apply sumFin_congr; intro b; apply sumFin_congr; intro j
          ring
  rw [hswap, sub_self]

/-- Exact PSD quadratic form of `M_A = Aᵀ A`: `uᵀ (Aᵀ A) u = ∑_k (∑_i A_{k,i} u_i)² ≥ 0`. -/
theorem quad24_ATA_nonneg (A : Fin 24 → Fin 24 → Int) (u : Fin 24 → ℝ) :
    0 ≤ sumFin 24 (fun i => sumFin 24 (fun j =>
      ((sumFinInt 24 (fun k => A k i * A k j) : Int) : ℝ) * u i * u j)) := by
  have heq :
      sumFin 24 (fun i => sumFin 24 (fun j =>
        ((sumFinInt 24 (fun k => A k i * A k j) : Int) : ℝ) * u i * u j)) =
      sumFin 24 (fun k => (sumFin 24 (fun i => (A k i : ℝ) * u i)) ^ 2) := by
    have h1 : ∀ i j : Fin 24,
        ((sumFinInt 24 (fun k => A k i * A k j) : Int) : ℝ) * u i * u j =
        sumFin 24 (fun k => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j)) := by
      intro i j
      rw [sumFinInt_cast, ← sumFin_mul_right, ← sumFin_mul_right]
      apply sumFin_congr; intro k; push_cast; ring
    have hstep :
        sumFin 24 (fun i => sumFin 24 (fun j =>
          ((sumFinInt 24 (fun k => A k i * A k j) : Int) : ℝ) * u i * u j)) =
        sumFin 24 (fun i => sumFin 24 (fun j =>
          sumFin 24 (fun k => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j)))) := by
      apply sumFin_congr; intro i; apply sumFin_congr; intro j; exact h1 i j
    rw [hstep]
    have hsw : ∀ i : Fin 24,
        sumFin 24 (fun j => sumFin 24 (fun k => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j))) =
        sumFin 24 (fun k => sumFin 24 (fun j => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j))) :=
      fun i => sumFin_comm 24 24 _
    rw [sumFin_congr hsw, sumFin_comm]
    apply sumFin_congr; intro k
    have hpull : ∀ i : Fin 24,
        sumFin 24 (fun j => ((A k i : ℝ) * u i) * ((A k j : ℝ) * u j)) =
        ((A k i : ℝ) * u i) * sumFin 24 (fun j => (A k j : ℝ) * u j) :=
      fun i => sumFin_mul_left 24 _ _
    rw [sumFin_congr hpull, sumFin_mul_right]
    ring
  rw [heq]
  exact sumFin_nonneg (fun k => sq_nonneg _)

end LeechT8
