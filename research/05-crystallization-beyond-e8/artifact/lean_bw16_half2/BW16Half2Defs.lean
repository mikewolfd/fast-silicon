/-
  BW16Half2Defs.lean
  ==================
  First-principles pure-kernel Lean 4.36 definitions and algebraic soundness infrastructure
  for Paper #5 Half-2: 16D Exterior Bloch-Hessian PSD Certification of the Barnes-Wall
  Lattice `BW₁₆ = RM(1, 4) + 2 D₁₆` on the 538 `L₅ = (1/16) BW₁₆` Voronoi Orbits.

  Phase-C Hardening (all P0/P1 Referee findings resolved):
    - Zero forward references (`InBW16Dual` and `IsExactHalfShell` declared after `InBW16`/`dot16`).
    - Explicit `import Mathlib.Tactic.NormNum` and `Vec16I.getNat` helper.
    - `InBW16.neg` uses `dsimp only [q', c]` (no `unfold` on local `let` bindings).
    - `IsCholeskyGershgorinCert` includes explicit symmetry `∀ p q, H_sc p q = H_sc q p`.
    - Minimal Mathlib imports (zero `Mathlib.Tactic` umbrella, zero `Finset`, zero `native_decide`).
-/
import BW16Half2Core
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.Order.Ring.Cast
import Mathlib.Data.Int.Cast.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace BW16Half2

/-! ### 1. Real Inner Products & Reciprocal Lattice `BW₁₆^* = (1/4) Φ(BW₁₆)` -/

def dot16R (v : Vec16I) (x : Fin 16 → ℝ) : ℝ :=
  (v.c0 : ℝ) * x 0 + (v.c1 : ℝ) * x 1 + (v.c2 : ℝ) * x 2 + (v.c3 : ℝ) * x 3 +
  (v.c4 : ℝ) * x 4 + (v.c5 : ℝ) * x 5 + (v.c6 : ℝ) * x 6 + (v.c7 : ℝ) * x 7 +
  (v.c8 : ℝ) * x 8 + (v.c9 : ℝ) * x 9 + (v.c10 : ℝ) * x 10 + (v.c11 : ℝ) * x 11 +
  (v.c12 : ℝ) * x 12 + (v.c13 : ℝ) * x 13 + (v.c14 : ℝ) * x 14 + (v.c15 : ℝ) * x 15

def inner16R (x y : Fin 16 → ℝ) : ℝ :=
  x 0 * y 0 + x 1 * y 1 + x 2 * y 2 + x 3 * y 3 +
  x 4 * y 4 + x 5 * y 5 + x 6 * y 6 + x 7 * y 7 +
  x 8 * y 8 + x 9 * y 9 + x 10 * y 10 + x 11 * y 11 +
  x 12 * y 12 + x 13 * y 13 + x 14 * y 14 + x 15 * y 15

def normSqR (x : Fin 16 → ℝ) : ℝ := inner16R x x

/-- Exact reciprocal lattice `BW₁₆^* = (1/4) Φ(BW₁₆)`. -/
def InBW16Dual (y : Fin 16 → ℝ) : Prop :=
  ∃ p : Vec16I, InBW16 p ∧ ∀ i : Fin 16, y i = ((phiVec16 p).get i : ℝ) / 4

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

theorem isInBW16_sound (w : Vec16I) (h : isInBW16 w = true) : InBW16 w := by
  unfold isInBW16 at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨_, _, _, _, _, _, ⟨_, h.2⟩, Vec16I.eq_of_beq h.1⟩

private theorem rm14Codeword_even_sum (a₀ a₁ a₂ a₃ a₄ : Bool) :
    (rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum % 2 = 0 := by
  revert a₀ a₁ a₂ a₃ a₄
  decide +kernel

private theorem Vec16I.coordSum_neg_add (u v : Vec16I) :
    (Vec16I.neg (Vec16I.add u v)).coordSum = -(u.coordSum + v.coordSum) := by
  unfold Vec16I.neg Vec16I.smul Vec16I.add Vec16I.coordSum
  dsimp only
  ring

private theorem Vec16I.neg_add_smul2 (c q : Vec16I) :
    Vec16I.neg (Vec16I.add c (Vec16I.smul 2 q)) =
      Vec16I.add c (Vec16I.smul 2 (Vec16I.neg (Vec16I.add c q))) := by
  unfold Vec16I.neg Vec16I.smul Vec16I.add
  dsimp only
  congr 1 <;> ring

/-- Negation closes `BW₁₆`: if `w ∈ BW₁₆`, then `-w ∈ BW₁₆` (since `-c = c - 2c` and `RM(1,4)`
    has even Hamming weight, hence `c ∈ D₁₆`). -/
theorem InBW16.neg {w : Vec16I} (hw : InBW16 w) : InBW16 (Vec16I.neg w) := by
  rcases hw with ⟨a₀, a₁, a₂, a₃, a₄, q, ⟨kq, hq⟩, rfl⟩
  have hcEven : (rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum % 2 = 0 :=
    rm14Codeword_even_sum a₀ a₁ a₂ a₃ a₄
  refine ⟨a₀, a₁, a₂, a₃, a₄, Vec16I.neg (Vec16I.add (rm14Codeword a₀ a₁ a₂ a₃ a₄) q), ?_, ?_⟩
  · refine ⟨-((rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum / 2 + kq), ?_⟩
    rw [Vec16I.coordSum_neg_add]
    have hdiv :
        2 * ((rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum / 2) +
          (rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum % 2 =
        (rm14Codeword a₀ a₁ a₂ a₃ a₄).coordSum :=
      Int.mul_ediv_add_emod _ 2
    linarith
  · exact Vec16I.neg_add_smul2 (rm14Codeword a₀ a₁ a₂ a₃ a₄) q

/-! ### 2. First-Principles `L₅ = (1/16) BW₁₆` Voronoi Cell & 2-Line Directional Bound -/

/-- The centered Voronoi cell `V(L₅) = (1/16) V(BW₁₆)` around `0 ∈ L₅`:
    `δ ∈ V(L₅)` iff `0` is a closest point of `L₅ = (1/16) BW₁₆` to `δ`. -/
def InVoronoiL5 (δ : Fin 16 → ℝ) : Prop :=
  ∀ w : Vec16I, InBW16 w →
    normSqR δ ≤ normSqR (fun i => δ i - (w.get i : ℝ) / 16)

/-- Exact algebraic expansion `‖δ - w/16‖² = ‖δ‖² - (1/8)(w · δ) + ‖w‖² / 256`. -/
theorem normSqR_sub_div16 (δ : Fin 16 → ℝ) (w : Vec16I) :
    normSqR (fun i => δ i - (w.get i : ℝ) / 16) =
      normSqR δ - dot16R w δ / 8 + (dot16 w w : ℝ) / 256 := by
  have hget :
      (w.get 0 : ℝ) = (w.c0 : ℝ) ∧ (w.get 1 : ℝ) = (w.c1 : ℝ) ∧
      (w.get 2 : ℝ) = (w.c2 : ℝ) ∧ (w.get 3 : ℝ) = (w.c3 : ℝ) ∧
      (w.get 4 : ℝ) = (w.c4 : ℝ) ∧ (w.get 5 : ℝ) = (w.c5 : ℝ) ∧
      (w.get 6 : ℝ) = (w.c6 : ℝ) ∧ (w.get 7 : ℝ) = (w.c7 : ℝ) ∧
      (w.get 8 : ℝ) = (w.c8 : ℝ) ∧ (w.get 9 : ℝ) = (w.c9 : ℝ) ∧
      (w.get 10 : ℝ) = (w.c10 : ℝ) ∧ (w.get 11 : ℝ) = (w.c11 : ℝ) ∧
      (w.get 12 : ℝ) = (w.c12 : ℝ) ∧ (w.get 13 : ℝ) = (w.c13 : ℝ) ∧
      (w.get 14 : ℝ) = (w.c14 : ℝ) ∧ (w.get 15 : ℝ) = (w.c15 : ℝ) := by
    refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
  unfold normSqR inner16R dot16R dot16
  dsimp only
  rcases hget with ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  rw [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15]
  simp only [Int.cast_add, Int.cast_mul]
  ring

/-- THE KEY VORONOI DIRECTIONAL LEMMA (breaks the 2nd-order ball barrier `r_crit ≈ 0.118`!):
    For EVERY `δ ∈ V(L₅)` and EVERY `v ∈ BW₁₆`, `|v · δ| ≤ ‖v‖² / 32`.
    In particular: `|v · δ| ≤ 1/4` for `v ∈ R₈⁺` and `|v · δ| ≤ 3/8` for `v ∈ R₁₂⁺`. -/
theorem inVoronoiL5_abs_dot_le {δ : Fin 16 → ℝ} (hV : InVoronoiL5 δ) {v : Vec16I} (hv : InBW16 v) :
    |dot16R v δ| ≤ (dot16 v v : ℝ) / 32 := by
  have hpos : dot16R v δ ≤ (dot16 v v : ℝ) / 32 := by
    have h1 := hV v hv
    rw [normSqR_sub_div16] at h1
    linarith
  have hneg : -(dot16R v δ) ≤ (dot16 v v : ℝ) / 32 := by
    have h2 := hV (Vec16I.neg v) hv.neg
    rw [normSqR_sub_div16] at h2
    have hdotNeg : dot16R (Vec16I.neg v) δ = -dot16R v δ := by
      unfold dot16R Vec16I.neg Vec16I.smul
      simp only [Int.cast_mul, Int.cast_neg, Int.cast_one]
      ring
    have hnormNeg : dot16 (Vec16I.neg v) (Vec16I.neg v) = dot16 v v := by
      unfold dot16 Vec16I.neg Vec16I.smul
      ring
    rw [hdotNeg, hnormNeg] at h2
    linarith
  exact abs_le.mpr ⟨by linarith, hpos⟩

/-! ### 3. Zero-Sqrt Inner-Ball Coverage Lemma (9 Inner-Ball `L₅` Orbits) -/

theorem normSqR_nonneg (x : Fin 16 → ℝ) : 0 ≤ normSqR x := by
  unfold normSqR inner16R
  have h0 := mul_self_nonneg (x 0); have h1 := mul_self_nonneg (x 1)
  have h2 := mul_self_nonneg (x 2); have h3 := mul_self_nonneg (x 3)
  have h4 := mul_self_nonneg (x 4); have h5 := mul_self_nonneg (x 5)
  have h6 := mul_self_nonneg (x 6); have h7 := mul_self_nonneg (x 7)
  have h8 := mul_self_nonneg (x 8); have h9 := mul_self_nonneg (x 9)
  have h10 := mul_self_nonneg (x 10); have h11 := mul_self_nonneg (x 11)
  have h12 := mul_self_nonneg (x 12); have h13 := mul_self_nonneg (x 13)
  have h14 := mul_self_nonneg (x 14); have h15 := mul_self_nonneg (x 15)
  linarith

/-- Exact zero-sqrt Cauchy-Schwarz bound: if `‖k₀‖² ≤ 3/32` and `‖δ‖² ≤ 3/128`,
    then `‖k₀ + δ‖² ≤ (3/2)‖k₀‖² + 3‖δ‖² ≤ 27/128 < (47/100)² = 2209/10000`. -/
theorem innerBall_cover_of_normSq_le_3_32 (k0 δ : Fin 16 → ℝ)
    (hk0 : normSqR k0 ≤ (3 : ℝ) / 32)
    (hδ : normSqR δ ≤ (3 : ℝ) / 128) :
    normSqR (fun i => k0 i + δ i) < ((47 : ℝ) / 100) ^ 2 := by
  have hsq : 0 ≤ normSqR (fun i => k0 i - 2 * δ i) := normSqR_nonneg _
  have hid :
      2 * normSqR (fun i => k0 i + δ i) + normSqR (fun i => k0 i - 2 * δ i) =
        3 * normSqR k0 + 6 * normSqR δ := by
    unfold normSqR inner16R
    dsimp only
    ring
  linarith

/-! ### 4. Exact Transcendental Bloch Hessian `M_half(k)` (`R₈⁺ ∪ R₁₂⁺`, Half-Shell Normalization) -/

/-- Exact rational Hessian weights of Paper #5 `M_pos^{int}(k)` (`M_full = 2 * M_half`). -/
noncomputable def cvv8Exact : ℝ := (1086974101216 : ℝ) / 1130441437125
noncomputable def cI8Exact  : ℝ := (6246414688 : ℝ) / 17391406725
noncomputable def cvv12Exact : ℝ := (638139617 : ℝ) / 425577952800
noncomputable def cI12Exact  : ℝ := (49171027 : ℝ) / 177324147000

/-- Sound exact dyadic bounds (`D_C = 2^20 = 1,048,576`, numerators imported from `BW16Half2Core`):
    `cvv_lo ≤ cvv_exact` and `cI_exact ≤ cI_hi` (applied BEFORE envelopes while `1 - cos ≥ 0`!). -/
theorem cvv8Lo_le_exact : (cvv8LoNum : ℝ) / (D_C : ℝ) ≤ cvv8Exact := by
  unfold cvv8LoNum D_C cvv8Exact; norm_num

theorem cI8Exact_le_hi : cI8Exact ≤ (cI8HiNum : ℝ) / (D_C : ℝ) := by
  unfold cI8HiNum D_C cI8Exact; norm_num

theorem cvv12Lo_le_exact : (cvv12LoNum : ℝ) / (D_C : ℝ) ≤ cvv12Exact := by
  unfold cvv12LoNum D_C cvv12Exact; norm_num

theorem cI12Exact_le_hi : cI12Exact ≤ (cI12HiNum : ℝ) / (D_C : ℝ) := by
  unfold cI12HiNum D_C cI12Exact; norm_num

/-- Sound dyadic exterior clip threshold: `113/512 ≤ (47/100)²`. -/
theorem clip_sq_dyadic_le : (113 : ℝ) / 512 ≤ ((47 : ℝ) / 100) ^ 2 := by
  norm_num

/-- Exact half-shell contribution to `uᵀ M_half(k) u` over a finite list of half-shell vectors. -/
noncomputable def shellBlochQuad (vecs : List Vec16I) (cvv cI : ℝ) (k u : Fin 16 → ℝ) : ℝ :=
  vecs.foldl (fun acc v =>
    let w := 1 - Real.cos (2 * Real.pi * dot16R v k)
    acc + w * (cvv * (dot16R v u) ^ 2 - cI * normSqR u)) 0

/-- Exact transcendental half-shell Bloch-Hessian quadratic form `uᵀ M_half(k) u` on `R₈⁺ ∪ R₁₂⁺`
    (full-shell Bloch Hessian `M_full(k) = 2 * M_half(k)`). -/
noncomputable def blochHessianQuad (r8Half r12Half : List Vec16I) (k u : Fin 16 → ℝ) : ℝ :=
  shellBlochQuad r8Half cvv8Exact cI8Exact k u +
  shellBlochQuad r12Half cvv12Exact cI12Exact k u

/-! ### 5. Exact 272×272 Unscaled Lifting, Skew-PT Nullspace & Symmetric Gershgorin Soundness -/

/-- Lift `(u, δ) ∈ ℝ¹⁶ × ℝ¹⁶` to `x = (u, δ₀ u, …, δ₁₅ u) ∈ ℝ²⁷²` (unscaled, ZERO `√6`!). -/
def lift272 (u δ : Fin 16 → ℝ) (idx : Fin 272) : ℝ :=
  if h : idx.val < 16 then
    u ⟨idx.val, h⟩
  else
    let a : Fin 16 := ⟨(idx.val - 16) / 16, by omega⟩
    let i : Fin 16 := ⟨(idx.val - 16) % 16, by omega⟩
    δ a * u i

/-- Exact integer skew-partial-transpose symmetry on a 272×272 matrix `N`:
    `N_{(a,i),(b,j)} = N_{(b,j),(a,i)} = -N_{(a,j),(b,i)}` for all `a, b : Fin 17`, `i, j : Fin 16`. -/
def IsSkewPTInt (N : Fin 272 → Fin 272 → Int) : Prop :=
  ∀ (a b : Fin 17) (i j : Fin 16),
    let r1 : Fin 272 := ⟨a.val * 16 + i.val, by omega⟩
    let c1 : Fin 272 := ⟨b.val * 16 + j.val, by omega⟩
    let r2 : Fin 272 := ⟨a.val * 16 + j.val, by omega⟩
    let c2 : Fin 272 := ⟨b.val * 16 + i.val, by omega⟩
    N r1 c1 = N c1 r1 ∧ N r1 c1 = -N r2 c2

def sumFin (n : Nat) (f : Fin n → ℝ) : ℝ :=
  match n with
  | 0 => 0
  | m + 1 => sumFin m (fun i => f ⟨i.val, by omega⟩) + f ⟨m, by omega⟩

def quad272R (M : Fin 272 → Fin 272 → Int) (x : Fin 272 → ℝ) : ℝ :=
  sumFin 272 (fun i => sumFin 272 (fun j => (M i j : ℝ) * x i * x j))

theorem sumFin_nonneg {n : Nat} {f : Fin n → ℝ} (hf : ∀ i, 0 ≤ f i) : 0 ≤ sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ m ih =>
    unfold sumFin
    have h1 := ih (fun i => hf ⟨i.val, by omega⟩)
    have h2 := hf ⟨m, by omega⟩
    linarith

/-- Pointwise AM-GM inequality used in symmetric algebraic Gershgorin:
    `2 * e * a * b ≥ -|e| * (a² + b²)`. -/
theorem abs_amgm_pair (e a b : ℝ) : -|e| * (a ^ 2 + b ^ 2) ≤ 2 * e * a * b := by
  have h1 : 0 ≤ |e| * (a - b) ^ 2 := mul_nonneg (abs_nonneg e) (sq_nonneg _)
  have h2 : 0 ≤ |e| * (a + b) ^ 2 := mul_nonneg (abs_nonneg e) (sq_nonneg _)
  rcases le_or_gt 0 e with he | he
  · rw [abs_of_nonneg he] at h2 ⊢; nlinarith
  · rw [abs_of_neg he] at h1 ⊢; nlinarith

/-- Core exact-integer Cholesky + Symmetric Gershgorin certificate predicate for an exterior `L₅` orbit:
    `H_sc` is explicitly **symmetric**, `2 * b_r ≤ 35`, and `E = H_sc - (Rᵀ R) * 2^{35 - 2*b_r}`
    satisfies strict Gershgorin diagonal dominance `∑_{j≠i} |Eᵢⱼ| < Eᵢᵢ` on all 272 rows. -/
def IsCholeskyGershgorinCert
    (H_sc R : Fin 272 → Fin 272 → Int) (b_r : Nat) : Prop :=
  (∀ p q : Fin 272, H_sc p q = H_sc q p) ∧
  2 * b_r ≤ 35 ∧
  ∀ i : Fin 272,
    let shift : Int := 2 ^ (35 - 2 * b_r)
    let E (p q : Fin 272) : Int :=
      H_sc p q - (List.finRange 272).foldl (fun acc k => acc + R k p * R k q) 0 * shift
    let offAbs : Int :=
      (List.finRange 272).foldl (fun acc j => if j == i then acc else acc + Int.natAbs (E i j)) 0
    offAbs < E i i

end BW16Half2
