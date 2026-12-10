/-
  Paper6AlgDefs.lean
  ==================
  Self-contained definitions for Paper #6 (`research/06-barnes-wall-tower-and-64d-zador-wall/main.tex`
  and `scratch/thm_4b_64d_wall/PROOF_THEOREM_4B.md`):
    - Exact Clifford Cl_{3,0} symmetric anticommuting 4×4 matrices A₁, A₂, A₃,
      block strain matrices S_q (q ∈ Fin 16), closed-form matrix exponential
      A_q(ε) = cosh(ε) I₄ + sinh(ε) S_q, unimodularity det(A_q(ε)) = 1,
      and L ↔ R swap antisymmetry S_{q+8} = -S_q + antithetic unbiasedness
    - Exact Eisenstein ring ℤ[ω] Frobenius–Schur carry-closure laws
      (ℤ[ω]/2 ≅ 𝔽₄ and ℤ[ω]/θ³ skipping Level 1), zero-Schur coprime CRT
      intersection, and exact rational Serre–Oesterlé genus certificate
    - Exact Barnes–Wall trace-zero strain curvature identity, Δ₆ Hadamard isometry,
      and sound one-sided variational NSM upper-bound principle

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Matrix

/-! ### 1. Exact Clifford Cl_{3,0} Generators, 16-Block Strain S_q, and Closed-Form Exponential -/

/-- `A₁ = I₂ ⊗ Z = diag(1, -1, 1, -1)`. -/
def cliffA1 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![1, 0, 0, 0;
     0, -1, 0, 0;
     0, 0, 1, 0;
     0, 0, 0, -1]

/-- `A₂ = I₂ ⊗ X`. -/
def cliffA2 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![0, 1, 0, 0;
     1, 0, 0, 0;
     0, 0, 0, 1;
     0, 0, 1, 0]

/-- `A₃ = Y ⊗ Y` (real symmetric!). -/
def cliffA3 : Matrix (Fin 4) (Fin 4) ℝ :=
  !![0, 0, 0, -1;
     0, 0, 1, 0;
     0, 1, 0, 0;
     -1, 0, 0, 0]

/-- Extract bit `k` of block index `q ∈ Fin 16`. -/
def blockBit (q : Fin 16) (k : ℕ) : Bool :=
  (q.val >>> k) % 2 == 1

/-- Map boolean parity bit to `{+1, -1} ⊂ ℝ`. -/
def paritySign (b : Bool) : ℝ :=
  if b then -1 else 1

/-- Clifford block sign `c₁(q) = (-1)^{(q₀ ∧ q₁) ⊕ q₂ ⊕ q₃}`. -/
def cliffC1 (q : Fin 16) : ℝ :=
  paritySign (xor (xor (blockBit q 0 && blockBit q 1) (blockBit q 2)) (blockBit q 3))

/-- Clifford block sign `c₂(q) = (-1)^{(q₀ ∧ q₂) ⊕ q₁ ⊕ q₃}`. -/
def cliffC2 (q : Fin 16) : ℝ :=
  paritySign (xor (xor (blockBit q 0 && blockBit q 2) (blockBit q 1)) (blockBit q 3))

/-- Clifford block sign `c₃(q) = (-1)^{(q₁ ∧ q₂) ⊕ q₀ ⊕ q₃}`. -/
def cliffC3 (q : Fin 16) : ℝ :=
  paritySign (xor (xor (blockBit q 1 && blockBit q 2) (blockBit q 0)) (blockBit q 3))

/-- Exact `4 × 4` block strain generator `S_q = (c₁ A₁ + c₂ A₂ + c₃ A₃) / √3`. -/
noncomputable def cliffSq (q : Fin 16) : Matrix (Fin 4) (Fin 4) ℝ :=
  (Real.sqrt 3)⁻¹ • (cliffC1 q • cliffA1 + cliffC2 q • cliffA2 + cliffC3 q • cliffA3)

/-- Closed-form matrix exponential `A_q(ε) = cosh(ε) I₄ + sinh(ε) S_q`. -/
noncomputable def cliffAq (q : Fin 16) (ε : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  Real.cosh ε • (1 : Matrix (Fin 4) (Fin 4) ℝ) + Real.sinh ε • cliffSq q

/-- Squared closed-form strain metric `M_q(ε) = cosh(2ε) I₄ + sinh(2ε) S_q`. -/
noncomputable def cliffMq (q : Fin 16) (ε : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  Real.cosh (2 * ε) • (1 : Matrix (Fin 4) (Fin 4) ℝ) + Real.sinh (2 * ε) • cliffSq q

/-- `L ↔ R` half-swap on the 16 blocks: `q ↦ (q + 8) mod 16` (toggles bit `q₃`). -/
def swapBlock16 (q : Fin 16) : Fin 16 :=
  ⟨(q.val + 8) % 16, Nat.mod_lt _ (by omega)⟩

/-- Frobenius norm squared `‖M‖_F² = ∑_{i,j} M_{ij}²` for `4 × 4` matrices. -/
def frobSq4 (M : Matrix (Fin 4) (Fin 4) ℝ) : ℝ :=
  ∑ i : Fin 4, ∑ j : Fin 4, (M i j) ^ 2

/-- Standard Euclidean inner product on `Fin d → ℝ`. -/
def p6Dot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Standard squared Euclidean norm on `Fin d → ℝ`. -/
def p6NormSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  p6Dot u u

/-- Empirical mean of a finite sample vector `X : Fin N → ℝ`. -/
noncomputable def empMean {N : ℕ} (X : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, X i) / (N : ℝ)

/-- Empirical covariance of two finite sample vectors `X, Y : Fin N → ℝ`. -/
noncomputable def empCov {N : ℕ} (X Y : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, (X i - empMean X) * (Y i - empMean Y)) / (N : ℝ)

/-- Empirical variance of a finite sample vector `X : Fin N → ℝ`. -/
noncomputable def empVar {N : ℕ} (X : Fin N → ℝ) : ℝ :=
  empCov X X

/-! ### 2. Exact Eisenstein Ring `ℤ[ω]` & Carry-Closure Maps -/

/-- Exact Eisenstein integer `a + b ω` (`ω² + ω + 1 = 0`). -/
structure Eis where
  a : ℤ
  b : ℤ
  deriving DecidableEq

/-- Addition in `ℤ[ω]`. -/
def Eis.add (x y : Eis) : Eis := ⟨x.a + y.a, x.b + y.b⟩

/-- Negation in `ℤ[ω]`. -/
def Eis.neg (x : Eis) : Eis := ⟨-x.a, -x.b⟩

/-- Subtraction in `ℤ[ω]`. -/
def Eis.sub (x y : Eis) : Eis := ⟨x.a - y.a, x.b - y.b⟩

/-- Multiplication in `ℤ[ω]` using `ω² = -1 - ω`. -/
def Eis.mul (x y : Eis) : Eis :=
  ⟨x.a * y.a - x.b * y.b, x.a * y.b + x.b * y.a - x.b * y.b⟩

/-- Integer scalar multiplication `k • (a + b ω)`. -/
def Eis.smulZ (k : ℤ) (x : Eis) : Eis := ⟨k * x.a, k * x.b⟩

/-- Eisenstein algebraic norm `N(a + b ω) = a² - ab + b²`. -/
def Eis.norm (x : Eis) : ℤ := x.a ^ 2 - x.a * x.b + x.b ^ 2

/-- Zero element `0 ∈ ℤ[ω]`. -/
def Eis.zero : Eis := ⟨0, 0⟩

/-- Prime ramified element `θ = 1 + 2ω = √(-3) ∈ ℤ[ω]`. -/
def Eis.theta : Eis := ⟨1, 2⟩

/-- Pointwise addition on `Fin n → Eis`. -/
def eisVecAdd {n : ℕ} (u v : Fin n → Eis) : Fin n → Eis :=
  fun i => Eis.add (u i) (v i)

/-- Pointwise integer scaling on `Fin n → Eis`. -/
def eisVecSmulZ {n : ℕ} (k : ℤ) (u : Fin n → Eis) : Fin n → Eis :=
  fun i => Eis.smulZ k (u i)

/-- `𝔽₄` addition on `Fin 4` (`0=0, 1=1, 2=ω, 3=ω²`, bitwise XOR). -/
def f4Add (x y : Fin 4) : Fin 4 :=
  ⟨Nat.xor x.val y.val % 4, Nat.mod_lt _ (by omega)⟩

/-- `𝔽₄` multiplication on `Fin 4` (`0=0, 1=1, 2=ω, 3=ω²`, `ω² = 1 + ω`). -/
def f4Mul (x y : Fin 4) : Fin 4 :=
  match x.val, y.val with
  | 0, _ => ⟨0, by omega⟩
  | _, 0 => ⟨0, by omega⟩
  | 1, b => ⟨b % 4, Nat.mod_lt _ (by omega)⟩
  | a, 1 => ⟨a % 4, Nat.mod_lt _ (by omega)⟩
  | 2, 2 => ⟨3, by omega⟩
  | 2, 3 => ⟨1, by omega⟩
  | 3, 2 => ⟨1, by omega⟩
  | 3, 3 => ⟨2, by omega⟩
  | _, _ => ⟨0, by omega⟩

/-- Canonical lift `φ : 𝔽₄ → {0, 1, ω, -1 - ω} ⊂ ℤ[ω]`. -/
def phiF4 (x : Fin 4) : Eis :=
  match x.val with
  | 0 => ⟨0, 0⟩
  | 1 => ⟨1, 0⟩
  | 2 => ⟨0, 1⟩
  | _ => ⟨-1, -1⟩

/-- Balanced ternary lift `ψ : 𝔽₃ → {0, 1, -1} ⊂ ℤ[ω]`. -/
def psiF3 (x : Fin 3) : Eis :=
  match x.val with
  | 0 => ⟨0, 0⟩
  | 1 => ⟨1, 0⟩
  | _ => ⟨-1, 0⟩

/-- Additive `𝔽₃` sum on `Fin 3`. -/
def f3Add (x y : Fin 3) : Fin 3 :=
  ⟨(x.val + y.val) % 3, Nat.mod_lt _ (by omega)⟩

/-- Multiplicative `𝔽₃` product on `Fin 3`. -/
def f3Mul (x y : Fin 3) : Fin 3 :=
  ⟨(x.val * y.val) % 3, Nat.mod_lt _ (by omega)⟩

/-! ### 3. Barnes–Wall Strain Curvature, Δ₆ Isometry & Variational NSM Upper Bound -/

/-- Exact isotropic Barnes–Wall strain curvature `c(L)` (Paper #6 Thm. 1). -/
noncomputable def bwStrainCurvature (n : ℕ) (rhoBarSq G : ℝ) : ℝ :=
  (2 * ((n : ℝ) + 1) / ((n : ℝ) * ((n : ℝ) - 1))) *
    ((2 * (n : ℝ) / (((n : ℝ) + 1) * ((n : ℝ) + 2))) * rhoBarSq - G)

/-- Critical pyramid-weighted facet inradius threshold `ρ_crit²(L)`. -/
noncomputable def bwRhoCritSq (n : ℕ) (G : ℝ) : ℝ :=
  (((n : ℝ) + 1) * ((n : ℝ) + 2) / (2 * (n : ℝ))) * G

/-- `2 × 2` unnormalized Hadamard block `[[1, 1], [1, -1]]`. -/
def hadamard2 : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, 1; 1, -1]

/-- `64 × 64` block-diagonal `I₃₂ ⊗ H₂` similarity matrix mapping `Λ₆` onto `Δ₆`. -/
def delta6Phi : Matrix (Fin 32 × Fin 2) (Fin 32 × Fin 2) ℝ :=
  Matrix.of fun p q => if p.1 = q.1 then hadamard2 p.2 q.2 else 0

/-- Quadratic form `vᵀ G₀ v` on `Fin d → ℝ`. -/
def p6QuadForm {d : ℕ} (G₀ : Matrix (Fin d) (Fin d) ℝ) (v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, ∑ b : Fin d, v a * G₀ a b * v b
