/-
  Paper3CompleteDefs.lean
  =======================
  Self-contained definitions for Paper #3 (`research/03-keys-arent-spheres/main.tex`),
  completing all remaining core theorems alongside `Thm4D1Proofs` (Thms. 1 & 5(c)):
    - Prop. 1 & Lemma 1: GW correlated collision exponent, central binomial bound,
      multiplicative-cone chord angle, and norm-blindness reversal
    - Cor. 1: Query-weighted optimal rank-1 deflation axis objective J(e)
    - Thm. 2: Forster k-subset Gram spectrum, Gale cyclic polytope separation,
      R^4 moment-curve divided-difference margin collapse, and Mills ratio differential bound
    - Thm. 3: Cross-plane Σ^{-1} whitening block inverse & Gauss–Markov SNR optimality
    - Thm. 4: Zero-trig partial-RoPE perturbation bounds, residual energy ratios,
      and subspace-projected variance cancellation
    - Thm. 5(a)–(b): Sharp softmax TV perturbation ≤ tanh(osc/4), non-compounding
      quantized-KV + SketchKVCache error bound, and group-g affine quantization bound
    - Prop. 2(b): Wall B finite-bit spherical cap covering-radius floor

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Data.Nat.Choose.Central
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Matrix

/-! ### 1. Euclidean Vectors, Probabilities, Softmax, and TV Distance -/

/-- Standard Euclidean inner product on `Fin d → ℝ`. -/
def p3Dot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖u‖₂²` on `Fin d → ℝ`. -/
def p3NormSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  p3Dot u u

/-- Euclidean 2-norm `‖u‖₂` on `Fin d → ℝ`. -/
noncomputable def p3Norm {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  Real.sqrt (p3NormSq u)

/-- Finite probability distribution predicate on `Fin V`. -/
def p3IsProbDist {V : ℕ} (p : Fin V → ℝ) : Prop :=
  (∀ y : Fin V, 0 ≤ p y) ∧ (∑ y : Fin V, p y = 1)

/-- Softmax probability distribution on `Fin V`. -/
noncomputable def p3Softmax {V : ℕ} (z : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.exp (z y) / ∑ y' : Fin V, Real.exp (z y')

/-- Oscillation semi-norm `max_y v_y - min_y v_y` on a nonempty finite set. -/
noncomputable def p3Osc {V : ℕ} [NeZero V] (v : Fin V → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty v - Finset.univ.inf' Finset.univ_nonempty v

/-- Total variation distance `(1/2) ∑ |p_y - q_y|` on `Fin V`. -/
noncomputable def p3TVDist {V : ℕ} (p q : Fin V → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ y : Fin V, |p y - q y|

/-! ### 2. Prop. 1 & Lemma 1: Goemans–Williamson Trinary Collision Law -/

/-- GW positive-step probability `p_+ = (φ + Δθ) / (2π)`. -/
noncomputable def gwPPlus (φ Δθ : ℝ) : ℝ :=
  (φ + Δθ) / (2 * Real.pi)

/-- GW negative-step probability `p_- = (φ - Δθ) / (2π)`. -/
noncomputable def gwPMinus (φ Δθ : ℝ) : ℝ :=
  (φ - Δθ) / (2 * Real.pi)

/-- GW tie probability `p_0 = 1 - φ / π`. -/
noncomputable def gwPZero (φ : ℝ) : ℝ :=
  1 - φ / Real.pi

/-- GW Chernoff exponent `E_GW = (√p_+ - √p_-)^2`. -/
noncomputable def gwExponent (φ Δθ : ℝ) : ℝ :=
  (Real.sqrt (gwPPlus φ Δθ) - Real.sqrt (gwPMinus φ Δθ)) ^ 2

/-- GW Chernoff base `Z = 1 - E_GW`. -/
noncomputable def gwZ (φ Δθ : ℝ) : ℝ :=
  1 - gwExponent φ Δθ

/-- Unit vector on the multiplicative cone: `(κ μ_hat + u) / √(κ² + 1)`. -/
noncomputable def coneUnit {d : ℕ} (κ : ℝ) (μ_hat u : Fin d → ℝ) : Fin d → ℝ :=
  fun i => (κ * μ_hat i + u i) / Real.sqrt (κ ^ 2 + 1)

/-! ### 3. Cor. 1: Query-Weighted Rank-1 Deflation Objective -/

/-- Weighted empirical second-moment matrix `∑_j w_j x_j x_jᵀ`. -/
def secondMomentMat {N d : ℕ} (w : Fin N → ℝ) (xs : Fin N → Fin d → ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun a b => ∑ j : Fin N, w j * xs j a * xs j b

/-- Quadratic form `vᵀ M v`. -/
def quadForm {d : ℕ} (M : Matrix (Fin d) (Fin d) ℝ) (v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, ∑ b : Fin d, v a * M a b * v b

/-- Query-weighted rank-1 deflation MSE proxy `J(e) = (Tr(Σ_Q) - eᵀ Σ_Q e)(Tr(Σ_K) - eᵀ Σ_K e)`. -/
def queryWeightedObj {d : ℕ} (SigQ SigK : Matrix (Fin d) (Fin d) ℝ) (e : Fin d → ℝ) : ℝ :=
  (Matrix.trace SigQ - quadForm SigQ e) * (Matrix.trace SigK - quadForm SigK e)

/-- Component of `v` orthogonal to unit axis `e`: `v - ⟨v, e⟩ e`. -/
def perpComponent {d : ℕ} (v e : Fin d → ℝ) : Fin d → ℝ :=
  fun c => v c - p3Dot v e * e c

/-! ### 4. Thm. 2: Forster Gram Matrix, Gale Polytope, and R^4 Divided Differences -/

/-- Exact Gram matrix `Aᵀ A` for the all-`k`-subsets sign matrix `A = 2 R_{C(N,k)} - J`. -/
noncomputable def forsterKSubsetGram (N : ℕ) (k M : ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  Matrix.of fun i j =>
    if i = j then M
    else M * (((N : ℝ) - 2 * k) ^ 2 - (N : ℝ)) / ((N : ℝ) * ((N : ℝ) - 1))

/-- Gale cyclic-polytope separating polynomial `P_S(x) = -∏_{j ∈ S} (x - t_j)^2`. -/
def galePoly {N : ℕ} (t : Fin N → ℝ) (S : Finset (Fin N)) (x : ℝ) : ℝ :=
  -(∏ j ∈ S, (x - t j) ^ 2)

/-- Degree-4 moment-curve linear score `Q(t) = c₀ + c₁ t + c₂ t² + c₃ t³ + (1/2) u₄ t⁴`. -/
noncomputable def quarticPoly (c0 c1 c2 c3 u4 t : ℝ) : ℝ :=
  c0 + c1 * t + c2 * t ^ 2 + c3 * t ^ 3 + (1 / 2 : ℝ) * u4 * t ^ 4

/-- Explicit Lagrange 5-point 4th divided difference `∑_{r=1}^5 f(s_r) / ∏_{m ≠ r} (s_r - s_m)`. -/
noncomputable def divDiff4 (f : ℝ → ℝ) (s1 s2 s3 s4 s5 : ℝ) : ℝ :=
  f s1 / ((s1 - s2) * (s1 - s3) * (s1 - s4) * (s1 - s5)) +
  f s2 / ((s2 - s1) * (s2 - s3) * (s2 - s4) * (s2 - s5)) +
  f s3 / ((s3 - s1) * (s3 - s2) * (s3 - s4) * (s3 - s5)) +
  f s4 / ((s4 - s1) * (s4 - s2) * (s4 - s3) * (s4 - s5)) +
  f s5 / ((s5 - s1) * (s5 - s2) * (s5 - s3) * (s5 - s4))

/-! ### 5. Thm. 3: Cross-Plane Σ^{-1} Whitening Block & Gauss–Markov -/

/-- 2×2 cross-plane covariance block `[[1, ρ], [ρ, 1]]`. -/
def sigma2Block (ρ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, ρ; ρ, 1]

/-- Exact analytical inverse `(1 - ρ²)^{-1} [[1, -ρ], [-ρ, 1]]`. -/
noncomputable def sigma2BlockInv (ρ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  (1 - ρ ^ 2)⁻¹ • !![1, -ρ; -ρ, 1]

/-- Gauss–Markov whitened query weight vector `w^wh = Σ⁻¹ Φᵀ (Φ Σ⁻¹ Φᵀ)⁻¹ b`. -/
def whitenedWeight {k n : ℕ}
    (SigInv : Matrix (Fin n) (Fin n) ℝ)
    (Φ : Matrix (Fin k) (Fin n) ℝ)
    (Ginv : Matrix (Fin k) (Fin k) ℝ)
    (b : Fin k → ℝ) : Fin n → ℝ :=
  (SigInv * Φᵀ * Ginv).mulVec b

/-! ### 6. Thm. 4: Zero-Trig Partial-RoPE & Subspace-Projected Variance -/

/-- Orthogonal split concatenation `(x_r, x_n) ∈ ℝ^{d_r} ⊕ ℝ^{d_n}` indexed by `Fin d_r ⊕ Fin d_n`. -/
def splitDot {dr dn : ℕ} (x y : Fin dr ⊕ Fin dn → ℝ) : ℝ :=
  (∑ i : Fin dr, x (Sum.inl i) * y (Sum.inl i)) +
  (∑ j : Fin dn, x (Sum.inr j) * y (Sum.inr j))

/-- Squared Euclidean norm on the orthogonal split `Fin dr ⊕ Fin dn → ℝ`. -/
def splitNormSq {dr dn : ℕ} (x : Fin dr ⊕ Fin dn → ℝ) : ℝ :=
  splitDot x x

/-- Subspace-projected deflation variance coefficient `A_{m,n}`. -/
noncomputable def subspaceVarA (m n κ0 : ℝ) : ℝ :=
  (n / m) * (κ0 / (n - 1)) + n * (n - m) / (m * (n - 1) * (n + 2))

/-- Subspace-projected deflation variance coefficient `B_{m,n}`. -/
noncomputable def subspaceVarB (m n : ℝ) : ℝ :=
  2 * (n - m) / (m * (n + 2))

/-! ### 7. Thm. 5(a)–(b): Quantized-KV Composition & Group-g Quantization -/

/-- Weighted vector sum `∑_i p_i v_i`. -/
def weightedVecSum {ι : Type*} [Fintype ι] {d : ℕ}
    (p : ι → ℝ) (V : ι → Fin d → ℝ) : Fin d → ℝ :=
  fun c => ∑ i : ι, p i * V i c

/-- Euclidean diameter `max_{i,j ∈ S} ‖v_i - v_j‖₂` over a nonempty subset `S`. -/
noncomputable def vecDiamOn {L d : ℕ} (S : Finset (Fin L)) (hS : S.Nonempty)
    (V : Fin L → Fin d → ℝ) : ℝ :=
  (S ×ˢ S).sup' (hS.product hS) (fun pq => p3Norm (fun c => V pq.1 c - V pq.2 c))

/-- Conditional softmax distribution restricted to a nonempty subset `S ⊆ Fin L`. -/
noncomputable def restrictedSoftmax {L : ℕ} (S : Finset (Fin L)) (z : Fin L → ℝ) (j : Fin L) : ℝ :=
  if j ∈ S then Real.exp (z j) / ∑ i ∈ S, Real.exp (z i) else 0

/-- Tail attention mass omitted outside `S`: `∑_{j ∉ S} p_j`. -/
noncomputable def tailMass {L : ℕ} (S : Finset (Fin L)) (z : Fin L → ℝ) : ℝ :=
  ∑ j ∈ Sᶜ, p3Softmax z j

/-- Oscillation of `Δz` on a nonempty subset `S ⊆ Fin L`. -/
noncomputable def oscOn {L : ℕ} (S : Finset (Fin L)) (hS : S.Nonempty) (Δz : Fin L → ℝ) : ℝ :=
  S.sup' hS Δz - S.inf' hS Δz

/-- Exact TV distance restricted to subset `S`. -/
noncomputable def tvDistOn {L : ℕ} (S : Finset (Fin L)) (p q : Fin L → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ j ∈ S, |p j - q j|
