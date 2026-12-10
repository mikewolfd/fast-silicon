/-
  Thm4D1Defs.lean
  ===============
  Shared pure-mathematical definitions for Deliverable 2 (`4D-1`):
    - Paper #2 Theorem 1 (Sason–Verdú Fisher–Rao chord bound)
    - Paper #2 Lemma 1 & Theorem 2 (Discrete-routing MoE 3 dB/bit scaling law)
    - Paper #2 Theorem 3 & Lemma 2 (CoT backtracking phase transition & Rényi-2 trace)
    - Paper #3 Theorem 1 (Rank-1 multiplicative cone blow-up identity & NSR invariance)
    - Paper #3 Theorem 5 (Exact block-g Hadamard gate commutator identity & contraction)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Matrix

/-! ### 1. Probability Distributions, KL Divergence, Hellinger Distance, and Softmax -/

/-- A finite probability distribution on `Fin V`. -/
def IsProbDist {V : ℕ} (p : Fin V → ℝ) : Prop :=
  (∀ y : Fin V, 0 ≤ p y) ∧ (∑ y : Fin V, p y = 1)

/-- Kullback–Leibler divergence `D_KL(p ‖ q) = ∑ y, p y * log (p y / q y)`
(with the standard `0 * log 0 = 0` convention automatically satisfied by `Real.log 0 = 0`). -/
noncomputable def klDiv {V : ℕ} (p q : Fin V → ℝ) : ℝ :=
  ∑ y : Fin V, p y * Real.log (p y / q y)

/-- Squared Hellinger distance `H^2(p, q) = ∑ y, (√(p y) - √(q y))^2`. -/
noncomputable def hellingerSq {V : ℕ} (p q : Fin V → ℝ) : ℝ :=
  ∑ y : Fin V, (Real.sqrt (p y) - Real.sqrt (q y)) ^ 2

/-- Log-sum-exp partition function `ψ(z) = log (∑ y, exp (z y))`. -/
noncomputable def logSumExp {V : ℕ} (z : Fin V → ℝ) : ℝ :=
  Real.log (∑ y : Fin V, Real.exp (z y))

/-- Softmax probability distribution `p(z)_y = exp (z y) / ∑ y', exp (z y')`. -/
noncomputable def softmax {V : ℕ} (z : Fin V → ℝ) (y : Fin V) : ℝ :=
  Real.exp (z y) / ∑ y' : Fin V, Real.exp (z y')

/-- Oscillation semi-norm `osc(v) = max_y v_y - min_y v_y` on a nonempty finite vocabulary. -/
noncomputable def osc {V : ℕ} [NeZero V] (v : Fin V → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty v - Finset.univ.inf' Finset.univ_nonempty v

/-- Sharp Sason–Verdú Hellinger–KL constant:
`c_H(0) = 1`, `c_H(t) = (e^t (t - 1) + 1) / (2 (e^(t/2) - 1)^2)` for `t ≠ 0`. -/
noncomputable def cH (t : ℝ) : ℝ :=
  if t = 0 then 1
  else (Real.exp t * (t - 1) + 1) / (2 * (Real.exp (t / 2) - 1) ^ 2)

/-- Squared Fisher–Rao velocity along a logit curve `z` with velocity `dz`,
averaged over a finite context distribution `w`:
`v_F(t)^2 = ∑ x, w_x * Var_{p(z(x,t))}(dz(x,t))`. -/
noncomputable def fisherSpeedSq {X V : ℕ}
    (w : Fin X → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) (t : ℝ) : ℝ :=
  ∑ x : Fin X, w x *
    (∑ y : Fin V, softmax (z x t) y *
      (dz x t y - ∑ y' : Fin V, softmax (z x t) y' * dz x t y') ^ 2)

/-- Fisher–Rao speed `v_F(t) = √(v_F(t)^2)`. -/
noncomputable def fisherSpeed {X V : ℕ}
    (w : Fin X → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) (t : ℝ) : ℝ :=
  Real.sqrt (fisherSpeedSq w z dz t)

/-- Fisher–Rao path length `L_F = ∫_0^1 v_F(t) dt`. -/
noncomputable def chordLength {X V : ℕ}
    (w : Fin X → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..1, fisherSpeed w z dz t

/-- Fisher–Rao chord energy `E_F = (1 / 2) ∫_0^1 v_F(t)^2 dt`. -/
noncomputable def chordEnergy {X V : ℕ}
    (w : Fin X → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∫ t in (0 : ℝ)..1, fisherSpeedSq w z dz t

/-- Admissibility predicate for a `C^1` logit path connecting `z₀` to `z₁` on `[0, 1]`. -/
def IsC1LogitPath {X V : ℕ}
    (z₀ z₁ : Fin X → Fin V → ℝ) (z dz : Fin X → ℝ → Fin V → ℝ) : Prop :=
  (∀ x y, z x 0 y = z₀ x y) ∧
  (∀ x y, z x 1 y = z₁ x y) ∧
  (∀ x y t, t ∈ Set.uIcc (0 : ℝ) 1 → HasDerivAt (fun s => z x s y) (dz x t y) t) ∧
  (∀ x y, ContinuousOn (fun s => dz x s y) (Set.uIcc (0 : ℝ) 1))

/-- Fisher–Rao geodesic distance between `z₀` and `z₁` as the infimum of `chordLength`
over all `C^1` logit paths connecting `z₀` to `z₁`. -/
noncomputable def geodesicDist {X V : ℕ}
    (w : Fin X → ℝ) (z₀ z₁ : Fin X → Fin V → ℝ) : ℝ :=
  sInf { L : ℝ | ∃ z dz, IsC1LogitPath z₀ z₁ z dz ∧ L = chordLength w z dz }

/-! ### 2. CoT Backtracking Phase Transition and Rényi-2 Trace -/

/-- Critical forking error probability `q_crit(p_det) = 1 - 1 / (2 p_det)`. -/
noncomputable def qCrit (p_det : ℝ) : ℝ :=
  1 - 1 / (2 * p_det)

/-- Effective backtracking probability `p_b = (1 - q_F) p_det`. -/
def backtrackProb (q_F p_det : ℝ) : ℝ :=
  (1 - q_F) * p_det

/-- Closed-form expected CoT token inflation ratio in the subcritical regime `q_F < q_crit`:
`M = 1 + q_F / ((1 - q_F) (2 (1 - q_F) p_det - 1))`. -/
noncomputable def cotInflation (q_F p_det : ℝ) : ℝ :=
  1 + q_F / ((1 - q_F) * (2 * (1 - q_F) * p_det - 1))

/-- Rényi-2 Fisher trace `Tr(H_z(p)) = 1 - ∑ y, p_y^2 = 1 - exp(-H_2(p))`. -/
def renyi2Trace {V : ℕ} (p : Fin V → ℝ) : ℝ :=
  1 - ∑ y : Fin V, (p y) ^ 2

/-! ### 3. Euclidean Inner Products and Rank-1 Multiplicative Cone Geometry -/

/-- Standard Euclidean inner product on `Fin d → ℝ`. -/
def dotProd {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖v‖_2^2 = ⟨v, v⟩`. -/
def normSq {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  dotProd v v

/-- Multiplicative cone key `k = r (κ μ_hat + u) / √(κ^2 + 1)`. -/
noncomputable def coneKey {d : ℕ} (κ r : ℝ) (μ_hat u : Fin d → ℝ) : Fin d → ℝ :=
  fun i => (r / Real.sqrt (κ ^ 2 + 1)) * (κ * μ_hat i + u i)

/-- Mean cone vector `μ = r_bar (κ / √(κ^2 + 1)) μ_hat`. -/
noncomputable def coneMean {d : ℕ} (κ r_bar : ℝ) (μ_hat : Fin d → ℝ) : Fin d → ℝ :=
  fun i => (r_bar * κ / Real.sqrt (κ ^ 2 + 1)) * μ_hat i

/-- Additively centered cone key `k_tilde = k - μ`. -/
noncomputable def coneCentered {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ) : Fin d → ℝ :=
  fun i => coneKey κ r μ_hat u i - coneMean κ r_bar μ_hat i

/-- Rank-1 deflated residual `k_perp = k_tilde - ⟨k_tilde, μ_hat⟩ μ_hat`. -/
noncomputable def conePerp {d : ℕ} (κ r r_bar : ℝ) (μ_hat u : Fin d → ℝ) : Fin d → ℝ :=
  fun i => coneCentered κ r r_bar μ_hat u i -
    dotProd (coneCentered κ r r_bar μ_hat u) μ_hat * μ_hat i

/-! ### 4. Constructive Sylvester Hadamard, Block-g Hadamard, and Frobenius Norm -/

/-- Squared Frobenius norm `‖A‖_F^2 = ∑ i, ∑ j, A_{ij}^2`. -/
def frobeniusNormSq {ι : Type*} [Fintype ι] (A : Matrix ι ι ℝ) : ℝ :=
  ∑ i : ι, ∑ j : ι, (A i j) ^ 2

/-- Unnormalized Sylvester Walsh–Hadamard matrix `W_{2^s} ∈ {-1, +1}^{2^s × 2^s}`
defined inductively by `W_1 = [1]` and `W_{2^(s+1)} = [[W_{2^s}, W_{2^s}], [W_{2^s}, -W_{2^s}]]`. -/
def sylvesterUnnorm : (s : ℕ) → Matrix (Fin (2 ^ s)) (Fin (2 ^ s)) ℝ
  | 0 => fun _ _ => 1
  | s + 1 => fun i j =>
    let hi := i.val / (2 ^ s)
    let li : Fin (2 ^ s) := ⟨i.val % (2 ^ s), Nat.mod_lt _ (Nat.two_pow_pos s)⟩
    let hj := j.val / (2 ^ s)
    let lj : Fin (2 ^ s) := ⟨j.val % (2 ^ s), Nat.mod_lt _ (Nat.two_pow_pos s)⟩
    (if hi = 1 ∧ hj = 1 then (-1 : ℝ) else 1) * sylvesterUnnorm s li lj

/-- Orthonormal Sylvester Walsh–Hadamard matrix `H_{2^s} = 2^(-s/2) W_{2^s}`. -/
noncomputable def sylvesterHadamard (s : ℕ) : Matrix (Fin (2 ^ s)) (Fin (2 ^ s)) ℝ :=
  fun i j => sylvesterUnnorm s i j / Real.sqrt ((2 ^ s : ℕ) : ℝ)

/-- Block-`g` randomized Hadamard matrix `H = diag(H_g D_1, …, H_g D_B)` acting on
`Fin B × Fin g`, where `D_r = diag(ξ_r)`. -/
def blockHadamard {B g : ℕ}
    (H_g : Matrix (Fin g) (Fin g) ℝ) (ξ : Fin B → Fin g → ℝ) :
    Matrix (Fin B × Fin g) (Fin B × Fin g) ℝ :=
  fun ⟨r₁, i⟩ ⟨r₂, j⟩ => if r₁ = r₂ then H_g i j * ξ r₁ j else 0

/-- Blockwise mean `σ_bar_r = (1 / g) ∑_{i ∈ Fin g} σ(r, i)`. -/
noncomputable def blockMean {B g : ℕ} (σ : Fin B × Fin g → ℝ) (r : Fin B) : ℝ :=
  (∑ i : Fin g, σ (r, i)) / (g : ℝ)
