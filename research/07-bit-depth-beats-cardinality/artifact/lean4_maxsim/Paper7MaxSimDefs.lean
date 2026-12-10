/-
  Paper7MaxSimDefs.lean
  =====================
  Self-contained definitions for Paper #7
  (`research/07-bit-depth-beats-cardinality/artifact/verify_stdlib.py` and
   `scratch/thm_t2a_mvee/THEOREM_T2A.md` incl. patched Theorem 4.2(3)):
    - E1 Thms. 1 & 2: Exact spherical-cap MaxSim upper bound, zero-sqrt predicate,
      and universal Euclidean-ball dominance
    - T2A Thms. 1, 1.3, 1.4, Prop. 1.1: Enclosing ellipsoid support bound, naive box
      trap, high-D Min-Trace (κ = D - r) dual & KKT optimality, oracle dominance
    - T2A Thm. 1.5: INT8 / FP16 quantized-frame re-enclosure
    - T2A Thm. 4.2 (patched): DC sound envelopes, Bhatia–Davis centered enclosure
      lower bound under explicit (H1)–(H3), single-max linear impossibility, and
      C2 multi-clause separation
    - T2A Thm. 2: Q = 4 coupon-collector pruning ceiling & DRAM roofline break-even
    - E2 Thms. 1, 4, 6: Spherical centroid norm-variance & shortfall, Popoviciu
      spectral coreset wall, and shifted L^p self-support monotone submodularity

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Matrix

/-! ### 1. Euclidean Geometry & Support Functions -/

/-- Standard Euclidean inner product on `Fin d → ℝ`. -/
def p7Dot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖u‖₂²`. -/
def p7NormSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  p7Dot u u

/-- Euclidean 2-norm `‖u‖₂`. -/
noncomputable def p7Norm {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  Real.sqrt (p7NormSq u)

/-- Finite support function `h_{conv(D)}(q) = max_{j ∈ S} ⟨q, D j⟩`. -/
noncomputable def supportFn {m d : ℕ} (S : Finset (Fin m)) (hS : S.Nonempty)
    (D : Fin m → Fin d → ℝ) (q : Fin d → ℝ) : ℝ :=
  S.sup' hS (fun j => p7Dot q (D j))

/-- Finite DC exclusion score `h_D(q⁺) - α h_D(q⁻)`. -/
noncomputable def dcScore {m d : ℕ} (S : Finset (Fin m)) (hS : S.Nonempty)
    (D : Fin m → Fin d → ℝ) (qPos qNeg : Fin d → ℝ) (α : ℝ) : ℝ :=
  supportFn S hS D qPos - α * supportFn S hS D qNeg

/-- Single-max linear difference `max_{j ∈ S} ⟨q⁺ - α q⁻, D j⟩`. -/
noncomputable def singleMaxLinearDiff {m d : ℕ} (S : Finset (Fin m)) (hS : S.Nonempty)
    (D : Fin m → Fin d → ℝ) (qPos qNeg : Fin d → ℝ) (α : ℝ) : ℝ :=
  supportFn S hS D (fun c => qPos c - α * qNeg c)

/-! ### 2. E1 Spherical-Cap Upper Bound -/

/-- Exact spherical-cap MaxSim upper bound `u_cap(s, α)` for `s = ⟨q, c⟩` and cap half-angle `α`. -/
noncomputable def sphericalCapUB (s α : ℝ) : ℝ :=
  if Real.cos α ≤ s then 1
  else s * Real.cos α + Real.sqrt (1 - s ^ 2) * Real.sin α

/-! ### 3. T2A Enclosing Ellipsoid, Min-Trace Dual & Oracle -/

/-- Orthonormality predicate for `r` basis vectors `U : Fin r → Fin d → ℝ`. -/
def IsOrthonormalFrame {r d : ℕ} (U : Fin r → Fin d → ℝ) : Prop :=
  ∀ a b : Fin r, p7Dot (U a) (U b) = if a = b then 1 else 0

/-- Orthogonal residual `v_⊥ = (d_j - μ) - ∑_a ⟨d_j - μ, u_a⟩ u_a`. -/
def residualPerp {r d : ℕ} (U : Fin r → Fin d → ℝ) (μ dj : Fin d → ℝ) : Fin d → ℝ :=
  fun c => (dj c - μ c) - ∑ a : Fin r, p7Dot (fun i => dj i - μ i) (U a) * U a c

/-- Ellipsoid support radius `√(∑_a λ_a² ⟨q, u_a⟩² + ρ_⊥² (1 - ∑_a ⟨q, u_a⟩²))`. -/
noncomputable def ellipsoidRadius {r d : ℕ} (U : Fin r → Fin d → ℝ)
    (lam : Fin r → ℝ) (rhoPerp : ℝ) (q : Fin d → ℝ) : ℝ :=
  Real.sqrt
    ((∑ a : Fin r, (lam a) ^ 2 * (p7Dot q (U a)) ^ 2) +
     rhoPerp ^ 2 * (1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2))

/-- Inlier squared Mahalanobis norm `φ_j = ∑_a (α_{ja}/λ_a)² + ‖v_{j⊥}‖² / ρ_⊥²`. -/
noncomputable def mahalanobisSq {r d : ℕ} (U : Fin r → Fin d → ℝ)
    (lam : Fin r → ℝ) (rhoPerp : ℝ) (μ dj : Fin d → ℝ) : ℝ :=
  (∑ a : Fin r, (p7Dot (fun i => dj i - μ i) (U a)) ^ 2 / (lam a) ^ 2) +
    p7NormSq (residualPerp U μ dj) / rhoPerp ^ 2

/-- Subspace-polytope oracle per-inlier bound (T2A Thm. 1.4). -/
noncomputable def oracleInlierBound {r d : ℕ} (U : Fin r → Fin d → ℝ)
    (μ dj q : Fin d → ℝ) : ℝ :=
  p7Dot q μ +
  (∑ a : Fin r, p7Dot q (U a) * p7Dot (fun i => dj i - μ i) (U a)) +
  p7Norm (residualPerp U μ dj) * Real.sqrt (1 - ∑ a : Fin r, (p7Dot q (U a)) ^ 2)

/-- Min-Trace concave dual objective `F(p) = ∑_k √(c_k ∑_j p_j P_{j,k})` (T2A Thm. 1.3). -/
noncomputable def minTraceDualF {m K : ℕ} (c : Fin K → ℝ) (P : Fin m → Fin K → ℝ)
    (p : Fin m → ℝ) : ℝ :=
  ∑ k : Fin K, Real.sqrt (c k * ∑ j : Fin m, p j * P j k)

/-- Closed-form Min-Trace primal recovery `s_k^*(p) = F(p) √((∑_j p_j P_{j,k}) / c_k)`. -/
noncomputable def minTracePrimalS {m K : ℕ} (c : Fin K → ℝ) (P : Fin m → Fin K → ℝ)
    (p : Fin m → ℝ) (k : Fin K) : ℝ :=
  minTraceDualF c P p * Real.sqrt ((∑ j : Fin m, p j * P j k) / c k)

/-! ### 4. T2A Patched Theorem 4.2(3): Sample Mean, Covariance & Bhatia–Davis Bound -/

/-- Uniform empirical mean of a nonempty inlier set `D_in : Fin m → Fin d → ℝ`. -/
noncomputable def sampleMeanVec {m d : ℕ} (D : Fin m → Fin d → ℝ) : Fin d → ℝ :=
  fun c => (∑ j : Fin m, D j c) / (m : ℝ)

/-- Uniform empirical covariance matrix `Σ_D = (1/m) ∑_j (d_j - μ)(d_j - μ)ᵀ`. -/
noncomputable def sampleCovMat {m d : ℕ} (D : Fin m → Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  let μ := sampleMeanVec D
  Matrix.of fun a b => (∑ j : Fin m, (D j a - μ a) * (D j b - μ b)) / (m : ℝ)

/-- Zero-extra-vector Bhatia–Davis inlier lower bound (with Lean's `x / 0 = 0` matching `0/0 := 0`). -/
noncomputable def bhatiaDavisInlierLB {r d : ℕ}
    (μ_bar : Fin d → ℝ) (U : Fin r → Fin d → ℝ) (sigSq : Fin r → ℝ)
    (AqNorm : ℝ) (q : Fin d → ℝ) : ℝ :=
  p7Dot q μ_bar +
    (∑ a : Fin r, sigSq a * (p7Dot q (U a)) ^ 2) / min (1 + p7Dot q μ_bar) AqNorm

/-! ### 5. E2 Theorem 6: Shifted L^p Self-Support Facility-Location Gain -/

/-- Facility-location gain `F(S) = ∑_i max_{s ∈ S} (C - L_{i,s})` (`0` when `S = ∅`). -/
noncomputable def shiftedGain {n : ℕ} (C : ℝ) (L : Fin n → Fin n → ℝ) (S : Finset (Fin n)) : ℝ :=
  if h : S.Nonempty then ∑ i : Fin n, S.sup' h (fun s => C - L i s) else 0
