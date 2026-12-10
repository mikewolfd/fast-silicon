/-
  Paper4BarriersDefs.lean
  =======================
  Self-contained definitions for Paper #4 32D Algebraic Barriers
  (`scratch/thm_4a_32d_zador/PROOF_THEOREM_4A.md`):
    - Theorem 4A.1: Two-half duality (`Z^{(0)} + Z^{(1)} = 1`), coordinate flip
      cost lemmas (`w = 3, 4, 5`), elementary pure `w ≤ 4` covering-radius bound
      `R_cov,int² ≤ 28`, and pure-ℚ two-case sharpened certificate for `L_5` and `L_5^(x^5)`
    - Theorem 4A.3(1): Proper-sublattice sphere-bound floor `2^{1/16} G(B_32)`
    - Theorem 4A.3(2): Griesmer midpoint trellis bound (`s_16 ≥ 9`) & universal
      16+16 sequential projection-fiber floor `cosh(11 ln 2 / 16) G(B_16)`
    - Theorem 4A.3(3): `Aut(L)`-symmetrization dominance for second-moment `W2` kernels
    - Theorem 4A.3(5): Markov–Krein odd-moment collapse (general degree `2d + 1` → `2d`,
      and `d = 1` 3-ball collapse to 2-ball polynomial bound)

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Topology.Algebra.Order.Polynomial
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

open scoped BigOperators Polynomial

/-! ### 1. Theorem 4A.1: Two-Half Residual Distances & Coset Flip Cost Functions -/

/-- Even-parity (`p = 0`) coordinate distance on `[-2, 2]`: `Z^{(0)}(x) = min(|x|, 2 - |x|)`. -/
def halfDist0 (x : ℝ) : ℝ :=
  min |x| (2 - |x|)

/-- Odd-parity (`p = 1`) coordinate distance on `[-2, 2]`: `Z^{(1)}(x) = | |x| - 1 |`. -/
def halfDist1 (x : ℝ) : ℝ :=
  |(|x| - 1)|

/-- Weight-3 worst-case parity-repaired flip cost `F₃(z₁, z₂, z₃) = 12 - 4(z₂ + z₃ - z₁)`. -/
def flipCost3 (z1 z2 z3 : ℝ) : ℝ :=
  12 - 4 * (z2 + z3 - z1)

/-- Weight-4 worst-case parity-repaired flip cost `F₄(z₁, z₂, z₃, z₄) = 16 - 4(z₂ + z₃ + z₄ - z₁)`. -/
def flipCost4 (z1 z2 z3 z4 : ℝ) : ℝ :=
  16 - 4 * (z2 + z3 + z4 - z1)

/-- Weight-5 worst-case parity-repaired flip cost `F₅(z) = 20 - 4 ∑ z_r + 8 z₁`. -/
def flipCost5 (z1 z2 z3 z4 z5 : ℝ) : ℝ :=
  20 - 4 * (z1 + z2 + z3 + z4 + z5) + 8 * z1

/-- Certified pure-ℚ covering-radius upper bound for `L_5` (`C_gold`): `272762386987063 / 10^13`. -/
noncomputable def B_gold_cert : ℝ :=
  (272762386987063 : ℝ) / (10000000000000 : ℝ)

/-- Certified pure-ℚ covering-radius upper bound for `L_5^{(x^5)}` (`C_ns`): `135506980222331 / (5 * 10^12)`. -/
noncomputable def B_ns_cert : ℝ :=
  (135506980222331 : ℝ) / (5000000000000 : ℝ)

/-! ### 2. Theorem 4A.3(3): Aut(L)-Symmetrized Kernel Second Moment -/

/-- Weighted second moment `E₂(S) = ∑_y w_y S(y)²` of a finite-grid kernel sum `S`. -/
def weightedSecondMoment {N : ℕ} (w S : Fin N → ℝ) : ℝ :=
  ∑ y : Fin N, w y * (S y) ^ 2

/-- Orbit-averaged (`Aut(L)`-symmetrized) kernel sum `S̄(y) = (1/M) ∑_{g ∈ G} S(g, y)`. -/
noncomputable def orbitAvgKernel {M N : ℕ} (S : Fin M → Fin N → ℝ) (y : Fin N) : ℝ :=
  (∑ g : Fin M, S g y) / (M : ℝ)
