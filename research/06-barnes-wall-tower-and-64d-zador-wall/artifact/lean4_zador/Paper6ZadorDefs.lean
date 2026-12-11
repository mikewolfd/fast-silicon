/-
  Paper6ZadorDefs.lean
  ====================
  Self-contained pure-kernel Lean 4.36 definitions for Paper #6
  (`research/06-barnes-wall-tower-and-64d-zador-wall/`):
    1. All-m Barnes–Wall pair spectrum (Gaussian q-binomial [m choose k]_2,
       kissing number tau(BW_{2^m}), exact pair counts n_{2^-r}, 7-design moments,
       and (R_32, R_48) cross-shell counts).
    2. Exact truncated integer q-series rings for M_{32}^+(Gamma_0(2)) (BW_64, N_64^(2))
       and M_{32}^{(3,+)}(Gamma_0(3)) (Ne_64), plus 64D harmonic 7-design invariants.
    3. Exact real-analytic sphere-cap integrals (unitBallVolEven, sphereCapI,
       Bernstein S_m, p1SphereEven, p2Marginal, p2CapOverlapEven), Prékopa–Leindler
       log-concavity hypothesis, and Voronoi spherical CDF bridge.
    4. Exact 64D algebraic landscape definitions: recursive Barnes–Wall generator bwGen,
       ANF Reed–Muller RM(r,6) & Lambda_6 membership, Z_4-linear Preparata P_{Z_4}(6)
       over GR(4,5), GF(64) trace codes eBCH[64,51,6] & eBCH[64,16,24] with exact
       MacWilliams transform, and Nebe's 64D 3-modular Gram matrix ne64GramMat.

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Convex.Basic
import Mathlib.Analysis.Convex.Deriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Measure.ProbabilityMeasure
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Data.Rat.Defs
import Mathlib.Data.ZMod.Basic

open scoped BigOperators Matrix

namespace Paper6Zador

/-! ### 1. All-m Barnes–Wall Pair Spectrum & 7-Design Moments (Theorem 2a) -/

/-- Gaussian `q`-binomial coefficient `[m choose k]_2` at `q = 2`,
defined via the Gaussian Pascal recurrence. -/
def qBinom2 : ℕ → ℕ → ℕ
  | _, 0 => 1
  | 0, _ + 1 => 0
  | m + 1, k + 1 => qBinom2 m k + 2 ^ (k + 1) * qBinom2 m (k + 1)

/-- Exact Barnes–Wall kissing number `τ(BW_{2^m}) = ∏_{k=1}^m (2^k + 2)`. -/
def bwTau (m : ℕ) : ℕ :=
  ∏ k ∈ Finset.Icc 1 m, (2 ^ k + 2)

/-- Exact minimal-shell pair count per sign `n_{2^{-r}}(BW_{2^m}) = 2^{2r^2+r} [m choose 2r]_2`. -/
def bwPairCount (m r : ℕ) : ℕ :=
  2 ^ (2 * r * r + r) * qBinom2 m (2 * r)

/-- Exact orthogonal minimal-shell count `n_0(BW_{2^m})`. -/
def bwZeroPairCount (m : ℕ) : ℕ :=
  bwTau m - 2 - 2 * ∑ r ∈ Finset.Icc 1 (m / 2), bwPairCount m r

/-- Exact spherical `2d`-th moment target `M_{2d}(n, τ)` on `S^{n-1}`. -/
def sphereMoment2 (n : ℕ) (tau : ℚ) : ℚ :=
  tau / (n : ℚ)

def sphereMoment4 (n : ℕ) (tau : ℚ) : ℚ :=
  3 * tau / ((n : ℚ) * ((n : ℚ) + 2))

def sphereMoment6 (n : ℕ) (tau : ℚ) : ℚ :=
  15 * tau / ((n : ℚ) * ((n : ℚ) + 2) * ((n : ℚ) + 4))

/-- Exact spherical 7-design moment system for a minimal shell of size `tau` in `ℝ^n`
with inner-product cosines supported on `{±1, ±1/2, ±1/4, ±1/8, 0}`. -/
def Satisfies7DesignBW (n : ℕ) (tau n1 n2 n3 n0 : ℚ) : Prop :=
  2 + 2 * (n1 + n2 + n3) + n0 = tau ∧
  2 + 2 * n1 * (1 / 4 : ℚ) + 2 * n2 * (1 / 16 : ℚ) + 2 * n3 * (1 / 64 : ℚ) =
    sphereMoment2 n tau ∧
  2 + 2 * n1 * (1 / 16 : ℚ) + 2 * n2 * (1 / 256 : ℚ) + 2 * n3 * (1 / 4096 : ℚ) =
    sphereMoment4 n tau ∧
  2 + 2 * n1 * (1 / 64 : ℚ) + 2 * n2 * (1 / 4096 : ℚ) + 2 * n3 * (1 / 262144 : ℚ) =
    sphereMoment6 n tau

/-- Exact `(R_32, R_48)` cross-shell counts per fixed `u ∈ R_32(BW_64)`
indexed by `k = |⟨u, w⟩| / 4 ∈ {0, 1, 2, 3, 4, 5, 6}`. -/
def bw64CrossR32R48 (k : ℕ) : ℕ :=
  match k with
  | 0 => 29543109120
  | 1 => 20478689280
  | 2 => 8137479168
  | 3 => 1365245952
  | 4 => 123492096
  | 5 => 0
  | 6 => 666624
  | _ => 0

/-! ### 2. Truncated Integer q-Series & Modular Rings M_{32}^+(Γ_0(2)), M_{32}^{(3,+)}(Γ_0(3)) -/

/-- Extract `k`-th coefficient from a truncated integer `q`-series (`List ℤ`). -/
def qCoeff (f : List ℤ) (k : ℕ) : ℤ :=
  f.getD k 0

/-- Truncated addition of integer `q`-series of length `D + 1`. -/
def qAdd (D : ℕ) (a b : List ℤ) : List ℤ :=
  List.ofFn fun i : Fin (D + 1) => qCoeff a i.val + qCoeff b i.val

/-- Scalar multiplication of an integer `q`-series. -/
def qSmul (c : ℤ) (a : List ℤ) : List ℤ :=
  a.map (fun x => c * x)

/-- Exact truncated Cauchy product `(a * b) mod q^{D+1}`. -/
def qMul (D : ℕ) (a b : List ℤ) : List ℤ :=
  List.ofFn fun i : Fin (D + 1) =>
    (List.range (i.val + 1)).foldl (fun acc j => acc + qCoeff a j * qCoeff b (i.val - j)) 0

/-- Constant series `1 + 0·q + ...` of length `D + 1`. -/
def qOne (D : ℕ) : List ℤ :=
  1 :: List.replicate D 0

/-- Exact truncated power `a^e mod q^{D+1}` by repeated squaring. -/
def qPow (D : ℕ) (a : List ℤ) : ℕ → List ℤ
  | 0 => qOne D
  | 1 => a
  | e + 2 =>
    let half := qPow D a ((e + 2) / 2)
    let sq := qMul D half half
    if (e + 2) % 2 == 0 then sq else qMul D sq a

/-- Shift `q * f(q)` truncated to degree `D`. -/
def qShift1 (D : ℕ) (f : List ℤ) : List ℤ :=
  (0 :: f).take (D + 1)

/-- Substitute `q ↦ q^s` in `f(q)` truncated to degree `D`. -/
def qSubst (s D : ℕ) (f : List ℤ) : List ℤ :=
  List.ofFn fun i : Fin (D + 1) =>
    if s > 0 ∧ i.val % s == 0 then qCoeff f (i.val / s) else 0

/-- Sum of odd positive divisors `σ_odd(m)` for `m ≥ 1`. -/
def sigmaOdd (m : ℕ) : ℤ :=
  (List.range m).foldl (fun acc i =>
    let d := i + 1
    if m % d == 0 && d % 2 == 1 then acc + (d : ℤ) else acc) 0

/-- Sum of cubed divisors `σ_3(m)` for `m ≥ 1`. -/
def sigmaCube (m : ℕ) : ℤ :=
  (List.range m).foldl (fun acc i =>
    let d := i + 1
    if m % d == 0 then acc + ((d * d * d : ℕ) : ℤ) else acc) 0

/-- Quadratic Dirichlet character `χ_{-3}(d)` modulo `3`. -/
def chiMod3 (d : ℕ) : ℤ :=
  match d % 3 with
  | 1 => 1
  | 2 => -1
  | _ => 0

/-- Divisor sum `∑_{d | m} χ_{-3}(d)` for `m ≥ 1`. -/
def sigmaChi3 (m : ℕ) : ℤ :=
  (List.range m).foldl (fun acc i =>
    let d := i + 1
    if m % d == 0 then acc + chiMod3 d else acc) 0

/-- Exact `θ_{D_4}(q) = 1 + 24 ∑_{m ≥ 1} σ_odd(m) q^m` up to `q^D`. -/
def thetaD4 (D : ℕ) : List ℤ :=
  1 :: (List.range D).map (fun i => 24 * sigmaOdd (i + 1))

/-- Exact Eisenstein series `E_4(q) = 1 + 240 ∑_{m ≥ 1} σ_3(m) q^m` up to `q^D`. -/
def eisensteinE4 (D : ℕ) : List ℤ :=
  1 :: (List.range D).map (fun i => 240 * sigmaCube (i + 1))

/-- Exact Euler pentagonal series `∏_{m ≥ 1} (1 - q^m) = ∑_{j ∈ ℤ} (-1)^j q^{j(3j-1)/2}` up to `q^D`. -/
def eulerSeries (D : ℕ) : List ℤ :=
  List.ofFn fun i : Fin (D + 1) =>
    let n := i.val
    let pos := (List.range (D + 1)).foldl (fun acc j =>
      if j * (3 * j - 1) / 2 == n && (j > 0 || n == 0) then
        acc + (if j % 2 == 1 then -1 else 1)
      else acc) 0
    let neg := (List.range D).foldl (fun acc k =>
      let j := k + 1
      if j * (3 * j + 1) / 2 == n then
        acc + (if j % 2 == 1 then -1 else 1)
      else acc) 0
    pos + neg

/-- Exact cusp form `Δ_2(q) = q (∏ (1 - q^m))^8 (∏ (1 - q^{2m}))^8` up to `q^D`. -/
def delta2 (D : ℕ) : List ℤ :=
  let e1 := eulerSeries D
  let e2 := qSubst 2 D e1
  qShift1 D (qMul D (qPow D e1 8) (qPow D e2 8))

/-- Exact `θ_{A_2}(q) = 1 + 6 ∑_{m ≥ 1} (∑_{d | m} χ_{-3}(d)) q^m` up to `q^D`. -/
def thetaA2 (D : ℕ) : List ℤ :=
  1 :: (List.range D).map (fun i => 6 * sigmaChi3 (i + 1))

/-- Weight-2 generator `θ_2(q) = θ_{A_2}(q)^2` of `M_k^{(3,+)}(Γ_0(3))`. -/
def theta2Mod3 (D : ℕ) : List ℤ :=
  qPow D (thetaA2 D) 2

/-- Exact cusp form `Δ_3(q) = q (∏ (1 - q^m))^6 (∏ (1 - q^{3m}))^6` up to `q^D`. -/
def delta3 (D : ℕ) : List ℤ :=
  let e1 := eulerSeries D
  let e3 := qSubst 3 D e1
  qShift1 D (qMul D (qPow D e1 6) (qPow D e3 6))

/-- Linear combination `∑_j c_j · B_j` of truncated integer `q`-series. -/
def qLinComb (D : ℕ) (terms : List (ℤ × List ℤ)) : List ℤ :=
  terms.foldl (fun acc t => qAdd D acc (qSmul t.1 t.2)) (List.replicate (D + 1) 0)

/-- Basis `B_j^{(2)} = θ_{D_4}^{16 - 4j} Δ_2^j` (`j = 0..4`) of `M_{32}^+(Γ_0(2))`. -/
def basisM32Gamma0_2 (D j : ℕ) : List ℤ :=
  qMul D (qPow D (thetaD4 D) (16 - 4 * j)) (qPow D (delta2 D) j)

/-- Basis `B_j^{(3)} = θ_2^{16 - 3j} Δ_3^j` (`j = 0..5`) of `M_{32}^{(3,+)}(Γ_0(3))`. -/
def basisM32Gamma0_3 (D j : ℕ) : List ℤ :=
  qMul D (qPow D (theta2Mod3 D) (16 - 3 * j)) (qPow D (delta3 D) j)

/-- Exact `Θ_{BW_16}(q) = θ_{D_4}^4 - 96 Δ_2`. -/
def bw16Theta (D : ℕ) : List ℤ :=
  qLinComb D [(1, qPow D (thetaD4 D) 4), (-96, delta2 D)]

/-- Exact `Θ_{(1/2)Λ_6}(q)` in `M_{32}^+(Γ_0(2))` (`q^k` counts `‖v‖^2 = 8k` in `Λ_6`). -/
def bw64Theta (D : ℕ) : List ℤ :=
  qLinComb D [
    (1, basisM32Gamma0_2 D 0),
    (-384, basisM32Gamma0_2 D 1),
    (38016, basisM32Gamma0_2 D 2),
    (-743424, basisM32Gamma0_2 D 3),
    (9732096, basisM32Gamma0_2 D 4)
  ]

/-- Exact `Θ_{N_64^(2)}(q)` of an extremal 2-modular 64D lattice (`a_0 = 1, a_1..a_4 = 0`). -/
def n64Theta (D : ℕ) : List ℤ :=
  qLinComb D [
    (1, basisM32Gamma0_2 D 0),
    (-384, basisM32Gamma0_2 D 1),
    (38016, basisM32Gamma0_2 D 2),
    (-743424, basisM32Gamma0_2 D 3),
    (38016, basisM32Gamma0_2 D 4)
  ]

/-- Exact `Θ_{K_12}(q) = θ_2^3 - 36 Δ_3`. -/
def k12Theta (D : ℕ) : List ℤ :=
  qLinComb D [(1, qPow D (theta2Mod3 D) 3), (-36, delta3 D)]

/-- Exact `Θ_{Ne_64}(q)` in `M_{32}^{(3,+)}(Γ_0(3))` (`a_0 = 1, a_1..a_5 = 0`). -/
def ne64Theta (D : ℕ) : List ℤ :=
  qLinComb D [
    (1, basisM32Gamma0_3 D 0),
    (-192, basisM32Gamma0_3 D 1),
    (10944, basisM32Gamma0_3 D 2),
    (-185088, basisM32Gamma0_3 D 3),
    (536256, basisM32Gamma0_3 D 4),
    (-483840, basisM32Gamma0_3 D 5)
  ]

/-- Block Hadamard automorphism `B_H = I_{16} ⊗ (H_4 / 2)` on `ℚ^{64}`. -/
def applyBH64 (x : Fin 64 → ℚ) : Fin 64 → ℚ := fun i =>
  let blk := 4 * (i.val / 4)
  let b0 : Fin 64 := ⟨blk, by omega⟩
  let b1 : Fin 64 := ⟨blk + 1, by omega⟩
  let b2 : Fin 64 := ⟨blk + 2, by omega⟩
  let b3 : Fin 64 := ⟨blk + 3, by omega⟩
  match i.val % 4 with
  | 0 => (x b0 + x b1 + x b2 + x b3) / 2
  | 1 => (x b0 - x b1 + x b2 - x b3) / 2
  | 2 => (x b0 + x b1 - x b2 - x b3) / 2
  | _ => (x b0 - x b1 - x b2 + x b3) / 2

/-- Even symmetric power sums `(p_4, p_{2,2})` on `ℚ^{64}`. -/
def symP2 (x : Fin 64 → ℚ) : ℚ := ∑ i : Fin 64, x i ^ 2
def symP4 (x : Fin 64 → ℚ) : ℚ := ∑ i : Fin 64, x i ^ 4
def symP22 (x : Fin 64 → ℚ) : ℚ := (symP2 x ^ 2 - symP4 x) / 2
def symP6 (x : Fin 64 → ℚ) : ℚ := ∑ i : Fin 64, x i ^ 6
def symP42 (x : Fin 64 → ℚ) : ℚ := symP4 x * symP2 x - symP6 x
def symP222 (x : Fin 64 → ℚ) : ℚ := (symP2 x ^ 3 - symP6 x - 3 * symP42 x) / 6

/-! ### 3. Analytic Sphere-Cap Integrals & Voronoi Spherical CDF Bridge (Theorem 3) -/

/-- Even double factorial `(2k)!! = ∏_{i=1}^k (2i)`. -/
def doubleFactEven (k : ℕ) : ℕ :=
  ∏ i ∈ Finset.Icc 1 k, (2 * i)

/-- Odd double factorial `(2k - 1)!! = ∏_{i=1}^k (2i - 1)`. -/
def doubleFactOdd (k : ℕ) : ℕ :=
  ∏ i ∈ Finset.Icc 1 k, (2 * i - 1)

/-- Volume `κ_{2d} = π^d / d!` of the unit Euclidean ball in even dimension `n = 2d`. -/
noncomputable def unitBallVolEven (d : ℕ) : ℝ :=
  Real.pi ^ d / (Nat.factorial d : ℝ)

/-- Volume `κ_{2d-1} = 2^d π^{d-1} / (2d - 1)!!` of the unit Euclidean ball in odd dimension `2d - 1`. -/
noncomputable def unitBallVolOdd (d : ℕ) : ℝ :=
  (2 : ℝ) ^ d * Real.pi ^ (d - 1) / (doubleFactOdd d : ℝ)

/-- Exact 1D radial beta integral `I_m(t) = ∫_t^1 (1 - s^2)^m ds`. -/
noncomputable def sphereCapI (m : ℕ) (t : ℝ) : ℝ :=
  ∫ s in t..(1 : ℝ), (1 - s ^ 2) ^ m

/-- Cancellation-free positive Bernstein polynomial `S_m(t)` satisfying
`I_m(t) = (1 - t)^{m+1} S_m(t)` identically for all `m ∈ ℕ` and `t ∈ ℝ`. -/
noncomputable def bernsteinSm (m : ℕ) (t : ℝ) : ℝ :=
  ∑ j ∈ Finset.range (m + 1),
    (((Nat.factorial m : ℝ) ^ 2) /
      ((Nat.factorial (m - j) : ℝ) * (Nat.factorial (m + j + 1) : ℝ))) *
      (1 + t) ^ (m - j) * (1 - t) ^ j

/-- Exact normalized single spherical cap measure `p_1(2d, c)` on `S^{2d-1}` (`c ∈ [0, 1]`). -/
noncomputable def p1SphereEven (d : ℕ) (c : ℝ) : ℝ :=
  if c < 1 then
    ((doubleFactEven (d - 1) : ℝ) / ((doubleFactOdd (d - 1) : ℝ) * Real.pi)) *
      ∫ u in (0 : ℝ)..(Real.sqrt (1 - c ^ 2)), u ^ (2 * d - 2) / Real.sqrt (1 - u ^ 2)
  else 0

/-- Exact characterization of Liu's universal lattice quantization bound `G_{Liu,univ}(2d)`
(Liu, arXiv:2611.00100v2, Thm B / Thm 3.3, `m = f_{2d} = 2(2^{2d} - 1)`):
`c ∈ (0, 1)` solves `p_1(2d, c) = 1 / f_{2d}`, `r^2 = (1 - c^2) / c^2`,
`w = (f_{2d} · κ_{2d-1} · r^{2d-1} / (2d))^{1/d}`, and
`g = (1 + ((2d - 1)/(2d + 1)) · r^2) / ((2d + 2) · w)`. -/
def IsLiuBoundEven (d : ℕ) (g : ℝ) : Prop :=
  ∃ c w : ℝ, 0 < c ∧ c < 1 ∧ 0 < w ∧
    p1SphereEven d c = 1 / (2 * ((2 : ℝ) ^ (2 * d) - 1)) ∧
    w ^ (2 * d) =
      (2 * ((2 : ℝ) ^ (2 * d) - 1) * unitBallVolOdd d / (2 * (d : ℝ))) ^ 2 *
      ((1 - c ^ 2) / c ^ 2) ^ (2 * d - 1) ∧
    g = (1 + ((2 * (d : ℝ) - 1) / (2 * (d : ℝ) + 1)) * ((1 - c ^ 2) / c ^ 2)) /
        ((2 * (d : ℝ) + 2) * w)

/-- Marginal density `f_m(ξ; tan α) = (1 - ξ^2)^{m + 1/2} I_m(ξ tan α / √(1 - ξ^2))`
governing the pairwise spherical cap overlap integral `p_2(2d, c, cos θ)` (`m = d - 2`). -/
noncomputable def p2Marginal (m : ℕ) (tanA ξ : ℝ) : ℝ :=
  (1 - ξ ^ 2) ^ m * Real.sqrt (1 - ξ ^ 2) * sphereCapI m (ξ * tanA / Real.sqrt (1 - ξ ^ 2))

/-- Exact analytic derivative `f_m'(ξ; tan α)` on `[0, cos α)`. -/
noncomputable def p2MarginalDeriv (m : ℕ) (tanA cosA ξ : ℝ) : ℝ :=
  -tanA * (1 - ξ ^ 2 / cosA ^ 2) ^ m -
    2 * (m : ℝ) * ξ * (1 - ξ ^ 2) ^ (m - 1) * Real.sqrt (1 - ξ ^ 2) *
      sphereCapI (m - 1) (ξ * tanA / Real.sqrt (1 - ξ ^ 2))

/-- Exact pairwise equal-cap overlap probability `p_2(2d, c, cos θ)` on `S^{2d-1}`
for `d ≥ 2`, `0 ≤ c`, and `-1 < cos θ < 1`. -/
noncomputable def p2CapOverlapEven (d : ℕ) (c cosTh : ℝ) : ℝ :=
  let cosA := Real.sqrt ((1 + cosTh) / 2)
  let sinA := Real.sqrt ((1 - cosTh) / 2)
  if c < cosA then
    ((2 * (d : ℝ) - 2) / Real.pi) *
      ∫ ξ in c..cosA, p2Marginal (d - 2) (sinA / cosA) ξ
  else 0

/-- Explicit Prékopa–Leindler log-concavity hypothesis on the pairwise cap marginal `p2Marginal`. -/
def PrekopaLogConcave (m : ℕ) (cosTh : ℝ) : Prop :=
  -1 < cosTh → cosTh < 1 →
    let cosA := Real.sqrt ((1 + cosTh) / 2)
    let sinA := Real.sqrt ((1 - cosTh) / 2)
    ConcaveOn ℝ (Set.Ico (0 : ℝ) cosA) (fun ξ => Real.log (p2Marginal m (sinA / cosA) ξ))

/-- Explicit Voronoi spherical CDF model of a unit-covolume `2d`-dimensional lattice `L`
with NSM `G_L`, spherical survival fraction `P_in(t)` on `√t · S^{2d-1}`, and CDF `F(t)`. -/
structure VoronoiCDFModel (d : ℕ) where
  G : ℝ
  F : ℝ → ℝ
  P_in : ℝ → ℝ
  F_zero : F 0 = 0
  F_mono : Monotone F
  F_nonneg : ∀ t, 0 ≤ F t
  F_le_one : ∀ t, F t ≤ 1
  F_cont : Continuous F
  F_le_ball : ∀ t, 0 ≤ t → F t ≤ unitBallVolEven d * t ^ d
  F_step_bound : ∀ t₁ t₂ P_ub, 0 ≤ t₁ → t₁ ≤ t₂ →
    (∀ s ∈ Set.Icc t₁ t₂, P_in s ≤ P_ub) →
    F t₂ - F t₁ ≤ P_ub * (unitBallVolEven d * t₂ ^ d - unitBallVolEven d * t₁ ^ d)
  P_in_antitone : AntitoneOn P_in (Set.Ici (0 : ℝ))
  G_ge_trunc : ∀ T, 0 ≤ T → (1 / (2 * (d : ℝ))) * ∫ t in (0 : ℝ)..T, (1 - F t) ≤ G

/-- Minimal-shell cap-union hypothesis binding `P_in(t)` to the exact first and second
moments `(E_1(t), E_2(t))` of a minimal shell of size `tau` at half-distance `h` with
pair spectrum `cosMults : List (ℚ × ℕ)` (per-sign cosines and multiplicities). -/
def HasMinimalShellSpectrum (d : ℕ) (M : VoronoiCDFModel d) (tau : ℕ) (h : ℝ)
    (cosMults : List (ℚ × ℕ)) : Prop :=
  ∀ t, h ^ 2 < t →
    ∃ (E1 E2 : ℝ),
      (tau : ℝ) * p1SphereEven d (h / Real.sqrt t) ≤ E1 ∧
      0 ≤ E2 ∧
      E2 ≤ ((tau : ℝ) / 2) *
        (cosMults.map (fun cm => (cm.2 : ℝ) * p2CapOverlapEven d (h / Real.sqrt t) (cm.1 : ℝ))).sum ∧
      (∀ k : ℕ, 1 ≤ k →
        (2 / ((k : ℝ) + 1)) * E1 - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2 ≤ 1 - M.P_in t) ∧
      (0 < E1 + 2 * E2 → E1 ^ 2 / (E1 + 2 * E2) ≤ 1 - M.P_in t)

/-- Minimal-shell design hypothesis for an even lattice whose non-antipodal minimal-shell
pair counts `x_0, x_1, ..., x_K` at cosines `{0, ±c_1, ..., ±c_K}` satisfy even-moment
design equations (3-design for `Ne_64`, 7-design for `N_64^(2)`). -/
def HasMinimalShellDesignBound (d : ℕ) (M : VoronoiCDFModel d) (tau : ℕ) (h : ℝ)
    (cosPos : List ℚ) (DesignConstraint : ℝ → (List ℝ) → Prop) : Prop :=
  ∀ t, h ^ 2 < t →
    ∃ (x0 : ℝ) (xs : List ℝ) (E1 E2 : ℝ),
      0 ≤ x0 ∧ (∀ x ∈ xs, 0 ≤ x) ∧ xs.length = cosPos.length ∧
      DesignConstraint x0 xs ∧
      (tau : ℝ) * p1SphereEven d (h / Real.sqrt t) ≤ E1 ∧
      0 ≤ E2 ∧
      E2 ≤ ((tau : ℝ) / 2) *
        (x0 * p2CapOverlapEven d (h / Real.sqrt t) 0 +
          (List.zipWith (fun x c =>
            x * (p2CapOverlapEven d (h / Real.sqrt t) (c : ℝ) +
                 p2CapOverlapEven d (h / Real.sqrt t) (-(c : ℝ)))) xs cosPos).sum) ∧
      (∀ k : ℕ, 1 ≤ k →
        (2 / ((k : ℝ) + 1)) * E1 - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2 ≤ 1 - M.P_in t) ∧
      (0 < E1 + 2 * E2 → E1 ^ 2 / (E1 + 2 * E2) ≤ 1 - M.P_in t)

/-! ### 4. 64D Algebraic Landscape Definitions (Theorem 4) -/

/-- Exact `2 × 2` complex-multiplication block for `1 + i ∈ ℤ[i]`. -/
def bwJ2Block : Matrix (Fin 2) (Fin 2) ℤ :=
  !![1, -1; 1, 1]

/-- Canonical index equivalence `Fin (2^(k+1)) ⊕ Fin (2^(k+1)) ≃ Fin (2^(k+2))`. -/
def bwSplitEquiv (k : ℕ) :
    Fin (2 ^ (k + 1)) ⊕ Fin (2 ^ (k + 1)) ≃ Fin (2 ^ (k + 2)) :=
  finSumFinEquiv.trans (finCongr (by ring))

/-- Block-diagonal matrix `I_{2^k} ⊗ [[1, -1], [1, 1]]` of size `2^(k+1) × 2^(k+1)`. -/
def bwJ2Diag : (k : ℕ) → Matrix (Fin (2 ^ (k + 1))) (Fin (2 ^ (k + 1))) ℤ
  | 0 => bwJ2Block
  | k + 1 => Matrix.reindex (bwSplitEquiv k) (bwSplitEquiv k)
      (Matrix.fromBlocks (bwJ2Diag k) 0 0 (bwJ2Diag k))

/-- Exact recursive Barnes–Wall integer generator matrix `bwGen k` of dimension `2^(k+1)`
(realification of `B_1^{⊗ k}` where `B_1 = [[1+i, 1], [0, 1]]`; `bwGen 5` generates `BW_64 = Λ_6`). -/
def bwGen : (k : ℕ) → Matrix (Fin (2 ^ (k + 1))) (Fin (2 ^ (k + 1))) ℤ
  | 0 => (1 : Matrix (Fin 2) (Fin 2) ℤ)
  | k + 1 => Matrix.reindex (bwSplitEquiv k) (bwSplitEquiv k)
      (Matrix.fromBlocks (bwJ2Diag k * bwGen k) (bwGen k) 0 (bwGen k))

/-- Popcount of a 6-bit index `s ∈ {0..63}`. -/
def popcount6 (s : ℕ) : ℕ :=
  (s % 2) + ((s / 2) % 2) + ((s / 4) % 2) +
  ((s / 8) % 2) + ((s / 16) % 2) + ((s / 32) % 2)

/-- Exact 6-variable Boolean Fast Möbius Transform (Algebraic Normal Form) on 64-bit masks. -/
def anf64 (mask : ℕ) : ℕ :=
  let m0 := mask ^^^ ((mask &&& 0x5555555555555555) <<< 1)
  let m1 := m0   ^^^ ((m0   &&& 0x3333333333333333) <<< 2)
  let m2 := m1   ^^^ ((m1   &&& 0x0f0f0f0f0f0f0f0f) <<< 4)
  let m3 := m2   ^^^ ((m2   &&& 0x00ff00ff00ff00ff) <<< 8)
  let m4 := m3   ^^^ ((m3   &&& 0x0000ffff0000ffff) <<< 16)
  let m5 := m4   ^^^ ((m4   &&& 0x00000000ffffffff) <<< 32)
  m5 &&& ((1 <<< 64) - 1)

/-- Exact Reed–Muller membership `mask ∈ RM(r, 6)` via degree bound on the ANF. -/
def inRM6 (r mask : ℕ) : Bool :=
  let a := anf64 mask
  (List.range 64).all fun s => !(((a >>> s) &&& 1) == 1) || popcount6 s ≤ r

/-- Exact integer Barnes–Wall lattice membership `v ∈ Λ_6 = RM(1,6) + 2 RM(3,6) + 4 D_64`. -/
def inLambda6 (v : Fin 64 → ℤ) : Bool :=
  let aMask : ℕ := (List.range 64).foldl (fun acc i =>
    if h : i < 64 then
      if v ⟨i, h⟩ % 2 != 0 then acc ||| (1 <<< i) else acc
    else acc) 0
  let bMask : ℕ := (List.range 64).foldl (fun acc i =>
    if h : i < 64 then
      let ai : ℤ := if ((aMask >>> i) &&& 1) == 1 then 1 else 0
      if ((v ⟨i, h⟩ - ai) / 2) % 2 != 0 then acc ||| (1 <<< i) else acc
    else acc) 0
  let s : ℤ := (List.range 64).foldl (fun acc i =>
    if h : i < 64 then acc + v ⟨i, h⟩ else acc) 0
  inRM6 1 aMask && inRM6 3 bMask && (s % 8 == 0)

/-- Polynomial reduction modulo a monic degree-5 polynomial `m` over `ℤ/4ℤ`. -/
def polyModZ4Step (a m : List ℕ) : List ℕ :=
  match a.reverse with
  | [] => [0, 0, 0, 0, 0]
  | lead :: restRev =>
    let dm := 5
    if restRev.length < dm then a.map (· % 4)
    else
      let rest := restRev.reverse
      let sh := rest.length - dm
      let lead4 := lead % 4
      List.ofFn fun idx : Fin rest.length =>
        let base := rest.getD idx.val 0
        if idx.val ≥ sh then
          (base + 4 - (lead4 * m.getD (idx.val - sh) 0) % 4) % 4
        else base % 4

def polyModZ4 (a m : List ℕ) : List ℕ :=
  let n := a.length
  let reduced := (List.range n).foldl (fun cur _ =>
    if cur.length > 5 then polyModZ4Step cur m else cur) (a.map (· % 4))
  (reduced ++ List.replicate 5 0).take 5

def polyMulModZ4 (a b m : List ℕ) : List ℕ :=
  let len := a.length + b.length
  let raw := List.ofFn fun idx : Fin len =>
    (List.range (idx.val + 1)).foldl (fun acc i =>
      acc + a.getD i 0 * b.getD (idx.val - i) 0) 0 % 4
  polyModZ4 raw m

def polyPowModZ4 (a : List ℕ) (e : ℕ) (m : List ℕ) : List ℕ :=
  match e with
  | 0 => [1, 0, 0, 0, 0]
  | k + 1 => polyMulModZ4 (polyPowModZ4 a k m) a m

/-- Unique Hensel lift `H(X) = X^5 + 3X^2 + 2X + 3` of `X^5 + X^2 + 1` over `ℤ/4ℤ`. -/
def pz4HenselPoly : List ℕ := [3, 2, 3, 0, 0, 1]

/-- The 32 Teichmüller elements `{0, 1, ξ, ..., ξ^{30}}` of `GR(4,5) = ℤ_4[X]/(H(X))`. -/
def gr45Elems : List (List ℕ) :=
  [0, 0, 0, 0, 0] ::
    (List.range 31).map (fun j => polyPowModZ4 [0, 1] j pz4HenselPoly)

/-- Parity-check matrix `G_K` (`6 × 32` over `ℤ/4ℤ`) defining the `ℤ_4`-linear Preparata code `P_6`. -/
def pz4ParityRows : List (List ℕ) :=
  (List.replicate 32 1) ::
    (List.range 5).map (fun r => gr45Elems.map (fun elem => elem.getD r 0))

/-- Inverse Gray map `{0,1}^2 → ℤ/4ℤ`: `(0,0)↦0, (0,1)↦1, (1,1)↦2, (1,0)↦3`. -/
def invGray (b0 b1 : Bool) : ℕ :=
  match b0, b1 with
  | false, false => 0
  | false, true  => 1
  | true,  true  => 2
  | true,  false => 3

/-- Coordinate bijection aligning the Gray image `K_6 = φ(G_K)` inside `RM(2,6)`
with kernel `RM(1,6)`. -/
def pz4CoordToF26 : List ℕ :=
  [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 10, 11, 20, 21, 40, 41, 26, 27, 52, 53,
   34, 35, 14, 15, 28, 29, 56, 57, 58, 59, 62, 63, 54, 55, 38, 39, 6, 7, 12, 13,
   24, 25, 48, 49, 42, 43, 30, 31, 60, 61, 50, 51, 46, 47, 22, 23, 44, 45, 18, 19, 36, 37]

/-- Exact membership predicate for the `ℤ_4`-linear Preparata code `P_{Z_4}(6) ⊂ 𝔽_2^{64}`. -/
def inPZ4 (mask : ℕ) : Bool :=
  let z4 : List ℕ := (List.range 32).map fun j =>
    let p0 := pz4CoordToF26.getD (2 * j) 0
    let p1 := pz4CoordToF26.getD (2 * j + 1) 0
    invGray (((mask >>> p0) &&& 1) == 1) (((mask >>> p1) &&& 1) == 1)
  pz4ParityRows.all fun row =>
    ((List.zipWith (· * ·) row z4).foldl (· + ·) 0) % 4 == 0

/-- Exact multiplication in `𝔽_{64} = 𝔽_2[t]/(t^6 + t + 1)`. -/
def gf64Mul (a b : ℕ) : ℕ :=
  (List.range 6).foldl (fun st _ =>
    let (res, curA, curB) := st
    let res' := if curB % 2 == 1 then res ^^^ curA else res
    let hi := (curA &&& 32) != 0
    let a1 := (curA <<< 1) &&& 63
    let a2 := if hi then a1 ^^^ 3 else a1
    (res', a2, curB >>> 1)) (0, a, b) |>.1

/-- Exact exponentiation in `𝔽_{64}`. -/
def gf64Pow (a : ℕ) : ℕ → ℕ
  | 0 => 1
  | k + 1 => gf64Mul (gf64Pow a k) a

/-- Absolute field trace `Tr_{𝔽_{64}/𝔽_2}(a) ∈ {0, 1}`. -/
def gf64Trace (a : ℕ) : ℕ :=
  let s := (List.range 5).foldl (fun st _ =>
    let (t, acc) := st
    let t' := gf64Mul t t
    (t', acc ^^^ t')) (a, a)
  s.2 &&& 1

/-- Trace codeword `(Tr(a · x^e))_{x ∈ 𝔽_{64}}` packed as a 64-bit mask. -/
def trace64 (a e : ℕ) : ℕ :=
  (List.range 64).foldl (fun acc x =>
    if gf64Trace (gf64Mul a (gf64Pow x e)) == 1 then acc ||| (1 <<< x) else acc) 0

/-- Exact 13-element generator list for `eBCH[64,51,6]^⊥ = ⟨1, Tr(a x), Tr(a x^3)⟩`. -/
def ebch51DualGens : List ℕ :=
  ((1 <<< 64) - 1) ::
    ((List.range 6).map (fun b => trace64 (1 <<< b) 1) ++
     (List.range 6).map (fun b => trace64 (1 <<< b) 3))

/-- Exact 16-element generator list for `eBCH[64,16,24] = ⟨1, Tr(a x), Tr(a x^5), Tr(a x^9)⟩`. -/
def ebch16Gens : List ℕ :=
  ((1 <<< 64) - 1) ::
    ((List.range 6).map (fun b => trace64 (1 <<< b) 1) ++
     (List.range 6).map (fun b => trace64 (1 <<< b) 5) ++
     [trace64 (1 <<< 1) 9, trace64 (1 <<< 2) 9, trace64 (1 <<< 5) 9])

/-- Exact Lee weight of a residue `x ∈ ℤ/4ℤ`: `0 ↦ 0, 1 ↦ 1, 2 ↦ 2, 3 ↦ 1`. -/
def z4Lee (x : ℕ) : ℕ :=
  match x % 4 with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | _ => 1

/-- Exact Lee weight of the `m`-th `ℤ_4`-linear codeword `∑_{r=0}^5 c_r · G_K[r]` of `K_6`
(`0 ≤ m < 4^6`), directly from `pz4ParityRows`. -/
def k6WordLeeWeight (m : ℕ) : ℕ :=
  (List.range 32).foldl (fun acc j =>
    let s := (List.range 6).foldl (fun v r =>
      v + ((m >>> (2 * r)) % 4) * (pz4ParityRows.getD r []).getD j 0) 0
    acc + z4Lee s) 0

/-- Exact Krawtchouk polynomial `K_k(x; n) = ∑_j (-1)^j C(x, j) C(n - x, k - j)`. -/
def krawtchouk (n k x : ℕ) : ℤ :=
  (List.range (k + 1)).foldl (fun acc j =>
    if j ≤ x && k - j ≤ n - x then
      let term : ℤ := ((Nat.choose x j * Nat.choose (n - x) (k - j) : ℕ) : ℤ)
      if j % 2 == 1 then acc - term else acc + term
    else acc) 0

/-- Total dual codeword count `M = ∑_{(i, cnt)} cnt` of a dual weight distribution. -/
def macwilliamsTotal (dualDist : List (ℕ × ℕ)) : ℤ :=
  (dualDist.foldl (fun acc p => acc + p.2) 0 : ℤ)

/-- Exact MacWilliams transform numerator `∑_{(i, cnt)} cnt · K_k(i; n)` from a dual distribution. -/
def macwilliamsNum (n k : ℕ) (dualDist : List (ℕ × ℕ)) : ℤ :=
  dualDist.foldl (fun acc p => acc + (p.2 : ℤ) * krawtchouk n k p.1) 0

/-- Exact MacWilliams transform coefficient `(∑ cnt · K_k(i; n)) / M` from a dual distribution. -/
def macwilliamsCoeff (n k : ℕ) (dualDist : List (ℕ × ℕ)) : ℤ :=
  macwilliamsNum n k dualDist / macwilliamsTotal dualDist

/-- Exact popcount of a 64-bit mask. -/
def popcount64 (m : ℕ) : ℕ :=
  (List.range 64).foldl (fun acc i => acc + ((m >>> i) &&& 1)) 0

/-- Lower-triangular entries of Nebe's 64D extremal 3-modular lattice `Ne_64` Gram matrix
(`ne64_gram.json`, Nebe 1998/1999), partitioned into 8-row blocks for fast kernel elaboration. -/
def ne64GramBlk0 : List (List ℤ) := [
  [12],
  [-3, 12],
  [-3, 6, 12],
  [-3, -3, 3, 12],
  [-3, -3, 3, 0, 12],
  [3, -6, -6, -3, 3, 12],
  [-3, 6, 0, 0, -3, -6, 12],
  [-6, 3, 0, -3, 3, -3, 6, 12]
]

def ne64GramBlk1 : List (List ℤ) := [
  [3, -6, 0, 6, 3, 3, -3, -6, 12],
  [-3, 6, 3, -3, -3, -6, 6, 3, -3, 12],
  [6, 0, -3, -6, 0, 3, -3, 0, 0, -3, 12],
  [6, 0, -3, -3, -6, 3, -3, -3, -3, -3, 3, 12],
  [3, -6, -3, -3, 6, 6, -3, 0, 3, -3, 3, -3, 12],
  [-6, 0, 3, 0, 6, 3, -3, 3, 0, 0, 0, -3, 3, 12],
  [-3, -3, 3, 3, 6, 0, 0, 0, 3, 0, -6, -6, 3, 0, 12],
  [-3, -3, 3, 6, 3, -3, -3, 0, 3, -3, 0, -3, 0, 3, 3, 12]
]

def ne64GramBlk2 : List (List ℤ) := [
  [-3, 6, 6, 3, -3, -6, 3, 0, 0, 6, -3, 0, -6, 0, 0, 3, 12],
  [3, -6, -3, 3, 3, 3, -3, -3, 6, -3, 0, -3, 3, 0, 3, 0, -3, 12],
  [6, -3, 0, 0, -3, 0, -3, -3, 0, 0, 0, 3, 3, -3, 0, 0, 0, 0, 12],
  [3, -6, -6, 3, 0, 6, -3, -3, 3, -6, 0, 3, 3, 0, 0, 0, -3, 6, 0, 12],
  [3, -6, -6, -3, 0, 3, -3, 0, 0, 0, 3, 0, 6, 0, 0, 0, -3, 3, 3, 3, 12],
  [-6, -3, 0, 3, 3, 0, -3, 3, 0, 0, -3, -3, 0, 6, 0, 3, 0, 3, -3, 3, 3, 12],
  [-6, 0, 0, 0, 3, -3, 0, 3, 0, 3, 0, -6, 0, 3, 3, 6, 3, 0, -3, -3, 3, 3, 12],
  [3, 0, -3, 0, 0, 0, 0, -3, 3, 0, 3, 0, 0, -3, -3, 0, 0, 3, -3, 3, 0, 0, 0, 12]
]

def ne64GramBlk3 : List (List ℤ) := [
  [-3, 0, -3, 3, 0, 3, 3, 0, 0, -3, -3, 0, 0, 0, 0, -3, -3, 0, -3, 3, -3, 0, -3, 0, 12],
  [3, -3, -6, 0, 0, 3, 0, 0, 3, -3, 3, 0, 3, -3, -3, 0, -3, 3, 0, 3, 3, 0, 0, 6, 3, 12],
  [3, -6, -3, 3, 3, 3, -3, -3, 6, -6, 3, -3, 3, 0, 0, 3, -6, 6, 0, 3, 0, 0, 0, 3, 0, 3, 12],
  [-6, 0, -3, 0, 0, 3, 0, 3, -3, 0, -3, 0, 0, 3, 0, 0, 0, -3, -3, 3, 0, 3, 3, 0, 3, 0, -3, 12],
  [3, 0, 3, 3, -3, -3, -3, -3, 0, 0, 0, 3, -3, -3, -3, 0, 3, 0, 6, 0, 0, 0, -3, 0, -3, 0, 0, -3, 12],
  [3, -6, -6, 0, -3, 3, -3, -3, 3, -3, 3, 3, 3, 0, -3, 3, -3, 0, 3, 3, 3, 0, 0, 0, 0, 3, 3, 0, 0, 12],
  [-3, 6, 6, 0, 0, -3, 3, 0, 0, 3, 0, -3, -3, 0, 0, 0, 3, -6, -3, -6, -6, -3, 0, 0, 0, -3, 0, 0, 0, -3, 12],
  [6, 3, 0, 0, -6, -3, 0, -6, 0, 0, 3, 3, -3, -6, -3, 0, 3, 0, 3, 0, 0, -6, 0, 3, -3, 0, 0, -3, 3, 0, 0, 12]
]

def ne64GramBlk4 : List (List ℤ) := [
  [-5, -3, 0, 3, 2, 0, 0, 2, 1, -1, -4, -3, -1, 1, 5, 3, -1, 0, -1, -1, -1, 3, 3, -4, 2, -2, 2, 2, -2, 0, 1, -5, 12],
  [3, 3, 0, -3, 0, -1, 2, 1, -2, 1, 1, 1, -1, -2, -1, -2, 1, 2, 1, -1, 0, -3, -1, 1, -1, 2, -1, -2, 0, -2, -2, 3, -1, 12],
  [0, -3, 3, 7, 1, 0, -3, -3, 4, -4, -4, 2, -2, 0, 3, 3, 3, 3, 2, 3, -2, 1, -2, -3, 2, -2, 0, -1, 3, 0, -2, -1, 4, 0, 14],
  [2, -3, -3, -1, -2, 0, 0, -1, -1, 0, -1, 3, -1, -3, -1, 0, 0, 0, 0, 2, 3, 1, -1, 1, -2, 1, 0, -1, 2, 3, -2, 0, 2, 3, 0, 12],
  [-2, 6, 3, -5, 0, -2, 1, 3, -5, 2, 2, 0, -2, 1, -2, -2, 0, -4, -2, -6, -4, -2, 0, -1, -2, -2, -2, -1, -1, -3, 3, 0, 1, 1, -3, 0, 12],
  [-5, 0, -3, 0, -3, -1, 2, 2, -3, 2, -2, 1, -3, 2, -2, 2, 0, -5, -3, -1, 0, 2, 4, -1, 1, -1, -1, 4, -3, 3, 0, -2, 1, -5, -5, 0, 0, 14],
  [-1, 3, 0, 0, -3, -4, 5, 2, -1, 5, -3, 0, -2, -2, -2, -4, 1, -2, 0, -1, -1, 1, -2, 1, 2, 0, -3, 0, 1, 0, 1, -1, 1, 0, 0, 0, 2, 0, 12],
  [-1, 4, 2, -4, 0, 0, 3, 4, -5, 2, 0, 1, 0, 0, 0, -2, 2, -5, 0, -2, -1, -2, -2, -3, 0, -2, -4, 2, -1, -3, 4, -2, -1, 0, -1, -1, 1, -1, 1, 12]
]

def ne64GramBlk5 : List (List ℤ) := [
  [0, -1, -2, -3, 4, 5, -4, -1, 2, -4, 6, 0, 1, 4, -2, 0, -4, 1, -5, 0, 1, 0, 3, 2, 0, 2, 3, 1, -3, 1, 1, -1, 0, 1, -2, -2, 1, 1, -3, -1, 16],
  [-4, 3, 6, 0, 2, 0, -3, 1, 0, 1, 0, -2, 0, 4, 3, 2, 2, -2, 0, -4, -3, 2, 1, -4, -1, -3, -2, 0, 0, -2, 4, -4, 2, -5, 1, -7, 3, -1, 0, 3, 1, 16],
  [-3, 6, 3, 0, -1, -4, 5, 1, 0, 4, -1, -3, -3, -1, 0, -1, 3, -2, -4, -5, -5, -2, 1, 3, 1, 1, -1, -1, -1, -3, 5, 0, -2, 0, -5, -2, 2, 1, 0, 0, 0, 4, 12],
  [-3, 1, 5, 1, 3, 1, -2, 1, 1, 1, 0, -3, 2, 4, 4, 1, 2, 0, 0, -1, -1, 2, 0, -4, 0, -4, -3, 0, 0, -2, 2, -3, 2, -4, 2, -5, 1, -3, 1, 3, -1, 9, -1, 14],
  [-5, -2, -1, 3, -1, 1, 1, 1, 2, 2, -3, -3, -1, 3, 1, 1, 0, 0, -2, -1, 0, 3, 2, -2, 2, -1, 1, 3, -2, 1, 2, -4, 5, -2, 1, -1, -2, 4, 1, -2, 0, 1, 1, 1, 12],
  [-5, -3, 0, 4, 3, -2, 1, 1, 4, 0, -3, -5, 1, 3, 3, 5, 1, 1, -3, 0, 0, 4, 5, 1, -1, 0, 3, 0, -2, 2, 1, -3, 5, -5, 0, 2, 0, 4, 1, -3, 0, 1, 2, 0, 3, 14],
  [-1, 0, 0, -2, -1, 2, -4, -3, -3, 0, 0, 1, 1, 3, 0, 0, -1, 0, 0, 2, 1, 2, 1, -2, 0, -4, -1, 2, -1, 1, -1, 1, 1, 0, -2, 1, 0, 1, -2, 0, 1, 2, -1, 3, 0, -1, 12],
  [1, -3, -3, 0, 3, 0, 3, 3, 3, -1, 1, -3, 3, -2, 2, -1, -2, 4, -1, 0, 2, -1, 1, 2, 0, 3, 3, -2, -2, -1, -2, -2, 0, 2, 0, 0, -3, -2, -2, -2, 1, -3, 3, -4, 1, 2, -5, 12]
]

def ne64GramBlk6 : List (List ℤ) := [
  [-5, -1, -2, 1, 3, 1, 1, 4, 0, -2, 0, -2, 1, 5, -2, 2, -1, 0, -4, 1, -1, 4, 2, 1, 2, 2, 1, 3, -2, 2, -1, -4, 2, 1, -1, 2, 2, 3, -1, -3, 3, -3, 1, -2, 2, 5, 0, 2, 12],
  [-4, -1, 1, -1, 6, 3, -3, 0, -1, -3, -1, -2, 4, 4, 2, 0, -4, -3, -2, 0, -1, 1, 2, -1, 3, -1, 1, 3, -1, -1, 2, -4, 0, -4, -2, -2, 1, 5, -2, -1, 4, 2, 1, 0, 1, 3, 2, 0, 3, 16],
  [3, -4, -5, 2, 0, 1, 1, -2, 3, -2, -1, -2, 3, -3, 1, 1, -2, 5, 1, 4, 3, 0, 1, 4, 1, 5, 4, 0, -2, 2, -5, 3, -1, 1, -1, 1, -3, 0, 0, -2, -3, -7, -3, -4, -3, 1, -2, 2, 0, -4, 14],
  [-5, 6, 6, -3, 4, -1, -1, 1, -2, 4, -1, -3, 0, 5, 1, 0, 4, -3, -3, -5, -4, 0, 3, 1, -1, -3, -3, 3, -1, -4, 5, -2, -1, 0, -2, -2, 5, -1, -1, 3, 0, 5, 5, 3, -1, 2, 2, -2, 1, 3, -4, 16],
  [5, -6, -6, -2, 0, 7, -2, -1, 4, -3, 2, 3, 3, -2, -1, -4, -4, 3, 1, 3, 5, 0, -4, -1, 1, 4, 2, -2, -1, 3, -4, -2, -2, -1, 1, 1, -3, -1, 0, 1, 2, -2, -4, -1, 0, -3, -5, 3, -2, -2, 2, -6, 16],
  [1, -1, -2, 2, -2, 1, -2, -3, 3, 0, -1, 2, -2, 0, -1, -1, 0, 3, 1, 2, 1, 1, 0, 2, 1, 2, 0, 1, 1, 1, -3, 1, -1, 1, 0, -3, -4, 2, 1, -4, 1, 0, 1, -1, 1, 0, 0, 0, 0, -1, 1, -1, 0, 12],
  [-1, -2, -1, 1, 2, -1, 2, 4, 2, 2, 0, -3, 0, 1, -1, 0, -1, 2, -2, -1, 2, 4, 1, 1, 0, 3, 2, -1, 0, 0, -1, -4, 0, 0, -3, 1, -2, 2, 1, -1, 1, -2, 1, -1, 1, 1, -4, 3, 2, -2, 2, -1, 4, 1, 12],
  [-3, 4, 5, 2, -1, -1, 2, 1, -1, 3, -2, -2, -1, 3, 2, 0, 5, -1, 1, -2, -2, -1, -1, -5, 1, -3, -4, 0, 2, -3, 2, -1, -1, 1, 0, -3, 1, 0, -2, 2, -2, 4, 3, 5, 2, -3, 1, -1, 0, -1, -3, 3, -2, 0, 1, 14]
]

def ne64GramBlk7 : List (List ℤ) := [
  [-3, 4, -1, -5, 0, -1, 2, 3, -3, 3, 2, -3, -1, -1, 1, -3, 0, -1, -4, -4, 1, 0, 4, 1, -1, 0, -2, 1, -3, -3, 3, 0, 3, 1, -4, -2, 5, 0, 2, 0, 3, 3, 2, 2, 1, 1, 0, 1, 0, 0, -1, 2, -2, 0, 0, 0, 14],
  [-1, -2, 2, 5, 0, -4, -1, -1, 0, -1, -3, -2, -2, 0, 1, 4, -1, 2, 1, 1, 0, 3, 1, -1, -1, -1, 2, -1, 3, 1, -2, 1, 0, -2, 3, 0, -3, 2, 0, -1, -1, -1, -3, 0, 0, 1, 0, -2, -2, 0, 2, -3, -2, 0, 1, -2, -4, 12],
  [3, -6, 0, 6, 3, 0, 0, -3, 9, -3, 0, -4, 5, -1, 5, 3, -2, 5, 3, 2, 2, -2, 0, 0, 1, 1, 6, -4, 1, 3, 0, 0, 2, -1, 3, -1, -7, -5, -1, -5, 0, -1, 1, 0, 1, 4, -3, 6, -1, -1, 1, -3, 1, 3, 2, 0, -3, -1, 18],
  [-2, 3, 6, -1, 1, -4, -1, 3, -5, 1, 1, 1, 0, 2, 1, 4, 4, -5, 1, -4, 1, 1, 1, -3, -3, -3, -6, -1, 2, -2, 2, -1, 0, -2, 3, -1, 2, -2, -1, 6, -2, 5, -1, 5, -2, -1, 0, -2, -2, -2, -3, 3, -4, -5, -2, 3, 1, 1, -3, 16],
  [-1, 0, 3, -1, 6, 2, -4, 1, -1, -1, 2, 0, 1, 4, 1, 0, -1, 1, -1, 0, -1, 2, -1, 1, 0, -2, -1, 0, 2, -3, 0, -3, -1, -1, 1, -1, 1, -4, -2, 1, 1, 3, -1, 5, -3, -1, 1, -1, 0, 2, -2, 4, -3, 0, -1, 0, -1, 1, -1, 4, 14],
  [0, 5, 1, -2, -5, -5, 4, 0, -4, 6, -1, 0, -5, -3, -2, -3, 3, -1, -1, -4, 0, -2, 1, 0, -2, -3, -3, -1, 0, -3, 1, 4, -1, 3, -2, 1, 3, 2, 2, 1, -2, -3, 1, -2, 0, -3, 1, -2, -2, -5, 1, 2, -3, 0, 1, 2, 3, 1, -5, 1, -3, 12],
  [4, 4, 2, -5, -2, 2, -1, -3, -2, 2, 2, 2, 0, 0, 0, -5, 1, 0, 4, -1, -1, -4, -3, -2, -3, -5, -1, -3, 1, -3, 1, 4, -1, 1, -1, -1, 4, -4, 0, 2, -1, 3, -1, 2, -2, -2, 3, -3, -5, -2, -2, 3, -1, -1, -5, 1, 3, -2, -2, -1, 1, 2, 16],
  [-2, -3, 0, -1, 6, 2, -4, 0, 3, 1, -1, -4, 3, 3, 2, -1, -2, 4, -1, -1, 1, 4, 3, 2, 0, 2, 1, 1, 0, 0, -2, -4, 2, 1, -1, -1, -1, -2, 1, -3, 3, 1, 0, 2, 1, 2, 1, 2, 1, 2, 1, 5, 0, 3, 3, -2, 3, 0, 2, -2, 4, -2, -2, 14]
]

def ne64GramLower : List (List ℤ) :=
  ne64GramBlk0 ++ ne64GramBlk1 ++ ne64GramBlk2 ++ ne64GramBlk3 ++
  ne64GramBlk4 ++ ne64GramBlk5 ++ ne64GramBlk6 ++ ne64GramBlk7

/-- Symmetric lookup into a lower-triangular `List (List ℤ)` matrix. -/
def symLowerGet (L : List (List ℤ)) (i j : ℕ) : ℤ :=
  if j ≤ i then (L.getD i []).getD j 0 else (L.getD j []).getD i 0

/-- Exact `64 × 64` Gram matrix `G_{Ne_64}` of Nebe's 3-modular 64D lattice. -/
def ne64GramMat : Matrix (Fin 64) (Fin 64) ℤ :=
  Matrix.of fun i j => symLowerGet ne64GramLower i.val j.val

/-- Exact rescaled top-left `32 × 32` block `G_{Ne_64}[0..31, 0..31] / 3`. -/
def ne64TopLeft32 : Matrix (Fin 32) (Fin 32) ℤ :=
  Matrix.of fun i j => ne64GramMat (Fin.castAdd 32 i) (Fin.castAdd 32 j) / 3

end Paper6Zador
