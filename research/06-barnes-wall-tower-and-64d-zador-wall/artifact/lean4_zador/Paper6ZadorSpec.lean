/-
  Paper6ZadorSpec.lean
  ====================
  Frozen challenge signatures (17 theorems) for Paper #6
  (`research/06-barnes-wall-tower-and-64d-zador-wall/`):
    - Group 1 (Theorem 2): Barnes–Wall pair spectrum (m = 3..7), 7-design closure,
      uniqueness & norm-40 obstruction, (R_32, R_48) table moment closure & B_H harmonic
      invariant collapse, and truncated q-series identities in M_{32}^+(Gamma_0(2)) &
      M_{32}^{(3,+)}(Gamma_0(3)).
    - Group 2 (Theorem 3): Sound 128-bit outward-rounded integer interval engine,
      Bernstein/Prékopa–Leindler calculus, unconditional probability-space Dawson–Sankoff /
      Chung–Erdős / 2-variable Boros–Prékopa bounds, and zero-MC lower bounds for
      BW_64 (>= 0.062240544 > 0.0621605935 > G_CS(64)), BW_128 (unconditional monotone
      >= 0.060495 > 0.0604521865 > G_Liu(128) > 0.0604154013 > G(B_128), Prékopa–Leindler
      >= 0.060579, plus volume-scaling lemma), unbundled 64D sub-Poisson all-shell E_1 < 1
      bounds, N_64^(2) (>= 0.061763 > 0.0617619195 > G_Liu(64)), and Ne_64 (>= 0.061689 >
      0.0616859929 > G(B_64)), with G(B_64) & G(B_128) formally anchored to `unitBallVolEven`.
    - Group 3 (Theorem 4): 64D algebraic landscape certificates — universal BW tower det,
      64/64 BW_64 generator columns in Lambda_6, Z_4-Preparata Hensel lift & Minkowski
      collapse witness 32 -> 8, exhaustive eBCH[64,51,6]^perp (2^13), K_6 (4^6), and
      eBCH[64,16,24] (2^16) enumerations + exact MacWilliams divisibility + ratio 31/15 +
      Schur-square escape + Construction C* center-density ratio 3^32 / 2^45 > 52, and
      Nebe's Ne_64 Gram matrix (even 3-elementary level-3, SPD, det = 3^32, basis diagonal
      norms in [12, 18] with min 12, and top-left 32x32 block TL/3 unimodular).

  Matches `Paper6ZadorProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper6ZadorDefs
import Paper6ZadorInterval

open scoped BigOperators Matrix
open Paper6Zador

/-! ### Group 1: Theorem 2 — All-m Barnes–Wall Pair Spectrum, 7-Design Closure & Modular Rings -/

theorem qBinom2_mul_denom (m k : ℕ) (hk : k ≤ m) :
    qBinom2 m k * (∏ i ∈ Finset.Icc 1 k, (2 ^ i - 1)) =
      ∏ i ∈ Finset.Icc 1 k, (2 ^ (m - i + 1) - 1) ∧
    qBinom2 m (m - k) = qBinom2 m k := by sorry

theorem bw_m3_to_m7_pair_spectrum_and_7design :
    (bwTau 3 = 240 ∧ bwPairCount 3 1 = 56 ∧ bwZeroPairCount 3 = 126 ∧
      Satisfies7DesignBW 8 240 56 0 0 126) ∧
    (bwTau 4 = 4320 ∧ bwPairCount 4 1 = 280 ∧ bwPairCount 4 2 = 1024 ∧
      bwZeroPairCount 4 = 1710 ∧ Satisfies7DesignBW 16 4320 280 1024 0 1710) ∧
    (bwTau 5 = 146880 ∧ bwPairCount 5 1 = 1240 ∧ bwPairCount 5 2 = 31744 ∧
      bwZeroPairCount 5 = 80910 ∧ Satisfies7DesignBW 32 146880 1240 31744 0 80910) ∧
    (bwTau 6 = 9694080 ∧ bwPairCount 6 1 = 5208 ∧ bwPairCount 6 2 = 666624 ∧
      bwPairCount 6 3 = 2 ^ 21 ∧ bwZeroPairCount 6 = 4156110 ∧
      Satisfies7DesignBW 64 9694080 5208 666624 (2 ^ 21) 4156110) ∧
    (bwTau 7 = 1260230400 ∧ bwPairCount 7 1 = 21336 ∧ bwPairCount 7 2 = 12094464 ∧
      bwPairCount 7 3 = 266338304 ∧ bwZeroPairCount 7 = 703322190 ∧
      Satisfies7DesignBW 128 1260230400 21336 12094464 266338304 703322190) := by sorry

theorem bw64_bw128_7design_unique_and_norm40_obstruction :
    (∀ n1 n2 n3 n0 : ℚ, Satisfies7DesignBW 64 9694080 n1 n2 n3 n0 →
      n1 = 5208 ∧ n2 = 666624 ∧ n3 = (2 ^ 21 : ℚ) ∧ n0 = 4156110) ∧
    (∀ n1 n2 n3 n0 : ℚ, Satisfies7DesignBW 128 1260230400 n1 n2 n3 n0 →
      n1 = 21336 ∧ n2 = 12094464 ∧ n3 = 266338304 ∧ n0 = 703322190) ∧
    (∀ n38 : ℤ, ¬(8 ∣ n38) →
      ¬ ∃ n1 n2 n3 n0 : ℤ,
        2 + 2 * ((n1 : ℚ) + n2 + n3 + n38) + n0 = 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 4) + 2 * (n2 : ℚ) * (1 / 16) +
          2 * (n3 : ℚ) * (1 / 64) + 2 * (n38 : ℚ) * (9 / 64) = sphereMoment2 64 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 16) + 2 * (n2 : ℚ) * (1 / 256) +
          2 * (n3 : ℚ) * (1 / 4096) + 2 * (n38 : ℚ) * (81 / 4096) = sphereMoment4 64 9694080 ∧
        2 + 2 * (n1 : ℚ) * (1 / 64) + 2 * (n2 : ℚ) * (1 / 4096) +
          2 * (n3 : ℚ) * (1 / 262144) + 2 * (n38 : ℚ) * (729 / 262144) = sphereMoment6 64 9694080) := by sorry

theorem bw64_r32_r48_table_moments_and_bh_invariant_collapse :
    ((bw64CrossR32R48 0 : ℚ) + 2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) = 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) =
      sphereMoment2 64 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) ^ 2 =
      sphereMoment4 64 89754255360) ∧
    (2 * ∑ k ∈ Finset.Icc 1 6, (bw64CrossR32R48 k : ℚ) * ((k : ℚ) ^ 2 / 96) ^ 3 =
      sphereMoment6 64 89754255360) ∧
    (9694080 * bw64CrossR32R48 4 = 89754255360 * 13338) ∧
    (∀ x : Fin 64 → ℚ, applyBH64 (applyBH64 x) = x ∧ symP2 (applyBH64 x) = symP2 x) ∧
    (∀ j : Fin 64,
      (∀ i : Fin 64, (applyBH64 (fun r => (bwGen 5 r j : ℚ)) i).den = 1) ∧
      inLambda6 (fun i => (applyBH64 (fun r => (bwGen 5 r j : ℚ)) i).num) = true) ∧
    (∀ a b : ℚ,
      (∀ x : Fin 64 → ℚ,
        a * symP4 (applyBH64 x) + b * symP22 (applyBH64 x) = a * symP4 x + b * symP22 x) →
      b = 2 * a ∧ ∀ x : Fin 64 → ℚ, a * symP4 x + b * symP22 x = a * symP2 x ^ 2) ∧
    (∀ a b c : ℚ,
      (∀ x : Fin 64 → ℚ,
        a * symP6 (applyBH64 x) + b * symP42 (applyBH64 x) + c * symP222 (applyBH64 x) =
          a * symP6 x + b * symP42 x + c * symP222 x) →
      b = 3 * a ∧ c = 6 * a ∧
      ∀ x : Fin 64 → ℚ,
        a * symP6 x + b * symP42 x + c * symP222 x = a * symP2 x ^ 3) := by sorry

theorem modular_qseries_bw64_n64_ne64 :
    (qSmul 5 (qPow 12 (thetaD4 12) 2) =
      qAdd 12 (eisensteinE4 12) (qSmul 4 (qSubst 2 12 (eisensteinE4 12)))) ∧
    (qSmul 10 (qPow 12 (theta2Mod3 12) 2) =
      qAdd 12 (eisensteinE4 12) (qSmul 9 (qSubst 3 12 (eisensteinE4 12)))) ∧
    (qCoeff (bw16Theta 3) 0 = 1 ∧ qCoeff (bw16Theta 3) 1 = 0 ∧
      qCoeff (bw16Theta 3) 2 = 4320 ∧ qCoeff (bw16Theta 3) 3 = 61440) ∧
    (qCoeff (k12Theta 3) 0 = 1 ∧ qCoeff (k12Theta 3) 1 = 0 ∧
      qCoeff (k12Theta 3) 2 = 756 ∧ qCoeff (k12Theta 3) 3 = 4032) ∧
    (qCoeff (bw64Theta 8) 0 = 1 ∧ qCoeff (bw64Theta 8) 1 = 0 ∧
      qCoeff (bw64Theta 8) 2 = 0 ∧ qCoeff (bw64Theta 8) 3 = 0 ∧
      qCoeff (bw64Theta 8) 4 = 9694080 ∧ qCoeff (bw64Theta 8) 5 = 0 ∧
      qCoeff (bw64Theta 8) 6 = 89754255360 ∧
      qCoeff (bw64Theta 8) 7 = 10164979630080 ∧
      qCoeff (bw64Theta 8) 8 = 639876527832960) ∧
    (qCoeff (n64Theta 7) 0 = 1 ∧ qCoeff (n64Theta 7) 1 = 0 ∧
      qCoeff (n64Theta 7) 2 = 0 ∧ qCoeff (n64Theta 7) 3 = 0 ∧
      qCoeff (n64Theta 7) 4 = 0 ∧ qCoeff (n64Theta 7) 5 = 310210560 ∧
      qCoeff (n64Theta 7) 6 = 85566412800 ∧
      qCoeff (n64Theta 7) 7 = 10193519001600) ∧
    (qCoeff (ne64Theta 8) 0 = 1 ∧ qCoeff (ne64Theta 8) 1 = 0 ∧
      qCoeff (ne64Theta 8) 2 = 0 ∧ qCoeff (ne64Theta 8) 3 = 0 ∧
      qCoeff (ne64Theta 8) 4 = 0 ∧ qCoeff (ne64Theta 8) 5 = 0 ∧
      qCoeff (ne64Theta 8) 6 = 138458880 ∧
      qCoeff (ne64Theta 8) 7 = 15482327040 ∧
      qCoeff (ne64Theta 8) 8 = 973804265280) ∧
    ((2 : ℚ) ^ 16 < (3 : ℚ) ^ 16 ∧ (3 : ℚ) ^ 16 < (25 / 8 : ℚ) ^ 16) := by sorry

/-! ### Group 2: Theorem 3 — Sound Interval Engine, Probability Bounds & Zero-MC Zador Bounds -/

theorem iv_engine_core_sound :
    (∀ {x y : ℝ} {a b : Iv}, Iv.Contains x a → Iv.Contains y b → Iv.Contains (x + y) (Iv.add a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, Iv.Contains x a → Iv.Contains y b → Iv.Contains (x - y) (Iv.sub a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, 0 ≤ a.1 → 0 ≤ b.1 → Iv.Contains x a → Iv.Contains y b →
      Iv.Contains (x * y) (Iv.mulNonneg a b)) ∧
    (∀ {x y : ℝ} {a b : Iv}, 0 < b.1 → Iv.Contains x a → Iv.Contains y b →
      Iv.Contains (x / y) (Iv.divPos a b)) ∧
    (∀ {x : ℝ} {a : Iv}, 0 ≤ a.1 → Iv.Contains x a → Iv.Contains (Real.sqrt x) (Iv.sqrtNonneg a)) ∧
    (∀ {x : ℝ} {a : Iv} (e : ℕ), 0 ≤ a.1 → Iv.Contains x a → Iv.Contains (x ^ e) (Iv.powNonneg a e)) ∧
    (∀ (q mPairs : ℕ), 1 ≤ q →
      Iv.Contains (Real.arctan (1 / (q : ℝ))) (Iv.atanInvQ q mPairs)) ∧
    Iv.Contains Real.pi Iv.pi ∧
    ((314159265358979323846 / 10 ^ 20 : ℝ) < Real.pi ∧
      Real.pi < (314159265358979323847 / 10 ^ 20 : ℝ)) ∧
    (∀ {z : ℝ} {zIv : Iv}, 0 ≤ zIv.1 → zIv.2 ≤ (2 : ℤ) ^ 16 * IV_SCALE →
      Iv.Contains z zIv → Iv.Contains (sinhOverZ z) (Iv.sinhOverZNonneg zIv)) := by sorry

theorem sphereCapI_bernstein_and_p2_calculus :
    (∀ (m : ℕ) (t : ℝ), sphereCapI m t = (1 - t) ^ (m + 1) * bernsteinSm m t) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ (t : ℝ),
      (2 * (m : ℝ) + 1) * sphereCapI m t =
        2 * (m : ℝ) * sphereCapI (m - 1) t - t * (1 - t ^ 2) ^ m) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ {cosA ξ : ℝ}, 0 < cosA → cosA < 1 → 0 ≤ ξ → ξ < cosA →
      HasDerivAt (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA))
        (p2MarginalDeriv m (Real.sqrt (1 - cosA ^ 2) / cosA) cosA ξ) ξ) ∧
    (∀ (m : ℕ), 1 ≤ m → ∀ {cosA : ℝ}, 0 < cosA → cosA < 1 →
      AntitoneOn (p2Marginal m (Real.sqrt (1 - cosA ^ 2) / cosA)) (Set.Icc (0 : ℝ) cosA)) ∧
    (∀ {f : ℝ → ℝ} {a b f' : ℝ}, a < b → ContinuousOn f (Set.Icc a b) →
      (∀ x ∈ Set.Ico a b, 0 < f x) →
      ConcaveOn ℝ (Set.Ico a b) (fun x => Real.log (f x)) →
      HasDerivAt f f' ((a + b) / 2) →
      ∫ x in a..b, f x ≤ f ((a + b) / 2) * (b - a) *
        sinhOverZ (|f' / f ((a + b) / 2)| * ((b - a) / 2))) := by sorry

theorem dawson_sankoff_chung_erdos_boros_prekopa
    {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω)
    [MeasureTheory.IsProbabilityMeasure μ]
    {ι₁ ι₂ : Type*} [Fintype ι₁] [Fintype ι₂] [DecidableEq ι₁] [DecidableEq ι₂]
    (A : ι₁ → Set Ω) (hA : ∀ i, MeasurableSet (A i))
    (B : ι₂ → Set Ω) (hB : ∀ j, MeasurableSet (B j)) :
    let E1A := ∑ i : ι₁, (μ (A i)).toReal
    let E2A := (∑ i : ι₁, ∑ j : ι₁, if i ≠ j then (μ (A i ∩ A j)).toReal else 0) / 2
    let E1B := ∑ j : ι₂, (μ (B j)).toReal
    let E2B := (∑ i : ι₂, ∑ j : ι₂, if i ≠ j then (μ (B i ∩ B j)).toReal else 0) / 2
    let E2AB := ∑ i : ι₁, ∑ j : ι₂, (μ (A i ∩ B j)).toReal
    let PuA := (μ (⋃ i : ι₁, A i)).toReal
    let PuAB := (μ ((⋃ i : ι₁, A i) ∪ (⋃ j : ι₂, B j))).toReal
    (∀ k : ℕ, 1 ≤ k →
      (2 / ((k : ℝ) + 1)) * E1A - (2 / ((k : ℝ) * ((k : ℝ) + 1))) * E2A ≤ PuA) ∧
    (0 < E1A + 2 * E2A → E1A ^ 2 / (E1A + 2 * E2A) ≤ PuA) ∧
    (∀ α₁ α₂ β₁₁ β₂₂ β₁₂ : ℝ,
      (∀ n₁ n₂ : ℕ,
        α₁ * (n₁ : ℝ) + α₂ * (n₂ : ℝ) -
          β₁₁ * ((n₁ : ℝ) * ((n₁ : ℝ) - 1) / 2) -
          β₂₂ * ((n₂ : ℝ) * ((n₂ : ℝ) - 1) / 2) -
          β₁₂ * ((n₁ : ℝ) * (n₂ : ℝ)) ≤ (if 0 < n₁ + n₂ then (1 : ℝ) else 0)) →
      α₁ * E1A + α₂ * E1B - β₁₁ * E2A - β₂₂ * E2B - β₁₂ * E2AB ≤ PuAB) := by sorry

theorem bw64_zero_mc_lb_062240544
    (M : VoronoiCDFModel 32)
    (hSpec : HasMinimalShellSpectrum 32 M 9694080 (Real.sqrt (Real.sqrt 2))
      [((1 / 2 : ℚ), 5208), ((1 / 4 : ℚ), 666624), ((1 / 8 : ℚ), 2 ^ 21),
       ((0 : ℚ), 4156110),
       ((-(1 / 8) : ℚ), 2 ^ 21), ((-(1 / 4) : ℚ), 666624), ((-(1 / 2) : ℚ), 5208)])
    (hLC : ∀ c ∈ ([1 / 2, 1 / 4, 1 / 8, 0, -(1 / 8), -(1 / 4), -(1 / 2)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (62240544 / 1000000000 : ℝ) ≤ M.G ∧
    (∃ g, IsLiuBoundEven 32 g) ∧
    (∀ g, IsLiuBoundEven 32 g → g < (617619195 / 10000000000 : ℝ)) ∧
    (617619195 / 10000000000 : ℝ) < (62240544 / 1000000000 : ℝ) := by sorry

theorem bw128_zero_mc_lb_and_vol_scaling_lemma
    (M : VoronoiCDFModel 64)
    (hSpec : HasMinimalShellSpectrum 64 M 1260230400 (Real.sqrt 2)
      [((1 / 2 : ℚ), 21336), ((1 / 4 : ℚ), 12094464), ((1 / 8 : ℚ), 266338304),
       ((0 : ℚ), 703322190),
       ((-(1 / 8) : ℚ), 266338304), ((-(1 / 4) : ℚ), 12094464), ((-(1 / 2) : ℚ), 21336)]) :
    ((60495 / 1000000 : ℝ) ≤ M.G ∧
      (∀ t : ℝ, 0 ≤ t → unitBallVolEven 64 * t ^ 64 = 1 →
        (7854002159151 / 10 ^ 12 : ℝ) < t ∧ t < (7854002159152 / 10 ^ 12 : ℝ) ∧
        t / 130 < (604154013 / 10000000000 : ℝ)) ∧
      (∃ g, IsLiuBoundEven 64 g) ∧
      (∀ g, IsLiuBoundEven 64 g → g < (604521865 / 10000000000 : ℝ)) ∧
      (604154013 / 10000000000 : ℝ) < (604521865 / 10000000000 : ℝ) ∧
      (604521865 / 10000000000 : ℝ) < (60495 / 1000000 : ℝ)) ∧
    ((∀ c ∈ ([1 / 2, 1 / 4, 1 / 8, 0, -(1 / 8), -(1 / 4), -(1 / 2)] : List ℝ),
      PrekopaLogConcave 62 c) →
      (60579 / 1000000 : ℝ) ≤ M.G) ∧
    (∀ (n : ℕ), 2 ≤ n → ∀ (ε : ℝ), 0 ≤ ε → ε ≤ 1 / 4 →
      (1 - ε) ^ (-(2 : ℝ) / (n : ℝ)) - 1 ≤ (3 / (n : ℝ)) * ε) := by sorry

theorem sub_poisson_64d_all_shell_e1_bounds :
    ∀ t : ℝ, 0 ≤ t → unitBallVolEven 32 * t ^ 32 = 1 →
      ((40712755249687 / 10 ^ 13 : ℝ) < t ∧ t < (40712755249688 / 10 ^ 13 : ℝ)) ∧
      (t / 66 < (616859929 / 10000000000 : ℝ)) ∧
      (∀ k : ℕ, 15 ≤ k →
        p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t) = 0) ∧
      ((∑ k ∈ Finset.Icc 6 14,
        (qCoeff (ne64Theta 14) k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 3)) / Real.sqrt t)) < 976 / 1000) ∧
      (∀ k : ℕ, 12 ≤ k →
        p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t) = 0) ∧
      ((∑ k ∈ Finset.Icc 5 11,
        (qCoeff (n64Theta 11) k : ℝ) *
          p1SphereEven 32 (Real.sqrt ((k : ℝ) / (2 * Real.sqrt 2)) / Real.sqrt t)) < 975 / 1000) := by sorry

theorem n64_2modular_zero_mc_beats_gliu64
    (M_n64 : VoronoiCDFModel 32)
    (hN64 : HasMinimalShellDesignBound 32 M_n64 310210560
      (Real.sqrt ((5 / 2 : ℝ) / Real.sqrt 2))
      [(1 / 10 : ℚ), 2 / 10, 3 / 10, 4 / 10, 5 / 10] N64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 10, -(1 / 10), 2 / 10, -(2 / 10), 3 / 10, -(3 / 10),
                    4 / 10, -(4 / 10), 5 / 10, -(5 / 10)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (61763 / 1000000 : ℝ) ≤ M_n64.G ∧
    (∃ g, IsLiuBoundEven 32 g) ∧
    (∀ g, IsLiuBoundEven 32 g → g < (617619195 / 10000000000 : ℝ)) ∧
    (617619195 / 10000000000 : ℝ) < (61763 / 1000000 : ℝ) := by sorry

theorem ne64_3modular_zero_mc_beats_gb64
    (M_ne64 : VoronoiCDFModel 32)
    (hNe64 : HasMinimalShellDesignBound 32 M_ne64 138458880
      (Real.sqrt (Real.sqrt 3))
      [(1 / 12 : ℚ), 2 / 12, 3 / 12, 4 / 12, 5 / 12, 6 / 12] Ne64DesignConstraint)
    (hLC : ∀ c ∈ ([0, 1 / 12, -(1 / 12), 2 / 12, -(2 / 12), 3 / 12, -(3 / 12),
                    4 / 12, -(4 / 12), 5 / 12, -(5 / 12), 6 / 12, -(6 / 12)] : List ℝ),
      PrekopaLogConcave 30 c) :
    (61689 / 1000000 : ℝ) ≤ M_ne64.G ∧
    (∀ t : ℝ, 0 ≤ t → unitBallVolEven 32 * t ^ 32 = 1 →
      t / 66 < (616859929 / 10000000000 : ℝ)) ∧
    (616859929 / 10000000000 : ℝ) < (61689 / 1000000 : ℝ) := by sorry

/-! ### Group 3: Theorem 4 — 64D Algebraic Landscape Certificates -/

theorem bw_tower_det_and_bw64_cols_in_lambda6 :
    (∀ k : ℕ, Matrix.det (bwGen k) = (2 : ℤ) ^ (k * 2 ^ (k - 1))) ∧
    Matrix.det (bwGen 5) = (2 : ℤ) ^ 80 ∧
    (∀ j : Fin 64, inLambda6 (fun i => bwGen 5 i j) = true) := by sorry

theorem pz4_hensel_and_minkowski_collapse_32_to_8 :
    polyPowModZ4 [0, 1] 31 pz4HenselPoly = [1, 0, 0, 0, 0] ∧
    ∃ (v_bw : Fin 64 → ℤ) (p1_w p2_w : ℕ),
      inLambda6 v_bw = true ∧
      inPZ4 p1_w = true ∧
      inPZ4 p2_w = true ∧
      (fun i : Fin 64 => v_bw i + 2 * (if ((p1_w >>> i.val) &&& 1) == 1 then 1 else 0)) ≠
        (fun i : Fin 64 => 2 * (if ((p2_w >>> i.val) &&& 1) == 1 then 1 else 0)) ∧
      (∑ i : Fin 64,
        ((v_bw i + 2 * (if ((p1_w >>> i.val) &&& 1) == 1 then 1 else 0)) -
          2 * (if ((p2_w >>> i.val) &&& 1) == 1 then 1 else 0)) ^ 2) = 8 := by sorry

theorem ebch_k6_codes_ratio_31_15_and_cstar_density :
    (let hist51 := (List.range (2 ^ 13)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let word := (List.range 13).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch51DualGens.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) (0, 0, 0, 0, 0, 0, 0, 0);
      hist51 = (1, 336, 2688, 2142, 2688, 336, 1, 0)) ∧
    (let histK6 := (List.range (4 ^ 6)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let (c0, c28, c32, c36, c64, cOth) := acc
        match k6WordLeeWeight m with
        | 0  => (c0 + 1, c28, c32, c36, c64, cOth)
        | 28 => (c0, c28 + 1, c32, c36, c64, cOth)
        | 32 => (c0, c28, c32 + 1, c36, c64, cOth)
        | 36 => (c0, c28, c32, c36 + 1, c64, cOth)
        | 64 => (c0, c28, c32, c36, c64 + 1, cOth)
        | _  => (c0, c28, c32, c36, c64, cOth + 1)) (0, 0, 0, 0, 0, 0);
      histK6 = (1, 1984, 126, 1984, 1, 0)) ∧
    (let dist51 := [(0, 1), (24, 336), (28, 2688), (32, 2142), (36, 2688), (40, 336), (64, 1)];
     let distK6 := [(0, 1), (28, 1984), (32, 126), (36, 1984), (64, 1)];
      (∀ k ∈ ([0, 1, 2, 3, 4, 5, 6] : List ℕ),
        macwilliamsTotal dist51 ∣ macwilliamsNum 64 k dist51 ∧
        macwilliamsTotal distK6 ∣ macwilliamsNum 64 k distK6) ∧
      macwilliamsCoeff 64 0 dist51 = 1 ∧
      macwilliamsCoeff 64 1 dist51 = 0 ∧
      macwilliamsCoeff 64 2 dist51 = 0 ∧
      macwilliamsCoeff 64 3 dist51 = 0 ∧
      macwilliamsCoeff 64 4 dist51 = 0 ∧
      macwilliamsCoeff 64 5 dist51 = 0 ∧
      macwilliamsCoeff 64 6 dist51 = 20160 ∧
      macwilliamsCoeff 64 0 distK6 = 1 ∧
      macwilliamsCoeff 64 1 distK6 = 0 ∧
      macwilliamsCoeff 64 2 distK6 = 0 ∧
      macwilliamsCoeff 64 3 distK6 = 0 ∧
      macwilliamsCoeff 64 4 distK6 = 0 ∧
      macwilliamsCoeff 64 5 distK6 = 0 ∧
      macwilliamsCoeff 64 6 distK6 = 41664 ∧
      ((macwilliamsCoeff 64 6 distK6 : ℚ) / (macwilliamsCoeff 64 6 dist51 : ℚ) = 31 / 15)) ∧
    (let hist16 := (List.range (2 ^ 16)).foldl (fun (acc : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) m =>
        let word := (List.range 16).foldl (fun w j =>
          if ((m >>> j) &&& 1) == 1 then w ^^^ ebch16Gens.getD j 0 else w) 0
        let (c0, c24, c28, c32, c36, c40, c64, cOth) := acc
        match popcount64 word with
        | 0  => (c0 + 1, c24, c28, c32, c36, c40, c64, cOth)
        | 24 => (c0, c24 + 1, c28, c32, c36, c40, c64, cOth)
        | 28 => (c0, c24, c28 + 1, c32, c36, c40, c64, cOth)
        | 32 => (c0, c24, c28, c32 + 1, c36, c40, c64, cOth)
        | 36 => (c0, c24, c28, c32, c36 + 1, c40, c64, cOth)
        | 40 => (c0, c24, c28, c32, c36, c40 + 1, c64, cOth)
        | 64 => (c0, c24, c28, c32, c36, c40, c64 + 1, cOth)
        | _  => (c0, c24, c28, c32, c36, c40, c64, cOth + 1)) (0, 0, 0, 0, 0, 0, 0, 0);
      hist16 = (1, 5040, 12544, 30366, 12544, 5040, 1, 0)) ∧
    (∀ g ∈ ebch16Gens, ∀ h ∈ ebch51DualGens, popcount64 (g &&& h) % 2 = 0) ∧
    (∃ g1 ∈ ebch16Gens, ∃ g2 ∈ ebch16Gens, ∃ h ∈ ebch51DualGens,
      popcount64 ((g1 &&& g2) &&& h) % 2 = 1) ∧
    (let dCstar : ℕ := min 24 (min (4 * 6) 32);
     let covolCstar : ℚ := (2 : ℚ) ^ 129 / ((2 : ℚ) ^ 16 * ((2 : ℚ) ^ 64 / 4096));
     let deltaCstar : ℚ := ((dCstar : ℚ) / 4) ^ 32 / covolCstar;
     let deltaBW64 : ℚ := ((32 : ℚ) / 4) ^ 32 / (2 : ℚ) ^ 80;
      deltaCstar / deltaBW64 = (3 : ℚ) ^ 32 / (2 : ℚ) ^ 45 ∧
      (52 : ℚ) < deltaCstar / deltaBW64) := by sorry

theorem ne64_gram_3elementary_level3_spd_det_and_tl32 :
    ne64GramMatᵀ = ne64GramMat ∧
    (∀ i : Fin 64, 2 ∣ ne64GramMat i i ∧ 12 ≤ ne64GramMat i i ∧ ne64GramMat i i ≤ 18) ∧
    (∃ i : Fin 64, ne64GramMat i i = 12) ∧
    (∀ x : Fin 64 → ℚ, x ≠ 0 →
      0 < ∑ i : Fin 64, ∑ j : Fin 64, x i * (ne64GramMat i j : ℚ) * x j) ∧
    Matrix.det ne64GramMat = (3 : ℤ) ^ 32 ∧
    (∃ G3 : Matrix (Fin 64) (Fin 64) ℤ,
      G3ᵀ = G3 ∧
      (∀ i : Fin 64, 2 ∣ G3 i i) ∧
      ne64GramMat * G3 = (3 : ℤ) • (1 : Matrix (Fin 64) (Fin 64) ℤ)) ∧
    (∀ i j : Fin 32, 3 ∣ ne64GramMat (Fin.castAdd 32 i) (Fin.castAdd 32 j)) ∧
    Matrix.det ne64TopLeft32 = 1 := by sorry
