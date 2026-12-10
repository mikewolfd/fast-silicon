/-
  Paper3CompleteSpec.lean
  =======================
  Frozen challenge signatures for Paper #3 (`research/03-keys-arent-spheres/main.tex`),
  matching `Paper3CompleteProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper3CompleteDefs

open scoped BigOperators Matrix

/-! ### Group 1: Prop. 1 & Lemma 1 (GW Correlated Collision Law & Cone Collapse) -/

theorem gw_exponent_identity_and_bracket (φ Δθ : ℝ) (B : ℕ)
    (hΔ : 0 < Δθ) (hΔφ : Δθ ≤ φ) (hφπ : φ ≤ Real.pi) :
    gwZ φ Δθ = gwPZero φ + 2 * Real.sqrt (gwPPlus φ Δθ * gwPMinus φ Δθ) ∧
    gwExponent φ Δθ = (φ - Real.sqrt (φ ^ 2 - Δθ ^ 2)) / Real.pi ∧
    Δθ ^ 2 / (2 * Real.pi * φ) ≤ gwExponent φ Δθ ∧
    gwExponent φ Δθ ≤ Δθ ^ 2 / (Real.pi * φ) ∧
    Δθ ^ 2 / (Real.pi * φ) ≤ φ / Real.pi ∧
    (gwZ φ Δθ) ^ B ≤ Real.exp (-(B : ℝ) * gwExponent φ Δθ) := by sorry

theorem gw_central_binom_lower_bound (m : ℕ) :
    1 / ((4 * m + 1 : ℕ) : ℝ) ≤ ((Nat.centralBinom m : ℝ) / (2 : ℝ) ^ (2 * m)) ^ 2 := by sorry

theorem gw_cone_chord_angle_identity {d : ℕ} (κ : ℝ) (μ_hat u₁ u₂ : Fin d → ℝ)
    (hμ : p3NormSq μ_hat = 1) (hu₁ : p3NormSq u₁ = 1) (hu₂ : p3NormSq u₂ = 1)
    (ho₁ : p3Dot u₁ μ_hat = 0) (ho₂ : p3Dot u₂ μ_hat = 0) :
    p3NormSq (coneUnit κ μ_hat u₁) = 1 ∧
    p3NormSq (coneUnit κ μ_hat u₂) = 1 ∧
    1 - p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) =
      p3NormSq (fun i => u₁ i - u₂ i) / (2 * (κ ^ 2 + 1)) ∧
    Real.cos (2 * Real.arcsin (p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1)))) =
      p3Dot (coneUnit κ μ_hat u₁) (coneUnit κ μ_hat u₂) ∧
    2 * Real.arcsin (p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1))) / Real.pi ≤
      p3Norm (fun i => u₁ i - u₂ i) / (2 * Real.sqrt (κ ^ 2 + 1)) := by sorry

theorem gw_norm_blindness_reversal_and_decay {k : ℕ} (E : Fin k → ℝ)
    (hE : ∀ m : Fin k, 0 < E m) :
    (∃ q k_star k_rival : Fin 2 → ℝ,
      p3NormSq q = 1 ∧ 0 < p3NormSq k_star ∧ 0 < p3NormSq k_rival ∧
      p3Dot q k_rival < p3Dot q k_star ∧
      p3Dot q k_star / p3Norm k_star < p3Dot q k_rival / p3Norm k_rival) ∧
    Filter.Tendsto (fun B : ℕ => ∑ m : Fin k, Real.exp (-(B : ℝ) * E m))
      Filter.atTop (nhds 0) := by sorry

/-! ### Group 2: Cor. 1 (Query-Weighted Optimal Rank-1 Deflation Axis) -/

theorem query_weighted_axis_orthogonal_factorization {NQ NK d : ℕ}
    (wQ : Fin NQ → ℝ) (qs : Fin NQ → Fin d → ℝ)
    (wK : Fin NK → ℝ) (ks : Fin NK → Fin d → ℝ)
    (e : Fin d → ℝ) (he : p3NormSq e = 1) :
    (∑ i : Fin NQ, wQ i * p3NormSq (perpComponent (qs i) e)) *
      (∑ j : Fin NK, wK j * p3NormSq (perpComponent (ks j) e)) =
      queryWeightedObj (secondMomentMat wQ qs) (secondMomentMat wK ks) e := by sorry

theorem query_weighted_axis_beats_key_only_witness :
    ∃ (SigQ SigK : Matrix (Fin 2) (Fin 2) ℝ) (e_opt e_pc1 : Fin 2 → ℝ),
      SigQᵀ = SigQ ∧ SigKᵀ = SigK ∧
      (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigQ v) ∧
      (∀ v : Fin 2 → ℝ, 0 ≤ quadForm SigK v) ∧
      p3NormSq e_opt = 1 ∧ p3NormSq e_pc1 = 1 ∧
      (∀ v : Fin 2 → ℝ, p3NormSq v = 1 → quadForm SigK v ≤ quadForm SigK e_pc1) ∧
      queryWeightedObj SigQ SigK e_opt < queryWeightedObj SigQ SigK e_pc1 := by sorry

/-! ### Group 3: Thm. 2 (Sign-Rank Spectrum, Gale Polytope, Moment-Curve Collapse & Mills Ratio) -/

theorem forster_k_subset_gram_eigenvalues (N : ℕ) (k M : ℝ)
    (hN : 2 ≤ N) (hM : 0 < M) (hNeq : (N : ℝ) ≠ 2 * k) :
    (∀ j : Fin N,
      (forsterKSubsetGram N k M).mulVec (fun _ => 1) j =
        (M * ((N : ℝ) - 2 * k) ^ 2 / (N : ℝ)) * 1) ∧
    (∀ (v : Fin N → ℝ), (∑ i : Fin N, v i = 0) → ∀ j : Fin N,
      (forsterKSubsetGram N k M).mulVec v j =
        (4 * M * k * ((N : ℝ) - k) / ((N : ℝ) * ((N : ℝ) - 1))) * v j) ∧
    Real.sqrt (M * (N : ℝ) / (M * ((N : ℝ) - 2 * k) ^ 2 / (N : ℝ))) =
      (N : ℝ) / |(N : ℝ) - 2 * k| := by sorry

theorem gale_cyclic_polytope_realizability {N : ℕ} (t : Fin N → ℝ)
    (ht : Function.Injective t) (S : Finset (Fin N)) :
    (∀ j : Fin N, j ∈ S → galePoly t S (t j) = 0) ∧
    (∀ j : Fin N, j ∉ S → galePoly t S (t j) < 0) ∧
    ∃ τ : ℝ, (∀ j : Fin N, j ∈ S → τ < galePoly t S (t j)) ∧
      (∀ j : Fin N, j ∉ S → galePoly t S (t j) < τ) := by sorry

theorem moment_curve_r4_margin_collapse
    (c0 c1 c2 c3 u4 s1 s2 s3 s4 s5 γ : ℝ) (N : ℕ)
    (hord : s1 < s2 ∧ s2 < s3 ∧ s3 < s4 ∧ s4 < s5)
    (hu4 : |u4| ≤ 1) (hγ : 0 ≤ γ) (hN : 5 ≤ N)
    (hL : s5 - s1 ≤ 8 / ((N : ℝ) - 4))
    (h1 : quarticPoly c0 c1 c2 c3 u4 s1 ≤ -γ)
    (h2 : γ ≤ quarticPoly c0 c1 c2 c3 u4 s2)
    (h3 : quarticPoly c0 c1 c2 c3 u4 s3 ≤ -γ)
    (h4 : γ ≤ quarticPoly c0 c1 c2 c3 u4 s4)
    (h5 : quarticPoly c0 c1 c2 c3 u4 s5 ≤ -γ) :
    divDiff4 (quarticPoly c0 c1 c2 c3 u4) s1 s2 s3 s4 s5 = u4 / 2 ∧
    γ ≤ (s5 - s1) ^ 4 / 10 ∧
    γ ≤ (4096 / 10 : ℝ) / ((N : ℝ) - 4) ^ 4 := by sorry

theorem mills_ratio_deriv_lt_gaussian (u : ℝ) :
    HasDerivAt (fun x : ℝ => -(x / (x ^ 2 + 1)) * Real.exp (-(x ^ 2) / 2))
      (((u ^ 4 + 2 * u ^ 2 - 1) / (u ^ 2 + 1) ^ 2) * Real.exp (-(u ^ 2) / 2)) u ∧
    ((u ^ 4 + 2 * u ^ 2 - 1) / (u ^ 2 + 1) ^ 2) * Real.exp (-(u ^ 2) / 2) <
      Real.exp (-(u ^ 2) / 2) := by sorry

/-! ### Group 4: Thm. 3 (Analytical Σ^{-1} Cross-Plane Whitening & Gauss–Markov Optimality) -/

theorem cross_plane_sigma2_inverse_and_psd (ρ : ℝ) (hρ : |ρ| < 1) :
    (sigma2Block ρ)ᵀ = sigma2Block ρ ∧
    sigma2Block ρ * sigma2BlockInv ρ = 1 ∧
    sigma2BlockInv ρ * sigma2Block ρ = 1 ∧
    (∀ x : Fin 2 → ℝ, 0 ≤ quadForm (sigma2Block ρ) x) ∧
    (∀ x : Fin 2 → ℝ, x ≠ 0 → 0 < quadForm (sigma2Block ρ) x) := by sorry

theorem gauss_markov_whitened_optimality {k n : ℕ}
    (Sig SigInv : Matrix (Fin n) (Fin n) ℝ)
    (Φ : Matrix (Fin k) (Fin n) ℝ)
    (Ginv : Matrix (Fin k) (Fin k) ℝ)
    (b : Fin k → ℝ)
    (hSigSym : Sigᵀ = Sig) (hSigInv : Sig * SigInv = 1)
    (hGinv : (Φ * SigInv * Φᵀ) * Ginv = 1)
    (hSigSpd : ∀ v : Fin n → ℝ, v ≠ 0 → 0 < p3Dot v (Sig.mulVec v)) :
    Φ.mulVec (whitenedWeight SigInv Φ Ginv b) = b ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b →
      p3Dot w (Sig.mulVec w) =
        p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) +
        p3Dot (fun i => w i - whitenedWeight SigInv Φ Ginv b i)
          (Sig.mulVec (fun i => w i - whitenedWeight SigInv Φ Ginv b i))) ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b →
      p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) ≤
        p3Dot w (Sig.mulVec w)) ∧
    (∀ w : Fin n → ℝ, Φ.mulVec w = b → w ≠ whitenedWeight SigInv Φ Ginv b →
      p3Dot (whitenedWeight SigInv Φ Ginv b) (Sig.mulVec (whitenedWeight SigInv Φ Ginv b)) <
        p3Dot w (Sig.mulVec w)) := by sorry

/-! ### Group 5: Thm. 4 (Zero-Trig Partial-RoPE Energy Concentration & Subspace Variance) -/

theorem zero_trig_trig_omission_bounds {dr dn : ℕ}
    (q k_pre : Fin dr ⊕ Fin dn → ℝ) (Rr : Matrix (Fin dr) (Fin dr) ℝ)
    (hRr : Rrᵀ * Rr = 1) :
    |∑ i : Fin dr, q (Sum.inl i) *
        (Rr.mulVec (fun j => k_pre (Sum.inl j)) i - k_pre (Sum.inl i))| ≤
      2 * Real.sqrt (∑ i : Fin dr, (q (Sum.inl i)) ^ 2) *
        Real.sqrt (∑ i : Fin dr, (k_pre (Sum.inl i)) ^ 2) ∧
    (∑ i : Fin dr, (q (Sum.inl i)) ^ 2) ≤ splitNormSq q ∧
    (∑ i : Fin dr, (k_pre (Sum.inl i)) ^ 2) ≤ splitNormSq k_pre := by sorry

theorem zero_trig_residual_energy_ratios {N d : ℕ}
    (w : Fin N → ℝ) (δ res : Fin N → Fin d → ℝ)
    (hw : ∀ t : Fin N, 0 ≤ w t)
    (hres : 0 < ∑ t : Fin N, w t * p3NormSq (res t)) :
    (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
      (∑ t : Fin N, w t * p3NormSq (res t)) ≤
      (1 + Real.sqrt ((∑ t : Fin N, w t * p3NormSq (δ t)) /
        (∑ t : Fin N, w t * p3NormSq (res t)))) ^ 2 ∧
    ((∑ t : Fin N, w t * p3Dot (δ t) (res t) = 0) →
      1 ≤ (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
        (∑ t : Fin N, w t * p3NormSq (res t)) ∧
      (∑ t : Fin N, w t * p3NormSq (fun c => δ t c + res t c)) /
        (∑ t : Fin N, w t * p3NormSq (res t)) =
        1 + (∑ t : Fin N, w t * p3NormSq (δ t)) /
          (∑ t : Fin N, w t * p3NormSq (res t))) := by sorry

theorem zero_trig_subspace_variance_collapse (m n κ0 c_perp : ℝ)
    (hm : 0 < m) (hn : 1 < n) (hc : c_perp ^ 2 ≤ 1) :
    (m * (m * n + m - 2) - m * (n - m)) / (n * (n - 1) * (n + 2)) =
      m * (m - 1) / (n * (n - 1)) ∧
    subspaceVarA m n κ0 * (1 - c_perp ^ 2) + subspaceVarB m n * c_perp ^ 2 ≤
      max (subspaceVarA m n κ0) (subspaceVarB m n) := by sorry

/-! ### Group 6: Thm. 5(a)–(b) (Non-Compounding Quantized-KV Error & Group-g Quantization) -/

theorem softmax_tv_le_tanh_osc_div_four {V : ℕ} [NeZero V] (z Δz : Fin V → ℝ) :
    p3TVDist (p3Softmax (fun i => z i + Δz i)) (p3Softmax z) ≤
      Real.tanh (p3Osc Δz / 4) ∧
    Real.tanh (p3Osc Δz / 4) ≤ p3Osc Δz / 4 := by sorry

theorem quant_sketch_noncompounding_error_bound {L d : ℕ} [NeZero L]
    (S : Finset (Fin L)) (hS : S.Nonempty)
    (H : Matrix (Fin d) (Fin d) ℝ) (hH : Hᵀ * H = 1)
    (α εKS εVS : ℝ) (hα : 0 < α) (hεK : 0 ≤ εKS) (hεV : 0 ≤ εVS)
    (q : Fin d → ℝ) (K V δK δV : Fin L → Fin d → ℝ)
    (hδK : ∀ j ∈ S, p3Norm (δK j) ≤ εKS)
    (hδV : ∀ j ∈ S, p3Norm (δV j) ≤ εVS) :
    p3Norm (fun c =>
      Hᵀ.mulVec
        (weightedVecSum
          (restrictedSoftmax S (fun j => α * p3Dot (H.mulVec q) (fun i => H.mulVec (K j) i + δK j i)))
          (fun j i => H.mulVec (V j) i + δV j i)) c -
      weightedVecSum (p3Softmax (fun j => α * p3Dot q (K j))) V c) ≤
      tailMass S (fun j => α * p3Dot q (K j)) * vecDiamOn Finset.univ Finset.univ_nonempty V +
      Real.tanh (oscOn S hS (fun j => α * p3Dot (H.mulVec q) (δK j)) / 4) *
        vecDiamOn S hS V +
      εVS ∧
    Real.tanh (oscOn S hS (fun j => α * p3Dot (H.mulVec q) (δK j)) / 4) ≤
      (α / 2) * p3Norm q * εKS := by sorry

theorem group_affine_quantization_l2_bound {B g : ℕ} (hg : 0 < g) (b : ℕ) (hb : 1 ≤ b)
    (xH δx : Fin B → Fin g → ℝ) (M_inf : ℝ) (hM : 0 ≤ M_inf)
    (hinf : ∀ r : Fin B, ∀ i : Fin g, |xH r i| ≤ M_inf)
    (hquant : ∀ r : Fin B, ∀ i : Fin g,
      |δx r i| ≤
        (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
          Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) /
        (2 * ((2 : ℝ) ^ b - 1))) :
    (∑ r : Fin B, ∑ i : Fin g, (δx r i) ^ 2) ≤
      ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) *
        ∑ r : Fin B,
          (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
            Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) ^ 2 ∧
    ((g : ℝ) / (4 * ((2 : ℝ) ^ b - 1) ^ 2)) *
      ∑ r : Fin B,
        (Finset.univ.sup' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r) -
          Finset.univ.inf' (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hg)) (xH r)) ^ 2 ≤
      (((B * g : ℕ) : ℝ) / ((2 : ℝ) ^ b - 1) ^ 2) * M_inf ^ 2 := by sorry

/-! ### Group 7: Prop. 2(b) (Wall B B-Bit Spherical-Cap Covering-Radius Floor) -/

theorem wall_b_spherical_cap_covering_floor (d B : ℕ) (hd : 3 ≤ d) (r : ℝ)
    (hr0 : 0 < r) (hr2 : r < 2) :
    (∫ θ in (0 : ℝ)..(2 * Real.arcsin (r / 2)), (Real.sin θ) ^ (d - 2)) ≤
      r ^ (d - 1) / ((d - 1 : ℕ) : ℝ) ∧
    Real.pi / ((d - 1 : ℕ) : ℝ) ≤ (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ∧
    (∫ θ in (0 : ℝ)..(2 * Real.arcsin (r / 2)), (Real.sin θ) ^ (d - 2)) /
      (∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ (d - 2)) ≤ r ^ (d - 1) / Real.pi ∧
    (2 : ℝ) ^ B * (((2 : ℝ) ^ (-(B : ℝ) / ((d - 1 : ℕ) : ℝ))) ^ (d - 1) / Real.pi) =
      1 / Real.pi ∧
    1 / Real.pi < 1 := by sorry
