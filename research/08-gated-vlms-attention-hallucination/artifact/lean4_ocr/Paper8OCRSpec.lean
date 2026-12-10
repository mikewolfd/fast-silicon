/-
  Paper8OCRSpec.lean
  ==================
  Frozen challenge signatures for Paper #8 (Gated OCR VLMs, Emitted-Token Blindness,
  Single-Head Softmax TV Perturbation, Exact Split-Conformal Risk Control `+B/(n+1)`,
  and Async ANE Overlap Latency Roofline / Spatial Conservation).

  Matches `Paper8OCRProofs.lean` declaration-for-declaration up to `:=`.
-/

import Paper8OCRDefs

open scoped BigOperators

/-! ### Group 1: Emitted-Token Blindness (Theorem 1 Parts 1–3 & Corollary 1.2) -/

theorem le_cam_silent_recall_floor {N : ℕ} (P₀ Q φ : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hφ0 : ∀ i : Fin N, 0 ≤ φ i) (hφ1 : ∀ i : Fin N, φ i ≤ 1)
    (htv : p8TVDist Q P₀ ≤ η) :
    (∑ i : Fin N, Q i * φ i) ≤ min 1 ((∑ i : Fin N, P₀ i * φ i) + η) := by sorry

theorem emitted_token_blindness_auroc_ceiling {N : ℕ} (s P₀ Q : Fin N → ℝ) (η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hQ : p8IsProbDist Q)
    (hη1 : η ≤ 1) (htv : p8TVDist Q P₀ ≤ η) :
    aurocScore s P₀ Q ≤ (1 / 2 : ℝ) + η - η ^ 2 / 2 := by sorry

theorem emitted_token_blindness_3point_attainment (η : ℝ) (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    p8IsProbDist (![0, 1 - η, η] : Fin 3 → ℝ) ∧
    p8IsProbDist (![η, 1 - η, 0] : Fin 3 → ℝ) ∧
    p8TVDist (![η, 1 - η, 0] : Fin 3 → ℝ) ![0, 1 - η, η] = η ∧
    aurocScore (![2, 1, 0] : Fin 3 → ℝ) ![0, 1 - η, η] ![η, 1 - η, 0] =
      (1 / 2 : ℝ) + η - η ^ 2 / 2 := by sorry

theorem emitted_token_blindness_mixture_ceiling {N : ℕ}
    (s P₀ P₁_vis P₁_sil : Fin N → ℝ) (π_sil η : ℝ)
    (hP₀ : p8IsProbDist P₀) (hPv : p8IsProbDist P₁_vis) (hPs : p8IsProbDist P₁_sil)
    (hπ0 : 0 ≤ π_sil) (hπ1 : π_sil ≤ 1) (hη1 : η ≤ 1)
    (htv : p8TVDist P₁_sil P₀ ≤ η) :
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) =
      (1 - π_sil) * aurocScore s P₀ P₁_vis + π_sil * aurocScore s P₀ P₁_sil ∧
    aurocScore s P₀ (fun i => (1 - π_sil) * P₁_vis i + π_sil * P₁_sil i) ≤
      1 - (π_sil / 2) * (1 - η) ^ 2 := by sorry

theorem emitted_token_blindness_fpr_and_escalation_floor
    (π_sil p_err R TPR_vis TPR_sil β η : ℝ)
    (hπ : 0 < π_sil) (hπ1 : π_sil ≤ 1) (hp0 : 0 ≤ p_err) (hp1 : p_err ≤ 1)
    (hR : R = (1 - π_sil) * TPR_vis + π_sil * TPR_sil)
    (hvis : TPR_vis ≤ 1) (hsil : TPR_sil ≤ β + η) :
    1 - (1 - R) / π_sil - η ≤ β ∧
    p_err * R + (1 - p_err) * (1 - (1 - R) / π_sil - η) ≤
      p_err * R + (1 - p_err) * β := by sorry

/-! ### Group 2: Single-Head Softmax TV Perturbation (`fs-2vja` Thm. 1 & T2B Thm. 1 Part 4) -/

theorem phi_envelope_boundary_and_monotone (α₁ α₂ Δ : ℝ)
    (hα1 : 0 ≤ α₁) (h12 : α₁ ≤ α₂) (hα2 : α₂ ≤ 1) (hΔ : 0 ≤ Δ) :
    phiEnvelope 0 Δ = 0 ∧
    phiEnvelope α₁ 0 = 0 ∧
    phiEnvelope 1 Δ = Real.tanh (Δ / 2) ∧
    phiEnvelope α₁ Δ ≤ phiEnvelope α₂ Δ := by sorry

theorem softmax_subset_tv_le_phi_envelope {V : ℕ} [NeZero V]
    (S : Finset (Fin V)) (z Δz : Fin V → ℝ) (Δ : ℝ) (hΔ : 0 ≤ Δ)
    (hzero : ∀ j : Fin V, j ∉ S → Δz j = 0)
    (hbound : ∀ j : Fin V, j ∈ S → |Δz j| ≤ Δ) :
    p8TVDist (p8Softmax (fun j => z j + Δz j)) (p8Softmax z) ≤
      phiEnvelope (∑ j ∈ S, p8Softmax z j) Δ := by sorry

theorem single_head_softmax_tv_perturbation {V : ℕ} [NeZero V]
    (P_miss P_kept : Finset (Fin V)) (hdisj : Disjoint P_miss P_kept)
    (z₀ z₁ : Fin V → ℝ) (εA Δ_miss δ_kept : ℝ)
    (hε1 : εA ≤ 1) (hΔ : 0 ≤ Δ_miss) (hδ : 0 ≤ δ_kept)
    (hmass : ∑ j ∈ P_miss, p8Softmax z₀ j ≤ εA)
    (hfixed : ∀ j : Fin V, j ∉ P_miss → j ∉ P_kept → z₁ j = z₀ j)
    (hmiss : ∀ j : Fin V, j ∈ P_miss → |z₁ j - z₀ j| ≤ Δ_miss)
    (hkept : ∀ j : Fin V, j ∈ P_kept → |z₁ j - z₀ j| ≤ δ_kept) :
    p8TVDist (p8Softmax z₁) (p8Softmax z₀) ≤
      phiEnvelope εA Δ_miss + Real.tanh (δ_kept / 2) := by sorry

theorem gated_attention_output_perturbation_bound {V d : ℕ}
    (S_vis : Finset (Fin V)) (p₁ p₂ : Fin V → ℝ)
    (v₁ v₂ : Fin V → Fin d → ℝ) (g : Fin d → ℝ)
    (g_tilde M_V Δ_V : ℝ)
    (hp2_nn : ∀ j : Fin V, 0 ≤ p₂ j)
    (hg : ∀ c : Fin d, |g c| ≤ g_tilde) (hg_nn : 0 ≤ g_tilde)
    (hM : ∀ j : Fin V, p8Norm (v₁ j) ≤ M_V)
    (hΔ : ∀ j ∈ S_vis, p8Norm (fun c => v₂ j c - v₁ j c) ≤ Δ_V)
    (hfix : ∀ j : Fin V, j ∉ S_vis → v₂ j = v₁ j) :
    p8Norm (fun c => g c * (∑ j : Fin V, p₂ j * v₂ j c) - g c * (∑ j : Fin V, p₁ j * v₁ j c)) ≤
      g_tilde * ((∑ j ∈ S_vis, p₂ j) * Δ_V + 2 * M_V * p8TVDist p₂ p₁) := by sorry

/-! ### Group 3: Exact Split-Conformal Risk Control `+B/(n+1)` Under Arbitrary Ties -/

theorem split_crc_finite_sample_exchangeable_bound (n : ℕ)
    (s l : Fin (n + 1) → ℝ) (α B : ℝ)
    (hl0 : ∀ i : Fin (n + 1), 0 ≤ l i)
    (hlB : ∀ i : Fin (n + 1), l i ≤ B)
    (hα : 0 ≤ α) :
    (∑ k : Fin (n + 1),
      crcEvalStrictLt (s k) (l k) (crcCalibrateLeftCont (Finset.univ.erase k) s l α B)) /
      ((n + 1 : ℕ) : ℝ) ≤ α := by sorry

theorem split_crc_negative_controls_violate :
    (1 / 4 : ℝ) <
      (∑ k : Fin 2,
        crcEvalStrictLt ((![0, 1] : Fin 2 → ℝ) k) ((![0, 1] : Fin 2 → ℝ) k)
          (crcCalibrateLeftCont (Finset.univ.erase k) ![0, 1] ![0, 1] (1 / 4 : ℝ) 0)) / 2 ∧
    (1 / 2 : ℝ) <
      (∑ k : Fin 2,
        crcEvalNonStrictLe ((![0, 0] : Fin 2 → ℝ) k) ((![1, 1] : Fin 2 → ℝ) k)
          (crcCalibrateRightContSup (Finset.univ.erase k) ![0, 0] ![1, 1] (1 / 2 : ℝ) 1)) / 2 := by sorry

/-! ### Group 4: Async ANE Overlap Latency Roofline & Spatial Conservation Lemmas -/

theorem async_ane_overlap_roofline (T_ipc T_gpu T_ane T_cpu η_bw γ_ane M : ℝ) :
    asyncANELatency T_ipc T_gpu T_ane T_cpu 0 M =
      T_ipc + max T_gpu (M * T_ane) + T_cpu ∧
    (γ_ane * T_ane ≤ (1 + η_bw) * T_gpu →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane =
        T_ipc + (1 + η_bw) * T_gpu + T_cpu) ∧
    (T_ipc + T_cpu + η_bw * T_gpu < T_ane ∧
      T_ipc + T_cpu + γ_ane * T_ane < T_gpu + T_ane →
      asyncANELatency T_ipc T_gpu T_ane T_cpu η_bw γ_ane < T_gpu + T_ane) := by sorry

theorem raw_multiset_deficit_antitone {W : ℕ} (nA nO₁ nO₂ : Fin W → ℝ)
    (hle : ∀ w : Fin W, nO₁ w ≤ nO₂ w) :
    rawMultisetDeficit nA nO₂ ≤ rawMultisetDeficit nA nO₁ := by sorry

theorem catalan_dyck_subcritical_bound (L p₀ : ℝ) (k Δ : ℕ)
    (hL : 0 ≤ L) (hp₀ : 0 ≤ p₀) (hk : 2 ≤ k) (hΔ : 2 ≤ Δ) :
    (L / (k : ℝ)) * ((Nat.centralBinom (k - 1) : ℝ) / (k : ℝ)) *
      (Δ : ℝ) * (((Δ : ℝ) - 1) ^ (k - 2)) * p₀ ^ k ≤
      (L * (Δ : ℝ) / (4 * (k : ℝ) ^ 2 * ((Δ : ℝ) - 1) ^ 2)) *
        (4 * ((Δ : ℝ) - 1) * p₀) ^ k := by sorry
