/-
  LeechT8Proofs.lean
  ==================
  Complete 0-`sorry`, pure-kernel Lean 4.36 proofs of ALL 7 theorems in `LeechT8Spec.lean`
  for Paper #5 Leech Lattice `Λ₂₄` `T₈` Crystallization (`fs-55ym` Part B):
    - `leech_t8_phase8_collapse`           (Theorem L1: exact `P = 8` finite-phase collapse)
    - `leech_t8_voronoi_directional_caps`  (Theorem L2: `R₄ ≤ 1/4`, `R₆ ≤ 3/8` Voronoi caps)
    - `leech_t8_burnside_checksum`         (Theorem L3: `4,951` `Co₀` orbits, exact sum `= 8²⁴`)
    - `leech_t8_inner_ball_301_orbits`     (Theorem L4: all `301/301` inner-ball orbits `< 1.15²`)
    - `leech_t8_zero_mc_3box_dominance`    (Theorem L5: `dsBox0/1/2` cover all 8 polytope vertices)
    - `leech_t8_r4_half_shell_exact`       (Theorem L6: all `98,280` `R₄⁺` vectors in `Λ₂₄^int`, `‖v‖²=32`)
    - `leech_t8_orbit_cert_sound`          (Theorem L7: end-to-end pure-`Nat` Kronecker Cholesky-Gershgorin
                                            → `0 < blochHessianQuad_Leech` algebraic soundness bridge!)

  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/
import LeechT8Defs
import LeechT8BurnsideData
import LeechT8InnerBallData
import LeechT8CertKernel
import Mathlib.Tactic.IntervalCases

namespace LeechT8Proofs

open LeechT8

private theorem sumNatInt_zero_eq (f : Nat → Int) : sumNatInt 0 f = 0 := rfl

private theorem sumNatInt_succ_eq (n : Nat) (f : Nat → Int) :
    sumNatInt (n + 1) f = sumNatInt n f + f n := rfl

attribute [local irreducible] sumNatInt leechOctads

/-! ### Part 1: Theorems L1–L6 (Algebraic & Combinatorial Foundations) -/

theorem leech_t8_phase8_collapse
    {v k0 : Vec24I} (hv : InLeechInt v) (hk0 : InLeechInt k0) (y : ℝ) :
    (∃ q : Int, 2 * Real.pi * inner24R (unimVec v) (t8Point k0) = (q : ℝ) * (Real.pi / 4)) ∧
    1 - Real.cos (2 * Real.pi * (inner24R (unimVec v) (t8Point k0) + y)) =
      1 - Real.cos (((phase8 v k0).val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) :=
  ⟨phase8_exact_multiple hv hk0, phase8_collapse hv hk0 y⟩

theorem leech_t8_voronoi_directional_caps
    {δ : Fin 24 → ℝ} (hV : InVoronoiT8 δ) {v : Vec24I} (hv : InLeechInt v) :
    (dot24 v v = 32 → |inner24R (unimVec v) δ| ≤ (1 : ℝ) / 4) ∧
    (dot24 v v = 48 → |inner24R (unimVec v) δ| ≤ (3 : ℝ) / 8) :=
  ⟨fun h32 => inVoronoiT8_r4_cap hV hv h32, fun h48 => inVoronoiT8_r6_cap hV hv h48⟩

theorem leech_t8_burnside_checksum :
    lenChunks leechT8BallOrbitSizeChunks = 301 ∧
    lenChunks leechT8ExtOrbitSizeChunks = 4650 ∧
    lenChunks leechT8BallOrbitSizeChunks + lenChunks leechT8ExtOrbitSizeChunks = 4951 ∧
    allDvdCo0Chunks leechT8BallOrbitSizeChunks = true ∧
    allDvdCo0Chunks leechT8ExtOrbitSizeChunks = true ∧
    sumNatChunks leechT8BallOrbitSizeChunks + sumNatChunks leechT8ExtOrbitSizeChunks = 8 ^ 24 :=
  ⟨leechT8_ball_orbit_count,
   leechT8_ext_orbit_count,
   leechT8_total_orbit_count,
   leechT8_all_orbits_dvd_co0.1,
   leechT8_all_orbits_dvd_co0.2,
   leechT8_burnside_checksum_nat⟩

theorem leech_t8_inner_ball_301_orbits :
    leechT8InnerBallOrbits.length = 301 ∧
    ∀ k0 ∈ leechT8InnerBallOrbits,
      InLeechInt k0 ∧
      ∀ δ : Fin 24 → ℝ,
        normSq24R δ ≤ (1 : ℝ) / 32 →
        normSq24R (fun i => t8Point k0 i + δ i) < ((115 : ℝ) / 100) ^ 2 := by
  refine ⟨leechT8InnerBallOrbits_len, ?_⟩
  intro k0 hk0
  have hok : checkInnerBallOrbit k0 = true :=
    List.all_eq_true.mp leechT8InnerBallOrbits_all_ok k0 hk0
  unfold checkInnerBallOrbit at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
  exact ⟨isInLeechInt_sound k0 hok.1, fun δ hδ => innerBall_cover_of_dot24_le_480 k0 δ hok.2 hδ⟩

theorem leech_t8_zero_mc_3box_dominance :
    ∀ v ∈ zmcPolytopeVerts,
      InDSBox dsBox0 v.1 v.2.1 v.2.2 ∨
      InDSBox dsBox1 v.1 v.2.1 v.2.2 ∨
      InDSBox dsBox2 v.1 v.2.1 v.2.2 :=
  zmc_3box_covers_all_8_vertices

private theorem octadsAllValid_mem :
    ∀ (l : List Octad8), octadsAllValid l = true → ∀ o ∈ l, o.isValidGolayOctad = true
  | [], _, _, h => nomatch h
  | x :: xs, h, o, ho => by
    simp only [octadsAllValid] at h
    simp only [Bool.and_eq_true] at h
    rcases List.mem_cons.mp ho with rfl | hm
    · exact h.1
    · exact octadsAllValid_mem xs h.2 o hm

theorem leech_t8_r4_half_shell_exact :
    276 * 2 + 759 * 64 + 2048 * 24 = N_R4 ∧
    (∀ (a b : Fin 24) (hab : a.val < b.val) (posB : Bool),
      InLeechInt (shape1Vec a.val b.val posB) ∧
      dot24 (shape1Vec a.val b.val posB) (shape1Vec a.val b.val posB) = 32) ∧
    (∀ o ∈ leechOctads, ∀ s : Fin 64,
      InLeechInt (shape2Vec o s.val) ∧
      dot24 (shape2Vec o s.val) (shape2Vec o s.val) = 32) ∧
    (∀ (h : Fin 2048) (p : Fin 24),
      InLeechInt (shape3Vec h.val p.val) ∧
      dot24 (shape3Vec h.val p.val) (shape3Vec h.val p.val) = 32) :=
  ⟨r4Half_cardinality,
   shape1Vec_inLeech_norm32,
   fun o ho s => shape2Vec_inLeech_norm32 (octadsAllValid_mem leechOctads leechOctads_all_valid o ho) s,
   shape3Vec_inLeech_norm32⟩

/-! ### Part 2: Pure-`Nat` Kronecker Multiplication & `checkGersh600Nat` Soundness -/

private def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

private theorem sumNat_zero_eq (f : Nat → Nat) : sumNat 0 f = 0 := rfl

private theorem sumNat_succ_eq (n : Nat) (f : Nat → Nat) :
    sumNat (n + 1) f = sumNat n f + f n := rfl

private theorem sumNat_one_eq (f : Nat → Nat) : sumNat 1 f = f 0 := Nat.zero_add (f 0)

private theorem sumNat_congr {n : Nat} {f g : Nat → Nat} (h : ∀ k < n, f k = g k) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumNat]; rw [ih (fun k hk => h k (by omega)), h m (by omega)]

private theorem sumNat_zero (n : Nat) : sumNat n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumNat]; rw [ih]

private theorem sumNat_add (n : Nat) (f g : Nat → Nat) :
    sumNat n (fun k => f k + g k) = sumNat n f + sumNat n g := by
  induction n with
  | zero => rfl
  | succ m ih => simp only [sumNat]; rw [ih]; omega

private theorem sumNat_mul_left (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun k => c * f k) = c * sumNat n f := by
  induction n with
  | zero => simp [sumNat]
  | succ m ih => simp only [sumNat]; rw [ih, Nat.mul_add]

private theorem sumNat_mul_right (n : Nat) (f : Nat → Nat) (c : Nat) :
    sumNat n (fun k => f k * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ m ih => simp only [sumNat]; rw [ih, Nat.add_mul]

private theorem sumNat_le {n : Nat} {f g : Nat → Nat} (h : ∀ k < n, f k ≤ g k) :
    sumNat n f ≤ sumNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    simp only [sumNat]
    have h1 := ih (fun k hk => h k (by omega))
    have h2 := h m (by omega)
    omega

private theorem sumNat_comm (m n : Nat) (f : Nat → Nat → Nat) :
    sumNat m (fun i => sumNat n (fun j => f i j)) =
      sumNat n (fun j => sumNat m (fun i => f i j)) := by
  induction m with
  | zero => simp [sumNat, sumNat_zero]
  | succ k ih => simp only [sumNat]; rw [ih, ← sumNat_add]

private theorem sumNat_split (a b : Nat) (f : Nat → Nat) :
    sumNat (a + b) f = sumNat a f + sumNat b (fun t => f (a + t)) := by
  induction b with
  | zero => simp [sumNat]
  | succ k ih =>
    rw [show a + (k + 1) = (a + k) + 1 by omega]
    simp only [sumNat]
    rw [ih]
    omega

private theorem sumNat_cast_int (n : Nat) (f : Nat → Nat) :
    (sumNat n f : Int) = sumNatInt n (fun k => (f k : Int)) := by
  induction n with
  | zero => exact (sumNatInt_zero_eq _).symm
  | succ m ih => rw [sumNatInt_succ_eq]; simp only [sumNat]; rw [Int.natCast_add, ih]

private theorem sumFinInt_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i : Fin n, f i = g i) :
    sumFinInt n f = sumFinInt n g := by
  induction n with
  | zero => rw [sumFinInt_zero_eq, sumFinInt_zero_eq]
  | succ m ih =>
    rw [sumFinInt_succ_eq, sumFinInt_succ_eq, ih (fun i => h ⟨i.val, by omega⟩), h ⟨m, by omega⟩]

private theorem sumFinInt_eq_sumNatInt (n : Nat) (f : Fin n → Int) (g : Nat → Int)
    (h : ∀ i : Fin n, f i = g i.val) : sumFinInt n f = sumNatInt n g := by
  induction n with
  | zero => rw [sumFinInt_zero_eq, sumNatInt_zero_eq]
  | succ m ih =>
    rw [sumFinInt_succ_eq, sumNatInt_succ_eq]
    rw [ih (fun i => f ⟨i.val, by omega⟩) (fun i => h ⟨i.val, by omega⟩), h ⟨m, by omega⟩]

private theorem sumNatInt_cast_real (n : Nat) (f : Nat → Int) :
    (sumNatInt n f : ℝ) = sumFin n (fun i => (f i.val : ℝ)) := by
  induction n with
  | zero => simp [sumNatInt_zero_eq, sumFin_zero_eq]
  | succ m ih =>
    rw [sumNatInt_succ_eq, sumFin_succ_eq]
    rw [Int.cast_add, ih]

private theorem geom_sum_lt (B : Nat) (hB : 2 ≤ B) (n : Nat) :
    sumNat n (fun k => B ^ k) < 2 * B ^ (n - 1) ∨ n = 0 := by
  cases n with
  | zero => right; rfl
  | succ m =>
    left
    simp only [Nat.add_sub_cancel]
    have hgs : sumNat (m + 1) (fun k => B ^ k) * (B - 1) + 1 = B ^ (m + 1) := by
      induction m with
      | zero => simp [sumNat]; omega
      | succ k ih =>
        have hstep : sumNat (k + 2) (fun i => B ^ i) = sumNat (k + 1) (fun i => B ^ i) + B ^ (k + 1) := rfl
        rw [hstep, Nat.add_mul]
        have hpow : B ^ (k + 1) * (B - 1) + B ^ (k + 1) = B ^ (k + 2) := by
          have h1 : B ^ (k + 1) * (B - 1) + B ^ (k + 1) = B ^ (k + 1) * ((B - 1) + 1) := by
            rw [Nat.mul_add, Nat.mul_one]
          rw [h1, show (B - 1) + 1 = B by omega, ← Nat.pow_succ]
        have hadd : sumNat (k + 1) (fun i => B ^ i) * (B - 1) + B ^ (k + 1) * (B - 1) + 1 =
            (sumNat (k + 1) (fun i => B ^ i) * (B - 1) + 1) + B ^ (k + 1) * (B - 1) := by omega
        rw [hadd, ih, Nat.add_comm, hpow]
    have hge : B ^ (m + 1) = B ^ m * B := Nat.pow_succ B m
    have hmul : sumNat (m + 1) (fun k => B ^ k) * (B - 1) < B ^ m * B := by omega
    have h2 : B ≤ 2 * (B - 1) := by omega
    have hlt : sumNat (m + 1) (fun k => B ^ k) * (B - 1) < (2 * B ^ m) * (B - 1) := by
      calc sumNat (m + 1) (fun k => B ^ k) * (B - 1)
          < B ^ m * B := hmul
        _ ≤ B ^ m * (2 * (B - 1)) := Nat.mul_le_mul_left _ h2
        _ = (2 * B ^ m) * (B - 1) := by ring
    exact Nat.lt_of_mul_lt_mul_right hlt

/-- Core Kronecker single-column decomposition (`KRON_BASE = 2^42`, `len ≤ 600`, digits `< 32768`):
    `(∑_{k<L} a_k B^k) * (∑_{m<L} b_m B^{L-1-m}) = M_lo + D * B^{L-1} + M_hi * B^L`
    with `2 * M_lo < B^{L-1}`! -/
private theorem kron_single_decomp (len : Nat) (hlen1 : 1 ≤ len) (hlen : len ≤ 600)
    (a b : Nat → Nat) (ha : ∀ k < len, a k < R_ENTRY_BASE) (hb : ∀ k < len, b k < R_ENTRY_BASE) :
    ∃ M_lo M_hi : Nat,
      sumNat len (fun k => a k * KRON_BASE ^ k) *
        sumNat len (fun m => b m * KRON_BASE ^ (len - 1 - m)) =
        M_lo + sumNat len (fun k => a k * b k) * KRON_BASE ^ (len - 1) + M_hi * KRON_BASE ^ len ∧
      2 * M_lo < KRON_BASE ^ (len - 1) := by
  let B := KRON_BASE
  have hB_val : B = 4398046511104 := by decide
  have hB2 : 2 ≤ B := by omega
  let M_lo := sumNat len (fun m => sumNat m (fun k => a k * b m * B ^ (len - 1 + k - m)))
  let M_hi := sumNat len (fun k => sumNat k (fun m => a k * b m * B ^ (k - m - 1)))
  refine ⟨M_lo, M_hi, ?_, ?_⟩
  · have hprod :
        sumNat len (fun k => a k * B ^ k) * sumNat len (fun m => b m * B ^ (len - 1 - m)) =
        sumNat len (fun m => sumNat len (fun k => a k * b m * B ^ (k + (len - 1 - m)))) := by
      rw [← sumNat_mul_left]
      apply sumNat_congr; intro m _
      rw [← sumNat_mul_right]
      apply sumNat_congr; intro k _
      rw [Nat.pow_add]; ring
    rw [hprod]
    have hsplit_row : ∀ m < len,
        sumNat len (fun k => a k * b m * B ^ (k + (len - 1 - m))) =
          sumNat m (fun k => a k * b m * B ^ (len - 1 + k - m)) +
          a m * b m * B ^ (len - 1) +
          sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ (len + t)) := by
      intro m hm
      have hlen_eq : len = (m + 1) + (len - m - 1) := by omega
      conv => lhs; arg 1; rw [hlen_eq]
      rw [sumNat_split (m + 1) (len - m - 1)]
      simp only [sumNat]
      have h1 : sumNat m (fun k => a k * b m * B ^ (k + (len - 1 - m))) =
          sumNat m (fun k => a k * b m * B ^ (len - 1 + k - m)) := by
        apply sumNat_congr; intro k hk
        rw [show k + (len - 1 - m) = len - 1 + k - m by omega]
      have h2 : a m * b m * B ^ (m + (len - 1 - m)) = a m * b m * B ^ (len - 1) := by
        rw [show m + (len - 1 - m) = len - 1 by omega]
      have h3 : sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ ((m + 1 + t) + (len - 1 - m))) =
          sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ (len + t)) := by
        apply sumNat_congr; intro t _
        rw [show (m + 1 + t) + (len - 1 - m) = len + t by omega]
      rw [h1, h2, h3]
    rw [sumNat_congr hsplit_row, sumNat_add, sumNat_add, sumNat_mul_right]
    have hupper :
        sumNat len (fun m => sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ (len + t))) =
        M_hi * B ^ len := by
      have hpull : ∀ m < len,
          sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ (len + t)) =
          sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ t) * B ^ len := by
        intro m _
        rw [← sumNat_mul_right]
        apply sumNat_congr; intro t _
        rw [Nat.pow_add]; ring
      rw [sumNat_congr hpull, sumNat_mul_right]
      congr 1
      have hlhs :
          sumNat len (fun m => sumNat (len - m - 1) (fun t => a (m + 1 + t) * b m * B ^ t)) =
          sumNat len (fun m => sumNat len (fun k => if m < k then a k * b m * B ^ (k - m - 1) else 0)) := by
        apply sumNat_congr; intro m hm
        have hlen_eq : len = (m + 1) + (len - m - 1) := by omega
        conv => rhs; arg 1; rw [hlen_eq]
        rw [sumNat_split (m + 1) (len - m - 1)]
        have hz : sumNat (m + 1) (fun k => if m < k then a k * b m * B ^ (k - m - 1) else 0) = 0 := by
          trans sumNat (m + 1) (fun _ => 0)
          · apply sumNat_congr; intro k hk; simp [show ¬(m < k) by omega]
          · exact sumNat_zero (m + 1)
        rw [hz, Nat.zero_add]
        apply sumNat_congr; intro t _
        simp [show m < m + 1 + t by omega, show m + 1 + t - m - 1 = t by omega]
      have hrhs :
          M_hi = sumNat len (fun k => sumNat len (fun m => if m < k then a k * b m * B ^ (k - m - 1) else 0)) := by
        dsimp only [M_hi]
        apply sumNat_congr; intro k hk
        have hlen_eq : len = k + (len - k) := by omega
        conv => rhs; arg 1; rw [hlen_eq]
        rw [sumNat_split k (len - k)]
        have hz : sumNat (len - k) (fun t => if k + t < k then a k * b (k + t) * B ^ (k - (k + t) - 1) else 0) = 0 := by
          trans sumNat (len - k) (fun _ => 0)
          · apply sumNat_congr; intro t _; simp [show ¬(k + t < k) by omega]
          · exact sumNat_zero (len - k)
        rw [hz, Nat.add_zero]
        apply sumNat_congr; intro m hm; simp [hm]
      rw [hlhs, hrhs, sumNat_comm]
    rw [hupper]
  · have hrow : ∀ m < len,
        sumNat m (fun k => a k * b m * B ^ (len - 1 + k - m)) ≤
          2 * (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2) := by
      intro m hm
      cases m with
      | zero => simp [sumNat]
      | succ m' =>
        have hle1 : sumNat (m' + 1) (fun k => a k * b (m' + 1) * B ^ (len - 1 + k - (m' + 1))) ≤
            sumNat (m' + 1) (fun k => (R_ENTRY_BASE * R_ENTRY_BASE) * (B ^ (len - 2 - m') * B ^ k)) := by
          apply sumNat_le; intro k hk
          have hab : a k * b (m' + 1) ≤ R_ENTRY_BASE * R_ENTRY_BASE :=
            Nat.mul_le_mul (Nat.le_of_lt (ha k (by omega))) (Nat.le_of_lt (hb (m' + 1) hm))
          have hpow : B ^ (len - 1 + k - (m' + 1)) = B ^ (len - 2 - m') * B ^ k := by
            rw [← Nat.pow_add]; congr 1; omega
          rw [hpow]
          exact Nat.mul_le_mul_right _ hab
        have hpull : sumNat (m' + 1) (fun k => (R_ENTRY_BASE * R_ENTRY_BASE) * (B ^ (len - 2 - m') * B ^ k)) =
            (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2 - m') * sumNat (m' + 1) (fun k => B ^ k) := by
          rw [← sumNat_mul_left]
          apply sumNat_congr; intro k _; ring
        have hgeom : sumNat (m' + 1) (fun k => B ^ k) ≤ 2 * B ^ m' := by
          rcases geom_sum_lt B hB2 (m' + 1) with hlt | h0
          · simp only [Nat.add_sub_cancel] at hlt; omega
          · omega
        have hpow_comb : B ^ (len - 2 - m') * B ^ m' = B ^ (len - 2) := by
          rw [← Nat.pow_add]; congr 1; omega
        calc sumNat (m' + 1) (fun k => a k * b (m' + 1) * B ^ (len - 1 + k - (m' + 1)))
            ≤ (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2 - m') * sumNat (m' + 1) (fun k => B ^ k) := by
              rw [← hpull]; exact hle1
          _ ≤ (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2 - m') * (2 * B ^ m') :=
              Nat.mul_le_mul_left _ hgeom
          _ = 2 * (R_ENTRY_BASE * R_ENTRY_BASE) * (B ^ (len - 2 - m') * B ^ m') := by ring
          _ = 2 * (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2) := by rw [hpow_comb]
    by_cases hlen2 : len = 1
    · subst hlen2
      have h0 : M_lo = 0 := by simp [M_lo, sumNat]
      rw [h0]; simp
    · have hMlo_le : M_lo ≤ len * (2 * (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2)) := by
        calc M_lo ≤ sumNat len (fun _ => 2 * (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2)) :=
              sumNat_le hrow
          _ = len * (2 * (R_ENTRY_BASE * R_ENTRY_BASE) * B ^ (len - 2)) := by
              have hconst : ∀ n c, sumNat n (fun _ => c) = n * c := by
                intro n c; induction n with
                | zero => simp [sumNat]
                | succ k ih => simp only [sumNat]; rw [ih]; ring
              exact hconst len _
      have hB_pow : B ^ (len - 1) = B * B ^ (len - 2) := by
        have : len - 1 = (len - 2) + 1 := by omega
        rw [this, Nat.pow_succ]; ring
      have hpos : 0 < B ^ (len - 2) := Nat.pow_pos (by omega)
      have hcoeff : 2 * (len * (2 * (R_ENTRY_BASE * R_ENTRY_BASE))) < B := by
        have hrb : R_ENTRY_BASE = 32768 := rfl
        have h600 : 4 * 600 * (32768 * 32768) < 4398046511104 := by decide
        have hle_c : 2 * (len * (2 * (R_ENTRY_BASE * R_ENTRY_BASE))) ≤ 4 * 600 * (32768 * 32768) := by
          rw [hrb]; nlinarith
        omega
      calc 2 * M_lo
          ≤ 2 * (len * (2 * (R_ENTRY_BASE * R_ENTRY_BASE))) * B ^ (len - 2) := by nlinarith
        _ < B * B ^ (len - 2) := Nat.mul_lt_mul_of_pos_right hcoeff hpos
        _ = B ^ (len - 1) := hB_pow.symm

/-- EXACT MULTI-COLUMN KRONECKER `Nat.mul` THEOREM (`G` columns in ONE `Nat.mul`!):
    For any `1 ≤ len ≤ 600`, `a_k, b_{g,k} < 32768`, and `g0 < G`:
    `((P * Q) / B^(g0 * len + len - 1)) % B = ∑_{k < len} a_k * b_{g0, k}`. -/
private theorem kronGroupDot_eq (len G : Nat) (hlen1 : 1 ≤ len) (hlen : len ≤ 600)
    (a : Nat → Nat) (bs : Nat → Nat → Nat)
    (ha : ∀ k < len, a k < R_ENTRY_BASE)
    (hbs : ∀ g < G, ∀ k < len, bs g k < R_ENTRY_BASE)
    (g0 : Nat) (hg0 : g0 < G) :
    ((sumNat len (fun k => a k * KRON_BASE ^ k) *
      sumNat G (fun g => sumNat len (fun m => bs g m * KRON_BASE ^ (len - 1 - m)) * (KRON_BASE ^ len) ^ g)) /
      KRON_BASE ^ (g0 * len + len - 1)) % KRON_BASE =
      sumNat len (fun k => a k * bs g0 k) := by
  let B := KRON_BASE
  have hB_val : B = 4398046511104 := by decide
  have hB2 : 2 ≤ B := by omega
  let P := sumNat len (fun k => a k * B ^ k)
  let R_rev (g : Nat) := sumNat len (fun m => bs g m * B ^ (len - 1 - m))
  let Q_lo := sumNat g0 (fun g => R_rev g * (B ^ len) ^ g)
  let Q_hi := sumNat (G - g0 - 1) (fun t => R_rev (g0 + 1 + t) * (B ^ len) ^ t)
  have hQ_split :
      sumNat G (fun g => R_rev g * (B ^ len) ^ g) =
        Q_lo + R_rev g0 * (B ^ len) ^ g0 + Q_hi * (B ^ len) ^ (g0 + 1) := by
    have hG_eq : G = (g0 + 1) + (G - g0 - 1) := by omega
    conv => lhs; arg 1; rw [hG_eq]
    rw [sumNat_split (g0 + 1) (G - g0 - 1)]
    simp only [sumNat]
    have hpull :
        sumNat (G - g0 - 1) (fun t => R_rev (g0 + 1 + t) * (B ^ len) ^ (g0 + 1 + t)) =
        Q_hi * (B ^ len) ^ (g0 + 1) := by
      dsimp only [Q_hi]
      rw [← sumNat_mul_right]
      apply sumNat_congr; intro t _
      rw [Nat.pow_add]; ring
    rw [hpull]
  rcases kron_single_decomp len hlen1 hlen a (bs g0) ha (hbs g0 hg0) with ⟨M_lo, M_hi, hmid, hMlo⟩
  let M := B ^ (g0 * len + len - 1)
  have hM_pos : 0 < M := Nat.pow_pos (by omega)
  have hPQlo : 2 * (P * Q_lo) < M := by
    cases g0 with
    | zero =>
      have h0 : Q_lo = 0 := rfl
      rw [h0, Nat.mul_zero, Nat.mul_zero]; exact hM_pos
    | succ g0' =>
      have hP_lt : P < 2 * R_ENTRY_BASE * B ^ (len - 1) := by
        have h1 : P ≤ R_ENTRY_BASE * sumNat len (fun k => B ^ k) := by
          rw [← sumNat_mul_left]
          exact sumNat_le (fun k hk => Nat.mul_le_mul_right _ (Nat.le_of_lt (ha k hk)))
        rcases geom_sum_lt B hB2 len with hlt | h0
        · exact Nat.lt_of_le_of_lt h1 (by
            calc R_ENTRY_BASE * sumNat len (fun k => B ^ k)
                < R_ENTRY_BASE * (2 * B ^ (len - 1)) := Nat.mul_lt_mul_of_pos_left hlt (by decide)
              _ = 2 * R_ENTRY_BASE * B ^ (len - 1) := by ring)
        · omega
      have hR_lt : ∀ g < g0' + 1, R_rev g < 2 * R_ENTRY_BASE * B ^ (len - 1) := by
        intro g hg
        have h1 : R_rev g ≤ R_ENTRY_BASE * sumNat len (fun m => B ^ (len - 1 - m)) := by
          rw [← sumNat_mul_left]
          exact sumNat_le (fun m hm => Nat.mul_le_mul_right _ (Nat.le_of_lt (hbs g (by omega) m hm)))
        have hrev_gen : ∀ n, sumNat n (fun m => B ^ (n - 1 - m)) = sumNat n (fun k => B ^ k) := by
          intro n
          induction n with
          | zero => rfl
          | succ k ih =>
            have hsplit1 : sumNat (k + 1) (fun m => B ^ (k - m)) =
                B ^ k + sumNat k (fun m => B ^ (k - 1 - m)) := by
              have h1s := sumNat_split 1 k (fun m => B ^ (k - m))
              rw [show 1 + k = k + 1 by omega] at h1s
              rw [h1s]
              simp only [sumNat, Nat.zero_add, Nat.sub_zero]
              congr 1
              apply sumNat_congr; intro m _; congr 1; omega
            calc sumNat (k + 1) (fun m => B ^ (k + 1 - 1 - m))
                = sumNat (k + 1) (fun m => B ^ (k - m)) := by
                    apply sumNat_congr; intro m _; congr 1
              _ = B ^ k + sumNat k (fun m => B ^ (k - 1 - m)) := hsplit1
              _ = B ^ k + sumNat k (fun j => B ^ j) := by rw [ih]
              _ = sumNat (k + 1) (fun j => B ^ j) := by simp only [sumNat]; omega
        rw [hrev_gen len] at h1
        rcases geom_sum_lt B hB2 len with hlt | h0
        · exact Nat.lt_of_le_of_lt h1 (by
            calc R_ENTRY_BASE * sumNat len (fun k => B ^ k)
                < R_ENTRY_BASE * (2 * B ^ (len - 1)) := Nat.mul_lt_mul_of_pos_left hlt (by decide)
              _ = 2 * R_ENTRY_BASE * B ^ (len - 1) := by ring)
        · omega
      have hQlo_lt : Q_lo < 4 * R_ENTRY_BASE * B ^ (len - 1) * (B ^ len) ^ g0' := by
        have h1 : Q_lo ≤ (2 * R_ENTRY_BASE * B ^ (len - 1)) * sumNat (g0' + 1) (fun g => (B ^ len) ^ g) := by
          rw [← sumNat_mul_left]
          exact sumNat_le (fun g hg => Nat.mul_le_mul_right _ (Nat.le_of_lt (hR_lt g hg)))
        have hBL2 : 2 ≤ B ^ len := by
          have : B ^ 1 ≤ B ^ len := Nat.pow_le_pow_right (by omega) hlen1
          simp at this; omega
        rcases geom_sum_lt (B ^ len) hBL2 (g0' + 1) with hlt | h0
        · simp only [Nat.add_sub_cancel] at hlt
          have hposR : 0 < 2 * R_ENTRY_BASE * B ^ (len - 1) :=
            Nat.mul_pos (by decide) (Nat.pow_pos (by omega))
          calc Q_lo
              ≤ (2 * R_ENTRY_BASE * B ^ (len - 1)) * sumNat (g0' + 1) (fun g => (B ^ len) ^ g) := h1
            _ < (2 * R_ENTRY_BASE * B ^ (len - 1)) * (2 * (B ^ len) ^ g0') :=
                Nat.mul_lt_mul_of_pos_left hlt hposR
            _ = 4 * R_ENTRY_BASE * B ^ (len - 1) * (B ^ len) ^ g0' := by ring
        · omega
      have hpow_tot : B ^ (len - 1) * (B ^ (len - 1) * (B ^ len) ^ g0') * B = B ^ ((g0' + 1) * len + len - 1) := by
        rw [← Nat.pow_mul]
        have he1 : B ^ (len - 1) * (B ^ (len - 1) * B ^ (len * g0')) * B =
            B ^ ((len - 1) + (len - 1) + len * g0' + 1) := by
          rw [Nat.pow_add, Nat.pow_add, Nat.pow_add, Nat.pow_one]; ring
        rw [he1]; congr 1
        have : (g0' + 1) * len = len * g0' + len := by ring
        omega
      have hcoeff : 16 * (R_ENTRY_BASE * R_ENTRY_BASE) < B := by
        have hrb : R_ENTRY_BASE = 32768 := rfl
        rw [hrb, hB_val]; decide
      have hposP : 0 < B ^ (len - 1) * (B ^ (len - 1) * (B ^ len) ^ g0') :=
        Nat.mul_pos (Nat.pow_pos (by omega)) (Nat.mul_pos (Nat.pow_pos (by omega)) (Nat.pow_pos (Nat.pow_pos (by omega))))
      calc 2 * (P * Q_lo)
          < 2 * ((2 * R_ENTRY_BASE * B ^ (len - 1)) * (4 * R_ENTRY_BASE * B ^ (len - 1) * (B ^ len) ^ g0')) :=
            Nat.mul_lt_mul_of_pos_left (Nat.mul_lt_mul'' hP_lt hQlo_lt) (by decide)
        _ = (16 * (R_ENTRY_BASE * R_ENTRY_BASE)) * (B ^ (len - 1) * (B ^ (len - 1) * (B ^ len) ^ g0')) := by ring
        _ < B * (B ^ (len - 1) * (B ^ (len - 1) * (B ^ len) ^ g0')) :=
            Nat.mul_lt_mul_of_pos_right hcoeff hposP
        _ = B ^ (len - 1) * (B ^ (len - 1) * (B ^ len) ^ g0') * B := by ring
        _ = M := hpow_tot
  have hpow_g0 : (B ^ len) ^ g0 = B ^ (g0 * len) := by rw [← Nat.pow_mul, Nat.mul_comm]
  have hpow_mid : B ^ (len - 1) * (B ^ len) ^ g0 = M := by
    rw [hpow_g0, ← Nat.pow_add]; congr 1; omega
  have hpow_hi1 : B ^ len * (B ^ len) ^ g0 = M * B := by
    rw [hpow_g0, ← Nat.pow_add, show M * B = B ^ ((g0 * len + len - 1) + 1) by rw [Nat.pow_succ]]
    congr 1; omega
  have hpow_hi2 : (B ^ len) ^ (g0 + 1) = M * B := by
    rw [Nat.pow_succ, Nat.mul_comm]; exact hpow_hi1
  let D := sumNat len (fun k => a k * bs g0 k)
  have hD_lt : D < B := by
    have h1 : D ≤ sumNat len (fun _ => R_ENTRY_BASE * R_ENTRY_BASE) :=
      sumNat_le (fun k hk => Nat.mul_le_mul (Nat.le_of_lt (ha k hk)) (Nat.le_of_lt (hbs g0 hg0 k hk)))
    have hconst : ∀ n, sumNat n (fun _ => R_ENTRY_BASE * R_ENTRY_BASE) = n * (R_ENTRY_BASE * R_ENTRY_BASE) := by
      intro n; induction n with
      | zero => simp [sumNat]
      | succ k ih => simp only [sumNat]; rw [ih]; ring
    rw [hconst len] at h1
    have hrb : R_ENTRY_BASE = 32768 := rfl
    have h600 : 600 * (32768 * 32768) < 4398046511104 := by decide
    have hle600 : len * (R_ENTRY_BASE * R_ENTRY_BASE) ≤ 600 * (32768 * 32768) := by
      rw [hrb]; exact Nat.mul_le_mul_right _ hlen
    omega
  let lo := P * Q_lo + M_lo * (B ^ len) ^ g0
  have hlo_lt : lo < M := by
    have hMlo_scaled : 2 * (M_lo * (B ^ len) ^ g0) < M := by
      calc 2 * (M_lo * (B ^ len) ^ g0)
          = (2 * M_lo) * (B ^ len) ^ g0 := by ring
        _ < B ^ (len - 1) * (B ^ len) ^ g0 :=
            Nat.mul_lt_mul_of_pos_right hMlo (Nat.pow_pos (Nat.pow_pos (by omega)))
        _ = M := hpow_mid
    omega
  let hi := M_hi + P * Q_hi
  have hfull : P * sumNat G (fun g => R_rev g * (B ^ len) ^ g) = lo + M * (D + B * hi) := by
    rw [hQ_split]
    have h1 : P * (Q_lo + R_rev g0 * (B ^ len) ^ g0 + Q_hi * (B ^ len) ^ (g0 + 1)) =
        P * Q_lo + (P * R_rev g0) * (B ^ len) ^ g0 + (P * Q_hi) * (B ^ len) ^ (g0 + 1) := by ring
    rw [h1, hmid, hpow_hi2]
    have h2 : (M_lo + D * B ^ (len - 1) + M_hi * B ^ len) * (B ^ len) ^ g0 =
        M_lo * (B ^ len) ^ g0 + D * (B ^ (len - 1) * (B ^ len) ^ g0) + M_hi * (B ^ len * (B ^ len) ^ g0) := by ring
    rw [h2, hpow_mid, hpow_hi1]
    dsimp only [lo, hi]
    ring
  change ((P * sumNat G (fun g => R_rev g * (B ^ len) ^ g)) / M) % B = D
  rw [hfull, Nat.add_mul_div_left _ _ hM_pos, Nat.div_eq_of_lt hlo_lt, Nat.zero_add,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hD_lt]

/-- Unpack helper: `colDig col15 maxK k = (unpackREntry rCols k j + R_ENTRY_BIAS).toNat`. -/
private def colDig (col15 maxK k : Nat) : Nat :=
  if k ≤ maxK then (col15 / (2 ^ (15 * k))) % R_ENTRY_BASE else R_ENTRY_BIAS

private theorem colDig_lt (col15 maxK k : Nat) : colDig col15 maxK k < R_ENTRY_BASE := by
  unfold colDig
  split
  · exact Nat.mod_lt _ (by decide)
  · decide

private theorem colDig_toInt (rCols : Vec25 (Vec24 Nat)) (k j : Fin 600) :
    (colDig (getRCol600 rCols j.val) j.val k.val : Int) - (R_ENTRY_BIAS : Int) =
      unpackREntry rCols k j := by
  unfold colDig unpackREntry
  split
  · rfl
  · omega

private theorem packColFwdPadAux_spec :
    ∀ (rem k0 maxK col15 accP accS : Nat),
      packColFwdPadAux rem k0 maxK (col15 / (2 ^ (15 * k0))) (KRON_BASE ^ k0) accP accS =
        (accP + sumNat rem (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (k0 + t)),
         accS + sumNat rem (fun t => colDig col15 maxK (k0 + t)))
  | 0, _, _, _, accP, accS => by simp [packColFwdPadAux, sumNat]
  | rem + 1, k0, maxK, col15, accP, accS => by
    simp only [packColFwdPadAux]
    have hdiv : (col15 / (2 ^ (15 * k0))) / R_ENTRY_BASE = col15 / (2 ^ (15 * (k0 + 1))) := by
      rw [Nat.div_div_eq_div_mul]
      congr 1
      have : R_ENTRY_BASE = 2 ^ 15 := rfl
      rw [this, ← Nat.pow_add, show 15 * k0 + 15 = 15 * (k0 + 1) by omega]
    have hpow : KRON_BASE ^ k0 * KRON_BASE = KRON_BASE ^ (k0 + 1) := (Nat.pow_succ KRON_BASE k0).symm
    rw [hdiv, hpow, packColFwdPadAux_spec rem (k0 + 1) maxK col15]
    have hd : (if k0 ≤ maxK then (col15 / (2 ^ (15 * k0))) % R_ENTRY_BASE else R_ENTRY_BIAS) =
        colDig col15 maxK k0 := rfl
    rw [hd]
    have hsp1 := sumNat_split 1 rem (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (k0 + t))
    have hsp2 := sumNat_split 1 rem (fun t => colDig col15 maxK (k0 + t))
    rw [show 1 + rem = rem + 1 by omega] at hsp1 hsp2
    rw [hsp1, hsp2]
    simp only [sumNat, Nat.zero_add, Nat.add_zero]
    congr 1
    · have h1 : sumNat rem (fun t => colDig col15 maxK (k0 + 1 + t) * KRON_BASE ^ (k0 + 1 + t)) =
          sumNat rem (fun t => colDig col15 maxK (k0 + (1 + t)) * KRON_BASE ^ (k0 + (1 + t))) := by
        apply sumNat_congr; intro t _; rw [show k0 + 1 + t = k0 + (1 + t) by omega]
      rw [h1]; omega
    · have h2 : sumNat rem (fun t => colDig col15 maxK (k0 + 1 + t)) =
          sumNat rem (fun t => colDig col15 maxK (k0 + (1 + t))) := by
        apply sumNat_congr; intro t _; rw [show k0 + 1 + t = k0 + (1 + t) by omega]
      rw [h2]; omega

private theorem packColRevPadAux_spec :
    ∀ (rem k0 maxK col15 accP accS : Nat),
      packColRevPadAux rem k0 maxK (col15 / (2 ^ (15 * k0))) accP accS =
        (accP * KRON_BASE ^ rem + sumNat rem (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (rem - 1 - t)),
         accS + sumNat rem (fun t => colDig col15 maxK (k0 + t)))
  | 0, _, _, _, accP, accS => by simp [packColRevPadAux, sumNat]
  | rem + 1, k0, maxK, col15, accP, accS => by
    simp only [packColRevPadAux]
    have hdiv : (col15 / (2 ^ (15 * k0))) / R_ENTRY_BASE = col15 / (2 ^ (15 * (k0 + 1))) := by
      rw [Nat.div_div_eq_div_mul]
      congr 1
      have : R_ENTRY_BASE = 2 ^ 15 := rfl
      rw [this, ← Nat.pow_add, show 15 * k0 + 15 = 15 * (k0 + 1) by omega]
    rw [hdiv, packColRevPadAux_spec rem (k0 + 1) maxK col15]
    have hd : (if k0 ≤ maxK then (col15 / (2 ^ (15 * k0))) % R_ENTRY_BASE else R_ENTRY_BIAS) =
        colDig col15 maxK k0 := rfl
    rw [hd]
    have hsp1 := sumNat_split 1 rem (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (rem - t))
    have hsp2 := sumNat_split 1 rem (fun t => colDig col15 maxK (k0 + t))
    rw [show 1 + rem = rem + 1 by omega] at hsp1 hsp2
    have hsub : sumNat (rem + 1) (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (rem + 1 - 1 - t)) =
        sumNat (rem + 1) (fun t => colDig col15 maxK (k0 + t) * KRON_BASE ^ (rem - t)) := by
      apply sumNat_congr; intro t _; simp
    rw [hsub, hsp1, hsp2]
    simp only [sumNat, Nat.zero_add, Nat.add_zero, Nat.sub_zero]
    congr 1
    · have h1 : sumNat rem (fun t => colDig col15 maxK (k0 + 1 + t) * KRON_BASE ^ (rem - 1 - t)) =
          sumNat rem (fun t => colDig col15 maxK (k0 + (1 + t)) * KRON_BASE ^ (rem - (1 + t))) := by
        apply sumNat_congr; intro t _
        rw [show k0 + 1 + t = k0 + (1 + t) by omega, show rem - 1 - t = rem - (1 + t) by omega]
      rw [h1, Nat.pow_succ]; ring
    · have h2 : sumNat rem (fun t => colDig col15 maxK (k0 + 1 + t)) =
          sumNat rem (fun t => colDig col15 maxK (k0 + (1 + t))) := by
        apply sumNat_congr; intro t _; rw [show k0 + 1 + t = k0 + (1 + t) by omega]
      rw [h2]; omega

private theorem signedDot_of_biasedDot (len : Nat) (a b : Nat → Nat) :
    ((sumNat len (fun k => a k * b k) + len * R_ENTRY_BIAS_SQ : Nat) : Int) -
      ((R_ENTRY_BIAS * (sumNat len a + sumNat len b) : Nat) : Int) =
    sumNatInt len (fun k => ((a k : Int) - (R_ENTRY_BIAS : Int)) * ((b k : Int) - (R_ENTRY_BIAS : Int))) := by
  induction len with
  | zero => simp [sumNat, sumNatInt_zero_eq]
  | succ m ih =>
    rw [sumNatInt_succ_eq]
    simp only [sumNat]
    have hsq : (R_ENTRY_BIAS_SQ : Int) = (R_ENTRY_BIAS : Int) * (R_ENTRY_BIAS : Int) := by decide
    push_cast at ih ⊢
    rw [hsq] at ih ⊢
    linarith

/-! ### Part 3: Symmetry & P2-Equivalence of `H600Int` + `checkGersh600Nat_sound` -/

private theorem sort2_comm (a b : Nat) : sort2 a b = sort2 b a := by
  unfold sort2; split <;> split <;> (try rfl) <;> (try omega)
  · simp [show a = b by omega]

private theorem sort4ABLe_swap34 (a b i j : Nat) : sort4ABLe a b i j = sort4ABLe a b j i := by
  unfold sort4ABLe
  dsimp only
  by_cases h1 : i ≤ j
  · by_cases h2 : j ≤ i
    · have heq : i = j := by omega
      subst heq; rfl
    · simp [h1, h2]
  · by_cases h2 : j ≤ i
    · simp [h1, h2]
    · omega

private theorem sumR4_congr (f g : Vec24I → Int) (h : ∀ v, f v = g v) :
    (sumNatInt 24 (fun a => sumNatInt 24 (fun b =>
      if a < b then f (shape1Vec a b false) + f (shape1Vec a b true) else 0)) +
    leechOctads.foldl (fun acc o => acc + sumNatInt 64 (fun s => f (shape2Vec o s))) 0 +
    sumNatInt 2048 (fun hh => sumNatInt 24 (fun p => f (shape3Vec hh p)))) =
    (sumNatInt 24 (fun a => sumNatInt 24 (fun b =>
      if a < b then g (shape1Vec a b false) + g (shape1Vec a b true) else 0)) +
    leechOctads.foldl (fun acc o => acc + sumNatInt 64 (fun s => g (shape2Vec o s))) 0 +
    sumNatInt 2048 (fun hh => sumNatInt 24 (fun p => g (shape3Vec hh p)))) := by
  have hfn : f = g := funext h
  rw [hfn]

private theorem matATAEntry_symm (aMat : Vec24 (Vec24 Int)) (i j : Nat) :
    matATAEntry aMat i j = matATAEntry aMat j i := by
  unfold matATAEntry
  apply sumNatInt_congr; intro k _
  exact Int.mul_comm _ _

private theorem H600Int_symm (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base) :
    ∀ p q : Fin 600, H600Int cert p q = H600Int cert q p := by
  rcases hbase with ⟨_, _, hqI, hm0VV, _, _⟩
  dsimp only at hqI hm0VV
  intro p q
  unfold H600Int
  dsimp only
  have hp_i : p.val % 24 < 24 := Nat.mod_lt _ (by decide)
  have hq_j : q.val % 24 < 24 := Nat.mod_lt _ (by decide)
  have hma := matATAEntry_symm cert.aMat (p.val % 24) (q.val % 24)
  by_cases hp0 : p.val / 24 = 0 <;> by_cases hq0 : q.val / 24 = 0
  · simp only [hp0, hq0, beq_self_eq_true, Bool.and_self, ↓reduceIte]
    have hm0s : (cert.base.m0VV.get (p.val % 24)).get (q.val % 24) =
        (cert.base.m0VV.get (q.val % 24)).get (p.val % 24) := by
      rw [hm0VV ⟨p.val % 24, hp_i⟩ ⟨q.val % 24, hq_j⟩, hm0VV ⟨q.val % 24, hq_j⟩ ⟨p.val % 24, hp_i⟩]
      exact sumR4_congr
        (fun v => (envR4Min (phase8 v cert.k0Num)).d0 * v.get ⟨p.val % 24, hp_i⟩ * v.get ⟨q.val % 24, hq_j⟩)
        (fun v => (envR4Min (phase8 v cert.k0Num)).d0 * v.get ⟨q.val % 24, hq_j⟩ * v.get ⟨p.val % 24, hp_i⟩)
        (fun v => by ring)
    have heq_ij : ((p.val % 24) == (q.val % 24)) = ((q.val % 24) == (p.val % 24)) := by
      by_cases h : p.val % 24 = q.val % 24 <;> simp [h, eq_comm]
    rw [hm0s, hma, heq_ij]
  · have hqb : (q.val / 24 == 0) = false := beq_false_of_ne hq0
    simp only [hp0, hqb, beq_self_eq_true, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have heq_ij : ((p.val % 24) == (q.val % 24)) = ((q.val % 24) == (p.val % 24)) := by
      by_cases h : p.val % 24 = q.val % 24 <;> simp [h, eq_comm]
    rw [hma, heq_ij]
  · have hpb : (p.val / 24 == 0) = false := beq_false_of_ne hp0
    simp only [hpb, hq0, beq_self_eq_true, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have heq_ij : ((p.val % 24) == (q.val % 24)) = ((q.val % 24) == (p.val % 24)) := by
      by_cases h : p.val % 24 = q.val % 24 <;> simp [h, eq_comm]
    rw [hma, heq_ij]
  · have hpb : (p.val / 24 == 0) = false := beq_false_of_ne hp0
    have hqb : (q.val / 24 == 0) = false := beq_false_of_ne hq0
    simp only [hpb, hqb, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    have ha_lt : p.val / 24 - 1 < 24 := by omega
    have hb_lt : q.val / 24 - 1 < 24 := by omega
    have hqs : (cert.base.qI.get (p.val / 24 - 1)).get (q.val / 24 - 1) =
        (cert.base.qI.get (q.val / 24 - 1)).get (p.val / 24 - 1) := by
      rw [hqI ⟨p.val / 24 - 1, ha_lt⟩ ⟨q.val / 24 - 1, hb_lt⟩,
          hqI ⟨q.val / 24 - 1, hb_lt⟩ ⟨p.val / 24 - 1, ha_lt⟩]
      exact sumR4_congr
        (fun v => (envR4Max (phase8 v cert.k0Num)).d2 * v.get ⟨p.val / 24 - 1, ha_lt⟩ * v.get ⟨q.val / 24 - 1, hb_lt⟩)
        (fun v => (envR4Max (phase8 v cert.k0Num)).d2 * v.get ⟨q.val / 24 - 1, hb_lt⟩ * v.get ⟨p.val / 24 - 1, ha_lt⟩)
        (fun v => by ring)
    have hs4s : cert.base.getS4 (p.val / 24 - 1) (q.val / 24 - 1) (p.val % 24) (q.val % 24) =
        cert.base.getS4 (q.val / 24 - 1) (p.val / 24 - 1) (q.val % 24) (p.val % 24) := by
      unfold PackedBase.getS4
      rw [sort2_comm (p.val / 24 - 1) (q.val / 24 - 1)]
      dsimp only
      rw [sort4ABLe_swap34]
    have heq_ij : ((p.val % 24) == (q.val % 24)) = ((q.val % 24) == (p.val % 24)) := by
      by_cases h : p.val % 24 = q.val % 24 <;> simp [h, eq_comm]
    have heq_ab : ((p.val / 24 - 1) == (q.val / 24 - 1)) = ((q.val / 24 - 1) == (p.val / 24 - 1)) := by
      by_cases h : p.val / 24 - 1 = q.val / 24 - 1 <;> simp [h, eq_comm]
    rw [hs4s, hqs, hma, heq_ij, heq_ab]
    ring

private theorem Vec24.get_map {α β : Type} (f : α → β) (v : Vec24 α) (i : Nat) :
    (v.map f).get i = f (v.get i) := by
  match i with
  | 0 => rfl | 1 => rfl | 2 => rfl | 3 => rfl | 4 => rfl | 5 => rfl
  | 6 => rfl | 7 => rfl | 8 => rfl | 9 => rfl | 10 => rfl | 11 => rfl
  | 12 => rfl | 13 => rfl | 14 => rfl | 15 => rfl | 16 => rfl | 17 => rfl
  | 18 => rfl | 19 => rfl | 20 => rfl | 21 => rfl | 22 => rfl | _ + 23 => rfl

private theorem Vec24.get_modify_eq {α : Type} (v : Vec24 α) (i : Nat) (hi : i < 24) (f : α → α) :
    (v.modify i f).get i = f (v.get i) := by
  match i, hi with
  | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl
  | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl
  | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl
  | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl
  | _ + 24, hi => exact absurd hi (by omega)

private theorem Vec24.get_modify_ne {α : Type} (v : Vec24 α) (i j : Nat) (hi : i < 24) (hj : j < 24) (hne : i ≠ j) (f : α → α) :
    (v.modify i f).get j = v.get j := by
  interval_cases i <;> interval_cases j <;> first | contradiction | rfl

private theorem Vec25.get_modify_eq {α : Type} (v : Vec25 α) (i : Nat) (hi : i < 25) (f : α → α) :
    (v.modify i f).get i = f (v.get i) := by
  match i, hi with
  | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl
  | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl
  | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl
  | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl
  | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl
  | _ + 25, hi => exact absurd hi (by omega)

private theorem Vec25.get_modify_ne_aux {α : Type} (v : Vec25 α) (i j : Nat) (hi : i < 25) (hj : j < 25) (hne : i ≠ j) (f : α → α) :
    (v.modify i f).get j = v.get j := by
  have h0_4 : i < 5 → (v.modify i f).get j = v.get j := by
    intro h5
    match i, h5 with
    | 0, _ => match j, hj with | 0, _ => omega | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 1, _ => match j, hj with | 0, _ => rfl | 1, _ => omega | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 2, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => omega | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 3, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => omega | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 4, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => omega | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | _ + 5, h5 => exact absurd h5 (by omega)
  have h5_9 : 5 ≤ i → i < 10 → (v.modify i f).get j = v.get j := by
    intro hlo hhi
    match i, hlo, hhi with
    | 5, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => omega | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 6, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => omega | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 7, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => omega | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 8, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => omega | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 9, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => omega | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 0, hlo, _ | 1, hlo, _ | 2, hlo, _ | 3, hlo, _ | 4, hlo, _ => exact absurd hlo (by omega)
    | _ + 10, _, hhi => exact absurd hhi (by omega)
  have h10_14 : 10 ≤ i → i < 15 → (v.modify i f).get j = v.get j := by
    intro hlo hhi
    match i, hlo, hhi with
    | 10, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => omega | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 11, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => omega | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 12, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => omega | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 13, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => omega | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 14, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => omega | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 0, hlo, _ | 1, hlo, _ | 2, hlo, _ | 3, hlo, _ | 4, hlo, _ | 5, hlo, _ | 6, hlo, _ | 7, hlo, _ | 8, hlo, _ | 9, hlo, _ => exact absurd hlo (by omega)
    | _ + 15, _, hhi => exact absurd hhi (by omega)
  have h15_19 : 15 ≤ i → i < 20 → (v.modify i f).get j = v.get j := by
    intro hlo hhi
    match i, hlo, hhi with
    | 15, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => omega | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 16, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => omega | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 17, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => omega | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 18, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => omega | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 19, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => omega | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 0, hlo, _ | 1, hlo, _ | 2, hlo, _ | 3, hlo, _ | 4, hlo, _ | 5, hlo, _ | 6, hlo, _ | 7, hlo, _ | 8, hlo, _ | 9, hlo, _ | 10, hlo, _ | 11, hlo, _ | 12, hlo, _ | 13, hlo, _ | 14, hlo, _ => exact absurd hlo (by omega)
    | _ + 20, _, hhi => exact absurd hhi (by omega)
  have h20_24 : 20 ≤ i → (v.modify i f).get j = v.get j := by
    intro hlo
    match i, hlo, hi with
    | 20, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => omega | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 21, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => omega | 22, _ => rfl | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 22, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => omega | 23, _ => rfl | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 23, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => omega | 24, _ => rfl | _ + 25, hj => exact absurd hj (by omega)
    | 24, _, _ => match j, hj with | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | 4, _ => rfl | 5, _ => rfl | 6, _ => rfl | 7, _ => rfl | 8, _ => rfl | 9, _ => rfl | 10, _ => rfl | 11, _ => rfl | 12, _ => rfl | 13, _ => rfl | 14, _ => rfl | 15, _ => rfl | 16, _ => rfl | 17, _ => rfl | 18, _ => rfl | 19, _ => rfl | 20, _ => rfl | 21, _ => rfl | 22, _ => rfl | 23, _ => rfl | 24, _ => omega | _ + 25, hj => exact absurd hj (by omega)
    | 0, hlo, _ | 1, hlo, _ | 2, hlo, _ | 3, hlo, _ | 4, hlo, _ | 5, hlo, _ | 6, hlo, _ | 7, hlo, _ | 8, hlo, _ | 9, hlo, _ | 10, hlo, _ | 11, hlo, _ | 12, hlo, _ | 13, hlo, _ | 14, hlo, _ | 15, hlo, _ | 16, hlo, _ | 17, hlo, _ | 18, hlo, _ | 19, hlo, _ => exact absurd hlo (by omega)
    | _ + 25, _, hi => exact absurd hi (by omega)
  by_cases h1 : i < 5
  · exact h0_4 h1
  · by_cases h2 : i < 10
    · exact h5_9 (by omega) h2
    · by_cases h3 : i < 15
      · exact h10_14 (by omega) h3
      · by_cases h4 : i < 20
        · exact h15_19 (by omega) h4
        · exact h20_24 (by omega)

private theorem Vec25.get_modify_ne {α : Type} (v : Vec25 α) (i j : Nat) (hi : i < 25) (hj : j < 25) (hne : i ≠ j) (f : α → α) :
    (v.modify i f).get j = v.get j :=
  Vec25.get_modify_ne_aux v i j hi hj hne f

private theorem H600UpperP2_toInt (cert : LeechOrbitCert)
    (blkP i blkQ j : Nat) (hbp : blkP ≤ blkQ) (hbq : blkQ < 25) (hi : i < 24) (hj : j < 24) :
    (H600UpperP2 cert
      ((precomputeMA cert.aMat).map (fun r => r.map P2.ofInt))
      (cert.aMat.map (fun r => r.map P2.ofInt))
      (P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64))
      (P2.ofInt cert.alNum)
      blkP i blkQ j).toInt =
      H600Int cert ⟨24 * blkP + i, by omega⟩ ⟨24 * blkQ + j, by omega⟩ := by
  have hdivP : (24 * blkP + i) / 24 = blkP := by omega
  have hmodP : (24 * blkP + i) % 24 = i := by omega
  have hdivQ : (24 * blkQ + j) / 24 = blkQ := by omega
  have hmodQ : (24 * blkQ + j) % 24 = j := by omega
  have hma_ij : (((precomputeMA cert.aMat).map (fun r : Vec24 Int => r.map P2.ofInt)).get i |>.get j).toInt =
      matATAEntry cert.aMat i j := by
    rw [Vec24.get_map, Vec24.get_map, P2.toInt_ofInt]
    unfold precomputeMA
    have h1 := Vec24.get_ofFn (fun r : Fin 24 => Vec24.ofFn (fun c : Fin 24 => matATAEntry cert.aMat r.val c.val)) ⟨i, hi⟩
    have h2 := Vec24.get_ofFn (fun c : Fin 24 => matATAEntry cert.aMat i c.val) ⟨j, hj⟩
    rw [h1, h2]
  have ha_ij : ∀ r c : Nat, ((cert.aMat.map (fun row : Vec24 Int => row.map P2.ofInt)).get r |>.get c).toInt =
      (cert.aMat.get r).get c := by
    intro r c; rw [Vec24.get_map, Vec24.get_map, P2.toInt_ofInt]
  unfold H600UpperP2 H600Int
  simp only [hdivP, hmodP, hdivQ, hmodQ]
  by_cases hp0 : blkP = 0
  · subst hp0
    by_cases hq0 : blkQ = 0
    · subst hq0
      simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte]
      rw [P2.toInt_sub, P2.toInt_sub, P2.toInt_sub, P2.toInt_smulNat, P2.toInt_ofInt,
          P2.toInt_smulNat, P2.toInt_smulNat, P2.toInt_mul, P2.toInt_ofInt, hma_ij]
      by_cases hij : i = j
      · simp only [hij, beq_self_eq_true, ↓reduceIte, P2.toInt_add, P2.toInt_smulNat, P2.toInt_ofInt]
        unfold P2.toInt
        push_cast; ring
      · simp only [hij, beq_iff_eq, ↓reduceIte, P2.toInt_zero]
        push_cast; ring
    · have hqb : (blkQ == 0) = false := beq_false_of_ne hq0
      simp only [hqb, beq_self_eq_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      rw [P2.toInt_sub, P2.toInt_sub, P2.toInt_smulNat, P2.toInt_smulNat, P2.toInt_mul, P2.toInt_ofInt, hma_ij]
      have hgv : (cert.base.getGVVP2 (blkQ - 1) i j).toInt = cert.base.getGVV (blkQ - 1) i j := rfl
      rw [hgv]
      by_cases hij : i = j
      · simp only [hij, beq_self_eq_true, ↓reduceIte, P2.toInt_smulNat, P2.toInt_ofInt]
        push_cast; ring
      · simp only [hij, beq_iff_eq, ↓reduceIte, P2.toInt_zero]
        push_cast; ring
  · have hq0 : blkQ ≠ 0 := by omega
    have hpb : (blkP == 0) = false := beq_false_of_ne hp0
    have hqb : (blkQ == 0) = false := beq_false_of_ne hq0
    simp only [hpb, hqb, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [P2.toInt_add, P2.toInt_add, P2.toInt_sub, P2.toInt_smulNat, P2.toInt_smulNat,
        P2.toInt_mul, P2.toInt_ofInt, P2.toInt_sub, P2.toInt_mul, P2.toInt_mul,
        ha_ij, ha_ij, ha_ij, ha_ij]
    have hs4 : (cert.base.getS4ABLeP2 (blkP - 1) (blkQ - 1) i j).toInt =
        cert.base.getS4 (blkP - 1) (blkQ - 1) i j := by
      unfold PackedBase.getS4 PackedBase.getS4ABLeP2 sort2
      have hle : blkP - 1 ≤ blkQ - 1 := by omega
      simp only [hle, ↓reduceIte]
      rfl
    rw [hs4]
    by_cases hab : blkP - 1 = blkQ - 1 <;> by_cases hij : i = j
    · simp only [hab, beq_self_eq_true, ↓reduceIte, P2.toInt_sub, P2.toInt_smulNat, hma_ij]
      simp only [hij, beq_self_eq_true, ↓reduceIte, P2.toInt_smulNat, P2.toInt_ofInt]
      push_cast; ring
    · simp only [hab, beq_self_eq_true, ↓reduceIte, P2.toInt_sub, P2.toInt_smulNat, hma_ij]
      simp only [hij, beq_iff_eq, ↓reduceIte, P2.toInt_zero]
      push_cast; ring
    · simp only [hab, beq_iff_eq, ↓reduceIte, P2.toInt_zero]
      simp only [hij, beq_self_eq_true, ↓reduceIte, P2.toInt_smulNat, P2.toInt_ofInt]
      push_cast; ring
    · simp only [hab, hij, beq_iff_eq, ↓reduceIte, P2.toInt_zero]
      push_cast; ring

private theorem packGroupRevAux_spec (len : Nat) :
    ∀ (cols : List (Nat × Nat)) (g0 accQ : Nat) (accS : List Nat),
      packGroupRevAux len (KRON_BASE ^ len) cols ((KRON_BASE ^ len) ^ g0) accQ accS =
        (accQ + sumNat cols.length (fun t =>
          let (c, mk) := cols.getD t (0, 0)
          sumNat len (fun k => colDig c mk k * KRON_BASE ^ (len - 1 - k)) * (KRON_BASE ^ len) ^ (g0 + t)),
         accS.reverse ++ cols.map (fun (c, mk) => sumNat len (fun k => colDig c mk k)))
  | [], g0, accQ, accS => by simp [packGroupRevAux, sumNat]
  | (c, mk) :: rest, g0, accQ, accS => by
    simp only [packGroupRevAux]
    have hrev := packColRevPadAux_spec len 0 mk c 0 0
    simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one, Nat.zero_mul, Nat.zero_add] at hrev
    rw [hrev]
    dsimp only
    have hpow : (KRON_BASE ^ len) ^ g0 * KRON_BASE ^ len = (KRON_BASE ^ len) ^ (g0 + 1) :=
      (Nat.pow_succ (KRON_BASE ^ len) g0).symm
    rw [hpow, packGroupRevAux_spec len rest (g0 + 1)]
    apply Prod.ext
    · have hsp := sumNat_split 1 rest.length (fun t =>
          let (c', mk') := ((c, mk) :: rest).getD t (0, 0)
          sumNat len (fun k => colDig c' mk' k * KRON_BASE ^ (len - 1 - k)) * (KRON_BASE ^ len) ^ (g0 + t))
      rw [show 1 + rest.length = ((c, mk) :: rest).length by simp; omega] at hsp
      have htail : sumNat rest.length (fun t =>
            let (c', mk') := rest.getD t (0, 0)
            sumNat len (fun k => colDig c' mk' k * KRON_BASE ^ (len - 1 - k)) * (KRON_BASE ^ len) ^ (g0 + 1 + t)) =
          sumNat rest.length (fun t =>
            let (c', mk') := ((c, mk) :: rest).getD (1 + t) (0, 0)
            sumNat len (fun k => colDig c' mk' k * KRON_BASE ^ (len - 1 - k)) * (KRON_BASE ^ len) ^ (g0 + (1 + t))) := by
        apply sumNat_congr; intro t _
        rw [show 1 + t = t + 1 by omega, List.getD_cons_succ, show g0 + 1 + t = g0 + (t + 1) by omega]
      rw [hsp, htail, sumNat_one_eq, List.getD_cons_zero]
      dsimp only
      rw [Nat.add_zero]
      exact Nat.add_assoc _ _ _
    · simp [List.reverse_cons, List.append_assoc]

/-- Exact true integer residual `E_{p, q} = H600Int p q - (Rᵀ R)_{p, q} * shift`. -/
private def E600 (cert : LeechOrbitCert) (shift : Nat) (p q : Fin 600) : Int :=
  H600Int cert p q - sumFinInt 600 (fun k => unpackREntry cert.rCols k p * unpackREntry cert.rCols k q) * (shift : Int)

private theorem E600_symm (cert : LeechOrbitCert) (hbase : BaseMomentsExact cert.k0Num cert.base)
    (shift : Nat) (p q : Fin 600) : E600 cert shift p q = E600 cert shift q p := by
  unfold E600
  rw [H600Int_symm cert hbase p q]
  congr 1; congr 1
  have h1 := sumFinInt_eq_sumNatInt 600 (fun k => unpackREntry cert.rCols k p * unpackREntry cert.rCols k q)
    (fun k => if hk : k < 600 then unpackREntry cert.rCols ⟨k, hk⟩ p * unpackREntry cert.rCols ⟨k, hk⟩ q else 0)
    (fun k => by simp [k.isLt])
  have h2 := sumFinInt_eq_sumNatInt 600 (fun k => unpackREntry cert.rCols k q * unpackREntry cert.rCols k p)
    (fun k => if hk : k < 600 then unpackREntry cert.rCols ⟨k, hk⟩ q * unpackREntry cert.rCols ⟨k, hk⟩ p else 0)
    (fun k => by simp [k.isLt])
  rw [h1, h2]
  apply sumNatInt_congr; intro k hk; simp [hk, Int.mul_comm]

/-- Safe total `Nat`-indexed wrapper around `E600` (avoids dependent `Fin 600` proofs inside `sumNat`). -/
private def E600N (cert : LeechOrbitCert) (shift : Nat) (p q : Nat) : Int :=
  if hp : p < 600 then
    if hq : q < 600 then E600 cert shift ⟨p, hp⟩ ⟨q, hq⟩ else 0
  else 0

private theorem E600N_eq (cert : LeechOrbitCert) (shift : Nat) {p q : Nat} (hp : p < 600) (hq : q < 600) :
    E600N cert shift p q = E600 cert shift ⟨p, hp⟩ ⟨q, hq⟩ := by
  unfold E600N; simp [hp, hq]

private theorem E600N_symm (cert : LeechOrbitCert) (hbase : BaseMomentsExact cert.k0Num cert.base)
    (shift : Nat) (p q : Nat) : E600N cert shift p q = E600N cert shift q p := by
  unfold E600N
  by_cases hp : p < 600 <;> by_cases hq : q < 600
  · simp only [hp, hq, ↓reduceDIte]; exact E600_symm cert hbase shift ⟨p, hp⟩ ⟨q, hq⟩
  · simp [hp, hq]
  · simp [hp, hq]
  · simp [hp, hq]

private theorem R_dot_trunc (rCols : Vec25 (Vec24 Nat)) (len : Nat) (hlen : len ≤ 600)
    (p q : Fin 600) (hp : p.val < len) :
    sumFinInt 600 (fun k => unpackREntry rCols k p * unpackREntry rCols k q) =
      sumNatInt len (fun k =>
        ((colDig (getRCol600 rCols p.val) p.val k : Int) - (R_ENTRY_BIAS : Int)) *
        ((colDig (getRCol600 rCols q.val) q.val k : Int) - (R_ENTRY_BIAS : Int))) := by
  rw [sumFinInt_eq_sumNatInt 600 _ (fun k => if hk : k < 600 then unpackREntry rCols ⟨k, hk⟩ p * unpackREntry rCols ⟨k, hk⟩ q else 0) (fun k => by simp [k.isLt])]
  have hsplit : 600 = len + (600 - len) := by omega
  conv => lhs; arg 1; rw [hsplit]
  rw [sumNatInt_split]
  have htail : sumNatInt (600 - len) (fun s =>
      if hk : s + len < 600 then unpackREntry rCols ⟨s + len, hk⟩ p * unpackREntry rCols ⟨s + len, hk⟩ q else 0) = 0 := by
    have hz : ∀ n, sumNatInt n (fun _ => 0) = 0 := by
      intro n; induction n with
      | zero => exact sumNatInt_zero_eq _
      | succ k ih => rw [sumNatInt_succ_eq, ih]; rfl
    rw [← hz (600 - len)]
    apply sumNatInt_congr; intro s hs
    have hlt : s + len < 600 := by omega
    simp only [hlt, ↓reduceDIte, unpackREntry, show ¬(s + len ≤ p.val) by omega, ↓reduceIte, Int.zero_mul]
  rw [htail, Int.add_zero]
  apply sumNatInt_congr; intro k hk
  have hk600 : k < 600 := by omega
  simp only [hk600, ↓reduceDIte]
  rw [colDig_toInt rCols ⟨k, hk600⟩ p, colDig_toInt rCols ⟨k, hk600⟩ q]

attribute [local irreducible] sumNat

/-- Exact single-group accounting for `procGroupCols`: adds `|E600N p q|` to `offI` and `offJ[j]`
    for every `j ∈ [j0, j0 + G)` strictly upper-triangular (`(blkI, i) < (blkJ, j)`). -/
private theorem procGroupCols_spec (cert : LeechOrbitCert)
    (blkI i blkJ : Nat) (hbi : blkI ≤ blkJ) (hbj : blkJ < 25) (hi : i < 24)
    (shift : Nat) (j0 G : Nat) (hjG : j0 + G ≤ 24)
    (qGrp : Nat) (sumsG : List Nat) (offI : Nat) (offJ : Vec24 Nat)
    (pFwd sI : Nat)
    (hPFwd : pFwd = sumNat (24 * (blkI + 1)) (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k * KRON_BASE ^ k))
    (hSI : sI = sumNat (24 * (blkI + 1)) (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k))
    (hQGrp : qGrp = sumNat G (fun g =>
        sumNat (24 * (blkI + 1)) (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + g))) (24 * blkJ + (j0 + g)) m * KRON_BASE ^ (24 * (blkI + 1) - 1 - m)) *
        (KRON_BASE ^ (24 * (blkI + 1))) ^ g))
    (hSumsG : sumsG = (List.range G).map (fun g =>
        sumNat (24 * (blkI + 1)) (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + g))) (24 * blkJ + (j0 + g)) k))) :
    let len := 24 * (blkI + 1)
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let powLm1 := KRON_BASE ^ (len - 1)
    let powStride := powLm1 * KRON_BASE
    let res := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
      ((pFwd * qGrp) / powLm1) j0 sumsG offI offJ
    res.1 = offI + sumNat G (fun g =>
      if blkI == blkJ && j0 + g ≤ i then 0
      else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + g)))) ∧
    ∀ c < 24, res.2.get c = offJ.get c +
      (if j0 ≤ c ∧ c < j0 + G ∧ !(blkI == blkJ && c ≤ i) then
        Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + c))
       else 0) := by
  intro len ma aMatP2 kn2SubP2 alP2 powLm1 powStride
  have hlen1 : 1 ≤ len := by omega
  have hlen600 : len ≤ 600 := by omega
  have hpowStride : powStride = KRON_BASE ^ len := by
    dsimp only [powStride, powLm1]
    rw [← Nat.pow_succ, show (len - 1).succ = len by dsimp only [len]; omega]
  -- Generalized loop invariant on `rem` starting at step `gCur` (`gCur + rem = G`)!
  have hloop : ∀ (rem gCur : Nat) (hrem : gCur + rem = G) (curOffI : Nat) (curOffJ : Vec24 Nat),
      let remSums := (List.range rem).map (fun t =>
        sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + (gCur + t)))) (24 * blkJ + (j0 + (gCur + t))) k))
      let res := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI
        ((pFwd * qGrp) / KRON_BASE ^ (gCur * len + len - 1)) (j0 + gCur) remSums curOffI curOffJ
      res.1 = curOffI + sumNat rem (fun t =>
        if blkI == blkJ && j0 + (gCur + t) ≤ i then 0
        else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + (gCur + t))))) ∧
      ∀ c < 24, res.2.get c = curOffJ.get c +
        (if j0 + gCur ≤ c ∧ c < j0 + G ∧ !(blkI == blkJ && c ≤ i) then
          Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + c))
         else 0) := by
    intro rem
    induction rem with
    | zero =>
      intro gCur hrem curOffI curOffJ
      simp only [List.range_zero, List.map_nil, procGroupCols, sumNat_zero_eq, Nat.add_zero]
      refine ⟨trivial, ?_⟩
      intro c _
      have hfalse : ¬(j0 + gCur ≤ c ∧ c < j0 + G ∧ (!(blkI == blkJ && decide (c ≤ i))) = true) := by omega
      rw [if_neg hfalse, Nat.add_zero]
    | succ r ih =>
      intro gCur hrem curOffI curOffJ
      have hrange : List.range (r + 1) = 0 :: (List.range r).map (· + 1) := by
        rw [List.range_succ_eq_map]
      simp only [hrange, List.map_cons, List.map_map, Function.comp_def, Nat.add_zero, procGroupCols]
      have hdiv_next :
          ((pFwd * qGrp) / KRON_BASE ^ (gCur * len + len - 1)) / powStride =
          (pFwd * qGrp) / KRON_BASE ^ ((gCur + 1) * len + len - 1) := by
        rw [hpowStride, Nat.div_div_eq_div_mul, ← Nat.pow_add]
        have hexp : gCur * len + len - 1 + len = (gCur + 1) * len + len - 1 := by
          have : (gCur + 1) * len = gCur * len + len := by ring
          omega
        rw [hexp]
      have hmap_eq :
          List.map (fun x => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + (gCur + (x + 1))))) (24 * blkJ + (j0 + (gCur + (x + 1)))) k)) (List.range r) =
          List.map (fun t => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + ((gCur + 1) + t)))) (24 * blkJ + (j0 + ((gCur + 1) + t))) k)) (List.range r) := by
        apply List.map_congr_left; intro x _
        apply sumNat_congr; intro k _
        rw [show gCur + (x + 1) = (gCur + 1) + x by omega]
      rw [hdiv_next, hmap_eq, show j0 + gCur + 1 = j0 + (gCur + 1) by omega]
      -- Compute exact `ae` via `kronGroupDot_eq` + `signedDot_of_biasedDot` + `H600UpperP2_toInt`!
      have hgCur_lt : gCur < G := by omega
      have hdot_raw :
          ((pFwd * qGrp) / KRON_BASE ^ (gCur * len + len - 1)) % KRON_BASE =
          sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k *
                               colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + gCur))) (24 * blkJ + (j0 + gCur)) k) := by
        rw [hPFwd, hQGrp]
        exact kronGroupDot_eq len G hlen1 hlen600
          (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k)
          (fun g m => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + g))) (24 * blkJ + (j0 + g)) m)
          (fun k _ => colDig_lt _ _ k) (fun g _ m _ => colDig_lt _ _ m) gCur hgCur_lt
      have hae_eq :
          natAbsDiff
            ((H600UpperP2 cert ma aMatP2 kn2SubP2 alP2 blkI i blkJ (j0 + gCur)).p +
              shift * (R_ENTRY_BIAS * (sI + sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + gCur))) (24 * blkJ + (j0 + gCur)) k))))
            ((H600UpperP2 cert ma aMatP2 kn2SubP2 alP2 blkI i blkJ (j0 + gCur)).n +
              shift * (((pFwd * qGrp) / KRON_BASE ^ (gCur * len + len - 1)) % KRON_BASE + len * R_ENTRY_BIAS_SQ)) =
          Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + gCur))) := by
        rw [E600N_eq cert shift (by omega) (by omega)]
        have hcast : ∀ a b : Nat, (a : Int) = (b : Int) → a = b := fun _ _ h => Int.ofNat.inj h
        apply hcast
        have hnatAbs_abs : ∀ z : Int, (z.natAbs : Int) = |z| := fun z => by
          cases z with
          | ofNat n => simp [abs_of_nonneg (Int.ofNat_nonneg n)]
          | negSucc n =>
            have hneg : Int.negSucc n ≤ 0 := by omega
            rw [abs_of_nonpos hneg]; omega
        rw [natAbsDiff_eq_intAbs, hnatAbs_abs, hnatAbs_abs]
        apply congrArg (fun z : Int => |z|)
        rw [hdot_raw, hSI]
        have hH := H600UpperP2_toInt cert blkI i blkJ (j0 + gCur) hbi hbj hi (by omega)
        have hR := R_dot_trunc cert.rCols len hlen600 ⟨24 * blkI + i, by omega⟩ ⟨24 * blkJ + (j0 + gCur), by omega⟩ (by dsimp only [len]; omega)
        have hSD := signedDot_of_biasedDot len
          (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k)
          (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + gCur))) (24 * blkJ + (j0 + gCur)) k)
        unfold E600
        rw [← hH, hR, ← hSD]
        unfold P2.toInt
        push_cast
        ring
      by_cases hskip : (blkI == blkJ && decide (j0 + gCur ≤ i)) = true
      · simp only [hskip, ↓reduceIte]
        have hrec := ih (gCur + 1) (by omega) curOffI curOffJ
        constructor
        · rw [hrec.1]
          have hsp := sumNat_split 1 r (fun t =>
            if blkI == blkJ && j0 + (gCur + t) ≤ i then 0
            else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + (gCur + t)))))
          rw [show 1 + r = r + 1 by omega] at hsp
          rw [hsp]
          simp only [sumNat_one_eq, Nat.zero_add, Nat.add_zero, hskip, ↓reduceIte]
          apply congrArg (curOffI + ·)
          apply sumNat_congr; intro t _
          rw [show gCur + (1 + t) = gCur + 1 + t by omega]
        · intro c hc
          rw [hrec.2 c hc]
          apply congrArg (curOffJ.get c + ·)
          by_cases hce : c = j0 + gCur
          · subst hce
            simp only [hskip, Bool.not_true, and_false, ↓reduceIte]
            simp [show ¬(j0 + (gCur + 1) ≤ j0 + gCur) by omega]
          · have hiff : (j0 + (gCur + 1) ≤ c) ↔ (j0 + gCur ≤ c) := by omega
            simp [hiff]
      · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
        have hrec := ih (gCur + 1) (by omega)
          (curOffI + Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + gCur))))
          (curOffJ.modify (j0 + gCur) (· + Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + gCur)))))
        rw [hae_eq]
        constructor
        · rw [hrec.1]
          have hsp := sumNat_split 1 r (fun t =>
            if blkI == blkJ && j0 + (gCur + t) ≤ i then 0
            else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + (gCur + t)))))
          rw [show 1 + r = r + 1 by omega] at hsp
          rw [hsp]
          simp only [sumNat_one_eq, Nat.zero_add, Nat.add_zero, hskip, Bool.false_eq_true, ↓reduceIte]
          have htail : sumNat r (fun t =>
              if blkI == blkJ && j0 + (gCur + 1 + t) ≤ i then 0
              else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + (gCur + 1 + t))))) =
            sumNat r (fun t =>
              if blkI == blkJ && j0 + (gCur + (1 + t)) ≤ i then 0
              else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + (j0 + (gCur + (1 + t)))))) := by
            apply sumNat_congr; intro t _; rw [show gCur + 1 + t = gCur + (1 + t) by omega]
          rw [htail]; omega
        · intro c hc
          rw [hrec.2 c hc]
          by_cases hce : c = j0 + gCur
          · subst hce
            rw [Vec24.get_modify_eq _ _ (by omega)]
            simp only [show ¬(j0 + (gCur + 1) ≤ j0 + gCur) by omega, false_and, ↓reduceIte, Nat.add_zero]
            have hnot : (!(blkI == blkJ && decide (j0 + gCur ≤ i))) = true := by
              cases hb : (blkI == blkJ && decide (j0 + gCur ≤ i)) <;> simp_all
            simp [show j0 + gCur ≤ j0 + gCur ∧ j0 + gCur < j0 + G by omega, hnot]
          · rw [Vec24.get_modify_ne _ _ _ (by omega) hc (fun h => hce h.symm)]
            have hiff : (j0 + (gCur + 1) ≤ c) ↔ (j0 + gCur ≤ c) := by omega
            simp [hiff]
  have h0 := hloop G 0 (Nat.zero_add G) offI offJ
  simp only [Nat.zero_mul, Nat.zero_add, Nat.add_zero] at h0
  rw [← hSumsG] at h0
  exact h0

private theorem diagEntryP2_spec (cert : LeechOrbitCert)
    (blkI i : Nat) (hbi : blkI < 25) (hi : i < 24) (shift pFwd sI : Nat)
    (hpair : packColFwdPadAux (24 * (blkI + 1)) 0 (24 * blkI + i) ((cert.rCols.get blkI).get i) 1 0 0 = (pFwd, sI)) :
    let len := 24 * (blkI + 1)
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let powLm1 := KRON_BASE ^ (len - 1)
    let colI := (cert.rCols.get blkI).get i
    let (ePos, eNeg) := diagEntryP2 cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 blkI i pFwd sI colI
    (ePos : Int) - (eNeg : Int) = E600 cert shift ⟨24 * blkI + i, by omega⟩ ⟨24 * blkI + i, by omega⟩ := by
  intro len ma aMatP2 kn2SubP2 alP2 powLm1 colI
  have hcol_eq : colI = getRCol600 cert.rCols (24 * blkI + i) := by
    unfold getRCol600
    rw [show (24 * blkI + i) / 24 = blkI by omega, show (24 * blkI + i) % 24 = i by omega]
  have hfwd := packColFwdPadAux_spec len 0 (24 * blkI + i) colI 0 0
  have hrev := packColRevPadAux_spec len 0 (24 * blkI + i) colI 0 0
  simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one, Nat.zero_mul, Nat.zero_add] at hfwd hrev
  have hp_eq : pFwd = sumNat len (fun k => colDig colI (24 * blkI + i) k * KRON_BASE ^ k) :=
    congrArg Prod.fst (hpair.symm.trans hfwd)
  have hs_eq : sI = sumNat len (fun k => colDig colI (24 * blkI + i) k) :=
    congrArg Prod.snd (hpair.symm.trans hfwd)
  unfold diagEntryP2
  rw [hrev]
  dsimp only
  rw [hp_eq, hs_eq]
  have hdot := kronGroupDot_eq len 1 (by omega) (by omega)
    (fun k => colDig colI (24 * blkI + i) k)
    (fun _ m => colDig colI (24 * blkI + i) m)
    (fun k _ => colDig_lt _ _ k) (fun _ _ m _ => colDig_lt _ _ m) 0 (by decide)
  simp only [sumNat_one_eq, Nat.zero_add, Nat.pow_zero, Nat.mul_one, Nat.zero_mul] at hdot
  rw [hdot]
  have hH := H600UpperP2_toInt cert blkI i blkI i (Nat.le_refl blkI) hbi hi hi
  have hR := R_dot_trunc cert.rCols len (by dsimp only [len]; omega) ⟨24 * blkI + i, by omega⟩ ⟨24 * blkI + i, by omega⟩ (by dsimp only [len]; omega)
  have hSD := signedDot_of_biasedDot len
    (fun k => colDig colI (24 * blkI + i) k)
    (fun k => colDig colI (24 * blkI + i) k)
  unfold E600
  rw [← hH, hR, ← hcol_eq, ← hSD]
  unfold P2.toInt
  push_cast
  ring

private theorem procRowVsBlock_spec (cert : LeechOrbitCert)
    (blkI i blkJ : Nat) (hbi : blkI ≤ blkJ) (hbj : blkJ < 25) (hi : i < 24)
    (shift offI : Nat) (offJ : Vec24 Nat) (pFwd sI : Nat)
    (hpair : packColFwdPadAux (24 * (blkI + 1)) 0 (24 * blkI + i) ((cert.rCols.get blkI).get i) 1 0 0 = (pFwd, sI)) :
    let len := 24 * (blkI + 1)
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let powLm1 := KRON_BASE ^ (len - 1)
    let powStride := powLm1 * KRON_BASE
    let grps := packBlock4Groups (cert.rCols.get blkJ) blkJ len powStride
    let res := procRowVsBlock cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI i blkJ pFwd sI grps offI offJ
    res.1 = offI + sumNat 24 (fun j =>
      if blkI == blkJ && j ≤ i then 0
      else Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + j))) ∧
    ∀ c < 24, res.2.get c = offJ.get c +
      (if !(blkI == blkJ && c ≤ i) then
        Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + c))
       else 0) := by
  intro len ma aMatP2 kn2SubP2 alP2 powLm1 powStride
  have hpowStride : powStride = KRON_BASE ^ len := by
    dsimp only [powStride, powLm1]; rw [← Nat.pow_succ, show (len - 1).succ = len by dsimp only [len]; omega]
  have hcolI : (cert.rCols.get blkI).get i = getRCol600 cert.rCols (24 * blkI + i) := by
    unfold getRCol600; rw [show (24 * blkI + i) / 24 = blkI by omega, show (24 * blkI + i) % 24 = i by omega]
  have hfwd := packColFwdPadAux_spec len 0 (24 * blkI + i) (getRCol600 cert.rCols (24 * blkI + i)) 0 0
  simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one, Nat.zero_mul, Nat.zero_add] at hfwd
  rw [hcolI] at hpair
  have hp_eq : pFwd = sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k * KRON_BASE ^ k) :=
    congrArg Prod.fst (hpair.symm.trans hfwd)
  have hs_eq : sI = sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkI + i)) (24 * blkI + i) k) :=
    congrArg Prod.snd (hpair.symm.trans hfwd)
  have hcolJ : ∀ j < 24, (cert.rCols.get blkJ).get j = getRCol600 cert.rCols (24 * blkJ + j) := by
    intro j hj; unfold getRCol600; rw [show (24 * blkJ + j) / 24 = blkJ by omega, show (24 * blkJ + j) % 24 = j by omega]
  have hgrp : ∀ j0 (hj0 : j0 + 6 ≤ 24),
      let colsJ := cert.rCols.get blkJ
      let lst := [(colsJ.get j0, 24*blkJ+j0), (colsJ.get (j0+1), 24*blkJ+(j0+1)),
                  (colsJ.get (j0+2), 24*blkJ+(j0+2)), (colsJ.get (j0+3), 24*blkJ+(j0+3)),
                  (colsJ.get (j0+4), 24*blkJ+(j0+4)), (colsJ.get (j0+5), 24*blkJ+(j0+5))]
      packGroupRevAux len (KRON_BASE ^ len) lst 1 0 [] =
        (sumNat 6 (fun g =>
          sumNat len (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + g))) (24 * blkJ + (j0 + g)) m * KRON_BASE ^ (len - 1 - m)) *
          (KRON_BASE ^ len) ^ g),
         (List.range 6).map (fun g =>
          sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (j0 + g))) (24 * blkJ + (j0 + g)) k))) := by
    intro j0 hj0
    dsimp only
    have hs := packGroupRevAux_spec len
      [((cert.rCols.get blkJ).get j0, 24*blkJ+j0), ((cert.rCols.get blkJ).get (j0+1), 24*blkJ+(j0+1)),
       ((cert.rCols.get blkJ).get (j0+2), 24*blkJ+(j0+2)), ((cert.rCols.get blkJ).get (j0+3), 24*blkJ+(j0+3)),
       ((cert.rCols.get blkJ).get (j0+4), 24*blkJ+(j0+4)), ((cert.rCols.get blkJ).get (j0+5), 24*blkJ+(j0+5))]
      0 0 []
    simp only [Nat.pow_zero, Nat.zero_add, List.reverse_nil, List.nil_append, List.length_cons, List.length_nil] at hs
    rw [hs]
    apply Prod.ext
    · apply sumNat_congr; intro g hg
      have hpair_g :
          ([((cert.rCols.get blkJ).get j0, 24*blkJ+j0), ((cert.rCols.get blkJ).get (j0+1), 24*blkJ+(j0+1)),
            ((cert.rCols.get blkJ).get (j0+2), 24*blkJ+(j0+2)), ((cert.rCols.get blkJ).get (j0+3), 24*blkJ+(j0+3)),
            ((cert.rCols.get blkJ).get (j0+4), 24*blkJ+(j0+4)), ((cert.rCols.get blkJ).get (j0+5), 24*blkJ+(j0+5))]).getD g (0, 0) =
          (getRCol600 cert.rCols (24 * blkJ + (j0 + g)), 24 * blkJ + (j0 + g)) := by
        interval_cases g
        · exact congrArg (fun x => (x, 24 * blkJ + j0)) (hcolJ j0 (by omega))
        · exact congrArg (fun x => (x, 24 * blkJ + (j0 + 1))) (hcolJ (j0 + 1) (by omega))
        · exact congrArg (fun x => (x, 24 * blkJ + (j0 + 2))) (hcolJ (j0 + 2) (by omega))
        · exact congrArg (fun x => (x, 24 * blkJ + (j0 + 3))) (hcolJ (j0 + 3) (by omega))
        · exact congrArg (fun x => (x, 24 * blkJ + (j0 + 4))) (hcolJ (j0 + 4) (by omega))
        · exact congrArg (fun x => (x, 24 * blkJ + (j0 + 5))) (hcolJ (j0 + 5) (by omega))
      rw [hpair_g]
    · rw [show List.range 6 = [0, 1, 2, 3, 4, 5] by decide]
      simp only [List.map_cons, List.map_nil, Nat.add_zero]
      rw [hcolJ j0 (by omega), hcolJ (j0 + 1) (by omega), hcolJ (j0 + 2) (by omega),
          hcolJ (j0 + 3) (by omega), hcolJ (j0 + 4) (by omega), hcolJ (j0 + 5) (by omega)]
  have hg0 := hgrp 0 (by decide)
  have hg1 := hgrp 6 (by decide)
  have hg2 := hgrp 12 (by decide)
  have hg3 := hgrp 18 (by decide)
  simp only [Vec24.get, show 0+1=1 from rfl, show 0+2=2 from rfl, show 0+3=3 from rfl, show 0+4=4 from rfl, show 0+5=5 from rfl,
    show 6+1=7 from rfl, show 6+2=8 from rfl, show 6+3=9 from rfl, show 6+4=10 from rfl, show 6+5=11 from rfl,
    show 12+1=13 from rfl, show 12+2=14 from rfl, show 12+3=15 from rfl, show 12+4=16 from rfl, show 12+5=17 from rfl,
    show 18+1=19 from rfl, show 18+2=20 from rfl, show 18+3=21 from rfl, show 18+4=22 from rfl, show 18+5=23 from rfl] at hg0 hg1 hg2 hg3
  let q0 := sumNat 6 (fun g => sumNat len (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (0 + g))) (24 * blkJ + (0 + g)) m * KRON_BASE ^ (len - 1 - m)) * (KRON_BASE ^ len) ^ g)
  let s0 := (List.range 6).map (fun g => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (0 + g))) (24 * blkJ + (0 + g)) k))
  let q1 := sumNat 6 (fun g => sumNat len (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (6 + g))) (24 * blkJ + (6 + g)) m * KRON_BASE ^ (len - 1 - m)) * (KRON_BASE ^ len) ^ g)
  let s1 := (List.range 6).map (fun g => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (6 + g))) (24 * blkJ + (6 + g)) k))
  let q2 := sumNat 6 (fun g => sumNat len (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (12 + g))) (24 * blkJ + (12 + g)) m * KRON_BASE ^ (len - 1 - m)) * (KRON_BASE ^ len) ^ g)
  let s2 := (List.range 6).map (fun g => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (12 + g))) (24 * blkJ + (12 + g)) k))
  let q3 := sumNat 6 (fun g => sumNat len (fun m => colDig (getRCol600 cert.rCols (24 * blkJ + (18 + g))) (24 * blkJ + (18 + g)) m * KRON_BASE ^ (len - 1 - m)) * (KRON_BASE ^ len) ^ g)
  let s3 := (List.range 6).map (fun g => sumNat len (fun k => colDig (getRCol600 cert.rCols (24 * blkJ + (18 + g))) (24 * blkJ + (18 + g)) k))
  have hpack : packBlock4Groups (cert.rCols.get blkJ) blkJ len powStride = ((q0, s0), (q1, s1), (q2, s2), (q3, s3)) := by
    unfold packBlock4Groups
    dsimp only
    rw [hpowStride, hg0, hg1, hg2, hg3]
  unfold procRowVsBlock
  rw [hpack]
  dsimp only
  let r0 := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI ((pFwd * q0) / powLm1) 0 s0 offI offJ
  let r1 := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI ((pFwd * q1) / powLm1) 6 s1 r0.1 r0.2
  let r2 := procGroupCols cert ma aMatP2 kn2SubP2 alP2 shift len powStride blkI i blkJ sI ((pFwd * q2) / powLm1) 12 s2 r1.1 r1.2
  have hs0 := procGroupCols_spec cert blkI i blkJ hbi hbj hi shift 0 6 (by decide) q0 s0 offI offJ pFwd sI hp_eq hs_eq rfl rfl
  have hs1 := procGroupCols_spec cert blkI i blkJ hbi hbj hi shift 6 6 (by decide) q1 s1 r0.1 r0.2 pFwd sI hp_eq hs_eq rfl rfl
  have hs2 := procGroupCols_spec cert blkI i blkJ hbi hbj hi shift 12 6 (by decide) q2 s2 r1.1 r1.2 pFwd sI hp_eq hs_eq rfl rfl
  have hs3 := procGroupCols_spec cert blkI i blkJ hbi hbj hi shift 18 6 (by decide) q3 s3 r2.1 r2.2 pFwd sI hp_eq hs_eq rfl rfl
  constructor
  · rw [hs3.1, hs2.1, hs1.1, hs0.1]
    have hsplit24 : ∀ f : Nat → Nat,
        sumNat 24 f =
          sumNat 6 (fun g => f (0 + g)) + sumNat 6 (fun g => f (6 + g)) +
          sumNat 6 (fun g => f (12 + g)) + sumNat 6 (fun g => f (18 + g)) := by
      intro f
      have h1 := sumNat_split 6 18 f
      have h2 := sumNat_split 6 12 (fun t => f (6 + t))
      have h3 := sumNat_split 6 6 (fun t => f (6 + (6 + t)))
      have hc0 : sumNat 6 f = sumNat 6 (fun g => f (0 + g)) :=
        sumNat_congr (fun g _ => by simp only [Nat.zero_add])
      have hc2 : sumNat 6 (fun t => f (6 + (6 + t))) = sumNat 6 (fun g => f (12 + g)) :=
        sumNat_congr (fun g _ => by rw [show 6 + (6 + g) = 12 + g by omega])
      have hc3 : sumNat 6 (fun t => f (6 + (6 + (6 + t)))) = sumNat 6 (fun g => f (18 + g)) :=
        sumNat_congr (fun g _ => by rw [show 6 + (6 + (6 + g)) = 18 + g by omega])
      rw [show 6 + 18 = (24 : Nat) from rfl] at h1
      rw [show 6 + 12 = (18 : Nat) from rfl] at h2
      rw [show 6 + 6 = (12 : Nat) from rfl] at h3
      rw [h1, h2, h3, hc0, hc2, hc3]; omega
    rw [hsplit24]
    omega
  · intro c hc
    rw [hs3.2 c hc, hs2.2 c hc, hs1.2 c hc, hs0.2 c hc]
    by_cases h0 : c < 6
    · simp [show 0 ≤ c ∧ c < 6 by omega, show ¬(6 ≤ c) by omega, show ¬(12 ≤ c) by omega, show ¬(18 ≤ c) by omega]
    · by_cases h1 : c < 12
      · simp [show ¬(c < 6) by omega, show 6 ≤ c ∧ c < 12 by omega, show ¬(12 ≤ c) by omega, show ¬(18 ≤ c) by omega]
      · by_cases h2 : c < 18
        · simp [show ¬(c < 6) by omega, show ¬(c < 12) by omega, show 12 ≤ c ∧ c < 18 by omega, show ¬(18 ≤ c) by omega]
        · simp [show ¬(c < 6) by omega, show ¬(c < 12) by omega, show ¬(c < 18) by omega, show 18 ≤ c ∧ c < 24 by omega]

private theorem procBlockPair_spec (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (blkI blkJ : Nat) (hbi : blkI ≤ blkJ) (hbj : blkJ < 25)
    (shift : Nat) (offAll : Vec25 (Vec24 Nat)) :
    let len := 24 * (blkI + 1)
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let powLm1 := KRON_BASE ^ (len - 1)
    let powStride := powLm1 * KRON_BASE
    let pFwds := Vec24.ofFn (fun i => packColFwdPadAux len 0 (24 * blkI + i.val) ((cert.rCols.get blkI).get i.val) 1 0 0)
    ∀ b < 25, ∀ c < 24,
      ((procBlockPair cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI blkJ pFwds offAll).get b).get c =
      (offAll.get b).get c +
        (if b = blkI ∧ b = blkJ then
          sumNat 24 (fun j => if j = c then 0 else Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkI + j)))
         else if b = blkI then
          sumNat 24 (fun j => Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkJ + j)))
         else if b = blkJ then
          sumNat 24 (fun i => Int.natAbs (E600N cert shift (24 * blkI + i) (24 * blkJ + c)))
         else 0) := by
  intro len ma aMatP2 kn2SubP2 alP2 powLm1 powStride pFwds
  unfold procBlockPair
  dsimp only
  -- Split into `blkI = blkJ` (diagonal block) vs `blkI < blkJ` (off-diagonal block)!
  by_cases heqB : blkI = blkJ
  · subst heqB
    simp only [beq_self_eq_true, ↓reduceIte]
    -- Induction on `rem` rows `i = 0..23` (`iCur + rem = 24`)!
    have hdiag : ∀ (rem iCur : Nat) (hrem : iCur + rem = 24) (cur : Vec24 Nat),
        ∀ c < 24,
          (procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
            blkI blkI pFwds (packBlock4Groups (cert.rCols.get blkI) blkI len powStride) rem iCur cur cur).1.get c =
          cur.get c +
            (if iCur ≤ c then
              sumNat (c - iCur) (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + t)) (24 * blkI + c))) +
              sumNat (24 - c - 1) (fun t => Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkI + (c + 1 + t))))
             else 0) := by
      intro rem
      induction rem with
      | zero =>
        intro iCur hrem cur c hc
        simp only [procBlockPairRows, show ¬(iCur ≤ c) by omega, ↓reduceIte, Nat.add_zero]
      | succ r ih =>
        intro iCur hrem cur c hc
        simp only [procBlockPairRows]
        simp only [beq_self_eq_true, ↓reduceIte]
        have hiCur : iCur < 24 := by omega
        have hpF : pFwds.get iCur = packColFwdPadAux len 0 (24 * blkI + iCur) ((cert.rCols.get blkI).get iCur) 1 0 0 :=
          Vec24.get_ofFn _ ⟨iCur, hiCur⟩
        rw [hpF]
        cases hpair : packColFwdPadAux len 0 (24 * blkI + iCur) ((cert.rCols.get blkI).get iCur) 1 0 0 with
        | mk pFwd sI =>
          have hrow := procRowVsBlock_spec cert blkI iCur blkI (Nat.le_refl blkI) hbj hiCur shift (cur.get iCur) cur pFwd sI hpair
          rw [ih (iCur + 1) (by omega) _ c hc]
          by_cases hci : c = iCur
          · subst hci
            rw [Vec24.get_modify_eq _ _ hiCur, hrow.1]
            simp only [show ¬(c + 1 ≤ c) by omega, ↓reduceIte, Nat.add_zero, show c ≤ c by omega, Nat.sub_self, sumNat_zero_eq, Nat.zero_add]
            congr 1
            have hsp := sumNat_split (c + 1) (24 - c - 1) (fun j => if blkI == blkI && j ≤ c then 0 else Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkI + j)))
            rw [show (c + 1) + (24 - c - 1) = 24 by omega] at hsp
            rw [hsp]
            have hz : sumNat (c + 1) (fun j => if blkI == blkI && j ≤ c then 0 else Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkI + j))) = 0 := by
              trans sumNat (c + 1) (fun _ => 0)
              · apply sumNat_congr; intro j hj; simp [show j ≤ c by omega]
              · exact sumNat_zero (c + 1)
            rw [hz, Nat.zero_add]
            apply sumNat_congr; intro t _; simp [show ¬(c + 1 + t ≤ c) by omega]
          · rw [Vec24.get_modify_ne _ _ _ hiCur hc (fun h => hci h.symm), hrow.2 c hc]
            by_cases hlt : iCur < c
            · have hnot : (!(blkI == blkI && decide (c ≤ iCur))) = true := by simp [show ¬(c ≤ iCur) by omega]
              simp only [hnot, ↓reduceIte, show iCur + 1 ≤ c by omega, show iCur ≤ c by omega]
              have hsp := sumNat_split 1 (c - (iCur + 1)) (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + t)) (24 * blkI + c)))
              rw [show 1 + (c - (iCur + 1)) = c - iCur by omega] at hsp
              rw [hsp]
              simp only [sumNat_one_eq, Nat.zero_add, Nat.add_zero]
              have hsh : sumNat (c - (iCur + 1)) (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + 1 + t)) (24 * blkI + c))) =
                  sumNat (c - (iCur + 1)) (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + (1 + t))) (24 * blkI + c))) := by
                apply sumNat_congr; intro t _; rw [show iCur + 1 + t = iCur + (1 + t) by omega]
              rw [hsh]; omega
            · have hle : c ≤ iCur := by omega
              simp [show ¬(iCur + 1 ≤ c) by omega, show ¬(iCur ≤ c) by omega, hle]
    intro b hb c hc
    by_cases hbb : b = blkI
    · subst hbb
      rw [Vec25.get_modify_eq _ _ hb]
      have hd := hdiag 24 0 (by decide) (offAll.get b) c hc
      rw [hd]
      simp only [Nat.zero_le, ↓reduceIte, Nat.sub_zero, Nat.zero_add]
      congr 1
      have hsp := sumNat_split (c + 1) (24 - c - 1) (fun j => if j = c then 0 else Int.natAbs (E600N cert shift (24 * b + c) (24 * b + j)))
      rw [show (c + 1) + (24 - c - 1) = 24 by omega] at hsp
      rw [hsp]
      rw [sumNat_succ_eq]
      simp only [eq_self, and_self, ↓reduceIte, Nat.add_zero]
      have hlow : sumNat c (fun t => Int.natAbs (E600N cert shift (24 * b + t) (24 * b + c))) =
          sumNat c (fun j => if j = c then 0 else Int.natAbs (E600N cert shift (24 * b + c) (24 * b + j))) := by
        apply sumNat_congr; intro j hj
        simp only [show j ≠ c by omega, ↓reduceIte]
        rw [E600N_symm cert hbase shift]
      have hhi : sumNat (24 - c - 1) (fun t => Int.natAbs (E600N cert shift (24 * b + c) (24 * b + (c + 1 + t)))) =
          sumNat (24 - c - 1) (fun t => if c + 1 + t = c then 0 else Int.natAbs (E600N cert shift (24 * b + c) (24 * b + (c + 1 + t)))) := by
        apply sumNat_congr; intro t _; simp [show c + 1 + t ≠ c by omega]
      rw [hlow, hhi]
    · rw [Vec25.get_modify_ne _ _ _ hbj hb (fun h => hbb h.symm)]
      simp [hbb]
  · -- Off-diagonal block `blkI < blkJ`!
    have hbeqF : (blkI == blkJ) = false := beq_false_of_ne heqB
    simp only [hbeqF, Bool.false_eq_true, ↓reduceIte]
    have hoff : ∀ (rem iCur : Nat) (hrem : iCur + rem = 24) (curI curJ : Vec24 Nat),
        (∀ c < 24,
          (procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
            blkI blkJ pFwds (packBlock4Groups (cert.rCols.get blkJ) blkJ len powStride) rem iCur curI curJ).1.get c =
          curI.get c +
            (if iCur ≤ c then sumNat 24 (fun j => Int.natAbs (E600N cert shift (24 * blkI + c) (24 * blkJ + j))) else 0)) ∧
        (∀ c < 24,
          (procBlockPairRows cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride
            blkI blkJ pFwds (packBlock4Groups (cert.rCols.get blkJ) blkJ len powStride) rem iCur curI curJ).2.get c =
          curJ.get c +
            sumNat rem (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + t)) (24 * blkJ + c)))) := by
      intro rem
      induction rem with
      | zero =>
        intro iCur hrem curI curJ
        simp only [procBlockPairRows, sumNat_zero_eq, Nat.add_zero]
        exact ⟨fun c _ => by simp [show ¬(iCur ≤ c) by omega], fun _ _ => by simp⟩
      | succ r ih =>
        intro iCur hrem curI curJ
        simp only [procBlockPairRows]
        simp only [hbeqF, Bool.false_eq_true, ↓reduceIte]
        have hiCur : iCur < 24 := by omega
        have hpF : pFwds.get iCur = packColFwdPadAux len 0 (24 * blkI + iCur) ((cert.rCols.get blkI).get iCur) 1 0 0 :=
          Vec24.get_ofFn _ ⟨iCur, hiCur⟩
        rw [hpF]
        cases hpair : packColFwdPadAux len 0 (24 * blkI + iCur) ((cert.rCols.get blkI).get iCur) 1 0 0 with
        | mk pFwd sI =>
          have hrow := procRowVsBlock_spec cert blkI iCur blkJ hbi hbj hiCur shift (curI.get iCur) curJ pFwd sI hpair
          simp only [hbeqF, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Bool.not_false] at hrow
          constructor
          · intro c hc
            rw [(ih (iCur + 1) (by omega) _ _).1 c hc]
            by_cases hci : c = iCur
            · subst hci
              rw [Vec24.get_modify_eq _ _ hiCur, hrow.1]
              simp [show ¬(c + 1 ≤ c) by omega]
            · rw [Vec24.get_modify_ne _ _ _ hiCur hc (fun h => hci h.symm)]
              have hiff : iCur + 1 ≤ c ↔ iCur ≤ c := by omega
              simp [hiff]
          · intro c hc
            rw [(ih (iCur + 1) (by omega) _ _).2 c hc, hrow.2 c hc]
            have hsp := sumNat_split 1 r (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + t)) (24 * blkJ + c)))
            rw [show 1 + r = r + 1 by omega] at hsp
            rw [hsp]
            simp only [sumNat_one_eq, Nat.zero_add, Nat.add_zero]
            have hsh : sumNat r (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + 1 + t)) (24 * blkJ + c))) =
                sumNat r (fun t => Int.natAbs (E600N cert shift (24 * blkI + (iCur + (1 + t))) (24 * blkJ + c))) := by
              apply sumNat_congr; intro t _; rw [show iCur + 1 + t = iCur + (1 + t) by omega]
            rw [hsh]; omega
    have ho := hoff 24 0 (by decide) (offAll.get blkI) (offAll.get blkJ)
    intro b hb c hc
    by_cases hbj_eq : b = blkJ
    · subst hbj_eq
      rw [Vec25.get_modify_eq _ _ hb, ho.2 c hc]
      simp only [show ¬(b = blkI) by omega, false_and, ↓reduceIte, Nat.zero_add]
    · rw [Vec25.get_modify_ne _ _ _ hbj hb (fun h => hbj_eq h.symm)]
      by_cases hbi_eq : b = blkI
      · subst hbi_eq
        rw [Vec25.get_modify_eq _ _ hb, ho.1 c hc]
        simp [heqB]
      · rw [Vec25.get_modify_ne _ _ _ (by omega) hb (fun h => hbi_eq h.symm)]
        simp [hbi_eq, hbj_eq]

private theorem checkDiagsAux_spec (cert : LeechOrbitCert)
    (blkI : Nat) (hbi : blkI < 25) (shift : Nat) (offBlkI : Vec24 Nat) :
    let len := 24 * (blkI + 1)
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let powLm1 := KRON_BASE ^ (len - 1)
    let colsI := cert.rCols.get blkI
    let pFwds := Vec24.ofFn (fun i => packColFwdPadAux len 0 (24 * blkI + i.val) (colsI.get i.val) 1 0 0)
    ∀ (rem iCur : Nat) (hrem : iCur + rem = 24),
      checkDiagsAux cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 blkI pFwds colsI offBlkI rem iCur = true →
      ∀ (i : Nat), iCur ≤ i → (hi : i < 24) →
        (offBlkI.get i : Int) < E600 cert shift ⟨24 * blkI + i, by omega⟩ ⟨24 * blkI + i, by omega⟩ := by
  intro len ma aMatP2 kn2SubP2 alP2 powLm1 colsI pFwds rem
  induction rem with
  | zero => intro iCur hrem _ i hi1 hi2; omega
  | succ r ih =>
    intro iCur hrem hok i hi1 hi2
    simp only [checkDiagsAux] at hok
    have hiCur : iCur < 24 := by omega
    have hpF : pFwds.get iCur = packColFwdPadAux len 0 (24 * blkI + iCur) (colsI.get iCur) 1 0 0 :=
      Vec24.get_ofFn _ ⟨iCur, hiCur⟩
    rw [hpF] at hok
    cases hpair : packColFwdPadAux len 0 (24 * blkI + iCur) (colsI.get iCur) 1 0 0 with
    | mk pFwd sI =>
      rw [hpair] at hok
      split at hok
      · rename_i hlt
        by_cases hic : i = iCur
        · subst hic
          have hdiag := diagEntryP2_spec cert blkI i hbi hiCur shift pFwd sI hpair
          dsimp only [ma, aMatP2, kn2SubP2, alP2, colsI, len, powLm1] at hlt
          dsimp only at hdiag
          rw [← hdiag]
          omega
        · exact ih (iCur + 1) (by omega) hok i (by omega) hi2
      · cases hok

private theorem procOuterBlockCols_spec (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (blkI : Nat) (hbi : blkI < 25) (rem blkJ0 : Nat) (hrem : blkJ0 + rem = 25) (hge : blkI ≤ blkJ0)
    (off0 : Vec25 (Vec24 Nat)) (b : Nat) (hb : b < 25) (c : Nat) (hc : c < 24) :
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let shift := 2 ^ (39 - 2 * cert.bRBits)
    let len := 24 * (blkI + 1)
    let powLm1 := KRON_BASE ^ (len - 1)
    let powStride := powLm1 * KRON_BASE
    let pFwds := Vec24.ofFn (fun i => packColFwdPadAux len 0 (24 * blkI + i.val) ((cert.rCols.get blkI).get i.val) 1 0 0)
    ((procOuterBlockCols cert ma aMatP2 kn2SubP2 alP2 shift len powLm1 powStride blkI pFwds rem blkJ0 off0).get b).get c =
    (off0.get b).get c +
      (if b = blkI then
        sumNat rem (fun t =>
          sumNat 24 (fun j =>
            if blkJ0 + t = blkI ∧ j = c then 0
            else Int.natAbs (E600N cert shift (24 * blkI + c) (24 * (blkJ0 + t) + j))))
       else if blkJ0 ≤ b then
        sumNat 24 (fun i => Int.natAbs (E600N cert shift (24 * blkI + i) (24 * b + c)))
       else 0) := by
  induction rem generalizing blkJ0 off0 with
  | zero =>
    simp only [procOuterBlockCols, sumNat_zero_eq]
    by_cases h1 : b = blkI
    · simp [h1]
    · simp [h1, show ¬(blkJ0 ≤ b) by omega]
  | succ r ih =>
    simp only [procOuterBlockCols]
    have hstep := procBlockPair_spec cert hbase blkI blkJ0 hge (by omega) (2 ^ (39 - 2 * cert.bRBits)) off0 b hb c hc
    rw [ih (blkJ0 + 1) (by omega) (by omega) _, hstep]
    by_cases hbi_eq : b = blkI
    · subst hbi_eq
      simp only [↓reduceIte]
      have hsp := sumNat_split 1 r (fun t =>
        sumNat 24 (fun j =>
          if blkJ0 + t = b ∧ j = c then 0
          else Int.natAbs (E600N cert (2 ^ (39 - 2 * cert.bRBits)) (24 * b + c) (24 * (blkJ0 + t) + j))))
      rw [show 1 + r = r + 1 by omega] at hsp
      rw [hsp]
      simp only [sumNat_one_eq, Nat.add_zero]
      have hsh : sumNat r (fun t => sumNat 24 (fun j => if blkJ0 + 1 + t = b ∧ j = c then 0 else Int.natAbs (E600N cert (2 ^ (39 - 2 * cert.bRBits)) (24 * b + c) (24 * (blkJ0 + 1 + t) + j)))) =
          sumNat r (fun t => sumNat 24 (fun j => if blkJ0 + (1 + t) = b ∧ j = c then 0 else Int.natAbs (E600N cert (2 ^ (39 - 2 * cert.bRBits)) (24 * b + c) (24 * (blkJ0 + (1 + t)) + j)))) := by
        apply sumNat_congr; intro t _; apply sumNat_congr; intro j _; rw [show blkJ0 + 1 + t = blkJ0 + (1 + t) by omega]
      rw [hsh]
      by_cases hje : b = blkJ0
      · subst hje; simp; omega
      · simp [hje, show blkJ0 ≠ b by omega]; omega
    · by_cases hbj_eq : b = blkJ0
      · subst hbj_eq
        simp [hbi_eq, show ¬(b + 1 ≤ b) by omega]
      · simp only [hbi_eq, hbj_eq, false_and, ↓reduceIte, Nat.add_zero]
        have hiff : blkJ0 + 1 ≤ b ↔ blkJ0 ≤ b := by omega
        simp [hiff]

private theorem sumFinInt_600_offDiag_eq (cert : LeechOrbitCert) (shift blkStart c : Nat)
    (hc : c < 24) (p : Fin 600) (hp_val : 24 * blkStart + c = p.val) :
    sumFinInt 600 (fun q => if q == p then 0 else (Int.natAbs (E600 cert shift p q) : Int)) =
    ((sumNat 25 (fun bl => sumNat 24 (fun j =>
      if bl = blkStart ∧ j = c then 0
      else Int.natAbs (E600N cert shift p.val (24 * bl + j)))) : Nat) : Int) := by
  rw [sumFinInt_eq_sumNatInt 600 _ (fun q => if hq : q < 600 then (if (⟨q, hq⟩ : Fin 600) == p then 0 else (Int.natAbs (E600 cert shift p ⟨q, hq⟩) : Int)) else 0) (fun q => by simp [q.isLt])]
  rw [sumNat_cast_int]
  have hblk_split : ∀ (m : Nat) (f : Nat → Int),
      sumNatInt (24 * m) f = sumNatInt m (fun bl => sumNatInt 24 (fun j => f (24 * bl + j))) := by
    intro m f
    induction m with
    | zero => rw [show 24 * 0 = 0 from rfl, sumNatInt_zero_eq, sumNatInt_zero_eq]
    | succ k ihk =>
      rw [show 24 * (k + 1) = 24 * k + 24 by omega, sumNatInt_split, ihk, sumNatInt_succ_eq k]
      congr 1
      apply sumNatInt_congr; intro j _; rw [show j + 24 * k = 24 * k + j by omega]
  conv => lhs; arg 1; rw [show (600 : Nat) = 24 * 25 by decide]
  rw [hblk_split 25]
  apply sumNatInt_congr; intro bl hbl
  rw [sumNat_cast_int]
  apply sumNatInt_congr; intro j hj
  have hq600 : 24 * bl + j < 600 := by omega
  simp only [hq600, ↓reduceDIte]
  by_cases hqp : bl = blkStart ∧ j = c
  · have heq : (⟨24 * bl + j, hq600⟩ : Fin 600) = p :=
      Fin.ext (by dsimp only; rw [hqp.1, hqp.2, hp_val])
    rw [heq]
    simp [hqp]
  · have hne : (⟨24 * bl + j, hq600⟩ : Fin 600) ≠ p := by
      intro h; have hv := congrArg Fin.val h; dsimp only at hv; omega
    simp only [hqp, hne, beq_iff_eq, ↓reduceIte]
    rw [E600N_eq cert shift p.isLt hq600]

private theorem procOuterBlockStep_spec (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (blkStart : Nat) (hbs : blkStart < 25) (offIn offNext : Vec25 (Vec24 Nat)) :
    let ma := (precomputeMA cert.aMat).map (fun r => r.map P2.ofInt)
    let aMatP2 := cert.aMat.map (fun r => r.map P2.ofInt)
    let kn2SubP2 := P2.ofInt (dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64)
    let alP2 := P2.ofInt cert.alNum
    let shift := 2 ^ (39 - 2 * cert.bRBits)
    procOuterBlockStep cert ma aMatP2 kn2SubP2 alP2 shift blkStart offIn = some offNext →
    (∀ b < 25, ∀ c < 24,
      (offNext.get b).get c =
      (offIn.get b).get c +
        (if b = blkStart then
          sumNat (25 - blkStart) (fun t =>
            sumNat 24 (fun j =>
              if blkStart + t = blkStart ∧ j = c then 0
              else Int.natAbs (E600N cert shift (24 * blkStart + c) (24 * (blkStart + t) + j))))
         else if blkStart ≤ b then
          sumNat 24 (fun i => Int.natAbs (E600N cert shift (24 * blkStart + i) (24 * b + c)))
         else 0)) ∧
    (∀ (c : Nat) (hc : c < 24),
      ((offNext.get blkStart).get c : Int) <
        E600 cert shift ⟨24 * blkStart + c, by omega⟩ ⟨24 * blkStart + c, by omega⟩) := by
  intro ma aMatP2 kn2SubP2 alP2 shift hstep
  unfold procOuterBlockStep at hstep
  dsimp only at hstep
  split at hstep
  · rename_i hdiag_ok
    injection hstep with hoffNext
    rw [← hoffNext]
    constructor
    · intro b hb c hc
      exact procOuterBlockCols_spec cert hbase blkStart hbs (25 - blkStart) blkStart (by omega) (Nat.le_refl blkStart) offIn b hb c hc
    · intro c hc
      exact checkDiagsAux_spec cert blkStart hbs shift _ 24 0 (by decide) hdiag_ok c (Nat.zero_le c) hc
  · cases hstep

private theorem iterOptionSteps_gersh_spec (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (shift : Nat)
    (step : Nat → Vec25 (Vec24 Nat) → Option (Vec25 (Vec24 Nat)))
    (hstep_ok : ∀ (blkStart : Nat) (hbs : blkStart < 25) (offIn offNext : Vec25 (Vec24 Nat)),
      step blkStart offIn = some offNext →
      (∀ b < 25, ∀ c < 24,
        (offNext.get b).get c =
        (offIn.get b).get c +
          (if b = blkStart then
            sumNat (25 - blkStart) (fun t =>
              sumNat 24 (fun j =>
                if blkStart + t = blkStart ∧ j = c then 0
                else Int.natAbs (E600N cert shift (24 * blkStart + c) (24 * (blkStart + t) + j))))
           else if blkStart ≤ b then
            sumNat 24 (fun i => Int.natAbs (E600N cert shift (24 * blkStart + i) (24 * b + c)))
           else 0)) ∧
      (∀ (c : Nat) (hc : c < 24),
        ((offNext.get blkStart).get c : Int) <
          E600 cert shift ⟨24 * blkStart + c, by omega⟩ ⟨24 * blkStart + c, by omega⟩)) :
    ∀ (cnt blkStart : Nat), blkStart + cnt = 25 → ∀ (offIn : Vec25 (Vec24 Nat)),
      (∀ b, blkStart ≤ b → b < 25 → ∀ c < 24,
        (offIn.get b).get c = sumNat blkStart (fun bl =>
          sumNat 24 (fun i => Int.natAbs (E600N cert shift (24 * bl + i) (24 * b + c))))) →
      (iterOptionSteps step cnt blkStart offIn).isSome = true →
      ∀ p : Fin 600, 24 * blkStart ≤ p.val →
        sumFinInt 600 (fun q => if q == p then 0 else (Int.natAbs (E600 cert shift p q) : Int)) <
          E600 cert shift p p := by
  intro cnt
  induction cnt with
  | zero => intro blkStart hsum _ _ _ p hp; omega
  | succ r ih =>
    intro blkStart hsum offIn hinv hsome p hp
    simp only [iterOptionSteps] at hsome
    cases hstep : step blkStart offIn with
    | none => simp [hstep] at hsome
    | some offNext =>
      rw [hstep] at hsome
      dsimp only at hsome
      have hst := hstep_ok blkStart (by omega) offIn offNext hstep
      by_cases hp_in : p.val < 24 * (blkStart + 1)
      · let c := p.val % 24
        have hc : c < 24 := Nat.mod_lt _ (by decide)
        have hp_val : 24 * blkStart + c = p.val := by dsimp only [c]; omega
        have hp_eq : p = ⟨24 * blkStart + c, by omega⟩ := Fin.ext hp_val.symm
        have hlt := hst.2 c hc
        rw [← hp_eq] at hlt
        have hoff_eq :
            (offNext.get blkStart).get c =
            sumNat 25 (fun bl => sumNat 24 (fun j =>
              if bl = blkStart ∧ j = c then 0
              else Int.natAbs (E600N cert shift p.val (24 * bl + j)))) := by
          rw [hst.1 blkStart (by omega) c hc, hinv blkStart (Nat.le_refl _) (by omega) c hc]
          simp only [↓reduceIte]
          have hsp := sumNat_split blkStart (25 - blkStart) (fun bl => sumNat 24 (fun j =>
            if bl = blkStart ∧ j = c then 0
            else Int.natAbs (E600N cert shift p.val (24 * bl + j))))
          rw [show blkStart + (25 - blkStart) = 25 by omega] at hsp
          rw [hsp]
          refine congrArg₂ (· + ·) ?_ ?_
          · apply sumNat_congr; intro bl hbl
            apply sumNat_congr; intro j hj
            simp only [show ¬(bl = blkStart ∧ j = c) by omega, ↓reduceIte]
            rw [← hp_val, E600N_symm cert hbase shift]
          · apply sumNat_congr; intro t ht
            apply sumNat_congr; intro j hj
            rw [← hp_val]
        rw [sumFinInt_600_offDiag_eq cert shift blkStart c hc p hp_val, ← hoff_eq]
        exact hlt
      · apply ih (blkStart + 1) (by omega) offNext _ hsome p (by omega)
        intro b hb1 hb2 c hc
        rw [hst.1 b hb2 c hc, hinv b (by omega) hb2 c hc]
        simp only [show b ≠ blkStart by omega, show blkStart ≤ b by omega, ↓reduceIte, sumNat_succ_eq]

/-- PURE-KERNEL SOUNDNESS OF `checkGersh600Nat`:
    Whenever `BaseMomentsExact cert.k0Num cert.base` and `checkGersh600Nat cert = true`,
    `2 * cert.bRBits ≤ 39` and `IsCholeskyGershgorinCert 600 (H600Int cert) (unpackREntry cert.rCols) (2^(39 - 2*bRBits))`! -/
theorem checkGersh600Nat_sound (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (hchk : checkGersh600Nat cert = true) :
    2 * cert.bRBits ≤ 39 ∧
    IsCholeskyGershgorinCert 600 (H600Int cert) (unpackREntry cert.rCols) (2 ^ (39 - 2 * cert.bRBits)) := by
  unfold checkGersh600Nat at hchk
  cases hbr : decide (2 * cert.bRBits ≤ 39) with
  | false => simp [hbr] at hchk
  | true =>
    have hbr_le : 2 * cert.bRBits ≤ 39 := decide_eq_true_eq.mp hbr
    simp only [hbr, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hchk
    unfold gershRun procOuterBlocks at hchk
    refine ⟨hbr_le, H600Int_symm cert hbase, ?_⟩
    intro p
    have hres := iterOptionSteps_gersh_spec cert hbase (2 ^ (39 - 2 * cert.bRBits)) _
      (fun blkStart hbs offIn offNext hst => procOuterBlockStep_spec cert hbase blkStart hbs offIn offNext hst)
      25 0 (by decide) (Vec25.replicate (Vec24.replicate 0))
      (fun b _ hb c hc => by
        have hr1 : (Vec25.replicate (Vec24.replicate 0)).get b = Vec24.replicate 0 := by
          interval_cases b <;> rfl
        have hr2 : (Vec24.replicate 0).get c = 0 := by
          interval_cases c <;> rfl
        rw [hr1, hr2, sumNat_zero_eq])
      hchk p (Nat.zero_le p.val)
    have hEqL :
        sumFinInt 600 (fun q => if q == p then 0 else (Int.natAbs (E600 cert (2 ^ (39 - 2 * cert.bRBits)) p q) : Int)) =
        sumFinInt 600 (fun j => if j == p then 0 else
          (Int.natAbs (H600Int cert p j - sumFinInt 600 (fun k => unpackREntry cert.rCols k p * unpackREntry cert.rCols k j) * ((2 ^ (39 - 2 * cert.bRBits) : Nat) : Int)) : Int)) :=
      sumFinInt_congr (fun _ => rfl)
    have hEqR :
        E600 cert (2 ^ (39 - 2 * cert.bRBits)) p p =
        H600Int cert p p - sumFinInt 600 (fun k => unpackREntry cert.rCols k p * unpackREntry cert.rCols k p) * ((2 ^ (39 - 2 * cert.bRBits) : Nat) : Int) := rfl
    rw [hEqL, hEqR] at hres
    exact hres

/-! ### Part 4: Transcendental Envelope Reduction & End-to-End Theorem L7 -/

private theorem vecBlochTerm_ge_env
    (henv : UniversalEnvelopesSound)
    (k0 v : Vec24I) (hk0 : InLeechInt k0) (hv : InLeechInt v) (hv32 : dot24 v v = 32)
    (box : DSBox) (Wvv4 WI4 Δ6 : ℝ) (hbox : InDSBox box Wvv4 WI4 Δ6)
    (δ u : Fin 24 → ℝ) (hV : InVoronoiT8 δ) :
    let η : Fin 24 → ℝ := fun a => 2 * sqrt8 * δ a
    let r : Fin 8 := phase8 v k0
    let k : Fin 24 → ℝ := fun i => t8Point k0 i + δ i
    ((256 * (box.wvvLo : Int) * (envR4Min r).d0 : Int) : ℝ) * (dot24R v u) ^ 2
      - ((2048 * (box.wiHi : Int) * (envR4Max r).d0 : Int) : ℝ) * normSq24R u
      + ((16 * (box.wvvLo : Int) * (envR4Min r).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2
      - ((128 * (box.wiHi : Int) * (envR4Max r).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u
      + (((box.wvvLo : Int) * (envR4Min r).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2
      - ((8 * (box.wiHi : Int) * (envR4Max r).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u
      ≤ ((2 : ℝ) ^ 39) * vecBlochTerm Wvv4 WI4 k u v := by
  intro η r k
  rcases hbox with ⟨hwvv, hwi0, hwi, _⟩
  have hsq8 : sqrt8 ^ 2 = 8 := sqrt8_sq
  have hne8 : sqrt8 ≠ 0 := sqrt8_ne_zero
  -- 1. Express `inner24R (unimVec v) k` as `inner24R (unimVec v) (t8Point k0) + y`
  let y : ℝ := inner24R (unimVec v) δ
  have hk_dot : inner24R (unimVec v) k = inner24R (unimVec v) (t8Point k0) + y := by
    dsimp only [k, y]
    rw [inner24R_eq_sumFin, inner24R_eq_sumFin, inner24R_eq_sumFin, ← sumFin_add]
    apply sumFin_congr; intro i; ring
  have hy_cap : |y| ≤ (1 : ℝ) / 4 := inVoronoiT8_r4_cap hV hv hv32
  have hy_eta : y = dot24R v η / 16 := by
    dsimp only [y, η]
    rw [inner24R_unimVec]
    have hdot_sc : dot24R v (fun a => 2 * sqrt8 * δ a) = 2 * sqrt8 * dot24R v δ := by
      rw [dot24R_eq_sumFin, dot24R_eq_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro i; ring
    rw [hdot_sc]
    field_simp [hne8]
    rw [hsq8]; ring
  have hvu_sq : (inner24R (unimVec v) u) ^ 2 = (dot24R v u) ^ 2 / 8 := by
    rw [inner24R_unimVec, div_pow, hsq8]
  -- 2. Apply `1 - cos ≥ 0` weight replacement BEFORE universal envelopes!
  have h1cos_nn : 0 ≤ 1 - Real.cos (2 * Real.pi * inner24R (unimVec v) k) := by
    have := Real.cos_le_one (2 * Real.pi * inner24R (unimVec v) k)
    linarith
  have hwt_le :
      ((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2 -
        ((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u ≤
      Wvv4 * (inner24R (unimVec v) u) ^ 2 - WI4 * normSq24R u := by
    have h1 : ((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2 ≤
        Wvv4 * (inner24R (unimVec v) u) ^ 2 :=
      mul_le_mul_of_nonneg_right hwvv (sq_nonneg _)
    have h2 : WI4 * normSq24R u ≤ ((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u :=
      mul_le_mul_of_nonneg_right hwi (normSq24R_nonneg u)
    linarith
  have hstep1 :
      (1 - Real.cos (2 * Real.pi * inner24R (unimVec v) k)) *
        (((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2 -
          ((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u) ≤
      vecBlochTerm Wvv4 WI4 k u v := by
    unfold vecBlochTerm
    exact mul_le_mul_of_nonneg_left hwt_le h1cos_nn
  -- 3. Collapse phase via `phase8_collapse` and apply `UniversalEnvelopesSound`!
  have hph : 1 - Real.cos (2 * Real.pi * inner24R (unimVec v) k) =
      1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) := by
    rw [hk_dot]; exact phase8_collapse hv hk0 y
  rcases henv.1 r y hy_cap with ⟨hmin, hmax⟩
  have hwvv_nn : 0 ≤ ((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2 := by
    apply mul_nonneg _ (sq_nonneg _)
    apply div_nonneg (Nat.cast_nonneg _) (by unfold D_C; norm_num)
  have hwi_nn : 0 ≤ ((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u := by
    apply mul_nonneg _ (normSq24R_nonneg u)
    apply div_nonneg (Nat.cast_nonneg _) (by unfold D_C; norm_num)
  have hstep2 :
      (envR4Min r).evalR y * (((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2) -
      (envR4Max r).evalR y * (((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u) ≤
      (1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y)) *
        (((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2 -
          ((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u) := by
    have h1 := mul_le_mul_of_nonneg_right hmin hwvv_nn
    have h2 := mul_le_mul_of_nonneg_right hmax hwi_nn
    linarith
  have hcomb :
      ((2 : ℝ) ^ 39) * ((envR4Min r).evalR y * (((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2) -
        (envR4Max r).evalR y * (((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u)) ≤
      ((2 : ℝ) ^ 39) * vecBlochTerm Wvv4 WI4 k u v := by
    rw [hph] at hstep1
    exact mul_le_mul_of_nonneg_left (le_trans hstep2 hstep1) (by norm_num)
  -- 4. Substitute `hy_eta`, `hvu_sq`, `D_C = 16384`, `D_ENV = 16384`, `2^39 = 2048 * 16384 * 16384`!
  have halg :
      ((2 : ℝ) ^ 39) * ((envR4Min r).evalR y * (((box.wvvLo : ℝ) / (D_C : ℝ)) * (inner24R (unimVec v) u) ^ 2) -
        (envR4Max r).evalR y * (((box.wiHi : ℝ) / (D_C : ℝ)) * normSq24R u)) =
      ((256 * (box.wvvLo : Int) * (envR4Min r).d0 : Int) : ℝ) * (dot24R v u) ^ 2
        - ((2048 * (box.wiHi : Int) * (envR4Max r).d0 : Int) : ℝ) * normSq24R u
        + ((16 * (box.wvvLo : Int) * (envR4Min r).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2
        - ((128 * (box.wiHi : Int) * (envR4Max r).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u
        + (((box.wvvLo : Int) * (envR4Min r).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2
        - ((8 * (box.wiHi : Int) * (envR4Max r).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u := by
    unfold QuadEnv.evalR D_C D_ENV
    rw [hy_eta, hvu_sq]
    push_cast
    ring
  rw [← halg]
  exact hcomb

/-- Foldl additivity helper for `shape2BlochSum` over `leechOctads`. -/
private theorem foldl_sum_add (l : List Octad8) (f g : Octad8 → ℝ) :
    ∀ acc1 acc2,
      l.foldl (fun a o => a + (f o + g o)) (acc1 + acc2) =
        l.foldl (fun a o => a + f o) acc1 + l.foldl (fun a o => a + g o) acc2 := by
  induction l with
  | nil => intro _ _; rfl
  | cons x xs ih =>
    intro acc1 acc2
    simp only [List.foldl_cons]
    have : acc1 + acc2 + (f x + g x) = (acc1 + f x) + (acc2 + g x) := by ring
    rw [this]; exact ih _ _

private theorem foldl_sum_sub (l : List Octad8) (f g : Octad8 → ℝ) :
    ∀ acc1 acc2,
      l.foldl (fun a o => a + (f o - g o)) (acc1 - acc2) =
        l.foldl (fun a o => a + f o) acc1 - l.foldl (fun a o => a + g o) acc2 := by
  induction l with
  | nil => intro _ _; rfl
  | cons x xs ih =>
    intro acc1 acc2
    simp only [List.foldl_cons]
    have : acc1 - acc2 + (f x - g x) = (acc1 + f x) - (acc2 + g x) := by ring
    rw [this]; exact ih _ _

private theorem foldl_sum_mul_left (l : List Octad8) (c : ℝ) (f : Octad8 → ℝ) :
    ∀ acc,
      l.foldl (fun a o => a + c * f o) (c * acc) = c * l.foldl (fun a o => a + f o) acc := by
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro acc
    simp only [List.foldl_cons]
    have : c * acc + c * f x = c * (acc + f x) := by ring
    rw [this]; exact ih _

private theorem foldl_sum_le (l : List Octad8) (f g : Octad8 → ℝ)
    (h : ∀ o ∈ l, f o ≤ g o) :
    ∀ acc1 acc2, acc1 ≤ acc2 →
      l.foldl (fun a o => a + f o) acc1 ≤ l.foldl (fun a o => a + g o) acc2 := by
  induction l with
  | nil => intro _ _ hle; exact hle
  | cons x xs ih =>
    intro acc1 acc2 hle
    simp only [List.foldl_cons]
    have hx := h x (List.mem_cons.mpr (Or.inl rfl))
    exact ih (fun o ho => h o (List.mem_cons.mpr (Or.inr ho))) _ _ (by linarith)

private theorem foldl_sum_cast (l : List Octad8) (f : Octad8 → Int) :
    ∀ acc : Int,
      ((l.foldl (fun a o => a + f o) acc : Int) : ℝ) =
        l.foldl (fun a o => a + (f o : ℝ)) (acc : ℝ) := by
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro acc
    simp only [List.foldl_cons]
    rw [ih, Int.cast_add]

private theorem foldl_sumFin_comm (n : Nat) (l : List Octad8) (f : Octad8 → Fin n → ℝ) :
    ∀ acc : Fin n → ℝ,
      l.foldl (fun a o => a + sumFin n (fun i => f o i)) (sumFin n acc) =
        sumFin n (fun i => l.foldl (fun a o => a + f o i) (acc i)) := by
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro acc
    simp only [List.foldl_cons]
    rw [← sumFin_add]
    exact ih (fun i => acc i + f x i)

/-- Linear operator `sumR4R` on `Vec24I → ℝ` matching `sumR4` in `BaseMomentsExact`. -/
private noncomputable def sumR4R (g : Vec24I → ℝ) : ℝ :=
  sumFin 24 (fun a => sumFin 24 (fun b =>
    if a.val < b.val then g (shape1Vec a.val b.val false) + g (shape1Vec a.val b.val true) else 0)) +
  leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => g (shape2Vec o s.val))) 0 +
  sumFin 2048 (fun h => sumFin 24 (fun p => g (shape3Vec h.val p.val)))

private theorem sumR4R_cast_int (g : Vec24I → Int) :
    ((sumNatInt 24 (fun a => sumNatInt 24 (fun b =>
        if a < b then g (shape1Vec a b false) + g (shape1Vec a b true) else 0)) +
      leechOctads.foldl (fun acc o => acc + sumNatInt 64 (fun s => g (shape2Vec o s))) 0 +
      sumNatInt 2048 (fun h => sumNatInt 24 (fun p => g (shape3Vec h p))) : Int) : ℝ) =
    sumR4R (fun v => (g v : ℝ)) := by
  unfold sumR4R
  push_cast
  congr 1
  · congr 1
    · rw [sumNatInt_cast_real]
      apply sumFin_congr; intro a
      rw [sumNatInt_cast_real]
      apply sumFin_congr; intro b
      by_cases hab : a.val < b.val <;> simp [hab]
    · rw [foldl_sum_cast]
      simp only [Int.cast_zero]
      have hcon : ∀ (l : List Octad8) acc,
          l.foldl (fun a o => a + ((sumNatInt 64 (fun s => g (shape2Vec o s)) : Int) : ℝ)) acc =
          l.foldl (fun a o => a + sumFin 64 (fun s => (g (shape2Vec o s.val) : ℝ))) acc := by
        intro l; induction l with
        | nil => intro _; rfl
        | cons x xs ih =>
          intro acc; simp only [List.foldl_cons, sumNatInt_cast_real]
      exact hcon leechOctads 0
  · rw [sumNatInt_cast_real]
    apply sumFin_congr; intro h
    rw [sumNatInt_cast_real]

private theorem sumR4R_add (f g : Vec24I → ℝ) :
    sumR4R (fun v => f v + g v) = sumR4R f + sumR4R g := by
  unfold sumR4R
  have h1 : sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then (f (shape1Vec a.val b.val false) + g (shape1Vec a.val b.val false)) +
        (f (shape1Vec a.val b.val true) + g (shape1Vec a.val b.val true)) else 0)) =
    sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then f (shape1Vec a.val b.val false) + f (shape1Vec a.val b.val true) else 0)) +
    sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then g (shape1Vec a.val b.val false) + g (shape1Vec a.val b.val true) else 0)) := by
    rw [← sumFin_add]; apply sumFin_congr; intro a
    rw [← sumFin_add]; apply sumFin_congr; intro b
    split <;> ring
  have h2 : leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val) + g (shape2Vec o s.val))) 0 =
    leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val))) 0 +
    leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => g (shape2Vec o s.val))) 0 := by
    have hs : ∀ o, sumFin 64 (fun s => f (shape2Vec o s.val) + g (shape2Vec o s.val)) =
        sumFin 64 (fun s => f (shape2Vec o s.val)) + sumFin 64 (fun s => g (shape2Vec o s.val)) :=
      fun o => sumFin_add 64 _ _
    simp only [hs]
    have := foldl_sum_add leechOctads
      (fun o => sumFin 64 (fun s => f (shape2Vec o s.val)))
      (fun o => sumFin 64 (fun s => g (shape2Vec o s.val))) 0 0
    simpa using this
  have h3 : sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val) + g (shape3Vec h.val p.val))) =
    sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val))) +
    sumFin 2048 (fun h => sumFin 24 (fun p => g (shape3Vec h.val p.val))) := by
    rw [← sumFin_add]; apply sumFin_congr; intro h; exact sumFin_add 24 _ _
  rw [h1, h2, h3]; ring

private theorem sumR4R_sub (f g : Vec24I → ℝ) :
    sumR4R (fun v => f v - g v) = sumR4R f - sumR4R g := by
  unfold sumR4R
  have h1 : sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then (f (shape1Vec a.val b.val false) - g (shape1Vec a.val b.val false)) +
        (f (shape1Vec a.val b.val true) - g (shape1Vec a.val b.val true)) else 0)) =
    sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then f (shape1Vec a.val b.val false) + f (shape1Vec a.val b.val true) else 0)) -
    sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then g (shape1Vec a.val b.val false) + g (shape1Vec a.val b.val true) else 0)) := by
    rw [← sumFin_sub]; apply sumFin_congr; intro a
    rw [← sumFin_sub]; apply sumFin_congr; intro b
    split <;> ring
  have h2 : leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val) - g (shape2Vec o s.val))) 0 =
    leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val))) 0 -
    leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => g (shape2Vec o s.val))) 0 := by
    have hs : ∀ o, sumFin 64 (fun s => f (shape2Vec o s.val) - g (shape2Vec o s.val)) =
        sumFin 64 (fun s => f (shape2Vec o s.val)) - sumFin 64 (fun s => g (shape2Vec o s.val)) :=
      fun o => sumFin_sub 64 _ _
    simp only [hs]
    have := foldl_sum_sub leechOctads
      (fun o => sumFin 64 (fun s => f (shape2Vec o s.val)))
      (fun o => sumFin 64 (fun s => g (shape2Vec o s.val))) 0 0
    simpa using this
  have h3 : sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val) - g (shape3Vec h.val p.val))) =
    sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val))) -
    sumFin 2048 (fun h => sumFin 24 (fun p => g (shape3Vec h.val p.val))) := by
    rw [← sumFin_sub]; apply sumFin_congr; intro h; exact sumFin_sub 24 _ _
  rw [h1, h2, h3]; ring

private theorem sumR4R_mul_left (c : ℝ) (f : Vec24I → ℝ) :
    sumR4R (fun v => c * f v) = c * sumR4R f := by
  unfold sumR4R
  have h1 : sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then c * f (shape1Vec a.val b.val false) + c * f (shape1Vec a.val b.val true) else 0)) =
    c * sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then f (shape1Vec a.val b.val false) + f (shape1Vec a.val b.val true) else 0)) := by
    rw [← sumFin_mul_left]; apply sumFin_congr; intro a
    rw [← sumFin_mul_left]; apply sumFin_congr; intro b
    split <;> ring
  have h2 : leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => c * f (shape2Vec o s.val))) 0 =
    c * leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val))) 0 := by
    have hs : ∀ o, sumFin 64 (fun s => c * f (shape2Vec o s.val)) = c * sumFin 64 (fun s => f (shape2Vec o s.val)) :=
      fun o => sumFin_mul_left 64 c _
    simp only [hs]
    have := foldl_sum_mul_left leechOctads c (fun o => sumFin 64 (fun s => f (shape2Vec o s.val))) 0
    simpa using this
  have h3 : sumFin 2048 (fun h => sumFin 24 (fun p => c * f (shape3Vec h.val p.val))) =
    c * sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val))) := by
    rw [← sumFin_mul_left]; apply sumFin_congr; intro h; exact sumFin_mul_left 24 c _
  rw [h1, h2, h3]; ring

private theorem sumR4R_sumFin_comm (n : Nat) (f : Vec24I → Fin n → ℝ) :
    sumR4R (fun v => sumFin n (fun i => f v i)) = sumFin n (fun i => sumR4R (fun v => f v i)) := by
  unfold sumR4R
  have h1 : sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then sumFin n (fun i => f (shape1Vec a.val b.val false) i) +
        sumFin n (fun i => f (shape1Vec a.val b.val true) i) else 0)) =
    sumFin n (fun i => sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then f (shape1Vec a.val b.val false) i + f (shape1Vec a.val b.val true) i else 0))) := by
    have hinner : ∀ a b : Fin 24,
        (if a.val < b.val then sumFin n (fun i => f (shape1Vec a.val b.val false) i) +
          sumFin n (fun i => f (shape1Vec a.val b.val true) i) else 0) =
        sumFin n (fun i => if a.val < b.val then f (shape1Vec a.val b.val false) i + f (shape1Vec a.val b.val true) i else 0) := by
      intro a b
      by_cases hab : a.val < b.val
      · simp only [hab, ↓reduceIte, ← sumFin_add]
      · simp only [hab, ↓reduceIte, sumFin_zero]
    have hs1 : sumFin 24 (fun a => sumFin 24 (fun b =>
        if a.val < b.val then sumFin n (fun i => f (shape1Vec a.val b.val false) i) +
          sumFin n (fun i => f (shape1Vec a.val b.val true) i) else 0)) =
      sumFin 24 (fun a => sumFin 24 (fun b => sumFin n (fun i =>
        if a.val < b.val then f (shape1Vec a.val b.val false) i + f (shape1Vec a.val b.val true) i else 0))) := by
      apply sumFin_congr; intro a; apply sumFin_congr; intro b; exact hinner a b
    rw [hs1]
    have hsw : ∀ a : Fin 24,
        sumFin 24 (fun b => sumFin n (fun i => if a.val < b.val then f (shape1Vec a.val b.val false) i + f (shape1Vec a.val b.val true) i else 0)) =
        sumFin n (fun i => sumFin 24 (fun b => if a.val < b.val then f (shape1Vec a.val b.val false) i + f (shape1Vec a.val b.val true) i else 0)) :=
      fun a => sumFin_comm 24 n _
    rw [sumFin_congr hsw, sumFin_comm]
  have h2 : leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => sumFin n (fun i => f (shape2Vec o s.val) i))) 0 =
    sumFin n (fun i => leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val) i)) 0) := by
    have hsw : ∀ o, sumFin 64 (fun s => sumFin n (fun i => f (shape2Vec o s.val) i)) =
        sumFin n (fun i => sumFin 64 (fun s => f (shape2Vec o s.val) i)) :=
      fun o => sumFin_comm 64 n _
    simp only [hsw]
    have := foldl_sumFin_comm n leechOctads (fun o i => sumFin 64 (fun s => f (shape2Vec o s.val) i)) (fun _ => 0)
    simpa [sumFin_zero] using this
  have h3 : sumFin 2048 (fun h => sumFin 24 (fun p => sumFin n (fun i => f (shape3Vec h.val p.val) i))) =
    sumFin n (fun i => sumFin 2048 (fun h => sumFin 24 (fun p => f (shape3Vec h.val p.val) i))) := by
    have hsw : ∀ h : Fin 2048,
        sumFin 24 (fun p => sumFin n (fun i => f (shape3Vec h.val p.val) i)) =
        sumFin n (fun i => sumFin 24 (fun p => f (shape3Vec h.val p.val) i)) :=
      fun h => sumFin_comm 24 n _
    rw [sumFin_congr hsw, sumFin_comm]
  rw [h1, h2, h3, ← sumFin_add, ← sumFin_add]

private theorem sumR4R_le (f g : Vec24I → ℝ)
    (h : ∀ v, InLeechInt v → dot24 v v = 32 → f v ≤ g v) :
    sumR4R f ≤ sumR4R g := by
  unfold sumR4R
  rcases leech_t8_r4_half_shell_exact with ⟨_, h1v, h2v, h3v⟩
  have s1 : sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then f (shape1Vec a.val b.val false) + f (shape1Vec a.val b.val true) else 0)) ≤
    sumFin 24 (fun a => sumFin 24 (fun b =>
      if a.val < b.val then g (shape1Vec a.val b.val false) + g (shape1Vec a.val b.val true) else 0)) := by
    apply sumFin_le; intro a; apply sumFin_le; intro b
    by_cases hab : a.val < b.val
    · simp only [hab, ↓reduceIte]
      have hf1 := h1v a b hab false
      have hf2 := h1v a b hab true
      linarith [h _ hf1.1 hf1.2, h _ hf2.1 hf2.2]
    · simp [hab]
  have s2 : leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => f (shape2Vec o s.val))) 0 ≤
    leechOctads.foldl (fun acc o => acc + sumFin 64 (fun s => g (shape2Vec o s.val))) 0 := by
    apply foldl_sum_le leechOctads _ _ _ 0 0 (le_refl 0)
    intro o ho
    apply sumFin_le; intro s
    have hvs := h2v o ho s
    exact h _ hvs.1 hvs.2
  have s3 : sumFin 2048 (fun hh => sumFin 24 (fun p => f (shape3Vec hh.val p.val))) ≤
    sumFin 2048 (fun hh => sumFin 24 (fun p => g (shape3Vec hh.val p.val))) := by
    apply sumFin_le; intro hh; apply sumFin_le; intro p
    have hvp := h3v hh p
    exact h _ hvp.1 hvp.2
  linarith

/-- Block expansion of `quadFinR 600 M (lift600 u η)` into `(0,0)`, `(0, b+1)`, `(a+1, 0)`, and `(a+1, b+1)`! -/
private theorem sumFin_600_blocks (f : Fin 600 → ℝ) :
    sumFin 600 f =
      sumFin 24 (fun i => f ⟨i.val, by omega⟩) +
      sumFin 24 (fun a => sumFin 24 (fun i => f ⟨24 * (a.val + 1) + i.val, by omega⟩)) := by
  have hgen : ∀ (m : Nat) (hm : m ≤ 25) (g : Nat → ℝ),
      sumFin (24 * m) (fun p => g p.val) = sumFin m (fun b => sumFin 24 (fun i => g (24 * b.val + i.val))) := by
    intro m hm g
    induction m with
    | zero => simp [sumFin_zero_eq]
    | succ k ih =>
      have hsplit : ∀ (a b : Nat) (h : Nat → ℝ),
          sumFin (a + b) (fun p => h p.val) = sumFin a (fun p => h p.val) + sumFin b (fun p => h (a + p.val)) := by
        intro a b h
        induction b with
        | zero => simp [sumFin_zero_eq]
        | succ t iht =>
          have hstep : sumFin (a + (t + 1)) (fun p => h p.val) =
              sumFin (a + t) (fun p => h p.val) + h (a + t) :=
            sumFin_succ_eq (a + t) (fun p => h p.val)
          rw [hstep, sumFin_succ_eq t, iht]
          ring
      have h1 : sumFin (24 * (k + 1)) (fun p => g p.val) = sumFin (24 * k + 24) (fun p => g p.val) := rfl
      rw [h1, hsplit (24 * k) 24 g, ih (by omega), sumFin_succ_eq k]
  let g : Nat → ℝ := fun p => if hp : p < 600 then f ⟨p, hp⟩ else 0
  have hfg : sumFin 600 f = sumFin (24 * 25) (fun p => g p.val) := by
    apply sumFin_congr; intro p; simp [g, p.isLt]
  rw [hfg, hgen 25 (Nat.le_refl 25) g]
  -- Split `sumFin 25` into `b = 0` plus `b = a + 1` (`a < 24`)!
  have hsplit1 : ∀ (n : Nat) (h : Nat → ℝ),
      sumFin (n + 1) (fun b => h b.val) = h 0 + sumFin n (fun a => h (a.val + 1)) := by
    intro n h
    induction n with
    | zero => simp [sumFin_succ_eq, sumFin_zero_eq]
    | succ k ihk =>
      rw [sumFin_succ_eq (k + 1)]
      dsimp only
      rw [ihk, sumFin_succ_eq k]
      dsimp only
      ring
  have h25 := hsplit1 24 (fun b => sumFin 24 (fun i => g (24 * b + i.val)))
  rw [h25]
  congr 1
  · apply sumFin_congr; intro i
    have hlt : i.val < 600 := by omega
    simp [g, hlt]
  · apply sumFin_congr; intro a; apply sumFin_congr; intro i
    have hlt : 24 * (a.val + 1) + i.val < 600 := by omega
    simp [g, hlt]

/-- Theorem L7 (COMPLETE 0-`sorry` END-TO-END ALGEBRAIC SOUNDNESS BRIDGE):
    `UniversalEnvelopesSound ∧ BaseMomentsExact ∧ checkLeechOrbitNat cert = true → 0 < blochHessianQuad_Leech`! -/
theorem leech_t8_orbit_cert_sound
    (henv : UniversalEnvelopesSound)
    (cert : LeechOrbitCert)
    (hbase : BaseMomentsExact cert.k0Num cert.base)
    (hchk : checkLeechOrbitNat cert = true)
    (Wvv4 WI4 Δ6 : ℝ)
    (hbox : InDSBox cert.box Wvv4 WI4 Δ6) :
    ∀ (δ u : Fin 24 → ℝ),
      InVoronoiT8 δ →
      normSq24R δ ≤ (1 : ℝ) / 32 →
      ((115 : ℝ) / 100) ^ 2 ≤ normSq24R (fun i => t8Point cert.k0Num i + δ i) →
      0 < normSq24R u →
      0 < blochHessianQuad_Leech Wvv4 WI4 Δ6 (fun i => t8Point cert.k0Num i + δ i) u := by
  intro δ u hV hδ hext hu
  unfold checkLeechOrbitNat at hchk
  simp only [Bool.and_eq_true] at hchk
  have hk0 : InLeechInt cert.k0Num := isInLeechInt_sound cert.k0Num hchk.1
  rcases checkGersh600Nat_sound cert hbase hchk.2 with ⟨_, hgersh⟩
  let η : Fin 24 → ℝ := fun a => 2 * sqrt8 * δ a
  let k : Fin 24 → ℝ := fun i => t8Point cert.k0Num i + δ i
  let x : Fin 600 → ℝ := lift600 u η
  -- 1. Strict positivity of `quadFinR 600 (H600Int cert) x` via Cholesky-Gershgorin!
  have hquad_pos : 0 < quadFinR 600 (H600Int cert) x :=
    cholesky_gershgorin_pos hgersh x (lift600_normSq_pos hu η)
  -- 2. Establish `quadFinR 600 (H600Int cert) x ≤ 2^39 * N_R4 * blochHessianQuad_Leech Wvv4 WI4 Δ6 k u`!
  -- 2a. Expand `sumR4R` lower bound from `vecBlochTerm_ge_env`:
  have hsum_ge :
      sumR4R (fun v =>
        ((256 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d0 : Int) : ℝ) * (dot24R v u) ^ 2
        - ((2048 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d0 : Int) : ℝ) * normSq24R u
        + ((16 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2
        - ((128 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u
        + (((cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2
        - ((8 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u) ≤
      ((2 : ℝ) ^ 39) * (shape1BlochSum Wvv4 WI4 k u + shape2BlochSum Wvv4 WI4 k u + shape3BlochSum Wvv4 WI4 k u) := by
    have hrhs : ((2 : ℝ) ^ 39) * (shape1BlochSum Wvv4 WI4 k u + shape2BlochSum Wvv4 WI4 k u + shape3BlochSum Wvv4 WI4 k u) =
        sumR4R (fun v => ((2 : ℝ) ^ 39) * vecBlochTerm Wvv4 WI4 k u v) := by
      rw [sumR4R_mul_left]; rfl
    rw [hrhs]
    exact sumR4R_le _ _ (fun v hv hv32 => vecBlochTerm_ge_env henv cert.k0Num v hk0 hv hv32 cert.box Wvv4 WI4 Δ6 hbox δ u hV)
  -- 2b. Express each of the 6 `sumR4R` terms using `hbase : BaseMomentsExact cert.k0Num cert.base`!
  rcases hbase with ⟨hm0I, hgI, hqI, hm0VV, hgVV, hs4⟩
  dsimp only at hm0I hgI hqI hm0VV hgVV hs4
  have hsum_mul : ∀ (n : Nat) (f g : Fin n → ℝ),
      sumFin n f * sumFin n g = sumFin n (fun i => sumFin n (fun j => f i * g j)) := by
    intro n f g
    rw [← sumFin_mul_right]
    apply sumFin_congr; intro i
    exact (sumFin_mul_left n (f i) g).symm
  have hnormSq_u : normSq24R u = sumFin 24 (fun i => u i * u i) := inner24R_eq_sumFin u u
  have hterm1 :
      sumR4R (fun v => ((256 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d0 : Int) : ℝ) * (dot24R v u) ^ 2) =
      sumFin 24 (fun i => sumFin 24 (fun j =>
        (256 * ((cert.box.wvvLo : ℝ) * ((cert.base.m0VV.get i.val).get j.val : ℝ))) * u i * u j)) := by
    have hpt : ∀ v,
        ((256 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d0 : Int) : ℝ) * (dot24R v u) ^ 2 =
        sumFin 24 (fun i => sumFin 24 (fun j =>
          (256 * (cert.box.wvvLo : ℝ) * u i * u j) * (((envR4Min (phase8 v cert.k0Num)).d0 * v.get i * v.get j : Int) : ℝ))) := by
      intro v
      rw [dot24R_eq_sumFin, sq, hsum_mul, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j
      push_cast; ring
    have hfun : (fun v => ((256 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d0 : Int) : ℝ) * (dot24R v u) ^ 2) = _ :=
      funext hpt
    rw [hfun, sumR4R_sumFin_comm]
    apply sumFin_congr; intro i
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro j
    rw [sumR4R_mul_left, ← sumR4R_cast_int, ← hm0VV i j]
    ring
  have hterm2 :
      sumR4R (fun v => ((2048 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d0 : Int) : ℝ) * normSq24R u) =
      sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ))) * u i * u i) := by
    have hfun : (fun v => ((2048 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d0 : Int) : ℝ) * normSq24R u) =
        (fun v => (2048 * (cert.box.wiHi : ℝ) * normSq24R u) * ((envR4Max (phase8 v cert.k0Num)).d0 : ℝ)) := by
      funext v; push_cast; ring
    rw [hfun, sumR4R_mul_left, ← sumR4R_cast_int, ← hm0I, hnormSq_u]
    rw [show 2048 * (cert.box.wiHi : ℝ) * sumFin 24 (fun i => u i * u i) * (cert.base.m0I : ℝ) =
          (2048 * (cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ)) * sumFin 24 (fun i => u i * u i) by ring,
        ← sumFin_mul_left]
    apply sumFin_congr; intro i; ring
  have hterm3 :
      sumR4R (fun v => ((16 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2) =
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
        (16 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ))) * η a * u i * u j))) := by
    have hpt : ∀ v,
        ((16 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2 =
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (16 * (cert.box.wvvLo : ℝ) * η a * u i * u j) *
            (((envR4Min (phase8 v cert.k0Num)).d1 * v.get a * v.get i * v.get j : Int) : ℝ)))) := by
      intro v
      rw [dot24R_eq_sumFin v η, dot24R_eq_sumFin v u, sq, hsum_mul, mul_assoc]
      rw [← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro a
      rw [← mul_assoc, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j
      push_cast; ring
    rw [show (fun v => _) = _ from funext hpt, sumR4R_sumFin_comm]
    apply sumFin_congr; intro a
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro i
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro j
    rw [sumR4R_mul_left, ← sumR4R_cast_int, ← hgVV a i j]
    ring
  have hterm4 :
      sumR4R (fun v => ((128 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u) =
      sumFin 24 (fun a => sumFin 24 (fun i =>
        (128 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ))) * η a * u i * u i)) := by
    have hpt : ∀ v,
        ((128 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u =
        sumFin 24 (fun a => (128 * (cert.box.wiHi : ℝ) * η a * normSq24R u) *
          (((envR4Max (phase8 v cert.k0Num)).d1 * v.get a : Int) : ℝ)) := by
      intro v
      rw [dot24R_eq_sumFin v η, ← sumFin_mul_left, ← sumFin_mul_right]
      apply sumFin_congr; intro a; push_cast; ring
    rw [show (fun v => _) = _ from funext hpt, sumR4R_sumFin_comm]
    apply sumFin_congr; intro a
    rw [sumR4R_mul_left, ← sumR4R_cast_int, ← hgI a, hnormSq_u]
    rw [show 128 * (cert.box.wiHi : ℝ) * η a * sumFin 24 (fun i => u i * u i) * (cert.base.gI.get a.val : ℝ) =
          (128 * (cert.box.wiHi : ℝ) * η a * (cert.base.gI.get a.val : ℝ)) * sumFin 24 (fun i => u i * u i) by ring,
        ← sumFin_mul_left]
    apply sumFin_congr; intro i; ring
  have hterm5 :
      sumR4R (fun v => (((cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2) =
      sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
        ((cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ)) * (η a * u i) * (η b * u j))))) := by
    have hpt : ∀ v,
        (((cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2 =
        sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
          ((cert.box.wvvLo : ℝ) * (η a * u i) * (η b * u j)) *
            (((envR4Min (phase8 v cert.k0Num)).d2 * v.get a * v.get b * v.get i * v.get j : Int) : ℝ))))) := by
      intro v
      rw [dot24R_eq_sumFin v η, dot24R_eq_sumFin v u, sq, sq, hsum_mul, hsum_mul, mul_assoc]
      rw [← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro a
      rw [← sumFin_mul_right, ← sumFin_mul_left]
      apply sumFin_congr; intro b
      rw [← mul_assoc, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      rw [← sumFin_mul_left]
      apply sumFin_congr; intro j
      push_cast; ring
    rw [show (fun v => _) = _ from funext hpt, sumR4R_sumFin_comm]
    apply sumFin_congr; intro a
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro b
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro i
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro j
    rw [sumR4R_mul_left, ← sumR4R_cast_int, ← hs4 a b i j]
    ring
  have hterm6 :
      sumR4R (fun v => ((8 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u) =
      sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i =>
        (8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ))) * (η a * u i) * (η b * u i)))) := by
    have hpt : ∀ v,
        ((8 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u =
        sumFin 24 (fun a => sumFin 24 (fun b =>
          (8 * (cert.box.wiHi : ℝ) * η a * η b * normSq24R u) *
            (((envR4Max (phase8 v cert.k0Num)).d2 * v.get a * v.get b : Int) : ℝ))) := by
      intro v
      rw [dot24R_eq_sumFin v η, sq, hsum_mul, ← sumFin_mul_left, ← sumFin_mul_right]
      apply sumFin_congr; intro a
      rw [← sumFin_mul_left, ← sumFin_mul_right]
      apply sumFin_congr; intro b
      push_cast; ring
    rw [show (fun v => _) = _ from funext hpt, sumR4R_sumFin_comm]
    apply sumFin_congr; intro a
    rw [sumR4R_sumFin_comm]
    apply sumFin_congr; intro b
    rw [sumR4R_mul_left, ← sumR4R_cast_int, ← hqI a b, hnormSq_u]
    rw [show 8 * (cert.box.wiHi : ℝ) * η a * η b * sumFin 24 (fun i => u i * u i) * ((cert.base.qI.get a.val).get b.val : ℝ) =
          (8 * (cert.box.wiHi : ℝ) * η a * η b * ((cert.base.qI.get a.val).get b.val : ℝ)) * sumFin 24 (fun i => u i * u i) by ring,
        ← sumFin_mul_left]
    apply sumFin_congr; intro i; ring
  -- 2c. Bound the `Δ₆` floor term `2^39 * N_R4 * Δ6 * ‖u‖² ≤ 33554432 * d6ScHi * ‖u‖²`!
  have hd6_le :
      ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * Δ6 * normSq24R u ≤
        (33554432 * (cert.box.d6ScHi : ℝ)) * normSq24R u := by
    have h1 : Δ6 ≤ (cert.box.d6ScHi : ℝ) / ((N_R4 : ℝ) * (D_C : ℝ)) := hbox.2.2.2
    have hnr4 : (0 : ℝ) < (N_R4 : ℝ) := by unfold N_R4; norm_num
    have hdc : (0 : ℝ) < (D_C : ℝ) := by unfold D_C; norm_num
    have h2 : ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * Δ6 ≤ 33554432 * (cert.box.d6ScHi : ℝ) := by
      have hmul := mul_le_mul_of_nonneg_left h1 (mul_nonneg (by norm_num : (0 : ℝ) ≤ (2 : ℝ) ^ 39) (le_of_lt hnr4))
      have hsimp : ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * ((cert.box.d6ScHi : ℝ) / ((N_R4 : ℝ) * (D_C : ℝ))) =
          33554432 * (cert.box.d6ScHi : ℝ) := by
        unfold N_R4 D_C; ring
      linarith
    exact mul_le_mul_of_nonneg_right h2 (normSq24R_nonneg u)
  -- 2d. Compute the Ball S-proc, Clip S-proc, and Skew-PT `N_A` terms!
  let QMA : ℝ := sumFin 24 (fun i => sumFin 24 (fun j => (matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j))
  have hQMA_nn : 0 ≤ QMA := by
    have hfn : QMA = sumFin 24 (fun i => sumFin 24 (fun j =>
        ((sumFinInt 24 (fun r => (cert.aMat.get r.val).get i.val * (cert.aMat.get r.val).get j.val) : Int) : ℝ) * u i * u j)) := by
      dsimp only [QMA]
      apply sumFin_congr; intro i; apply sumFin_congr; intro j
      congr 2; unfold matATAEntry
      exact congrArg (Int.cast (R := ℝ)) (sumFinInt_eq_sumNatInt 24 _ _ (fun r => rfl)).symm
    rw [hfn]
    exact quad24_ATA_nonneg (fun r i => (cert.aMat.get r.val).get i.val) u
  have hη_le1 : normSq24R η ≤ 1 := by
    have hsq8 : sqrt8 ^ 2 = 8 := sqrt8_sq
    have hsc : normSq24R η = 32 * normSq24R δ := by
      dsimp only [η]; unfold normSq24R
      rw [inner24R_eq_sumFin, inner24R_eq_sumFin, ← sumFin_mul_left]
      apply sumFin_congr; intro i
      calc (2 * sqrt8 * δ i) * (2 * sqrt8 * δ i) = 4 * sqrt8 ^ 2 * (δ i * δ i) := by ring
        _ = 4 * 8 * (δ i * δ i) := by rw [hsq8]
        _ = 32 * (δ i * δ i) := by ring
    rw [hsc]; linarith
  have hball_nonpos : -((8192 * (cert.sNum : ℝ)) * (1 - normSq24R η) * QMA) ≤ 0 := by
    have h1 : 0 ≤ 8192 * (cert.sNum : ℝ) := mul_nonneg (by norm_num) (Nat.cast_nonneg _)
    have h2 : 0 ≤ 1 - normSq24R η := by linarith
    have h3 := mul_nonneg (mul_nonneg h1 h2) hQMA_nn
    linarith
  have hclip_poly_nn :
      0 ≤ ((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) / 16 +
            dot24R cert.k0Num η / 2 + normSq24R η := by
    have hsq8 : sqrt8 ^ 2 = 8 := sqrt8_sq
    have hne8 : sqrt8 ≠ 0 := sqrt8_ne_zero
    have hexp :
        32 * normSq24R k =
          (dot24 cert.k0Num cert.k0Num : ℝ) / 16 + dot24R cert.k0Num η / 2 + normSq24R η := by
      have hsq3 : sqrt8 ^ 3 = 8 * sqrt8 := by rw [show (3 : Nat) = 2 + 1 from rfl, pow_succ, hsq8]
      have hsq4 : sqrt8 ^ 4 = 64 := by rw [show (4 : Nat) = 2 * 2 from rfl, pow_mul, hsq8]; norm_num
      have h1 : ∀ (a : Int) (d : ℝ),
          32 * (((a : ℝ) / (8 * sqrt8) + d) * ((a : ℝ) / (8 * sqrt8) + d)) =
            ((a * a : Int) : ℝ) / 16 + ((a : ℝ) * (2 * sqrt8 * d)) / 2 + (2 * sqrt8 * d) * (2 * sqrt8 * d) := by
        intro a d; push_cast; field_simp [hne8]; ring_nf; rw [hsq8, hsq3, hsq4]; ring
      have hadd : ∀ {x1 y1 z1 w1 x2 y2 z2 w2 : ℝ},
          32 * x1 = y1 / 16 + z1 / 2 + w1 → 32 * x2 = y2 / 16 + z2 / 2 + w2 →
          32 * (x1 + x2) = (y1 + y2) / 16 + (z1 + z2) / 2 + (w1 + w2) := by
        intros; linarith
      dsimp only [k, η]
      unfold normSq24R inner24R t8Point dot24 dot24R
      simp only [Vec24I.get, Int.cast_add]
      let s := h1 cert.k0Num.c0 (δ 0)
      let s := hadd s (h1 cert.k0Num.c1 (δ 1)); let s := hadd s (h1 cert.k0Num.c2 (δ 2))
      let s := hadd s (h1 cert.k0Num.c3 (δ 3)); let s := hadd s (h1 cert.k0Num.c4 (δ 4))
      let s := hadd s (h1 cert.k0Num.c5 (δ 5)); let s := hadd s (h1 cert.k0Num.c6 (δ 6))
      let s := hadd s (h1 cert.k0Num.c7 (δ 7)); let s := hadd s (h1 cert.k0Num.c8 (δ 8))
      let s := hadd s (h1 cert.k0Num.c9 (δ 9)); let s := hadd s (h1 cert.k0Num.c10 (δ 10))
      let s := hadd s (h1 cert.k0Num.c11 (δ 11)); let s := hadd s (h1 cert.k0Num.c12 (δ 12))
      let s := hadd s (h1 cert.k0Num.c13 (δ 13)); let s := hadd s (h1 cert.k0Num.c14 (δ 14))
      let s := hadd s (h1 cert.k0Num.c15 (δ 15)); let s := hadd s (h1 cert.k0Num.c16 (δ 16))
      let s := hadd s (h1 cert.k0Num.c17 (δ 17)); let s := hadd s (h1 cert.k0Num.c18 (δ 18))
      let s := hadd s (h1 cert.k0Num.c19 (δ 19)); let s := hadd s (h1 cert.k0Num.c20 (δ 20))
      let s := hadd s (h1 cert.k0Num.c21 (δ 21)); let s := hadd s (h1 cert.k0Num.c22 (δ 22))
      let s := hadd s (h1 cert.k0Num.c23 (δ 23))
      exact s
    have hclip_dy := clip_sq_dyadic_lt
    push_cast
    linarith
  have hclip_nonpos :
      -((8192 * (cert.gNum : ℝ)) *
        (((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) / 16 +
          dot24R cert.k0Num η / 2 + normSq24R η) * QMA) ≤ 0 := by
    have h1 : 0 ≤ 8192 * (cert.gNum : ℝ) := mul_nonneg (by norm_num) (Nat.cast_nonneg _)
    have h3 := mul_nonneg (mul_nonneg h1 hclip_poly_nn) hQMA_nn
    linarith
  -- 2e. Expand `quadFinR 600 (H600Int cert) x` and match term-by-term!
  have hquad_eq :
      quadFinR 600 (H600Int cert) x =
        (sumFin 24 (fun i => sumFin 24 (fun j =>
          (256 * ((cert.box.wvvLo : ℝ) * ((cert.base.m0VV.get i.val).get j.val : ℝ))) * u i * u j))
        - sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ))) * u i * u i)
        - (33554432 * (cert.box.d6ScHi : ℝ)) * normSq24R u
        + sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (16 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ))) * η a * u i * u j)))
        - sumFin 24 (fun a => sumFin 24 (fun i =>
          (128 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ))) * η a * u i * u i))
        + sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
          ((cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ)) * (η a * u i) * (η b * u j)))))
        - sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i =>
          (8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ))) * (η a * u i) * (η b * u i)))))
        - (8192 * (cert.sNum : ℝ)) * (1 - normSq24R η) * QMA
        - (8192 * (cert.gNum : ℝ)) *
          (((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) / 16 +
            dot24R cert.k0Num η / 2 + normSq24R η) * QMA := by
    unfold quadFinR
    rw [sumFin_600_blocks]
    have hrow0 : ∀ i : Fin 24,
        sumFin 600 (fun q => (H600Int cert ⟨i.val, by omega⟩ q : ℝ) * x ⟨i.val, by omega⟩ * x q) =
        sumFin 24 (fun j => (H600Int cert ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j) +
        sumFin 24 (fun b => sumFin 24 (fun j =>
          (H600Int cert ⟨i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * u i * (η b * u j))) := by
      intro i
      rw [sumFin_600_blocks]
      congr 1
      · apply sumFin_congr; intro j; simp [x, lift600, i.isLt, j.isLt]
      · apply sumFin_congr; intro b; apply sumFin_congr; intro j
        have hge : ¬(24 * (b.val + 1) + j.val < 24) := by omega
        have hd : (24 * (b.val + 1) + j.val - 24) / 24 = b.val := by omega
        have hm : (24 * (b.val + 1) + j.val - 24) % 24 = j.val := by omega
        simp [x, lift600, i.isLt, hge, hd, hm]
    have hrowA : ∀ a i : Fin 24,
        sumFin 600 (fun q => (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ q : ℝ) * x ⟨24 * (a.val + 1) + i.val, by omega⟩ * x q) =
        sumFin 24 (fun j =>
          (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (η a * u i) * u j) +
        sumFin 24 (fun b => sumFin 24 (fun j =>
          (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * (η a * u i) * (η b * u j))) := by
      intro a i
      have hgeA : ¬(24 * (a.val + 1) + i.val < 24) := by omega
      have hdA : (24 * (a.val + 1) + i.val - 24) / 24 = a.val := by omega
      have hmA : (24 * (a.val + 1) + i.val - 24) % 24 = i.val := by omega
      rw [sumFin_600_blocks]
      congr 1
      · apply sumFin_congr; intro j; simp [x, lift600, hgeA, hdA, hmA, j.isLt]
      · apply sumFin_congr; intro b; apply sumFin_congr; intro j
        have hgeB : ¬(24 * (b.val + 1) + j.val < 24) := by omega
        have hdB : (24 * (b.val + 1) + j.val - 24) / 24 = b.val := by omega
        have hmB : (24 * (b.val + 1) + j.val - 24) % 24 = j.val := by omega
        simp [x, lift600, hgeA, hdA, hmA, hgeB, hdB, hmB]
    rw [sumFin_congr hrow0, sumFin_add]
    have hA_congr : sumFin 24 (fun a => sumFin 24 (fun i =>
        sumFin 600 (fun q => (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ q : ℝ) * x ⟨24 * (a.val + 1) + i.val, by omega⟩ * x q))) =
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
        (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (η a * u i) * u j))) +
      sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
        (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * (η a * u i) * (η b * u j))))) := by
      rw [← sumFin_add]; apply sumFin_congr; intro a
      rw [← sumFin_add]; apply sumFin_congr; intro i
      exact hrowA a i
    rw [hA_congr]
    -- Expand each of the 4 blocks (`00`, `0B`, `A0`, `AB`)!
    -- Block `00`:
    have hB00 :
        sumFin 24 (fun i => sumFin 24 (fun j => (H600Int cert ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j)) =
        sumFin 24 (fun i => sumFin 24 (fun j => (256 * ((cert.box.wvvLo : ℝ) * ((cert.base.m0VV.get i.val).get j.val : ℝ))) * u i * u j))
        - sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ))) * u i * u i)
        - (33554432 * (cert.box.d6ScHi : ℝ)) * normSq24R u
        - (8192 * (cert.sNum : ℝ)) * QMA
        - (512 * ((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) * (cert.gNum : ℝ)) * QMA := by
      have hpt : ∀ i j : Fin 24,
          (H600Int cert ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * u i * u j =
          ((256 * ((cert.box.wvvLo : ℝ) * ((cert.base.m0VV.get i.val).get j.val : ℝ))) * u i * u j -
           (if j == i then (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ)) + 33554432 * (cert.box.d6ScHi : ℝ)) * u i * u i else 0)) -
          (8192 * (cert.sNum : ℝ) + 512 * ((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) * (cert.gNum : ℝ)) *
            ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) := by
        intro i j
        unfold H600Int
        have hi0 : i.val / 24 = 0 := Nat.div_eq_of_lt i.isLt
        have hj0 : j.val / 24 = 0 := Nat.div_eq_of_lt j.isLt
        have him : i.val % 24 = i.val := Nat.mod_eq_of_lt i.isLt
        have hjm : j.val % 24 = j.val := Nat.mod_eq_of_lt j.isLt
        simp only [hi0, hj0, him, hjm, beq_self_eq_true, Bool.and_self, ↓reduceIte]
        by_cases hij : i = j
        · subst hij; simp; push_cast; ring
        · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
          have hji : j ≠ i := fun h => hij h.symm
          simp [hne, hji]; push_cast; ring
      rw [sumFin_congr (fun i => sumFin_congr (fun j => hpt i j))]
      simp only [sumFin_sub, sumFin_single]
      have hQ : sumFin 24 (fun i => sumFin 24 (fun j =>
          (8192 * (cert.sNum : ℝ) + 512 * ((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) * (cert.gNum : ℝ)) *
            ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j))) =
          (8192 * (cert.sNum : ℝ) + 512 * ((dot24 cert.k0Num cert.k0Num - R0_CLIP_NUM64 : Int) : ℝ) * (cert.gNum : ℝ)) * QMA := by
        dsimp only [QMA]
        rw [← sumFin_mul_left]
        apply sumFin_congr; intro i
        rw [← sumFin_mul_left]
      have hdiag_split :
          sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ)) + 33554432 * (cert.box.d6ScHi : ℝ)) * u i * u i) =
          sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ))) * u i * u i) +
          (33554432 * (cert.box.d6ScHi : ℝ)) * normSq24R u := by
        rw [hnormSq_u, ← sumFin_mul_left, ← sumFin_add]
        apply sumFin_congr; intro i; ring
      rw [hQ, hdiag_split]
      ring
    -- Blocks `0B` and `A0` (both equal half of the linear `G_vv`/`g_I`/`clip` terms!):
    have hB0B :
        sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
          (H600Int cert ⟨i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * u i * (η b * u j)))) =
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (8 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ))) * η a * u i * u j)))
        - sumFin 24 (fun a => sumFin 24 (fun i =>
          (64 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ))) * η a * u i * u i))
        - (2048 * (cert.gNum : ℝ) * dot24R cert.k0Num η) * QMA := by
      rw [sumFin_comm]
      have hpt : ∀ b i j : Fin 24,
          (H600Int cert ⟨i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * u i * (η b * u j) =
          ((8 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV b.val i.val j.val : ℝ))) * η b * u i * u j -
           (if j == i then (64 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get b.val : ℝ))) * η b * u i * u i else 0)) -
          (2048 * (cert.gNum : ℝ) * ((cert.k0Num.get b : ℝ) * η b)) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) := by
        intro b i j
        unfold H600Int
        have hi0 : i.val / 24 = 0 := Nat.div_eq_of_lt i.isLt
        have him : i.val % 24 = i.val := Nat.mod_eq_of_lt i.isLt
        have hbq : (24 * (b.val + 1) + j.val) / 24 = b.val + 1 := by omega
        have hjm : (24 * (b.val + 1) + j.val) % 24 = j.val := by omega
        have hkne : cert.k0Num.getNat b.val = cert.k0Num.get b := by
          rcases b with ⟨bv, hbv⟩; interval_cases bv <;> rfl
        simp only [hi0, him, hbq, hjm, beq_self_eq_true, beq_iff_eq, Nat.succ_ne_zero, Bool.and_false, ↓reduceIte, Nat.add_sub_cancel, hkne]
        by_cases hij : i = j
        · subst hij; simp; push_cast; ring
        · have hne : i.val ≠ j.val := fun h => hij (Fin.ext h)
          have hji : j ≠ i := fun h => hij h.symm
          simp [hne, hji]; push_cast; ring
      rw [sumFin_congr (fun b => sumFin_congr (fun i => sumFin_congr (fun j => hpt b i j)))]
      simp only [sumFin_sub, sumFin_single]
      have hQ :
          sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
            2048 * (cert.gNum : ℝ) * ((cert.k0Num.get b : ℝ) * η b) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j)))) =
          (2048 * (cert.gNum : ℝ) * dot24R cert.k0Num η) * QMA := by
        have hinner : ∀ b : Fin 24,
            sumFin 24 (fun i => sumFin 24 (fun j =>
              2048 * (cert.gNum : ℝ) * ((cert.k0Num.get b : ℝ) * η b) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j))) =
            (2048 * (cert.gNum : ℝ) * ((cert.k0Num.get b : ℝ) * η b)) * QMA := by
          intro b; dsimp only [QMA]; rw [← sumFin_mul_left]; apply sumFin_congr; intro i; rw [← sumFin_mul_left]
        rw [sumFin_congr hinner, sumFin_mul_right]
        congr 1
        rw [dot24R_eq_sumFin, ← sumFin_mul_left]
      rw [hQ]
    have hBA0 :
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (η a * u i) * u j))) =
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          (8 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ))) * η a * u i * u j)))
        - sumFin 24 (fun a => sumFin 24 (fun i =>
          (64 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ))) * η a * u i * u i))
        - (2048 * (cert.gNum : ℝ) * dot24R cert.k0Num η) * QMA := by
      have hsym :
          sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
            (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (η a * u i) * u j))) =
          sumFin 24 (fun j => sumFin 24 (fun a => sumFin 24 (fun i =>
            (H600Int cert ⟨j.val, by omega⟩ ⟨24 * (a.val + 1) + i.val, by omega⟩ : ℝ) * u j * (η a * u i)))) := by
        have h1 : ∀ a : Fin 24,
            sumFin 24 (fun i => sumFin 24 (fun j =>
              (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨j.val, by omega⟩ : ℝ) * (η a * u i) * u j)) =
            sumFin 24 (fun j => sumFin 24 (fun i =>
              (H600Int cert ⟨j.val, by omega⟩ ⟨24 * (a.val + 1) + i.val, by omega⟩ : ℝ) * u j * (η a * u i))) := by
          intro a
          rw [sumFin_comm]
          apply sumFin_congr; intro j; apply sumFin_congr; intro i
          rw [H600Int_symm cert ⟨hm0I, hgI, hqI, hm0VV, hgVV, hs4⟩]
          ring
        rw [sumFin_congr h1, sumFin_comm]
      rw [hsym]; exact hB0B
    -- Block `AB`:
    have hBAB :
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
          (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * (η a * u i) * (η b * u j))))) =
        sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
          ((cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ)) * (η a * u i) * (η b * u j)))))
        - sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i =>
          (8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ))) * (η a * u i) * (η b * u i))))
        + (8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ))) * normSq24R η * QMA := by
      have hpt : ∀ a i b j : Fin 24,
          (H600Int cert ⟨24 * (a.val + 1) + i.val, by omega⟩ ⟨24 * (b.val + 1) + j.val, by omega⟩ : ℝ) * (η a * u i) * (η b * u j) =
          ((((cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ)) * (η a * u i) * (η b * u j) -
            (if j == i then (8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ))) * (η a * u i) * (η b * u i) else 0)) +
           (if b == a then (8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a)) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0)) +
          (8192 * (cert.alNum : ℝ)) *
            ((((cert.aMat.get a.val).get i.val * (cert.aMat.get b.val).get j.val -
               (cert.aMat.get b.val).get i.val * (cert.aMat.get a.val).get j.val : Int) : ℝ) * (η a * u i) * (η b * u j)) := by
        intro a i b j
        unfold H600Int
        have hba : (24 * (a.val + 1) + i.val) / 24 = a.val + 1 := by omega
        have him : (24 * (a.val + 1) + i.val) % 24 = i.val := by omega
        have hbb : (24 * (b.val + 1) + j.val) / 24 = b.val + 1 := by omega
        have hjm : (24 * (b.val + 1) + j.val) % 24 = j.val := by omega
        simp only [hba, him, hbb, hjm, beq_iff_eq, Nat.succ_ne_zero, Bool.and_self, ↓reduceIte, Nat.add_sub_cancel]
        by_cases hij : i = j <;> by_cases hab : a = b
        · subst hij; subst hab; simp; push_cast; ring
        · subst hij
          have hne_ab : a.val ≠ b.val := fun h => hab (Fin.ext h)
          have hba_ne : b ≠ a := fun h => hab h.symm
          simp [hne_ab, hba_ne]; push_cast; ring
        · subst hab
          have hne_ij : i.val ≠ j.val := fun h => hij (Fin.ext h)
          have hji_ne : j ≠ i := fun h => hij h.symm
          simp [hne_ij, hji_ne]; push_cast; ring
        · have hne_ab : a.val ≠ b.val := fun h => hab (Fin.ext h)
          have hba_ne : b ≠ a := fun h => hab h.symm
          have hne_ij : i.val ≠ j.val := fun h => hij (Fin.ext h)
          have hji_ne : j ≠ i := fun h => hij h.symm
          simp [hne_ab, hba_ne, hne_ij, hji_ne]; push_cast; ring
      rw [sumFin_congr (fun a => sumFin_congr (fun i => sumFin_congr (fun b => sumFin_congr (fun j => hpt a i b j))))]
      simp only [sumFin_add, sumFin_sub, sumFin_mul_left]
      -- Skew-PT `N_A` vanishes IDENTICALLY!
      have hsk := skewPT_NA_quad_zero (fun r c => (cert.aMat.get r.val).get c.val) u η
      rw [hsk, mul_zero, add_zero]
      -- Swap `i` and `b` in the `s4` and `qI` sums, and collapse `b == a` in the `sg` sum!
      have hs4_sw :
          sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
            (cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ) * (η a * u i) * (η b * u j))))) =
          sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
            (cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ) * (η a * u i) * (η b * u j))))) := by
        apply sumFin_congr; intro a; exact sumFin_comm 24 24 _
      have hqI_sw :
          sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
            if j == i then 8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ)) * (η a * u i) * (η b * u i) else 0)))) =
          sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i =>
            8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ)) * (η a * u i) * (η b * u i)))) := by
        apply sumFin_congr; intro a
        simp only [sumFin_single]
        exact sumFin_comm 24 24 _
      have hsg_eval :
          sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
            if b == a then 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0)))) =
          8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * normSq24R η * QMA := by
        have hstep1 : ∀ a i : Fin 24,
            sumFin 24 (fun b => sumFin 24 (fun j =>
              if b == a then 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0)) =
            8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) *
              sumFin 24 (fun j => (matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) := by
          intro a i
          have h1 : ∀ b : Fin 24,
              sumFin 24 (fun j =>
                if b == a then 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0) =
              if b == a then 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) *
                sumFin 24 (fun j => (matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0 := by
            intro b; by_cases hba : b = a
            · subst hba; simp [sumFin_mul_left]
            · simp [hba, sumFin_zero]
          rw [sumFin_congr h1, sumFin_single]
        have hcon1 : sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun b => sumFin 24 (fun j =>
            if b == a then 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) * ((matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j) else 0)))) =
          sumFin 24 (fun a => sumFin 24 (fun i =>
            8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) *
              sumFin 24 (fun j => (matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j))) := by
          apply sumFin_congr; intro a; apply sumFin_congr; intro i; exact hstep1 a i
        rw [hcon1]
        simp only [sumFin_mul_left]
        have hcon2 :
            sumFin 24 (fun a => 8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a) *
              sumFin 24 (fun i => sumFin 24 (fun j => (matATAEntry cert.aMat i.val j.val : ℝ) * u i * u j))) =
            sumFin 24 (fun a => (8192 * ((cert.sNum : ℝ) - (cert.gNum : ℝ)) * (η a * η a)) * QMA) := rfl
        have hnormη : normSq24R η = sumFin 24 (fun a => η a * η a) := inner24R_eq_sumFin η η
        rw [hcon2, sumFin_mul_right]
        congr 1
        rw [hnormη, ← sumFin_mul_left]
      rw [hs4_sw, hqI_sw, hsg_eval]
    rw [hB00, hB0B, hBA0, hBAB]
    -- Combine the two halves (`8 + 8 = 16`, `64 + 64 = 128`, `2048 + 2048 = 4096 = 8192 / 2`)!
    have h16 :
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          8 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ)) * η a * u i * u j))) +
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          8 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ)) * η a * u i * u j))) =
        sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
          16 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ)) * η a * u i * u j))) := by
      rw [← sumFin_add]; apply sumFin_congr; intro a
      rw [← sumFin_add]; apply sumFin_congr; intro i
      rw [← sumFin_add]; apply sumFin_congr; intro j; ring
    have h128 :
        sumFin 24 (fun a => sumFin 24 (fun i =>
          64 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ)) * η a * u i * u i)) +
        sumFin 24 (fun a => sumFin 24 (fun i =>
          64 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ)) * η a * u i * u i)) =
        sumFin 24 (fun a => sumFin 24 (fun i =>
          128 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ)) * η a * u i * u i)) := by
      rw [← sumFin_add]; apply sumFin_congr; intro a
      rw [← sumFin_add]; apply sumFin_congr; intro i; ring
    linarith
  -- 3. Combine everything to conclude `0 < blochHessianQuad_Leech Wvv4 WI4 Δ6 k u`!
  have hsum_terms :
      sumR4R (fun v =>
        ((256 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d0 : Int) : ℝ) * (dot24R v u) ^ 2
        - ((2048 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d0 : Int) : ℝ) * normSq24R u
        + ((16 * (cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * (dot24R v u) ^ 2
        - ((128 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d1 : Int) : ℝ) * (dot24R v η) * normSq24R u
        + (((cert.box.wvvLo : Int) * (envR4Min (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * (dot24R v u) ^ 2
        - ((8 * (cert.box.wiHi : Int) * (envR4Max (phase8 v cert.k0Num)).d2 : Int) : ℝ) * (dot24R v η) ^ 2 * normSq24R u) =
      sumFin 24 (fun i => sumFin 24 (fun j =>
        (256 * ((cert.box.wvvLo : ℝ) * ((cert.base.m0VV.get i.val).get j.val : ℝ))) * u i * u j))
      - sumFin 24 (fun i => (2048 * ((cert.box.wiHi : ℝ) * (cert.base.m0I : ℝ))) * u i * u i)
      + sumFin 24 (fun a => sumFin 24 (fun i => sumFin 24 (fun j =>
        (16 * ((cert.box.wvvLo : ℝ) * (cert.base.getGVV a.val i.val j.val : ℝ))) * η a * u i * u j)))
      - sumFin 24 (fun a => sumFin 24 (fun i =>
        (128 * ((cert.box.wiHi : ℝ) * (cert.base.gI.get a.val : ℝ))) * η a * u i * u i))
      + sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i => sumFin 24 (fun j =>
        ((cert.box.wvvLo : ℝ) * (cert.base.getS4 a.val b.val i.val j.val : ℝ)) * (η a * u i) * (η b * u j)))))
      - sumFin 24 (fun a => sumFin 24 (fun b => sumFin 24 (fun i =>
        (8 * ((cert.box.wiHi : ℝ) * ((cert.base.qI.get a.val).get b.val : ℝ))) * (η a * u i) * (η b * u i)))) := by
    rw [sumR4R_sub, sumR4R_add, sumR4R_sub, sumR4R_add, sumR4R_sub,
        hterm1, hterm2, hterm3, hterm4, hterm5, hterm6]
  have hscaled_pos :
      0 < ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * blochHessianQuad_Leech Wvv4 WI4 Δ6 k u := by
    have hnr4_ne : (N_R4 : ℝ) ≠ 0 := by unfold N_R4; norm_num
    have hbloch_eq :
        ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * blochHessianQuad_Leech Wvv4 WI4 Δ6 k u =
          ((2 : ℝ) ^ 39) * (shape1BlochSum Wvv4 WI4 k u + shape2BlochSum Wvv4 WI4 k u + shape3BlochSum Wvv4 WI4 k u) -
          ((2 : ℝ) ^ 39) * (N_R4 : ℝ) * Δ6 * normSq24R u := by
      unfold blochHessianQuad_Leech
      field_simp [hnr4_ne]
    rw [hbloch_eq]
    rw [hsum_terms] at hsum_ge
    linarith
  have hfac_pos : (0 : ℝ) < ((2 : ℝ) ^ 39) * (N_R4 : ℝ) := by unfold N_R4; norm_num
  exact (mul_pos_iff_of_pos_left hfac_pos).mp hscaled_pos

end LeechT8Proofs
