/-
  BW16Half2Envelopes.lean
  =======================
  Exact-dyadic (`D_env = 2^14 = 16384`) universal 8-phase quadratic minorants & majorants
  directly in `y = v · δ` for the `BW₁₆` `L₅ = (1/16) BW₁₆` Voronoi cell:
    - `R₈⁺`  (`y ∈ [-1/4, +1/4]`):  `d0 + d1*y + d2*y² ≤ / ≥ 1 - cos(r*π/4 + 2*π*y)`
    - `R₁₂⁺` (`y ∈ [-3/8, +3/8]`):  `d0 + d1*y + d2*y² ≤ / ≥ 1 - cos(r*π/4 + 2*π*y)`

  Exact values bit-matched to `universal_envelopes_50dps.json` (verified in 50-dps `mpmath.iv`
  with strict positive slack `≥ 7.63e-6` and `20/20` negative controls rejected).
  Phases `r ∈ {5, 6, 7}` are derived algebraically from `r ∈ {3, 2, 1}` by exact `y ↦ -y` reflection!
-/
import BW16Half2Defs

namespace BW16Half2

noncomputable def QuadEnv.evalR (q : QuadEnv) (y : ℝ) : ℝ :=
  ((q.d0 : ℝ) + (q.d1 : ℝ) * y + (q.d2 : ℝ) * y ^ 2) / (D_ENV : ℝ)

/-- Exact reflection identity: for `r ≤ 8`, `1 - cos((8 - r)π/4 + 2πy) = 1 - cos(rπ/4 + 2π(-y))`.
    Proof: `((8 - r)π/4 + 2πy) = 2π - (rπ/4 + 2π(-y))` and `cos(2π - θ) = cos θ`. -/
theorem one_sub_cos_phase_reflect (r : Nat) (hr : r ≤ 8) (y : ℝ) :
    1 - Real.cos (((8 - r : Nat) : ℝ) * Real.pi / 4 + 2 * Real.pi * y) =
      1 - Real.cos ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * (-y)) := by
  have hcast : ((8 - r : Nat) : ℝ) = (8 : ℝ) - (r : ℝ) := by
    rw [Nat.cast_sub hr, Nat.cast_ofNat]
  have hang : ((8 - r : Nat) : ℝ) * Real.pi / 4 + 2 * Real.pi * y =
      2 * Real.pi - ((r : ℝ) * Real.pi / 4 + 2 * Real.pi * (-y)) := by
    rw [hcast]; ring
  rw [hang, Real.cos_two_pi_sub]

/-- Exact soundness predicate for all 20 universal 1D quadratic envelopes (`R₈⁺` and `R₁₂⁺`). -/
def UniversalEnvelopesSound : Prop :=
  (∀ (r : Fin 8) (y : ℝ), |y| ≤ (1 : ℝ) / 4 →
    (envR8Min r).evalR y ≤ 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR8Max r).evalR y) ∧
  (∀ (r : Fin 8) (y : ℝ), |y| ≤ (3 : ℝ) / 8 →
    (envR12Min r).evalR y ≤ 1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ∧
    1 - Real.cos ((r.val : ℝ) * Real.pi / 4 + 2 * Real.pi * y) ≤ (envR12Max r).evalR y)

end BW16Half2
