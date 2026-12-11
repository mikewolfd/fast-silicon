/-
  BW16Half2Proofs.lean
  ====================
  Master Umbrella Export for Track 1 (`BW16-Half2-Bridge-Prover`, ticket `fs-qq05`):
  Imports all zero-`sorry`, zero-`native_decide`, pure-kernel Lean 4.36 proofs discharging
  the frozen Paper #5 Half-2 specification (`BW16Half2Spec.lean`):
    - `H2-0`: `bw16_half2_canonical_shells_exact` (plus exhaustive `bw16R8Half_exhaustive` & `bw16R12Half_exhaustive`)
    - `H2-1`: `bw16_half2_universal_envelopes_sound`
    - `H2-2`: `bw16_half2_inner_ball_9_orbits`
    - `H2-3`: `bw16_half2_orbit_cert_sound`
    - `H2-4` Reduction: `bw16_half2_master_exterior_psd_of_all_529` & `bw16_half2_master_exterior_psd_of_map_eq`
      (closing frozen `bw16_half2_master_exterior_psd` in 1 line once Track 2 supplies the 529 exterior certs).
-/
import BW16Half2Shells
import BW16Half2EnvelopesProof
import BW16Half2CoveringRadius
import BW16Half2Tiling
import BW16Half2Bridge

namespace BW16Half2

/-- **Theorem H2-4 Reduction (`bhq`-parameterized General Coverage Interface):**
    Closes `bw16_half2_master_exterior_psd` via `generalize hbhq : blochHessianQuad ... = bhq`
    with ZERO `maxRecDepth` unfolding of `bw16R8Half`! -/
theorem bw16_half2_master_exterior_psd_of_all_529_eq
    (all529Certs : List OrbitCert)
    (hcover : ∀ k0 ∈ bw16L5ExteriorOrbits, ∃ c ∈ all529Certs, c.k0Num32 = k0)
    (hvalid : ∀ c ∈ all529Certs, checkOrbitCertFWHT c = true)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0)
    (bhq : ℝ)
    (hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq) :
    0 < bhq :=
  bw16_half2_master_exterior_psd_abstract_eq
    (fun k0 hk0 δ u' hV hδ hclip hu' q hq =>
      Exists.elim (hcover k0 hk0) fun c ⟨hc_mem, hc_k0⟩ => by
        subst hc_k0
        exact bw16_half2_orbit_cert_sound_eq bw16_half2_universal_envelopes_sound c (hvalid c hc_mem)
          δ u' hV hδ hclip hu' q hq)
    k u hk_ext hu bhq hbhq

/-- **Theorem H2-4 Reduction (General Coverage Interface):**
    Closes `bw16_half2_master_exterior_psd` from any list of exterior orbit certificates
    covering `bw16L5ExteriorOrbits` and passing `checkOrbitCertFWHT`. -/
theorem bw16_half2_master_exterior_psd_of_all_529
    (all529Certs : List OrbitCert)
    (hcover : ∀ k0 ∈ bw16L5ExteriorOrbits, ∃ c ∈ all529Certs, c.k0Num32 = k0)
    (hvalid : ∀ c ∈ all529Certs, checkOrbitCertFWHT c = true)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0) :
    0 < blochHessianQuad bw16R8Half bw16R12Half k u := by
  generalize hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq
  exact bw16_half2_master_exterior_psd_of_all_529_eq all529Certs hcover hvalid k u hk_ext hu bhq hbhq

/-- **Theorem H2-4 Reduction (`bhq`-parameterized Exact Ordered `map` Interface for Track 2):**
    Track 2 closes frozen `bw16_half2_master_exterior_psd` in 2 lines with ZERO `maxRecDepth` hacks:
    ```lean
    generalize hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq
    exact bw16_half2_master_exterior_psd_of_map_eq_aux all529Certs hmap hvalid k u hk_ext hu bhq hbhq
    ``` -/
theorem bw16_half2_master_exterior_psd_of_map_eq_aux
    (all529Certs : List OrbitCert)
    (hmap : all529Certs.map OrbitCert.k0Num32 = bw16L5ExteriorOrbits)
    (hvalid : ∀ c ∈ all529Certs, checkOrbitCertFWHT c = true)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0)
    (bhq : ℝ)
    (hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq) :
    0 < bhq :=
  bw16_half2_master_exterior_psd_of_all_529_eq all529Certs
    (fun k0 hk0 => List.mem_map.mp (hmap.symm ▸ hk0)) hvalid k u hk_ext hu bhq hbhq

/-- **Theorem H2-4 Reduction (Exact Ordered `map` Interface for Track 2):**
    When Track 2 supplies `all529Certs : List OrbitCert` in exact canonical OID order
    (`all529Certs.map OrbitCert.k0Num32 = bw16L5ExteriorOrbits`, verifiable in `0.05s` by `decide +kernel`)
    and `∀ c ∈ all529Certs, checkOrbitCertFWHT c = true`, `bw16_half2_master_exterior_psd` closes cleanly! -/
theorem bw16_half2_master_exterior_psd_of_map_eq
    (all529Certs : List OrbitCert)
    (hmap : all529Certs.map OrbitCert.k0Num32 = bw16L5ExteriorOrbits)
    (hvalid : ∀ c ∈ all529Certs, checkOrbitCertFWHT c = true)
    (k u : Fin 16 → ℝ)
    (hk_ext : ∀ y : Fin 16 → ℝ, InBW16Dual y →
      ((47 : ℝ) / 100) ^ 2 ≤ normSqR (fun i => k i - y i))
    (hu : normSqR u > 0) :
    0 < blochHessianQuad bw16R8Half bw16R12Half k u := by
  generalize hbhq : blochHessianQuad bw16R8Half bw16R12Half k u = bhq
  exact bw16_half2_master_exterior_psd_of_map_eq_aux all529Certs hmap hvalid k u hk_ext hu bhq hbhq

end BW16Half2
