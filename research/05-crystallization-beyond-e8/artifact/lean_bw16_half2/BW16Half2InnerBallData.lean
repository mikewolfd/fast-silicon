/-
  BW16Half2InnerBallData.lean
  ===========================
  All 9 exact inner-ball L_5 = (1/16) BW_16 orbits (||32*k0||^2 <= 96 => ||k0||^2 <= 3/32).
  Every orbit satisfies ||k0 + delta||^2 <= 27/128 < (47/100)^2 for all delta in V(L_5).
-/
import BW16Half2Core
import BW16Half2CertKernel

namespace BW16Half2

def bw16L5InnerBallOrbits : List Vec16I := [
  ⟨(Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0)⟩,  -- oid=0, ||32*k0||^2=0, orb_size=1
  ⟨(Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 2), (Int.ofNat 2), (Int.ofNat 2), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 2), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 2), (Int.ofNat 2)⟩,  -- oid=24, ||32*k0||^2=64, orb_size=4320
  ⟨(Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 4), (Int.ofNat 4), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 4), (Int.negSucc 3), (Int.ofNat 0), (Int.ofNat 4), (Int.ofNat 0), (Int.ofNat 4)⟩,  -- oid=59, ||32*k0||^2=96, orb_size=61440
  ⟨(Int.negSucc 1), (Int.ofNat 4), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 5)⟩,  -- oid=137, ||32*k0||^2=80, orb_size=2211840
  ⟨(Int.negSucc 1), (Int.negSucc 3), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 2)⟩,  -- oid=233, ||32*k0||^2=48, orb_size=61440
  ⟨(Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0)⟩,  -- oid=234, ||32*k0||^2=32, orb_size=4320
  ⟨(Int.negSucc 1), (Int.ofNat 2), (Int.negSucc 3), (Int.negSucc 3), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.ofNat 2), (Int.ofNat 2), (Int.negSucc 1), (Int.ofNat 4), (Int.ofNat 4)⟩,  -- oid=274, ||32*k0||^2=96, orb_size=604800
  ⟨(Int.ofNat 4), (Int.negSucc 3), (Int.negSucc 1), (Int.negSucc 1), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1)⟩,  -- oid=377, ||32*k0||^2=64, orb_size=518400
  ⟨(Int.ofNat 4), (Int.ofNat 4), (Int.negSucc 1), (Int.negSucc 1), (Int.negSucc 1), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 6), (Int.negSucc 1), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.ofNat 0), (Int.negSucc 1), (Int.negSucc 1)⟩   -- oid=518, ||32*k0||^2=96, orb_size=8294400
]

theorem bw16L5InnerBallOrbits_len : bw16L5InnerBallOrbits.length = 9 := by
  decide +kernel

theorem bw16L5InnerBallOrbits_all_ok : bw16L5InnerBallOrbits.all checkInnerBallOrbit = true := by
  decide +kernel

end BW16Half2
