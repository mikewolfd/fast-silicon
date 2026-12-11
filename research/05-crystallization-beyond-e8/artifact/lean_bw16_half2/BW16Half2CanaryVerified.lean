/-
  BW16Half2CanaryVerified.lean
  ============================
  Composes the 9-slice pure-Nat canary certificates (`BW16Half2CertCanaryNat`)
  with the 0-sorry soundness bridge (`BW16Half2NatSlices` + `BW16Half2NatBridgeFinal`)
  to yield exact `BW16Half2CertKernel.checkOrbitCertFWHT` validity theorems with
  ZERO signature drift for Track 1 (`bw16_half2_orbit_cert_sound`).
-/
import BW16Half2NatSlices
import BW16Half2CertCanaryNat

namespace BW16Half2

theorem orbitCert192_nat_valid : checkOrbitCertNat orbitCert192 = true :=
  checkOrbitCertNat_of_slices orbitCert192
    a192_0 a192_1 a192_2 a192_full sym192_p
    off192_1 off192_2 off192_3
    orbitCert192_p0 orbitCert192_p1 orbitCert192_p2 orbitCert192_p3 orbitCert192_sym
    orbitCert192_b0 orbitCert192_b1 orbitCert192_b2 orbitCert192_b3

theorem orbitCert192_fwht_valid : checkOrbitCertFWHT orbitCert192 = true :=
  checkOrbitCertFWHT_of_nat orbitCert192 orbitCert192_nat_valid

theorem orbitCert235_nat_valid : checkOrbitCertNat orbitCert235 = true :=
  checkOrbitCertNat_of_slices orbitCert235
    a235_0 a235_1 a235_2 a235_full sym235_p
    off235_1 off235_2 off235_3
    orbitCert235_p0 orbitCert235_p1 orbitCert235_p2 orbitCert235_p3 orbitCert235_sym
    orbitCert235_b0 orbitCert235_b1 orbitCert235_b2 orbitCert235_b3

theorem orbitCert235_fwht_valid : checkOrbitCertFWHT orbitCert235 = true :=
  checkOrbitCertFWHT_of_nat orbitCert235 orbitCert235_nat_valid

end BW16Half2
