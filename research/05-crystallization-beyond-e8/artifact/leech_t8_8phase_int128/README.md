# Paper #5 Leech $\Lambda_{24}$ $T_8$ 8-Phase Zero-Float `Int128` Certificate (`fs-55ym`)

Pure-source Python/C implementation and machine-readable certification receipts for the Stage-0 Part A Leech $\Lambda_{24}$ $T_8$ orbit-collapse certificate (`fs-55ym`, verdict **`PROMOTE_PART_A`**), eliminating **100%** of 600D parallel-projection-tree (PPT) subdivisions (`4,805 -> 0` PPT steps, `83.33s` wall time, `0` GPU / `0` MLX / `0` swaps).

## Headline Certified Results (`p4_part_a_receipt.json`)

- **Burnside $T_8$ Orbit Partition:** `4,951` total orbits (`301` zero-sqrt interior ball orbits + `4,650` exterior orbits), exact orbit-size checksum $= 8^{24} = 4{,}722{,}366{,}482{,}869{,}645{,}213{,}696$.
- **Exterior Certification (`4,650 / 4,650`, `0` failures):**
  - `3,143` Tier-1b (`24+576` unpreconditioned, `0` PPT, `86.82%` of torus)
  - `1,078` Tier-2a (`24+576` preconditioned, `0` PPT, `11.84%` of torus)
  - `400` Tier-2b (`600` unpreconditioned 0-step 3-box, `1.20%` of torus)
  - `29` Tier-2c (`600` closed-form $M_0$ 0-step 3-box, `0.028%` of torus)
  - **`0` Tier-3 PPT orbits (`4,805 -> 0` 600D PPT steps eliminated!)**
- **100% Zero-Float Exact `Int128` Assembly & Cholesky-Gershgorin Audit:**
  - `leech_fwht_assemble.c`: exact integer FWHT assembly (`552` weight-2 pairs + `759` 6-bit octad FWHTs + `25` 11-bit half-Golay FWHTs, bit-exact vs. brute-force `98,280` minimal vectors, `5.3 ms/orbit`, `~5,900x` op reduction).
  - `exact_int_gersh.c`: exact `Int128` Cholesky-Gershgorin certification (`all 29/29` T2C orbits, `min_phys_lmin = +0.003711`, `min_exact_int128_row_margin = +2.44e-5`, max `|R_int| <= 8,923` fitting in signed `Int16`).
  - **4/4 Negative Controls Rejected:** fake radius `1.0`, corrupt $\Delta_6 = 0.08$, dropped orbit $8^{24}$ checksum, and corrupted integer Cholesky-Gershgorin certificate.

## Files (Pure Source + Receipts, Zero Prebuilt Binaries)

- `leech_fwht_assemble.c`, `exact_int_gersh.c`: C source kernels (compile on demand with `cc -O3 -shared -fPIC`).
- `gen_t8_orbits_cache.py`, `probe_leech_t8_8phase.py`: Burnside $T_8$ orbit generator and 8-phase Voronoi envelope sweep.
- `audit_exact_int_fast.py`, `audit_exact_int_and_margins.py`, `audit_final_polish.py`: Exact `Int128` Cholesky-Gershgorin margin and negative-control audits.
- `diag_sample.py`, `diag_soundness_and_tune.py`: Direct 40-point $V(\Lambda_{24})/8$ envelope soundness diagnostics.
- `p4_part_a_receipt.json`, `exact_int128_audit.json`, `sweep_4650_summary.json`, `audit_final_polish.json`: Machine-readable verification receipts.
