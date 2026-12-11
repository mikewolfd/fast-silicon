# Artifact: Crystallization Beyond $E_8$ ($BW_{16}$, $\Lambda_{24}$, and Complete All-$p$ $L^p$ Phase Diagram)

Standalone verification scripts, hardware directed-rounding C verifiers, and archived receipts for:

> **Crystallization Beyond $E_8$: Unconditional Periodic Local Optimality of $BW_{16}$ and $\Lambda_{24}$ and the Complete All-$p$ $L^p$ Phase Diagram**  
> Michael Deeb (December 2026)

See [`SCOPE.md`](SCOPE.md) for the exact Class A / Class B / Class C epistemic boundary.

---

## Quick Verification (Zero Dependencies & 50-Digit Suite)

### 1. Zero-Dependency, Zero-Float Class A Master Verifier (~5.7 s)

Runs with site-packages disabled (`python3 -S -B`), importing only the Python standard library:

```bash
python3 -S -B research/05-crystallization-beyond-e8/artifact/verify_stdlib.py
```

Verifies live:
- Exact 2-generator $\mathrm{Co}_2/\mathrm{Co}_3$ strict isotropy of all `16,969,680` Leech facets ($S_{v_4}, S_{v_6}$) + $\mathrm{Co}_0$ irreducibility + negative controls (`exact_stab_leech_stdlib.py`);
- Exact rational 23-deep-hole ADE Lie identity $(r-1)\sum n_b^2 = h(h-2)$, exact Smith–Minkowski–Siegel mass formula ($n=8,16,24$, residual $= 0$), and exact $\theta_6^{(\infty)}(\Lambda_{24}) > 1/12$ (`leech_23holes_asymptotics.py`);
- Exact rational audits of all $BW_{16}$ and $\Lambda_{24}$ receipts (prime-11 & $2^3$ cancellations, $8^{16}$ and $8^{24}$ checksums, full punctured-ball `(0, 47/100]` certification, exact $\mathbb{Q}$ dyadic $33$/$481$-ball covering inequalities, `17,765` $BW_{16}$ leaves, `1,007/1,007` exact $\mathbb{Q}$ Farkas duals, 8-vertex zero-MC Dawson–Sankoff polytope, exact 6/8-design tensor constants, `39,608/39,608` direct hardware `FE_UPWARD` checks, `(0, 44.0]` $L^p$ boxes, and all negative controls);
- Exact $\mathbb{Q}$ rank-25 ADE shallow-hole stabilization census (`13,530/13,530` diagrams with $W > 50$, $R_{\mathrm{sh}}^2 > 1.98$ satisfy $\overline{\theta}_6 > 1/12$ and $M_{\mathrm{loc}} > 0$; $D_{25}$ exact $\overline{\theta}_6 = 338859/2400755$, polar-simplex norm$^2$ `1324225/36` vs. $D_{24}$ `4324`), 23-deep-hole Bachoc et al. (`2502.08819v2`) Gaussian gradient reconciliation ($A_{24} = 0$, $D_{24} = 2 > 0$, shallow $D_{25} = 367/196 > 0$), and live zero-float exact-$\mathbb{Q}$ $U_{12}\dots U_{24}$ $c_{k,4}^2$ / $c_{k,4}c_{k,6}$ / Cauchy–Schwarz $\det$ invariants + 80-dps $p_{\max}$ lift audit (`verify_fs_25va_stdlib.py`, `receipts/fs_25va_receipt.json`; full branching tensors & 80-dps replay in `run_fs_25va.py`).

### 2. Full Deterministic + 50-Digit Class B + Hardware FENV C Suite (~1 min)

Requires `numpy`, `mpmath`, and a C compiler (`clang`/`gcc`):

```bash
python3 research/05-crystallization-beyond-e8/artifact/verify_all.py
```

Runs `verify_stdlib.py`, compiles and self-tests both hardware directed-rounding C verifiers (`bw16_cert_iv.c` and `chol_fe_upward.c` + `chol_fe_kernel.c` with `-frounding-math -fno-fast-math -ffp-contract=off`, asserting `0` FMA instructions on both libraries, `fe_upward_liveness_diff() > 0`, and bit-for-bit NEON parity across `n in {2, 13, 24}`), and replays all four 50-digit `mpmath.iv` certificates live:
- 50-dps $BW_{16}$ two-region 6-design full punctured ball (`0 < ||k|| <= 3/10` exact global Taylor + overlapping concave annulus `[3/10, 47/100]`; rejects annulus-only at $k=0$ and fake `50/100`);
- 50-dps Leech spherical 11-design ball+annulus ($r_1 = 1.15$ zero-MC, $1.16$ CVP; rejects `1.20`);
- 50-dps $\mathrm{Co}_3$ Dawson–Sankoff bound ($\theta_6 < 12/125$, $\eta_6 < 43/1000$; rejects `1/100`);
- 50-dps extended Leech $L^p$ certification on $(0, 44.0]$ ($R_4$ pairs, `58` boxes incl. $\kappa_p / p > 0$ on `(0, 0.01]`) and $(0, 40.5]$ (zero pairs, `53` boxes).

---

## Full Heavy-Certificate & Class C Replay Map

| Theorem | Script(s) | Description & Typical Runtime (CPU, $\le 2$–$3$ cores) |
| :--- | :--- | :--- |
| **Thm. 1 ($BW_{16}$ Half 1)** | `exact_f12_bfs_farkas.py` | Full `4,427`-orbit exact $\mathbb{Q}$ Farkas recursion (`33,558` primal + `1,007` duals, `0` float64 prunings; ~30 min, 1 core). |
| **Thm. 1 ($BW_{16}$ Half 2)** | `certify_bw16_ball_6design_50dps.py`, `verify_t8_orbits_and_ball_50dps.py`, `bw16_cert_iv.c`, `verify_bw16_16d_unconditional.py`, `audit_50dps_tightest_balls.py` | Full punctured-ball 50-dps proof (~0.3 s), exact $T_8$ tower replay (~3 min), `17,765`-leaf directed-rounding C Rump–Gershgorin verification (~65 min, 2 cores), and 50-dps spot audit (~5.5 min). |
| **Thm. 1 ($BW_{16}$ Half 2 Lean 4.36)** | `lean_bw16_half2/` (`BW16Half2Proofs`, `BW16Half2CanaryVerified`) | Pure-kernel Lean 4.36 formalization of `H2-0..H2-3` + complete `H2-4` `Aut(BW_16)` `L_5` tiling reduction (`39/39` theorems, `6.71M` NDJSON lines) + pure-`Nat` kernel, `Nat ↔ Int` soundness bridge, and 9-slice verified canaries (`oid=192,235`, `<= 2.84 GiB` RSS); `0` `sorry`/`native_decide`, 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` PASS, Blind Referee `ACCEPT`. |
| **Thm. 2 ($\Lambda_{24}$ Zero-MC)** | `stage1_t4_t8_orbits.py` (`leech_fiber_bfs.c`), `stage2_dawson_sankoff_50dps.py`, `stage3_certify_all_t8_fe_upward.py` (`chol_fe_upward.c` + `chol_fe_kernel.c`), `stage4_audit_and_neg_controls.py` | Exact $2^{24}$ LUT-XOR fiber BFS `T_2 -> T_4 -> T_8` (`4,951` orbits, `8^24`, ~4 min), 50-dps Dawson–Sankoff (~43 s), full `4,951 × 8` exact-integer-bucketed hardware `FE_UPWARD` exterior proof (~40 min, 2 cores). |
| **Thm. 2 ($\Lambda_{24}$ Lean 4.36)** | `lean_leech_t8/` (`LeechT8Proofs`, `LeechT8CertCanary`) | Pure-kernel Lean 4.36 formalization (`8` modules, `80/80` public theorems, `7/7` Spec theorems `L1–L7`, `oid=1329` `600×600` canary; `0` `sorry`/`native_decide`, 4-layer `leanchecker-paranoid` + Rust `nanoda_bin` PASS, Blind Referee `ACCEPT`; ~6 min). |
| **Thm. 2 (Class C Sweep)** | `leech_golay_fast.py`, `leech_bloch.c`, `leech_cvp.c`, `measure_facets_and_oracle.py`, `leech_adversarial_sweep.py` | Exact `16,969,680`-facet Golay-factored C sweep (`2,443` pts) + `300k` rays + `200k` 2-torsion physical oracle (~1.5 min). |
| **Thm. 3 ($\Lambda_{24}$ All-$p$)** | `leech_23holes_asymptotics.py`, `verify_fs_25va_stdlib.py`, `run_fs_25va.py`, `verify_leech_23holes_full.py`, `certify_leech_50dps_extended.py`, `leech_pt.c`, `run_leech_pt_bridge.py`, `leech_antithetic_oracle.py` | Class A 23-hole theorem (~0.05 s), Class A `13,530`-diagram rank-25 shallow-hole & Bachoc reconciliation (`4.1 s`) + 80-dps $U_{18}/U_{20}$ lift (`~50 s`), 48-orbit 24D coordinate audit, Class B 50-dps `(0, 44.0]` (~32 s), Class C 27-rung PT bridge + `1.44M` strained CVP oracle. |
| **Thm. 4 ($BW_{16}$ All-$p$)** | `bw16_f12_exact_higher_moments.py`, `cross_check_f12_exact_vs_cvp.py`, `bw16_deep_holes_exact.py`, `bw16_cvp.c`, `bw16_pt.c`, `bw16_pstar_tight.py`, `bw16_antithetic_signflip_oracle.py` | 46 exact rational higher moments of $F_{v_{12}}$ (~5 min), unique deep-hole geometry, 24-chain exact-CVP PT (`p_* = 81.50 ± 0.15`), and pure strained-CVP sign-flip witness. |

All archived JSON receipts reside in [`receipts/`](receipts/).
