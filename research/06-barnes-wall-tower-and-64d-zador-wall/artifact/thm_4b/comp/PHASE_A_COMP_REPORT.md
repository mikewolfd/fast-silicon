# Computational Report — `4B-Comp` (`thm_4b_64d_wall`, Phase A + Phase C Repairs & Wave-2)

**Owner:** `4B-Comp` (High-D C CVP Engineer)  
**Workspace (all writes strictly here):** `scratch/thm_4b_64d_wall/comp/`  
**Guardrails:** `0` GPU, `<= 2` CPU cores (`OMP/OPENBLAS/MKL/VECLIB=1`), `< 500 MiB` process RSS, read-only on `packages/`, `research/`, `docs/`, `.tickets/`, `scratch/dp_wave1_screens/`, and `BW_32` semi-bent NOT rerun.

---

## Executive Headline

1. **Deliverable 1 ($\mathrm{Ne}_{64}$ 100% Exact-$\mathbb{Z}$ Verification + Explicit $M$ Cross-Check + Zero-Float Exhaustive Proof of $\min(\mathrm{Ne}_{64}) = 12$): PASS (`100%`).**
   - `comp/verify_ne64_exact_z.py` runs under `python3 -S -B` (zero third-party imports, zero floats in all algebraic and proof-chain functions) in `18.53 s` (`18,534 ms`, `swap_delta = -32.00 MiB`).
   - Certified: $64\times 64$ symmetric even integer Gram $G_0$ (`trace = 820`, diag `{12:47, 14:9, 16:7, 18:1}`), all 64 exact-$\mathbb{Q}$ $LDL^T$ pivots $> 0$, Bareiss $\det(G_0) = 3^{32} = 1{,}853{,}020{,}188{,}851{,}841$, $G^* = 3G_0^{-1} \in \mathbb{Z}^{64\times 64}$ with even diagonals and $\det(G^*) = 3^{32}$, and exact-$\mathbb{Z}$ cross-check of `4B-Alg`'s explicit 3-modular $M = G_0 S / 3$ (`det M = 1`, `max|M| = 3`, $S^2 = -3I$, $M^T G^* M = G_0$, $(M^{-1})^T G_0 M^{-1} = G^*$).
   - **Exact 32D+32D Unimodular Schur Decomposition:** $G_0 = \begin{pmatrix} 3 H_{32} & B \\ B^T & C \end{pmatrix}$ with exact integer Schur complement $S_{32} = C - \frac{1}{3} B^T H_{32}^{-1} B$, where **both** $H_{32}$ and $S_{32}$ have $\det = 1$, all diagonal entries $= 4$, and **zero-float exact-int 32D SVP** proves $\min(H_{32}) = \min(S_{32}) = 4$ (`46,960` and `40,986` exact-int nodes, `106 ms` / `93 ms`; also independently confirmed by unpruned C SE `completed = True`).
   - **100% Exhaustive Zero-Float Proof of $\min(\mathrm{Ne}_{64}) = 12$ (`10,012 ms`, zero external citations, zero float trust):**
     1. Exact-$\mathbb{Z}$ 20-orbit matrix identity over $\mathrm{SL}_2(9) \subset \mathrm{Aut}(\mathrm{Ne}_{64})$: $\sum_{j=1}^{20} g_j^{-T} \mathrm{diag}(0, S_{32}) g_j^{-1} = 10\,G_0$, forcing any nonzero $v \in \mathrm{Ne}_{64}$ with $v^T G_0 v \le 10$ to have some $j$ with $\|(g_j^{-1} v)_2\|_{S_{32}}^2 \le 5 \implies 4$ (since $0$ implies $g_j^{-1} v \in L_0$ with norm $\ge 12$, and $\min(S_{32}) = 4$ is even).
     2. Exact-int verification of all `73,440` distinct antipodal norm-4 pairs of $S_{32}$, proved complete **both** by modular-form uniqueness in $M_{16}(\mathrm{SL}_2(\mathbb{Z})) = \mathbb{C} E_4^4 \oplus \mathbb{C} E_4 \Delta$ ($\tau(S_{32}) = 146{,}880$) and by unpruned C SE (`completed = True`, `14,667,136` nodes).
     3. Exact-$\mathbb{Z}$ action of 4 verified generators of $\mathrm{Stab}_{\mathrm{Aut}(\mathrm{Ne}_{64})}(L_0)$ partitions all `73,440` pairs into `14` orbits (sizes summing to `73,440`).
     4. Zero-float exact-int fixed-point interval 32D CVP (`exact_zero_float_enum32`, shift `40`) across all `14` orbit representatives (`665,424` total exact-int nodes, `1,649 ms`) proves `0` vectors $x_1 \in \mathbb{Z}^{32}$ satisfy $9\|x_1 + \frac{1}{3} M_{\mathrm{schur}} y\|_{H_{32}}^2 \le 18$ ($v^T G_0 v \le 10$). Combined with explicit norm-12 witness $w_0^T G_0 w_0 = 12$ and evenness of $G_0$, $\min(\mathrm{Ne}_{64}) = 12$ is proved exhaustively.
   - Exact covolume denominator verified: $V = 3^{16} = 43{,}046{,}721$, $(64 V^{2/64})^2 = 12{,}288 = (64\sqrt{3})^2$.

2. **Deliverable 2 ($N=2{,}000$ Strictly i.i.d. Certified Variational UB on $\mathrm{Ne}_{64}$ + Paired Exact-CVP Controls $BW_{64}$ & $L_D$):**
   - **Identical Generic 64D Multi-Basis Decoder** (`comp/var_cvp64_v2.c`, `K=24` exact-$\mathbb{Z}$ verified BKZ-44 bases, `4,000`-vector minimal bank, power-law extreme-pruned SE `alpha=0.80, cadd=0.015, node_cap=1,000,000` + interleaved 1-opt/top-96 2-opt):
     - **`BW_64` ($\Delta_6$, $\det G = 2^{224}$) control (`N=2,000`):** Exact C CVP `0.0632735 +- 0.0000598` vs Var `0.0633359 +- 0.0000602` $\implies$ **exact paired decoder slack $\Delta_{\mathrm{dec}}(BW_{64}) = +0.0000624 \pm 0.0000075$ (`1876/2000 = 93.80%` exact hits)**.
     - **`L_D(eBCH_16, eBCH_51)` ($\det G = 2^{124}$) control (`N=2,000`):** Exact C CVP `0.0625540 +- 0.0000563` vs Var `0.0627540 +- 0.0000585` $\implies$ **exact paired decoder slack $\Delta_{\mathrm{dec}}(L_D) = +0.0002000 \pm 0.0000155$ (`1708/2000 = 85.40%` exact hits)**.
     - **`Ne_64` Generic S4 (`N=2,000`, identical decoder):** **RIGOROUS SOUND UPPER BOUND** `G_UB = 0.0627452 +- 0.0000563` (`-17.24σ` below `G_Ordentlich,II.5(64) = 0.0637160`, `+3.89σ` above `G_Zador(64) = 0.0625260`). Diagnostic-only de-slacked via $L_D$: `0.0625452 +- 0.0000584` (`+0.33σ` vs Zador).
   - **Stage-5 & Stage-6 Strictly i.i.d. $\mathrm{SL}_2(9)$ 20-Orbit Schur-32 Algebraic Decoding (ALL `N=2,000` Points Decoded Identically, ZERO `argsort` Coupling):**
     - Phase C completed Stage 5 (`Orbit 1, R2=5.20`, all 2,000 points: `G_UB = 0.0626756 +- 0.0000555`, `94/2,000` improved vs S4) and Stage 6 (`Pass A 20-orbit R2=4.15` + `Pass B 20-orbit R2=4.65` across ALL `2,000` points identically via `comp/refine_ne64_sl2_9_orbits.py --complete-iid`, eliminating Phase A's empirical-rank cutoff coupling completely!).
     - **RIGOROUS SOUND UPPER BOUND (Stage 6 Final, 100% Strictly i.i.d.):**
       $$G_{\mathrm{UB}}(\mathrm{Ne}_{64}) = \mathbf{0.0625215 \pm 0.0000535} \quad (\text{95\% CI: } [0.062417,\ 0.062626])$$
       - vs $G_{\mathrm{Ordentlich,II.5}}(64) = 0.0637160$: **`-0.0011945` (`-22.34σ`)** — overwhelmingly crushes Ordentlich's random-lattice bound.
       - vs $G(BW_{64}) = 0.0632045 \pm 0.0000123$: **`-0.0006831` (`-12.45σ` combined SE)** — unconditionally beats $BW_{64}$.
       - vs $G_{\mathrm{Zador}}(64) = 0.0625260$: **`-0.0000045` (`-0.08σ`)** — point estimate lies strictly below the 64D Zador–Poisson wall, statistically indistinguishable within $N=2{,}000$ MC SE. *(Pre-Phase-C upper-half-only Stage 6 was `0.0625276 +- 0.0000533`, `+0.03σ` vs Zador.)*
     - **All-2,000 Saturation Evidence (Exact Logged Leaves):** Improved `317/2,000` points vs Generic S4 (`-0.0002238`). Across Phase C's completion of Pass B on the remaining `1,116` bottom/median-band points (`925,781,692` leaves total; `462,879,390` leaves across Orbits 11–20), **`0` of `1,116` points improved across Orbits 7–20** (`14` consecutive orbits); on Phase A's upper-1,000 Pass B Orbits 11–20, `2` points improved (`-0.00000151`, total Phase A leaves `980,615,829`, combined Stage 5+6 leaves `2,275,311,362`).
     - **Zamir–Feder Whiteness:** `cond_W = 1.8851` (`amgm = 0.0149`) on $N=2{,}000$ (Phase A upper-half-only was `cond_W = 1.8745`, `amgm = 0.0148`), at the isotropic Wishart floor.
     - **Promotion Decision (`BOARD.md:46`):** **`HOLD_IMMEDIATE_N100K_RECOMMEND_INTERMEDIATE_N10K_20K_CHECKPOINT`** — $G_{\mathrm{UB}}(\mathrm{Ne}_{64})$ does NOT clear $G_{\mathrm{Zador}}(64) - 3\mathrm{SE}$ (`-0.08σ > -3.0σ`). Resolving whether true $G(\mathrm{Ne}_{64})$ sits strictly below Zador requires an intermediate $N=10\text{k}\text{--}20\text{k}$ strictly i.i.d. checkpoint (`SE ~ 1.7e-5--2.4e-5`) before committing to $N=100\text{k}$.

3. **Deliverable 3 (`BW_64` $k=3$ Cliff-Strain Wave-2 High-$N$ Certification & Hardened `scipy`-Free `ne64_zero_mc_lb.py` Patch): BOTH PASS (`100%`).**
   - **`BW64_k3_cliff_iso1` Audit (`comp/audit_bu8c_and_wave2_spec.py`, `362.85 s`) & Wave-2 High-$N$ Certification (`comp/run_bw64_k3_wave2_n100k.py`, `2017.87 s`, 2 cores, 0 GPU, 0 `scipy`):**
     - Proved algebraically & at 50-dps that $S_q^2 = I_4$, $\mathrm{tr}(S)=0$, $\mathrm{tr}(S^4)=64$, exact eigenvalues $\{-1,-1,+1,+1\}$, exact closed-form $e^{\varepsilon S_q} = \cosh(\varepsilon)I_4 + \sinh(\varepsilon)S_q$ ($\det = 1$ identically), and exact $L \leftrightarrow R$ swap isometry on $\Lambda_6$.
     - **Wave-2 Primary (`N = 100,000` paired CRN + antithetic at $\varepsilon = 0.28$, `1425.68 s`, `swap_delta = -142.0 MiB`, `0` overflows, `100%` `in_lambda6`):**
       - Baseline $BW_{64}$: `0.0632022 +- 0.0000087`; Antithetic `BW64_k3_cliff_iso1`: `0.0628517 +- 0.0000059`.
       - **Paired drop:** `dG = -0.00035059 +- 0.00000834` (**`-42.02σ`**!), anchored $G = 0.0628540 \pm 0.0000149$ (`+22.03σ` above Zador, eliminating `51.7%` of $BW_{64}$'s gap above Zador).
       - **Zamir–Feder whiteness:** `cond(W_pos) = 1.09990`, **`cond(W_sym) = 1.07091`** (`amgm = 0.000157`).
     - **Wave-2 Secondary (`N = 20,000` paired CRN + antithetic at $\varepsilon = 0.32$, `592.17 s`, `swap_delta = -16.0 MiB`, `0` overflows, `100%` `in_lambda6`):**
       - Baseline $BW_{64}$: `0.0632187 +- 0.0000192`; Antithetic `BW64_k3_cliff_iso1`: `0.0628416 +- 0.0000130`.
       - **Paired drop:** `dG = -0.00037710 +- 0.00001986` (**`-18.99σ`**!), anchored $G = 0.0628274 \pm 0.0000234$ (`+12.90σ` above Zador, eliminating `55.6%` of $BW_{64}$'s gap above Zador).
       - **Zamir–Feder whiteness:** `cond(W_pos) = 1.24359`, **`cond(W_sym) = 1.16489`** (`amgm = 0.000806`).
     - Phase A $N=1{,}000$ headroom probe (`comp/bu8c_audit_receipt.json`) also verified zero overflows through $\varepsilon = 0.36$ (`dG = -0.0003918 +- 0.0000915`, anchored `0.0628127`).
   - **Hardened `scipy`-Free Patch for `ne64_zero_mc_lb.py:32`:**
     - Surgical 3-hunk unified diff (`comp/ne64_zero_mc_lb_noscy.patch`, `226` lines) replaces `scipy.optimize.linprog` with a hardened pure-NumPy Two-Phase Simplex solver (`comp/ne64_zero_mc_lb_noscy.py`) with exact Phase-I infeasibility detection (`abs(tab1[-1,-1]) > 1e-7 * b_scale`), degenerate artificial/redundant-row elimination, no silent negative-RHS clamping, and strict post-solve primal/dual/strong-duality checks.
     - Verified with `scipy` poisoned (`sys.modules['scipy'] = None`) on 1 CPU core (`138.04 s`, `swap_delta = 0.00 MiB`, `comp/ne64_noscy_parity_receipt.json`):
       - All 7 adversarial/degenerate LP unit tests (1D/2D infeasible, full-rank infeasible, unbounded primal, redundant-row, zero-RHS) + `20/20` random feasible LPs PASS.
       - **Bit-for-bit (`0.0` diff)** on `Ne_64` unconditional `1shell_t3` and `2shell_t3` (`0.0616912887811424508`), all `E1_min`, `E1_all`, `rho_crit^2`, negative-control rejection, and all `key_strict_inequalities`.
       - **`<= 4.8e-18` (`< 0.35` float64 ULP, 17 significant digits)** across all conditional `t5`/`t7` bounds.

---

## Summary Table — Certified 64D NSM Comparison (Strictly i.i.d. $N=2{,}000$ + Wave-2 $N=100\text{k}$ + Exact Benchmarks)

| Lattice / Method | Exact / Rigorous Type | $G$ Mean $\pm$ SE | Gap vs $G_{\mathrm{Zador}}(64)$ (`z`) | Gap vs $G_{\mathrm{Ordentlich,II.5}}(64)$ (`z`) | Notes / Slack $\Delta_{\mathrm{dec}}$ |
|---|---|---:|---:|---:|---:|
| $G(B_{64})$ (sphere LB) | Exact 50-dps | `0.0616860` | `-0.0008400` | `-0.0020300` | — |
| $\mathrm{Ne}_{64}$ Zero-MC LB (`1shell_t3`) | Unconditional 85-dps LB | `>= 0.0616913` | — | — | `scipy`-free `0.0` diff |
| **$G_{\mathrm{UB}}(\mathrm{Ne}_{64})$ Stage 6 (20-Orbit Schur32, i.i.d.)** | **Rigorous Sound UB ($N=2\text{k}$)** | **`0.0625215 +- 0.0000535`** | **`-0.0000045` (`-0.08σ`)** | **`-0.0011945` (`-22.34σ`)** | `317/2k` imp vs S4; `cond_W=1.8851` |
| $G_{\mathrm{Zador}}(64)$ (wall) | Exact 50-dps | `0.0625260` | `0.0000000` | `-0.0011900` | — |
| $L_D(\mathrm{eBCH}_{16}, \mathrm{eBCH}_{51})$ Exact C CVP | Exact CVP ($N=2\text{k}$) | `0.0625540 +- 0.0000563` | `+0.0000280` (`+0.50σ`) | `-0.0011620` (`-20.64σ`) | control ground truth |
| $G_{\mathrm{UB}}(\mathrm{Ne}_{64})$ Stage 5 (1-Orbit Schur32, i.i.d.) | Rigorous Sound UB ($N=2\text{k}$) | `0.0626756 +- 0.0000555` | `+0.0001497` (`+2.69σ`) | `-0.0010404` (`-18.73σ`) | `94/2k` imp vs S4 |
| $G_{\mathrm{UB}}(\mathrm{Ne}_{64})$ Stage 4 (Generic 64D SE) | Rigorous Sound UB ($N=2\text{k}$) | `0.0627452 +- 0.0000563` | `+0.0002193` (`+3.89σ`) | `-0.0009708` (`-17.24σ`) | generic identical decoder |
| $G_{\mathrm{UB}}(L_D)$ Stage 4 (Generic 64D SE) | Rigorous Sound UB ($N=2\text{k}$) | `0.0627540 +- 0.0000585` | `+0.0002281` (`+3.90σ`) | `-0.0009619` (`-16.45σ`) | `85.4%` exact, `+0.0002000 +- 0.0000155` |
| **`BW64_k3_cliff_iso1` ($\varepsilon=0.32$, Wave-2)** | **Exact CVP (anchored, $N=20\text{k}$)** | **`0.0628274 +- 0.0000234`** | **`+0.0003015` (`+12.90σ`)** | **`-0.0008885` (`-38.01σ`)** | `dG=-0.0003771` (`-18.99σ`), `cond=1.1649` |
| **`crt_m2_12_pless36_cap53` (CRT M2)** | **Rigorous Sound UB ($N=2\text{k}$)** | **`0.0628337 +- 0.0000610`** | **`+0.0003078` (`+5.05σ`)** | **`-0.0008823` (`-14.47σ`)** | `-5.96σ` vs $BW_{64}$, `K=24` indep |
| **`BW64_k3_cliff_iso1` ($\varepsilon=0.28$, Wave-2)** | **Exact CVP (antithetic, $N=100\text{k}$)** | **`0.0628517 +- 0.0000059`** | **`+0.0003257` (`+55.42σ`)** | **`-0.0008643` (`-147.08σ`)** | `dG=-0.0003506` (`-42.02σ`), `cond=1.0709` |
| **`crt_m1_b_pless36_cap44_minA4` (CRT M1, $\mathbb{Z}[\omega]$)** | **Rigorous Sound UB ($N=2\text{k}$)** | **`0.0629260 +- 0.0000595`** | **`+0.0004000` (`+6.73σ`)** | **`-0.0007900` (`-13.29σ`)** | `-4.59σ` vs $BW_{64}$, `K=24` indep |
| $BW_{64}$ ($\Delta_6$) Exact C CVP | Exact CVP ($N=2\text{k}$) | `0.0632735 +- 0.0000598` | `+0.0007475` (`+12.51σ`) | `-0.0004425` (`-7.40σ`) | control ground truth |
| $G_{\mathrm{UB}}(BW_{64})$ Stage 4 (Generic 64D SE) | Rigorous Sound UB ($N=2\text{k}$) | `0.0633359 +- 0.0000602` | `+0.0008100` (`+13.47σ`) | `-0.0003801` (`-6.32σ`) | `93.8%` exact, `+0.0000624 +- 0.0000075` |
| $G_{\mathrm{Ordentlich,II.5}}(64)$ | Exact 50-dps | `0.0637160` | `+0.0011900` | `0.0000000` | — |

---

## Resource & Swap Audit (All Runs `<= 2` CPU Cores, `0` GPU)

| Run | Script | Cores | Wall Time | `swap_before_mb` | `swap_after_mb` | `swap_delta_mb` |
|---|---|---:|---:|---:|---:|---:|
| Deliverable 1 (Exact-$\mathbb{Z}$ + Zero-Float $\min=12$) | `verify_ne64_exact_z.py` | 1 | `18.53 s` | `21924.50` | `21892.50` | `-32.00` |
| Deliverable 2 (Generic $N=2\text{k}$ + Controls + S5) | `run_ne64_var_cert.py` | 1 | `1053.05 s` | `22387.56` | `22031.31` | `-356.25` |
| Deliverable 2 (Stage-6 Phase A) | `refine_ne64_sl2_9_orbits.py` | 1 | `2452.00 s` | `22228.56` | `22052.56` | `-176.00` |
| Deliverable 2 (Stage-6 Phase C Strictly i.i.d. Completion) | `refine_ne64_sl2_9_orbits.py --complete-iid` | 2 | `2293.57 s` | `18231.62` | `28181.81` | `+9950.19` *(host-wide parallel drift; proc RSS < 150 MiB)* |
| Phase A2 (Top 3 CRT Eisenstein $N=2\text{k}$) | `run_crt_eisenstein_var.py` | 2 | `332.22 s` | `22044.56` | `22028.56` | `-16.00` |
| Phase C Symmetric `K=24` `crt_m1_b` Update | `run_crt_eisenstein_var.py` | 2 | `299.52 s` | `20393.38` | `20369.38` | `-24.00` |
| Deliverable 3 Part 1 (`BW_64` $k=3$ audit + $N=1\text{k}$) | `audit_bu8c_and_wave2_spec.py` | 1 | `362.85 s` | `22031.31` | `22286.25` | `+254.94` *(host-wide drift; proc RSS < 30 MiB)* |
| Deliverable 3 Wave-2 ($\varepsilon=0.28$ $N=100\text{k}$) | `run_bw64_k3_wave2_n100k.py` | 2 | `1425.68 s` | `19849.38` | `19707.38` | `-142.00` |
| Deliverable 3 Wave-2 ($\varepsilon=0.32$ $N=20\text{k}$) | `run_bw64_k3_wave2_n100k.py` | 2 | `592.17 s` | `19707.38` | `19691.38` | `-16.00` |
| Deliverable 3 Part 2 (`scipy`-free 85-dps + Adv LP) | `test_ne64_noscy_parity.py` | 1 | `138.04 s` | `20393.38` | `20393.38` | `0.00` |

---

## Phase A2 / Phase C Addendum — Pincer 4B-ii Kill/Promotion Gate (Top 3 Coprime CRT Eisenstein 64D Lattices)

**Verdict: `PROMOTE` BOTH `crt_m2_12_pless36_cap53` (`-5.96σ` vs $BW_{64}$) AND `crt_m1_b_pless36_cap44_minA4` (`-4.59σ` vs $BW_{64}$ on symmetric `K=24` independent bases)!**

- **Protocol & Phase C Symmetric Ensemble Fix:** In Phase A2, `crt_m2_12_pless36_cap53` received `K=24` independent BKZ-44 bases (`4,000` bank vectors) while the two $\mathbb{Z}[\omega]$-modules received `8` independent bases expanded $3\times$ by $\{I, W, W^2\}$ (yielding only `2,487` bank vectors on `crt_m1_b`, giving `0.0630342 +- 0.0000601`, `-2.78σ`). In Phase C, `crt_m1_b_pless36_cap44_minA4` was re-evaluated on the **exact same `N=2,000` torus points** with symmetric `K=24` independent BKZ-44 bases and `4,000` bank vectors (`299.52 s`, `swap_delta = -24.0 MiB`), dropping `G_UB` by `-0.0001082` to **`0.0629260 +- 0.0000595`** (`-4.59σ` vs $BW_{64}$), promoting it alongside `crt_m2_12_pless36_cap53`. (`crt_m1_a_hamming3_paley29` remained at `K=8x3` with `4,000` bank vectors and was killed at `+3.89σ` above $BW_{64}$.)

| Candidate | $\det G_0$ (`scale`) | $\gamma$ | Independent Bases (`Bank`) | Rigorous Sound $G_{\mathrm{UB}} \pm \mathrm{SE}$ ($N=2\text{k}$) | vs $BW_{64}$ `0.0632045` (`z`) | vs $G_{\mathrm{Zador}}(64)$ (`z`) | vs $G_{\mathrm{Ordentlich,II.5}}$ (`z`) | `cond_W` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`crt_m2_12_pless36_cap53`** | $2^4 3^{80}$ (`263.8736`) | `5.8210` | `24` (`4,000`) | **`0.0628337 +- 0.0000610`** | **`-0.0003708` (`-5.96σ`)** | `+0.0003078` (`+5.05σ`) | `-0.0008823` (`-14.47σ`) | `2.0526` | **`PROMOTE`** |
| **`crt_m1_b_pless36_cap44_minA4`** | $2^{20} 3^{68}$ (`255.3837`) | `6.0145` | `24` (`4,000`) | **`0.0629260 +- 0.0000595`** | **`-0.0002786` (`-4.59σ`)** | `+0.0004000` (`+6.73σ`) | `-0.0007900` (`-13.29σ`) | `2.0786` | **`PROMOTE`** |
| `crt_m1_a_hamming3_paley29` | $2^{68} 3^{40}$ (`265.5982`) | `5.7832` | `8x3` (`4,000`) | `0.0634703 +- 0.0000671` | `+0.0002657` (`+3.89σ`) | `+0.0009443` (`+14.06σ`) | `-0.0002457` (`-3.66σ`) | `2.0306` | `KILL` |
