# Verification Artifact — Paper #6: *The Barnes--Wall Quantizer Tower Beyond Dimension 32*

Self-contained verification code, C exact-CVP engines, and archived receipts accompanying:

> **The Barnes--Wall Quantizer Tower Beyond Dimension 32: All-$m$ Strain Rigidity, Zero-Monte-Carlo Bounds from the Norm Spectrum, Bent-Strain Escape, and the 64D Zador--Poisson Floor**  
> Michael Deeb (TealWolf Consulting LLC)

## Quick-Start Replay (100% CPU-Only)

### 1. Unified Zero-Dependency, Zero-Float Pure-Stdlib Replay (~15 s)

Requires only Python 3.10+ (`site-packages` disabled, zero third-party packages, zero floats AST-audited):

```bash
python3 -S -B research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_stdlib.py
```

This runs seven isolated `python3 -S -B` modules and writes `receipts/verify_stdlib_receipt.json` (`~15 s` total):
1. `verify_64d_stdlib_hardened.py` (`2.8 s`): All 6 exact 64D algebraic checks ($BW_{64}$ Bareiss $\det=2^{80}$ & Cao norms $\{48,56\}$, $\operatorname{Aut}(BW_{64})$ irreducibility, 7-design pair counts, $P_{\mathbb{Z}_4}(6)$ exact binary kernel $\dim 27$ & Minkowski collapse $32\to 8$ witness $2e_{62}-2e_{63}$, $P_{\mathrm{BLW}}(6)$ kernel $\dim 47$ + universal generator-level 32/32 left-half vertex-transitivity, $\mathrm{eBCH}$ & $C^\star$ density `3^32/2^45`), **plus** a pure-stdlib 192-bit outward-rounded integer-interval zero-MC proof $G(BW_{64}) \ge 0.062240544255002035 > G_{\mathrm{CS}}(64) = 0.0621605935$ and **9/9 deliberate negative controls**.
2. `verify_bw_tower_stdlib.py` (`0.6 s`): Zero-float verification of Theorem 1 ($\operatorname{Aut}(BW_{2^m})$ irreducibility on $\operatorname{Sym}^2_0(\mathbb{R}^{2^m})$ across $m = 2 \dots 7$, up to $\dim = 8{,}255$), $BW_{128}$ 7-design Vandermonde closure (`21336, 12094464, 266338304, 703322190`), closed-form all-$m$ pair spectrum $n_{2^{-r}} = 2^{2r^2+r}\binom{m}{2r}_2$ ($m = 2 \dots 16$), and $m = 8, 9$ 1-DOF 7-design LP polytopes.
3. `verify_64d_zador_escape_stdlib.py` (`0.6 s`): Exact isometry $\Phi(\Lambda_6) = \Delta_6$, Construction C annihilator obstruction, Barnes–Sloane $\Lambda_{BS64,D}$ exact $64\times 64$ HNF ($\det=2^{106}$), exhaustive FWHT proof of $d_H(C_{28})=16$, $d_{\min}^2(\Lambda_{BS64,D})=64$, and $\tau(\Lambda_{BS64,D})=28{,}273{,}536$ across all 63 carries $c_u$, exact dual $8\Lambda_{BS64,D}^*\subset\Lambda_6$, $\mathbb{Z}_4$-linear $DG(6,2)\subset\mathrm{RM}(2,6)$ vs Goethals $G(6)$, HNF-certified genuine 3-level Construction D lattices $L_D(\mathrm{eBCH}[64,51,6]^\perp, \mathrm{eBCH}[64,51,6])$ and $L_D(\mathrm{eBCH}[64,16,24], \mathrm{eBCH}[64,51,6])$ ($\det=2^{62}$), and Dual Construction $B^+$ exact duality $8M(C)^* = M(C^\perp)$.
4. `verify_64d_delta6_stdlib.py` (`3.3 s`): Exhaustive $\Delta_6$ Schur-rigidity across all 2,048 affine supercodes (`0` strictly larger than $\mathrm{RM}(2,6)$), Level-2 Hamming tightness, unique max-dim affine $\mathrm{Tr}(0,1,9)$, and extremal Type II $[64,32,12]$ Plotkin unimodular construction.
5. `track1_theta_check.py` (`0.04 s`): Exact $M_{32}^+(\Gamma_0(2)) = \mathbb{C}[\theta_{D_4}, \Delta_2]$ theta series of $BW_{64}$ with free prediction $|R_{40}| = 0$ and exact shell counts $|R_{48}| = 89{,}754{,}255{,}360$, $|R_{56}| = 10{,}164{,}979{,}630{,}080$, $|R_{64}| = 639{,}876{,}527{,}832{,}960$.
6. `verify_fmp4_stdlib.py` (`3.6 s`): Exact modular ring proofs for $M_k^{(3,+)}(\Gamma_0(3)) = \mathbb{C}[\theta_2, \Delta_3]_k$ ($\Theta_{\mathrm{Ne}_{64}}$, $\min=12$, $\tau=138{,}458{,}880$, unconditional spherical 3-design + degree-4 $M_0$ obstruction) and $M_k^+(\Gamma_0(2)) = \mathbb{C}[\theta_{D_4}, \Delta_2]_k$ ($\Theta_{N_{64}^{(2)}}$, $\min=10$, $\tau=310{,}210{,}560$, unconditional spherical 7-design), plus $L_D(\mathrm{eBCH}_{16}, \mathrm{eBCH}_{51})$ Schur-square symmetry breaking (`105/136`) and exhaustive integer $R_{24}^{\mathrm{lvl0}}$ inertia tensor across all $5{,}298{,}176$ vectors ($T_{ii} \in [1{,}929{,}216, 2{,}015{,}232]$, $T_{ij} = 0$).
7. `verify_wave2d_stdlib.py` (`0.9 s`): Exact-$\mathbb{Z}$ verification of Nebe's $\mathrm{Ne}_{64}$ Gram matrix directly from `ne64_gram.json` (Bareiss `64/64` Sylvester PD, $\det = 3^{32}$, exact symmetric even-$\mathbb{Z}$ $3G^{-1}$, $\operatorname{rank}_{\mathbb{F}_3} = 32$, top-left $32\times 32 / 3$ unimodular sublattice $\det = 1$, negative control), exact-$\mathbb{Z}$ Clifford involutory $S^2 = I_{64}$ certification of `BW64_k3_cliff_iso1` ($A_1=I\otimes Z, A_2=I\otimes X, A_3=Y\otimes Y$, minimal $\operatorname{tr}(S^4)=64$, $L\leftrightarrow R$ swap antisymmetry, vs. non-involutory `BW64_k4_bent`) and `BW_32` semi-bent swap isometries, plus zero-float receipt integrity audits of `receipts/fs_bu8c_receipt.json` (including live `blk4` parity) and `receipts/fs_5vd8_receipt.json`.

### 2. Full Deterministic + High-Precision Verification Suite (~107 s default; ~45–60 min with `--cert-heavy`)

Requires `mpmath`, `numpy`, `scipy`, and a C compiler (`cc`/`clang`):

```bash
python3 research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_all.py
python3 research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_all.py --cert-heavy
```

- Default mode runs `verify_stdlib.py`, `ordentlich_liu_benchmarks_50dps.py` (90 vs 120 dps saddle-point $G_{\mathrm{CS}}$ with 3-contour Cauchy cross-check $s \in \{4.5, s^*, 6.5\}$, Ordentlich Thm II.5/II.8, Liu Thm B across $n \in \{8,16,24,32,48,64,128\}$), `track1_exact_cross_pairs.py` (3-line zero-float 7-design proof, exact $\mathrm{RM}(2,6)\to\mathrm{RM}(3,6)$ split weight enumerator, and exact $(R_{32}, R_{48})$ cross-shell inner-product counts), `ne64_zero_mc_lb.py` (strict zero-slack 85-dps outward-rounded zero-MC bounds + sub-Poisson $E_1^{\mathrm{all}}(r_{B_{64}}) < 1$ certificates + negative controls for $\mathrm{Ne}_{64}$ and $N_{64}^{(2)}$), `test_oracle_parity.py` (all 8/8 zero-MITM raw-exhaustive C oracle & isometry parity tests for `cvp64_nondiag.c` and `cvp64_zador_escape2.c`), and `run_fs_bu8c.py --parity-only` (live `bw64_blk4_cvp.c` vs. `blk2` and `full_dense` oracle parity `<= 2.85e-14`).
- `--cert-heavy` additionally replays `bw128_zero_mc_lb.py` (100–215-dps two-sided outward-rounded brackets $[G_{\mathrm{DS,LB}}, G_{\mathrm{DS,UB}}]$ across $m = 3 \dots 9$, 115-dps $G(BW_{128}) \ge 0.060591902058$, and union ceilings for $m = 8, 9, 10$) and `bw64_2shell_85dps.py` (85-dps zero-slack LP-dual + 2-variable Boros–Prékopa $R_{32}+R_{48}$ bound $G(BW_{64}) \ge 0.062275734960$).
- `track1_ceiling_audit.py` (with helper `track1_2shell_triage.py`) reproduces the continuum second-moment saturation diagnostics (`0.062316`, `0.062337`, `0.062364`).

### 3. Exact-CVP Monte Carlo Engines & Archived Receipts

All exact-CVP Monte Carlo measurements (`0` fallbacks, independent zero-MITM Dijkstra / exhaustive / full-dense oracle parity `<= 2.85e-14`) have archived receipts in `receipts/` and source C/Python runners:
- `cvp64_zador_escape2.c`: 5-mode 100%-exact 64D C MITM CVP engine ($\Lambda_{BS64,D}$, $\Lambda_{30,D}$, $M(C_1)$, $L_D(C_0, C_1)$, Goethals $G(6)$).
- `cvp64_nondiag.c`, `bw32_blk2_cvp.c`, `bw64_blk4_cvp.c`, `test_oracle_parity.py`, `screen_part_a.py`, `train_ld_8k.py`, `certify_ld_24k.py`, `certify_bw64_10k.py`, `run_fs_bu8c.py`: Exact block-$2\times 2$ / block-$4\times 4$ Cholesky & full-dense $64\times 64$ spectral-envelope MITM non-diagonal $\mathrm{SL}_{64}(\mathbb{R})$ CVP engines + $N = 10\text{k}$ $BW_{64}$ hybrid-bent & dense-Haar certification + $N = 20\text{k}$ $BW_{32}$ semi-bent negative control + $N = 4\text{k}$ $BW_{64}$ Clifford involutory $S^2 = I$ strain (`BW64_k3_cliff_iso1`: `2.214x` vs. $k=2$, `-8.65\sigma`, `receipts/fs_bu8c_receipt.json`) + $N = 24\text{k}/32\text{k}$ $L_D$ gradient & local-convexity certification.
- `var_cvp64.c`, `ne64_gram.json`, `run_fs_5vd8.py`, `audit_ne64_slack.py`: 48-basis BKZ-44 shared-$R^2$ pruned SE variational CVP engine certifying the first-ever $\mathrm{Ne}_{64}$ NSM upper bound `0.062627 ± 0.000058` (`-18.86\sigma` vs. Ordentlich II.5, `-9.79\sigma` joint SE vs. $BW_{64}$, `+1.74\sigma` above $G_{\mathrm{Zador}}(64)$) with exact-CVP paired controls ($BW_{64}$ `99.7%` exact hits, $L_D$ `94.0%`), 80-dps Gram spot-checks, and $8\times$ deeper $N=60$ internal slack audit (`~0.062530 ± 0.000086`, `receipts/fs_5vd8_receipt.json`).
- `track2_general_diag_screen.py` & `track2_bw64_diag_strain.py`: Arbitrary-diagonal exact C MITM CVP solver + raw-$\mathrm{RM}(2,6)$ exhaustive C oracle + $N = 10{,}000$ paired certification of $S_{32}, S_{\mathrm{nonlin}}, S_{\mathrm{bent}}$.
- `receipts/*.json`: Canonical machine-readable receipts directly consumed by `../figures/generate_figures.py` and cited throughout `../main.tex`, including `fs_1jn9_track1_track2_summary.json` (which archives both $S_{32}$ Seed 1, Seed 2, and pooled $N = 20\text{k}$ results plus Track 1 continuum ceilings).

#### Archival Notes on Raw Pre-Erratum MC Receipts
- Three raw MC receipt files recorded before the Section 2.1 saddle-point erratum (`fs_pi3d_certify_50k.json`, `fs_qkr8_certify_20k.json`, `fs_yf0w_certify_50k.json`) retain the legacy metadata key `"G_CS_64": 0.062144126906...` alongside their untouched exact-CVP sample statistics (`G_mean`, `G_se`, `delta_vs_Zador`, `z_vs_Zador`). All benchmark comparisons in `main.tex`, `figures/generate_figures.py`, `benchmarks_50dps.json`, `bw128_zero_mc_lb_receipt.json`, and `bw64_2shell_85dps_receipt.json` use the exact 50-dps saddle-point value $G_{\mathrm{CS}}(64) = 0.062160593475759779\dots$.
- In the exploratory Wave-1 screen `fs_yf0w_screen_2k.json`, one preliminary Construction D candidate used an uncorrected XOR-vs-integer basis lift (`G_mean = 0.055595 < G(B_64)`) that was immediately diagnosed as non-lattice covolume double-counting and replaced by the HNF-certified genuine lattices in `fs_yf0w_wave3.json` and `fs_yf0w_certify_50k.json`.
