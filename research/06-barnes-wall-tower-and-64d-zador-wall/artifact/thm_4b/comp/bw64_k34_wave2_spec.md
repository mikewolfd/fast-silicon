# Wave-2 $N \ge 100{,}000$ Readiness Specification: `BW_64` $k=3$ Clifford Block-4x4 Strain (`BW64_k3_cliff_iso1`)

**Audited Source:** `scratch/dp_wave1_screens/run_fs_bu8c.py`, `bw64_blk4_cvp.c`, `fs_bu8c_receipt.json`  
**Audit Receipt:** `comp/bu8c_audit_receipt.json` (`comp/audit_bu8c_and_wave2_spec.py`)  
**Status:** **READY FOR WAVE-2 PROMOTION** (`100%` exact algebraic, unimodular, isometry, membership, and overflow-safety checks passed).

---

## 1. Independent Algebraic & Exactness Audit Summary

1. **Exact Clifford $\mathrm{Cl}_{3,0}$ Involutory Generator (`BW64_k3_cliff_iso1`):**
   - Three pairwise anti-commuting real symmetric $4 \times 4$ matrices $A_1 = I_2 \otimes Z$, $A_2 = I_2 \otimes X$, $A_3 = Y \otimes Y$ satisfy $A_i A_j + A_j A_i = 2 \delta_{ij} I_4$ and $\mathrm{tr}(A_i) = 0$ identically.
   - Each of the 16 blocks $S_q = \frac{1}{\sqrt{3}}(c_1(q) A_1 + c_2(q) A_2 + c_3(q) A_3)$ ($c_i(q) \in \{\pm 1\}$) satisfies:
     - $S_q^2 = I_4$ identically (verified numerically: $\max_q \|S_q^2 - I_4\|_\infty = 2.22 \times 10^{-16}$),
     - $\mathrm{tr}(S_q) = 0$ identically ($\mathrm{tr}(S) = 0.00 \times 10^0$),
     - Exact spectrum $\{-1, -1, +1, +1\}$ on every $4 \times 4$ block,
     - $\|S\|_F^2 = 64.0$ and global-minimum quartic invariant $\mathrm{tr}(S^4) = 64.0$.
2. **Exact Unimodularity $\det(e^{\varepsilon S}) = 1$ (Zero `scipy` Needed!):**
   - Because $S_q^2 = I_4$, the matrix exponential has the **exact closed form**:
     $$A_q(\varepsilon) = e^{\varepsilon S_q} = \cosh(\varepsilon) I_4 + \sinh(\varepsilon) S_q, \qquad M_q(\varepsilon) = e^{2\varepsilon S_q} = \cosh(2\varepsilon) I_4 + \sinh(2\varepsilon) S_q,$$
     with eigenvalues $\{e^{-\varepsilon}, e^{-\varepsilon}, e^{+\varepsilon}, e^{+\varepsilon}\}$ whose product is $1$ identically for every $\varepsilon \in \mathbb{R}$.
   - Verified across $\varepsilon \in \{0.20, 0.24, 0.28, 0.32, 0.36\}$:
     - $\max_q |\sum \lambda(S_q)| < 10^{-14}$,
     - $\max_q |\det A_q - 1| < 10^{-14}$ and $\max_q |\det M_q - 1| < 10^{-14}$,
     - $|\log \det M(\varepsilon)| < 10^{-13}$,
     - Closed-form $\cosh/\sinh$ vs symmetric eigendecomposition error $< 10^{-14}$.
3. **Exact $L \leftrightarrow R$ Swap Antisymmetry & CVP Isometry:**
   - Because $c_1, c_2, c_3$ all XOR with bit $q_3 = \lfloor q/8 \rfloor$, $S_{q+8} = -S_q$ identically ($\max |S_L + S_R| = 0.0$).
   - Swapping coordinates $[0..31] \leftrightarrow [32..63]$ ($x \mapsto x \oplus 32$) is an exact automorphism of $\Lambda_6 = BW_{64}$, proving $G(A(+\varepsilon)\Lambda_6) = G(A(-\varepsilon)\Lambda_6)$ identically and making the antithetic estimator $\frac{1}{2}(G(+\varepsilon) + G(-\varepsilon))$ 100% unbiased.
   - Verified directly on exact C CVP (`libbw64_blk4_cvp.so`, $N=10$): max $|d^2(+\varepsilon, x) - d^2(-\varepsilon, \mathrm{swap}(x))| = 2.49 \times 10^{-14}$ at $\varepsilon=0.28$ and $2.84 \times 10^{-14}$ at $\varepsilon=0.36$.
4. **Zamir–Feder Whiteness Matrix Audit:**
   - $W = \frac{64}{\mathbb{E}\|e\|^2} \mathbb{E}[e e^T]$ for $e = A(\varepsilon)(x - v)$ satisfies $\mathrm{tr}(W) = 64.0000000000$ and $W = W^T$.
   - Note on finite-$N$ conditioning: on $N=1{,}000$, Wishart sampling noise dominates the raw 64x64 covariance ($\mathrm{cond}(W) \approx 2.6\text{--}2.7$; antithetic-symmetrized $W_{\mathrm{sym}}$ drops to $\approx 1.98\text{--}2.03$), matching the Marchenko–Pastur scaling from $N=4{,}000$ ($\mathrm{cond}(W) \approx 1.61$ in `fs_bu8c_receipt.json`). At Wave-2 $N=100{,}000$, Wishart noise drops to $\pm 0.05$, cleanly isolating any residual physical anisotropy.

---

## 2. Independent Single-Core $N=1{,}000$ Headroom Probe ($\varepsilon \in \{0.28, 0.32, 0.36\}$)

Fresh independent seed `2026120988`, single CPU core (`OMP/OPENBLAS/VECLIB=1`), exact `bw64_blk4_cvp.c` MITM solver, 100% lattice membership (`in_lambda6`) verified, **0 overflows (`rc == 0` at every $\varepsilon$ up to `0.36`)**:

- **Baseline $BW_{64}$ ($N=1{,}000$):** `G = 0.0631721 +- 0.0000872` (`4.63 s/1k`).
- **Paired $k=2$ Ref (`BW64_k2_hybrid_sym`, $\varepsilon=0.20$):** `dG = -0.0001385 +- 0.0000665` (`-2.08σ`, `7.07 s/1k`).

| $\varepsilon$ | `dG_antith` vs $BW_{64}$ (`z`) | Ratio vs $k=2$ | H2H vs $k=2$ (`z`) | Anchored $G$ (50k ref) | Nodes/pt (antith) | `sec / 1k` (1-core) | Proj. $N=100\text{k}$ (1 / 2 cores) |
|---:|---|---:|---|---:|---:|---:|---:|
| `0.28` | `-0.0003528 +- 0.0000820` (`-4.30σ`) | `2.547x` | `-0.0002143` (`-3.05σ`) | `0.0628518` | `5.27M` | `25.98 s` | `43.3m / 21.7m` |
| `0.32` | `-0.0003705 +- 0.0000877` (`-4.22σ`) | `2.675x` | `-0.0002320` (`-3.14σ`) | `0.0628341` | `14.27M` | `68.53 s` | `114.2m / 57.1m` |
| `0.36` | **`-0.0003918 +- 0.0000915`** (`-4.28σ`) | **`2.829x`** | **`-0.0002533` (`-3.33σ`)** | **`0.0628127`** | `43.08M` | `256.20 s` | `427.0m / 213.5m` |

### Key Findings from Headroom Probe
1. **Deepening Continues Past $\varepsilon=0.28$:** The drop deepens monotonically from `-0.0003528` ($\varepsilon=0.28$) to `-0.0003705` ($\varepsilon=0.32$) and **`-0.0003918`** ($\varepsilon=0.36$, eliminating **57.7%** of $BW_{64}$'s `+0.0006786` excess above $G_{\mathrm{Zador}}(64) = 0.0625260$!), with zero `MAX_QUAD_OPTS = 2048` overflows (`rc == 0` on all 2,000 $+$/$-$ exact CVP solves at $\varepsilon=0.36$).
2. **Still Strictly Above $G_{\mathrm{Zador}}(64)$:** Even at $\varepsilon=0.36$, the anchored NSM `0.062813 +- 0.000092` remains `+0.000287` above $G_{\mathrm{Zador}}(64)$, confirming that $k=3$ Clifford strain dramatically deepens $BW_{64}$'s local escape well (`2.5x–2.8x` deeper than $k=2$) without alone crossing the 64D Zador wall.
3. **Exact MITM Cost Scaling:** MITM nodes grow ~`2.7x` per `+0.04` step in $\varepsilon$ (`5.3M -> 14.3M -> 43.1M` nodes/pt).

---

## 3. Frozen Wave-2 $N = 100{,}000$ Execution Spec

1. **Primary Certification Point ($\varepsilon = 0.28$ and $\varepsilon = 0.32$, $N = 100{,}000$ paired CRN + antithetic):**
   - Expected SE on `dG_antith` at $N=100{,}000$: $\pm 0.0000082$ (`0.28`) to $\pm 0.0000088$ (`0.32`) — resolving `dG` at **$> 42\sigma$** and resolving $\varepsilon=0.32$ vs $\varepsilon=0.28$ cleanly!
   - Expected wall-time on 2 cores (`<= 2` CPU cores guardrail, 0 GPU):
     - Undeformed $BW_{64}$ baseline ($N=100\text{k}$, `libcvp64_nondiag.so` warm-start seed): `~3.9 min` (2 cores).
     - `BW64_k3_cliff_iso1` at $\varepsilon=0.28$: `~21.7 min` (2 cores, within `<= 2` CPU cores guardrail).
     - `BW64_k3_cliff_iso1` at $\varepsilon=0.32$: `~57.1 min` (2 cores, within `<= 2` CPU cores guardrail).
   - Optional secondary deep-tail check: $N = 20{,}000$ at $\varepsilon = 0.36$ (`~42.7 min` on 2 cores, SE `~0.000020`, checking turnover/optimum of $\varepsilon$).
2. **Safety & Reproducibility Guardrails for Wave-2:**
   - Use exact closed-form `cosh(2*eps)*I + sinh(2*eps)*S_q` (removes `scipy.linalg.expm` dependency completely!).
   - Increase `MAX_QUAD_OPTS` from `2048` to `4096` in a Wave-2 copy of `bw64_blk4_cvp.c` for extra headroom if probing $\varepsilon \ge 0.36$ at $N=100\text{k}$ (adds only ~1.2 MiB per worker — total `< 10 MiB` RAM!).
   - Checkpoint every `10,000` samples to `.npz` with exact `in_lambda6` membership checks and `sysctl vm.swapusage` logging; verify `rc == 0` strictly on every chunk.
   - Compute both raw $W(+\varepsilon)$ and antithetic-symmetrized $W_{\mathrm{sym}}$ Zamir–Feder whiteness spectra at $N=100\text{k}$.
