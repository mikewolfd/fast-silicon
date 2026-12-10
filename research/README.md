# Fast-Silicon Research

Self-contained manuscripts, formal proofs, zero-dependency verification artifacts, and Apple Silicon empirical receipts backing the quantization, Mixture-of-Experts (MoE), and long-context KV-cache techniques developed in [`fast-silicon`](https://github.com/mikewolfd/fast-silicon).

**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC · `Michael.deeb@tealwolf.consulting` · [GitHub](https://github.com/mikewolfd) · [LinkedIn](https://www.linkedin.com/in/michael-deeb))  
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (see each paper's *Acknowledgments and AI-Assistance Disclosure* section for full attribution and verification scope).  
**Cross-Paper & Production Synthesis:**
- [MATH_SYNTHESIS.md](MATH_SYNTHESIS.md) — Executive theorem-to-code ledger mapping Papers 1–8 and 12 mathematical pillars onto `fast-silicon` production kernels, hardware-verified `KILL` boundaries, `B > 8` batching traps, and open conjectures.
- [ARCHITECTURE_MATH.md](ARCHITECTURE_MATH.md) — Step-by-step equation-by-equation mathematical breakdown of all 6 core production architecture families (`fast-qwen4`, `fast-qwen3`, `fast-gemma4`, `fast-ocr`, Embeddings / `.vpack v3`, and `fast-decision-models`), with exact `file:line` citations, proofs, conditional scaling laws, and known breakpoints.
- [style-guide/](style-guide/README.md) — Empirical research style guide ([`STYLE_GUIDE.md`](style-guide/STYLE_GUIDE.md)), annotated exemplar dissections and Before→After rewrites ([`EXAMPLES.md`](style-guide/EXAMPLES.md)), and ready-to-compile Track A (Math/IT) & Track B (ML/Systems) LaTeX templates benchmarked against 51 top-cited OpenAlex/arXiv papers.

---

## Papers

| # | Title | Target Venues | Directory & Status |
| :-: | :--- | :--- | :--- |
| **1** | **Quantization Locks What Covering Breaks:** Local Crystallization of $E_8$ and Strict Lattice Optimality of $BW_{16}$ and $\Lambda_{24}$ | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`01-quantization-locks-what-covering-breaks/`](01-quantization-locks-what-covering-breaks/) — **Ready** (`main.pdf`, 26 pp., blind-verified `COMPLETE`, 14.5 s all-4-theorem + Prop. 4.1(c) `python3 -S` verifier, **zero-hypothesis full-$\mathbb{R}^8$ pure-kernel Lean 4.36 $E_8$ discharge** [`E8WeylReduction` + `E8UnconditionalCert`] + Comparator spec) |
| **2** | **Routers Cut Your Bits in Half:** Non-Regular 3 dB/bit Quantization and Forking-Token Calibration for Reasoning MoEs | *ICML / NeurIPS / ICLR* | [`02-routers-cut-your-bits-in-half/`](02-routers-cut-your-bits-in-half/) — **Ready** (`main.pdf`, 20 pp., blind-verified `COMPLETE`, 4 vector figures, Qwen4 + Qwen3.5 + true-BF16 Gemma-4) |
| **3** | **Keys Aren't Spheres:** Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention | *MLSys / ICML* | [`03-keys-arent-spheres/`](03-keys-arent-spheres/) — **Ready** (`main.pdf`, 24 pp., blind-verified `COMPLETE`, Theorems 1–5 including zero-trig $D=512$ partial-RoPE `Defl496-Q4-64B` & quantized-KV composition, `Hist11Exact` + M4 Pro + Base M5 + Llama-3.1-8B + Qwen3.5/Qwen4/Gemma-4) |
| **4** | **Where Optimal Lattices Break:** Exact $L^p$ Phase Transitions in $D_4$ and $E_8$, $BW_{16}$ Facet Isotropy, and Breaking Zador's Bound Beyond $BW_{32}$ | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`04-where-optimal-lattices-break/`](04-where-optimal-lattices-break/) — **Ready** (`main.pdf`, 34 pp., dual blind referee `COMPLETE`, ~10–19 s 7-check `python3 -S -B` zero-float core + `--cert80` 80-dps zero-MC Leech $(0, 59.0]$ & Case A $p\to\infty$, Gold-$x^3$ $L_5$ strict 527D local minimality `+17.60σ` & 32D $BW_{32}/L_5$ certificates) |
| **5** | **Crystallization Beyond $E_8$:** Unconditional Periodic Local Optimality of $BW_{16}$ and $\Lambda_{24}$ and the Complete All-$p$ $L^p$ Phase Diagram | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`05-crystallization-beyond-e8/`](05-crystallization-beyond-e8/) — **Ready** (`main.pdf`, 22 pp., blind referee `COMPLETE` [0 CRITICAL / 0 MAJOR / 0 MINOR], ~1.8 s `python3 -S -B` zero-float core / ~43 s full 50-dps + hardware `FE_UPWARD` C suite, unconditional 16D $BW_{16}$ + zero-MC 24D $\Lambda_{24}$ periodic crystallization, exact 23-deep-hole $\theta_6^{(\infty)}(\Lambda_{24}) > 1/12$, and $p_*(BW_{16}) = 81.50 \pm 0.15$) |
| **6** | **The Barnes–Wall Quantizer Tower Beyond Dimension 32:** All-$m$ Strain Rigidity, Zero-Monte-Carlo Bounds from the Norm Spectrum, Bent-Strain Escape, and the 64D Zador–Poisson Floor | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`06-barnes-wall-tower-and-64d-zador-wall/`](06-barnes-wall-tower-and-64d-zador-wall/) — **Ready** (`main.pdf`, 26 pp., dual blind referee `COMPLETE` + `FMP-4` Theorem 7, ~12–20 s 6/6 AST-audited `python3 -S -B` zero-float core / ~103 s full Tier-2 suite: all-$m$ $BW_{2^m}$ irreducibility, 192-bit $BW_{64}$ & 115-dps $BW_{128}$ bounds, Preparata $\mathbb{Z}_4$/BLW dichotomy, $BW_{64}$ `-19.29σ` local max + `BW_hybrid_sym` `-9.08σ` escape, $L_D$ 88k local convexity, 64D Zador–Poisson wall, and 85-dps sub-Poisson $\mathrm{Ne}_{64}$/$N_{64}^{(2)}$ bounds) |
| **7** | **Bit-Depth Beats Cardinality:** Spectral and Spherical Limits of Multi-Vector MaxSim Compression and Exact Pruning | *ICML / NeurIPS / SIGIR* | [`07-bit-depth-beats-cardinality/`](07-bit-depth-beats-cardinality/) — **Ready** (`main.pdf`, 21 pp., 3-cycle Adversarial Blind Referee `ACCEPT` [0 P0 / 0 P1 / 0 P2], 4 Okabe-Ito receipt-driven vector figures, ~0.2 s 8/8 zero-float `python3 -S -B` core / ~15–30 s SymPy + 50-dps + $10^6$-pair suite: Fact 0 + Thms. 1–11, 4 encoders × 58 cells [`.vpack v3 e8_2b` `-0.34..+0.16 pp` @ `7.1–7.9×` vs `p16` coresets `-8.5..-16.4 pp` & cone-normalized `MUVERA` `-16.4..-20.6 pp`], `37.07°` Shannon 1-bit deterministic wall, and 58-pair / 696-subprocess M4 Pro NEON `v3` + probabilistic `RaBitQ`/`SiftMax` ABBA [`2.76–5.35×` @ `emp R@10 = 1.000`]) |
| **8** | **Sinks Vanish, Detectors Still Fail:** Architectural Sink Dissociation, Pre-Registered Blind Falsification, and Zero-Cost Conformal Risk Control in Document OCR VLMs | *ICML / NeurIPS / CVPR* | [`08-gated-vlms-attention-hallucination/`](08-gated-vlms-attention-hallucination/) — **Ready** (`main.pdf`, 21 pp., 2-cycle Adversarial Blind Referee `ACCEPT` [0 P0 / 0 P1 / 0 blocking P2], 4 Okabe-Ito vector figures, `42/42` cited, timestamped two-commit Fit+Cal→Blind pre-registration firewall [`bab4ebb` → `3a677d6`] across 6 VLMs × `2,490` Base M5 zero-swap pages + `540` pilot pages: `6.18×` `a_pre` / `10.20×` same-vendor `LightOnOCR-2→3` / `4.23×` `top4_vis_sink` collapse, `0/6` raw attention detectors beat free `-mwm` [`0.705–0.892` ALL], `47/48` `mwm+attn` non-significant, `73.1%–88.6%` non-ink `HC>2` taxonomy, `CORD-v2` `+5.9..+12.0 pp` Simpson inflation, zero-float Theorem 1 & 2 verifiers, and `Split-CRC` vs. `0/19,008` sound `SCRC` safe-abstention) |

---

## One-Command Replay (Paper 1 — All 4 Theorems, Zero Dependencies, Zero Floats)

Verify **all four theorems** ($E_8$ symbolic identities + all $46{,}809$ 128-bit outward-rounded interval $8\times 8$ matrices, Universal Multi-Shell Curvature identity, $\Lambda_{24}$ $2^{24}$ coset exhaustion + 256-bit Bonferroni cap integral, and $BW_{16}$ 65,760-facet Voronoi classification + exact irreducibility of $\operatorname{Aut}(BW_{16})$, $\operatorname{Stab}(v_8)$, and $\operatorname{Stab}(v_{12})$ + negative controls) in under 15 seconds (`14.51 s` in archived 12-core receipt) with site-packages disabled:

```bash
python3 -S research/01-quantization-locks-what-covering-breaks/artifact/verify_all_stdlib.py
```

Verify the Lean 4.36 + Mathlib structural formalization, frozen Comparator specification, affine-Weyl alcove reduction (`E8WeylReduction`), and zero-hypothesis full-$\mathbb{R}^8$ pure-kernel 180-leaf $E_8$ discharge (`5.21 GiB` peak RSS, zero `native_decide`, zero `sorry`, zero external hypotheses; requires `elan`/`lake`):

```bash
cd research/01-quantization-locks-what-covering-breaks/artifact && lake build E8LocalOptimality E8LocalOptimalitySpec E8WeylReduction E8UnconditionalCert
```

## One-Command Replay (Paper 4 — $L^p$ Phase Transitions, $BW_{16}$ Isotropy, $BW_{32}$ / $L_5$ 527D Minimality, Leech Case A)

Verify all **7 zero-dependency, zero-float core checks** ($E_8$ 91 rational moments & $c_{140} > 0 > c_{142}$, $BW_{16}$ $S_{v_{12}}$ isotropy & exact prime-11 parity, $\operatorname{Aut}(BW_{32})$ irreducibility, $L_5$ Gold-$x^3$ $\mathbb{F}_{32}$-trace index-32 group, exact $|\operatorname{Aut}(L_5)| = 10{,}158{,}080$ + $\operatorname{Sym}^2_0 = \mathcal{D}_0(31) \oplus \mathcal{O}(496)$, and Leech $\Lambda_{24}$ 23-Niemeier Case A $p \to \infty$ + pure-$\mathbb{Q}$ $U_{12}/U_{16}$ branching) in ~10–19 seconds:

```bash
python3 -S -B research/04-where-optimal-lattices-break/artifact/verify_stdlib.py
```

Run the full deterministic + high-precision suite (adding SymPy Universal $L^p$ Theorem, 50-dps $A_2$, 45-digit $p_*(E_8)$, 50-dps zero-MC Leech $\Lambda_{24}$, and exact 32×32 SymPy HNF $\det(B_5) = 2^{43}$), or pass `--cert50` / `--cert80` to replay the full 50-dps and 80-dps zero-MC certificates (Leech $G \in [0.065653, 0.066187]$ and $\kappa_p > 0$ on $(0, 59.0]$, $G(BW_{32}) \ge 0.064854$, exact zero-truncation 32D upper bounds, and the 32D Charlier–Poisson barrier):

```bash
python3 research/04-where-optimal-lattices-break/artifact/verify_all.py
python3 research/04-where-optimal-lattices-break/artifact/verify_all.py --cert80
```

## One-Command Replay (Paper 5 — 16D $BW_{16}$ & 24D $\Lambda_{24}$ Periodic Crystallization + Complete All-$p$ $L^p$ Phase Diagram)

Verify the zero-dependency, zero-float Class A core (2-generator $\mathrm{Co}_2/\mathrm{Co}_3$ strict isotropy of all $16{,}969{,}680$ Leech facets, exact 23-deep-hole ADE Lie identity & Smith–Minkowski–Siegel mass theorem with zero residual, exact $\theta_6^{(\infty)}(\Lambda_{24}) > 1/12$, and exact rational audits of all $BW_{16}$ Farkas / $17{,}765$-leaf and $\Lambda_{24}$ $39{,}608$-check zero-MC receipts) in ~1 second:

```bash
python3 -S -B research/05-crystallization-beyond-e8/artifact/verify_stdlib.py
```

Run the full deterministic + 50-digit Class B + hardware directed-rounding C suite (compiling both `bw16_cert_iv.c` and `chol_fe_upward.c` + `chol_fe_kernel.c` with `-frounding-math -fno-fast-math -ffp-contract=off`, verifying `0` FMA instructions on both libraries and bit-for-bit NEON parity across $n \in \{2, 13, 24\}$, plus live 50-dps proofs of the full punctured $BW_{16}$ ball $(0, 47/100]$, Leech 11-design ball+annulus $r_1 = 1.15$, $\mathrm{Co}_3$ Dawson–Sankoff bounds $\theta_6 < 12/125, \eta_6 < 43/1000$, and extended Leech $L^p$ positivity on $(0, 44.0]$) in under 1 minute:

```bash
python3 research/05-crystallization-beyond-e8/artifact/verify_all.py
```

## One-Command Replay (Paper 6 — All-$m$ Barnes–Wall Tower, 64D Zador–Poisson Wall, & Non-Diagonal / $\mathrm{Ne}_{64}$ Bounds)

Verify all **6 AST-audited zero-dependency, zero-float Class A modules** ($BW_{64}$ hardened 192-bit zero-MC & Preparata $\mathbb{Z}_4$/BLW dichotomy, all-$m$ $\operatorname{Aut}(BW_{2^m})$ irreducibility up to $m=7$ / dim 8,255, Barnes–Sloane / $L_D$ / Goethals algebraic duality, $\Delta_6$ Schur-rigidity, $M_{32}^+(\Gamma_0(2))$ theta series, and $\Gamma_0(3)$/$\Gamma_0(2)$ modular rings + $L_D$ Schur asymmetry & exhaustive $R_{24}^{\mathrm{lvl0}}$ inertia) in ~12–20 seconds:

```bash
python3 -S -B research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_stdlib.py
```

Run the full Tier-2 verification suite (adding 50-dps Ordentlich–Liu benchmarks, exact $(R_{32}, R_{48})$ cross-shell pair counts, strict 85-dps outward-rounded zero-MC bounds & sub-Poisson all-shell intensity proofs for $\mathrm{Ne}_{64}$ and $N_{64}^{(2)}$, and 8/8 zero-MITM raw-exhaustive C CVP oracle parity tests) in under 2 minutes:

```bash
python3 research/06-barnes-wall-tower-and-64d-zador-wall/artifact/verify_all.py
```

## One-Command Replay (Paper 7 — Multi-Vector MaxSim Spectral & Spherical Limits)

Verify all **8 AST-audited zero-dependency, zero-float Class A proofs** (Fact 0 support-function equivalence, $S^4$/$S^1$ cross-polytope & $16\times 16$ Hadamard SVD Spectral–Popoviciu lower bounds, snapped-vertex zero-overshoot radial parity, 75-digit Shannon 1-bit angular floor $\phi_{1\mathrm{b}} = 37.0714\ldots^\circ$, and $Q=4$ survival $0.6^{1/4}$) in ~0.2 seconds:

```bash
python3 -S -B research/07-bit-depth-beats-cardinality/artifact/verify_stdlib.py
```

Run the Tier-2 SymPy, 50-dps `mpmath.iv`, $10^6$-pair zero-false-prune, and synthetic 555-cluster radial-parity verifier (zero external data needed; pass `--e2-dir <path>` to include FISTA-1000) plus strict LaTeX/BibTeX/leak lint:

```bash
python3 research/07-bit-depth-beats-cardinality/artifact/verify_all.py --no-write
python3 research/07-bit-depth-beats-cardinality/lint_latex.py --strict research/07-bit-depth-beats-cardinality/main.tex research/07-bit-depth-beats-cardinality/references.bib
```

## One-Command Replay (Paper 8 — Gated OCR VLMs, Pre-Registered Blind Falsification & Zero-Cost Conformal Control)

Verify the AST-audited zero-dependency, zero-float Class A core (Theorem 1 rational + 60-digit Decimal TV gating-sink envelope, Theorem 2 exact rational Split-CRC, `SCRC-I-DKW`, and exact DeLong parity) without touching disk:

```bash
python3 -S -B research/08-gated-vlms-attention-hallucination/artifact/verify_stdlib.py --check
```

Replay the Tier-2 Monte Carlo verifier (`15,000` TV + `2,000` i.i.d. gated trials), the full 6-VLM `2,490`-page Fit+Cal pre-registration freeze & single-shot Blind evaluation (`strict_hash=True`, `n_boot=10,000`, `0` mismatches against Commit A `bab4ebb` & Commit B `3a677d6`), pipeline self-tests, and strict LaTeX/BibTeX/leak lint:

```bash
python3 research/08-gated-vlms-attention-hallucination/artifact/verify_all.py --check
python3 research/08-gated-vlms-attention-hallucination/artifact/run_wave2b_bundle.py --check
python3 research/08-gated-vlms-attention-hallucination/artifact/test_wave2b_pipeline_cpu.py
python3 research/08-gated-vlms-attention-hallucination/lint_latex.py --strict --tex research/08-gated-vlms-attention-hallucination/main.tex --bib research/08-gated-vlms-attention-hallucination/references.bib
```
