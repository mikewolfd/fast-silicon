# Fast-Silicon Research

Self-contained manuscripts, formal proofs, zero-dependency verification artifacts, and Apple Silicon empirical receipts backing the quantization, Mixture-of-Experts (MoE), and long-context KV-cache techniques developed in [`fast-silicon`](https://github.com/mikewolfd/fast-silicon).

**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC · `Michael.deeb@tealwolf.consulting` · [GitHub](https://github.com/mikewolfd) · [LinkedIn](https://www.linkedin.com/in/michael-deeb))  
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (see each paper's *Acknowledgments and AI-Assistance Disclosure* section for full attribution and verification scope).

---

## Papers

| # | Title | Target Venues | Directory & Status |
| :-: | :--- | :--- | :--- |
| **1** | **Quantization Locks What Covering Breaks:** Local Crystallization of $E_8$ and Strict Lattice Optimality of $BW_{16}$ and $\Lambda_{24}$ | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`01-quantization-locks-what-covering-breaks/`](01-quantization-locks-what-covering-breaks/) — **Ready** (`main.pdf`, 26 pp., blind-verified `COMPLETE`, 14.5 s all-4-theorem + Prop. 4.1(c) `python3 -S` verifier, **unconditional pure-kernel Lean 4.36 180-leaf $E_8$ discharge** + Comparator spec) |
| **2** | **Routers Cut Your Bits in Half:** Non-Regular 3 dB/bit Quantization and Forking-Token Calibration for Reasoning MoEs | *ICML / NeurIPS / ICLR* | [`02-routers-cut-your-bits-in-half/`](02-routers-cut-your-bits-in-half/) — **Ready** (`main.pdf`, 20 pp., blind-verified `COMPLETE`, 4 vector figures, Qwen4 + Qwen3.5 + true-BF16 Gemma-4) |
| **3** | **Keys Aren't Spheres:** Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention | *MLSys / ICML* | [`03-keys-arent-spheres/`](03-keys-arent-spheres/) — **Ready** (`main.pdf`, 19 pp. [10-p. main body], blind-verified `COMPLETE`, `Hist11Exact` + M4 Pro + Base M5 + Llama-3.1-8B + Qwen3.5/Qwen4) |
| **4** | **Where Optimal Lattices Break:** Exact $L^p$ Phase Transitions in $D_4$ and $E_8$, $BW_{16}$ Facet Isotropy, and Breaking Zador's Bound Beyond $BW_{32}$ | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`04-where-optimal-lattices-break/`](04-where-optimal-lattices-break/) — **Ready** (`main.pdf`, 25 pp., dual blind referee `COMPLETE`, ~2.8 s `python3 -S` zero-float core / ~1 min full suite + `--cert50` 50-dps zero-MC Leech $(0, 41.5]$ & 32D $BW_{32}/L_5$ certificates) |

---

## One-Command Replay (Paper 1 — All 4 Theorems, Zero Dependencies, Zero Floats)

Verify **all four theorems** ($E_8$ symbolic identities + all $46{,}809$ 128-bit outward-rounded interval $8\times 8$ matrices, Universal Multi-Shell Curvature identity, $\Lambda_{24}$ $2^{24}$ coset exhaustion + 256-bit Bonferroni cap integral, and $BW_{16}$ 65,760-facet Voronoi classification + exact irreducibility of $\operatorname{Aut}(BW_{16})$, $\operatorname{Stab}(v_8)$, and $\operatorname{Stab}(v_{12})$ + negative controls) in under 15 seconds (`14.51 s` in archived 12-core receipt) with site-packages disabled:

```bash
python3 -S research/01-quantization-locks-what-covering-breaks/artifact/verify_all_stdlib.py
```

Verify the Lean 4.36 + Mathlib structural formalization, frozen Comparator specification, and full unconditional pure-kernel 180-leaf $E_8$ discharge (`~6.7 min`, `5.23 GiB` RAM, zero `native_decide`, zero `sorry`; requires `elan`/`lake`):

```bash
cd research/01-quantization-locks-what-covering-breaks/artifact && lake build E8LocalOptimality E8LocalOptimalitySpec E8UnconditionalCert
```

## One-Command Replay (Paper 4 — $L^p$ Phase Transitions, $BW_{16}$ Isotropy, $BW_{32}$ / $L_5$ Algebra)

Verify the zero-dependency, zero-float core ($E_8$ 91 rational moments & $c_{140} > 0 > c_{142}$, $BW_{16}$ $S_{v_{12}}$ isotropy & exact prime-11 parity, $\operatorname{Aut}(BW_{32})$ irreducibility, $L_5$ $\mathbb{F}_{32}$-trace index-32 group) in ~2 seconds:

```bash
python3 -S research/04-where-optimal-lattices-break/artifact/verify_stdlib.py
```

Run the full deterministic + high-precision suite (adding SymPy Universal $L^p$ Theorem, 50-dps $A_2$, 45-digit $p_*(E_8)$, 50-dps zero-MC Leech $\Lambda_{24}$ over $p \in (0, 34.0]$, and exact 32×32 SymPy HNF $\det(B_5) = 2^{43}$ + $U B_5$ cross-check) in ~30–60 seconds, or pass `--cert50` to also replay the full Tier-2B 50-dps zero-MC certificates (Leech $G \in [0.065652, 0.066484]$ and $\kappa_p > 0$ on $(0, 41.5]$, $G(BW_{32}) \ge 0.064854$, exact zero-truncation 32D upper bounds, and the 32D Charlier–Poisson barrier; `--quick` runs a ~20 s smoke pass):

```bash
python3 research/04-where-optimal-lattices-break/artifact/verify_all.py
python3 research/04-where-optimal-lattices-break/artifact/verify_all.py --cert50
```
