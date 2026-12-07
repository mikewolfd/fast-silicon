# Fast-Silicon Research

Self-contained manuscripts, formal proofs, zero-dependency verification artifacts, and Apple Silicon empirical receipts backing the quantization, Mixture-of-Experts (MoE), and long-context KV-cache techniques developed in [`fast-silicon`](https://github.com/mikewolfd/fast-silicon).

**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC · `Michael.deeb@tealwolf.consulting` · [GitHub](https://github.com/mikewolfd) · [LinkedIn](https://www.linkedin.com/in/michael-deeb))  
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (see each paper's *Acknowledgments and AI-Assistance Disclosure* section for full attribution and verification scope).

---

## Papers

| # | Title | Target Venues | Directory & Status |
| :-: | :--- | :--- | :--- |
| **1** | **Quantization Locks What Covering Breaks:** Local Crystallization of $E_8$ and Strict Lattice Optimality of $BW_{16}$ and $\Lambda_{24}$ | *IEEE Trans. Info. Theory* / *Discrete & Computational Geometry* | [`01-quantization-locks-what-covering-breaks/`](01-quantization-locks-what-covering-breaks/) — **Ready** (`main.pdf`, 25 pp., blind-verified `COMPLETE`, 6.8 s all-4-theorem `python3 -S` verifier, Lean 4.36 + Comparator spec) |
| **2** | **Routers Cut Your Bits in Half:** Non-Regular 3 dB/bit Quantization and Forking-Token Calibration for Reasoning MoEs | *ICML / NeurIPS / ICLR* | [`02-routers-cut-your-bits-in-half/`](02-routers-cut-your-bits-in-half/) — **Ready** (`main.pdf`, 20 pp., blind-verified `COMPLETE`, 4 vector figures, Qwen4 + Qwen3.5 + true-BF16 Gemma-4) |
| **3** | **Keys Aren't Spheres:** Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention | *MLSys / ICML* | [`03-keys-arent-spheres/`](03-keys-arent-spheres/) — **Ready** (`main.pdf`, 19 pp. [10-p. main body], blind-verified `COMPLETE`, `Hist11Exact` + M4 Pro + Base M5 + Llama-3.1-8B + Qwen3.5/Qwen4) |

---

## One-Command Replay (Paper 1 — All 4 Theorems, Zero Dependencies, Zero Floats)

Verify **all four theorems** ($E_8$ symbolic identities + all $46{,}809$ 128-bit outward-rounded interval $8\times 8$ matrices, Universal Multi-Shell Curvature identity, $\Lambda_{24}$ $2^{24}$ coset exhaustion + 256-bit Bonferroni cap integral, and $BW_{16}$ 65,760-facet Voronoi classification + exact irreducibility + negative controls) in under 7 seconds with site-packages disabled:

```bash
python3 -S research/01-quantization-locks-what-covering-breaks/artifact/verify_all_stdlib.py
```

Verify the Lean 4.36 + Mathlib structural formalization and frozen Comparator specification (requires `elan`/`lake`):

```bash
cd research/01-quantization-locks-what-covering-breaks/artifact && lake build E8LocalOptimality E8LocalOptimalitySpec
```
