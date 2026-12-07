# Paper #3 Scope & Verification Contract (`fs-2kox` / `fs-4ihr` + v3 MLSys Polish)

**Title:** *Keys Aren't Spheres: Deflating Cones and RoPE Carriers into Exact 32-Byte 1-Bit KV Attention*  
**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC; `Michael.deeb@tealwolf.consulting`; `github.com/mikewolfd`; `linkedin.com/in/michael-deeb`)  
**Canonical Repository:** `https://github.com/mikewolfd/fast-silicon/tree/main/research/03-keys-arent-spheres`  
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (geometric analysis, proof drafting, adversarial refereeing, Metal kernel engineering, benchmark scripting; human author directed and independently verified all results)  
**Target Venues:** MLSys / ICML (2-column `10pt`: **10-page main body** + References + Appendices A–C, **19 pages total**)  
**Package Directory:** `research/03-keys-arent-spheres/`  
**Merge & Build Status:** `MERGED_V3_COMPACT` (`lint_latex.py --require-merged`: `0 errors, 0 warnings`, `40/40` verified citations; `pdflatex + bibtex`: `BUILD_EXIT=0`, `19 pages`, `0` LaTeX/BibTeX/hyperref warnings, `0` overfull `\hbox`/`\vbox`es; all 12 tables, 3 real checkpoints across both normalization regimes, `Hist11Exact`, query-weighted $e_0^\star$, single-launch QSA Indexer + Jensen-debiased `ReLU`, 4D zero-copy block gather, 64-pair full-RoPE `Llama-3.1` `spectral_split`, and both honest negative boundaries integrated)

---

## 1. Core Thesis & Verified Contributions

1. **Theorem 1 & Corollary 1.1 (Multiplicative-Cone Blow-Up, Causal Rank-1 Deflation, & Query-Weighted $e_0^\star$, §2):** Exact axial energy inflation $1 + \kappa^2(1-\bar{r}^2/\E[r^2])$ (`3.349×` theory vs. `3.371×` empirical) under additive centering alone. Peeling $a_j = \langle k_j - \mu, e_0\rangle$ into signed `FP8 E4M3FN` alongside fused exact-Haar $R_{\mathrm{eff}} = R_{d-1}P_{e_0^\perp}$ inside exact `32.0 B/key` (`ulong4`) achieves strictly $\kappa$- and $r$-invariant SNR. Choosing causal prefill minimizer $e_0^\star = \arg\min J(e)$ wins `8/8` real streams at zero extra bytes/ops (`-5.24%..-11.58%` MSE vs. $\hat{\mu}$, `-4.79%..-31.38%` vs. $\mathrm{PC1}_K$), eliminating standalone `Defl240`'s earlier `QK-Norm` deficit vs. `RaBitQ248` and pushing composed `Carrier+Defl` ($e_0^\star$) to `30.93×` lower MSE than Raw GW on `Llama-3.1-8B` and `13.40×` on `Qwen4` Indexer.
2. **Theorems 2 & 3 (Sign-Rank vs. Random-Geometry Margin Capacity & $\Sigma^{-1}$ Cross-Plane Whitening, §3):** Self-contained proofs that Forster's bound is vacuous ($\le 1.001$) for sparse top-$k$ and Gale's moment curve collapses below `FP64` at `128K`, isolating the $k^\star \approx (D_{\mathrm{feat}}-1)/(z^2+1)$ cliff alongside Lean-verified biased 1-bit contraction (`-13.0% / -31.7%`) and recurrent memory–sample separation. Derives exact $\rho = -0.347405$ and closed-form $O(d)$ $\Sigma^{-1}$ (`+25.5 pp` at `k=20` in Q4, `99.8%` at `k=16` vs. `0.0%` FP32).
3. **Register-Fused Apple Silicon Metal Architecture (`Apple9` M4 Pro & `Apple10` Base M5 Measured, §4–§5):**
   - **Argpartition-Free `Hist11Exact` + Prefill-Mean GQA:** Eliminates `mx.argpartition` with `+0%` Stage-1 overhead and `100.0%` 64-tok clustered-needle recall (vs. Tile8's `12.5%` collapse), pushing `128K` `D=256` E2E to **`4.54×` (M4 Pro, `303.1 us`)** and **`15.67×` (Base M5, `358.9 us`; `Hist11Direct` `16.16×`)**, and live `32K` `Qwen3.5-4B` decode to **`+30.1%` (`65.62 tok/s`, M4 Pro)** and **`+26.2%` (`33.92 tok/s`, Base M5)** at `+0.0 MiB` swap.
   - **Inline 32-Pair & 64-Pair Full-RoPE Carrier ALU:** Eliminates `33.55–67.11 MB/layer` of `rope_cs` reads (`<= 1.72e-5` FP64-trig parity, `0.0` drift across rolling eviction and prefix branching), with 64-pair `Llama-3.1` `spectral_split` hitting **`8.12×` vs. BF16 (`2.37×` vs. unfused)** at `128K` on Base M5.
   - **Single-Launch `32 B/block` QSA Indexer + Jensen-Debiased `ReLU` + 4D Zero-Copy Gather:** Register-only heteroscedastic Jensen debiasing ($\beta=0.25$, `1` FMA, `0` extra bytes, `1.01–1.05×` empirical $\sigma$ match) lifts live `Composed` Indexer retention `89.7% -> 100.0%` (`+10.34 pp`). Single-launch indexing reaches `7.42×` (`RB2-1L`) / `5.86×` (`Comp-1L`) cold `128K` DRAM, and pairing with 4D zero-copy block gather (`+8.8%` standalone at `16K`) hits **`+6.4%..+12.8%`** live `16K–32K` `Qwen4-35B` QSA decode speedup at `100.0%` retention.
4. **Honest Negative Boundaries (§6 & Appendix C.3):**
   - **Live `ZenMargin` Adaptive $k$ (`KILL`):** Refuted on 32-case live `Llama-3.1-8B` (`50.0%` vs. `51.56%` static `k=256`, `0.952×` speed) because literal `MQAR` queries have sharper top-64 margins (`3.459`) than indirect `NoLiMa` queries (`3.034`).
   - **L2-Normalized Dense Embeddings (`KILL`):** Stage-0 screen across `pplx-embed-v2-1024d` and `EmbeddingGemma-2-512d` on 4 retrieval corpora shows strictly isotropic post-centering cones (`0.17%–0.90%`).

---

## 2. Package Hygiene

- **46 clean scripts & JSON receipts** in `artifact/exp_real_kv/` + **17 core CPU/Metal scripts & receipts** in `artifact/` (zero `.npz` dumps, zero `__pycache__`, zero hardcoded scratch paths across all `.tex`, `.bib`, `.md`, `.py`, and `.json` files).
- **Zero-warning LaTeX:** `python3 lint_latex.py main.tex --require-merged` passes with `0 errors, 0 warnings` (`40/40` cited keys); `pdflatex + bibtex` produces a clean 19-page 2-column PDF with zero tables stranded after the Appendix.
