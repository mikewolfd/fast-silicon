# Paper #2 Scope & Verification Contract (`fs-kobg` + `fs-w3ie` + `fs-2994` + Reviewer-2 Hardening)

**Title:** *Routers Cut Your Bits in Half: Non-Regular 3 dB/bit Quantization and Forking-Token Calibration for Reasoning MoEs*  
**Author:** Michael Deeb (TealWolf Consulting LLC, Washington, DC; `Michael.deeb@tealwolf.consulting`; `github.com/mikewolfd`; `linkedin.com/in/michael-deeb`)  
**Repository:** `https://github.com/mikewolfd/fast-silicon/tree/main/research/02-routers-cut-your-bits-in-half`  
**AI Research Assistance:** Gemini Neon xHigh and Fable 5.2 Max (conjecture exploration, proof drafting, adversarial refereeing, Metal kernel prototyping, evaluation scripting; human author directed and independently verified all results)  
**Target Venues:** ICML / NeurIPS / ICLR (2-column, 9.5-page main body + References + Appendices A–C + 4 vector `PGFPlots` figures)  
**Package Directory:** `research/02-routers-cut-your-bits-in-half/`

---

## 1. Core Thesis & Verified Contributions

Smooth $C^2$ second-order PTQ theory breaks on modern LLMs and sparse MoEs for two independent structural reasons: (i) RMSNorm singularities sit $12\times$ inside realistic 3-bit parameter balls ($\|\Delta W_{\text{adv}}\|_F = 1.655 \ll 20.59$), rendering uniform-ball remainders vacuous at $\ge 10^{13}$ nats, and (ii) discrete Top-$k$ MoE routing degrades smooth $6\text{ dB/bit}$ ($2^{-2R}$) decay into a non-regular $3\text{ dB/bit}$ ($\Theta(2^{-R})$) law.

We resolve both failures mathematically and validate every prediction—alongside honest negative results and plain-English real-world outcomes—across **three distinct production architectures** (`Qwen4-35B-A3B` 40L/256E MoE, `Qwen3.5-4B` 32L hybrid dense, and **true unquantized `BF16` Google `Gemma-4-E2B`** 35L/262K vocab with 20 KV-shared double-wide layers):

1. **Theorem 1 (Singularity-Free Functional Rate-Distortion & Fisher–Rao Chord Bound):** Composes Sason & Verdú (IEEE TIT 2016, Thm. 9) with Fisher–Rao geodesic chord energy $E_F$ and logit oscillation $\omega$, collapsing 3-bit PreNorm vacuity from $\ge 10^{13}$ nats to $2.09\times$ exact KL, verifying $5/5$ bit rates on `Qwen3.5-4B` (248K vocab), and verifying via **exact analytical `mx.jvp`** from **true `BF16` `Gemma-4-E2B`** (262K vocab) to **$1.24\times$ at 6 bits** (`exp_bf16_gemma4_awq_gptq/gemma4_bf16_results.json`), paired with Hilbert Efron–Stein additivity, closed-form/discrete KKT allocation, and PreNorm pullback theory.
2. **Theorem 2 (Tight Two-Sided $\Theta(2^{-R})$ MoE Router-Flip Scaling Law):** Matching Paley–Zygmund lower and layer-cake upper bounds plus exact limit constant $C_{\text{asymp}}$, explaining `Qwen4-35B-A3B` $6.09$ vs. $3.18\text{ dB/bit}$ slopes, the universal 1-ULP `BF16` tie cliff ($29.65\%$ exact ties), and $0.062\times$ sub-additive joint-flip saturation.
3. **Theorem 3 (Forking-Token CoT Inflation Phase Transition & Fast Calibrators):** Exact backtracking cliff $q_{\text{crit}} = 1 - (2p_{\text{detect}})^{-1}$, operationalized into a $6\text{--}12\text{ s}$ unbiased $O(V)$ `FP32`-hook Forking-Token Hutchinson KKT calibrator and storage-constrained Per-Expert Zipf KKT.
4. **End-to-End Real-Checkpoint Validation, Orthogonality, & Zero-Sync Metal Kernels:**
   - **`Qwen4-35B-A3B` (`exp_track2_qwen_calib/`, `exp_w3ie_per_expert_metal/`, `exp_qwen4_n50_eval/`):** Zero-sync offline-permuted mixed-bit Metal v2 `gather_qmm` ($0.993\times$ $B{=}1$ and $0.768\times$ $B{=}8$ Zipf vs. MLX `Q3`, `FP32` parity $\le 10^{-7}$) decodes `oQ3.2e` (`16.57 GiB`) at `62.51 tok/s` clean-ABBA (`+0.0 MiB` swap) and `62.80 tok/s` 4-arm mirror (faster than both `oQ3e` and `oQ4e`; Run 1 had `+121.2 MiB` transient OS swap, Run 2 `62.60 tok/s` at `+0.0 MiB`), cuts $\text{KL}_{\text{free}}$ $2.73\times$, and scores **`74.0%` (`37/50`)** on balanced `MATH-500`. Our custom fused **`moe_route_b1_fp32`** Metal kernel (`64/64 = 100%` exact Top-8 parity) keeps `oQ3.2e + Fused FP32r` (`16.61 GiB` in-place FP32 weights; `16.65 GiB` in the monkey-patched prototype) at **`60.06 tok/s`** zero-swap 4-arm mirror decode (`21.55 GiB` peak, `+0.0 MiB` swap — within `1.0%` of `oQ4e` `60.64 tok/s` and `1.4%` of `oQ3e` `60.91 tok/s`, cutting the router gap vs. `BF16r` to `-4.4%` from `-10.9%` in our 10-prompt MATH-500 wall-time sweep), eliminating $100\%$ of exact ties, cutting KL $2.94\times$ (matched router), lifting 45-prompt verbatim match to `66.7%`, and hitting **`74.0%` (`37/50`) with `0/50` truncations** on balanced `MATH-500`. Transparently documents hybrid `T=256` prefill (`613 tok/s`, `1.248x`) and the cold-expert domain trade-off on $N{=}6$ `NoLiMa 8K` (`Kiasma -> Helsinki`, `Witbank -> South Africa` under math-only calibration vs. $100\%$ `MQAR 8K`).
   - **`Qwen3.5-4B` (`exp_2994_math500/`, `exp_bf16_gemma4_awq_gptq/`):** `12.28s` standalone Hutchinson KKT (`1.630x` KL win) matches 4-bit `MATH-500` CoT Pass@1 (`84%` vs. `74%`, $N{=}50$, `max_tokens=2048`, `87.3%` first divergences at $H \ge 0.3$).
   - **True-`BF16` Google `Gemma-4-E2B` + AWQ/GPTQ Orthogonality (`exp_bf16_gemma4_awq_gptq/`):** `6.19s` Hutchinson KKT achieves **`Spearman = +0.9583`** (`10/12` exact oracle knapsack layers) by automatically finding Gemma-4's `L5–14` KV-sharing bottleneck. Composes multiplicatively with RTN, AWQ, and bit-exact GPTQ (`0.00` repack err), with gains **widening** on top of GPTQ (`1.85x` on Gemma-4 GPTQ, `1.65x` on Qwen3.5 GPTQ; **`2.68x–3.62x`** total KL reduction vs. RTN U3).
   - **Honest Negative Results (§5.5):** Falsifies blind symmetric U-shape heuristics across all 3 architectures, unreliable weight kurtosis/variance proxies, and late-layer logit-Fisher eigenbasis shaping (`0.531x–0.559x` worse than White 3-bit).

---

## 2. Verification Receipts & Package Hygiene

- **4 Publication Vector Figures (`figures/generate_figures.py`):** `fig1_moe_flip_and_depth`, `fig2_zipf_metal_pareto`, `fig3_qwen35_math500_cot`, `fig4_bf16_awq_qwen4_n50` (each with `.tex`, `.svg`, and visually inspected `2200px` `.png` preview).
- **Zero Lint Errors:** `lint_latex.py` validates `main.tex`, `references.bib` (49/49 cited keys, normalized capitalization), and all 4 `\input{figures/fig*.tex}` files with **0 errors and 0 warnings**.
- **Repository Hygiene:** Self-contained package under `research/02-routers-cut-your-bits-in-half/` (all raw JSON receipts in `exp_track2_qwen_calib/`, `exp_w3ie_per_expert_metal/`, `exp_2994_math500/`, `exp_bf16_gemma4_awq_gptq/`, and `exp_qwen4_n50_eval/`; zero edits to `packages/*` or `~/.cache/huggingface/hub`).
