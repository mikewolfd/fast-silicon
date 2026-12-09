# Mathematical Foundations of `fast-silicon` Production Architectures

> **Scope & Epistemic Contract (Refreshed 2026-12-08):** This document provides the complete step-by-step mathematical anatomy of all six core production architecture families in `packages/` — companion to the executive theorem, dead-end, and open-conjecture ledger in [MATH_SYNTHESIS.md](MATH_SYNTHESIS.md) and manuscript index in [README.md](README.md). Covers all six research papers (`01`–`06`), 12 shared mathematical pillars, and verified production seams through `2026-12-08`.
>
> **Core Scope:** All six production architecture families in `packages/` — **`fast-qwen4`**, **`fast-qwen3`**, **`fast-gemma4`**, **`fast-ocr`**, the **Embedding & `.vpack v3` Vector Retrieval Stack** (`fast-bge-small`, `fast-embeddinggemma-2`, `fast-pplx`, `fast-shared`), and **`fast-decision-models`**. Every computational step is grounded in verified source seams and tagged under strict `/frontier-math-prover` epistemic discipline so proved theorems, conditional scaling laws, and open mathematical breakpoints are never conflated.

### Epistemic Tagging Legend

- **`[EXACT / PROVED THEOREM]`** — Exact algebraic identity, proved inequality, or formally/deterministically certified theorem (including theorems proved in [research/README.md](README.md) and Papers #1–#6: [01/main.tex](01-quantization-locks-what-covering-breaks/main.tex), [02/main.tex](02-routers-cut-your-bits-in-half/main.tex), [03/main.tex](03-keys-arent-spheres/main.tex), [04/main.tex](04-where-optimal-lattices-break/main.tex), [05/main.tex](05-crystallization-beyond-e8/main.tex), [06/main.tex](06-barnes-wall-tower-and-64d-zador-wall/main.tex)).
- **`[CONDITIONAL / SCALING LAW]`** — Mathematical guarantee or rate-distortion scaling law holding only under explicitly stated distributional, spectral, or structural hypotheses (e.g., Zipf expert skew, rotational incoherence, sub-Gaussianity, calibrated exchangeability, or rank/SNR regimes).
- **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** — Exact regime where the mathematical assumption provably breaks, a counterexample or negative control is known, or the underlying theorem remains an open mathematical problem.

---

## Unified Mathematical Pillars Cross-Reference Table

Twelve shared mathematical pillars in `packages/fast-shared/` and `research/01..06/` recur across the six production families (see [MATH_SYNTHESIS.md](MATH_SYNTHESIS.md) for the compact executive summary and dead-end registry). The table below maps each pillar's core theorem and exact breakpoint to every architecture that instantiates it.

| Mathematical Pillar | Core Formula / Theorem | Epistemic Status | `fast-qwen4` | `fast-qwen3` | `fast-gemma4` | `fast-ocr` | Embeddings & `.vpack v3` | `fast-decision-models` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Optimal Lattices ($E_8$, $BW_{16}$, $\Lambda_{24}$, $L_5$, $L_5^{(x^5)}$, $BW_{2^m}$)** | Zero-hyp Lean 4.36 $E_8$; Paper #5 $BW_{16}$/$\Lambda_{24}$ periodic cryst.; Paper #4 $L_5$ strict 527D min (`+17.60σ`, $G=0.065315 < G_{\mathrm{Zador}}$) + $L_5^{(x^5)}$ twin (`-48.50σ`); Paper #6 64D Zador–Poisson wall | `[EXACT / PROVED THEOREM]` ($E_8, BW_{16}, \Lambda_{24}, L_5$ aut, $BW_{2^m}$) + `[OPEN CONJECTURE / KNOWN BREAKPOINT]` ($\Lambda_{24}$ `(59, P_0)`, 64D $\mathrm{Ne}_{64}$) | `l5_io` / `e8` loaders | `_l5_loader.py` (`0.324s` load) | `LD14-V` MLP ETL (`fs-wgna`) | — | `e8_2b`, `l5_r4` default + `m4w` dual-grid ([e8_lattice.py](../packages/fast-shared/src/fast_shared/e8_lattice.py#L43-L66), [l5_lattice.py](../packages/fast-shared/src/fast_shared/l5_lattice.py#L56-L69), [l5_io.py](../packages/fast-shared/src/fast_shared/l5_io.py#L60-L562)) | — |
| **2. FWHT / RHT Orthogonal Incoherence** | $H_m = \tfrac{1}{\sqrt{m}} H_2^{\otimes \log_2 m}$, $H_m^\top H_m = I_m$; spreads $\ell_\infty$ outlier spikes by $O(\sqrt{\log m / m})$ | `[EXACT / PROVED THEOREM]` (orthogonality) + `[CONDITIONAL / SCALING LAW]` (sub-Gaussian incoherence) | `Q8`/`Q4-QuaRot` KV + pre-gate inverse FWHT-64 ([kv_quant.py](../packages/fast-shared/src/fast_shared/kv_quant.py#L50-L246)) | `Q8`/`Q4-QuaRot` KV + pre-gate inverse FWHT-64 ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L1695-L1708)) | Post-norm block-128/512 Hadamard W8A8 ANE FFN ([ane_ffn.py](../packages/fast-shared/src/fast_shared/ane_ffn.py#L172-L230)) | Inherits Qwen3.5 ViT/LLM paths | 2-pass `fwht128x2` before `gw1b`/`pq4d`/`e8`/`l5` ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L226-L273)) | — |
| **3. GPTQ / LDLQ Schur–Woodbury & QEP** | $(H+\lambda I)^{-1} = \lambda^{-1}I - \lambda^{-2}A^\top(I+\lambda^{-1}AA^\top)^{-1}A$; $W_{\mathrm{opt}} = W_0 - \alpha W_0(\Delta X^\top \hat{X})(\hat{H}+\lambda I)^{-1}$ | `[EXACT / PROVED THEOREM]` (Woodbury/Schur identities) + `[CONDITIONAL / SCALING LAW]` (local quadratic layerwise Taylor) | Offline quantization pipelines | Offline quantization pipelines | MixQuant Sequential Cross-Layer QEP GPTQ ([gptq_mlx_packer.py](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L261-L550)) | — | — | — |
| **4. Berger Reverse Water-Filling, KKT & 3 dB/bit Router Law** | Fisher–Rao chord bound + $c_H(\omega)$; Top-$k$ router flip rate $\Theta(2^{-R})$ ($3\,\text{dB/bit}$) vs. smooth $6\,\text{dB/bit}$; Zipf-KKT bit allocation | `[EXACT / PROVED THEOREM]` (Paper #2 Thm. 1–3) + `[CONDITIONAL / SCALING LAW]` (Zipf routing & calibration coverage) | `oQ3.25e` Zipf-KKT, `DuoRate`/`RTAQ`, BF16/FP32 router ([mixed_bit_calibrator.py](../packages/fast-shared/src/fast_shared/mixed_bit_calibrator.py#L180-L294)) | BF16/FP32 router & precision guards | 26B-A4B `Gemma4Router` FP32 guard + 3-tier PLE ranking ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L722-L731), [packager.py](../packages/fast-gemma4/src/fast_gemma4/packager.py#L1006-L1183)) | — | — | — |
| **5. Goemans–Williamson, RaBitQ, Cone Deflation & Jensen Envelopes** | $\cos(\pi h/D)$; $a_j = \langle k_j-\mu, e_0\rangle$ + Haar $R_{d-1}P_{e_0^\perp}$; $\max(\hat{s}-\beta\hat{\sigma},0)$ removes Jensen ReLU bias | `[EXACT / PROVED THEOREM]` (Paper #3 Thm. 1–3, Sabin–Gray) + `[CONDITIONAL / SCALING LAW]` (non-isotropic key cone) | 32B QSA Indexer `rb2_112_32b` & `composed_jensen_32b` ([qsa_indexer_32b.py](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L43-L294)) | 32B `SketchKVCache` (`Defl240-Q4-32B`, [kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L188-L282), [#L1485-L1610](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1485-L1610)) | — | — | `gw1b_fwht` + 4-bit RaBitQ query planes ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1839-L1964)) | — |
| **6. Online FlashAttention Log-Sum-Exp Monoid** | $(m_1, \ell_1, o_1) \oplus (m_2, \ell_2, o_2)$ associative rescaling for exact Softmax & single-pass entropy | `[EXACT / PROVED THEOREM]` (associative commutative monoid in $\mathbb{R}$) | 4D sparse SDPA + fused tiled LM-head online LSE ([_head.py](../packages/fast-qwen4/src/fast_qwen4/_head.py#L199-L343)) | 4D Split-K FlashDecoding ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L454-L526)) | SWA + Global Flash SDPA ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L2500-L2555)) | ViT windowed/packed SDPA + OCR token logprob margins | — | Packed-512 block-diagonal ModernBERT SDPA ([laya_hetero.py](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L21-L107)) |
| **7. Rank-1 Householder / Delta State Tracking** | $S_t = g_t S_{t-1} + \beta_t (v_t - g_t S_{t-1}k_t)k_t^\top = g_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$ | `[EXACT / PROVED THEOREM]` (algebraic recurrence + UT/WY chunking) + `[OPEN CONJECTURE / KNOWN BREAKPOINT]` ($O(1)$ recall wall) | 3:1 GDN layers + `int8_ef4` error-feedback ([model.py](../packages/fast-qwen4/src/fast_qwen4/model.py#L398-L793), [gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L282-L775)) | 3:1 GDN layers + zero-GEMM snapshot rollback ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L433-L466), [#L1363-L1537](../packages/fast-qwen3/src/fast_qwen3/model.py#L1363-L1537)) | — | Qwen3.5 GDN decoder layers | `fast-pplx` 12L hybrid Qwen3.5 GDN ([gpu.py](../packages/fast-pplx/src/fast_pplx/gpu.py#L1-L16)) | `Kev-0.8B`/`4B` GDN indirect-owner multi-branch kernel ([kev_mlx.py](../packages/fast-decision-models/src/fast_decision_models/kev_mlx.py#L50-L138)) |
| **8. Exact Lossless Speculative Rejection Sampling & Conformal Sets** | Accept draft $x$ w.p. $\min(1, p(x)/q(x))$; resample from $\operatorname{norm}(\max(0, p-q))$; split-conformal $\lceil(n+1)(1-\alpha)\rceil$ | `[EXACT / PROVED THEOREM]` (Leviathan/Chen total-variation identity; Vovk finite-sample exchangeability) | Lightning MTP + atomic rollback + constrained DFS ([mtp.py](../packages/fast-qwen4/src/fast_qwen4/mtp.py#L56-L450)) | MTP speculative verification + `MtpCircuitBreaker` ([mtp_drafter.py](../packages/fast-qwen3/src/fast_qwen3/mtp_drafter.py#L40-L398)) | PLD N-gram + MTP `DraftScan` ([speculative.py](../packages/fast-gemma4/src/fast_gemma4/speculative.py#L33-L162), [mtp_drafter.py](../packages/fast-gemma4/src/fast_gemma4/mtp_drafter.py#L96-L200)) | Structural-motif loop breaker ([ovis_engine.py](../packages/fast-ocr/src/fast_ocr/ovis_engine.py#L1595-L1695)) | — | Split-conformal `CROQ` + Clopper–Pearson UCB ([croq.py](../packages/fast-shared/src/fast_shared/croq.py#L27-L113), [calibration.py](../packages/fast-decision-models/src/fast_decision_models/calibration.py#L466-L520)) |
| **9. Order-Preserving IEEE-754 Bijection & Scale-Exact FP16 Arithmetic** | $\phi(b) = (b \mathbin{\&} \mathrm{0x8000}) \mathbin{?} \mathord{\sim}b : (b \mid \mathrm{0x8000})$; exact $2^{-k}$ residual scaling & $2^{-14}$ FTZ floor | `[EXACT / PROVED THEOREM]` (order isomorphism on finite IEEE-754; exact exponent-only FP16 scaling) | — | `Hist11Exact` zero-sort Top-$k$ selection ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1960-L2343)) | Power-of-2 FP16 residual scaling ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L356-L380)) | — | — | ModernBERT $2^{-k}$ residual scaling + $2^{-14}$ ANE FTZ guard ([builder.py](../packages/fast-decision-models/src/fast_decision_models/builder.py#L40-L110)) |
| **10. Bit-Sliced Trellis Coding, Scale Sign-Bit Companding & Weighted CVP** | 4-tap $\mathbb{F}_2$ `XOR-Trellis` (`0.56` bit-ops/w, 0 IMUL/FWHT); FP16 bit-15 `WC1_C` polarity ($C(1.75,+0.15625) = -C(1.75,-0.15625)$); diag-$H_{ii}$ CVP + `ESG_d`; $L_\infty$ Minkowski gauge `L5-R5`; zero-`tg_x` `NAXTile` | `[EXACT / PROVED THEOREM]` + `[OPEN CONJECTURE / KNOWN BREAKPOINT]` (`fs-72pm` fused NAX LUT `0.775×` → decoupled BF16 prefill) | `xor_trellis_metal.py`, `weighted_cvp.py`, `e8_lattice.py`, `l5_metal.py` | Same (`117–120 GB/s`, `RES32 75.61 mnats`, `-44%..-68%` KL) | Same (`E2M1` 6/6 layers) | — | `vpack_compressed.py` `m4w` dual-grid ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L817-L1165)) | — |
| **11. Online Conformal Control, `BatchGCP`/`BatchMVP` & `PROUD` Subspace** | Smooth LAC $-\ln p$; saturating-$\tan$ Conformal PID + DtACI + FS-CRC; Hunter–Lange MM `BatchGCP`/`BatchMVP`; FP64 `PROUD` ($P^\top(C+\rho I)P=I$) + `0.15` RMS clamp | `[EXACT / PROVED THEOREM]` (FS-CRC, Table S24 isometry) + `[CONDITIONAL / SCALING LAW]` (`B>8` `pid_t0 >= max(40, 2*B)`) | — | — | `train_lora.py` `PROUD`/nullspace CLI ([subspace_adapter.py](../packages/fast-shared/src/fast_shared/subspace_adapter.py#L59-L525)) | — | — | `croq.py` + `fewshot_router.py` ([croq.py](../packages/fast-shared/src/fast_shared/croq.py#L530-L2385)) |
| **12. Lossless Thin-QR `Q_512`, `TMM+CC` Fusion & `B>8` Shared-Prefix KV/GDN** | FP64 thin-QR $W_{\mathrm{proj}} = Q_{512} R_{512}$ (`2.38e-7`); `TMM+CC` `(None, 0.0)`; Hydragen 2-pass `fused_quantized_sdpa_shared_prefix` + `Sink8+Hot32`; V-only `k_eq_v` online 25% RoPE; `B>=8` `int8_ef4` auto fix (`+21 dB`) | `[EXACT / PROVED THEOREM]` + `[OPEN CONJECTURE / KNOWN BREAKPOINT]` (`B>8` ragged accept / `Q>=17` FP16 LUT drift / serial `l5_r4` scans) | Multi-slot batched `RB2-112` ([qsa_indexer_32b.py](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L804-L1925)), `M<=256` MoE QMV | Split-K GQA + `Sink4/8+Hot32` + Hydragen ([_kv_decode_metal.py](../packages/fast-shared/src/fast_shared/_kv_decode_metal.py#L188-L389)), `int8_ef4` `B>=8` auto | V-only `k_eq_v` ([kernels.py](../packages/fast-gemma4/src/fast_gemma4/kernels.py#L2301-L2711)), `SketchKVCacheD512`, `PrefixTree` | `0 ms` `min_window_margin < 2.5` ([pipeline.py](../packages/fast-ocr/src/fast_ocr/pipeline.py#L98-L118)) | `_qr_subspace.py`, `hybrid_retrieval.py`, hardened `.vpack v3` | `decontaminate.py` |

---

## Section 1: `fast-qwen4` — Hybrid GDN + Sparse Attention + Multi-Stream HC + Zipf-KKT MoE

`fast-qwen4` implements a 40-layer, $H = 2048$ hybrid MoE vision-language model (`Qwen4Config`, [model.py](../packages/fast-qwen4/src/fast_qwen4/model.py#L103-L177)) combining a 3:1 schedule of **Gated DeltaNet (GDN)** recurrent layers and **Qwen Sparse Attention (QSA)** layers, $C = 4$ residual **Hyper-Connection** streams, a **CPU-ahead Q4 Per-Layer Embedding (PLE)** table at layer 2, an offline-permuted **mixed-bit Q4/Q3 MoE** ($E = 256$, top-$k = 8$), a 27-layer ViT with 3D M-RoPE, and **Lightning Multi-Token Prediction (MTP)**.

```mermaid
flowchart TD
    IN["Tokens + Optional ViT Image Patches (27L ViT + 3D M-RoPE)"] --> EMB["Token Embed + Replicate to C=4 Residual Streams"]
    EMB --> PLE["Layer 2: CPU-Ahead Q4 PLE (16-Head SplitMix64 + Signed-Sqrt Gate + Dilated Conv)"]
    PLE --> HC1["Hyper-Connection Read Mixing (C=4 Streams -> H=2048)"]
    HC1 --> MIX{"Layer Type (3:1 Schedule)"}
    MIX -->|"3 of 4 Layers"| GDN["Gated DeltaNet (Rank-1 Householder Update + int8_ef4 State)"]
    MIX -->|"1 of 4 Layers"| QSA["QSA Sparse Attention (32B Indexer + 4D Gather + QuaRot FWHT-64 -> InvFWHT -> Sigmoid Gate)"]
    GDN --> HC2["Hyper-Connection Write Injection (Branch Gate 2*sigmoid)"]
    QSA --> HC2
    HC2 --> MOE["Offline-Permuted Mixed-Bit MoE (BF16/FP32 Router -> [0..n_hot) Q4 and [n_hot..E) Q3 + Shared FFN)"]
    MOE --> HEAD["Tiled 64-Row LM Head + Single-Pass Online LSE/Entropy"]
    HEAD --> MTP["Lightning MTP (4-Stream Fusion + Atomic Rollback + Motif Loop Breaker)"]
```

### 1.1 Input & CPU-Ahead `Q4` Per-Layer Embeddings (`ple.py`)

1. **What the step does:** Before Layer 2 executes on the GPU, the CPU hashes every token's causal bigram/unigram context (`context_len = 2`, `heads_per_ngram = 8` $\Rightarrow$ 16 parallel hash heads) into a prime-sized embedding table using 64-bit SplitMix64 mixing, looks up rows from a 4-way set-associative Zipfian `Q4_g32` cache (80 B/row), dequantizes them, projects them into keys and values, gates them against the layer hidden state with a signed-square-root attention gate, and sums a causal dilated depthwise convolution (`kernel_size = 4`, `dilation = 3`).
   - Code seams: `NGramHasher` ([ple.py](../packages/fast-qwen4/src/fast_qwen4/ple.py#L97-L169)), EOS boundary isolation `_shift_right_ignore_eos` ([ple.py](../packages/fast-qwen4/src/fast_qwen4/ple.py#L72-L86)), `ZipfianPackedPLECache` ([ple.py](../packages/fast-qwen4/src/fast_qwen4/ple.py#L232-L372)), `_dequant_rows` ([ple.py](../packages/fast-qwen4/src/fast_qwen4/ple.py#L196-L201)), and `Qwen4PLELayer` ([ple.py](../packages/fast-qwen4/src/fast_qwen4/ple.py#L1210-L1390)).
2. **Exact math / formula:** For each n-gram span $(x_t, x_{t-1}, \dots, x_{t-n+1})$ masked across EOS boundaries and head $j \in \{0,\dots,7\}$ with odd 64-bit multipliers $m_{n,j,r}$ and distinct prime modulus $P_{n,j} \ge 10^7$:
   $$
   h_{n,j}(t) = \left(\bigoplus_{r=0}^{n-1} \bigl((x_{t-r} \cdot m_{n,j,r}) \bmod 2^{64}\bigr)\right) \bmod P_{n,j}.
   $$
   Concatenated quantized lookups $e_t \in \mathbb{R}^{d_{\mathrm{ple}}}$ are projected to $k_t = W_K e_t$, $v_t = W_V e_t$, normalized with zero-centered RMSNorm $\hat{q}_t = \operatorname{RMSNorm}_{1+w}(h_t)$, $\hat{k}_t = \operatorname{RMSNorm}_{1+w}(k_t)$, and gated via:
   $$
   s_t = \frac{\langle \hat{k}_t, \hat{q}_t \rangle}{\sqrt{H}}, \qquad g_t = \operatorname{sign}(s_t)\sqrt{\max(|s_t|, 10^{-6})}, \qquad y_t = g_t v_t + \operatorname{Conv1D}_{k=4, d=3}\bigl(\operatorname{SiLU}(g_t v_t)\bigr).
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Odd-multiplier bijection on $\mathbb{Z}/2^{64}\mathbb{Z}$ + prime modular folding:** Since $\gcd(m_{n,j,r}, 2^{64}) = 1$, $x \mapsto m_{n,j,r} x \bmod 2^{64}$ is a group automorphism (bijection) of $\mathbb{Z}/2^{64}\mathbb{Z}$, and reducing modulo pairwise distinct primes $P_{n,j}$ eliminates periodic stride collisions across the 16 independent heads (Chinese Remainder Theorem independence across co-prime moduli).
   - **`[CONDITIONAL / SCALING LAW]`** **Zipfian cache hit law + compressive variance stabilization:** Natural-language n-gram frequencies follow a Zipf–Mandelbrot law $f(r) \propto (r + b)^{-s}$ ($s \approx 1$), so a fixed-budget 4-way set-associative cache (`ZipfianPackedPLECache`) captures the heavy head in DRAM while streaming only rare tail rows from mmap. The signed-sqrt nonlinearity $s \mapsto \operatorname{sign}(s)\sqrt{|s|}$ compresses outlier cosine dot products quadratically while preserving sign parity and non-zero gradient away from $|s| < 10^{-6}$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Associative PLE high-rank floor & hash-collision floor:** A single lookup table with $N_{\mathrm{rows}} = P_{n,j}$ rows and fixed per-token width cannot be factorized into a low-rank MLP without losing $O(N_{\mathrm{rows}})$ factual capacity (see Section 3.2's high-rank PLE floor). Moreover, `Q4_g32` (80 B/row) imposes an irreducible uniform quantization noise floor $\sigma_q^2 \approx \Delta^2 / 12$ on rare factual n-grams, and the non-smooth kink of $\sqrt{|s|}$ near $s = 0$ (clamped at $10^{-6}$) makes gradient/perturbation sensitivity large if upstream RMSNorm scaling drifts.

### 1.2 Multi-Stream Hyper-Connections (`hc.py`)

1. **What the step does:** Instead of a single residual stream $h \in \mathbb{R}^H$, `fast-qwen4` maintains $C = 4$ parallel residual streams $H_{\mathrm{st}} \in \mathbb{R}^{C \times H}$ (total width $CH = 8192$). Each sub-block reads a dynamic convex-like weighted mixture of the 4 streams, computes the layer transform $f(\cdot)$ in $\mathbb{R}^H$, and writes back into all 4 streams with a learned low-rank stream-mixing matrix and branch injection gates.
   - Code seams: Zero-centered `Qwen4RMSNorm` $(1 + w)$ ([hc.py](../packages/fast-qwen4/src/fast_qwen4/hc.py#L13-L45)), `_hc_read` ([hc.py](../packages/fast-qwen4/src/fast_qwen4/hc.py#L48-L51)), `hc_write` ([hc.py](../packages/fast-qwen4/src/fast_qwen4/hc.py#L164-L168)), and `Qwen4GatedResidual` ([hc.py](../packages/fast-qwen4/src/fast_qwen4/hc.py#L171-L250)).
2. **Exact math / formula:** Let $\hat{H}_{\mathrm{st}} = \operatorname{RMSNorm}_{1+w}(H_{\mathrm{st}}) \in \mathbb{R}^{C \times H}$ normalized over the concatenated $CH = 8192$ coordinates. With bottleneck rank $r = 256$ (`hc_lowrank`), the residual update computes:
   $$
   x_{\mathrm{in}} = \frac{1}{C} \sum_{s=1}^{C} \sigma(u_s) \odot \hat{h}_s, \qquad z = W_{\mathrm{up}}\,\operatorname{SiLU}\!\left(\frac{1}{C} W_{\mathrm{down}} \operatorname{vec}(\hat{H}_{\mathrm{st}})\right),
   $$
   $$
   H_{\mathrm{st}}^{(l+1)} = H_{\mathrm{st}}^{(l)} + \operatorname{reshape}(z, [C, H]) + \bigl(2\sigma(W_{\mathrm{inj}} \hat{H}_{\mathrm{st}} / C)\bigr) \odot f(x_{\mathrm{in}}).
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Identity-preserving residual Jacobian at initialization:** Because $2\sigma(0) = 1$ and zero-centered RMSNorm satisfies $1 + w = 1$ at $w = 0$, the multi-stream block reduces at initialization to an exact sum of identity transport plus unit-gain branch injection, avoiding depthwise vanishing gradients across $L = 40$ layers. Factorizing the $CH \times CH$ stream-mixing operator through bottleneck $r = 256$ cuts parameters from $O(C^2 H^2)$ to $O(2 C H r)$ (`16×` compression at $CH = 8192, r = 256$).
   - **`[CONDITIONAL / SCALING LAW]`** **Expanded effective residual bandwidth:** Maintaining $C = 4$ coupled streams increases the rank of cross-layer signal transport without scaling the quadratic attention/MoE hidden width $H$, letting early syntactic/PLE features bypass later MoE overwrites.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Unbounded spectral norm vs. Manifold-Constrained Hyper-Connections (mHC):** Unlike **mHC** (which projects the $C \times C$ stream-mixing matrix onto the **Birkhoff polytope** $\mathcal{B}_C$ of doubly stochastic matrices via Sinkhorn–Knopp so every matrix has spectral norm $\|\mathcal{H}_{\mathrm{res}}\|_2 \le 1$ by the Birkhoff–von Neumann theorem), `Qwen4GatedResidual` uses unconstrained low-rank additive updates plus branch gates $2\sigma(\cdot) \in (0, 2)$. Because the product of unconstrained stream-mixing Jacobians across 40 layers lacks a spectral-norm $\le 1$ invariant, activations can amplify exponentially across depth if quantized weights perturb the cancellation between $H_{\mathrm{st}}$ and $z$, requiring strict BF16/FP32 precision on `hc_norm` and `W_down`/`W_up` (`hc.py#L171-L250`).

### 1.3 Hybrid Sequence Mixers: Gated DeltaNet (GDN) + `int8_ef4` State Quantization

1. **What the step does:** Three out of every four layers (`hk = 16`, `hv = 32`, `dk = dv = 128`) run a linear-time **Gated DeltaNet** recurrent associative memory: a short causal depthwise convolution (`k = 4`) + SiLU, exact L2 QK normalization (`bf16_exact = True`), learned exponential decay $g_t$ and learning rate $\beta_t$, and a rank-1 delta-rule matrix-state update compressed in memory using `int8_ef4` (block-32 symmetric INT8 plus a 4-bit decaying error-feedback nibble, keeping Layer 0 in FP32).
   - Code seams: `Qwen4GatedDeltaNet` ([model.py](../packages/fast-qwen4/src/fast_qwen4/model.py#L398-L793)), `compute_gdn_gates` ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L88-L104)), `normalize_gdn_qk` ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L108-L123)), `RMSNormGated` ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L42-L74)), `int8_ef4` state quantization ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L282-L342), [#L477-L518](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L477-L518)), Layer-0 FP32 guard ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L277-L279), [model.py](../packages/fast-qwen4/src/fast_qwen4/model.py#L473-L475)), and decode update kernel ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L735-L775)).
2. **Exact math / formula:** For each value head $h \in \{1,\dots,32\}$ with state $S_{t-1} \in \mathbb{R}^{128 \times 128}$, L2-normalized keys $\|k_t\|_2 = 1$, decay $g_t = \exp\bigl(-\exp(A_{\log})\operatorname{softplus}(a_t + \Delta_{\mathrm{bias}})\bigr) \in (0, 1)$, and step size $\beta_t = \sigma(b_t) \in (0, 1)$:
   $$
   S_t = g_t S_{t-1}\bigl(I - \beta_t k_t k_t^\top\bigr) + \beta_t v_t k_t^\top = g_t S_{t-1} + \beta_t\bigl(v_t - g_t S_{t-1} k_t\bigr)k_t^\top, \qquad y_t = S_t q_t.
   $$
   In `int8_ef4`, each 32-element row block $x \in \mathbb{R}^{32}$ maintains a quantized state $\hat{x}_t$ and a 4-bit residual nibble $e_t \in [-7, 7]$ (scaled by $\gamma / 14$ with decay $\gamma_{\mathrm{ef}} = 0.95$):
   $$
   \tilde{x}_t = x_t + \gamma_{\mathrm{ef}} \hat{e}_{t-1}, \qquad s_t = \frac{\max_i |\tilde{x}_{t,i}|}{127}, \qquad q_t = \operatorname{round}\!\left(\frac{\tilde{x}_t}{s_t}\right), \qquad r_t = \tilde{x}_t - s_t q_t, \qquad \hat{e}_t = \operatorname{quant}_{4\text{-bit}}(r_t).
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Contractive generalized Householder / online ridge-gradient step:** Because $\|k_t\|_2 = 1$ and $\beta_t \in (0, 1)$, the operator $I - \beta_t k_t k_t^\top$ has eigenvalue $1 - \beta_t \in (0, 1)$ along $k_t$ and $1$ on $k_t^\perp$, so $\|g_t(I - \beta_t k_t k_t^\top)\|_2 \le g_t < 1$ strictly — guaranteeing BIBO stability of the recurrence! Algebraically, $S_t$ is one exact online SGD step on the quadratic associative-memory objective $\mathcal{L}_t(S) = \frac{1}{2}\|S k_t - v_t\|_2^2$ with weight decay $g_t$ and learning rate $\beta_t$, enabling selective erasure of stale values along $k_t$ before writing $v_t$.
   - **`[EXACT / PROVED THEOREM]`** **First-order $\Sigma\Delta$ noise-shaping in `int8_ef4`:** Feeding back $\gamma_{\mathrm{ef}} \hat{e}_{t-1}$ gives the z-domain error transfer function $H_e(z) = 1 - \gamma_{\mathrm{ef}} z^{-1}$, suppressing DC/low-frequency quantization drift by a factor of $(1 - \gamma_{\mathrm{ef}}) = 0.05$ (`-26 dB`) compared to memoryless `int8_blk32` rounding, while reducing state DRAM traffic by `3.2×` vs. FP32.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **$O(1)$ Recurrent State Recall Wall (*Zoology* / *Repeat After Me*, Jelassi et al. 2024; Arora et al. 2024):** By a counting/communication-complexity pigeonhole argument, any fixed-size state $S_t \in \mathbb{R}^{H_v \times d_k \times d_v}$ stores at most $O(H_v d_k d_v)$ bits (equivalently at most $d_k = 128$ mutually orthogonal key-value associations per head before Gram interference $\langle k_i, k_j \rangle \neq 0$ corrupts retrieval). Exact verbatim copying or needle-in-a-haystack recall over $T \gg d_k$ tokens is information-theoretically impossible in GDN alone — which is precisely why `fast-qwen4` interleaves QSA attention layers in a 3:1 ratio. Additionally, Layer 0 accumulates raw unmixed token identities with high dynamic range where `int8_ef4` exhibits measurable drift, forcing the explicit FP32 Layer-0 guard (`gdn_kernels.py#L277-L279`).

### 1.4 Qwen Sparse Attention (QSA) + 32B Lightning Indexer + 4D Zero-Copy Gather

1. **What the step does:** On every 4th layer (`n_heads = 16`, `n_kv = 2`, `head_dim = 256`), a lightweight 4-head (`head_dim = 128`) **Lightning Indexer** pools every `compress_ratio = 4` consecutive keys into one block representative, scores all complete blocks with a ReLU-summed multi-head dot product (compressed to exact **32 bytes/block** in `rb2_112_32b` or `composed_jensen_32b` mode), selects the top `block_topk = 512` blocks (`2048` tokens), and executes **4D zero-copy sparse block SDPA** without materializing a contiguous KV gather buffer.
   - Code seams: Interleaved 3D M-RoPE ([qsa.py](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L116-L160)), pooled indexer keys & ReLU-summed scoring ([qsa.py](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L1063-L1109)), 32B indexer `rb2_112_32b` & `composed_jensen_32b` ([qsa_indexer_32b.py](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L43-L52), [#L95-L400](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L95-L400)), and 4D zero-copy sparse gather SDPA ([qsa.py](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L1479-L1517)).
2. **Exact math / formula:** Each block $b$ averages 4 consecutive raw indexer keys $\bar{k}_b = \operatorname{RoPE}\bigl(\operatorname{LN}(\tfrac{1}{4}\sum_{r=0}^{3} k_{4b+r}), 4b\bigr) \in \mathbb{R}^{128}$ and scores query $q_t \in \mathbb{R}^{4 \times 128}$ as:
   $$
   S(t, b) = \frac{1}{\sqrt{128}} \sum_{h=1}^{4} \max\!\bigl(\langle q_{t,h}, \bar{k}_b \rangle,\, 0\bigr).
   $$
   In `composed_jensen_32b` ([qsa_indexer_32b.py](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L43-L52), [#L108-L117](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L108-L117), [#L285-L294](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L285-L294)), each block key is cone-deflated (`e0` axial coordinate in signed FP8 + 112-bit Haar signs on $e_0^\perp$ + unsigned FP8 norm $w_b$, packing into `32 B/block`) and each noisy head score $\hat{s}_h$ is **Jensen-debiased** before ReLU:
   $$
   \hat{S}_{\mathrm{Jensen}}(t, b) = \frac{1}{\sqrt{128}} \sum_{h=1}^{4} \max\!\Bigl(\hat{s}_{t,h,b} - \beta\,\hat{\sigma}_{t,h,b},\; 0\Bigr), \qquad \hat{\sigma}_{t,h,b} = C_\sigma\, s_{\mathrm{head}}\,\|q_{t,h,\perp}\|_2\, w_b, \quad \beta = 0.25.
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Jensen's Inequality for convex $\operatorname{ReLU}(u) = \max(u, 0)$ (Paper #3, [03/main.tex](03-keys-arent-spheres/main.tex)):** Because $u \mapsto \max(u, 0)$ is convex, zero-mean unbiased quantization noise $\varepsilon$ ($\mathbb{E}[\varepsilon] = 0$) induces a **strictly positive upward bias**:
     $$
     \mathbb{E}[\max(s + \varepsilon, 0)] > \max(s, 0) \quad \text{whenever } \mathbb{P}(s + \varepsilon > 0) \in (0, 1).
     $$
     For Gaussian noise $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ at $s = 0$, the exact bias is $\mathbb{E}[\max(\varepsilon, 0)] = \sigma / \sqrt{2\pi} \approx 0.3989\,\sigma$. Crucially, noise variance $\sigma^2$ scales linearly with the residual block norm $w_b$, so un-debiased ReLU systematically inflates large-norm irrelevant blocks into the top-512 set! Subtracting $\beta \hat{\sigma}_{t,h,b}$ restores monotonicity of the expected score (empirically lifting top-block retention from `89.7%` to `100.0%` in Paper #3).
   - **`[EXACT / PROVED THEOREM]`** **Causal Rank-1 Cone Deflation (Paper #3, Theorem 1):** Subtracting the mean alone suffers exact multiplicative axial inflation $1 + \kappa^2(1 - \bar{r}^2/\mathbb{E}[r^2])$ whenever keys lie in a narrow positive cone of concentration $\kappa$ with varying radii $r$. Peeling the cone axis $a_b = \langle \bar{k}_b - \mu, e_0 \rangle$ into FP8 and applying an exact Haar rotation $R_{\mathrm{eff}} = R_{d-1} P_{e_0^\perp}$ to the orthogonal complement yields strictly $\kappa$- and $r$-invariant angular SNR.
   - **`[EXACT / PROVED THEOREM]`** **Block-gather SDPA equivalence:** Using the associative online Log-Sum-Exp FlashAttention monoid over an indirect block index table `blocks[b]` computes the exact same softmax over the selected 2,048 tokens as dense attention over a gathered buffer, with zero intermediate DRAM write.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Mean-pooling cancellation & Random-Geometry Margin Capacity Cliff (Paper #3, Theorem 2):** Averaging 4 consecutive keys (`compress_ratio = 4`) before indexing can cancel a sharp single-token needle if the other 3 keys in the block point antipodally. Furthermore, Paper #3 proves a sharp **margin-capacity cliff** $k^\star \approx (D_{\mathrm{feat}} - 1) / (z^2 + 1)$ for 1-bit random-hyperplane sign sketches: when the context length grows so large that the top-$k$ decision margin $z$ narrows below the sketch SNR floor, recall degrades precipitously, and Paper #3's negative control (`ZenMargin`) refuted adaptive per-query $k$ heuristics.

### 1.5 `Q8` / `Q4-QuaRot` KV Compression & Non-Commutativity with Sigmoid Gates

1. **What the step does:** Keys and values in QSA caches are orthogonally rotated in 64-element blocks by a normalized Walsh–Hadamard Transform (**FWHT-64**) before uniform affine `Q8`/`Q4` quantization (`group_size = 64`). At attention readout, the inverse FWHT-64 is applied to the SDPA output **strictly before** the elementwise `qsa_gate_b1` sigmoid output gate (`output * sigmoid(gate)`).
   - Code seams: `fwht_block64` and `QuaRot` KV cache ([kv_quant.py](../packages/fast-shared/src/fast_shared/kv_quant.py#L50-L246)), QSA cache rotation ([qsa.py](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L431-L440), [#L1281-L1303](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L1281-L1303)), prefill QuaRot ([_qsa_prefill.py](../packages/fast-qwen4/src/fast_qwen4/_qsa_prefill.py#L284-L317)), and pre-gate inverse FWHT placement ([qsa.py](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L1535-L1537), [#L2105-L2115](../packages/fast-qwen4/src/fast_qwen4/qsa.py#L2105-L2115), [_decode_kernels.py](../packages/fast-qwen4/src/fast_qwen4/_decode_kernels.py#L1087-L1095)).
2. **Exact math / formula:** Let $H_{64} = \tfrac{1}{8} H_2^{\otimes 6} \in O(64)$ satisfy $H_{64}^\top = H_{64}$ and $H_{64}^2 = I_{64}$, and define block-diagonal $\mathcal{H} = I_{D/64} \otimes H_{64} \in O(D)$. Because $\mathcal{H}$ is orthogonal:
   $$
   \langle \mathcal{H} q,\, \mathcal{H} k \rangle = q^\top \mathcal{H}^\top \mathcal{H} k = \langle q, k \rangle, \qquad \mathcal{H}^\top \!\left(\sum_j \alpha_j (\mathcal{H} v_j)\right) = \sum_j \alpha_j v_j.
   $$
   Crucially, the elementwise output gate MUST be evaluated in the unrotated basis:
   $$
   y = \Bigl(\mathcal{H}^\top \operatorname{SDPA}(\mathcal{H} q, \mathcal{H} K, \mathcal{H} V)\Bigr) \odot \sigma(g) \;\neq\; \mathcal{H}^\top\!\Bigl(\operatorname{SDPA}(\mathcal{H} q, \mathcal{H} K, \mathcal{H} V) \odot \sigma(g)\Bigr).
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Orthogonal invariance of inner products & linearity of attention aggregation:** Rotating both $q$ and $k$ by $\mathcal{H}$ preserves every attention logit bit-for-bit up to floating-point rounding, and because $\sum_j \alpha_j (\mathcal{H} v_j) = \mathcal{H}(\sum_j \alpha_j v_j)$ by linearity, only one inverse transform per query token is needed after SDPA rather than $T$ inverse transforms over the cached values.
   - **`[CONDITIONAL / SCALING LAW]`** **Hadamard incoherence bound (Ailon–Chazelle / QuaRot):** For any vector $v \in \mathbb{R}^{64}$ with heavy coordinate outliers ($\|v\|_\infty \approx \|v\|_2$), multiplying by $H_{64}$ (with optional Rademacher sign flips $D_s$) bounds $\|H_{64} D_s v\|_\infty \le \|v\|_2 \sqrt{2 \ln(2 \cdot 64/\delta) / 64}$ with probability $1-\delta$, shrinking the uniform-quantization dynamic range $\Delta = \max - \min$ by up to $8\times$ inside each 64-element group and cutting MSE by up to $64\times$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Non-commutativity of Hadamard rotations with nonlinear gates, RMSNorm weights, and RoPE:** Because $\mathcal{H}$ mixes all 64 coordinates, it does **not** commute with any diagonal coordinatewise nonlinearity $\sigma(g) \odot (\cdot)$, weighted RMSNorm $\operatorname{diag}(w)$, or 2D planar RoPE rotations $R_\theta$. Folding $\mathcal{H}^\top$ into $W_O$ (as in standard ungated Transformer QuaRot) is algebraically **invalid** on gated QSA/Qwen3 attention (`qsa.py#L1535-L1537`) because $\sigma(g)$ sits *between* SDPA and $W_O$. Moreover, for a deterministic un-signed $H_{64}$, any adversarial activation aligned with a Walsh–Hadamard basis row $e_i^\top H_{64}$ is mapped *back* to a 1-sparse Dirac spike (worst-case incoherence $\mu = 1$).

### 1.6 Offline-Permuted Mixed-Bit MoE (`oQ3.25e` Zipf-KKT, `DuoRate`/`RTAQ`, BF16 Router)

1. **What the step does:** All 256 MoE experts per layer are ranked offline by empirical routing frequency and Fisher–Rao sensitivity, permuted contiguously so `[0, n_hot)` are stored at `Q4_g64` and `[n_hot, E)` at `Q3_g64` (applying the exact inverse permutation to the router rows so runtime dispatch requires zero indirection table), and evaluated by a zero-SRAM shift-free Metal kernel `moe_qmv_mixed_switch_glu` with a single threadgroup-uniform `eid < n_hot` branch. The router itself is never quantized below BF16 (with optional `fp32_router`).
   - Code seams: `Qwen4MoE` & mixed-bit layout ([model.py](../packages/fast-qwen4/src/fast_qwen4/model.py#L828-L1366)), offline permutation packager ([packager.py](../packages/fast-qwen4/src/fast_qwen4/packager.py#L1-L160)), `allocate_moe_zipf_kkt` & `c_H(omega)` Fisher–Rao calibrator ([mixed_bit_calibrator.py](../packages/fast-shared/src/fast_shared/mixed_bit_calibrator.py#L180-L294)), `moe_qmv_mixed_switch_glu` ([moe_qmv_metal.py](../packages/fast-shared/src/fast_shared/moe_qmv_metal.py#L1-L160)), `moe_route_b1_fp32` ([_decode_kernels.py](../packages/fast-qwen4/src/fast_qwen4/_decode_kernels.py#L138-L223)), and expert offload ([expert_offload.py](../packages/fast-qwen4/src/fast_qwen4/expert_offload.py#L1-L260)).
2. **Exact math / formula:** Let expert $e$ in layer $\ell$ have activation frequency $\pi_{\ell,e}$ (Zipf-distributed, with median imputation for unvisited experts and `RTAQ` 2% `</think>` boundary reserve) and Fisher–Rao / Hutchinson output sensitivity $S_{\ell,e}$. Under a bit budget $\sum_{\ell,e} w_{\ell,e} R_{\ell,e} \le B_{\mathrm{tot}}$ (where $w_{\ell,e} = 1$ for storage-optimal `DuoRate` and $w_{\ell,e} = \pi_{\ell,e}$ for decode-read-optimal `DuoRate`), the Lagrangian KKT optimality condition for Gaussian/high-rate quantization distortion $D_{\ell,e}(R) = c_0 \sigma_{\ell,e}^2 2^{-2 R}$ yields Berger reverse water-filling:
   $$
   R_{\ell,e}^\star = \frac{1}{2}\log_2\!\left(\frac{2\ln 2 \cdot c_0\, \pi_{\ell,e}^\gamma\, S_{\ell,e}}{\lambda\, w_{\ell,e}}\right), \qquad \text{projected to } R_{\ell,e} \in \{3, 4\} \text{ via 0-1 knapsack.}
   $$
   Paper #2's Singularity-Free Functional Rate-Distortion bound ([02/main.tex](02-routers-cut-your-bits-in-half/main.tex), [mixed_bit_calibrator.py](../packages/fast-shared/src/fast_shared/mixed_bit_calibrator.py#L283-L294)) bounds KL divergence cleanly without PreNorm RMSNorm singularity blow-up via the Fisher–Rao chord energy $E_F$ and logit oscillation $\omega$:
   $$
   D_{\mathrm{KL}}(P \,\|\, Q) \le c_H(\omega)\, E_F(P, Q), \qquad c_H(\omega) = \frac{e^\omega(\omega - 1) + 1}{2\bigl(e^{\omega/2} - 1\bigr)^2}.
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Permuted Router Invariance + Zero-Divergence SIMD Dispatch:** For any permutation matrix $\Pi \in S_E$, sorting expert weights $W^{(e)} \mapsto W^{(\Pi(e))}$ and router rows $W_{\mathrm{gate}} \mapsto \Pi W_{\mathrm{gate}}$ leaves $\sum_{e \in \operatorname{TopK}} p_e \operatorname{FFN}_e(x)$ identically unchanged (0.0 ULP). Because every thread in a Metal threadgroup evaluates the same expert ID `eid`, the branch `eid < n_hot` is 100% SIMDgroup-uniform (`0%` warp divergence).
   - **`[EXACT / PROVED THEOREM]`** **Singularity-Free Fisher–Rao Chord Bound & Sason–Verdú Sharp Constant (Paper #2, Theorem 1):** Replacing Lipschitz/Frobenius layer bounds (which blow up to $\ge 10^{13}$ nats across PreNorm RMSNorm singularities where $\|\Delta W_{\mathrm{adv}}\|_F = 1.655 \ll 20.59$ inside a 3-bit ball) with $c_H(\omega) E_F$ tightens the functional KL bound to $1.24\times\text{–}2.09\times$ exact KL, and paired with Hilbert Efron–Stein additivity justifies layer-and-expert-wise KKT allocation.
   - **`[CONDITIONAL / SCALING LAW]`** **Zipf-skewed expert specialization:** Under heavy-tailed expert routing ($\pi_{(r)} \propto r^{-\alpha}$), elevating only the hottest `n_hot` experts (plus factual floors on layers 24–25) to `Q4_g64` captures the majority of decode-weighted Fisher–Rao sensitivity at an average `3.25` bits/weight.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Discrete Top-$k$ Router $3\,\text{dB/bit}$ Discontinuity & Universal 1-ULP BF16 Tie Cliff (Paper #2, Theorem 2):** Because Top-$k$ routing is a discontinuous step function across margin boundaries $z_{(k)} - z_{(k+1)} = 0$, matching Paley–Zygmund lower and layer-cake upper bounds prove that router-flip probability decays only as $\Theta(2^{-R})$ (**$3\,\text{dB/bit}$**) instead of the smooth $2^{-2R}$ (**$6\,\text{dB/bit}$**) rate of continuous FFN weights (`Qwen4-35B-A3B` empirically shows $3.18$ vs. $6.09\,\text{dB/bit}$). Quantizing router weights below BF16 triggers catastrophic expert flips (`29.65%` universal 1-ULP BF16 tie rate). Furthermore, Paper #2 Theorem 3 identifies a **Forking-Token CoT Inflation Phase Transition** at $q_{\mathrm{crit}} = 1 - (2 p_{\mathrm{detect}})^{-1}$ where errors on high-entropy reasoning-branch tokens ($H \ge 0.3$ nats) amplify into runaway backtracking loops — and BF16 Fisher calibration hooks suffer the Lu & Ni $4\times$ under-estimation bug unless guarded in FP32 (`assert_fp32_calibration_hooks`, [mixed_bit_calibrator.py](../packages/fast-shared/src/fast_shared/mixed_bit_calibrator.py#L180-L220)).

### 1.7 Vision (`vision.py`, 3D M-RoPE, OCR Escalation) & Output / Lightning MTP (`_head.py`, `mtp.py`)

1. **What the step does:** Visual inputs pass through a 27-layer, 1152-dim ViT, $2\times 2$ spatial patch merging, and **3D interleaved M-RoPE** (`section = [11, 11, 10]` across temporal, height, and width coordinates on the 64 rotary dims = `0.25 * 256`). At output, a fused 64-row tiled BF16/Q6 LM head computes argmax together with single-pass online Log-Sum-Exp entropy/margin telemetry (`low_conf_frac > 0.08` or `mean_margin < 7.0` triggers OCR escalation). Decoding is accelerated by `Qwen4MTPModule` (4-stream fusion + 1 QSA draft layer + atomic `_MtpTargetTransaction` rollback + constrained DFS + `MtpCircuitBreaker`) and guarded against infinite loops by a structural-motif loop breaker.
   - Code seams: ViT & M-RoPE offset delta ([vision.py](../packages/fast-qwen4/src/fast_qwen4/vision.py#L53-L395)), fused tiled LM head & online LSE telemetry ([_head.py](../packages/fast-qwen4/src/fast_qwen4/_head.py#L20-L367)), `Qwen4MTPModule`, `_MtpTargetTransaction`, `_ConstrainedMtpWalker` ([mtp.py](../packages/fast-qwen4/src/fast_qwen4/mtp.py#L56-L450), [#L724-L950](../packages/fast-qwen4/src/fast_qwen4/mtp.py#L724-L950)), `MtpCircuitBreaker` ([mtp_breaker.py](../packages/fast-shared/src/fast_shared/mtp_breaker.py#L1-L167)), and structural-motif loop breaker ([grammar.py](../packages/fast-shared/src/fast_shared/grammar.py#L751-L1082)).
2. **Exact math / formula:**
   - **3D M-RoPE relative translation invariance:** Partition the 32 rotary frequency pairs into disjoint subsets $\mathcal{I}_T$ (11 pairs), $\mathcal{I}_H$ (11 pairs), $\mathcal{I}_W$ (10 pairs). With 3D coordinates $p = (p_T, p_H, p_W)$, the block-diagonal rotation $R(p) = \bigoplus_{k} R_{\theta_k}(p_{\mathrm{axis}(k)})$ satisfies:
     $$
     R(p)^\top R(p') = R(p' - p) = \bigoplus_{k \in \mathcal{I}_T} R_{\theta_k}(\Delta_T) \oplus \bigoplus_{k \in \mathcal{I}_H} R_{\theta_k}(\Delta_H) \oplus \bigoplus_{k \in \mathcal{I}_W} R_{\theta_k}(\Delta_W).
     $$
   - **Single-pass online LSE & top-2 margin (in `_head.py`):** Streaming over vocabulary tiles $\mathcal{V}_1 \cup \dots \cup \mathcal{V}_B = \{1,\dots,248320\}$, each tile maintains $(m_b, \ell_b, z_b^{(1)}, z_b^{(2)})$ and merges via the associative monoid:
     $$
     m = \max(m_1, m_2), \qquad \ell = \ell_1 e^{m_1 - m} + \ell_2 e^{m_2 - m}, \qquad \log p(x^\star) = z^{(1)} - (m + \ln \ell), \qquad \text{margin} = z^{(1)} - z^{(2)}.
     $$
   - **Lossless Speculative Verification (Leviathan et al. / Chen et al.):** For draft token $x_i \sim q_i$ and target distribution $p_i$, accept with probability $\alpha_i = \min\!\bigl(1,\, p_i(x_i)/q_i(x_i)\bigr)$; on first rejection, sample from the residual distribution $p_{\mathrm{res}}(x) = \frac{\max(0, p_i(x) - q_i(x))}{\sum_y \max(0, p_i(y) - q_i(y))}$.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact 3D translation invariance of M-RoPE:** Because $\mathrm{SO}(2)$ rotations commute within each 2D plane and act orthogonally on disjoint subspaces $\mathcal{I}_T, \mathcal{I}_H, \mathcal{I}_W$, attention scores depend strictly on 3D coordinate differences $(\Delta_T, \Delta_H, \Delta_W)$, and for 1D text tokens ($p_T = p_H = p_W = t$) M-RoPE reduces identically to standard 1D RoPE.
   - **`[EXACT / PROVED THEOREM]`** **Zero-distortion speculative sampling (Total-Variation Identity):** Marginalizing over acceptance and rejection recovers the exact target law:
     $$
     \mathbb{P}(X = x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + \bigl(1 - \mathbb{E}_q[\alpha]\bigr)\frac{\max(0, p(x) - q(x))}{\operatorname{TV}(p, q)} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x).
     $$
     Atomic `_MtpTargetTransaction` rollback ensures rejected draft tokens leave QSA KV, GDN state, and PLE conv buffers bit-identical to autoregressive decoding.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Draft-target divergence & finite-state motif blindness:** When draft acceptance rate $\bar{\alpha} = 1 - \operatorname{TV}(p, q)$ drops under high-temperature sampling, out-of-distribution OCR, or tight grammar constraints, expected accepted tokens $\frac{1 - \bar{\alpha}^{K+1}}{1 - \bar{\alpha}}$ approach 1 and verification compute becomes pure overhead (`MtpCircuitBreaker` dynamically disables drafting when rolling acceptance falls below break-even). Similarly, the structural-motif loop breaker detects periodic or near-periodic suffix repetitions up to bounded motif lengths, but cannot decide semantic non-termination in general (Halting / non-periodic paraphrased repetition).

### 1.8 2026-12-08 Upgrades: Zero-IMUL `XOR-Trellis`, Zero-FWHT Weighted CVP, `NAXTile` & Batched `B > 8` Hardening

- **Hadamard-Free 2.25 bpw Word-Parallel Bit-Sliced `XOR-Trellis` (`fs-se5v`, [xor_trellis_metal.py](../packages/fast-shared/src/fast_shared/xor_trellis_metal.py#L42-L82), [#L701-L1563](../packages/fast-shared/src/fast_shared/xor_trellis_metal.py#L701-L1563)):** `[EXACT / PROVED THEOREM]` Four 4-tap $\mathbb{F}_2$ parity masks (`L=14`: `0x0089, 0x0112, 0x0A24, 0x0441`; exploiting `0x2112 == 0x1089 << 1` and `0x0A24 == (0x0089 << 2) ^ 0x0800`) decode 16 consecutive `E2M1` weights from a `uint32` transition word in **9 bitwise ops (`0.56` ops/w, zero `IMUL`, zero `simd_shuffle`, zero online Hadamard)**, breaking Apple10's `M=1` integer ALU ceiling (`117.8–120.0 GB/s` Dense, `115.3–116.2 GB/s` MoE = `1.26–1.33×` vs. `FWHT64+L5-R4`, `Qwen3.5-4B` `RES32 75.61 mnats` / `ALL32 264.59 mnats`). At `M >= 16`, decoupled BF16 dequant (`L1043-L1190`) feeds native MLX GEMM (avoiding `fs-72pm`'s `0.775×` fused-NAX `pal_tg[16]` penalty).
- **Zero-FWHT Diagonal-$H_{ii}$ Weighted CVP + `ESG_d`, `WC1_C` Scale Sign-Bit Companding, $L_\infty$ Minkowski Gauge `L5-R5` & Zero-`tg_x` `NAXTile`:** [weighted_cvp.py](../packages/fast-shared/src/fast_shared/weighted_cvp.py#L154-L498) solves $\min_{q \in \Lambda} \sum_i \omega_i (w_i - s q_i)^2$ after lattice-dimension-matched Equal-Salience Grouping (`ESG_8`/`ESG_32`, `-44.2%` `L5-R4` / `-67.6%` `E8-2b` KL, `+2.5–10.9%` `M=1` speedup); [e8_lattice.py](../packages/fast-shared/src/fast_shared/e8_lattice.py#L63-L66) encodes `WC1_C` polarity ($C(1.75,+0.15625) = -C(1.75,-0.15625)$) in IEEE-754 FP16 `scales[g][15]` at `0` extra bytes, and adds zero-`tg_x` bank-padded `Ws[BN x 72]` `NAXTile` + exact-`M` `MPP::matmul2d` ([L2842-L3717](../packages/fast-shared/src/fast_shared/e8_lattice.py#L2842-L3717), `1.44–1.47×` M5 Dense `M=256`); [l5_lattice.py](../packages/fast-shared/src/fast_shared/l5_lattice.py#L56) adds per-block $L_\infty$ box Minkowski gauge adaptive $\alpha_k = (15.5/\|w_n\|_\infty)\cdot\mathrm{mult}_k$ (`+0.107/+0.092 dB` at `0 B`).
- **Batched `B > 8` Indexer, MoE QMV & `0 ms` OCR Escalation:** [qsa_indexer_32b.py](../packages/fast-shared/src/fast_shared/qsa_indexer_32b.py#L804-L1925) generalizes `RB2-112` `32 B/block` to multi-slot batched rolling decode (`8×` BF16 indexer RAM cut); [moe_qmv_metal.py](../packages/fast-shared/src/fast_shared/moe_qmv_metal.py#L44-L110) raises `DEFAULT_MOE_QMV_MAX_M = 256` (`B=4..32`) and generalizes `K % 64 == 0`; [vision.py](../packages/fast-qwen4/src/fast_qwen4/vision.py#L39-L40) adds `0 ms` `min_window_margin < 2.5` OCR escalation (`fs-iz0d`).

---

## Section 2: `fast-qwen3` — Hybrid GDN + Sketch-KV FlashDecoding + PrefixTree + Grammar + MTP

`fast-qwen3` runs Qwen3 / Qwen3.5 hybrid models (`Qwen3Config`, [model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L130-L220)) built on a 3:1 schedule of **Gated DeltaNet** layers and **Gated Full Attention** layers, augmented with **32B cone-deflated `SketchKVCache` + `Hist11Exact`**, **4D Split-K FlashDecoding**, **PrefixTree** KV/GDN snapshotting, **ColdLMHead** vocabulary remapping, **CFG/JSON grammar masking** with `WhitespaceGuard`, **MTP speculative decoding** with zero-GEMM GDN rollback, and **Thinking Budget / Answer Reserve** control.

```mermaid
flowchart TD
    TOK["Input Tokens"] --> PT["PrefixTree Chained SHA-256 (256-Tok Chunks + Block-32 INT8 GDN Snapshots)"]
    PT --> LYR{"3:1 Hybrid Layer Schedule"}
    LYR -->|"3 of 4 Layers"| GDN3["Gated DeltaNet (Chunkwise UT/WY Prefill + FP32 L2 QK Norm + int8_ef4/blk32)"]
    LYR -->|"1 of 4 Layers"| FA["Gated Full Attention (0.0-ULP Q+Gate Split + QuaRot FWHT-64 -> InvFWHT -> Sigmoid)"]
    FA --> SK["Long-Context SketchKVCache (32B Defl240-Q4 + Hist11Exact IEEE-754 Bijection -> 4D Split-K FlashDecoding)"]
    GDN3 --> OUT["ColdLMHead / PermutedTiedEmbedding (Leading-Slice + Margin/Byte Full-Vocab Fallback)"]
    SK --> OUT
    OUT --> GRM["Constrained CFG/JSON Masking (llguidance + WhitespaceGuard + Thinking Budget Reserve)"]
    GRM --> MTP3["MTP Speculative Verification (Zero-GEMM DeltaSlotCache Rollback)"]
```

### 2.1 Hybrid Gated DeltaNet: Chunkwise UT/WY Prefill, L2 QK Norm & `int8_ef4` / `blk32` State

1. **What the step does:** During prefill, `fast-qwen3` reformulates the sequential rank-1 Gated DeltaNet recurrence into $O(C^2)$-local **chunkwise UT/WY** matrix multiplications (invoking MLX's native chunked `gated_delta_update`), normalizes $Q, K$ via FP32 L2 normalization (`bf16_exact = False`), and stores per-slot recurrent states in `int8_blk32` (`3.76×` compression) or `int8_ef4` error-feedback format while retaining Layer 0 in FP32 and using `SiLU` in `RMSNormGated`.
   - Code seams: `GatedDeltaLayer` ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L1363-L1537)), `RMSNormGated` ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L42-L74)), `compute_gdn_gates` & `normalize_gdn_qk` ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L88-L123)), `int8_blk32` / `int8_ef4` kernels ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L277-L342), [#L477-L518](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L477-L518)), and chunkwise/recurrent update ([gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L735-L775)).
2. **Exact math / formula:** Over a chunk of length $C$ (with cumulative log-decay $\gamma_i = \sum_{r=1}^i \ln g_r$ and decay ratios $\Gamma_{ij} = \exp(\gamma_i - \gamma_j)$ for $i \ge j$), the product of $C$ rank-1 generalized Householder factors $\prod_{t=1}^C g_t(I - \beta_t k_t k_t^\top)$ obeys the **WY / UT representation** (Bischof–Van Loan 1987; Yang et al. 2024):
   $$
   T = \Bigl(I + \operatorname{strictLower}\!\bigl(\operatorname{diag}(\beta)\, (\Gamma \odot K K^\top)\bigr)\Bigr)^{-1} \operatorname{diag}(\beta),
   $$
   $$
   W = T \bigl(\operatorname{diag}(e^{\gamma}) K\bigr), \qquad U = T V, \qquad S_{\mathrm{end}} = e^{\gamma_C} S_0 + \bigl(U - W S_0^\top\bigr)^\top \bigl(\operatorname{diag}(e^{\gamma_C - \gamma}) K\bigr).
   $$
   Because $I + L$ is unit lower-triangular, solving $(I + L) X = B$ is an exact $O(C^2)$ forward substitution, exposing dense GEMMs over chunks of size $C$ instead of $T$ memory-bound sequential matrix-vector products.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **WY / UT Representation Identity (Bischof–Van Loan 1987):** Every product of $C$ rank-1 updates $I - \beta_t k_t k_t^\top$ equals $I - K^\top T^\top K$ where $T^{-1} = \operatorname{diag}(\beta)^{-1} + \operatorname{strictLower}(K K^\top)$ (generalized with causal scalar decay $\Gamma$). Because $I + L$ has unit diagonal, $\det(I + L) = 1$ unconditionally, so the chunkwise form is **algebraically identical** to step-by-step recurrence in exact arithmetic.
   - **`[EXACT / PROVED THEOREM]`** **Scale-invariant contraction via L2 QK normalization:** Enforcing $\|k_t\|_2 = 1$ guarantees that the Householder spectrum lies strictly inside $(0, 1]$ regardless of activation norms, preventing explosive eigenvalues during long prefills.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Chunk-size numerical conditioning & $O(1)$ associative recall wall:** While $\det(I + L) = 1$, the condition number $\kappa(I + L)$ can grow exponentially in chunk length $C$ if consecutive keys are nearly collinear ($\langle k_i, k_j \rangle \approx 1$) with $\beta_t \approx 1$ and $g_t \approx 1$, which caps safe low-precision chunk sizes (e.g., $C \in \{8, 16, 64\}$ in FP32 accumulation). As in `fast-qwen4`, the fixed $128 \times 128$ per-head state cannot beat the *Zoology*/*Repeat After Me* $O(d_k)$ orthogonal-capacity barrier without the 1-in-4 full-attention layers.

### 2.2 Gated Full Attention, `Q8`/`Q4-QuaRot`, 32B `SketchKVCache`, `Hist11Exact` & 4D Split-K FlashDecoding

1. **What the step does:** Full-attention layers perform a 0.0-ULP fused `[Q | Gate]` split, optional `Q8`/`Q4-QuaRot` FWHT-64 KV quantization (with inverse FWHT-64 strictly before `fused_sigmoid_attn_gate`), and for long contexts maintain a **32-byte/key cone-deflated sketch** (`Defl240-Q4-32B`, 240 Haar sign bits + signed FP8 E4M3 axial coordinate + unsigned FP8 E4M4 norm) scored online with a **spectral-split RoPE carrier**, pruned via **`Hist11Exact`** (zero-sort 11-bit order-preserving IEEE-754 histogram selection), and evaluated by **4D Split-K FlashDecoding**.
   - Code seams: `FullAttentionLayer`, 0.0-ULP `[Q|Gate]` split, pre-gate inverse FWHT ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L158-L207), [#L1540-L1715](../packages/fast-qwen3/src/fast_qwen3/model.py#L1540-L1715)), `SketchKVCache` ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L469-L600)), query-weighted $e_0^\star$ MM solver ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L188-L282)), Householder basis & `Defl240-Q4-32B` calibration/encoding ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1485-L1610)), `Hist11Exact` IEEE-754 bijection & sub-bin finalization ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1960-L2343)), inline `spectral_split` RoPE carrier ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L2061-L2083)), and 4D Split-K FlashDecoding ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L454-L526)).
2. **Exact math / formula:**
   - **Query-weighted optimal deflation axis (Paper #3, Corollary 1.1; [kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L188-L282)):** Minimize expected squared inner-product sketch error over unit sphere $\|e\|_2 = 1$:
     $$
     e_0^\star = \arg\min_{\|e\|_2 = 1} \bigl(\operatorname{tr}(\Sigma_Q) - e^\top \Sigma_Q e\bigr)\bigl(\operatorname{tr}(\Sigma_K) - e^\top \Sigma_K e\bigr).
     $$
     Using an exact Householder reflection $P_{e_0^\perp} = \bigl(I - \tfrac{2}{\|v\|^2} v v^\top\bigr)_{1:}$ ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1485-L1497)) and per-head QR Haar orthonormal $R_{240 \times 255}$ (`R_eff = R @ P_orth`), each centered key $x_c = k - \mu \in \mathbb{R}^{256}$ stores:
     $$
     a = \langle x_c, e_0^\star \rangle \text{ (FP8 E4M3)}, \qquad y = R_{\mathrm{eff}} x_c \in \mathbb{R}^{240}, \qquad b = \mathbf{1}[y \ge 0] \in \{0,1\}^{240}, \qquad w = \frac{255}{240}\sqrt{240}\,\frac{\|y\|_2^2}{\|y\|_1} \text{ (UFP8 E4M4)}.
     $$
     Total footprint: $240\text{ bits} + 8\text{ bits} + 8\text{ bits} = 256\text{ bits} = \mathbf{32.0\text{ B/key}}$ (`ulong4`).
   - **Order-preserving IEEE-754 FP16 $\to$ `uint16` bijection (`Hist11Exact`, [kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L1960-L1965)):** For raw 16-bit IEEE-754 bit pattern $b \in \{0,\dots,2^{16}-1\}$ of any non-NaN FP16 score $s$:
     $$
     \phi(b) = \begin{cases} \mathord{\sim} b & \text{if } b \mathbin{\&} \mathrm{0x8000} \neq 0 \; (s < 0 \text{ or } -0.0), \\ b \mid \mathrm{0x8000} & \text{otherwise } (s \ge +0.0). \end{cases}
     $$
     Counting the top 11 bits $\phi(b) \gg 5$ in a 2,048-bin threadgroup histogram locates the exact threshold bucket $B^\star$ in $O(T)$ with zero sorting; a 5-bit sub-bin pass (`32` exact FP16 ULPs inside $B^\star$) extracts the exact Top-$k$ indices.
   - **4D Split-K Online Log-Sum-Exp FlashDecoding ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L454-L526)):** Partition selected keys into $P$ splits; each split $p$ returns $(m_p, \ell_p, \tilde{o}_p)$ with $\tilde{o}_p = \sum_{j \in S_p} e^{s_j - m_p} v_j / \ell_p$, reduced across $p = 1,\dots,P$ via:
     $$
     M = \max_p m_p, \qquad L = \sum_{p=1}^{P} \ell_p e^{m_p - M}, \qquad o = \frac{1}{L} \sum_{p=1}^{P} \ell_p e^{m_p - M} \tilde{o}_p.
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Monotonicity of $\phi$ on IEEE-754 binary16 (Herf 2001 / radix-float isomorphism):** IEEE-754 sign-magnitude representation places exponent bits above mantissa bits in big-endian unsigned order for positive numbers and reversed order for negative numbers; flipping all 16 bits for negatives and setting the sign bit for non-negatives defines a **strict order isomorphism** $s_1 < s_2 \iff \phi(b_1) < \phi(b_2)$ on all finite/infinite non-NaN FP16 values. Thus `Hist11Exact` selects the **exact** Top-$k$ set (up to exact FP16 ties) in $O(T)$ work and $O(1)$ scratchpad memory, eliminating $O(T \log T)$ GPU sorting.
   - **`[EXACT / PROVED THEOREM]`** **Multiplicative-Cone Blow-Up Removal & Exact Unbiasing Constant (Paper #3, Theorem 1):** For $y \in \mathbb{R}^{240}$ projected isotropically from $x_\perp \in \mathbb{R}^{255}$, scaling by $\frac{255}{240}\sqrt{240}\,\frac{\|y\|_2^2}{\|y\|_1}$ makes $\hat{x}_\perp = \frac{w}{\sqrt{240}} R_{\mathrm{eff}}^\top \operatorname{sign}(y)$ an exact radial unbiased estimator of $x_\perp$ (zero radial shrinkage, since $\langle \hat{x}_\perp, x_\perp \rangle = \frac{255}{240} \|y\|_2^2 \approx \|x_\perp\|_2^2$), while peeling $a = \langle x_c, e_0^\star \rangle$ eliminates the $1 + \kappa^2(1 - \bar{r}^2/\mathbb{E}[r^2])$ cone blow-up (`3.349×` theoretical vs. `3.371×` measured in Paper #3).
   - **`[EXACT / PROVED THEOREM]`** **Associative Log-Sum-Exp Monoid:** The reduction $(m_1, \ell_1, \tilde{o}_1) \oplus (m_2, \ell_2, \tilde{o}_2)$ is strictly associative and commutative in $\mathbb{R}$, exposing $P$-way Split-K GPU parallelism at batch size $B = 1$ with exact FlashAttention parity.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Cross-plane correlation & sub-FP64 Gale moment collapse (Paper #3, Theorems 2–3):** Even after exact deflation, Paper #3 proves that non-Gaussian query/key distributions leave an exact cross-plane correlation $\rho = -0.347405$ across sketch coordinates unless whitened by $\Sigma^{-1}$, and deterministic geometric encodings (Forster sign-rank bound $\le 1.001$; Gale moment curve collapsing below IEEE-754 FP64 precision at 128K context) fail fundamentally for sparse top-$k$. Additionally, `spectral_split` inline RoPE approximates low-frequency pairs with a degree-3 Taylor polynomial ([kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L2061-L2083)), whose truncation error $|\theta|^4 / 24$ grows once position $t$ exceeds the low-frequency cutoff regime.

### 2.3 PrefixTree KV/GDN Snapshotting (`prefix_tree.py`)

1. **What the step does:** System prompts and shared prefixes are split into fixed 256-token chunks indexed by chained SHA-256 digests; each tree node stores both attention KV slices and `int8_blk32`-quantized GDN state snapshots (`3.76×` compression) so new requests jump straight to the longest matching prefix boundary.
   - Code seams: `PrefixTree` ([prefix_tree.py](../packages/fast-shared/src/fast_shared/prefix_tree.py#L1-L200)) and Qwen3 prefix snapshotting ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L833-L1023)).
2. **Exact math / formula:** For token chunks $C_1, C_2, \dots, C_m \in \mathcal{V}^{256}$, the node key is the Merkle/hash chain:
   $$
   h_0 = \mathrm{IV}, \qquad h_k = \operatorname{SHA256}\!\bigl(h_{k-1} \,\|\, \operatorname{encode}(C_k)\bigr).
   $$
   By causal Markov sufficiency of Transformer KV caches and recurrent GDN matrices, the future trajectory $P(x_{>256k} \mid C_1,\dots,C_k)$ depends on $(C_1,\dots,C_k)$ **exclusively** through $(\{K_\ell, V_\ell\}_{\ell \in \mathrm{FA}},\, \{S_\ell, \text{conv}_\ell\}_{\ell \in \mathrm{GDN}})$ at boundary $256k$.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Causal Markov Sufficiency + Collision Resistance:** Under causal masking, prefix representations depend only on tokens $\le 256k$, so prefix reuse is algebraically exact on attention KV caches (0.0 ULP). Under SHA-256 (preimage/collision security $2^{128}$ by the birthday bound), distinct token histories never alias.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Quantized GDN snapshot boundary discontinuity:** Because stored GDN snapshots are quantized to `int8_blk32` (`3.76×`) when evicted/cached, resuming from a compressed GDN snapshot introduces a one-time perturbation $\Delta S_{256k}$ of norm $O(\|S\|_\infty / 127)$ that propagates through the subsequent recurrent trajectory (damped exponentially by $\prod g_t$, except on slow-decay heads with $g_t \approx 1$).

### 2.4 Cold LM Head, Vocab Remapping (`cold_head.py`) & Constrained CFG/JSON Grammar (`grammar.py`)

1. **What the step does:** Tied embeddings are permuted offline by token frequency (`PermutedTiedEmbedding`), allowing the decode LM head to evaluate only a compact leading vocabulary slice (`O(K)`) and fall back to the full vocabulary (`ColdLMHead`, `wired_bytes = 0`) only when the top-1 margin is below threshold or grammar constraints require tail/byte tokens. Constrained structured output uses `llguidance` CFG/JSON automata coupled with `WhitespaceProfile`/`WhitespaceGuard` to cap whitespace NFA state explosions.
   - Code seams: `ColdLMHead` ([cold_head.py](../packages/fast-shared/src/fast_shared/cold_head.py#L183-L350)), `PermutedTiedEmbedding` ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L1821-L1970)), margin/byte-fallback verification ([mtp_drafter.py](../packages/fast-qwen3/src/fast_qwen3/mtp_drafter.py#L315-L339)), and `llguidance` + `WhitespaceGuard` + `SyncMatcher` ([grammar.py](../packages/fast-shared/src/fast_shared/grammar.py#L22-L298), [#L1084-L1181](../packages/fast-shared/src/fast_shared/grammar.py#L1084-L1181)).
2. **Exact math / formula:** Let $W_{\mathrm{hot}} \in \mathbb{R}^{K \times H}$ and $W_{\mathrm{cold}} \in \mathbb{R}^{(V-K) \times H}$ partition the LM head rows, with $\|w_v\|_2 \le R_{\mathrm{cold}}$ for all $v \in \mathcal{V}_{\mathrm{cold}}$. By Cauchy–Schwarz, any cold logit satisfies $z_v = \langle h, w_v \rangle \le \|h\|_2 R_{\mathrm{cold}}$; thus:
   $$
   \max_{u \in \mathcal{V}_{\mathrm{hot}}} z_u > \|h\|_2 R_{\mathrm{cold}} \;\Longrightarrow\; \arg\max_{v \in \mathcal{V}} z_v \in \mathcal{V}_{\mathrm{hot}} \quad \text{(exact certificate)}.
   $$
   Under grammar state $s_t$, constrained decoding multiplies the distribution by the indicator mask $m_t \in \{0, 1\}^V$ of lexically valid Earley/DFA continuation tokens:
   $$
   \tilde{p}(v \mid x_{<t}, \mathcal{G}) = \frac{m_t(v) \exp(z_v / \tau)}{\sum_{u=1}^{V} m_t(u) \exp(z_u / \tau)}.
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Cauchy–Schwarz Upper-Envelope Argmax Certification & Exact Language Membership:** Whenever the leading-slice maximum clears the norm-bounded cold envelope (or triggers full-vocab fallback when below margin), greedy decoding is **100% lossless**. Likewise, masking logits to tokens admitting at least one valid suffix in the Earley/CFG parser guarantees every emitted string lies strictly inside the formal language $L(\mathcal{G})$.
   - **`[CONDITIONAL / SCALING LAW]`** **Zipf unigram coverage & `WhitespaceGuard` DFA finiteness:** Because token usage follows Zipf's law, the top $K \ll V$ tokens absorb $> 95\%$ of greedy decode steps, eliminating `ColdLMHead` DRAM reads (`wired_bytes = 0`). Restricting arbitrary regex whitespace loops via `WhitespaceProfile` prevents BPE-token-by-character cross-product automata from blowing up to `1.2 GiB`.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Greedy conditional masking $\neq$ globally conditioned Bayes posterior (Tokenization Alignment Bias):** Zeroing invalid tokens step-by-step yields the *locally renormalized* distribution $\prod_t p(x_t \mid x_{<t}, x_t \in \mathcal{A}_t)$, **not** the true globally conditioned posterior $p(x_{1:T} \mid x_{1:T} \in L(\mathcal{G}))$ (because it ignores future partition-function mass $Z(x_{\le t})$ of valid continuations). Furthermore, in stochastic sampling ($\tau > 0$), `O(K)` hot-slice truncation without full-vocab fallback biases tail probability mass; hence exact fallback is triggered whenever margins narrow or grammar masks exclude all hot tokens.

### 2.5 MTP Speculative Decoding, Zero-GEMM GDN Rollback & Thinking Budget / Answer Reserve

1. **What the step does:** `Qwen3MtpDrafter` drafts $K$ candidate tokens, verifies them in one batched target forward pass (`verify_draft_sequence_b1`), and rolls back GDN recurrent states to the exact accepted token index $a \in \{0,\dots,K\}$ via `DeltaSlotCache.rollback_to_accepted` without re-running any projection GEMMs. For reasoning models, `FastQwen3Engine` enforces a 384-token valley guard and an answer reserve `min(128, max_tokens // 4)` that deterministically closes `</think>` before budget exhaustion.
   - Code seams: `Qwen3MtpDrafter` & `verify_draft_sequence_b1` ([mtp_drafter.py](../packages/fast-qwen3/src/fast_qwen3/mtp_drafter.py#L40-L398)), `DeltaSlotCache.rollback_to_accepted` ([model.py](../packages/fast-qwen3/src/fast_qwen3/model.py#L433-L466)), and thinking budget / answer reserve ([engine.py](../packages/fast-qwen3/src/fast_qwen3/engine.py#L160-L199)).
2. **Exact math / formula:** Saving intermediate per-step GDN snapshots $\{S^{(0)}, S^{(1)}, \dots, S^{(K)}\}$ during the batched verification pass of length $K+1$ lets rejection at step $a < K$ restore $S_{\mathrm{commit}} = S^{(a)}$ in $O(H_v d_k d_v)$ memory copy with **zero** matrix inversion of $(I - \beta_t k_t k_t^\top)$. For total generation cap $M = \texttt{max\_tokens}$, the thinking-phase stopping step is:
   $$
   T_{\mathrm{think}}^{\max} = M - \min\!\bigl(128,\; \lfloor M / 4 \rfloor\bigr).
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Why snapshot rollback beats algebraic inversion of GDN:** Although $I - \beta_t k_t k_t^\top$ is theoretically invertible via Sherman–Morrison $\bigl(I + \frac{\beta_t}{1 - \beta_t} k_t k_t^\top\bigr)$ when $\beta_t < 1$, as $\beta_t \to 1^-$ (an exact overwrite/erasure step!), $(1 - \beta_t)^{-1} \to \infty$ and the matrix becomes **singular** (rank drops by 1), making backward inversion mathematically impossible (information destroyed!). Storing the pre-step checkpoint $S^{(a)}$ is therefore the *unique* exact, unconditionally stable rollback mechanism.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Forced `</think>` truncation vs. CoT depth:** Deterministically injecting `</think>` at $T_{\mathrm{think}}^{\max}$ guarantees a well-formed final answer within `max_tokens`, but truncates reasoning chains whose minimum circuit depth exceeds $T_{\mathrm{think}}^{\max}$ (inducing an abrupt accuracy drop on hard multi-step problems, analogous to Paper #2 Theorem 3's reasoning-budget cliff).

### 2.6 2026-12-08 Upgrades: Split-K GQA FlashDecoding, `Sink4/8+Hot32`, Hydragen Shared Prefix & `B >= 8` `int8_ef4` Auto Guard

- **Zero-Dequant Split-K GQA Metal FlashDecoding & `Sink4/8+Hot32` BF16 Window (`fs-1dob`, `fs-hnqq`, `fs-k7w2`, [_kv_decode_metal.py](../packages/fast-shared/src/fast_shared/_kv_decode_metal.py#L50-L389), [kv_quant.py](../packages/fast-shared/src/fast_shared/kv_quant.py#L31-L38), [#L656-L797](../packages/fast-shared/src/fast_shared/kv_quant.py#L656-L797)):** `[EXACT / PROVED THEOREM]` Centered Magic Bit-OR FP16 unpack (`0x6400|n - 1032.0h` for Q4) + log2 Split-K merge (`merge_attention_lse_log2`) accelerates 32K/64K Q4 decode **`3.06×–3.33×`** on Base M5 (`2.14×` faster than BF16), while retaining 4–8 sink tokens + 32 hot tokens in BF16 cuts `q4_quarot` 4K/16K KL **`-47.2%` to `-57.0%`** and cures the `BFCL[116]` 512-token loop. Two-pass Hydragen `fused_quantized_sdpa_shared_prefix` shares `[1, H_kv, L_shared]` zero-copy across `B=16..32` files, and `QuantizedKVCache.attend` ([L2061-L2104](../packages/fast-shared/src/fast_shared/kv_quant.py#L2061-L2104)) caps transient prefill dequant scratch (`32/128 MiB`).
- **`B >= 8` GDN `int8_ef4` Auto Switch & Apple10 Fallback Guard (`fs-qwk2`, [gdn_kernels.py](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L243-L282), [#L1584-L1885](../packages/fast-shared/src/fast_shared/gdn_kernels.py#L1584-L1885)):** `[OPEN CONJECTURE / KNOWN BREAKPOINT]` Auto-switching `B >= 8` to plain `int8_blk32` dropped live GDN output SQNR by **`-21 dB`** (`min_cos 0.9824`), and Apple10 pure-MLX FP32 `mx.matmul` drifts `6.16e-3` vs. `1.19e-7` fused Metal. Defaulting `B >= 8` to **`int8_ef4`** (Layer-0 FP32) recovers `+20.9..+21.4 dB`, while `_APPLE10_GDN_FALLBACK_MAX_N = 32` fail-closes GPU fallback drift.
- **Grammar `deep_copy()` Preservation (`f6015ae`, [grammar.py](../packages/fast-shared/src/fast_shared/grammar.py#L120-L308), [#L1172-L1200](../packages/fast-shared/src/fast_shared/grammar.py#L1172-L1200)):** `WhitespaceGuardedMatcher.deep_copy()` and `SyncMatcher.deep_copy()` preserve guard wrappers across speculative cloning while sharing the immutable `~512 KiB` `WhitespaceProfile` once across all `B` batch slots.

---

## Section 3: `fast-gemma4` — Cross-Layer KV-Sharing + 3-Tier PLE + Sequential QEP GPTQ + ANE W8A8

`fast-gemma4` spans both dense (`E2B`/`E4B`, 35 layers with `first_kv_shared = 15`, 20 double-wide KV-shared layers) and sparse MoE (`26B-A4B`, parallel dense FFN + `Gemma4SwitchGLU`) Gemma-4 variants, featuring **Sliding-Window + Global Attention**, **Cross-Layer KV-Sharing**, **`k_eq_v` tied keys/values**, **`EarlyExit14`** system-prompt prefill, **3-tier importance-ranked resident PLE**, **MixQuant Sequential Cross-Layer QEP GPTQ**, **Prompt-Lookup Decoding (PLD) + MTP `DraftScan`**, and **Apple Neural Engine (ANE) Hadamard W8A8 FFN offload**.

```mermaid
flowchart TD
    IN4["Input Tokens"] --> EMB4["Embed + FP16 Exact Power-of-2 Residual Scaling + EarlyExit14 System Prefill (L0..L14)"]
    EMB4 --> ATT4{"Layer i vs first_kv_shared"}
    ATT4 -->|"i < first_kv_shared"| KVOWN["KV-Owning SWA / Global Attn (Global: k_eq_v Tied K=V, No V-Proj)"]
    ATT4 -->|"i >= first_kv_shared"| KVSHR["KV-Shared Layer (Reuse Last Same-Type K,V + 2x Double-Wide MLP)"]
    KVOWN --> FFN4{"FFN Path"}
    KVSHR --> FFN4
    FFN4 -->|"Dense / E2B-E4B"| DFFN["GeGLU FFN (MixQuant QEP-GPTQ or Post-Norm Hadamard W8A8 ANE Offload)"]
    FFN4 -->|"MoE 26B-A4B"| MFFN["Parallel Dense FFN + Gemma4SwitchGLU (FP32 Router + per_expert_scale)"]
    DFFN --> PLE4["3-Tier Resident PLE Output Path (I8/Q6 + Q4 + Q2-g64 -> GeGLU -> post_ple_norm)"]
    MFFN --> PLE4
    PLE4 --> SOFT["Logit Softcap alpha*tanh(z/alpha) + PLD N-gram / MTP DraftScan Verification"]
```

### 3.1 SWA + Global Attention + Cross-Layer KV-Sharing + `k_eq_v` + `EarlyExit14` + FP16 Residual Scaling

1. **What the step does:** Layers alternate Sliding-Window Attention (SWA) and Global Attention. Starting at `first_kv_shared` (e.g., layer 15 of 35 on E2B), layers stop projecting new $K, V$ and instead reuse the cached $K, V$ of the most recent KV-owning layer of the same attention type (`_compute_previous_kvs`), freeing capacity for `2×` double-wide MLPs. On global KV-owning layers with `attention_k_eq_v = True`, `v_proj` is omitted and keys serve simultaneously as normalized values. For system prompts, `EarlyExit14` halts prefill immediately after projecting `kv_proj_only` at layer `first_kv_shared - 1`. Finally, `compute_safe_fp16_residual_scales` rescales residual activations by exact negative powers of 2 (down to $2^{-4} = 1/16$) to prevent Layer-13 activations (`215K > 65,504`) from overflowing IEEE-754 FP16, and final logits are bounded by softcapping.
   - Code seams: `_compute_previous_kvs` ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L1472-L1482)), `attention_k_eq_v` fused `[q_proj, k_proj]` ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L2505-L2550)), `EarlyExit14` system-prompt prefill ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L3420-L3475)), FP16 residual scales ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L356-L380)), and logit softcap ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L383-L386)).
2. **Exact math / formula:**
   - **Cross-layer KV-sharing & `EarlyExit14` DAG cutoff:** For any layer $i \ge L_{\mathrm{share}} = \texttt{first\_kv\_shared}$, let $p(i) = \max\{j < L_{\mathrm{share}} : \operatorname{type}(j) = \operatorname{type}(i)\}$. Then:
     $$
     (K_i, V_i) \equiv (K_{p(i)}, V_{p(i)}) \quad \forall i \ge L_{\mathrm{share}}.
     $$
     Consequently, for any prefix token $t \le L_{\mathrm{sys}}$, no future query at $t' > L_{\mathrm{sys}}$ ever reads hidden states $h_t^{(i)}$ for $i \ge L_{\mathrm{share}}$ — stopping system-prompt prefill at $i = L_{\mathrm{share}} - 1$ (and computing only $K, V$, skipping $Q$ and FFN at the boundary layer) is **exact**!
   - **Tied $K = V$ (`k_eq_v`):** On global layers, $V_{\mathrm{raw}} = K_{\mathrm{raw}} = X W_K^\top$, with $K = \operatorname{RoPE}(\operatorname{RMSNorm}(K_{\mathrm{raw}}))$ and $V = \operatorname{RMSNorm}_{\text{no-scale}}(K_{\mathrm{raw}})$, saving 50% of global KV DRAM bandwidth and eliminating $W_V$.
   - **Exact power-of-2 FP16 residual invariance & logit softcap:** Multiplying a normalized residual stream by $c = 2^{-k}$ changes *only* the IEEE-754 exponent field (zero mantissa rounding error!), and because $\operatorname{RMSNorm}(2^{-k} x; \varepsilon \cdot 2^{-2k}) = \operatorname{RMSNorm}(x; \varepsilon)$ by positive 0-homogeneity, scaling $h$ down before Layer 13 eliminates `215K > 65,504` FP16 overflow identically. Logit softcap maps $z \mapsto \alpha \tanh(z / \alpha) \in (-\alpha, \alpha)$.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Computational DAG Pruning (`EarlyExit14`):** Because KV-shared layers $i \ge L_{\mathrm{share}}$ write zero entries to the KV cache, the causal dependency graph from prefix tokens $t \le L_{\mathrm{sys}}$ to suffix tokens $t' > L_{\mathrm{sys}}$ passes *exclusively* through the cut-set $\{K_j, V_j\}_{j < L_{\mathrm{share}}}$. Skipping layers $L_{\mathrm{share}},\dots,L-1$ during system-prompt prefill yields **0.0 ULP bit-identical** downstream suffix logits while cutting system-prompt FLOPs by $> 57\%$ on E2B (15/35 layers, avoiding all 20 double-wide MLPs!).
   - **`[EXACT / PROVED THEOREM]`** **Exact IEEE-754 Binary16 Exponent Scaling:** For any normal FP16 number $x = (-1)^s 2^e (1 + m)$ with $e - k \ge -14$, multiplication by $2^{-k}$ is exact ($0$ rounding error).
   - **`[EXACT / PROVED THEOREM]`** **Strict Logit Boundedness via Softcap:** Since $|\tanh(u)| < 1$, softcap bounds the logit oscillation $\omega = \max z - \min z < 2\alpha$ globally, bounding the Fisher–Rao Hellinger constant $c_H(\omega)$ and preventing softmax overflow.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Upper-layer KV-sharing semantic bottleneck & `EarlyExit14` suffix invalidity:** Sharing KV caches freezes the key/value subspace of all upper layers $i \ge L_{\mathrm{share}}$ to layer $p(i)$'s mid-depth representation, limiting upper-layer attention to *re-querying* mid-depth features with fresh $Q_i$ rather than forming deeper multi-hop key compositions. Crucially, `EarlyExit14` is **strictly invalid** for the *final* prompt token (which must traverse all 35 layers to produce the first next-token logit) and breaks immediately if PLE layers are permuted across the `first_kv_shared` boundary (enforced by the unpermuted prefix invariant in [packager.py](../packages/fast-gemma4/src/fast_gemma4/packager.py#L1111-L1112)).

### 3.2 Per-Layer Embeddings (`PLE`) & 3-Tier Importance-Ranked Resident Quantization

1. **What the step does:** Every layer $i$ injects a token-specific Per-Layer Embedding $e_{t,i} \in \mathbb{R}^{d_{\mathrm{ple}}}$ at the **output** of the FFN block via a gated GeGLU residual branch. Because the full PLE table across all 35 layers and 262K vocabulary is massive (`~1.5 GB` in BF16), `packager.py` ranks layers by sensitivity and packs them permanently resident in DRAM using a **3-tier FP16-scale quantization scheme** (`balanced`: 16×Q6 + 5×Q4 + 14×Q3; `compact`: 14×Q6 + 11×Q4 + 10×Q2; `ultra`: 16×Q6 + 5×Q4 + 14×Q2; `i8_q4_q2`: 14×I8 + 7×Q4 + 14×Q2) while keeping the `EarlyExit14` prefix layers unpermuted.
   - Code seams: PLE output path ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L1485-L1660), [#L3285-L3295](../packages/fast-gemma4/src/fast_gemma4/model.py#L3285-L3295)) and 3-tier importance-ranked resident packer ([packager.py](../packages/fast-gemma4/src/fast_gemma4/packager.py#L1006-L1183)).
2. **Exact math / formula:** Given FFN output $h_{\mathrm{ff}}^{(i)} \in \mathbb{R}^H$ and token embedding $e_{t,i} \in \mathbb{R}^{d_{\mathrm{ple}}}$:
   $$
   h^{(i+1)} = h_{\mathrm{ff}}^{(i)} + \operatorname{RMSNorm}_{\mathrm{post}}\!\Bigl(W_{\mathrm{ple\_proj}}^{(i)} \bigl(\operatorname{GELU}(W_{\mathrm{ple\_gate}}^{(i)} h_{\mathrm{ff}}^{(i)}) \odot e_{t,i}\bigr)\Bigr).
   $$
   Under layer-wise distortion sensitivity $S_i$ (measured via output KL / Hessian trace), bit rates $b_i \in \{8, 6, 4, 3, 2\}$ allocate precision monotonically with $S_i$ (earliest and deepest readout layers receiving `I8`/`Q6`, middle redundant layers receiving `Q4`/`Q2-g64`).
3. **Why it works:**
   - **`[CONDITIONAL / SCALING LAW]`** **Berger reverse water-filling across non-uniform layer sensitivities:** Because PLE tables behave as high-rank token-keyed factual memories with strongly skewed per-layer Fisher sensitivity $S_i$ (typically U-shaped across depth), dedicating 6–8 bits to the top ~14–16 sensitive layers while compressing insensitive middle layers to `Q2-g64` minimizes total KL distortion per byte of resident DRAM, eliminating disk I/O latency on decode.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Associative PLE high-rank floor (SVD / LoRA incompressibility):** Unlike attention or MLP weight matrices (which often have fast-decaying singular values), a token-indexed PLE matrix $E^{(i)} \in \mathbb{R}^{V \times d_{\mathrm{ple}}}$ maps $V \approx 262{,}144$ nearly independent lexical/entity keys into $\mathbb{R}^{d_{\mathrm{ple}}}$, so its singular-value spectrum is **flat** (near full rank $d_{\mathrm{ple}}$; Marchenko–Pastur-like bulk). Consequently, low-rank factorization fails catastrophically — quantization (reducing bits per coordinate rather than rank) is the *only* viable compression axis, and pushing sensitive layers below `Q4` (into `Q2`) directly degrades entity/factual recall.

### 3.3 MixQuant Sequential Cross-Layer QEP GPTQ & `SwitchGLU` MoE (26B-A4B)

1. **What the step does:** Offline weight quantization in `gptq_mlx_packer.py` runs pure-CPU float64 **Sequential Cross-Layer QEP + GPTQ**: for each layer, it accumulates both the unquantized activation covariance $H = X^\top X$ and the cross-covariance $\Delta X^\top \hat{X}$ against the *already-quantized* upstream activations $\hat{X}$, forms an **exact Woodbury** inverse when $N < d_{\mathrm{in}}/2$ (with optional DRQ covariance smoothing), shifts the target weight matrix via **Quantization Error Propagation (QEP)** ($\alpha = 0.25$), and rounds `(scale, bias)` to the exact runtime FP16/BF16 dtype **before** the block-64 Schur-complement Cholesky error update so repacking introduces `repack_max_err == 0.0`. On `26B-A4B`, `Gemma4Router` computes RMSNorm-scaled FP32 routing logits and dispatches a parallel dense FFN + sparse `Gemma4SwitchGLU` (`h1 + h2`).
   - Code seams: Woodbury inverse & DRQ smoothing ([gptq_mlx_packer.py](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L261-L315)), QEP cross-layer weight shift ([gptq_mlx_packer.py](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L394-L469)), runtime-dtype scale/bias rounding + block-64 Schur-Cholesky GPTQ update ([gptq_mlx_packer.py](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L507-L550)), `Gemma4Router` & `Gemma4SwitchGLU` ([model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L697-L830), [#L3270-L3284](../packages/fast-gemma4/src/fast_gemma4/model.py#L3270-L3284)).
2. **Exact math / formula:**
   - **Woodbury Matrix Identity (`N < d_in / 2`):** Writing $H = A^\top A \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{in}}}$ with $A \in \mathbb{R}^{N \times d_{\mathrm{in}}}$ and ridge damping $\lambda > 0$:
     $$
     (A^\top A + \lambda I_{d_{\mathrm{in}}})^{-1} = \lambda^{-1} I_{d_{\mathrm{in}}} - \lambda^{-2} A^\top \bigl(I_N + \lambda^{-1} A A^\top\bigr)^{-1} A.
     $$
   - **QEP Cross-Layer Error Correction:** Let $\Delta X = X - \hat{X}$ be the activation drift accumulated from quantizing all upstream layers, and $\hat{H} = \hat{X}^\top \hat{X}$. Minimizing $\|W_0 X^\top - W \hat{X}^\top\|_F^2 + \lambda_{\mathrm{qep}}\|W - W_0\|_F^2$ yields the closed-form damped target ($\alpha = 0.25$):
     $$
     W_{\mathrm{opt}} = W_0 - \alpha\, W_0 (\Delta X^\top \hat{X})\bigl(\hat{H} + \lambda_{\mathrm{qep}} I\bigr)^{-1}.
     $$
   - **Block-64 Cholesky / Schur-Complement GPTQ (OBQ / Frantar et al. 2022):** Let $U = \operatorname{chol}\bigl((\hat{H} + \lambda I)^{-1}\bigr)^\top$ be upper-triangular ($U^\top U = (\hat{H} + \lambda I)^{-1}$). Quantizing column $j$ to $\hat{w}_j = \operatorname{dequant}_{\mathrm{fp16}}(\operatorname{quant}(w_j))$ with exact runtime-dtype `(scale, bias)` incurs error $e_j = (w_j - \hat{w}_j) / U_{jj}$ and updates remaining columns $B = \{j+1,\dots,d_{\mathrm{in}}\}$ via the exact optimal Lagrange step:
     $$
     W_{:, B} \;\leftarrow\; W_{:, B} - e_j\, U_{j, B}.
     $$
   - **Parallel Dense + Sparse MoE (`26B-A4B`):**
     $$
     p = \operatorname{TopK}\!\Bigl(\operatorname{softmax}_{\mathrm{fp32}}\!\bigl(W_{\mathrm{router}}\,\operatorname{RMSNorm}(x, s \cdot H^{-1/2})\bigr)\Bigr), \qquad y = \operatorname{FFN}_{\mathrm{dense}}(x) + \sum_{e \in \operatorname{TopK}} \bigl(p_e \cdot \gamma_e\bigr)\,\operatorname{SwitchGLU}_e(x).
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Woodbury Identity + Optimal Brain Quantizer (OBQ) KKT Theorem:** The Woodbury formula is an exact matrix identity reducing inversion cost from $O(d_{\mathrm{in}}^3)$ to $O(N^2 d_{\mathrm{in}} + N^3)$ in float64 with identical output. For quadratic loss $\mathcal{L}(W) = \frac{1}{2}\operatorname{tr}\bigl((W - W_{\mathrm{opt}})\hat{H}(W - W_{\mathrm{opt}})^\top\bigr)$, fixing column $j$ to $\hat{w}_j$ and solving the KKT system over columns $B$ proves that $\Delta W_{:, B} = -\frac{w_j - \hat{w}_j}{[\hat{H}^{-1}]_{jj}} [\hat{H}^{-1}]_{j, B}$ is the **unique global minimizer** of residual layerwise MSE; factoring $\hat{H}^{-1} = U^\top U$ updates columns in exact block-64 Schur complements. Rounding `(scale, bias)` to FP16 *before* forming $e_j$ forces subsequent columns to absorb the scale-rounding error too, proving `repack_max_err == 0.0`.
   - **`[CONDITIONAL / SCALING LAW]`** **Cross-layer drift compensation via QEP ($\alpha = 0.25$):** Standard layer-independent GPTQ assumes $\hat{X} = X$, causing quantization error to compound multiplicatively across 35+ layers. Damping QEP by $\alpha = 0.25$ cancels first-order upstream drift without overfitting finite calibration sets ($N$ tokens).
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Calibration-set overfitting & non-convex cross-layer Hessian coupling:** When calibration tokens $N \ll d_{\mathrm{in}}$ (e.g., $N = 128$ vs. $d_{\mathrm{in}} = 6144$), $\hat{H}$ is rank-deficient and relies entirely on ridge damping $\lambda$ and DRQ smoothing; setting $\alpha \to 1$ in QEP overfits the calibration distribution and degrades OOD perplexity. Moreover, GPTQ minimizes a *local* layerwise $\ell_2$ proxy rather than end-to-end KL (Paper #2 Theorem 1), and on `26B-A4B`, quantizing `Gemma4Router` would immediately hit the $3\,\text{dB/bit}$ router-flip wall, hence its FP32 matmul guard (`model.py#L722-L731`).

### 3.4 Prompt-Lookup Decoding (PLD), MTP `DraftScan` & ANE Hadamard W8A8 FFN Offload

1. **What the step does:** `fast-gemma4` accelerates generation with two complementary lossless drafters — **Prompt-Lookup Decoding (PLD)** matching trailing 3-gram/2-gram suffixes (`t3`/`t2`) in the prompt/history, and chip-gated **MTP `DraftScan`** (`B = 1` on M5, `B <= 4` on M4). Separately, `ane_ffn.py` offloads dense GeGLU FFNs to the **Apple Neural Engine (ANE)** using post-norm block-128/512 Walsh–Hadamard rotations for `W8A8` quantization plus an FP16-safe `tanh` clamp `[-10, 10]`.
   - Code seams: PLD (`t3`/`t2`) ([speculative.py](../packages/fast-gemma4/src/fast_gemma4/speculative.py#L33-L162)), `MtpDrafter` & `DraftScan` ([mtp_drafter.py](../packages/fast-gemma4/src/fast_gemma4/mtp_drafter.py#L96-L200)), and `prepare_ffn_w8a8_weights` + FP16 `tanh` clamp ([ane_ffn.py](../packages/fast-shared/src/fast_shared/ane_ffn.py#L73-L250)).
2. **Exact math / formula:**
   - **Post-norm block-Hadamard equivalence for W8A8 FFN ([ane_ffn.py](../packages/fast-shared/src/fast_shared/ane_ffn.py#L172-L230)):** With $\mathcal{H} = I_{H/m} \otimes H_m$ ($m \in \{128, 512\}$, $\mathcal{H}^\top \mathcal{H} = I_H$) inserted between RMSNorm output $\hat{x}$ and `gate_proj`/`up_proj`:
     $$
     W_{\mathrm{gate}} \hat{x} = \bigl(W_{\mathrm{gate}} \mathcal{H}^\top\bigr)\bigl(\mathcal{H} \hat{x}\bigr), \qquad W_{\mathrm{up}} \hat{x} = \bigl(W_{\mathrm{up}} \mathcal{H}^\top\bigr)\bigl(\mathcal{H} \hat{x}\bigr).
     $$
     Both the rotated activation $\mathcal{H}\hat{x}$ and offline-rotated weights $W \mathcal{H}^\top$ become Gaussian-like and outlier-free before INT8 symmetric quantization on ANE. Inside approximate GELU $\frac{1}{2} u \bigl(1 + \tanh(\sqrt{2/\pi}(u + 0.044715 u^3))\bigr)$, clamping the $\tanh$ argument to $[-10, 10]$ ([ane_ffn.py](../packages/fast-shared/src/fast_shared/ane_ffn.py#L144-L149)) prevents $u^3$ from overflowing FP16 (`65,504` at $|u| > 40.3$).
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Orthogonal Invariance & Exact FP16 Saturation of $\tanh$:** Because $\tanh(10) = 1 - 4.12 \times 10^{-9}$, in IEEE-754 FP16 (machine epsilon $2^{-10} \approx 9.77 \times 10^{-4}$), $\operatorname{fp16}(\tanh(x)) \equiv \operatorname{sign}(x) \cdot 1.0$ **identically** for every $|x| \ge 5.0$. Clamping the argument to $[-10, 10]$ therefore introduces **0.0 ULP error** in FP16 while completely eliminating `NaN` from $\sinh(\infty)/\cosh(\infty)$!
   - **`[EXACT / PROVED THEOREM]`** **Lossless PLD / MTP speculative verification:** Both PLD n-gram drafts and MTP drafts pass through exact target-model rejection/greedy verification, preserving the exact target distribution.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Down-projection non-invariance & PLD zero-overlap tasks:** Because $\operatorname{GeGLU}(a, b) = \operatorname{GELU}(a) \odot b$ is coordinatewise nonlinear, $\mathcal{H}$ cannot be pushed past GeGLU into `down_proj` without inserting an explicit runtime Hadamard transform between GeGLU and `down_proj`. Separately, PLD yields high acceptance only on copy-heavy tasks (RAG, editing, code refactoring) and falls to near-zero acceptance on creative or math synthesis.

### 3.5 2026-12-08 Upgrades: V-Only `k_eq_v` Online 25% RoPE, `D=512` Zero-Trig `SketchKVCacheD512`, GPTQ Ridge `0.20`, `PROUD` LoRA & `PrefixTree`

- **Single-Buffer V-Only `k_eq_v` Global KV Cache + Online 25% RoPE (`fs-eats`, [kernels.py](../packages/fast-gemma4/src/fast_gemma4/kernels.py#L2127-L2711), [model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L4201-L4376)):** `[EXACT / PROVED THEOREM]` Because Gemma-4 global layers tie `k_eq_v` with partial 25% RoPE (`rotary_dims = 128` of `D = 512`, `inv_freq[64:] == 0`), storing only normalized $V_t$ and reconstructing $K_t = \operatorname{RoPE}_t(w_{\mathrm{kn}} \odot V_t)$ inline (`VarA_v3c_T8`) cuts global KV RAM **-50%** and runs **`2.04×`** faster than BF16 (`1.33×` `kv_i8`, `-21.5%` RMSE).
- **`D=512` Zero-Trig `Defl496-Q4-64B` `SketchKVCacheD512` & `O(K)` Vocab Fallback (`fs-ivu0`, `fs-9pxn`, Paper #3 Thms. 4–5, [kv_sketch.py](../packages/fast-shared/src/fast_shared/kv_sketch.py#L3234-L4531), [model.py](../packages/fast-gemma4/src/fast_gemma4/model.py#L3053-L3133)):** `[EXACT / PROVED THEOREM]` Because `82.1%–99.0%` of Gemma-4 $D=512$ key energy sits in the unrotated NoPE subspace, omitting online RoPE trig in Stage-1 sketch scoring inflates variance by at most `1.0013×–1.153×` (`64 B/key`, `k_total >= 512`, **`5.57×`** vs. `ns=32 kv_i8`, 100% 32K MQAR).
- **GPTQ Ridge `0.20`, `N_cal >= K` Guard, Mixed-Bit `Gemma4SwitchGLU`, `PROUD` Adapters & `PrefixTree` (`fs-s7j4`, `fs-t5vl`, `fs-oskt`, `fs-c3tf`, `fs-r1ff`, `fs-n0xa`):** [gptq_mlx_packer.py](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L29-L69), [#L339-L410](../packages/fast-shared/src/fast_shared/gptq_mlx_packer.py#L339-L410) raises default Hessian ridge damping to `0.20` with `N_cal < K` nullspace warning and `FP16_SCALE_MAX_ABS = 32768.0` auto-BF16 fallback; [subspace_adapter.py](../packages/fast-shared/src/fast_shared/subspace_adapter.py#L59-L525) adds FP64 `PROUD` whitened bases ($P^\top(C+\rho I)P = I$, Table S24 $\le 5\times 10^{-4}$), `0.95`-energy nullspace projection $P_\perp$, and `0.15` RMS residual clamping; [engine.py](../packages/fast-gemma4/src/fast_gemma4/engine.py#L483-L586) ports `fast_shared.PrefixTree` + 9/9 `decode_fn` loop-breaker sites + `SyncMatcher.deep_copy()` ([per_doc_grammar.py](../packages/fast-gemma4/src/fast_gemma4/per_doc_grammar.py#L114-L121)).

---

## Section 4: `fast-ocr` — NaViT Dynamic-Resolution OvisOCR3 + Multi-Tier ANE/Confidence Routing

`fast-ocr` combines Apple Vision (ANE) pre-analysis, a NaViT-style dynamic-resolution **OvisOCR3** (`Qwen3.5-VL` vision-language) encoder/decoder with 2D ViT RoPE + $2 \times 2$ patch merging + 3D interleaved M-RoPE, **sliding-window localized token confidence (`min_window_margin`, `min_window_logprob`, `p05`)**, **Hamming-1 / digit-stem numeric recovery**, continuous rolling batching, and a **structural-motif loop breaker**.

```mermaid
flowchart TD
    IMG["Raw Document Image"] --> AV["Apple Vision ANE Pre-Pass (Orientation Vector Sum + Line Height + Digit Anchors)"]
    AV --> RT["Adaptive Pixel-Budget Router (s = clip(h_target/h_line, 0.25, 1.0), 3.15M vs 8.39M)"]
    RT --> VIT["NaViT Patch Embed (3D Conv = 2D GEMM + Bilinear 4-Corner PosEmbed + 2D RoPE + 2x2 Merger)"]
    VIT --> DEC["Qwen3.5 Hybrid GDN + Full-Attn Decoder (3D Interleaved M-RoPE + Continuous Rolling Batch)"]
    DEC --> CONF["LogprobConfidence (Sliding Window w=16: min_window_margin, min_window_logprob, p05)"]
    CONF -->|"Low Confidence Trigger"| ZOOM["Confidence-Gated Zoom Re-Scan (Higher Pixel Budget)"]
    CONF -->|"Missing Digit Anchor"| NUM["Digit-Stem & Hamming-1 Filtered Numeric Recovery"]
    DEC --> LOOP["Structural-Motif Loop Breaker"]
```

### 4.1 OvisOCR3 Visual Tokenization: NaViT `max_pixels`, Bilinear PosEmbed, 2D/3D M-RoPE & $2 \times 2$ Merger

1. **What the step does:** Before visual encoding, `smart_resize_qwen` snaps image dimensions $(H, W)$ to multiples of `factor = 32` ($16 \times 2$ patch-by-merger stride) under a dynamic pixel cap `max_pixels` chosen from Apple Vision's measured text line height (`3.15M` pixels standard, `8.39M` for `tiny_font_scan`). Patches are embedded by an exact 2D GEMM equivalent to the 3D spatio-temporal convolution, combined with bilinear 4-corner interpolated positional embeddings and 2D spatial RoPE inside the ViT, downsampled $4\times$ by a $2 \times 2$ `VisionPatchMerger`, and indexed in the LLM via 3D interleaved M-RoPE.
   - Code seams: `smart_resize_qwen` ([vision_preprocess.py](../packages/fast-shared/src/fast_shared/vision_preprocess.py#L154-L200)), adaptive `max_pixels` & line-height scaling ([region_router.py](../packages/fast-ocr/src/fast_ocr/region_router.py#L94-L177)), 2D ViT RoPE ([qwen35_vision.py](../packages/fast-shared/src/fast_shared/qwen35_vision.py#L69-L187)), bilinear 4-corner pos-embed ([qwen35_vision.py](../packages/fast-shared/src/fast_shared/qwen35_vision.py#L190-L202), [#L650-L676](../packages/fast-shared/src/fast_shared/qwen35_vision.py#L650-L676)), 3D-conv $\equiv$ 2D GEMM & `VisionPatchMerger` ([qwen35_vision.py](../packages/fast-shared/src/fast_shared/qwen35_vision.py#L217-L305)), and 3D interleaved M-RoPE ([qwen35_vision.py](../packages/fast-shared/src/fast_shared/qwen35_vision.py#L755-L860), [mrope.py](../packages/fast-ocr/src/fast_ocr/mrope.py#L1-L15)).
2. **Exact math / formula:**
   - **Aspect-preserving NaViT pixel-budget projection (`smart_resize_qwen`):** Given $(H, W)$, stride $f = 32$, and budget $P_{\max}$:
     $$
     \beta = \sqrt{\frac{H W}{P_{\max}}} \quad (\text{if } H W > P_{\max}), \qquad H' = f \left\lfloor \frac{H}{\beta f} \right\rfloor, \qquad W' = f \left\lfloor \frac{W}{\beta f} \right\rfloor.
     $$
     With median detected glyph line height $h_{\mathrm{line}}$, `region_router.py` computes target scale $s = \operatorname{clip}(h_{\mathrm{target}} / h_{\mathrm{line}}, 0.25, 1.0)$ so glyph stroke width stays above the Nyquist patch resolution.
   - **Bilinear 4-corner positional interpolation:** For continuous grid coordinates $(y, x) \in [0, G-1]^2$ with floor indices $(y_0, x_0)$ and fractional offsets $(d_y, d_x) \in [0, 1)^2$:
     $$
     P(y, x) = (1-d_y)(1-d_x)P_{y_0, x_0} + (1-d_y)d_x P_{y_0, x_1} + d_y(1-d_x)P_{y_1, x_0} + d_y d_x P_{y_1, x_1}.
     $$
   - **2D ViT RoPE + $2 \times 2$ Merger:** Splitting head dim $d_h$ into equal $(H, W)$ halves gives $R_{2\mathrm{D}}(r, c) = R(r) \oplus R(c)$, so attention scores depend purely on $(\Delta r, \Delta c)$. The $2 \times 2$ merger concatenates 4 adjacent patch embeddings $\mathbb{R}^{4 d_v} \to \mathbb{R}^{H_{\mathrm{llm}}}$, reducing LLM sequence length by $4\times$ (and full-attention FLOPs by $16\times$).
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact 3D-Conv $\leftrightarrow$ 2D-GEMM isomorphism & Nyquist glyph sampling:** Because patch extraction has stride equal to kernel size $(2, 16, 16)$ (non-overlapping tiles), unfolding patches into rows of $X_{\mathrm{patch}} \in \mathbb{R}^{N_p \times 1536}$ makes `Conv3D(X, W)` algebraically identical to $X_{\mathrm{patch}} W_{\mathrm{flat}}^\top$ (zero im2col duplication). By the **Shannon–Nyquist sampling theorem**, resolving fine serif/digit strokes of characteristic spacing $\delta$ requires pixel spacing $\le \delta / 2$, justifying line-height-adaptive `max_pixels` (`8.39M` on tiny-font scans) instead of fixed downsampling.
   - **`[EXACT / PROVED THEOREM]`** **2D/3D relative translation invariance:** Just as in Section 1.7, block-diagonal RoPE over $(r, c)$ and $(T, H, W)$ preserves exact relative spatial offsets across arbitrary dynamic aspect ratios.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Sub-patch aliasing & extreme aspect-ratio quantization:** Even at `8.39M` pixels, micro-print denser than ~4 px/stroke suffers irreversible low-pass aliasing before the ViT sees it, and extreme aspect ratios ($W/H > 200$) cause integer rounding to multiples of $f = 32$ to distort aspect ratio sharply. Meanwhile, $2 \times 2$ spatial merging collapses $32 \times 32$ source pixels into one LLM token, creating a spatial resolution bottleneck on densely packed multi-column tables unless zoomed.

### 4.2 Multi-Tier ANE Orientation, Localized Token Margin Routing, Numeric Recovery & Loop Breaking

1. **What the step does:** Apple Vision (ANE) estimates page orientation by taking a weighted vector sum of detected line-box orientation vectors (`apple_vision.py`), supplies independent digit anchors, and feeds into OvisOCR3's post-decode confidence analyzer `LogprobConfidence`, which tracks **sliding-window** (`w = 16`) `min_window_logprob` and `min_window_margin` alongside the 5th percentile `p05`. Pages triggering `p05 <= -0.15`, `min_window_logprob <= -0.20`, or `min_window_margin <= 2.0` escalate to a higher-resolution zoom re-scan; missing numeric fields undergo **digit-stem + Hamming-1 filtered recovery** against Apple Vision anchors; and decoding runs with continuous rolling batching plus the structural-motif loop breaker.
   - Code seams: Apple Vision orientation vector sum ([apple_vision.py](../packages/fast-ocr/src/fast_ocr/apple_vision.py#L141-L180)), `LogprobConfidence` sliding window $w = 16$ ([types.py](../packages/fast-ocr/src/fast_ocr/types.py#L168-L300)), confidence-gated zoom & Hamming-1 digit-stem numeric recovery ([numeric_recovery.py](../packages/fast-ocr/src/fast_ocr/numeric_recovery.py#L27-L280)), and rolling batch + loop breaker ([ovis_engine.py](../packages/fast-ocr/src/fast_ocr/ovis_engine.py#L743-L860), [#L1581-L1822](../packages/fast-ocr/src/fast_ocr/ovis_engine.py#L1581-L1822)).
2. **Exact math / formula:**
   - **Circular-statistics orientation estimator (`apple_vision.py#L141-L180`):** Given line bounding boxes with baseline direction vectors $u_k = (\cos\theta_k, \sin\theta_k)$ and text-length weights $w_k$, the Fréchet circular mean direction is:
     $$
     \hat{\theta} = \operatorname{atan2}\!\left(\sum_k w_k \sin\theta_k,\; \sum_k w_k \cos\theta_k\right),
     $$
     snapped to $\{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ when the resultant length $R = \frac{\|\sum_k w_k u_k\|_2}{\sum_k w_k}$ exceeds confidence threshold.
   - **Localized uncertainty (Sliding-Window Margin & Log-Prob, `types.py#L214-L300`):** Let $m_t = z_t^{(1)} - z_t^{(2)}$ be the top-1 vs. top-2 logit margin and $\ell_t = \log p(y_t \mid y_{<t}, I)$. Over all contiguous windows of width $w = 16$:
     $$
     \mathrm{min\_window\_margin} = \min_{1 \le t \le T - w + 1} \frac{1}{w}\sum_{j=t}^{t+w-1} m_j, \qquad \mathrm{min\_window\_logprob} = \min_{1 \le t \le T - w + 1} \frac{1}{w}\sum_{j=t}^{t+w-1} \ell_j.
     $$
   - **Exact margin-to-probability lower bound:** For any categorical distribution with top-2 logit gap $m_t = z_t^{(1)} - z_t^{(2)} > 0$:
     $$
     \frac{p_t^{(1)}}{p_t^{(2)}} = e^{m_t} \quad \Longrightarrow \quad m_t = 2.0 \implies \frac{p_t^{(1)}}{p_t^{(2)}} = e^2 \approx 7.39 \quad \text{(odds ratio } \ge 7.4:1 \text{)}.
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Circular Mean MLE (von Mises Distribution) & Localized Failure Sensitivity:** On $S^1$, $\operatorname{atan2}(\sum w_k \sin\theta_k, \sum w_k \cos\theta_k)$ is the exact MLE of the von Mises mean angle and avoids the $0^\circ / 360^\circ$ wrap-around discontinuity of linear angle averaging. Meanwhile, page-averaged perplexity $\frac{1}{T}\sum_{t=1}^T \ell_t$ dilutes a blurred 16-token invoice total inside a 1,000-token crisp page by $16/1000 = 1.6\%$; taking $\min_t$ over $w = 16$ windows preserves $O(1)$ signal-to-noise regardless of page length $T$.
   - **`[CONDITIONAL / SCALING LAW]`** **Cross-engine conditional error independence:** Apple Vision (CNN/CTC line recognizer on ANE) and OvisOCR3 (autoregressive ViT-LLM on GPU) have weakly correlated failure modes on isolated digits (e.g., hallucinated/dropped digits vs. OCR substitution). Requiring both a digit-stem mismatch and Hamming distance $\le 1$ filters false positives while catching dropped/single-digit misreads (`numeric_recovery.py#L50-L106`).
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Confident VLM hallucinations & miscalibrated margin:** Autoregressive VLMs can hallucinate plausible numbers or boilerplate prose with *high* logit margin ($m_t \gg 2.0$, $p_t \approx 0.99$) on completely smudged ink — a classic **overconfident OOD failure** invisible to `LogprobConfidence` alone (mitigated only where Apple Vision anchors disagree). Likewise, mixed-orientation pages (e.g., sideways margin stamps + horizontal body text) shrink resultant length $R$, and Hamming-1 numeric filtering cannot recover multi-digit transpositions or missing multi-digit numbers when Apple Vision also misses the region.

---

## Section 5: Embedding & Vector Retrieval Stack (`fast-bge-small`, `fast-embeddinggemma-2`, `fast-pplx`, `.vpack v3`)

The retrieval stack pairs three complementary embedding backbones — **`fast-bge-small`** (BERT-small 384d, ANE W8A16 + Metal GPU, [gpu.py](../packages/fast-bge-small/src/fast_bge_small/gpu.py#L71-L100), [engine.py](../packages/fast-bge-small/src/fast_bge_small/engine.py#L1-L100)), **`fast-embeddinggemma-2`** (24-layer $H=512$, 768d MRL-trained bidirectional Gemma with full attention at layers `{5, 11, 17, 23}`, [gpu.py](../packages/fast-embeddinggemma-2/src/fast_embeddinggemma_2/gpu.py#L23-L27)), and **`fast-pplx`** (12-layer hybrid Qwen3.5 GDN + bidirectional Full Attention every 2 layers, 1024d, [gpu.py](../packages/fast-pplx/src/fast_pplx/gpu.py#L1-L16)) — with **Matryoshka Representation Learning (`MRL`)**, **Bi-Encoder Dense vs. ColBERT-style `MaxSim`**, the **`.vpack v3` lattice/binary codec hierarchy**, **exact FP16 GPU reranking**, and **Hybrid Dense + BM25 Reciprocal Rank Fusion**.

```mermaid
flowchart TD
    DOC["Documents & Queries"] --> ENC["Backbones: BGE-small (384d) / EmbeddingGemma-2 (768d MRL) / PPLX (1024d GDN+Attn)"]
    ENC --> MRL["MRL Nested-Prefix Truncation + L2 Renorm (Guarded by is_mrl_trained)"]
    MRL --> CTR["Sabin-Gray Unit-Sphere Centering (x - mu) + 2-Pass Block-128 FWHT (fwht128x2)"]
    CTR --> CODEC{".vpack v3 Codec Hierarchy"}
    CODEC -->|"1 bpw"| GW["gw1b_fwht (Goemans-Williamson + 4-Bit RaBitQ Query Planes)"]
    CODEC -->|"1 bpw / LUT"| PQ["pq4d_c16 (4D Shared 16-Centroid PQ + L2-Folded ADC LUT)"]
    CODEC -->|"2 bpw"| E8["e8_2b (8D E8 Conway-Sloane Coset Quantizer, Paper #1 Certified)"]
    CODEC -->|"2.66 bpw"| L5["l5_r4 (32D L5 Non-Unimodular eBCH Lattice, Paper #4 Breaks Zador)"]
    GW --> BYP{"eff_r >= n_vecs?"}
    PQ --> BYP
    E8 --> BYP
    L5 --> BYP
    BYP -->|"Yes (Small Corpus)"| EX["Exact FP16 GPU Rerank Bypass"]
    BYP -->|"No (Large Corpus)"| RR["Top-R Candidate Rerank (Exact FP16 Dot / ColBERT MaxSim)"]
    EX --> FUSE["Hybrid Dense + BM25 Fusion (RRF or Linear Interpolation)"]
    RR --> FUSE
```

### 5.1 Matryoshka Representation Learning (`MRL`) & Bi-Encoder Dense vs. ColBERT-Style `MaxSim`

1. **What the step does:** For MRL-trained encoders (`is_mrl_trained = True`, e.g., `EmbeddingGemma-2` 768d $\to$ 512d/256d/128d), `truncate_and_normalize` slices the leading $m \le D$ coordinates and re-normalizes to the unit sphere $S^{m-1}$. Multi-chunk / late-interaction retrieval supports both single-vector dense cosine similarity and ColBERT/window-level **`MaxSim`** (`maxsim`, `hybrid`, `top2_mean`, `mean`).
   - Code seams: `truncate_and_normalize` & `is_mrl_trained` guard ([embeddings.py](../packages/fast-shared/src/fast_shared/embeddings.py#L267-L308)), `retrieval_index.py` multi-window/ColBERT `MaxSim` ([retrieval_index.py](../packages/fast-shared/src/fast_shared/retrieval_index.py#L217-L321)), and `.vpack v3` `MaxSim` aggregation ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L2040-L2056)).
2. **Exact math / formula:**
   - **MRL nested-prefix projection:** Given unit vector $x \in S^{D-1}$ trained under nested multi-scale contrastive loss $\mathcal{L}_{\mathrm{MRL}} = \sum_{m \in \mathcal{M}} w_m \mathcal{L}_{\mathrm{InfoNCE}}\bigl(\Pi_m(x)/\|\Pi_m(x)\|_2\bigr)$:
     $$
     \hat{x}_{:m} = \frac{(x_1, \dots, x_m)}{\sqrt{\sum_{i=1}^{m} x_i^2}} \in S^{m-1}.
     $$
   - **Bi-Encoder Dense vs. Late-Interaction `MaxSim`:** For query token/window set $Q = \{q_1,\dots,q_{n_q}\} \subset S^{D-1}$ and document set $D = \{d_1,\dots,d_{n_d}\} \subset S^{D-1}$:
     $$
     S_{\mathrm{dense}}(q, d) = \langle q, d \rangle, \qquad S_{\mathrm{MaxSim}}(Q, D) = \sum_{i=1}^{n_q} \max_{1 \le j \le n_d} \langle q_i, d_j \rangle.
     $$
3. **Why it works:**
   - **`[CONDITIONAL / SCALING LAW]`** **Nested Eckart–Young / PCA-like energy concentration under MRL training:** Training with simultaneous InfoNCE losses on prefixes $m \in \{128, 256, 512, 768\}$ forces principal semantic variance into leading coordinates (analogous to ordered principal components), enabling $O(D/m)$ storage and compute savings with negligible NDCG drop — **strictly conditional** on MRL training (`is_mrl_trained = True`).
   - **`[EXACT / PROVED THEOREM]`** **Piecewise-linear convex expressivity of `MaxSim` vs. rank-1 bi-encoder bottleneck:** A single-vector bi-encoder maps every document to a single point $d \in \mathbb{R}^D$, limiting retrieval score functions to linear functionals $q \mapsto \langle q, d \rangle$ (a single half-space in $\mathbb{R}^D$). By contrast, $S_{\mathrm{MaxSim}}(Q, D)$ computes a sum of support functions $h_{\operatorname{conv}(D)}(q_i) = \max_{d \in D} \langle q_i, d \rangle$, representing arbitrary convex polytope intersections across query facets without requiring quadratic cross-encoder inference over $(Q, D)$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Non-MRL truncation collapse & `MaxSim` non-metricity:** Truncating a non-MRL encoder (e.g., `fast-bge-small` where variance is spread isotropically across all 384 dims) destroys recall linearly in $m/D$, which is why `embeddings.py#L267-L308` explicitly guards truncation behind `is_mrl_trained`. Moreover, `MaxSim` is asymmetric ($S_{\mathrm{MaxSim}}(Q, D) \neq S_{\mathrm{MaxSim}}(D, Q)$) and violates the triangle inequality, so metric-tree pruning (ball trees / HNSW triangle bounds) does not directly apply to set-level `MaxSim` without token-level posting lists.

### 5.2 `.vpack v3` Common Front-End: Sabin–Gray Unit-Sphere Centering & 2-Pass Block-128 FWHT

1. **What the step does:** Before invoking any `.vpack v3` codec, all unit-norm corpus vectors $d \in S^{D-1}$ and queries $q \in S^{D-1}$ are mean-centered by the corpus centroid $\mu = \frac{1}{N}\sum d_i$ and orthogonally rotated by **`fwht128x2`** (two passes of block-128 Walsh–Hadamard transform interleaved with deterministic Rademacher sign flips $r_1, r_2 \in \{\pm 1\}^D$ and cross-block strided permutation).
   - Code seams: Sabin–Gray unit-sphere identity ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L8-L10)), `fwht128x2` ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L226-L273)), and `prepare_queries_cpu` ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1820-L1836)).
2. **Exact math / formula:** For any $q, d \in S^{D-1}$ ($\|q\|_2 = \|d\|_2 = 1$) and arbitrary shift $\mu \in \mathbb{R}^D$, expanding $\|q - d\|_2^2 = \|(q - \mu) - (d - \mu)\|_2^2 = 2 - 2\langle q, d \rangle$ yields the **exact Sabin–Gray unit-sphere centering identity**:
   $$
   \langle q, d \rangle = \underbrace{\left(1 - \frac{1}{2}\|q - \mu\|_2^2\right)}_{q_{\mathrm{const}}} \;-\; \underbrace{\frac{1}{2}\|d - \mu\|_2^2}_{\text{stored per doc}} \;+\; \langle \mathcal{R}(q - \mu),\, \mathcal{R}(d - \mu) \rangle,
   $$
   where $\mathcal{R} = \mathcal{H}_{128}\, D_{r_2}\, \Pi_{\mathrm{mix}}\, \mathcal{H}_{128}\, D_{r_1} \in O(D)$ is strictly orthogonal ($\mathcal{R}^\top \mathcal{R} = I_D$).
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Euclidean Polarization & Orthogonal Invariance:** The Sabin–Gray identity holds with **zero approximation error** for every $\mu \in \mathbb{R}^D$, cleanly eliminating the anisotropic mean-cone offset $\langle \mu, \mu \rangle$ of embedding spaces (the "narrow cone effect" of Transformer embeddings) *without* storing any separate $\langle q, \mu \rangle$ cross-term! And because $\mathcal{R} \in O(D)$, inner products and Euclidean norms are preserved exactly while coordinates become nearly i.i.d. isotropic Gaussian.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Post-centering isotropy eliminates Rank-1 cone deflation gain on dense embeddings (Paper #3 Negative Boundary):** Unlike LLM attention keys (which retain a strong multiplicative radial cone even after centering), Paper #3 explicitly proved and measured that L2-normalized dense embeddings become nearly isotropic after subtracting $\mu$ (residual cone asymmetry only `0.17%–0.90%`), so rank-1 axial deflation yields zero improvement over Sabin–Gray centering + `fwht128x2` (`KILL` in Paper #3).

### 5.3 `.vpack v3` Codec 1 (`gw1b_fwht`): Goemans–Williamson Rounding + 4-Bit RaBitQ Query Planes

1. **What the step does:** Stores only 1 sign bit per rotated coordinate of $d_c = \mathcal{R}(d - \mu)$ plus FP16 norm $\|d - \mu\|_2$. Queries are scored either symmetrically via Hamming popcount + Goemans–Williamson $\cos(\pi h / D)$ or asymmetrically via **4-bit RaBitQ query bitplanes** on the odd symmetric grid $\{-15, -13, \dots, +13, +15\}$ using pure bitwise `AND` + `popcount` — requiring zero index rebuild and zero trig calls.
   - Code seams: `quantize_query_4bit_planes_cpu` / `_mlx` ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1839-L1895)), `gw1b_4bq_score_dense_cpu` ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1898-L1964)), and symmetric GW scoring ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1935-L1964)).
2. **Exact math / formula:**
   - **Goemans–Williamson (1995) random hyperplane identity:** For isotropic random hyperplane signs $b_q = \mathbf{1}[q_{\mathrm{rot}} \ge 0],\, b_d = \mathbf{1}[d_{\mathrm{rot}} \ge 0]$ with Hamming distance $h = \operatorname{popcount}(b_q \oplus b_d)$:
     $$
     \mathbb{P}\bigl(\operatorname{sign}(q_{\mathrm{rot}, i}) \neq \operatorname{sign}(d_{\mathrm{rot}, i})\bigr) = \frac{\arccos\bigl(\cos\theta(q_c, d_c)\bigr)}{\pi} \;\Longrightarrow\; \widehat{\cos\theta} = \cos\!\left(\frac{\pi h}{D}\right).
     $$
   - **4-bit RaBitQ asymmetric inner product (`vpack_compressed.py#L1839-L1932`):** Quantize $q_{\mathrm{rot}, i} \approx \delta (2 k_i - 15)$ with $k_i = \sum_{p=0}^{3} 2^p b_{q, p, i} \in \{0,\dots,15\}$ and $\delta = \|q_{\mathrm{rot}}\|_\infty / 15$. Representing $d_{\mathrm{rot}} \approx \|d_c\|_2 \sqrt{\frac{\pi}{2 D}}\,(2 b_d - 1)$ (since $\mathbb{E}|Z| = \sqrt{2/\pi}$ for $Z \sim \mathcal{N}(0, 1)$) gives the exact bitplane inner product:
     $$
     \langle q_{\mathrm{rot}},\, \hat{d}_{\mathrm{rot}} \rangle = \delta\, \|d_c\|_2 \sqrt{\frac{\pi}{2 D}} \left(\sum_{p=0}^{3} 2^{p+1} \bigl(2\,\operatorname{popcount}(b_{q,p} \mathbin{\&} b_d) - \operatorname{popcount}(b_{q,p})\bigr) - 15\bigl(2\,\operatorname{popcount}(b_d) - D\bigr)\right).
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Grothendieck / Goemans–Williamson Arc-Cosine Identity & Exact Bitplane Linearity (Gao–Long RaBitQ 2024):** The 4-bit decomposition $2 k_i - 15 = \sum_{p=0}^3 2^{p+1} b_{q,p,i} - 15$ is an exact integer identity, converting a floating-point matrix-vector multiply over 1-bit database codes into 4 bitwise `AND` + `popcount` instructions while eliminating query-side 1-bit quantization noise (cutting angular MSE roughly in half relative to symmetric 1-bit Hamming!).
   - **`[CONDITIONAL / SCALING LAW]`** **Gaussian radial expectation factor $\sqrt{\pi / (2 D)}$:** Holds asymptotically as $D \to \infty$ after `fwht128x2` rotation makes coordinates asymptotically i.i.d. $\mathcal{N}(0, \|d_c\|_2^2 / D)$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **1-bit Shannon rate floor & small-$D$ variance:** By Shannon's spherical rate-distortion limit, 1 bit/dimension cannot achieve distortion lower than $\approx 1 - 2/\pi \approx 0.363$ on Gaussian vectors ($\text{SNR} \le 4.4\text{ dB}$), so at low dimensions ($D = 128, 256$) or tight top-10 candidate gaps, `gw1b_fwht` requires large rerank oversampling $R$ to preserve recall@10.

### 5.4 `.vpack v3` Codec 2 (`pq4d_c16`): 4D Product Quantization + L2-Folded ADC LUT

1. **What the step does:** Splits each rotated vector into $G = D / 4$ sub-vectors of dimension 4, trains a shared 16-centroid 4D codebook via K-means++, packs each 4D sub-vector into 4 bits (1 bit/dim overall), and scores queries via an **L2-folded Asymmetric Distance Computation (ADC)** lookup table.
   - Code seams: Shared 4D K-means++ codebook ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L374-L450)) and L2-folded ADC LUT scorer ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1967-L1991)).
2. **Exact math / formula:** Partition $q_{\mathrm{rot}} = (q_1, \dots, q_G)$ and $\hat{d}_{\mathrm{rot}} = (c_{i_1}, \dots, c_{i_G})$ with $i_g \in \{0,\dots,15\}$. Substituting $\hat{d}_{\mathrm{rot}}$ into the Sabin–Gray identity folds the centroid squared norm directly into the query LUT:
   $$
   T[g, c] = \langle q_g,\, \mu_c \rangle - \frac{1}{2}\|\mu_c\|_2^2 \qquad (g \in \{1,\dots,G\},\; c \in \{0,\dots,15\}),
   $$
   $$
   \widehat{\langle q, d \rangle} = q_{\mathrm{const}} + \sum_{g=1}^{G} T[g,\, i_g].
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Subspace Separability & L2-Folding Identity:** Because Euclidean inner products and squared norms decompose additively across orthogonal 4D blocks, folding $-\frac{1}{2}\|\mu_c\|_2^2$ into $T[g, c]$ eliminates a separate document-norm memory read at query time and achieves exact ADC inner-product scoring in $G$ 16-entry SIMD shuffle lookups (`vqtbl1q_u8` / Metal register LUT).
   - **`[CONDITIONAL / SCALING LAW]`** **Shared-codebook isotropy after `fwht128x2`:** Because `fwht128x2` equalizes marginal distributions across all $G$ 4D blocks, a *single* shared 16-centroid 4D codebook fits inside L1 registers (256 B) instead of storing $G$ separate codebooks.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Cross-block radial correlation & 16-centroid capacity:** Because all $G$ blocks share one unscaled 16-centroid codebook, a document with unusually large or small centered radius $\|d - \mu\|_2$ suffers systematic radial clipping across all blocks simultaneously, and 4D Cartesian product quantization cannot capture spherical packing gains beyond 4D (trailing 8D $E_8$ and 32D $L_5$ at higher rates).

### 5.5 `.vpack v3` Codec 3 (`e8_2b`): 8D $E_8$ Lattice Quantization & Paper #1 Local Crystallization

1. **What the step does:** Partitions each rotated vector into 8D blocks and quantizes each block to its exact nearest point in the 8-dimensional **$E_8$ lattice** using Conway & Sloane's $O(1)$ union-of-cosets algorithm (`D8` vs. `D8 + 1/2`), packing into 2 bits/dim (`e8_2b`) with exact spherical shell indexing.
   - Code seams: `E8` Conway–Sloane CVP & `e8_2b` pack/decode ([e8_lattice.py](../packages/fast-shared/src/fast_shared/e8_lattice.py#L211-L347)) and Paper #1 Lean 4.36 formal proof ([01/main.tex](01-quantization-locks-what-covering-breaks/main.tex)).
2. **Exact math / formula:** The $E_8$ lattice is the exact union of two $D_8$ cosets:
   $$
   E_8 = D_8 \cup \left(D_8 + \frac{1}{2}\mathbf{1}\right), \qquad D_8 = \left\{z \in \mathbb{Z}^8 : \sum_{i=1}^{8} z_i \equiv 0 \pmod 2\right\}.
   $$
   Conway & Sloane's exact nearest-point algorithm (`f(x)` = round to nearest integer, `g(x)` = flip coordinate with largest rounding residual $|x_i - f(x_i)|$ if $\sum f(x_i)$ is odd):
   $$
   Q_{E_8}(x) = \arg\min_{y \in \{Q_{D_8}(x),\; Q_{D_8}(x - \tfrac{1}{2}\mathbf{1}) + \tfrac{1}{2}\mathbf{1}\}} \|x - y\|_2^2.
   $$
   Its exact normalized second moment (quantization constant) and moduli-space curvature (Paper #1, Theorems 1–2) are:
   $$
   G(E_8) = \frac{929}{12960} \approx 0.07168210 < G(\mathbb{Z}^8) = \frac{1}{12} \approx 0.08333333 \quad (\text{exact } 0.654\text{ dB shaping gain}),
   $$
   $$
   c(\Lambda) = \frac{2(n+1)}{n(n-1)}\left[\frac{2n}{(n+1)(n+2)}\,\overline{\rho^2}(\Lambda) - G(\Lambda)\right] \;\Longrightarrow\; c(E_8) = \frac{223}{40320} > 0.
   $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Conway–Sloane $E_8$ Exact CVP + Paper #1 Theorem 1 ($E_8$ Local Crystallization, Lean 4.36 Certified):** Paper #1 unconditionally certifies (pure Lean 4.36 kernel, zero-hypothesis full-$\mathbb{R}^8$ discharge via [E8WeylReduction.lean](01-quantization-locks-what-covering-breaks/artifact/E8WeylReduction.lean) + [E8UnconditionalCert.lean](01-quantization-locks-what-covering-breaks/artifact/E8UnconditionalCert.lean), 180 leaves, zero `sorry`, zero `native_decide`, zero external hypotheses) that $E_8$ is not only a strict local minimizer among all lattices ($c(E_8) = 223/40320 > 0$), but **strictly locally crystalline among ALL $L$-periodic point quantizers in $\mathbb{R}^8$**: the Bloch–Hessian satisfies $\lambda_{\min}(M(k)) \ge 15{,}000\,\operatorname{dist}(k, E_8^*)^2 > 0$ for every wavevector $k \notin E_8^*$.
   - **`[EXACT / PROVED THEOREM]`** **Universal Multi-Shell Curvature Formula (Paper #1, Thm. 2–4):** The same curvature theorem certifies strict lattice local optimality for $BW_{16}$ ($G(BW_{16}) \approx 0.0682976$, $c(BW_{16}) \ge 8.001 \times 10^{-4} > 0$) and Leech $\Lambda_{24}$ ($G(\Lambda_{24}) \in [0.06565287, 0.06648346]$, $c(\Lambda_{24}) \ge 5.482 \times 10^{-4} > 0$).
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Universal $L^p$ Phase Transition at $p_*(E_8) \approx 141.71$ (Paper #4, [04/main.tex](04-where-optimal-lattices-break/main.tex#L68-L160)) & Global Optimality Still Open:** Under $L^p$ quantization loss $E_p(\Lambda) = \mathbb{E}_{x \in \mathcal{V}(\Lambda)}[\|x\|_2^p]$, Paper #4 proves a universal curvature trichotomy governed by $R_{\mathrm{cov}} / \rho = \sqrt{2n/(n+1)}$: while $A_2$ stays locally optimal for *all* $p > 0$, both $D_4$ and $E_8$ flip simultaneously across every volume-preserving strain direction from strict local minima into strict local maxima at exact thresholds:
     $$
     p_*(D_4) \approx 30.589982, \qquad p_*(E_8) = 141.7137254587683276463866279653365959462162254\ldots \quad (c_{140} > 0 > c_{142}).
     $$
     **2026-12-08 Resolution (Paper #5, [05/main.tex](05-crystallization-beyond-e8/main.tex#L93-L152)):** Full periodic local crystallization of **both 16D $BW_{16}$** (1,007/1,007 exact $\mathbb{Q}$ Farkas duals + 17,765 BZ balls, 0-FMA C `FE_UPWARD`) and **zero-MC 24D $\Lambda_{24}$** (2-generator $\mathrm{Co}_2/\mathrm{Co}_3$ facet isotropy + 39,608 `FE_UPWARD` checks) is now **unconditionally proved**, and the all-$p$ phase diagram is pinned at $p_*(BW_{16}) = 81.50 \pm 0.15$ and $p_*(\Lambda_{24}) = \infty$ (Paper #4 Thms. 3–4 prove zero-MC $(0, 59.0]$ + exact Case A $p\to\infty$ `+0.03814 > 0`; only global non-perturbative Gersho optimality and the pure zero-MC Leech intermediate window $(59.0, P_0)$ remain open).

### 5.6 `.vpack v3` Codec 4 (`l5_r4`): 32D Non-Unimodular $L_5$ Lattice — Breaking Zador's Bound

1. **What the step does:** Partitions rotated vectors into 32D blocks and encodes each block using the 32-dimensional **non-unimodular $L_5$ lattice** $L_5 = \sqrt{8}\,\Lambda_{B^+}(\mathrm{eBCH}[32, 11, 12])^*$, solved via a **decoupled $8 \times 8$ quarter-FHT** (exact CVP) or fused 32-coset SIMDgroup **Plotkin–Dumer list decoder (`B2_4x2` / `B2_1x1`)**, paired with a **6-bit log-ratio sub-gain** per 64D pair (`2^{q/16}` / `subgain6_lut`) and per-vector FP16 `(scale, bias)` — packing 85 info bits per 32D block (`2.65625` bpw at $R = 4$, `11 u32 / 128D`).
   - Code seams: $L_5$ construction over $\mathbb{F}_{32} = \mathbb{F}_2[t]/(t^5 + t^2 + 1)$, `RM(2,5)` + 5 trace cosets, quarter-FHT & Plotkin–Dumer CVP, 6-bit sub-gain ([l5_lattice.py](../packages/fast-shared/src/fast_shared/l5_lattice.py#L1-L400)), `encode_l5_r4` Metal/CPU packer ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L1718-L1817)), and Paper #4 proof ([04/main.tex](04-where-optimal-lattices-break/main.tex#L686-L848)).
2. **Exact math / formula:**
   - **Algebraic construction of $L_5$ (Paper #4, Theorem 3(b); [04/main.tex](04-where-optimal-lattices-break/main.tex#L748-L757)):** Start with $L_0 = \sqrt{8}\,BW_{32} = (2\,\mathrm{RM}(2,5) + 4 D_{32}) \cup (\mathbf{1} + 2\,\mathrm{RM}(2,5) + 4 D_{32}) \subset \mathbb{Z}^{32}$. Identify coordinates with $\mathbb{F}_{32} = \mathbb{F}_2[t]/(t^5 + t^2 + 1)$ and adjoin five $\mathbb{F}_2$-linearly independent trace cosets $u_j(x) = \operatorname{Tr}_{\mathbb{F}_{32}/\mathbb{F}_2}(t^{j-1} x^{11})$ ($j = 1,\dots,5$):
     $$
     L_5 = \bigcup_{b \in \mathbb{F}_2^5} \left(L_0 + \sum_{j=1}^{5} b_j (2 u_j)\right) = \sqrt{8}\,\Lambda_{B^+}\!\bigl(\mathrm{eBCH}[32, 11, 12]\bigr)^*,
     $$
     with $\mathrm{RM}(2,5) + \operatorname{span}\{u_1,\dots,u_5\} = \mathrm{eBCH}[32, 21, 6]$, exact Hermite Normal Form determinant $\det(B_5) = 2^{43}$, minimal squared norm $d_{\min}^2(L_5) = 24$ (normalized $3 \cdot 2^{5/16} \approx 3.725573$), and exact kissing number $\tau(L_5) = 31 \times 32 \times 32 = 31{,}744$.
   - **Breaking Zador's 32D random-coding upper bound ([04/main.tex](04-where-optimal-lattices-break/main.tex#L689-L694), [#L760-L785](04-where-optimal-lattices-break/main.tex#L760-L785)):**
     $$
     G_{\mathrm{Zador}}(32) = \frac{34}{32}\,G(B_{32})\,\Gamma\!\left(1 + \frac{2}{32}\right) \approx 0.06545243,
     $$
     $$
     G(BW_{32}) = 0.0655594 \pm 0.0000161 \;(+6.65\sigma \text{ ABOVE Zador}), \qquad G(L_5) = 0.0652919 \pm 0.0000158 \;(-10.16\sigma \text{ BELOW Zador}).
     $$
   - **6-bit log-ratio sub-gain & optimal global scale (`vpack_compressed.py#L1795-L1808`):** Across 64D pairs $g$, let $s_g = \frac{\langle x_g, y_g \rangle}{\|y_g\|_2^2}$, quantize $q_g = \operatorname{clip}\bigl(\operatorname{rint}(32 + 24(\log_2 s_g - \overline{\log_2 s})),\, 0,\, 63\bigr)$ to gain multiplier $\gamma_g = \operatorname{lut}[q_g]$, and solve closed-form optimal global scale $s^\star = \frac{\sum_g \gamma_g \langle x_g, y_g \rangle}{\sum_g \gamma_g^2 \|y_g\|_2^2}$ and bias $b = -\frac{1}{2}(s^\star)^2 \sum_g \gamma_g^2 \|y_g\|_2^2$ for exact Sabin–Gray inner-product scoring.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Algebraic Invariants of $L_5$ + $BW_{32}$ Irreducibility & Maximality Formula (Paper #4, Theorem 3(a)–(b), Proposition 1):** Pure zero-float integer arithmetic certifies $\operatorname{Aut}(BW_{32})$ is irreducible on the 527D traceless symmetric space $\operatorname{Sym}^2_0(\mathbb{C}^{32})$ (via sign-flip subgroup $\mathrm{RM}(2,5)$, 2-transitive $\mathrm{AGL}(5, 2)$, and block-Hadamard $B_H = I_8 \otimes \frac{1}{2} H_4$), proving:
     $$
     c(BW_{32}) = \frac{33}{496}\left[\frac{32}{561}\,\overline{\rho^2}(BW_{32}) - G(BW_{32})\right].
     $$
     Because $BW_{32}$'s minimal shell $R_4$ is a **spherical 7-design (Venkov rigidity)**, its Voronoi cell has oversized deep holes ($\overline{\rho^2} = 1.12485 < \frac{561}{32} G = 1.14975$), flipping $BW_{32}$ into a **strict local maximum** ($c(BW_{32}) = -9.45 \times 10^{-5}$, $-16.24\sigma$)! Adjoining the 31 nonzero $\mathbb{F}_{32}$-trace cosets places new lattice points at exact squared distance $3.0$ inside $BW_{32}$'s deep-hole tail without creating short vectors, cutting $G$ monotonically across $L_0 \to L_5$ cleanly past Zador's bound (`-12.30 sigma` vs. $BW_{32}$).
   - **`[CONDITIONAL / SCALING LAW]`** **32D Voronoi shaping gain + fast Plotkin–Dumer CVP:** Upgrading from 8D $E_8$ ($G = 0.07168$) to 32D $L_5$ ($G = 0.06529$) gains an additional $+0.405\text{ dB}$ of pure geometric shaping gain ($+1.06\text{ dB}$ over scalar quantization), while `B2_4x2` Plotkin–Dumer list decoding matches exact CVP within negligible SNR gap at real-time Metal throughput.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Four Frontier Open Problems in 32D / 64D Lattice Geometry (Paper #4, [04/main.tex](04-where-optimal-lattices-break/main.tex#L705-L712), [#L842-L848](04-where-optimal-lattices-break/main.tex#L842-L848)):**
     1. **$L_5$ 527D Local Minimality — RESOLVED (Paper #4 Theorem 7, [04/main.tex](04-where-optimal-lattices-break/main.tex#L254-L292)) & Non-Isometric Twin $L_5^{(x^5)}$ (`fs-rdnd`):** Pure-stdlib algebra proves $|\operatorname{Aut}(L_5)| = 10{,}158{,}080$ (monomial-only), distinguishes Gold-$x^3$ dual-BCH $C^\perp = \mathrm{eBCH}[32,21,6]^\perp$ from narrow-sense $\mathrm{eBCH}_{\mathrm{ns}}[32,11,12]$ (`20` vs. `0` 5-subsets of weight-12 mult 5), splits $\operatorname{Sym}^2_0(\mathbb{R}^{32}) = \mathcal{D}_0(31) \oplus \mathcal{O}(496)$ ($\dim\operatorname{End}=2$), and $N=220{,}000$ exact-CVP ray marches certify **$c_{\mathrm{diag}} = +199.04\sigma$**, **$c_{\mathrm{off}} = +17.60\sigma$**, quartic stiffening `+19.95σ`, and $G(L_5) = 0.06531515 \pm 6.66\times 10^{-6}$ (`-20.62σ` below Zador). Moreover, `fs-rdnd` proved the narrow-sense $x^5$ sister $L_5^{(x^5)}$ is a **second unconditionally non-isometric, exactly isospectral 32D Zador-breaking strict 527D local minimizer** ($G = 0.06531421$, `-48.50σ` vs. Zador; statistically tied within `< 0.021%`). Production `.vpack v3` `l5_r4` also gained zero-byte 1-bit `m4w` dual-grid companding ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L817-L1165)).
     2. **Charlier–Poisson Degree-4 Deterministic Proof Barrier:** While $N = 100{,}000$ exact-CVP Monte Carlo certifies $G(L_5) < G_{\mathrm{Zador}}(32)$ at $-10.16\sigma$ and 50-dps interval arithmetic proves $G(L_5) \le 0.067849$, Paper #4 proves that even for an ideal $\mathrm{Poisson}(V(r))$ process in $\mathbb{R}^{32}$, degree-$d$ monic Charlier moment bounds satisfy $G_{\mathrm{Pois}}^{(3)}(32) \ge 0.065640$ (gap $+0.000188 > L_5$'s $0.000161$ margin below Zador), dropping within margin only at $d = 4$ — meaning any deterministic zero-MC proof of $G(L_5) < G_{\mathrm{Zador}}(32)$ requires $\ge 8$-tuple ball-overlap sums over $> 10^9$ shell vectors!
     3. **All-$m$ $BW_{2^m}$ Tower & 64D Zador–Poisson Wall (Paper #6, [06/main.tex](06-barnes-wall-tower-and-64d-zador-wall/main.tex#L140-L225), `fs-3l0d`):** Paper #6 proves zero-float $\operatorname{Aut}(BW_{2^m})$ strain rigidity for all $m\ge 2$, zero-MC 192-bit $G(BW_{64}) \ge 0.062241 > G_{\mathrm{CS}}(64)$ & 115-dps $G(BW_{128}) \ge 0.060592 > G_{\mathrm{Liu,univ}}(128)$, the Preparata $\mathbb{Z}_4$-vs-BLW dichotomy (`27` vs. `47`), $BW_{64}$'s strict 2,079D local maximality (`-19.29σ`) + hybrid bent escape `BW_hybrid_sym` (`-9.08σ`, `1.54×` deeper than diagonal), $L_D$ `N=88k` `10/10` uphill local convexity (`-0.03σ` vs. Zador), the **64D Zador–Poisson saturation wall** across 90+ binary/$\mathbb{Z}_4$ constructions, and exact 85-dps sub-Poisson intensity bounds $E_1^{\mathrm{all}} < 1$ on non-binary 3-modular $\mathrm{Ne}_{64}$ (`0.9751`) and $N_{64}^{(2)}$ (`0.9745`, $G \ge 0.0617815 > G_{\mathrm{Liu,univ}}(64)$).
     4. **Deterministic $BW_{32}$ Maximality 31D Fiber Barrier:** Certifying $\operatorname{Vol}_{31}(F_{v_6}) < 1.10538 \times 10^{-7}$ without Monte Carlo requires $\le 0.3\%$ linear-radius resolution across 135 coupled 16-frames (Brunn–Minkowski symmetrization leaves a $5.9\%$ linear slack that amplifies as $1.059^{31} \approx 5.9\times$).

### 5.7 Exact FP16 GPU Reranking, `eff_r >= n_vecs` Bypass & Hybrid Dense + BM25 Fusion

1. **What the step does:** Coarse `.vpack v3` candidate lists of size `eff_r` are reranked against exact FP16 embeddings on GPU; whenever `eff_r >= n_vecs` (small corpora), the engine bypasses compressed lookup entirely and runs a direct exact FP16 matrix multiply (`vpack_compressed.py#L4654-L4695`). Hybrid retrieval fuses dense semantic rankings with lexical BM25 scores via **Reciprocal Rank Fusion (RRF)** (`rrf_k = 60`) or min-max normalized linear interpolation.
   - Code seams: `eff_r >= n_vecs` exact bypass ([vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L4654-L4695)) and Hybrid Dense + BM25 RRF / linear fusion ([hybrid_retrieval.py](../packages/fast-shared/src/fast_shared/hybrid_retrieval.py#L188-L240), [#L589-L669](../packages/fast-shared/src/fast_shared/hybrid_retrieval.py#L589-L669)).
2. **Exact math / formula:**
   - **BM25 (Robertson–Zaragoza):**
     $$
     \operatorname{BM25}(q, d) = \sum_{t \in q} \operatorname{IDF}(t)\,\frac{f(t, d)(k_1 + 1)}{f(t, d) + k_1\bigl(1 - b + b \cdot |d|/\bar{L}\bigr)}.
     $$
   - **Weighted Reciprocal Rank Fusion (`hybrid_retrieval.py#L188-L240`):** Over ranker list $r \in \{\mathrm{dense}, \mathrm{bm25}\}$ with weights $w_r > 0$ and smoothing constant $k = 60$:
     $$
     \operatorname{RRF}(d) = \sum_{r} \frac{w_r}{k + \operatorname{rank}_r(d)}.
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Zero-distortion small-corpus bypass & monotonic scale-invariance of RRF:** When `eff_r >= n_vecs`, exact FP16 matmul achieves `100.0%` recall@K with strictly lower latency than decode + rerank. Because $\operatorname{RRF}(d)$ depends *only* on ordinal ranks $\operatorname{rank}_r(d)$, it is **strictly invariant** to any strictly increasing score transformation (eliminating the unbounded-BM25 vs. bounded-$[-1,1]$-cosine calibration mismatch!).
   - **`[CONDITIONAL / SCALING LAW]`** **Complementary lexical/semantic error modes:** Exact rare identifiers (part numbers, legal citations, error codes) lie outside dense embedding manifolds but match exact BM25 inverted terms; conversely, paraphrases miss BM25 but cluster densely in $S^{D-1}$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Score-margin erasure in RRF:** Discarding cardinal score gaps means a document that beats #2 by $\Delta\cos = 0.40$ receives the exact same rank credit $1/(60+1)$ vs. $1/(60+2)$ as a near-tie of $\Delta\cos = 0.001$; when one modality is completely noisy (e.g., stopword-only BM25 query), fixed-weight RRF dilutes a high-confidence dense hit unless weights adapt or linear normalized fusion is used.

- **2026-12-08 Upgrades (`fs-8sy6`, `fs-pr2h`, `ed04077`, `d0a7831`):**
  - **Lossless 512D Thin-QR Projection (`Q_512`, [_qr_subspace.py](../packages/fast-embeddinggemma-2/src/fast_embeddinggemma_2/_qr_subspace.py#L150-L288)):** `[EXACT / PROVED THEOREM]` Because `EmbeddingGemma-2`'s `768 × 512` projection has exact rank 512, FP64 reduced QR $W_{\mathrm{proj}} = Q_{512} R_{512}$ (`diag(R) > 0`) preserves exact 768D inner products (`2.38e-7` parity, `-33.3%` RAM, guarded fail-closed via `vectorSpace="emb2_q512_qr_v1"` in [retrieval_index.py](../packages/fast-shared/src/fast_shared/retrieval_index.py#L40-L101)).
  - **Fail-Closed `.vpack v3` Reader & Opt-In `TMM+CC` Hybrid Fusion:** [vpack_compressed.py](../packages/fast-shared/src/fast_shared/vpack_compressed.py#L6320-L6620) enforces `nClusters == 0`, zero section overlap, and finite `mu_f32`/`codebook_f32`; [hybrid_retrieval.py](../packages/fast-shared/src/fast_shared/hybrid_retrieval.py#L702-L1029) adds opt-in `TMM+CC` convex min-max fusion with `theoretical_mins=(None, 0.0)` (`+0.94..+1.33 pp` nDCG@10 and `1.45×` faster than RRF, solving RRF's score-margin erasure while avoiding PWM-GPD EVT overfitting).

---

## Section 6: `fast-decision-models` — Typed Encoders, Heterogeneous GPU+ANE Scheduling & Conformal Calibration

`fast-decision-models` implements a multi-tier decision and verification suite on Apple Silicon:
1. **`Laya-Typed-421M`** — a bidirectional **ModernBERT-large** encoder (`theta_full = 160000`, `theta_swa = 10000`, exact `erf` GeGLU, 2-layer Transformer decision head + FP32 marker-gathered MLP scorer) executed via **heterogeneous GPU + ANE (`laya_hetero`)** work-stealing with **`Packed-512`** bin-packing and **scale-exact FP16/W8A16 CoreML-to-Metal equivalence**;
2. **`Kev-0.8B` / `Kev-4B`**, **`Skywork-Reward-V2-Qwen3-1.7B`**, and **1-Pass `GenRM`** — Qwen3.5 hybrid GDN + bilinear `PointerHead`, pointwise preference scoring, and 1-pass `Yes`/`No` log-odds verification;
3. **Few-Shot Mahalanobis + Split-Conformal `CROQ` Routing & Exact Statistical Calibration** — Platt scaling, convex multiclass temperature scaling, exact midpoint threshold sweeps, simplex-preserving OOS alignment, and finite-sample Clopper–Pearson / split-conformal risk control. *(Note: no DeBERTa encoder exists in `packages/fast-decision-models`; all encoder classification/reranking paths use ModernBERT-large or Qwen3.5 backbones.)*

```mermaid
flowchart TD
    REQ["Typed Decision / Classification / Rerank Batch"] --> ROUT{"Decision Tier"}
    ROUT -->|"Few-Shot"| FS["FewShotPrototypeRouter (512d MRL INT8 Centroids + Shrunk Mahalanobis + CROQ Split-Conformal)"]
    ROUT -->|"Zero-Shot Large Taxonomy"| LR["LabelRetrievalChoice (Top-k Cosine Retrieval + Typed Choice + min_similarity Floor)"]
    ROUT -->|"Typed Binary/Choice (Laya-421M)"| DEQUE["laya_hetero Double-Ended Work-Stealing Deque"]
    DEQUE -->|"Longest Sequences"| GPU["Metal GPU MLX (Packed-512 FFD + Block-Diagonal Mask + Q8_g64 + FP32 Marker Scorer)"]
    DEQUE -->|"Shortest Sequences"| ANE["CoreML Pure-ANE (W8A16 / NMTZ Buckets + 2^-k Res Scale + 2^-14 FTZ Guard)"]
    ROUT -->|"Long-Context / Preference / Verify"| QDEC["Kev-0.8B/4B (GDN + PointerHead) / Skywork-1.7B RM / 1-Pass GenRM Log-Odds"]
    GPU --> CAL["Calibration & Risk Control (Platt Newton / Golden-Section Temp / OOS Align / Clopper-Pearson UCB)"]
    ANE --> CAL
    QDEC --> CAL
    FS --> CAL
```

### 6.1 Bidirectional ModernBERT (`Laya-Typed-421M`) & Causal Pointer / Reward / GenRM Heads

1. **What the step does:**
   - **`Laya-Typed-421M` (`laya_hetero.py`, `builder.py`):** Encodes `(state, typed_question, option_markers)` through ModernBERT-large alternating global attention ($\theta_{\mathrm{full}} = 160{,}000$) and local sliding-window attention ($\theta_{\mathrm{swa}} = 10{,}000$, window 128) with exact `erf` GeGLU, gathers *only* the $K$ option marker positions into a 2-layer Transformer decision head + FP32 MLP scorer (`_score_laya_markers_fp32`), cutting scorer compute by `16×` at $S = 512$.
   - **`Kev-0.8B` / `Kev-4B` (`kev_mlx.py`):** Runs a Qwen3.5 hybrid GDN backbone with a custom indirect-owner multi-branch GDN Metal kernel (`_GDN_PACKED_BTREE_SRC`, `WriteState = False`, zero FP32 state cloning across sibling branches) followed by a scaled bilinear `PointerHead` over `[decide_idx, *opt_indices]` in FP32.
   - **`Skywork-Reward-V2-Qwen3-1.7B` (`reward_model.py`) & `GenRM` (`genrm.py`):** Computes scalar preference rewards with head/tail `65%/35%` balanced truncation (`CalibrationProfile` with `lead_noise_band` and `confidence_margin`) or single-prefill-pass log-odds over `Yes`/`No` token variants (`FastQwen3Engine` + `PrefixTree`).
   - Code seams: ModernBERT encoder & FP32 marker scorer ([laya_hetero.py](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L110-L274), [#L416-L445](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L416-L445)), `Kev` indirect-owner GDN kernel & bilinear `PointerHead` ([kev_mlx.py](../packages/fast-decision-models/src/fast_decision_models/kev_mlx.py#L50-L138), [#L1446-L1510](../packages/fast-decision-models/src/fast_decision_models/kev_mlx.py#L1446-L1510)), `reward_model.py` ([reward_model.py](../packages/fast-decision-models/src/fast_decision_models/reward_model.py#L1-L160)), and `genrm.py` ([genrm.py](../packages/fast-decision-models/src/fast_decision_models/genrm.py#L1-L160), [#L750](../packages/fast-decision-models/src/fast_decision_models/genrm.py#L750)).
2. **Exact math / formula:**
   - **Pre-scorer marker gather (`Laya`) & bilinear pointer (`Kev`):** Given final hidden states $H \in \mathbb{R}^{S \times d}$ and option marker indices $\mathcal{M} = (m_1,\dots,m_K)$:
     $$
     z_k^{\mathrm{Laya}} = w_3^\top \operatorname{GELU}_{\mathrm{erf}}\!\bigl(W_1 \operatorname{LN}(h_{m_k}) + b_1\bigr) + b_3, \qquad z_k^{\mathrm{Kev}} = \gamma_{\mathrm{ptr}}\,\bigl\langle W_K h_{m_k} + b_K,\; W_Q h_{m_{\mathrm{dec}}} + b_Q \bigr\rangle,
     $$
     $$
     p_k = \frac{\exp(z_k / T)}{\sum_{j=1}^{K} \exp(z_j / T)}.
     $$
   - **1-Pass `GenRM` log-odds verifier:** Partition vocabulary variants into $\mathcal{Y}$ (`Yes`/`yes`/`YES`...) and $\mathcal{N}$ (`No`/`no`/`NO`...):
     $$
     \ell_{\mathrm{odds}} = \operatorname{LogSumExp}_{v \in \mathcal{Y}}(z_v) - \operatorname{LogSumExp}_{v \in \mathcal{N}}(z_v), \qquad P(\mathrm{Yes} \mid x) = \sigma(\ell_{\mathrm{odds}}).
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Marginalization of Multi-Surface Token Variants & Zero-Clone GDN Forking:** Summing probabilities across surface-form token variants via $\operatorname{LogSumExp}$ computes the exact posterior probability of the event $Y \in \mathcal{Y}$ conditioned on $Y \in \mathcal{Y} \cup \mathcal{N}$:
     $$
     P(Y \in \mathcal{Y} \mid Y \in \mathcal{Y} \cup \mathcal{N}) = \frac{\sum_{v \in \mathcal{Y}} e^{z_v}}{\sum_{v \in \mathcal{Y}} e^{z_v} + \sum_{u \in \mathcal{N}} e^{z_u}} = \sigma\bigl(\operatorname{LSE}(\mathcal{Y}) - \operatorname{LSE}(\mathcal{N})\bigr).
     $$
     In `Kev`, because `_GDN_PACKED_BTREE_SRC` reads shared prefix state `state_in[owner_idx[b]]` into thread-private FP32 registers and sets `WriteState = False`, evaluating $B$ candidate questions sharing one document prefix produces exact per-branch hidden states with zero DRAM state-copy overhead.
   - **`[EXACT / PROVED THEOREM]`** **Exact `erf` GELU vs. tanh-approximation parity:** Enforcing `mode="EXACT"` ($\frac{x}{2}(1 + \operatorname{erf}(x/\sqrt{2}))$) on both Metal MLX and CoreML eliminates systematic GeGLU drift between GPU and ANE.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Position-order & surface-form bias in pointer / GenRM heads:** Causal models (`Kev`, `GenRM`) can exhibit order sensitivity across option markers $m_1 < \dots < m_K$ because earlier markers attend to fewer later options; bidirectional `Laya-Typed-421M` eliminates causal asymmetry up to its 512-token window, beyond which head/tail truncation (`65%/35%`) drops mid-document evidence.

### 6.2 Heterogeneous GPU + ANE (`laya_hetero`) Batch Splitting, `Packed-512` FFD & FP16/W8A16 Equivalence

1. **What the step does:** `laya_hetero.py` sorts incoming items by token length into a **double-ended work-stealing deque**: the GPU worker (`LayaMlxGpuBackend`, `Q8_g64` MLX with `Packed-512` First-Fit-Decreasing lane packing and block-diagonal `-1e4` attention masks) pops the **longest** sequences from the right (where GPU matrix cores dominate), while the ANE worker (`LayaAneBackend`, CoreML `W8A16` 6-bucket multifunction / `NMTZ` fixed buckets `S in {64, 128, 192, 256, 384, 512}`) pops the **shortest** sequences from the left (minimizing ANE padding waste). To keep CoreML ANE FP16 activations bit-compatible with Metal GPU BF16/FP32 without overflow or subnormal flush-to-zero, `builder.py` applies **exact power-of-2 cumulative residual scaling** (`1`, $2^{-5}$, $2^{-8}$, $2^{-10}$ across layer bands) paired with **scale-invariant LayerNorm gain & $2^{-14}$ FTZ floor**, stripping CoreML's fused one-pass LayerNorm pass (`common::fuse_layernorm_or_instancenorm`).
   - Code seams: `Packed-512` FFD bin-packing & block-diagonal `-1e4` masks ([laya_hetero.py](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L21-L107)), GPU `Q8_g64` quantization & packed scoring ([laya_hetero.py](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L265-L451)), double-ended GPU/ANE work-stealing deque ([laya_hetero.py](../packages/fast-decision-models/src/fast_decision_models/laya_hetero.py#L692-L826)), CoreML ANE W8A16 bucket runner ([laya_ane.py](../packages/fast-decision-models/src/fast_decision_models/laya_ane.py#L24-L40), [#L759-L915](../packages/fast-decision-models/src/fast_decision_models/laya_ane.py#L759-L915)), and exact power-of-2 residual scaling + $2^{-14}$ FTZ LayerNorm guard ([builder.py](../packages/fast-decision-models/src/fast_decision_models/builder.py#L40-L124), [#L238-L285](../packages/fast-decision-models/src/fast_decision_models/builder.py#L238-L285)).
2. **Exact math / formula:**
   - **Block-diagonal packed attention equivalence (`Packed-512`):** Packing segments $I_1, \dots, I_m$ ($\sum |I_a| \le 512$) into one 512-token lane with additive mask $M_{ij} = 0$ if $i, j \in I_a$ (and $|i - j| \le W/2$ for SWA) else $-\infty$ (`-1e4` in BF16) makes the attention matrix strictly block-diagonal:
     $$
     \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) = \bigoplus_{a=1}^{m} \operatorname{softmax}\!\left(\frac{Q_{I_a} K_{I_a}^\top}{\sqrt{d}} + M_{I_a}\right),
     $$
     with per-segment reset `pos_ids` so RoPE phases are identical to unpacked inference.
   - **Scale-invariant FP16 LayerNorm with ANE FTZ protection (`builder.py#L40-L110`):** Let $r_\ell \in \{1, 2^{-5}, 2^{-8}, 2^{-10}\}$ be the cumulative residual branch scale entering layer $\ell$, and choose $g_{\mathrm{ln}} = \operatorname{clip}\bigl(s_{\mathrm{eff,floor}} / r_\ell,\, 1,\, 4\bigr)$ (exact powers of 2) so $s_{\mathrm{eff}} = r_\ell g_{\mathrm{ln}}$. For centered $u = g_{\mathrm{ln}}(x - \bar{x})$:
     $$
     \operatorname{LN}(r_\ell x;\, \varepsilon) = \frac{u}{\sqrt{\operatorname{Var}(u) + \varepsilon_u}}\,\gamma + \beta, \qquad \varepsilon_u = \max\!\bigl(\varepsilon\, s_{\mathrm{eff}}^2,\; 2^{-14}\bigr),
     $$
     where $2^{-14} = 6.103515625 \times 10^{-5}$ is the exact smallest normal IEEE-754 binary16 number (`FP16_MIN_NORMAL`).
   - **First-Fit-Decreasing (FFD) bin-packing guarantee (Johnson 1973 / Dósa 2007):** Packing lengths $L_1 \ge \dots \ge L_n \le 512$ into 512-token lanes uses at most:
     $$
     \mathrm{FFD}(I) \le \frac{11}{9}\,\mathrm{OPT}(I) + \frac{6}{9}.
     $$
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Zero-Error Power-of-2 Scaling + Two-Pass Variance Stability vs. Catastrophic Cancellation:** In IEEE-754 FP16, multiplying by $2^{-k}$ modifies only the exponent (0 mantissa rounding error), keeping hidden states strictly inside $[2^{-14}, 65{,}504]$. Computing variance in two explicit passes $\operatorname{mean}((x - \bar{x})^2)$ rather than CoreML's fused textbook identity $\operatorname{mean}(x^2) - \bar{x}^2$ avoids both FP16 squaring overflow ($x^2 > 65{,}504$ when $|x| > 255.9$) and catastrophic cancellation when $|\bar{x}| \gg \sigma$, while clamping $\varepsilon_u \ge 2^{-14}$ guarantees ANE's flush-to-zero hardware never turns $\operatorname{Var}(u) + \varepsilon_u$ into `0.0` (`rsqrt(0) = INF`).
   - **`[EXACT / PROVED THEOREM]`** **Makespan Optimality of Longest-Processing-Time / Double-Ended Work Stealing:** Because ANE latency scales discretely by fixed bucket size $S \in \{64,\dots,512\}$ while GPU `Packed-512` saturates matrix units best on long sequences, pulling short items from the left (ANE) and long items from the right (GPU) monotonically reduces idle tail imbalance until the two pointers meet (zero static split misestimation).
   - **`[EXACT / PROVED THEOREM]`** **Exact Block-Diagonal Mask Isolation:** Setting off-block mask entries to `-1e4` yields $e^{-10000} = 0$ identically in FP16/BF16/FP32, ensuring zero cross-item attention leakage inside packed lanes.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Cross-backend numerical divergence (`W8A16` ANE vs. `Q8_g64` Metal GPU):** Even with matched exact-`erf` GELU and power-of-2 LayerNorm scaling, CoreML per-channel symmetric `int8` weights (`W8A16` FP16 activations) and MLX group-64 affine `Q8_g64` weights (BF16 activations) differ by $O(10^{-3})$ in raw logits. Items whose decision margin lies inside this numerical discrepancy band can flip across heterogeneous GPU/ANE scheduling unless guarded by the calibration `lead_noise_band` (`reward_model.py`, `calibration.py`).

### 6.3 Few-Shot Shrunk Mahalanobis + Split-Conformal `CROQ` + Probability Calibration & Risk Control

1. **What the step does:**
   - **`FewShotPrototypeRouter` (`fewshot_router.py`):** Runs Tier-0 OCR/encoding hygiene (`check_text_hygiene`), computes 512d MRL symmetric INT8 class centroids, fits a **Ledoit–Wolf-style shrunk pooled covariance precision matrix** (`auto`: full covariance when $n_{\mathrm{res}} \ge \max(64, 2D)$ else diagonal), extracts a 4-signal OOS feature vector (`max_cosine`, `margin`, `T * logsumexp(z/T)` energy, `mahalanobis_dist`), and invokes **split-conformal `CROQ`** (`croq.py`) to emit `locked_singleton`, `union_schema` (compact JSON enum schema for downstream LLM constrained decoding), or `oos_review`.
   - **`calibration.py`:** Provides L2-regularized damped-Newton **Platt scaling**, 1D golden-section **multiclass temperature scaling**, exact sorted-midpoint binary threshold sweeps (`f1`, `macro_f1`, Youden's $J$), **monotonic simplex-preserving OOS alignment** (`align_oos_probabilities`), and exact **Clopper–Pearson binomial UCB** conformal margin fitting (`fit_conformal_margin`).
   - Code seams: `FewShotPrototypeRouter` & shrunk Mahalanobis precision ([fewshot_router.py](../packages/fast-decision-models/src/fast_decision_models/fewshot_router.py#L709-L863)), `LabelRetrievalChoice` & `fit_min_similarity` ([label_router.py](../packages/fast-decision-models/src/fast_decision_models/label_router.py#L33-L150)), `split_conformal_quantile` & `aps_det`/`lac`/`raps_det` nonconformity scores ([croq.py](../packages/fast-shared/src/fast_shared/croq.py#L27-L113)), Platt scaling / multiclass temperature / exact midpoint sweeps ([calibration.py](../packages/fast-decision-models/src/fast_decision_models/calibration.py#L52-L350)), `align_oos_probabilities` ([calibration.py](../packages/fast-decision-models/src/fast_decision_models/calibration.py#L384-L436)), and `_clopper_pearson_upper` + `fit_conformal_margin` ([calibration.py](../packages/fast-decision-models/src/fast_decision_models/calibration.py#L445-L520)).
2. **Exact math / formula:**
   - **Ledoit–Wolf shrunk pooled Mahalanobis precision (`fewshot_router.py#L834-L862`):** Given within-class residuals $R \in \mathbb{R}^{n_{\mathrm{res}} \times D}$ and sample covariance $\hat{\Sigma} = \frac{1}{\mathrm{dof}} R^\top R$:
     $$
     \Sigma_{\mathrm{shrunk}} = (1 - \lambda)\hat{\Sigma} + \left(\lambda\,\frac{\operatorname{tr}(\hat{\Sigma})}{D} + 10^{-5}\right) I_D \succ 0, \qquad d_M^2(q, c_k) = (q - c_k)^\top \Sigma_{\mathrm{shrunk}}^{-1} (q - c_k).
     $$
   - **Convexity of Platt & Multiclass Temperature NLL (`calibration.py#L52-L240`):** Parameterizing inverse temperature $\beta = 1 / T > 0$, negative log-likelihood $\mathcal{L}(\beta) = \frac{1}{N}\sum_{i=1}^N \bigl(\ln \sum_c e^{\beta z_{i,c}} - \beta z_{i, y_i}\bigr)$ has strictly non-negative second derivative (variance of logits under $p_\beta$):
     $$
     \frac{d^2 \mathcal{L}}{d \beta^2} = \frac{1}{N}\sum_{i=1}^{N} \operatorname{Var}_{c \sim p_\beta(\cdot \mid z_i)}(z_{i, c}) \ge 0.
     $$
     Therefore golden-section search in $\beta = 1/T$ finds the **unique global minimum** with **zero argmax rank flips** (since $\beta > 0$ is strictly monotone).
   - **Split-Conformal `CROQ` Finite-Sample Coverage (`croq.py#L27-L52`):** Let $s_1, \dots, s_n$ be nonconformity scores (`lac`: $1 - p_y$; `aps_det`: cumulative probability before $y$; `raps_det`: cumulative prob + $\lambda \max(0, \operatorname{rank} - k_{\mathrm{reg}})$) on an exchangeable calibration split. Using exact `Decimal` arithmetic:
     $$
     \hat{q} = s_{\bigl(\lceil (n+1)(1 - \alpha) \rceil\bigr)} \quad (\text{or } +\infty \text{ if } > n), \qquad C(x) = \{y : s(x, y) \le \hat{q}\} \;\Longrightarrow\; \mathbb{P}\!\bigl(Y_{\mathrm{test}} \in C(X_{\mathrm{test}})\bigr) \ge 1 - \alpha.
     $$
   - **Exact Clopper–Pearson Binomial UCB (`calibration.py#L466-L480`):** For $k$ errors in $n$ accepted items above confidence margin $d > \text{margin}$, bisection solves:
     $$
     u_{\mathrm{CP}}(k, n, \delta) = \sup\Bigl\{p \in [0, 1] : \sum_{j=0}^{k} \binom{n}{j} p^j (1 - p)^{n - j} > \delta\Bigr\} \le \texttt{target\_error}.
     $$
   - **Monotonic Simplex-Preserving OOS Alignment (`calibration.py#L384-L436`):** Piecewise-linearly maps $p_{\mathrm{oos}} \in [0, \tau_{\mathrm{oos}}) \to [0, \tfrac{1}{K} - \varepsilon)$ and $[\tau_{\mathrm{oos}}, 1] \to [\tfrac{1}{2} + \varepsilon, 1]$, rescaling in-scope probabilities proportionally by $(1 - p'_{\mathrm{oos}}) / (1 - p_{\mathrm{oos}})$ — guaranteeing $\arg\max p' = \mathrm{oos} \iff p_{\mathrm{oos}} \ge \tau_{\mathrm{oos}}$ while preserving exact `oos_auroc`, in-scope class order, and simplex sum $\sum_c p'_c = 1$.
3. **Why it works:**
   - **`[EXACT / PROVED THEOREM]`** **Exact Finite-Sample Distribution-Free Conformal Coverage (Vovk / Papadopoulos / Romano–Sesia–Candès) & Exact Clopper–Pearson Guarantee:** Under exchangeability of calibration and test samples, split-conformal prediction satisfies $\mathbb{P}(Y_{n+1} \in C(X_{n+1})) \ge 1 - \alpha$ for **every** finite $n$ and **any** underlying distribution, with zero parametric assumptions (and exact `Decimal` rank rounding in `croq.py#L45-L52` prevents binary floating-point under-coverage!). Likewise, Clopper–Pearson inversion of the exact Binomial CDF guarantees $\mathbb{P}(p_{\mathrm{err}} \le u_{\mathrm{CP}}) \ge 1 - \delta$ for every finite $(k, n)$ without Gaussian Wald approximation failure at small $k$.
   - **`[EXACT / PROVED THEOREM]`** **Strict Convexity of L2-Platt & Inverse-Temperature NLL + Exact Midpoint Optimality:** Both objectives are globally convex (strictly convex with L2 regularization), guaranteeing unique global optima, and because binary classification metrics (`f1`, `macro_f1`, Youden's $J = \mathrm{TPR} - \mathrm{FPR}$) are piecewise constant between sorted adjacent scores $s_{(i)} < s_{(i+1)}$, sweeping all $n - 1$ midpoints in $O(n \log n)$ is **provably globally optimal** on the empirical split.
   - **`[EXACT / PROVED THEOREM]`** **Strict Positive-Definiteness of Shrunk Covariance:** Since $\hat{\Sigma} \succeq 0$ and $\lambda \operatorname{tr}(\hat{\Sigma})/D + 10^{-5} > 0$, $\Sigma_{\mathrm{shrunk}} \succ 0$ is unconditionally invertible even when support count $n_{\mathrm{res}} < D$.
4. **Where it breaks:**
   - **`[OPEN CONJECTURE / KNOWN BREAKPOINT]`** **Exchangeability Violation (Covariate/Label Shift) & Multiple-Testing Margin Drift:** Both split-conformal `CROQ` and Clopper–Pearson `fit_conformal_margin` require calibration and production queries to be exchangeable (i.i.d.). Under domain drift, OCR degradation (caught partially by Tier-0 `check_text_hygiene`), or label-prior shift, marginal coverage can drop below $1 - \alpha$, and selecting the minimum margin across $M$ candidate cutoffs in `fit_conformal_margin` without a simultaneous family-wise union bound over $M$ can slightly under-cover unless evaluated on a held-out verification split. Furthermore, split-conformal guarantees *marginal* coverage $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$, **not** class-conditional or instance-conditional coverage $\mathbb{P}(Y \in C(X) \mid X = x) \ge 1 - \alpha$ (which is provably impossible distribution-freely for continuous $X$ by Vovk 2012 / Lei–Wasserman 2014).

- **2026-12-08 Upgrades (Online Conformal PID/DtACI, `FS-CRC`, `BatchGCP`/`BatchMVP` & SFT Decontamination — `bd0b4a4`, `cc0605c`, `fs-1tuc`, `fs-8n7v`):**
  - [croq.py](../packages/fast-shared/src/fast_shared/croq.py#L530-L2385) and [fewshot_router.py](../packages/fast-decision-models/src/fast_decision_models/fewshot_router.py#L589-L1526) directly address Section 6.3's exchangeability-shift and subgroup-coverage breakpoints via monotone smooth LAC scores ($s = -\ln \operatorname{clip}(p, 10^{-6}, 1)$), finite-sample weighted CRC (`+B / (sum w_i + 1)`), saturating-tangent Conformal PID + DtACI Fixed-Share hedge (`54/54` $\pm 2\text{ pp}$ shift coverage), simultaneous batch `push_batch` + `pid_t0 = max(t0, max(40, 2*B))` (`fs-1tuc` fixing `B>8` sequential post-update feedback bias), and pure-NumPy Hunter–Lange MM `BatchGCP`/`BatchMVP` (`-51%..-68%` worst-group violation reduction at `< 0.06 ms/item`, `0` SciPy). [decontaminate.py](../packages/fast-shared/src/fast_shared/decontaminate.py#L1-L873) enforces exact + 13-gram + short-substring SFT decontamination across 6 local outcome benchmarks.

---

## Section 7: Consolidated Open Mathematical Conjectures & Known Breakpoints Matrix

The table below collects every `[OPEN CONJECTURE / KNOWN BREAKPOINT]` encountered across the six production architecture families, separating **proved impossibility walls / negative controls** from **open frontier mathematical problems**.

| Breakpoint / Conjecture | Category | Affected Architectures | Quantitative Threshold / Mechanism | Mitigation in `fast-silicon` |
| :--- | :--- | :--- | :--- | :--- |
| **$O(1)$ Recurrent State Recall Wall (*Zoology* / *Repeat After Me*)** | Proved Information-Theoretic Barrier | `fast-qwen4`, `fast-qwen3`, `fast-ocr`, `fast-pplx`, `Kev` | Fixed state $S \in \mathbb{R}^{d_k \times d_v}$ stores $\le d_k = 128$ orthogonal KV pairs per head before Gram interference corrupts verbatim recall | 3:1 hybrid interleaving with QSA / Full Attention layers |
| **Discrete Top-$k$ MoE Router $3\,\text{dB/bit}$ Law & 1-ULP BF16 Tie Cliff** (Paper #2, Thm. 2) | Proved Scaling Breakpoint | `fast-qwen4`, `fast-gemma4` (26B-A4B) | Router-flip rate decays as $\Theta(2^{-R})$ ($3\,\text{dB/bit}$) vs. smooth $6\,\text{dB/bit}$; `29.65%` exact BF16 ties | Never quantize routers below BF16; optional `fp32_router`; FP32 Fisher calibration hooks |
| **Forking-Token CoT Inflation Phase Transition** (Paper #2, Thm. 3) | Proved Phase Transition | `fast-qwen4`, `fast-qwen3` | Backtracking cliff $q_{\mathrm{crit}} = 1 - (2 p_{\mathrm{detect}})^{-1}$ on high-entropy tokens ($H \ge 0.3$ nats) | `RTAQ` 2% `</think>` reserve + Hutchinson FP32 KKT + answer reserve |
| **Non-Commutativity of Hadamard Rotations with Sigmoid / GeGLU / RoPE** | Proved Algebraic Barrier | `fast-qwen4`, `fast-qwen3`, `fast-gemma4` | $\mathcal{H}^\top(\text{SDPA} \odot \sigma(g)) \neq (\mathcal{H}^\top \text{SDPA}) \odot \sigma(g)$ | Apply inverse FWHT-64 strictly *before* `qsa_gate_b1` / `fused_sigmoid_attn_gate`; stop Hadamard before GeGLU on ANE |
| **Associative PLE High-Rank Floor** | Proved Spectral Floor | `fast-qwen4`, `fast-gemma4` | Token-keyed PLE tables ($V \approx 250\text{K}$) have flat singular-value spectra; low-rank SVD/LoRA destroys factual recall | Quantize bits instead of rank (`Q4_g32` Zipf cache in Qwen4; 3-tier `I8/Q6 + Q4 + Q2-g64` in Gemma4) |
| **Random-Geometry Margin Cliff & Cross-Plane Correlation** (Paper #3, Thm. 2–3) | Proved Geometric Barrier | `fast-qwen4` (32B QSA), `fast-qwen3` (32B Sketch) | Margin cliff $k^\star \approx (D_{\mathrm{feat}}-1)/(z^2+1)$; exact cross-plane $\rho = -0.347405$; Gale moment curve collapses below FP64 at 128K | Rank-1 causal cone deflation (`Defl240-Q4-32B`), Jensen-debiased ReLU ($\beta = 0.25$), and $\Sigma^{-1}$ whitening; `ZenMargin` killed |
| **$E_8$ & $D_4$ Universal $L^p$ Phase Transition** (Paper #4, Thm. 1–2) | Proved Phase Transition | `.vpack v3` (`e8_2b`) | Simultaneous sign flip to strict local maxima at $p_*(D_4) \approx 30.59$ and $p_*(E_8) \approx 141.7137\ldots$ | Safe for all practical $L^1, L^2, L^4$ quantization losses ($p \ll 141.71$) |
| **$BW_{32}$ / $BW_{64}$ Venkov 7-Design Rigidity** (Paper #4, Thm. 6) | Proved Geometric Rigidity | `.vpack v3` (`l5_r4`) | 7-design minimal shell locks $BW_{32}$ into a strict local maximum ($-16.24\sigma$) above $G_{\mathrm{Zador}}(32)$ | Escape via non-unimodular Gold-$x^3$ dual-BCH superlattice $L_5 = \sqrt{8}\Lambda_{\mathrm{B}^+}(\mathrm{eBCH}[32,21,6]^\perp)^*$ (`-20.62σ` ray-marching / `-10.16σ` paired tower below Zador) |
| **$L_5$ 496D Shear Eigenvalue (RESOLVED) & Charlier Degree-4 Barrier (OPEN)** (Paper #4 Thm. 7, `fs-rdnd`) | **Shear RESOLVED / Zero-MC OPEN** | `.vpack v3` (`l5_r4`), `l5_metal.py` | $c_{\mathrm{diag}}=+199.04\sigma$, $c_{\mathrm{off}}=+17.60\sigma$ (`L_5` strict 527D min, `-20.62σ` vs. Zador) + non-isometric twin $L_5^{(x^5)}$ (`-48.50σ`); zero-MC Zador proof still hits Charlier deg-4 barrier | Certified via 220k / 1.2M zero-fallback exact CVP + pure-stdlib $|\operatorname{Aut}|=10{,}158{,}080$ |
| **64D Zador–Poisson Wall & Non-Binary $\mathrm{Ne}_{64}$** (Paper #6 Thms. 6–7, `fs-3l0d`) | **Proved Wall / Open Non-Binary** | 64D codecs (`LD14-V`, `fs-wgna`) | 90+ binary/$\mathbb{Z}_4$ constructions saturate at $G_{\mathrm{Zador}}(64)=0.062526$; $BW_{64}$ `-19.29σ` local max + `BW_hybrid_sym` `-9.08σ`; 85-dps sub-Poisson $E_1^{\mathrm{all}} < 1$ on $\mathrm{Ne}_{64}$ & $N_{64}^{(2)}$ | Use `LD14-V` strictly for MLP-only batched ETL (`o_proj` hard-killed); 3-modular $\mathrm{Ne}_{64}$ CVP remains open |
| **Apple10 `M=1` Decode-ALU Wall vs. `B >= 16` Amortization & `B > 8` Shared-Prefix Traps** | **Proved Hardware Law & Active P0s** | All 6 families (`fs-se5v`, `fs-qwk2`, `fs-17jb`, `fs-k7w2`, `fs-e3hc`) | `M=1` `<= 6` lane-cycles/w kills `CPTC` (`69.6 GB/s`) & `L5-V3.0` (`50.7 GB/s`); `B>=8` `int8_blk32` `-21 dB` cliff; Apple10 `N>32` `mx.matmul` `6.16e-3` drift; `fs-72pm` fused NAX LUT `0.775×` | `XOR-Trellis` (`0.56` bit-ops/w, `117–120 GB/s`) + decoupled BF16 prefill; `int8_ef4` auto at `B>=8` + Hydragen shared-prefix KV + `Sink8+Hot32` |
| **Conditional Conformal Coverage & Exchangeability Shift** | Proved Impossibility / Assumption Boundary | `fast-decision-models` (`CROQ`, `calibration.py`) | Distribution-free instance-conditional coverage $\mathbb{P}(Y \in C(X) \mid X=x) \ge 1-\alpha$ is impossible for continuous $X$; shift breaks marginal coverage | Tier-0 `check_text_hygiene`, multi-signal OOS gate, Clopper–Pearson UCB, and `lead_noise_band` abstention |
| **Local Grammar Masking $\neq$ Global Bayes Posterior** | Proved Probabilistic Gap | `fast-qwen3`, `fast-qwen4` | Stepwise renormalization omits future suffix partition mass $Z(x_{\le t})$ of valid CFG continuations | Constrained MTP DFS + exact `WhitespaceGuard`; SMC/importance-sampling needed for exact posterior |
