# Training Dynamics, Optimization, Quantization Geometry & Scaling Laws

First-principles synthesis of feature-learning parameterizations, spectral and
orthogonalized optimizers, low-bit quantization geometry, post-Chinchilla
scaling laws, synthetic data stability, and low-rank adaptation through late
2026. All citations verified via `literature-search-arxiv` and
`literature-search-openalex`.

---

## 1. Parameterization & Non-Lazy Scaling (`muP` -> `CompleteP`)

Hyperparameter re-tuning at trillion-token scale is economically dead. Scaling
parameterizations control whether activations and updates remain $\Theta(1)$
as width $N$ and depth $L$ grow:

- **Maximal Update Parameterization (`muP`)** ([Tensor Programs V, 2203.03466](https://arxiv.org/abs/2203.03466), Yang et al., 2022): Prescribes width-dependent init variance and per-layer learning rates so optimal HPs transfer zero-shot from a small proxy width to a 100x wider target model without collapsing into the lazy NTK regime.
- **Spectral Condition for Feature Learning** ([2310.17813](https://arxiv.org/abs/2310.17813), Yang, Simon, Bernstein, 2023): Distills `muP` into one clean linear-algebraic invariant: for a weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, feature learning holds iff both initialization and single-step updates satisfy
  $$\|W\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \qquad \|\Delta W\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right).$$
  This single equation directly predicts *why* matrix-spectral optimizers (Muon, Scion, Dion) beat coordinate-wise AdamW.
- **CompleteP** ([2505.01618](https://arxiv.org/abs/2505.01618), Dey et al., Cerebras/Princeton/Harvard/ETH, May 2025): Exposes a hidden failure of width-only `muP` and standard $1/\sqrt{L}$ residual scaling: even when learning rates appear to transfer across depth, deeper layers drift into **lazy linearized learning**, wasting depth FLOPs. `CompleteP` enforces joint width-and-depth scaling (including $1/L$ residual scaling paired with matched Adam-family hyperparameters) guaranteeing **non-lazy feature learning across every layer**. Empirical impact: **12-34% compute efficiency gains** over prior SOTA and freedom to pick deeper/narrower shapes tailored to hardware or inference memory roofs.

---

## 2. Matrix-Geometry & Spectral Optimizers

AdamW treats a weight matrix $W \in \mathbb{R}^{m \times n}$ as a flat list of
$mn$ independent scalars, ignoring singular-value structure and wasting steps
re-aligning ill-conditioned directions. The 2024-2026 optimizer shift replaces
coordinate preconditioning with **matrix-level spectral geometry**:

| Optimizer | Verified Source | Update Geometry | Overhead / Comm Bottleneck | Verified Frontier Payoff |
| --- | --- | --- | --- | --- |
| **AdamW** | Baseline | Coordinate-wise $\ell_\infty$-like diagonal preconditioning | $2\times$ weight state; cheap elementwise ops | Robust default for 1D embeddings/norms/biases; poor spectral conditioning on 2D matrices |
| **SOAP** | [2409.11321](https://arxiv.org/abs/2409.11321) (Vyas et al., Sep 2024) | Runs Adam inside Shampoo's slowly updated Kronecker eigenbasis ($L^{-1/4} G R^{-1/4}$) | Periodic eigendecomposition + 2nd-moment Kronecker factors | Cuts pretraining iterations by **>40%** and wall-clock time by **>35%** vs AdamW with only 1 extra HP |
| **Muon (Scaled / Moonlight)** | [2502.16982](https://arxiv.org/abs/2502.16982) (Liu et al., Feb 2025), [Kimi K2 2507.20534](https://arxiv.org/abs/2507.20534) | Newton-Schulz orthogonalization of 2D momentum matrix ($U V^\top$ polar factor) + explicit weight decay + $\sqrt{\max(m,n)}$ RMS update matching | Cubic Newton-Schulz matmuls + all-gather under FSDP/TP sharding | **~2x compute efficiency** vs AdamW; validated on Moonlight (3B/16B MoE, 5.7T tok) and trillion-parameter Kimi K2 |
| **Scion** | [2502.07529](https://arxiv.org/abs/2502.07529) (Pethick et al., Feb 2025) | Stochastic conditional descent with **norm-constrained Linear Minimization Oracles (LMOs)** matched to each layer's operator norm | Same polar/spectral oracle cost as Muon | Unifies Muon and spectral feature learning cleanly; zero-shot HP transfer across width without heuristic scale tweaks |
| **Dion -> Dion2 -> Dion3** | [2504.05295](https://arxiv.org/abs/2504.05295), [2512.16928](https://arxiv.org/abs/2512.16928), [2608.11612](https://arxiv.org/abs/2608.11612) (Ahn, Amsel et al., Microsoft/MIT, 2025-2026) | Low-rank amortized orthonormalization (Dion) -> partial row/col selection (Dion2) -> **Gram Newton-Schulz + symmetric CuTe-DSL kernels + megabatching + fractional-row orthogonalization** (Dion3) | Eliminates FSDP/TP full-matrix gather bottleneck | **Dion3** matches or beats full Muon validation loss while cutting optimizer step time by **up to 6x** |

**Rule of thumb:** Always keep 1D parameters (embeddings, unembeddings/lm_head,
RMSNorm scales, router gates) on AdamW or row-norm LMOs while running
`Muon`/`Dion3` on 2D hidden linear projections. Watch for **attention-logit
explosion** under Muon (mitigate with QK-Norm or QK-Clip as in Kimi K2
[2507.20534](https://arxiv.org/abs/2507.20534)).

---

## 3. Quantization Geometry, Precision Scaling Laws & Low-Bit Pretraining

### Outlier Incoherence via Orthogonal Rotations
Naive round-to-nearest INT4/FP4 breaks because PreNorm Transformers develop
massive channel outliers ([2402.17762](https://arxiv.org/abs/2402.17762)).
Multiplying weight and activation matrices by an orthogonal matrix $Q$ ($Q^\top Q = I$)
is mathematically invariant ($X W = (X Q)(Q^\top W)$) while spreading outlier
energy uniformly across channels (making distributions Gaussian-incoherent):
- **QuIP#** ([2402.04396](https://arxiv.org/abs/2402.04396), Tseng et al., Feb 2024): Randomized Hadamard Transform (RHT, $O(n \log n)$) + hardware-friendly $E_8$ lattice vector codebooks pushing weight-only quantization down to 2 bits.
- **QuaRot** ([2404.00456](https://arxiv.org/abs/2404.00456), Ashkboos et al., Mar 2024): Fuses randomized Hadamard rotations into weights and applies online Walsh-Hadamard transforms before activations and KV cache, unlocking outlier-free end-to-end **W4A4KV4** inference.
- **SpinQuant** ([2405.16406](https://arxiv.org/abs/2405.16406), Liu et al., May 2024): Replaces high-variance random rotations with **learned orthogonal rotations** optimized directly on the Stiefel manifold via Cayley updates to minimize task quantization error.
- **KV Rotation Caveats & Learnable Grids (Late 2026):** Orthogonal rotation is **not** unconditionally safe on KV caches:
  - **CarrierKV** ([2611.26857](https://arxiv.org/abs/2611.26857), Luo et al., Nov 2026): Proves `61%–73%` of cached key energy is a *pre-RoPE constant positional carrier* rotated with position by RoPE; applying Hadamard rotation *without* subtracting this carrier before RoPE worsens `Qwen3-4B` 32K RULER (`79.4 -> 57.7`). Removing the single per-head vector before RoPE raises 32K RULER to `91.1` (beating FP8) and cuts 3-bit TurboQuant 32K PPL delta from `69.7 -> 0.76`.
  - **FlagRot** ([2611.03992](https://arxiv.org/abs/2611.03992), Nov 2026): Shows rotating *flat* 32-channel key slices creates new outlier peaks; selectively storing each 32-channel slice rotated or unrotated outperforms blind full rotation.
  - **Multiplicative-Cone Deflation vs. Additive Centering:** [RaBitQCache (2606.31519)](https://arxiv.org/abs/2606.31519) (ICML 2026) documents that additive centroid re-centering fails on clustered/anisotropic key cones; varying per-key rank-1 cone energy ($s_i e_0$) must be explicitly deflated before 1-bit sign hashing.
  - **SHq** ([2611.02966](https://arxiv.org/abs/2611.02966), Helcig, Killian, Alistarh, Nov 2026): Closed-form 2-parameter learnable non-uniform 1D LUT grid using the unused scale sign bit to mirror the grid, cutting 3–4 bit KL vs uniform scalar baselines; **lattice ceiling check:** exact 1D Gaussian Lloyd-Max caps at `14.62 dB` at 3-bit (`+0.35 dB` over uniform, **`-2.0 dB` below 32D `L5-R4 + Dual-Grid`**) while 16-entry register LUTs hit Apple Silicon shuffle/ALU roofs, so use sign-bit companding on multi-dimensional lattices (`E8-2b WC1_C`, `L5-R4/R5` `w3[15]`) instead of 1D scalar LUTs.
  - **Dual High-Precision Sink + Recent KV Windows (`InnerQ` [2602.23200](https://arxiv.org/abs/2602.23200), `KVSink` [2508.04257](https://arxiv.org/abs/2508.04257)):** Keeping just the first `4–8` attention-sink tokens and latest `32` tokens in BF16 (`< 0.5%` RAM at 32K) carries `25%–35%` of total attention mass, cutting `Q4-QuaRot` KL **`-47%..-57%`** and curing thinking loops—strictly dominating exotic Value codecs (paged `L5-R4` V, 3-bit V `-25 pp` MQAR, `Layer-0 BF16`, or token-axis `FWHT-64` Q2 V which smears haystack noise onto `NoLiMa` needles).
  - **Zero-FWHT Curvature-Weighted Coding, Zero-IMUL Trellis, & Zero-Byte Scale Sign-Bit Companding (`CurveTQ` [2610.09212](https://arxiv.org/abs/2610.09212) / `W7220992697`, `XOR-Trellis` [2610.00432](https://arxiv.org/abs/2610.00432), `Proteus` [W7238642678](https://openalex.org/W7238642678), `EPTQ` [W7225111754](https://openalex.org/W7225111754), `SAGE` [2610.14745](https://arxiv.org/abs/2610.14745)):** Online Hadamard is not universally optimal on anisotropic weights: **`CurveTQ`** proves error-feedback quantization loss is weighted by the **Hessian $LDL^T$ diagonal $D_{ii}$** (not raw $H_{ii}$, explaining why native-basis curvature weighting and Hadamard rotation act as substitutes) and adds factored sub-block scaling + **per-block trellis start states** (`+1–3 pts`); offline diagonal-$H_{ii}$/$D_{ii}$ weighted CVP paired with lattice-dimension-matched Equal-Salience Grouping (`ESG_d`: $d=8$ for $E_8$, $d=32$ for $L_5$) cuts 2–3 bit held-out KL **`-44%..-68%`** while deleting runtime `FWHT-64`. At `2.25 bpw`, lookup-free 4-tap $\mathbb{F}_2$ bit-sliced `XOR-Trellis` (and `Proteus` lookup-free lattice-breaking compute codes; see also `EPTQ` factored $E_8$ PTQ without sign-bit companding) achieves near-3-bit residual KL at `0.56` bitwise ops/weight with zero multipliers or Hadamards. Repurposing the unused sign bit of strictly positive per-group FP16 scales (`WC1_C` 2-bit E8: `-20%..-31%` KL; `w3[15]` 3–4b L5 dual-grid: `-10.2%/-19.9%` 32L KL, `fs-esam`; `.vpack m4w` 1-bit dual-grid retrieval: `+0.42/+0.95 pp` Raw R@10) and $L_\infty$ box Minkowski gauge scaling on symmetric 4-bit lattices (`+0.10 dB`) add free accuracy at `0` extra bytes. For `GPTQ`/`LDLQ` and sensitivity scoring, enforce full-rank calibration (`N_cal >= K`), ridge damping **`d = 0.10–0.20`** (`-10.5%..-19.2%` held-out KL vs `d = 0.01`, dominating multi-pass CD, marginal `FastKron`, and `FlipFlop` Block-OAS), **`>= 8-bit lm_head` / `>= BF16` router guards**, and **strictly disjoint `cal_fit` vs `cal_score`** splits (`fs-3lq8`: in-sample $N_{\text{cal}} < n_{\text{in}}$ nullspace leakage creates `6.4×` cross-width bias and `26.7×` KL mirages).

### Precision Scaling Laws & The Overtraining-PTQ Trap
- **Scaling Laws for Precision** ([2411.04330](https://arxiv.org/abs/2411.04330), Kumar et al., Nov 2024): Quantifies precision $P$ as modulating *effective parameter count* $N_{\text{eff}}(N, P)$. Crucially, proves the **PTQ Overtraining Trap**: as a model is trained on more tokens $D/N$, its weights pack higher information density per bit, causing **post-hoc PTQ loss degradation to grow monotonically worse with $D/N$**. Over-trained small inference models (e.g., 200-2,000 tokens/param) suffer disproportionately from naive PTQ and require native QAT or higher bit-width.
- **BitNet b1.58 2B4T** ([2504.12285](https://arxiv.org/abs/2504.12285), Ma et al., Microsoft, Apr 2025): First open native ternary ($\{-1, 0, +1\}$, 1.58-bit weights + 8-bit activations) model trained from scratch at 2B scale on 4T tokens, matching BF16 peers in ~0.4 GB RAM.
- **ParetoQ** ([2502.02631](https://arxiv.org/abs/2502.02631), Liu et al., Meta, Feb 2025): Unified 1-to-4-bit QAT scaling law showing ternary, 2-bit, and 3-bit QAT dominate the size-accuracy Pareto frontier over 4-bit PTQ. Uncovers a sharp **representational phase transition** between $\ge 3$ bits (stays close to pretrained basin) and $\le 2$ bits (undergoes radical internal reorganization, requiring higher QAT token budgets).

### Native FP8 & FP4 Pretraining (`DeepSeek-V3`, `Quartet`, `Quartet II`)
- **Blockwise FP8** ([DeepSeek-V3, 2412.19437](https://arxiv.org/abs/2412.19437), Dec 2024): Eliminated coarse per-tensor underflow via **1x128 tile-wise activation scaling** and **128x128 block-wise weight scaling** with periodic FP32 promotion in Tensor Core accumulation.
- **Native FP4 Pretraining (`Quartet` & `Quartet II`)** ([2505.14669](https://arxiv.org/abs/2505.14669), Castro et al., May 2025; [2601.22813](https://arxiv.org/abs/2601.22813), Panferov, Alistarh et al., Jan 2026): Naive NVFP4/MXFP4 pretraining diverges primarily from **biased weight gradients ($W_{\text{grad}}$)** and high-variance stochastic rounding (SR). **Quartet II** introduces **MS-EDEN**, an analytically unbiased micro-scaled quantization estimator with **>2x lower quantization error than SR**, applied across forward and backward linear GEMMs alongside Hadamard transforms to deliver **up to 4.2x Blackwell B200 speedup over BF16** at matched convergence.

### Cross-Domain Warning: Quantization-Induced Reasoning Inflation, Scale-Healing QAD/QAT, & MoE Precision Laws
Two independent mid-2026 studies ([2606.25519](https://arxiv.org/abs/2606.25519), Lian et al.; [2606.00206](https://arxiv.org/abs/2606.00206), Lotfi et al.) revealed a hidden serving cliff: INT4/INT3 PTQ on reasoning models increases KL divergence specifically at high-entropy decision tokens, causing models to sample `"wait"`, `"but"`, and `"alternatively"` repeatedly. Result: **CoT Token Inflation** erodes per-token speedups, and in up to **52% of quantized failures** the model already reached the correct answer mid-trace before talking itself out of it. Verified full-text 2026 QAT/QAD/Scale-Healing laws govern how to recover low-bit dense and MoE checkpoints cleanly:
- **Frozen-Code Scale-Only Recalibration & Paradoxes (`ThinkBit`, [2610.34886](https://arxiv.org/abs/2610.34886) / [W7224010208](https://openalex.org/W7224010208)):** Parameterizing per-group scales as $s = s_0 e^r$ with an L2 trust region on $r$ under Forward KL delivers **`~99%`** of post-PTQ recovery from scales alone (confirmed on Apple Silicon `fs-6tth` Stage-0: `2.25 bpw E8-2b WC1_C` `-33.47%` held-out KL, `-39.96%` `ood_nothink`, `-40.38%` `ood_think`, `99.9%` from scales, `0` sign-bit flips, `0` `0x8000`, `0 B`, `1.0005×`), while unfreezing discrete codes suffers on-grid latent stalling. Two mandatory anti-mirage traps: (1) **Weight-MSE Paradox** — KL-optimal scales *increase* local weight MSE (`0.386 -> 0.393`) to cancel cross-layer drift, so **never add a weight-MSE penalty**; (2) **PPL/QA vs `</think>` Completion Inversion** — lower PPL and higher QA can co-occur with a **`-4.5 pp` MATH-500 drop** whenever `</think>` completion falls (`88% -> 69.6%`).
- **On-Policy Candidate-Wise Dynamic KL (`OnQ` / `Right On Q`, [2610.29378](https://arxiv.org/abs/2610.29378) + [2609.26708](https://arxiv.org/abs/2609.26708)):** Fixed-response QAT suffers distributional drift concentrated at high-entropy prefixes; training on on-policy student rollouts with **Candidate-Wise Dynamic KL** (`top20_T ∪ top20_S ∪ {bot}`, teacher smoothing `1e-8`, unsmoothed student keeping `q_bot` gradient, `sg` mixing weight) — pure Dynamic-KL OPD with **NO GRPO** — beats fixed-response QAT by **`+10.26 pts`** on 2–3 bit `Qwen3-8B` and slashes 8-gram repeat loops (**`70% -> 17%`**) and CoT inflation.
- **Mid-Depth Representation Drift Audit (`CKA-QAD`, [2606.05682](https://arxiv.org/abs/2606.05682)):** Logit-KL-only QAD hides severe mid-depth representation drift (**`CKA 0.983 -> 0.740`**) specifically in FFN and hybrid recurrent blocks (Mamba/GDN analogue); always audit sparse decoder-block linear CKA alongside output KL.
- **Post-Trained QAD Data, Epoch & Loss Discipline (`NVIDIA QAD` [2601.20088](https://arxiv.org/abs/2601.20088), `QATFactory` [2609.39223](https://arxiv.org/abs/2609.39223), `EfficientQAT` [2407.11062](https://arxiv.org/abs/2407.11062)):** **Never use CE loss** on post-trained/RL checkpoints (**`-6..-7 pp`**); run strictly **`<= 1` fresh epoch** of fewer **longer** traces (beats short snippets **`+4..+5 pp`** AIME25); keep **ALL** self-generated `</think>` traces including wrong ones; and expect LoRA rank saturation (`r=4 -> 256`).
- **MoE Scale-Healing Triple Guard (`ProQuant` [2610.30779](https://arxiv.org/abs/2610.30779), `RTAQ` [2611.37751](https://arxiv.org/abs/2611.37751), `Beyond 4 bits` [2610.28537](https://arxiv.org/abs/2610.28537), `Scale-QLoRA` [2609.04526](https://arxiv.org/abs/2609.04526)):** Combine (1) `RoCo` inverse router scaling folded into `post_attention_layernorm` (`0 B`), (2) closed-form `SiLU` output-gain initialization + pinning the **`~2%`** `</think>` termination-critical routed experts (`RTAQ`, driving up to `47%` of low-bit infinite loops), and (3) a **broad multi-domain calibration mix** (narrow math/code QAT crashes MoE QA **`-17..-20 pp`**) plus exact forward/export scale ceiling clamping.
- **MoE Two-Rate Frequency Duality (`DuoRate`, [2610.13328](https://arxiv.org/abs/2610.13328), Oct 2026; [2610.20826](https://arxiv.org/abs/2610.20826)):** Under a *storage-rate* budget ($R_{\text{store}}$, e.g., resident unified RAM), routing frequency weights distortion and favors frequent experts (always paired with distortion sensitivity—routing frequency *alone* fails, `2610.20826`); under a prefix-readable *decode-read-rate* budget ($R_{\text{read}}$), routing frequency provably cancels out of every per-expert precision decision.
- **BF16 Calibration & Router Precision Traps ([Lu & Ni, 2611.12634](https://arxiv.org/abs/2611.12634), Nov 2026; [Zhang, 2612.02954](https://arxiv.org/abs/2612.02954), Dec 2026):** Computing per-sequence Fisher/sensitivity backward passes in `BF16` triggers **`4×` prediction blowups** (keep calibration backward hooks in **`FP32`**), while `BF16` MoE router dot-products induce `12%–95.8%` routing flips relative to FP32/Ozaki exact references.

**Audit rule:** always report `CoT Token Inflation Ratio`, `</think>` completion rate, sparse decoder-block linear CKA, and end-to-end wall-time per solved problem under quantization; keep Fisher calibration hooks in `FP32`, never add CE or weight-MSE penalties to low-bit QAD, protect MoE routers + `~2%` `</think>` experts with broad multi-domain calibration, and prefer sign-preserving scale-only QAT (`ThinkBit`/`fs-6tth`) + pure Dynamic-KL on-policy OPD (`OnQ`) over blind PTQ.

---

## 4. Modern Scaling Laws (Beyond Chinchilla)

| Regime | Verified Source | Governing Relation / Finding | Practical Architectural Decision |
| --- | --- | --- | --- |
| **Compute-Optimal Training (Chinchilla)** | [2203.15556](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022) | $N_{\text{opt}} \propto C^{0.5}, D_{\text{opt}} \propto C^{0.5}$ (~20 tok/param) | Valid *only* when inference volume is negligible compared to training FLOPs |
| **Inference-Optimal Over-Training** | [2401.00448](https://arxiv.org/abs/2401.00448) (Sardana et al., 2024) | Minimizes $C_{\text{train}}(N, D) + C_{\text{inf}}(N, N_{\text{req}})$ | For high-demand serving ($\ge 10^9$ requests), train smaller models at 100-2,000+ tok/param; pair with QAT to beat the PTQ overtraining trap |
| **Data-Constrained Scaling** | [2305.16264](https://arxiv.org/abs/2305.16264) (Muennighoff et al., 2023) | Repeating unique data up to **~4 epochs** gives near-zero loss penalty; exponential decay afterward | Allocate excess FLOPs past 4 epochs to larger models, verifier-filtered synthetic data, or code/reasoning curation |
| **Fine-Grained MoE Scaling** | [2402.07871](https://arxiv.org/abs/2402.07871) (Krajewski et al., 2024) | Loss drops monotonically with expert **granularity** $G$; MoE advantage over dense widens with compute | Use fine-grained routed experts + shared experts + Aux-Loss-Free routing (`2408.15664`) |
| **Sparsity Allocation (MoE vs Engram)** | [2601.07372](https://arxiv.org/abs/2601.07372) (Cheng et al., 2026) | **U-shaped loss curve** across sparse budget ratio $\rho = \text{MoE} / (\text{MoE} + \text{Engram})$ | Never spend 100% of sparse parameter budget on MoE; split between conditional compute and $O(1)$ conditional memory |
| **Data Mixing Laws & RegMix** | [2403.16952](https://arxiv.org/abs/2403.16952) (Ye et al.), [2407.01492](https://arxiv.org/abs/2407.01492) (Liu et al.) | Exponential predictability of domain loss from mixture weights; train cheap proxy ensemble + regression (`RegMix`) | Optimize domain mixtures via proxy regression before launching large runs; never hand-guess ratios |

---

## 5. Synthetic Data Stability vs Model Collapse

- **Recursive Replacement Collapse** (Shumailov et al., *Nature* 2024, `doi:10.1038/s41586-024-07566-y`): Replacing real training corpora entirely with successive generations of uncurated model outputs progressively truncates distribution tails until variance collapses.
- **Accumulation Breaks Collapse** ([2404.01413](https://arxiv.org/abs/2404.01413), Gerstgrasser et al., Apr 2024): Proves both analytically and empirically across LMs, VAEs, and diffusion models that **accumulating** synthetic data alongside a fixed anchor of real data completely prevents collapse; collapse is an artifact of *replacement*, not synthetic data per se.
- **Verifier-Filtered Synthetic Scaling** ([2406.07515](https://arxiv.org/abs/2406.07515), Feng et al., Jun 2024): Proves that filtering synthetic samples through an external verifier (code execution, formal/math checks, or even imperfect calibrated discriminators) enables positive scaling laws past human-token exhaustion.

---

## 6. Low-Rank Adaptation, Spectral Init & Model Merging

- **LoRA** ([2106.09685](https://arxiv.org/abs/2106.09685), Hu et al., 2021) updates $W + \frac{\alpha}{r} BA$, but naive attention-only LoRA at FullFT learning rates chronically underperforms full fine-tuning.
- **LoRA Without Regret** (Thinking Machines Lab empirical synthesis, 2025): Establishes exact parity conditions with FullFT: (1) apply adapters to **all linear layers including MLPs and MoE experts** (attention-only starves capacity), (2) use an optimal LR roughly **~10x higher** than FullFT, (3) keep batch sizes small-to-moderate (LoRA pays a larger large-batch penalty than FullFT), and (4) ensure rank $r$ exceeds the dataset's task information capacity (surprisingly low $r$ works in RLVR where bit-rate per episode is tiny!).
- **Geometric Upgrades:** **DoRA** ([2402.09353](https://arxiv.org/abs/2402.09353), Liu et al.) decouples weight magnitude and direction updates; **PiSSA** ([2404.02948](https://arxiv.org/abs/2404.02948), Meng et al.) initializes $A, B$ from the **principal singular values/vectors** of $W$ (freezing the residual tail), accelerating convergence and improving generalization over random Gaussian init.
- **Interference-Free Merging:** Naive weight averaging cancels opposing updates; **TIES-Merging** ([2306.01708](https://arxiv.org/abs/2306.01708), Yadav et al.) trims low-magnitude deltas, elects a consensus sign per coordinate, and averages only sign-aligned updates. For merging heterogeneous LoRA adapters, project adapters into a shared SVD basis before TIES/task arithmetic to avoid rotational subspace mismatch.
- **Anti-Forgetting Stationary Subspace Adapters (`PROUD` + OAS/Woodbury + Norm Clamp & Thinking-Gated Nullspace LoRA):** To adapt a model to narrow targets without eroding OOD capabilities (after automated multi-benchmark SFT decontamination, `fs-8n7v`, and defaulting local UMA training to `8-bit QLoRA` over `ActGRA`/`Fair-Cast`, `fs-6ixj`), enforce either (1) **coordinate-stationary last-layer `PROUD` whitening** using parameter-free **analytical OAS shrinkage + exact $O(n^2 D)$ Woodbury** (`fs-ciex`: `30.1×` faster fit, `6.83×` less precision RAM, `2.55×–7.26×` smaller $\lVert L^{-\top}\rVert_2$, FP64 $P^\top(C+\rho I)P = I$) paired with a **mandatory `0.15×` RMS residual clamp** (unclamped `PROUD` explodes `delta/base` up to `7.6×` and drops OOD `-32 pp`, while clamped single-layer `PROUD` captures `93%` of target gain at `0.00 pp` OOD and `2.59×` less RAM; optional `MoL` KL-disagreement gating [2610.09440](https://arxiv.org/abs/2610.09440) adds multi-layer safety), or (2) **batch-scoped, zero-inference-overhead mergeable `95%`-energy nullspace LoRA (`P_perp`) *without* norm clamping** (clamping unit-norm `P_perp` starves plasticity). **Critical thinking-mode caveat (`fs-6d0m`):** a `95%`-energy non-thinking `P_perp` basis preserved non-thinking OOD (`+3.86 pp` MMLU-285, `+0.01 pp` Cat-4) yet **dropped `enable_thinking=True` MMLU-60 by `-10.0 pp`** — never deploy always-on when thinking CoT is active; require a hard **`enable_thinking=False` runtime bypass** or include thinking activations in $C$. On sliding-window architectures (`W=512`), **batch-scoped hot-swapped playbook LoRAs** recover evicted shared-rubric instructions (`+18.1..+25.6 pp` long-doc field acc, `-29%` KV) with `0.00 pp` non-thinking OOD spill outside the batch.

---

## Verified Reference URLs (arXiv & OpenAlex)
- https://doi.org/10.1038/s41586-024-07566-y (OpenAlex W4400949264)
- https://arxiv.org/abs/2001.08361 | https://arxiv.org/abs/2106.09685 | https://arxiv.org/abs/2203.03466 | https://arxiv.org/abs/2203.15556
- https://arxiv.org/abs/2305.16264 | https://arxiv.org/abs/2306.01708 | https://arxiv.org/abs/2310.17813 | https://arxiv.org/abs/2401.00448
- https://arxiv.org/abs/2402.04396 | https://arxiv.org/abs/2402.07871 | https://arxiv.org/abs/2402.09353 | https://arxiv.org/abs/2402.17762
- https://arxiv.org/abs/2403.16952 | https://arxiv.org/abs/2404.00456 | https://arxiv.org/abs/2404.01413 | https://arxiv.org/abs/2404.02948
- https://arxiv.org/abs/2405.16406 | https://arxiv.org/abs/2406.07515 | https://arxiv.org/abs/2407.01492 | https://arxiv.org/abs/2408.15664
- https://arxiv.org/abs/2409.11321 | https://arxiv.org/abs/2411.04330 | https://arxiv.org/abs/2412.19437 | https://arxiv.org/abs/2502.02631
- https://arxiv.org/abs/2502.07529 | https://arxiv.org/abs/2502.16982 | https://arxiv.org/abs/2504.05295 | https://arxiv.org/abs/2504.12285
- https://arxiv.org/abs/2505.01618 | https://arxiv.org/abs/2505.14669 | https://arxiv.org/abs/2507.20534 | https://arxiv.org/abs/2512.16928
- https://arxiv.org/abs/2601.07372 | https://arxiv.org/abs/2601.22813 | https://arxiv.org/abs/2606.00206 | https://arxiv.org/abs/2606.25519
- https://arxiv.org/abs/2608.11612 | https://arxiv.org/abs/2606.31519 | https://arxiv.org/abs/2610.13328 | https://arxiv.org/abs/2610.20826
- https://arxiv.org/abs/2610.29378 | https://arxiv.org/abs/2611.02966 | https://arxiv.org/abs/2611.03992 | https://arxiv.org/abs/2611.12634
- https://arxiv.org/abs/2611.26857 | https://arxiv.org/abs/2611.37751 | https://arxiv.org/abs/2612.02954 | https://arxiv.org/abs/2508.04257
- https://arxiv.org/abs/2602.23200 | https://arxiv.org/abs/2609.13285 | https://arxiv.org/abs/2610.00432 | https://arxiv.org/abs/2610.09212
- https://arxiv.org/abs/2610.09440 | https://arxiv.org/abs/2610.14745 | https://openalex.org/W7220992697 | https://openalex.org/W7238642678 | https://openalex.org/W7225111754
- https://arxiv.org/abs/2407.11062 | https://arxiv.org/abs/2601.20088 | https://arxiv.org/abs/2606.05682 | https://arxiv.org/abs/2609.04526
- https://arxiv.org/abs/2609.26708 | https://arxiv.org/abs/2609.39223 | https://arxiv.org/abs/2610.28537 | https://arxiv.org/abs/2610.30779
- https://arxiv.org/abs/2610.34886 | https://openalex.org/W7224010208
