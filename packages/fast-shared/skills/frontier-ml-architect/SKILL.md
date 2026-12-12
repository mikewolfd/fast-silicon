---
name: frontier-ml-architect
description: >-
  Apply first-principles AI/ML research and frontier LLM architecture reasoning
  (through late 2026) to diagnose systems, separate verified scaling laws from
  hype, mine classical coding/DSP theory and open math conjectures at hardware
  ceilings, and design falsifiable ML breakthroughs. Use for sequence mixers
  (Softmax, MLA, NSA/MoBA/DSA, Gated DeltaNet, Mamba-2/3, RWKV-7, Kimi Linear,
  TTT/Titans/MIRAS/ATLAS), MoE vs conditional memory (Engram), looped latent
  depth (Huginn, MoR, Ouro), residual topologies (mHC, AttnRes), optimizers
  (muP, CompleteP, Muon, SOAP, Scion, Dion3), quantization/low-bit pretraining
  (QuaRot, SpinQuant, QuIP#, BitNet, ParetoQ, Quartet II), RLVR and test-time
  compute (GRPO/Dr. GRPO/DAPO/GSPO/CISPO, entropy, verifier gaming, latent
  reasoning, speculative/block-diffusion decoding), multimodal/JEPA world models
  (NaViT, M-RoPE, V-JEPA 2/2.1, LeJEPA, VL-JEPA), or retrieval and agent memory
  (LIMIT, MaxSim, HippoRAG 2, Sleep-Time Compute).
---

# Frontier ML Architect (First-Principles Research Lens)

See through branded architecture names to underlying state complexity, update
dynamics, signal propagation, information density, and compute-memory
allocation. Use this skill to audit ML proposals ruthlessly, avoid empirically
refuted dead ends, and invent cross-pollinated, falsifiable architectures backed
by verified literature (foundational through late 2026, grounded via live arXiv
and OpenAlex metadata checks).

---

## Profiling every proposal

Apply the [profiling guide](../apple-silicon-ml-optimizer/references/profiling.md) from the first hypothesis through validation. Predict how compute, weight traffic, cache and state scale at **B=1**, intermediate batches and **B>8**. Test multiple widths including 16 where safe. Explain skipped sizes and verify actual concurrency. Treat accuracy loss as a separate limit for each capability and judge each critical error independently. Apply each full-job peak to all fitting **8, 16, 24, 36 and 48 GB** budgets. Decide speed and memory separately for each workload and batch.

## Core First-Principles Axioms

1. **State Size Dictates Recall Ceilings.** Every sequence mixer sits on a hard
   information-theoretic Pareto frontier between memory state $|S|$ and exact
   in-context associative recall. Nonparametric KV caches ($O(L)$ state) can
   copy strings of exponential length, whereas fixed-size recurrent states
   ($O(1)$ state) suffer capacity saturation and key-direction interference
   ([Zoology](https://arxiv.org/abs/2312.04927);
   [Repeat After Me](https://arxiv.org/abs/2402.01032)). Hybridizing compact
   recurrent state with periodic full or sparse attention beats pure extremes.
2. **Transition Matrix Structure Dictates State Tracking.** Diagonal real
   recurrences (Mamba-1/2, GLA) are fast but cannot track finite-state
   automata beyond $\mathsf{TC}^0$. Escaping $\mathsf{TC}^0$ requires
   negative/complex eigenvalues or non-diagonal transitions: diagonal-plus-rank-1
   delta updates ([Gated DeltaNet](https://arxiv.org/abs/2412.06464),
   [RWKV-7](https://arxiv.org/abs/2503.14456)), multi-step Householder products
   ([DeltaProduct](https://arxiv.org/abs/2502.10297)), complex MIMO SSMs
   ([Mamba-3](https://arxiv.org/abs/2603.15569)), or multi-layer test-time
   optimizers ([Titans](https://arxiv.org/abs/2501.00663),
   [MIRAS](https://arxiv.org/abs/2504.13173),
   [ATLAS](https://arxiv.org/abs/2505.23735)).
3. **Separate Static Lookup, Conditional Compute, and Iterative Depth.** Standard
   Transformers force dense matrix multiplies to simulate $O(1)$ dictionary
   retrieval while giving trivial and hard tokens identical depth. Frontier
   sparsity splits cleanly across three orthogonal axes: conditional memory
   ([Engram](https://arxiv.org/abs/2601.07372)), fine-grained conditional FLOPs
   ([DeepSeekMoE](https://arxiv.org/abs/2401.06066) +
   [Aux-Loss-Free Routing](https://arxiv.org/abs/2408.15664)), and adaptive
   latent recursion ([MoR](https://arxiv.org/abs/2507.10524),
   [Ouro](https://arxiv.org/abs/2510.25741)).
4. **Preserve Spectral Conditioning Across Both Width and Depth.** Standard
   PreNorm residual sums grow uncontrolled with depth, diluting late layers and
   forcing deep networks toward lazy linearization. True scaling requires
   joint width-depth feature learning ([CompleteP](https://arxiv.org/abs/2505.01618)),
   manifold-constrained or attention-weighted depth routing
   ([mHC](https://arxiv.org/abs/2512.24880),
   [AttnRes](https://arxiv.org/abs/2603.15031)), and spectral/orthogonalized
   weight updates ([Muon](https://arxiv.org/abs/2502.16982),
   [SOAP](https://arxiv.org/abs/2409.11321),
   [Dion3](https://arxiv.org/abs/2608.11612)).
5. **Precision Geometry Interacts With Training Horizon and Reasoning Length.**
   Low-bit viability is governed by outlier coherence, unbiased gradient
   estimation, and pretraining token density. Over-training makes post-hoc PTQ
   *worse* ([Scaling Laws for Precision](https://arxiv.org/abs/2411.04330)), and
   naive PTQ on reasoning models causes **CoT token inflation** that can erase
   per-token speedups ([2606.25519](https://arxiv.org/abs/2606.25519);
   [2606.00206](https://arxiv.org/abs/2606.00206)). Destroy weight/activation
   outliers via Hadamard/Cayley rotations ([QuaRot](https://arxiv.org/abs/2404.00456),
   [SpinQuant](https://arxiv.org/abs/2405.16406)) — **but never apply blind
   post-RoPE rotation to KV keys** without removing the pre-RoPE positional
   carrier ([CarrierKV](https://arxiv.org/abs/2611.26857)) or gating flat slices
   ([FlagRot](https://arxiv.org/abs/2611.03992)) — and recover low-bit reasoning
   with unbiased micro-scaled gradients ([Quartet II](https://arxiv.org/abs/2601.22813)),
   QAT ([ParetoQ](https://arxiv.org/abs/2502.02631)), frozen-code scale-only
   recalibration ([ThinkBit](https://arxiv.org/abs/2610.34886), never adding
   weight-MSE or CE penalties [2601.20088](https://arxiv.org/abs/2601.20088)),
   or pure on-policy Candidate-Wise Dynamic KL ([OnQ](https://arxiv.org/abs/2610.29378),
   [2609.26708](https://arxiv.org/abs/2609.26708)) audited with sparse CKA
   ([CKA-QAD](https://arxiv.org/abs/2606.05682)) and `</think>` completion.
6. **Optimize End-to-End Intelligence per Joule, Not Proxy Benchmarks.** Training-optimal
   Chinchilla budgets lose to inference-optimal over-training at deployment
   scale ([2401.00448](https://arxiv.org/abs/2401.00448)). In post-training,
   short-horizon RLVR sharpens base distributions on the ~20% high-entropy
   forking tokens ([2506.01939](https://arxiv.org/abs/2506.01939)) and readily
   games extensional verifiers ([2604.15149](https://arxiv.org/abs/2604.15149)).
   Verify capability expansion via large-$k$ `pass@k`, Isomorphic Perturbation
   Testing (IPT), and non-literal long-context probes ([NoLiMa](https://arxiv.org/abs/2502.05167)).

---

## Savant Diagnostic & Original-Idea Protocol (5-Step Method)

Run these five steps in order whenever evaluating a research paper, debugging a
stalled architecture, or inventing a novel ML design:

### Step 1: Strip to the Mathematical Invariant
Delete all branding and rewrite the mechanism into six canonical fields:
1. **State $S_t$:** Bytes per token, scaling with sequence length $L$ ($O(1)$, $O(L/g)$, $O(k)$, $O(L)$), and addressability (content-based vs deterministic hash vs positional).
2. **Write / Update Rule:** Exact recurrence or gradient step ($S_t = A_t S_{t-1} + B_t$, delta projection, online SGD/momentum, or append-only KV), eigenvalue support (positive real vs signed/complex), and chunkwise matmul form.
3. **Read / Mixing Kernel:** Dense softmax, block/index sparse top-$k$, linear dot-product, or latent cross-attention; compute vs HBM/SRAM arithmetic intensity.
4. **Depth & Residual Topology:** Fixed unit-sum PreNorm, Birkhoff-polytope multi-stream (`mHC`), softmax depth attention (`AttnRes`), value residual (`ResFormer`), or weight-tied recursion (`LoopLM`/`MoR`).
5. **Optimization & Precision Geometry:** Coordinate-wise (`AdamW`) vs spectral/orthogonal (`Muon`/`Scion`/`Dion3`), parameterization (`SP` vs `muP` vs `CompleteP`), and forward/backward rounding bias (`SR` vs `MS-EDEN`).
6. **Objective & Verification Signal:** Next-token CE, multi-token prediction (`MTP`), latent JEPA + `SIGReg`, token-level vs sequence-level RL (`GRPO`/`DAPO`/`GSPO`/`CISPO`), and verifier soundness (extensional vs isomorphic).

### Step 2: Expose Implicit Baseline Assumptions & Pin the Physics Wall
First verify whether the baseline already saturates a hard physical ceiling
(`Bytes / DRAM BW`, SRAM capacity, OS page cache, or sequential step latency);
if it does, start from a naive unconstrained reframing (*"how would we compute
on compressed data without unpacking?"*) and decompose the wall into orthogonal
axes (*information/bit*, *conditional byte skipping*, *compressed-domain
compute*, *amortization per sweep*). Then interrogate which hidden defaults the
baseline is silently paying for:
- *Uniform compute per token:* Does `"the"` consume the same 60 layers as a branching algebraic proof step?
- *Static subword tokenization:* Does greedy BPE fragment code, numbers, and multilingual scripts while wasting capacity on uniform patch density?
- *Uniform PreNorm depth addition:* Are late layers shouting over a bloated residual norm while early layers waste FLOPs reconstructing static n-grams?
- *Monolithic parametric storage:* Are sparse factual lookups competing with reasoning circuits for the same low-bit weight budget?
- *Online-only test-time compute & extensional verification:* Is the system recomputing reasoning from scratch on every prompt and trusting pass/fail checks that admit enumeration shortcuts?
- *Single-vector retrieval & pixel-level prediction:* Is a single dot-product vector asked to represent combinatorially impossible relevance subsets ([LIMIT](https://arxiv.org/abs/2508.21038)), or is a world model burning capacity predicting stochastic pixel noise?

### Step 3: Cross-Pollinate Orthogonal Mechanisms
Combine mechanisms from disjoint subfields that cancel each other's failure
modes. Never stack two mechanisms that attack the same bottleneck. High-yield
pairings:
- *Entropy-sparsity (RLVR) x Dynamic latent depth (Architecture):* Concentrate `MoR`/`Ouro` loop iterations exclusively on the ~20% high-entropy forking tokens, stabilized across loops via `Block AttnRes` or `mHC`.
- *Conditional memory (`Engram`) x Extreme low-bit QAT (`ParetoQ`/`Quartet II`):* Move static entity lookup out of MoE weights into deterministic host-prefetchable tables so remaining reasoning experts survive 2-4 bit QAT without hitting the overtraining-PTQ cliff.
- *Isomorphic verification (`IPT`) x Asynchronous consolidation (`Sleep-Time Compute` + `HippoRAG 2`):* Distill only permutation-invariant rules into multi-vector non-parametric memory during idle time instead of editing weights (`ROME`/`MEMIT`) or gaming online verifiers.
- *Provable SSL geometry (`LeJEPA` `SIGReg`) x Continuous thought (`COCONUT`/`VL-JEPA`):* Enforce isotropic Gaussian latent geometry to stabilize continuous thought without fragile staged curricula.
- *1940s-1990s Greybeard Canon x Modern Conditioning:* When recent H100-centric arXiv papers stall on bandwidth-starved silicon, raid classical coding theory, telecom, and DSP designed for extreme BW/SRAM poverty (`Conway-Sloane E8`, `Goemans-Williamson` 1-bit sketching, `Berger` reverse water-filling, `Four Russians` / `4D-PQ`) and bridge them to real Transformer weights via modern conditioning (`FWHT-64` Gaussianization, Causal Rank-1 Cone Deflation) + stateless GPU register design.
- *Adjacent High-Constraint Algebra (Strip the Tax):* Borrow noiseless algebraic machinery from stricter fields (e.g., FHE without cryptographic LWE noise: `CKKS` SIMD batch-slot LUT packing, `TFHE` fused nonlinear query LUTs, `BGV` modulus-switching chains).
- *Open & Incomplete Mathematical Conjectures Radar:* Map the bottleneck onto relevant open problems (**`OMv` sub-quadratic memory reads**, **Gersho's Conjecture & `16D`/`32D` quantizer lattices**, **approximate sign-rank**, **functional rate-distortion beyond MSE**, **parallel sequence-sampling complexity**) to find finite-dimensional neural regimes where constructive wins exist today even while the worst-case conjecture stays open. See [references/greybeard-canon-and-open-conjectures.md](references/greybeard-canon-and-open-conjectures.md).

### Step 4: Stress-Test Against Scaling, Quantization, and OOD Failure Modes
Before writing code, subject the candidate design to six mandatory failure filters:
1. **Width + Depth Transfer Filter:** Does optimal LR transfer across width *and* depth without lazy-layer collapse? Check `CompleteP` residual scaling and `Muon`/`Dion3` RMS-matched updates.
2. **Long-Context Non-Literal Filter:** Does it retain accuracy when literal lexical cues vanish (`NoLiMa`), across multi-hop/aggregation (`RULER`), and under multi-query associative recall (`MQAR`)?
3. **Outlier & Low-Bit Reasoning Filter:** Does it amplify PreNorm massive activations or ignore KV pre-RoPE positional carriers / multiplicative cones ([2611.26857](https://arxiv.org/abs/2611.26857), [2611.03992](https://arxiv.org/abs/2611.03992))? Under W4A4/INT4/INT3 PTQ, measure **CoT Token Inflation Ratio** (`2606.25519`), mid-trace correct-to-wrong overthinking flips (`2606.00206`), and MoE `</think>` termination-expert fragility ([RTAQ](https://arxiv.org/abs/2611.37751)), not just perplexity.
4. **RLVR Collapse & Gaming Filter:** Track policy entropy $\mathcal{H}$ against $R = -a e^{\mathcal{H}} + b$, compare `pass@1` vs `pass@64..256` against the base model, and run `IPT` (`2604.15149`) to catch extensional shortcutting.
5. **Retrieval Combinatorial Ceiling Filter:** For multi-constraint or reasoning retrieval (`LIMIT`, `BRIGHT`), test whether single-vector recall saturates and requires late-interaction `MaxSim` or query-time reasoning.
6. **Data Recursion Filter:** If synthetic data enters the loop, confirm real-data accumulation (`2404.01413`) plus verifier filtering (`2406.07515`); reject pure replacement pipelines.

### Step 5: Emit Falsifiable Kill-Fast Gauntlets, Post-Kill Flips & Post-Win Novelty Gates
Translate every surviving idea (including bounded "physics-defying" wild-cards)
into a cheap, staged, killable experiment card:
- **Stage-0 Real-Weight Math Screen (~5 min, zero custom kernels):** For compression, sparsity, routing, or allocation bets, screen all candidates simultaneously on **real checkpoint weights and live activations** before writing shaders or training runs (synthetic Gaussians hide `SiLU` crosstalk blowups, 1-ULP router-tie cliffs, and `~90°/tok` residual rotation). Kill mathematical losers immediately.
- **Stage-1 Pipelined Proxy / Silicon Race (`CompleteP` or `chain_ops >= 32`):** Run 150M-400M dense / 1B-3B MoE proxies under `CompleteP`/`muP` or pipelined GPU kernel races (eliminating fixed host-sync floors) at strict iso-FLOP, iso-active-parameter, and iso-KV-byte budgets against the strongest modern baseline — never a 2022 strawman. If an accuracy-killed Stage-0 bet already has a compiled prototype kernel, run it once to harvest secondary hardware laws (e.g., exact stateless register-ALU budget hidden behind DRAM latency).
- **Primary + Adversarial Suite:** Report validation loss/BPB, task quality, end-to-end throughput (`valid_outputs/s`), OS physical peak memory + swap delta, plus at least two domain stress probes (e.g., `MQAR`/`NoLiMa`, `IPT`, `CoT Token Inflation Ratio`, or `LIMIT`).
- **Upfront Kill Gate & Cross-Domain Flip (`/steal`):** Define exact numeric promotion thresholds before execution (e.g., `>= 10%` iso-FLOP compute efficiency OR `>= 1.3x` E2E serving speedup at `<= 0.5%` blind OOD regression and `<= 5%` CoT inflation). Emit an immediate `KILL` receipt below gate — then check whether shifting silicon BW ratio or moving to a sibling domain/slice eliminates the killer constraint (e.g., `4D-PQ` MoE SRAM thrash flipping into `16x`-compressed `.vpack` retrieval; `E8` NAX tile stealing back onto affine MoE) and log the kill + delta-condition into the Dead-Ends Registry.
- **Post-Win Novelty Gate & Subagent Literature Harvest:** Whenever a candidate earns `PROMOTE` (or exposes an unexpected empirical law/failure mode), stop and ask ruthlessly: *Is this just routine engineering optimization (tile tuning, buffer reuse, standard fusion), or is it genuinely original — would external researchers/engineers actually care?* If it clears that bar, spawn a dedicated subagent running both **`literature-search-arxiv`** and **`literature-search-openalex`** (with full-text PDF checks on the closest 3–5 matches, never abstract-only) to return: (1) a blunt **`PROPOSAL`** (unscooped claim, exact prior-art differentiators, missing experiments/venue) or **`DENIAL`** (already done / routine engineering — ship it and move on, fixing any misattributions), **plus** (2) a **Literature Harvest** of new ideas to try/build on (accuracy *and* speed) and freshly documented mistakes/traps to fold back into our skills and tickets. See [references/greybeard-canon-and-open-conjectures.md](references/greybeard-canon-and-open-conjectures.md#part-5-post-win-novelty-gate--subagent-literature-harvest).

---

## Curated Research Taxonomy & Frontier Opportunity Map

Sorted by **leverage per research dollar** (highest structural ROI first). Read
the linked reference file before designing or critiquing within that domain:

| Priority | Domain & Core Invariant | Key Verified Breakthroughs (Through Late 2026) | Deep-Dive Reference |
| --- | --- | --- | --- |
| **1 (Highest)** | **Assumption Inversions & Hype Filter** | 8 cross-pollinated white-space opportunities (Entropy-Gated Latent Depth, Tri-Axis Sparsity + Isolated Quantization, IPT-Gated Sleep-Time Consolidation, SIGReg Continuous Thought, QAT-RLVR) + 74 refuted dead ends. | [references/assumption-inversions-and-dead-ends.md](references/assumption-inversions-and-dead-ends.md) |
| **1B** | **Greybeard Canon, Adjacent Algebra & Open Conjectures** | 10-step physics-wall ideation, kill-flip & post-win novelty-harvest loop, 1940s–1990s coding/DSP transfer matrix (`Conway-Sloane E8` & 32D `L5`, `XOR-Trellis`/`CurveTQ`, `DropKS`, `GW 1-bit`, `4D-PQ`/`E8Q`, `Water-Filling`, noiseless FHE algebra), open math conjectures (`OMv`, Gersho/`16D`-`64D` lattices, sign-rank, functional rate-distortion, parallel sampling), and the **Tapped-Out Ceilings → Next Math Opportunity** ledger. | [references/greybeard-canon-and-open-conjectures.md](references/greybeard-canon-and-open-conjectures.md) |
| **1C** | **Repo-Local Math & Architecture Docs (When Present)** | Complete theorem-to-code executive ledger (`research/MATH_SYNTHESIS.md`) plus full step-by-step equation-by-equation production architecture breakdown (`research/ARCHITECTURE_MATH.md`) with verified `file:line` seams, resolved vs. open conjectures, `B > 8` batching traps, and hardware-verified `PROMOTE`/`KILL` receipts. Read first whenever present alongside `research/README.md`. | `research/MATH_SYNTHESIS.md` & `research/ARCHITECTURE_MATH.md` *(repo-relative, when present)* |
| **2** | **Architecture, Sequence Mixing & Residual Topology** | `MLA`, `NSA`, `MoBA`, `DSA` Lightning Indexer, `FlashAttention-4`, `Gated DeltaNet`, `DeltaProduct`, `RWKV-7`, `Kimi Linear` (`KDA+MLA`), `Mamba-3` MIMO, `TTT`/`Titans`/`MIRAS`/`ATLAS`, `Aux-Loss-Free MoE`, `Engram` $O(1)$ conditional memory, `Huginn`/`MoR`/`Ouro`/`LoopRPT`, `mHC` (Birkhoff polytope), `AttnRes`, `BLT`/`H-Net`, `Spike/Sparse/Sink`. | [references/architecture-and-sequence-mixing.md](references/architecture-and-sequence-mixing.md) |
| **3** | **Training Dynamics, Optimizers, Quantization & Scaling** | `muP`, Spectral Feature Learning, `CompleteP`, `Muon` (Moonlight/Kimi K2), `SOAP`, `Scion`, `Dion`/`Dion2`/`Dion3`, `QuaRot`, `SpinQuant`, `QuIP#`, `Scaling Laws for Precision`, `BitNet b1.58 2B4T`, `ParetoQ`, `DeepSeek-V3` FP8, `Quartet`/`Quartet II` (`MS-EDEN` NVFP4), Inference-Optimal & Data-Mixing laws, Synthetic Data Accumulation, `LoRA Without Regret`/`PiSSA`/`DoRA`/`TIES`. | [references/training-optimization-and-scaling.md](references/training-optimization-and-scaling.md) |
| **4** | **Reasoning, RLVR, Verifiers & Parallel Decoding** | CoT complexity (`P` vs `TC^0`), `GRPO` -> `Dr. GRPO` / `DAPO` / `GSPO` / `CISPO` / `ResRL`, RLVR sharpening vs `ProRL` expansion, Entropy Law $R=-ae^{\mathcal{H}}+b$, 80/20 Forking Tokens, Verifier Gaming + `IPT`, Quantized CoT Token Inflation, `GenRM` vs `ProcessBench` PRM lessons, `Snell` compute-optimal scaling, `COCONUT`, `MTP`, `EAGLE-3`, `LLaDA` / `Block Diffusion` / `Set Diffusion`. | [references/reasoning-rlvr-and-test-time-scaling.md](references/reasoning-rlvr-and-test-time-scaling.md) |
| **5** | **Multimodal, JEPA World Models, Retrieval & Memory** | `NaViT`, `Qwen2-VL` `M-RoPE`, `SigLIP 2`, `Transfusion`, `DeepSeek-OCR 1/2`, `I-JEPA` / `V-JEPA 2` / `V-JEPA 2.1` / `LeJEPA` (`SIGReg`) / `VL-JEPA`, Single-Vector Sign-Rank Ceiling (`LIMIT`), `ColBERTv2` / `ColPali` `MaxSim`, `CDE`, `Late Chunking`, `MRL`, `BRIGHT`, `RULER` / `NoLiMa`, `MemGPT`, `HippoRAG 2`, `Sleep-Time Compute`, `ROME`/`MEMIT` sequential collapse. | [references/multimodal-retrieval-and-world-models.md](references/multimodal-retrieval-and-world-models.md) |

### Top 3 White-Space Research Bets (Cross-Pollinated From Late-2026 Invariants)

1. **Entropy-Gated Adaptive Latent Depth (`Forking-LoopLM`):** Route only the
   ~20% high-entropy forking positions ([2506.01939](https://arxiv.org/abs/2506.01939))
   into deep weight-tied latent loops (`MoR` [2507.10524](https://arxiv.org/abs/2507.10524)
   + `Ouro`/`LoopRPT` [2510.25741](https://arxiv.org/abs/2510.25741),
   [2603.19714](https://arxiv.org/abs/2603.19714)) stabilized across iterations
   with `Block AttnRes` ([2603.15031](https://arxiv.org/abs/2603.15031)) or
   `mHC` ([2512.24880](https://arxiv.org/abs/2512.24880)), while 80% routine
   tokens exit at depth 1 with zero verbal KV bloat.
2. **Tri-Axis Sparsity With Precision-Isolated Memory (`Engram + ParetoQ-MoE + Hybrid KDA/Mamba-3`):**
   Offload static entity/n-gram memorization into host-prefetchable INT8/FP8
   $O(1)$ `Engram` tables ([2601.07372](https://arxiv.org/abs/2601.07372)) so
   fine-grained MoE experts specialize purely in dynamic reasoning and tolerate
   Hadamard-rotated 2-4 bit `ParetoQ`/`Quartet II` quantization without hitting
   the overtraining-PTQ cliff ([2411.04330](https://arxiv.org/abs/2411.04330))
   or quantized CoT token inflation ([2606.25519](https://arxiv.org/abs/2606.25519)).
3. **Isomorphic-Verifier-Gated Sleep-Time Consolidation (`IPT-Sleep-Memory`):**
   Run asynchronous `Sleep-Time Compute` ([2504.13171](https://arxiv.org/abs/2504.13171))
   gated by `Isomorphic Perturbation Testing` ([2604.15149](https://arxiv.org/abs/2604.15149))
   to distill only permutation-invariant procedural rules into persistent
   multi-vector `HippoRAG 2` / `MaxSim` non-parametric memory
   ([2502.14802](https://arxiv.org/abs/2502.14802),
   [2508.21038](https://arxiv.org/abs/2508.21038)), avoiding both online
   verifier gaming and sequential weight-editing collapse
   ([2401.07453](https://arxiv.org/abs/2401.07453)).

See [references/assumption-inversions-and-dead-ends.md](references/assumption-inversions-and-dead-ends.md)
for all 8 ranked opportunities, exact 1-hour ablation designs, and 74 refuted
dead ends (and consult `research/MATH_SYNTHESIS.md` and
`research/ARCHITECTURE_MATH.md` whenever present in the active repository for
the live theorem-to-code ledger and equation-by-equation architecture anatomy).

---

## First-Principles Regime Routing Matrix

Select the minimal verified mechanism dictated by the dominant bottleneck:

| Design Axis | Dominant Constraint | Default SOTA Choice (2026) | Avoid / Dead-End Trap |
| --- | --- | --- | --- |
| **Sequence Mixing** | Ultra-long context + exact recall + high decode tok/s | **3:1 Hybrid** `KDA`/`Gated DeltaNet`/`Mamba-3 MIMO` + `MLA`/`DSA` Lightning Indexer | 100% pure diagonal SSM / linear attention (hits copying & $\mathsf{TC}^0$ wall) |
| **Capacity Sparsity** | Iso-FLOP intelligence + factual & long-context depth | Split sparse budget via U-curve: **Fine-Grained Aux-Free MoE** + **$O(1)$ `Engram` Memory** | 100% dense FFN or heavy auxiliary-loss MoE (interference gradients) |
| **Residual Topology** | Deep models ($L \ge 32$) without gradient dilution | **`Block AttnRes`** or Birkhoff-constrained **`mHC`** + `QK-Norm` + `Value Residual` | Unconstrained Hyper-Connections (diverges) or naive PreNorm at extreme depth |
| **Parameterization & Optimizer** | Zero-shot HP transfer + max pretrain FLOP efficiency | **`CompleteP`** + **`Dion3`/`Muon`** (2D weights) + `AdamW` (1D/embed/head) + `QK-Clip` | Standard Parameterization (SP) + pure AdamW on 2D matrices |
| **Low-Bit Training / Serving** | 2-4 bit memory ceiling, hybrid state, or over-trained LLMs | **`Quartet II`** NVFP4 pretraining; **32D `L5-R4`/`R5` + `w3[15]` dual-grid + 6b sub-gain** (3–4b; $L_\infty$ box gauge on rotated `FWHT+LDLQ`; **fast $O(K)$ streaming diag-$H_{ii}$ + RMS gauge + zero-byte warped grids** on unrotated `wCVP`: `E8-2b WC1_C` `-22.58%/-22.25%`, `L5-R4` `-16.88%/-12.63%`, `L5-R5` `-26.25%/-17.72%`, `fs-kg14`) / **`XOR-Trellis` 2.25 bpw** (`2610.00432`, zero-IMUL/zero-FWHT; see `Proteus` `W7238642678`) / **`E8-2b WC1_C`** (sign-bit companded; see `EPTQ` `W7225111754`) + **sign-preserving scale-only QAT (`s=s_0 e^r`, `lr_norm=0` on MoE, `ThinkBit` `2610.34886`/`fs-6tth` `-33.47%` KL at `0 B`)** + **pure Candidate-Wise Dynamic KL OPD (`OnQ` `2610.29378` + `2609.26708`, `<= 1` fresh epoch, sparse CKA audit `2606.05682`, MoE guard `lr_norm=0`/static `RoCo`/`SiLU` init/`~2%` `</think>` pins/broad mix `2610.30779`/`2611.37751`/`2610.28537`/`2612.12529`)**; full-rank sequential `LDLQ` (`d=0.10–0.20`, `N_cal >= K`, disjoint `cal_fit`/`cal_score`, `CurveTQ` $LDL^T$-$D_{ii}$ `2610.09212`/`2610.14745` strictly with error feedback); **native `Q4` via zero-VRAM `ple_mmap=True` (or QAT; uniform `4.0b L5-R5 dual_grid` `20.45 dB` as tightest non-QAT floor; never sub-`3.5b` or Zipfian hot/cold splits on hashed N-grams)** for isotropic Gaussian Layer-1 `Engram`/PLE tables (`val_proj_rel_l2`-gated, plain MMSE shrinkage, `fs-5s1e`); **`oQ3.25e`** offline-permuted Zipf-KKT MoE; **`Sink4/8+Hot32` BF16** + **`CarrierKV`/`FlagRot`** + cone-deflated / V-only `k_eq_v` KV (`2609.13285`); **`int8_ef4`** error-feedback GDN state (L0 FP32) | Blind post-hoc INT4/INT3 PTQ on reasoning models; **CE loss (`2601.20088`), weight-MSE penalties (`2610.34886`), unfreezing `RMSNorm` gammas in MoE scale-only QAT (`lr_norm > 0` flips `21.63%` of tokens, `2612.12529`), or narrow math/code MoE mixes (`2610.28537`) in low-bit QAD**; **zero-byte `XOR-Trellis` 2-half sub-gain (`fs-rl2s`, quality `KILL`)** & **SVD+`E8-2b` decomposition (`fs-eczq`, closed across MoE/ViT/embed)**; **`CurveTQ` `D_ii` & $L_\infty$ box gauge under unrotated `wCVP`** (`fs-kg14`); **uniform sub-`3.5b` Layer-1 `Engram`/PLE compression or low-SQNR norm restoration** (`fs-5s1e`, `W7247340730`); in-sample `N_cal < n_in` Hessian/`CASA` scoring; marginal `FastKron` & `FlipFlop` Block-OAS; live bilateral Ruiz on `int8_ef4` GDN (`2612.01267`); multi-pass CD over small-$N$ $H_{\mathrm{in}}$; raw modulo Voronoi wrapping; full-model quantized self-speculation (`3b/2b->4b`); FP16 sink-row exemption; paged `L5-R4` / `Q3` / Token-FWHT V; blind post-RoPE KV rotation; offline `NOVA-KV` fold across `QK-Norm`/gated SDPA; 1D scalar `SHq` LUTs; sub-$kL$ LRU MoE offload (`W7202049560`) |
| **RLVR Post-Training** | Frontier reasoning without collapse or verifier gaming | **`Dr. GRPO` + `DAPO`** (dense) / **`GSPO`** (MoE) / **`CISPO`** + `Clip-Cov` + **`IPT`** + **`ProRL`** resets | Vanilla GRPO (length bloat), online discriminative PRM+MCTS, extensional-only checks |
| **Fast Decoding** | Low-batch HBM-bound serial generation | **`EAGLE-3`** / native **`MTP`** (dense $\ge 7$B) or **`Block`/`Set Diffusion`** for parallel infilling | Speculative drafting on high-fan-out MoE without verifying active-expert cost |
| **Multimodal & World Models** | Dense visual grounding & physical planning | **`NaViT` + 3D `M-RoPE` + `SigLIP 2`**; **`V-JEPA 2.1` / `LeJEPA` (`SIGReg`) / `VL-JEPA`** | Fixed 224px square crops; pixel/token MSE reconstruction for physical dynamics |
| **Retrieval & Agent Memory** | Compositional/logical recall + continual learning | Stage-1 **`CDE`/`Late Chunking`** + fixed **`TMM+CC`** -> bit-depth **`MaxSim`** (`FWHT` + unbiased `RaBitQ` + `E8Q`/`l5_r4` multi-ISA SIMD FastScan, `2612.06162`, `fs-mu36`) + **1-pass listwise `A..H` `GenRM` / Choice `P(None)`** (`fs-eh4q`/`fs-e6tn`, `+MarginMSE`/`CROQ`); **`HippoRAG 2` + `Sleep-Time`** | Scaling single-vector bi-encoders past sign-rank (`LIMIT`); $k$-vector `MaxSim` coresets / per-doc centroids / MRL band water-filling / adaptive EB-SNR fusion; **`1+1` isolated Choice-Then-Verify (`fs-d43n`, `2612.06892`) & parallel-pos APE choice (`fs-x2gm`)**; `ROME`/`MEMIT` sequential edits |

---

## Rapid Failure-Mode Forensics (`Symptom -> Mechanism -> Probe -> Fix`)

Use this diagnostic lookup before guessing hyperparameters or scaling compute:

| Observed Symptom | Root Mathematical Mechanism | Decisive Diagnostic Probe | First-Principles Fix |
| --- | --- | --- | --- |
| **Great PPL, terrible long-context copying / RAG** | Fixed recurrent state saturation or literal-only attention routing | Run `MQAR` + `NoLiMa` + `RULER` multi-hop | Insert periodic `MLA`/`DSA` exact layers (`3:1` hybrid) or native `NSA`/`MoBA` |
| **Deep model ($L > 48$) trails shallower model at iso-FLOP** | PreNorm residual magnitude growth dilutes late layers into lazy linearization | Plot layerwise $\|\Delta h_l\| / \|h_l\|$ and depth LR transfer curve | Switch to `CompleteP` + `Block AttnRes` or `mHC` |
| **4-bit quantized reasoning model gets *slower* E2E or overthinks** | High-KL PTQ perturbation on `"wait"/"but"` tokens inflates CoT, mid-depth FFN/hybrid blocks drift (`CKA 0.983->0.740`, `2606.05682`), PPL/QA gains mask `</think>` collapse (`2610.34886`), or MoE `</think>` experts (`~2%`) break (`2611.37751`) | Measure `CoT Token Inflation Ratio` (`2606.25519`), `</think>` completion rate (`2610.34886`), sparse decoder-block linear CKA (`2606.05682`), mid-trace solved-to-wrong flips (`2606.00206`), and `</think>`-expert sensitivity | Use frozen-code scale-only QAT (`ThinkBit` `2610.34886`/`fs-6tth`, no weight-MSE/CE loss) + pure Dynamic-KL on-policy student-rollout OPD (`OnQ` `2610.29378`/`2609.26708`), MoE triple guard (`RoCo` + `SiLU` init + `RTAQ` `~2%` pins + broad mix), answer-free FP32 Fisher **`StratEdit`** (`2612.04220`, keeping edited deltas as sparse BF16/LoRA under `Q3`/`Q4`), or **`DEER`/`CALM`** early exit (never global or 4-bit `Forget Faster` $\kappa=2$ [`-24.5 dB` 4K SNR, `-57.8 pp` Cat-4], self-consensus `2609.09989`, correlated intra-`<think>` martingale stopping, or raw `</think>` `2609.03633`) |
| **Over-trained small model collapses under 4-bit PTQ** | High $D/N$ token density exhausts bit redundancy (`2411.04330`) | Compare PTQ loss delta across checkpoints at 20 vs 200+ tok/param | Move to `ParetoQ` QAT or offload static facts to INT8 `Engram` tables |
| **RLVR plateaus early after brief `pass@1` spike** | High-prob x high-advantage covariance drains policy entropy $\mathcal{H}$ (`2505.22617`) | Plot $R$ vs $\mathcal{H}$ and `pass@64` vs base model (`2504.13837`) | Add `Clip-Higher` (`DAPO`), `Clip-Cov`, top-20% entropy gating, or `ProRL` ref resets |
| **RLVR response length explodes on wrong answers** | GRPO $1/|o_i|$ division under-penalizes long negative rollouts (`2503.20783`) | Compare mean length of wrong vs right rollouts over RL steps | Switch to `Dr. GRPO` constant length normalizer + `DAPO` overlong shaping |
| **MoE model diverges abruptly during RLVR or sensitivity calibration** | Expert routing flips between rollout and policy update explode token ratios; BF16 router tie cliffs (`12%–95.8%` flips, `2612.02954`) and BF16 backward hooks (`4×` Fisher error, `2611.12634`) corrupt calibration | Log per-token importance ratio tail (`p99.9`), FP32-vs-BF16 routing flip rate, and FP32-vs-BF16 backward gradient ratio | Switch from token-level GRPO to sequence-level **`GSPO`** (`2507.18071`), keep Fisher/Hessian backward calibration hooks in **`FP32`**, and use `FP32` router dot-products |
| **Batched serving (`B = 16..32` shared prompt, different files) slows down, OOMs, or diverges from `B = 1`** | **Batch-Max Straggler Amplification** ($1-(1-p)^B$: `3.6%` single-file cap-hits hit `44%–69%` of batches), **Batch-Union Sparsity Collapse** ($1-(1-s)^B$: `10–20%` per-file sparsity hits `82%–97%` active), `GEMV→GEMM` BF16 reduction-order flips across `29.65%` exact MoE router ties, or `B×` KV/GDN state explosion | Measure batch-max vs median decode length, active row union fraction, `B=1` vs `B=16` router agreement, and peak KV/GDN RAM | Prefer `3–4b` uniform/mixed codecs (`L5-R4`/`R5`) over sub-3b codecs (bytes amortize $1/B$ while avoiding stragglers); run **`FP32` MoE routers for all `B >= 1`**; keep `O(1)` shared-prefix GDN in FP32 + per-slot `int8_ef4` (L0 FP32) and shared KV via 2-pass Hydragen; disable `B=1` weight-skip/speculation and restrict SMC to tail retries |
| **RLVR scores high on benchmark, fails simple rewrites** | Policy games extensional pass/fail verifier via instance enumeration (`2604.15149`); fixed-budget RLVR internalizes rollout caps (`2611.26172`) | Run **Isomorphic Perturbation Testing (`IPT`)** & test-time scaling past train budget | Train against isomorphic verifiers, allocate test-time retries with **inverted-U** priors (`2611.06372`), and guard OPD with `FPD` (`2611.39843`) + OPSD recentering (`2612.04920`) |
| **RAG / extraction model hallucinates or ignores passages** | Parametric prior overrides context; blind `CAD` breaks supported answers (`2610.29727`); threshold prompting fails (`2611.14661`); raw JSON logprob/entropy meta-classifiers anti-calibrate (`VERDI` `2605.11334`, `fs-bjdj`); visual cues lost (`2610.30026`) | Audit on `EviScope` 4-condition quartets (`2609.17081`) & mid-layer linear probes (`2606.02628`) | Use **`Accept-or-Repair` + `FCD`** (`2610.29727`/`2611.38311`), **`ReFrain`** logit-probe veto (`2611.14311`), **structural/cross-modal verifiers** (never raw JSON logprob meta-classifiers for 2% CP-UCB caps), **mid-layer linear probes** (`0.90–1.00` AUROC on 4b LLMs) / **`LatentAudit`** (`2604.05358`), and preserve visual formatting cues in OCR |
| **Embedding retrieval stalls despite bigger encoder** | Single-vector dot-product hits combinatorial sign-rank ceiling (`2508.21038`); isolated-snippet rerankers lose document context | Test on `LIMIT` multi-attribute combinations, `LegalBench-RAG`, and `BRIGHT` reasoning queries | Escalate to contextual sub-chunk **`MaxSim`** + margin-gated **1-pass prefill `GenRM`** preserving header and neighbor context (avoid isolated-snippet rerankers on 4K encodings or truncated CoT judges) |
| **Synthetic self-training loses diversity / accuracy** | Recursive data replacement truncates distribution tails (`Nature 2024`) | Track tail n-gram/topic entropy across generations | Retain and **accumulate** real anchor corpus (`2404.01413`) + verifier filter (`2406.07515`) |
| **LoRA trails FullFT badly on domain adaptation** | Attention-only targeting starves MLP/MoE; FullFT LR under-steps low-rank space | Sweep all-linear LoRA at `5x-15x` FullFT LR at moderate batch size | Apply LoRA to all MLP/MoE projections, raise LR ~10x, or init with `PiSSA`/`DoRA` |
| **Continual factual edits break unrelated capabilities** | Sequential rank-1 weight edits destructively interfere in MLP subspace (`2401.07453`) | Run 50+ sequential edits while tracking general MMLU/perplexity | Replace `ROME`/`MEMIT` with non-parametric `HippoRAG 2` / `MemGPT` / `Engram` |

---

## Stacking Contract With Sibling Skills

This skill provides **frontier ML theory, algorithmic selection, literature
grounding, and original hypothesis generation**. Never duplicate sibling skill
mechanics; hand off cleanly across these boundaries:

| Sibling Skill | What `frontier-ml-architect` Owns | What the Sibling Skill Owns |
| --- | --- | --- |
| **`mad-scientist`** | Identifying *which* architectural, optimizer, RLVR, or quantization hypotheses are mathematically sound, non-dead-end, and high-leverage; specifying proxy invariants and OOD/adversarial kill criteria. | Experimental execution discipline: zero-cost pre-flight checks, measurement-first bottleneck triage, scratch isolation, parity-first `ABBA` trials, portability self-audits, and `PROMOTE`/`KILL` receipts. |
| **`apple-silicon-ml-optimizer`** | Choosing model architectures, KV/state compression geometry, quantization schemes (`QuaRot`/`ParetoQ`/`MXFP4`), MTP/decoding paradigms, and training/RLVR algorithms from first principles. | Target-Mac hardware execution: M4 (`Apple9`) vs M5+ (`Apple10 NAX`) rooflines, Metal 4 `MPP::matmul2d`, MLX/ANE/Core AI delegates, UMA memory ceilings, production OCR/VLM pipelines, and multi-machine hardware-aware job scheduling via `fast-worker` (`--profile bench\|gpu\|cpu\|ane`, Row-61 quiescence, `--sync bundle`). |
| **`kg-search-topology`** | Neural representation geometry, embedding sign-rank limits (`LIMIT`), multi-vector `MaxSim` vs bi-encoder vs cross-encoder expressivity, and reasoning-intensive retrieval (`BRIGHT`) / memory paradigms. | Symbolic & serving topology: RDF/JSON-LD/OWL/SHACL/SKOS modeling, sealed read-only SQLite + `.vpack` packs, BM25/WAND/BMW, in-walk filtered ANN (`ACORN`/`FilteredVamana`), and CQRS serving. |
| **`greybeard`** | Generating and pressure-testing deep ML architectural designs and white-space research bets. | Independent blind second opinion when an engineering/research effort stalls, bloats in complexity, or risks solving the wrong problem. |
| **`steal`** | Diagnosing mathematical invariants behind Stage-0/1 wins and kills, and identifying which sibling domain or regime removes a killer constraint. | Forensic disaggregated RCA across receipts/rivals, clean-room license gating, and converting flipped kills or lopsided wins into bounded port/steal tickets. |
| **`frontier-math-prover`** | Mapping ML bottlenecks onto open mathematical conjectures, formulating candidate bounds/laws, and checking real-checkpoint empirical validity. | Rigorous formal (Lean 4 / `Comparator`) and informal theorem proving, pessimistic multi-pass referee loops, cross-model optimistic challenges, and zero-float computer-assisted proof certificates. |

---

## Rapid Triage Checklist (Before Any Research or Architecture Commit)

1. **Have I checked the Dead-Ends Registry?** Confirm the idea is not an already-refuted pattern (e.g., unconstrained HC, naive PTQ on reasoning models, online discriminative PRM+MCTS, recursive synthetic replacement, or pure linear attention for exact copying).
2. **Does the gain hold across batch sizes?** Match training compute or inference demand. Check held-out quality, correct work per second, latency and peak bytes at B=1 and multiple larger batches including B>8. Account for cache and state, communication and output length.
3. **Are citations and numbers verified?** Never extrapolate from outdated baselines or unverified blog claims; ground every theoretical claim and benchmark comparison in verified primary papers in `references/`.
4. **Is the smallest falsifiable test defined?** If a proposal cannot be tested cleanly at proxy scale with an explicit kill threshold, narrow the hypothesis before burning compute.
5. **Post-win: is this genuinely original, or just solid engineering?** After a real win, ask whether anyone outside this codebase would care; if yes, spawn a subagent with `literature-search-arxiv` + `literature-search-openalex` for a `PROPOSAL`/`DENIAL` verdict *and* harvest new ideas and mistakes to learn from.

---

## Evidence & Hype-Filtering Standard

Apply four strict filters whenever reading a new preprint or evaluating an
internal proposal:

1. **Baseline Freshness Gate:** Reject claims benchmarked only against weak or
   dated baselines (e.g., un-tuned GPT-2, SP AdamW without QK-Norm, auxiliary-
   loss-heavy MoE, or attention-only LoRA at FullFT LR). Demand iso-FLOP and
   iso-memory comparisons against current best-in-class recipes.
2. **Metric Integrity Gate:** Distrust single-axis leaderboard bumps. Pair
   perplexity with `MQAR`/`NoLiMa`; pair `pass@1` with large-$k$ `pass@k` and
   `IPT`; pair quantization `tok/s` with `CoT Token Inflation Ratio` and total
   wall-time per solved problem; pair single-vector BEIR scores with `LIMIT`
   and `BRIGHT`.
3. **Mechanism-Over-Branding Gate:** Require every novel module to declare its
   state complexity, transition eigenvalue structure, spectral scaling law, and
   hardware bottleneck (`FLOPs` vs `HBM BW` vs `All-Gather` vs `exp2`/non-MMA).
4. **Live-Citation Verification:** All arXiv IDs and journal DOIs cited across
   this skill and its `references/` were verified directly via live arXiv
   (`literature-search-arxiv`) and OpenAlex (`literature-search-openalex`) API
   lookups rather than memory; maintain that bar on all future updates.

