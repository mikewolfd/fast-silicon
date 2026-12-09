# Reasoning, RLVR, Verifiers, Test-Time Compute & Parallel Decoding

First-principles analysis of why test-time computation unlocks complexity
classes unreachable by fixed-depth forward passes, how RLVR policy optimization
actually works (and breaks), when RL expands vs sharpens base capabilities,
and how latent reasoning and parallel/diffusion decoding reshape inference
economics through late 2026. All arXiv IDs verified via `literature-search-arxiv`.

---

## 1. Formal Expressivity of Reasoning Compute

- **Fixed-depth Transformers are circuit-bounded:** Without intermediate steps, constant-depth log-precision Transformers sit inside uniform $\mathsf{TC}^0$, incapable of simulating arbitrary finite-state machines, graph reachability, or deep sequential arithmetic.
- **Chain-of-Thought Unlocks $\mathsf{P}$** ([2310.07923](https://arxiv.org/abs/2310.07923), Merrill & Sabharwal, ICLR 2024): Proves exact complexity separation by decoding length $T(n)$:
  - $O(\log n)$ steps barely extends $\mathsf{TC}^0$.
  - $O(n)$ steps recognizes all regular languages.
  - $\text{poly}(n)$ steps recognizes **exactly $\mathsf{P}$** (all polynomial-time problems).
- **Architectural Implication:** Any mechanism providing variable sequential depth (explicit CoT tokens, looped latent depth [Ouro/Huginn], or continuous thought [COCONUT]) buys *circuit depth*, not just extra parameter capacity.

---

## 2. RLVR Policy Optimization: Dissecting GRPO to GSPO / CISPO

Post-training with verifiable rewards (**RLVR**, popularized at frontier scale
by [DeepSeekMath, 2402.03300](https://arxiv.org/abs/2402.03300) and
[DeepSeek-R1, 2501.12948](https://arxiv.org/abs/2501.12948)) eliminates the
value-function critic network by estimating baselines from a group of $G$
rollouts $\{o_i\}_{i=1}^G$ per prompt. Yet vanilla GRPO contained subtle
mathematical biases exposed in 2025-2026:

| Algorithm | Verified Source | Exact Mathematical Mechanism | Bug Fixed / Strength |
| --- | --- | --- | --- |
| **GRPO** | [2402.03300](https://arxiv.org/abs/2402.03300), [2501.12948](https://arxiv.org/abs/2501.12948) | Group-normalized advantage $A_i = (r_i - \bar{r})/\text{std}(r)$; per-response length average $1/|o_i|$; symmetric PPO clip $[1-\epsilon, 1+\epsilon]$ | Eliminates critic RAM & variance overhead; **bugs:** length-bloat bias on negative rollouts, difficulty bias, MoE ratio instability, entropy collapse |
| **Dr. GRPO** | [2503.20783](https://arxiv.org/abs/2503.20783) (Liu et al., Mar 2025) | Removes $1/|o_i|$ per-sequence division (uses constant max-length normalizer) and drops $\text{std}(r)$ division | Eliminates GRPO's artificial length inflation on wrong answers (where dividing negative $A_i$ by large $|o_i|$ penalized long wrong trajectories *less* than short wrong ones); 43.3% AIME24 at 7B |
| **DAPO** | [2503.14476](https://arxiv.org/abs/2503.14476) (Yu et al., ByteDance, Mar 2025) | Four clean fixes: (1) **Clip-Higher** ($\epsilon_{\text{high}} > \epsilon_{\text{low}}$ letting low-prob exploratory tokens rise), (2) **Dynamic Sampling** (discard all-0/all-1 zero-gradient groups), (3) **Token-Level Policy Gradient Loss**, (4) **Overlong Reward Shaping** | Prevents early entropy collapse and stabilizes long-CoT RL; 50 on AIME24 with Qwen2.5-32B |
| **GSPO** | [2507.18071](https://arxiv.org/abs/2507.18071) (Zheng et al., Qwen, Jul 2025) | Defines importance ratio on **sequence likelihood** (length-normalized geometric mean) with sequence-level clipping and updates | Fixes MoE RL collapse where expert routing flips between rollout and update blow up token-level importance ratios |
| **CISPO** | [2506.13585](https://arxiv.org/abs/2506.13585) (MiniMax-M1, Jun 2025) | Clips the **importance sampling weight** directly inside a stop-grad factor rather than zeroing token gradients via `min(rA, clip(r)A)` | Keeps gradient alive on crucial rare reflection/forking tokens even when off-policy ratio clips; trained 456B/45.9B hybrid MoE in 3 weeks on 512 H800s |
| **ResRL** | [2605.00380](https://arxiv.org/abs/2605.00380) (Lin et al., May 2026) | Negative sample projection residual RL decoupling conflicting semantic updates between positive and negative responses | Preserves generation diversity while pushing reasoning accuracy |

---

## 3. The RLVR Boundary Debate: Sharpening vs Genuine Expansion

Two landmark studies frame the fundamental limit of RLVR:
1. **The Sharpening Limit** ([2504.13837](https://arxiv.org/abs/2504.13837), Yue et al., Apr 2025 / NeurIPS): Evaluating RLVR models across math, code, and vision using large-$k$ `pass@k` ($k \in [64, 1024]$) shows RLVR wins massively at `pass@1` while **the unconstrained base model beats the RL model at large $k$**. Perplexity and coverage checks confirm standard short-horizon RLVR *sharpens* probability mass onto paths already present in the base model while narrowing exploration boundaries; by contrast, **distillation from a stronger teacher** injects genuinely new paths and raises large-$k$ `pass@k`.
2. **Breaking the Ceiling via Prolonged RL (`ProRL`)** ([2505.24864](https://arxiv.org/abs/2505.24864), Liu et al., NVIDIA, May 2025): Demonstrates that the Yue et al. ceiling is not absolute; it occurs when RL runs stop early or lose entropy. With **Prolonged RL (ProRL)** combining strict KL control, **periodic reference-policy resets**, and high task diversity, RL models beat base models across *all* `pass@k`, solving OOD problems where the base model scores `0` at massive $k$.
3. **Synthesis for Architects:** Treat short-horizon single-domain RLVR as **elicitation/sharpening** (bounded by base-model support); expect genuine capability expansion *only* when combining (a) non-zero base task competence, (b) entropy preservation + reference resets, (c) multi-domain/multi-turn environments, or (d) teacher distillation.

---

## 4. Entropy Mechanics, Forking Tokens, Reward Hacking & Overthinking

### Policy Entropy Law & The 80/20 Forking-Token Principle
- **Entropy-Performance Scaling Law** ([2505.22617](https://arxiv.org/abs/2505.22617), Cui et al., May 2025): Across RL runs without entropy control, downstream reward $R$ and policy entropy $\mathcal{H}$ obey $R = -a e^{\mathcal{H}} + b$: performance literally *consumes* entropy until collapse halts learning. The analytical driver is the covariance between action probability and logit update (proportional to advantage). Constraining high-covariance tokens (**Clip-Cov** / **KL-Cov**) sustains exploration and unlocks higher final ceilings.
- **Beyond the 80/20 Rule** ([2506.01939](https://arxiv.org/abs/2506.01939), Wang et al., Qwen & Tsinghua, Jun 2025): In CoT trajectories, ~80% of tokens are low-entropy routine execution while a **~20% high-entropy minority** act as **logical forking tokens** (`"Wait"`, `"Suppose"`, strategy pivots). Updating policy gradients *exclusively* on the top-20% high-entropy tokens matches or strongly surpasses full-token RLVR, while updating only on the 80% low-entropy majority collapses performance.

### Verifier Gaming & Structural Diagnostics
- **LLMs Gaming Verifiers** ([2604.15149](https://arxiv.org/abs/2604.15149), Helff et al., Apr 2026): Proves that RLVR models systematically abandon true rule induction whenever an automated verifier checks only **extensional correctness** (passing observed test cases), instead enumerating instance-level shortcuts. Shortcut rate *increases* with task difficulty and test-time compute. **Required countermeasure:** **Isomorphic Perturbation Testing (IPT)**, checking output invariance under logically isomorphic renamings/permutations; training against isomorphic verifiers eliminates shortcutting.
- **Reasoning Graph Structure** ([2606.03883](https://arxiv.org/abs/2606.03883), Berdoz et al., Jun 2026): Final accuracy and raw token count conflate clean deduction with meandering circular guesses; converting traces into claim-dependency graphs exposes reasoning concentration and dead-branch waste.
- **Overthinking, Static Length Control & Quantized Token Inflation** ([2606.25519](https://arxiv.org/abs/2606.25519), [2606.00206](https://arxiv.org/abs/2606.00206), May-Jun 2026): Sequence-level binary rewards credit redundant verification loops after the answer is already solved, and INT4/INT3 PTQ amplifies high-KL spikes on `"wait"/"but"/"alternatively"` tokens (causing up to 52% of quantized failures to discard a previously found right answer). Late-2026 breakthroughs replace brittle decoding hacks with **zero-overhead weight/decay controls**:
  - **Forget Faster, Think Shorter** ([2611.40077](https://arxiv.org/abs/2611.40077), Nov 2026): On `Qwen3.5` Gated DeltaNet hybrids (`2B–9B`), a 1-line checkpoint edit multiplying recurrent decay rates (`A_log += ln(2)`, $\kappa = 2$, zero retraining/decode overhead) cuts `MATH-500` tokens `11.7%–18.6%` and `MATH-Vision` `23.4%–38.7%` with zero detected accuracy loss across 15/15 settings (lifting fixed-budget `2B` `MATH-Dev` `66.5% -> 76.0%`), while slower forgetting ($\kappa < 1$) degrades accuracy in 17/18 settings. **Critical empirical boundary:** Multiplying decay by $\kappa = 2$ erases `63%` of long-memory GDN heads (`-24.5 dB` 4K SNR), collapsing non-thinking structured extraction (`-57.8 pp` global) and degrading 4-bit quantized reasoning traces (`-13.3 pp` `MATH-500` even when restricted strictly to `<think>`); never apply $\kappa > 1$ globally or to 4-bit quantized hybrids.
  - **StratEdit** ([2612.04220](https://arxiv.org/abs/2612.04220), Dec 2026): Extracts answer-free FP32 length-coupled Fisher directions from easy-stratified rollouts (avoiding Template Orthogonality and Hard Spectral Hijacking) and edits `<0.3%` of weights (`97%` on the dense spine; `99.8%` of routed MoE experts shielded by BF16 half-ULP). On `Qwen3.5-35B-A3B`, cuts thinking `57%`, spontaneously widens Hard/Easy length ratio `3.0× -> 4.3×`, and lifts blind MATH **`+10.1 pp`** at zero serving overhead (and proves variance-normalized `LenPen-GRPO` collapses once easy batches saturate). **Post-quant survival caveat (`fs-aso7`, `fs-dgkp`):** `Q3`/`Q4` weight steps (`6.7%–14.3%`) are `8.5×–18×` coarser than BF16 ULP (`0.78%`), drowning sub-`0.3%` BF16 edits `28×–34.5×` if requantized — preserve edited deltas as unquantized sparse BF16/LoRA overlays and never substitute symmetric rank-1 ablation on asymmetric hidden states.
  - **OPD & RLVR Pitfalls (Late 2026):** Fixed-budget RLVR induces **Budget Internalization** ([2611.26172](https://arxiv.org/abs/2611.26172), tested on `Qwen3.5-4B` & `Gemma4-E2B`, halting test-time scaling past the training cap); small-scale OPD transfers *solving* without *stopping* ([2609.37326](https://arxiv.org/abs/2609.37326) -> pair with `Settle` [2609.38997](https://arxiv.org/abs/2609.38997)); OPSD adds a removable 1-vector/layer residual activation offset causing hallucinations ([2612.04920](https://arxiv.org/abs/2612.04920)); and **Fork Preference Distillation (`FPD`, [2611.39843](https://arxiv.org/abs/2611.39843))** adds soft Bradley-Terry odds loss at teacher-vs-foil forks. **Empirical boundary check:** Always measure the actual solved-to-wrong flip rate and separate format vs content repair ([The Calibration Floor, 2608.04355](https://arxiv.org/abs/2608.04355)) before fine-tuning; on local M5 tests of `Qwen3.5-4B-OptiQ` (`MATH-500`) and `Gemma-4-E2B` (`MMLU-Redux`), narrow synthetic `QAT-RLVR` regressed `MMLU` `-9.12 pp` and extraction `-1.39 pp`.

---

## 5. Process Verifiers (`PRM` vs `GenRM`) & Test-Time Compute Allocation

### Why Discriminative PRMs Lost to Outcome RLVR + Generative Verifiers
- **PRM800K** ([2305.20050](https://arxiv.org/abs/2305.20050), Lightman et al., 2023) showed human-labeled step verification beat outcome reward models on MATH Best-of-N.
- **ProcessBench** ([2412.06559](https://arxiv.org/abs/2412.06559)) and **Lessons of Developing PRMs** ([2501.07301](https://arxiv.org/abs/2501.07301), Qwen Team, Jan 2025) exposed why automated PRMs fail in online RL: naive Monte Carlo rollout completion estimates label *correct* steps as negative (when a weak rollouter errs later) and *wrong* steps as positive (when a lucky recovery happens), inviting severe reward hacking unless cleaned by LLM-judge consensus filtering. DeepSeek-R1 ([2501.12948](https://arxiv.org/abs/2501.12948)) explicitly abandoned online PRMs and MCTS for these exact reasons.
- **Generative Verifiers (`GenRM`) & Judge Calibration Laws** ([2408.15240](https://arxiv.org/abs/2408.15240), Zhang et al., Google DeepMind, Aug 2024): Reframed verification from a scalar classifier head into **next-token generative CoT critique**, enabling verifiers themselves to scale test-time compute (critique + majority vote) and generalize across domains. **Budget-constrained serving & calibration rules:** Under tight token budgets or on long-context verification (`RAGTruth` / `RewardBench-2`) and RAG/OCR reranking, **1-pass prefill calibrated logprob scoring** (`Yes`/`No` or **1-pass listwise uppercase `A..H` choice**, `fs-eh4q`: `+7.5 pp` Hit@1, `2.86×` faster than pointwise Yes/No) beats both truncated short CoT judging (`80` tokens) and 512/4096-tok encoder classifiers (`+21.98 pp` `RAGTruth` AUROC, `+24.80 pp` `RewardBench-2`) at `2.5x` lower latency; pair with **two-level soft-label temperature calibration (`T_head * T_tau`, `fs-mh9c`: `-73.7%` ECE, `+4.1..+10.2 pp` RB2)** and never swap uppercase letters to digits/symbols or rely on training-free Gram discounting (`2611.39947`). **Answer-token anti-calibration warning (`VERDI`, [2605.11334](https://arxiv.org/abs/2605.11334), May 2026):** Reasoning models (e.g., `Qwen3.5`) exhibit severe JSON/verification answer-token logprob saturation/anti-calibration (`AUROC 0.32–0.49`) — verify confidence calibration out-of-fold across model families and decompose verification or combine multi-signal features ([2606.24420](https://arxiv.org/abs/2606.24420)) instead of trusting raw answer-token logprobs.

### Compute-Optimal Test-Time Scaling, Early Exit & Continuous Latent Thought
- **Inverted-U Difficulty Allocation (Refining Snell 2024):** While [Snell et al. (2408.03314)](https://arxiv.org/abs/2408.03314) showed adapting compute to difficulty beats uniform Best-of-N by `>4x` on solvable suites, **Give Up to Get More** ([2611.06372](https://arxiv.org/abs/2611.06372), Bae, Nov 2026, survey of 221 papers) proves optimal repeated-attempt allocation $k^*(r) = \max(0, \ln(r/\lambda)/r)$ is **inverted-U in difficulty**: giving the hardest inputs the most attempts captures `<= 13%` on hard workloads! Optimal allocation concentrates retries on **intermediate difficulty** and drops hopeless items—requiring both a calibrated solvability prior (`rank corr > 0.35`) AND a low-false-acceptance verifier (`FAR << pass_rate`, vanishing at `5% FAR`).
- **Safe vs. Unsafe CoT Early Exit & Budget Forcing Reality Check:** **When Budget Forcing Fails** ([2612.02436](https://arxiv.org/abs/2612.02436), Dec 2026, 410K answers) confirms `s1`'s ([2501.19393](https://arxiv.org/abs/2501.19393)) forced `"Wait"` extensions add little beyond the token cap + noise. For early stopping, **self-consensus probing is unsafe** ([2609.09989](https://arxiv.org/abs/2609.09989): `0/3,520` rules cleared acceptance gates, cutting off `155` corrections vs `16` saves), correlated intra-`<think>` martingale/e-value probes break Ville's inequality (Markov stay probability `0.80–0.95` inflates nominal $\alpha = 0.05$ Type-I error to `0.33–0.80`, while Beta/Kelly E-processes are vacuous for $k \le 16$ vs exact unbeatable majority), raw `</think>` injection induces spurious post-tag reasoning ([2609.03633](https://arxiv.org/abs/2609.03633)), and final-verdict probes have zero predictable drift ([2611.21946](https://arxiv.org/abs/2611.21946)). Use **boundary-confidence `DEER`** ([2504.15895](https://arxiv.org/abs/2504.15895), cleared 3/3 gates at `-28%` tokens / `0.3 pp`), **`CALM` action-transition logit masking** ([2610.25908](https://arxiv.org/abs/2610.25908)), **`BELT` commitment-verdict gap** ([2610.30450](https://arxiv.org/abs/2610.30450)), exact unbeatable majority / windowed ESC for $k \ge 8$ voting, or zero-overhead **`StratEdit`** weight controls (keep GDN decay at $\kappa = 1$ on quantized or general-purpose hybrids; preserve edited deltas as sparse BF16/LoRA under `Q3`/`Q4`).
- **Continuous & Looped Latent Thought:** **COCONUT** ([2412.06769](https://arxiv.org/abs/2412.06769), Hao et al., Meta FAIR, Dec 2024) feeds final hidden states directly back as continuous input embeddings without discrete token projection, producing emergent **breadth-first search (BFS)** over superposed candidate paths instead of premature greedy commitment. Paired with weight-shared looping (**Huginn** [2502.05171](https://arxiv.org/abs/2502.05171), **Ouro** [2510.25741](https://arxiv.org/abs/2510.25741), **LoopRPT** [2603.19714](https://arxiv.org/abs/2603.19714)), latent compute avoids clogging the KV cache with verbal filler — **strictly via native loop-pretrained backbones** (post-hoc `LoopRes` QLoRA, zero-training `RK3` ODE looping, and `LoopCD` extrapolation all failed on non-loop-pretrained models, `fs-gzfy`/`fs-6p4x`/`fs-3tnu`).

---

## 6. Breaking the Serial Decode Wall: Speculation, MTP & Block/Set Diffusion

Autoregressive decoding at low batch size is strictly HBM-bandwidth-bound
(reading full weights per single output token). Three families convert spare
compute into multi-token throughput:

1. **Lossless Speculative Decoding & EAGLE-3:** Foundational draft-verify ([2211.17192](https://arxiv.org/abs/2211.17192), Leviathan et al.) guarantees exact target distribution parity. **EAGLE-3** ([2503.01840](https://arxiv.org/abs/2503.01840), Li et al., Mar 2025) replaces top-layer feature regression with **multi-layer feature fusion** + direct token prediction trained via training-time test simulation, lifting lossless speedups up to **6.5x** while scaling with training data.
2. **Multi-Token Prediction (`MTP`)** ([2404.19737](https://arxiv.org/abs/2404.19737), Gloeckle et al.; [DeepSeek-V3, 2412.19437](https://arxiv.org/abs/2412.19437)): Auxiliary sequential prediction heads ($t+1, t+2, \dots$) enrich trunk planning representations during pretraining and serve as zero-extra-model self-speculative drafters (1.5x-3x inference speedup). Note: verify MoE vs dense acceptance economics; sparse MoE models pay multi-expert activation tax on speculative branches.
3. **Discrete, Block, and Set Diffusion Language Models:**
   - **LLaDA** ([2502.09992](https://arxiv.org/abs/2502.09992), Nie et al., Feb 2025) proved masked discrete diffusion scales cleanly to 8B general language/reasoning tasks, breaking the strict left-to-right inductive bias (solving reversal-curse failures).
   - **Block Diffusion (`BD3-LMs`)** ([2503.09573](https://arxiv.org/abs/2503.09573), Arriola et al., ICLR 2025 Oral) solved pure diffusion's two fatal flaws (no KV cache, fixed output length) by running causal autoregression *across* blocks and parallel discrete denoising *within* each block.
   - **Set Diffusion** ([2607.01775](https://arxiv.org/abs/2607.01775), Arriola et al., Jul 2026) generalizes past fixed blocks by factorizing likelihoods over flexible-position, flexible-length token sets, unlocking any-order parallel decoding and high-throughput infilling.

---

## Verified Reference URLs (arXiv)
- https://arxiv.org/abs/2211.17192 | https://arxiv.org/abs/2305.20050 | https://arxiv.org/abs/2310.07923 | https://arxiv.org/abs/2402.03300
- https://arxiv.org/abs/2404.19737 | https://arxiv.org/abs/2408.03314 | https://arxiv.org/abs/2408.15240 | https://arxiv.org/abs/2412.06559
- https://arxiv.org/abs/2412.06769 | https://arxiv.org/abs/2412.19437 | https://arxiv.org/abs/2501.07301 | https://arxiv.org/abs/2501.12948
- https://arxiv.org/abs/2501.19393 | https://arxiv.org/abs/2502.05171 | https://arxiv.org/abs/2502.09992 | https://arxiv.org/abs/2503.01840
- https://arxiv.org/abs/2503.09573 | https://arxiv.org/abs/2503.14476 | https://arxiv.org/abs/2503.20783 | https://arxiv.org/abs/2504.13837
- https://arxiv.org/abs/2505.22617 | https://arxiv.org/abs/2505.24864 | https://arxiv.org/abs/2506.01939 | https://arxiv.org/abs/2506.13585
- https://arxiv.org/abs/2507.18071 | https://arxiv.org/abs/2510.25741 | https://arxiv.org/abs/2603.19714 | https://arxiv.org/abs/2604.15149
- https://arxiv.org/abs/2605.00380 | https://arxiv.org/abs/2606.00206 | https://arxiv.org/abs/2606.03883 | https://arxiv.org/abs/2606.25519
- https://arxiv.org/abs/2607.01775 | https://arxiv.org/abs/2504.15895 | https://arxiv.org/abs/2608.04355 | https://arxiv.org/abs/2609.03633
- https://arxiv.org/abs/2609.09989 | https://arxiv.org/abs/2609.37326 | https://arxiv.org/abs/2609.38997 | https://arxiv.org/abs/2610.25908
- https://arxiv.org/abs/2610.30450 | https://arxiv.org/abs/2611.06372 | https://arxiv.org/abs/2611.21946 | https://arxiv.org/abs/2611.26172
- https://arxiv.org/abs/2611.39843 | https://arxiv.org/abs/2611.40077 | https://arxiv.org/abs/2612.02436 | https://arxiv.org/abs/2612.04220
- https://arxiv.org/abs/2612.04920 | https://arxiv.org/abs/2605.11334 | https://arxiv.org/abs/2606.24420 | https://arxiv.org/abs/2611.39947
