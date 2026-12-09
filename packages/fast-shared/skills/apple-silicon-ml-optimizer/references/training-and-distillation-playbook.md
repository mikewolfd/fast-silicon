# Training, Distillation & Post-Training Playbook (M4 & M5+)

Hardware-grounded patterns for accelerating SFT, LoRA/QLoRA, teacher-student distillation, encoder/head fine-tuning, speculative draft heads (`MTP`), quantization calibration (`AWQ-MSE` / QAT), and RLVR (`GRPO` / `DPO`) on Apple Silicon (`Apple9` M4 and `Apple10+` M5 `NAX`).

---

## Roofline Shift: Why Training Behaves Differently From Decode

1. **Compute (`3×` GEMMs/token) + Activation-RAM Bound:** Autoregressive decode (`M=1`) is pure DRAM-bandwidth-bound. Training runs **three dense/quantized GEMMs per token** (`Y = XW`, `dX = dY W^T`, `dW = X^T dY`) at high `M` (`512..4096`), making forward+backward **matrix-TFLOPS-bound** on linear projections and **DRAM-bandwidth + wired-RAM-capacity-bound** on saved activations, norms, `GeGLU`/`SwiGLU` VJPs, and large-vocab cross-entropy.
2. **Why `M5+` (`Apple10` `NAX`) Scales Training Harder Than Decode:** On M4 Pro (`Apple9`), shader `simdgroup_matrix` caps `BF16` at `7.61 TF` (`20c`). On M5 (`Apple10`), per-core `NAX` matrix accelerators hit `11.66 TF` even on a 10-core Base M5 (`1.53×` 20c M4 Pro) and `2×–4×` higher on M5 Pro/Max (`MLX >= 0.32.0` built against `macOS >= 26.2`).
3. **Hard UMA Swap Cliff (`75–80%` Physical RAM Ceiling):** Keep total wired footprint (`weights + optimizer + saved activations + MLX arena`) strictly below `~18 GiB` on `24 GiB` Macs and `~38 GiB` on `48 GiB` Macs. Spilling autograd activations into macOS compressed memory / NVMe swap degrades step times `20×–60×` (`~0.9s -> 56s/step`).

---

## 1. Local Apple Silicon Training Workload Matrix

| Workload | Primary Bottleneck | Target Silicon Split |
|---|---|---|
| **Causal LLM LoRA / QLoRA SFT & Prompt Distillation** | `3×` high-`M` GEMMs, `nn.utils.checkpoint` recompute, `200K–262K` `lm_head` CE | **GPU (`MLX` `BF16` / `Q8` / `MXFP4`)** for trainable upper trunk; **ANE (`pipe_depth=4`)** optional for frozen lower prefix |
| **Teacher -> Student Soft-Logit Distillation** | Teacher forward passes (`8–15` candidates/doc) + frozen lower student trunk | **GPU Rolling / `PrefixTree` Engine** for teacher + **GPU (`MLX`)** for student upper layers + **NVMe/ANE** for frozen trunk |
| **Dense Encoder / Router Fine-Tuning & OOF Calibration** | Pad-token waste on `S=256..512`, unfused head VJPs, `FP32` SDPA traps | **GPU (`MLX` varlen packed `BF16`)** for fine-tuning + OOF linear probes; **parallel `coremltools`** for final `.mlmodelc` |
| **Speculative Draft-Head (`MTP` / Assistant) Training** | Recomputing frozen `35–42L` target model just to train a `4L` (`150 MiB`) head | **Stream precomputed `last_storing_layer` hidden/KV states** from NVMe (`~6 GB/s`) into **GPU (`MLX`)** |
| **PTQ Calibration (`AWQ-MSE` / `SmoothQuant`), Scale-Only QAT (`fs-6tth`), & Palettization** | Activation collection + per-channel clipping search + frozen-code scale-only KL healing + serial CoreML bucket builds | **GPU batched forward/QAD** for Hessian/MSE stats & sign-preserving `s=s_0 e^r` scale-only QAT (`9.04 GiB` UMA) + **CPU `ProcessPoolExecutor`** for parallel `s64..s512` `.mlmodelc` compilation |
| **Verifier-Guided Preference / RLVR (`GRPO` / `DPO` / Best-of-N)** | `80–85%` wall-clock spent in `G=4..8` rollout generation + critic scoring | **Persistent Rolling GPU Slot Engine (`B_slots=128`)** + **concurrent `100%`-ANE reward critics** (`0` GPU contention) |

---

## 2. Mandatory Baseline Hygiene (Verify Before Anything Else)

1. **Split Frozen Lower Prefix Outside `nn.value_and_grad`:**
   - When fine-tuning upper layers (`L_k..L_{N-1}`), execute `L_0..L_{k-1}` (and frozen per-layer auxiliary embeddings like `PLE`) in a plain helper *before* entering `nn.value_and_grad`, or apply `mx.stop_gradient` immediately at the boundary. Never build autograd tapes or retain forward activations across frozen bottom blocks.
2. **Align SFT JSON Formatting & Tokenizer Boundaries With Serving `llguidance` Grammar:**
   - Format SFT ground-truth targets identically to the serving grammar (`separators` + `whitespace_flexible`) and validate `Qwen3.5` BPE / `Gemma-4` SentencePiece token alignment on held-out examples so fine-tuned checkpoints do not fight runtime constrained decoding.
3. **Unwrap Dead KV-Shared LoRA Modules (and Guard Rectangular `GatedDeltaNet` LoRA Shapes):**
   - On KV-sharing models (`Gemma-4 E2B` layers `15..34`, `E4B` layers `24..41`), generic `linear_to_lora_layers` attaches `LoRALinear` wrappers to `k_proj`/`v_proj` even on layers that reuse earlier KV tensors. Unwrap dead `k_proj`/`v_proj` adapters before optimizer init (`40` modules saved on `E2B`) so `AdamW` does not allocate or step dead states. On `Qwen3.5` `in_proj_a`/`in_proj_b` (`out < r` possible), match loaded adapter matrices against module `(in_features, out_features)` instead of heuristic shape inequalities.
4. **Answer-Only `lm_head` Gathering + Sliced `FP32` Cross-Entropy:**
   - On prompt-heavy SFT (`1,000–2,000` prompt tokens, `150–300` answer tokens), gather hidden states `h_ans` strictly at supervised answer indices *before* multiplying by `[D, V]` (`V = 162K..262K`). This cuts `lm_head` forward+backward FLOPs `5×–8×`.
   - Slice `FP32` `tanh` logit softcapping + `logsumexp` + NLL into `256`-token chunks (`~2.0 GB` lower peak wired RAM than materializing `[S_full, V]` `FP32` logits).
5. **Eliminate Per-Step Weight Casts & `FP32` SDPA Upcasts (`fast-ir-guard`):**
   - Pre-cast frozen trunk weights to `mx.bfloat16` **once at load time**, never via `w.astype(mx.bfloat16)` inside `__call__` on every step.
   - Keep trainable transformer/head attention inputs and masks in `BF16`/`FP16` (`mx.where`/additive `BF16` bias); casting hidden states or masks to `mx.float32` inside self-attention triggers a **`-36%` register-spill slowdown** on both forward and backward passes.

---

## 3. High-ROI Apple Silicon Training Accelerations (Ranked)

### 3.1 Varlen Sequence Packing + RoPE Position Reset (`1.5×–2.6×`)
- **Why `B=1` and Padded Batches Underperform:** `batch_size=1` starves GPU matrix tiles on short examples (`M=300..900`) and recompiles MLX graphs across ragged lengths, while right-padded `B=2..8` wastes FLOPs and activation RAM on `[PAD]` tokens—crossing the `ckpt_tokens` activation-checkpointing threshold early.
- **Implementation:** Pack multiple `(prompt, answer)` sequences end-to-end into fixed **`M = 2,048` or `4,096` token bins**:
  - Reset RoPE `position_ids` per packed segment (`0..L_1-1, 0..L_2-1, ...`).
  - Apply a `BF16`/boolean block-diagonal segment mask (`seg_id[:, None] == seg_id[None, :]`) combined with causal masking so tokens never attend across document boundaries.
  - Gather supervised target positions across all packed answers into one compact `h_ans` slice.

### 3.2 QLoRA (`8-bit g64` / `MXFP4` Base + `BF16` Adapters) to Eliminate Checkpointing (`1.25×–1.4×`)
- **Checkpoint Tax & Why `8-bit QLoRA` Beats `ActGRA` / `Fair-Cast` on UMA:** `nn.utils.checkpoint` trades `+30%–35%` step time (a second forward pass per checkpointed layer during backward) to fit `BF16` weights + activations in RAM. Do **not** swap `8-bit QLoRA` for `ActGRA`/`PocketRL` QR gradient projection + BF16 4-bit stochastic-rounded remainder or `Fair-Cast` on Apple Silicon UMA (`fs-6ixj`: `8-bit QLoRA` strictly dominated across accuracy, speed, and UMA memory: `44.0%` acc, `106 s`, `12.17 GiB` peak / `5.26 GB` persistent vs `ActGRA rem4` `37.0%`, `462 s` `4.36×` slower, `14.38 GiB` and `Fair-Cast` `41.5%`, `299 s`, `12.97 GiB`).
- **Implementation:** Freeze base linear weights in **`8-bit g64`** (`cos >= 0.9998`) while keeping LoRA `(A, B)`, norms, embeddings, and activations in `BF16`:
  - Cuts base weight wired RAM by `50%` (`~9.1 -> ~4.8 GB` on `E2B`, `~16 -> ~8.5 GB` on `E4B`) and halves weight-read DRAM traffic during `mx.quantized_matmul` VJP (`dX`).
  - Raises the safe `--ckpt-tokens` ceiling from `~2,200` to `4,096+`, avoiding activation recomputation on standard packed bins.
  - For **sparse MoE QLoRA (`gpt-oss-20b`)**, keep expert banks in `MXFP4`/`Q4` and enforce `sorted_indices=True` + explicit `lhs_indices` on all `M >= 2` `gather_qmm` forward and VJP paths.

### 3.3 ANE Co-Execution or NVMe Activation Caching for Frozen Trunks (`1.3×–2.2×`)
CoreML/ANE cannot execute backward passes, leaving the **16-core ANE `100%` idle** during GPU training unless explicitly scheduled:
- **Pattern A — Software-Pipelined ANE Prefix Prefetch:** When bottom layers are frozen (`L0..11` on `Gemma-4`, `L0..17` on `ModernBERT`), run batch `t+1`'s frozen prefix on static-bucket ANE (`pipe_depth=4`, zero-copy `IOSurface -> Metal` `newBufferWithIOSurface` handoff) concurrently with batch `t`'s GPU upper-layer forward+backward pass.
- **Pattern B — Activation Caching Across Multi-Epoch / Sweep Runs:** When training upper heads (`L18..27` validator heads, linear/MLP routers, or `4`-layer `MTP` draft heads) for multiple epochs or hyperparameter sweeps, materialize `h_{frozen}` once in `BF16` (or per-token symmetric `int8` + `fp16` scale) and stream from NVMe (`~6 GB/s`), eliminating `60%–90%` of forward FLOPs completely.

### 3.4 Reusing a training prefix within gradient accumulation

LoRA weights stay fixed across the micro-batches in one optimizer step. Compute the shared prefix keys and values once, let each document suffix attend to them, and accumulate prefix gradients before the update. The Gemma benchmark used 12 examples with 1,683 supervised answer tokens without reuse and eight examples with 1,120 answer tokens with reuse. Compare the same examples and updates before assigning a speedup to the cache.

### 3.5 `@mx.compile` Fused Chunked CE, Elementwise VJPs & `AdamW` (`15%–30%`)
- **Compiled Softcap + Cross-Entropy (`Liger`-style):** Wrap the `256`-token `(bf16_logits -> fp32 -> tanh_softcap -> logsumexp -> nll)` function in `@mx.compile` so forward and VJP fuse into registers without streaming `[256, V]` `FP32` intermediate tensors to/from DRAM (`~3×` less head memory traffic).
- **Compiled Elementwise VJPs & Optimizer Step:** Apply `@mx.compile` to pure-elementwise `RMSNorm` / `GeGLU` / `SwiGLU` subgraphs and the `AdamW` parameter update (`150+` LoRA moment pairs), collapsing hundreds of tiny DRAM-bound Metal launches per step.

### 3.6 `PrefixTree` & Rolling Engines for Distillation, `GRPO` & Post-Training Builds (`3×–6×`)
- **Multi-Candidate Teacher Distillation & Conformal/Confidence Calibration:** When a teacher (`Kev-0.8B`, `E4B`, `gpt-oss-20b`, `Qwen3.5`) scores `8–15` corruptions or candidate spans per document, snapshot the shared document state in a `PrefixTree` (`256`-token `GDN` block-32 `INT8` + `KV` blocks, captured right after chunk insert) so the teacher prefills each document **once** instead of `10×`. Use held-out `OOF` telemetry to calibrate `CROQ` conformal routing sets (`alpha=0.05`, `aps_det`), `ExtractConf` escalation thresholds (`strict_calibration_gate=True`), and **two-level soft-label temperature calibration (`T_head * T_tau`, `fs-mh9c`: `-73.7%` `Kev-0.8B` ECE, `+4.1..+10.2 pp` RB2 Best-of-4)**. For Mahalanobis OOD scoring and `PROUD` covariance whitening, use parameter-free **analytical OAS shrinkage + exact $O(n^2 D)$ Woodbury** (`fs-ciex`: `2.93e-14` FP64 parity, `30.1×` faster fit, `6.83×` less precision RAM, cutting `PROUD` $\lVert L^{-\top}\rVert_2$ `2.55×–7.26×` with `0.00 pp` init OOD drift). For mixed-precision / Hessian / `CASA` sensitivity calibration, **split strictly disjoint `cal_fit` (LDLQ/quantizer fit) vs `cal_score` (sensitivity & KL scoring)** so `N_cal < n_in` nullspace rank deficiency cannot create `6.4×` cross-width optimism bias or `26.7×` in-sample KL mirages (`fs-3lq8`).
- **Online `GRPO` / Best-of-N Rollouts:** Drive rollout generation with a persistent rolling GPU slot engine (`B_slots=128`, `llguidance` + lazy `argmax`) while evaluating reward/schema critics concurrently on ANE (`0` GPU contention).
- **Parallel Core ML compilation.** Four workers cut the build time for nine BGE shapes from 9.37 to 4.38 s on M4 Pro and 5.02 to 2.24 s on M5 (with identical output vectors across all nine shapes on 16 inputs). For two larger Gemma bundles, the second M4 Pro builds took 26.37 s serial and 25.97 s parallel. Compare actual output vectors from the compiled bundles as well as elapsed time.

### 3.7 Multi-Mac LoRA Data-Parallel (`mx.distributed` Over Thunderbolt / TB5 RDMA)
- Because LoRA adapter gradients are compact (`~20–60 MB` in `BF16`), `mx.distributed.all_sum` once per `grad_accum` step takes `< 5 ms` over Thunderbolt / TB5 RDMA (`macOS >= 26.2`), delivering `~1.8×–1.9×` near-linear SFT and distillation scaling across heterogeneous Macs (weighing shard sizes by each Mac's measured `TFLOPS`).

### 3.8 Sign-Preserving Log-Relative Scale-Only QAT (`fs-6tth` Stage-0, `0 B` Overhead)
- **Frozen-Code Scale Healing on `2.25 bpw` Lattice Weights:** Rather than unfreezing discrete lattice codes (which stall on-grid) or paying runtime adapter bytes, parameterize per-group scales as **`s = s_0 e^r`** (log-relative multiplicative re-scaling) under Forward/Dynamic KL with an L2 trust region on `r` (`fs-6tth` Stage-0 `PROMOTE`, grounded in `ThinkBit` [2610.34886](https://arxiv.org/abs/2610.34886)).
- **Verified Apple Silicon Receipt (`Qwen3.5-4B`, `2.25 bpw E8-2b WC1_C`):** Cuts held-out KL **`-33.47%`** in 1 epoch (**`-39.96%` `ood_nothink`**, **`-40.38%` `ood_think`**, **`99.9%`** of gain from scales alone) in **`12.8 min`** at **`9.04 GiB` UMA** (`swap_delta = -120 MiB`), with **`0` sign-bit flips** (preserving `WC1_C` bit-15 compand flag), **`0` `0x8000`** negative-zero scales, **`0 B`** extra storage, and **`1.0005×`** `qmm_e8_cl1152` decode parity.
- **Mandatory QAD Guardrails:** Never add a weight-MSE penalty (KL-optimal scales *increase* local weight MSE to cancel cross-layer drift, `ThinkBit`), never use CE loss on post-trained/RL checkpoints (`-6..-7 pp`, `NVIDIA QAD` [2601.20088](https://arxiv.org/abs/2601.20088)), keep training to **`<= 1` fresh epoch** of fewer **longer** self-generated `</think>` traces (including wrong traces), and audit both `</think>` completion rate and sparse decoder-block linear CKA (`CKA-QAD` [2606.05682](https://arxiv.org/abs/2606.05682)) alongside KL. On **MoE backbones and MoE `MTP` drafters**, always enforce **`lr_norm=0`** (unfreezing `RMSNorm` gammas flips Top-8 routing on **`21.63%`** of tokens at `sigma=0.024` — `4.93%` even at `sigma=0.005` — despite a `0.0 ULP` FP32 router, at zero accuracy gain; `ProQuant` [2610.30779](https://arxiv.org/abs/2610.30779), [2612.12529](https://arxiv.org/abs/2612.12529)), and respect `24 GB` UMA optimizer ceilings (full 256E `g64` FP32 AdamW on `Qwen4-35B` needs `5.625 GiB` optimizer RAM alone, breaching `18.7 GiB` — use `XOR-Trellis g128` `2.812 GiB`, 1-layer `MTP` `~144 MiB`, Zipf-top-64 `1.41 GiB`, SGD-momentum, or `48 GB` M4 Pro).

---

## 4. Training Verification & Anti-Target Guardrails

1. **Never attempt backprop or per-step dynamic weight compilation on ANE:** CoreML `.mlmodelc` graphs bake static weights and take seconds to recompile. Keep gradients strictly on Metal (`MLX`).
2. **Prefer `MLX` over PyTorch `MPS` for Transformer/LoRA training:** `MPS` lacks several fused `BF16` backward kernels (incurring silent CPU fallbacks) and fragments unified memory earlier near the wired-memory limit.
3. **Verify loss & gradient parity before scaling:** On any packed-attention, `QLoRA`, ANE-prefix, or `@mx.compile` change, assert step-0 loss parity (`|Δloss| < 1e-3`), gradient cosine (`>= 0.999` on adapter tensors), peak wired GB (`mx.get_peak_memory()`), and post-SFT blind downstream `docs/s × accuracy` (`llguidance` enabled).
4. **Gate narrow synthetic RLVR / OCR LoRAs on broad OOD benchmarks, automated decontamination, & precision guards:** Always run automated **6-benchmark SFT decontamination** (`--decontaminate-benchmarks` / fail-closed `--strict-decontaminate`, `0.071 s/1K`, `fs-8n7v`) before SFT/distillation and enforce **`>= 8-bit` `embed`/`lm_head` and `>= BF16` MoE router precision guards** during packing/loading. Synthetic `IPT`, table-only, or reverse-KL cross-scale (`4B -> 0.8B`) OPD LoRA runs can erode general knowledge or formatting (`120`-step `QAT-RLVR` on `Gemma-4-E2B` lifted `IPT` `0.3125 -> 0.6250` yet dropped `MMLU` `-9.12 pp`, `MATH-500` `-10.0 pp`, `Cat-4` `-1.39 pp`; `OvisOCR2 v8` LoRA scored `36/41` `table_tests` vs stock `8192`-tok `37/41`; `4B -> 0.8B` reverse-KL OPD `fs-tkab` with `50/50` replay missed archival signal `-0.342 pp` while dropping `FinTabNet NumF1 -16.8 pp`, `olmOCR` tables `188 -> 146`, and `CJK -24.7 pp`). Likewise, small `0.8B` draft heads (`Ovis-MTP-15M`, `fs-rqq0`) fail to learn L23 KV reads (`0.323` accept/round) while `OCRPLDDrafter`'s 96% coverage caps fallback-only decode at `<= 1.285×`. Require passing `MMLU`, `MATH`, `Cat-4`, and full `olmOCR`/`FinTabNet`/`OmniDoc`/`CJK` gates before promoting any adapter, and always wrap non-differentiable integer gather indices passed into `mx.checkpoint` with `mx.stop_gradient(...)` (`mx.checkpoint` differentiates all positional args).
5. **Anti-forgetting continual adapters (with thinking-mode gate) & half-depth surrogate boundary:** When adapting an existing model to a narrow domain without erasing general competence, prefer either (a) **coordinate-stationary last-layer `PROUD` whitening (using analytical OAS + $O(n^2 D)$ Woodbury, `fs-ciex`) + mandatory `0.15×` RMS residual clamp** (FP64 $P^\top (C + \rho I) P = I$ verified `<= 5e-4`; `+6.06 pp` target, `0.00 pp` OOD, `2.59×` less RAM; keep clamp chunked/BF16 at `B >= 16` to avoid multi-GiB FP32 spikes — removing the clamp or applying `PROUD` across unclamped multi-layer stacks collapses OOD `-1.7..-32.1 pp`) or (b) **batch-scoped, zero-inference-overhead mergeable `95%`-energy nullspace LoRA (`P_perp`) *without* norm clamping** (clamping unit-norm `P_perp` starves plasticity `-2.06 pp`). **Critical thinking-mode caveat (`fs-6d0m`):** a `95%`-energy `P_perp` basis fit only on non-thinking activations preserved non-thinking OOD (`+3.86 pp` MMLU-285, `+0.01 pp` Cat-4) yet **dropped `enable_thinking=True` MMLU-60 by `-10.0 pp`** — never deploy as an always-on merged delta when thinking CoT is active; enforce a hard **`enable_thinking=False` runtime bypass (`PlaybookAdapterRuntimeGate`)** or include thinking activations in $C$. For `B = 16..32` same-rubric/different-files non-thinking jobs on sliding-window (`W=512`) models where long documents evict the shared prompt, a **batch-scoped hot-swapped KV-shared playbook LoRA** recovers evicted instructions (`+18.1..+25.6 pp` long-doc field acc, `-29%` KV) at `0.00 pp` non-thinking OOD impact. Do **not** use half-depth LLM surrogates (`arXiv:2505.22664`) on `3:1` GDN hybrids: recurrent layers delay vocabulary alignment to `78%–93%` depth (`cos = 0.13–0.15` at 50% depth; translator stalls at `0%` full-vocab), and tied `248K` embeddings cap RAM savings below `27%`.
