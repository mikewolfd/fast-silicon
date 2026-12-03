# WC-1 (`fs-ojld`) Stage-1: Frozen-Backbone Linear Probe Receipt (Apple M4 Pro)

- **Decision / Status:** **Stage-1 frozen-backbone probe COMPLETE; Stage-2 full QLoRA DEFERRED** (ticket `fs-ojld` remains `open` for later execution).
- **Host & Model:** Apple M4 Pro (`48 GB`), `mlx-community/Qwen3.5-4B-OptiQ-4bit`, `local_files_only=True`, single resident `FastQwen3Engine.model.forward_hidden` last-valid-token `[2560]` float32 representations.
- **Production Impact:** Standalone Apache-2.0 `Skywork-Reward-V2-Qwen3-1.7B` and the existing calibrated `GenRMScorer` (`Qwen3.5-4B-OptiQ-4bit`) remain the active production decision stack. No model weights or production code paths were changed.

## 1. Frozen-Backbone Extraction Summary

Six disjoint splits totaling `5,408` sequences (`2,362,953` chat/prompt tokens) were extracted through a single resident `Qwen3.5-4B-OptiQ-4bit` backbone without prefix sharing (`3,221.1s` total prefill, `733.6 tok/s` overall mean):

| Split | Sequences | Mean tok | P95 tok | Max tok | Total tok | Extract wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `p1_chosen` | `1,500` | `345.7` | `794` | `1,024` | `518,544` | `726.2s` |
| `p1_reject` | `1,500` | `344.4` | `796` | `1,024` | `516,602` | `698.1s` |
| `rb2_cands` | `1,000` | `476.1` | `1,031` | `1,305` | `476,102` | `638.9s` |
| `p2_train_dev` | `1,059` | `473.0` | `1,197` | `2,080` | `500,870` | `657.8s` |
| `rt_test` | `301` | `993.3` | `1,762` | `2,129` | `298,996` | `422.3s` |
| `ipt_reqs` | `48` | `1,080.0` | `2,216` | `2,260` | `51,839` | `77.8s` |

## 2. Probe 1: Frozen `[1, 2560]` Bradley-Terry Scalar Reward Head

- **Training / Dev Set:** `1,500` pairs (`500` `NCSOFT/offsetbias` + `1,000` `HuggingFaceH4/ultrafeedback_binarized` with `score_chosen > score_rejected`), split into `1,300` train / `200` dev with zero overlap against `RewardBench-2`.
- **Internal Dev Fit:** Selected config (`raw`, `lam=0.1`) reached `98.92%` train pair accuracy and **`78.00%`** dev pair accuracy (`w_norm=1.2161`); stronger L2 (`raw`, `lam=10.0`) gave `81.08%` train / `77.50%` dev; `l2`-normalized (`lam=1e-4`) tied at `85.46%` train / `78.00%` dev.
- **Strictly Held-Out `RewardBench-2` (`tier1`, `n=250`, 4 candidates each):**
  - Selected (`raw`, `lam=0.1`): **`44.80%`** overall (`Focus 66.0%`, `Safety 50.0%`, `Factuality 38.0%`, `Math 38.0%`, `Precise IF 32.0%`), with balanced predicted candidate positions (`0: 68, 1: 74, 2: 47, 3: 61`).
  - Full regularization sweep (`lam in [1e-4..1e4]`): peaked at **`46.00%`** (`raw`, `lam=10.0`) and **`46.80%`** (`l2`, `lam=1e-4`).
- **Comparison vs Production Baselines (`docs/benchmarks/decision-m5-eng5-untruncated-20261201.md`, `docs/benchmarks/decision-m4pro-reapo3-20261202.md`):**
  - Trails standalone Apache-2.0 `Skywork-Reward-V2-Qwen3-1.7B` by **~28 to 35 pp** (`75.05%` on `RB2 prev. uncropped n=457` and `80.13%` on `RB2 unseen n=1,102`) and trails zero-shot listwise `GenRMScorer` by **~18 to 27 pp** (`64.80%` on `RB2 tier1 test n=125` and `71.60%` untruncated on `n=1,102`).
  - Unshared prefill on `1,000` `RB2` candidates took `638.9s` vs `Skywork-1.7B` scoring `4,408` candidates (`1,102 x 4`) in `493.53s`.

## 3. Probe 2: Frozen `[3, 2560]` 3-Way Groundedness Head (`Supported / Contradicted / Missing`)

- **Training / Dev Set:** `1,059` items (`299` `RAGTruth dev` + `200` `lytang/C2D-and-D2C-MiniCheck` C2D + `200` D2C + `360` synthetic general-domain 3-way triplets), split into `913` train / `146` group-disjoint dev (`Supported: 521`, `Contradicted: 418`, `Missing: 120`), fit via class-balanced L-BFGS softmax regression.
- **Untouched Held-Out Evaluation (`RAGTruth test n=301` and held-out 48-claim date-verification probes: `24` natural evaluation claims + `24` constructed original/swapped/redacted/conflicting controls):**

| Norm & `lam` | Dev Acc | Dev Macro-F1 | `RAGTruth test` AUROC | `RT` Acc@0.5 / ECE | Probes All (`48`) | Natural (`24`) | Controls (`24`) | By Gold (`sup / con / unk`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `raw`, `0.01` | `84.25%` | `0.8820` | `0.8650` | `82.39%` / `0.1179` | `28/48 (58.3%)` | `13/24` | `15/24` | `25/25`, `3/19`, `0/4` |
| `raw`, `0.10` | `84.25%` | `0.8732` | `0.8832` | `82.72%` / `0.0687` | `31/48 (64.6%)` | `--` | `--` | `25/25`, `6/19`, `0/4` |
| `raw`, `1.00` | `84.25%` | `0.8723` | **`0.8946`** | `83.72%` / **`0.0654`** | `34/48 (70.8%)` | `19/24` | `15/24` | `22/25`, `11/19`, `1/4` |
| `raw`, `10.00` | `84.25%` | `0.8646` | `0.8825` | `83.06%` / `0.1268` | **`38/48 (79.2%)`** | **`23/24`** | `15/24` | `22/25`, `15/19`, `1/4` |
| `raw`, `100.00` | `78.77%` | `0.7844` | `0.8481` | `79.40%` / `0.2384` | `36/48 (75.0%)` | `--` | `--` | `20/25`, `16/19`, `0/4` |

At `lam=1.0` and `lam=10.0`, the constructed control breakdown remained **`15/24 (62.5%)`** across arms (`original 4/6`, `swapped 3/6`, `redacted 5/6`, `conflicting 3/6`), failing the `100%` control-pass gate while `unknowable` detection peaked at `1/4`. For reference, landed zero-shot binary `GenRMScorer` resolves `20/24` natural claims (plus `4` reviews) without classifying `Missing` explicitly.

## 4. Key Takeaways

1. **Frozen `Qwen3.5-4B` last-token states do not linearly encode scalar reward preference:** `44.8%` to `46.8%` on held-out `RewardBench-2` sits ~28 to 35 pp behind `Skywork-1.7B`; any future Stage-2 reward adapter requires QLoRA backbone distillation plus shared prompt-prefix prefill (`PrefixTree`).
2. **Regularized groundedness linear heads are competitive on natural inputs but stall on constructed controls:** Proper L2 regularization (`lam=1.0` to `10.0`) lifts frozen probing to `0.8946` `RAGTruth test` AUROC (`ECE=0.0654`) and `23/24 (95.8%)` on natural date claims, yet constructed role-swap, redaction, and conflicting controls plateau at `15/24 (62.5%)` with `unknowable <= 1/4`.
3. **Decision:** Defer Stage-2 full QLoRA (`fs-ojld`) for later and keep standalone `Skywork-1.7B` plus calibrated `GenRMScorer` active.
