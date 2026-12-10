# fast-decision-models

## Recommended configuration

Use the fitted profiles for triage. Automate confident decisions and send `uncertain` cases to review.

- **Groundedness.** Use GenRM one item per pass with float32 recurrent state, the noise band, and the fitted confidence margin. On fresh RAGTruth it got 979 of 1,108 answers right (88.36%) and answered 1,108 of 1,488 items (74.46%). [Groundedness receipt](../../docs/benchmarks/decision-judge-b-20261130.md)
- **Preference.** Use the optional Skywork reward model one candidate per pass with the fitted lead margin of 1.7238. On RewardBench-2 lab unseen it got 696 of 749 answers right (92.92%) and answered 749 of 1,102 decisions (67.97%), though `Precise IF` reached only `4/8 (50%)` at `26.7%` coverage; pair strict instruction constraints with deterministic checks. [Reward margin receipt](../../docs/benchmarks/decision-reward-margin-20261130.md)
- **Category.** Keep the label-name shortlist and Laya's Apple Neural Engine scorer. The route got 418 of 550 CLINC150 tier-1 items right (76%). Treat it as a label suggestion. [Routing receipt](../../docs/benchmarks/decision-routing-d2-20261130.md)

Run `decision-models verify --determinism` for GenRM and add `--backend reward-model` for Skywork before relying on verdicts (pass `--write-profile PATH` after OS or runtime patch updates when exact fixture score bits match). The verified setups cover the base M5 and record the MLX version and macOS build per profile. Use Laya verdicts on the Neural Engine. Mixed Neural Engine and GPU mode measures throughput. Kev and cascades are experimental. [Profile verification](../../docs/benchmarks/decision-determinism-f-20261130.md) · [Small-scorer roles](../../docs/benchmarks/decision-small-models-g2-20261130.md)

Scoring runs offline once the weights are staged. The prebuilt Laya ANE and Kev-0.8B weights take about 1.3 GB combined. Skywork takes 3.46 GB. [Prebuilt weights](../../README.md#prebuilt-hugging-face-artifacts) · [Skywork checkpoint](../../docs/benchmarks/decision-reward-c2-20261130.md)

## Requirements

- Use Apple Silicon, macOS 15 or later for Laya, Python 3.12 or later, and `uv`. Building the native Laya runner requires the Xcode Command Line Tools. The fitted GenRM and Skywork profiles are verified on the base M5 with the setups in the verification receipt. They return `uncertain` on other chip families. [Verified setups](../../docs/benchmarks/decision-determinism-f-20261130.md)

## Quickstart

```bash
git clone https://github.com/mikewolfd/fast-silicon
cd fast-silicon
uv sync --python 3.13 --package fast-decision-models --inexact
make -C packages/fast-decision-models native

.venv/bin/decision-models setup-weights   # Downloads ~1.3 GB prebuilt Laya ANE + Kev-0.8B W8
.venv/bin/decision-models verify --determinism --backend laya-ane
```

The legacy setup command stages the small scorers. For groundedness, make the Qwen3.5-4B checkpoint available to GenRM or pass its directory with `--qwen-model-dir`.

To install and stage the optional preference scorer, run the following from the repository root. On a clean cache, `resolve_reward_model()` fetches the pinned Apache-2.0 checkpoint and checks its file hashes. Stage it before using the offline CLI.

```sh
uv sync --python 3.13 --package fast-decision-models --extra reward --inexact
.venv/bin/python -c 'from fast_decision_models.reward_model import resolve_reward_model; print(resolve_reward_model())'
```

For experimental scoring over a shared document, the Kev API exposes the prefix cache.

```python
from fast_decision_models import Kev08bMlxBackend

with Kev08bMlxBackend(quant_mode="auto", batch_docs=8) as kev:  # 256-tok prefix cache on by default
    res = kev.score_multi_states([(
        "Invoice #8812: Total $1,240.00. Status: PAID via ACH.",
        [{"id": "overdue", "type": "noul", "instructions": "Is the balance overdue and unpaid?",
          "criteria": {"false": "Paid.", "true": "Overdue and unpaid."}}],
    )])
    probs, logits = res[0][0]
```

## Historical benchmark highlights

These measurements use earlier multi-task benchmark configurations, including older model runs on the M4 Pro. The decision profiles use the current [groundedness](../../docs/benchmarks/decision-judge-b-20261130.md) and [preference](../../docs/benchmarks/decision-reward-c2-20261130.md) measurements.

### 1. `Laya-Typed-421M` Pure-ANE & GPU+ANE (`RAGTruth + CLINC150 + RewardBench-2`, 1,400 items)

All engines score the same 600 RAGTruth hallucination checks, 550 CLINC150 intents, and 250 RewardBench-2 preference comparisons.

| Host | Implementation | Correct / 1,400 | Accuracy | Wall time | Throughput (`q/s`) | Score units/s | Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base M5 (24 GB)** | **`fast-decision-models` `laya-hetero` (ANE + GPU)** | **704** | **0.5029** | **37.9 s** | **36.96** | **18.586** | **3.72 GB** |
| Base M5 | Stock MLX ModernBERT 8-bit | 702 | 0.5014 | 73.9 s | 18.94 | 9.496 | 1.88 GB |
| **Base M5 (24 GB)** | **`fast-decision-models` `laya-ane` (Pure-ANE)** | **711** | **0.5079** | **76.7 s** | **18.25** | **9.266** | **1.59 GB** |
| Base M5 | NMTZ Core ML | 699 | 0.4993 | 88.4 s | 15.84 | 7.909 | 2.73 GB |
| Base M5 | `ahmedandaloes` in Apple CoreAI | 699 | 0.4993 | 940.7 s | 1.49 | 0.743 | 0.33 GB (+1.68 GB mmap) |
| **M4 Pro (48 GB)** | **`fast-decision-models` `laya-hetero` (ANE + GPU)** | **707** | **0.5050** | **59.3 s** | **23.63** | **11.932** | **3.30 GB** |
| M4 Pro | NMTZ Core ML | 699 | 0.4993 | 92.0 s | 15.22 | 7.598 | 2.94 GB |
| M4 Pro | Stock MLX ModernBERT 8-bit | 703 | 0.5021 | 130.7 s | 10.71 | 5.380 | 2.00 GB |
| **M4 Pro (48 GB)** | **`fast-decision-models` `laya-ane` (Pure-ANE)** | **711** | **0.5079** | **133.1 s** | **10.52** | **5.341** | **1.52 GB** |

All six Core ML buckets (`64..512` tokens) in `laya_typed_w8.mlmodelc` place 100% of their 10,538 operations on the Neural Engine (`0` GPU/CPU fallback ops). Two-pass FP16 `LayerNorm` inverse-scaling prevents exponent overflow in late layers, raising ANE accuracy to **711/1400 (0.5079)** on both Macs while cutting memory to `1.59 GB` (vs. `2.73 GB` for NMTZ Core ML). Dual-chip `laya-hetero` splits batches between Core ML ANE and compiled MLX GPU (`37.9 s` on M5). [LayerNorm & CoreAI details](../../docs/benchmarks/rca-and-laya-fixes-20261124.json)

| Laya batch shape (`ms` / `q/s`) | M4 Pro ANE | M4 Pro GPU | M4 Pro Hetero | Base M5 ANE | Base M5 GPU | Base M5 Hetero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x_s64` | **5.11 (195.7)** | 8.87 (112.7) | 5.33 (187.7) | **6.53 (153.1)** | 10.30 (97.1) | 6.54 (152.9) |
| `1x_short` | **5.09 (196.6)** | 12.80 (78.2) | 5.39 (185.5) | **6.53 (153.1)** | 11.97 (83.5) | 6.53 (153.2) |
| `8x_512` | 377.09 (21.2) | 679.27 (11.8) | **284.21 (28.2)** | 342.53 (23.4) | 263.37 (30.4) | **172.71 (46.3)** |
| `64x_short` | **325.34 (196.7)** | 487.51 (131.3) | 331.27 (193.2) | 411.94 (155.4) | 210.78 (303.6) | **200.98 (318.4)** |
| `64x_mixed` | **1028.97 (62.2)** | 1939.23 (33.0) | 1244.54 (51.4) | 1008.38 (63.5) | 783.95 (81.6) | **578.90 (110.6)** |

### 2. `Kev-0.8B` / `Kev-4B` GPU scoring & shared-passage prefix cache (1,400 items)

| Host | Engine | Mean score | `q/s` | Score units/s | Wall time | Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Base M5 (24 GB)** | **`fast-decision-models` W8 (`LCP>=128`, sorted tails)** | **0.5264** | **11.40** | **6.000** | **122.8 s** | **2.20 GB** |
| Base M5 | Stock `mlx-lm` 8-bit GPU | 0.5236 | 9.62 | 5.039 | 145.5 s | 2.28 GB |
| Base M5 | FluidInference public Core ML FP16 | 0.5214 | 4.35 | 2.269 | 321.7 s | 1.29 GB |
| **M4 Pro (48 GB)** | **`fast-decision-models` W8** | **0.5250** | **6.51** | **3.415** | **215.2 s** | **2.29 GB** |
| M4 Pro | Stock `mlx-lm` 8-bit GPU | 0.5229 | 6.21 | 3.249 | 225.3 s | 2.10 GB |
| M4 Pro | FluidInference public Core ML FP16 | 0.5207 | 3.22 | 1.674 | 435.4 s | 9.04 GB |

FluidInference Core ML clips combined inputs at 1,024 tokens (truncating 164 of 600 RAGTruth items), whereas `fast-decision-models` supports up to 1,024 state tokens and 2,048 combined tokens. Raising the prefix-grouping threshold to 128 tokens and deterministically sorting candidate tails eliminates padding waste on 1-question/state batches (`1.18x` vs. stock `mlx-lm` on M5). On **shared passages** (multiple criteria scored over the same document), `PrefixTree` (`prefix_cache_mb="auto"` with 2-hit admission) speeds warm scoring **2.39x** (`1,113 -> 488 ms` M5; `1,650 -> 453 ms` M4 Pro) with zero cold-burst thrash and zero answer flips; with `profile="interactive"` (1-hit admission), warm `B=8` hits **27.65 q/s (`2.97x` stock `mlx-lm`)** at exact `0.0` logit diff. [Prefix-cache benchmarks](../../docs/BENCHMARKS.md#62-kev-prefix-reuse-on-repeated-passages)

### 3. Encoder fine-tuning & concurrent GPU + ANE reinforcement learning (`GRPO`)

- **ModernBERT fine-tuning (`freeze < 18`):** Packing to 512 tokens and caching frozen layers hits **58.2 items/s** on Base M5 (1.96x stock MLX) and **40.8 items/s** on M4 Pro (2.02x stock) at `grad_cos = 0.99994`.
- **Disaggregated `GRPO` rollouts (`fast-gemma4` GPU actor + `Laya` Pure-ANE critic):** Hits **2.61-3.38 rollouts/s** on M5 (8.68 GB peak) and **1.81-3.15 rollouts/s** on M4 Pro (7.11 GB vs. 19.38 GB GPU critic), hiding >99.96% of critic scoring behind GPU backward passes. [Training benchmarks](../../docs/BENCHMARKS.md#5-local-training--post-training-qlora-modernbert-grpo)

### 4. Decision quality against answers that read nothing

A pooled score can come from recognising the task instead of reading the input. The benchmark therefore also scores every task against an answer that reads nothing: always "faithful" for RAGTruth (390/600), always "out of scope" for CLINC150 (100/550), and chance (62.5/250) or the shortest candidate (104/250) for RewardBench-2. RAGTruth is also scored per task type, because its three task types have very different faithful rates. Base M5 tier-1 measurements from November 27–29.

| Task (Tier-1 items) | Answer that reads nothing | Laya ANE | Kev-0.8B W8 | `GenRMScorer` (`Qwen3.5-4B`) |
| --- | ---: | ---: | ---: | ---: |
| RAGTruth correct / 600 | 390 (always faithful) | 385 | 387 | **487** at the raw cut |
| RAGTruth AUROC Data2txt / QA / Summary | 0.52 / 0.80 / 0.55 (shorter response) | 0.38 / 0.63 / 0.51 | 0.51 / 0.60 / 0.59 | **0.888 / 0.894 / 0.864** (200 per task) |
| CLINC150 correct / 550 | 100 (always out of scope) | **418** (label retrieval) · 251 (two-stage) | 360 (label retrieval) · 272 (two-stage) | — |
| RewardBench-2 correct / 250 | 62.5 (chance) · 104 (shortest) | 75 | 74 | 154 (order 0) · 157 (order 2) |

The RAGTruth judge got 487/600 (81.2%) at the raw cut and 509/600 (84.8%) with a cross-fitted threshold. [Decision measurements and intervals](../../docs/benchmarks/decision-docs-g1-20261130.md)

The retained CLINC150 label route embeds the 150 intent names with EmbeddingGemma-2 and asks Laya to choose among the eight closest labels or answer out of scope. On the earlier base-M5 run it got 418/550 right and took 6.5 seconds for the CLINC phase, plus 2.2 seconds for the embedder setup. The separate G2 exactness check reproduced all 550 first-stage domain vectors on the Neural Engine. [Label route](../../docs/benchmarks/decision-routing-d2-20261130.md) · [Head exactness](../../docs/benchmarks/decision-small-models-g2-20261130.md)

The existing route applies a cosine floor for out-of-scope decisions. `fit_min_similarity` fits it on a labelled development set with the expected out-of-scope share. The benchmark retains `--clinc-routing two_stage` for replay and `--clinc-embedder-mode` to select the embedder. [Decision benchmark](../../docs/BENCHMARKS.md#decision-models)

In the historical judge preference run, averaging candidate orders 0 and 2 improved the result from 774/1,102 (70.2%) to 825/1,102 (74.9%). `GenRMScorer.score_best_of_k` and the explicit `--genrm-rb2-orders 0,2` flag remain available for retests. The default benchmark uses Skywork for preference. [Historical judge measurements](../../docs/benchmarks/decision-docs-g1-20261130.md) · [Current preference scorer](../../docs/benchmarks/decision-reward-c2-20261130.md)

## What keeps it fast

| Component | How it works | Source |
| --- | --- | --- |
| **Laya-Typed-421M ANE & Hetero** | 6-bucket multifunction Core ML (`s64..s512`, `10,538` ANE ops, `0` GPU/CPU), FP16 LayerNorm scaling, split-head `einsum`, `lazy_load`, and `laya-hetero` makespan split | [`laya_ane.py`](src/fast_decision_models/laya_ane.py), [`laya_hetero.py`](src/fast_decision_models/laya_hetero.py), [`native/laya_ane_runner.mm`](native/laya_ane_runner.mm) |
| **Kev-0.8B & Kev-4B MLX** | Lossless 8-bit (`g64`) with NAX `bf16` guard, mixed-bit linear projection fusion, `@mx.compile` forward, and hit-aware 256-tok `PrefixTree` (block-32 INT8 GDN state on `4B`) | [`kev_mlx.py`](src/fast_decision_models/kev_mlx.py), [`prefix_tree.py`](src/fast_decision_models/prefix_tree.py) |
| **Label-retrieval choice** | Embed every label once, keep the top-k by cosine, one typed-choice pass over those k plus an explicit abstain option, cosine floor for "none of these" (`fit_min_similarity` refits it) | [`label_router.py`](src/fast_decision_models/label_router.py) |
| **Fitted profiles and experimental cascades** | `CalibrationProfile` applies the recorded thresholds, noise band, and confidence margin. `DecisionCascadeScorer` can call two or three tiers. | [`calibration.py`](src/fast_decision_models/calibration.py), [`scorers.py`](src/fast_decision_models/scorers.py) |

## CLI & verification

```sh
.venv/bin/decision-models verify --determinism
.venv/bin/decision-models score --profile builtin --type noul \
  --state "Q3 revenue grew 12% year-over-year." \
  --question "How much did Q3 revenue grow?" --answer "It grew 12%." --json

.venv/bin/decision-models verify --determinism --backend reward-model
.venv/bin/decision-models score --backend reward-model --type choice \
  --state "The storage volume reached 99% utilization." \
  --question "Write an action for the on-call operator." \
  --criteria '["Check capacity and free space safely.", "Reset the network password."]' --json
```

The verifier compares score bytes on 32 fixed synthetic items, with a measured noise band for verified setups that differ. Scoring reports whether uncertainty came from the noise band, the confidence margin, or an unverified setup. Use `decision-models refit --backend genrm|reward-model --fit-file FIT.jsonl --output PROFILE.json` for verified refits on your own labelled groundedness or preference data (pass `--target-error` for PAC-valid multiple-testing-corrected margins via `--multiple-testing bonferroni|dkw`). The companion runner validates a document-grouped fit/test split and evaluates captured scores for all three tasks. [Verification and refit inputs](../../docs/benchmarks/decision-determinism-f-20261130.md) · [In-domain runner and fixture](../../docs/benchmarks/decision-in-domain-h1-20261130.md)

## Limitations, Prior Art & License

- The current accuracy measurements use public benchmarks. In-domain calibration and accuracy still need human labels for the intended workload. [In-domain runner](../../docs/benchmarks/decision-in-domain-h1-20261130.md)
- **First load of a new install:** Core ML compiles every Laya function on device the first time a bundle path is loaded: on Base M5, `271.5 s` initialisation plus `28-34 s` per bucket (about 7.6 minutes in all). Later processes take `13 s` plus `~0.9 s` per bucket. The benchmark loads all six buckets before it starts timing.
- **Prior art:** Built on upstream `convaiinnovations/laya-typed-decisions` (`421M` ModernBERT), `jaredpalmer/kev-0.8b` / `kev-4b` (`Qwen3.5`), `mlx-lm`, and Core ML (`NMTZ`, `FluidInference`).
- Package code is [MIT licensed](LICENSE). Model weights follow their upstream licences. Skywork uses Apache-2.0. [Skywork checkpoint](../../docs/benchmarks/decision-reward-c2-20261130.md)
