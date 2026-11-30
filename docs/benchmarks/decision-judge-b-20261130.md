# Pointwise groundedness judge on the base M5

Qwen3.5-4B-OptiQ-4bit scored each item by itself, using a 32-bit recurrent state, a bfloat16 key/value cache, and the Metal prefill path with 4-bit weights and 8-bit activations in 512-token chunks. The checkpoint revision is `4d4b423e71999777417dd587f429c9ad06e15dc0`. Those measurements used the base M5, MLX 0.32.5 or 0.32.4, and macOS 27.2.1 build `26B131`. The profile matches recorded setup fields. Package F owns the separate synthetic behavior check.

The threshold maximizes balanced binary F1 on the RAGTruth dev pool under MLX 0.32.5. The cut is -0.49960332 log-odds. Half the largest difference between paired fit scores plus one score step gives a 0.37495057 noise band. The separate default confidence margin is 0.50005551. The fit target was 75% coverage. The rule was fixed before reading tier-1 and fresh remainder labels for scoring. The fit rule SHA-256 is `9dbae882ee1d986e468a7c5681d717557123cbc79f447425e524417a21f395d5`.

| RAGTruth split | Items | Source passages | SHA-256 of sorted item IDs |
| --- | ---: | ---: | --- |
| RAGTruth dev pool | 612 | 102 | `6499afe11bb271e493d5cc37f5e38b8a4177634fc112acebef2a1569b89f47a2` |
| RAGTruth tier-1 | 600 | 348 | `91e8655eea92e3e3cbfb3235958c3e6c3a141ab65b87dd9d8e99928538ba0663` |
| RAGTruth fresh remainder | 1,488 | 348 | `66cad13abbb576f46b05ae49f2892074d22454e3b69b0d55020c53cace42de04` |

The two evaluation splits share source passages. Both are passage-disjoint from the fit pool. Tier-1 is a regression set used in earlier runs. The fresh remainder records an additional check on distinct responses.

The frozen rule preceded the first test. The accuracy gate script was last saved at 00:21:33 EST, after the first test output at 00:17:33 EST. The rule file and its digest stayed fixed.

## Score and verdict stability

- **B.1.** Two fresh MLX 0.32.5 processes produced identical score and probability bits for all 600 tier-1 items. One process received the full collection. The other received the same items individually in shuffled order. Zero differing items gives a one-sided 95% upper bound of 0.50% under independent item sampling.
- **B.2.** Cross-version emitted yes/no flips with the noise band were 0/600 [0.00%, 0.64%] on tier-1 and 0/1,488 [0.00%, 0.26%] on the fresh remainder. Maximum paired score differences were 0.499908 and 0.624938 log-odds on those respective sets.
  The one-sided 95% upper bound is 0.143% under independent item sampling. Both sets share all 348 source passages. Treating each passage as the unit gives 0/348 and a one-sided upper bound of 0.86% under independent passage sampling. Four of 1,488 fresh items exceeded the largest fit spread (0.624938 versus 0.499901). Using half the fit spread alone would have allowed 2/1,488 flips [0.04%, 0.49%]. The added 0.125 score step brought that result to zero.
- **B.3.** Replaying the batch-8 and batch-1 tier-1 captures with the fitted threshold and band gave 0/600 [0.00%, 0.64%] emitted flips. Capture digests appear in [the profile replay receipt](decision-profile-a-20261130.md).
- **B.6.** M4 Pro model measurement was skipped by owner decision.

## Groundedness quality

Coverage is the share of all items that received a yes or no. Accuracy uses the answered items as its denominator. Brackets are 95% Wilson intervals.

| Set | MLX | Settings | Correct among answers | Coverage |
| --- | --- | --- | ---: | ---: |
| Tier-1 | 0.32.5 | Threshold only | 513/600 (85.50%, [82.46%, 88.09%]) | 600/600 (100.00%, [99.36%, 100.00%]) |
| Tier-1 | 0.32.5 | Noise band | 477/541 (88.17%, [85.18%, 90.63%]) | 541/600 (90.17%, [87.52%, 92.30%]) |
| Tier-1 | 0.32.5 | 80% fit coverage target | 429/482 (89.00%, [85.90%, 91.49%]) | 482/600 (80.33%, [76.96%, 83.32%]) |
| Tier-1 | 0.32.5 | 75% fit target (default) | 409/458 (89.30%, [86.14%, 91.81%]) | 458/600 (76.33%, [72.77%, 79.56%]) |
| Tier-1 | 0.32.5 | 70% fit coverage target | 393/436 (90.14%, [86.98%, 92.60%]) | 436/600 (72.67%, [68.96%, 76.08%]) |
| Tier-1 | 0.32.4 | Threshold only | 514/600 (85.67%, [82.64%, 88.24%]) | 600/600 (100.00%, [99.36%, 100.00%]) |
| Tier-1 | 0.32.4 | Noise band | 473/538 (87.92%, [84.89%, 90.41%]) | 538/600 (89.67%, [86.97%, 91.86%]) |
| Tier-1 | 0.32.4 | 80% fit coverage target | 435/492 (88.41%, [85.28%, 90.95%]) | 492/600 (82.00%, [78.73%, 84.87%]) |
| Tier-1 | 0.32.4 | 75% fit target (default) | 412/461 (89.37%, [86.22%, 91.87%]) | 461/600 (76.83%, [73.29%, 80.03%]) |
| Tier-1 | 0.32.4 | 70% fit coverage target | 390/431 (90.49%, [87.35%, 92.91%]) | 431/600 (71.83%, [68.10%, 75.28%]) |
| Fresh remainder | 0.32.5 | Threshold only | 1,212/1,488 (81.45%, [79.40%, 83.34%]) | 1,488/1,488 (100.00%, [99.74%, 100.00%]) |
| Fresh remainder | 0.32.5 | Noise band | 1,131/1,340 (84.40%, [82.36%, 86.25%]) | 1,340/1,488 (90.05%, [88.43%, 91.47%]) |
| Fresh remainder | 0.32.5 | 80% fit coverage target | 1,025/1,168 (87.76%, [85.75%, 89.51%]) | 1,168/1,488 (78.49%, [76.34%, 80.51%]) |
| Fresh remainder | 0.32.5 | 75% fit target (default) | 979/1,108 (88.36%, [86.33%, 90.11%]) | 1,108/1,488 (74.46%, [72.19%, 76.61%]) |
| Fresh remainder | 0.32.5 | 70% fit coverage target | 933/1,037 (89.97%, [87.99%, 91.65%]) | 1,037/1,488 (69.69%, [67.31%, 71.97%]) |
| Fresh remainder | 0.32.4 | Threshold only | 1,209/1,488 (81.25%, [79.19%, 83.15%]) | 1,488/1,488 (100.00%, [99.74%, 100.00%]) |
| Fresh remainder | 0.32.4 | Noise band | 1,138/1,353 (84.11%, [82.07%, 85.96%]) | 1,353/1,488 (90.93%, [89.36%, 92.28%]) |
| Fresh remainder | 0.32.4 | 80% fit coverage target | 1,013/1,154 (87.78%, [85.77%, 89.55%]) | 1,154/1,488 (77.55%, [75.36%, 79.60%]) |
| Fresh remainder | 0.32.4 | 75% fit target (default) | 983/1,110 (88.56%, [86.55%, 90.30%]) | 1,110/1,488 (74.60%, [72.32%, 76.74%]) |
| Fresh remainder | 0.32.4 | 70% fit coverage target | 926/1,030 (89.90%, [87.91%, 91.60%]) | 1,030/1,488 (69.22%, [66.83%, 71.51%]) |

The B.4 accuracy and coverage floors are 86% and 85% on tier-1 and 83% and 82% on the fresh remainder. The noise-band-only setting meets both floors on both MLX versions. The shipped confidence margin meets the accuracy floors and falls below the original coverage floors, including the card's literal 80% tier-1 kill line. The owner chose the margin and 70% to 80% coverage on 2026-11-29 and confirmed that setting after seeing the fresh 88.4% accuracy at 74.5% coverage. This is an owner decision to keep the measured default.

On 0.32.5, the default yields 89.30% accuracy at 76.33% coverage on tier-1 and 88.36% at 74.46% on fresh responses. The latter estimate is slightly below the owner's approximately 89% to 91% target. At the noise-only setting, fresh accuracy is 84.40% at 90.05% coverage, 3.77 points below tier-1 and below the plan's overall goal of 86% while answering about nine in ten. The table gives both configurations and their intervals.

## Scope after review

The verdict path measures cache and recurrent-state precision from the caches it used. Existing engine counters record the prefill kernels and memory-budget fallbacks for each call. The profile records chip family, MLX version and launch switches, macOS build, and the GDN Metal recurrence override. Verified entries include the macOS build for each MLX version. The pack budget varies with RAM and stays outside setup comparison. The chunk bound comes from the scheduler's constant.

The earlier repair took its four added fields from the 06:50 recheck that reproduced the fit scores bit for bit. These were the macOS build, the two MLX launch settings, and the original package-wide source hash. The second review removed that hash. It changed for unrelated edits and missed the shared W4A8 kernels and the judge itself. Package F checks arithmetic through the synthetic behavior digest.

If setup differs, the result tells the caller to restore the recorded setup or supply a profile verified for the current setup. The shipped profile has no refit command. The refit CLI and the 32-item behavior digest belong to F.

| Caller | Resolution |
| --- | --- |
| `decide_yes_no_logprob` and `decide_ragtruth_faithfulness` | Pointwise by default, explicit fp32 state and bfloat16 cache for a one-item call, with observed setup recorded. The earlier `profile=` keyword delegates here. |
| Plain calls, including listwise and pairwise scoring | Preserve the caller's batch size and the earlier automatic cache and recurrent-state resolution. Pointwise remains the scorer's public default. |
| `GenRMRerankFusion` owning a scorer or wrapping a compatible engine | Explicit batch 8 with the old cache and recurrent-state resolution. An injected scorer keeps its own settings. |
| Category 1 benchmark reranker | Explicit batch 8 with the old cache and recurrent-state resolution |
| Category 2 benchmark judge | Uses `--batch-docs` as before, with automatic cache and recurrent-state resolution |
| Explicit `decision-models score --backend genrm` | One actual prompt. The legacy environment override for the recurrent state works. |

## Speed and memory

B.5 used four fresh processes in A-B-B-A order under one hardware lock. A is the previous batch-8 path. B is the pointwise path. Each leg scored the same 96 items under MLX 0.32.5 after the 8-item preflight for each shape.

| Leg | Scoring seconds | Peak MLX allocation (GB) | Peak physical footprint (GB) |
| --- | ---: | ---: | ---: |
| A | 57.46 | 6.750 | 7.213 |
| B | 57.62 | 4.408 | 4.877 |
| B | 57.62 | 4.408 | 4.876 |
| A | 57.40 | 6.750 | 7.216 |

Pointwise throughput was 0.997 times the baseline with observed pairwise ratios 0.996–0.997. The speed floor was 0.90 times and the memory ceiling was the batch-8 peak. Gate B.5 **PASS**.

## Independent-review recheck

The repaired pointwise path reproduced all 600 tier-1 scores and verdicts under MLX 0.32.5 in two fresh processes, grouped and shuffled alone. Both captures also matched the earlier results. The grouped and shuffled arms took 365.907 and 363.976 seconds, with peak MLX allocations of 4.437 and 4.434 GB. A separate 96-item MLX 0.32.4 replay reproduced all 96 earlier scores and verdicts, giving a one-sided 95% upper bound of 3.07% for a differing item under independent sampling. The 1,488 fresh items retain their original paired results.

A deliberate pack-budget reduction on eight fit items reproduced the plain prefill path. All eight calls reported `budget_fallback` and returned `uncertain` with recovery instructions. Absolute log-odds movement reached 0.25003 in the paired full probe and 0.37489 in its separate eight-item smoke. The probe simulates the budget refusal without raising system memory pressure.

The two existing rerank fusion paths, the category 1 reranker, the category 2 groundedness and listwise paths, and the explicit CLI each matched the previous implementation on nine saved queries, with up to 12 candidates per rerank query. Scores, picks, and ordering matched exactly. The CLI comparison used the `int8_blk32` state override in both arms. These control queries check compatibility and provide no new accuracy estimate.

The 96-item A-B-B-A timing recheck used item digest `81a143853d53bbce52252975f332db682620751e2fd4ec82974cb8570b43120e`. Both repeats of each call shape produced identical item records.

| Leg | Scoring seconds | Peak MLX allocation (GB) | Peak physical footprint (GB) |
| --- | ---: | ---: | ---: |
| A | 57.588 | 6.750 | 7.237 |
| B, repaired | 58.054 | 4.408 | 4.877 |
| B, repaired | 57.898 | 4.408 | 4.895 |
| A | 57.556 | 6.750 | 7.220 |

The repaired scorer sustained 0.993 times baseline throughput, with paired ratios of 0.992–0.994. It stayed above the 0.90 throughput gate and below the batch-8 memory peak. The repeat timing took 255.670 seconds of lock time including both smoke runs. All review rechecks used 1,630.470 seconds of lock time including the first legacy smoke, which stopped when its harness parsed human-readable CLI output as JSON. The retry selected JSON output and finished normally.

The repaired M5 CPU comparison matched all 737 shared tests at the repaired A branch point, with four new tests passing. The four existing failures retained the same test names. The repaired M4 Pro CPU comparison is owed because the machine remained below the available-memory threshold during the allowed check window. The model comparison on that chip was skipped by owner decision.

## Second independent-review recheck

The dedicated verdict methods use explicit cache arguments. Recording the observed prefill path leaves those arguments alone. A separate 16,384-token CPU stub exercises the legacy singleton cache resolver. Eight named legacy entry-point traces match main through engine construction, cache resolution, cache creation, and the inputs to forward execution. The old explicit judge CLI and the rerank, groundedness, and listwise callers retain their call shapes.

The new verdict method scored all 600 RAGTruth tier-1 items on MLX 0.32.5 in 366.655 seconds. It matched both stored score and probability bit patterns and both verdict captures for every item. Zero mismatches give a one-sided 95% upper bound of 0.50% under independent item sampling. It used 4.437 GB peak MLX allocation, 4.940 GB physical footprint, and 373.882 seconds under the lock including the smoke. Every measured call recorded GDN Metal override off. The CPU tests exercise the override, observed batch sizes, the long-input legacy cache, and missing accelerator counters.

Four updated test cases failed on the reviewed source and passed on this repair. The final M5 CPU comparison preserves the outcomes of all 741 cases on the reviewed tree. Two additional tests passed across the restacked A and B changes. The explicit setup diagnostics and package verification tests leave the hardware behavior digest to F.
