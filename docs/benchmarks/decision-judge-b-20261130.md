# Pointwise groundedness judge on the base M5

PASS. Qwen3.5-4B-OptiQ-4bit scored each item by itself, using a 32-bit recurrent state, a bfloat16 key/value cache, and the Metal prefill path with 4-bit weights and 8-bit activations in 512-token chunks. The checkpoint revision is `4d4b423e71999777417dd587f429c9ad06e15dc0`. The verified combinations are the base M5 with MLX 0.32.5 or 0.32.4 on macOS 27.2.1.

The threshold maximizes balanced binary F1 on the RAGTruth dev pool under MLX 0.32.5. The cut is -0.49960332 log-odds. Half the largest difference between paired fit scores plus one score step gives a 0.37495057 noise band. The separate default confidence margin is 0.50005551. The fit target was 75% coverage. The rule was fixed before reading tier-1 and fresh remainder labels for scoring. The fit rule SHA-256 is `9dbae882ee1d986e468a7c5681d717557123cbc79f447425e524417a21f395d5`.

| RAGTruth split | Items | Source passages | SHA-256 of sorted item IDs |
| --- | ---: | ---: | --- |
| RAGTruth dev pool | 612 | 102 | `6499afe11bb271e493d5cc37f5e38b8a4177634fc112acebef2a1569b89f47a2` |
| RAGTruth tier-1 | 600 | 348 | `91e8655eea92e3e3cbfb3235958c3e6c3a141ab65b87dd9d8e99928538ba0663` |
| RAGTruth fresh remainder | 1,488 | 348 | `66cad13abbb576f46b05ae49f2892074d22454e3b69b0d55020c53cace42de04` |

The two evaluation splits share source passages. Both are passage-disjoint from the fit pool. Tier-1 is a regression set used in earlier runs. The fresh remainder records an additional check on distinct responses.

## Score and verdict stability

- **B.1.** Two fresh MLX 0.32.5 processes produced identical score and probability bits for all 600 tier-1 items. One process received the full collection. The other received the same items individually in shuffled order. Zero differing items gives a one-sided 95% upper bound of 0.50% under independent item sampling.
- **B.2.** Cross-version emitted yes/no flips with the noise band were 0/600 [0.00%, 0.64%] on tier-1 and 0/1,488 [0.00%, 0.26%] on the fresh remainder. Maximum paired score differences were 0.499908 and 0.624938 log-odds on those respective sets.
  Across the 2,088 items, the one-sided 95% upper bound is 0.143% under independent item sampling.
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

Gate B.4 requires at least 86% accuracy and 85% coverage on tier-1 and at least 83% accuracy and 82% coverage on the fresh remainder using the noise band. Result **PASS**. The added margins trade coverage for accuracy using settings chosen on the fit pool alone.

## Speed and memory

B.5 used four fresh processes in A-B-B-A order under one hardware lock. A is the previous batch-8 path. B is the pointwise path. Each leg scored the same 96 items under MLX 0.32.5 after the 8-item preflight for each shape.

| Leg | Scoring seconds | Peak MLX allocation (GB) | Peak physical footprint (GB) |
| --- | ---: | ---: | ---: |
| A | 57.46 | 6.750 | 7.213 |
| B | 57.62 | 4.408 | 4.877 |
| B | 57.62 | 4.408 | 4.876 |
| A | 57.40 | 6.750 | 7.216 |

Pointwise throughput was 0.997 times the baseline with observed pairwise ratios 0.996–0.997. The speed floor was 0.90 times and the memory ceiling was the batch-8 peak. Gate B.5 **PASS**.
