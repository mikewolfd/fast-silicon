# Official-split routing with label examples on base M5

EmbeddingGemma-2 ran on the GPU with exported float16 weights and the int8 token table from revision `4b76da4506975ceb735dd276f4ef509e9924123a`. Laya Typed 421M used the Neural Engine build from revision `1d06a72b5337033e8708eb778c59e5c203af6b50`. The matched runs used MLX 0.32.5 on Apple M5, macOS 27.2.1.

| Dataset | Support | Fit | Test |
| --- | --- | --- | --- |
| CLINC150 plus | 15,000 in-scope rows from 15,250 official train rows | 3,100 official validation rows | 5,500 official test, including tier-1 550 |
| Banking77 | 8,002 rows of official train | Remaining 2,001 official train rows in a deterministic stratified split | 3,080 official test |

CLINC150 plus is CC BY 3.0 at `155b9c710419136e17307b80d0a13e68cd46b4ec`. Banking77 is CC BY 4.0 at `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`. The three train and validation downloads totaled 683,438 bytes. The test shards and both model revisions were cached.

The harness ordered support examples by a predetermined hash and took the first 5, 10, 20, or all examples of each label. It compared the cosine similarity with each mean, adding one label-name vector in a separate variant. The label-name baseline used the same embedder. The existing accuracy optimizer fitted one out-of-scope floor per variant. A pair of validation runs with changed batch company set the noise band at half the largest score movement plus one float32 step. Fit-only targets supplied the extra confidence margins. The Laya arm used the k10 floor and shortlist, offered in label-index order.

- CLINC150 official validation fit ID SHA-256 `cca16cc9a5ced85e9da0d67ed3e7599bf695c538bd0d66e2b5c3b3b86d873693`, with 3,100 rows. Frozen rule file SHA-256 `c1bf6e2dbb66cb024a852a46ca569c6a2eb32ac679d73ffb75d24cda002bc887`. The k10 floor was 0.75559962, band 0.00018844, and default extra margin 0.03371045 at the 82.5% fit target.
- Banking77 fit ID SHA-256 `8ed95c49a2087a080036ae275a0b9003a7840972dcb5729458ca30b891ec56c6`, with 2,001 rows. Frozen rule file SHA-256 `d3e291e9970e3d85965b64fc9f577d8511e753bda0290fe07077c0a05f8da40b`. Fit accuracy selected nearest label names overall.

## Gates

D1 is blocked for prototype promotion. The k10 score misses the 90% overall requirement and the false-accept rate misses the 10% ceiling. The separate 88% stop threshold did not trigger. D2 can assess the label-name route by itself. The Laya prototype chooser missed its two-point improvement requirement.

Intervals below are 95% Wilson intervals. Paired differences use paired normal intervals and exact McNemar tests.

| Arm | CLINC150 full test accuracy, 5,500 | Full test out-of-scope false accepts, 1,000 | CLINC150 tier-1 accuracy, 550 | Banking77 official test accuracy, 3,080 |
| --- | --- | --- | --- | --- |
| Label names | 68.98% [67.75, 70.19] | 59.40% [56.33, 62.40] | 67.82% [63.80, 71.59] | 93.34% [92.41, 94.17] |
| k5 | 86.76% [85.84, 87.63] | 35.50% [32.59, 38.52] | 86.91% [83.83, 89.47] | 92.01% [91.00, 92.92] |
| k5 plus name | 87.22% [86.31, 88.07] | 34.70% [31.81, 37.70] | 86.73% [83.64, 89.31] | 92.92% [91.96, 93.78] |
| k10 | 89.60% [88.77, 90.38] | 28.00% [25.31, 30.86] | 89.64% [86.81, 91.91] | 93.08% [92.13, 93.93] |
| k10 plus name | 89.45% [88.62, 90.24] | 29.10% [26.37, 31.99] | 89.45% [86.61, 91.75] | 93.12% [92.17, 93.96] |
| k20 | 90.31% [89.50, 91.06] | 25.70% [23.09, 28.50] | 89.64% [86.81, 91.91] | 93.08% [92.13, 93.93] |
| k20 plus name | 90.38% [89.57, 91.13] | 26.50% [23.86, 29.32] | 89.82% [87.01, 92.08] | 93.21% [92.27, 94.05] |
| All | 90.98% [90.20, 91.71] | 26.90% [24.24, 29.73] | 90.00% [87.21, 92.24] | 93.15% [92.20, 93.99] |
| All plus name | 91.02% [90.23, 91.75] | 26.90% [24.24, 29.73] | 90.00% [87.21, 92.24] | 93.18% [92.24, 94.02] |
| k10, Laya chooser | 81.69% [80.65, 82.69] | 26.40% [23.76, 29.22] | 81.09% [77.61, 84.14] | — |

- CLINC150 k10 gained 1,213 and lost 79 against label names on the full test. The paired gain was 20.62 points [19.46, 21.78], p < 1e-260. It answered 4,928/5,500 correctly and accepted 280/1,000 out-of-scope rows. The fit split contained 100/3,100 out-of-scope rows, versus 1,000/5,500 at test. The accuracy-fitted floor transferred to a higher out-of-scope share with a larger false-accept rate.
- The optional Laya prototype chooser gained 130 and lost 565 to nearest k10 on the full test, a paired difference of -7.91 points [-8.83, -6.99], p < 1e-64. This trials one k10 shortlist and one canonical order.
- The Banking77 fit-selected prototype arm, all plus name, scored 2,870/3,080 versus 2,875/3,080 for label names. It met the one-point non-regression floor with a paired difference of -0.16 points [-0.78, 0.46], p = 0.682. The dataset contains zero out-of-scope test examples.

| k10 rule frozen on CLINC validation | Correct among answered on full test | Coverage on 5,500 |
| --- | --- | --- |
| Noise band only | 4,923/5,489, 89.69% [88.86, 90.47] | 99.80% [99.64, 99.89] |
| 90% fit target | 4,536/4,760, 95.29% [94.66, 95.86] | 86.55% [85.62, 87.42] |
| 85% fit target | 4,240/4,402, 96.32% [95.72, 96.84] | 80.04% [78.96, 81.07] |
| 82.5% fit target, default | 4,100/4,219, 97.18% [96.64, 97.64] | 76.71% [75.57, 77.81] |
| 80% fit target | 3,956/4,056, 97.53% [97.01, 97.97] | 73.75% [72.57, 74.89] |
| 75% fit target | 3,704/3,771, 98.22% [97.75, 98.60] | 68.56% [67.32, 69.78] |

One predeclared point meets 96% at 80% coverage on the full test. The fixed default misses the coverage bar. The 85% fit point on tier-1 reached 431/449, 95.99% [93.75, 97.45], at 449/550 coverage, 81.64% [78.18, 84.65]. The default and all margins remained frozen.

The full test ID SHA-256 values were `9c73f63e457191ba72b122cfd9ec54098cc770bbe44051811d0cc33765757ed4` for CLINC and `4509d2ec765c4ba0323d2c95e3053acee51436a3a9b5a7e504390dcb13bfe87a` for Banking77. Two CLINC test texts and six Banking77 test texts repeated normalized support text. One Banking77 test text repeated normalized fit text. All official test rows remain in the reported samples. Approximate matches and pretraining overlap were outside this check.

The fit scored in 30.47 seconds with 0.829 GB peak MLX allocation. The held-out job scored in 76.18 seconds with 0.794 GB MLX peak and 2.091 GB physical footprint. The right-to-score comparison used one common vector run per split. The lock held 215.244 seconds across fit, smoke runs, and the held-out run. The first smoke spent 75.490 seconds in Core ML bucket inspection and stopped before test access. Staging function aliases to the same cached release allowed the second smoke to pass. The test used eight fit items per shape for smoke checks.
