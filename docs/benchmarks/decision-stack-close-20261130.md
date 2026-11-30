# Decision stack closing record

The decision package uses GenRM for groundedness, Laya on the Neural Engine for label choice, and optional Skywork for preference. GenRM and Skywork can answer `uncertain` when the setup is unverified, the score lies within the measured noise band, or the score falls short of the additional confidence margin. [Package setup](../../packages/fast-decision-models/README.md) · [Decision profiles](decision-profile-a-20261130.md) · [Verification and refit](decision-determinism-f-20261130.md)

## Accuracy and coverage on the measured base M5

Accuracy uses the answers as its denominator. Coverage uses the full test set. The table uses MLX 0.32.5 and shows 95% Wilson intervals from the package receipts.

| Workload | Setting | Accuracy among answers | Coverage |
| --- | --- | ---: | ---: |
| RAGTruth tier-1 | Noise band | 477/541, 88.17% [85.18%, 90.63%] | 541/600, 90.17% [87.52%, 92.30%] |
| RAGTruth tier-1 | Shipped margin | 409/458, 89.30% [86.14%, 91.81%] | 458/600, 76.33% [72.77%, 79.56%] |
| RAGTruth fresh remainder | Noise band | 1,131/1,340, 84.40% [82.36%, 86.25%] | 1,340/1,488, 90.05% [88.43%, 91.47%] |
| RAGTruth fresh remainder | Shipped margin | 979/1,108, 88.36% [86.33%, 90.11%] | 1,108/1,488, 74.46% [72.19%, 76.61%] |
| RewardBench-2 lab unseen | Noise band | 883/1,101, 80.20% [77.74%, 82.45%] | 1,101/1,102, 99.91% [99.49%, 99.98%] |
| RewardBench-2 lab unseen | Shipped margin | 696/749, 92.92% [90.86%, 94.55%] | 749/1,102, 67.97% [65.15%, 70.66%] |

The owner retained the groundedness margin and its intended 70–80% coverage after seeing the fresh-data result. Tier-1 coverage of 76.33% misses the original 80% gate. Fresh noise-only accuracy is 3.77 percentage points below tier-1. The Skywork margin stays at 1.7238 after the stricter fit answered 547/1,102 unseen decisions, four short of the 50% coverage gate. [Groundedness trade curve](decision-judge-b-20261130.md) · [Preference package gates](decision-reward-c2-20261130.md) · [Reward margin comparison](decision-reward-margin-20261130.md)

## Verified roles and limits

- The optional Skywork package followed a separate model evaluation. The owner changed its reference parity gate to picks after seeing the original raw-score gap. The revised 32-decision pick gate and both contamination checks passed. The evaluation records the unresolved score difference and a close-margin check. `GenRMScorer.score_best_of_k` remains available for a historical retest. [Model evaluation](decision-reward-c1-20261130.md) · [Skywork integration](decision-reward-c2-20261130.md) · [Historical benchmark corrections](decision-docs-g1-20261130.md)
- The `verify --determinism` command checks score hashes on 32 synthetic decisions per fitted scorer and tests grouped against shuffled singleton execution. The shipped profiles cover the base M5, with MLX 0.32.4 and 0.32.5 verified on the recorded macOS build. Cross-chip model checks were skipped by owner decision. [Setup and verification results](decision-determinism-f-20261130.md)
- Laya's Neural Engine score vectors reproduced before and after the change on all 1,550 paired head inputs, including 550 first-stage domain vectors. Benchmark mixed mode measures throughput. Kev and the fixed-Neural-Engine-first cascades are experimental. [Small-scorer roles and exactness](decision-small-models-g2-20261130.md)
- The new routing prototype missed its in-scope and out-of-scope gates. The three-way label-name candidate missed its coverage gate. The trained groundedness encoder missed its transfer gate. The current package keeps the existing label shortlist and GenRM groundedness path. [Prototype routing](decision-routing-d1-20261130.md) · [Label-name trial](decision-routing-d2-20261130.md) · [Encoder transfer](decision-encoder-e1-20261130.md)
- The in-domain runner passed its synthetic fit and test split, with two source documents and ten human decisions on each side. Owner-labelled data and in-domain benchmarks are pending. [Runner, inputs, and fixture](decision-in-domain-h1-20261130.md)

The closing pass updates the README files, benchmark guide, and changelog against these receipts. It adds no model or benchmark run. All source packages have base-M5 CPU comparisons. The final A branch also matched all 719 shared M4 Pro CPU outcomes against main and added 19 passes. The final B branch matched all 738 shared M4 Pro outcomes against A and added five passes. Both retained the same three pre-existing failures by test name. The M4 Pro CPU comparisons for C2, F, G2, and H1 remain owed because the local preflight fell below the memory threshold.
