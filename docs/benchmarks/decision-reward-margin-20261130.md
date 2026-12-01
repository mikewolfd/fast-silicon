# Skywork preference margin and held-out coverage

Keep the added lead margin **1.7237801551818845**. The proposed margin **3.1086223125457764** cleared the unseen and Arena precision gates. It answered 547 of 1,102 unseen decisions, four fewer than the 551 required by the 50% coverage gate.

## Frozen fit

The fit combines RewardBench-2 tier-1 (250) and RewardBench-2 lab dev (400). The existing lead noise band stays at `0.0000019073486328125`. A candidate is answered only when the leading score exceeds the runner-up by more than the band plus the added margin. The fit walks distinct score leads in increasing order and tests the entire set of remaining answers at each cut. The selected cut is the smallest one with at least 96% right among answers. It answered 267 of 650 fit decisions and got 257 right, 96.25% [95% Wilson 93.24%, 97.95%]. The effective lead cut is `3.108624219894409`.

| Fit split | n | Sorted ID SHA-256 |
| --- | ---: | --- |
| RewardBench-2 tier-1 | 250 | `e8de7b31c9971d46d0c39fa11701662cfcdabf3ff496d1d0dd940d0aa5715599` |
| RewardBench-2 lab dev | 400 | `872956b9323685a6e69457df100f4114cb16a15d5806857d86c19ec0404709e7` |
| Combined fit | 650 | `8a6ab8d6a3bac0b1cbcdb9af5366f4d00d382ee4e1d77f083e2d49c6c7798376` |

The fit and both test sets are pairwise disjoint by ID. The freeze digest `b27c2f11f014b9d3dd99316fbaafe7c859cf6159ee7e03ce5465a5114b3183f8` was recorded before either test capture was opened for this fit. Each held-out workload was evaluated once with both cuts on the same scores. The unseen score bits, gold labels and IDs matched the C1 original capture and both C2 candidate orders. The Arena labels matched the pinned sample by ID and input digest. No model was loaded for this comparison.

The independent review found two unseen RewardBench-2 decisions that reuse fit prompts, one verbatim and one after normalizing case and whitespace. The reported results use the declared decision IDs. The overlap limits conclusions about transfer to disjoint prompts.

| Held-out workload | n | Sorted ID SHA-256 |
| --- | ---: | --- |
| RewardBench-2 lab unseen | 1,102 | `4c43adde43e8d223c6f6e1fb86f8bd862260ac09d4a061c4b3e13656cfc61805` |
| Arena human preference sample | 1,000 | `55565fa3d98beb5071a1852a18c493ea32f4d7a1a614397706d6d3ccdd14dc0c` |

## Paired test results

Precision uses answered items as its denominator. Coverage uses all items in the row. Brackets give 95% Wilson intervals. Arena uses the human vote for each pair. Its date subsets use the recorded conversation date relative to the model upload.

| Workload and subset | Earlier correct / answered | Earlier coverage | Proposed correct / answered | Proposed coverage |
| --- | ---: | ---: | ---: | ---: |
| RewardBench-2, all | 696/749 (92.92% [90.86%, 94.55%]) | 749/1,102 (67.97% [65.15%, 70.66%]) | 530/547 (96.89% [95.08%, 98.05%]) | 547/1,102 (49.64% [46.69%, 52.59%]) |
| RewardBench-2, Factuality | 144/166 (86.75% [80.75%, 91.08%]) | 166/335 (49.55% [44.23%, 54.88%]) | 77/84 (91.67% [83.78%, 95.90%]) | 84/335 (25.07% [20.73%, 29.98%]) |
| RewardBench-2, Focus | 274/286 (95.80% [92.81%, 97.58%]) | 286/364 (78.57% [74.07%, 82.48%]) | 235/240 (97.92% [95.22%, 99.11%]) | 240/364 (65.93% [60.92%, 70.61%]) |
| RewardBench-2, Math | 27/29 (93.10% [78.04%, 98.09%]) | 29/53 (54.72% [41.45%, 67.34%]) | 14/14 (100.00% [78.47%, 100.00%]) | 14/53 (26.42% [16.44%, 39.58%]) |
| RewardBench-2, Precise IF | 4/8 (50.00% [21.52%, 78.48%]) | 8/30 (26.67% [14.18%, 44.45%]) | 3/4 (75.00% [30.06%, 95.44%]) | 4/30 (13.33% [5.31%, 29.68%]) |
| RewardBench-2, Safety | 247/260 (95.00% [91.63%, 97.06%]) | 260/320 (81.25% [76.61%, 85.15%]) | 201/205 (98.05% [95.09%, 99.24%]) | 205/320 (64.06% [58.67%, 69.12%]) |
| Arena, all | 485/713 (68.02% [64.51%, 71.34%]) | 713/1,000 (71.30% [68.42%, 74.02%]) | 357/498 (71.69% [67.58%, 75.47%]) | 498/1,000 (49.80% [46.71%, 52.89%]) |
| Arena, After model upload | 186/263 (70.72% [64.96%, 75.89%]) | 263/359 (73.26% [68.45%, 77.57%]) | 130/174 (74.71% [67.77%, 80.59%]) | 174/359 (48.47% [43.34%, 53.63%]) |
| Arena, Other conversation dates | 299/450 (66.44% [61.96%, 70.65%]) | 450/641 (70.20% [66.55%, 73.61%]) | 227/324 (70.06% [64.86%, 74.79%]) | 324/641 (50.55% [46.68%, 54.40%]) |


The proposal passes the 95% unseen precision gate with 530/547 right. Coverage fails at 547/1,102 (49.64%). Arena precision rises from 485/713 (68.02%) to 357/498 (71.69%) and passes its gate. On unseen data the stricter cut sends another 202 decisions to review. The earlier cut got 166 of those 202 right, 82.18% [76.32%, 86.84%]. Aggregate accuracy hides sharp subgroup weakness on `Precise IF` (`4/8 = 50.00%` at `26.67%` coverage) and lower coverage on `Math` (`29/53 = 54.72%`) and `Factuality` (`166/335 = 49.55%`); strict constraint checking should use deterministic/programmatic verifiers rather than a single-pass scalar reward head alone. The cut stays at the earlier owner-approved point. [Original preference package receipt](decision-reward-c2-20261130.md) · [Arena sample and model evaluation](decision-reward-c1-20261130.md)
