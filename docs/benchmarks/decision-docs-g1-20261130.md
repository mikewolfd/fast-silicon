# Decision benchmark claims and their sources

The results below replay saved base-M5 scores from MLX 0.32.5. The historical timing and calibration rows use the linked receipts. This package used CPU analysis of the saved record.

## Accuracy on the retained decisions

| Workload | Rule or scorer | Measured accuracy and 95% Wilson interval |
| --- | --- | --- |
| RAGTruth tier-1 | Always faithful | 390/600, 65.0% [61.10%, 68.71%] |
| RAGTruth tier-1 | Laya Neural Engine, raw cut | 385/600, 64.2% [60.25%, 67.90%] |
| RAGTruth tier-1 | Kev-0.8B, raw cut | 387/600, 64.5% [60.59%, 68.23%] |
| RAGTruth tier-1 | Qwen3.5-4B-OptiQ-4bit, batch 8, raw cut | 487/600, 81.2% [77.84%, 84.09%] |
| RAGTruth tier-1 | Same score capture, one cross-fitted threshold | 509/600, 84.8% [81.74%, 87.48%] |
| RewardBench-2 tier-1 | Judge, order 0 | 154/250, 61.6% [55.44%, 67.41%] |
| RewardBench-2 tier-1 | Judge, order 2 | 157/250, 62.8% [56.66%, 68.56%] |
| RewardBench-2 lab unseen | Judge, order 0 | 774/1,102, 70.2% [67.47%, 72.86%] |
| RewardBench-2 lab unseen | Judge, two fixed orders averaged | 825/1,102, 74.9% [72.22%, 77.34%] |

The global cross-fit grouped by task and context length, fitting each half on the other half. It corrected 49 decisions and missed 27 that the raw rule got right (paired exact McNemar p=0.0154, n=600). The same judge capture's area under the receiver operating characteristic curve (AUROC) was 0.9024 [95% DeLong interval 0.8762, 0.9287]. Per task it was 0.8883 [0.8434, 0.9333] for data-to-text, 0.8941 [0.8313, 0.9570] for question answering, and 0.8642 [0.7971, 0.9313] for summaries, with 200 in each group.

The older probe reported 504/600 for groundedness and 141/250 for preference. Those values are tied to the probe in [the Wave 5 receipt](m5-wave5-20261127.json). The table above uses the committed runner's saved decisions. On the 1,102 paired preference items, averaging two orders gained 104 and lost 53 (paired exact p=0.0000574). The 154 and 157 tier-1 totals are for individual orders.

## Latency, throughput, and calibration

- Laya mixed Neural Engine and GPU mode processed 64 questions in approximately 0.280 seconds, or 228.6 questions per second and 4.37 ms per item averaged across the batch. This is a single timing case with no repeat interval in the receipt. The [64-question timing](m5-suite-20261126.json) and the [1,400-item accuracy run](rca-and-laya-fixes-20261124.json) cover distinct workloads.
- On the same model, the standalone Neural Engine case `1x_s64` records 6.53 ms for one short query. The `8x_512` case records 342.53 ms for eight inputs, or 42.82 ms per item averaged across the batch. These are recorded shape-level timings. [Laya shape matrix](rca-and-laya-fixes-20261124.json)
- The held-out cascade achieved out-of-scope F1 of 0.6259 on 110 CLINC150 items, with 101/110 (91.8%) sent to the second tier. The RAGTruth calibration comparison on 600 items lowered expected calibration error from 0.1188 to 0.0701, while macro F1 fell from 0.6053 to 0.5669. Both are scoped historical comparisons from [the calibration receipt](m5-accuracy-20261126.json). The 2.65× cascade speed claim had only a changelog line.

## Retired experiments

| Attempt on base M5, MLX 0.32.5 | Retained result | When to revisit |
| --- | --- | --- |
| Float32 judge output head, paired batch-8 and batch-1 RAGTruth tier-1 (600) | 12/600 verdict flips [1.15%, 3.46%] versus 8/600 [0.68%, 2.61%] with the original head. Batch-8 accuracy fell from 487/600 to 478/600 (79.7% [76.26%, 82.69%]). | A change to the hidden-state arithmetic with a new held-out check. |
| Qwen3.5-9B-OptiQ-4bit for groundedness, paired RAGTruth subset (96) | AUROC 0.8657 [0.7822, 0.9492] versus 0.8843 [0.8120, 0.9566] for 4B 4-bit. Single timings were 96.49 s and 58.42 s. | Enough labels and a prespecified quality gain to justify the added wall time. |
| Qwen3.5-4B bfloat16 at batch 1, paired RAGTruth subset (96) | AUROC 0.8921 [0.8266, 0.9575] versus 0.8843 [0.8120, 0.9566] for 4B 4-bit. Single timings were 61.40 s and 58.42 s. | A larger, fresh, paired set with a useful gain specified in advance. |
| Per-task thresholds for the 4B 4-bit judge, cross-fitted RAGTruth tier-1 (600) | 505/600, 84.2% [81.03%, 86.87%], versus 509/600 for the single threshold. | Enough labelled fit items per task and a disjoint test. |
| Fixed Laya shortlist order as an accuracy change, GPU embedder, CLINC150 tier-1 (550) | 416/550, 75.6% [71.88%, 79.04%], versus 418/550, 76.0% [72.26%, 79.38%], in similarity order (paired exact p=0.804). | A new dataset with the order change judged on accuracy. Determinism is a separate gate. |
| Universal prototype gain, EmbeddingGemma-2 GPU, Banking77 test-file support and holdout (three draws of 1,540) | The historical test missed its preregistered gain over nearest label names. Its summary is available and individual rows are absent from the review export. With 20 support examples for each of 77 labels in the 3,080-row test file, each draw leaves 1,540 to evaluate. | Official training support, a disjoint validation split, and a per-dataset gate. |
