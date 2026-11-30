# LettuceDetect large groundedness reference on base M5

This measurement uses the MIT-licensed LettuceDetect large checkpoint at revision `22296c700ef0ba4ab3e5c9afffa0185caaf61e52`. The five model files total 1,586,957,672 bytes. The weights' SHA-256 is `0a875eb5c073dce78b45648f915b4c0a115725487badd3c907317e2e37c6342d`. Matched RAGTruth publisher prompts and response IDs ship under the upstream MIT release `c103204b9ce28d6bbad859304bf30de72b8ed8fe`, with two additional files totaling 36,576,706 bytes. Those prompts reproduce the checkpoint's training-time input format. The processed benchmark's `input_str` contains annotations instructions and the response itself. Gold labels, splits, and the cached judge results come from the same pinned RAGTruth sample used by B.

PyTorch 2.15.0 and Transformers 5.24.1 ran the reference ModernBERT token classifier with float32 scaled dot-product attention on MPS, Apple's GPU backend. The memory cap was 19 decimal GB. CPU fallback was disabled. Batches held up to four items and 4,096 padded tokens. The tokenizer truncated only the first segment, preserving the answer. The item score is one minus the highest hallucination probability of any answer token, matching the upstream example-level aggregation.

The *RAGTruth dev pool* supplied the fitted global threshold. A fresh pass over 48 predetermined fit waves checked numeric movement. The cascade rule used the 65% encoder-only fit-coverage target, with B's frozen pointwise judge answering items inside the boundary. Other predeclared targets at 60% and 70% are reported with the noise-only point. All rules were frozen before joining *RAGTruth tier-1*. Test repeat preserved batch composition and shuffled wave order in a fresh model process.

## In-domain results

RAGTruth dev pool fit ID SHA-256 `6499afe11bb271e493d5cc37f5e38b8a4177634fc112acebef2a1569b89f47a2`, 612 items across 102 source groups. The threshold was 0.5906476080, the noise band 0.00000011920929 and the default extra margin 0.3489558548. All 173 sampled fit replay scores matched. The frozen rule SHA-256 was `8f726632a128054ce19da6aca822f774baed73327f0f1d3a14cfe873fd4eebcf`.

RAGTruth tier-1 ID SHA-256 `91e8655eea92e3e3cbfb3235958c3e6c3a141ab65b87dd9d8e99928538ba0663`, 600 items, with 348 sources disjoint from the fit pool. The longest encoder input was 2,340 tokens. All answers contributed tokens and no test context was truncated. Wilson intervals below are 95% for accuracy and coverage. F1 uses a percentile bootstrap and AUROC uses a DeLong interval.

- E1.1 passes. The encoder got 512/600 correct, 85.33% [82.28%, 87.94%], against the 83.8% lower bar. Hallucination F1 was 0.7953 [0.7500, 0.8355] against the 0.75 bar. At the publisher's 0.5 threshold it got 510/600 correct, 85.00% [81.92%, 87.63%], and F1 was 0.7816 [0.7347, 0.8238]. AUROC was 0.9201 [0.8974, 0.9428].
- E1.2 passes. The frozen default cascade got 478/527 correct, 90.70% [87.92%, 92.90%], and called the judge on 196/600, 32.67% [29.03%, 36.52%]. The matched judge alone got 409/458 correct, 89.30% [86.14%, 91.81%], at 76.33% coverage [72.77%, 79.56%]. The test replays the two saved model outputs. It measures quality and judge-call frequency.
- E1.4 passes. All 600 test scores matched exactly in the fresh repeat with reordered waves, with a one-sided 95% upper bound of 0.50% for a score change on independent items.

| Fit target for encoder coverage | Encoder accuracy among answers | Encoder coverage | Cascade accuracy among answers | Cascade coverage | Judge calls |
| --- | --- | --- | --- | --- | --- |
| Noise only | 512/600, 85.33% [82.28, 87.94] | 600/600, 100% [99.36, 100] | 512/600, 85.33% [82.28, 87.94] | 600/600, 100% [99.36, 100] | 0/600 [0, 0.64] |
| 60% | 342/369, 92.68% [89.56, 94.92] | 369/600, 61.50% [57.55, 65.31] | 472/520, 90.77% [87.97, 92.97] | 520/600, 86.67% [83.71, 89.15] | 231/600, 38.50% [34.69, 42.45] |
| 65%, default | 370/404, 91.58% [88.47, 93.92] | 404/600, 67.33% [63.48, 70.97] | 478/527, 90.70% [87.92, 92.90] | 527/600, 87.83% [84.97, 90.21] | 196/600, 32.67% [29.03, 36.52] |
| 70% | 390/426, 91.55% [88.52, 93.83] | 426/600, 71.00% [67.24, 74.49] | 486/536, 90.67% [87.91, 92.85] | 536/600, 89.33% [86.61, 91.56] | 174/600, 29.00% [25.51, 32.76] |

The two 600-item encoder passes took 140.695 and 141.051 seconds. Sampled MPS driver peak was 3.230 GB and the process-group physical peak was about 3.66 GB. These timings come from two repeats of the fixed encoder path.

## Out-of-domain check

HaluEval `qa_samples` and `summarization_samples` supplied 300 items each, with 150 faithful and 150 hallucinated labels in each task. The Apache-2.0 snapshot was `12a856119f03975a94509091e8cada3e6be6ead7`. Both shards matched the publisher digests and totaled 28,934,359 bytes. The 600 matched IDs had SHA-256 `029eac752a8d456af01481542d8687c256afc097f3834be2e32a48dc0fd3c04a`. The encoder used the reference English question-answering and summarization templates. The judge used B's same pointwise setting and its context cap.

The encoder's pooled AUROC was 0.6729 [0.6301, 0.7158] on 600, below the 0.80 gate. QA AUROC was 0.7507 [0.6944, 0.8069] on 300 and summary AUROC was 0.6095 [0.5456, 0.6733] on 300. The longest encoder input was 2,557 tokens and all fit the 4,096-token window. Ten judge contexts exceeded its character cap. The result covers the two sampled English HaluEval tasks.

The matched pointwise judge reached pooled AUROC 0.8411 [0.8103, 0.8718] on 600. The paired gap was -0.1681 [95% paired bootstrap -0.2067, -0.1299], outside the five-point tolerance. On 300 QA items the judge reached 0.9277 [0.8992, 0.9562], with paired gap -0.1770 [-0.2306, -0.1215]. On 300 summaries it reached 0.7290 [0.6725, 0.7855], with paired gap -0.1195 [-0.1753, -0.0621]. The encoder and judge scored these inputs in 99.714 and 268.180 seconds respectively in separate reference runs. No paired end-to-end speed gate was measured in E1.

E1 is blocked at the out-of-domain gate. The in-domain results support a separate domain-only experiment if authorized. The shipping and throughput checks for E2 remain pending. The base-M5 runs establish neither accuracy on other domains nor behavior on other chip families.
