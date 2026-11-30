# Three-way decision profile replay

Package A replayed saved Qwen3.5-4B-OptiQ-4bit scores from a base M5. Both 600-item captures used MLX 0.32.5. The fixed threshold was 0 with a noise half-width of 0.26 log-odds. Each row matched by item ID and label across the batch-8 and batch-1 captures.

| RAGTruth tier-1 result | Count | Rate and 95% Wilson interval |
| --- | ---: | --- |
| Yes-to-no or no-to-yes without the band | 8 / 600 | 1.33% [0.68%, 2.61%] |
| Yes-to-no or no-to-yes with the band | 0 / 600 | 0.00% [0.00%, 0.64%] |
| Answer to uncertain or uncertain to answer | 21 / 600 | 3.50% [2.30%, 5.29%] |
| Uncertain at batch 8 | 57 / 600 | 9.50% [7.40%, 12.11%] |
| Uncertain at batch 1 | 56 / 600 | 9.33% [7.26%, 11.93%] |
| Correct among batch-8 answers | 446 / 543 | 82.14% [78.69%, 85.13%] |
| Correct among batch-1 answers | 450 / 544 | 82.72% [79.32%, 85.67%] |

The 96-item sample produced zero emitted flips in every pairing of seven saved runs. It covered five combinations of batch size, recurrent state precision and Metal prefill on MLX 0.32.5, plus batch 8 and batch 1 on 0.32.4. Each pair has a one-sided 95% upper bound of 3.07% for zero flips. The comparisons reuse the same items.

A CPU replay under MLX 0.32.4 returned `uncertain` for all 96 items when the saved profile allowed only MLX 0.32.5. Every refusal gave the MLX version. Adding 0.32.4 to the verified list restored the band rule, which answered 89 of 96 items (92.71% [85.71%, 96.42%]). Unit tests cover legacy profile round trips, separate reasons for the noise band and confidence margin, and rejection of a different batch shape or chip.

The replay checks profile arithmetic and setup handling. It uses existing scores and a fixed rule chosen for this check. A fit and fresh model runs are required for a groundedness accuracy claim.

| Input | SHA-256 |
| --- | --- |
| RAGTruth tier-1 sorted IDs | `91e8655eea92e3e3cbfb3235958c3e6c3a141ab65b87dd9d8e99928538ba0663` |
| RAGTruth tier-1 batch-8 capture | `3c5dedbfb13005dec5e276ccb39474fca2afde334fe165f5a15ea7b3c54965da` |
| RAGTruth tier-1 batch-1 capture | `7787b808aa034d585b2efad50a09cbfc3b1c3560a4cc6f07b1fa0a35098235d3` |
| RAGTruth 96-item sample sorted IDs | `134934b2a636ce2a4ef9f01e00dc5af82701bb15537fb58629952843043c1757` |
