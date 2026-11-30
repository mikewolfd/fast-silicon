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

## Independent review corrections

The pick rule now fits a separate band on signed differences between candidates. Across the review's score pairs `[0.50, 0.38]` and `[0.40, 0.48]`, the original shared 0.05 band emitted opposite picks. The 0.10 lead band allows the first pick and abstains on the second. A floor still uses its own score band. With only a per-score band available, the pick rule allows twice that width for movement between two candidates.

A raw-score call requires an explicit raw threshold. Existing probability profiles continue to use `predict_oos`. A serialized decision profile now marks its raw-score settings, which lets a legacy dictionary continue to ignore an unrelated `threshold` key. The metadata copy returned by `to_dict` is independent of the profile. A mismatch retains its reason even when the band abstains. Runtime fields compare by value and type. A profile with a stored behaviour digest requires a supplied match for exactness, with the existing verified-setup fallback still available.

## Setup evidence after the second review

Each profile declares the runtime fields it measured. A missing field names the missing key. An extra field names the unrecorded key. An extra field needs an exact behavior digest before the profile will answer, and then appears as an informational reason. Without that digest evidence, an unfamiliar switch could change arithmetic on the same recorded fields and still appear to match.

Each verified MLX and chip pair can include its measured macOS build. A matching behavior digest can also admit a different recorded macOS build when the other declared fields, including chip, MLX version, and actual execution shape, still match. A changed or missing digest needs a verified setup, including its recorded build if the profile specifies one. Neither route admits an unverified MLX version, a different chip, or changed recorded execution fields. The digest is supplied by the scorer or check. Serialized legacy profiles still use their original probability paths and keys.

The legacy profile round trips and the calibration calls used by the benchmark matched main byte for byte. Two focused tests failed against the reviewed commit and passed after this repair. The full M5 CPU comparison matched all 737 shared test outcomes, including the same four prior failures. One new test passed. The calibration file is 143 insertions and two deletions over main. The standard-library runtime helper handles field comparison alongside fingerprint creation.
