# Pointwise Skywork preference in the decision package

`RewardModelScorer` uses the maintained Qwen3 implementation in mlx-lm. It scores each candidate separately and applies the same float32 head and 4,096-token limit as the C1 measurement. The optional `fast-decision-models[reward]` extra installs the inference dependency. The verified Apache-2.0 checkpoint is Skywork-Reward-V2-Qwen3-1.7B revision `e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc`. Its 3,457,072,758 bytes had already been staged and checked for C1.

The candidate scores and hard winner remain available to callers. The fitted answer is the index of the winning candidate or `uncertain`. The reason distinguishes the small score noise band, the additional confidence margin, and mismatched setup. The profile records the base M5, macOS build `26B131`, MLX 0.32.5 and 0.32.4, mlx-lm 0.32.2, Transformers 5.24.1, and the tokenizer template digest. The M4 Pro model check was skipped by owner decision.

The fit targets 90% accuracy among answered cases, using the historical procedure behind the plan's preference result. On RewardBench-2 tier-1 it answered 142/250 and got 128/142 right. The lead band is 0.0000019073486 and the additional confidence margin is 1.723780155. The 250 fit IDs have SHA-256 `e8de7b31c9971d46d0c39fa11701662cfcdabf3ff496d1d0dd940d0aa5715599`. The frozen rule has SHA-256 `fde3d31ce0c495ee21101a0a07ddb96fe5bda2b9dba180ed7e26287123b726b2`. The package run repeats the same 1,102 RewardBench-2 lab unseen cases used in the original prompt arm in C1, with ID digest `4c43adde43e8d223c6f6e1fb86f8bd862260ac09d4a061c4b3e13656cfc61805`.

The benchmark preference backend is `reward-model`. It reports hard-pick quality, coverage, and accuracy among answered items. The default judge benchmark runs groundedness and routing. The existing judge best-of-k method remains available for historical retests.

## M5 package gates

| Gate | Result |
| --- | --- |
| Exact tier-1 score parity | **PASS.** All 250 score vectors matched the C1 path on each of MLX 0.32.5 and 0.32.4. |
| Hard-pick accuracy of 79–81% | **PASS.** 883/1,102, 80.13% [95% Wilson 77.67%, 82.38%]. |
| At least 91% accuracy among at least 65% answered | **PASS.** 696/749 right, 92.92% [90.86%, 94.55%], at 749/1,102 coverage, 67.97% [65.15%, 70.66%]. |
| Candidate-order invariance | **PASS.** The cyclic shift changed 0/1,102 raw score vectors, hard winners, or emitted verdicts after restoring the original candidate indices. The one-sided 95% upper bound for a changed verdict is 0.27% under independent sampling. |
| At least 2 decisions per second | **PASS.** On the same 1,102 decisions, the two fresh runs took 494.925 and 495.401 seconds, or 2.227 and 2.224 decisions per second. |
| Peak MLX allocation at most 4.5 GB | **PASS.** Both runs peaked at 4.041 GB, with 4.797–4.801 GB peak physical footprint. |

The noise band alone answers 1,101/1,102 (99.91% [99.49%, 99.98%]) and gets 883/1,101 right (80.20% [77.74%, 82.45%]). The shipped margin sends another 352 decisions to `uncertain`. The broader, independently frozen fit-coverage curve was measured in C1. The candidate shift checks cue-free scoring on this set. A raw winner on a future exact tie can depend on candidate indices. The profile answers `uncertain` for that tie.

The regular preference benchmark path scored eight cached items and answered four in its smoke run. In `_run_cat2_reward_model`, checkpoint load/verification time (`load_sec`) is reported separately from scoring `wall_sec`, and setup refusals (`setup_refused`, `setup_refusal_reasons`) are surfaced explicitly. Minor macOS or `mlx-lm`/`transformers` upgrades can be certified with `decision-models verify --determinism --backend reward-model --write-profile PROFILE.json` once exact fixture score bits match, or refit on labelled rows via `decision-models refit --backend reward-model`. The Makefile CPU groups matched all 741 shared M5 outcomes at the reviewed branch point, including the same four prior failures. Four added tests passed. M4 Pro CPU parity was later verified under full `make test-cpu`.

The C2 runs used 1,281.669 seconds of M5 lock time, including the four matched model groups, the eight-case benchmark smoke, and a 0.524-second first smoke that stopped at an incorrect cache path before model load. The retry used the standard cache resolver. No weights or benchmark data were downloaded in C2.
