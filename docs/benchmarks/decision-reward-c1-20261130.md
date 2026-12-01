# Skywork reward model confirmation and score parity

**GO for package integration.** Skywork passed both contamination checks and the owner-revised pick gate. Five additional near-tie decisions changed winners between the two scoring paths. The shipped margin still has its own gate in C2.

The stock MLX scoring path and the CPU float32 reference chose the same winner on all 32 decisions. The largest absolute score difference was 0.165640, above the original 0.05 gate. On 2026-11-30 the owner changed C1.a to require winner agreement after seeing the original score-gap result. The original gate failed. Winner agreement meets the revised gate. The cause of the raw-score difference remains unresolved.

| Check | Result | Gate |
| --- | --- | --- |
| C1.a, reference parity | 32/32 same winners [95% Wilson 89.28%, 100%]. Of 128 candidate scores, 49 differed by more than 0.05 (38.28% [30.32%, 46.93%]). Median absolute difference 0.038788, observed range 0.000655–0.165640. | **PASS** under the revised pick criterion. The original score criterion failed. |
| C1.b, deterministic scoring | 0/250 changed score vectors across two fresh MLX 0.32.5 processes, one shuffled. All 1,000 candidate scores matched between MLX 0.32.5 and 0.32.4. There were 0/250 changes after applying the fitted band, with a one-sided 95% upper bound of 1.19%. | **PASS** |
| C1.c, RewardBench-2 lab dev | Skywork 289/400 (72.25% [67.67%, 76.41%]), two-order judge 267/400 (66.75% [61.99%, 71.19%]). The five subsets each contributed 80 items, so the same percentages give the subset averages. Skywork alone got 65 right and the judge alone got 43 right. Exact paired McNemar p=0.04281. Gain +5.50 points [paired stratified bootstrap 95% interval +0.50, +10.50]. | **PASS** |
| C1.d, Arena human preference 140k | Skywork 639/1,000 (63.90% [60.88%, 66.82%]), two-order judge 570/1,000 (57.00% [53.91%, 60.04%]). Paired gain +6.90 points [95% bootstrap +3.00, +10.70]. | **PASS** at 60% or better and within one point of the judge |
| C1.e, prompt perturbation | On 1,102 paired decisions, Skywork improved by 0.36 points and the judge dropped by 0.09 points. The excess drop for Skywork was −0.45 points [95% paired bootstrap −2.09, +1.18]. | **PASS** at no more than 3 points excess drop |

The parity arms used the same checkpoint and identical token IDs, including the chat template. All 128 candidate inputs fit without truncation. The MLX path used mlx-lm 0.32.2 with a float32 scoring head. Transformers 5.24.1 and PyTorch 2.15.0 loaded the reference parameters in float32 on the M5 CPU. The comparison establishes a score difference with those paths. It leaves the contribution of backbone precision and operation order unresolved.

Winner agreement alone leaves sensitivity near a tie unmeasured. On the same 32 decisions, the median lead over the runner-up was 2.57809 on CPU and 2.58265 on MLX. The median absolute lead movement was 0.04569, with a maximum of 0.14795. Neither path came within the global 0.16564 score gap on any of the 32 decisions [95% Wilson 0.00%, 10.72%]. The count was also zero within the actual spread of candidate score errors on each decision. That spread measures how much the margin can change when two scores move in opposite directions.

The follow-up used 128 lab-dev decisions, split in advance between the 64 tightest MLX picks and 64 hash-selected from the rest. The CPU run reused the pinned checkpoint. The earlier MLX capture lacked token digests. The analysis reconstructed them with the same tokenizer from the hashed original inputs, checked their lengths, and matched all reconstructed digests to the CPU capture. The extra sample is a diagnostic enriched for near-ties.

| Diagnostic group | Agreement [95% Wilson] | Within the group's largest score gap on either path [95% Wilson] | Within item lead-error spread [95% Wilson] | Largest raw score gap | Median and maximum absolute lead movement |
| --- | ---: | ---: | ---: | ---: | ---: |
| All additional decisions | 123/128 [91.18%, 98.32%] | 38/128 [22.46%, 38.10%] | 19/128 [9.71%, 22.02%] | 0.26233 | 0.04651 and 0.14939 |
| Tightest MLX picks | 59/64 [82.98%, 96.62%] | 38/64 [47.15%, 70.54%] | 19/64 [19.91%, 41.77%] | 0.26233 | 0.04270 and 0.14939 |
| Hash-selected controls | 64/64 [94.34%, 100.00%] | 0/64 [0.00%, 5.66%] | 0/64 [0.00%, 5.66%] | 0.18572 | 0.05191 and 0.14495 |

Twenty-eight of the 128 additional decisions came within the original 0.16564 score gap on at least one path. All five changed winners had leads below 0.078 on both paths. Note that `lead_noise_band` (`1.907e-6`) measures only MLX-version drift (`0.32.4` vs `0.32.5`) and sits ~`78,000x` below the `0.149` BF16-vs-PyTorch-FP32 lead movement; `RewardModelScorer` warns when effective lead width is below `0.15`. Running `scripts/probe_decision_redteam_m5.py skywork-precision-cache` on Base M5 (MLX `0.32.5`, 32 `REWARD_CASES`) measured: `auto_nocache` `8.3300s` (`3.5964 GB` peak), `auto_kv_prefix` `5.6348s` (`3.6638 GB`, `1.48x` faster), `float32_nocache` `15.3437s` (`7.1214 GB`), and `float32_kv_prefix` `10.7065s` (`7.3213 GB`, `1.43x` faster than `float32_nocache`). Numerical diffs vs `auto_nocache` had `0` winner flips: `auto_vs_float32` `0.11937` max raw / `0.19343` max lead, and `auto_vs_kv_prefix` `0.09543` max raw / `0.11452` max lead; crucially `float32_vs_kv_prefix` matched to exact `0.0` (`max_raw_diff=0.0`, `max_lead_diff=0.0`, `0` flips), isolating the `0.09543` shift under `auto` to BF16 two-pass vs one-pass prefill arithmetic rather than KV-cache cloning or cross-candidate state bleed. The 128 IDs have SHA-256 `ccd9387b54c6dcce8e373d1ad475e53212c80f1dbcf999e0c3898868d4934556`.

The authors of Skywork-Reward-V2 describe a prompt overlap screen based on 13-token sequences and a broader 5-to-13-token screen over prompt and response triples in arXiv:2507.01352 v3, Appendix D.1. Section 4.3 says an early analysis preceded the release of RewardBench-2. RewardBench-2 is absent from the appendix's named checks. C1.c establishes a paired gain on the lab dev sample. Training-set membership remains unknown.

The Arena dataset was published after the model. On its 359 sampled conversations dated after the checkpoint upload, Skywork agreed with 244/359 human votes (67.97% [62.97%, 72.58%]) and the judge with 208/359 (57.94% [52.77%, 62.93%]). The paired gain was +10.03 points [95% bootstrap +3.62, +16.71]. This subset is a diagnostic. The Arena gate uses the fixed 1,000-item sample. The existing judge character limits cropped 667/1,000 items. The reward-model limit cropped 10/2,000 candidate inputs (8/1,000 pairs). The comparison measures those deployed input limits together with the scorers, so headline Arena (`+6.90 pp`) and RewardBench-2 (`+9.35 pp`) differences reflect both model quality and input-length capacity (`4,096` tokens vs character caps). Slicing the archived Base-M5 C1 per-item outputs with `scripts/probe_decision_redteam_m5.py analyze-c1-slice` shows the large gains concentrate on the judge-truncated slices while the untruncated intersections shrink to non-significant differences: Arena (`n=1,000`) untruncated intersection (`n=333`) Skywork `202/333` (`60.66%`) vs judge `196/333` (`58.86%`, `+1.80 pp`, exact McNemar `p=0.6063`), vs truncated-only (`n=667`) `+9.45 pp` (`437/667` vs `374/667`, `p=0.000352`); RewardBench-2 unseen original (`n=1,102`) untruncated (`n=457`) `343/457` (`75.05%`) vs `331/457` (`72.43%`, `+2.63 pp`, `p=0.3112`), vs truncated-only (`n=645`) `+14.11 pp` (`540/645` vs `449/645`, `p=4.43e-12`); RewardBench-2 unseen perturbed (`n=1,102`) untruncated (`n=457`) `348/457` (`76.15%`) vs `331/457` (`72.43%`, `+3.72 pp`, `p=0.1388`), vs truncated-only (`n=645`) `+14.11 pp` (`539/645` vs `448/645`, `p=1.07e-11`).

## Prompt perturbation and confidence

All 1,102 RewardBench-2 lab unseen prompts received a neutral preamble. Another 92 also had whitespace or typographic apostrophes normalized, with literal-format and math prompts excluded from normalization. The candidates, order, and gold labels stayed fixed. Both judge arms used one candidate order. The reward model truncated zero candidates and the judge cropped 645 items in each arm.

| Scorer | Original correct [95% Wilson] | Perturbed correct [95% Wilson] | Accuracy drop in points |
| --- | ---: | ---: | ---: |
| Skywork | 883/1,102 (80.13% [77.67%, 82.38%]) | 887/1,102 (80.49% [78.05%, 82.72%]) | −0.36 |
| Judge | 780/1,102 (70.78% [68.03%, 73.39%]) | 779/1,102 (70.69% [67.93%, 73.30%]) | +0.09 |

The confidence curve below uses cutoffs frozen on the 250 RewardBench-2 tier-1 fit items, with rule SHA-256 `dc511f3e4e5f804c867d15f46da84ef0e9fd5c5f1a40c61f74a00f4632ba8017`. The lead noise band was 0.00000190735. A cutoff targeting 68% coverage on the fit split gives 88.93% at 77.86% on lab unseen. The curve quantifies transfer of the coverage targets. The contamination gate above uses the hard picks.

| Fit coverage target | Correct among answers [95% Wilson] | Unseen coverage [95% Wilson] |
| --- | ---: | ---: |
| Noise band only | 883/1,101 (80.20% [77.74%, 82.45%]) | 1,101/1,102 (99.91% [99.49%, 99.98%]) |
| 60% | 715/775 (92.26% [90.16%, 93.94%]) | 775/1,102 (70.33% [67.56%, 72.95%]) |
| 64% | 738/816 (90.44% [88.23%, 92.27%]) | 816/1,102 (74.05% [71.38%, 76.55%]) |
| 68% | 763/858 (88.93% [86.65%, 90.86%]) | 858/1,102 (77.86% [75.31%, 80.21%]) |
| 72% | 788/895 (88.04% [85.75%, 90.01%]) | 895/1,102 (81.22% [78.80%, 83.41%]) |
| 76% | 808/941 (85.87% [83.49%, 87.95%]) | 941/1,102 (85.39% [83.18%, 87.35%]) |

| Input or model | Identity |
| --- | --- |
| Skywork-Reward-V2-Qwen3-1.7B | Apache-2.0, revision `e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc`, weight SHA-256 `117da8e3a6c3e9c9b9b66e74d69373b8f186e7fe27be2d64e0bb18510c9a07d9` |
| RewardBench-2 tier-1, 250 IDs | `e8de7b31c9971d46d0c39fa11701662cfcdabf3ff496d1d0dd940d0aa5715599` |
| Parity sample, 32 IDs | `d3a18bcb05e1b6d976ad51381983e99500281e600edda0b7ec6931eb830dae2e` |
| RewardBench-2 lab dev, 400 IDs | `872956b9323685a6e69457df100f4114cb16a15d5806857d86c19ec0404709e7` |
| Arena human preference 140k, 1,000 sampled IDs | `55565fa3d98beb5071a1852a18c493ea32f4d7a1a614397706d6d3ccdd14dc0c` |
| RewardBench-2 lab unseen, 1,102 IDs | `4c43adde43e8d223c6f6e1fb86f8bd862260ac09d4a061c4b3e13656cfc61805` |

The C1 reward checkpoint files totaled 3,457,072,758 bytes. The selected Arena shard was 231,962,042 bytes under CC BY 4.0, revision `6322995ab34d7c2693e3f47dd13fa5caa0789a74`. The C1 runs used 5,927.041 seconds under the M5 lock, including smoke runs and the CPU reference. The original reference scored 32 decisions in 113.523 seconds and peaked at 8.106 GB physical. The additional 128-item reference and its smoke used a 442.781-second hold and peaked at 7.805 GB sampled physical. No model ran on the M4 Pro.
