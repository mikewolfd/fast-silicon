# MS-5b, float32_kv_prefix, and MS-6: Skywork-1.7B GPU Evaluation (Apple M5)

`scripts/bench_skywork_ms6.py` evaluated three Skywork-Reward-V2-Qwen3-1.7B hypotheses on the Apple M5 (24 GB, macOS build `26B131`, MLX `0.32.5`, `mlx-lm 0.32.2`, `transformers 5.24.1`): MS-5b batched candidate suffix scoring, the standalone `float32_kv_prefix` certification profile, and MS-6 W8 (`group_size=64, bits=8`) quantization with Apple10 NAX `W8A8` MPP and selective `float32_kv_prefix` fallback.

## Decisions

- **MS-5b batched suffix (`_score_batched_suffixes`): KILL.** In unmodified `reward_model.py`, `_broadcast_prompt_cache` checks `hasattr(arr, "dtype") and hasattr(arr, "shape")` across all entries of `KVCache.state`, which is a 3-tuple `(keys, values, offset)` where `offset` is an `int`. As a result, unmodified MS-5b silently falls back to sequential `_clone_prompt_cache` on 100% of live calls (`speedup = 0.9959x..1.0285x`, `max_raw_diff = 0.0`). Even with `_broadcast_prompt_cache` fixed in memory to preserve scalar `offset` (`100%` batched execution), batched suffix scoring is slower than sequential (`0.3334x..0.9040x`) and introduces batch-tiling score drift (`0.1549` raw / `0.1826` lead in `auto`, `0.0074` in `float32`). Dropping `lm_head` saves `0` bytes because `tie_word_embeddings=true` on Skywork-1.7B (`3,441,149,960` active bytes).
- **Standalone `float32_kv_prefix` profile: VERIFIED.** On all `32` `REWARD_CASES`, `backbone_dtype="float32", reuse_prompt_cache=True` produces bit-identical score digests (`2b72aafc915a49effbf4337dd4cc73c22842522dce19c01de70573714be1526c`, `0.0` raw and lead diff vs `float32_nocache`, `0` flips, `score_bits_identical=True`) with `1.38x` lower 32-case runtime (`11.0605s` vs `15.2812s`, `7.2674 GB` peak MLX, `8.5109 GB` peak footprint).
- **MS-6 W8 Skywork + NAX W8A8 MPP + selective `float32_kv_prefix`: KILL.** Both `w8_qmm_kv_prefix` and `w8_mpp_kv_prefix` fail lead-movement bounds (`<= 0.15`), real RB2 E2E speedup (`>= 1.20x`), runtime peak RAM reduction (`>= 35%` on MPP KV-prefix & physical footprint), and RB2 68%-coverage selective accuracy parity. No `reward_quant.py` production module was created.

## MS-5b ABBA and fixed-broadcast probe

| Suite | `n` | `K` | Unmodified seq / batch (s) | Unmodified speedup (diff) | Fixed-broadcast seq / batch (s) | Fixed-broadcast speedup (max lead diff) |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| `auto` `rb2_k4_fwd` | 16 | 4 | 8.6615 / 8.4218 | `1.0285x` (`0.0`) | 8.1382 / 9.3229 | `0.8729x` (`0.1826`) |
| `auto` `rb2_k4_rev` | 16 | 4 | 8.2737 / 8.2859 | `0.9985x` (`0.0`) | - | - |
| `auto` `skewed_k2_fwd` / `rev` | 12 | 2 | 5.3009 / 5.3029 (5.2976 / 5.3008) | `0.9996x` / `0.9994x` (`0.0`) | - | - |
| `auto` `skewed_k4_fwd` / `rev` | 12 | 4 | 6.1736 / 6.1563 (6.1955 / 6.1849) | `1.0028x` / `1.0017x` (`0.0`) | 6.3265 / 12.7202 | `0.4974x` (`0.1504`) |
| `auto` `skewed_k8_fwd` / `rev` | 8 | 8 | 5.2679 / 5.2896 (5.3008 / 5.2802) | `0.9959x` / `1.0039x` (`0.0`) | 5.4006 / 16.2010 | `0.3334x` (`0.1504`) |
| `float32` `rb2_k4_fwd` | 16 | 4 | - | - | 14.3321 / 15.8539 | `0.9040x` (`0.0071`) |
| `float32` `skewed_k4_fwd` | 12 | 4 | - | - | 10.7470 / 21.1687 | `0.5077x` (`0.0072`) |

## MS-6 scorecard (`group_size=64, bits=8`, FP32 `score.weight`, `mpp_min_m=32`)

`w8_mpp_kv_prefix` packed `84` MLP linear weights (`66,060,288` bytes, `0` budget skips) and ran `12,852` W8A8 calls on `parity_32`, `48,552` on `more_parity_128`, and `398,580` on `rb2_unseen` (`1.8283 GB` safetensors on disk vs `3.4571 GB` BF16).

| Metric (gate requirement) | `auto_nocache` (BF16) | `float32_kv_prefix` | `w8_qmm_kv_prefix` | `w8_mpp_kv_prefix` |
| --- | ---: | ---: | ---: | ---: |
| `parity_32` max lead vs `float32_kv_prefix` (`<= 0.15`) | 0.1434 (0 flips) | 0.0 (0 flips) | **0.3164** (0 flips) | **0.5109** (0 flips) |
| `REWARD_CASES` max lead vs `float32_kv_prefix` (`<= 0.15`) | - | 0.0 (0 flips) | **0.3400** (0 flips) | **0.3252** (0 flips) |
| `more_parity_128` max lead vs `float32_kv_prefix` (`<= 0.15`) | 0.1758 (5 flips) | 0.0 (0 flips) | **0.4973** (10 flips) | **0.7243** (15 flips) |
| `rb2_unseen` (`n=1,102`) max lead (winner flips) | 0.3531 (9 flips) | 0.0 (0 flips) | 0.6108 (15 flips) | 1.1426 (18 flips) |
| `parity_32` ABBA mean wall (speedup vs `auto_nocache`) | 14.8735s / 14.8783s | 26.0912s (single) | 13.1642s (**1.1302x**) | 12.3731s (1.2021x raw) |
| `rb2_unseen` wall (standalone spd / E2E w/ tie / shipped rescore) | 496.4080s (`1.000x`) | 903.4662s (`0.549x`) | 450.0418s (**1.103x** / 1.028x / 1.016x) | 421.2463s (**1.178x** / 1.118x / 1.066x) |
| Active weights / Peak MLX `parity_32` / `rb2` (cut vs BF16) | 3.2048 / 3.6813 / 3.7635 GB | 6.4096 / 7.5900 / 7.7059 GB | 1.7027 / 2.3932 / 2.4330 GB (`34.99%` / `35.35%`) | 1.7027 / 2.4593 / 2.5121 GB (**33.19%** / **33.25%**) |
| Peak footprint `parity_32` / `rb2` (cut vs BF16 `>= 35%`) | 4.6658 / 4.7840 GB | 8.7930 / 8.9360 GB | 3.2713 / 3.3420 GB (**29.89%** / **30.14%**) | 3.3277 / 3.3885 GB (**28.68%** / **29.17%**) |
| RB2 hard-pick acc (`n=1,102`) | 80.13% (883/1102) | 79.95% (881/1102) | 79.85% (880/1102) | 79.85% (880/1102) |
| RB2 shipped 68%-cov selective acc w/ FP32 rescore | 92.92% (696/749) | - | **92.82%** (698/752) | **92.84%** (700/754) |

In `parity_32` ablations, leaving `embed_tokens` in BF16 increased `w8_qmm_kv_prefix` lead drift to `0.3783` (`2.6648 GB` peak MLX), and reducing quantization group size to `32` (`embed_tokens` BF16) still left `0.2704` lead drift (`2.7468 GB` peak MLX). `w8_qmm_nocache` (`0.6011` 128-item lead diff, `1.0790x` speedup, `31.49%` footprint cut) and `w8_mpp_nocache` (`0.7243` 128-item lead diff, `1.1728x` speedup, `30.92%` footprint cut) likewise fail.

Note on RB2 rescore rates: on `w8_mpp_kv_prefix`, `28/1,102` (`2.54%`) fell within `lead <= 0.15` and `54/1,102` (`4.90%`) fell within `+/-0.15` of the shipped cutoff `1.7238`. Whenever a fallback rescore loads `float32_kv_prefix`, MLX and physical peaks rise to `7.7059 GB` and `8.9360 GB` (or `903.47s` per 1,102 items amortized). BF16 `auto` remains strictly better on both parity and 68%-coverage selective accuracy while keeping peak MLX memory at `3.7635 GB` (`4.7840 GB` footprint).
