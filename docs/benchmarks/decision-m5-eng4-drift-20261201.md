# ENG-4: MLX 0.32.4 vs 0.32.5 Hidden-State Drift in fast-qwen3

`scripts/bisect_qwen3_mlx_drift.py` bisected the cross-version drift between MLX `0.32.4` and `0.32.5` on `Qwen3.5-4B-OptiQ-4bit` (`fp32_candidate_head=True`) across all `32` `JUDGE_CASES`, an 8-case balanced subset (`0, 4, 6, 9, 16, 17, 18, 27`), full-sequence channel-0 prefill taps (`L00..L02`), and isolated Metal primitive micro-benchmarks on the Apple M5 (24 GB, macOS build `26B131`).

## Root causes

1. **Primary (`L00.gdn.y`): upstream `mx.fast.gated_delta_update`.** All Layer 0 operations before GDN recurrence (`embed_tokens`, `L00.in_norm`, `in_qkv`, `in_z`, `in_b`, `in_a`, `conv1d`, `q_norm`, `k_norm`, `gate_g`, `gate_beta`) are bit-identical (`0.0` max abs diff) between MLX `0.32.4` and `0.32.5`. Drift first appears at `L00.gdn.y` (`0.00390625` last token; `0.009765625` full sequence on case 9 and `0.037109375` on case 17; `rec_state` max `0.381558`). On a synthetic `[1, 512, 16/32, 128]` probe against FP32 `gated_delta_update_fallback`, MLX `0.32.5` (`max state diff = 0.00029507`) is `3.66x` closer to FP32 than MLX `0.32.4` (`0.00108048`). Switching to `FAST_QWEN3_USE_GDN_METAL=1` (`gdn_delta_update`) eliminates Layer 0 cross-version drift (`0.0` across every `L00` tap).
2. **Secondary (`L01.gdn.in_a` / `in_b`): upstream `mx.quantized_matmul` on small N.** With Layer 0 exact (`FAST_QWEN3_USE_GDN_METAL=1`), divergence re-enters at Layer 1 (`L01.gdn.in_a` max `1.52588e-05` without MPP, `L01.gdn.in_b` max `0.00390625` with MPP) from small-N `mx.quantized_matmul(bits=4, group_size=64, N=64, K=2560)` (`0.000244141` max diff in isolated micro-test), independent of `MLX_METAL_NO_NAX=1`.
3. **TF32 and MPP:** `MLX_ENABLE_TF32=0` produces bit-identical diffs to default (`mean = 0.208392`, `max = 0.296699`). Disabling W4A8 MPP (`FAST_SILICON_QWEN3_MPP=0`) leaves `L00.gdn.y` unchanged (`0.00390625` last-tok) while reducing downstream amplification; combined with `FAST_QWEN3_USE_GDN_METAL=1` across all 32 cases, FP32-head drift drops from `0.113539` mean / `0.296699` max to `0.040610` mean / `0.152793` max.

## Measurements (MLX 0.32.4 vs 0.32.5)

| Scope & Config | FP32 head mean | FP32 head max | Short max | Long max | BF16 head max | First nonzero tap | First > 1e-4 tap |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| All 32, `default` | 0.113539 | 0.296699 | 0.296699 | 0.286069 | 0.374971 | `L00.gdn.y` (0.003906) | `L00.gdn.y` (0.003906) |
| All 32, `FAST_QWEN3_USE_GDN_METAL=1` | 0.060997 | 0.234180 | 0.234180 | 0.135769 | 0.250004 | `L01.gdn.y` (1.863e-9) | `L01.gdn.rmsnorm_gated` (0.000488) |
| All 32, `FAST_SILICON_QWEN3_MPP=0` + GDN Metal | 0.040610 | 0.152793 | 0.088061 | 0.152793 | 0.249932 | `L01.gdn.rmsnorm_gated` (7.629e-6) | `L02.gdn.rmsnorm_gated` (0.003906) |
| 8-case subset, `default` | 0.208392 | 0.296699 | 0.296699 | 0.286069 | 0.374971 | `L00.gdn.y` (0.003906) | `L00.gdn.y` (0.003906) |
| 8-case subset, `MLX_ENABLE_TF32=0` | 0.208392 | 0.296699 | 0.296699 | 0.286069 | 0.374971 | `L00.gdn.y` (0.003906) | `L00.gdn.y` (0.003906) |
| 8-case subset, `FAST_SILICON_QWEN3_MPP=0` | 0.053435 | 0.119040 | 0.119040 | 0.051902 | 0.125025 | `L00.gdn.y` (0.003906) | `L00.gdn.y` (0.003906) |
| 8-case subset, `MLX_METAL_NO_NAX=1` | 0.052200 | 0.095532 | 0.095532 | 0.060475 | 0.124980 | `L00.gdn.y` (0.003906) | `L00.gdn.y` (0.003906) |
| 8-case subset, `FAST_QWEN3_USE_GDN_METAL=1` | 0.044118 | 0.102010 | 0.102010 | 0.061265 | 0.124998 | `L01.gdn.y` (7.451e-9) | `L01.gdn.rmsnorm_gated` (0.000488) |
| 8-case subset, `MPP=0` + GDN Metal | 0.024918 | 0.074090 | 0.023585 | 0.074090 | 0.124973 | `L01.gdn.rec_state` (2.910e-11) | `L02.gdn.rmsnorm_gated` (0.003906) |
| 8-case subset, `NO_NAX=1` + GDN Metal | 0.026944 | 0.057855 | 0.057855 | 0.053752 | 0.124997 | `L01.gdn.rec_state` (2.910e-11) | `L02.gdn.rmsnorm_gated` (0.003906) |

Same-version `default` vs `FAST_QWEN3_USE_GDN_METAL=1` controls on the 8-case subset still shift final FP32-head scores by `0.115904` mean / `0.278674` max on MLX `0.32.4` and `0.137517` mean / `0.331272` max on MLX `0.32.5` (even though `0.32.5` matches `gdn_delta_update` to `1.526e-5` in `L00.gdn.y`), confirming that `fingerprint.fast_qwen3_use_gdn_metal` must stay pinned.

## Cross-version `noise_band` conclusion

With `fp32_candidate_head=True` on default ops, `fit_noise_band`'s `spread / 2` across MLX `0.32.4` and `0.32.5` drops `2.53x` vs the shipped `0.374951` BF16-head band (`0.148349` with `default`, `0.117090` with `FAST_QWEN3_USE_GDN_METAL=1`, `0.076396` with `MPP=0` + GDN Metal). Cross-version drift cannot be eliminated while MLX `0.32.4` stays in `verified_on`, because MLX `0.32.5` includes a `3.66x` accuracy improvement in `mx.fast.gated_delta_update` plus a 1-ULP shift in small-N `mx.quantized_matmul`. Dropping `0.32.4` from `verified_on` in a single-version `0.32.5` profile with `fp32_candidate_head=True` removes cross-version drift completely (`0.0`).
