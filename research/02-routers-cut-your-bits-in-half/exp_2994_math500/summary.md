# Blocker #2 (`fs-2994`) Summary: Real `Qwen3.5-4B` Full-Length `MATH-500` CoT Evaluation (`N = 50`, `max_tokens = 2048`)

- **Checkpoint:** `/Users/mikewolfd/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3` (`Qwen3.5-4B-MLX-4bit`, 32 layers: 24 GDN + 8 FullAttn)
- **Dataset Split:** `N = 50` strictly held-out balanced `MATH-500` problems (`10` per level `L1..L5`, `0` overlap with the 16-item Hutchinson calibration set)
- **Prompt / Decoding:** Official Qwen3.5 non-thinking step-by-step CoT template (`enable_thinking=False`, greedy decoding, `max_tokens = 2048`, `B_slots = 16`, FP32 GDN state, zero silent loop-aborts). Pilot confirmed `enable_thinking=True` hits the 2048-token cap on 80% of 4-bit reference problems (`eos=2/10`), whereas step-by-step CoT achieves `10/10` EOS and `10/10` pass@1 with 705 mean tokens.
- **Calibrator Receipt:** `[0, 1, 2, 3, 4, 5, 6, 7]` (top-8 from standalone `hutchinson_kkt_calibrator.py`, wall `12.276s`, `grad_parity_err = 0.0`)

## Main Policy Comparison Table (`N = 50`, `max_tokens = 2048`)

| Quantization Policy | Avg MLP Bits | 4-bit Layers | Pass@1 | Mean / Med Tokens | Inflation Ratio (Mean / Paired Med) | Cap-Hit Rate (`2048`) | EOS Rate | First-Div at `H >= 0.3` | Median `H` Ratio (Div / Agree) | Median Margin Ratio (Agree / Div) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4-bit Reference | `4.00` | `all 32` | **84.0% (42/50)** | `825.7 / 594` | `1.000x / 1.000x` | `12.0%` (6) | `88.0%` | `—` | `—` | `—` |
| Uniform 3-bit | `3.00` | `none` | **74.0% (37/50)** | `971.4 / 784` | `1.1765x / 1.0847x` | `20.0%` (10) | `80.0%` | `88.0% (44/50)` | `2235.44x (0.626 vs 0.000)` | `8.18x (11.25 vs 1.38)` |
| Blind Symmetric Boundary 3.25b | `3.25` | `[0, 1, 2, 3, 28, 29, 30, 31]` | **74.0% (37/50)** | `969.7 / 638` | `1.1744x / 1.0222x` | `22.0%` (11) | `78.0%` | `88.0% (44/50)` | `1872.39x (0.657 vs 0.000)` | `8.09x (11.12 vs 1.38)` |
| **Forking-Token Hutchinson KKT 3.25b** | `3.25` | `[0, 1, 2, 3, 4, 5, 6, 7]` | **84.0% (42/50)** | `947.2 / 684` | `1.1472x / 1.0586x` | `16.0%` (8) | `84.0%` | `86.0% (43/50)` | `1621.22x (0.657 vs 0.000)` | `10.88x (10.88 vs 1.00)` |

## Per-Difficulty Breakdown (`L1..L5`, `10` Problems per Level)

| Policy | L1 Pass@1 (Mean Tok) | L2 Pass@1 (Mean Tok) | L3 Pass@1 (Mean Tok) | L4 Pass@1 (Mean Tok) | L5 Pass@1 (Mean Tok) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 4-bit Reference | 10/10 (422) | 9/10 (676) | 8/10 (796) | 9/10 (1010) | 6/10 (1224) |
| Uniform 3-bit | 10/10 (601) | 7/10 (744) | 8/10 (955) | 7/10 (1183) | 5/10 (1373) |
| Blind Symmetric Boundary 3.25b | 10/10 (576) | 8/10 (751) | 7/10 (851) | 7/10 (1236) | 5/10 (1434) |
| **Forking-Token Hutchinson KKT 3.25b** | 10/10 (516) | 9/10 (765) | 8/10 (1013) | 8/10 (1221) | 7/10 (1221) |

## Hardware & Runtime Telemetry

- **Total Wall Time:** `953.08s` (GPU lock wait: `0.0s`)
- **Peak Memory:** `phys_footprint_peak = 8.36 GiB`, `mlx_peak = 7.88 GiB`
