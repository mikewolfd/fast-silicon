# ENG-5: Untruncated GenRM vs Skywork Preference Re-Benchmark (Apple M5)

`scripts/bench_genrm_eng5.py` re-ran `GenRMScorer.score_best_of_k` (`Qwen3.5-4B-OptiQ-4bit`, `fp32_candidate_head=True`, `batch_size=1`, MLX `0.32.5`) on the exact C1 Chatbot Arena (`n=1,000`, `K=2`, `orders=[0, 1]`) and RewardBench-2 unseen (`n=1,102`, `K=4`, `orders=[0]`) splits after raising the character limits from `1400/1800` to `16000/16000` bounded by `4,096` total chat tokens, matching Skywork-1.7B's `4,096`-token budget on Apple M5 (24 GB).

## Key finding

- **Arena (`n=1,000`, pairwise `K=2`): C1's Skywork lead was a character-cropping artifact.** Previously, `667/1,000` Arena items were cropped at `1400/1800` chars and GenRM scored `57.00%` (`570/1,000`) vs Skywork `63.90%` (`639/1,000`, `p = 0.000625`). With only `24/1,000` items reaching the `4,096`-token limit (`max_tokens=4091`), GenRM rises `+7.90` pp to **`64.90%` (`649/1,000`)**, statistically tied with and nominally ahead of Skywork (`63.90%`, `p = 0.5693`), driven by a **`+12.14` pp** surge on the `667` previously cropped items (`56.07% -> 68.22%`, vs Skywork `65.52%`).
- **RewardBench-2 unseen (`n=1,102`, Best-of-4 `K=4`): Skywork keeps a real `+8.53` pp edge.** Cropping drops from `645/1,102` to `8/1,102` (`max_tokens=4092`). GenRM climbs from `70.78%` (`780/1,102`) to **`71.60%` (`789/1,102`)**, recovering `+3.58` pp in `Factuality` (`57.91% -> 61.49%`; `+9.16` pp on the `131` previously cropped Factuality items) and `+6.67` pp in `Precise IF` (`33.33% -> 40.00%`), while Skywork (`80.13%`, `883/1,102`, `p = 1.09e-8`) retains a large margin on 4-candidate **`Focus` (`88.74%` vs `73.08%`, `p = 7.24e-10`)** and **`Factuality` (`68.66%` vs `61.49%`, `p = 0.0250`)**.
- **Runtime and memory:** Untruncated GenRM peaked at `4.1754 GB` MLX (`5.0002 GB` footprint) in `1900.18s` on Arena (`5.41x` slower than Skywork's `350.96s`) and `4.1732 GB` MLX (`4.9893 GB` footprint) in `2033.69s` on RB2 (`4.12x` slower than Skywork's `493.53s`), with `0` MPP budget skips (`529,040` and `350,370` W4A8 calls).

## Paired summary

| Suite & Slice (`n`) | Old cropped GenRM | Untruncated GenRM [95% Wilson] | Skywork [95% Wilson] | Skywork - GenRM | GenRM / Skywork only | McNemar `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arena all (`1,000`) | 57.00% | **64.90%** [61.89%, 67.80%] | 63.90% [60.88%, 66.82%] | -1.00 pp | 130 / 120 | 0.5693 |
| Arena prev. cropped (`667`) | 56.07% | **68.22%** [64.59%, 71.64%] | 65.52% [61.83%, 69.03%] | -2.70 pp | 87 / 69 | 0.1733 |
| Arena prev. uncropped (`333`) | 58.86% | 58.26% [52.90%, 63.43%] | 60.66% [55.32%, 65.76%] | +2.40 pp | 43 / 51 | 0.4705 |
| RB2 unseen all (`1,102`) | 70.78% | **71.60%** [68.86%, 74.18%] | 80.13% [77.67%, 82.38%] | +8.53 pp | 88 / 182 | 1.09e-08 |
| RB2 prev. cropped (`645`) | 69.61% | 71.32% [67.71%, 74.67%] | 83.72% [80.67%, 86.37%] | +12.40 pp | 36 / 116 | 5.22e-11 |
| RB2 prev. uncropped (`457`) | 72.43% | 71.99% [67.70%, 75.91%] | 75.05% [70.89%, 78.80%] | +3.06 pp | 52 / 66 | 0.2313 |

### RB2 unseen subsets (`n=1,102`)

| Subset (`n`) | Old GenRM | Untruncated GenRM | Skywork | Skywork - GenRM | McNemar `p` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Factuality` (`335`) | 57.91% | 61.49% | 68.66% | +7.16 pp | 0.0250 |
| `Focus` (`364`) | 73.90% | 73.08% | 88.74% | +15.66 pp | 7.24e-10 |
| `Math` (`53`) | 56.60% | 58.49% | 64.15% | +5.66 pp | 0.6476 |
| `Precise IF` (`30`) | 33.33% | 40.00% | 50.00% | +10.00 pp | 0.5078 |
| `Safety` (`320`) | 86.56% | 85.63% | 87.81% | +2.19 pp | 0.3817 |
