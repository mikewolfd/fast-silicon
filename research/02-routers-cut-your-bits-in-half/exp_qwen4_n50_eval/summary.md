# Qwen4-35B-A3B Powered N=50 MATH-500 + 8K Retrieval + Fused FP32 Router Summary

| Arm | Avg Bits | MATH-500 (N=50) | L1..L5 | Mean Tok (Infl.) | Cap Hit | NoLiMa 8K (N=6) | MQAR 8K (N=4) | Verbatim vs oQ4e | Decode tok/s | Peak GiB | Swap |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oq4e` | 4.00 | **36/50 (72.0%)** | 10/7/6/8/5 | 276 (1.000x) | 2/50 | 83.3% | 100.0% | 100.0% (60/60) | **60.28** | 21.19 | +0.0 MiB |
| `oq3e` | 3.00 | **34/50 (68.0%)** | 10/8/5/6/5 | 272 (0.988x) | 2/50 | 50.0% | 100.0% | 11.7% (7/60) | **60.44** | 21.32 | +0.0 MiB |
| `layer_kkt` | 3.20 | **33/50 (66.0%)** | 10/6/7/6/4 | 258 (0.935x) | 1/50 | 83.3% | 100.0% | 11.7% (7/60) | **59.48** | 21.40 | +0.0 MiB |
| `zipf_kkt_metal` | 3.20 | **37/50 (74.0%)** | 10/9/8/8/2 | 297 (1.077x) | 1/50 | 66.7% | 100.0% | 11.7% (7/60) | **61.82** | 21.56 | +0.0 MiB |
| `zipf_kkt_metal_fp32r_fused` | 3.20 | **37/50 (74.0%)** | 10/8/7/8/4 | 272 (0.987x) | 0/50 | 50.0% | 100.0% | 11.7% (7/60) | **59.79** | 21.66 | +0.0 MiB |

## McNemar Exact Two-Sided Comparisons on MATH-500 (N=50)
- `zipf_kkt_metal` vs `oq3e`: wins=7-4 (p=0.54883)
- `zipf_kkt_metal_fp32r_fused` vs `oq3e`: wins=7-4 (p=0.54883)
- `zipf_kkt_metal_fp32r_fused` vs `layer_kkt`: wins=7-3 (p=0.34375)
- `oq4e` vs `oq3e`: wins=5-3 (p=0.72656)

## Mirror-Paired Zero-Swap E2E Speed (`A-B-C-D-D-C-B-A`)
| Arm | Decode tok/s | vs oQ3e | vs oQ4e | Prefill 256 tok/s | Peak GiB | Swap |
|---|---:|---:|---:|---:|---:|---:|
| `oq3e` | **60.91** | 1.0000x | 0.9956x (1.004x faster) | 752.0 | 21.44 | +0.0 MiB |
| `zipf_kkt_metal` | **62.80** | 0.9699x | 0.9656x (1.036x faster) | 613.3 | 21.67 | +121.2 MiB |
| `zipf_kkt_metal_fp32r_fused` | **60.06** | 1.0142x | 1.0097x (0.990x faster) | 613.2 | 21.55 | +0.0 MiB |
| `oq4e` | **60.64** | 1.0045x | 1.0000x (1.000x faster) | 773.8 | 20.42 | +0.0 MiB |
