# True-BF16 Google Gemma-4-E2B & AWQ/GPTQ Orthogonality Summary

## 1. True-BF16 Google Gemma-4-E2B (35L, 262K vocab, Double-Wide L15..34)
- Forward parity vs `FastGemma4Model`: max_abs=`1.995625`, cos=`0.99993455`, top1=`0.98828`
- Forking-Token O(V) Hutchinson KKT: `6.192s`, grad parity=`0.00e+00`
- Spearman(Hutch KKT, GT 3b KL): raw=`+0.9513`, density=`+0.9583`
- Spearman(Weight Kurtosis, GT 3b KL): raw=`+0.6333`, density=`+0.7922`
- Peak OS RAM: `31.36 GiB`, swap delta: `+0.0 MiB`

### Theorem 1(1) Chord Bound from True BF16 (`Gemma-4-E2B`)
| Bits | Exact KL | $w_{\max}$ | Sharp Bound | Sharp/Exact | Fable/Exact |
|---:|---:|---:|---:|---:|---:|
| 2b | 1.21886 | 38.54 | 78.84100 | 64.68x | 1.89e+17x |
| 3b | 0.28813 | 25.13 | 4.98841 | 17.31x | 1.18e+11x |
| 4b | 0.07675 | 11.55 | 0.39909 | 5.20x | 1.02e+05x |
| 5b | 0.01818 | 6.58 | 0.05280 | 2.90x | 6.96e+02x |
| 6b | 0.00690 | 3.67 | 0.00853 | 1.24x | 2.56e+01x |

### Gemma-4-E2B (True BF16): RTN vs AWQ vs GPTQ (`3.2545 bpw` = 14/55 MLP units)
| Quantizer | Uniform 3b KL | Blind Bound 3.255b KL | Kurtosis 3.255b KL | Fork-KKT 3.255b KL | Oracle 3.255b KL | Uniform 4b KL | KKT vs U3 | KKT vs Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RTN** | 0.64660 | 0.56883 | 0.44244 | **0.37712** | 0.35524 | 0.14782 | **1.71x** | **1.51x** |
| **AWQ** | 0.45659 | 0.44303 | 0.29710 | **0.27309** | 0.27660 | 0.13021 | **1.67x** | **1.62x** |
| **GPTQ** | 0.44651 | 0.35054 | 0.28866 | **0.24099** | 0.23578 | 0.07522 | **1.85x** | **1.45x** |

## 2. Qwen3.5-4B Orthogonality: RTN vs AWQ vs GPTQ (`3.2500 bpw` = 8/32 layers)
- Peak OS RAM: `16.95 GiB`, swap delta: `+0.0 MiB`

| Quantizer | Uniform 3b KL | Blind Bound 3.25b KL | Kurtosis 3.25b KL | Fork-KKT 3.25b KL | KKT vs U3 | KKT vs Bound |
|---|---:|---:|---:|---:|---:|---:|
| **RTN** | 0.17381 | 0.14466 | 0.10358 | **0.12095** | **1.44x** | **1.20x** |
| **AWQ** | 0.13354 | 0.09762 | 0.09099 | **0.09199** | **1.45x** | **1.06x** |
| **GPTQ** | 0.07925 | 0.06147 | 0.05815 | **0.04804** | **1.65x** | **1.28x** |
