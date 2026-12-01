# Retrieval-First Groundedness Cascade Evaluation (MS-4)

- **Ticket:** `fs-jo40`
- **Verdict:** **KILL** (research branch `t1/ms4-grounding` discarded; no production module landed)
- **Hardware:** Apple M4 Pro (48 GB, macOS build `25G5057c`, MLX `0.32.4`)
- **Models:** Certified M4 Pro GenRM (`mlx-community/Qwen3.5-4B-OptiQ-4bit`, `4d4b423e71999777417dd587f429c9ad06e15dc0`, `m4pro_genrm_profile.json`) + `fast_embeddinggemma2_512d_mrl_int8(gpu)`
- **Target / Kill Bar:** Paired E2E speedup `>= 2.0x` (kill `< 1.5x`), selective accuracy delta `>= -0.5 pp`, `0` un-escalated false `no` flips, all stress controls pass.

## Paired `A-B-B-A` Results on Long RAGTruth (`> 1,024` Tokens, `n=240`)

Using 46 unique long contexts split cleanly into `36` development items and `240` held-out evaluation items (`artifacts/lab-20261201/ms4-grounding/results.json`):

| Arm | N | Coverage | Selective Acc | AUROC | Macro-F1 | Mean Tokens | Paired Wall (s) | Peak MLX (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-Doc GenRM (`A`) | 240 | `0.720833` | `0.867052` (`150/173`) | `0.879053` | `0.810762` | `1636.08` | `576.0957` | `4.436` |
| Retrieved Cascade (`B`) | 240 | `0.720833` | `0.867052` (`150/173`) | `0.873941` | `0.810762` | `2664.44` | `952.5254` | `4.436` |

- **Paired E2E speedup:** **`0.6048x`** (`576.0957s` vs `952.5254s`, strictly slower than full-doc baseline; missed `< 1.5x` kill floor).
- **Selective accuracy delta:** `0.0 pp`.
- **Un-escalated false `no` flips vs full-doc / gold:** `0`.
- **Stress suite (`appendix_child_table`, `owned_vs_context_separation`, `absence_claim`, `override_clause`):** `4 / 4` passed.
- **Peak memory footprint:** `4.408 GB` phys (`5.681 GB` lifetime max, `2.785 GB` RSS).

## Root Cause of Kill

Multi-sentence RAGTruth summaries do not achieve confident Stage-1 `yes` verdicts often enough to amortize full-context fallback:

- **Stage-1 accept rate:** only `7 / 240` (`2.9%`) resolved on retrieved passages alone.
- **Stage-2 escalation rate:** `233 / 240` (`97.08%`) escalated to full-context GenRM (`stage1_non_yes:no`: `185`, `stage1_non_yes:uncertain`: `39`, `absence_claim`: `9`), increasing mean tokens processed per item from `1,636.08` to `2,664.44`.
- With shared-passage verification already accelerated `7.45x` warm (`2.40x` E2E) by `MS-5a` (`GenRM PrefixTree`), two-stage claim-retrieved cascading adds negative net speedup and is permanently rejected.
