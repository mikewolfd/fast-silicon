# Retained small-scorer roles and Laya ANE exactness

The decision benchmark defaults to the groundedness judge, the Laya Neural Engine label chooser, and the optional Skywork preference scorer. The Laya label route retains the eight-label retrieval shortlist. Its benchmark evaluates labels and out-of-scope routing. The public scorer names and APIs remain available.

| Explicit benchmark mode | What it measures |
| --- | --- |
| `laya-ane` | Label routing and the existing label shortlist. Laya ANE is also the exactness reference. |
| `kev-0.8b` | Experimental warm throughput for multiple typed questions over one shared document. |
| `laya-hetero` | Batch throughput with work shared between the Neural Engine and GPU. |
| `laya-kev-cascade`, `laya-kev-4b-cascade` | Experimental cascade evaluation. The first tier uses the fixed Neural Engine path. |

The throughput modes make no decision-quality measurement. Historical mixed-mode evidence found 35/1,550 score vectors changed between two fresh processes, with 0/1,250 changes in the evaluated decisions. Work assignment can depend on timing. The exactness check below uses only the Neural Engine.

The before/after check uses the cached Laya-Typed-421M Core ML bundle revision `1d06a72b5337033e8708eb778c59e5c203af6b50` and the same native library in fresh processes on base M5, MLX 0.32.5, macOS build `26B131`. Both arms use identical 32-item waves. Each smoke uses eight items per head, including a long input. The raw score vectors, decisions, token lengths, and truncation flags are paired by item ID.

| Matched set | Changed score vectors or decisions | One-sided 95% upper bound | Ordered ID SHA-256 |
| --- | ---: | ---: | --- |
| RAGTruth tier-1 | 0/600 | 0.50% | `352e0bb45b9a9b794a829463d2dae41f4d0946f9e086593adcdc5266c70ba3de` |
| CLINC150 tier-1, first-stage domain head | 0/550 | 0.54% | `27ba3df6bad919ef5d980186aed97629d6c826fee28ecef15f46c793b072e982` |
| RewardBench-2 tier-1 candidate scores | 0/400 | 0.75% | `b638fb446ce3ad2355869dbf3fc7745da36351b4ffde215bebe5f11e3248332b` |

The bounds use independent item sampling within each row. The before and after runs match for all 1,550 score vectors, head decisions, and token lengths. The inputs included 477 truncated RAGTruth cases and 247 truncated preference candidates in both arms. The separate retained shortlist route got 418/550 in the routing control. [Routing measurement](decision-routing-d2-20261130.md)

The M5 lock was held for 268.893 seconds, including the first 85.450-second smoke timeout and the subsequent 33.852-second isolated CLINC smoke. Its stack sampled the native compiled-bucket load. Both full runs passed with the same scoring path and cases after accounting for cold startup. Sampled peak physical footprint was 0.949–0.956 GB in the two full arms. No weights or data were downloaded.

The exact M5 CPU comparison preserved all 750 shared outcomes and added three passing role tests. The four known failures retained their exact test names. The routing, throughput and cascade wiring assertions failed on the earlier code. The new throughput pathways were checked through CPU stubs. This receipt gives no new throughput estimate for them.
