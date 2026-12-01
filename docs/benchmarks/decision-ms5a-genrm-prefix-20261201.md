# GenRMScorer PrefixTree with GDN Snapshots (MS-5a)

- **Ticket:** `fs-nbif`
- **Verdict:** **KEEP**
- **Hardware:** Apple M4 Pro (48 GB, macOS build `25G5057c`, MLX `0.32.4`)
- **Model:** `mlx-community/Qwen3.5-4B-OptiQ-4bit` (`4d4b423e71999777417dd587f429c9ad06e15dc0`, `batch_size=1`, `fp32` GDN state, `bf16` KV cache)

## Key Measurements

Running shared-passage multi-claim verification (2 distinct `>= 2,358`-token passages, 6 claims per passage) and a cold 1-hit burst (`n=16` unique `2,621`-token docs) in paired interleaved `A-B-B-A` order (`artifacts/lab-20261201/ms5a-genrm-prefix/abba_results.json`):

| Arm / Check | Measured | Target / Bar |
| --- | --- | --- |
| Warm shared-passage speedup (`A-B-B-A` median) | **`7.4491x`** (`26.5352s -> 3.5622s`, `2.25` vs `0.30 claims/s`) | `>= 2.0x` |
| End-to-end speedup from empty tree (admit + write + hit) | **`2.4000x`** (`39.5902s -> 16.4956s`) | `>= 1.5x` |
| Write-pass vs warm-hit score difference | **`0.0` prob, `0.0` logit, `0` flips** | `0.0` |
| Warm hit vs uncached `B=1` (`compress_gdn_prefix_int8=False`) | **`0.0` prob, `0.0` logit, `0` flips** | `0.0` |
| Warm hit vs uncached `B=1` (`compress_gdn_prefix_int8=True`) | `0.00753` mean prob (`0.02384` max, `0.2500` max logit), `0` flips | Opt-in compact GDN |
| Cold 1-hit burst RAM held (`prefix_admission_min_hits=2`) | **`0 B`** (`node_count=0`, `snapshot_count=0`) | `0 B` |
| Cold 1-hit burst `A-B-B-A` speed ratio | **`1.0159x`** (`62.3374s -> 61.3632s`, `0.0` score diff) | `>= 0.99x` |

## Design Finding (`256` vs `512` Chunk Alignment)

An initial `256`-token chunk probe (`artifacts/lab-20261201/ms5a-genrm-prefix/abba_results_c256.json`) hit `7.9405x` warm speedup (`2.3167x` E2E) and `0.0` write-vs-warm diff, but diverged `0.2499` max logit (`0` flips) vs uncached `B=1` even with `compress_gdn_prefix_int8=False` because uncached `genrm.py` chunks prefill at `_PREFILL_CHUNK_TOKENS=512`. Aligning `prefix_chunk_tokens=512` and defaulting `compress_gdn_prefix_int8=False` achieved exact `0.0` score parity against uncached `B=1`, while keeping `compress_gdn_prefix_int8=True` opt-in for callers wanting INT8 block-32 GDN snapshot compression.
