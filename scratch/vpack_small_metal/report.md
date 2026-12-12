# fs-lq3o · Original Metal selector experiment

This historical experiment replays the old dispatch policy. See the [subsequent repair](../vpack_stable_topk/report.md) for current behavior.

Selecting the best 128 candidates with Hist11Exact sped up every tested batch of 8–15 queries on ordinary data. **Reject this change for now.** On both Macs, equal scores at the cutoff changed all 92 of 92 public top-ten resource lists across those widths. The stock batch of 16 already has this problem.

## A case that changes the results

[The control](control.py) used the unchanged public Metal API with 2,000 copies of one real passage in a 100,000-row index. Pairs of adjacent passages shared one resource ID. We issued 12 calls per width with identical query vectors.

| Stock path | M5 | M4 Pro |
|---|---:|---:|
| One query, results differing from scalar reference | 0/12 | 0/12 |
| Batch of 15, differing from scalar | 0/180 | 0/180 |
| Batch of 16, differing from scalar | 192/192 | 192/192 |
| Batch of 16, differing from the same slot in the first call | 49/176 | 87/176 |

Both Macs returned four distinct top-ten lists at 16. Single queries and batches of 15 always returned IDs 937–946. At 16 one M5 call began with 65, 67, 69 and a later call began with 1, 3, 5. All scores matched bit for bit. This deliberately extreme example proves a failure can occur. It cannot estimate its frequency.

[Selector replay](ties.py) isolated the cause. When 100,000 scores were identical, stock partitioning and forced Hist11Exact had no IDs in common among the 128 chosen at widths 8–15. In the [overflow branch](../../packages/fast-shared/src/fast_shared/topk_metal.py#L244) the first threads claiming slots decide membership. The [constant-score return](../../packages/fast-shared/src/fast_shared/topk_metal.py#L373) keeps those choices. Sorting afterward cannot recover omitted IDs. Test a deterministic tie rule against stock partition membership before lowering any threshold. Cover ties in both small and overflowing bins.

## Timing diagnostics

Median µs per query for full batches, ranked top ten from a warm index. Ratios use the median of eight paired measurements. The last column repeats the comparison on separate queries.

| Mac | Queries | Stock → forced | Selector alone | Whole call | Independent repeat |
|---|---:|---:|---:|---:|---:|
| M5 | 8 | 219.3 → 138.0 | 3.42× | 1.59× | 1.60× |
| M5 | 12 | 212.6 → 124.1 | 4.87× | 1.71× | 1.72× |
| M5 | 15 | 218.3 → 118.1 | 6.67× | 1.85× | 1.87× |
| M4 Pro | 8 | 183.5 → 129.4 | 2.93× | 1.41× | 1.39× |
| M4 Pro | 12 | 167.7 → 111.4 | 3.42× | 1.51× | 1.48× |
| M4 Pro | 15 | 160.3 → 102.8 | 3.88× | 1.56× | 1.53× |

The end-to-end advantage at 15 persisted with eight full calls and a tail of eight, at 1.83× on M5 and 1.56× on M4 Pro. The same call width and scoring tiles in both arms isolate the selection change. At full width 15 the median and 99th percentile call durations went from 3.28/3.35 to 1.77/1.84 ms on M5 and 2.32/3.15 to 1.53/2.15 ms on M4 Pro. These tail estimates are descriptive, with 64 calls per arm in that cell.

[The probe](probe.py) followed the open-index benchmark on the same Cohere MS MARCO data with 1,024 dimensions, PQ4D, grouped9 and 128 candidates. It recorded actual selector widths for 1, 2, 4 and 8 through 16 without padding. Widths 1, 2, 4 and 16 retained stock dispatch. Mixed runs included the actual tail. The primary pool used 128 queries and the separate pool used 160. Full-batch runs dropped partial tails. No embedding generation or queue time enters the timing.

Each cell used ABBA then BAAB twice. All ordinary shortlists matched as sets. Ranked IDs and score bits matched at top ten and at top 40 with a 0.55 cutoff. Duplicate IDs on ordinary passages, invalid queries, empty batches and exact cutoff tests also passed. For each width 8–15 the forced path won 8/8 pairs across all timed workloads, with lower observed p99. An unchanged M4 Pro control at width 2 and top 40 had an 8% p99 increase. Other CPU checks ran concurrently on that Mac. Treat small timing deltas cautiously.

Both jobs used four threads and headroom, exited successfully with nominal thermal readings and had no swap growth. Each arm shared a 142,405,572-byte artifact. Peak process footprints for the combined jobs were 2,371 MiB on M5 and 2,456 MiB on M4 Pro. Each fits the 78% limit for 8, 16, 24, 36 and 48 decimal GB by footprint alone. The jobs do not establish per-arm peak growth below 2%. With the identity failure, neither a speed nor a memory winner qualifies.

## Reproduce

From the repository root, run `sh scratch/vpack_small_metal/submit.sh M5` or use `"M4 Pro"` as the first argument. Add `control` as the second argument to run only the stock failure check. Each worker needs the local 100K fixture. After a successful run, use `python3 scratch/vpack_small_metal/collect.py JOB_ID LABEL` to extract the portable result and receipt.

[Raw M5 pairs](m5.json) · [Raw M4 Pro pairs](m4pro.json) · [M5 stock repetitions](m5-control.json) · [M4 Pro stock repetitions](m4pro-control.json)
