# Stable Metal shortlists for vpack

The Metal shortlist now selects the same document IDs as scalar partitioning when scores tie across the cutoff. The faster selector also runs on 8–15 unfiltered queries for PQ4D with grouped9 refinement, 1,024 dimensions, 128 candidates and 65,536–131,072 documents. The limits cover the measured range. Other batch policies and the single-query fallback stay unchanged. The CPU path is unchanged.

## Standard peer benchmark

The [public lookup driver](standard.py) uses the repository's `vpack_peers.run_paired_abba`, `measure_latency_and_qps` and `recall_at_k`. It checks which selector ran and compares ordered resource IDs and exact scores before timing. Each of five rounds runs stable, previous, previous, stable. Each width uses as many complete batches as fit in the 1,000-query set. Both paths reached 99.81% recall@10 at every width, rounded to two decimals. All five rounds favored the repair at widths 8–15. Batch 16 serves as the existing histogram control.

| Queries per batch | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [M5](m5-standard.json) | 1.60× | 1.62× | 1.65× | 1.68× | 1.72× | 1.78× | 1.83× | 1.87× | 1.00× |
| [M4 Pro](m4pro-standard.json) | 1.38× | 1.34× | 1.46× | 1.46× | 1.45× | 1.48× | 1.49× | 1.51× | 0.99× |

## Public search on 100K passages

The [integrated comparison](integrated.py) uses the same open pack for each pair. It compares the previous selection policy with the integrated one and checks actual kernel dispatch. Times cover search from the query embedding to ten distinct ranked resource IDs. The two times in each cell are median microseconds per query. Speedup is the median of eight paired ratios. The batch-16 control already used the histogram selector, so its change targets correctness.

| Batch | M5 µs/query | M5 speedup | M4 Pro µs/query | M4 Pro speedup |
|---|---:|---:|---:|---:|
| 8 | 219.2 → 138.4 | 1.59× | 233.2 → 188.8 | 1.30× |
| 9 | 214.6 → 133.4 | 1.62× | 175.7 → 122.2 | 1.46× |
| 10 | 215.5 → 130.8 | 1.64× | 171.1 → 119.6 | 1.43× |
| 11 | 215.0 → 126.6 | 1.70× | 170.7 → 118.4 | 1.47× |
| 12 | 211.2 → 123.0 | 1.71× | 168.1 → 116.4 | 1.44× |
| 13 | 213.0 → 119.8 | 1.78× | 159.1 → 111.7 | 1.42× |
| 14 | 216.8 → 118.9 | 1.82× | 160.1 → 111.0 | 1.47× |
| 15 | 219.9 → 118.2 | 1.86× | 161.3 → 104.8 | 1.52× |
| 16 | 116.5 → 116.4 | 1.00× | 101.6 → 107.9 | 0.93× |

The short M4 Pro batch-16 control lost about 7% in paired throughput. A longer repeat using 512 queries measured 106.4 → 106.2 µs/query on [M4 Pro](m4pro-repeat.json) and 117.1 → 117.2 on [M5](m5-repeat.json). The batch-16 change fixes correctness. We make no throughput claim for that width.

[Integrated M5](m5-integrated.json) · [Integrated M4 Pro](m4pro-integrated.json)

## Why IDs changed

The original selector could return the correct scores and still choose different documents. At the cutoff it sometimes preferred lower row numbers or took whichever GPU threads finished first. Once it discarded a document, sorting the final results could never restore it. The fix keeps the higher indices at equal scores, matching the tail of a stable ascending sort. For an oversized boundary bin, a single SIMD group scans backward to fill only the tied slots. The other threads can still emit strictly higher scores in parallel. Vpack requests this behavior at compile time. The shared kernel defaults remain unchanged for other consumers.

The [original public control](../vpack_small_metal/control.py) put 2,000 copies of one passage at the start of a real 100K index, with adjacent pairs sharing a resource ID. Twelve calls at batch 16 returned four different top-ten lists per Mac. Of 176 rows after the first call, 49 changed on [M5](../vpack_small_metal/m5-control.json) and 87 on [M4 Pro](../vpack_small_metal/m4pro-control.json). A [second M5 run](oracle.json) reproduced the error on 63 rows. The repair produced zero changes on either machine. All 384 rows at widths 1, 15 and 16 per Mac matched scalar IDs and score bits.

The shortlist check covered six widths from 2,048 to 250,000 columns and five depths from 1 to 1,025. It included signed zeros, NaNs, infinities, tiny differences in the same histogram bin, unaligned tails and tie groups just below, at and above 1,024. Both [regression tests](../../packages/fast-shared/tests/test_vpack_stable_topk.py) failed against the original implementation on M5 and passed on both Macs after integration.

## Qualification runs

All timing used four CPU threads, fast-worker bench with headroom, paired ABBA and BAAB twice, the same Cohere MS MARCO embeddings, and the native Metal path. The M4 Pro shared the machine with unrelated CPU tests. These measurements describe open-index throughput. They exclude embedding generation, queueing and waiting to assemble a batch.

| Paired experiment at 8–15 queries | M5 | M4 Pro |
|---|---:|---:|
| 65,536 passages, top ten | 1.52–1.61× | 1.33–1.43× |
| 100,000 passages, top ten and top 40 with a 0.55 cutoff | 1.59–1.86× | 1.36–1.58× |
| 100,000 passages, held-out queries | 1.59–1.86× | 1.37–1.52× |
| 131,072 passages, top ten | 1.67–1.91× | 1.41–1.58× |

All eligible widths won eight of eight pairs and passed exact result checks. At 100K the smallest reduction in 99th percentile call time was 14.94% in the initial full-batch comparison. In the integrated run, M4 Pro batch 8 dropped from 2,955 to 2,899 µs per call, a 1.87% reduction. Mixed tails also improved. Separate runs returned identical result digests, unchanged 142,405,572-byte packs and slightly lower resident memory. Peak Metal allocation fell from 178,504,060 to 158,685,536 bytes per Mac. The largest qualification job peaked at 3,306.3 MiB, within 78% of each 8, 16, 24, 36 and 48 GB budget by footprint alone. Both kernel variants compiled with zero spilled bytes and 8,256 bytes of threadgroup memory on each Mac.

| Raw evidence | M5 | M4 Pro |
|---|---|---|
| Scratch comparison, full batches and tails | [M5](m5.json) | [M4 Pro](m4pro.json) |
| Lower and upper size checks | [M5](m5-edges.json) | [M4 Pro](m4pro-edges.json) |
| Separate memory measurements | [Prior](m5-before.json) · [Stable](m5-after.json) | [Prior](m4pro-before.json) · [Stable](m4pro-after.json) |
| Compiled kernel audits | [M5](m5-spill.json) | [M4 Pro](m4pro-spill.json) |

## Verification and reproduction

The focused suite passed 32 tests per Mac. A separate CPU-only run passed 68 tests with four skips. The broader run had one failure on both Macs. The unrelated QT4 prefill test expected zero difference and observed 3.5763e-7. Repeating it against an archive of unchanged parent c8d65d7e gave the same failure on both machines. No tolerance was changed. The repository guard and leak check passed.

From the project root, use `sh scratch/vpack_stable_topk/submit.sh M5 integrated`, or pass `"M4 Pro"` as the first argument. The worker needs the cached 100K fixture. Pass `standard` for the five-round peer benchmark. The second argument can also be `oracle`, `before`, `after` or `edges` (requires the 1M fixture). Use `audit.sh` for the CPU compiler audit. Extract portable results with `python3 scratch/vpack_stable_topk/collect.py JOB_ID LABEL`. These scripts use the integrated kernel. The original qualification runs used the same kernel in scratch before integration.
