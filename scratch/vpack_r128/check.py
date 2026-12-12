"""Compare a process-local PQ4D R128 shortcut with the published vpack scanner."""

import hashlib
import json
import os
import resource
import sys
import tempfile
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from fast_shared import cpu_kernels as ck
from fast_shared import vpack_compressed as vp
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
from scripts.bench_lib.vpack_peers import measure_latency_and_qps, run_paired_abba

ROOT = Path.home() / ".cache/fast-silicon"
SCAN = vp.pq4d_c16_topk_dense_fastscan


def select(direct, widths=None):
    def dispatch(q, *args, **kw):
        assert kw["k"] == 128 and kw.get("polish_extra", 48) == 48
        if widths is not None:
            widths.append(len(q))
        return SCAN(q, *args, **kw, polish_extra=0 if direct else 48)

    vp.pq4d_c16_topk_dense_fastscan = dispatch


def lookup(handle, q, width, k=10, floor=-1.0, times=None):
    result = []
    for j in range(0, len(q), width):
        t = perf_counter_ns()
        if width == 1:
            rows = [handle.search_rids(q[j], top_k=k, min_cosine=floor)]
        else:
            rows = handle.search_rids_batch(q[j : j + width], top_k=k, min_cosine=floor)
        if times is not None:
            times.append((perf_counter_ns() - t) / 1000)
        result.extend(rows)
    return result


def quality(h, queries, truth, width):
    rows = []
    for direct in (False, True):
        calls = []
        select(direct, calls)
        rows.append(lookup(h, queries, width))
        assert calls == [
            min(width, len(queries) - j) for j in range(0, len(queries), width)
        ]
    assert all(len(x) == 10 for arm in rows for x in arm)
    counts = [
        [len(set(dict(x)) & set(t)) for x, t in zip(arm, truth, strict=True)]
        for arm in rows
    ]
    changed = [i for i, (x, y) in enumerate(zip(*rows)) if x != y]
    lost = [i for i, (x, y) in enumerate(zip(*counts)) if x > y]
    cut = [[[pair for pair in x if pair[1] >= 0.55] for x in arm] for arm in rows]
    return dict(
        queries=len(queries),
        hits=list(map(sum, counts)),
        changed=changed,
        lost=lost,
        floor_changes=sum(x != y for x, y in zip(*cut)),
        empty=[arm.count([]) for arm in cut],
        digest=[hashlib.sha256(repr(arm).encode()).hexdigest() for arm in rows],
        examples=[(i, truth[i].tolist(), rows[0][i], rows[1][i]) for i in changed[:10]],
    )


def timing(h, q, width, quality_data):
    samples = [[], []]
    calls = [[], []]
    for arm in (0, 1):
        select(arm)
        lookup(h, q, width)
    for arm in [0, 1, 1, 0, 1, 0, 0, 1] * 2:
        select(arm)
        t = perf_counter_ns()
        lookup(h, q, width, times=calls[arm])
        samples[arm].append((perf_counter_ns() - t) / 1000 / len(q))
    gains = [a / b for a, b in zip(*samples)]
    tails = [np.percentile(xs, [50, 99]).tolist() for xs in calls]

    def timed(arm):
        select(arm)
        return measure_latency_and_qps(
            partial(lookup, h, q, width), len(q), warmup=0, repeats=1
        )

    stock, direct = [n / (10 * quality_data["queries"]) for n in quality_data["hits"]]
    standard = run_paired_abba(
        "direct",
        partial(timed, 1),
        "stock",
        partial(timed, 0),
        reps=4,
        arm_a_recall=direct,
        arm_b_recall=stock,
        recall_tol=0,
    )
    return dict(
        us=samples,
        median_us=list(map(median, samples)),
        gain=median(gains),
        wins=sum(g > 1 for g in gains),
        call_p50_p99_us=tails,
        calls=len(calls[0]),
        p99_ratio=tails[1][1] / tails[0][1],
        standard=standard,
    )


def independent():
    """Separate, nonoverlapping MS MARCO passages as documents and similarity queries."""
    source = np.load(ROOT / "vc72_msmarco_cohere_1m" / "corpus.npy", mmap_mode="r")
    assert source.shape == (1000000, 1024)
    docs = source[400000:500000]
    q = source[700000:701000].copy()
    return docs, q, exact_top10(docs, q)


def exact_top10(docs, q):
    q64 = q.astype(np.float64)
    q64 /= np.linalg.norm(q64, axis=1, keepdims=True)
    best = np.empty((len(q), 0))
    ids = np.empty((len(q), 0), dtype=int)
    for j in range(0, len(docs), 4096):
        block = docs[j : j + 4096].astype(np.float64)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        scores = np.concatenate([best, q64 @ block.T], axis=1)
        new_ids = np.broadcast_to(
            np.arange(j + 1, j + 1 + len(block)), (len(q), len(block))
        )
        row_ids = np.concatenate([ids, new_ids], axis=1)
        order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        best = np.take_along_axis(scores, order, axis=1)
        ids = np.take_along_axis(row_ids, order, axis=1)
    return ids


def trace(h, queries, truth):
    """Replay the held-out miss and inspect both stages without changing their inputs."""
    query = queries[154]
    target = int(truth[154, 9])
    assert target == 88397
    ranks = {}

    def inspect(q, *args, **kw):
        for label, k, extra in (
            ("integer128", 128, 0),
            ("integer176", 176, 0),
            ("polished128", 128, 48),
        ):
            ids, _ = SCAN(q, *args, **dict(kw, k=k, polish_extra=extra))
            where = np.flatnonzero(ids[0] + 1 == target)
            ranks[label] = int(where[0] + 1) if where.size else None
        return SCAN(q, *args, **kw)

    vp.pq4d_c16_topk_dense_fastscan = inspect
    row = h.search_rids(query, top_k=10, min_cosine=-1)
    assert row[-1][0] == target and ranks["integer128"] is None and ranks["polished128"]
    floor = 0.376
    out = {}
    sample = np.random.default_rng(6167).choice(len(queries), 64, replace=False)
    negative = np.random.default_rng(615).standard_normal((16, 1024)).astype(np.float32)
    invalid = np.stack(
        [
            np.zeros_like(query),
            query,
            np.full_like(query, np.nan),
            np.full_like(query, np.inf),
        ]
    )
    for arm in ("stock", "direct"):
        select(arm == "direct")
        sample_rows = lookup(h, queries[sample], 1)
        neg = lookup(h, negative, 16, floor=0.55)
        mix = lookup(h, invalid, 16)
        assert mix[0] == mix[2] == mix[3] == []
        out[arm] = dict(
            cutoff_count=len(h.search_rids(query, top_k=10, min_cosine=floor)),
            sample=[
                (int(i), [rid for rid, _ in x], truth[i].tolist())
                for i, x in zip(sample, sample_rows)
            ],
            negative_nonempty=sum(bool(x) for x in neg),
            invalid_empty=3,
        )
    return dict(target=target, ranks=ranks, cutoff=floor, arms=out)


def query_slices(queries):
    """Check real queries against ten separate indexes, with exact scoring on disagreements."""
    result = []
    for i in range(10):
        docs = np.load(ROOT / "vc72_msmarco_cohere_1m" / "corpus.npy", mmap_mode="r")[
            i * 100000 : (i + 1) * 100000
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slice.vpack"
            pin = write_vpack(
                path,
                docs,
                [[j + 1] for j in range(len(docs))],
                rid_layout="explicit",
                mode="pq4d_c16",
                rerank_precision="grouped9",
                use_metal=False,
            )
            with CompactRetrievalSemanticIndex.from_vpack(
                path, trusted_sidecar_digest=pin, use_metal=False, rerank_top_r=128
            ) as h:
                select(False)
                a = lookup(h, queries, 16)
                select(True)
                b = lookup(h, queries, 16)
                changed = [
                    j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
                ]
                misses = []
                if changed:
                    truth = exact_top10(docs, queries[changed])
                    for j, t in zip(changed, truth, strict=True):
                        hits = [len(set(dict(rows[j])) & set(t)) for rows in (a, b)]
                        floor = [
                            [p for p in rows[j] if p[1] >= 0.55] for rows in (a, b)
                        ]
                        misses.append(
                            dict(
                                query=j, hits=hits, cutoff_changed=floor[0] != floor[1]
                            )
                        )
                result.append(dict(index=i, queries=len(queries), differences=misses))
                print(i, misses, flush=True)
    return result


def main(mode):
    assert os.environ["OMP_NUM_THREADS"] == "4"
    backend, lib = ck.get_cpu_retrieval_lib()
    assert backend == "neon" and lib is not None
    root = ROOT / "msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")
    truth = np.load(root / "gt_ids.npy")[:, :10] + 1
    assert docs.shape == (100000, 1024) and queries.shape == (1000, 1024)
    if mode in ("replica", "trace"):
        docs, queries, truth = independent()
    data = dict(mode=mode, backend=backend)
    if mode == "slices":
        data["slices"] = query_slices(queries)
        Path("result.json").write_text(json.dumps(data) + "\n")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.vpack"
        pin = write_vpack(
            path,
            docs,
            [[i + 1] for i in range(len(docs))],
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        data["bytes"] = sum(
            f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file()
        )
        with CompactRetrievalSemanticIndex.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=False, rerank_top_r=128
        ) as h:
            assert (
                h.compressed_index.packed_refinement.native_kernel("portable_cpp")
                is not None
            )
            if mode == "trace":
                data["trace"] = trace(h, queries, truth)
            for width in () if mode == "trace" else (1, 16):
                if mode in ("stock", "direct"):
                    select(mode == "direct")
                    out = lookup(h, queries, width)
                    data[width] = hashlib.sha256(repr(out).encode()).hexdigest()
                    continue
                quality_data = quality(h, queries, truth, width)
                data[width] = dict(quality=quality_data)
                if mode == "paired":
                    data[width]["timing"] = timing(
                        h, queries[:512], width, quality_data
                    )
                print(
                    width,
                    quality_data["hits"],
                    len(quality_data["changed"]),
                    flush=True,
                )
            data["rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path("result.json").write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
