"""fs-lq3o. Compare stock selection against forced Hist11 on the same open PQ4D pack."""

import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from fast_shared import topk_metal as hist
from fast_shared import vpack_compressed as vp
from fast_shared.refspec_bridge import (
    CompactRetrievalSemanticIndex as Index,
    write_vpack,
)


# Use the original dispatch even when replaying after the repair.
def prior(mx, scores, k, *, out_dtype, **kwargs):
    if hist.should_use_hist11_topk_metal(*scores.shape, k):
        return hist.hist11_fp16bin_topk_f32_metal(scores, k=k).astype(out_dtype)
    return mx.argpartition(scores, kth=-k, axis=-1)[:, -k:].astype(out_dtype)


STOCK = prior
WIDTHS = range(8, 16)
ORDER = (0, 1, 1, 0, 1, 0, 0, 1) * 2


def direct(mx, scores, k, *, out_dtype, **kwargs):
    if scores.shape[0] in WIDTHS and scores.shape[1] == 100000 and k == 128:
        return hist.hist11_fp16bin_topk_f32_metal(scores, k=k, force_metal=True).astype(
            out_dtype
        )
    return STOCK(mx, scores, k, out_dtype=out_dtype)


def selector(fn, scores):
    return fn(mx, scores, 128, out_dtype=mx.uint32)


def compare(scores):
    ids = [np.sort(np.array(selector(fn, scores)), axis=1) for fn in (STOCK, direct)]
    return [int(128 - len(np.intersect1d(a, b))) for a, b in zip(*ids, strict=True)]


def adversarial(b):
    flat = np.ones((b, 100000), np.float32)
    flat[1, ::2] = -0.0
    flat[1, 1::2] = 0.0
    flat[2] = np.linspace(1.0, 1.001, 100000, dtype=np.float32)
    flat[3, :127] = np.inf
    flat[3, 127:] = -np.inf
    flat[4, :17] = np.nan
    flat[5, :127] = 2.0
    flat[6, :2048] = 65536.0 + np.arange(2048)
    flat[7] = flat[2, ::-1]
    return compare(mx.array(flat))


def timed(calls, arm, isolated):
    vp._select_topk_indices_2d_metal = (STOCK, direct)[arm]
    times = []
    outs = []
    for call in calls:
        t = perf_counter_ns()
        result = call()
        if isolated:
            mx.eval(result)
        times.append((perf_counter_ns() - t) / 1000)
        outs.append(result)
    return times, outs


def exact(rows):
    return [[(int(j), float(sc).hex()) for j, sc in row] for row in rows]


def measure(calls, queries, isolated=False):
    def checked(arm):
        t, outs = timed(calls, arm, isolated)
        if isolated:
            data = [np.sort(np.array(x), axis=1).tobytes() for x in outs]
        else:
            data = [exact(rows) for rows in outs]
        return t, data

    ref = checked(0)[1]
    assert checked(1)[1] == ref
    raw = [[], []]
    for arm in ORDER:
        times, out = checked(arm)
        assert out == ref
        raw[arm].append(times)
    samples = [[sum(group) / queries for group in arm] for arm in raw]
    gains = [a / b for a, b in zip(*samples, strict=True)]
    return dict(
        raw_call_us=raw,
        n=queries,
        us_per_query=list(map(median, samples)),
        call_p50_p99_us=[np.percentile(times, [50, 99]).tolist() for times in raw],
        gain=median(gains),
        wins=sum(g > 1 for g in gains),
    )


def query(handle, q, k, floor):
    if len(q) == 1:
        return [handle.search_rids(q[0], top_k=k, min_cosine=floor)]
    return handle.search_rids_batch(q, top_k=k, min_cosine=floor)


def cell(handle, q, b, k, full, capture=False):
    chunks = [q[i : i + b] for i in range(0, len(q), b) if not full or i + b <= len(q)]
    floor = -1 if k == 10 else 0.55
    calls = [lambda c=c: query(handle, c, k, floor) for c in chunks]
    matrices = []

    def collect(mx, scores, k, *, out_dtype, **kwargs):
        assert k == 128 and scores.shape[1] == 100000 and scores.dtype == mx.float32
        matrices.append(scores)
        return STOCK(mx, scores, k, out_dtype=out_dtype)

    vp._select_topk_indices_2d_metal = collect
    for call in calls:
        call()
    widths = [m.shape[0] for m in matrices]
    assert widths == [len(c) for c in chunks], (widths, b, k)
    misses = [m for s in matrices for m in compare(s) if m]
    n = sum(widths)
    rec = dict(active=widths, mismatched=misses)
    if misses:
        return rec
    if capture:
        sc_calls = [
            lambda m=m: selector(vp._select_topk_indices_2d_metal, m) for m in matrices
        ]
        rec["selector"] = measure(sc_calls, n, True)
    matrices.clear()
    rec["end"] = measure(calls, n)
    print(
        b,
        k,
        full,
        round(rec.get("selector", {}).get("gain", 0), 2),
        round(rec["end"]["gain"], 2),
        rec["end"]["wins"],
        flush=True,
    )
    return rec


def special(handle, q):
    out = {}
    for b in WIDTHS:
        base = q[:b].copy()
        base[1] = base[0]
        vp._select_topk_indices_2d_metal = STOCK
        tie = query(handle, base, 10, -1)[0][-1][1]
        checks = []
        for fn in [STOCK, direct]:
            vp._select_topk_indices_2d_metal = fn
            invalid = np.vstack(
                (base, np.zeros_like(base[:1]), np.full_like(base[:1], np.nan))
            )
            assert handle.search_rids_batch([]) == []
            rows = query(handle, invalid, 40, 0.55)
            assert rows[-2:] == [[], []]
            cut = query(handle, base, 10, tie)
            assert cut[0][-1][1] == tie
            full = query(handle, base, 40, -1)
            assert all(len(dict(row)) == len(row) == 40 for row in full)
            checks.append([exact(cut), exact(rows), exact(full)])
        out[b] = checks[0] == checks[1]
    return out


def main():
    assert hist._is_gpu_metal()
    assert not hist.should_use_hist11_topk_metal(15, 100000, 128)
    assert hist.should_use_hist11_topk_metal(16, 100000, 128)
    result = dict(adversarial_missing={b: adversarial(b) for b in WIDTHS}, cells={})
    print(result, flush=True)
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")
    assert docs.shape == (100000, 1024)
    original = np.random.default_rng(30013).choice(1000, 128, replace=False)
    spare = np.random.default_rng(697).permutation(
        np.setdiff1d(np.arange(1000), original)
    )[512:]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "small.vpack"
        ids = [[i + 1] for i in range(len(docs))]
        pin = write_vpack(
            path,
            docs,
            ids,
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        result["artifact_bytes"] = sum(
            f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file()
        )
        with Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            for name, idx, widths, ks, full in [
                ("primary", original, [1, 2, 4, *WIDTHS, 16], [10, 40], True),
                ("mixed", original, [8, 12, 15], [10, 40], False),
                ("blind", spare[:160], WIDTHS, [10, 40], True),
            ]:
                for b in widths:
                    for k in ks:
                        result["cells"][f"{name}-{b}-{k}"] = cell(
                            h, queries[idx], b, k, full, k == 10 and full
                        )
                Path("result.json").write_text(json.dumps(result))
        ids = [[i // 4 + 1] for i in range(len(docs))]
        path = Path(tmp) / "duplicates.vpack"
        pin = write_vpack(
            path,
            docs,
            ids,
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        with Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            result["duplicates"] = special(h, queries[spare[160:]])
    vp._select_topk_indices_2d_metal = STOCK
    Path("result.json").write_text(json.dumps(result))
    print(result["duplicates"], flush=True)


if __name__ == "__main__":
    main()
