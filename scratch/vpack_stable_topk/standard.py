"""Use the VPack peer harness to compare public lookups on the same grouped9 pack."""

import json
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
from integrated import check_calls, integrated, prior
from scratch.vpack_small_metal import probe
from scripts.bench_lib.vpack_peers import (
    measure_latency_and_qps,
    recall_at_k,
    run_paired_abba,
)


def compare(handle, queries, truth, width):
    count = len(queries) // width * width
    blocks = np.split(queries[:count], count // width)

    def lookup():
        return [
            handle.search_rids_batch(block, top_k=10, min_cosine=-1) for block in blocks
        ]

    def timed(policy):
        probe.vp._select_topk_indices_2d_metal = policy
        return measure_latency_and_qps(lookup, count, warmup=0, repeats=1)

    baseline = None
    recalls = []
    for policy in (prior, integrated):
        probe.vp._select_topk_indices_2d_metal = policy
        rows = [row for group in lookup() for row in group]
        if baseline is not None:
            assert probe.exact(rows) == baseline
        baseline = probe.exact(rows)
        ids = np.array([[key - 1 for key, _ in row] for row in rows])
        recalls.append(recall_at_k(ids, truth[:count]))

    return run_paired_abba(
        "stable",
        partial(timed, integrated),
        "previous",
        partial(timed, prior),
        reps=5,
        arm_a_recall=recalls[1],
        arm_b_recall=recalls[0],
        recall_tol=0,
        meta=dict(queries=count, batch=width, passages=100000, rerank_top_r=128),
    )


def main():
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")
    truth = np.load(root / "gt_ids.npy")
    assert docs.shape == (100000, 1024) and len(queries) == len(truth) == 1000
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.vpack"
        pin = probe.write_vpack(
            path,
            docs,
            [[i + 1] for i in range(len(docs))],
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        with probe.Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as handle:
            result["dispatch"] = check_calls(handle, queries)
            try:
                for width in range(8, 17):
                    cell = compare(handle, queries, truth, width)
                    result[width] = cell
                    print(
                        width,
                        cell["median_speedup_x"],
                        cell["arm_a_recall_at_10"],
                        flush=True,
                    )
            finally:
                probe.vp._select_topk_indices_2d_metal = integrated
    Path("result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
