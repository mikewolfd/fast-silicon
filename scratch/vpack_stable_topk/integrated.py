"""Run the integrated vpack selector vs the previous policy on the same handle."""

from pathlib import Path
import tempfile
import json
import numpy as np
from scratch.vpack_small_metal import probe as p, control
from fast_shared import topk_metal as hist

integrated = p.vp._select_topk_indices_2d_metal


prior = p.STOCK


def check_calls(h, q):
    calls = []
    original = hist.hist11_fp16bin_topk_f32_metal

    def spy(scores, **kwargs):
        calls.append((scores.shape[0], kwargs["stable_ties"], kwargs["force_metal"]))
        return original(scores, **kwargs)

    hist.hist11_fp16bin_topk_f32_metal = spy
    try:
        for b in (1, 4, 7, *range(8, 17)):
            p.query(h, q[:b], 10, -1)
        assert calls == [(b, True, b < 16) for b in range(8, 17)], calls
    finally:
        hist.hist11_fp16bin_topk_f32_metal = original
    return calls


def main(control_only=False):
    control.main()
    target = Path("result.json")
    data = json.loads(target.read_text())
    assert all(
        x["same_scores"] and x["unique"] == 1 and not x["different_vs_scalar"]
        for x in data["checks"].values()
    )
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    queries = np.load(root / "queries.npy")
    q = queries[:512] if control_only else queries[640:768]
    data["pairs"] = {}
    p.STOCK = prior
    p.direct = integrated
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "public.vpack"
        pin = p.write_vpack(
            path,
            docs,
            [[i + 1] for i in range(len(docs))],
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        with p.Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            data["dispatch"] = check_calls(h, q)
            for b in (16,) if control_only else range(8, 17):
                calls = [
                    lambda start=j: p.query(h, q[start : start + b], 10, -1)
                    for j in range(0, len(q) - b + 1, b)
                ]
                result = p.measure(calls, len(calls) * b)
                data["pairs"][b] = result
                print(
                    b,
                    result["gain"],
                    result["wins"],
                    result["us_per_query"],
                    flush=True,
                )
    target.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
