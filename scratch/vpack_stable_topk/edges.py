"""Check the lower and upper ends of the small-batch dispatch range."""

import json
import tempfile
from pathlib import Path

import numpy as np
from scratch.vpack_small_metal import probe as p
from integrated import integrated, prior

p.STOCK = prior
p.direct = integrated
root = Path.home() / ".cache/fast-silicon"
q = np.load(root / "msmarco_cohere_v3_100k_dev1k_v1/queries.npy")[256:384]
docs = np.load(root / "vc72_msmarco_cohere_1m/corpus.npy", mmap_mode="r")
result = {}
for n in (65536, 131072):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "width.vpack"
        pin = p.write_vpack(
            path,
            docs[:n],
            [[j + 1] for j in range(n)],
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        with p.Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            for b in range(8, 16):
                mats = []

                def capture(mx, scores, k, *, out_dtype, **kwargs):
                    assert kwargs["grouped9_pq4d_1024"]
                    mats.append(scores)
                    return p.STOCK(mx, scores, k, out_dtype=out_dtype)

                p.vp._select_topk_indices_2d_metal = capture
                calls = [
                    lambda start=j: p.query(h, q[start : start + b], 10, -1)
                    for j in range(0, len(q) - b + 1, b)
                ]
                for f in calls:
                    f()
                assert len(mats) == len(calls)
                iso = p.measure(
                    [
                        lambda s=s: p.vp._select_topk_indices_2d_metal(
                            p.mx, s, 128, out_dtype=p.mx.uint32, grouped9_pq4d_1024=True
                        )
                        for s in mats
                    ],
                    len(calls) * b,
                    True,
                )
                mats.clear()
                end = p.measure(calls, len(calls) * b)
                result[f"{n}-{b}"] = dict(end=end, selector=iso)
                print(n, b, iso["gain"], end["gain"], end["wins"], flush=True)
Path("result.json").write_text(json.dumps(result))
