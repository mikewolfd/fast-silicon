"""Repeated public calls on a boundary tie using only unmodified stock dispatch."""

import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from fast_shared.refspec_bridge import (
    CompactRetrievalSemanticIndex as Index,
    write_vpack,
)


def audit(h, vecs, b, ref):
    runs = []
    for _ in range(12):
        if b == 1:
            batch = [h.search_rids(vecs[0], top_k=10, min_cosine=-1)]
        else:
            batch = h.search_rids_batch(vecs[:b], top_k=10, min_cosine=-1)
        assert all(len(row) == len(dict(row)) == 10 for row in batch)
        runs.append(batch)
    ids = [[[int(i) for i, _ in row] for row in batch] for batch in runs]
    scores = [[[float(s).hex() for _, s in row] for row in batch] for batch in runs]
    sample = next((batch[0] for batch in ids[1:] if batch[0] != ids[0][0]), None)
    return dict(
        n=b * len(runs),
        different_vs_scalar=sum(row != ref["ids"] for batch in ids for row in batch),
        same_scores=all(row == ref["scores"] for batch in scores for row in batch),
        repeat_drift=sum(
            row != ids[0][i] for batch in ids[1:] for i, row in enumerate(batch)
        ),
        unique=len({tuple(row) for batch in ids for row in batch}),
        first=ids[0][0],
        later=sample,
        ids=ids,
    )


def main():
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    repeated = docs.copy()
    repeated[:2000] = docs[0]
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "same.vpack"
        ids = [[i // 2 + 1] for i in range(len(repeated))]
        pin = write_vpack(
            p,
            repeated,
            ids,
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        with Index.from_vpack(
            p, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            base = h.search_rids(repeated[0], top_k=10, min_cosine=-1)
            ref = dict(
                ids=[int(i) for i, _ in base], scores=[float(s).hex() for _, s in base]
            )
            checks = {b: audit(h, repeated, b, ref) for b in (1, 15, 16)}
            for b, m in checks.items():
                print(b, {k: v for k, v in m.items() if k != "ids"})
            Path("result.json").write_text(json.dumps(dict(ref=ref, checks=checks)))


if __name__ == "__main__":
    from probe import STOCK, vp

    vp._select_topk_indices_2d_metal = STOCK
    main()
