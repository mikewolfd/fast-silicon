"""Check whether rank-128 disagreement affects values, IDs, or public results."""

import json
import tempfile
from pathlib import Path

from probe import (
    Index,
    STOCK,
    WIDTHS,
    direct,
    exact,
    mx,
    np,
    query,
    selector,
    vp,
    write_vpack,
)


def audit(b):
    data = np.ones((b, 100000), np.float32)
    data[1, ::2] = -0.0
    data[1, 1::2] = 0.0
    data[2] = np.linspace(1.0, 1.001, 100000, dtype=np.float32)
    data[3, :127] = np.inf
    data[3, 127:] = -np.inf
    data[4, :17] = np.nan
    data[5, :127] = 2.0
    data[6, :2048] = 65536.0 + np.arange(2048)
    data[7] = data[2, ::-1]
    matrix = mx.array(data)
    arrays = [
        np.sort(np.array(selector(fn, matrix)), axis=1)
        for fn in (STOCK, direct, direct)
    ]
    selected = [
        np.sort(np.take_along_axis(data, ids, axis=1), axis=-1) for ids in arrays
    ]
    return [
        dict(
            missing=len(set(a) - set(b)),
            repeat_missing=len(set(b) - set(c)),
            same_values=np.array_equal(x, y, equal_nan=True),
            stock=a[:4].tolist(),
            hist=b[:4].tolist(),
        )
        for a, b, c, x, y in zip(*arrays, *selected[:2], strict=True)
    ]


def main():
    assert mx.metal.is_available()
    target = Path("result.json")
    data = json.loads(target.read_text()) if target.exists() else {}
    data["ties"] = {b: audit(b) for b in WIDTHS}
    print("ties", data["ties"][8], flush=True)
    target.write_text(json.dumps(data))
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = np.load(root / "corpus.npy", mmap_mode="r")
    # 2000 copies of one real passage, plus 98000 other real passages.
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
        res = {}
        with Index.from_vpack(
            p, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            for b in WIDTHS:
                q = repeated[:b]
                outputs = []
                for fn in (STOCK, direct):
                    vp._select_topk_indices_2d_metal = fn
                    outputs.append(exact(query(h, q, 10, -1)))
                res[b] = dict(
                    changed=sum(a != z for a, z in zip(*outputs, strict=True)),
                    stock=outputs[0][0],
                    hist=outputs[1][0],
                )
    vp._select_topk_indices_2d_metal = STOCK
    data["duplicate_passages"] = res
    target.write_text(json.dumps(data))
    print("duplicate passages", res[8], flush=True)


if __name__ == "__main__":
    main()
