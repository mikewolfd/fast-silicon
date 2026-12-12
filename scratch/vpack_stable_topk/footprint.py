"""Independent process peak on a fixed 100K workload."""

from pathlib import Path
import hashlib
import resource
import json
import tempfile
from integrated import integrated, prior
from scratch.vpack_small_metal import probe as p


def measure(stable):
    root = Path.home() / ".cache/fast-silicon/msmarco_cohere_v3_100k_dev1k_v1"
    docs = p.np.load(root / "corpus.npy", mmap_mode="r")
    queries = p.np.load(root / "queries.npy")[:128]
    p.vp._select_topk_indices_2d_metal = integrated if stable else prior
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "peak.vpack"
        pin = p.write_vpack(
            path,
            docs,
            [[i + 1] for i in range(len(docs))],
            rid_layout="explicit",
            mode="pq4d_c16",
            rerank_precision="grouped9",
            use_metal=False,
        )
        size = sum(f.stat().st_size for f in Path(tmp).rglob("*") if f.is_file())
        with p.Index.from_vpack(
            path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
        ) as h:
            for b in (1, 4, *range(8, 17)):
                for k, floor in ((10, -1), (40, 0.55)):
                    for start in range(0, 128, b):
                        output = p.query(h, queries[start : start + b], k, floor)
                        digest.update(repr(p.exact(output)).encode())
            data = dict(
                stable=stable,
                index_bytes=size,
                metal_bytes=p.mx.get_peak_memory(),
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                digest=digest.hexdigest(),
            )
    print(data)
    Path("result.json").write_text(json.dumps(data))
