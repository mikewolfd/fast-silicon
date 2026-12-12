"""Check selected document identities, including ties split by the rerank cutoff."""

import numpy as np
import pytest
from fast_shared import vpack_compressed as vp
from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack

pytestmark = pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")


def test_metal_shortlist_matches_scalar_membership():
    import mlx.core as mx

    rng = np.random.default_rng(8)
    # An unaligned width also exercises the scalar tail of the Metal scan.
    scores = np.zeros((16, 8195), dtype=np.float32)
    for row, tied in zip(scores, (2, 31, 32, 33, 1023, 1024, 1025, 2000)):
        order = rng.permutation(row.size)
        row[order[:127]] = 2
        row[order[127 : 127 + tied]] = 1
    scores[8, ::2] = -0.0
    scores[9, ::3] = np.nan
    scores[10, :127] = np.inf
    scores[10, 127:] = -np.inf
    # Mixed scores inside one histogram bin, with a tie at the exact cutoff.
    scores[11] = 1 + rng.integers(0, 4, size=8195) * 1e-5
    scores[12, :512] = 1 + rng.integers(0, 3, size=512) * 1e-5
    scores[13:] = rng.normal(size=scores[13:].shape)

    expected = np.sort(np.argsort(scores, axis=1, kind="stable")[:, -128:])
    for _ in range(3):
        ids = vp._select_topk_indices_2d_metal(
            mx, mx.array(scores), 128, out_dtype=mx.uint32
        )
        np.testing.assert_array_equal(np.sort(np.array(ids)), expected)


def test_duplicate_passages_keep_public_ids_across_batch_sizes(tmp_path):
    rng = np.random.default_rng(72)
    docs = rng.normal(size=(8192, 128)).astype(np.float32)
    docs[:2000] = docs[0]
    path = tmp_path / "ties.vpack"
    pin = write_vpack(
        path,
        docs,
        [[i // 2 + 1] for i in range(len(docs))],
        rid_layout="explicit",
        mode="pq4d_c16",
        rerank_precision="grouped9",
        use_metal=False,
    )
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=pin, use_metal=True, rerank_top_r=128
    ) as index:
        expected = index.search_rids(docs[0], top_k=10, min_cosine=-1)
        assert len(dict(expected)) == 10
        for width in (15, 16, 16, 16):
            rows = index.search_rids_batch(docs[:width], top_k=10, min_cosine=-1)
            assert rows == [expected] * width
        invalid = docs[:16].copy()
        invalid[0] = 0
        invalid[3] = np.nan
        rows = index.search_rids_batch(invalid, top_k=10, min_cosine=-1)
        assert rows == [[] if i in (0, 3) else expected for i in range(16)]
