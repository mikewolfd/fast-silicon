"""Exercise the public RefSpec batch interface on open and mapped indexes."""

import numpy as np
import pytest

from fast_shared.refspec_bridge import CompactRetrievalSemanticIndex, write_vpack
from fast_shared.vpack_compressed import metal_available


@pytest.mark.parametrize("precision", ["grouped9", "packed10", "fp16", None])
@pytest.mark.parametrize("metal", [False, True])
def test_batch_dense_matches_scalar(tmp_path, monkeypatch, precision, metal):
    if metal and not metal_available():
        pytest.skip("Requires Metal")
    rng = np.random.default_rng(418)
    docs = rng.standard_normal((160, 128), dtype=np.float32)
    docs[-1] = 0
    path = tmp_path / "dense.vpack"
    digest = write_vpack(
        path,
        docs,
        mode="pq4d_c16",
        rid_layout="identity",
        pq_iters=2,
        rerank_precision=precision,
        include_rerank_fp16=precision is not None,
        use_metal=False,
    )
    queries = docs[:70:2].copy()
    queries[0] = 0
    queries[1] = np.nan
    queries[2] = np.inf
    queries[3] = 1e-15
    queries[16:32] = 0
    queries[-1] = queries[5]
    with CompactRetrievalSemanticIndex.from_vpack(
        path,
        trusted_sidecar_digest=digest,
        rerank_top_r=32,
        use_metal=metal,
    ) as index:
        expected = [index.search_rids(q, top_k=10, min_cosine=-1) for q in queries]
        assert all(not hits for hits in expected[:4])
        assert expected[5][0][0] == 10
        calls = []
        original = index.compressed_index.search_dense

        def record(block, **kwargs):
            calls.append(len(block) if block.ndim == 2 else 1)
            return original(block, **kwargs)

        monkeypatch.setattr(index.compressed_index, "search_dense", record)
        assert index.search_rids_batch(queries, top_k=10, min_cosine=-1) == expected
        assert calls == ([12, 3] if precision else [1] * 15)
        assert index.search_rids_batch(queries[:0]) == []
        assert index.search_rids_batch([]) == []
        assert index.search_rids_batch(queries, top_k=0) == [[] for _ in queries]
        assert index.search_rids_batch([queries[5]]) == [index.search_rids(queries[5])]
        for bad in (queries[0], queries[:, :-1], queries[:, None], queries[:0, :2]):
            with pytest.raises(ValueError, match="query_vectors"):
                index.search_rids_batch(bad)
        assert index.search_rids_batch(queries[::-1]) == [
            index.search_rids(q) for q in queries[::-1]
        ]
    with pytest.raises(ValueError, match="closed"):
        index.search_rids_batch([])


@pytest.mark.parametrize(
    "mode", ["pq4d_c16", "gw1b_fwht", "flat_f16", "binary_i8", "ivf_i8"]
)
def test_batch_mapping_and_fallback(tmp_path, mode):
    docs = np.random.default_rng(1).standard_normal((48, 128), dtype=np.float32)
    path = tmp_path / "explicit.vpack"
    ids = [[101, 201], [201], [9]] + [[i + 300] for i in range(45)]
    write_vpack(path, docs, ids, mode=mode, use_metal=False)
    with CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as index:
        queries = docs[:17]
        for k, cutoff in [(2, 0.55), (64, -1), (5, index.search_rids(docs[0])[0][1])]:
            kwargs = dict(top_k=k, min_cosine=cutoff, nprobe=3)
            expected = [index.search_rids(q, **kwargs) for q in queries]
            assert index.search_rids_batch(queries.tolist(), **kwargs) == expected
            assert [rid for rid, _ in expected[0][:2]] == [101, 201]


def test_batch_multivector_and_empty(tmp_path):
    docs = np.random.default_rng(2).standard_normal((16, 128), dtype=np.float32)
    for offsets in ([0, 4, 4, 8, 16], [0]):
        path = tmp_path / "ragged.vpack"
        write_vpack(
            path,
            docs[: offsets[-1]],
            mode="pq4d_c16",
            doc_offsets=offsets,
            rid_layout="identity",
            use_metal=False,
        )
        with CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as index:
            assert index.search_rids_batch(docs) == [index.search_rids(q) for q in docs]


@pytest.mark.parametrize("mode", ["pq4d_c16", "flat_f16", "binary_i8", "ivf_i8"])
def test_resource_filters_before_selection_and_after_alias_expansion(tmp_path, mode):
    docs = np.random.default_rng(9).standard_normal((48, 128), dtype=np.float32)
    path = tmp_path / "filtered.vpack"
    mapping = [[3, 21], [3], [17, 25]] + [[i + 100] for i in range(45)]
    write_vpack(path, docs, mapping, mode=mode, use_metal=False)
    with CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as index:
        assert index.recommended_min_cosine is None
        mask = bytearray(145)
        mask[17] = 1
        for allowed in ([17, 17], {17}, bytes(mask), mask, memoryview(mask)):
            options = dict(top_k=1, min_cosine=-1, allowed_rids=allowed, rerank_top_r=2)
            results = index.search_rids_batch(docs[:3], **options)
            assert results == [index.search_rids(q, **options) for q in docs[:3]]
            assert [[i for i, _ in row] for row in results] == [[17]] * 3
        assert index.search_rids(docs[0], allowed_rids=set()) == []
        assert index.search_rids_batch(docs[:2], allowed_rids=[999]) == [[], []]
        with pytest.raises(TypeError, match="integer"):
            index.search_rids(docs[0], allowed_rids=[3.5])
        with pytest.raises(ValueError, match="byte mask"):
            index.search_rids(docs[0], allowed_rids=b"\x02")


@pytest.mark.parametrize("ragged", [True, False])
def test_identity_filter_and_depth(tmp_path, monkeypatch, ragged):
    docs = np.random.default_rng(10).standard_normal((48, 128), dtype=np.float32)
    path = tmp_path / "identity.vpack"
    write_vpack(
        path,
        docs,
        mode="pq4d_c16",
        rerank_precision="grouped9",
        rid_layout="identity",
        doc_offsets=np.arange(0, 49, 2) if ragged else None,
        use_metal=False,
    )
    with CompactRetrievalSemanticIndex.from_vpack(path, use_metal=False) as index:
        method = "search_maxsim" if ragged else "search_dense"
        original = getattr(index.compressed_index, method)
        depths = []

        def record(q, **kw):
            depths.append(kw["rerank_top_r"])
            return original(q, **kw)

        monkeypatch.setattr(index.compressed_index, method, record)
        for allowed in ([2, 4, 99], b"\x00\x00\x01\x00\x01"):
            result = index.search_rids_batch(
                docs[:3], allowed_rids=allowed, min_cosine=-1, rerank_top_r=7
            )
            assert all({i for i, _ in row} == {2, 4} for row in result)
        assert set(depths) == {7}


@pytest.mark.parametrize("mode,multi", [("flat_f16", False), ("pq4d_c16", False), ("pq4d_c16", True)])
def test_distinct_resources_survive_aliases_gaps_and_filters(tmp_path, mode, multi):
    docs = np.eye(128, dtype=np.float32)[:32].copy()
    # The first six rows contribute one eligible ID. The last alias is forbidden.
    mapping = [[17], [], [17], [17], [17], [17], [18, 777], [19]] + [[20]] * 24
    path = tmp_path / "shared.vpack"
    pin = write_vpack(
        path, docs, mapping, mode=mode, use_metal=False,
        doc_offsets=list(range(33)) if multi else None,
    )
    q = np.zeros(128, dtype=np.float32)
    q[:8] = np.arange(8, 0, -1)
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=pin, use_metal=False, rerank_top_r=32,
    ) as index:
        queries = np.stack([q, docs[6], np.zeros_like(q), q])
        for allowed, want in [(None, [17, 18, 777, 19]), ({17, 18, 19}, [17, 18, 19])]:
            opts = dict(top_k=4, min_cosine=0.01, allowed_rids=allowed)
            batch = index.search_rids_batch(queries, **opts)
            assert batch == [index.search_rids(v, **opts) for v in queries]
            assert [rid for rid, _ in batch[0]] == want
            assert batch[2] == []
            assert [rid for rid, _ in index.search_rids(q, **(opts | {"min_cosine": 0.3}))] == [17]
        if multi:
            assert [rid for rid, _ in index.search_maxsim_rids(q, top_k=4)] == [17, 18, 777, 19]
            filtered = index.search_maxsim_rids(q, top_k=4, allow_ids=[0, 1, 2, 3, 4, 5, 7])
            assert [rid for rid, _ in filtered] == [17, 19]


@pytest.mark.parametrize("precision", ["grouped9", "packed10", "fp16"])
def test_filtered_cpu_batch_stays_on_the_scalar_ranking(tmp_path, monkeypatch, precision):
    docs = np.random.default_rng(491).standard_normal((8448, 128), dtype=np.float32)
    ids = [[i + 1] for i in range(len(docs))]
    # A permitted and a forbidden alias share the best vector. A missing
    # mapping balances the extra slot, so counting slots alone is unsafe.
    ids[0] = [2, 1]
    ids[1] = []
    path = tmp_path / "mask.vpack"
    pin = write_vpack(
        path, docs, ids, mode="pq4d_c16", rerank_precision=precision, pq_iters=2, use_metal=False,
    )
    q = docs[:20].copy()
    q[1] = 0
    q[5] = np.nan
    q[-1] = q[0]
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=pin, use_metal=False, rerank_top_r=64,
    ) as index:
        calls = []
        original = index.compressed_index.search_dense

        def record(block, **kwargs):
            calls.append(1 if block.ndim == 1 else len(block))
            return original(block, **kwargs)

        monkeypatch.setattr(index.compressed_index, "search_dense", record)
        for count in (4224, 128, 32):
            mask = bytes([0, 1]) * count
            opts = dict(allowed_rids=mask, top_k=10, min_cosine=-1)
            expected = [index.search_rids(v, **opts) for v in q]
            assert expected[0][0][0] == 1
            assert all(mask[rid] for row in expected for rid, _ in row)
            calls.clear()
            assert index.search_rids_batch(q, **opts) == expected
            shared = count == 4224 or (count == 32 and precision != "fp16")
            assert calls == ([14, 4] if shared else [1] * 18)
            opts["min_cosine"] = expected[0][-1][1]
            assert index.search_rids_batch(q, **opts) == [index.search_rids(v, **opts) for v in q]


def test_duplicate_pages_reuse_refined_candidates_without_changing_depth(tmp_path, monkeypatch):
    docs = np.eye(128, dtype=np.float32)
    path = tmp_path / "duplicates.vpack"
    pin = write_vpack(
        path, docs, [[i // 8] for i in range(128)], mode="pq4d_c16",
        rerank_precision="grouped9", use_metal=False, pq_iters=2,
    )
    q = np.arange(128, 0, -1, dtype=np.float32)
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=pin, rerank_top_r=128, use_metal=False,
    ) as index:
        calls = []
        original = index.compressed_index.search_dense

        def record(block, **kwargs):
            calls.append(kwargs["rerank_top_r"])
            return original(block, **kwargs)

        monkeypatch.setattr(index.compressed_index, "search_dense", record)
        result = index.search_rids_batch([q, q], top_k=10, min_cosine=-1)
        assert calls == [128]
        assert [rid for rid, _ in result[0]] == list(range(10))
        assert result[0] == result[1] == index.search_rids(q, top_k=10, min_cosine=-1)
        assert calls == [128, 128]
        calls.clear()
        index.search_rids(q, top_k=10, min_cosine=-1, rerank_top_r=32)
        assert calls[:2] == [32, 40]


@pytest.mark.parametrize("layout", ["identity", "ordered", "duplicate", "gap", "permuted"])
def test_direct_resources_limit_document_page_only_for_proven_unique_ids(tmp_path, monkeypatch, layout):
    docs = np.eye(128, dtype=np.float32)
    ids = [[3 * i + 7] for i in range(128)]
    if layout == "identity":
        ids = None
    elif layout == "duplicate":
        ids[1] = ids[0]
    elif layout == "gap":
        ids[0] += ids[1]
        ids[1] = []
    elif layout == "permuted":
        ids[0], ids[1] = ids[1], ids[0]
    path = tmp_path / "direct.vpack"
    digest = write_vpack(
        path, docs, ids, rid_layout="identity" if ids is None else "explicit",
        mode="pq4d_c16", rerank_precision="grouped9", use_metal=False, pq_iters=2,
    )
    with CompactRetrievalSemanticIndex.from_vpack(
        path, trusted_sidecar_digest=digest, rerank_top_r=128, use_metal=False,
    ) as index:
        widths = []
        original = index.compressed_index.search_dense

        def record(block, **kwargs):
            widths.append(kwargs["k"])
            return original(block, **kwargs)

        monkeypatch.setattr(index.compressed_index, "search_dense", record)
        q = np.arange(128, 0, -1, dtype=np.float32)
        rows = index.search_rids_batch([q, q], top_k=10, min_cosine=-1)
        expected = list(range(128)) if ids is None else list(dict.fromkeys(i for group in ids for i in group))
        assert [i for i, _ in rows[0]] == expected[:10]
        assert rows[0] == rows[1] == index.search_rids(q, top_k=10, min_cosine=-1)
        assert widths == ([10, 10] if layout in ("identity", "ordered") else [80, 80])
        allowed = expected[1:12:2]
        hits = index.search_rids(q, top_k=10, allowed_rids=allowed, min_cosine=-1)
        assert [i for i, _ in hits] == allowed
