"""Public v3 write/open/search coverage for opt-in dense PQ4D packed refinement."""

import numpy as np
import pytest

from fast_shared import vpack_compressed as vp
from fast_shared._vpack_packed10 import Packed10, unpack_rows


def docs(n):
    rows = np.random.default_rng(814).normal(size=(n, 128)).astype(np.float32)
    if n > 1:
        rows[-1] = 0
    return rows


def test_packed10_reconstruct_uses_each_selected_rows_scale():
    packed = Packed10.encode(docs(7))
    expected = unpack_rows(packed.high, packed.low).astype(np.float32) * packed.scales[:, None]
    for ids in (3, slice(1, 5), np.array([[6, 1], [3, 1]]), np.array([], dtype=np.int32)):
        np.testing.assert_array_equal(packed.reconstruct(ids), expected[ids])


@pytest.mark.parametrize("external", [True, False])
def test_public_roundtrip_append_filter_and_empty(tmp_path, external):
    path = tmp_path / "docs.vpack"
    args = dict(codec="pq4d_c16", use_metal=False, rerank_precision="packed10")
    digest = vp.write_vpack_v3(path, docs(0), rerank_sidecar=external, **args)
    q = docs(4)[:3]
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as handle:
        idx = handle.index
        assert idx.rerank_fp16 is None and idx.rerank_packed10 is not None
        ids, _ = idx.search_dense(q, k=4, use_metal=False)
        assert np.all(ids == -1)
        assert idx.append(docs(36), use_metal=False) == 36
        assert idx.append(docs(0), use_metal=False) == 0
        idx.append(docs(5), use_metal=False)
        digest = vp.write_vpack_v3(path, idx, rerank_sidecar=external)
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as handle:
        idx = handle.index
        p = idx.rerank_packed10
        assert p is not None and len(p.scales) == 41
        assert idx.total_nbytes - idx.nbytes == 41 * (128 + 32 + 2)
        truth = vp.l2_normalize_f32(q) @ (unpack_rows(p.high, p.low).astype(np.float32) * p.scales[:, None]).T
        cand = np.broadcast_to(np.arange(41), truth.shape)
        expected = np.lexsort((cand, -truth), axis=-1)[:, :10]
        ids, scores = idx.search_dense(q, k=10, rerank_top_r=41, use_metal=False, max_threads=4)
        np.testing.assert_equal(ids, expected)
        np.testing.assert_allclose(scores, np.take_along_axis(truth, ids, axis=1), rtol=2e-5, atol=2e-6)
        # Repeated IDs, ties, an empty allowlist, padding, and actual in-scan filtering.
        for allowed in ([2, 1, 2, 7], [], list(range(0, 41, 2))):
            allow = np.unique(allowed).astype(np.int32)
            for depth in (7, 41):
                ids, sc = idx.search_dense(
                    q[0], k=5, rerank_top_r=depth, allow_ids=allowed, use_metal=False, cpu_backend="numpy"
                )
                assert set(ids[ids >= 0]).issubset(allow)
                if depth >= len(allow):
                    best = allow[np.lexsort((allow, -truth[0, allow]))][:5]
                    np.testing.assert_equal(ids[: len(best)], best)
                    np.testing.assert_equal(ids[len(best) :], -1)
                np.testing.assert_allclose(sc[ids >= 0], truth[0, ids[ids >= 0]], rtol=2e-5, atol=3e-6)
        bypass = idx.search_dense(q, use_rerank=False, k=4, use_metal=False)
        idx.rerank_packed10 = None
        native = idx.search_dense(q, k=4, use_metal=False)
        np.testing.assert_equal(bypass, native)


def test_field_rejection_and_identity(tmp_path):
    q = docs(32)
    args = dict(codec="pq4d_c16", use_metal=False, rerank_sidecar=True, rerank_precision="packed10")
    path = tmp_path / "test.vpack"
    digest = vp.write_vpack_v3(path, q, **args)
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        p = tmp_path / h.header["rerankSidecar"]
        with pytest.raises(ValueError, match="override"):
            h.search_dense(q, k=2, use_metal=False, rerank_fp16=q.astype(np.float16))
        with pytest.raises(ValueError, match="dense search"):
            h.search_maxsim(q, k=2, use_metal=False)
        with pytest.raises(ValueError, match="disagrees"):
            vp.write_vpack_v3(tmp_path / "bad.vpack", h.index, rerank_precision="fp16")
    alt = tmp_path / "other.vpack"
    vp.write_vpack_v3(alt, -q, **args)
    with vp.open_vpack_v3(alt) as h:
        other = tmp_path / h.header["rerankSidecar"]
    p.write_bytes(other.read_bytes())
    with pytest.raises(ValueError, match="digest mismatch"):
        vp.open_vpack_v3(path)
    p.unlink()
    with pytest.raises(ValueError, match="Cannot open"):
        vp.open_vpack_v3(path)
    p.symlink_to(other)
    with pytest.raises(ValueError, match="Cannot open"):
        vp.open_vpack_v3(path)
    with vp.open_vpack_v3(path, load_rerank_sidecar=False) as h:
        assert h.index.rerank_packed10 is None
    for bad in ({"codec": "e8_2b"}, {"doc_offsets": [0, 32]}, {"rerank_precision": "int9"}):
        with pytest.raises(ValueError):
            vp.CompressedVPackIndex.build(q, **{**args_without_sidecar(args), **bad})


def args_without_sidecar(args):
    return {k: v for k, v in args.items() if k != "rerank_sidecar"}


def test_packed_bits_and_invalid_inline_payload(tmp_path):
    levels = np.append(np.arange(-511, 512, dtype=np.int16), 0).reshape(1, 1024)
    p = Packed10.encode(levels.astype(np.float32) / 511)
    np.testing.assert_equal(unpack_rows(p.high, p.low), levels)
    path = tmp_path / "inline.vpack"
    vp.write_vpack_v3(path, docs(5), codec="pq4d_c16", use_metal=False, rerank_precision="packed10")
    with vp.open_vpack_v3(path) as h:
        off = h.header["sections"]["rerank_p10"]["offset"]
    with path.open("r+b") as f:
        f.seek(off)
        first = f.read(1)
        f.seek(off)
        f.write(bytes([first[0] ^ 2]))
    with pytest.raises(ValueError, match="digest"):
        vp.open_vpack_v3(path)


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_metal_matches_packed_reference():
    idx = vp.CompressedVPackIndex.from_vectors(
        docs(129), codec="pq4d_c16", rerank_precision="packed10", use_metal=False
    )
    q = docs(17)[:16]
    p = idx.rerank_packed10
    raw = unpack_rows(p.high, p.low).astype(np.float32) * p.scales[:, None]
    ref = vp.l2_normalize_f32(q).astype(np.float16).astype(np.float32) @ raw.T
    for allowed in (None, [1, 2, 3, 4, 5, 6]):
        ids, s = idx.search_dense(q, k=5, rerank_top_r=129, use_metal=True, allow_ids=allowed)
        np.testing.assert_allclose(s, np.take_along_axis(ref, ids, axis=1), atol=3e-6)
        cand = np.arange(129) if allowed is None else np.asarray(allowed)
        order = np.lexsort((np.broadcast_to(cand, (len(q), len(cand))), -ref[:, cand]), axis=1)[:, :5]
        np.testing.assert_equal(ids, cand[order])


@pytest.mark.parametrize("no_compiler", [False, True])
def test_invalid_candidates_and_missing_compiler(monkeypatch, no_compiler):
    from fast_shared import _vpack_packed10 as module

    p = Packed10.encode(vp.l2_normalize_f32(docs(3)))
    q = np.ones((2, 128), np.float32)
    q[1, 0] = np.nan
    ids = np.array([[-1, 1, 7], [0, 2, -1]], np.int32)
    if no_compiler:
        module._cpu_kernel.cache_clear()
        monkeypatch.setattr(module.ck, "_compile_shared_kernel", lambda *args, **kwargs: None)
    try:
        i, s = p.topk(q, ids, k=3, mx=None, backend="portable_cpp")
        np.testing.assert_equal(i, [[1, -1, -1], [-1, -1, -1]])
        np.testing.assert_equal(s[i == -1], np.float32(-1e30))
        np.testing.assert_allclose(s[0, 0], q[0] @ p.reconstruct(1), atol=2e-6)
        with pytest.raises(ValueError, match="matching query"):
            p.cpu_scores(q[:, :64], ids, "auto")
    finally:
        module._cpu_kernel.cache_clear()


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_invalid_metal_gather():
    import mlx.core as mx

    p = Packed10.encode(vp.l2_normalize_f32(docs(4)))
    q = np.ones((2, 128), np.float32)
    q[1, 0] = np.nan
    ids = np.array([[-1, 2, 8], [0, 1, 2]], np.int32)
    i, s = p.topk(q, ids, k=3, mx=mx, backend="auto")
    np.testing.assert_equal(i, [[2, -1, -1], [-1, -1, -1]])
    np.testing.assert_equal(s[i == -1], np.float32(-1e30))


def test_packed_refinement_public_build_and_refspec_writer(tmp_path):
    from fast_shared.refspec_bridge import write_vpack
    from fast_shared.retrieval_index import build_compressed_index, search_compressed_dense
    from fast_shared.vpack_compressed import open_vpack_v3

    rows = np.eye(128, dtype=np.float32)[:20]
    opts = dict(rerank_precision="packed10", use_metal=False)
    index = build_compressed_index(rows, codec="pq4d_c16", **opts)
    expected = search_compressed_dense(index, rows[3], k=4, use_metal=False, max_threads=4)
    path = tmp_path / "test.vpack"
    write_vpack(path, rows, mode="pq4d_c16", **opts)
    with open_vpack_v3(path) as handle:
        assert handle.header["rerankPrecision"] == "packed10"
        actual = search_compressed_dense(handle, rows[3], k=4, use_metal=False, max_threads=4)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
    with pytest.raises(ValueError, match="v3"):
        write_vpack(path, rows, mode="binary_i8", **opts)


@pytest.mark.parametrize(("nq", "depth"), [(1, 319), (7, 129)])
def test_parallel_native_refinement_preserves_score_bits(nq, depth):
    from fast_shared import _vpack_packed10 as module

    if module._cpu_kernel() is None:
        pytest.skip("native C++ compiler unavailable")
    rng = np.random.default_rng(861)
    corpus = rng.normal(size=(321, 1024)).astype(np.float32)
    store = Packed10.encode(vp.l2_normalize_f32(corpus))
    q = rng.normal(size=(nq, 1024)).astype(np.float32)
    ids = rng.integers(-1, 324, size=(nq, depth), dtype=np.int32)
    ids[:, 0] = -1
    one = store.cpu_scores(q, ids, "portable_cpp", max_threads=1)
    for workers in (2, 4):
        many = store.cpu_scores(q, ids, "portable_cpp", max_threads=workers)
        np.testing.assert_array_equal(many.view(np.uint32), one.view(np.uint32))


def test_native_document_scale_matches_every_positive_finite_binary16():
    if Packed10.native_kernel() is None:
        pytest.skip("native C++ compiler unavailable")
    scales = np.arange(1, 0x7c00, dtype=np.uint16).view(np.float16)
    high = np.zeros((len(scales), 4), dtype=np.int8)
    low = np.ones((len(scales), 1), dtype=np.uint8)
    store = Packed10(high, low, scales)
    ids = np.arange(len(scales) - 1, -1, -1, dtype=np.int32)[None, :]
    query = np.array([[1, 0, 0, 0]], dtype=np.float32)
    scores = store.cpu_scores(query, ids, "portable_cpp", max_threads=1)
    np.testing.assert_array_equal(scores.view(np.uint32), scales[ids].astype(np.float32).view(np.uint32))


@pytest.mark.parametrize("precision", ["packed10", "grouped9"])
def test_compact_cpu_scores_decode_every_subnormal_scale(precision):
    from fast_shared._vpack_grouped9 import PACKED_TYPES

    count, dim = 1025, 16
    store = PACKED_TYPES[precision].encode(np.ones((count, dim), dtype=np.float32))
    # Each row's first element decodes to 4 for packed10 and 2 for grouped9.
    store.high[:] = 1
    store.low[:] = 0
    bits = np.arange(count, dtype=np.uint16)
    store.scales.view(np.uint16).reshape(count, -1)[:] = bits[:, None]
    query = np.zeros((1, dim), dtype=np.float32)
    query[0, 0] = 1
    ids = np.arange(count, dtype=np.int32)[None, :]
    expected = bits.view(np.float16).astype(np.float32) * (4 if precision == "packed10" else 2)
    for backend in ("portable_cpp", "auto"):
        actual = store.cpu_scores(query, ids, backend, 1)
        np.testing.assert_array_equal(actual[0].view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("width", [2, 6, 9])
def test_sorted_topk_gathers_valid_winners_and_preserves_padding(width):
    from fast_shared._vpack_packed10 import sorted_topk

    ids = np.array([[7, 2, -1, 5, 8, 9], [1, 3, 2, 6, 0, 4]], np.int32)
    scores = np.array([[1, 1, 3, np.inf, np.nan, 8], [3, 2, 2, 1, -np.inf, 4]], np.float32)
    actual_ids, actual_scores = sorted_topk(ids, scores, width, 9)
    expected_ids = np.full((2, 9), -1, np.int32)
    expected_scores = np.full((2, 9), -1e30, np.float32)
    expected_ids[0, :2] = [2, 7]
    expected_scores[0, :2] = [1, 1]
    expected_ids[1, :5] = [4, 1, 2, 3, 6]
    expected_scores[1, :5] = [4, 3, 2, 2, 1]
    np.testing.assert_array_equal(actual_ids, expected_ids[:, :width], strict=True)
    np.testing.assert_array_equal(actual_scores, expected_scores[:, :width], strict=True)
