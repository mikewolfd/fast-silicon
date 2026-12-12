"""Grouped signed nine-bit planes through native scoring and the public v3 lifecycle."""

import numpy as np
import pytest
from fast_shared import vpack_compressed as vp
from fast_shared import _vpack_grouped9 as g9
from fast_shared import _vpack_pq4d_builder as builder


def fixture(n, dim=128):
    rng = np.random.default_rng(99)
    docs = rng.normal(size=(n, dim)).astype(np.float32)
    docs[::7, :16] = 0
    docs[::11] = 0
    return docs


def reference(docs):
    q = vp.l2_normalize_f32(docs)
    n, dim = q.shape
    blocks = q.reshape(n, dim // 16, 16)
    scale = (np.max(np.abs(blocks), axis=-1) / 255).astype(np.float16)
    scale = np.where(scale > 0, scale, np.float16(1))
    ints = np.rint(blocks / scale[:, :, None].astype(np.float32)).clip(-255, 255).astype(np.int16)
    return (ints * scale[:, :, None].astype(np.float32)).reshape(n, dim)


@pytest.mark.parametrize("external", [False, True])
def test_grouped_public_build_append_reopen_and_filter(tmp_path, external):
    from fast_shared.refspec_bridge import write_vpack
    from fast_shared.retrieval_index import search_compressed_dense

    path = tmp_path / "g.vpack"
    rows = fixture(70)
    opts = dict(mode="pq4d_c16", use_metal=False, rerank_sidecar=external, rerank_precision="grouped9")
    digest = write_vpack(path, rows[:0], **opts)
    q = fixture(5)[1:]
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        assert h.header["rerankPrecision"] == "grouped9"
        assert h.index.rerank_fp16 is None and h.index.rerank_packed10 is None
        assert np.all(h.search_dense(q, k=2, use_metal=False)[0] == -1)
        assert h.index.append(rows[:48], use_metal=False) == 48
        assert h.index.append(rows[48:], use_metal=False) == 22
        assert h.index.append(rows[:0], use_metal=False) == 0
        digest = vp.write_vpack_v3(path, h.index, rerank_sidecar=external)
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as h:
        p = h.index.rerank_grouped9
        assert p.nbytes == len(rows) * 160 == h.index.total_nbytes - h.index.nbytes
        if external:
            file = tmp_path / h.header["rerankSidecar"]
            assert file.suffix == ".g9" and file.stat().st_size == p.nbytes
        else:
            assert h.header["sections"]["rerank_g9"]["nbytes"] == p.nbytes
        recon = reference(rows)
        np.testing.assert_equal(p.reconstruct(np.arange(len(rows))), recon)
        truth = vp.l2_normalize_f32(q) @ recon.T
        for allowed in (None, [], [5, 3, 5, 8, 11, 16], list(range(0, 70, 2))):
            eligible = (
                np.arange(70, dtype=np.int32) if allowed is None else np.unique(allowed).astype(np.int32)
            )
            for backend in ("numpy", "portable_cpp"):
                ids, s = search_compressed_dense(
                    h,
                    q,
                    k=7,
                    rerank_top_r=70,
                    use_metal=False,
                    cpu_backend=backend,
                    max_threads=4,
                    allow_ids=allowed,
                )
                order = np.lexsort(
                    (np.broadcast_to(eligible, (len(q), len(eligible))), -truth[:, eligible]), axis=1
                )
                wanted = eligible[order[:, :7]]
                np.testing.assert_array_equal(ids[:, : wanted.shape[1]], wanted)
                np.testing.assert_array_equal(ids[:, wanted.shape[1] :], -1)
                np.testing.assert_allclose(
                    s[:, : wanted.shape[1]], np.take_along_axis(truth, wanted, axis=1), atol=2e-6
                )
        mask = np.arange(70) % 3 == 1
        ids, s = h.search_dense(q, k=4, rerank_top_r=6, use_metal=False, allow_mask=mask)
        assert np.all(mask[ids])
        np.testing.assert_allclose(s, np.take_along_axis(truth, ids, axis=1), atol=2e-6)
        with pytest.raises(ValueError, match="disagrees"):
            vp.write_vpack_v3(path, h.index, rerank_precision="packed10")
        with pytest.raises(ValueError, match="override"):
            h.search_dense(q, k=1, rerank_fp16=rows.astype(np.float16))
        with pytest.raises(ValueError, match="dense search"):
            h.search_maxsim(q, k=1, use_metal=False)
        if external:
            off = 0
        else:
            file = path
            off = h.header["sections"]["rerank_g9"]["offset"]
    with file.open("r+b") as f:
        f.seek(off)
        val = f.read(1)
        f.seek(off)
        f.write(bytes([val[0] ^ 1]))
    with pytest.raises(ValueError, match="digest mismatch"):
        vp.open_vpack_v3(path)
    if external:
        with vp.open_vpack_v3(path, load_rerank_sidecar=False) as h:
            assert h.index.packed_refinement is None
        file.unlink()
        with pytest.raises(ValueError, match="Cannot open"):
            vp.open_vpack_v3(path)


def test_bounded_grouped_rows_and_rejections(monkeypatch):
    docs = fixture(55)
    kwargs = dict(codec="pq4d_c16", rerank_precision="grouped9", use_metal=False, pq_iters=2)
    old = vp.CompressedVPackIndex.from_vectors(docs, **kwargs)
    monkeypatch.setattr(builder, "BOUNDED_BUILD_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(builder, "_GROUP", 16)
    new = vp.CompressedVPackIndex.build(docs, **kwargs)
    for name in ("codes_u32", "mu_f32", "codebook_f32", "scale_bias_f16"):
        np.testing.assert_equal(getattr(new, name), getattr(old, name))
    for name in ("high", "low", "scales"):
        np.testing.assert_equal(getattr(new.rerank_grouped9, name), getattr(old.rerank_grouped9, name))
    with pytest.raises(ValueError, match="pq4d"):
        vp.CompressedVPackIndex.build(docs, **{**kwargs, "codec": "e8q_c4"})
    multi = vp.CompressedVPackIndex.build(docs, doc_offsets=[0, len(docs)], **kwargs)
    np.testing.assert_equal(multi.rerank_grouped9.high, new.rerank_grouped9.high)


@pytest.mark.parametrize("nq,r", [(1, 321), (7, 129)])
def test_grouped_thread_bits_and_sentinels(nq, r):
    docs = fixture(322, 1024)
    p = g9.Grouped9.encode(vp.l2_normalize_f32(docs))
    rng = np.random.default_rng(21)
    queries = vp.l2_normalize_f32(rng.normal(size=(nq, 1024)))
    ids = rng.integers(-1, len(docs) + 2, size=(nq, r), dtype=np.int32)
    ids[:, 0] = -1
    one = p.cpu_scores(queries, ids, "portable_cpp", 1)
    for threads in (2, 4):
        many = p.cpu_scores(queries, ids, "portable_cpp", threads)
        np.testing.assert_equal(many.view(np.uint32), one.view(np.uint32))
    valid = (ids >= 0) & (ids < len(docs))
    scores = queries @ reference(docs).T
    expected = np.take_along_axis(scores, np.where(valid, ids, 0), axis=1)
    np.testing.assert_allclose(one[valid], expected[valid], atol=2e-6)
    assert np.isneginf(one[~valid]).all()


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
def test_grouped_metal_public_and_invalid_ids():
    import mlx.core as mx

    docs = fixture(133)
    index = vp.CompressedVPackIndex.build(
        docs, codec="pq4d_c16", rerank_precision="grouped9", use_metal=False
    )
    queries = fixture(17)[1:]
    q = vp.l2_normalize_f32(queries).astype(np.float16).astype(np.float32)
    truth = q @ reference(docs).T
    for allowed in (None, [3, 5, 7, 8, 17]):
        ids, s = index.search_dense(queries, k=4, rerank_top_r=133, use_metal=True, allow_ids=allowed)
        elig = np.arange(133) if allowed is None else np.array(allowed)
        order = np.lexsort((np.broadcast_to(elig, (len(q), len(elig))), -truth[:, elig]), axis=1)
        np.testing.assert_array_equal(ids, elig[order[:, :4]])
        np.testing.assert_allclose(s, np.take_along_axis(truth, ids, axis=1), atol=2e-6)
    q[1, 1] = np.nan
    i, s = index.rerank_grouped9.topk(
        q[:2], np.array([[-1, 1, 200], [0, 1, 2]], np.int32), 3, mx=mx, backend="auto"
    )
    np.testing.assert_array_equal(i, [[1, -1, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(s[i == -1], np.float32(-1e30))

@pytest.mark.parametrize("external", [False, True])
def test_multivector_grouped9_lifecycle(tmp_path, external):
    offsets = np.array([0, 2, 5, 5, 7, 8, 12], np.int32)
    rows = fixture(12)
    file = tmp_path / "multi.vpack"
    vp.write_vpack_v3(file, rows, codec="pq4d_c16", doc_offsets=offsets,
                      rerank_precision="grouped9", rerank_sidecar=external, use_metal=False)
    with vp.open_vpack_v3(file) as handle:
        idx = handle.index
        assert idx.is_multi_vector and idx.rerank_fp16 is None
        assert idx.rerank_grouped9.nbytes == 12 * 160
        decoded = reference(rows).astype("f2").astype("f4")
        queries = fixture(16).reshape(2, 8, -1)
        q = vp.l2_normalize_f32(queries).astype("f2").astype("f4")
        expected = np.stack([vp.maxsim_aggregate_cpu(x @ decoded.T, offsets) for x in q])
        for metal in ([False, True] if vp.metal_available() else [False]):
            for allowed in (None, [0, 1, 4, 5]):
                pool = np.arange(6) if allowed is None else np.asarray(allowed)
                ids, scores = handle.search_maxsim(queries, k=3, rerank_top_r=6, allow_ids=allowed, use_metal=metal)
                order = np.lexsort((np.broadcast_to(pool, (2, len(pool))), -expected[:, pool]))[:, :3]
                np.testing.assert_array_equal(ids, pool[order])
                np.testing.assert_allclose(scores, np.take_along_axis(expected, ids, axis=-1), atol=2e-5)
            neg = queries[:, :3]
            base = idx.rerank_grouped9
            oracle = vp.CompressedVPackIndex.build(rows, codec="pq4d_c16", doc_offsets=offsets, use_metal=False)
            oracle.rerank_fp16 = decoded.astype("f2")
            for agg in ("max", "sum", "mean"):
                for filt in (None, [0, 1, 4, 5]):
                    opts = dict(k=3, rerank_top_r=6, neg_agg=agg, allow_ids=filt, use_metal=metal)
                    a, b = handle.search_dc_maxsim(queries, neg, **opts)
                    x, y = oracle.search_dc_maxsim(queries, neg, **opts)
                    np.testing.assert_equal(a, x)
                    np.testing.assert_allclose(b, y, atol=2e-5)
            assert idx.rerank_grouped9 is base
        with pytest.raises(ValueError, match="override"):
            idx.search_maxsim(queries, rerank_fp16=decoded, use_metal=False)
        idx.append(rows[:0], doc_offsets=[0, 0], use_metal=False)
        idx.append(rows[:4], doc_offsets=[0, 3, 4], use_metal=False)
        assert idx.num_vectors == 16 and idx.doc_offsets_i32.tolist() == [*offsets, 12, 15, 16]
        vp.write_vpack_v3(file.with_name("appended.vpack"), idx, rerank_sidecar=external)
    with vp.open_vpack_v3(file.with_name("appended.vpack")) as h:
        assert h.index.rerank_grouped9.high.shape == (16, 128)
    if external:
        with vp.open_vpack_v3(file, load_rerank_sidecar=False) as h:
            assert h.index.rerank_grouped9 is None and h.index.is_multi_vector


@pytest.mark.parametrize("agg", ["sum", "mean", "max"])
def test_grouped9_maxsim_shares_decoded_rows_and_tiles_long_docs(monkeypatch, agg):
    monkeypatch.setattr(g9, "_NATIVE_MAXSIM_TILE_BYTES", 1 << 20)
    offsets = np.array([0, 4, 12, 12, 1111, 1120, 1122], np.int32)
    packed = g9.Grouped9.encode(fixture(int(offsets[-1]), 512))
    decode = packed._decode_selected_rows
    reference_rows = packed.reconstruct(slice(None)).astype(np.float16)
    queries = fixture(6, 512).reshape(2, 3, 512)
    ids = np.array([[0, 0, 3, 4, 2, -1], [4, 3, 3, 2, 0, 100]])
    seen = []

    def track(rows):
        selected = np.arange(offsets[-1])[rows]
        assert len(selected) <= 1024
        seen.extend(selected.tolist())
        return decode(rows)

    monkeypatch.setattr(type(packed), "_decode_selected_rows", lambda self, rows: track(rows))
    desired = g9.ck.fp16_maxsim_rerank_candidates_fast(queries, reference_rows, offsets, ids, agg=agg)
    np.testing.assert_allclose(packed.maxsim_scores(queries, offsets, ids, agg), desired, atol=2e-5)
    assert sorted(seen) == [*range(4), *range(12, 1120)]


def test_empty_multivector_append_preserves_document_ids(tmp_path):
    path = tmp_path / "empty.vpack"
    rows = fixture(12)
    vp.write_vpack_v3(path, rows[:0], codec="pq4d_c16", doc_offsets=[0, 0],
                      rerank_precision="grouped9", use_metal=False)
    with vp.open_vpack_v3(path) as handle:
        handle.index.append(rows[:0], doc_offsets=[0, 0], use_metal=False)
        handle.index.append(rows, doc_offsets=[0, 2, 12], use_metal=False)
        np.testing.assert_equal(handle.index.doc_offsets_i32, [0, 0, 0, 2, 12])
        np.testing.assert_equal(handle.index.rerank_grouped9.reconstruct(slice(None)), reference(rows))

    raw = path.read_bytes()
    import re

    corrupted, count = re.subn(rb'("multiVector"\s*:\s*)true', rb'\g<1>null', raw, count=1)
    assert count == 1
    path.write_bytes(corrupted)
    with pytest.raises(ValueError):
        vp.open_vpack_v3(path)


def test_grouped9_decode_fp16_matches_materialized_bits(monkeypatch):
    rng = np.random.default_rng(87)
    top = rng.integers(-128, 128, size=(512, 1024), dtype=np.int8)
    bottom = rng.integers(0, 256, size=(512, 128), dtype=np.uint8)
    scale = (np.arange(512 * 64, dtype=np.uint16) % 31743 + 1).view(np.float16).reshape(512, 64)
    packed = g9.Grouped9(top, bottom, scale)
    rows = rng.permutation(512)
    for bad in (-1, 512):
        with pytest.raises(IndexError):
            packed._decode_selected_rows(np.array([bad]))
    with np.errstate(over="ignore"):
        wanted = packed.reconstruct(rows).astype(np.float16).view(np.uint16)
        np.testing.assert_equal(packed._decode_selected_rows(rows).view(np.uint16), wanted)
        monkeypatch.setattr(g9, "_row_decoder", lambda: None)
        np.testing.assert_equal(packed._decode_selected_rows(rows).view(np.uint16), wanted)


def test_linux_arm64_without_vector_fp16_skips_native_decoder(monkeypatch):
    monkeypatch.setattr(g9.ck, "detect_cpu_isa", lambda: {"machine": "aarch64", "system": "Linux"})
    monkeypatch.setattr(g9, "_linux_arm64_has_fp16", lambda: False)
    assert g9._row_decoder_library.__wrapped__() is None

def test_native_auto_threads_honor_worker_setting(monkeypatch):
    lib = g9.ck._compile_shared_kernel(
        "vpack_thread_limit_test",
        g9.ck._COMMON_RUNTIME_CPP + '\nextern "C" int query_limit(int hint) { return detect_worker_threads(hint); }',
        "portable_cpp",
    )
    if lib is None:
        pytest.skip("Native compiler unavailable")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    machine = lib.query_limit(0)
    for setting, expected in (("1", 1), ("2,1", min(2, machine)), ("4", min(4, machine)),
                              ("invalid", machine), ("0", machine)):
        monkeypatch.setenv("OMP_NUM_THREADS", setting)
        assert lib.query_limit(0) == expected
        assert lib.query_limit(2) == min(2, machine)
