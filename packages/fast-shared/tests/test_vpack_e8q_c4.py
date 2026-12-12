"""File format, codec math and search dispatch for dense E8Q C4."""

import numpy as np
import pytest

from fast_shared import vpack_compressed as vp
from fast_shared._vpack_e8q_c4 import C4_ROOTS, encode_e8q_c4
from fast_shared.refspec_bridge import write_vpack


def test_c4_wire_order_and_unbiased_scale():
    # One 128D row uses every root in wire order.
    root_row = C4_ROOTS.reshape(1, 128).copy()
    assert np.array_equal(root_row[0, :8], [-0.5, -0.5, -0.5, -0.5, 0, 0, 0, 0])
    assert np.array_equal(root_row[0, -8:], [0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5])
    codes, sb = encode_e8q_c4(root_row)
    np.testing.assert_array_equal(codes, [[0x76543210, 0xFEDCBA98]])
    np.testing.assert_array_equal(sb, [[1, -8]])


@pytest.mark.parametrize(
    "rerank,sidecar", [(False, False), (True, False), (True, True)]
)
def test_c4_roundtrip_append_and_filtered_search(tmp_path, rerank, sidecar):
    rng = np.random.default_rng(61)
    dim = 384
    docs = rng.normal(size=(75, dim)).astype(np.float32)
    docs[7] = 0
    qs = vp.l2_normalize_f32(docs[[6, 65, 32]])
    idx = vp.CompressedVPackIndex.build(
        docs[:0], codec="e8q_c4", include_rerank_fp16=rerank, use_metal=False
    )
    assert idx.score_dense(qs, use_metal=False).shape == (3, 0)
    assert idx.append(docs[:45], use_metal=False) == 45
    prefix = idx.codes_u32.copy()
    assert idx.append(docs[45:], use_metal=False) == 30
    np.testing.assert_array_equal(idx.codes_u32[:45], prefix)
    assert idx.codes_u32.shape == (len(docs), dim // 64)
    assert idx.score_dense(qs[:0], use_metal=False).shape == (0, len(docs))
    scores = idx.score_dense(qs, use_metal=False)
    assert np.all(scores[:, 7] == 0)
    assert np.all(idx.reconstruct_vector(7) == 0)
    # Decode the fixed roots and evaluate the stage-1 dot product directly.
    r1, r2 = vp.make_fwht_signs(dim, idx.fwht_seed)
    qr, _, _, qc = vp.prepare_queries_cpu(qs, idx.mu_f32, r1, r2)
    decoded = C4_ROOTS[vp.unpack_nibbles_u32(idx.codes_u32)].reshape(len(docs), dim)
    scale, bias = idx.scale_bias_f16.astype(np.float32).T
    expected = (qr @ decoded.T) * scale + bias + qc[:, None]
    expected[:, 7] = 0
    np.testing.assert_allclose(scores, expected, atol=1e-6)
    ids, _ = idx.search_dense(qs, k=3, rerank_top_r=20, use_metal=False)
    allowed = np.array([2, 3, 5, 6, 7, 32, 65, 70])
    filtered, _ = idx.search_dense(
        qs, k=2, allow_ids=allowed, rerank_top_r=3, use_metal=False
    )
    assert np.isin(filtered, allowed).all()
    if rerank:
        np.testing.assert_array_equal(ids[:, 0], [6, 65, 32])
    path = tmp_path / "dense.vpack"
    digest = vp.write_vpack_v3(
        path, idx, include_rerank_fp16=rerank, rerank_sidecar=sidecar
    )
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as opened:
        assert opened.header["codec"] == "e8q_c4" and opened.index.codec == "e8q_c4"
        np.testing.assert_array_equal(opened.index.codes_u32, idx.codes_u32)
        np.testing.assert_array_equal(opened.score_dense(qs, use_metal=False), scores)
        out, _ = opened.search_dense(qs, k=3, rerank_top_r=20, use_metal=False)
        np.testing.assert_array_equal(out, ids)
        with pytest.raises(ValueError, match="dense"):
            opened.search_maxsim(qs, doc_offsets=[0, len(docs)], use_metal=False)


def test_c4_dense_only_and_refspec_writer(tmp_path):
    docs = np.eye(128, dtype=np.float32)[:4]
    index = vp.CompressedVPackIndex.build(docs, codec="e8q_c4", use_metal=False)
    with pytest.raises(ValueError, match="dense"):
        vp.CompressedVPackIndex.build(
            docs, codec="e8q_c4", doc_offsets=[0, 4], use_metal=False
        )
    for fn in [
        index.score_maxsim,
        index.search_maxsim,
        index.score_dc_maxsim,
        index.search_dc_maxsim,
    ]:
        with pytest.raises(ValueError, match="dense"):
            fn(docs, doc_offsets=[0, 4], use_metal=False)
    path = tmp_path / "refspec.vpack"
    write_vpack(
        path,
        docs,
        [[i] for i in range(len(docs))],
        mode="e8q_c4",
        use_metal=False,
        pack_sha256="sha256:" + "0" * 64,
        source_manifest_digest="sha256:" + "0" * 64,
        pack_id="test",
        model_id="test",
    )
    with vp.open_vpack_v3(path) as opened:
        assert opened.header["codec"] == "e8q_c4"


@pytest.mark.skipif(not vp.metal_available(), reason="Apple Metal required")
@pytest.mark.parametrize("dim", [128, 384, 512, 1024, 2048])
def test_c4_metal_tail_parity_cache_invalidation_and_topk(tmp_path, dim):
    rng = np.random.default_rng(dim)
    docs = rng.normal(size=(173, dim)).astype(np.float32)
    docs[5] = 0
    q = docs[:17]
    index = vp.CompressedVPackIndex.build(docs[:100], codec="e8q_c4", use_metal=True)
    index.score_dense(q[0], use_metal=True)
    index.append(docs[100:], use_metal=True)
    path = tmp_path / "metal.vpack"
    digest = vp.write_vpack_v3(path, index)
    with vp.open_vpack_v3(path, trusted_sidecar_digest=digest) as opened:
        for queries in (q[0], q[:5], q):
            cpu = opened.score_dense(queries, use_metal=False)
            gpu = opened.score_dense(queries, use_metal=True)
            # Match the production v3 CPU/Metal absolute parity bound.
            np.testing.assert_allclose(gpu, cpu, rtol=0, atol=1e-3)
            assert np.all(gpu[..., 5] == 0)
        ids, _ = opened.search_dense(q, k=3, rerank_top_r=25, use_metal=True)
        nonzero = np.arange(len(q)) != 5
        np.testing.assert_array_equal(ids[nonzero, 0], np.arange(len(q))[nonzero])


def test_c4_rejects_relabelled_other_codec(tmp_path):
    path = tmp_path / "incompatible.vpack"
    vp.write_vpack_v3(
        path, np.eye(128, dtype=np.float32)[:8], codec="e8_2b", use_metal=False
    )
    payload = path.read_bytes()
    # Keep the payload offsets unchanged while changing only the JSON codec IDs.
    import json
    import struct

    end = 16 + struct.unpack("<Q", payload[8:16])[0]
    header = json.loads(payload[16:end])
    body = min(sec["offset"] for sec in header["sections"].values())
    for mode in ("e8_2b", "e8q_c4"):
        header.update(codec="e8q_c4", mode=mode)
        encoded = json.dumps(header, separators=(",", ":")).encode()
        assert 16 + len(encoded) <= body
        prefix = payload[:8] + struct.pack("<Q", len(encoded)) + encoded
        path.write_bytes(prefix.ljust(body, b"\0") + payload[body:])
        with pytest.raises(ValueError, match="e8q_c4"):
            vp.open_vpack_v3(path)


def test_c4_cpu_rerank_and_stage1_ties(monkeypatch):
    from unittest.mock import Mock

    rows = np.repeat(np.eye(1, 128, dtype=np.float32), 16, axis=0)
    index = vp.CompressedVPackIndex.build(rows, codec="e8q_c4", use_metal=False)
    rerank = Mock(wraps=vp.rerank_dense_fp16_candidates_fast)
    monkeypatch.setattr(vp, "rerank_dense_fp16_candidates_fast", rerank)
    opts = dict(k=3, rerank_top_r=8, use_metal=False, cpu_backend="portable_cpp", max_threads=4)
    ids, _ = index.search_dense(rows[0], use_rerank=False, **opts)
    np.testing.assert_array_equal(ids, np.arange(3))
    rerank.assert_not_called()
    ids, _ = index.search_dense(rows[0], **opts)
    np.testing.assert_array_equal(ids, np.arange(3))
    rerank.assert_called_once()
    assert rerank.call_args.kwargs == {"k": 3, "cpu_backend": "portable_cpp", "max_threads": 4}
