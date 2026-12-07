"""Strictly CPU-only regression tests for `.vpack v3` engine wiring & helpers (`fs-pr2h`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

from fast_bge_small.engine import FastBgeSmall
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_pplx.engine import FastPplx
from fast_shared.hybrid_retrieval import build_contextual_subchunk_index, encode_contextual_subchunks
from fast_shared.retrieval_index import (
    VALID_COMPRESSED_CODECS,
    build_compressed_index,
    open_compressed_index,
    save_compressed_index,
    score_compressed_dense,
    search_compressed_dense,
    search_engine_compressed_vectors,
)
from fast_shared.vpack_compressed import l2_normalize_f32


def _det_vec(text: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((dim,)).astype(np.float32)
    return l2_normalize_f32(v)


def _det_mat(texts: list[str], dim: int) -> np.ndarray:
    if not texts:
        return np.empty((0, dim), dtype=np.float32)
    return np.stack([_det_vec(t, dim) for t in texts], axis=0)


def _make_emb2_stub() -> FastEmbeddingGemma2:
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.is_mrl_trained = True
    eng.max_dim = 768
    eng._calls: list[dict[str, object]] = []  # type: ignore[attr-defined]

    def _encode_documents(texts, *, titles=None, mode=None, dimensions=768, add_document_prefix=False):
        eng._calls.append(
            {"fn": "encode_documents", "n": len(texts), "titles": titles, "dimensions": dimensions}
        )
        formatted = [
            f"title: {t} | text: {txt}" if (titles is not None and t) else txt
            for txt, t in zip(texts, titles or [None] * len(texts))
        ]
        return _det_mat(formatted, int(dimensions))

    def _encode_corpus(seqs, *, mode=None, dimensions=768):
        eng._calls.append({"fn": "encode_corpus", "n": len(seqs), "dimensions": dimensions})
        return _det_mat([",".join(map(str, s)) for s in seqs], int(dimensions))

    def _encode_texts(
        queries,
        *,
        is_query=False,
        add_query_prefix=True,
        prefix=None,
        prompt_name=None,
        mode=None,
        max_length=None,
        dimensions=768,
    ):
        eng._calls.append(
            {
                "fn": "encode_texts",
                "is_query": is_query,
                "add_query_prefix": add_query_prefix,
                "dimensions": dimensions,
            }
        )
        if isinstance(queries, str):
            return _det_vec(f"q:{queries}" if add_query_prefix else queries, int(dimensions))
        return _det_mat(
            [f"q:{q}" if add_query_prefix else q for q in queries], int(dimensions)
        )

    eng.encode_documents = _encode_documents  # type: ignore[method-assign]
    eng.encode_corpus = _encode_corpus  # type: ignore[method-assign]
    eng.encode_texts = _encode_texts  # type: ignore[method-assign]
    return eng


def _make_bge_stub() -> FastBgeSmall:
    eng = FastBgeSmall.__new__(FastBgeSmall)
    eng.is_mrl_trained = False
    eng.dim = 384
    eng._calls: list[dict[str, object]] = []  # type: ignore[attr-defined]

    def _encode_documents(texts, *, mode=None):
        eng._calls.append({"fn": "encode_documents", "n": len(texts)})
        return _det_mat(list(texts), 384)

    def _encode_corpus(seqs, *, mode=None):
        eng._calls.append({"fn": "encode_corpus", "n": len(seqs)})
        return _det_mat([",".join(map(str, s)) for s in seqs], 384)

    def _encode_texts(queries, *, is_query=False, add_query_prefix=True, mode=None):
        eng._calls.append({"fn": "encode_texts", "is_query": is_query, "add_query_prefix": add_query_prefix})
        if isinstance(queries, str):
            return _det_vec(f"bge_q:{queries}" if add_query_prefix else queries, 384)
        return _det_mat([f"bge_q:{q}" if add_query_prefix else q for q in queries], 384)

    eng.encode_documents = _encode_documents  # type: ignore[method-assign]
    eng.encode_corpus = _encode_corpus  # type: ignore[method-assign]
    eng.encode_texts = _encode_texts  # type: ignore[method-assign]
    return eng


def _make_pplx_stub() -> FastPplx:
    eng = FastPplx.__new__(FastPplx)
    eng.is_mrl_trained = False
    eng.max_dim = 1024
    eng._calls: list[dict[str, object]] = []  # type: ignore[attr-defined]

    class _FakeWin:
        def __init__(self, chunks: list[str]) -> None:
            self.chunks = chunks
            self.emit_start = 0
            self.spans = [(i, i + 1) for i in range(len(chunks))]

    class _FakeTok:
        def _pack_context_windows(self, chunks, *, context_tokens=4096, repeat_header_tokens=128):
            return [_FakeWin(list(chunks))]

    eng.tokenizer = _FakeTok()  # type: ignore[assignment]

    def _encode_contextual_chunks(win_chunks, *, batch_size=4, max_length=4096, output_dtype="float32", normalize=True, dimensions=None, mode=None):
        d = int(dimensions or 1024)
        eng._calls.append({"fn": "encode_contextual_chunks", "n_win": len(win_chunks), "dimensions": d})
        return [_det_mat([f"ctx:{c}" for c in w], d) for w in win_chunks]

    def _encode_documents_multivector(docs, *, window_tokens=1024, context_tokens=2048, repeat_header_tokens=128, batch_size=16, dimensions=1024, output_dtype="float32", normalize=True, mode=None):
        eng._calls.append({"fn": "encode_documents_multivector", "n": len(docs), "dimensions": dimensions})
        vecs = []
        offs = [0]
        for d_txt in docs:
            parts = [p.strip() for p in d_txt.split("|") if p.strip()] or [d_txt]
            for p in parts:
                vecs.append(_det_vec(p, int(dimensions)))
            offs.append(len(vecs))
        return np.stack(vecs, axis=0), np.asarray(offs, dtype=np.int32)

    def _encode_corpus(corpus, *, batch_size=16, dimensions=1024, output_dtype="float32", normalize=True, mode=None):
        eng._calls.append({"fn": "encode_corpus", "n": len(corpus), "dimensions": dimensions})
        return _det_mat([str(x) for x in corpus], int(dimensions))

    def _encode_queries(queries, *, batch_size=16, max_length=32768, dimensions=1024, output_dtype="float32", normalize=True, mode=None):
        eng._calls.append({"fn": "encode_queries", "n": len(queries), "dimensions": dimensions})
        return _det_mat([str(q) for q in queries], int(dimensions))

    eng.encode_contextual_chunks = _encode_contextual_chunks  # type: ignore[method-assign]
    eng.encode_documents_multivector = _encode_documents_multivector  # type: ignore[method-assign]
    eng.encode_corpus = _encode_corpus  # type: ignore[method-assign]
    eng.encode_queries = _encode_queries  # type: ignore[method-assign]
    return eng


def test_zero_mlx_eager_import_for_retrieval_and_hybrid_modules() -> None:
    code = (
        "import sys; "
        "import fast_shared.retrieval_index; "
        "import fast_shared.vpack_compressed; "
        "import fast_shared.hybrid_retrieval; "
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules; "
        "assert 'scipy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Unexpected MLX/scipy eager import: {proc.stderr}"


def test_valid_codecs_l5_fallback_and_query_bits_forwarding() -> None:
    assert "l5_r4" in VALID_COMPRESSED_CODECS
    rng = np.random.default_rng(7)
    vecs = l2_normalize_f32(rng.standard_normal((48, 384)).astype(np.float32))

    # CPU-only l5_r4 with fallback_to_e8=True degrades cleanly to e8_2b without Metal
    idx_fb = build_compressed_index(vecs, codec="l5_r4", fallback_to_e8=True, use_metal=False)
    assert idx_fb.codec == "e8_2b"

    # gw1b_fwht forwards query_bits=1 and query_bits=4 through retrieval_index helpers
    idx_gw = build_compressed_index(vecs, codec="gw1b_fwht", use_metal=False)
    s4 = score_compressed_dense(idx_gw, vecs[0], use_metal=False, query_bits=4)
    s1 = score_compressed_dense(idx_gw, vecs[0], use_metal=False, query_bits=1)
    assert s4.shape == (48,) and s1.shape == (48,)
    ti, ts = search_compressed_dense(idx_gw, vecs[0], k=3, rerank_top_r=16, use_metal=False, query_bits=4)
    assert int(ti[0]) == 0 and float(ts[0]) > 0.99


@pytest.mark.parametrize("rerank_sidecar", [False, True])
def test_save_and_open_compressed_index_with_meta_sidecar_and_guards(tmp_path: Path, rerank_sidecar: bool) -> None:
    rng = np.random.default_rng(19)
    vecs = l2_normalize_f32(rng.standard_normal((24, 384)).astype(np.float32))
    idx = build_compressed_index(vecs, codec="e8_2b", use_metal=False)
    out = tmp_path / f"docs_{int(rerank_sidecar)}.vpack"
    doc_ids = [f"doc-{i}" for i in range(24)]
    doc_titles = [f"Title {i}" if i % 2 == 0 else None for i in range(24)]

    digest = save_compressed_index(
        out,
        idx,
        rerank_sidecar=rerank_sidecar,
        doc_ids=doc_ids,
        doc_titles=doc_titles,
        model_id="stub-384",
        pack_id="pack-1",
    )
    meta_path = tmp_path / f"{out.stem}.meta.json"
    assert meta_path.is_file()

    with open_compressed_index(out, trusted_sidecar_digest=digest) as h:
        assert h.index.doc_ids == tuple(doc_ids)
        assert h.index.doc_titles == tuple(doc_titles)
        ids_out, sc_out = search_engine_compressed_vectors(
            h, vecs[5], k=3, rerank_top_r=16, use_metal=False, return_doc_ids=True
        )
        assert ids_out[0] == "doc-5" and float(sc_out[0]) > 0.99

    # Digest mismatch rejected
    with pytest.raises(ValueError, match="vpackSha256 mismatch|digest mismatch"):
        open_compressed_index(out, trusted_sidecar_digest="sha256:" + "0" * 64)

    # Corrupted docCount rejected
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["docCount"] = 999
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="docCount"):
        open_compressed_index(out)

    # Symlink meta sidecar rejected
    real_target = tmp_path / "other.json"
    real_target.write_text("{}", encoding="utf-8")
    meta_path.unlink()
    meta_path.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        open_compressed_index(out)


def test_embeddinggemma2_compressed_engine_wiring_cpu() -> None:
    eng = _make_emb2_stub()
    docs = [f"document body {i}" for i in range(16)]
    titles = [f"T{i}" for i in range(16)]
    ids = [f"g-{i}" for i in range(16)]

    # Default MRL 512d
    idx_512 = eng.build_compressed_index(
        docs, codec="e8_2b", titles=titles, doc_ids=ids, use_metal=False
    )
    assert idx_512.dim == 512
    assert idx_512.doc_ids == tuple(ids)
    res_ids, res_sc = eng.search_compressed(idx_512, "hello", k=4, use_metal=False, return_doc_ids=True)
    assert len(res_ids) == 4 and res_sc.shape == (4,)
    assert eng._calls[-1]["dimensions"] == 512 and eng._calls[-1]["add_query_prefix"] is True  # type: ignore[attr-defined]

    # Explicit 768d override
    idx_768 = eng.build_compressed_index(docs, codec="gw1b_fwht", mrl_dim=768, use_metal=False)
    assert idx_768.dim == 768

    # Mutual exclusion + fail-fast metadata mismatch before encode
    calls_before = len(eng._calls)  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="titles"):
        eng.build_compressed_index(docs, codec="e8_2b", titles=titles, doc_titles=titles, use_metal=False)
    with pytest.raises(ValueError, match="doc_ids length"):
        eng.build_compressed_index(docs, codec="e8_2b", doc_ids=["only-one"], use_metal=False)
    with pytest.raises(ValueError, match="divisible by 128"):
        eng.build_compressed_index(docs, codec="e8_2b", mrl_dim=300, use_metal=False)
    assert len(eng._calls) == calls_before  # type: ignore[attr-defined]


def test_bge_small_compressed_engine_wiring_cpu(tmp_path: Path) -> None:
    eng = _make_bge_stub()
    docs = [f"bge passage {i} " * 20 for i in range(12)]
    ids = [f"b-{i}" for i in range(12)]

    # Dense 384d + fallback_to_e8 on l5_r4 + save/open round-trip
    idx = eng.build_compressed_index(
        docs, codec="l5_r4", fallback_to_e8=True, doc_ids=ids, use_metal=False
    )
    assert idx.dim == 384 and idx.codec == "e8_2b"
    vp = tmp_path / "bge.vpack"
    save_compressed_index(vp, idx)
    with open_compressed_index(vp) as h:
        top_ids, top_sc = eng.search_compressed(h, ["query a", "query b"], k=5, use_metal=False, return_doc_ids=True)
        assert len(top_ids) == 2 and len(top_ids[0]) == 5 and top_sc.shape == (2, 5)

    # Contextual sub-chunk MaxSim on BGE
    idx_sub = eng.build_compressed_index(docs[:4], codec="e8_2b", sub_chunk_chars=64, use_metal=False)
    assert idx_sub.is_multi_vector and idx_sub.num_docs == 4 and idx_sub.num_vectors > 4


def test_pplx_compressed_engine_dense_maxsim_contextual_and_multisubquery_cpu() -> None:
    eng = _make_pplx_stub()
    docs = [f"alpha {i} | beta {i} | gamma {i}" for i in range(10)]
    ids = [f"p-{i}" for i in range(10)]

    # Mutual exclusion guard
    with pytest.raises(ValueError, match="multivector=True"):
        eng.build_compressed_index(docs, codec="e8_2b", multivector=True, sub_chunk_chars=64, use_metal=False)

    # Windowed MaxSim + uniform & ragged Sequence[Sequence[str]] + 2D multivector_query=True
    idx_mv = eng.build_compressed_index(docs, codec="e8_2b", multivector=True, doc_ids=ids, use_metal=False)
    assert idx_mv.dim == 1024 and idx_mv.is_multi_vector and idx_mv.num_docs == 10

    # Single string query -> 1D
    ti_1, ts_1 = eng.search_compressed(idx_mv, "beta 4", k=3, use_metal=False)
    assert ti_1.shape == (3,) and int(ti_1[0]) == 4 and ts_1.shape == (3,)

    # Uniform nested sub-queries -> 2D
    ti_u, ts_u = eng.search_compressed(
        idx_mv, [["alpha 2", "gamma 2"], ["beta 7", "gamma 7"]], k=3, use_metal=False, return_doc_ids=True
    )
    assert ti_u[0][0] == "p-2" and ti_u[1][0] == "p-7" and ts_u.shape == (2, 3)

    # Ragged nested sub-queries -> 2D
    ti_r, ts_r = eng.search_compressed(
        idx_mv, [["alpha 1"], ["beta 6", "gamma 6", "alpha 6"]], k=3, use_metal=False, return_doc_ids=True
    )
    assert ti_r[0][0] == "p-1" and ti_r[1][0] == "p-6" and ts_r.shape == (2, 3)

    # 2D multivector_query=True -> 1D
    q_2d = np.stack([_det_vec("alpha 3", 1024), _det_vec("beta 3", 1024)], axis=0)
    ti_2d, _ = eng.search_compressed(idx_mv, q_2d, k=3, use_metal=False, multivector_query=True)
    assert ti_2d.shape == (3,) and int(ti_2d[0]) == 3

    # Contextual sub-chunks match build_contextual_subchunk_index exactly
    long_docs = [f"Header {i}. " + ("Sentence body text. " * 25) for i in range(4)]
    vecs_sub, offs_sub = encode_contextual_subchunks(eng, long_docs, sub_chunk_chars=80, dimensions=1024)
    compact_sub = build_contextual_subchunk_index(eng, long_docs, sub_chunk_chars=80)
    idx_sub = eng.build_compressed_index(long_docs, codec="e8_2b", sub_chunk_chars=80, use_metal=False)
    np.testing.assert_array_equal(offs_sub, compact_sub.doc_offsets)
    np.testing.assert_array_equal(idx_sub.doc_offsets_i32, compact_sub.doc_offsets)
    assert vecs_sub.shape == (int(offs_sub[-1]), 1024)


def test_h3_small_corpus_bypass_exact_parity_dense_maxsim_and_adversarial() -> None:
    rng = np.random.default_rng(20261207)

    # 1. Dense parity (eff_r=100 >= N=64)
    vecs = l2_normalize_f32(rng.standard_normal((64, 384)).astype(np.float32))
    q_d = l2_normalize_f32(rng.standard_normal((8, 384)).astype(np.float32))
    idx_d = build_compressed_index(vecs, codec="e8_2b", use_metal=False)
    i_on, s_on = search_engine_compressed_vectors(
        idx_d, q_d, k=10, rerank_top_r=100, use_metal=False, small_corpus_bypass=True
    )
    i_off, s_off = search_engine_compressed_vectors(
        idx_d, q_d, k=10, rerank_top_r=100, use_metal=False, small_corpus_bypass=False
    )
    np.testing.assert_array_equal(i_on, i_off)
    np.testing.assert_allclose(s_on, s_off, atol=1e-5)

    # 2. MaxSim parity + adversarial empty 0-window docs + giant doc
    n_docs = 20
    counts = [0, 3, 0, 5, 48, 2, 0, 4, 6, 3, 2, 5, 4, 3, 2, 1, 4, 3, 2, 5]
    assert len(counts) == n_docs
    offs = np.zeros((n_docs + 1,), dtype=np.int32)
    offs[1:] = np.cumsum(counts, dtype=np.int32)
    mv_vecs = l2_normalize_f32(rng.standard_normal((int(offs[-1]), 384)).astype(np.float32))
    q_mv = l2_normalize_f32(rng.standard_normal((6, 3, 384)).astype(np.float32))
    idx_mv = build_compressed_index(mv_vecs, codec="e8_2b", doc_offsets=offs, use_metal=False)

    mi_on, ms_on = search_engine_compressed_vectors(
        idx_mv, q_mv, k=10, rerank_top_r=32, use_metal=False, small_corpus_bypass=True
    )
    mi_off, ms_off = search_engine_compressed_vectors(
        idx_mv, q_mv, k=10, rerank_top_r=32, use_metal=False, small_corpus_bypass=False
    )
    np.testing.assert_array_equal(mi_on, mi_off)
    np.testing.assert_allclose(ms_on, ms_off, atol=1e-5)


def test_save_and_open_compressed_index_vector_space_meta_sidecar_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `.meta.json` `vectorSpace` round-trip and fail-closed disagreement checks (`fs-8sy6`)."""
    import fast_shared.vpack_compressed as vpack_mod  # noqa: PLC0415
    from fast_shared.retrieval_index import EMB2_Q512_QR_VECTOR_SPACE  # noqa: PLC0415

    rng = np.random.default_rng(20261209)
    vecs = l2_normalize_f32(rng.standard_normal((16, 512)).astype(np.float32))
    doc_ids = [f"qdoc-{i}" for i in range(16)]

    # Tagged index persists vectorSpace in BOTH .vpack header AND .meta.json
    idx_q = build_compressed_index(
        vecs, codec="e8_2b", use_metal=False, vector_space=EMB2_Q512_QR_VECTOR_SPACE
    )
    vp_q = tmp_path / "q512_docs.vpack"
    digest_q = save_compressed_index(vp_q, idx_q, doc_ids=doc_ids, model_id="emb2-q512")
    meta_q = tmp_path / f"{vp_q.stem}.meta.json"
    assert meta_q.is_file()
    meta_payload = json.loads(meta_q.read_text(encoding="utf-8"))
    assert meta_payload["vectorSpace"] == EMB2_Q512_QR_VECTOR_SPACE

    with open_compressed_index(vp_q, trusted_sidecar_digest=digest_q) as h_q:
        assert h_q.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        assert h_q.index.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        ids_out, sc_out = search_engine_compressed_vectors(
            h_q,
            vecs[3],
            k=3,
            use_metal=False,
            return_doc_ids=True,
            query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
        )
        assert ids_out[0] == "qdoc-3" and float(sc_out[0]) > 0.99

    # Also persists .meta.json with vectorSpace even when doc_ids/doc_titles are omitted
    vp_q_noid = tmp_path / "q512_noid.vpack"
    save_compressed_index(vp_q_noid, idx_q, model_id="emb2-q512")
    meta_q_noid = tmp_path / f"{vp_q_noid.stem}.meta.json"
    assert meta_q_noid.is_file()
    assert json.loads(meta_q_noid.read_text(encoding="utf-8"))["vectorSpace"] == EMB2_Q512_QR_VECTOR_SPACE
    with open_compressed_index(vp_q_noid) as h_noid:
        assert h_noid.vector_space == EMB2_Q512_QR_VECTOR_SPACE
        assert h_noid.index.doc_ids is None

    # Track mmaps + FDs across all failure cases below
    opened_mmaps: list[object] = []
    orig_mmap = vpack_mod.mmap.mmap

    def _tracked_mmap(*args, **kwargs):
        mm_obj = orig_mmap(*args, **kwargs)
        opened_mmaps.append(mm_obj)
        return mm_obj

    monkeypatch.setattr(vpack_mod.mmap, "mmap", _tracked_mmap)
    fd_dir = Path("/dev/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

    # Case 1: .vpack header is tagged, .meta.json omits vectorSpace -> FAIL CLOSED
    mut = dict(meta_payload)
    mut.pop("vectorSpace", None)
    meta_q.write_text(json.dumps(mut), encoding="utf-8")
    with pytest.raises(ValueError, match="vectorSpace"):
        open_compressed_index(vp_q)

    # Case 2: .meta.json has null / unknown / empty vectorSpace -> FAIL CLOSED
    for bad_vs in (None, "", "   ", "unknown_v2", True, 123):
        mut = dict(meta_payload)
        mut["vectorSpace"] = bad_vs
        meta_q.write_text(json.dumps(mut), encoding="utf-8")
        with pytest.raises(ValueError, match="vectorSpace|vector_space"):
            open_compressed_index(vp_q)

    # Case 3: .vpack header is untagged (None), .meta.json claims emb2_q512_qr_v1 -> FAIL CLOSED
    idx_plain = build_compressed_index(vecs, codec="e8_2b", use_metal=False)
    vp_plain = tmp_path / "plain_docs.vpack"
    save_compressed_index(vp_plain, idx_plain, doc_ids=doc_ids, model_id="emb2-mrl")
    meta_plain = tmp_path / f"{vp_plain.stem}.meta.json"
    plain_meta = json.loads(meta_plain.read_text(encoding="utf-8"))
    assert "vectorSpace" not in plain_meta
    plain_meta["vectorSpace"] = EMB2_Q512_QR_VECTOR_SPACE
    meta_plain.write_text(json.dumps(plain_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        open_compressed_index(vp_plain)

    assert len(opened_mmaps) > 0
    assert all(getattr(m, "closed", False) for m in opened_mmaps)
    if fds_before is not None:
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before

