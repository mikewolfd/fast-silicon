"""Pure-CPU regression tests for Step 1 wiring:
- fs-83k9: Pareto margin+consensus rerank bypass (hybrid_rerank & dense_rerank) + batched pointwise/choice GenRM
- vpack_ivf wired into retrieval_index (build_ivf_index / save_ivf_index / open_ivf_index) & HybridRetrievalPipeline
- Route 1 Eg2CpuQueryEncoder wired into FastEmbeddingGemma2 (mode='cpu', zero MLX)
- fs-rpto: embedding CLI `index` / `search` commands (l5_r4, IVF, TMM+CC, emb2_q512_qr_v1 default)
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tomllib
import types
from typing import Any

import numpy as np
import pytest

from fast_bge_small.cli import build_parser as build_bge_parser
from fast_bge_small.engine import FastBgeSmall
from fast_decision_models.genrm import GenRMScorer
from fast_embeddinggemma_2.cli import build_parser as build_emb2_parser
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_pplx.cli import build_parser as build_pplx_parser
from fast_pplx.engine import FastPplx
from fast_shared.cli_common import run_index_command, run_search_command
from fast_shared.eg2_cpu_query import Eg2CpuQueryEncoder
from fast_shared.hybrid_retrieval import BM25Index, GenRMRerankFusion, HybridRetrievalPipeline
from fast_shared.retrieval_index import (
    CompactRetrievalIndex,
    build_ivf_index,
    open_compressed_index,
    open_ivf_index,
    save_ivf_index,
)
from fast_shared.vpack_compressed import EMB2_Q512_QR_VECTOR_SPACE, l2_normalize_f32


class _FakePointwiseGenRM:
    """Counts batched score_yes_no_logprob calls to verify single-pass batching & Pareto bypass."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def score_yes_no_logprob(
        self,
        prompts: list[str],
        *,
        system_prompt: str = "",
        verdict_suffix: str = "",
        batch_size: int | None = None,
    ) -> list[float]:
        del system_prompt, verdict_suffix, batch_size
        self.calls.append(list(prompts))
        return [0.9 if "TARGET_HIT" in p else 0.1 for p in prompts]


def test_pareto_margin_consensus_bypass_and_batched_pointwise_genrm() -> None:
    """Verify fs-83k9: dense_rerank & hybrid_rerank honor rerank_margin_threshold + batch GenRM pointwise."""
    # Construct orthogonal vectors so Q0 has huge dense margin + BM25 consensus on doc 0,
    # while Q1 has tight dense margin (must escalate) and Q2 has dense/BM25 rank-1 disagreement (must escalate).
    dim = 16
    docs = [
        "quantum entanglement photon polarization experiment",
        "ordinary contract clause alpha",
        "ordinary contract clause beta TARGET_HIT",
        "neural compiler register allocation pass",
        "neural compiler instruction scheduling pass TARGET_HIT",
    ]
    vecs = np.zeros((len(docs), dim), dtype=np.float32)
    vecs[0, 0] = 1.0
    vecs[1, 1] = 1.0
    vecs[2, 1] = 0.99
    vecs[2, 2] = 0.14106736
    vecs[3, 3] = 1.0
    vecs[4, 4] = 1.0
    vecs = l2_normalize_f32(vecs)

    idx = CompactRetrievalIndex(vecs, mode="fp32")
    scorer = _FakePointwiseGenRM()
    reranker = GenRMRerankFusion(scorer, genrm_mode="pointwise", max_rerank=3, prior_weight=0.0)

    pipe = HybridRetrievalPipeline(
        dense_index=idx,
        bm25_index=BM25Index(docs),
        doc_texts=docs,
        doc_ids=[f"d{i}" for i in range(len(docs))],
        reranker=reranker,
        rerank_top_k=3,
        rerank_margin_threshold=0.25,
        margin_gap_rank=1,
        fusion_mode="tmm_cc",
    )

    q_texts = [
        "quantum entanglement photon",        # Q0: Dense=d0 (margin ~1.0) & BM25=d0 -> BYPASS
        "ordinary contract clause",           # Q1: Dense d1~d2 (margin ~0.01) -> ESCALATE
        "instruction scheduling pass",        # Q2: Dense points to d3 (margin ~1.0), BM25 points to d4 -> DISAGREE -> ESCALATE
    ]
    q_vecs = np.zeros((3, dim), dtype=np.float32)
    q_vecs[0, 0] = 1.0
    q_vecs[1, 1] = 1.0
    q_vecs[2, 3] = 1.0
    q_vecs = l2_normalize_f32(q_vecs)

    hits = pipe.search_detailed(q_texts, q_vecs, k=3, mode="hybrid_rerank")
    # Q0 bypassed reranker completely!
    assert hits[0][0].doc_idx == 0
    assert hits[0][0].rerank_decision == "margin_bypass"
    # Q1 and Q2 escalated and were scored in ONE single batched pointwise call!
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]) == 6  # 2 escalated queries * 3 candidates
    assert hits[1][0].doc_idx == 2  # TARGET_HIT promoted
    assert hits[2][0].doc_idx == 4  # TARGET_HIT promoted

    # dense_rerank also honors rerank_margin_threshold (Q0 & Q2 have wide dense margin -> bypass; only Q1 escalates)
    scorer_d = _FakePointwiseGenRM()
    pipe_d = HybridRetrievalPipeline(
        dense_index=idx,
        bm25_index=BM25Index(docs),
        doc_texts=docs,
        doc_ids=[f"d{i}" for i in range(len(docs))],
        reranker=GenRMRerankFusion(scorer_d, genrm_mode="pointwise", max_rerank=3, prior_weight=0.0),
        rerank_top_k=3,
        rerank_margin_threshold=0.25,
        margin_gap_rank=1,
    )
    dhits = pipe_d.search_detailed(q_texts, q_vecs, k=3, mode="dense_rerank")
    assert dhits[0][0].rerank_decision == "margin_bypass"
    assert dhits[2][0].rerank_decision == "margin_bypass"
    assert len(scorer_d.calls) == 1 and len(scorer_d.calls[0]) == 3  # Only Q1 escalated
    assert dhits[1][0].doc_idx == 2

    # When rerank_margin_threshold is None, 100% no-op (all 3 queries escalated in 1 batch)
    scorer_all = _FakePointwiseGenRM()
    pipe_all = HybridRetrievalPipeline(
        dense_index=idx,
        bm25_index=BM25Index(docs),
        doc_texts=docs,
        doc_ids=[f"d{i}" for i in range(len(docs))],
        reranker=GenRMRerankFusion(scorer_all, genrm_mode="pointwise", max_rerank=2, prior_weight=0.0),
        rerank_top_k=2,
        rerank_margin_threshold=None,
    )
    _ = pipe_all.search_detailed(q_texts, q_vecs, k=2, mode="hybrid_rerank")
    assert len(scorer_all.calls) == 1 and len(scorer_all.calls[0]) == 6  # 3 queries * 2 candidates


def test_vpack_ivf_wired_into_retrieval_index_and_hybrid_pipeline(tmp_path: Path) -> None:
    """Verify build_ivf_index / save_ivf_index / open_ivf_index work directly inside HybridRetrievalPipeline."""
    rng = np.random.default_rng(101)
    n_docs, dim = 64, 128
    vecs = l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    docs = [f"unique topic keyword_{i} document passage" for i in range(n_docs)]
    doc_ids = [f"doc-{i}" for i in range(n_docs)]

    ivf = build_ivf_index(vecs, nlist=4)
    out_dir = save_ivf_index(tmp_path / "ivf_dense", ivf, doc_ids=doc_ids)
    loaded = open_ivf_index(out_dir)
    try:
        assert loaded.str_doc_ids == tuple(doc_ids)
        pipe = HybridRetrievalPipeline(
            dense_index=loaded,
            bm25_index=BM25Index(docs),
            doc_texts=docs,
            doc_ids=doc_ids,
            fusion_mode="tmm_cc",
        )
        top_i, top_s = pipe.search(["keyword_17", "keyword_42"], vecs[[17, 42]], k=3, mode="hybrid")
        assert int(top_i[0, 0]) == 17
        assert int(top_i[1, 0]) == 42
        assert float(top_s[0, 0]) > 0.0
    finally:
        loaded.close()

    # Multi-vector IVFMaxSimIndex round-trip via same wrappers
    mv_vecs = l2_normalize_f32(rng.standard_normal((40, 128)).astype(np.float32))
    offsets = np.arange(0, 41, 4, dtype=np.int32)
    ivf_mv = build_ivf_index(mv_vecs, doc_offsets=offsets, nlist=4)
    mv_dir = save_ivf_index(tmp_path / "ivf_mv", ivf_mv, doc_ids=[f"mv-{i}" for i in range(10)])
    loaded_mv = open_ivf_index(mv_dir)
    try:
        _ts, ti = loaded_mv.search(mv_vecs[12:14], top_k=3, nprobe=4)
        assert int(ti[0]) == 3
    finally:
        loaded_mv.close()


def test_eg2_cpu_query_encoder_wired_into_fast_embeddinggemma2_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify Eg2CpuQueryEncoder powers FastEmbeddingGemma2 mode='cpu' and CLI index/search end-to-end."""
    # 1. Wire synthetic Eg2CpuQueryEncoder directly into FastEmbeddingGemma2 stub (0 MLX, 0 GPU!)
    synth_enc = Eg2CpuQueryEncoder.from_synthetic(num_layers=2, seed=2026)
    synth_enc._embed_f16 = (np.random.default_rng(77).standard_normal((128, 512)) * 0.02).astype(np.float16)
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.dim = 768
    eng.max_dim = 768
    eng.is_mrl_trained = True
    eng.ane_available = False
    eng.cpu_sme_available = False
    eng._gpu = None
    eng._oi_handles = {}
    eng._openinfinity_dir = None
    eng._emb_proj_T32_np = None
    eng._qr_subspace = None
    eng._cpu_query_encoder = synth_enc
    eng.default_mode = "cpu"
    eng.paths = types.SimpleNamespace(home=tmp_path, weights_npz=tmp_path / "missing.npz")  # type: ignore[assignment]

    class _FakeTok:
        bos_id = 2
        eos_id = 1

        def format_document_text(self, text: str, title: str | None = None) -> str:
            return f"title: {title} | text: {text}" if title else text

        def encode(self, text: str, **_kw: Any) -> list[int]:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            return [2, 10 + (h[0] % 50), 10 + (h[1] % 50), 10 + (h[2] % 50), 1]

        def encode_batch(self, texts: list[str], **_kw: Any) -> list[list[int]]:
            return [self.encode(t) for t in texts]

    eng.tokenizer = _FakeTok()  # type: ignore[assignment]
    try:
        v_single = eng.encode_texts("capital of France", is_query=True, mode="cpu", dimensions=512, vector_space="mrl")
        assert v_single.shape == (512,)
        assert abs(float(np.linalg.norm(v_single)) - 1.0) < 1e-4

        v_batch = eng.encode_documents(["alpha doc", "beta doc", "gamma doc"], mode="cpu", dimensions=512, vector_space="mrl")
        assert v_batch.shape == (3, 512)
        assert eng.last_stats is not None and eng.last_stats["cpu_docs"] == 3 and eng.last_stats["gpu_docs"] == 0

        # End-to-end CLI index (IVF + .vpack) & search (dense + hybrid TMM+CC) using this CPU engine!
        corpus_file = tmp_path / "corpus.jsonl"
        rows = [
            {"id": f"doc-{i}", "text": f"specialized term_{i} explanation about topic {i}"}
            for i in range(16)
        ]
        corpus_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        parser = build_emb2_parser()
        # Verify all 3 CLIs expose `index` and `search` subcommands cleanly
        assert build_bge_parser().parse_args(["index", "--input", "a.jsonl", "--output", "out.vpack"]).codec == "l5_r4"
        assert build_pplx_parser().parse_args(["search", "--index", "out.vpack", "hello"]).fusion_mode == "tmm_cc"

        # Build pure-CPU IVF index via CLI
        ivf_out = tmp_path / "cpu_ivf"
        args_idx = parser.parse_args(
            ["index", "--input", str(corpus_file), "--output", str(ivf_out), "--format", "ivf", "--nlist", "4", "--mode", "cpu", "--no-warmup", "--json"]
        )
        # Keep eng alive across calls by stubbing close
        orig_close = eng.close
        eng.close = lambda: None  # type: ignore[method-assign]
        try:
            assert run_index_command(args_idx, lambda _a: eng) == 0
            idx_json = json.loads(capsys.readouterr().out)
            assert idx_json["format"] == "ivf" and idx_json["num_docs"] == 16

            # Search pure-CPU IVF index via CLI with hybrid TMM+CC fusion!
            args_sr = parser.parse_args(
                ["search", "--index", str(ivf_out), "--retrieval-mode", "hybrid", "--fusion-mode", "tmm_cc", "--mode", "cpu", "--top-k", "3", "--no-warmup", "--json", rows[9]["text"]]
            )
            assert run_search_command(args_sr, lambda _a: eng) == 0
            sr_json = json.loads(capsys.readouterr().out)
            assert sr_json["results"][0]["hits"][0]["doc_id"] == "doc-9"
            assert sr_json["results"][0]["hits"][0]["fusion_mode"] == "tmm_cc"

            # Build & search .vpack index via CLI (--no-metal CPU fallback for l5_r4)
            vp_out = tmp_path / "cpu.vpack"
            args_vp = parser.parse_args(
                ["index", "--input", str(corpus_file), "--output", str(vp_out), "--format", "vpack", "--codec", "l5_r4", "--no-metal", "--mode", "cpu", "--no-warmup", "--json"]
            )
            assert run_index_command(args_vp, lambda _a: eng) == 0
            vp_json = json.loads(capsys.readouterr().out)
            assert vp_json["format"] == "vpack" and vp_json["num_docs"] == 16
        finally:
            eng.close = orig_close  # type: ignore[method-assign]
    finally:
        eng.close()


def test_fast_embeddinggemma2_imports_without_mlx() -> None:
    """Prove FastEmbeddingGemma2 engine & CLI import cleanly on Linux x86_64 when `mlx` is absent."""
    code = (
        "import sys; "
        "sys.modules['mlx'] = None; "
        "sys.modules['mlx.core'] = None; "
        "import fast_embeddinggemma_2.engine as e; "
        "import fast_embeddinggemma_2.cli as c; "
        "assert e.mx is None and c.mx is None"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Failed zero-MLX import: {proc.stderr}"


def _make_cpu_emb2_stub(tmp_path: Path, *, with_qr_wproj: bool = True) -> FastEmbeddingGemma2:
    """Create a pure-CPU FastEmbeddingGemma2 stub (0 MLX/GPU) with optional canonical W_proj."""
    synth_enc = Eg2CpuQueryEncoder.from_synthetic(num_layers=2, seed=2026)
    synth_enc._embed_f16 = (np.random.default_rng(77).standard_normal((128, 512)) * 0.02).astype(np.float16)
    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng.dim = 768
    eng.max_dim = 768
    eng.is_mrl_trained = True
    eng.ane_available = False
    eng.cpu_sme_available = False
    eng._gpu = None
    eng._oi_handles = {}
    eng._openinfinity_dir = None
    eng._emb_proj_T32_np = (
        np.ascontiguousarray(np.random.default_rng(314).standard_normal((512, 768)), dtype=np.float32)
        if with_qr_wproj
        else None
    )
    eng._qr_subspace = None
    eng._cpu_query_encoder = synth_enc
    eng.default_mode = "cpu"
    eng.paths = types.SimpleNamespace(home=tmp_path, weights_npz=tmp_path / "missing.npz")  # type: ignore[assignment]

    class _FakeTok:
        bos_id = 2
        eos_id = 1

        def format_document_text(self, text: str, title: str | None = None) -> str:
            return f"title: {title} | text: {text}" if title else text

        def encode(self, text: str, **_kw: Any) -> list[int]:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            return [2, 10 + (h[0] % 50), 10 + (h[1] % 50), 10 + (h[2] % 50), 1]

        def encode_batch(self, texts: list[str], **_kw: Any) -> list[list[int]]:
            return [self.encode(t) for t in texts]

    eng.tokenizer = _FakeTok()  # type: ignore[assignment]
    return eng


def test_cli_hybrid_on_vpack_and_qr512_ivf_vpack_and_search_ivf_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify BUG-8 fixes:
    (1) CLI hybrid on .vpack (CompressedVPackIndex.search_dense dispatch, no AttributeError),
    (2) CLI & HybridRetrievalPipeline on real 512D emb2_q512_qr_v1 IVF & .vpack,
    (3) search_ivf rejecting untagged 512D ndarray on emb2_q512_qr_v1,
    (4) CLI dense_rerank/hybrid_rerank clear fail-fast & wired reranker handling,
    (5) CLI --l5-compand-mode dg_55_75 header round-trip + engine signature wiring.
    """
    eng = _make_cpu_emb2_stub(tmp_path, with_qr_wproj=True)
    orig_close = eng.close
    eng.close = lambda: None  # type: ignore[method-assign]
    try:
        corpus_file = tmp_path / "corpus_qr.jsonl"
        rows = [
            {"id": f"qr-{i}", "text": f"clause_topic_{i} governing provision number {i} for contract review"}
            for i in range(16)
        ]
        corpus_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        parser = build_emb2_parser()

        # 1. Build 512D emb2_q512_qr_v1 IVF index via CLI (default vector_space="auto")
        ivf_qr_dir = tmp_path / "qr_ivf"
        args_ivf = parser.parse_args(
            [
                "index",
                "--input", str(corpus_file),
                "--output", str(ivf_qr_dir),
                "--format", "ivf",
                "--nlist", "4",
                "--mode", "cpu",
                "--no-warmup",
                "--json",
            ]
        )
        assert run_index_command(args_ivf, lambda _a: eng) == 0
        ivf_meta = json.loads(capsys.readouterr().out)
        assert ivf_meta["dim"] == 512
        assert ivf_meta["vector_space"] == EMB2_Q512_QR_VECTOR_SPACE

        # CLI hybrid search on real 512D emb2_q512_qr_v1 IVF (must pass query_vector_space cleanly!)
        args_ivf_hyb = parser.parse_args(
            [
                "search",
                "--index", str(ivf_qr_dir),
                "--retrieval-mode", "hybrid",
                "--fusion-mode", "tmm_cc",
                "--mode", "cpu",
                "--top-k", "3",
                "--no-warmup",
                "--json",
                rows[7]["text"],
            ]
        )
        assert run_search_command(args_ivf_hyb, lambda _a: eng) == 0
        ivf_hyb_out = json.loads(capsys.readouterr().out)
        assert ivf_hyb_out["results"][0]["hits"][0]["doc_id"] == "qr-7"

        # 2. Build 512D emb2_q512_qr_v1 .vpack WITH --l5-compand-mode dg_55_75 (pure CPU, --no-metal!)
        vp_qr_path = tmp_path / "qr_compand.vpack"
        args_vp = parser.parse_args(
            [
                "index",
                "--input", str(corpus_file),
                "--output", str(vp_qr_path),
                "--format", "vpack",
                "--codec", "l5_r4",
                "--l5-compand-mode", "dg_55_75",
                "--no-metal",
                "--mode", "cpu",
                "--no-warmup",
                "--json",
            ]
        )
        assert run_index_command(args_vp, lambda _a: eng) == 0
        vp_meta = json.loads(capsys.readouterr().out)
        assert vp_meta["codec"] == "l5_r4"
        assert vp_meta["l5_compand_mode"] == "dg_55_75"
        assert vp_meta["dim"] == 512
        assert vp_meta["vector_space"] == EMB2_Q512_QR_VECTOR_SPACE

        # Verify .vpack header round-trip on disk preserves l5CompandMode='dg_55_75'
        vp_handle = open_compressed_index(vp_qr_path)
        try:
            assert vp_handle.l5_compand_mode == "dg_55_75"
            assert vp_handle.index.l5_compand_mode == "dg_55_75"
            assert vp_handle.header.get("l5CompandMode") == "dg_55_75"
            assert vp_handle.vector_space == EMB2_Q512_QR_VECTOR_SPACE

            # Direct HybridRetrievalPipeline on CompressedVPackIndex (both raw .index and handle)
            q_qr = eng.encode_texts(
                [rows[11]["text"]],
                is_query=True,
                add_query_prefix=True,
                mode="cpu",
                dimensions=512,
                vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            )
            pipe_vp = HybridRetrievalPipeline(
                dense_index=vp_handle,
                bm25_index=BM25Index([r["text"] for r in rows]),
                doc_texts=[r["text"] for r in rows],
                doc_ids=[r["id"] for r in rows],
                fusion_mode="tmm_cc",
                dense_use_metal=False,
            )
            # Without query_vector_space -> fails closed with ValueError
            with pytest.raises(ValueError, match="Vector space mismatch"):
                pipe_vp.search([rows[11]["text"]], q_qr, k=3, mode="hybrid")
            # With query_vector_space forwarded -> succeeds and finds qr-11!
            top_i, _top_s = pipe_vp.search(
                [rows[11]["text"]],
                q_qr,
                k=3,
                mode="hybrid",
                query_vector_space=EMB2_Q512_QR_VECTOR_SPACE,
            )
            assert int(top_i[0, 0]) == 11
        finally:
            vp_handle.close()

        # CLI hybrid search on .vpack with emb2_q512_qr_v1 + l5_compand_mode=dg_55_75
        args_vp_hyb = parser.parse_args(
            [
                "search",
                "--index", str(vp_qr_path),
                "--retrieval-mode", "hybrid",
                "--fusion-mode", "tmm_cc",
                "--no-metal",
                "--mode", "cpu",
                "--top-k", "3",
                "--no-warmup",
                "--json",
                rows[5]["text"],
            ]
        )
        assert run_search_command(args_vp_hyb, lambda _a: eng) == 0
        vp_hyb_out = json.loads(capsys.readouterr().out)
        assert vp_hyb_out["results"][0]["hits"][0]["doc_id"] == "qr-5"

        # 3. search_ivf rejects untagged 512D ndarray against emb2_q512_qr_v1 (aligning with search_compressed)
        ivf_handle = open_ivf_index(ivf_qr_dir)
        try:
            untagged_512 = l2_normalize_f32(np.random.default_rng(9).standard_normal((2, 512)).astype(np.float32))
            with pytest.raises(ValueError, match="Vector space mismatch"):
                eng.search_ivf(ivf_handle, untagged_512, k=3)
            # Explicitly tagged 512D succeeds
            ti_tag, _ts_tag = eng.search_ivf(
                ivf_handle, untagged_512, k=3, query_vector_space=EMB2_Q512_QR_VECTOR_SPACE
            )
            assert ti_tag.shape == (2, 3)
            # Untagged 768D auto-projects through QR subspace and succeeds
            q_768 = eng.encode_texts(
                [rows[3]["text"]], is_query=True, add_query_prefix=True, mode="cpu", dimensions=768, vector_space="mrl"
            )
            ti_768, _ts_768 = eng.search_ivf(ivf_handle, q_768, k=3)
            assert ti_768.shape == (1, 3)
        finally:
            ivf_handle.close()

        # 4. CLI dense_rerank & hybrid_rerank fail fast with actionable error when no reranker is configured
        engine_called = False

        def _should_not_instantiate(_a: Any) -> Any:
            nonlocal engine_called
            engine_called = True
            return eng

        for rr_mode in ("dense_rerank", "hybrid_rerank"):
            args_rr_fail = parser.parse_args(
                ["search", "--index", str(vp_qr_path), "--retrieval-mode", rr_mode, "--mode", "cpu", rows[2]["text"]]
            )
            with pytest.raises(ValueError, match=r"--reranker"):
                run_search_command(args_rr_fail, _should_not_instantiate)
        assert engine_called is False

        # When a reranker IS supplied, both dense_rerank and hybrid_rerank actually invoke it!
        fake_scorer = _FakePointwiseGenRM()
        rr_fusion = GenRMRerankFusion(fake_scorer, genrm_mode="pointwise", max_rerank=4, prior_weight=0.0)
        args_dense_rr = parser.parse_args(
            [
                "search",
                "--index", str(vp_qr_path),
                "--retrieval-mode", "dense_rerank",
                "--no-metal",
                "--mode", "cpu",
                "--top-k", "3",
                "--json",
                rows[2]["text"],
            ]
        )
        assert run_search_command(args_dense_rr, lambda _a: eng, reranker=rr_fusion) == 0
        dr_out = json.loads(capsys.readouterr().out)
        assert len(fake_scorer.calls) == 1
        assert dr_out["results"][0]["hits"][0]["rerank_decision"] is not None

        # Verify all 3 engines expose l5_compand_mode and all 3 CLI parsers accept --l5-compand-mode & --reranker
        for cls_eng in (FastEmbeddingGemma2, FastBgeSmall, FastPplx):
            assert "l5_compand_mode" in inspect.signature(cls_eng.build_compressed_index).parameters
        for build_p in (build_emb2_parser, build_bge_parser, build_pplx_parser):
            p = build_p()
            assert p.parse_args(["index", "--input", "a.jsonl", "--output", "o.vpack", "--l5-compand-mode", "dg_55_75"]).l5_compand_mode == "dg_55_75"
            assert p.parse_args(["search", "--index", "o.vpack", "--reranker", "genrm_choice", "q"]).reranker == "genrm_choice"
    finally:
        eng.close = orig_close  # type: ignore[method-assign]
        eng.close()


def test_fast_embeddinggemma2_pyproject_mlx_platform_marker() -> None:
    """Verify fast-embeddinggemma-2/pyproject.toml gates mlx to darwin+arm64 for clean Linux x86_64 installs."""
    pyproject_path = Path(__file__).resolve().parents[2] / "fast-embeddinggemma-2" / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    deps = list(data["project"]["dependencies"])
    mlx_deps = [d for d in deps if d.strip().lower().startswith("mlx")]
    assert mlx_deps == ["mlx>=0.32.4; sys_platform == 'darwin' and platform_machine == 'arm64'"]


def test_genrm_choice_simplex_hit1_thresholds_and_hybrid_margin_clamp_and_bypass_guard() -> None:
    """Verify:
    - GenRMRerankFusion(genrm_mode='choice') preserves Hit@1 & avoids false low_confidence on (K+1) simplex,
    - GenRMRerankFusion(genrm_mode='pointwise') stays 100% unchanged,
    - hybrid_rerank clamps dense_top_k to margin_gap_rank + 1,
    - allow_hybrid_r1_agree_bypass=False disables d_top1 == b_top1 == fused_top1 bypass.
    """
    # 1. Choice mode on K=8 + None (9-way simplex): gold sits at Stage-1 rank pos=4 with prob=0.34,
    #    Stage-1 rank-1 distractor at pos=0 has prob=0.12, none_prob=0.08.
    def _choice_logit_gold(_prompts, _sys, _suf, _vars):
        # [c0..c7, None] sums to 1.0
        return [[0.12, 0.07, 0.07, 0.07, 0.34, 0.07, 0.07, 0.11, 0.08]]

    choice_fusion = GenRMRerankFusion(
        GenRMScorer(logit_scorer=_choice_logit_gold),
        genrm_mode="choice",
        include_none=True,
        max_rerank=8,
    )
    assert choice_fusion.prior_weight <= 0.15
    cands = [{"id": f"c{i}", "doc_idx": i, "label": f"Doc {i}", "text": f"Passage {i}"} for i in range(8)]
    ranked = choice_fusion.rerank(query="Find gold clause", candidates=cands, limit=8)
    assert ranked[0]["id"] == "c4"
    assert ranked[0]["genrmScore"] == pytest.approx(0.34, abs=1e-6)
    assert ranked[0]["rerankDecision"] == "high_confidence"

    # No-Gold query (none_prob=0.65 dominates) MUST still classify top candidate as low_confidence!
    def _choice_logit_nogold(_prompts, _sys, _suf, _vars):
        return [[0.06, 0.05, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.65]]

    choice_nogold = GenRMRerankFusion(
        GenRMScorer(logit_scorer=_choice_logit_nogold),
        genrm_mode="choice",
        include_none=True,
        max_rerank=8,
    )
    ranked_ng = choice_nogold.rerank(query="Unanswerable query", candidates=cands, limit=8)
    assert ranked_ng[0]["rerankDecision"] == "low_confidence"

    # Pointwise mode remains 100% unchanged (prior_weight=0.35, raw 0.34 < 0.35 -> low_confidence).
    pw_fusion = GenRMRerankFusion(lambda _q, cs: [0.34] + [0.10] * (len(cs) - 1), genrm_mode="pointwise")
    assert pw_fusion.prior_weight == pytest.approx(0.35)
    pw_ranked = pw_fusion.rerank(query="Pointwise test", candidates=cands[:4], limit=4)
    assert pw_ranked[0]["rerankDecision"] == "low_confidence"

    # Inside HybridRetrievalPipeline with default rerank_prior_weight=0.25 and raw GenRMScorer in choice mode:
    n_docs, dim = 8, 16
    docs = [f"contract provision section {i} details" for i in range(n_docs)]
    vecs = np.zeros((n_docs, dim), dtype=np.float32)
    for i in range(n_docs):
        vecs[i, 0] = 0.99 - 0.01 * i
        vecs[i, min(i + 1, dim - 1)] = float(np.sqrt(max(0.0, 1.0 - vecs[i, 0] ** 2)))
    vecs = l2_normalize_f32(vecs)
    q_vec = np.zeros((1, dim), dtype=np.float32)
    q_vec[0, 0] = 1.0
    pipe_choice = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs, mode="fp32"),
        bm25_index=BM25Index(docs),
        doc_texts=docs,
        doc_ids=[f"c{i}" for i in range(n_docs)],
        reranker=GenRMScorer(logit_scorer=_choice_logit_gold),
        rerank_top_k=8,
        rerank_prior_weight=0.25,
        genrm_mode="choice",
        fusion_mode="tmm_cc",
    )
    hits_choice = pipe_choice.search_detailed(["contract provision"], q_vec, k=8, mode="hybrid_rerank")
    assert hits_choice[0][0].doc_idx == 4
    assert hits_choice[0][0].rerank_decision == "high_confidence"

    # 2. Verify hybrid_rerank margin_gap_rank + 1 clamp & allow_hybrid_r1_agree_bypass=False guard
    seen_dense_ks: list[int] = []
    d_idx_obj = CompactRetrievalIndex(vecs, mode="fp32")
    orig_search = d_idx_obj.search

    def _spy_k(q_arr: np.ndarray, *, k: int = 10, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        seen_dense_ks.append(int(k))
        return orig_search(q_arr, k=k, **kwargs)

    d_idx_obj.search = _spy_k  # type: ignore[method-assign]
    scorer_bypass = _FakePointwiseGenRM()
    docs_cuad = [
        "quantum photon polarization agreement",
        "clause one boilerplate",
        "clause two TARGET_HIT",
        "clause three boilerplate",
        "clause four boilerplate",
        "clause five boilerplate",
    ]
    vecs_cuad = np.zeros((len(docs_cuad), dim), dtype=np.float32)
    vecs_cuad[0, 0] = 1.0
    for i in range(1, len(docs_cuad)):
        vecs_cuad[i, i] = 1.0
    d_cuad = CompactRetrievalIndex(vecs_cuad, mode="fp32")
    orig_cuad_search = d_cuad.search
    d_cuad.search = lambda q_arr, *, k=10, **kw: (seen_dense_ks.append(int(k)) or orig_cuad_search(q_arr, k=k, **kw))  # type: ignore[method-assign]

    # With allow_hybrid_r1_agree_bypass=True and dense_top_k=2 < margin_gap_rank+1=5 -> clamps dense k to 5!
    pipe_clamp = HybridRetrievalPipeline(
        dense_index=d_cuad,
        bm25_index=BM25Index(docs_cuad),
        doc_texts=docs_cuad,
        reranker=GenRMRerankFusion(scorer_bypass, genrm_mode="pointwise", max_rerank=2, prior_weight=0.0),
        dense_top_k=2,
        bm25_top_k=2,
        rerank_top_k=2,
        rerank_margin_threshold=0.25,
        margin_gap_rank=4,
        allow_hybrid_r1_agree_bypass=True,
    )
    h_byp = pipe_clamp.search_detailed(["quantum photon polarization"], vecs_cuad[0:1], k=2, mode="hybrid_rerank")
    assert seen_dense_ks[-1] == 5
    assert h_byp[0][0].rerank_decision == "margin_bypass"
    assert len(scorer_bypass.calls) == 0

    # With allow_hybrid_r1_agree_bypass=False -> bypass disabled, reranker IS invoked even when d_top1==b_top1==fused_top1!
    pipe_no_byp = HybridRetrievalPipeline(
        dense_index=CompactRetrievalIndex(vecs_cuad, mode="fp32"),
        bm25_index=BM25Index(docs_cuad),
        doc_texts=docs_cuad,
        reranker=GenRMRerankFusion(scorer_bypass, genrm_mode="pointwise", max_rerank=3, prior_weight=0.0),
        dense_top_k=3,
        bm25_top_k=3,
        rerank_top_k=3,
        rerank_margin_threshold=0.25,
        margin_gap_rank=4,
        allow_hybrid_r1_agree_bypass=False,
    )
    h_nobyp = pipe_no_byp.search_detailed(["quantum photon polarization"], vecs_cuad[0:1], k=3, mode="hybrid_rerank")
    assert len(scorer_bypass.calls) == 1
    assert h_nobyp[0][0].rerank_decision != "margin_bypass"
