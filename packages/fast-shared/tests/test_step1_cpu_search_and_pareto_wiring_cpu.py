"""Pure-CPU regression tests for Step 1 wiring:
- fs-83k9: Pareto margin+consensus rerank bypass (hybrid_rerank & dense_rerank) + batched pointwise/choice GenRM
- vpack_ivf wired into retrieval_index (build_ivf_index / save_ivf_index / open_ivf_index) & HybridRetrievalPipeline
- Route 1 Eg2CpuQueryEncoder wired into FastEmbeddingGemma2 (mode='cpu', zero MLX)
- fs-rpto: embedding CLI `index` / `search` commands (l5_r4, IVF, TMM+CC, emb2_q512_qr_v1 default)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

from fast_bge_small.cli import build_parser as build_bge_parser
from fast_embeddinggemma_2.cli import build_parser as build_emb2_parser
from fast_embeddinggemma_2.engine import FastEmbeddingGemma2
from fast_pplx.cli import build_parser as build_pplx_parser
from fast_shared.cli_common import run_index_command, run_search_command
from fast_shared.eg2_cpu_query import Eg2CpuQueryEncoder
from fast_shared.hybrid_retrieval import BM25Index, GenRMRerankFusion, HybridRetrievalPipeline
from fast_shared.retrieval_index import (
    CompactRetrievalIndex,
    build_ivf_index,
    open_ivf_index,
    save_ivf_index,
)
from fast_shared.vpack_compressed import l2_normalize_f32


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
