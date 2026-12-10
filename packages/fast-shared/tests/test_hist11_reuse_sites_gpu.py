"""Guarded Metal GPU bit-exact parity tests for `Hist11Exact` reuse across all 4 sites (`fs-bua3`)."""

from __future__ import annotations

import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared import chunked_head as ch
from fast_shared import grammar as gr
from fast_shared import topk_metal as tm
from fast_shared import vpack_compressed as vc

_SKIP_GPU = os.environ.get("FAST_SILICON_CPU_ONLY") == "1" or not mx.metal.is_available()
pytestmark = pytest.mark.skipif(_SKIP_GPU, reason="Requires Apple Silicon Metal GPU")


@pytest.fixture(autouse=True)
def _gpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    mx.random.seed(20261210)
    try:
        yield
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_default_device(prev)


def _float_to_ord32_np(x: np.ndarray) -> np.ndarray:
    raw = x.astype(np.float32, copy=False).view(np.uint32).copy()
    is_nan = np.isnan(x)
    raw[raw == 0x80000000] = 0
    ord32 = np.where((raw & 0x80000000) != 0, ~raw, raw | 0x80000000)
    ord32[is_nan] = 0xFFFFFFFF
    return ord32


def _assert_bit_exact_topk_set(scores_np: np.ndarray, idx_np: np.ndarray, k: int) -> None:
    assert idx_np.shape == (scores_np.shape[0], k)
    for i in range(scores_np.shape[0]):
        row_idx = idx_np[i]
        assert len(set(row_idx.tolist())) == k
        assert int(np.min(row_idx)) >= 0 and int(np.max(row_idx)) < scores_np.shape[1]
        ord32 = _float_to_ord32_np(scores_np[i])
        kth = int(np.partition(ord32, -k)[-k])
        strict_must = set(np.flatnonzero(ord32 > kth).tolist())
        got_set = set(row_idx.tolist())
        assert strict_must.issubset(got_set)
        assert int(np.min(ord32[row_idx])) >= kth


def _make_adversarial_matrix(n_rows: int, n_cols: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sc = (rng.standard_normal((n_rows, n_cols)).astype(np.float32) * 3.0)
    sc[0, :] = 1.25  # all-equal constant tie row
    sc[1, :] = 0.0
    sc[1, ::2] = -0.0  # signed-zero mix
    sc[2, :] = np.linspace(1.0, 1.0004, n_cols, dtype=np.float32)  # >1024 distinct in one FP16 bin (radix fallback)
    rng.shuffle(sc[2, :])
    sc[3, :] = rng.uniform(70000.0, 1e8, size=n_cols).astype(np.float32)  # >65504 bin 2047 overflow
    sc[3, 7] = np.inf
    sc[3, 19] = -np.inf
    sc[4, 11] = np.nan
    sc[4, 513] = np.nan
    sc[4, 1021] = np.inf
    return sc


def test_vpack_compressed_search_dense_hist11_metal_parity_gpu(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact GPU parity across all 3 `search_dense` Metal Top-K branches & adversarial rows."""
    # 1. Direct adversarial parity on unaligned N=2051 (R=64) and batched N=8195 (R=16)
    for n_rows, n_cols, k_eff in ((64, 2051, 64), (16, 8195, 100)):
        sc_np = _make_adversarial_matrix(n_rows, n_cols, seed=n_rows + n_cols)
        sc_mx = mx.array(sc_np, dtype=mx.float32)  # guard: allow-fp32
        got = vc._select_topk_indices_2d_metal(mx, sc_mx, k_eff, out_dtype=mx.int32)
        mx.eval(got)
        got_np = np.asarray(got, dtype=np.int32)
        _assert_bit_exact_topk_set(sc_np, got_np, k_eff)
        assert {11, 513, 1021}.issubset(set(got_np[4].tolist()))

    # 2. Full CompressedVPackIndex.search_dense E2E parity (l5_r4, N=8192, D=256, Q=16 & Q=1)
    rng = np.random.default_rng(42)
    n_docs, dim = 8192, 256
    docs = vc.l2_normalize_f32(rng.standard_normal((n_docs, dim)).astype(np.float32))
    queries = vc.l2_normalize_f32(rng.standard_normal((16, dim)).astype(np.float32))
    vpath = tmp_path / "parity_l5.vpack"
    vc.write_vpack_v3(vpath, docs, codec="l5_r4", include_rerank_fp16=True, use_metal=True)

    with vc.open_vpack_v3(vpath) as handle:
        idx = handle.index
        # Compare Hist11Exact enabled vs forced stock argpartition across all 3 branches
        for rr_top_r, include_rr in ((100, True), (100, False), (n_docs, True)):
            saved_rr = idx.rerank_fp16
            saved_rr_mx = idx._mlx_cache.get("rerank_fp16")
            if not include_rr:
                idx.rerank_fp16 = None
                idx._mlx_cache.pop("rerank_fp16", None)
            try:
                i_h11, s_h11 = idx.search_dense(queries, k=10, rerank_top_r=rr_top_r, use_metal=True)
                with monkeypatch.context() as mp:
                    mp.setattr(tm, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
                    i_ref, s_ref = idx.search_dense(queries, k=10, rerank_top_r=rr_top_r, use_metal=True)
                assert np.array_equal(i_h11, i_ref)
                assert np.allclose(s_h11, s_ref, atol=0.0, rtol=0.0)
            finally:
                idx.rerank_fp16 = saved_rr
                if saved_rr_mx is not None:
                    idx._mlx_cache["rerank_fp16"] = saved_rr_mx

        # Verify Q==1 strictly bypasses Hist11Exact on GPU
        h11_calls = 0
        orig_h11 = tm.hist11_fp16bin_topk_f32_metal

        def _count_h11(*a: Any, **kw: Any) -> Any:
            nonlocal h11_calls
            h11_calls += 1
            return orig_h11(*a, **kw)

        monkeypatch.setattr(tm, "hist11_fp16bin_topk_f32_metal", _count_h11)
        idx.search_dense(queries[:1], k=10, rerank_top_r=100, use_metal=True)
        assert h11_calls == 0
        idx.search_dense(queries, k=10, rerank_top_r=100, use_metal=True)
        assert h11_calls == 1


def test_grammar_gather_topk_hist11_metal_parity_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `grammar.gather_topk_stats_mlx` exact Metal GPU parity (normal, ties, NaN, +-inf) & B==1 bypass."""
    lg_np = _make_adversarial_matrix(16, 8195, seed=99)
    # Rows 5..15: peaked realistic LLM logits with deliberate exact ties
    rng = np.random.default_rng(101)
    lg_np[5:, :] = rng.normal(loc=-8.0, scale=0.6, size=(11, 8195)).astype(np.float32)
    for r in range(5, 16):
        lg_np[r, 30 + r] = 6.2
        lg_np[r, 400 + r] = 5.4
        lg_np[r, 900 + r] = 5.4

    lg_mx = mx.array(lg_np, dtype=mx.float32)  # guard: allow-fp32
    got = gr.gather_topk_stats_mlx(lg_mx, temperature=0.6, top_k=128)
    assert got is not None
    ti_h, tv_h, lse_h = got
    _assert_bit_exact_topk_set(lg_np, ti_h.astype(np.int32), 128)
    assert {11, 513, 1021}.issubset(set(ti_h[4].tolist()))
    assert bool(np.isnan(tv_h[4]).any())

    with monkeypatch.context() as mp:
        mp.setattr(tm, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
        ref = gr.gather_topk_stats_mlx(lg_mx, temperature=0.6, top_k=128)
    assert ref is not None
    ti_r, tv_r, lse_r = ref
    assert np.allclose(lse_h[5:], lse_r[5:], atol=0.0, rtol=0.0)
    nto = np.arange(8195, dtype=np.int64)
    for r in range(5, 16):
        for seed in range(5):
            assert gr.try_sample_topk_row(
                ti_h[r], tv_h[r], float(lse_h[r]), nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(seed)
            ) == gr.try_sample_topk_row(
                ti_r[r], tv_r[r], float(lse_r[r]), nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(seed)
            )


    # Verify B==1 strictly bypasses Hist11Exact on GPU while B==16 routes through it
    h11_calls = 0
    orig_h11 = tm.hist11_fp16bin_topk_f32_metal

    def _count_h11(*a: Any, **kw: Any) -> Any:
        nonlocal h11_calls
        h11_calls += 1
        return orig_h11(*a, **kw)

    monkeypatch.setattr(tm, "hist11_fp16bin_topk_f32_metal", _count_h11)
    assert gr.gather_topk_stats_mlx(lg_mx[:1], temperature=0.6, top_k=128) is not None
    assert h11_calls == 0
    assert gr.gather_topk_stats_mlx(lg_mx, temperature=0.6, top_k=128) is not None
    assert h11_calls == 1


def test_chunked_dynamic_kl_and_playbook_teacher_hist11_metal_parity_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `chunked_dynamic_kl_loss` & `extract_teacher_topk_logits` exact Metal GPU parity & T==1 bypass."""
    from fast_gemma4 import playbook_compiler as pc

    d_model = 64
    v_dim = 8192

    # 1. FP32 head (tie-free continuous logits): loss & dh gradient must match to < 1e-6!
    head_f32 = nn.Linear(d_model, v_dim, bias=False)
    head_f32.weight = (mx.random.normal((v_dim, d_model)) * (1.0 / math.sqrt(d_model))).astype(mx.float32)  # guard: allow-fp32
    h_f32 = (mx.random.normal((65, d_model)) * 0.5).astype(mx.float32)  # guard: allow-fp32
    ht_f32 = (mx.random.normal((65, d_model)) * 0.5).astype(mx.float32)  # guard: allow-fp32
    zt_f32 = head_f32(ht_f32)
    t_lse_f32 = mx.logsumexp(zt_f32, axis=-1)
    t_ids_f32 = mx.argpartition(zt_f32, kth=-20, axis=-1)[:, -20:].astype(mx.int32)
    t_probs_f32 = mx.exp(mx.take_along_axis(zt_f32, t_ids_f32, axis=-1) - t_lse_f32[:, None])
    mx.eval(head_f32.weight, h_f32, ht_f32, t_lse_f32, t_ids_f32, t_probs_f32)

    loss_h32, dh_h32 = mx.value_and_grad(
        lambda hx: ch.chunked_dynamic_kl_loss(
            head_f32, hx, ht_f32, t_lse_f32, t_ids_f32, t_probs_f32, k_cand=20, chunk_size=64, softcap=30.0
        )
    )(h_f32)
    with monkeypatch.context() as mp:
        mp.setattr(ch, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
        loss_r32, dh_r32 = mx.value_and_grad(
            lambda hx: ch.chunked_dynamic_kl_loss(
                head_f32, hx, ht_f32, t_lse_f32, t_ids_f32, t_probs_f32, k_cand=20, chunk_size=64, softcap=30.0
            )
        )(h_f32)
    mx.eval(loss_h32, dh_h32, loss_r32, dh_r32)
    assert abs(float(loss_h32.item()) - float(loss_r32.item())) < 1e-6
    assert float(mx.max(mx.abs(dh_h32 - dh_r32)).item()) < 1e-6

    # 2. BF16 head: verify Hist11Exact matches exact student top-20 set on BF16 logits (which have
    # 7-bit mantissa ties at the 20th boundary) and verify T==1 strictly bypasses while T=65 hits once!
    head = nn.Linear(d_model, v_dim, bias=False)
    head.weight = head_f32.weight.astype(mx.bfloat16)
    h = h_f32.astype(mx.bfloat16)
    h_t = ht_f32.astype(mx.bfloat16)
    zt = head(h_t).astype(mx.float32)  # guard: allow-fp32
    t_lse = mx.logsumexp(zt, axis=-1)
    t_ids = mx.argpartition(zt, kth=-20, axis=-1)[:, -20:].astype(mx.int32)
    t_probs = mx.exp(mx.take_along_axis(zt, t_ids, axis=-1) - t_lse[:, None])
    mx.eval(head.weight, h, h_t, t_lse, t_ids, t_probs)

    # Confirm bit-exact top-20 selection on the exact softcapped BF16->FP32 student logits
    z_bf16_sc = mx.tanh(head(h[:64]).astype(mx.float32) * (1.0 / 30.0)) * 30.0  # guard: allow-fp32
    s_ids_h11 = tm.hist11_fp16bin_topk_f32_metal(z_bf16_sc, k=20)
    mx.eval(z_bf16_sc, s_ids_h11)
    _assert_bit_exact_topk_set(np.asarray(z_bf16_sc, dtype=np.float32), np.asarray(s_ids_h11, dtype=np.int32), 20)

    # Verify T==1 strictly bypasses Hist11Exact and T=65 (chunk 64 + tail 1) invokes it exactly once
    ch_calls = 0
    orig_ch_h11 = ch.hist11_fp16bin_topk_f32_metal

    def _count_ch_h11(*a: Any, **kw: Any) -> Any:
        nonlocal ch_calls
        ch_calls += 1
        return orig_ch_h11(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(ch, "hist11_fp16bin_topk_f32_metal", _count_ch_h11)
        l1, g1 = mx.value_and_grad(
            lambda hx: ch.chunked_dynamic_kl_loss(
                head, hx, h_t[:1], t_lse[:1], t_ids[:1], t_probs[:1], k_cand=20, chunk_size=64, softcap=30.0
            )
        )(h[:1])
        mx.eval(l1, g1)
        assert ch_calls == 0
        loss_h, dh_h = mx.value_and_grad(
            lambda hx: ch.chunked_dynamic_kl_loss(
                head, hx, h_t, t_lse, t_ids, t_probs, k_cand=20, chunk_size=64, softcap=30.0
            )
        )(h)
        mx.eval(loss_h, dh_h)
        assert ch_calls == 1

    with monkeypatch.context() as mp:
        mp.setattr(ch, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
        loss_r, dh_r = mx.value_and_grad(
            lambda hx: ch.chunked_dynamic_kl_loss(
                head, hx, h_t, t_lse, t_ids, t_probs, k_cand=20, chunk_size=64, softcap=30.0
            )
        )(h)
    mx.eval(loss_r, dh_r)
    assert abs(float(loss_h.item()) - float(loss_r.item())) < 1e-4
    assert float(mx.max(mx.abs(dh_h.astype(mx.float32) - dh_r.astype(mx.float32))).item()) < 5e-4  # guard: allow-fp32

    # 3. Playbook teacher top-K extraction (chunk 0 c=64 uses Hist11Exact, tail c=1 bypasses)
    class _ZeroLayerGpuMock:
        num_layers = 0
        window_size = 128
        softcap = 30.0
        eps = 1e-6
        act_dtype = mx.bfloat16
        layers: list[dict[str, Any]] = []

        def __init__(self) -> None:
            emb = nn.Embedding(v_dim, d_model)
            emb.weight = head.weight
            self.embed_tokens = emb
            self.lm_head = emb
            self.embed_scale = mx.array(math.sqrt(d_model), dtype=mx.bfloat16)
            self.norm_w = mx.ones((d_model,), dtype=mx.bfloat16)

        def _compute_embed_and_pli(self, toks: mx.array) -> tuple[mx.array, mx.array | None]:
            return self.embed_tokens(toks) * self.embed_scale, None

    model = _ZeroLayerGpuMock()
    full_ids = np.random.default_rng(77).integers(0, v_dim, size=4 + 65).tolist()

    pc_calls = 0
    orig_pc_h11 = pc.hist11_fp16bin_topk_f32_metal

    def _count_pc_h11(*a: Any, **kw: Any) -> Any:
        nonlocal pc_calls
        pc_calls += 1
        return orig_pc_h11(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(pc, "hist11_fp16bin_topk_f32_metal", _count_pc_h11)
        pc.extract_teacher_topk_logits(model, full_ids[:5], prompt_len=4, top_k=32, chunk_size=64)
        assert pc_calls == 0  # T == 1 strictly bypasses Hist11Exact
        out_h = pc.extract_teacher_topk_logits(model, full_ids, prompt_len=4, top_k=32, chunk_size=64)
        assert pc_calls == 1  # chunk 0 (c=64) uses Hist11Exact, tail chunk (c=1) bypasses

    with monkeypatch.context() as mp:
        mp.setattr(pc, "should_use_hist11_topk_metal", lambda *_a, **_kw: False)
        out_r = pc.extract_teacher_topk_logits(model, full_ids, prompt_len=4, top_k=32, chunk_size=64)
    # Sorted descending probability vectors must match bit-for-bit; allow tie-permutation among equal-prob IDs.
    assert np.allclose(out_h["topk_probs"], out_r["topk_probs"], atol=1e-6, rtol=1e-6)
    assert bool(np.all(out_h["topk_probs"][:, :-1] >= out_h["topk_probs"][:, 1:] - 1e-7))
    for r in range(out_h["topk_ids"].shape[0]):
        assert len(set(out_h["topk_ids"][r].tolist())) == 32
        strict_p = out_r["topk_probs"][r] > out_r["topk_probs"][r, -1]
        assert set(out_r["topk_ids"][r, strict_p].tolist()).issubset(set(out_h["topk_ids"][r].tolist()))
    assert abs(out_h["gold_nll"] - out_r["gold_nll"]) < 1e-6
    assert abs(out_h["mean_topk_mass"] - out_r["mean_topk_mass"]) < 1e-6
