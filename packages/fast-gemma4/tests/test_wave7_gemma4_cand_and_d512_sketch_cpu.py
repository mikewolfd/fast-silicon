"""Regression tests for `FastGemma4Model` `O(K)` candidate head (`fs-9pxn`) and `D=512` SketchKV wiring (`fs-ivu0`)."""

from __future__ import annotations

import os
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_gemma4.kernels import quantize_kv_pair_i8
from fast_gemma4.model import FastGemma4Model
from fast_gemma4.speculative import _pick_valid_token_safe
from fast_shared.kv_sketch import SketchKVCacheD512


def _make_stub_model_for_cand(full_head: nn.Module, hidden_size: int, softcap: float = 30.0) -> FastGemma4Model:
    m = FastGemma4Model.__new__(FastGemma4Model)
    m.hidden_size = hidden_size
    m.softcap = softcap
    m.embed_tokens = full_head
    m._full_lm_head = full_head
    m.remapper = object()
    return m


def _make_stub_model_for_sketch(
    *,
    n_q_full: int = 8,
    n_kv_full: int = 2,
    n_q_swa: int = 8,
    n_kv_swa: int = 1,
    kv_i8: bool = False,
) -> FastGemma4Model:
    m = FastGemma4Model.__new__(FastGemma4Model)
    m.window_size = 512
    m.kv_i8 = kv_i8
    m.act_dtype = mx.bfloat16
    m.vec4_reduce = False
    m.full_head_dim = 512
    m.n_q_heads = n_q_swa
    m.n_kv_heads = n_kv_swa
    m.first_kv_shared = 2
    m.layers = [
        {"is_full": False, "is_shared": False, "prev_kv": 0, "head_dim": 256, "n_q_heads": n_q_swa, "n_kv_heads": n_kv_swa},
        {"is_full": True, "is_shared": False, "prev_kv": 1, "head_dim": 512, "n_q_heads": n_q_full, "n_kv_heads": n_kv_full},
        {"is_full": True, "is_shared": True, "prev_kv": 1, "head_dim": 512, "n_q_heads": n_q_full, "n_kv_heads": n_kv_full},
    ]
    return m


def _empty_prefix_kv(m: FastGemma4Model, l_sys: int = 0) -> dict[str, object]:
    alloc = max(16, int(l_sys))
    k_sys = []
    v_sys = []
    for i in range(m.first_kv_shared):
        l = m.layers[i]
        k_sys.append(mx.zeros((alloc, l["n_kv_heads"], l["head_dim"]), dtype=mx.bfloat16))
        v_sys.append(mx.zeros((alloc, l["n_kv_heads"], l["head_dim"]), dtype=mx.bfloat16))
    mx.eval(*k_sys, *v_sys)
    return {"l_sys": l_sys, "k_sys": k_sys, "v_sys": v_sys}


# ---------------------------------------------------------------------------
# 1. `fs-9pxn` Part 2: `FastGemma4Model.compute_candidate_vocab_logits_1d`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("apply_softcap", [True, False])
def test_compute_candidate_vocab_logits_1d_matches_full_head_uma_and_gpu(
    quantized: bool,
    apply_softcap: bool,
) -> None:
    rng = np.random.default_rng(20261207 + int(quantized) * 17 + int(apply_softcap) * 3)
    vocab_size, hidden = 512, 128
    w_np = (rng.standard_normal((vocab_size, hidden)) * 0.25).astype(np.float32)
    emb = nn.Embedding(vocab_size, hidden)
    emb.weight = mx.array(w_np, dtype=mx.bfloat16)
    head: nn.Module = emb.to_quantized(group_size=64, bits=4, mode="affine") if quantized else emb
    mx.eval(head.parameters())

    model = _make_stub_model_for_cand(head, hidden_size=hidden, softcap=30.0)
    x_row = mx.array((rng.standard_normal((hidden,)) * 0.5).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_row)

    full_logits = model.compute_full_vocab_logits_1d(x_row, apply_softcap=apply_softcap)

    # Small K (<= 64) exercises zero-copy UMA CPU path; K=96 exercises GPU O(K) MLX path
    for k_sz in (1, 12, 64, 96):
        cids = rng.choice(vocab_size, size=k_sz, replace=False).astype(np.int32)
        cand_logits = model.compute_candidate_vocab_logits_1d(x_row, cids, apply_softcap=apply_softcap)
        assert cand_logits.dtype == np.float32
        assert cand_logits.shape == (k_sz,)
        tol = 5e-2 if quantized else 2e-2
        np.testing.assert_allclose(cand_logits, full_logits[cids], rtol=1e-2, atol=tol)


def test_compute_candidate_vocab_logits_1d_edge_cases_and_negative_strides() -> None:
    rng = np.random.default_rng(77)
    vocab_size, hidden = 256, 128
    emb = nn.Embedding(vocab_size, hidden)
    emb.weight = mx.array((rng.standard_normal((vocab_size, hidden)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    q_head = emb.to_quantized(group_size=64, bits=4, mode="affine")
    mx.eval(q_head.parameters())

    model = _make_stub_model_for_cand(q_head, hidden_size=hidden, softcap=30.0)
    x_row = mx.array(rng.standard_normal((hidden,)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_row)
    full_logits = model.compute_full_vocab_logits_1d(x_row, apply_softcap=True)

    # Empty candidates
    empty = model.compute_candidate_vocab_logits_1d(x_row, np.array([], dtype=np.int32))
    assert empty.shape == (0,) and empty.dtype == np.float32

    # All out-of-bounds
    oob = model.compute_candidate_vocab_logits_1d(x_row, np.array([-3, vocab_size, vocab_size + 99], dtype=np.int32))
    assert np.all(np.isneginf(oob))

    # Mixed OOB + duplicates (UMA small-K path)
    mixed = np.array([-1, 7, 42, 7, vocab_size + 5, 42], dtype=np.int32)
    out_mixed = model.compute_candidate_vocab_logits_1d(x_row, mixed)
    assert np.isneginf(out_mixed[0]) and np.isneginf(out_mixed[4])
    assert out_mixed[1] == out_mixed[3] and out_mixed[2] == out_mixed[5]
    np.testing.assert_allclose(out_mixed[[1, 2]], full_logits[[7, 42]], rtol=1e-2, atol=5e-2)

    # Negative-strided NumPy view (> 64 unique IDs -> GPU MLX path exercises DLPack stride guard)
    rev_ids = np.arange(10, 110, dtype=np.int32)[::-1]
    assert rev_ids.strides[0] < 0
    out_rev = model.compute_candidate_vocab_logits_1d(x_row, rev_ids)
    np.testing.assert_allclose(out_rev, full_logits[rev_ids], rtol=1e-2, atol=5e-2)


def test_pick_valid_token_safe_end_to_end_uses_gemma4_candidate_head() -> None:
    vocab_size, hidden = 256, 128
    w = np.zeros((vocab_size, hidden), dtype=np.float32)
    w[150] = 2.0
    w[200] = -2.0
    emb = nn.Embedding(vocab_size, hidden)
    emb.weight = mx.array(w, dtype=mx.bfloat16)
    mx.eval(emb.weight)

    model = _make_stub_model_for_cand(emb, hidden_size=hidden, softcap=30.0)
    x_row = mx.ones((hidden,), dtype=mx.bfloat16)
    mx.eval(x_row)

    class _ProbeGrammar:
        def pick_valid_token(
            self,
            matcher,
            logits_1d,
            argmax_j,
            *,
            temperature=0.0,
            top_p=1.0,
            rng=None,
            fallback_to_full_vocab=False,
            full_logits_1d=None,
            full_candidate_logits_fn=None,
        ):
            assert fallback_to_full_vocab is True
            assert callable(full_candidate_logits_fn)
            cands = np.array([200, 150], dtype=np.int32)
            scores = full_candidate_logits_fn(cands)
            return int(cands[int(np.argmax(scores))]), True

    with mock.patch.object(
        FastGemma4Model,
        "compute_full_vocab_logits_1d",
        side_effect=AssertionError("full 262K vocab scan must not run when O(K) callback succeeds"),
    ):
        tok, fell = _pick_valid_token_safe(
            _ProbeGrammar(),
            model,
            object(),
            np.zeros((8,), dtype=np.float32),
            0,
            x_row_mx=x_row,
        )
    assert tok == 150 and fell is True


# ---------------------------------------------------------------------------
# 2. `fs-ivu0` Part 2: `D=512` `SketchKVCacheD512` slot wiring + `ns_full=32`
# ---------------------------------------------------------------------------


def test_make_slot_cache_sketch_validation_and_sdpa_ns_full_tuning() -> None:
    m = _make_stub_model_for_sketch(n_q_full=16, n_kv_full=2)
    pkv = _empty_prefix_kv(m, l_sys=0)

    # k < 512 must be rejected (k=256 failed MQAR recall on Gemma-4 D=512)
    with pytest.raises(ValueError, match=">= 512"):
        m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640, kv_sketch_k=256)

    # Default (kv_sketch_k=None): zero sketch overhead attached
    c_off = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640)
    assert c_off["kv_sketch_k"] is None
    assert "sketches" not in c_off["layers"][0]
    assert "sketches" not in c_off["layers"][1]

    # Opt-in kv_sketch_k=512: attached ONLY to KV-owning D=512 global layer (layer 1), NOT SWA D=256 (layer 0)
    c_on = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640, kv_sketch_k=512, kv_sketch_min_seq_len=550)
    assert c_on["kv_sketch_k"] == 512
    assert c_on["kv_sketch_min_seq_len"] == 550
    assert "sketches" not in c_on["layers"][0]
    assert len(c_on["layers"][1]["sketches"]) == 2
    assert isinstance(c_on["layers"][1]["sketches"][0], SketchKVCacheD512)

    # ns_full=32 kicks in ONLY at B=1, total_full_cap >= 16384, full_head_dim >= 512
    ns_swa_short, ns_full_short, _, _ = m._get_sdpa_meta(c_off, rows_cur=1)
    assert ns_swa_short == 4 and ns_full_short == 8

    c_long_meta = {
        "l_sys": 0,
        "swa_cap": 512,
        "doc_cap_full": 16384,
        "full_cap": 16400,
        "meta_cache": {},
    }
    _, ns_full_b1, _, meta_full_b1 = m._get_sdpa_meta(c_long_meta, rows_cur=1)
    _, ns_full_b2, _, _ = m._get_sdpa_meta(c_long_meta, rows_cur=2)
    assert ns_full_b1 == 32 and int(meta_full_b1[4]) == 32
    assert ns_full_b2 == 8

    # D=256 models keep ns_full=8 even at 16K
    m.full_head_dim = 256
    c_long_meta["meta_cache"].clear()
    _, ns_full_d256, _, _ = m._get_sdpa_meta(c_long_meta, rows_cur=1)
    assert ns_full_d256 == 8


def test_slot_sketch_prefill_step_rollback_reuse_and_lsys_guard() -> None:
    m = _make_stub_model_for_sketch(n_q_full=8, n_kv_full=2)
    pkv = _empty_prefix_kv(m, l_sys=0)
    cache = m.make_slot_cache(pkv, batch_size=2, doc_cap_full=640, kv_sketch_k=512)
    c_full = cache["layers"][1]
    sk0, sk1 = c_full["sketches"]

    # Chunked ragged prefill: slot 0 has 100 tokens, slot 1 has 70 tokens
    k_c0 = mx.ones((2, 64, 2, 512), dtype=mx.bfloat16)
    k_c1 = mx.ones((2, 36, 2, 512), dtype=mx.bfloat16)
    FastGemma4Model._append_slot_sketch_prefill(c_full, [0, 1], k_c0, s0=0, pre_lens=[100, 70], l_sys=0)
    FastGemma4Model._append_slot_sketch_prefill(c_full, [0, 1], k_c1, s0=64, pre_lens=[100, 70], l_sys=0)
    assert sk0.offset == 100
    assert sk1.offset == 70

    # MTP verify step (L_q=4) on slot 0 -> offset 104, then MTP rejection rollback to 101 + new token -> offset 102
    k_verify = mx.ones((1, 4, 2, 512), dtype=mx.bfloat16)
    FastGemma4Model._append_slot_sketch_step(
        c_full, mx.array([0], dtype=mx.int32), mx.array([[100, 101, 102, 103]], dtype=mx.int32), k_verify, l_sys=0
    )
    assert sk0.offset == 104

    k_next = mx.ones((1, 1, 2, 512), dtype=mx.bfloat16)
    FastGemma4Model._append_slot_sketch_step(
        c_full, mx.array([0], dtype=mx.int32), mx.array([101], dtype=mx.int32), k_next, l_sys=0
    )
    assert sk0.offset == 102

    # Rolling slot reuse from p0=0 resets calibration while keeping r_base_np
    sk0._flush_staging()
    assert sk0.calibrated is True
    r_base_ref = sk0.r_base_np
    FastGemma4Model._append_slot_sketch_prefill(c_full, [0], k_c0[:1, :16], s0=0, pre_lens=[16], l_sys=0)
    assert sk0.calibrated is False
    assert sk0.offset == 16
    assert sk0.r_base_np is r_base_ref

    # l_sys > 0 is a clean no-op
    FastGemma4Model._append_slot_sketch_step(
        c_full, mx.array([0], dtype=mx.int32), mx.array([16], dtype=mx.int32), k_next, l_sys=32
    )
    assert sk0.offset == 16


@pytest.mark.parametrize("kv_i8", [False, True])
def test_attend_slot_with_optional_sketch_dispatch_and_fallbacks(kv_i8: bool) -> None:
    rng = np.random.default_rng(1234 + int(kv_i8))
    n_q, n_kv, d = 16, 2, 512
    seq_len = 600
    slot_id = 1
    m = _make_stub_model_for_sketch(n_q_full=n_q, n_kv_full=n_kv, kv_i8=kv_i8)
    pkv = _empty_prefix_kv(m, l_sys=0)
    cache = m.make_slot_cache(
        pkv, batch_size=2, doc_cap_full=640, kv_i8=kv_i8, kv_sketch_k=512, kv_sketch_min_seq_len=550
    )
    c_full = cache["layers"][1]
    l_own = m.layers[1]
    l_shared = m.layers[2]

    # Build a synthetic key bank with a clear needle at position 137 so shortlist must capture it
    k_np = (rng.standard_normal((1, seq_len, n_kv, d)) * 0.15).astype(np.float32)
    v_np = (rng.standard_normal((1, seq_len, n_kv, d)) * 0.25).astype(np.float32)
    q_np = np.zeros((1, 1, n_q, d), dtype=np.float32)
    needle = rng.standard_normal((n_kv, d)).astype(np.float32)
    needle /= np.linalg.norm(needle, axis=-1, keepdims=True)
    needle *= 5.0
    k_np[0, 137] = needle
    v_np[0, 137] = 3.0
    for h in range(n_q):
        q_np[0, 0, h] = needle[h // (n_q // n_kv)]

    k_mx = mx.array(k_np, dtype=mx.bfloat16)
    v_mx = mx.array(v_np, dtype=mx.bfloat16)
    q_mx = mx.array(q_np, dtype=mx.bfloat16)

    if kv_i8:
        kq, ks, vq, vs = quantize_kv_pair_i8(k_mx, v_mx)
        c_full["k"][slot_id, :seq_len] = kq[0]
        c_full["k_s"][slot_id, :seq_len] = ks[0]
        c_full["v"][slot_id, :seq_len] = vq[0]
        c_full["v_s"][slot_id, :seq_len] = vs[0]
    else:
        c_full["k"][slot_id, :seq_len] = k_mx[0]
        c_full["v"][slot_id, :seq_len] = v_mx[0]

    FastGemma4Model._append_slot_sketch_prefill(c_full, [slot_id], k_mx, s0=0, pre_lens=[seq_len], l_sys=0)
    m._eval_doc_layers(cache["layers"], kv_i8)

    ns_swa, ns_full, meta_swa, meta_full = m._get_sdpa_meta(cache, rows_cur=1)
    off_b = mx.array([seq_len - 1], dtype=mx.int32)
    slot_idx = mx.array([slot_id], dtype=mx.int32)

    # 1. Eligible B=1, L_q=1 on BOTH KV-owning layer and KV-shared upper layer dispatches sparse gather
    att_own = m._attend_slot_with_optional_sketch(
        l_own, c_full, q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache
    )
    att_shared = m._attend_slot_with_optional_sketch(
        l_shared, c_full, q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache
    )
    mx.eval(att_own, att_shared)
    assert att_own.shape == (1, 1, n_q * d) and att_own.dtype == mx.bfloat16
    np.testing.assert_allclose(np.asarray(att_own.astype(mx.float32)), np.asarray(att_shared.astype(mx.float32)), atol=0.0)
    assert c_full["sketches"][slot_id].calibrated is True

    # Compare against dense fallback (forced via FAST_SILICON_DISABLE_ZERO_COPY_GATHER=1): needle dominates softmax -> tight parity
    with mock.patch.dict(os.environ, {"FAST_SILICON_DISABLE_ZERO_COPY_GATHER": "1"}):
        att_dense = m._attend_slot_with_optional_sketch(
            l_own, c_full, q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache
        )
        mx.eval(att_dense)
    np.testing.assert_allclose(
        np.asarray(att_own.astype(mx.float32)),
        np.asarray(att_dense.astype(mx.float32)),
        rtol=2e-2,
        atol=5e-2,
    )

    # 2. Verify env-var fallback skips shortlist completely
    with (
        mock.patch.dict(os.environ, {"FAST_SILICON_DISABLE_ZERO_COPY_GATHER": "1"}),
        mock.patch.object(SketchKVCacheD512, "shortlist", side_effect=AssertionError("must not call shortlist when disabled")),
    ):
        att_fb = m._attend_slot_with_optional_sketch(
            l_own, c_full, q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache
        )
        mx.eval(att_fb)
        assert att_fb.shape == (1, 1, n_q * d)

    # 3. Verify L_q > 1 (MTP verify) and seq_len < kv_sketch_min_seq_len fall back to dense without calling shortlist
    with mock.patch.object(SketchKVCacheD512, "shortlist", side_effect=AssertionError("must not call shortlist")):
        q_lq2 = mx.concatenate([q_mx, q_mx], axis=1)
        att_lq2 = m._attend_slot_with_optional_sketch(
            l_own, c_full, q_lq2, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache
        )
        cache_hi_min = dict(cache, kv_sketch_min_seq_len=16384)
        att_short = m._attend_slot_with_optional_sketch(
            l_own, c_full, q_mx, pkv["k_sys"][1], pkv["v_sys"][1], off_b, slot_idx, ns_full, ns_swa, meta_full, meta_swa, cache_hi_min
        )
        mx.eval(att_lq2, att_short)
        assert att_lq2.shape == (1, 2, n_q * d)
        assert att_short.shape == (1, 1, n_q * d)
