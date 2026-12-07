"""CPU regression tests for O(K) candidate grammar fallback in fast-ocr OvisOCR (`fs-9pxn`)."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_ocr.ovis_engine import FastOvisOCREngine


class _DummyOvisLM:
    def __init__(self, vocab_size: int = 96, hidden_size: int = 32, *, with_uma: bool = True) -> None:
        mx.random.seed(13)
        self.cfg = types.SimpleNamespace(vocab_size=vocab_size, tie_word_embeddings=True)
        self.vocab_remap = types.SimpleNamespace(full_vocab_size=vocab_size)
        self.has_full_vocab_fallback = True
        self._cold_lm_head = None if with_uma else object()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_tokens.weight = self.embed_tokens.weight.astype(mx.bfloat16)
        mx.eval(self.embed_tokens.weight)
        self.full_calls = 0
        self.cand_calls = 0

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        self.full_calls += 1
        return h @ self.embed_tokens.weight.T

    def project_candidate_logits_fp32(
        self, h: mx.array, token_ids: mx.array, *, full_vocab: bool = False
    ) -> mx.array:
        self.cand_calls += 1
        w = mx.take(self.embed_tokens.weight, token_ids, axis=0)
        return (h.astype(mx.float32) @ w.astype(mx.float32).T).astype(mx.float32)


def _make_ovis_engine(lm: _DummyOvisLM) -> FastOvisOCREngine:
    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.lm = lm
    eng.vocab_remap = lm.vocab_remap
    eng._new_to_old = np.array([0, 1, 2, 3], dtype=np.int32)
    eng._old_to_new = {0: 0, 1: 1, 2: 2, 3: 3}
    eng.tokenizer = types.SimpleNamespace(vocab_size=lm.cfg.vocab_size, decode=lambda ids: "")
    return eng


def test_ovis_score_candidates_uses_uma_path_zero_full_scans() -> None:
    lm = _DummyOvisLM(vocab_size=96, hidden_size=32, with_uma=True)
    eng = _make_ovis_engine(lm)
    hidden = mx.random.normal((32,)).astype(mx.bfloat16)
    mx.eval(hidden)

    # Reversed strided cold IDs + OOB
    valid = np.array([120, 44, 15, 77, -1][::-1], dtype=np.int64)
    scores = eng._score_full_vocab_candidates(hidden, valid)

    assert lm.full_calls == 0
    assert lm.cand_calls == 0  # served directly by zero-copy UMA path for K <= 64
    assert scores is not None
    assert scores[0] == -np.inf and scores[-1] == -np.inf
    ref = np.asarray((hidden.reshape(1, 32) @ lm.embed_tokens.weight.T).reshape(-1).astype(mx.float32))
    np.testing.assert_allclose(scores[1:4], ref[[77, 15, 44]], atol=2e-2)

    # Empty & all-OOB
    empty = eng._score_full_vocab_candidates(hidden, np.array([], dtype=np.int32))
    assert empty is not None and empty.shape == (0,)
    oob = eng._score_full_vocab_candidates(hidden, np.array([-3, 96, 500], dtype=np.int32))
    assert oob is not None and np.all(oob == -np.inf)


def test_ovis_score_candidates_falls_back_to_gpu_candidate_fn_for_cold_head_and_large_k() -> None:
    # Cold head bypasses UMA and hits project_candidate_logits_fp32 (still 0 full_vocab calls!)
    lm = _DummyOvisLM(vocab_size=96, hidden_size=32, with_uma=False)
    eng = _make_ovis_engine(lm)
    hidden = mx.random.normal((32,)).astype(mx.bfloat16)
    mx.eval(hidden)

    valid = np.array([80, 12, 99, 5][::-1], dtype=np.int64)
    scores = eng._score_full_vocab_candidates(hidden, valid)
    assert lm.full_calls == 0
    assert lm.cand_calls == 1
    assert scores is not None
    assert scores[1] == -np.inf  # cid=99 is OOB

    # Large K (> 64) on UMA-enabled model cleanly defers to GPU candidate scorer (0 full scans!)
    lm_big = _DummyOvisLM(vocab_size=96, hidden_size=32, with_uma=True)
    eng_big = _make_ovis_engine(lm_big)
    big_valid = np.arange(70, dtype=np.int32)
    scores_big = eng_big._score_full_vocab_candidates(hidden, big_valid)
    assert lm_big.full_calls == 0
    assert lm_big.cand_calls == 1
    assert scores_big is not None and scores_big.shape == (70,)
