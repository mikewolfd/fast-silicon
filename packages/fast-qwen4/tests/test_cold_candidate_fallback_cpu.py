"""CPU regression tests for O(K) cold-head candidate grammar fallback in fast-qwen4 (`fs-9pxn`)."""

from __future__ import annotations

import types

import mlx.core as mx
import numpy as np

from fast_qwen4.engine import FastQwen4Engine


class _DummyColdHead:
    def __init__(self, weights: np.ndarray) -> None:
        self._w = weights
        self.size = int(weights.shape[0])


class _DummyModel:
    def __init__(self, weights: np.ndarray, active_ids: np.ndarray) -> None:
        self._w = weights
        self.sample_indices = mx.array(active_ids, dtype=mx.int32)
        self._cold_lm_head = _DummyColdHead(weights)
        self.full_calls = 0
        self.slice_calls: list[list[int]] = []

    def lm_head(self, row: mx.array) -> mx.array:
        x = np.asarray(row.reshape(-1).astype(mx.float32))
        act = np.asarray(self.sample_indices)
        return mx.array(self._w[act] @ x, dtype=mx.float32)

    def lm_head_slice(self, row: mx.array, sample_indices=None) -> mx.array:
        idx = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
        self.slice_calls.append(idx.tolist())
        x = np.asarray(row.reshape(-1).astype(mx.float32))
        return mx.array(self._w[idx] @ x, dtype=mx.float32)

    def compute_full_logits_1d(self, row: mx.array) -> mx.array:
        self.full_calls += 1
        x = np.asarray(row.reshape(-1).astype(mx.float32))
        return mx.array(self._w @ x, dtype=mx.float32)


class _DummyHelper:
    def __init__(self, vocab_size: int, valid_ids: np.ndarray) -> None:
        self.ltok = types.SimpleNamespace(vocab_size=vocab_size)
        self.valid_ids = valid_ids
        self.captured_cand_scores: np.ndarray | None = None

    def pick_valid_token(
        self,
        matcher,
        logits_1d,
        argmax_idx,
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
        scores = full_candidate_logits_fn(self.valid_ids)
        assert scores is not None
        self.captured_cand_scores = scores
        if scores.size == 0 or not np.any(np.isfinite(scores)):
            return -1, True
        best = int(np.argmax(scores))
        return int(self.valid_ids[best]), True


def _make_engine(weights: np.ndarray, active_ids: np.ndarray) -> tuple[FastQwen4Engine, _DummyModel]:
    eng = FastQwen4Engine.__new__(FastQwen4Engine)
    model = _DummyModel(weights, active_ids)
    eng.model = model
    eng.new_to_old = active_ids.astype(np.int32)
    eng.old_to_new = {int(old): i for i, old in enumerate(active_ids)}
    eng.stop_ids = frozenset({0})
    eng.tokenizer = types.SimpleNamespace(decode=lambda ids: "")
    return eng, model


def test_qwen4_choose_uses_ok_candidate_fallback_zero_full_scans() -> None:
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((32, 16)).astype(np.float32)
    active = np.array([0, 1, 2, 3], dtype=np.int32)
    eng, model = _make_engine(weights, active)

    # Reversed strided cold IDs + one out-of-bounds token (>= cold.size=32)
    valid = np.array([35, 19, 7, 25, -2][::-1], dtype=np.int64)
    helper = _DummyHelper(vocab_size=40, valid_ids=valid)
    hidden = mx.array(rng.standard_normal((16,)), dtype=mx.float32)

    picked, _ = eng._choose(
        hidden,
        [],
        helper,
        matcher=object(),
        temperature=0.0,
        top_p=1.0,
        rng=rng,
        telemetry=False,
        loop_abort=False,
        scored_argmax=0,
    )

    assert model.full_calls == 0
    assert len(model.slice_calls) == 1
    assert model.slice_calls[0] == [25, 7, 19]

    ref = weights @ np.asarray(hidden)
    expected = np.array([-np.inf, ref[25], ref[7], ref[19], -np.inf], dtype=np.float32)
    assert helper.captured_cand_scores is not None
    np.testing.assert_allclose(helper.captured_cand_scores, expected, atol=1e-5)
    assert picked == int(valid[int(np.argmax(expected))])


def test_qwen4_choose_handles_empty_and_all_oob_candidates() -> None:
    rng = np.random.default_rng(9)
    weights = rng.standard_normal((16, 8)).astype(np.float32)
    active = np.array([0, 1], dtype=np.int32)
    eng, model = _make_engine(weights, active)
    hidden = mx.array(rng.standard_normal((8,)), dtype=mx.float32)

    for valid in (np.array([], dtype=np.int32), np.array([-1, 16, 99], dtype=np.int32)):
        helper = _DummyHelper(vocab_size=128, valid_ids=valid)
        picked, _ = eng._choose(
            hidden,
            [],
            helper,
            matcher=object(),
            temperature=0.0,
            top_p=1.0,
            rng=rng,
            telemetry=False,
            loop_abort=False,
            scored_argmax=0,
        )
        assert picked == -1
        assert model.full_calls == 0
        assert model.slice_calls == []
