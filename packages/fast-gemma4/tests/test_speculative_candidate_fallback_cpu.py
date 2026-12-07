"""CPU regression tests for O(K) candidate fallback wiring in fast-gemma4 speculative (`fs-9pxn`)."""

from __future__ import annotations

import types

import mlx.core as mx
import numpy as np

from fast_gemma4.speculative import _pick_valid_token_safe


class _CandGrammar:
    def __init__(self) -> None:
        self.used_cand = False
        self.used_full = False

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
        self.used_cand = True
        scores = full_candidate_logits_fn(np.array([10, 20], dtype=np.int32))
        assert scores is not None
        return (20 if scores[1] > scores[0] else 10), True


class _LegacyFullOnlyGrammar:
    def __init__(self) -> None:
        self.used_full = False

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
    ):
        assert fallback_to_full_vocab is True
        assert callable(full_logits_1d)
        self.used_full = True
        full = full_logits_1d()
        return int(np.argmax(full)), True


class _Legacy3ArgGrammar:
    def pick_valid_token(self, matcher, logits_1d, argmax_j):
        return int(argmax_j), False


def test_pick_valid_token_safe_prefers_ok_candidate_fn_and_keeps_legacy_compat() -> None:
    calls = {"cand": 0, "full": 0}

    def _cand(x_row, valid_ids, *, apply_softcap=True):
        assert apply_softcap is True
        calls["cand"] += 1
        return np.array([1.0, 9.0], dtype=np.float32)

    def _full(x_row, *, apply_softcap=True):
        assert apply_softcap is True
        calls["full"] += 1
        return np.array([0.0, 0.0, 5.0], dtype=np.float32)

    model = types.SimpleNamespace(
        remapper=object(),
        compute_full_vocab_logits_1d=_full,
        compute_candidate_vocab_logits_1d=_cand,
    )
    x_row = mx.zeros((8,), dtype=mx.float32)
    logits_1d = np.zeros((4,), dtype=np.float32)

    # 1. Modern GrammarHelper uses O(K) candidate callback with 0 full-vocab scans
    g_modern = _CandGrammar()
    tok, fell = _pick_valid_token_safe(g_modern, model, object(), logits_1d, 0, x_row_mx=x_row)
    assert tok == 20 and fell is True
    assert g_modern.used_cand is True
    assert calls["cand"] == 1 and calls["full"] == 0

    # 2. Legacy GrammarHelper without full_candidate_logits_fn falls back cleanly to full_logits_1d
    g_legacy_full = _LegacyFullOnlyGrammar()
    tok2, fell2 = _pick_valid_token_safe(g_legacy_full, model, object(), logits_1d, 0, x_row_mx=x_row)
    assert tok2 == 2 and fell2 is True
    assert g_legacy_full.used_full is True
    assert calls["full"] == 1

    # 3. Minimal 3-arg legacy stub still works cleanly
    tok3, fell3 = _pick_valid_token_safe(_Legacy3ArgGrammar(), model, object(), logits_1d, 3, x_row_mx=x_row)
    assert tok3 == 3 and fell3 is False
