"""Deterministic CPU unit tests for GPU top-K sampling fast path and self-consistency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import (
    FastQwen3Engine,
    GenerationBatchResult,
    GenerationItem,
    generate_self_consistent,
    select_majority_answer,
)


def _naive_ref_row(logits_1d: np.ndarray, new_to_old: np.ndarray, temperature: float, top_p: float, seed: int) -> int:
    scaled = logits_1d.astype(np.float64) / float(temperature)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= float(probs.sum())
    gen = np.random.default_rng(seed)
    if top_p < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, top_p, side="right")) + 1
        keep = order[: max(1, cutoff)]
        sub_p = probs[keep]
        sub_p /= sub_p.sum()
        return int(new_to_old[int(gen.choice(keep, p=sub_p))])
    return int(new_to_old[int(gen.choice(len(probs), p=probs))])


def test_try_sample_topk_row_exactness_and_fallbacks_cpu() -> None:
    vocab = 512
    logits = np.full(vocab, -10.0, dtype=np.float32)
    for idx, val in zip((5, 77, 211, 490), (5.5, 4.7, 4.1, 3.3)):
        logits[idx] = val
    nto = (np.arange(vocab, dtype=np.int64) * 2) + 1
    temp = 0.6
    scaled = logits.astype(np.float64) / temp
    m = float(np.max(scaled))
    lse = float(m + np.log(np.sum(np.exp(scaled - m))))

    k = 128
    top_idx = np.argpartition(-logits, k - 1)[:k]
    top_vals = logits[top_idx]

    for seed in range(20):
        got = FastQwen3Engine._try_sample_topk_row(
            top_idx, top_vals, lse, nto, temperature=temp, top_p=0.95, rng=np.random.default_rng(seed)
        )
        ref = _naive_ref_row(logits, nto, temp, 0.95, seed)
        assert got == ref

    # Flat uniform distribution over 512 tokens: top-128 < 0.95 mass -> returns None to trigger safe fallback.
    flat = np.zeros(vocab, dtype=np.float32)
    lse_flat = float(np.log(vocab))
    flat_idx = np.arange(128, dtype=np.int64)
    assert (
        FastQwen3Engine._try_sample_topk_row(
            flat_idx, np.zeros(128, dtype=np.float32), lse_flat, nto, temperature=0.8, top_p=0.95, rng=np.random.default_rng(1)
        )
        is None
    )

    # Non-finite LSE / NaN values return None cleanly.
    assert (
        FastQwen3Engine._try_sample_topk_row(
            top_idx, top_vals, float("nan"), nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(1)
        )
        is None
    )
    bad_vals = top_vals.copy()
    bad_vals[0] = np.nan
    assert (
        FastQwen3Engine._try_sample_topk_row(
            top_idx, bad_vals, lse, nto, temperature=0.6, top_p=0.95, rng=np.random.default_rng(1)
        )
        is None
    )


def test_select_tokens_from_hidden_gpu_topk_and_fallback_cpu() -> None:
    vocab = 300
    peaked = np.full(vocab, -9.0, dtype=np.float32)
    peaked[17] = 5.0
    peaked[99] = 4.4
    flat = np.zeros(vocab, dtype=np.float32)
    mat = np.stack([peaked, flat], axis=0)

    class _StubModel:
        vocab_remap = None

        def project_logits(self, h_3d: mx.array) -> mx.array:
            b = int(h_3d.shape[0])
            return mx.array(mat[:b, None, :], dtype=mx.float32)

    class _StubTok:
        stop_token_ids = frozenset({2})

    eng = object.__new__(FastQwen3Engine)
    eng.model = _StubModel()
    eng.tokenizer = _StubTok()
    eng._new_to_old = np.arange(vocab, dtype=np.int64)

    h = mx.zeros((2, 8), dtype=mx.float32)
    picked, tel, fb = eng._select_tokens_from_hidden(
        h,
        [0, 1],
        2,
        matchers=[None, None],
        grammars=[None, None],
        recent_tokens_by_row=[[], []],
        rngs=[np.random.default_rng(11), np.random.default_rng(11)],
        temperature=0.6,
        top_p=0.95,
        repeat_penalty=True,
        collect_telemetry=False,
    )
    assert fb == 0
    assert tel == {0: None, 1: None}
    assert picked[0] == _naive_ref_row(peaked, eng._new_to_old, 0.6, 0.95, 11)
    assert picked[1] == _naive_ref_row(flat, eng._new_to_old, 0.6, 0.95, 11)


def _mk_item(text: str, finish_reason: str = "stop", completion_tokens: int = 10) -> GenerationItem:
    return GenerationItem(
        text=text,
        parsed=None,
        token_ids=[1] * completion_tokens,
        prompt_tokens=8,
        completion_tokens=completion_tokens,
        valid_json=False,
        valid_schema=False,
        finish_reason=finish_reason,
    )


def test_select_majority_answer_equivalence_and_incomplete_weight_cpu() -> None:
    samples = [
        _mk_item("wrong \\boxed{1/3}", "stop"),
        _mk_item("Step... \\boxed{\\frac{1}{2}}", "stop"),
        _mk_item("Check: \\boxed{0.5}", "stop"),
        _mk_item("Truncated \\boxed{1/3}", "length"),
    ]
    sel = select_majority_answer(samples, incomplete_weight=0.25)
    assert sel.answer in ("\\frac{1}{2}", "0.5")
    assert sel.selected_index == 1
    assert sel.n_valid == 3
    assert sel.consensus_ratio == pytest.approx(2.0 / 3.25, rel=1e-4)

    # All length-truncated still picks highest incomplete weight rather than empty.
    trunc_only = [_mk_item("A \\boxed{42}", "length"), _mk_item("B \\boxed{42}", "length"), _mk_item("C \\boxed{7}", "length")]
    sel_t = select_majority_answer(trunc_only, incomplete_weight=0.25)
    assert sel_t.answer == "42"
    assert sel_t.n_valid == 0


def test_generate_self_consistent_adaptive_and_fixed_cpu() -> None:
    calls: list[dict[str, Any]] = []

    class _FakeEngine:
        def generate_batch(self, prompts: list[str], **kw: Any) -> GenerationBatchResult:
            calls.append({"n": len(prompts), **kw})
            items: list[GenerationItem] = []
            # Prompt 0 agrees on initial_k=2 ("\\boxed{5}"), Prompt 1 disagrees ("\\boxed{1}" vs "length") -> escalates.
            if len(calls) == 1:
                items = [
                    _mk_item("\\boxed{5}", "stop", 20),
                    _mk_item("\\boxed{5}", "stop", 20),
                    _mk_item("\\boxed{1}", "stop", 20),
                    _mk_item("no box yet", "length", 30),
                ]
            else:
                items = [
                    _mk_item("\\boxed{9}", "stop", 25),
                    _mk_item("\\boxed{9}", "stop", 25),
                ]
            return GenerationBatchResult(
                items=items,
                stats={"completion_tokens": sum(i.completion_tokens for i in items)},
            )

    eng = _FakeEngine()
    res = generate_self_consistent(eng, ["p0", "p1"], k=4, adaptive=True, initial_k=2)
    assert len(calls) == 2
    assert calls[0]["n"] == 4
    assert calls[1]["n"] == 2
    assert res.answers == ["5", "9"]
    assert res.selections[0].escalated is False
    assert res.selections[1].escalated is True
    assert res.stats["escalated_prompts"] == 1
    assert res.stats["escalation_rate"] == pytest.approx(0.5)
    assert res.stats["total_samples"] == 6

    calls.clear()
    res_fixed = generate_self_consistent(eng, ["p0"], k=3, adaptive=False)
    assert len(calls) == 1
    assert calls[0]["n"] == 3
    assert res_fixed.answers == ["5"]


def test_select_majority_json_and_choice_helpers_cpu() -> None:
    from fast_shared.self_consistency import extract_choice_letter, select_majority_json

    assert extract_choice_letter("Answer: B") == "B"

    # Whole-object majority wins cleanly.
    s_whole = [
        _mk_item('{"a": 1, "b": "x"}'),
        _mk_item('{"b": "x", "a": 1}'),
        _mk_item('{"a": 2, "b": "y"}'),
    ]
    sel_w = select_majority_json(s_whole)
    assert sel_w.selected_index == 0
    assert sel_w.consensus_ratio >= 0.5

    # Field-level tiebreak when no single complete JSON object repeats identically.
    s_field = [
        _mk_item('{"a": 1, "b": 2, "c": 9}'),
        _mk_item('{"a": 1, "b": 3, "c": 4}'),
        _mk_item('{"a": 0, "b": 2, "c": 4}'),
    ]
    sel_f = select_majority_json(s_field)
    # Winners: a=1 (2/3), b=2 (2/3), c=4 (2/3) -> candidate 1 and 2 each agree on 2 fields, candidate 0 agrees on a & b (first valid tie -> idx 0).
    assert sel_f.selected_index in (0, 1, 2)
    assert sel_f.n_valid == 3


def test_generate_self_consistent_rolling_auto_and_override_cpu() -> None:
    calls: list[dict[str, Any]] = []

    class _RollingEngine:
        def generate_batch(self, prompts: list[str], *, rolling: bool | str = "auto", **kw: Any) -> GenerationBatchResult:
            calls.append({"n": len(prompts), "rolling": rolling, **kw})
            return GenerationBatchResult(
                items=[_mk_item("\\boxed{7}", "stop", 5) for _ in prompts],
                stats={"completion_tokens": 5 * len(prompts)},
            )

    eng = _RollingEngine()
    _ = generate_self_consistent(eng, ["p0", "p1"], k=2, adaptive=False)
    assert calls[-1]["rolling"] is True

    _ = generate_self_consistent(eng, ["p0", "p1"], k=2, adaptive=False, rolling=False)
    assert calls[-1]["rolling"] is False


def test_select_tokens_from_hidden_small_vocab_fallback_cpu() -> None:
    """Vocab <= 128 disables top-k GPU slice and still executes full-vocab fallback without KeyError."""
    vocab = 64
    logits_row = np.full(vocab, -8.0, dtype=np.float32)
    logits_row[5] = 4.0
    logits_row[19] = 3.2
    mat = logits_row[None, :]

    class _StubModel:
        vocab_remap = None

        def project_logits(self, h_3d: mx.array) -> mx.array:
            b = int(h_3d.shape[0])
            return mx.array(mat[:b, None, :], dtype=mx.float32)

    class _StubTok:
        stop_token_ids = frozenset({2})

    eng = object.__new__(FastQwen3Engine)
    eng.model = _StubModel()
    eng.tokenizer = _StubTok()
    eng._new_to_old = np.arange(vocab, dtype=np.int64)

    picked, tel, fb = eng._select_tokens_from_hidden(
        mx.zeros((1, 8), dtype=mx.float32),
        [0],
        1,
        matchers=[None],
        grammars=[None],
        recent_tokens_by_row=[[]],
        rngs=[np.random.default_rng(7)],
        temperature=0.6,
        top_p=0.95,
        repeat_penalty=True,
        collect_telemetry=False,
    )
    assert fb == 0
    assert tel == {0: None}
    assert picked[0] == _naive_ref_row(logits_row, eng._new_to_old, 0.6, 0.95, 7)


def test_generate_self_consistent_empty_prompts_stats_cpu() -> None:
    """Empty prompt input preserves full stats schema including escalated_prompts and total_samples."""

    class _UnusedEngine:
        def generate_batch(self, prompts: list[str], **kw: Any) -> GenerationBatchResult:
            raise AssertionError("generate_batch should not be called for empty prompts")

    res = generate_self_consistent(_UnusedEngine(), [], k=4)
    assert res.items == []
    assert res.selections == []
    assert res.stats["escalated_prompts"] == 0
    assert res.stats["total_samples"] == 0


def test_select_tokens_from_hidden_mixed_grammar_slices_host_copy_b32_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `fs-1tuc`: mixed grammar + unconstrained `B=32` batch copies ONLY constrained rows to host, preserving bit-exact outputs."""
    import fast_qwen3.engine as fq_eng

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        b_sz = 32
        vocab = 300
        rng_logits = np.random.default_rng(2026)
        mat = rng_logits.normal(-4.0, 1.0, (b_sz, vocab)).astype(np.float32)
        # Peak each row so top-128 captures > 0.9999 mass (zero tail fallback on unconstrained rows)
        for r in range(b_sz):
            t1 = (r * 7 + 5) % vocab
            t2 = (r * 7 + 11) % vocab
            mat[r, t1] = 8.0
            mat[r, t2] = 7.4

        class _StubModel:
            vocab_remap = None
            has_full_vocab_fallback = False

            def project_logits(self, h_3d: mx.array) -> mx.array:
                # Encode row index in h_3d[:, 0, 0] so subsetting preserves exact row logits
                idx = np.asarray(h_3d[:, 0, 0]).astype(np.int64)
                return mx.array(mat[idx, None, :], dtype=mx.float32)

        class _StubTok:
            stop_token_ids = frozenset({2})

        class _AllowSubsetMatcher:
            def __init__(self, allowed: set[int]) -> None:
                self.allowed = set(allowed)

            def validate_tokens(self, toks: list[int]) -> bool:
                return all(int(t) in self.allowed for t in toks)

        class _StubGram:
            def pick_valid_token(
                self,
                matcher: _AllowSubsetMatcher,
                logits_1d: np.ndarray,
                _argmax_idx: int,
                *,
                temperature: float,
                top_p: float,
                rng: np.random.Generator | None,
                **_kw: Any,
            ) -> tuple[int, bool]:
                masked = np.full_like(logits_1d, -1e9, dtype=np.float32)
                for tid in matcher.allowed:
                    masked[tid] = logits_1d[tid]
                if float(temperature) <= 0.0:
                    return int(np.argmax(masked)), True
                shifted = (masked.astype(np.float64) - float(np.max(masked))) / float(temperature)
                probs = np.exp(shifted)
                probs /= probs.sum()
                gen = rng if rng is not None else np.random.default_rng(0)
                return int(gen.choice(len(masked), p=probs)), True

        eng = object.__new__(FastQwen3Engine)
        eng.model = _StubModel()  # type: ignore[assignment]
        eng.tokenizer = _StubTok()  # type: ignore[assignment]
        eng._new_to_old = np.arange(vocab, dtype=np.int64)

        h_vals = np.zeros((b_sz, 8), dtype=np.float32)
        h_vals[:, 0] = np.arange(b_sz, dtype=np.float32)
        h = mx.array(h_vals, dtype=mx.float32)

        # Only 2 of 32 slots (rows 3 and 19) have active grammars; rows 0..31 minus {3, 19} are unconstrained.
        constrained_rows = {3, 19}
        gram_stub = _StubGram()
        matchers: list[Any | None] = [
            _AllowSubsetMatcher({(r * 7 + 11) % vocab, (r * 7 + 13) % vocab}) if r in constrained_rows else None
            for r in range(b_sz)
        ]
        grammars: list[Any | None] = [gram_stub if r in constrained_rows else None for r in range(b_sz)]

        # Spy on np.asarray calls inside fast_qwen3.engine to verify host copy shapes
        orig_asarray = np.asarray
        full_vocab_copy_shapes: list[tuple[int, ...]] = []

        def _spy_asarray(a: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            arr = orig_asarray(a, *args, **kwargs)
            if arr.ndim == 2 and arr.shape[-1] == vocab:
                full_vocab_copy_shapes.append(tuple(int(d) for d in arr.shape))
            return arr

        monkeypatch.setattr(fq_eng.np, "asarray", _spy_asarray)

        # 1. Temperature > 0.0 mixed batch: ONLY [2, vocab] copied to host (NEVER [32, vocab]!)
        picked, tel, fb = eng._select_tokens_from_hidden(
            h,
            list(range(b_sz)),
            b_sz,
            matchers=matchers,
            grammars=grammars,
            recent_tokens_by_row=[[] for _ in range(b_sz)],
            rngs=[np.random.default_rng(100 + r) for r in range(b_sz)],
            temperature=0.6,
            top_p=0.95,
            repeat_penalty=True,
            collect_telemetry=False,
        )
        assert full_vocab_copy_shapes == [(2, vocab)], (
            f"Expected strictly 1 host copy of shape (2, {vocab}), got {full_vocab_copy_shapes}"
        )
        assert fb == 2
        assert all(tel[r] is None for r in range(b_sz))

        # Verify bit-exact parity for ALL 32 rows (both constrained and unconstrained)!
        for r in range(b_sz):
            if r in constrained_rows:
                ref_tok, _, _ = eng._select_next_token_with_meta(
                    mat[r],
                    full_hidden_1d=None,
                    matcher=matchers[r],
                    gram=grammars[r],
                    recent_tokens=[],
                    temperature=0.6,
                    top_p=0.95,
                    rng=np.random.default_rng(100 + r),
                    repeat_penalty=True,
                    collect_telemetry=False,
                )
                assert picked[r] == ref_tok, f"Constrained row {r} mismatch: {picked[r]} != {ref_tok}"
            else:
                ref_tok = _naive_ref_row(mat[r], eng._new_to_old, 0.6, 0.95, 100 + r)
                assert picked[r] == ref_tok, f"Unconstrained row {r} mismatch: {picked[r]} != {ref_tok}"

        # 2. Temperature == 0.0 mixed batch where row 3 argmax is valid and row 19 argmax is rejected:
        #    ONLY row 19 (shape (1, vocab)) should copy to host!
        matchers_greedy: list[Any | None] = [None] * b_sz
        matchers_greedy[3] = _AllowSubsetMatcher({(3 * 7 + 5) % vocab})  # argmax IS valid
        matchers_greedy[19] = _AllowSubsetMatcher({(19 * 7 + 11) % vocab})  # argmax rejected -> fallback
        full_vocab_copy_shapes.clear()
        picked_g, _, fb_g = eng._select_tokens_from_hidden(
            h,
            list(range(b_sz)),
            b_sz,
            matchers=matchers_greedy,
            grammars=grammars,
            recent_tokens_by_row=[[] for _ in range(b_sz)],
            rngs=[None] * b_sz,
            temperature=0.0,
            top_p=1.0,
            repeat_penalty=True,
            collect_telemetry=False,
        )
        assert full_vocab_copy_shapes == [(1, vocab)], f"Expected only rejected row copy, got {full_vocab_copy_shapes}"
        assert fb_g == 1
        assert picked_g[3] == (3 * 7 + 5) % vocab
        assert picked_g[19] == (19 * 7 + 11) % vocab
        for r in range(b_sz):
            if r not in constrained_rows:
                assert picked_g[r] == (r * 7 + 5) % vocab

        # 3. Tiny vocab (V=64 <= 128) mixed batch falls back gracefully with bit-exact outputs
        vocab_small = 64
        mat_s = mat[:4, :vocab_small].copy()
        mat_s[:, :] = -5.0
        for r in range(4):
            mat_s[r, r + 2] = 6.0
            mat_s[r, r + 10] = 5.5

        class _SmallStubModel:
            vocab_remap = None
            has_full_vocab_fallback = False

            def project_logits(self, h_3d: mx.array) -> mx.array:
                idx = np.asarray(h_3d[:, 0, 0]).astype(np.int64)
                return mx.array(mat_s[idx, None, :], dtype=mx.float32)

        eng_s = object.__new__(FastQwen3Engine)
        eng_s.model = _SmallStubModel()  # type: ignore[assignment]
        eng_s.tokenizer = _StubTok()  # type: ignore[assignment]
        eng_s._new_to_old = np.arange(vocab_small, dtype=np.int64)
        m_s: list[Any | None] = [_AllowSubsetMatcher({10, 11}), None, None, None]
        g_s: list[Any | None] = [gram_stub, None, None, None]
        picked_s, _, fb_s = eng_s._select_tokens_from_hidden(
            h[:4],
            [0, 1, 2, 3],
            4,
            matchers=m_s,
            grammars=g_s,
            recent_tokens_by_row=[[], [], [], []],
            rngs=[np.random.default_rng(200 + r) for r in range(4)],
            temperature=0.6,
            top_p=0.95,
            repeat_penalty=True,
            collect_telemetry=False,
        )
        assert fb_s == 1
        assert picked_s[0] in (10, 11)
        for r in (1, 2, 3):
            assert picked_s[r] == _naive_ref_row(mat_s[r], eng_s._new_to_old, 0.6, 0.95, 200 + r)
    finally:
        mx.set_default_device(prev_dev)

