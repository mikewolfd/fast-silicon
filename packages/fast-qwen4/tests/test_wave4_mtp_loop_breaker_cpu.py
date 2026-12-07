"""Wave-4 (`fs-ul5e`) CPU tests for Qwen4 MTP unconstrained prose loop-breaker `decode_fn` seam."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4.mtp import _choose_verify_row


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


_VOCAB_N = 64
_EOS_ID = 0
_ALT_TOK = 60

_TOK_MAP: dict[int, str] = {
    0: "",
    10: "\\frac",
    11: "{",
    12: "1",
    13: "}{",
    14: "2}",
    15: "3}",
    16: "4}",
    17: "5}",
    20: "|",
    21: " a ",
    22: " b ",
    23: "1\n",
    24: "2\n",
    25: "3\n",
    26: "4\n",
    27: "5\n",
    31: '"k"',
    32: '": ',
    33: '"v',
    34: '"',
    35: "if ",
    36: "x",
    37: " == ",
    38: "return",
    40: "the ",
    41: "quick ",
    42: "brown ",
    43: "fox",
    44: " one ",
    45: " two ",
    46: " three ",
    47: " four ",
    48: " five ",
    49: " six ",
    50: " seven ",
    51: " eight ",
    _ALT_TOK: " alt",
}


class _StrictListTokenizer:
    """Fake tokenizer asserting `decode` receives a `list[int]` (matches `engine.py:968`)."""

    def __init__(self) -> None:
        self.calls: list[list[int]] = []

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        assert isinstance(ids, list), f"expected list[int], got {type(ids).__name__}"
        self.calls.append(list(ids))
        return "".join(_TOK_MAP.get(int(t), "") for t in ids)


def _make_stub_engine(target_tok: int, *, tokenizer: object | None) -> tuple[SimpleNamespace, list[int]]:
    lm_head_calls: list[int] = []

    def _lm_head(_row: mx.array) -> mx.array:
        lm_head_calls.append(1)
        lg = np.full((_VOCAB_N,), -20.0, dtype=np.float32)
        lg[target_tok] = 20.0
        lg[_ALT_TOK] = 17.0  # margin +3.0 < 8.0 penalty -> deflected when penalized
        return mx.array(lg, dtype=mx.float32)

    engine = SimpleNamespace(
        new_to_old=np.arange(_VOCAB_N, dtype=np.int32),
        old_to_new=np.arange(_VOCAB_N, dtype=np.int32),
        tokenizer=tokenizer,
        model=SimpleNamespace(lm_head=_lm_head),
    )
    return engine, lm_head_calls


def _repeat_4gram_history(quad: tuple[int, int, int, int], seps: tuple[int, int, int, int]) -> list[int]:
    a, b, c, d = quad
    hist: list[int] = []
    for sep in seps:
        hist.extend([a, b, c, d, sep])
    hist.extend([a, b, c])
    return hist


def test_qwen4_choose_verify_row_exempts_structural_motifs_cpu() -> None:
    """`_choose_verify_row` passes `engine.tokenizer.decode` so LaTeX/table/Python/JSON motifs incur 0 fallbacks."""
    cases = {
        "latex": ((10, 11, 12, 13), (14, 15, 16, 17)),
        "markdown_table": ((20, 21, 20, 22), (23, 24, 25, 26)),
        "json": ((31, 32, 33, 34), (23, 24, 25, 26)),
        "python": ((35, 36, 37, 38), (23, 24, 25, 26)),
    }
    state = SimpleNamespace(loop_abort=True, stop_ids=frozenset({_EOS_ID}))
    mixed_row = mx.zeros((1, 4), dtype=mx.float32)

    for name, (quad, seps) in cases.items():
        tok = _StrictListTokenizer()
        target_d = quad[3]
        engine, lm_head_calls = _make_stub_engine(target_d, tokenizer=tok)
        stats = {"penalty_fallbacks": 0}
        hist = _repeat_4gram_history(quad, seps)

        picked = _choose_verify_row(
            engine,  # type: ignore[arg-type]
            mixed_row,
            target_d,
            hist,
            None,
            None,
            state,  # type: ignore[arg-type]
            stats,
        )
        assert picked == target_d, f"{name}: structural motif was falsely penalized"
        assert stats["penalty_fallbacks"] == 0, f"{name}: unexpected lm_head fallback"
        assert lm_head_calls == []
        assert len(tok.calls) >= 1, f"{name}: decode_fn was never invoked"


def test_qwen4_choose_verify_row_breaks_prose_4gram_and_periodic_cycles_cpu() -> None:
    """Genuine prose 4-grams and exact consecutive `p=1..8` cycles are still penalized & deflected."""
    state = SimpleNamespace(loop_abort=True, stop_ids=frozenset({_EOS_ID}))
    mixed_row = mx.zeros((1, 4), dtype=mx.float32)

    # 1. Non-consecutive prose 4-gram loop ("the quick brown fox")
    prose_hist = _repeat_4gram_history((40, 41, 42, 43), (44, 45, 46, 47))
    tok = _StrictListTokenizer()
    engine, lm_head_calls = _make_stub_engine(43, tokenizer=tok)
    stats = {"penalty_fallbacks": 0}
    picked = _choose_verify_row(
        engine,  # type: ignore[arg-type]
        mixed_row,
        43,
        prose_hist,
        None,
        None,
        state,  # type: ignore[arg-type]
        stats,
    )
    assert picked == _ALT_TOK
    assert stats["penalty_fallbacks"] == 1
    assert len(lm_head_calls) == 1

    # 2. Exact back-to-back periodic cycles p=1, p=2, p=3, p=8 (even with structural tokens!)
    periodic_cases: list[tuple[str, list[int], int]] = [
        ("p1_prose", [40] * 6, 40),
        ("p1_latex", [10] * 6, 10),
        ("p2", [40, 41] * 4, 40),
        ("p3", [40, 41, 42] * 3, 40),
        ("p8", [40, 41, 42, 43, 44, 45, 46, 47] * 3, 40),
    ]
    for name, hist, target_tok in periodic_cases:
        tok_p = _StrictListTokenizer()
        eng_p, calls_p = _make_stub_engine(target_tok, tokenizer=tok_p)
        st_p = {"penalty_fallbacks": 0}
        picked_p = _choose_verify_row(
            eng_p,  # type: ignore[arg-type]
            mixed_row,
            target_tok,
            hist,
            None,
            None,
            state,  # type: ignore[arg-type]
            st_p,
        )
        assert picked_p == _ALT_TOK, f"{name}: periodic cycle was not broken"
        assert st_p["penalty_fallbacks"] == 1
        assert len(calls_p) == 1


def test_qwen4_choose_verify_row_backward_compat_no_tokenizer_and_loop_abort_false_cpu() -> None:
    """Missing `engine.tokenizer` degrades cleanly to `decode_fn=None`; `loop_abort=False` skips penalties."""
    mixed_row = mx.zeros((1, 4), dtype=mx.float32)
    latex_hist = _repeat_4gram_history((10, 11, 12, 13), (14, 15, 16, 17))

    # Without tokenizer -> decode_fn=None -> legacy 4-gram penalty fires cleanly without error
    eng_notok, calls_notok = _make_stub_engine(13, tokenizer=None)
    st_notok = {"penalty_fallbacks": 0}
    state_on = SimpleNamespace(loop_abort=True, stop_ids=frozenset({_EOS_ID}))
    picked_notok = _choose_verify_row(
        eng_notok,  # type: ignore[arg-type]
        mixed_row,
        13,
        latex_hist,
        None,
        None,
        state_on,  # type: ignore[arg-type]
        st_notok,
    )
    assert picked_notok == _ALT_TOK
    assert st_notok["penalty_fallbacks"] == 1
    assert len(calls_notok) == 1

    # loop_abort=False -> zero penalties even on prose loop
    prose_hist = _repeat_4gram_history((40, 41, 42, 43), (44, 45, 46, 47))
    eng_off, calls_off = _make_stub_engine(43, tokenizer=_StrictListTokenizer())
    st_off = {"penalty_fallbacks": 0}
    state_off = SimpleNamespace(loop_abort=False, stop_ids=frozenset({_EOS_ID}))
    picked_off = _choose_verify_row(
        eng_off,  # type: ignore[arg-type]
        mixed_row,
        43,
        prose_hist,
        None,
        None,
        state_off,  # type: ignore[arg-type]
        st_off,
    )
    assert picked_off == 43
    assert st_off["penalty_fallbacks"] == 0
    assert calls_off == []
