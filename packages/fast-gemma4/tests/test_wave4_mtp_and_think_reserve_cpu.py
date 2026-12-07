"""Wave-4 (`fs-ul5e` & `fs-h5fo`) CPU tests for Gemma-4 MTP `decode_fn` seams & auto answer-reserve."""

from __future__ import annotations

import inspect
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_gemma4.engine as g4_engine_mod
from fast_gemma4.engine import (
    FastGemma4Engine,
    GenerationBatchResult,
    GenerationItem,
    _resolve_auto_answer_reserve,
)
from fast_gemma4.mtp_drafter import _run_decode_mtp_unconstrained, run_decode_mtp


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
    18: "6}",
    19: "7}",
    20: "|",
    21: " a ",
    22: " b ",
    23: "1\n",
    24: "2\n",
    25: "3\n",
    26: "4\n",
    27: "5\n",
    28: "6\n",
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


def _row_lg(target_tok: int) -> np.ndarray:
    row = np.full((_VOCAB_N,), -20.0, dtype=np.float32)
    row[target_tok] = 20.0
    row[_ALT_TOK] = 17.0  # margin +3.0 < 8.0 penalty
    return row


class _Tok:
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        assert isinstance(ids, list)
        return "".join(_TOK_MAP.get(int(t), "") for t in ids)


class _ScriptedMtpModel:
    """Minimal scripted Gemma-4 model for deterministic CPU MTP tests (unconstrained & constrained)."""

    vocab_size = _VOCAB_N
    new_to_old = np.arange(_VOCAB_N, dtype=np.int32)
    old_to_new = np.arange(_VOCAB_N, dtype=np.int32)

    def __init__(self, seq: list[int], *, attach_tokenizer: bool = False) -> None:
        self._seq = list(seq)
        self.lm_head_calls = 0
        if attach_tokenizer:
            self.tokenizer = _Tok()

    def compact_cache(self, cache: dict[str, Any], keep_rows: list[int]) -> dict[str, Any]:
        _ = keep_rows
        return cache

    def forward_verify_mtp_slot(
        self,
        verify_toks: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        *,
        slot_idx: mx.array | None = None,
        return_logits: bool = False,
        keep_from_col: int = 0,
    ) -> tuple[mx.array, mx.array]:
        _ = (cache, slot_idx, keep_from_col)
        b_sz, l_q = int(verify_toks.shape[0]), int(verify_toks.shape[1])
        base_idx = int(np.asarray(off_cur[0]).item()) - 3  # init_off=4 -> gen idx 1 on first verify
        am_rows: list[list[int]] = []
        x_rows: list[list[list[float]]] = []
        for _r in range(b_sz):
            am_r: list[int] = []
            x_r: list[list[float]] = []
            for j in range(l_q):
                idx = base_idx + j
                nxt = self._seq[idx] if 0 <= idx < len(self._seq) else _EOS_ID
                am_r.append(nxt)
                x_r.append([float(nxt), 0.0, 0.0, 0.0])
            am_rows.append(am_r)
            x_rows.append(x_r)
        x_mx = mx.array(x_rows, dtype=mx.float32)
        cache["_last_x_in"] = x_mx
        if return_logits:
            lg_np = np.asarray([[_row_lg(t) for t in row] for row in am_rows], dtype=np.float32)
            return mx.array(lg_np, dtype=mx.float32), mx.array(am_rows, dtype=mx.int32)
        return x_mx, mx.array(am_rows, dtype=mx.int32)

    def forward_step_ragged(
        self,
        toks_mx: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        *,
        apply_softcap: bool = True,
    ) -> mx.array:
        _ = apply_softcap
        lg_mx, _ = self.forward_verify_mtp_slot(toks_mx, cache, off_cur, return_logits=True)
        cache["_last_x_in"] = mx.zeros((int(toks_mx.shape[0]), int(toks_mx.shape[1]), 4), dtype=mx.float32)
        return lg_mx

    def _apply_lm_head(self, x_cell: mx.array, *, apply_softcap: bool = True) -> mx.array:
        _ = apply_softcap
        self.lm_head_calls += 1
        t_idx = int(round(float(np.asarray(x_cell[0, 0, 0]).item())))
        return mx.array(_row_lg(t_idx)[None, None, :], dtype=mx.float32)


class _ScriptedDrafter:
    """Minimal drafter predicting the next `k` tokens from the scripted sequence."""

    vocab_size = _VOCAB_N

    def __init__(self, seq: list[int]) -> None:
        self._seq = list(seq)

    def draft_k(
        self,
        anchor_mx: mx.array,
        seed_h: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        _ = (anchor_mx, seed_h, cache, slot_idx)
        base_idx = int(np.asarray(off_cur[0]).item()) - 3
        toks = [self._seq[base_idx + j] if 0 <= (base_idx + j) < len(self._seq) else _EOS_ID for j in range(k)]
        return mx.array([toks], dtype=mx.int32)

    def draft_k_candidates(
        self,
        anchor_mx: mx.array,
        seed_h: mx.array,
        cache: dict[str, Any],
        off_cur: mx.array,
        k: int,
        *,
        top_m: int = 16,
        slot_idx: mx.array | None = None,
    ) -> mx.array:
        d = self.draft_k(anchor_mx, seed_h, cache, off_cur, k, slot_idx=slot_idx)
        return d[:, :, None]


class _AllowAllMatcher:
    def __init__(self, stop_id: int = _EOS_ID) -> None:
        self._stop_id = stop_id
        self._stack: list[int] = []

    def validate_tokens(self, toks: list[int]) -> bool:
        _ = toks
        return True

    def consume_token(self, tok: int) -> None:
        self._stack.append(int(tok))

    def consume_tokens(self, toks: list[int]) -> None:
        for t in toks:
            self.consume_token(t)

    def try_consume_tokens(self, toks: list[int]) -> int:
        for t in toks:
            self._stack.append(int(t))
        return len(toks)

    def rollback(self, n: int) -> None:
        if n > 0:
            del self._stack[-n:]

    def compute_ff_tokens(self) -> list[int]:
        return []

    def is_stopped(self) -> bool:
        return bool(self._stack and self._stack[-1] == self._stop_id)

    def is_accepting(self) -> bool:
        return self.is_stopped()


class _AllowAllGrammar:
    upfront_ff: tuple[int, ...] = ()

    def new_matcher(self) -> _AllowAllMatcher:
        return _AllowAllMatcher()

    def pick_valid_token(
        self,
        matcher: _AllowAllMatcher,
        row_logits: np.ndarray,
        argmax_j: int,
        **_kw: Any,
    ) -> tuple[int, bool]:
        _ = (matcher, row_logits)
        return int(argmax_j), False


def _benign_seqs() -> dict[str, list[int]]:
    # 6 occurrences of each structural 4-gram (exceeds both unconstrained min=4 and constrained min=5)
    return {
        "latex": [
            10, 11, 12, 13, 14,
            10, 11, 12, 13, 15,
            10, 11, 12, 13, 16,
            10, 11, 12, 13, 17,
            10, 11, 12, 13, 18,
            10, 11, 12, 13, 19,
            _EOS_ID,
        ],
        "markdown": [
            20, 21, 20, 22, 23,
            20, 21, 20, 22, 24,
            20, 21, 20, 22, 25,
            20, 21, 20, 22, 26,
            20, 21, 20, 22, 27,
            20, 21, 20, 22, 28,
            _EOS_ID,
        ],
        "json": [
            31, 32, 33, 34, 23,
            31, 32, 33, 34, 24,
            31, 32, 33, 34, 25,
            31, 32, 33, 34, 26,
            31, 32, 33, 34, 27,
            31, 32, 33, 34, 28,
            _EOS_ID,
        ],
        "python": [
            35, 36, 37, 38, 23,
            35, 36, 37, 38, 24,
            35, 36, 37, 38, 25,
            35, 36, 37, 38, 26,
            35, 36, 37, 38, 27,
            35, 36, 37, 38, 28,
            _EOS_ID,
        ],
    }


# ---------------------------------------------------------------------------
# Task A (`fs-ul5e`): Gemma-4 MTP decode_fn seams (unconstrained, constrained, engine callers)
# ---------------------------------------------------------------------------


def test_gemma4_mtp_unconstrained_and_constrained_decode_fn_cpu() -> None:
    """Both `run_decode_mtp` paths exempt LaTeX/Markdown/JSON/Python while breaking prose & `p=1..8` loops."""
    for fn in (run_decode_mtp, _run_decode_mtp_unconstrained):
        sig = inspect.signature(fn)
        assert "decode_fn" in sig.parameters
        assert sig.parameters["decode_fn"].default is None

    dec_fn = lambda seq: _Tok().decode(list(seq))
    benign = _benign_seqs()
    prose_loop = [
        40, 41, 42, 43, 44,
        40, 41, 42, 43, 45,
        40, 41, 42, 43, 46,
        40, 41, 42, 43, 47,
        40, 41, 42, 43, 48,
        40, 41, 42, 43, 49,
        _EOS_ID,
    ]
    periodic_cases = {
        "p1": [40] * 8 + [_EOS_ID],
        "p2": [40, 41] * 4 + [40, _EOS_ID],
        "p3": [40, 41, 42] * 3 + [40, _EOS_ID],
        "p8": [40, 41, 42, 43, 44, 45, 46, 47] * 3 + [40, _EOS_ID],
    }

    # 1. Unconstrained MTP (`_pick_unconstrained` seam)
    for name, seq in benign.items():
        model = _ScriptedMtpModel(seq)
        cache = {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}
        res = run_decode_mtp(
            model,  # type: ignore[arg-type]
            _ScriptedDrafter(seq),  # type: ignore[arg-type]
            frozenset({_EOS_ID}),
            None,
            mx.array(_row_lg(seq[0])[None, None, :], dtype=mx.float32),
            mx.array([4], dtype=mx.int32),
            cache,
            1,
            max_tokens=len(seq),
            draft_k=2,
            repeat_4gram_breaker=True,
            decode_fn=dec_fn,
        )
        assert res["gen_toks"][0] == seq[:-1], f"unconstrained MTP deflected benign {name}"
        assert model.lm_head_calls == 0

    for name, seq in [("prose_4gram", prose_loop), *periodic_cases.items()]:
        model = _ScriptedMtpModel(seq)
        cache = {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}
        res = run_decode_mtp(
            model,  # type: ignore[arg-type]
            _ScriptedDrafter(seq),  # type: ignore[arg-type]
            frozenset({_EOS_ID}),
            None,
            mx.array(_row_lg(seq[0])[None, None, :], dtype=mx.float32),
            mx.array([4], dtype=mx.int32),
            cache,
            1,
            max_tokens=len(seq),
            draft_k=2,
            repeat_4gram_breaker=True,
            decode_fn=dec_fn,
        )
        assert _ALT_TOK in res["gen_toks"][0], f"unconstrained MTP missed loop {name}"
        assert model.lm_head_calls >= 1

    # Backward-compat when decode_fn=None on stub model without tokenizer: LaTeX 4-gram is penalized
    latex_seq = benign["latex"]
    model_legacy = _ScriptedMtpModel(latex_seq, attach_tokenizer=False)
    res_legacy = run_decode_mtp(
        model_legacy,  # type: ignore[arg-type]
        _ScriptedDrafter(latex_seq),  # type: ignore[arg-type]
        frozenset({_EOS_ID}),
        None,
        mx.array(_row_lg(latex_seq[0])[None, None, :], dtype=mx.float32),
        mx.array([4], dtype=mx.int32),
        {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)},
        1,
        max_tokens=len(latex_seq),
        draft_k=2,
        repeat_4gram_breaker=True,
        decode_fn=None,
    )
    assert _ALT_TOK in res_legacy["gen_toks"][0]

    # Auto-resolution via model.tokenizer when decode_fn=None
    model_auto = _ScriptedMtpModel(latex_seq, attach_tokenizer=True)
    res_auto = run_decode_mtp(
        model_auto,  # type: ignore[arg-type]
        _ScriptedDrafter(latex_seq),  # type: ignore[arg-type]
        frozenset({_EOS_ID}),
        None,
        mx.array(_row_lg(latex_seq[0])[None, None, :], dtype=mx.float32),
        mx.array([4], dtype=mx.int32),
        {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)},
        1,
        max_tokens=len(latex_seq),
        draft_k=2,
        repeat_4gram_breaker=True,
        decode_fn=None,
    )
    assert res_auto["gen_toks"][0] == latex_seq[:-1]

    # 2. Constrained MTP (`_row_repeat_penalties` seam)
    gram = _AllowAllGrammar()
    for name, seq in benign.items():
        model_c = _ScriptedMtpModel(seq)
        cache_c = {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}
        res_c = run_decode_mtp(
            model_c,  # type: ignore[arg-type]
            _ScriptedDrafter(seq),  # type: ignore[arg-type]
            frozenset({_EOS_ID}),
            gram,  # type: ignore[arg-type]
            mx.array(_row_lg(seq[0])[None, None, :], dtype=mx.float32),
            mx.array([4], dtype=mx.int32),
            cache_c,
            1,
            max_tokens=len(seq),
            draft_k=2,
            enable_ff_jump=False,
            repeat_4gram_breaker=True,
            decode_fn=dec_fn,
        )
        assert res_c["gen_toks"][0] == seq, f"constrained MTP deflected benign {name}"

    for name, seq in [("prose_4gram", prose_loop), ("p1", periodic_cases["p1"]), ("p8", periodic_cases["p8"])]:
        model_c = _ScriptedMtpModel(seq)
        cache_c = {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}
        res_c = run_decode_mtp(
            model_c,  # type: ignore[arg-type]
            _ScriptedDrafter(seq),  # type: ignore[arg-type]
            frozenset({_EOS_ID}),
            gram,  # type: ignore[arg-type]
            mx.array(_row_lg(seq[0])[None, None, :], dtype=mx.float32),
            mx.array([4], dtype=mx.int32),
            cache_c,
            1,
            max_tokens=len(seq),
            draft_k=2,
            enable_ff_jump=False,
            repeat_4gram_breaker=True,
            decode_fn=dec_fn,
        )
        assert _ALT_TOK in res_c["gen_toks"][0], f"constrained MTP missed loop {name}"

    # Constrained backward-compat when decode_fn=None and no tokenizer attached -> penalizes LaTeX
    model_c_legacy = _ScriptedMtpModel(latex_seq, attach_tokenizer=False)
    res_c_legacy = run_decode_mtp(
        model_c_legacy,  # type: ignore[arg-type]
        _ScriptedDrafter(latex_seq),  # type: ignore[arg-type]
        frozenset({_EOS_ID}),
        gram,  # type: ignore[arg-type]
        mx.array(_row_lg(latex_seq[0])[None, None, :], dtype=mx.float32),
        mx.array([4], dtype=mx.int32),
        {"swa_cap": 64, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)},
        1,
        max_tokens=len(latex_seq),
        draft_k=2,
        enable_ff_jump=False,
        repeat_4gram_breaker=True,
        decode_fn=None,
    )
    assert _ALT_TOK in res_c_legacy["gen_toks"][0]


def test_gemma4_engine_plumbs_decode_fn_to_all_three_mtp_call_sites_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify all 3 `run_decode_mtp` call sites in `FastGemma4Engine` pass a working `decode_fn`."""
    seen_decode_fns: list[Any] = []

    def _capture_mtp(*_args: Any, **kw: Any) -> dict[str, Any]:
        seen_decode_fns.append(kw.get("decode_fn"))
        return {
            "decode_sec": 0.01,
            "gen_toks": [[10, 11]],
            "tot_out_tok": 2,
            "ff_tokens": 0,
            "used_speculative": True,
            "speculative_backend": "mtp",
        }

    monkeypatch.setattr(g4_engine_mod, "run_decode_mtp", _capture_mtp)

    class _StubTok:
        bos_token_id = 2
        stop_token_ids = frozenset({0})

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return _Tok().decode(list(ids))

    # Common base engine builder
    def _make_eng(*, slot_mtp: bool) -> FastGemma4Engine:
        e = FastGemma4Engine.__new__(FastGemma4Engine)
        e.tokenizer = _StubTok()  # type: ignore[assignment]
        e.default_mode = "gpu"
        e.profile = "auto"
        e.ane_available = False
        e.default_max_b_slots = 4
        e._gpu_lock = threading.Lock()
        e.mtp_drafter = object()  # type: ignore[assignment]
        e._mtp_drafter_auto = False
        e._mtp_drafter_auto_attempted = True
        e._kv_i8_requested = False
        e.encode_prompts = lambda prompts, **_kw: [[2, 5, 6] for _ in prompts]  # type: ignore[method-assign]
        e.get_prefix_kv = lambda _ids: {"l_sys": 0, "k_sys": [], "v_sys": []}  # type: ignore[method-assign]
        e._maybe_get_ane_ring = lambda *_a, **_kw: None  # type: ignore[method-assign]
        e._engine_apple10_nax = lambda: False  # type: ignore[method-assign]
        e._maybe_ensure_mtp_drafter = lambda **_kw: e.mtp_drafter  # type: ignore[method-assign]
        e._has_mtp_drafter_candidate = lambda: True  # type: ignore[method-assign]

        class _BatchModel:
            window_size = 512
            kv_i8 = False

            def prefill_prefix(self, _ids: Any) -> dict[str, Any]:
                return {"l_sys": 0, "k_sys": [], "v_sys": []}

            def make_batch_cache(self, _pkv: Any, **_kw: Any) -> dict[str, Any]:
                return {"_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}

            def prefill_suffix_batch(self, _sufs: Any, cache: dict[str, Any], **_kw: Any):
                cache["_last_x_in"] = mx.zeros((1, 1, 4), dtype=mx.float32)
                return mx.zeros((1, 1, 8), dtype=mx.float32), mx.array([3], dtype=mx.int32)

            def prefill_multimodal_b1(self, _ids: Any, _emb: Any, cache: dict[str, Any], **_kw: Any):
                cache["_last_x_in"] = mx.zeros((1, 1, 4), dtype=mx.float32)
                return mx.zeros((1, 1, 8), dtype=mx.float32), mx.array([3], dtype=mx.int32)

        class _SlotModel(_BatchModel):
            def make_slot_cache(self, _pkv: Any, **_kw: Any) -> dict[str, Any]:
                return {"swa_cap": 512, "_last_x_in": mx.zeros((1, 1, 4), dtype=mx.float32)}

            def prefill_slots_lazy_lg(self, _sufs: Any, _slots: Any, cache: dict[str, Any], **_kw: Any):
                cache["_last_x_in"] = mx.zeros((1, 1, 4), dtype=mx.float32)
                return mx.zeros((1, 1, 4), dtype=mx.float32), mx.array([10], dtype=mx.int32), [3]

        e.model = (_SlotModel() if slot_mtp else _BatchModel())  # type: ignore[assignment]
        return e

    # Site 1: _generate_multimodal (engine.py ~1202)
    e1 = _make_eng(slot_mtp=False)
    e1._prepare_multimodal_prefill = lambda *_a, **_kw: ([2, 5, 6], mx.zeros((1, 3, 4), dtype=mx.float32), 0.01, 1)  # type: ignore[method-assign]
    e1._generate_multimodal("hi", [np.zeros((8, 8, 3), dtype=np.uint8)], max_tokens=16)

    # Site 2: generate_batch -> _decode_wave (engine.py ~2392, non-slot model)
    e2 = _make_eng(slot_mtp=False)
    e2.generate_batch(["hi"], max_tokens=16, speculative=True)

    # Site 3: generate_batch -> slot MTP wave (engine.py ~2579, slot model)
    e3 = _make_eng(slot_mtp=True)
    e3.generate_batch(["hi"], max_tokens=16, speculative=True)

    assert len(seen_decode_fns) == 3
    for idx, dfn in enumerate(seen_decode_fns):
        assert callable(dfn), f"call site {idx + 1} did not pass callable decode_fn"
        assert dfn((10, 11, 12, 13)) == "\\frac{1}{"


# ---------------------------------------------------------------------------
# Task B (`fs-h5fo`): Gemma-4 default tail answer-reserve budget guard
# ---------------------------------------------------------------------------


def test_gemma4_auto_answer_reserve_resolver_boundaries_cpu() -> None:
    """Verify exact `(thinking_budget, reserve)` math and bypass conditions."""
    assert _resolve_auto_answer_reserve(
        max_tokens=512, enable_thinking=True, explicit_thinking_budget=None, explicit_reasoning_budget=None
    ) == (384, 128)
    assert _resolve_auto_answer_reserve(
        max_tokens=1024, enable_thinking=True, explicit_thinking_budget=None, explicit_reasoning_budget=None
    ) == (896, 128)
    assert _resolve_auto_answer_reserve(
        max_tokens=2048, enable_thinking=True, explicit_thinking_budget=None, explicit_reasoning_budget=None
    ) == (1920, 128)

    # Below threshold (<512), thinking off, explicit budgets, or explicit opt-out -> None
    for low_mt in (1, 64, 256, 511):
        assert (
            _resolve_auto_answer_reserve(
                max_tokens=low_mt,
                enable_thinking=True,
                explicit_thinking_budget=None,
                explicit_reasoning_budget=None,
            )
            is None
        )
    assert (
        _resolve_auto_answer_reserve(
            max_tokens=1024, enable_thinking=False, explicit_thinking_budget=None, explicit_reasoning_budget=None
        )
        is None
    )
    assert (
        _resolve_auto_answer_reserve(
            max_tokens=1024, enable_thinking=True, explicit_thinking_budget=600, explicit_reasoning_budget=None
        )
        is None
    )
    assert (
        _resolve_auto_answer_reserve(
            max_tokens=1024, enable_thinking=True, explicit_thinking_budget=0, explicit_reasoning_budget=None
        )
        is None
    )
    assert (
        _resolve_auto_answer_reserve(
            max_tokens=1024, enable_thinking=True, explicit_thinking_budget=None, explicit_reasoning_budget=64
        )
        is None
    )
    assert (
        _resolve_auto_answer_reserve(
            max_tokens=1024,
            enable_thinking=True,
            explicit_thinking_budget=None,
            explicit_reasoning_budget=None,
            auto_answer_reserve=False,
        )
        is None
    )


def test_gemma4_auto_answer_reserve_natural_close_and_truncation_recovery_cpu() -> None:
    """Natural close is bit-exact with 0 Pass-2 calls; unclosed thinking recovers final answer within `max_tokens`."""

    class _ThinkTok:
        bos_token_id = 2
        channel_open_id = 100
        channel_close_id = 101
        stop_token_ids = frozenset({1})

        def encode_channel_close_suffix(self) -> list[int]:
            return [107, 101]

        def decode_answer_and_reasoning(self, ids: list[int]) -> tuple[str, str | None, list[int]]:
            if 100 in ids and 101 in ids:
                c_pos = len(ids) - 1 - ids[::-1].index(101)
                ans_ids = [t for t in ids[c_pos + 1 :] if t != 1]
                ans = "".join(f"t{t}" for t in ans_ids)
                return ans, "chain", ans_ids
            if 100 in ids:
                return "", "unclosed", []
            return "".join(f"t{t}" for t in ids), None, list(ids)

    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.tokenizer = _ThinkTok()  # type: ignore[assignment]
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.default_max_b_slots = 16

    pass1_calls: list[dict[str, Any]] = []
    pass2_calls: list[dict[str, Any]] = []

    def _encode_prompts(prompts, *, enable_thinking: bool = False, **_kw):
        assert enable_thinking is True
        return [[2, 50 + i] for i in range(len(prompts))]

    # Doc 0: natural close + answer within Pass-1 (finish_reason="stop")
    # Doc 1: natural close inside Pass-1, long answer hitting Pass-1 length (last_close > last_open -> continue w/o inject)
    # Doc 2: unclosed <|channel> hitting Pass-1 length -> forced close + answer in Pass-2 within reserve!
    doc0_toks = [100, 11, 12, 101, 20, 21]
    doc1_p1_toks = [100, 11, 101] + [30] * 893  # total 896 tokens, already closed
    doc2_p1_toks = [100] + [15] * 895  # total 896 tokens, still inside <|channel>

    def _fake_pass1_generate_batch(prompts, **kw):
        pass1_calls.append(dict(kw))
        assert kw["max_tokens"] == 896
        assert kw["enable_thinking"] is True
        assert kw["auto_answer_reserve"] is False  # prevents infinite recursion!
        return GenerationBatchResult(
            items=[
                GenerationItem("t20t21", None, list(doc0_toks), 2, len(doc0_toks), False, True, "stop", reasoning="chain"),
                GenerationItem("p1", None, list(doc1_p1_toks), 2, len(doc1_p1_toks), False, True, "length", reasoning="chain"),
                GenerationItem("", None, list(doc2_p1_toks), 2, len(doc2_p1_toks), False, True, "length", reasoning="unclosed"),
            ],
            stats={"completion_tokens": len(doc0_toks) + len(doc1_p1_toks) + len(doc2_p1_toks), "decode_sec": 0.1, "prefill_sec": 0.05},
        )

    def _fake_pass2_rolling(*, sys_ids, suf_ids_list, max_tokens, B_slots, **_kw):
        pass2_calls.append({"sys_ids": list(sys_ids), "suf_ids_list": [list(s) for s in suf_ids_list], "max_tokens": max_tokens, "B_slots": B_slots})
        # Doc 1 gets continuation [31, 32, 1]; Doc 2 gets recovered answer [42, 1]
        return {"gen_toks": [[31, 32, 1], [42, 1]], "prefill_sec": 0.01, "decode_sec": 0.02, "tot_out_tok": 5}

    eng.encode_prompts = _encode_prompts  # type: ignore[method-assign]
    eng.generate_batch = _fake_pass1_generate_batch  # type: ignore[method-assign]
    eng.run_rolling = _fake_pass2_rolling  # type: ignore[method-assign]

    res = FastGemma4Engine.generate_batch(eng, ["q0", "q1", "q2"], enable_thinking=True, max_tokens=1024)

    assert len(pass1_calls) == 1
    assert len(pass2_calls) == 1
    assert pass2_calls[0]["max_tokens"] == 128  # exact tail reserve = min(128, 1024 // 4)
    assert res.stats["auto_answer_reserve"] is True
    assert res.stats["thinking_budget"] == 896
    assert res.stats["answer_max_tokens"] == 128
    assert res.stats["pass1_done_count"] == 1
    assert res.stats["pass2_count"] == 2
    assert res.stats["pass2_forced_close"] == 1  # ONLY doc 2 forced closed; doc 1 continued cleanly!
    assert res.stats["injected_close_tokens"] == 2

    # Doc 0: 100% bit-exact untouched Pass-1 item
    assert res.items[0].token_ids == doc0_toks
    assert res.items[0].text == "t20t21"
    assert res.items[0].finish_reason == "stop"

    # Doc 1: natural close before 896 -> NO injected close suffix, exact seamless continuation <= 1024
    p2_doc1_prompt = pass2_calls[0]["sys_ids"] + pass2_calls[0]["suf_ids_list"][0]
    assert p2_doc1_prompt == [2, 51] + doc1_p1_toks  # no [107, 101] injected!
    assert res.items[1].token_ids == doc1_p1_toks + [31, 32, 1]
    assert res.items[1].completion_tokens == 899 <= 1024
    assert res.items[1].finish_reason == "stop"

    # Doc 2: unclosed thinking at 896 -> injected [107, 101] + recovered non-empty answer within max_tokens=1024!
    p2_doc2_prompt = pass2_calls[0]["sys_ids"] + pass2_calls[0]["suf_ids_list"][1]
    assert p2_doc2_prompt == [2, 52] + doc2_p1_toks + [107, 101]
    assert res.items[2].text == "t42"
    assert res.items[2].finish_reason == "stop"
    assert res.items[2].completion_tokens == 898 <= 1024


def test_gemma4_auto_answer_reserve_opt_outs_and_legacy_bypass_cpu() -> None:
    """`<512`, `enable_thinking=False`, explicit budgets, `json_schema`, and `auto_answer_reserve=False` bypass auto-reserve."""

    class _StopSinglePass(Exception):
        pass

    class _AbortLock:
        def __enter__(self) -> None:
            raise _StopSinglePass()

        def __exit__(self, *_a: Any) -> bool:
            return False

    eng = FastGemma4Engine.__new__(FastGemma4Engine)
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng._gpu_lock = _AbortLock()  # type: ignore[assignment]

    two_pass_calls: list[dict[str, Any]] = []
    eng._generate_two_pass_bounded_thinking = lambda *_a, **kw: two_pass_calls.append(kw)  # type: ignore[method-assign]

    # Cases that MUST stay on single-pass (never enter two-pass)
    bypass_cases = [
        {"enable_thinking": True, "max_tokens": 64},
        {"enable_thinking": True, "max_tokens": 256},
        {"enable_thinking": True, "max_tokens": 511},
        {"enable_thinking": False, "max_tokens": 1024},
        {"enable_thinking": True, "max_tokens": 1024, "auto_answer_reserve": False},
        {"enable_thinking": True, "max_tokens": 1024, "reasoning_budget": 128},
        {"enable_thinking": True, "max_tokens": 1024, "thinking_budget_tokens": 0},
        {"enable_thinking": True, "max_tokens": 1024, "json_schema": {"type": "object"}},
    ]
    for kw in bypass_cases:
        with pytest.raises(_StopSinglePass):
            FastGemma4Engine.generate_batch(eng, ["prompt"], **kw)
    assert two_pass_calls == []

    # Explicit thinking_budget_tokens=600 uses caller's exact budget & answer_budget=max_tokens (auto_answer_reserve_applied=False)
    FastGemma4Engine.generate_batch(eng, ["prompt"], enable_thinking=True, thinking_budget_tokens=600, max_tokens=1024)
    assert len(two_pass_calls) == 1
    assert two_pass_calls[0]["thinking_budget"] == 600
    assert two_pass_calls[0]["answer_budget"] == 1024
    assert two_pass_calls[0]["auto_answer_reserve_applied"] is False

    # generate() forwards auto_answer_reserve cleanly to generate_batch()
    seen_batch_kw: list[dict[str, Any]] = []
    eng.generate_batch = lambda prompts, **kw: (  # type: ignore[method-assign]
        seen_batch_kw.append(kw),
        GenerationBatchResult(items=[GenerationItem("ok", None, [1], 1, 1, False, True, "stop")]),
    )[1]
    eng.generate("hello", enable_thinking=True, max_tokens=1024, auto_answer_reserve=False)
    assert seen_batch_kw[-1]["auto_answer_reserve"] is False
