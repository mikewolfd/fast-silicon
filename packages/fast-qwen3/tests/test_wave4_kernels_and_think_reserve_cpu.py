"""Wave-4 (`fs-ul5e`, `fs-h5fo`, & `fs-i7h3`) CPU tests for Qwen3 kernels `decode_fn`, auto answer-reserve, & `kv_sketch_k`."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from fast_qwen3.engine import FastQwen3Engine, _resolve_qwen3_thinking_budget
from fast_qwen3.kernels import find_repeated_4gram_penalties
from fast_qwen3.model import FastQwen3Model, GrowingKVCache, Qwen3Config
from fast_qwen3.tokenizer import MIN_RECOMMENDED_THINKING_BUDGET


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Task A (`fs-ul5e`): `kernels.find_repeated_4gram_penalties` `decode_fn` forwarding
# ---------------------------------------------------------------------------


def test_qwen3_find_repeated_4gram_penalties_decode_fn_cpu() -> None:
    """`find_repeated_4gram_penalties` forwards `decode_fn`, sparing structural motifs & catching loops."""
    sig = inspect.signature(find_repeated_4gram_penalties)
    assert "decode_fn" in sig.parameters
    assert sig.parameters["decode_fn"].default is None

    tok_map = {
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
    }
    dec_fn = lambda seq: "".join(tok_map.get(int(t), "") for t in seq)

    def _hist(quad: tuple[int, int, int, int], seps: tuple[int, int, int, int]) -> list[int]:
        a, b, c, d = quad
        out: list[int] = []
        for s in seps:
            out.extend([a, b, c, d, s])
        out.extend([a, b, c])
        return out

    # 1. Benign LaTeX, Markdown table, JSON, Python motifs exempted when decode_fn is passed
    for name, quad, seps in (
        ("latex", (10, 11, 12, 13), (14, 15, 16, 17)),
        ("markdown", (20, 21, 20, 22), (23, 24, 25, 26)),
        ("json", (31, 32, 33, 34), (23, 24, 25, 26)),
        ("python", (35, 36, 37, 38), (23, 24, 25, 26)),
    ):
        h = _hist(quad, seps)
        assert find_repeated_4gram_penalties(h, decode_fn=dec_fn) == {}, f"{name} falsely penalized"
        # Backward-compat: decode_fn=None retains original penalty behavior
        assert quad[3] in find_repeated_4gram_penalties(h, decode_fn=None)

    # 2. Genuine prose 4-gram loop & exact periodic p=1..8 cycles still penalized even with decode_fn
    prose_h = _hist((40, 41, 42, 43), (44, 45, 46, 47))
    assert 43 in find_repeated_4gram_penalties(prose_h, decode_fn=dec_fn)
    assert 40 in find_repeated_4gram_penalties([40] * 6, decode_fn=dec_fn)
    assert 10 in find_repeated_4gram_penalties([10] * 6, decode_fn=dec_fn)
    assert 40 in find_repeated_4gram_penalties([40, 41] * 4, decode_fn=dec_fn)
    assert 40 in find_repeated_4gram_penalties([40, 41, 42] * 3, decode_fn=dec_fn)
    assert 40 in find_repeated_4gram_penalties([40, 41, 42, 43, 44, 45, 46, 47] * 3, decode_fn=dec_fn)


# ---------------------------------------------------------------------------
# Task B (`fs-h5fo`): Qwen3 default answer-reserve budget guard
# ---------------------------------------------------------------------------


def test_qwen3_resolve_thinking_budget_boundaries_cpu() -> None:
    """Verify exact `(thinking_budget, bound_answer_to_total)` resolution & valley guard."""
    assert MIN_RECOMMENDED_THINKING_BUDGET == 384

    # Auto-reserve activates ONLY for enable_thinking=True, no explicit budget, max_tokens >= 512
    assert _resolve_qwen3_thinking_budget(max_tokens=512, enable_thinking=True, thinking_budget_tokens=None) == (384, True)
    assert _resolve_qwen3_thinking_budget(max_tokens=1024, enable_thinking=True, thinking_budget_tokens=None) == (896, True)
    assert _resolve_qwen3_thinking_budget(max_tokens=2048, enable_thinking=True, thinking_budget_tokens=None) == (1920, True)

    # Boundary max_tokens < 512 -> exact legacy validate_thinking_budget behavior (384, unbounded answer)
    for low_mt in (64, 256, 511):
        assert _resolve_qwen3_thinking_budget(max_tokens=low_mt, enable_thinking=True, thinking_budget_tokens=None) == (384, False)

    # enable_thinking=False -> disabled
    assert _resolve_qwen3_thinking_budget(max_tokens=1024, enable_thinking=False, thinking_budget_tokens=None) == (0, False)

    # Explicit caller thinking_budget_tokens -> never overridden
    assert _resolve_qwen3_thinking_budget(max_tokens=1024, enable_thinking=True, thinking_budget_tokens=600) == (600, False)
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024, enable_thinking=True, thinking_budget_tokens=64, allow_short_thinking_budget=True
    ) == (64, False)
    with pytest.raises(ValueError, match="truncated-thinking valley"):
        _resolve_qwen3_thinking_budget(max_tokens=1024, enable_thinking=True, thinking_budget_tokens=128)

    # Explicit opt-out auto_answer_reserve=False -> legacy (384, False)
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024, enable_thinking=True, thinking_budget_tokens=None, auto_answer_reserve=False
    ) == (384, False)

    # Positive engine default_thinking_budget -> treated as explicit engine policy
    assert _resolve_qwen3_thinking_budget(
        max_tokens=1024, enable_thinking=True, thinking_budget_tokens=None, default_thinking_budget=512
    ) == (512, False)


def _make_scripted_qwen3_engine(
    *,
    think_script: list[int],
    answer_script: list[int],
) -> tuple[FastQwen3Engine, dict[str, Any]]:
    """Build a minimal `FastQwen3Engine` backed by a deterministic scripted model (ZERO GPU)."""
    vocab_n = 32
    eos_id = 1
    think_open_id = 2
    think_close_id = 3
    nl_id = 4
    ans_toks = {10: "A", 11: "n", 12: "s", 13: ":", 14: "4", 15: "2"}
    think_toks = {20: "t", 21: "h", 22: "i", 23: "n", 24: "k"}

    class _FakeTok:
        eos_token_id = eos_id
        stop_token_ids = frozenset({eos_id})
        vocab_size = vocab_n

        def __init__(self) -> None:
            self.think_open_id = think_open_id
            self.think_close_id = think_close_id

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if "</think>" in text:
                return [nl_id, think_close_id, nl_id]
            if text == "\n\n":
                return [nl_id]
            return [20] * max(1, len(text))

        def encode_chat(self, prompt: Any, *, system_prompt: str | None = None, enable_thinking: bool = False) -> list[int]:
            _ = (prompt, system_prompt)
            return [5, 6, think_open_id] if enable_thinking else [5, 6, think_open_id, think_close_id]

        def encode_think_close_suffix(self, *, trailing_newline_before_close: bool = True) -> list[int]:
            _ = trailing_newline_before_close
            return [nl_id, think_close_id, nl_id]

        def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
            out: list[str] = []
            for t in ids:
                ti = int(t)
                if ti == think_close_id:
                    if not skip_special_tokens:
                        out.append("</think>")
                elif ti in ans_toks:
                    out.append(ans_toks[ti])
                elif ti in think_toks:
                    out.append(think_toks[ti])
            return "".join(out)

    trace: dict[str, Any] = {"phase": "think", "think_pos": 0, "ans_pos": 0, "close_suffix_seen": []}

    class _ScriptedModel:
        vocab_remap = None
        has_full_vocab_fallback = False
        model_dir = None
        cfg = SimpleNamespace(hidden_size=16, is_moe=False, head_dim=64)

        def __init__(self) -> None:
            self.vocab_n = vocab_n

        def make_cache(self, **_kw: Any) -> list[Any]:
            return []

        def forward_hidden(self, toks: mx.array, cache: Any, **_kw: Any) -> mx.array:
            _ = cache
            t_list = [int(x) for x in np.asarray(toks).reshape(-1).tolist()]
            if t_list == [nl_id] or think_close_id in t_list:
                # Close suffix forwarded -> transition scripted stream to answer phase!
                if trace["phase"] == "think":
                    trace["close_suffix_seen"].append(list(t_list))
                    trace["phase"] = "answer"
            if trace["phase"] == "think":
                pos = trace["think_pos"]
                nxt = think_script[pos] if pos < len(think_script) else think_script[-1]
                trace["think_pos"] += 1
            else:
                pos = trace["ans_pos"]
                nxt = answer_script[pos] if pos < len(answer_script) else eos_id
                trace["ans_pos"] += 1
            h = mx.full((1, int(toks.shape[1]), 4), float(nxt), dtype=mx.float32)
            return h

        def project_logits(self, h: mx.array, **_kw: Any) -> mx.array:
            tid = int(round(float(np.asarray(h[0, -1, 0]).item())))
            lg = np.full((1, 1, vocab_n), -20.0, dtype=np.float32)
            lg[0, 0, tid] = 20.0
            return mx.array(lg, dtype=mx.float32)

    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.model = _ScriptedModel()  # type: ignore[assignment]
    eng.tokenizer = _FakeTok()  # type: ignore[assignment]
    eng.mtp_drafter = None
    eng.default_mode = "gpu"
    eng.default_enable_thinking = False
    eng.default_thinking_budget = 0
    eng.max_prefix_cache_entries = 0
    eng.prefix_tree = None
    eng.kv_i8_mode = "bf16"
    eng.kv_sketch_k = None
    eng.default_max_b_slots = 4
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng._rolling_auto_host = False
    eng._mlx_cache_limit_mb = 0
    eng._grammar_cache = {}  # type: ignore[assignment]
    eng._prefix_cache = {}  # type: ignore[assignment]
    eng._new_to_old = np.arange(vocab_n, dtype=np.int32)
    eng._new_to_old_mx = mx.array(eng._new_to_old, dtype=mx.int32)
    import threading
    eng._lock = threading.RLock()
    eng._memory_governor = SimpleNamespace(adapt=lambda bs, **_kw: SimpleNamespace(b_slots=bs))  # type: ignore[assignment]
    return eng, trace


def test_qwen3_auto_answer_reserve_natural_close_and_truncation_recovery_cpu() -> None:
    """Natural close is bit-exact; unclosed thinking hits `max_tokens - reserve` and emits non-empty answer."""
    think_close_id = 3
    eos_id = 1
    # Unique non-looping thinking tokens cycling over 5 tokens (never hits p=1..8 or 4-gram >=4 in 12 tokens)
    short_think = [20, 21, 22, 23, 24, 21, 23, 20, 24, 22, think_close_id]
    short_ans = [10, 11, 12, 13, 14, 15, eos_id]  # "Ans:42"

    # 1. Natural close before `max_tokens - reserve`: 100% token-for-token identical to auto_answer_reserve=False!
    eng_on, tr_on = _make_scripted_qwen3_engine(think_script=short_think, answer_script=short_ans)
    eng_off, tr_off = _make_scripted_qwen3_engine(think_script=short_think, answer_script=short_ans)

    res_on = eng_on.generate("21*2?", enable_thinking=True, max_tokens=1024, speculative=False, auto_answer_reserve=True)
    res_off = eng_off.generate("21*2?", enable_thinking=True, max_tokens=1024, speculative=False, auto_answer_reserve=False)
    assert res_on.token_ids == res_off.token_ids == [10, 11, 12, 13, 14, 15]
    assert res_on.text == res_off.text == "Ans:42"
    assert res_on.reasoning == res_off.reasoning
    assert res_on.finish_reason == "stop"
    assert tr_on["close_suffix_seen"] == [[4]]  # natural close only appended "\n\n"

    # 2. Unclosed thinking hitting `max_tokens - reserve` (`512 - 128 = 384`): forces close & recovers final answer!
    rng = np.random.default_rng(7)
    never_close_think = [int(x) for x in rng.integers(20, 25, size=600)]
    eng_rec, tr_rec = _make_scripted_qwen3_engine(think_script=never_close_think, answer_script=short_ans)
    bat_rec = eng_rec.generate_batch(["hard proof"], enable_thinking=True, max_tokens=512, speculative=False)
    it_rec = bat_rec.items[0]
    assert bat_rec.stats["auto_answer_reserve"] is True
    assert bat_rec.stats["thinking_budget"] == 384
    assert tr_rec["close_suffix_seen"] == [[4, think_close_id, 4]]  # forced close suffix!
    assert it_rec.text == "Ans:42"
    assert it_rec.finish_reason == "stop"
    assert len(it_rec.token_ids) == 6
    assert len(it_rec.reasoning or "") == 384  # stopped thinking right at max_tokens - reserve = 384
    assert tr_rec["think_pos"] == 385  # 1 prefill + 384 thinking steps

    # 3. Unclosed thinking + long non-looping answer exhausting reserve=128 stays strictly bounded at max_tokens=512!
    rng_a = np.random.default_rng(19)
    long_ans = [int(x) for x in rng_a.integers(10, 16, size=240)]
    eng_cap, tr_cap = _make_scripted_qwen3_engine(think_script=never_close_think, answer_script=long_ans)
    it_cap = eng_cap.generate("long answer", enable_thinking=True, max_tokens=512, speculative=False)
    assert len(it_cap.token_ids) == 128  # exact tail reserve!
    assert it_cap.finish_reason == "length"
    assert len(it_cap.text) > 0
    assert len(it_cap.reasoning or "") == 384
    assert tr_cap["think_pos"] == 385

    # 4. Natural close early + long non-looping answer gets remaining total budget (`max_tokens - think_tokens_used`)!
    long_ans_1024 = [int(x) for x in rng_a.integers(10, 16, size=1200)]
    eng_rem, tr_rem = _make_scripted_qwen3_engine(think_script=short_think, answer_script=long_ans_1024)
    it_rem = eng_rem.generate("verbose answer", enable_thinking=True, max_tokens=512, speculative=False)
    assert len(it_rem.token_ids) == 512 - len(short_think)  # remaining total budget!
    assert it_rem.finish_reason == "length"
    assert tr_rem["close_suffix_seen"] == [[4]]

    # 5. Legacy preservation: max_tokens=256 (<512), explicit thinking_budget_tokens=400, enable_thinking=False
    eng_low, _ = _make_scripted_qwen3_engine(think_script=never_close_think, answer_script=long_ans_1024)
    bat_low = eng_low.generate_batch(["short cap"], enable_thinking=True, max_tokens=256, speculative=False)
    assert "auto_answer_reserve" not in bat_low.stats
    assert len(bat_low.items[0].token_ids) == 256  # legacy: full max_tokens for Phase 2!
    assert len(bat_low.items[0].reasoning or "") == 384

    eng_exp, _ = _make_scripted_qwen3_engine(think_script=never_close_think, answer_script=short_ans)
    bat_exp = eng_exp.generate_batch(
        ["explicit"], enable_thinking=True, thinking_budget_tokens=400, max_tokens=1024, speculative=False
    )
    assert "auto_answer_reserve" not in bat_exp.stats
    assert len(bat_exp.items[0].reasoning or "") == 400
    assert bat_exp.items[0].text == "Ans:42"


# ---------------------------------------------------------------------------
# Bonus Polish (`fs-i7h3`): `FastQwen3Engine` allows `kv_sketch_k` with `q8` & `q4_quarot`
# ---------------------------------------------------------------------------


def _make_tiny_qwen3_model_and_tok(tmp_path: Path) -> tuple[FastQwen3Model, Any]:
    from test_fast_qwen3_cpu import _make_synthetic_qwen3_weights, _make_tiny_byte_tokenizer

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = Qwen3Config(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=128,
        vocab_size=tok.vocab_size,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        layer_types=("linear_attention", "full_attention"),
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
    )
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, include_mtp=False))
    return model, tok


def test_qwen3_engine_kv_sketch_supports_q8_and_q4_quarot_and_rejects_invalid_cpu(tmp_path: Path) -> None:
    """`fs-i7h3` polish: `FastQwen3Engine` accepts `kv_sketch_k` with `bf16`, `q8`, `q4_quarot`, `True`, `auto`."""
    model, tok = _make_tiny_qwen3_model_and_tok(tmp_path)

    for kv_arg, expected_mode in (
        ("bf16", "bf16"),
        (False, "bf16"),
        ("q8", "q8"),
        (True, "q8"),
        ("q4_quarot", "q4_quarot"),
        ("auto", "q4_quarot"),
    ):
        eng = FastQwen3Engine(
            model=model,
            tokenizer=tok,
            kv_i8=kv_arg,
            kv_sketch_k=512,
            kv_sketch_min_len=2048,
            warmup=False,
            prefix_cache_mb=0,
        )
        try:
            if kv_arg == "auto":
                assert eng._resolve_kv_i8(1, 4096) == "bf16"
            resolved = eng._resolve_kv_i8(1, 32768)
            assert resolved == expected_mode, f"kv_i8={kv_arg!r} resolved to {resolved!r}, expected {expected_mode!r}"
            cache = model.make_cache(kv_step=256, kv_i8=resolved, **eng._kv_sketch_kwargs(1))
            assert isinstance(cache[1], GrowingKVCache)
            assert cache[1].kv_mode == expected_mode
            assert cache[1].kv_sketch_k == 512
        finally:
            eng.close()

    # Still rejects genuinely unsupported KV modes & invalid sketch sizes
    with pytest.raises(ValueError, match="Unsupported KV mode"):
        FastQwen3Engine(model=model, tokenizer=tok, kv_i8="fp8_unsupported", kv_sketch_k=512, warmup=False, prefix_cache_mb=0)
    with pytest.raises(ValueError, match="kv_sketch_k must exceed"):
        FastQwen3Engine(model=model, tokenizer=tok, kv_i8="q4_quarot", kv_sketch_k=100, warmup=False, prefix_cache_mb=0)
