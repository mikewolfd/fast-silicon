"""Pure-CPU unit & integration tests for `OvisOCR` GaaD zero-clone speculative grammar (`fs-h1fl` Part B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import llguidance
import mlx.core as mx
import numpy as np
from PIL import Image
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_qwen3.model import GrowingKVCache
from fast_shared.grammar import (
    CanonBPEGuard,
    CanonBPEGuardedMatcher,
    GrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    get_canon_bpe_profile,
    get_whitespace_profile,
    validate_json_against_schema,
)
from fast_ocr.ovis_engine import (
    FastOvisOCREngine,
    _filter_json_safe_drafts,
    _matcher_supports_zero_clone,
    _trim_json_drafts_for_verify_b1,
)
from fast_ocr.preprocess import QwenVisionInputs
from fast_ocr.types import OCRBox, OCRLine, OCRResult


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    """Keep every MLX op strictly on CPU (zero Metal/GPU execution)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _DeepCopyAndRollbackSpyMatcher:
    """Matcher spy counting `deep_copy()`, `rollback()`, and `unsafe_compute_mask_ptr()` invocations."""

    __slots__ = ("_inner", "deep_copy_calls", "rollback_calls", "rollback_tokens", "mask_ptr_calls")

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.deep_copy_calls = 0
        self.rollback_calls = 0
        self.rollback_tokens = 0
        self.mask_ptr_calls = 0

    def validate_tokens(self, tokens: Sequence[int]) -> Any:
        return self._inner.validate_tokens(tokens)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        return int(self._inner.try_consume_tokens(tokens))

    def consume_token(self, tok_id: int) -> bool:
        return bool(self._inner.consume_token(tok_id))

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        return bool(self._inner.consume_tokens(tokens))

    def rollback(self, count: int) -> None:
        n = int(count)
        self.rollback_calls += 1
        self.rollback_tokens += n
        self._inner.rollback(n)

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self.mask_ptr_calls += 1
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> _DeepCopyAndRollbackSpyMatcher:
        self.deep_copy_calls += 1
        return _DeepCopyAndRollbackSpyMatcher(self._inner.deep_copy())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _CloneOnlyMatcherProxy:
    """Reference clone-only matcher lacking `try_consume_tokens`/`rollback` to force the legacy `deep_copy()` oracle."""

    __slots__ = ("_inner", "deep_copy_calls")

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.deep_copy_calls = 0

    def validate_tokens(self, tokens: Sequence[int]) -> Any:
        return self._inner.validate_tokens(tokens)

    def consume_token(self, tok_id: int) -> bool:
        return bool(self._inner.consume_token(tok_id))

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        return bool(self._inner.consume_tokens(tokens))

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> _CloneOnlyMatcherProxy:
        self.deep_copy_calls += 1
        return _CloneOnlyMatcherProxy(self._inner.deep_copy())


class _MergedOCRByteTokenizer:
    """Self-contained byte-level BPE tokenizer with real merges and `llguidance` compatibility."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>", "<vis_start>", "<vis_end>", "<img_tok>", "<vid_tok>"] + sorted(
            pre_tokenizers.ByteLevel.alphabet()
        )
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', '"'),
            ('"', ","),
            ('",', '"'),
            ('"', "}"),
            ("A", "l"),
            ("i", "c"),
            ("ic", "e"),
            ("Al", "ice"),
            ("B", "o"),
            ("Bo", "b"),
            ("L", "A"),
            ("T", "T"),
            ("TT", "E"),
            ("LA", "TTE"),
            ("M", "O"),
            ("C", "H"),
            ("CH", "A"),
            ("MO", "CHA"),
            ("f", "i"),
            ("fi", "r"),
            ("fir", "s"),
            ("firs", "t"),
            ("s", "e"),
            ("se", "c"),
            ("sec", "o"),
            ("seco", "n"),
            ("secon", "d"),
            ("t", "h"),
            ("th", "i"),
            ("thi", "r"),
            ("thir", "d"),
            ("c", "o"),
            ("co", "u"),
            ("cou", "n"),
            ("coun", "t"),
            ("4", "2"),
            ("9", "9"),
        ]
        for left, right in merges:
            merged = left + right
            if merged not in vocab:
                vocab[merged] = len(vocab)
        raw = Tokenizer(BPE(vocab=vocab, merges=merges))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in base_pieces[:7]])
        self._raw = raw
        self.eos_token_id = 1
        self.stop_token_ids = frozenset({1})
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)
        self.vocab_size = int(self._ltok.vocab_size)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            ids = [int(t) for t in ids if int(t) not in self.stop_token_ids and int(t) >= 7]
        return str(self._ltok.decode_str(list(ids)))


class _ScriptedCache(GrowingKVCache):
    """Lightweight `GrowingKVCache` tracking exact offset and rewinds without allocating large KV buffers."""

    def __init__(self) -> None:
        super().__init__(step=64)
        self.rewind_calls = 0

    def rewind_to(self, new_offset: int) -> None:
        self.rewind_calls += 1
        self.offset = int(new_offset)


class _ScriptedOvisLM:
    """Deterministic pure-CPU LM stub driving exact logits by `(seq_position)` for `verify_draft_sequence_b1`."""

    def __init__(
        self,
        vocab_size: int,
        preferred_by_gen_pos: dict[int, int] | Sequence[int],
        *,
        eos_token_id: int,
        prompt_len: int,
        new_to_old: np.ndarray | None = None,
        has_full_vocab_fallback: bool = False,
        hidden_size: int = 8,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = int(eos_token_id)
        self.prompt_len = int(prompt_len)
        self.new_to_old = (
            np.arange(self.vocab_size, dtype=np.int32)
            if new_to_old is None
            else np.asarray(new_to_old, dtype=np.int32)
        )
        self.old_to_new = np.full(self.vocab_size, -1, dtype=np.int32)
        self.old_to_new[self.new_to_old] = np.arange(len(self.new_to_old), dtype=np.int32)
        self.has_full_vocab_fallback = bool(has_full_vocab_fallback)
        self.vocab_n = len(self.new_to_old)
        self.cfg = type(
            "_Cfg",
            (),
            {
                "vocab_size": self.vocab_size,
                "hidden_size": int(hidden_size),
                "linear_conv_kernel_dim": 4,
                "head_dim": 8,
                "rot_dims": 8,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            },
        )()
        if isinstance(preferred_by_gen_pos, dict):
            self.preferred = {int(k): int(v) for k, v in preferred_by_gen_pos.items()}
        else:
            self.preferred = {i: int(t) for i, t in enumerate(preferred_by_gen_pos)}
        self.forward_calls = 0
        self.full_fallback_calls = 0
        self.last_cache: _ScriptedCache | None = None

    def make_cache(self, **_kwargs: Any) -> list[_ScriptedCache]:
        c = _ScriptedCache()
        self.last_cache = c
        return [c]

    def embed_tokens(self, ids: mx.array) -> mx.array:
        b, s = int(ids.shape[0]), int(ids.shape[1])
        return mx.zeros((b, s, int(self.cfg.hidden_size)), dtype=mx.float32)  # guard: allow-fp32

    def forward_hidden(
        self,
        tokens: mx.array | None = None,
        cache: Sequence[_ScriptedCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        rope_offset_delta: int = 0,
        rope_trig: Any = None,
        exact_order: bool | None = None,
    ) -> mx.array:
        _ = (rope_offset_delta, rope_trig, exact_order)
        assert cache is not None and len(cache) >= 1
        self.forward_calls += 1
        c = cache[0]
        seq_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(tokens.shape[1])  # type: ignore[union-attr]
        start_off = int(c.offset)
        c.offset = start_off + seq_len
        # Encode the 0-based `gen_pos` that each hidden slot will predict into channel 0:
        # After prefill (`prompt_len` tokens), last slot predicts `gen_pos = 0`.
        # After consuming `g` generated tokens (`start_off + i == prompt_len + g - 1`), slot `i` predicts `gen_pos = g`.
        h_np = np.zeros((1, seq_len, int(self.cfg.hidden_size)), dtype=np.float32)
        for i in range(seq_len):
            next_gen_pos = (start_off + i + 1) - self.prompt_len
            h_np[0, i, 0] = float(next_gen_pos)
        return mx.array(h_np, dtype=mx.float32)  # guard: allow-fp32

    def project_logits(self, hidden: mx.array, *, full_vocab: bool = False) -> mx.array:
        h_np = np.asarray(hidden.astype(mx.float32))
        b, s, _ = h_np.shape
        if full_vocab:
            self.full_fallback_calls += 1
            v_dim = self.vocab_size
        else:
            v_dim = len(self.new_to_old)
        out = np.full((b, s, v_dim), -2.0, dtype=np.float32)
        for i in range(s):
            gen_pos = int(round(float(h_np[0, i, 0])))
            pref_tok = self.preferred.get(gen_pos, self.eos_token_id)
            if full_vocab:
                if 0 <= pref_tok < v_dim:
                    out[0, i, pref_tok] = 12.0
            else:
                if 0 <= pref_tok < self.vocab_size:
                    mapped = int(self.old_to_new[pref_tok])
                    if mapped >= 0:
                        out[0, i, mapped] = 12.0
                # Give a mild secondary score to a distractor so argmax is deterministic.
                out[0, i, 0] = max(out[0, i, 0], -1.0)
        return mx.array(out, dtype=mx.float32)  # guard: allow-fp32


class _StubVisionModel:
    spatial_merge_size = 2

    def __call__(self, _px: mx.array, _grid: list[tuple[int, int, int]]) -> mx.array:
        return mx.zeros((4, 8), dtype=mx.float32)  # guard: allow-fp32


def _mask_u32(matcher: Any, vocab_size: int) -> np.ndarray:
    words = (int(vocab_size) + 31) // 32
    buf = np.zeros(words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _build_engine(
    tok: _MergedOCRByteTokenizer,
    lm: _ScriptedOvisLM,
    monkeypatch: pytest.MonkeyPatch,
    *,
    draft_k: int = 4,
    max_tokens: int = 64,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
) -> FastOvisOCREngine:
    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = Path("toy-ovis-gaad")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [2, 1, 1]}}}
    eng.output_format = "raw"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.speculative = "auto"
    eng.draft_k = int(draft_k)
    eng.prefill_chunk_size = 0
    eng.max_tokens = int(max_tokens)
    eng.loop_breaker = False
    eng.image_token_id = 5
    eng.vision_start_token_id = 3
    eng.vision_end_token_id = 4
    eng.video_token_id = 6
    eng.tokenizer = tok  # type: ignore[assignment]
    eng.vocab_remap = None if new_to_old is None else object()  # type: ignore[assignment]
    eng._new_to_old = (
        np.arange(tok.vocab_size, dtype=np.int32)
        if new_to_old is None
        else np.asarray(new_to_old, dtype=np.int32)
    )
    eng._new_to_old_mx = None
    eng._old_to_new = old_to_new
    eng.vision_model = _StubVisionModel()  # type: ignore[assignment]
    eng.lm = lm  # type: ignore[assignment]
    eng._vision_prepass = None
    eng._prev_mlx_memory_limit = None
    eng._prev_mlx_cache_limit = None
    eng._confidence_worker = None

    def _build_prompt_ids(num_vis: int, _inst: str) -> list[int]:
        return [2, 3] + ([5] * num_vis) + [4, 7]

    eng._build_prompt_ids = _build_prompt_ids  # type: ignore[method-assign]
    monkeypatch.setattr(
        "fast_ocr.ovis_engine.build_qwen_vision_inputs",
        lambda _img, *_a, **_kw: QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            resized_height=56,
            resized_width=56,
            num_visual_tokens=4,
        ),
    )
    return eng


def _make_pre_vision(text: str) -> OCRResult:
    return OCRResult(
        text=text,
        raw_text=text,
        backend_used="apple-vision",
        lines=(OCRLine(text=text, confidence=0.99, box=OCRBox(0.1, 0.2, 0.8, 0.3)),),
    )


def _patch_spy_grammar_helper(
    monkeypatch: pytest.MonkeyPatch,
    spies_out: list[Any],
    *,
    wrapper_fn: Callable[[Any, GrammarHelper], Any] | None = None,
) -> None:
    real_gh = GrammarHelper

    class _SpyGrammarHelper(real_gh):  # type: ignore[misc,valid-type]
        def new_matcher(self) -> Any:
            m = super().new_matcher()
            if wrapper_fn is not None:
                m = wrapper_fn(m, self)
            else:
                m = _DeepCopyAndRollbackSpyMatcher(m)
            spies_out.append(m)
            return m

    monkeypatch.setattr("fast_ocr.ovis_engine.GrammarHelper", _SpyGrammarHelper)


def test_ovis_gaad_zero_clone_multi_span_splice_ff_and_parity_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `splice_ff=True` eliminates FF breaks with 0 `deep_copy()` calls and exact parity vs AR & clone oracle."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"type": "string"},
            "third": {"type": "string"},
            "count": {"enum": [42, 99]},
        },
        "required": ["first", "second", "third", "count"],
        "additionalProperties": False,
    }
    target_obj = {"first": "LATTE", "second": "Alice", "third": "MOCHA", "count": 42}
    target_json = json.dumps(target_obj, separators=(",", ":"))
    target_ids = tok.encode(target_json)
    prompt_len = 8  # [2, 3, 5, 5, 5, 5, 4, 7]
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    # 1. Greedy AR baseline (`speculative="off"`).
    ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_spies)
    lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    eng_ar = _build_engine(tok, lm_ar, monkeypatch, draft_k=4, max_tokens=64)
    res_ar = eng_ar.ocr_image(img, schema=schema, speculative="off", pre_analysis=pre_vis)

    # 2. Zero-clone GaaD (`splice_ff=True` + in-place rollback).
    zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies)
    lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    eng_zc = _build_engine(tok, lm_zc, monkeypatch, draft_k=4, max_tokens=64)
    res_zc = eng_zc.ocr_image(img, schema=schema, speculative="vision+self", pre_analysis=pre_vis)

    # 3. Clone-based reference oracle (`_CloneOnlyMatcherProxy` -> `deep_copy()` + `splice_ff=False`).
    dc_spies: list[_CloneOnlyMatcherProxy] = []
    _patch_spy_grammar_helper(monkeypatch, dc_spies, wrapper_fn=lambda m, _gh: _CloneOnlyMatcherProxy(m))
    lm_dc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    eng_dc = _build_engine(tok, lm_dc, monkeypatch, draft_k=4, max_tokens=64)
    res_dc = eng_dc.ocr_image(img, schema=schema, speculative="vision+self", pre_analysis=pre_vis)

    assert res_ar.raw_text == target_json
    assert res_zc.raw_text == res_ar.raw_text == res_dc.raw_text
    assert json.loads(res_zc.raw_text) == target_obj
    validate_json_against_schema(json.loads(res_zc.raw_text), schema)
    assert res_zc.finish_reason == res_ar.finish_reason == res_dc.finish_reason == "stop"
    assert res_zc.timings.generated_tokens == res_ar.timings.generated_tokens == res_dc.timings.generated_tokens

    # Zero-clone MUST make 0 `deep_copy()` calls, actually exercise rollback drafting, and splice multi-token FF spans!
    assert len(zc_spies) == 1
    assert zc_spies[0].deep_copy_calls == 0
    assert zc_spies[0].rollback_calls > 0
    assert zc_spies[0].is_stopped() is True and zc_spies[0].is_accepting() is True
    assert ar_spies[0].is_stopped() == zc_spies[0].is_stopped() == dc_spies[0].is_stopped()
    assert ar_spies[0].is_accepting() == zc_spies[0].is_accepting() == dc_spies[0].is_accepting()

    # `splice_ff=True` eliminates FF breaks, requiring strictly fewer forward calls than both AR and `splice_ff=False`!
    assert res_zc.timings.drafted_tokens > 0
    assert res_zc.timings.accepted_draft_tokens > 0
    assert lm_zc.forward_calls < lm_ar.forward_calls
    assert lm_zc.forward_calls < lm_dc.forward_calls
    assert lm_zc.last_cache is not None and lm_ar.last_cache is not None
    assert lm_zc.last_cache.offset == lm_ar.last_cache.offset


def test_ovis_gaad_partial_accept_zero_accept_and_full_accept_parity_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bit-exact parity & 0 `deep_copy()` across `k == 0`, `0 < k < K`, and `k == K` + bonus token."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"type": "string"},
            "third": {"type": "string"},
        },
        "required": ["first", "second", "third"],
        "additionalProperties": False,
    }
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))

    # PLD corpus seeds `{"first":"LATTE","second":"Alice","third":"Bob"}`.
    pld_text = '{"first":"LATTE","second":"Alice","third":"Bob"}'
    pre_vis = _make_pre_vision(pld_text)

    scenarios: list[tuple[str, dict[str, str]]] = [
        # k == 0 at first value (PLD drafts LATTE, model chooses MOCHA -> 0 draft accept + replacement + trailing FF)
        ("zero_accept_first", {"first": "MOCHA", "second": "Alice", "third": "Bob"}),
        # 0 < k < K partial accept across spliced FF (LATTE + `","second":"` accepted, then model chooses Bob != Alice!)
        ("partial_accept_after_ff", {"first": "LATTE", "second": "Bob", "third": "Alice"}),
        # k == K full accept + bonus token across multiple spliced FF spans
        ("full_accept_plus_bonus", {"first": "LATTE", "second": "Alice", "third": "Bob"}),
        # Multi-token string value mismatch mid-string (`LATTE` vs `LATTEX` -> partial string + spliced FF!)
        ("partial_mid_string", {"first": "LATTEX", "second": "Alice", "third": "MOCHA"}),
    ]

    for label, target_obj in scenarios:
        target_json = json.dumps(target_obj, separators=(",", ":"))
        target_ids = tok.encode(target_json)

        ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
        _patch_spy_grammar_helper(monkeypatch, ar_spies)
        lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_ar = _build_engine(tok, lm_ar, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
            img, schema=schema, speculative="off", pre_analysis=pre_vis
        )

        zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
        _patch_spy_grammar_helper(monkeypatch, zc_spies)
        lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_zc = _build_engine(tok, lm_zc, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
            img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
        )

        dc_spies: list[_CloneOnlyMatcherProxy] = []
        _patch_spy_grammar_helper(monkeypatch, dc_spies, wrapper_fn=lambda m, _gh: _CloneOnlyMatcherProxy(m))
        lm_dc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_dc = _build_engine(tok, lm_dc, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
            img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
        )

        assert res_zc.raw_text == res_ar.raw_text == res_dc.raw_text == target_json, f"mismatch in {label}"
        assert res_zc.finish_reason == res_ar.finish_reason == "stop", f"finish_reason mismatch in {label}"
        assert res_zc.timings.generated_tokens == res_ar.timings.generated_tokens, f"gen_tok mismatch in {label}"
        assert zc_spies[0].deep_copy_calls == 0, f"unexpected deep_copy in {label}"
        assert zc_spies[0].is_stopped() == ar_spies[0].is_stopped() == dc_spies[0].is_stopped()
        assert zc_spies[0].is_accepting() == ar_spies[0].is_accepting() == dc_spies[0].is_accepting()
        assert lm_zc.last_cache is not None and lm_ar.last_cache is not None
        assert lm_zc.last_cache.offset == lm_ar.last_cache.offset, f"cache offset mismatch in {label}"
        if label == "partial_accept_after_ff":
            # Verify speculative pass actually drafted, accepted >0, and also rewound on the mismatch!
            assert res_zc.timings.drafted_tokens > res_zc.timings.accepted_draft_tokens > 0
            assert lm_zc.last_cache.rewind_calls > 0


def test_ovis_gaad_eos_stop_token_and_max_tokens_sweep_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sweep every `max_tokens` boundary (1..N+2) and verify EOS / embedded-stop-token safety with 0 clones."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"type": "string"},
            "count": {"type": "integer"},
        },
        "required": ["first", "second", "count"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice","count":42}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    # 1. Exhaustive `max_tokens` sweep: hits upfront FF, rem==1, rem==2, mid-draft, mid-FF-span, exact end, and beyond!
    for cap in range(1, len(target_ids) + 3):
        ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
        _patch_spy_grammar_helper(monkeypatch, ar_spies)
        lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_ar = _build_engine(tok, lm_ar, monkeypatch, draft_k=4, max_tokens=cap).ocr_image(
            img, schema=schema, speculative="off", max_tokens=cap, pre_analysis=pre_vis
        )

        zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
        _patch_spy_grammar_helper(monkeypatch, zc_spies)
        lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_zc = _build_engine(tok, lm_zc, monkeypatch, draft_k=4, max_tokens=cap).ocr_image(
            img, schema=schema, speculative="vision+self", max_tokens=cap, pre_analysis=pre_vis
        )

        assert res_zc.raw_text == res_ar.raw_text, f"text mismatch at max_tokens={cap}"
        assert res_zc.finish_reason == res_ar.finish_reason, f"finish_reason mismatch at max_tokens={cap}"
        assert res_zc.timings.generated_tokens == res_ar.timings.generated_tokens, f"len mismatch at cap={cap}"
        assert zc_spies[0].deep_copy_calls == 0, f"deep_copy called at max_tokens={cap}"
        assert zc_spies[0].is_stopped() == ar_spies[0].is_stopped(), f"is_stopped mismatch at cap={cap}"
        assert zc_spies[0].is_accepting() == ar_spies[0].is_accepting(), f"is_accepting mismatch at cap={cap}"
        if not ar_spies[0].is_stopped():
            assert np.array_equal(
                _mask_u32(zc_spies[0], tok.vocab_size),
                _mask_u32(ar_spies[0], tok.vocab_size),
            ), f"grammar bitmask diverged at max_tokens={cap}"

    # 2. EOS mid-span (model prefers EOS at partial draft step k==0, 0<k<K, and bonus k==K on an unconstrained-tail mock)
    class _ZeroCloneEosMatcher:
        def __init__(self, seq: list[int], ff_after: dict[int, list[int]]) -> None:
            self.seq = list(seq)
            self.ff_after = {k: list(v) for k, v in ff_after.items()}
            self.pos = 0
            self.stopped = False
            self.deep_copy_calls = 0
            self.rollback_calls = 0

        def is_stopped(self) -> bool:
            return self.stopped

        def is_accepting(self) -> bool:
            return self.stopped

        def validate_tokens(self, tokens: Sequence[int]) -> bool:
            return (
                not self.stopped
                and self.pos < len(self.seq)
                and bool(tokens)
                and int(tokens[0]) == self.seq[self.pos]
            )

        def try_consume_tokens(self, tokens: Sequence[int]) -> int:
            n = 0
            for raw_t in tokens:
                if self.stopped or self.pos >= len(self.seq) or int(raw_t) != self.seq[self.pos]:
                    break
                self.pos += 1
                n += 1
                if self.pos >= len(self.seq):
                    self.stopped = True
            return n

        def consume_token(self, tok_id: int) -> bool:
            return self.try_consume_tokens([tok_id]) == 1

        def consume_tokens(self, toks: Sequence[int]) -> bool:
            start_pos, start_stopped = self.pos, self.stopped
            if self.try_consume_tokens(toks) == len(toks):
                return True
            self.pos, self.stopped = start_pos, start_stopped
            return False

        def rollback(self, count: int) -> None:
            self.rollback_calls += 1
            self.pos = max(0, self.pos - int(count))
            self.stopped = self.pos >= len(self.seq)

        def compute_ff_tokens(self) -> list[int]:
            return list(self.ff_after.get(self.pos, []))

        def deep_copy(self) -> _ZeroCloneEosMatcher:
            self.deep_copy_calls += 1
            c = _ZeroCloneEosMatcher(self.seq, self.ff_after)
            c.pos = self.pos
            c.stopped = self.stopped
            return c

    class _ZeroCloneEosGram:
        def __init__(self, seq: list[int], ff_after: dict[int, list[int]], eos_at_pos: int) -> None:
            self.seq = list(seq)
            self.ff_after = ff_after
            self.upfront_ff = [seq[0]]
            self.eos_token_id = tok.eos_token_id
            self.eos_at_pos = eos_at_pos
            self.last_matcher: _ZeroCloneEosMatcher | None = None

        def new_matcher(self) -> _ZeroCloneEosMatcher:
            m = _ZeroCloneEosMatcher(self.seq, self.ff_after)
            m.consume_tokens(self.upfront_ff)
            self.last_matcher = m
            return m

        def has_any_allowed(self, _matcher: Any) -> bool:
            return True

        def pick_valid_token(self, matcher: _ZeroCloneEosMatcher, *_args: Any, **_kwargs: Any) -> tuple[int, bool]:
            if matcher.is_stopped() or matcher.pos >= self.eos_at_pos or matcher.pos >= len(matcher.seq):
                return self.eos_token_id, True
            return matcher.seq[matcher.pos], False

    seq_eos_text = '{"first":"LATTE","second":"Alice"}'
    seq_eos = tok.encode(seq_eos_text)
    assert len(seq_eos) >= 8
    # Inject embedded stop token inside FF at pos=4 (`[seq_eos[4], eos, seq_eos[5]]`) -> `take_ff_prefix` stops BEFORE eos!
    ff_embedded = {4: [seq_eos[4], tok.eos_token_id, seq_eos[5]]}
    for eos_pos in (2, 4, 5, 6, len(seq_eos)):
        grams: list[_ZeroCloneEosGram] = []

        def _make_eos_gram(*_a: Any, _ep: int = eos_pos, **_kw: Any) -> _ZeroCloneEosGram:
            g = _ZeroCloneEosGram(seq_eos, ff_embedded, eos_at_pos=_ep)
            grams.append(g)
            return g

        monkeypatch.setattr("fast_ocr.ovis_engine.GrammarHelper", _make_eos_gram)
        lm_e_ar = _ScriptedOvisLM(tok.vocab_size, seq_eos, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_e_ar = _build_engine(tok, lm_e_ar, monkeypatch, draft_k=4, max_tokens=32).ocr_image(
            img, schema=schema, speculative="off", pre_analysis=_make_pre_vision(seq_eos_text)
        )
        m_e_ar = grams[-1].last_matcher

        lm_e_zc = _ScriptedOvisLM(tok.vocab_size, seq_eos, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_e_zc = _build_engine(tok, lm_e_zc, monkeypatch, draft_k=4, max_tokens=32).ocr_image(
            img, schema=schema, speculative="vision+self", pre_analysis=_make_pre_vision(seq_eos_text)
        )
        m_e_zc = grams[-1].last_matcher
        assert m_e_ar is not None and m_e_zc is not None
        assert res_e_zc.raw_text == res_e_ar.raw_text
        assert res_e_zc.finish_reason == res_e_ar.finish_reason
        assert res_e_zc.timings.generated_tokens == res_e_ar.timings.generated_tokens
        assert m_e_zc.pos == m_e_ar.pos
        assert m_e_zc.stopped == m_e_ar.stopped
        assert m_e_zc.deep_copy_calls == 0


def test_ovis_gaad_pruned_vocab_bonus_dead_end_and_full_vocab_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_trim_json_drafts_for_verify_b1` prevents pruned-vocab bonus dead-ends (`hidden_1d=None`)."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"enum": ["Alice", "Bob"]},
        },
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice"}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    # Prune EVERY token that can start `"Alice"` / `"Bob"` (`Alice`, `Bob`, `Al`, `Bo`, `A`, `B`) out of `new_to_old`!
    pruned_out = {
        tok.encode(s)[0]
        for s in ("Alice", "Bob", "Al", "Bo", "A", "B")
    }
    kept = np.array([i for i in range(tok.vocab_size) if i not in pruned_out], dtype=np.int32)
    old_to_new = np.full(tok.vocab_size, -1, dtype=np.int32)
    old_to_new[kept] = np.arange(len(kept), dtype=np.int32)

    # Unit check: `_filter_json_safe_drafts(..., splice_ff=True, require_safe_bonus_slot=True)` MUST trim back
    # before landing on the pruned dead-end state right after `","second":"`!
    gh_unit = GrammarHelper(tok, schema, new_to_old=kept)
    m_unit = _DeepCopyAndRollbackSpyMatcher(gh_unit.new_matcher())
    t_colon_q = tok.encode('":"')[0]
    t_latte = tok.encode("LATTE")[0]
    t_comma_q = tok.encode('","')[0]
    assert m_unit.consume_token(t_colon_q) is True
    mask_before = _mask_u32(m_unit, tok.vocab_size)
    raw_spliced = _filter_json_safe_drafts(
        m_unit,
        gh_unit,
        [t_latte, t_comma_q],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=kept,
        old_to_new=old_to_new,
        splice_ff=True,
        max_total_len=16,
        require_safe_bonus_slot=False,
    )
    safe_spliced = _filter_json_safe_drafts(
        m_unit,
        gh_unit,
        [t_latte, t_comma_q],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=kept,
        old_to_new=old_to_new,
        splice_ff=True,
        max_total_len=16,
        require_safe_bonus_slot=True,
    )
    assert len(raw_spliced) > len(safe_spliced) > 0
    assert m_unit.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_unit, tok.vocab_size), mask_before)

    # End-to-end check: BOTH AR and zero-clone speculative decode MUST draft/splice, avoid the bonus dead-end,
    # and complete full JSON via full-vocab fallback!
    ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_spies)
    lm_ar = _ScriptedOvisLM(
        tok.vocab_size,
        target_ids,
        eos_token_id=tok.eos_token_id,
        prompt_len=prompt_len,
        new_to_old=kept,
        has_full_vocab_fallback=True,
    )
    res_ar = _build_engine(tok, lm_ar, monkeypatch, new_to_old=kept, old_to_new=old_to_new).ocr_image(
        img, schema=schema, speculative="off", pre_analysis=pre_vis
    )

    zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies)
    lm_zc = _ScriptedOvisLM(
        tok.vocab_size,
        target_ids,
        eos_token_id=tok.eos_token_id,
        prompt_len=prompt_len,
        new_to_old=kept,
        has_full_vocab_fallback=True,
    )
    res_zc = _build_engine(tok, lm_zc, monkeypatch, new_to_old=kept, old_to_new=old_to_new).ocr_image(
        img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
    )

    assert res_ar.raw_text == target_json
    assert res_zc.raw_text == target_json
    assert res_zc.timings.drafted_tokens > 0
    assert res_zc.timings.accepted_draft_tokens > 0
    assert lm_ar.full_fallback_calls >= 1
    assert lm_zc.full_fallback_calls >= 1
    assert zc_spies[0].deep_copy_calls == 0


def test_ovis_gaad_wrapped_matchers_exception_rollback_and_tok_cap_excess_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify wrapped matchers (WhitespaceGuard/Attack B2, CanonBPE, SyncMatcher), exception rollback, and excess rollback."""
    tok = _MergedOCRByteTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)

    # 1. Default `GrammarHelper` in `ovis_engine` does NOT wrap with `CanonBPEGuardedMatcher` (scoped to Gemma-4 Part A).
    schema = {
        "type": "object",
        "properties": {"first": {"enum": ["LATTE", "MOCHA"]}, "second": {"enum": ["Alice", "Bob"]}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    gh_default = GrammarHelper(tok, schema, new_to_old=new_to_old)
    assert not isinstance(gh_default.new_matcher(), CanonBPEGuardedMatcher)

    # 2. Attack B2: forced Lark FF `'   '` exceeding `WhitespaceGuard(limit=2)` still passes `_trim_json_drafts_for_verify_b1` with 0 clones!
    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[a-z]+/ "}"')
    m_b2 = _DeepCopyAndRollbackSpyMatcher(
        WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof))
    )
    mask_b2 = _mask_u32(m_b2, tok.vocab_size)
    t_a = tok.encode("a")[0]
    spliced_b2 = _filter_json_safe_drafts(
        m_b2,
        None,
        [t_a],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=new_to_old,
        splice_ff=True,
        max_total_len=16,
        require_safe_bonus_slot=True,
    )
    assert len(spliced_b2) >= 2 and spliced_b2[-1] == t_a
    assert m_b2.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_b2, tok.vocab_size), mask_b2)

    # Direct `_trim_json_drafts_for_verify_b1` with an invalid token MUST NOT poison `LLMatcher`!
    t_bad = tok.encode("z")[0]
    m_raw = _DeepCopyAndRollbackSpyMatcher(gh_default.new_matcher())
    mask_raw = _mask_u32(m_raw, tok.vocab_size)
    assert _trim_json_drafts_for_verify_b1(
        m_raw, gh_default, [t_bad], stop_ids=tok.stop_token_ids, new_to_old=new_to_old
    ) == []
    assert not m_raw.is_stopped()
    assert not m_raw.get_error()
    assert np.array_equal(_mask_u32(m_raw, tok.vocab_size), mask_raw)
    assert m_raw.deep_copy_calls == 0

    # 3. Wrapped `WhitespaceGuardedMatcher` + `CanonBPEGuardedMatcher` + `SyncMatcher` end-to-end zero-clone decode!
    schema_str = {
        "type": "object",
        "properties": {"first": {"type": "string"}, "second": {"type": "string"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice"}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    for wrap_kind in ("ws", "canon", "sync"):
        spies: list[_DeepCopyAndRollbackSpyMatcher] = []

        def _wrap(m: Any, gh: GrammarHelper, _kind: str = wrap_kind) -> _DeepCopyAndRollbackSpyMatcher:
            if _kind == "ws":
                inner: Any = WhitespaceGuardedMatcher(m, WhitespaceGuard(limit=32, profile=ws_prof))
            elif _kind == "canon":
                inner = CanonBPEGuardedMatcher(
                    m, CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id), enforce_dynamic=True
                )
            else:
                # Broader `{"type": "object"}` standard grammar genuinely exercises narrow-vs-broad
                # `compute_ff_tokens()` truncation and `_sync_history` rollback!
                broad_gram = llguidance.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(
                    json.dumps({"type": "object"})
                )
                std_m = llguidance.LLMatcher(ltok, broad_gram)
                if gh.upfront_ff:
                    assert std_m.try_consume_tokens(gh.upfront_ff) == len(gh.upfront_ff)
                inner = SyncMatcher(m, std_m)
            return _DeepCopyAndRollbackSpyMatcher(inner)

        _patch_spy_grammar_helper(monkeypatch, spies, wrapper_fn=_wrap)
        lm_w = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
        res_w = _build_engine(tok, lm_w, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
            img, schema=schema_str, speculative="vision+self", pre_analysis=pre_vis
        )
        assert res_w.raw_text == target_json
        assert res_w.timings.drafted_tokens > 0
        assert res_w.timings.accepted_draft_tokens > 0
        assert spies[0].deep_copy_calls == 0
        assert spies[0].is_stopped() is True and spies[0].is_accepting() is True

    # 4. Mid-verify exception atomically rolls back in-place GaaD matcher advances!
    import fast_ocr.ovis_engine as ovis_mod

    exc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, exc_spies)
    lm_exc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    eng_exc = _build_engine(tok, lm_exc, monkeypatch, draft_k=4, max_tokens=64)

    pre_exc_mask: list[np.ndarray] = []
    orig_verify_gaad = ovis_mod._verify_ovis_json_gaad_round

    def _boom_verify_gaad(
        verifier: Any,
        jm: Any,
        pending_tokens: Sequence[int],
        draft_plan: Sequence[tuple[int, bool]],
        pick_token_fn: Callable[[int, Any, list[int]], int],
        **kwargs: Any,
    ) -> dict[str, Any]:
        pre_exc_mask.append(_mask_u32(exc_spies[0], tok.vocab_size))
        pick_calls = {"n": 0}

        def _failing_pick(slot_j: int, cur_m: Any, hist: list[int]) -> int:
            pick_calls["n"] += 1
            if pick_calls["n"] >= 2:
                raise RuntimeError("injected mid-verify failure")
            return pick_token_fn(slot_j, cur_m, hist)

        return orig_verify_gaad(
            verifier, jm, pending_tokens, draft_plan, _failing_pick, **kwargs
        )

    monkeypatch.setattr("fast_ocr.ovis_engine._verify_ovis_json_gaad_round", _boom_verify_gaad)
    with pytest.raises(RuntimeError, match="injected mid-verify failure"):
        eng_exc.ocr_image(img, schema=schema_str, speculative="vision+self", pre_analysis=pre_vis)
    monkeypatch.setattr("fast_ocr.ovis_engine._verify_ovis_json_gaad_round", orig_verify_gaad)
    assert len(pre_exc_mask) == 1
    assert exc_spies[0].deep_copy_calls == 0
    assert np.array_equal(_mask_u32(exc_spies[0], tok.vocab_size), pre_exc_mask[0])

    # 5. Tight `tok_cap` enforcement on unified GaaD verify never advances matcher past emitted tokens!
    cap_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, cap_spies)
    schema_free = {
        "type": "object",
        "properties": {"first": {"type": "string"}},
        "required": ["first"],
        "additionalProperties": False,
    }
    free_json = '{"first":"LATTE"}'
    free_ids = tok.encode(free_json)
    gh_free = GrammarHelper(tok, schema_free)
    up_len = len(gh_free.upfront_ff)
    cap_tight = up_len + 3  # upfront + first_tok + 2 more tokens allowed

    lm_cap = _ScriptedOvisLM(tok.vocab_size, free_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    eng_cap = _build_engine(tok, lm_cap, monkeypatch, draft_k=4, max_tokens=cap_tight)
    extra_toks = tok.encode("LATTE") * 2  # repeated valid string chars so multiple drafts are proposed

    res_cap = eng_cap.ocr_image(
        img,
        schema=schema_free,
        speculative="vision+self",
        max_tokens=cap_tight,
        pre_analysis=_make_pre_vision('{"first":"' + tok.decode(extra_toks) + '"}'),
    )
    assert cap_spies[0].deep_copy_calls == 0
    # Oracle matcher that consumed ONLY the exact emitted tokens must match bitmask identically!
    oracle_m = gh_free.new_matcher()
    emitted_ids = tok.encode(res_cap.raw_text)
    assert len(emitted_ids) == cap_tight
    assert oracle_m.consume_tokens(emitted_ids[up_len:]) is True
    assert np.array_equal(_mask_u32(cap_spies[0], tok.vocab_size), _mask_u32(oracle_m, tok.vocab_size))


def test_ovis_gaad_legacy_matcher_fallback_without_rollback_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify matchers lacking `rollback` / `try_consume_tokens` gracefully fall back without raising `TypeError`."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {"first": {"enum": ["LATTE", "MOCHA"]}, "second": {"enum": ["Alice", "Bob"]}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice"}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    gh = GrammarHelper(tok, schema)
    clone_only = _CloneOnlyMatcherProxy(gh.new_matcher())
    assert _matcher_supports_zero_clone(clone_only) is False

    # Partial mock with `rollback` but missing `try_consume_tokens` also falls back cleanly!
    class _PartialRollbackOnly(_CloneOnlyMatcherProxy):
        def rollback(self, _count: int) -> None:
            pass

    partial = _PartialRollbackOnly(gh.new_matcher())
    assert _matcher_supports_zero_clone(partial) is False
    # Calling `_filter_json_safe_drafts(..., splice_ff=True)` on clone-only / partial mocks MUST NOT raise TypeError!
    t_latte = tok.encode("LATTE")[0]
    res_f1 = _filter_json_safe_drafts(
        clone_only,
        gh,
        [t_latte],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
        splice_ff=True,
        require_safe_bonus_slot=True,
    )
    res_f2 = _filter_json_safe_drafts(
        partial,
        gh,
        [t_latte],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=np.arange(tok.vocab_size, dtype=np.int32),
        splice_ff=True,
        require_safe_bonus_slot=True,
    )
    assert res_f1 == [] and res_f2 == []  # splice_ff=False fallback stops before FF after `LATTE`
    assert clone_only.deep_copy_calls >= 1 and partial.deep_copy_calls >= 1

    # End-to-end `ocr_image` on `_CloneOnlyMatcherProxy` matches AR identically!
    dc_spies: list[_CloneOnlyMatcherProxy] = []
    _patch_spy_grammar_helper(monkeypatch, dc_spies, wrapper_fn=lambda m, _gh: _CloneOnlyMatcherProxy(m))
    lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ar = _build_engine(tok, lm_ar, monkeypatch).ocr_image(
        img, schema=schema, speculative="off", pre_analysis=pre_vis
    )
    lm_dc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_dc = _build_engine(tok, lm_dc, monkeypatch).ocr_image(
        img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
    )
    assert res_dc.raw_text == res_ar.raw_text == target_json
    assert res_dc.finish_reason == res_ar.finish_reason == "stop"


def test_ovis_gaad_conf_session_parity_with_spliced_ff_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify spliced FF tokens bypass `_pick_token_gpu` so `logprob_confidence` matches AR bit-for-bit."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"type": "string"},
            "count": {"enum": [42, 99]},
        },
        "required": ["first", "second", "count"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice","count":42}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_spies)
    lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ar = _build_engine(tok, lm_ar, monkeypatch).ocr_image(
        img, schema=schema, speculative="off", collect_logprob_confidence=True, pre_analysis=pre_vis
    )

    zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies)
    lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_zc = _build_engine(tok, lm_zc, monkeypatch).ocr_image(
        img, schema=schema, speculative="vision+self", collect_logprob_confidence=True, pre_analysis=pre_vis
    )

    assert res_zc.raw_text == res_ar.raw_text == target_json
    assert zc_spies[0].deep_copy_calls == 0
    assert res_zc.timings.accepted_draft_tokens > 0
    conf_ar = res_ar.metadata.get("logprob_confidence")
    conf_zc = res_zc.metadata.get("logprob_confidence")
    assert conf_ar is not None and conf_zc is not None
    assert conf_zc["n_tokens"] > 0
    assert conf_zc == conf_ar

    # Also exercise a draft-mismatch path under `collect_logprob_confidence=True` (draft_k=6 so `Alice` is inside
    # the draft window after spliced FF `","second":"`, then model emits `Bob != Alice`, triggering KV rewind!).
    mismatch_json = '{"first":"LATTE","second":"Bob","count":99}'
    mismatch_ids = tok.encode(mismatch_json)

    ar_mis_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_mis_spies)
    lm_mis_ar = _ScriptedOvisLM(tok.vocab_size, mismatch_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_mis_ar = _build_engine(tok, lm_mis_ar, monkeypatch, draft_k=6).ocr_image(
        img, schema=schema, speculative="off", collect_logprob_confidence=True, pre_analysis=pre_vis
    )

    zc_mis_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_mis_spies)
    lm_mis_zc = _ScriptedOvisLM(tok.vocab_size, mismatch_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_mis_zc = _build_engine(tok, lm_mis_zc, monkeypatch, draft_k=6).ocr_image(
        img, schema=schema, speculative="vision+self", collect_logprob_confidence=True, pre_analysis=pre_vis
    )

    assert res_mis_zc.raw_text == res_mis_ar.raw_text == mismatch_json
    assert zc_mis_spies[0].deep_copy_calls == 0
    assert res_mis_zc.timings.drafted_tokens > res_mis_zc.timings.accepted_draft_tokens > 0
    assert lm_mis_zc.last_cache is not None and lm_mis_zc.last_cache.rewind_calls > 0
    conf_mis_ar = res_mis_ar.metadata.get("logprob_confidence")
    conf_mis_zc = res_mis_zc.metadata.get("logprob_confidence")
    assert conf_mis_ar is not None and conf_mis_zc is not None
    assert conf_mis_zc["n_tokens"] > 0
    assert conf_mis_zc == conf_mis_ar


def test_ovis_gaad_defense_in_depth_stopped_early_and_unspliced_ff_mismatch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `spec_json_stopped_early` sentinel & mid-span `spec_ff_buf` mismatch guards with 0 clones."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"type": "string"},
        },
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    target_json = '{"first":"LATTE","second":"Alice"}'
    target_ids = tok.encode(target_json)
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(target_json)

    # 1. Bypass `_trim_json_drafts_for_verify_b1` so the final stopping `"}` token stays inside `drafts`:
    #    `_pick_spec_gpu` hits `spec_json_matcher.is_stopped()` at bonus slot, sets `spec_json_stopped_early`,
    #    keeps `hit_eos == False` (exact `generated_tokens`), and finishes cleanly with 0 `deep_copy()` calls!
    ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_spies)
    lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ar = _build_engine(tok, lm_ar, monkeypatch, draft_k=6, max_tokens=64).ocr_image(
        img, schema=schema, speculative="off", pre_analysis=pre_vis
    )

    zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies)
    monkeypatch.setattr(
        "fast_ocr.ovis_engine._trim_json_drafts_for_verify_b1",
        lambda _m, _g, d, **_kw: list(d),
    )
    lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_zc = _build_engine(tok, lm_zc, monkeypatch, draft_k=6, max_tokens=64).ocr_image(
        img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
    )
    assert res_zc.raw_text == res_ar.raw_text == target_json
    assert res_zc.finish_reason == res_ar.finish_reason == "stop"
    assert res_zc.timings.generated_tokens == res_ar.timings.generated_tokens
    assert zc_spies[0].deep_copy_calls == 0
    assert zc_spies[0].is_stopped() is True and zc_spies[0].is_accepting() is True

    # 2. Force an unspliced draft where `drafts[2]` disagrees with the deterministic FF token (`second`)
    #    after `[LATTE, '","']`: `_pick_spec_gpu` emits `ff_tok != drafts[2]` without consuming `ff_tok`,
    #    then post-verify commits `ff_tok` + the remaining `spec_ff_buf` (`":"`) cleanly with exact parity!
    t_latte = tok.encode("LATTE")[0]
    t_comma_q = tok.encode('","')[0]
    t_wrong = tok.encode("x")[0]
    monkeypatch.setattr(
        "fast_ocr.ovis_engine._filter_json_safe_drafts",
        lambda _m, _g, d, **_kw: [t_latte, t_comma_q, t_wrong] if int(d[0]) == t_latte else [],
    )
    zc_spies2: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies2)
    lm_zc2 = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_zc2 = _build_engine(tok, lm_zc2, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
        img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
    )
    assert res_zc2.raw_text == res_ar.raw_text == target_json
    assert res_zc2.finish_reason == "stop"
    assert res_zc2.timings.drafted_tokens > 0
    assert zc_spies2[0].deep_copy_calls == 0
    assert zc_spies2[0].is_stopped() is True and zc_spies2[0].is_accepting() is True


def test_ovis_gaad_blind_review_p1_rollback_cap_const_tail_and_unpruned_mask_skip_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regressions for Blind Review P1 #2 (`_effective_rollback_cap`), P1 #3(a) (stopping FF tail), and P1 #3(b) (unpruned mask skip)."""
    tok = _MergedOCRByteTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)

    # P1 #2: Direct `_trim_json_drafts_for_verify_b1` call with `> 256` tokens MUST clamp to `_effective_rollback_cap`
    # so `WhitespaceGuardedMatcher._HISTORY_LIMIT` (256) never overflows and pre-call `run`/`_history` stay intact!
    schema_ws = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    gh_ws = GrammarHelper(tok, schema_ws, whitespace_flexible=True)
    ws_guard = WhitespaceGuard(limit=512, profile=ws_prof)
    m_ws = _DeepCopyAndRollbackSpyMatcher(
        WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_ws.gram), ws_guard)
    )
    t_lb = tok.encode("{")[0]
    t_sp = tok.encode(" ")[0]
    assert m_ws.try_consume_tokens([t_lb, t_sp, t_sp]) == 3  # pre-existing run == 2
    assert ws_guard.run == 2
    hist_before = list(ws_guard._history)
    mask_before = _mask_u32(m_ws, tok.vocab_size)

    # Sub-limit call preserves even full `_history` identically; >256 call clamps to 256 so `(in_string, escaped, run)`
    # is preserved without triggering `WhitespaceGuard.reset()` (which would corrupt `run` from 2 to 0)!
    trimmed_ws_short = _trim_json_drafts_for_verify_b1(
        m_ws,
        gh_ws,
        [t_sp] * 10,
        stop_ids=tok.stop_token_ids,
        new_to_old=None,
    )
    assert len(trimmed_ws_short) == 10
    assert (ws_guard.in_string, ws_guard.escaped, ws_guard.run) == (False, False, 2)
    assert ws_guard._history == hist_before

    trimmed_ws = _trim_json_drafts_for_verify_b1(
        m_ws,
        gh_ws,
        [t_sp] * 300,
        stop_ids=tok.stop_token_ids,
        new_to_old=None,
    )
    assert len(trimmed_ws) == 256  # clamped cleanly to `_HISTORY_LIMIT`!
    assert (ws_guard.in_string, ws_guard.escaped, ws_guard.run) == (False, False, 2)
    assert m_ws.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_ws, tok.vocab_size), mask_before)

    # P1 #3(b): Unpruned full vocab (`new_to_old=None` or `old_to_new=None` with `len(new_to_old) == vocab_size`)
    # MUST NOT invoke `unsafe_compute_mask_ptr` during `_trim_json_drafts_for_verify_b1`!
    schema_unpruned = {
        "type": "object",
        "properties": {"first": {"type": "string"}, "second": {"type": "string"}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    gh_u = GrammarHelper(tok, schema_unpruned, new_to_old=new_to_old)
    m_u = _DeepCopyAndRollbackSpyMatcher(gh_u.new_matcher())
    t_colon_q = tok.encode('":"')[0]
    t_latte = tok.encode("LATTE")[0]
    t_comma_q = tok.encode('","')[0]
    assert m_u.consume_token(t_colon_q) is True
    m_u.mask_ptr_calls = 0
    trimmed_u = _trim_json_drafts_for_verify_b1(
        m_u,
        gh_u,
        [t_latte, t_comma_q],
        stop_ids=tok.stop_token_ids,
        new_to_old=None,
    )
    assert trimmed_u == [t_latte, t_comma_q]
    assert m_u.mask_ptr_calls == 0
    assert m_u.deep_copy_calls == 0

    # P1 #3(a): Multi-token trailing `const` FF tail (`{"first":"LATTE","second":"Alice"}` with `const: "Alice"`):
    # `_trim_json_drafts_for_verify_b1` trims the entire trailing stopping FF span + triggering token so
    # `ocr_image` finishes in 1 pass with exact AR `cache.offset` parity and 0 wasted forward tokens!
    schema_const_tail = {
        "type": "object",
        "properties": {
            "first": {"type": "string"},
            "second": {"const": "Alice"},
        },
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    tail_json = '{"first":"LATTE","second":"Alice"}'
    tail_ids = tok.encode(tail_json)
    gh_ct = GrammarHelper(tok, schema_const_tail, new_to_old=new_to_old)
    m_ct = _DeepCopyAndRollbackSpyMatcher(gh_ct.new_matcher())
    assert m_ct.consume_token(t_colon_q) is True
    raw_ct = _filter_json_safe_drafts(
        m_ct,
        gh_ct,
        [t_latte, t_comma_q],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=new_to_old,
        splice_ff=True,
        max_total_len=16,
        require_safe_bonus_slot=False,
    )
    trimmed_ct = _filter_json_safe_drafts(
        m_ct,
        gh_ct,
        [t_latte, t_comma_q],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=new_to_old,
        splice_ff=True,
        max_total_len=16,
        require_safe_bonus_slot=True,
    )
    # `raw_ct` includes `LATTE` + `","` + full stopping const FF `second":"Alice"}` (len >= 5);
    # `trimmed_ct` trims the entire stopping FF suffix + triggering `","`, leaving just `[t_latte]`!
    assert len(raw_ct) >= 5
    assert trimmed_ct == [t_latte]
    assert m_ct.deep_copy_calls == 0

    # End-to-end `ocr_image` on `schema_const_tail` matches AR `raw_text`, `generated_tokens`, and exact `cache.offset`!
    prompt_len = 8
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(tail_json)

    ar_ct_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_ct_spies)
    lm_ct_ar = _ScriptedOvisLM(tok.vocab_size, tail_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ct_ar = _build_engine(tok, lm_ct_ar, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
        img, schema=schema_const_tail, speculative="off", pre_analysis=pre_vis
    )

    zc_ct_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_ct_spies)
    lm_ct_zc = _ScriptedOvisLM(tok.vocab_size, tail_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ct_zc = _build_engine(tok, lm_ct_zc, monkeypatch, draft_k=4, max_tokens=64).ocr_image(
        img, schema=schema_const_tail, speculative="vision+self", pre_analysis=pre_vis
    )

    assert res_ct_zc.raw_text == res_ct_ar.raw_text == tail_json
    assert res_ct_zc.finish_reason == res_ct_ar.finish_reason == "stop"
    assert res_ct_zc.timings.generated_tokens == res_ct_ar.timings.generated_tokens
    assert res_ct_zc.timings.drafted_tokens == 1 and res_ct_zc.timings.accepted_draft_tokens == 1
    assert lm_ct_zc.forward_calls < lm_ct_ar.forward_calls
    assert lm_ct_zc.last_cache is not None and lm_ct_ar.last_cache is not None
    assert lm_ct_zc.last_cache.offset == lm_ct_ar.last_cache.offset
    assert zc_ct_spies[0].deep_copy_calls == 0


def test_ovis_fallback_pld_json_verify_zero_clone_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ovis_engine.py`'s non-GaaD PLD JSON verify branch uses zero-clone `rollback` with 0 `deep_copy` calls."""
    tok = _MergedOCRByteTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "merchant": {"type": "string"},
            "item": {"type": "string"},
            "total": {"type": "string"},
        },
        "required": ["merchant", "item", "total"],
        "additionalProperties": False,
    }
    target_json = '{"merchant":"BLUE BOTTLE","item":"LATTE","total":"5.50"}'
    # Vision text partially matches and diverges mid-field so verify exercises both accepted tokens and rejection rollback.
    vision_text = '{"merchant":"BLUE BOTTLE","item":"MOCHA","total":"5.50"}'
    target_ids = tok.encode(target_json)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    pre_vis = _make_pre_vision(vision_text)
    prompt_len = 8

    # Force `gaad_verifier = None` while keeping full rollback-capable `json_matcher` so `ovis_engine.py`'s
    # non-GaaD PLD JSON verify branch executes directly and uses zero-clone `rollback` with 0 `deep_copy()` calls.
    from fast_ocr import ovis_engine as ovis_mod

    monkeypatch.setattr(ovis_mod, "_matcher_supports_zero_clone", lambda _m: False)

    ar_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, ar_spies)
    lm_ar = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_ar = _build_engine(tok, lm_ar, monkeypatch, draft_k=4, max_tokens=96).ocr_image(
        img, schema=schema, speculative="off", pre_analysis=pre_vis
    )

    zc_spies: list[_DeepCopyAndRollbackSpyMatcher] = []
    _patch_spy_grammar_helper(monkeypatch, zc_spies)
    lm_zc = _ScriptedOvisLM(tok.vocab_size, target_ids, eos_token_id=tok.eos_token_id, prompt_len=prompt_len)
    res_zc = _build_engine(tok, lm_zc, monkeypatch, draft_k=4, max_tokens=96).ocr_image(
        img, schema=schema, speculative="vision+self", pre_analysis=pre_vis
    )

    assert res_zc.raw_text == res_ar.raw_text == target_json
    assert res_zc.finish_reason == res_ar.finish_reason == "stop"
    assert res_zc.timings.generated_tokens == res_ar.timings.generated_tokens
    assert res_zc.timings.drafted_tokens >= 1
    assert res_zc.timings.accepted_draft_tokens >= 1
    assert len(zc_spies) == 1
    assert zc_spies[0].deep_copy_calls == 0
    assert zc_spies[0].rollback_calls >= 1

    # Also verify `_BypassFilteredFFMatcher.rollback` propagates inner `False` to `rollback_matcher_exact`.
    from fast_shared.grammar import rollback_matcher_exact

    class _FailRollbackInner:
        def rollback(self, _n: int) -> bool:
            return False

    bf_m = ovis_mod._BypassFilteredFFMatcher(
        _FailRollbackInner(),
        stop_ids=tok.stop_token_ids,
        vocab_size=tok.vocab_size,
        old_to_new=None,
    )
    assert bf_m.rollback(1) is False
    with pytest.raises(RuntimeError, match="returned False"):
        rollback_matcher_exact(bf_m, 1)
