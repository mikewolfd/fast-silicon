"""Pure-CPU unit & integration tests for bounded per-PDF `SessionSuffixTree` (`fs-xg7a` Part A).

Verifies:
  1. Strict `<= 4 MiB` hard memory bound even after 200,000+ streamed tokens.
  2. Strict `0` cross-PDF leakage across back-to-back documents (including exception exits)
     and zero leakage across standalone `ocr_image()` calls outside a document scope.
  3. ReCue heterogeneity safety (`arXiv:2611.40301v1`): page-local Vision/self `OCRPLDDrafter`
     always takes strict priority over cross-page text, and `adaptive_gate=True` falls back
     cleanly to exact `K=0` on visually distinct non-repeating pages.
  4. Multi-page repeated-schema Markdown table decoding alongside plain-text Vision hints at
     base `draft_k=4` (strictly `<= 4`, respecting `fs-i4xn`) achieves real cross-page draft
     acceptance and 100% bit-exact greedy parity vs `cross_page_suffix=False`.
  5. Full compatibility & bit-exact greedy parity with `fs-h1fl` zero-clone `GaaD` JSON grammar.
  6. `AutoOCRPipeline.ocr_pdf` per-PDF lifecycle scoping without eager VLM load + `--no-cross-page-suffix` CLI flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import llguidance
import mlx.core as mx
import numpy as np
from PIL import Image
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_ocr.cli import build_parser
from fast_ocr.ovis_engine import (
    _DEFAULT_PDF_SUFFIX_MAX_BYTES,
    _DocumentSessionPLDDrafter,
    FastOvisOCREngine,
)
from fast_ocr.pipeline import AutoOCRPipeline
from fast_ocr.pld_drafter import OCRPLDDrafter
from fast_ocr.preprocess import QwenVisionInputs, RenderedPDFPage
from fast_ocr.types import OCRBox, OCRLine, OCRResult
from fast_qwen3.model import GrowingKVCache
from fast_shared.grammar import validate_json_against_schema
from fast_shared.suffix_drafter import SessionSuffixTree


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    """Keep every MLX op strictly on CPU (zero Metal/GPU execution)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _SimpleOCRTokenizer:
    """Self-contained byte-level BPE tokenizer with real `llguidance` support."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>", "<vis_start>", "<vis_end>", "<img_tok>", "<vid_tok>"] + sorted(
            pre_tokenizers.ByteLevel.alphabet()
        )
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("|", "Ġ"),
            ("Ġ", "|"),
            ("-", "-"),
            ("--", "-"),
            ("{", '"'),
            ('"', ":"),
            ('":', '"'),
            ('"', ","),
            ('",', '"'),
            ('"', "}"),
        ]
        for a, b in merges:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)

        tok = Tokenizer(BPE(vocab=vocab, merges=merges))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(
            [
                AddedToken("<pad>", special=True),
                AddedToken("<eos>", special=True),
                AddedToken("<bos>", special=True),
                AddedToken("<vis_start>", special=True),
                AddedToken("<vis_end>", special=True),
                AddedToken("<img_tok>", special=True),
                AddedToken("<vid_tok>", special=True),
            ]
        )
        self._tok = tok
        self._llg_tok: Any | None = None
        self.vocab_size = int(tok.get_vocab_size())
        self.eos_token_id = int(tok.token_to_id("<eos>"))
        self.stop_token_ids = frozenset({self.eos_token_id})

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [int(t) for t in self._tok.encode(text, add_special_tokens=add_special_tokens).ids]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        ids = [int(t) for t in token_ids if (not skip_special_tokens or int(t) not in self.stop_token_ids)]
        return str(self._tok.decode(ids, skip_special_tokens=skip_special_tokens))

    def llguidance_tokenizer(self) -> Any:
        if self._llg_tok is None:
            self._llg_tok = llguidance.LLTokenizer(self._tok.to_str())
        return self._llg_tok


class _ScriptedCache(GrowingKVCache):
    """Lightweight `GrowingKVCache` tracking exact offset and rewinds on CPU."""

    def __init__(self) -> None:
        super().__init__(step=64)
        self.rewind_calls = 0

    def rewind_to(self, new_offset: int) -> None:
        self.rewind_calls += 1
        self.offset = int(new_offset)


class _ScriptedTargetLM:
    """Deterministic scripted LM predicting a target token stream regardless of verify chunking."""

    def __init__(self, target_ids: Sequence[int], vocab_size: int, eos_id: int) -> None:
        self._target = [int(t) for t in target_ids]
        self._eos_id = int(eos_id)
        self.vocab_size = int(vocab_size)
        self.vocab_n = int(vocab_size)
        self.has_full_vocab_fallback = False
        self.hidden_size = 8
        self.forward_calls = 0
        self.decode_forward_calls = 0
        self._prompt_len = 0

        self.cfg = type(
            "_Cfg",
            (),
            {
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "linear_conv_kernel_dim": 4,
                "head_dim": 8,
                "rot_dims": 8,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            },
        )()

    def make_cache(self, **_kwargs: Any) -> list[_ScriptedCache]:
        return [_ScriptedCache()]

    def embed_tokens(self, tok_mx: mx.array) -> mx.array:
        b, s = int(tok_mx.shape[0]), int(tok_mx.shape[1])
        return mx.zeros((b, s, self.hidden_size), dtype=mx.float32)  # guard: allow-fp32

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
        del rope_offset_delta, rope_trig, exact_order
        assert cache is not None and len(cache) >= 1
        self.forward_calls += 1
        c = cache[0]
        seq_len = int(inputs_embeds.shape[1]) if inputs_embeds is not None else int(tokens.shape[1])  # type: ignore[union-attr]
        start_off = int(c.offset)
        if inputs_embeds is not None and start_off == 0:
            self._prompt_len = seq_len
        elif inputs_embeds is None:
            self.decode_forward_calls += 1
        c.offset = start_off + seq_len
        arr = np.zeros((1, seq_len, self.hidden_size), dtype=np.float32)
        for j in range(seq_len):
            next_gen_pos = (start_off + j + 1) - self._prompt_len
            arr[0, j, 0] = float(next_gen_pos)
        return mx.array(arr, dtype=mx.float32)  # guard: allow-fp32

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        del full_vocab
        h_np = np.asarray(h.astype(mx.float32))
        b, s, _ = h_np.shape
        out = np.full((b, s, self.vocab_n), -8.0, dtype=np.float32)
        for bi in range(b):
            for si in range(s):
                gen_pos = int(round(float(h_np[bi, si, 0])))
                tok = self._target[gen_pos] if 0 <= gen_pos < len(self._target) else self._eos_id
                out[bi, si, tok] = 12.0
        return mx.array(out, dtype=mx.float32)  # guard: allow-fp32


class _StubVisionModel:
    spatial_merge_size = 2

    def __init__(self, hidden_size: int = 8) -> None:
        self._h = hidden_size

        class _Cfg:
            patch_size = 16
            temporal_patch_size = 2
            spatial_merge_size = 2

        self.cfg = _Cfg()

    def __call__(self, _px: mx.array, _grid: list[tuple[int, int, int]]) -> mx.array:
        return mx.zeros((4, self._h), dtype=mx.float32)  # guard: allow-fp32


def _build_stub_engine(
    tok: _SimpleOCRTokenizer,
    *,
    cross_page_suffix: bool = True,
    draft_k: int = 4,
    session_suffix_max_bytes: int = _DEFAULT_PDF_SUFFIX_MAX_BYTES,
) -> FastOvisOCREngine:
    eng = object.__new__(FastOvisOCREngine)
    eng.model_dir = Path("stub-ovisocr3")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [2, 1, 1]}}}
    eng.output_format = "markdown"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "auto"
    eng.draft_k = int(draft_k)
    eng.cross_page_suffix = bool(cross_page_suffix)
    eng.session_suffix_max_bytes = min(_DEFAULT_PDF_SUFFIX_MAX_BYTES, max(65_536, int(session_suffix_max_bytes)))
    eng._doc_suffix_tree = None
    eng._doc_suffix_active = False
    eng.vit_quant_bits = None
    eng.prefill_chunk_size = 0
    eng.max_tokens = 512
    eng.loop_breaker = False
    eng.auto_loop_recover = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = False
    eng.gdn_state_mode = "fp32"
    eng.prompt_first = False
    eng.drop_white_patches = False
    eng.latin_only = False
    eng.script_head_routing = False
    eng.low_confidence_escape = False
    eng.languages = None
    eng.collect_logprob_confidence = "off"
    eng._confidence_worker = None
    eng._prev_mlx_memory_limit = None
    eng._prev_mlx_cache_limit = None
    eng.image_token_id = int(tok._tok.token_to_id("<img_tok>"))
    eng.vision_start_token_id = int(tok._tok.token_to_id("<vis_start>"))
    eng.vision_end_token_id = int(tok._tok.token_to_id("<vis_end>"))
    eng.video_token_id = int(tok._tok.token_to_id("<vid_tok>"))
    eng.tokenizer = tok
    eng.vocab_remap = None
    eng._new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng.vision_model = _StubVisionModel(hidden_size=8)
    eng.lm = _ScriptedTargetLM([], tok.vocab_size, tok.eos_token_id)
    eng._vision_prepass = None
    eng._grammar_cache = {}
    eng._script_head_k = None
    eng._byte_fallback_ids = frozenset()
    return eng


def _patch_preprocess_for_cpu_stub(monkeypatch: pytest.MonkeyPatch, eng: FastOvisOCREngine) -> None:
    def _fake_prep(*args: Any, **kwargs: Any) -> QwenVisionInputs:
        del args, kwargs
        return QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            num_visual_tokens=4,
            resized_width=56,
            resized_height=56,
        )

    def _fake_prompt(n_vis: int, _prompt_text: str) -> list[int]:
        return [2, eng.vision_start_token_id] + [eng.image_token_id] * int(n_vis) + [eng.vision_end_token_id, 7]

    monkeypatch.setattr("fast_ocr.ovis_engine.build_qwen_vision_inputs", _fake_prep)
    monkeypatch.setattr(eng, "_build_prompt_ids", _fake_prompt)


def _set_page_target(eng: FastOvisOCREngine, target_text: str) -> list[int]:
    tok = eng.tokenizer
    tids = tok.encode(target_text, add_special_tokens=False)
    eng.lm = _ScriptedTargetLM(tids, tok.vocab_size, tok.eos_token_id)
    return tids


def test_session_suffix_memory_bound_under_4mib_cpu() -> None:
    """Per-PDF SessionSuffixTree is strictly <= 4 MiB even after 200K+ streamed tokens."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, session_suffix_max_bytes=16 * 1024 * 1024)
    assert eng.session_suffix_max_bytes == _DEFAULT_PDF_SUFFIX_MAX_BYTES

    tree = eng.begin_document(reset=True)
    assert tree is not None
    base_bytes = tree.memory_bytes()
    assert 0 < base_bytes <= _DEFAULT_PDF_SUFFIX_MAX_BYTES

    # Stream 200,000+ tokens across 100 simulated pages -> flat ring memory stays O(1) and <= 4 MiB.
    for p_idx in range(100):
        page_toks = [10 + ((p_idx * 37 + j) % 97) for j in range(2048)]
        eng._ingest_document_suffix_tokens(page_toks)
    assert tree.total_tokens_streamed > 200_000
    assert tree.memory_bytes() == base_bytes
    assert tree.memory_bytes() <= _DEFAULT_PDF_SUFFIX_MAX_BYTES
    eng.reset_document_suffix_tree()
    assert eng._doc_suffix_tree is None
    assert eng._doc_suffix_active is False


def test_zero_cross_pdf_leakage_across_back_to_back_documents_cpu() -> None:
    """Per-PDF scope guarantees 0 token leakage from PDF A into PDF B (even after exceptions)."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok)
    doc_a_page = [50, 51, 52, 53, 54, 55, 56, 57, 58, 59]

    # PDF A ingests page 1 and hits on page 2.
    with eng.document_suffix_scope() as tree_a:
        assert tree_a is not None
        eng._ingest_document_suffix_tokens(doc_a_page)
        tree_a.begin_request(())
        dr_a2 = _DocumentSessionPLDDrafter(OCRPLDDrafter((), max_k=4), tree_a, max_k=4)
        drafts_a2 = dr_a2.draft([50, 51, 52, 53], mode="self", max_k=4)
        assert drafts_a2 == [54, 55, 56, 57]
        assert dr_a2.last_draft_source == "session_suffix"

    # Exiting PDF A unconditionally resets & clears the suffix tree.
    assert eng._active_document_suffix_tree() is None
    assert eng._doc_suffix_tree is None

    # PDF B starting immediately after sees ZERO drafts from PDF A.
    with eng.document_suffix_scope() as tree_b:
        assert tree_b is not None
        assert tree_b.total_tokens_streamed == 0
        dr_b1 = _DocumentSessionPLDDrafter(OCRPLDDrafter((), max_k=4), tree_b, max_k=4)
        assert dr_b1.draft([50, 51, 52, 53], mode="self", max_k=4) == []
        assert dr_b1.session_draft_calls == 0

    # Exception inside PDF scope still resets cleanly (zero leakage).
    with pytest.raises(RuntimeError, match="boom"):
        with eng.document_suffix_scope():
            eng._ingest_document_suffix_tokens(doc_a_page)
            raise RuntimeError("boom")
    assert eng._active_document_suffix_tree() is None
    assert eng._doc_suffix_tree is None


def test_recue_adaptive_k0_fallback_and_vision_priority_cpu() -> None:
    """Vision-grounded local PLD takes strict priority; heterogeneous pages fall back to K=0."""
    st = SessionSuffixTree(max_bytes=_DEFAULT_PDF_SUFFIX_MAX_BYTES, max_ngram=4, min_ngram=2, adaptive_gate=True)
    # Page 1 table pattern: [10, 11, 12, 13, 14, 15, 16]
    st.add_session_tokens([10, 11, 12, 13, 14, 15, 16])
    st.begin_request(())

    # 1. Vision-grounded local match on current page takes STRICT priority over prior-page text!
    vision_local = OCRPLDDrafter([10, 11, 12, 99, 98, 97, 96], max_k=4)
    dr = _DocumentSessionPLDDrafter(vision_local, st, max_k=4)
    got = dr.draft([10, 11, 12], mode="vision+self", max_k=4)
    assert got == [99, 98, 97, 96]
    assert dr.last_draft_source == "local"
    assert dr.local_draft_calls == 1
    assert dr.session_draft_calls == 0

    # 2. On a visually distinct heterogeneous page with no local Vision match:
    #    - Unseen tokens return [] immediately (K=0).
    #    - Single-hit cross-page 2-gram immediately triggers K=0 via adaptive_gate=True.
    #    - After 3 consecutive misses on a 3-gram, adaptive_gate drops single-hit 3-grams to K=0!
    dr_het = _DocumentSessionPLDDrafter(OCRPLDDrafter((), max_k=4), st, max_k=4)
    assert dr_het.draft([200, 201, 202, 203], mode="self", max_k=4) == []
    assert dr_het.draft([99, 10, 11], mode="self", max_k=4) == []  # 2-gram cross-page -> K=0!
    # Trigger 3 consecutive 0-accept misses on a 3-gram match -> progressive tightening (4 -> 4 -> 3 -> 0).
    for expected_len in (4, 4, 3):
        d3 = dr_het.draft([88, 10, 11, 12], mode="self", max_k=4)
        assert d3 == [13, 14, 15, 16][:expected_len]
        dr_het.record_outcome(len(d3), 0)
    assert dr_het.draft([88, 10, 11, 12], mode="self", max_k=4) == []
    assert dr_het.session_k0_fallbacks >= 1


def test_multipage_repeated_template_hits_alongside_vision_hints_at_k4_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-page financial tables reuse cross-page Markdown structure alongside Vision hints at K=4 with exact parity."""
    tok = _SimpleOCRTokenizer()
    pages = [
        "| Metric | Q1 | Q2 |\n| --- | --- | --- |\n| Revenue | 100 | 120 |\n| Margin | 21 | 24 |",
        "| Metric | Q1 | Q2 |\n| --- | --- | --- |\n| Revenue | 140 | 165 |\n| Margin | 25 | 27 |",
        "| Metric | Q1 | Q2 |\n| --- | --- | --- |\n| Revenue | 180 | 210 |\n| Margin | 28 | 31 |",
    ]
    # Simulated plain-text Apple Vision pre-analysis (strips Markdown `| --- |` pipes/table syntax!).
    vision_texts = [
        "Metric Q1 Q2\nRevenue 100 120\nMargin 21 24",
        "Metric Q1 Q2\nRevenue 140 165\nMargin 25 27",
        "Metric Q1 Q2\nRevenue 180 210\nMargin 28 31",
    ]
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    def _mk_vis(txt: str, idx: int) -> OCRResult:
        lines = tuple(
            OCRLine(text=ln, confidence=0.98, box=OCRBox(x0=0.05, y0=0.1 * (i + 1), x1=0.9, y1=0.1 * (i + 1) + 0.05))
            for i, ln in enumerate(txt.splitlines())
        )
        return OCRResult(text=txt, raw_text=txt, backend_used="apple-vision", page_index=idx, lines=lines)

    # Arm A: single-page baseline (`cross_page_suffix=False`)
    eng_off = _build_stub_engine(tok, cross_page_suffix=False, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_off)
    off_results: list[OCRResult] = []
    off_fwds = 0
    for idx, (pg_txt, v_txt) in enumerate(zip(pages, vision_texts)):
        _set_page_target(eng_off, pg_txt)
        res = eng_off.ocr_image(
            dummy_img,
            page_index=idx,
            output_format="raw",
            speculative="vision+self",
            draft_k=4,
            pre_analysis=_mk_vis(v_txt, idx),
        )
        off_results.append(res)
        off_fwds += eng_off.lm.forward_calls

    # Arm B: bounded per-PDF `SessionSuffixTree` (`cross_page_suffix=True`, base `draft_k=4`)
    eng_on = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_on)
    on_results: list[OCRResult] = []
    on_fwds = 0
    with eng_on.document_suffix_scope() as doc_tree:
        assert doc_tree is not None
        for idx, (pg_txt, v_txt) in enumerate(zip(pages, vision_texts)):
            _set_page_target(eng_on, pg_txt)
            res = eng_on.ocr_image(
                dummy_img,
                page_index=idx,
                output_format="raw",
                speculative="vision+self",
                draft_k=4,
                pre_analysis=_mk_vis(v_txt, idx),
            )
            on_results.append(res)
            on_fwds += eng_on.lm.forward_calls
        assert doc_tree.memory_bytes() <= _DEFAULT_PDF_SUFFIX_MAX_BYTES

    # 1. Exact 100% bit-for-bit greedy parity on every page!
    for r_off, r_on in zip(off_results, on_results):
        assert r_on.raw_text == r_off.raw_text
        assert r_on.text == r_off.text

    # 2. Pages 2 & 3 hit cross-page templates alongside Vision hints and cut total forward steps!
    p2_meta = on_results[1].metadata["speculative_session_suffix"]
    p3_meta = on_results[2].metadata["speculative_session_suffix"]
    assert p2_meta["active"] is True
    assert p2_meta["memory_bytes"] <= _DEFAULT_PDF_SUFFIX_MAX_BYTES
    assert p2_meta["session_draft_calls"] > 0
    assert p2_meta["session_accepted_tokens"] > 0
    assert p3_meta["session_draft_calls"] > 0
    assert p3_meta["session_accepted_tokens"] > 0
    assert on_fwds < off_fwds
    # 3. Document scope exited cleanly -> 0 residual state.
    assert eng_on._active_document_suffix_tree() is None


def test_gaad_zero_clone_grammar_parity_with_session_suffix_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-page SessionSuffixTree composes cleanly with `fs-h1fl` zero-clone GaaD JSON grammar."""
    tok = _SimpleOCRTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "vendor": {"type": "string"},
            "period": {"type": "string"},
            "total": {"type": "string"},
        },
        "required": ["vendor", "period", "total"],
        "additionalProperties": False,
    }
    pages = [
        '{"vendor":"AcmeCorp","period":"Q1-2026","total":"1250"}',
        '{"vendor":"AcmeCorp","period":"Q2-2026","total":"1480"}',
    ]
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    # Arm A: GaaD without cross-page suffix
    eng_off = _build_stub_engine(tok, cross_page_suffix=False, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_off)
    off_texts: list[str] = []
    for idx, pg_json in enumerate(pages):
        _set_page_target(eng_off, pg_json)
        r = eng_off.ocr_image(
            dummy_img,
            page_index=idx,
            schema=schema,
            output_format="raw",
            speculative="self",
            draft_k=4,
            ff_splice=True,
        )
        off_texts.append(r.text)

    # Arm B: GaaD WITH per-PDF bounded SessionSuffixTree + spy verifying 0 `deep_copy()` calls (`fs-h1fl` invariant)
    import fast_shared.grammar as gram_mod

    deep_copy_calls = [0]
    orig_new_matcher = gram_mod.GrammarHelper.new_matcher

    class _ZeroCloneSpy:
        __slots__ = ("_inner",)

        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def deep_copy(self) -> Any:
            deep_copy_calls[0] += 1
            return self._inner.deep_copy()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    monkeypatch.setattr(
        gram_mod.GrammarHelper,
        "new_matcher",
        lambda self: _ZeroCloneSpy(orig_new_matcher(self)),
    )

    eng_on = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng_on)
    on_results: list[OCRResult] = []
    with eng_on.document_suffix_scope():
        for idx, pg_json in enumerate(pages):
            _set_page_target(eng_on, pg_json)
            r = eng_on.ocr_image(
                dummy_img,
                page_index=idx,
                schema=schema,
                output_format="raw",
                speculative="self",
                draft_k=4,
                ff_splice=True,
            )
            on_results.append(r)

    for idx, (t_off, r_on) in enumerate(zip(off_texts, on_results)):
        assert r_on.text == t_off, f"Page {idx} parity mismatch under GaaD + SessionSuffixTree"
        assert validate_json_against_schema(json.loads(r_on.text), schema) is None

    assert deep_copy_calls[0] == 0
    p2_meta = on_results[1].metadata["speculative_session_suffix"]
    assert p2_meta["session_draft_calls"] > 0
    assert p2_meta["session_accepted_tokens"] > 0
    assert eng_on._active_document_suffix_tree() is None


def test_standalone_ocr_image_and_ocr_images_isolation_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone `ocr_image()` and default `ocr_images(same_document=False)` never leak across unrelated images."""
    tok = _SimpleOCRTokenizer()
    eng = _build_stub_engine(tok, cross_page_suffix=True, draft_k=4)
    _patch_preprocess_for_cpu_stub(monkeypatch, eng)
    dummy_img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    repeated = "| Metric | Q1 | Q2 |\n| --- | --- | --- |\n| Revenue | 100 | 120 |"

    # 1. Back-to-back standalone `ocr_image()` calls outside any document scope: zero leakage & zero metadata overhead!
    for idx in range(2):
        _set_page_target(eng, repeated)
        res = eng.ocr_image(dummy_img, page_index=idx, output_format="raw", speculative="self", draft_k=4)
        assert res.raw_text == repeated
        assert eng._active_document_suffix_tree() is None
        assert "speculative_session_suffix" not in res.metadata

    # 2. `ocr_images(..., batch_size=1, same_document=False)` stays isolated; `same_document=True` scopes & resets.
    def _run_seq_images(*, same_document: bool) -> list[OCRResult]:
        # Override `_set_page_target` per call via fresh scripted LM matching `repeated`.
        _set_page_target(eng, repeated)
        orig_ocr_image = eng.ocr_image

        def _wrapped_ocr_image(*args: Any, **kwargs: Any) -> OCRResult:
            _set_page_target(eng, repeated)
            return orig_ocr_image(*args, **kwargs)

        monkeypatch.setattr(eng, "ocr_image", _wrapped_ocr_image)
        try:
            return eng.ocr_images(
                [dummy_img, dummy_img],
                batch_size=1,
                output_format="raw",
                speculative="self",
                draft_k=4,
                same_document=same_document,
            )
        finally:
            monkeypatch.setattr(eng, "ocr_image", orig_ocr_image)

    isolated = _run_seq_images(same_document=False)
    assert "speculative_session_suffix" not in isolated[1].metadata
    assert eng._active_document_suffix_tree() is None

    shared = _run_seq_images(same_document=True)
    assert shared[0].raw_text == repeated
    assert shared[1].raw_text == repeated
    assert shared[1].metadata["speculative_session_suffix"]["active"] is True
    assert shared[1].metadata["speculative_session_suffix"]["session_draft_calls"] > 0
    assert shared[1].metadata["speculative_session_suffix"]["session_accepted_tokens"] > 0
    # Unconditionally cleared upon return from `ocr_images(..., same_document=True)`.
    assert eng._active_document_suffix_tree() is None
    assert eng._doc_suffix_tree is None


def test_pipeline_ocr_pdf_per_document_scope_and_cli_flag_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`AutoOCRPipeline.ocr_pdf` resets per-PDF without eagerly loading VLM, and CLI exposes `--no-cross-page-suffix`."""
    import fast_ocr.pipeline as pipe_mod

    events: list[str] = []

    class _SpyOvis:
        def __init__(self) -> None:
            self.active = False

        def begin_document(self, *, reset: bool = True) -> None:
            events.append(f"begin:{reset}")
            self.active = True

        def reset_document_suffix_tree(self) -> None:
            events.append("reset")
            self.active = False

        def ocr_images(self, sources: Sequence[Any], **kwargs: Any) -> list[OCRResult]:
            events.append(f"ocr_images:active={self.active}:n={len(sources)}")
            idxs = kwargs.get("page_indices") or list(range(len(sources)))
            return [
                OCRResult(text=f"page {i}", raw_text=f"page {i}", backend_used="ovis:stub", page_index=int(i))
                for i in idxs
            ]

    dummy_pdf = tmp_path / "doc.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))

    monkeypatch.setattr(
        pipe_mod,
        "render_pdf_pages",
        lambda *a, **kw: [
            RenderedPDFPage(
                page_index=0,
                image=img,
                width_pt=612.0,
                height_pt=792.0,
                native_text="",
                native_char_count=0,
                native_garbled_ratio=0.0,
            ),
            RenderedPDFPage(
                page_index=1,
                image=img,
                width_pt=612.0,
                height_pt=792.0,
                native_text="",
                native_char_count=0,
                native_garbled_ratio=0.0,
            ),
        ],
    )

    # 1. Back-to-back PDFs invoke begin -> ocr_images(active=True) -> reset cleanly for EACH PDF.
    spy = _SpyOvis()
    pipe = AutoOCRPipeline(backend="ovis", ovis_engine=spy, cross_page_suffix=True, strip_headers_footers=False)
    _ = pipe.ocr_pdf(dummy_pdf, use_native_text=False)
    _ = pipe.ocr_pdf(dummy_pdf, use_native_text=False)
    assert events == [
        "begin:True",
        "ocr_images:active=True:n=2",
        "reset",
        "begin:True",
        "ocr_images:active=True:n=2",
        "reset",
    ]
    assert spy.active is False

    # 2. Native-only PDF must NOT eagerly construct `_ovis`!
    pipe_native = AutoOCRPipeline(backend="auto", cross_page_suffix=True, strip_headers_footers=False)
    monkeypatch.setattr(
        pipe_mod,
        "extract_native_pdf_text",
        lambda *a, **kw: [
            RenderedPDFPage(
                page_index=0,
                image=None,
                native_text="Clean born-digital document paragraph with sufficient characters for Tier-0 bypass.",
                native_char_count=84,
                native_body_char_count=84,
                native_control_char_count=0,
                native_garbled_ratio=0.0,
                width_pt=612.0,
                height_pt=792.0,
                image_count=0,
                path_count=0,
            )
        ],
    )
    out_nat = pipe_native.ocr_pdf(dummy_pdf)
    assert len(out_nat) == 1
    assert pipe_native._ovis is None

    # 3. CLI `--no-cross-page-suffix` flag defaults to enabled (`False` flag -> `cross_page_suffix=True`).
    parser = build_parser()
    ns_default = parser.parse_args(["run", "in.pdf"])
    assert ns_default.no_cross_page_suffix is False
    ns_off = parser.parse_args(["run", "in.pdf", "--no-cross-page-suffix"])
    assert ns_off.no_cross_page_suffix is True
