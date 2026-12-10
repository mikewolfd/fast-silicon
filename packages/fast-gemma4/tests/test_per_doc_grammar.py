"""`fast_gemma4.per_doc_grammar` (per-document JSON grammars in one rolling batch) tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from fast_gemma4.grammar import (
    CanonBPEGuardedMatcher,
    CanonBPEStaticGuard,
    GrammarHelper,
    WhitespaceGuardedMatcher,
    get_canon_bpe_profile,
)
from fast_gemma4.paths import resolve_paths
from fast_gemma4.per_doc_grammar import PerDocGrammarHelper, SyncMatcher, compute_rolling_doc_order
from fast_gemma4.tokenizer import FastGemma4Tokenizer, VocabRemapper

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _schema(kinds: list[str]) -> str:
    return json.dumps(
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": kinds}, "n": {"type": "integer"}},
            "required": ["kind", "n"],
            "additionalProperties": False,
        }
    )


@pytest.fixture
def byte_tokenizer(tmp_path: Path) -> FastGemma4Tokenizer:
    from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(BPE(vocab={piece: index for index, piece in enumerate(pieces)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens([AddedToken(piece, special=True) for piece in pieces[:3]])
    path = tmp_path / "tokenizer.json"
    raw.save(str(path))
    return FastGemma4Tokenizer(path)


def _accepts_document(helper: PerDocGrammarHelper, text: str, doc_idx: int = 0) -> bool:
    tokens = helper.tok.encode(text, add_special_tokens=False)
    upfront = helper.upfront_ff_for_doc(doc_idx)
    if tokens[: len(upfront)] != upfront:
        return False
    matcher = helper.new_matcher_for_doc(doc_idx)
    remaining = tokens[len(upfront) :]
    return matcher.try_consume_tokens(remaining) == len(remaining) and matcher.is_accepting()


@pytest.mark.parametrize("sync", [False, True])
def test_named_document_inherits_layout_and_whitespace_limit(byte_tokenizer: FastGemma4Tokenizer, sync: bool) -> None:
    schema = json.dumps({"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]})
    cache = {}

    def build(flexible: bool | None, limit: int = 0) -> PerDocGrammarHelper:
        base = GrammarHelper(byte_tokenizer, schema, whitespace_flexible=flexible, max_whitespace_run=limit)
        return PerDocGrammarHelper(
            base, [0], doc_schema_keys={0: "x"}, schema_for_key=lambda key: schema,
            grammar_cache=cache, sync_ff_with_std=sync,
        )

    compact, fixed, capped, unlimited = build(False), build(None), build(True, 1), build(True)
    assert cache["x"] is compact.get_grammar_entry("x")
    assert cache[((",", ": "), "x")] is fixed.get_grammar_entry("x")
    assert capped.get_grammar_entry("x") is unlimited.get_grammar_entry("x")
    assert len(cache) == 3
    for doc in (0, 1):  # named and standard documents in the same batch
        assert _accepts_document(compact, '{"x":1}', doc)
        assert not _accepts_document(compact, '{"x": 1}', doc)
        assert _accepts_document(fixed, '{"x": 1}', doc)
        assert not _accepts_document(fixed, '{"x":1}', doc)
        assert _accepts_document(capped, '{\n"x" : 1}', doc)
        assert not _accepts_document(capped, '{  "x":1}', doc)
        assert _accepts_document(unlimited, '{  "x":1}', doc)


def test_synchronized_document_uses_its_own_field_order(byte_tokenizer: FastGemma4Tokenizer) -> None:
    def schema(keys: str) -> str:
        return json.dumps({
            "type": "object",
            "properties": {k: {"type": "integer"} for k in keys},
            "required": list(keys),
            "additionalProperties": False,
        })

    base = GrammarHelper(byte_tokenizer, schema("ab"))
    helper = PerDocGrammarHelper(base, [0, 1], doc_schema_keys={0: "ba"}, schema_for_key=schema, sync_ff_with_std=True)
    assert helper.upfront_ff_for_doc(0) != helper.upfront_ff_for_doc(1)
    assert _accepts_document(helper, '{"b": 1,"a": 2}', 0)
    assert _accepts_document(helper, '{"a": 2,"b": 1}', 1)


def test_stdlib_only_modules_import_without_third_party_packages() -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "import fast_gemma4.per_doc_grammar\n"
        "for banned in ('mlx', 'numpy', 'pyarrow', 'tokenizers', 'llguidance', 'torch'):\n"
        "    assert banned not in sys.modules, f'Unexpected import: {banned}'\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-I", "-S", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_rolling_doc_order_matches_admission() -> None:
    sufs = [[1, 2], [1, 2, 3, 4, 5, 6], [1, 2, 3]]
    assert compute_rolling_doc_order(sufs, b_slots=1, sort_by_length=True) == [1, 2, 0]
    assert compute_rolling_doc_order(sufs, b_slots=3, sort_by_length=True) == [0, 1, 2]  # all admitted at once
    assert compute_rolling_doc_order(sufs, b_slots=1, sort_by_length=False) == [0, 1, 2]
    assert compute_rolling_doc_order([], b_slots=4) == []


def test_helper_hands_each_document_its_own_matcher_in_admission_order() -> None:
    paths = resolve_paths()
    try:
        tok_json = paths.resolve_tokenizer_json(local_files_only=True)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Missing tokenizer.json: {exc}")
    if not Path(tok_json).exists():
        pytest.skip(f"Missing {tok_json}")
    tok = FastGemma4Tokenizer(tok_json)
    rem = VocabRemapper.load_or_build(tok_json, paths.vocab_remap_npz)
    gh_std = GrammarHelper(tok, _schema(["alpha", "beta", "gamma"]), rem.kept_old_ids, whitespace_flexible=False)

    compiled: list[str] = []

    def schema_for_key(key: str) -> str:
        compiled.append(key)
        return _schema(key.split("|"))

    cache: dict[str, tuple] = {}
    order = compute_rolling_doc_order([[1, 2], [1, 2, 3, 4, 5, 6]], b_slots=1, sort_by_length=True)
    helper = PerDocGrammarHelper(
        gh_std, order, doc_schema_keys={0: "beta"}, schema_for_key=schema_for_key, grammar_cache=cache,
        sync_ff_with_std=True,
    )
    m_first = helper.new_matcher()  # document 1: the standard schema
    m_second = helper.new_matcher()  # document 0: the narrow schema, kept in step with the standard one
    assert not isinstance(m_first, SyncMatcher)
    assert isinstance(m_second, SyncMatcher)
    assert helper.dispatched_doc_indices == [1, 0]
    assert helper.upfront_ff_for_doc(0) == list(gh_std.upfront_ff)

    # The narrow matcher refuses a value the standard schema allows (matchers read the tokenizer's own ids).
    assert not m_second.validate_tokens(tok.encode('alpha"', add_special_tokens=False))
    assert m_second.validate_tokens(tok.encode('beta"', add_special_tokens=False))
    assert m_first.validate_tokens(tok.encode('alpha"', add_special_tokens=False))

    # One compile per key for every helper that shares the cache; a set key is the caller's own convention.
    again = PerDocGrammarHelper(
        gh_std, [0, 1], doc_schema_keys={0: "beta", 1: "alpha|gamma"}, schema_for_key=schema_for_key,
        grammar_cache=cache,
    )
    assert compiled == ["beta", "alpha|gamma"]
    # A minified grammar and a fixed-space grammar for the same key need distinct compiled entries.
    fixed = GrammarHelper(tok, _schema(["alpha", "beta", "gamma"]), rem.kept_old_ids)
    other_layout = PerDocGrammarHelper(fixed, [0], doc_schema_keys={0: "beta"}, schema_for_key=schema_for_key,
                                       grammar_cache=cache)
    assert other_layout.get_grammar_entry("beta")[0] != again.get_grammar_entry("beta")[0]
    assert compiled == ["beta", "alpha|gamma", "beta"]
    assert again.upfront_ff_for_doc(1) == list(again.get_grammar_entry("alpha|gamma")[1])
    assert again.validate_token_sequence(gh_std.upfront_ff) in (True, False)


def test_sync_matcher_rollback_and_empty_consume_preserves_sync_cpu() -> None:
    """Verify `SyncMatcher.rollback(n)` and `try_consume_tokens([])` (`n == 0`) keep `kind_m` and `std_m` aligned."""

    class _FakeLLMatcher:
        def __init__(self, reject_tokens: set[int] | None = None) -> None:
            self.tokens: list[int] = []
            self.reject_tokens = reject_tokens or set()

        def try_consume_tokens(self, toks: list[int]) -> int:
            taken = 0
            for t in toks:
                if t in self.reject_tokens:
                    break
                self.tokens.append(int(t))
                taken += 1
            return taken

        def consume_token(self, tok: int) -> bool:
            if tok in self.reject_tokens:
                return False
            self.tokens.append(int(tok))
            return True

        def consume_tokens(self, toks: list[int]) -> bool:
            for t in toks:
                if not self.consume_token(t):
                    return False
            return True

        def rollback(self, count: int) -> None:
            if count > 0:
                del self.tokens[-count:]

        def compute_ff_tokens(self) -> list[int]:
            return []

        def is_stopped(self) -> bool:
            return False

        def is_accepting(self) -> bool:
            return False

    kind_m = _FakeLLMatcher(reject_tokens={99})
    std_m = _FakeLLMatcher()
    sm = SyncMatcher(kind_m, std_m)

    # n == 0 on invalid token must NOT clear `_synced`.
    assert sm.try_consume_tokens([99, 1]) == 0
    assert sm.consume_tokens([10, 11]) is True
    assert kind_m.tokens == [10, 11]
    assert std_m.tokens == [10, 11]

    # Empty `try_consume_tokens([])` preserves `_synced` too.
    assert sm.try_consume_tokens([]) == 0
    assert sm.consume_token(12) is True
    assert kind_m.tokens == [10, 11, 12]
    assert std_m.tokens == [10, 11, 12]

    # Partial consume + full rollback restores both matchers and preserves `_synced`.
    assert sm.try_consume_tokens([13, 99]) == 1
    assert kind_m.tokens == [10, 11, 12, 13]
    assert std_m.tokens == [10, 11, 12, 13]
    sm.rollback(1)
    assert kind_m.tokens == [10, 11, 12]
    assert std_m.tokens == [10, 11, 12]
    assert sm.consume_token(14) is True
    assert kind_m.tokens == [10, 11, 12, 14]
    assert std_m.tokens == [10, 11, 12, 14]


def test_sync_matcher_deep_copy_state_isolation_cpu() -> None:
    """Verify `SyncMatcher.deep_copy()` isolates `kind_m`, `std_m`, `_synced`, and `_sync_history` across forks."""

    class _CloneableFakeMatcher:
        def __init__(self, reject_tokens: set[int] | None = None, tokens: list[int] | None = None) -> None:
            self.tokens: list[int] = list(tokens or [])
            self.reject_tokens = set(reject_tokens or ())

        def try_consume_tokens(self, toks: list[int]) -> int:
            taken = 0
            for t in toks:
                if t in self.reject_tokens:
                    break
                self.tokens.append(int(t))
                taken += 1
            return taken

        def consume_token(self, tok: int) -> bool:
            if tok in self.reject_tokens:
                return False
            self.tokens.append(int(tok))
            return True

        def consume_tokens(self, toks: list[int]) -> bool:
            for t in toks:
                if not self.consume_token(t):
                    return False
            return True

        def rollback(self, count: int) -> None:
            if count > 0:
                del self.tokens[-count:]

        def compute_ff_tokens(self) -> list[int]:
            return []

        def is_stopped(self) -> bool:
            return False

        def is_accepting(self) -> bool:
            return False

        def deep_copy(self) -> _CloneableFakeMatcher:
            return _CloneableFakeMatcher(self.reject_tokens, self.tokens)

    # `std_m` rejects token 77 so consuming 77 breaks sync on that branch only.
    parent = SyncMatcher(_CloneableFakeMatcher(reject_tokens={99}), _CloneableFakeMatcher(reject_tokens={77}))
    assert parent.consume_tokens([10, 11]) is True

    slot_a = parent.deep_copy()
    slot_b = parent.deep_copy()
    assert slot_a is not parent and slot_b is not parent and slot_a is not slot_b
    assert slot_a.kind_m is not parent.kind_m and slot_a.std_m is not parent.std_m
    assert slot_a._sync_history is not parent._sync_history

    # Fork A consumes a token that desyncs `std_m`, then rolls back and consumes another.
    assert slot_a.consume_tokens([77, 20]) is True
    assert slot_a._synced is False
    assert slot_a.kind_m.tokens == [10, 11, 77, 20]
    assert slot_a.std_m.tokens == [10, 11]

    # Parent and Fork B stay untouched and synced.
    assert parent._synced is True
    assert parent.kind_m.tokens == [10, 11]
    assert parent.std_m.tokens == [10, 11]
    assert slot_b._synced is True
    assert slot_b.consume_tokens([30, 31]) is True
    assert slot_b.kind_m.tokens == [10, 11, 30, 31]
    assert slot_b.std_m.tokens == [10, 11, 30, 31]

    # Rolling back Fork A restores Fork A's sync without touching parent or Fork B.
    slot_a.rollback(2)
    assert slot_a._synced is True
    assert slot_a.kind_m.tokens == [10, 11]
    assert slot_a.consume_token(40) is True
    assert slot_a.kind_m.tokens == [10, 11, 40]
    assert slot_a.std_m.tokens == [10, 11, 40]
    assert parent.kind_m.tokens == [10, 11]
    assert slot_b.kind_m.tokens == [10, 11, 30, 31]

    # `std_m=None` clones cleanly as well.
    solo = SyncMatcher(_CloneableFakeMatcher(), None)
    assert solo.consume_token(5) is True
    solo_clone = solo.deep_copy()
    assert solo_clone.std_m is None and solo_clone._synced is False
    assert solo_clone.consume_token(6) is True
    assert solo.kind_m.tokens == [5]
    assert solo_clone.kind_m.tokens == [5, 6]


@pytest.mark.parametrize("ws_flex,ws_cap", [(False, 0), (True, 2)])
def test_sync_matcher_deep_copy_real_llguidance_parallel_slots_cpu(
    byte_tokenizer: FastGemma4Tokenizer,
    ws_flex: bool,
    ws_cap: int,
) -> None:
    """Two forked `SyncMatcher` slots backed by real `LLMatcher` (+ optional `WhitespaceGuard`) advance independently."""
    std_schema = _schema(["alpha", "beta", "gamma"])
    narrow_schema = _schema(["alpha", "beta"])
    base = GrammarHelper(
        byte_tokenizer,
        std_schema,
        whitespace_flexible=ws_flex,
        max_whitespace_run=ws_cap if ws_flex else None,
    )
    helper = PerDocGrammarHelper(
        base,
        [0],
        doc_schema_keys={0: "narrow"},
        schema_for_key=lambda _k: narrow_schema,
        sync_ff_with_std=True,
    )
    parent = helper.new_matcher_for_doc(0)
    assert isinstance(parent, SyncMatcher)

    upfront = helper.upfront_ff_for_doc(0)
    full_alpha = byte_tokenizer.encode('{"kind":"alpha","n":1}', add_special_tokens=False)
    full_beta = byte_tokenizer.encode('{"kind":"beta","n":2}', add_special_tokens=False)
    full_gamma = byte_tokenizer.encode('{"kind":"gamma","n":3}', add_special_tokens=False)
    assert full_alpha[: len(upfront)] == upfront
    assert full_beta[: len(upfront)] == upfront

    rem_alpha = full_alpha[len(upfront) :]
    rem_beta = full_beta[len(upfront) :]
    rem_gamma = full_gamma[len(upfront) :]

    # Fork two slots from the same shared-prefix parent matcher.
    slot_a = parent.deep_copy()
    slot_b = parent.deep_copy()

    # Drive slot A completely to acceptance on "alpha", then verify slot B and parent are unaffected.
    assert slot_a.try_consume_tokens(rem_alpha) == len(rem_alpha)
    assert slot_a.is_accepting() is True
    assert parent.is_accepting() is False
    assert slot_b.is_accepting() is False

    # Drive slot B step-by-step on "beta" with a speculative rollback in the middle.
    mid = max(1, len(rem_beta) // 2)
    assert slot_b.try_consume_tokens(rem_beta[:mid]) == mid
    slot_b.rollback(1)
    assert slot_b.try_consume_tokens(rem_beta[mid - 1 :]) == len(rem_beta) - (mid - 1)
    assert slot_b.is_accepting() is True

    # Narrow grammar still rejects full "gamma" on untouched parent, while accepting either valid branch.
    probe_gamma = parent.deep_copy()
    assert probe_gamma.try_consume_tokens(rem_gamma) < len(rem_gamma)
    assert not probe_gamma.is_accepting()

    if ws_flex:
        # Verify WhitespaceGuard run state is isolated across forked clones too!
        ws_tok = byte_tokenizer.encode(" ", add_special_tokens=False)
        ws_clone_a = parent.deep_copy()
        ws_clone_b = parent.deep_copy()
        assert ws_clone_a.try_consume_tokens(ws_tok * ws_cap) == ws_cap
        # Next space hits ws_cap on clone_a, while clone_b and parent still accept ws_cap spaces.
        assert ws_clone_a.try_consume_tokens(ws_tok) == 0
        assert ws_clone_b.try_consume_tokens(ws_tok * ws_cap) == ws_cap

    assert parent.try_consume_tokens(rem_alpha) == len(rem_alpha)
    assert parent.is_accepting() is True


class _SyntheticGemma4CanonTokenizer:
    """Pure-CPU Gemma-4-style ByteFallback BPE with `<0xNN>` aliases, `<unused*>`, `[multimodal]`, and HTML/OCR 168..237."""

    _CORE_HTML = (
        "<table>",
        "<caption>",
        "<thead>",
        "<tbody>",
        "<tfoot>",
        "<tr>",
        "<th>",
        "<td>",
        "</table>",
        "</caption>",
        "</thead>",
        "</tbody>",
        "</tfoot>",
        "</tr>",
        "</th>",
        "</td>",
        "<h1>",
        "<h2>",
        "<h3>",
        "<h4>",
        "<h5>",
        "<h6>",
        "<bbox>",
        "</bbox>",
    )

    def __init__(self) -> None:
        import llguidance
        from tokenizers import AddedToken, Tokenizer, decoders
        from tokenizers.models import BPE

        vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<reserved_special>": 4,
            "[multimodal]": 5,
        }
        self.multimodal_token_id = 5
        self.unused_token_ids: list[int] = []
        idx = 6
        for i in range(16):
            vocab[f"<unused{i}>"] = idx
            self.unused_token_ids.append(idx)
            idx += 1
        self.ascii_token_ids: dict[int, int] = {}
        for b in range(32, 127):
            vocab[chr(b)] = idx
            self.ascii_token_ids[b] = idx
            idx += 1
        while idx < 168:
            vocab[f"pad_tok_{idx}"] = idx
            idx += 1
        html_tokens = list(self._CORE_HTML)
        extra_i = 0
        while len(html_tokens) < 70:
            html_tokens.append(f"<layout{extra_i}>")
            extra_i += 1
        self.html_ocr_ids: dict[str, int] = {}
        for h_tok in html_tokens:
            vocab[h_tok] = idx
            self.html_ocr_ids[h_tok] = idx
            idx += 1
        assert idx == 238
        self.byte_fallback_ids: dict[int, int] = {}
        for b in range(256):
            vocab[f"<0x{b:02X}>"] = idx
            self.byte_fallback_ids[b] = idx
            idx += 1

        raw = Tokenizer(BPE(vocab=vocab, merges=[], byte_fallback=True, unk_token="<unk>"))
        raw.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
        raw.add_special_tokens(
            [AddedToken(p, special=True) for p in ("<pad>", "<eos>", "<bos>", "<unk>", "<reserved_special>")]
        )
        self._raw = raw
        self.eos_token_id = 1
        self.vocab_size = len(vocab)
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self):
        return self._ltok

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=add_special_tokens).ids]


def _compute_mask_u32(matcher, vocab_size: int):
    import numpy as np

    buf = np.zeros((int(vocab_size) + 31) // 32, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _bit_set(mask_u32, tid: int) -> bool:
    return bool((int(mask_u32[tid >> 5]) >> (tid & 31)) & 1)


def _count_blocked_leaks(mask_u32, blocked_mask_u32) -> int:
    overlap = mask_u32 & blocked_mask_u32
    return sum(int(w).bit_count() for w in overlap)


@pytest.mark.parametrize("ws_flex", [False, True])
@pytest.mark.parametrize("sync_ff", [False, True])
def test_canon_bpe_tier_a_wiring_grammar_per_doc_sync_and_engine_cpu(ws_flex: bool, sync_ff: bool) -> None:
    """Verify `fast-gemma4` wires Tier-A `CanonBPEGuardedMatcher` by default across `GrammarHelper`, `PerDocGrammarHelper`, `SyncMatcher`, and `FastGemma4Engine`."""
    from types import SimpleNamespace

    import numpy as np

    from fast_gemma4.engine import FastGemma4Engine

    tok = _SyntheticGemma4CanonTokenizer()
    ltok = tok.llguidance_tokenizer()
    prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    assert prof.dup_alias_count == len(tok.ascii_token_ids)
    assert prof.unused_count == len(tok.unused_token_ids) + 1  # 16 <unused*> + [multimodal]
    assert all(tid not in prof.static_blocked_ids for tid in tok.html_ocr_ids.values())

    std_schema = {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": ["alpha", "beta"]}, "html": {"type": "string"}},
        "required": ["kind", "html"],
        "additionalProperties": False,
    }
    narrow_schema = {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": ["beta"]}, "html": {"type": "string"}},
        "required": ["kind", "html"],
        "additionalProperties": False,
    }

    # 1. `fast_gemma4.GrammarHelper` enables Tier-A CanonBPE by default (`canon_bpe_tier_a=True`) and supports opt-out (`False`).
    gh_on = GrammarHelper(tok, std_schema, whitespace_flexible=ws_flex, max_whitespace_run=8 if ws_flex else None)
    gh_off = GrammarHelper(
        tok,
        std_schema,
        whitespace_flexible=ws_flex,
        max_whitespace_run=8 if ws_flex else None,
        canon_bpe_tier_a=False,
    )
    assert gh_on.canon_bpe_tier_a is True
    assert gh_off.canon_bpe_tier_a is False

    m_on = gh_on.new_matcher()
    m_off = gh_off.new_matcher()
    if ws_flex:
        assert isinstance(m_on, WhitespaceGuardedMatcher)
        assert isinstance(m_on._inner, CanonBPEGuardedMatcher)
        assert isinstance(m_on.canon_guard, CanonBPEStaticGuard)
        assert isinstance(m_off, WhitespaceGuardedMatcher)
        assert not isinstance(m_off._inner, CanonBPEGuardedMatcher)
    else:
        assert isinstance(m_on, CanonBPEGuardedMatcher)
        assert isinstance(m_on.canon_guard, CanonBPEStaticGuard)
        assert not isinstance(m_off, CanonBPEGuardedMatcher)

    # Advance both matchers into the free-form `"html":"` string slot where dead aliases & unused tokens would leak.
    prefix_to_html = tok.encode('{"kind":"beta","html":"')
    rem_on = prefix_to_html[len(gh_on.upfront_ff) :]
    rem_off = prefix_to_html[len(gh_off.upfront_ff) :]
    assert m_on.try_consume_tokens(rem_on) == len(rem_on)
    assert m_off.try_consume_tokens(rem_off) == len(rem_off)

    mask_on = _compute_mask_u32(m_on, ltok.vocab_size)
    mask_off = _compute_mask_u32(m_off, ltok.vocab_size)
    assert _count_blocked_leaks(mask_off, prof.static_blocked_mask) > 0
    assert _count_blocked_leaks(mask_on, prof.static_blocked_mask) == 0

    alias_a = tok.byte_fallback_ids[ord("A")]
    canon_a = tok.ascii_token_ids[ord("A")]
    unused0 = tok.unused_token_ids[0]
    assert _bit_set(mask_off, alias_a) is True
    assert _bit_set(mask_on, alias_a) is False
    assert _bit_set(mask_on, unused0) is False
    assert _bit_set(mask_on, tok.multimodal_token_id) is False
    assert _bit_set(mask_on, canon_a) is True
    assert m_on.validate_tokens([alias_a]) is False
    assert m_on.try_consume_tokens([alias_a]) == 0
    assert m_on.validate_tokens([unused0]) is False
    assert m_on.try_consume_tokens([unused0]) == 0

    # Greedy and sampled `pick_valid_token` refuse a dead alias even if it has the highest logit (+100)!
    adv_logits = np.full((ltok.vocab_size,), -10.0, dtype=np.float32)
    adv_logits[alias_a] = 100.0
    adv_logits[unused0] = 95.0
    adv_logits[canon_a] = 5.0
    picked_greedy, was_masked = gh_on.pick_valid_token(m_on, adv_logits, alias_a, temperature=0.0)
    assert picked_greedy == canon_a and was_masked is True
    picked_samp, _ = gh_on.pick_valid_token(
        m_on, adv_logits, alias_a, temperature=0.5, top_p=0.95, rng=np.random.default_rng(7)
    )
    assert picked_samp == canon_a

    # All 70 HTML/OCR layout tokens (168..237) remain allowed, validatable, and consumable.
    for html_tok, tid in tok.html_ocr_ids.items():
        assert 168 <= tid <= 237
        assert _bit_set(mask_on, tid) is True, f"HTML/OCR token {html_tok!r} (id={tid}) was blocked!"
        assert m_on.validate_tokens([tid]) is True
    core_seq = [tok.html_ocr_ids["<table>"], tok.html_ocr_ids["<tr>"], tok.html_ocr_ids["<td>"], tok.html_ocr_ids["</table>"]]
    assert m_on.try_consume_tokens(core_seq) == len(core_seq)
    m_on.rollback(len(core_seq))

    # 2. `PerDocGrammarHelper` & `SyncMatcher` inherit `canon_bpe_tier_a` cleanly for both named and standard docs.
    per_doc_on = PerDocGrammarHelper(
        gh_on,
        [0, 1],
        doc_schema_keys={0: "narrow"},
        schema_for_key=lambda _k: json.dumps(narrow_schema),
        sync_ff_with_std=sync_ff,
    )
    assert per_doc_on.canon_bpe_tier_a is True
    m_named = per_doc_on.new_matcher_for_doc(0)
    m_std = per_doc_on.new_matcher_for_doc(1)
    if sync_ff:
        assert isinstance(m_named, SyncMatcher)
    assert isinstance(m_named.canon_guard, CanonBPEStaticGuard)
    assert isinstance(m_std.canon_guard, CanonBPEStaticGuard)

    up_named = per_doc_on.upfront_ff_for_doc(0)
    rem_named = prefix_to_html[len(up_named) :]
    assert m_named.try_consume_tokens(rem_named) == len(rem_named)
    mask_named = _compute_mask_u32(m_named, ltok.vocab_size)
    assert _count_blocked_leaks(mask_named, prof.static_blocked_mask) == 0
    assert _bit_set(mask_named, alias_a) is False
    assert _bit_set(mask_named, tok.html_ocr_ids["<bbox>"]) is True
    assert m_named.validate_tokens([alias_a]) is False
    assert m_named.try_consume_tokens([alias_a]) == 0
    assert m_named.validate_tokens([tok.html_ocr_ids["<bbox>"]]) is True

    # `deep_copy()` preserves CanonBPE wrapper on both `PerDocGrammarHelper` and `SyncMatcher` matchers!
    m_named_clone = m_named.deep_copy()
    assert isinstance(m_named_clone.canon_guard, CanonBPEStaticGuard)
    assert _count_blocked_leaks(_compute_mask_u32(m_named_clone, ltok.vocab_size), prof.static_blocked_mask) == 0
    assert m_named_clone.validate_tokens([alias_a]) is False
    assert m_named_clone.try_consume_tokens([tok.html_ocr_ids["<table>"]]) == 1
    assert m_named_clone.try_consume_tokens(tok.encode('"}')) == 2
    assert m_named_clone.is_accepting() is True
    assert m_named.is_accepting() is False

    # Opt-out propagates cleanly through `PerDocGrammarHelper`.
    per_doc_off = PerDocGrammarHelper(
        gh_off,
        [0],
        doc_schema_keys={0: "narrow"},
        schema_for_key=lambda _k: json.dumps(narrow_schema),
        sync_ff_with_std=sync_ff,
    )
    assert per_doc_off.canon_bpe_tier_a is False
    m_named_off = per_doc_off.new_matcher_for_doc(0)
    assert getattr(m_named_off, "canon_guard", None) is None

    # 3. `FastGemma4Engine.get_grammar` defaults to `canon_bpe_tier_a=True`, separates cache entries, and respects opt-out.
    eng = object.__new__(FastGemma4Engine)
    eng.tokenizer = tok
    eng.model = SimpleNamespace(new_to_old=np.arange(ltok.vocab_size, dtype=np.int32))
    eng._grammar_cache = {}
    gh_eng_default = eng.get_grammar(std_schema, whitespace_flexible=ws_flex)
    gh_eng_off = eng.get_grammar(std_schema, whitespace_flexible=ws_flex, canon_bpe_tier_a=False)
    assert gh_eng_default.canon_bpe_tier_a is True
    assert gh_eng_off.canon_bpe_tier_a is False
    assert gh_eng_default is not gh_eng_off
    assert eng.get_grammar(std_schema, whitespace_flexible=ws_flex) is gh_eng_default
    assert eng.get_grammar(std_schema, whitespace_flexible=ws_flex, canon_bpe_tier_a=False) is gh_eng_off

    eng.canon_bpe_tier_a = False
    assert eng.get_grammar(std_schema, whitespace_flexible=ws_flex) is gh_eng_off
    assert eng.get_grammar(std_schema, whitespace_flexible=ws_flex, canon_bpe_tier_a=True) is gh_eng_default


def test_canon_bpe_tier_a_real_gemma4_tokenizer_blocks_6338_preserves_70_html_ocr_cpu() -> None:
    """Verify real cached Gemma-4 tokenizer masks all 6,338 dead/dup tokens and preserves 70/70 HTML/OCR IDs 168..237."""
    paths = resolve_paths()
    try:
        tok_json = paths.resolve_tokenizer_json(local_files_only=True)
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"Missing local Gemma-4 tokenizer.json: {exc}")
    if not Path(tok_json).exists():
        pytest.skip(f"Missing {tok_json}")

    tok = FastGemma4Tokenizer(tok_json)
    ltok = tok.llguidance_tokenizer()
    prof = get_canon_bpe_profile(ltok, include_other_valid=False)

    assert prof.vocab_size == 262144
    assert prof.cached_mask_bytes == 32768
    assert prof.dup_alias_count == 110
    assert prof.unused_count == 6228
    assert len(prof.static_blocked_ids) == 6338

    # All 70 HTML/OCR layout IDs (168..237) and all Gemma-4 stop tokens MUST remain preserved.
    assert [tid for tid in range(168, 238) if tid in prof.static_blocked_ids] == []
    assert [tid for tid in tok.stop_token_ids if tid in prof.static_blocked_ids] == []

    # Check zero dead/duplicate token leaks across multiple JSON schemas (string, nested object, array, HTML/OCR field).
    schemas = [
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False},
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "items"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {"kind": {"type": "string", "enum": ["invoice", "table"]}, "body": {"type": "string"}},
            "required": ["kind", "body"],
            "additionalProperties": False,
        },
    ]
    prefixes = ['{"text": "', '{"title": "', '{"kind": "table","body": "']
    for sch, pref in zip(schemas, prefixes):
        gh_on = GrammarHelper(tok, sch)
        gh_off = GrammarHelper(tok, sch, canon_bpe_tier_a=False)
        assert gh_on.canon_bpe_tier_a is True and gh_off.canon_bpe_tier_a is False
        m_on = gh_on.new_matcher()
        m_off = gh_off.new_matcher()
        assert isinstance(m_on, CanonBPEGuardedMatcher)
        assert not isinstance(m_off, CanonBPEGuardedMatcher)

        pref_ids = tok.encode(pref, add_special_tokens=False)
        rem_on = pref_ids[len(gh_on.upfront_ff) :]
        rem_off = pref_ids[len(gh_off.upfront_ff) :]
        assert m_on.try_consume_tokens(rem_on) == len(rem_on)
        assert m_off.try_consume_tokens(rem_off) == len(rem_off)

        mask_on = _compute_mask_u32(m_on, ltok.vocab_size)
        mask_off = _compute_mask_u32(m_off, ltok.vocab_size)
        assert _count_blocked_leaks(mask_off, prof.static_blocked_mask) > 6000
        assert _count_blocked_leaks(mask_on, prof.static_blocked_mask) == 0
        assert sum(1 for tid in range(168, 238) if _bit_set(mask_on, tid)) == 70

    # Verify PerDocGrammarHelper + SyncMatcher on real Gemma-4 tokenizer leaks 0 dead tokens and preserves all 70 HTML/OCR IDs.
    gh_std = GrammarHelper(tok, schemas[2])
    narrow_sch = {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": ["table"]}, "body": {"type": "string"}},
        "required": ["kind", "body"],
        "additionalProperties": False,
    }
    pd = PerDocGrammarHelper(
        gh_std,
        [0],
        doc_schema_keys={0: "table"},
        schema_for_key=lambda _k: json.dumps(narrow_sch),
        sync_ff_with_std=True,
    )
    m_sync = pd.new_matcher_for_doc(0)
    assert isinstance(m_sync, SyncMatcher)
    pref_ids = tok.encode('{"kind": "table","body": "', add_special_tokens=False)
    rem_sync = pref_ids[len(pd.upfront_ff_for_doc(0)) :]
    assert m_sync.try_consume_tokens(rem_sync) == len(rem_sync)
    mask_sync = _compute_mask_u32(m_sync, ltok.vocab_size)
    assert _count_blocked_leaks(mask_sync, prof.static_blocked_mask) == 0
    assert sum(1 for tid in range(168, 238) if _bit_set(mask_sync, tid)) == 70
    assert not hasattr(m_sync, "__dict__")
    assert not hasattr(m_sync.kind_m, "__dict__")
    # Repeated mask queries are deterministic and preserve exact bitmask state.
    import numpy as np

    mask_sync_repeat = _compute_mask_u32(m_sync, ltok.vocab_size)
    assert np.array_equal(mask_sync, mask_sync_repeat)
