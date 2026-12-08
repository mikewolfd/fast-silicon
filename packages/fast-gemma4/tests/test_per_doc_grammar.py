"""`fast_gemma4.per_doc_grammar` (per-document JSON grammars in one rolling batch) tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from fast_gemma4.grammar import GrammarHelper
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
