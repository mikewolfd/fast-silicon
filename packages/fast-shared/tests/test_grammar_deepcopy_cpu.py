"""Pure-CPU unit tests for `deep_copy()` state isolation on `WhitespaceGuard`, `WhitespaceGuardedMatcher`, and `SyncMatcher`."""

from __future__ import annotations

import ctypes
import json
from typing import Sequence

import llguidance
import numpy as np
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_shared.grammar import (
    GrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    get_whitespace_profile,
)
from fast_shared.pld_drafter import filter_drafts_with_grammar


class _FakeLLTokenizer:
    """Minimal pure-CPU stand-in for `llguidance.LLTokenizer`."""

    def __init__(self, pieces: Sequence[bytes]) -> None:
        self._pieces = list(pieces)
        self.vocab_size = len(self._pieces)
        self.eos_token = 0

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return b"".join(self._pieces[int(i)] for i in ids)


class _FakeSubMatcher:
    """Deterministic matcher stub implementing `LLMatcher` + `deep_copy()`."""

    def __init__(
        self,
        *,
        reject_tokens: set[int] | None = None,
        ff_tokens: Sequence[int] = (),
        tokens: Sequence[int] = (),
    ) -> None:
        self.reject_tokens = set(reject_tokens or ())
        self._ff_tokens = [int(t) for t in ff_tokens]
        self.tokens = [int(t) for t in tokens]

    def deep_copy(self) -> _FakeSubMatcher:
        return _FakeSubMatcher(
            reject_tokens=set(self.reject_tokens),
            ff_tokens=list(self._ff_tokens),
            tokens=list(self.tokens),
        )

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        taken = 0
        for raw in tokens:
            tid = int(raw)
            if tid in self.reject_tokens:
                break
            self.tokens.append(tid)
            taken += 1
        return taken

    def consume_token(self, tok_id: int) -> bool:
        tid = int(tok_id)
        if tid in self.reject_tokens:
            return False
        self.tokens.append(tid)
        return True

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if any(t in self.reject_tokens for t in toks):
            return False
        self.tokens.extend(toks)
        return True

    def rollback(self, count: int) -> None:
        n = int(count)
        if n > 0:
            del self.tokens[-n:]

    def compute_ff_tokens(self) -> list[int]:
        return list(self._ff_tokens)

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        return all(int(t) not in self.reject_tokens for t in tokens)

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        n_words = int(nbytes) // 4
        if n_words > 0:
            c_arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            for i in range(n_words):
                c_arr[i] = 0xFFFFFFFF

    def is_stopped(self) -> bool:
        return False

    def is_accepting(self) -> bool:
        return False


class _ByteLevelTokenizerWrapper:
    """Self-contained byte-level BPE tokenizer with real `llguidance.LLTokenizer`."""

    def __init__(self) -> None:
        pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        raw = Tokenizer(BPE(vocab={piece: idx for idx, piece in enumerate(pieces)}, merges=[]))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in pieces[:3]])
        self._raw = raw
        self.eos_token_id = 1
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]


def _mask_allows_token(matcher: object, token_id: int, vocab_size: int) -> bool:
    n_words = (int(vocab_size) + 31) // 32
    buf = np.zeros(n_words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))  # type: ignore[attr-defined]
    return bool((int(buf[token_id >> 5]) >> (token_id & 31)) & 1)


def test_whitespace_guard_deep_copy_isolates_state_and_history_cpu() -> None:
    """Verify `WhitespaceGuard.deep_copy()` clones counters, string/escape flags, and `_history` cleanly."""
    pieces = [
        b"<eos>",   # 0
        b"{",       # 1
        b"}",       # 2
        b" ",       # 3 (lead=1)
        b"  ",      # 4 (lead=2)
        b'"',       # 5 (quote)
        b"\\",      # 6 (backslash)
        b"a",       # 7
    ]
    prof = WhitespaceProfile(_FakeLLTokenizer(pieces))
    guard = WhitespaceGuard(limit=4, profile=prof)
    guard.accept_many([1, 4, 3])  # '{', '  ', ' ' -> run=3, remaining=1
    assert (guard.in_string, guard.escaped, guard.run) == (False, False, 3)
    orig_hist = list(guard._history)

    cloned = guard.deep_copy()
    assert isinstance(cloned, WhitespaceGuard)
    assert cloned is not guard
    assert cloned.profile is guard.profile
    assert cloned.limit == guard.limit == 4
    assert (cloned.in_string, cloned.escaped, cloned.run) == (False, False, 3)
    assert cloned._history == orig_hist
    assert cloned._history is not guard._history

    # Hit whitespace cap on clone, enter string/escape, then reset: original must be completely untouched.
    cloned.accept(3)  # run=4 (at cap)
    assert cloned.would_exceed(3) is True
    assert guard.would_exceed(3) is False
    cloned.accept_many([5, 6])  # '"', '\\' -> in_string=True, escaped=True
    assert (cloned.in_string, cloned.escaped, cloned.run) == (True, True, 0)
    cloned.reset()
    assert (cloned.in_string, cloned.escaped, cloned.run) == (False, False, 0)
    assert cloned._history == []
    assert (guard.in_string, guard.escaped, guard.run) == (False, False, 3)
    assert guard._history == orig_hist

    # Clone mid-string + mid-escape: clone and original diverge across `"` vs `a"` cleanly.
    guard.accept_many([5, 6])  # enter string + trailing backslash
    assert (guard.in_string, guard.escaped, guard.run) == (True, True, 0)
    esc_clone = guard.deep_copy()
    assert (esc_clone.in_string, esc_clone.escaped, esc_clone.run) == (True, True, 0)
    esc_clone.accept(5)  # escaped quote -> stays inside string, escaped=False
    assert (esc_clone.in_string, esc_clone.escaped) == (True, False)
    assert (guard.in_string, guard.escaped) == (True, True)
    guard.accept_many([7, 5])  # 'a' clears escape, '"' closes string
    assert (guard.in_string, guard.escaped) == (False, False)
    assert (esc_clone.in_string, esc_clone.escaped) == (True, False)

    # Full 256-entry `_HISTORY_LIMIT` boundary: aging out clone history must not mutate original history.
    full_guard = WhitespaceGuard(limit=8, profile=prof)
    for i in range(WhitespaceGuard._HISTORY_LIMIT):
        full_guard.accept(3 if (i % 5 == 0) else 7)
    assert len(full_guard._history) == WhitespaceGuard._HISTORY_LIMIT
    full_hist_snap = list(full_guard._history)
    full_state_snap = (full_guard.in_string, full_guard.escaped, full_guard.run)

    full_clone = full_guard.deep_copy()
    assert full_clone._history == full_hist_snap
    assert full_clone._history is not full_guard._history
    for _ in range(25):
        full_clone.accept(3)
    assert len(full_clone._history) == WhitespaceGuard._HISTORY_LIMIT
    assert full_clone._history != full_hist_snap
    assert full_guard._history == full_hist_snap
    assert (full_guard.in_string, full_guard.escaped, full_guard.run) == full_state_snap


def test_whitespace_guarded_matcher_deep_copy_preserves_wrapper_and_cap_real_llguidance_cpu() -> None:
    """Verify `WhitespaceGuardedMatcher.deep_copy()` returns `WhitespaceGuardedMatcher` (not raw `LLMatcher`) with full isolation."""
    tok = _ByteLevelTokenizerWrapper()
    ltok = tok.llguidance_tokenizer()
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": False,
        }
    )
    gh = GrammarHelper(tok, schema, whitespace_flexible=True)
    prof = get_whitespace_profile(ltok)
    raw_inner = llguidance.LLMatcher(ltok, gh.gram)
    matcher = WhitespaceGuardedMatcher(raw_inner, WhitespaceGuard(limit=2, profile=prof))

    t_lbrace = tok.encode("{")[0]
    t_sp = tok.encode(" ")[0]
    assert matcher.try_consume_tokens([t_lbrace, t_sp]) == 2
    assert matcher.whitespace_guard.run == 1

    cloned = matcher.deep_copy()
    assert isinstance(cloned, WhitespaceGuardedMatcher)
    assert not isinstance(cloned, llguidance.LLMatcher)
    assert cloned is not matcher
    assert cloned._inner is not matcher._inner
    assert cloned.whitespace_guard is not matcher.whitespace_guard
    assert cloned.whitespace_guard._history is not matcher.whitespace_guard._history
    assert cloned.whitespace_guard.profile is matcher.whitespace_guard.profile
    assert cloned.whitespace_guard.run == 1

    # Advance clone to hit cap=2: clone must reject additional spaces in both validate_tokens and bitmask.
    assert cloned.consume_token(t_sp) is True
    assert cloned.whitespace_guard.run == 2
    assert cloned.validate_tokens([t_sp]) is False
    assert cloned.try_consume_tokens([t_sp]) == 0
    assert _mask_allows_token(cloned, t_sp, ltok.vocab_size) is False

    # Original must still allow one more space (`run=1 < limit=2`) in both validate_tokens and bitmask.
    assert matcher.whitespace_guard.run == 1
    assert matcher.validate_tokens([t_sp]) is True
    assert _mask_allows_token(matcher, t_sp, ltok.vocab_size) is True

    # Roll clone back PAST the copy point (2 steps -> back to right after `{`, run=0) without affecting original.
    cloned.rollback(2)
    assert cloned.whitespace_guard.run == 0
    assert cloned.validate_tokens([t_sp, t_sp]) is True
    assert cloned.validate_tokens([t_sp, t_sp, t_sp]) is False
    assert matcher.whitespace_guard.run == 1
    assert matcher.validate_tokens([t_sp, t_sp]) is False

    # Advance original through a full valid JSON completion while clone stays alive and independent.
    rest_orig = tok.encode('"a":"ok","b":1}')
    assert matcher.try_consume_tokens(rest_orig) == len(rest_orig)
    assert matcher.is_accepting() is True
    assert cloned.is_accepting() is False

    # Complete clone along a different valid whitespace + value path.
    rest_clone = tok.encode('  "a": "hi", "b": 2}')
    assert cloned.try_consume_tokens(rest_clone) == len(rest_clone)
    assert cloned.is_accepting() is True

    # `_inner=None` edge case clones cleanly without raising.
    empty_inner = WhitespaceGuardedMatcher(None, WhitespaceGuard(limit=3, profile=prof))
    empty_inner.whitespace_guard.accept(t_sp)
    empty_clone = empty_inner.deep_copy()
    assert isinstance(empty_clone, WhitespaceGuardedMatcher)
    assert empty_clone._inner is None
    assert empty_clone.whitespace_guard is not empty_inner.whitespace_guard
    assert empty_clone.whitespace_guard.run == 1


def test_whitespace_guarded_matcher_deep_copy_with_filter_drafts_with_grammar_cpu() -> None:
    """Verify `filter_drafts_with_grammar()` respects `WhitespaceGuard` cap via `deep_copy()` without mutating caller."""
    tok = _ByteLevelTokenizerWrapper()
    ltok = tok.llguidance_tokenizer()
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
    )
    gh = GrammarHelper(tok, schema, whitespace_flexible=True)
    prof = get_whitespace_profile(ltok)
    matcher = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh.gram), WhitespaceGuard(limit=2, profile=prof))

    t_lbrace = tok.encode("{")[0]
    t_sp = tok.encode(" ")[0]
    assert matcher.consume_token(t_lbrace) is True
    hist_before = list(matcher.whitespace_guard._history)

    safe = filter_drafts_with_grammar(
        [t_sp, t_sp, t_sp, t_sp],
        matcher,
        frozenset({tok.eos_token_id}),
        json_gram=gh,
        vocab_size=ltok.vocab_size,
        new_to_old=gh.new_to_old,
    )
    # Without `WhitespaceGuardedMatcher.deep_copy()`, `sim` stripped the guard and allowed all 4 spaces!
    assert safe == [t_sp, t_sp]
    assert matcher.whitespace_guard.run == 0
    assert matcher.whitespace_guard._history == hist_before


def test_sync_matcher_deep_copy_isolates_dual_matchers_sync_and_ff_real_llguidance_cpu() -> None:
    """Verify `SyncMatcher.deep_copy()` preserves `SyncMatcher`, nested `WhitespaceGuardedMatcher`s, and synced FF."""
    tok = _ByteLevelTokenizerWrapper()
    ltok = tok.llguidance_tokenizer()
    schema_std = json.dumps(
        {
            "type": "object",
            "properties": {"kind": {"enum": ["a", "b"]}, "v": {"enum": [1, 2]}},
            "required": ["kind", "v"],
            "additionalProperties": False,
        }
    )
    schema_narrow = json.dumps(
        {
            "type": "object",
            "properties": {"kind": {"const": "b"}, "v": {"enum": [2]}},
            "required": ["kind", "v"],
            "additionalProperties": False,
        }
    )
    gh_std = GrammarHelper(tok, schema_std, whitespace_flexible=False)
    gh_narrow = GrammarHelper(tok, schema_narrow, whitespace_flexible=False)
    prof = get_whitespace_profile(ltok)

    kind_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_narrow.gram), WhitespaceGuard(limit=4, profile=prof))
    std_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_std.gram), WhitespaceGuard(limit=4, profile=prof))
    sm = SyncMatcher(kind_m, std_m)
    assert gh_std.upfront_ff
    assert sm.consume_tokens(gh_std.upfront_ff) is True

    cloned = sm.deep_copy()
    assert isinstance(cloned, SyncMatcher)
    assert not isinstance(cloned, llguidance.LLMatcher)
    assert cloned is not sm
    assert isinstance(cloned.kind_m, WhitespaceGuardedMatcher)
    assert isinstance(cloned.std_m, WhitespaceGuardedMatcher)
    assert cloned.kind_m is not sm.kind_m
    assert cloned.std_m is not sm.std_m
    assert cloned.kind_m._inner is not sm.kind_m._inner
    assert cloned.std_m._inner is not sm.std_m._inner
    assert cloned.whitespace_guard is not sm.whitespace_guard
    assert cloned.std_m.whitespace_guard is not sm.std_m.whitespace_guard
    assert cloned._sync_history == sm._sync_history
    assert cloned._sync_history is not sm._sync_history
    assert cloned._synced is True

    # Synced FF must follow `std_m` (empty before `"a"` vs `"b"`), NOT `kind_m`'s longer narrow FF (`b","v":2}`).
    assert len(cloned.kind_m.compute_ff_tokens()) > 0
    assert cloned.compute_ff_tokens() == sm.compute_ff_tokens() == []

    # Advance clone all the way to accepting state; original must remain at upfront prefix.
    rest_narrow = tok.encode('b","v":2}')
    assert cloned.try_consume_tokens(rest_narrow) == len(rest_narrow)
    assert cloned.is_accepting() is True
    assert sm.is_accepting() is False
    assert sm.validate_tokens([tok.encode("b")[0]]) is True
    assert sm.validate_tokens([tok.encode("a")[0]]) is False

    # Roll clone back to upfront prefix and verify both matchers remain aligned and independent.
    cloned.rollback(len(rest_narrow))
    assert cloned._synced is True
    assert cloned.compute_ff_tokens() == []
    assert cloned.validate_tokens([tok.encode("b")[0]]) is True


def test_sync_matcher_deep_copy_with_filter_drafts_with_grammar_cpu() -> None:
    """Verify `filter_drafts_with_grammar()` keeps `SyncMatcher` synced FF semantics via `deep_copy()` without mutating caller."""
    tok = _ByteLevelTokenizerWrapper()
    ltok = tok.llguidance_tokenizer()
    schema_std = json.dumps(
        {
            "type": "object",
            "properties": {"kind": {"type": "string"}, "v": {"type": "integer"}},
            "required": ["kind", "v"],
            "additionalProperties": False,
        }
    )
    schema_narrow = json.dumps(
        {
            "type": "object",
            "properties": {"kind": {"const": "beta"}, "v": {"const": 2}},
            "required": ["kind", "v"],
            "additionalProperties": False,
        }
    )
    gh_std = GrammarHelper(tok, schema_std, whitespace_flexible=False)
    gh_narrow = GrammarHelper(tok, schema_narrow, whitespace_flexible=False)
    prof = get_whitespace_profile(ltok)

    kind_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_narrow.gram), WhitespaceGuard(limit=4, profile=prof))
    std_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_std.gram), WhitespaceGuard(limit=4, profile=prof))
    sm = SyncMatcher(kind_m, std_m)
    assert sm.consume_tokens(gh_std.upfront_ff) is True
    hist_before = list(sm._sync_history)

    # Under synced `SyncMatcher`, `std_m` has empty FF across "b", "e", "t" while `kind_m` still enforces "beta".
    # Without `SyncMatcher.deep_copy()`, `sim` degraded to raw `kind_m` whose non-empty FF aborted on token 0 (`[]`).
    bet_ids = tok.encode("bet")
    safe_bet = filter_drafts_with_grammar(
        bet_ids,
        sm,
        frozenset({tok.eos_token_id}),
        json_gram=gh_std,
        vocab_size=ltok.vocab_size,
        new_to_old=gh_std.new_to_old,
    )
    assert safe_bet == bet_ids

    # Narrow validity still applies on the cloned SyncMatcher: "bad" stops after "b" (rejecting "a").
    bad_ids = tok.encode("bad")
    safe_bad = filter_drafts_with_grammar(
        bad_ids,
        sm,
        frozenset({tok.eos_token_id}),
        json_gram=gh_std,
        vocab_size=ltok.vocab_size,
        new_to_old=gh_std.new_to_old,
    )
    assert safe_bad == bad_ids[:1]

    # Original SyncMatcher must remain completely unmutated.
    assert sm._synced is True
    assert sm._sync_history == hist_before
    assert sm.validate_tokens([bet_ids[0]]) is True


def test_sync_matcher_deep_copy_desync_rollback_and_none_matchers_cpu() -> None:
    """Verify `SyncMatcher.deep_copy()` isolates `_synced`/`_sync_history` across divergence, rollback, and `None` fields."""
    kind_m = _FakeSubMatcher(ff_tokens=[1, 2, 3])
    std_m = _FakeSubMatcher(reject_tokens={77}, ff_tokens=[1])
    sm = SyncMatcher(kind_m, std_m)
    assert sm.consume_tokens([10, 11]) is True
    assert sm._synced is True
    assert sm._sync_history == [(True, True), (True, True)]
    assert sm.compute_ff_tokens() == [1]

    # Case A: Diverge clone while original stays synced.
    c = sm.deep_copy()
    assert isinstance(c, SyncMatcher)
    assert c.consume_tokens([77, 12]) is True
    assert c._synced is False
    assert c.kind_m.tokens == [10, 11, 77, 12]
    assert c.std_m.tokens == [10, 11]
    assert c._sync_history == [(True, True), (True, True), (True, False), (False, False)]
    assert c.compute_ff_tokens() == [1, 2, 3]  # desynced -> kind_m FF

    # Original must remain completely unaffected.
    assert sm._synced is True
    assert sm.kind_m.tokens == [10, 11]
    assert sm.std_m.tokens == [10, 11]
    assert sm._sync_history == [(True, True), (True, True)]
    assert sm.compute_ff_tokens() == [1]

    # Case B: Clone an already-desynced SyncMatcher, then roll back the clone across the divergence boundary.
    c_desync = c.deep_copy()
    assert isinstance(c_desync, SyncMatcher)
    assert c_desync._synced is False
    assert c_desync._sync_history == c._sync_history
    assert c_desync._sync_history is not c._sync_history

    c_desync.rollback(2)
    assert c_desync._synced is True
    assert c_desync.kind_m.tokens == [10, 11]
    assert c_desync.std_m.tokens == [10, 11]
    assert c_desync.compute_ff_tokens() == [1]
    assert c_desync.consume_token(15) is True
    assert c_desync.kind_m.tokens == [10, 11, 15]
    assert c_desync.std_m.tokens == [10, 11, 15]

    # `c` stays desynced and untouched.
    assert c._synced is False
    assert c.kind_m.tokens == [10, 11, 77, 12]
    assert c.std_m.tokens == [10, 11]

    # Case C: Optional `std_m=None` or `kind_m=None` handled cleanly by `deep_copy()`.
    sm_no_std = SyncMatcher(_FakeSubMatcher(ff_tokens=[9]), None)
    assert sm_no_std._synced is False
    assert sm_no_std.consume_token(20) is True
    c_no_std = sm_no_std.deep_copy()
    assert isinstance(c_no_std, SyncMatcher)
    assert c_no_std.std_m is None
    assert c_no_std.kind_m is not sm_no_std.kind_m
    assert c_no_std._synced is False
    assert c_no_std._sync_history == [(False, False)]
    assert c_no_std._sync_history is not sm_no_std._sync_history
    assert c_no_std.consume_token(21) is True
    assert c_no_std.compute_ff_tokens() == [9]
    c_no_std.rollback(2)
    assert c_no_std.kind_m.tokens == []
    assert c_no_std._synced is False
    assert sm_no_std.kind_m.tokens == [20]
    assert sm_no_std._sync_history == [(False, False)]

    sm_no_kind = SyncMatcher(None, _FakeSubMatcher(tokens=[5]))
    c_no_kind = sm_no_kind.deep_copy()
    assert isinstance(c_no_kind, SyncMatcher)
    assert c_no_kind.kind_m is None
    assert c_no_kind.std_m is not sm_no_kind.std_m
    assert c_no_kind.std_m.tokens == [5]
    c_no_kind.std_m.consume_token(6)
    assert sm_no_kind.std_m.tokens == [5]


def test_repeated_deep_copy_consume_rollback_step_isolation_cpu() -> None:
    """Verify repeated nested `deep_copy() -> consume_token() -> rollback()` matches exact step-by-step isolation."""
    tok = _ByteLevelTokenizerWrapper()
    ltok = tok.llguidance_tokenizer()
    schema_std = json.dumps(
        {
            "type": "object",
            "properties": {"k": {"type": "string"}, "n": {"enum": [1, 2]}},
            "required": ["k", "n"],
            "additionalProperties": False,
        }
    )
    schema_narrow = json.dumps(
        {
            "type": "object",
            "properties": {"k": {"const": "x y"}, "n": {"enum": [2]}},
            "required": ["k", "n"],
            "additionalProperties": False,
        }
    )
    gh_std = GrammarHelper(tok, schema_std, whitespace_flexible=True)
    gh_narrow = GrammarHelper(tok, schema_narrow, whitespace_flexible=True)
    prof = get_whitespace_profile(ltok)

    # 1. Step-by-step chain on WhitespaceGuardedMatcher.
    ws_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_std.gram), WhitespaceGuard(limit=3, profile=prof))
    t_sp = tok.encode(" ")[0]
    seq_ws = tok.encode('{  "k": "a   b",  "n": 2}')

    for idx, tid in enumerate(seq_ws):
        g = ws_m.whitespace_guard
        snap = (g.in_string, g.escaped, g.run, list(g._history), ws_m.is_stopped(), ws_m.is_accepting())

        c1 = ws_m.deep_copy()
        assert isinstance(c1, WhitespaceGuardedMatcher)
        assert c1.consume_token(tid) is True

        # Nested clone probes extra whitespace (and possibly hits cap), then rolls back.
        c2 = c1.deep_copy()
        assert isinstance(c2, WhitespaceGuardedMatcher)
        extra_taken = c2.try_consume_tokens([t_sp, t_sp, t_sp, t_sp])
        if extra_taken > 0:
            c2.rollback(extra_taken)
        assert (c2.whitespace_guard.in_string, c2.whitespace_guard.escaped, c2.whitespace_guard.run) == (
            c1.whitespace_guard.in_string,
            c1.whitespace_guard.escaped,
            c1.whitespace_guard.run,
        )

        c1.rollback(1)
        assert (c1.whitespace_guard.in_string, c1.whitespace_guard.escaped, c1.whitespace_guard.run) == snap[:3]
        assert c1.whitespace_guard._history == snap[3]

        # Original matcher must remain completely unchanged before we advance it by `tid`.
        assert (g.in_string, g.escaped, g.run, list(g._history), ws_m.is_stopped(), ws_m.is_accepting()) == snap
        assert ws_m.consume_token(tid) is True, f"Failed consuming token #{idx}"

    assert ws_m.is_accepting() is True

    # 2. Step-by-step chain on SyncMatcher wrapping WhitespaceGuardedMatchers.
    kind_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_narrow.gram), WhitespaceGuard(limit=3, profile=prof))
    std_m = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_std.gram), WhitespaceGuard(limit=3, profile=prof))
    sm = SyncMatcher(kind_m, std_m)
    seq_sync = tok.encode('{ "k": "x y", "n": 2}')

    for idx, tid in enumerate(seq_sync):
        kg = sm.kind_m.whitespace_guard
        sg = sm.std_m.whitespace_guard
        snap_sm = (
            sm._synced,
            list(sm._sync_history),
            (kg.in_string, kg.escaped, kg.run, list(kg._history)),
            (sg.in_string, sg.escaped, sg.run, list(sg._history)),
            sm.compute_ff_tokens(),
        )

        sc1 = sm.deep_copy()
        assert isinstance(sc1, SyncMatcher)
        assert sc1.consume_token(tid) is True

        sc2 = sc1.deep_copy()
        assert isinstance(sc2, SyncMatcher)
        taken = sc2.try_consume_tokens([t_sp, t_sp, t_sp, t_sp])
        if taken > 0:
            sc2.rollback(taken)
        assert sc2._synced == sc1._synced
        assert sc2._sync_history == sc1._sync_history

        sc1.rollback(1)
        assert sc1._synced == snap_sm[0]
        assert sc1._sync_history == snap_sm[1]
        assert sc1.compute_ff_tokens() == snap_sm[4]

        # Original SyncMatcher must be 100% isolated from both nested clones.
        assert (
            sm._synced,
            list(sm._sync_history),
            (kg.in_string, kg.escaped, kg.run, list(kg._history)),
            (sg.in_string, sg.escaped, sg.run, list(sg._history)),
            sm.compute_ff_tokens(),
        ) == snap_sm
        assert sm.consume_token(tid) is True, f"Failed consuming sync token #{idx}"

    assert sm.is_accepting() is True
    assert sm._synced is True
