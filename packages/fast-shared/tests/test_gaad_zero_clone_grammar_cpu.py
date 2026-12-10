"""Pure-CPU unit tests for Zero-Clone GaaD Speculative Grammar, Gemma-4 Tier-A CanonBPE hygiene, and SyncMatcher peek purity."""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

import llguidance
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_gemma4.per_doc_grammar import SyncMatcher as Gemma4SyncMatcher
from fast_shared.grammar import (
    CanonBPEGuard,
    CanonBPEGuardedMatcher,
    CanonBPEProfile,
    CanonBPEStaticGuard,
    GaaDZeroCloneVerifier,
    GrammarHelper,
    SyncMatcher as SharedSyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    ZeroCloneGaaDSpeculativeVerifier,
    _effective_rollback_cap,
    get_canon_bpe_profile,
    get_whitespace_profile,
    take_ff_prefix,
    validate_json_against_schema,
)
from fast_shared.pld_drafter import (
    PromptLookupDrafter,
    filter_drafts_with_grammar,
    plan_gaad_draft_window,
)


class _DeepCopySpyMatcher:
    """10-method matcher spy that counts `deep_copy()` invocations while forwarding all operations."""

    __slots__ = ("_inner", "deep_copy_calls")

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.deep_copy_calls = 0

    def validate_tokens(self, tokens: Sequence[int]) -> Any:
        return self._inner.validate_tokens(tokens)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        return int(self._inner.try_consume_tokens(tokens))

    def consume_token(self, tok_id: int) -> bool:
        return bool(self._inner.consume_token(tok_id))

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        return bool(self._inner.consume_tokens(tokens))

    def rollback(self, count: int) -> None:
        self._inner.rollback(count)

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> _DeepCopySpyMatcher:
        self.deep_copy_calls += 1
        return _DeepCopySpyMatcher(self._inner.deep_copy())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _MergedByteLevelTokenizer:
    """Self-contained byte-level BPE tokenizer with real merges (`Al`+`ice`->`Alice`, `{`+`\"`, `_from`, `a` runs)."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', "Ġ"),
            (",", "Ġ"),
            ("A", "l"),
            ("i", "c"),
            ("ic", "e"),
            ("Al", "ice"),
            ("e", "r"),
            ("er", "t"),
            ("Al", "ert"),
            ("i", "v"),
            ("iv", "e"),
            ("Al", "ive"),
            ("B", "o"),
            ("Bo", "b"),
            ("n", "a"),
            ("na", "m"),
            ("nam", "e"),
            ("f", "r"),
            ("fr", "o"),
            ("fro", "m"),
            ("_", "from"),
            ("a", "a"),
            ("aa", "aa"),
            ("aaaa", "aaaa"),
            ("Ġ", "Ġ"),
            ("ĠĠ", "Ġ"),
        ]
        for left, right in merges:
            merged = left + right
            if merged not in vocab:
                vocab[merged] = len(vocab)
        raw = Tokenizer(BPE(vocab=vocab, merges=merges))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        raw.decoder = decoders.ByteLevel()
        raw.add_special_tokens([AddedToken(piece, special=True) for piece in base_pieces[:3]])
        self._raw = raw
        self.eos_token_id = 1
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._ltok.decode_str(list(ids)))


class _Gemma4StyleTokenizer:
    """Self-contained ByteFallback BPE mirroring Gemma-4's `<0xNN>`, `<unusedN>`, `[multimodal]`, and HTML/OCR `168..237`."""

    HTML_OCR_CORE = (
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
        "<blockquote>",
        "<strong>",
        "<em>",
        "<code>",
        "<a>",
        "<html>",
        "<body>",
        "<img>",
        "<span>",
        "<bbox>",
        "<ul>",
        "<li>",
        "<div>",
        "<iframe>",
        "<footer>",
        "</a>",
        "</html>",
        "</body>",
        "</img>",
        "</span>",
        "</bbox>",
        "</ul>",
        "</li>",
        "</div>",
        "</iframe>",
        "</footer>",
    )

    def __init__(self) -> None:
        vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "[multimodal]": 5,
        }
        vocab["<reserved_special>"] = 4
        idx = 6
        self.unused_token_ids: list[int] = []
        for i in range(16):
            vocab[f"<unused{i}>"] = idx
            self.unused_token_ids.append(idx)
            idx += 1
        self.multimodal_token_id = 5
        # Printable ASCII single-character tokens (32..126 -> 95 tokens)
        self.ascii_token_ids: dict[int, int] = {}
        for b in range(32, 127):
            ch = chr(b)
            vocab[ch] = idx
            self.ascii_token_ids[b] = idx
            idx += 1
        # Pad remaining slots cleanly up to 168
        while idx < 168:
            vocab[f"pad_tok_{idx}"] = idx
            idx += 1
        # Exact 70 HTML/OCR layout tokens at IDs 168..237 (no BPE merges, mirroring Gemma-4 SentencePiece symbols)
        html_tokens = list(self.HTML_OCR_CORE)
        extra_i = 0
        while len(html_tokens) < 70:
            html_tokens.append(f"<layout{extra_i}>")
            extra_i += 1
        self.html_ocr_ids: dict[str, int] = {}
        for tok_str in html_tokens:
            vocab[tok_str] = idx
            self.html_ocr_ids[tok_str] = idx
            idx += 1
        assert idx == 238
        # Byte-fallback tokens `<0x00>..<0xFF>` at IDs 238..493 (95 printable ASCII bytes are duplicate aliases!)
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
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]


def _mask_u32(matcher: Any, vocab_size: int) -> np.ndarray:
    words = (int(vocab_size) + 31) // 32
    buf = np.zeros(words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _mask_bit(mask: np.ndarray, token_id: int) -> bool:
    return bool((int(mask[token_id >> 5]) >> (token_id & 31)) & 1)


def _reference_deepcopy_verify(
    matcher_dc: Any,
    draft_plan: Sequence[tuple[int, bool]],
    pick_token_fn: Callable[[int, Any, list[int]], int],
    *,
    emitted_history: Sequence[int],
    max_new_tokens: int,
    stop_token_ids: frozenset[int],
) -> tuple[list[int], list[int], int]:
    """Reference oracle using `matcher.deep_copy()` for bit-exact bisimulation testing."""
    if max_new_tokens <= 0 or matcher_dc.is_stopped():
        return [], [], 0
    spec = matcher_dc.deep_copy()
    draft_toks = [int(t) for t, _ in draft_plan]
    k_len = len(draft_toks)
    rem_cap = max(0, int(max_new_tokens))
    emitted: list[int] = []
    hist = [int(t) for t in emitted_history]
    next_pending: list[int] = []
    accepted_drafts = 0

    j = 0
    while j < k_len and len(emitted) < rem_cap:
        if spec.is_stopped():
            break
        ff_cur = take_ff_prefix(spec, stop_token_ids)
        if ff_cur:
            n_in = 0
            while (
                n_in < len(ff_cur)
                and (j + n_in) < k_len
                and draft_toks[j + n_in] == ff_cur[n_in]
                and (len(emitted) + n_in) < rem_cap
            ):
                n_in += 1
            if n_in > 0:
                spec.consume_tokens(ff_cur[:n_in])
                emitted.extend(ff_cur[:n_in])
                hist.extend(ff_cur[:n_in])
                accepted_drafts += n_in
            ff_rem = ff_cur[n_in : max(n_in, min(len(ff_cur), n_in + (rem_cap - len(emitted))))]
            if ff_rem:
                spec.consume_tokens(ff_rem)
                emitted.extend(ff_rem)
                hist.extend(ff_rem)
            if spec.is_stopped() or len(emitted) >= rem_cap:
                break
            if ff_rem:
                next_pending = list(ff_rem)
                break
            j += n_in
            continue

        target_tok = int(pick_token_fn(j, spec, hist))
        if target_tok in stop_token_ids:
            break
        spec.consume_token(target_tok)
        emitted.append(target_tok)
        hist.append(target_tok)
        if target_tok == draft_toks[j]:
            accepted_drafts += 1
            if spec.is_stopped() or len(emitted) >= rem_cap:
                break
            j += 1
            continue
        if spec.is_stopped() or len(emitted) >= rem_cap:
            break
        next_pending = [target_tok]
        ff_after = take_ff_prefix(spec, stop_token_ids)
        if ff_after and len(emitted) < rem_cap:
            used = ff_after[: rem_cap - len(emitted)]
            spec.consume_tokens(used)
            emitted.extend(used)
            hist.extend(used)
            next_pending.extend(used)
        if spec.is_stopped() or len(emitted) >= rem_cap:
            next_pending = []
        break
    else:
        if not spec.is_stopped() and len(emitted) < rem_cap:
            ff_end = take_ff_prefix(spec, stop_token_ids)
            if ff_end:
                used = ff_end[: rem_cap - len(emitted)]
                spec.consume_tokens(used)
                emitted.extend(used)
                hist.extend(used)
                if not (spec.is_stopped() or len(emitted) >= rem_cap):
                    next_pending = list(used)
            else:
                bonus_tok = int(pick_token_fn(k_len, spec, hist))
                if bonus_tok not in stop_token_ids:
                    spec.consume_token(bonus_tok)
                    emitted.append(bonus_tok)
                    hist.append(bonus_tok)
                    if not (spec.is_stopped() or len(emitted) >= rem_cap):
                        next_pending = [bonus_tok]
                        ff_bonus = take_ff_prefix(spec, stop_token_ids)
                        if ff_bonus and len(emitted) < rem_cap:
                            used = ff_bonus[: rem_cap - len(emitted)]
                            spec.consume_tokens(used)
                            emitted.extend(used)
                            hist.extend(used)
                            next_pending.extend(used)
                        if spec.is_stopped() or len(emitted) >= rem_cap:
                            next_pending = []

    if emitted:
        matcher_dc.consume_tokens(emitted)
    return emitted, next_pending, accepted_drafts


def test_zero_clone_gaad_bit_exact_parity_vs_deepcopy_json_and_tool_schemas_cpu() -> None:
    """Verify 100% bit-exact parity (`0` token/mask/state diffs, `0` invalid JSONs, `0` `deep_copy()` calls)."""
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    stop_ids = frozenset({tok.eos_token_id})
    assert GaaDZeroCloneVerifier is ZeroCloneGaaDSpeculativeVerifier
    verifier = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=ltok.vocab_size)

    schemas_and_targets: list[tuple[dict[str, Any], dict[str, Any], bool]] = [
        (
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": "integer", "minimum": 0},
                    "active": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["name", "count", "active", "tags"],
                "additionalProperties": False,
            },
            {"name": "Alice", "count": 42, "active": True, "tags": ["alpha", "beta"]},
            False,
        ),
        (
            {
                "type": "object",
                "properties": {
                    "tool_calls": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"enum": ["get_weather", "search_docs"]},
                                "arguments": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string"},
                                        "limit": {"type": "integer"},
                                    },
                                    "required": ["city", "limit"],
                                    "additionalProperties": False,
                                },
                            },
                            "required": ["name", "arguments"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["tool_calls"],
                "additionalProperties": False,
            },
            {
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"city": "Boston", "limit": 3}},
                    {"name": "search_docs", "arguments": {"city": "Seattle", "limit": 10}},
                ]
            },
            False,
        ),
        (
            {
                "type": "object",
                "properties": {
                    "user": {"type": "string"},
                    "role": {"enum": ["Alice", "Bob"]},
                },
                "required": ["user", "role"],
                "additionalProperties": False,
            },
            {"user": "Alert", "role": "Bob"},
            True,
        ),
    ]

    total_ff_accepted = 0
    for sch, target_obj, ws_flex in schemas_and_targets:
        gh = GrammarHelper(tok, sch, whitespace_flexible=ws_flex, separators=(",", ": "))
        gt_str = json.dumps(target_obj, separators=(",", ": "), ensure_ascii=False)
        gt_ids = tok.encode(gt_str)
        prompt_ids = tok.encode(f"Extract: {gt_str}")

        for wrapped in (False, True):
            raw_zc = llguidance.LLMatcher(ltok, gh.gram)
            raw_dc = llguidance.LLMatcher(ltok, gh.gram)
            if wrapped:
                m_zc_inner: Any = CanonBPEGuardedMatcher(
                    WhitespaceGuardedMatcher(raw_zc, WhitespaceGuard(limit=32, profile=ws_prof)),
                    CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                    enforce_dynamic=True,
                )
                m_dc: Any = CanonBPEGuardedMatcher(
                    WhitespaceGuardedMatcher(raw_dc, WhitespaceGuard(limit=32, profile=ws_prof)),
                    CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
                    enforce_dynamic=True,
                )
            else:
                m_zc_inner = raw_zc
                m_dc = raw_dc

            spy_zc = _DeepCopySpyMatcher(m_zc_inner)
            pld = PromptLookupDrafter(prompt_ids, max_k=6)

            ff0_zc = take_ff_prefix(spy_zc, stop_ids)
            ff0_dc = take_ff_prefix(m_dc, stop_ids)
            assert ff0_zc == ff0_dc
            if ff0_zc and gt_ids[: len(ff0_zc)] == ff0_zc:
                assert spy_zc.consume_tokens(ff0_zc) is True
                assert m_dc.consume_tokens(ff0_dc) is True
                out_zc = list(ff0_zc)
                out_dc = list(ff0_dc)
                pend_zc = list(ff0_zc)
                pend_dc = list(ff0_dc)
            else:
                out_zc, out_dc = [], []
                pend_zc, pend_dc = [prompt_ids[-1]], [prompt_ids[-1]]

            step_idx = 0
            while len(out_zc) < len(gt_ids) and not spy_zc.is_stopped():
                step_idx += 1
                raw_pld = pld.draft(out_zc, max_k=6) if len(out_zc) >= 2 else []
                if raw_pld:
                    # `filter_drafts_with_grammar` must be bit-exact vs deep_copy AND make 0 deep_copy() calls!
                    f_zc = filter_drafts_with_grammar(
                        raw_pld, spy_zc, stop_ids, json_gram=gh, vocab_size=ltok.vocab_size, new_to_old=gh.new_to_old
                    )
                    f_ver = verifier.filter_drafts_zero_clone(raw_pld, spy_zc, stop_on_ff=True)
                    assert f_zc == f_ver
                    assert spy_zc.deep_copy_calls == 0

                pld_before = pld.snapshot_state()

                def _propose(ctx: Sequence[int], rem_k: int) -> list[int]:
                    cand = pld.draft(ctx, max_k=rem_k) if len(ctx) >= 2 else []
                    if not cand and len(ctx) < len(gt_ids):
                        pos = len(ctx)
                        # Inject occasional intentional mismatch to exercise mismatch + rollback + FF tail paths!
                        if (step_idx % 3) == 0 and (pos + 1) < len(gt_ids):
                            cand = [gt_ids[pos + 1]]
                        else:
                            cand = [gt_ids[pos]]
                    return cand

                plan = plan_gaad_draft_window(
                    spy_zc,
                    out_zc,
                    _propose,
                    pld_drafter=pld,
                    stop_token_ids=stop_ids,
                    json_gram=gh,
                    vocab_size=ltok.vocab_size,
                    new_to_old=gh.new_to_old,
                    max_model_tokens=4,
                    max_total_tokens=12,
                )
                # Speculative planning must leave PLD state and matcher bitmask completely unchanged!
                assert pld.snapshot_state() == pld_before
                assert np.array_equal(_mask_u32(spy_zc, ltok.vocab_size), _mask_u32(m_dc, ltok.vocab_size))
                assert spy_zc.deep_copy_calls == 0

                def _oracle_pick(_slot_j: int, _cur_m: Any, hist: list[int]) -> int:
                    pos_now = len(hist)
                    if pos_now >= len(gt_ids):
                        return tok.eos_token_id
                    return int(gt_ids[pos_now])

                res_zc = verifier.verify_plan_in_place(
                    spy_zc,
                    pend_zc,
                    plan,
                    _oracle_pick,
                    emitted_history=out_zc,
                    max_new_tokens=len(gt_ids) - len(out_zc),
                )
                em_dc, np_dc, acc_dc = _reference_deepcopy_verify(
                    m_dc,
                    plan,
                    _oracle_pick,
                    emitted_history=out_dc,
                    max_new_tokens=len(gt_ids) - len(out_dc),
                    stop_token_ids=stop_ids,
                )

                assert res_zc["emitted"] == em_dc
                assert res_zc["next_pending"] == np_dc
                assert res_zc["accepted_drafts"] == acc_dc
                assert spy_zc.is_stopped() == m_dc.is_stopped()
                assert spy_zc.is_accepting() == m_dc.is_accepting()
                assert res_zc["kv_keep_inputs"] == len(pend_zc) + acc_dc
                assert res_zc["kv_rewound_cols"] == len(plan) - acc_dc
                assert spy_zc.deep_copy_calls == 0

                total_ff_accepted += res_zc["ff_accepted_in_window"]
                out_zc.extend(res_zc["emitted"])
                out_dc.extend(em_dc)
                pend_zc = res_zc["next_pending"]
                pend_dc = np_dc

            assert out_zc == gt_ids
            assert out_dc == gt_ids
            assert spy_zc.deep_copy_calls == 0
            parsed = json.loads(tok.decode(out_zc))
            validate_json_against_schema(parsed, sch)
            assert parsed == target_obj

    assert total_ff_accepted > 0


def test_filter_drafts_splice_ff_eliminates_ff_breaks_with_zero_clones_cpu() -> None:
    """Verify `filter_drafts_with_grammar(..., splice_ff=True)` splices FF tokens without `ff_breaks` or `deep_copy()`."""
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    sch = {
        "type": "object",
        "properties": {"first": {"enum": ["Alice"]}, "second": {"enum": ["Bob"]}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, sch, whitespace_flexible=False, separators=(",", ": "))
    stop_ids = frozenset({tok.eos_token_id})

    # Start from initial state before `upfront_ff` (`{"first": "Alice","second": "Bob"}` is fully forced!).
    m_fresh = _DeepCopySpyMatcher(llguidance.LLMatcher(ltok, gh.gram))
    mask_before = _mask_u32(m_fresh, ltok.vocab_size)
    full_ids = tok.encode('{"first": "Alice","second": "Bob"}')

    # Legacy default (`splice_ff=False`) aborts on FF boundary (`ff_breaks`), with 0 deep_copy() calls!
    spliced_off = filter_drafts_with_grammar(full_ids, m_fresh, stop_ids, vocab_size=ltok.vocab_size)
    assert len(spliced_off) == 0
    assert m_fresh.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_fresh, ltok.vocab_size), mask_before)

    # Now use a schema with two free fields separated by a deterministic key FF (`", "second": "`).
    sch_mid = {
        "type": "object",
        "properties": {"first": {"enum": ["Alice", "Bob"]}, "second": {"enum": ["Alice", "Bob"]}},
        "required": ["first", "second"],
        "additionalProperties": False,
    }
    gh_mid = GrammarHelper(tok, sch_mid, whitespace_flexible=False, separators=(",", ": "))
    m_mid = _DeepCopySpyMatcher(gh_mid.new_matcher())
    mask_mid_before = _mask_u32(m_mid, ltok.vocab_size)

    t_alice = tok.encode("Alice")[0]
    t_bob = tok.encode("Bob")[0]
    # Value-only drafts `[Alice, Bob]`: default mode aborts at FF after `Alice`, returning `[]`!
    assert filter_drafts_with_grammar([t_alice, t_bob], m_mid, stop_ids, vocab_size=ltok.vocab_size) == []
    assert m_mid.deep_copy_calls == 0

    # `splice_ff=True` splices the intermediate FF (`","second": "`) AND trailing `"}` seamlessly!
    spliced_vals = filter_drafts_with_grammar(
        [t_alice, t_bob],
        m_mid,
        stop_ids,
        vocab_size=ltok.vocab_size,
        splice_ff=True,
    )
    assert tok.decode(spliced_vals) == 'Alice","second": "Bob"}'
    assert m_mid.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_mid, ltok.vocab_size), mask_mid_before)

    # When drafts ALREADY contain the FF tokens (PLD match), `splice_ff=True` must NOT duplicate FF tokens!
    full_tail = tok.encode('Alice","second": "Bob"}')
    spliced_full = filter_drafts_with_grammar(
        full_tail,
        m_mid,
        stop_ids,
        vocab_size=ltok.vocab_size,
        splice_ff=True,
    )
    assert spliced_full == full_tail
    assert m_mid.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(m_mid, ltok.vocab_size), mask_mid_before)


@pytest.mark.parametrize("sync_cls", [SharedSyncMatcher, Gemma4SyncMatcher])
def test_sync_matcher_compute_ff_tokens_peek_purity_axiom_a1_cpu(sync_cls: type) -> None:
    """Regression test proving BOTH `fast_shared` and `fast_gemma4.per_doc_grammar` `SyncMatcher` satisfy Peek Purity Axiom A1."""
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()

    # Schema 1 (narrow) vs Schema 2 (std): share prefix `{"`, then diverge on key (`alpha_key` vs `beta_key`).
    narrow_gram = llguidance.JsonCompiler(separators=(",", ": "), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"alpha_key": {"type": "string"}},
                "required": ["alpha_key"],
                "additionalProperties": False,
            }
        )
    )
    wide_gram = llguidance.JsonCompiler(separators=(",", ": "), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"beta_key": {"type": "string"}},
                "required": ["beta_key"],
                "additionalProperties": False,
            }
        )
    )
    sm = sync_cls(llguidance.LLMatcher(ltok, narrow_gram), llguidance.LLMatcher(ltok, wide_gram))
    assert sm._synced is True
    hist_before = list(sm._sync_history)

    # Divergent `compute_ff_tokens()` peek MUST NOT mutate `_synced` (`per_doc_grammar.py:99` bug fix!).
    k_ff = list(sm.kind_m.compute_ff_tokens())
    s_ff = list(sm.std_m.compute_ff_tokens())
    assert k_ff != s_ff and k_ff[: len(s_ff)] != s_ff
    peek_ff = sm.compute_ff_tokens()
    assert peek_ff == k_ff
    assert sm._synced is True
    assert sm._sync_history == hist_before

    # Speculative consumption + divergent peek + rollback must restore exact synced state identically to deep_copy!
    std_enum_gram = llguidance.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"k": {"enum": ["a", "b"]}, "v": {"type": "integer"}},
                "required": ["k", "v"],
                "additionalProperties": False,
            }
        )
    )
    narrow_enum_gram = llguidance.JsonCompiler(separators=(",", ":"), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"k": {"const": "b"}, "v": {"const": 7}},
                "required": ["k", "v"],
                "additionalProperties": False,
            }
        )
    )
    sm2 = sync_cls(llguidance.LLMatcher(ltok, narrow_enum_gram), llguidance.LLMatcher(ltok, std_enum_gram))
    upfront = list(llguidance.LLMatcher(ltok, std_enum_gram).compute_ff_tokens())
    assert sm2.consume_tokens(upfront) is True
    sm2_ref = sm2.deep_copy()
    assert sm2.compute_ff_tokens() == []  # synced with std (`"a"` vs `"b"` -> empty std FF)

    # Consume `"b"`, peek FF (narrow has `","v":7}` vs std `","v":` -> std prefix matches),
    # then consume through `7` (still synced), then rollback all speculative tokens!
    spec_toks = tok.encode('b","v":7}')
    n_taken = sm2.try_consume_tokens(spec_toks)
    assert n_taken == len(spec_toks)
    _ = sm2.compute_ff_tokens()
    sm2.rollback(n_taken)

    assert sm2._synced is True
    assert sm2._synced == sm2_ref._synced
    assert sm2._sync_history == sm2_ref._sync_history
    assert sm2.compute_ff_tokens() == sm2_ref.compute_ff_tokens() == []
    assert np.array_equal(_mask_u32(sm2, ltok.vocab_size), _mask_u32(sm2_ref, ltok.vocab_size))

    # Multi-token `validate_tokens([good, bad])` returns `False` consistently (not `bool(1) == True`)!
    t_b = tok.encode("b")[0]
    t_bad = tok.encode("z")[0]
    assert sm2.validate_tokens([t_b]) is True
    assert sm2.validate_tokens([t_b, t_bad]) is False


def test_canon_bpe_tier_a_gemma4_blocks_dead_aliases_and_preserves_html_ocr_168_237_cpu() -> None:
    """Verify Gemma-4 Tier-A static guard blocks `<0xNN>` aliases & `<unused*>` while preserving all 70 HTML/OCR tokens `168..237`."""
    tok = _Gemma4StyleTokenizer()
    ltok = tok.llguidance_tokenizer()
    prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    assert prof is get_canon_bpe_profile(ltok, include_other_valid=False)  # cached
    assert prof.dup_alias_count == len(tok.ascii_token_ids)
    assert prof.unused_count == len(tok.unused_token_ids) + 1  # 16 <unused*> + [multimodal]
    assert prof.other_valid_noncanon_count >= 70
    assert prof.cached_mask_bytes == prof.words * 4

    # Every `<0xNN>` printable ASCII alias and every `<unusedN>` + `[multimodal]` MUST be blocked!
    for b in tok.ascii_token_ids:
        alias_id = tok.byte_fallback_ids[b]
        canon_id = tok.ascii_token_ids[b]
        assert alias_id in prof.dup_alias_ids
        assert alias_id in prof.static_blocked_ids
        assert canon_id not in prof.static_blocked_ids
    for uid in tok.unused_token_ids:
        assert uid in prof.unused_ids and uid in prof.static_blocked_ids
    assert tok.multimodal_token_id in prof.unused_ids and tok.multimodal_token_id in prof.static_blocked_ids

    # ALL 70 SentencePiece HTML/OCR layout tokens (`IDs 168..237`: `<table>`, `</table>`, `<bbox>`, `</bbox>`, etc.) MUST be preserved!
    for html_tok, tid in tok.html_ocr_ids.items():
        assert 168 <= tid <= 237
        assert tid not in prof.static_blocked_ids, f"HTML/OCR token {html_tok!r} (id={tid}) was wrongly blocked!"
        assert tid in prof.other_valid_noncanon_ids
    for core_tag in ("<table>", "</table>", "<tr>", "<td>", "<bbox>", "</bbox>"):
        assert tok.html_ocr_ids[core_tag] not in prof.static_blocked_ids

    # Verify opt-in `GrammarHelper(..., canon_bpe_tier_a=True)` vs zero-overhead default (`False`)!
    sch = {
        "type": "object",
        "properties": {"html": {"type": "string"}},
        "required": ["html"],
        "additionalProperties": False,
    }
    gh_default = GrammarHelper(tok, sch, whitespace_flexible=False)
    assert not isinstance(gh_default.new_matcher(), CanonBPEGuardedMatcher)

    gh_tier_a = GrammarHelper(tok, sch, whitespace_flexible=False, canon_bpe_tier_a=True)
    m = gh_tier_a.new_matcher()
    assert isinstance(m, CanonBPEGuardedMatcher)
    assert isinstance(m.canon_guard, CanonBPEStaticGuard)
    assert not hasattr(m, "__dict__")  # strict __slots__ protocol!

    # Bitmask clears `<0x41>` ('A' alias) & `<unused0>` & `[multimodal]`, while preserving `'A'`, `<table>`, `<bbox>`, `</bbox>`!
    mask = _mask_u32(m, ltok.vocab_size)
    assert _mask_bit(mask, tok.byte_fallback_ids[ord("A")]) is False
    assert _mask_bit(mask, tok.unused_token_ids[0]) is False
    assert _mask_bit(mask, tok.multimodal_token_id) is False
    assert _mask_bit(mask, tok.ascii_token_ids[ord("A")]) is True
    for core_tag in ("<table>", "</table>", "<bbox>", "</bbox>"):
        tid = tok.html_ocr_ids[core_tag]
        assert _mask_bit(mask, tid) is True
        assert m.validate_tokens([tid]) is True
        assert m.try_consume_tokens([tid]) == 1
        m.rollback(1)

    # Blocked alias rejected by validate/try_consume, yet fail-open `restrict_mask_u32` + `consume_token` stay consistent (Attack A)!
    alias_a = tok.byte_fallback_ids[ord("A")]
    assert m.validate_tokens([alias_a]) is False
    assert m.try_consume_tokens([alias_a]) == 0
    solo_mask = np.zeros(prof.words, dtype=np.uint32)
    solo_mask[alias_a >> 5] = np.uint32(1) << np.uint32(alias_a & 31)
    assert m.canon_guard.restrict_mask_u32(solo_mask) is False  # fail-open!
    assert _mask_bit(solo_mask, alias_a) is True
    assert m.consume_token(alias_a) is True  # fail-open commit succeeds without crashing!
    m.rollback(1)

    # Passing `enforce_dynamic=True` with static-only guard raises TypeError cleanly!
    with pytest.raises(TypeError, match="CanonBPEGuard"):
        CanonBPEGuardedMatcher(llguidance.LLMatcher(ltok, gh_default.gram), CanonBPEStaticGuard(prof), enforce_dynamic=True)


def test_canon_bpe_tier_b_referee_attacks_c_d2_f_g_and_b2_cpu() -> None:
    """Verify all Blind Referee adversarial controls: Attacks B2, C, C2, D2, F, G, and infinite-ripple termination."""
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    stop_ids = frozenset({tok.eos_token_id})
    verifier = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=ltok.vocab_size)

    t_al = tok.encode("Al")[0]
    t_ice = tok.encode("ice")[0]
    t_alice = tok.encode("Alice")[0]
    t_alert = tok.encode("Alert")[0]
    t_ert = tok.encode("ert")[0]
    assert len(tok.encode("Alice")) == 1 and len(tok.encode("Al")) == 1 and len(tok.encode("ice")) == 1

    # Attack B2: Lark grammar forcing '{   ' (3 spaces > limit=2) under WhitespaceGuardedMatcher(limit=2) MUST NOT crash!
    lark_ws3 = llguidance.LarkCompiler().compile('start: "{" "   " /[0-9]+/ "}"')
    m_b2_zc = _DeepCopySpyMatcher(
        WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof))
    )
    m_b2_dc = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, lark_ws3), WhitespaceGuard(limit=2, profile=ws_prof))
    ff_b2 = take_ff_prefix(m_b2_zc, stop_ids)
    plan_b2 = [(t, True) for t in ff_b2]
    t_7 = tok.encode("7")[0]
    res_b2 = verifier.verify_plan_in_place(
        m_b2_zc, [tok.encode("{")[0]], plan_b2, lambda _j, _cm, _h: t_7, emitted_history=[], max_new_tokens=8
    )
    em_b2_dc, _, _ = _reference_deepcopy_verify(
        m_b2_dc, plan_b2, lambda _j, _cm, _h: t_7, emitted_history=[], max_new_tokens=8, stop_token_ids=stop_ids
    )
    assert res_b2["emitted"] == em_b2_dc
    assert m_b2_zc.deep_copy_calls == 0

    # Attack C: enum: ["Alice", "Bob"] under CanonBPE(enforce_dynamic=True) -> 'Al' triggers FF `ice"}` without deadlock!
    enum_gram = llguidance.JsonCompiler(separators=(",", ": "), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"name": {"enum": ["Alice", "Bob"]}},
                "required": ["name"],
                "additionalProperties": False,
            }
        )
    )
    m_c_zc = _DeepCopySpyMatcher(
        CanonBPEGuardedMatcher(
            llguidance.LLMatcher(ltok, enum_gram),
            CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
            enforce_dynamic=True,
        )
    )
    m_c_dc = CanonBPEGuardedMatcher(
        llguidance.LLMatcher(ltok, enum_gram),
        CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
        enforce_dynamic=True,
    )
    ff_c0 = take_ff_prefix(m_c_zc, stop_ids)
    assert m_c_zc.consume_tokens(ff_c0) and m_c_dc.consume_tokens(ff_c0)
    # Verify non-canonical split `Al` + `ice` IS rejected by `validate_tokens`/`try_consume_tokens`, then rolled back!
    assert m_c_zc.try_consume_tokens([t_al]) == 1
    assert m_c_zc.validate_tokens([t_ice]) is False
    assert m_c_zc.try_consume_tokens([t_ice]) == 0
    m_c_zc.rollback(1)
    # Now verify `verify_plan_in_place` commits `'Al'` + forced FF `'ice"}'` cleanly with 100% parity!
    res_c = verifier.verify_plan_in_place(
        m_c_zc, ff_c0[-1:], [(t_alice, False)], lambda _j, _cm, _h: t_al, emitted_history=ff_c0, max_new_tokens=16
    )
    em_c_dc, _, _ = _reference_deepcopy_verify(
        m_c_dc, [(t_alice, False)], lambda _j, _cm, _h: t_al, emitted_history=ff_c0, max_new_tokens=16, stop_token_ids=stop_ids
    )
    assert res_c["emitted"] == em_c_dc
    assert m_c_zc.is_accepting() and m_c_dc.is_accepting()
    assert m_c_zc.deep_copy_calls == 0

    # Attack C2: enum: ["Alert", "Alive", "Bob"] (no FF after 'Al' -> next step picks 'ert' via fail-open commit)
    enum_c2 = llguidance.JsonCompiler(separators=(",", ": "), whitespace_flexible=False).compile(
        json.dumps(
            {
                "type": "object",
                "properties": {"name": {"enum": ["Alert", "Alive", "Bob"]}},
                "required": ["name"],
                "additionalProperties": False,
            }
        )
    )
    m_c2 = CanonBPEGuardedMatcher(
        llguidance.LLMatcher(ltok, enum_c2),
        CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
        enforce_dynamic=True,
    )
    ff_c2 = take_ff_prefix(m_c2, stop_ids)
    assert m_c2.consume_tokens(ff_c2)
    r1 = verifier.verify_plan_in_place(
        m_c2, ff_c2[-1:], [(t_alert, False)], lambda _j, _cm, _h: t_al, emitted_history=ff_c2, max_new_tokens=16
    )
    assert r1["emitted"] == [t_al] and not r1["stopped"]
    r2 = verifier.verify_plan_in_place(
        m_c2, r1["next_pending"], [], lambda _j, _cm, _h: t_ert, emitted_history=ff_c2 + r1["emitted"], max_new_tokens=16
    )
    assert tok.decode(r1["emitted"] + r2["emitted"]) == 'Alert"}'
    assert m_c2.is_accepting()

    # Attack D2: Canonical UTF-8 emojis & em-dash after left-edge `_from` truncation ripple -> 0 false rejections!
    emoji_strings = [
        '{"arguments": {"_from11111🇺🇸": 1}}',
        '{"arguments": {"_from11111111🔥": 1}}',
        '{"arguments": {"_from111111111—": 1}}',
        '{"arguments": {"_from1111111111🎉": 1}}',
    ]
    for es in emoji_strings:
        e_toks = tok.encode(es)
        g_e = CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id)
        for tid in e_toks:
            assert g_e.is_canonical_next(tid) is True, f"False reject on {es!r} tid={tid}"
            g_e.accept(tid)

    # Attack F: Axiom A3 rollback at full `L_spec == 256 == _HISTORY_LIMIT` preserves full lookbehind (`max_window_tokens=12`)!
    g_f = CanonBPEGuard(canon_prof, max_window_tokens=12, eos_token_id=tok.eos_token_id)
    pad_t = tok.encode("x")[0]
    g_f.accept_many([pad_t] * 255 + [t_al])
    assert g_f.is_canonical_next(t_ice) is False
    for _ in range(2):
        g_f.accept_many([pad_t] * 256)
        g_f.rollback(256)
        assert len(g_f._tokens) >= 12
        assert g_f.is_canonical_next(t_ice) is False

    # Attack G: Consistent multi-token `validate_tokens([good, bad])` across ALL 6 wrapper stacks!
    t_open = tok.encode('{"')[0]
    stacks: list[Any] = [
        WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, enum_gram), WhitespaceGuard(limit=8, profile=ws_prof)),
        SharedSyncMatcher(llguidance.LLMatcher(ltok, enum_gram), llguidance.LLMatcher(ltok, enum_gram)),
        Gemma4SyncMatcher(llguidance.LLMatcher(ltok, enum_gram), llguidance.LLMatcher(ltok, enum_gram)),
        CanonBPEGuardedMatcher(llguidance.LLMatcher(ltok, enum_gram), CanonBPEStaticGuard(canon_prof)),
        CanonBPEGuardedMatcher(
            WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, enum_gram), WhitespaceGuard(limit=8, profile=ws_prof)),
            CanonBPEGuard(canon_prof, eos_token_id=tok.eos_token_id),
            enforce_dynamic=True,
        ),
        WhitespaceGuardedMatcher(
            CanonBPEGuardedMatcher(llguidance.LLMatcher(ltok, enum_gram), CanonBPEStaticGuard(canon_prof)),
            WhitespaceGuard(limit=8, profile=ws_prof),
        ),
    ]
    for m_stack in stacks:
        assert m_stack.validate_tokens([t_open]) is True
        assert m_stack.validate_tokens([t_open, t_al]) is False

    # Infinite-ripple string `"a"*512` terminates cleanly and accepts all canonical tokens!
    g_inf = CanonBPEGuard(canon_prof, max_window_tokens=12, max_window_bytes=128, eos_token_id=tok.eos_token_id)
    for tid in tok.encode('{"a": "' + ("a" * 512) + '"}'):
        assert g_inf.is_canonical_next(tid) is True
        g_inf.accept(tid)


def test_negative_controls_poison_stopped_hbuf_exception_and_b16_zero_clone_cpu() -> None:
    """Negative controls: invalid draft rollback, `is_stopped()` boundary, `H_buf` rollback cap, single-pass WS, and `B=16` loop."""
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    canon_prof = get_canon_bpe_profile(ltok, include_other_valid=False)
    stop_ids = frozenset({tok.eos_token_id})
    verifier = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=ltok.vocab_size)

    sch = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    gh_strict = GrammarHelper(tok, sch, whitespace_flexible=False, separators=(",", ": "))
    gh_flex = GrammarHelper(tok, sch, whitespace_flexible=True, separators=(",", ": "))

    # 1. Invalid draft token rollback: raw `consume_token(bad)` poisons, whereas zero-clone stays 100% clean!
    bad_tok = tok.encode("z")[0]
    m_poison = gh_strict.new_matcher()
    assert m_poison.consume_token(bad_tok) is False
    assert m_poison.is_stopped() is True and bool(m_poison.get_error())

    m_clean = _DeepCopySpyMatcher(gh_strict.new_matcher())
    mask_before = _mask_u32(m_clean, ltok.vocab_size)
    assert filter_drafts_with_grammar([bad_tok, bad_tok], m_clean, stop_ids, vocab_size=ltok.vocab_size) == []
    assert (
        verifier.build_gaad_draft_plan(
            m_clean, [0, 1], lambda _ctx, _k: [bad_tok, bad_tok], max_model_tokens=4, max_total_tokens=8
        )
        == []
    )
    assert not m_clean.is_stopped()
    assert not m_clean.get_error()
    assert np.array_equal(_mask_u32(m_clean, ltok.vocab_size), mask_before)
    assert m_clean.deep_copy_calls == 0

    # 2. `is_stopped()` boundary, `rem_cap == 0`, `pending == []`, embedded stop token in FF, & mid-verify exception rollback!
    m_edge = _DeepCopySpyMatcher(gh_strict.new_matcher())
    t_q = tok.encode('"')[0]
    r_zero = verifier.verify_plan_in_place(m_edge, [t_q], [], lambda _j, _cm, _h: t_q, emitted_history=[], max_new_tokens=0)
    assert r_zero["stopped"] is True and r_zero["emitted"] == [] and r_zero["kv_keep_inputs"] == 1
    with pytest.raises(ValueError, match="pending_tokens"):
        verifier.verify_plan_in_place(m_edge, [], [], lambda _j, _cm, _h: t_q, emitted_history=[], max_new_tokens=4)

    # Mid-verify exception must atomically roll back `matcher` to pre-call bitmask!
    mask_pre_exc = _mask_u32(m_edge, ltok.vocab_size)
    t_alice = tok.encode("Alice")[0]
    with pytest.raises(RuntimeError, match="injected"):
        def _boom(slot_j: int, _cm: Any, _h: list[int]) -> int:
            if slot_j == 0:
                return t_q
            raise RuntimeError("injected verify failure")

        verifier.verify_plan_in_place(
            m_edge, [t_q], [(t_q, False), (t_alice, False)], _boom, emitted_history=[], max_new_tokens=8
        )
    assert np.array_equal(_mask_u32(m_edge, ltok.vocab_size), mask_pre_exc)

    # Consume to stopped state and verify all entrypoints handle `is_stopped() == True` cleanly with 0 clones.
    full_tail = tok.encode('"Alice","b": 1}')
    assert m_edge.consume_tokens(full_tail) is True
    assert m_edge.is_stopped() is True
    assert filter_drafts_with_grammar([t_q], m_edge, stop_ids) == []
    assert filter_drafts_with_grammar([t_q], m_edge, stop_ids, splice_ff=True) == []
    assert verifier.build_gaad_draft_plan(m_edge, [0], lambda _c, _k: [t_q]) == []
    r_stopped = verifier.verify_plan_in_place(m_edge, [t_q], [(t_q, False)], lambda _j, _cm, _h: t_q, emitted_history=[], max_new_tokens=4)
    assert r_stopped["stopped"] is True and r_stopped["logit_evals"] == 0 and r_stopped["kv_rewound_cols"] == 1
    assert m_edge.deep_copy_calls == 0

    # `take_ff_prefix` breaks BEFORE first stop token (never skips past it!).
    class _StopFFStub:
        def compute_ff_tokens(self) -> list[int]:
            return [10, 20, tok.eos_token_id, 30]

    assert take_ff_prefix(_StopFFStub(), stop_ids) == [10, 20]

    # 3. `H_buf` rollback guard: tiny `_HISTORY_LIMIT = 4` must cap speculative depth to <= 4 so rollback NEVER resets state!
    class _SmallHistoryWSGuard(WhitespaceGuard):
        _HISTORY_LIMIT = 4

    m_hbuf = _DeepCopySpyMatcher(
        WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_flex.gram), _SmallHistoryWSGuard(limit=10, profile=ws_prof))
    )
    t_lb = tok.encode("{")[0]
    t_sp = tok.encode(" ")[0]
    assert m_hbuf.try_consume_tokens([t_lb, t_sp, t_sp]) == 3  # pre-existing run=2
    assert _effective_rollback_cap(m_hbuf, 128) == 4
    safe_capped = filter_drafts_with_grammar([t_sp] * 8, m_hbuf, stop_ids, vocab_size=ltok.vocab_size)
    assert len(safe_capped) == 4
    assert m_hbuf.whitespace_guard.run == 2  # NOT corrupted to 0!
    plan_capped = verifier.build_gaad_draft_plan(
        m_hbuf, [t_lb, t_sp, t_sp], lambda _c, k: [t_sp] * k, max_model_tokens=8, max_total_tokens=12
    )
    assert len(plan_capped) == 4
    assert m_hbuf.whitespace_guard.run == 2
    assert m_hbuf.deep_copy_calls == 0

    # 4. Single-pass `WhitespaceGuardedMatcher.try_consume_tokens` parity + no double `_advance_bytes` scan!
    adv_calls = 0
    ws_guard_single = WhitespaceGuard(limit=5, profile=ws_prof)
    orig_adv = ws_guard_single._advance_bytes

    def _counting_adv(*args: Any, **kwargs: Any) -> tuple[bool, bool, int]:
        nonlocal adv_calls
        adv_calls += 1
        return orig_adv(*args, **kwargs)

    ws_guard_single._advance_bytes = _counting_adv  # type: ignore[method-assign]
    m_single = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_flex.gram), ws_guard_single)
    m_step = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, gh_flex.gram), WhitespaceGuard(limit=5, profile=ws_prof))
    seq_ws = tok.encode('{  "a": "x   y",  "b": 3}')
    n_s = m_single.try_consume_tokens(seq_ws)
    assert n_s == len(seq_ws)
    assert adv_calls == len(seq_ws)  # strictly 1x per token (never 2x)!
    for tid in seq_ws:
        assert m_step.try_consume_tokens([tid]) == 1
    assert (m_single.whitespace_guard.in_string, m_single.whitespace_guard.escaped, m_single.whitespace_guard.run) == (
        m_step.whitespace_guard.in_string,
        m_step.whitespace_guard.escaped,
        m_step.whitespace_guard.run,
    )
    assert m_single.whitespace_guard._history == m_step.whitespace_guard._history
    m_single.rollback(5)
    m_step.rollback(5)
    assert m_single.whitespace_guard._history == m_step.whitespace_guard._history

    # 5. `B=16` zero-clone steady-state loop: `0` extra KV slots, `0` `deep_copy()` calls, exact mask invariance!
    gt_b16 = tok.encode('"Alice","b": 7}')
    spies_b16: list[_DeepCopySpyMatcher] = []
    init_masks: list[np.ndarray] = []
    for _ in range(16):
        m_slot = _DeepCopySpyMatcher(
            CanonBPEGuardedMatcher(
                WhitespaceGuardedMatcher(gh_strict.new_matcher(), WhitespaceGuard(limit=32, profile=ws_prof)),
                CanonBPEStaticGuard(canon_prof, eos_token_id=tok.eos_token_id),
                enforce_dynamic=False,
            )
        )
        spies_b16.append(m_slot)
        init_masks.append(_mask_u32(m_slot, ltok.vocab_size))

    extra_kv_slots = 0
    for _round in range(50):
        for s_idx, m_slot in enumerate(spies_b16):
            plan = verifier.build_gaad_draft_plan(
                m_slot,
                [0, 1],
                lambda _c, k: gt_b16[:k],
                max_model_tokens=3,
                max_total_tokens=8,
            )
            vres = verifier.verify_plan_in_place(
                m_slot,
                [t_q],
                plan,
                lambda j, _cm, h: gt_b16[min(len(h), len(gt_b16) - 1)],
                emitted_history=[],
                max_new_tokens=len(plan) + 1,
            )
            if vres["kv_keep_inputs"] > 1 + len(plan):
                extra_kv_slots += 1
            if vres["emitted"]:
                m_slot.rollback(len(vres["emitted"]))
            assert m_slot.deep_copy_calls == 0

    assert extra_kv_slots == 0
    for m_slot, m0 in zip(spies_b16, init_masks):
        assert m_slot.deep_copy_calls == 0
        assert np.array_equal(_mask_u32(m_slot, ltok.vocab_size), m0)


def test_blind_review_regressions_none_eos_custom_eos_pruned_plan_and_max_len_cpu() -> None:
    """Regression tests for Blind Review P1-1 (`eos_token=None`), P1-2 (pruned dead-end in plan), P1-3 (custom EOS mask), P2-4 (`max_len`/`max_total_len`)."""
    # P1-1 & P1-3: `ltok.eos_token is None` + custom `eos_token_id` colliding with a static-blocked placeholder.
    class _NoneEosLtok:
        vocab_size = 4
        eos_token = None

        def decode_bytes(self, ids: Sequence[int]) -> bytes:
            table = (b"a", b"b", b"<unused0>", b"c")
            return b"".join(table[int(i)] for i in ids)

        def tokenize_bytes(self, raw: bytes) -> list[int]:
            if raw == b"a":
                return [0]
            if raw == b"b":
                return [1]
            if raw == b"c":
                return [3]
            return [0, 1]  # `<unused0>` is non-canonical -> lands in `static_blocked_ids`

    prof_none = CanonBPEProfile(_NoneEosLtok())
    assert 2 in prof_none.static_blocked_ids

    for guard_cls in (CanonBPEStaticGuard, CanonBPEGuard):
        g_default = guard_cls(prof_none)
        assert g_default.eos_token_id == -1
        assert g_default.is_static_blocked(2) is True

        g_custom = guard_cls(prof_none, eos_token_id=2)
        assert g_custom.is_static_blocked(2) is False
        # When bit 2 is grammar-allowed in mask, `restrict_mask_u32` MUST preserve it!
        m_with_eos = np.array([0b1111], dtype=np.uint32)
        assert g_custom.restrict_mask_u32(m_with_eos) is True
        assert int(m_with_eos[0]) == 0b1111
        # When bit 2 is NOT grammar-allowed in mask, `restrict_mask_u32` MUST NOT spuriously set it!
        m_no_eos = np.array([0b1011], dtype=np.uint32)
        assert g_custom.restrict_mask_u32(m_no_eos) is True
        assert int(m_no_eos[0]) == 0b1011

    # P1-2: `build_gaad_draft_plan` must check `_has_pruned_token` per draft token inside multi-token proposals!
    tok = _MergedByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    stop_ids = frozenset({tok.eos_token_id})
    sch_pruned = {
        "type": "object",
        "properties": {"k": {"enum": ["az", "ay", "bz", "by"]}},
        "required": ["k"],
        "additionalProperties": False,
    }
    t_a = tok.encode("a")[0]
    t_z = tok.encode("z")[0]
    t_y = tok.encode("y")[0]
    kept = np.array([i for i in range(ltok.vocab_size) if i not in (t_z, t_y)], dtype=np.int32)
    gh_pruned = GrammarHelper(tok, sch_pruned, new_to_old=kept, whitespace_flexible=False, separators=(",", ":"))
    m_p = _DeepCopySpyMatcher(gh_pruned.new_matcher())
    verifier = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=ltok.vocab_size, json_gram=gh_pruned)

    spliced_ref = filter_drafts_with_grammar(
        [t_a, t_z], m_p, stop_ids, json_gram=gh_pruned, vocab_size=ltok.vocab_size, new_to_old=kept, splice_ff=True
    )
    plan_p = verifier.build_gaad_draft_plan(m_p, [0, 1], lambda _c, _k: [t_a, t_z], max_model_tokens=4, max_total_tokens=12)
    assert spliced_ref == [t_a]
    assert plan_p == [(t_a, False)]
    assert m_p.deep_copy_calls == 0

    # P2-4: Decoupled `max_len` vs `max_total_len` between `splice_ff=False` and `splice_ff=True`.
    m_ff = _DeepCopySpyMatcher(llguidance.LLMatcher(ltok, gh_pruned.gram))
    ff_expected = take_ff_prefix(m_ff, stop_ids)
    assert len(ff_expected) > 0
    assert (
        filter_drafts_with_grammar(
            [t_a], m_ff, stop_ids, vocab_size=ltok.vocab_size, splice_ff=True, max_len=0, max_total_len=16
        )
        == ff_expected
    )
    # `max_total_len=0` must NOT suppress `splice_ff=False`!
    sch_open = {
        "type": "object",
        "properties": {"s": {"type": "string"}},
        "required": ["s"],
        "additionalProperties": False,
    }
    gh_open = GrammarHelper(tok, sch_open, whitespace_flexible=False, separators=(",", ":"))
    m_open = _DeepCopySpyMatcher(gh_open.new_matcher())
    t_q = tok.encode('"')[0]
    if m_open.validate_tokens([t_q]):
        assert m_open.consume_token(t_q) is True
    assert (
        filter_drafts_with_grammar(
            [t_a, t_a], m_open, stop_ids, vocab_size=ltok.vocab_size, splice_ff=False, max_total_len=0
        )
        == [t_a, t_a]
    )
    assert m_ff.deep_copy_calls == 0 and m_open.deep_copy_calls == 0
