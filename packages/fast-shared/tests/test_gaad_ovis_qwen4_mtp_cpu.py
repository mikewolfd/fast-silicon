"""Pure-CPU exact token parity & 500-trial rollback equivalence tests for OvisOCR & Qwen4 MTP GaaD (`fs-7inb`).

Zero GPU, zero MLX kernel execution: directly exercises production GaaD planning,
in-place verification, FF-splicing, and rollback paths in `fast_ocr.ovis_engine` and
`fast_qwen4.mtp` across 22 representative JSON/OCR schemas and 500 randomized rollback checks.
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable, Sequence

import llguidance
import numpy as np
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, pre_tokenizers
from tokenizers.models import BPE

from fast_ocr.ovis_engine import (
    _OVIS_GAAD_MAX_VERIFY_SEQ,
    _advance_pld_cursor_committed,
    _filter_json_safe_drafts,
    _plan_ovis_json_gaad_drafts,
    _resolve_ovis_ff_splice,
    _sync_pld_committed_state,
    _verify_ovis_json_gaad_round,
)
from fast_qwen4.grammar import Qwen4GrammarHelper
from fast_qwen4.mtp import (
    _ConstrainedMtpWalker,
    _resolve_mtp_ff_splice,
    _verify_constrained_mtp_round,
    build_prompt_ngrams,
)
from fast_shared.grammar import (
    GrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    ZeroCloneGaaDSpeculativeVerifier,
    get_whitespace_profile,
    take_ff_prefix,
    validate_json_against_schema,
)
from fast_shared.pld_drafter import PromptLookupDrafter, filter_drafts_with_grammar


class _DeepCopySpyMatcher:
    """10-method matcher spy asserting zero `deep_copy()` calls on zero-clone GaaD paths."""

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


class _RichJsonByteLevelTokenizer:
    """Self-contained byte-level BPE tokenizer with realistic JSON & OCR merges."""

    def __init__(self) -> None:
        base_pieces = ["<pad>", "<eos>", "<bos>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        vocab: dict[str, int] = {piece: idx for idx, piece in enumerate(base_pieces)}
        merges: list[tuple[str, str]] = [
            ("{", '"'),
            ('"', ":"),
            ('":', "Ġ"),
            (",", "Ġ"),
            ('"', ","),
            ('",', '"'),
            ('"', "}"),
            ('"', "]"),
            ("}", "}"),
            ("]", "}"),
            ("Ġ", "Ġ"),
            ("t", "r"),
            ("tr", "u"),
            ("tru", "e"),
            ("f", "a"),
            ("fa", "l"),
            ("fal", "s"),
            ("fals", "e"),
            ("n", "u"),
            ("nu", "l"),
            ("nul", "l"),
            ("i", "t"),
            ("it", "e"),
            ("ite", "m"),
            ("item", "s"),
            ("p", "r"),
            ("pr", "i"),
            ("pri", "c"),
            ("pric", "e"),
            ("t", "o"),
            ("to", "t"),
            ("tot", "a"),
            ("tota", "l"),
            ("n", "a"),
            ("na", "m"),
            ("nam", "e"),
            ("s", "t"),
            ("st", "a"),
            ("sta", "t"),
            ("stat", "u"),
            ("statu", "s"),
            ("A", "l"),
            ("i", "c"),
            ("ic", "e"),
            ("Al", "ice"),
            ("L", "A"),
            ("T", "T"),
            ("TT", "E"),
            ("LA", "TTE"),
            ("1", "0"),
            ("2", "0"),
            ("2", "6"),
            ("0", "0"),
            ("20", "26"),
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
        self.vocab_size = len(vocab)
        self.mapped_vocab_size = len(vocab)
        self.stop_token_ids = frozenset({self.eos_token_id})
        self._ltok = llguidance.LLTokenizer(raw.to_str(), eos_token=self.eos_token_id)

    def llguidance_tokenizer(self) -> llguidance.LLTokenizer:
        return self._ltok

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [int(t) for t in self._raw.encode(text, add_special_tokens=False).ids]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            clean = [int(t) for t in ids if int(t) not in (0, 1, 2)]
        else:
            clean = [int(t) for t in ids]
        return str(self._ltok.decode_str(clean))


def _mask_u32(matcher: Any, vocab_size: int) -> np.ndarray:
    n_words = (int(vocab_size) + 31) // 32
    buf = np.empty(n_words, dtype=np.uint32)
    matcher.unsafe_compute_mask_ptr(int(buf.ctypes.data), int(buf.nbytes))
    return buf


def _allowed_ids(matcher: Any, vocab_size: int) -> list[int]:
    buf = _mask_u32(matcher, vocab_size)
    shifts = np.arange(32, dtype=np.uint32)
    bits = ((buf[:, None] >> shifts) & 1).ravel()[:vocab_size]
    return [int(x) for x in np.flatnonzero(bits).tolist()]


def _assert_matcher_state_equal(live: Any, oracle: Any, vocab_size: int) -> None:
    """Assert bit-exact state equivalence across mask, stop/accept, FF, WhitespaceGuard, and SyncMatcher."""
    assert live.is_stopped() == oracle.is_stopped()
    assert live.is_accepting() == oracle.is_accepting()
    assert live.compute_ff_tokens() == oracle.compute_ff_tokens()
    if not live.is_stopped():
        assert np.array_equal(_mask_u32(live, vocab_size), _mask_u32(oracle, vocab_size))

    live_inner = live._inner if isinstance(live, _DeepCopySpyMatcher) else live
    oracle_inner = oracle._inner if isinstance(oracle, _DeepCopySpyMatcher) else oracle

    g_live = getattr(live_inner, "whitespace_guard", None)
    g_oracle = getattr(oracle_inner, "whitespace_guard", None)
    if g_live is not None or g_oracle is not None:
        assert g_live is not None and g_oracle is not None
        assert (g_live.in_string, g_live.escaped, g_live.run) == (
            g_oracle.in_string,
            g_oracle.escaped,
            g_oracle.run,
        )
        assert list(g_live._history) == list(g_oracle._history)

    if hasattr(live_inner, "_synced") or hasattr(oracle_inner, "_synced"):
        assert live_inner._synced == oracle_inner._synced
        assert list(live_inner._sync_history) == list(oracle_inner._sync_history)


# 22 real/representative JSON & OCR extraction schemas spanning receipts, forms, tables,
# escapes, enums, nested objects, arrays, numbers, nullables, const-only, and flexible whitespace.
_REPRESENTATIVE_SCHEMAS_22: list[tuple[str, dict[str, Any], dict[str, Any], bool]] = [
    (
        "01_cord_receipt",
        {
            "type": "object",
            "properties": {
                "merchant": {"type": "string"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "nm": {"type": "string"},
                            "cnt": {"type": "integer", "minimum": 1},
                            "price": {"type": "number"},
                        },
                        "required": ["nm", "cnt", "price"],
                        "additionalProperties": False,
                    },
                },
                "total": {"type": "number"},
            },
            "required": ["merchant", "items", "total"],
            "additionalProperties": False,
        },
        {
            "merchant": "Blue Bottle",
            "items": [
                {"nm": "LATTE", "cnt": 2, "price": 5.5},
                {"nm": "MUFFIN", "cnt": 1, "price": 4.25},
            ],
            "total": 15.25,
        },
        False,
    ),
    (
        "02_w2_tax_form",
        {
            "type": "object",
            "properties": {
                "tax_year": {"type": "integer", "minimum": 2000, "maximum": 2030},
                "employer": {"type": "string"},
                "wages": {"type": "number"},
                "fed_tax": {"type": "number"},
                "statutory_emp": {"type": "boolean"},
            },
            "required": ["tax_year", "employer", "wages", "fed_tax", "statutory_emp"],
            "additionalProperties": False,
        },
        {
            "tax_year": 2026,
            "employer": "Acme Corp",
            "wages": 128500.0,
            "fed_tax": 24100.5,
            "statutory_emp": False,
        },
        False,
    ),
    (
        "03_medical_lab_report",
        {
            "type": "object",
            "properties": {
                "patient": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
                "analytes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "val": {"type": "number"},
                            "flag": {"enum": ["LOW", "NORMAL", "HIGH"]},
                        },
                        "required": ["code", "val", "flag"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["patient", "analytes"],
            "additionalProperties": False,
        },
        {
            "patient": {"name": "Alice", "age": 41},
            "analytes": [
                {"code": "GLU", "val": 92.4, "flag": "NORMAL"},
                {"code": "HDL", "val": 38.0, "flag": "LOW"},
            ],
        },
        False,
    ),
    (
        "04_balance_sheet_numbers",
        {
            "type": "object",
            "properties": {
                "period": {"type": "string"},
                "cash": {"type": "number"},
                "net_income": {"type": "number"},
                "adjustments": {"type": "integer"},
                "audited": {"type": "boolean"},
            },
            "required": ["period", "cash", "net_income", "adjustments", "audited"],
            "additionalProperties": False,
        },
        {
            "period": "Q4-2026",
            "cash": 0.0,
            "net_income": -1420.75,
            "adjustments": -12,
            "audited": True,
        },
        False,
    ),
    (
        "05_shipping_manifest",
        {
            "type": "object",
            "properties": {
                "shipper": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "zip": {"type": "string"}},
                    "required": ["name", "zip"],
                    "additionalProperties": False,
                },
                "consignee": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "zip": {"type": "string"}},
                    "required": ["name", "zip"],
                    "additionalProperties": False,
                },
                "skus": {"type": "array", "items": {"type": "string"}},
                "hazmat": {"type": "boolean"},
            },
            "required": ["shipper", "consignee", "skus", "hazmat"],
            "additionalProperties": False,
        },
        {
            "shipper": {"name": "Port West", "zip": "98101"},
            "consignee": {"name": "Hub East", "zip": "02110"},
            "skus": ["A-100", "B-200", "C-300"],
            "hazmat": False,
        },
        False,
    ),
    (
        "06_escaped_strings_stress",
        {
            "type": "object",
            "properties": {
                "quote_field": {"type": "string"},
                "path_field": {"type": "string"},
                "multiline": {"type": "string"},
                "tail_code": {"type": "integer"},
            },
            "required": ["quote_field", "path_field", "multiline", "tail_code"],
            "additionalProperties": False,
        },
        {
            "quote_field": 'He said "OK" to Alice',
            "path_field": "C:\\docs\\2026\\inv.pdf",
            "multiline": "Line1\nLine2\tEnd",
            "tail_code": 7,
        },
        False,
    ),
    (
        "07_enum_and_const_bridges",
        {
            "type": "object",
            "properties": {
                "schema_ver": {"const": "v2"},
                "status": {"enum": ["PASS", "WARN", "FAIL"]},
                "severity": {"enum": ["P0", "P1", "P2"]},
                "verified": {"const": True},
                "note": {"type": "string"},
            },
            "required": ["schema_ver", "status", "severity", "verified", "note"],
            "additionalProperties": False,
        },
        {
            "schema_ver": "v2",
            "status": "PASS",
            "severity": "P1",
            "verified": True,
            "note": "clean",
        },
        False,
    ),
    (
        "08_deep_4_level_nested",
        {
            "type": "object",
            "properties": {
                "level1": {
                    "type": "object",
                    "properties": {
                        "level2": {
                            "type": "object",
                            "properties": {
                                "level3": {
                                    "type": "object",
                                    "properties": {
                                        "leaf_name": {"type": "string"},
                                        "leaf_id": {"type": "integer"},
                                    },
                                    "required": ["leaf_name", "leaf_id"],
                                    "additionalProperties": False,
                                }
                            },
                            "required": ["level3"],
                            "additionalProperties": False,
                        }
                    },
                    "required": ["level2"],
                    "additionalProperties": False,
                },
                "done": {"type": "boolean"},
            },
            "required": ["level1", "done"],
            "additionalProperties": False,
        },
        {
            "level1": {"level2": {"level3": {"leaf_name": "core", "leaf_id": 99}}},
            "done": True,
        },
        False,
    ),
    (
        "09_matrix_arrays",
        {
            "type": "object",
            "properties": {
                "headers": {"type": "array", "items": {"type": "string"}},
                "rows": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "integer"}},
                },
            },
            "required": ["headers", "rows"],
            "additionalProperties": False,
        },
        {
            "headers": ["c1", "c2", "c3"],
            "rows": [[1, 2, 3], [4, 5, 6], []],
        },
        False,
    ),
    (
        "10_nullable_and_mixed_primitives",
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "alias": {"type": "null"},
                "flag": {"type": "boolean"},
                "score": {"type": "number"},
                "label": {"type": "string"},
            },
            "required": ["id", "alias", "flag", "score", "label"],
            "additionalProperties": False,
        },
        {
            "id": 1001,
            "alias": None,
            "flag": True,
            "score": 0.985,
            "label": "ok",
        },
        False,
    ),
    (
        "11_legal_contract_metadata",
        {
            "type": "object",
            "properties": {
                "parties": {"type": "array", "items": {"type": "string"}},
                "effective_date": {"type": "string"},
                "jurisdiction": {"enum": ["DE", "NY", "CA"]},
                "clause": {"type": "string"},
            },
            "required": ["parties", "effective_date", "jurisdiction", "clause"],
            "additionalProperties": False,
        },
        {
            "parties": ["Alpha LLC", "Beta Inc"],
            "effective_date": "2026-01-15",
            "jurisdiction": "DE",
            "clause": 'Section "4.2" applies',
        },
        False,
    ),
    (
        "12_gov_procurement_award",
        {
            "type": "object",
            "properties": {
                "agency": {"type": "string"},
                "award_id": {"type": "string"},
                "fy": {"type": "integer"},
                "amount": {"type": "number"},
                "status": {"enum": ["ACTIVE", "CLOSED", "PENDING"]},
            },
            "required": ["agency", "award_id", "fy", "amount", "status"],
            "additionalProperties": False,
        },
        {
            "agency": "GSA",
            "award_id": "47QTCA-26-D-001",
            "fy": 2026,
            "amount": 540000.0,
            "status": "ACTIVE",
        },
        False,
    ),
    (
        "13_ocr_layout_bboxes",
        {
            "type": "object",
            "properties": {
                "page": {"type": "integer"},
                "blocks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"enum": ["title", "para", "table"]},
                            "text": {"type": "string"},
                            "bbox": {"type": "array", "items": {"type": "integer"}},
                        },
                        "required": ["kind", "text", "bbox"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["page", "blocks"],
            "additionalProperties": False,
        },
        {
            "page": 1,
            "blocks": [
                {"kind": "title", "text": "Summary", "bbox": [10, 20, 200, 45]},
                {"kind": "para", "text": "Total due.", "bbox": [10, 50, 200, 80]},
            ],
        },
        False,
    ),
    (
        "14_multi_tool_calls",
        {
            "type": "object",
            "properties": {
                "tool_calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"enum": ["search_docs", "get_price"]},
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "top_k": {"type": "integer"},
                                },
                                "required": ["query", "top_k"],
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
                {"name": "search_docs", "arguments": {"query": "LATTE", "top_k": 5}},
                {"name": "get_price", "arguments": {"query": "SKU-9", "top_k": 1}},
            ]
        },
        False,
    ),
    (
        "15_scientific_citation",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "authors": {"type": "array", "items": {"type": "string"}},
                "year": {"type": "integer"},
                "venue": {"enum": ["ICML", "NeurIPS", "arXiv"]},
            },
            "required": ["title", "authors", "year", "venue"],
            "additionalProperties": False,
        },
        {
            "title": "Grammar Drafting",
            "authors": ["Alice", "Bob"],
            "year": 2026,
            "venue": "arXiv",
        },
        False,
    ),
    (
        "16_bank_statement_rows",
        {
            "type": "object",
            "properties": {
                "account": {"type": "string"},
                "opening": {"type": "number"},
                "txns": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "date": {"type": "string"},
                            "desc": {"type": "string"},
                            "amt": {"type": "number"},
                        },
                        "required": ["date", "desc", "amt"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["account", "opening", "txns"],
            "additionalProperties": False,
        },
        {
            "account": "XXXX-4421",
            "opening": 1200.0,
            "txns": [
                {"date": "2026-03-01", "desc": "CAFE", "amt": -6.5},
                {"date": "2026-03-02", "desc": "PAYROLL", "amt": 2500.0},
            ],
        },
        False,
    ),
    (
        "17_real_estate_parcel",
        {
            "type": "object",
            "properties": {
                "parcel_id": {"type": "string"},
                "owner": {"type": "string"},
                "assessed": {"type": "integer"},
                "exempt": {"type": "boolean"},
                "desc": {"type": "string"},
            },
            "required": ["parcel_id", "owner", "assessed", "exempt", "desc"],
            "additionalProperties": False,
        },
        {
            "parcel_id": "14-22-109",
            "owner": "Alice Smith",
            "assessed": 415000,
            "exempt": False,
            "desc": 'Lot "7" Block B',
        },
        False,
    ),
    (
        "18_ecommerce_catalog",
        {
            "type": "object",
            "properties": {
                "sku": {"type": "string"},
                "price": {"type": "number"},
                "in_stock": {"type": "boolean"},
                "rating": {
                    "type": "object",
                    "properties": {"avg": {"type": "number"}, "count": {"type": "integer"}},
                    "required": ["avg", "count"],
                    "additionalProperties": False,
                },
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["sku", "price", "in_stock", "rating", "tags"],
            "additionalProperties": False,
        },
        {
            "sku": "MUG-01",
            "price": 19.95,
            "in_stock": True,
            "rating": {"avg": 4.8, "count": 212},
            "tags": ["ceramic", "blue"],
        },
        False,
    ),
    (
        "19_insurance_eob_claim",
        {
            "type": "object",
            "properties": {
                "claim_id": {"type": "string"},
                "billed": {"type": "number"},
                "allowed": {"type": "number"},
                "paid": {"type": "number"},
                "code": {"enum": ["CO-45", "PR-1", "NONE"]},
            },
            "required": ["claim_id", "billed", "allowed", "paid", "code"],
            "additionalProperties": False,
        },
        {
            "claim_id": "CLM-88210",
            "billed": 350.0,
            "allowed": 220.0,
            "paid": 176.0,
            "code": "CO-45",
        },
        False,
    ),
    (
        "20_clinical_trial_criteria",
        {
            "type": "object",
            "properties": {
                "nct_id": {"type": "string"},
                "phase": {"enum": ["PHASE1", "PHASE2", "PHASE3"]},
                "min_age": {"type": "integer"},
                "max_age": {"type": "integer"},
                "conditions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["nct_id", "phase", "min_age", "max_age", "conditions"],
            "additionalProperties": False,
        },
        {
            "nct_id": "NCT06123456",
            "phase": "PHASE3",
            "min_age": 18,
            "max_age": 75,
            "conditions": ["asthma", "copd"],
        },
        False,
    ),
    (
        "21_all_constant_json",
        {
            "type": "object",
            "properties": {
                "ok": {"const": True},
                "version": {"const": 1},
            },
            "required": ["ok", "version"],
            "additionalProperties": False,
        },
        {"ok": True, "version": 1},
        False,
    ),
    (
        "22_whitespace_flexible_guarded",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "price": {"type": "number"},
                "status": {"enum": ["ok", "err"]},
            },
            "required": ["name", "price", "status"],
            "additionalProperties": False,
        },
        {"name": "Alice", "price": 12.5, "status": "ok"},
        True,
    ),
]


def _make_scripted_logits_fn(
    target_ids: Sequence[int],
    *,
    vocab_size: int,
    eos_id: int,
    seed: int,
) -> Callable[[Sequence[int]], np.ndarray]:
    """Build a deterministic logit scorer conditioned ONLY on emitted token history.

    Injects strong grammar-invalid distractors (`+12.0` on invalid tokens) alongside `+8.0` on
    the target token so grammar masking (`pick_valid_token`) actively filters logits at every
    non-FF slot while remaining 100% deterministic for any given history prefix.
    """
    tgt = [int(t) for t in target_ids]
    rng = np.random.default_rng(seed)
    base_noise = rng.normal(0.0, 0.25, size=(max(len(tgt) + 8, 16), vocab_size)).astype(np.float32)

    def _logits(history: Sequence[int]) -> np.ndarray:
        pos = len(history)
        row = base_noise[pos % len(base_noise)].copy()
        # Inject an invalid high-logit distractor at non-stop token `0` (<pad>) so mask filtering runs.
        row[0] = 12.0
        if pos < len(tgt):
            row[tgt[pos]] = 8.0
        else:
            row[eos_id] = 8.0
        return row

    return _logits


def _run_unspliced_t0_baseline(
    gh: GrammarHelper,
    matcher: Any,
    logits_fn: Callable[[Sequence[int]], np.ndarray],
    *,
    max_tokens: int,
    stop_ids: frozenset[int],
    is_repeat_abort_fn: Callable[[list[int]], bool] | None = None,
) -> tuple[list[int], str, int]:
    """Exact step-by-step un-spliced `T=0` locally-projected constrained decoding oracle."""
    out: list[int] = []
    reason = "length"
    logit_evals = 0
    while len(out) < max_tokens:
        if matcher.is_stopped():
            reason = "stop"
            break
        logits = logits_fn(out)
        logit_evals += 1
        argmax_idx = int(np.argmax(logits))
        picked, _ = gh.pick_valid_token(matcher, logits, argmax_idx, temperature=0.0)
        if picked < 0:
            reason = "invalid_logits"
            break
        if not matcher.validate_tokens([picked]):
            reason = "no_valid_token"
            break
        if picked in stop_ids:
            reason = "stop"
            break
        assert matcher.consume_token(picked)
        out.append(int(picked))
        if is_repeat_abort_fn is not None and is_repeat_abort_fn(out):
            reason = "loop"
            break
        if matcher.is_stopped():
            reason = "stop"
            break
    if reason == "length" and matcher.is_accepting():
        reason = "stop"
    return out, reason, logit_evals


def test_ovis_gaad_zero_token_divergence_across_22_schemas_cpu() -> None:
    """KILL Gate Part A (OvisOCR): `0` token divergence vs un-spliced `T=0` baseline on 22 schemas + `0` `deep_copy()`."""
    assert len(_REPRESENTATIVE_SCHEMAS_22) >= 20
    tok = _RichJsonByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    stop_ids = frozenset({tok.eos_token_id})

    total_multi_pending_spec_rounds = 0
    total_ff_in_window = 0
    total_ff_tail = 0
    total_gaad_logit_evals = 0
    total_base_logit_evals = 0

    for idx, (name, sch, target_obj, ws_flex) in enumerate(_REPRESENTATIVE_SCHEMAS_22):
        seps = (",", ": ") if not ws_flex else (",", ":")
        gh = GrammarHelper(tok, sch, whitespace_flexible=ws_flex, separators=seps)
        gt_str = json.dumps(target_obj, separators=seps, ensure_ascii=False)
        gt_ids = tok.encode(gt_str)
        logits_fn = _make_scripted_logits_fn(
            gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=1000 + idx
        )

        # Build a realistic Vision+Self PLD corpus containing partial matches AND mismatches!
        corrupted_gt = list(gt_ids)
        if len(corrupted_gt) > 6:
            corrupted_gt[len(corrupted_gt) // 2] = tok.encode("Z")[0]
        pld_corpus = tok.encode(f"OCR_DOC {gt_str} ") + corrupted_gt

        def _make_fresh_matcher() -> Any:
            raw_m = llguidance.LLMatcher(ltok, gh.gram)
            if ws_flex:
                return WhitespaceGuardedMatcher(raw_m, WhitespaceGuard(32, ws_prof))
            return raw_m

        # 1. Un-spliced T=0 baseline (starts from position 0, zero FF skipping).
        base_out, base_reason, base_evals = _run_unspliced_t0_baseline(
            gh,
            _make_fresh_matcher(),
            logits_fn,
            max_tokens=len(gt_ids) + 16,
            stop_ids=stop_ids,
        )
        total_base_logit_evals += base_evals

        # 2. Run BOTH `ff_splice=True` (default GaaD) and `ff_splice=False` (zero-clone un-spliced)
        #    through production `_plan_ovis_json_gaad_drafts` + `_verify_ovis_json_gaad_round`!
        for ff_splice_flag in (True, False):
            spy = _DeepCopySpyMatcher(_make_fresh_matcher())
            verifier = ZeroCloneGaaDSpeculativeVerifier(
                stop_ids,
                vocab_size=tok.vocab_size,
                new_to_old=gh.new_to_old,
                json_gram=gh,
            )
            drafter = PromptLookupDrafter(pld_corpus, max_k=4)
            tok_cap = len(gt_ids) + 16
            gen_ids: list[int] = []
            pending_tokens: list[int] = []
            hit_eos = False
            kv_committed = 0
            logit_evals = 0

            # Upfront FF handling mirroring `FastOvisOCREngine.ocr_image`.
            if ff_splice_flag and gh.upfront_ff:
                for ft in gh.upfront_ff:
                    fti = int(ft)
                    if fti in stop_ids or len(gen_ids) >= tok_cap:
                        hit_eos = fti in stop_ids
                        break
                    assert spy.consume_token(fti)
                    gen_ids.append(fti)
                    pending_tokens.append(fti)

            # First token step (only when not already stopped / capped).
            if not hit_eos and len(gen_ids) < tok_cap and not spy.is_stopped():
                if pending_tokens:
                    kv_committed += len(pending_tokens)
                    pending_tokens = []
                lg0 = logits_fn(gen_ids)
                logit_evals += 1
                first_tok, _ = gh.pick_valid_token(spy, lg0, int(np.argmax(lg0)), temperature=0.0)
                if first_tok in stop_ids:
                    hit_eos = True
                else:
                    gen_ids.append(int(first_tok))
                    pending_tokens = [int(first_tok)]
                    assert spy.consume_token(first_tok)
                    if not spy.is_stopped() and ff_splice_flag:
                        ff0 = take_ff_prefix(spy, stop_ids)
                        if ff0:
                            used0 = ff0[: max(0, tok_cap - len(gen_ids))]
                            if used0:
                                assert spy.consume_tokens(used0)
                                gen_ids.extend(used0)
                                pending_tokens.extend(used0)
                                if spy.is_stopped():
                                    pending_tokens = []

            # Main decode loop mirroring `ovis_engine.py` (with `len(pending_tokens) == 1` LIFTED!).
            while pending_tokens and len(gen_ids) < tok_cap and not hit_eos:
                if spy.is_stopped():
                    break
                rem = tok_cap - len(gen_ids)
                if rem >= 2:
                    draft_plan = _plan_ovis_json_gaad_drafts(
                        verifier,
                        spy,
                        gen_ids,
                        drafter,
                        mode="vision+self",
                        k_draft=4,
                        rem=rem,
                        ff_splice=ff_splice_flag,
                    )
                    if draft_plan:
                        if ff_splice_flag and len(pending_tokens) > 1:
                            total_multi_pending_spec_rounds += 1
                        draft_toks = [int(t) for t, _ in draft_plan]
                        # Precompute row logits for `pending_tokens + draft_toks` identically to `forward_hidden`.
                        row_histories = [list(gen_ids) + draft_toks[:j] for j in range(len(draft_toks) + 1)]
                        row_logits = [logits_fn(h) for h in row_histories]

                        def _pick_slot(slot_j: int, cur_m: Any, _hist: list[int]) -> int:
                            lg = row_logits[slot_j]
                            t_pick, _ = gh.pick_valid_token(cur_m, lg, int(np.argmax(lg)), temperature=0.0)
                            return int(t_pick)

                        res = _verify_ovis_json_gaad_round(
                            verifier,
                            spy,
                            pending_tokens,
                            draft_plan,
                            _pick_slot,
                            emitted_history=gen_ids,
                            max_new_tokens=rem,
                            ff_splice=ff_splice_flag,
                        )
                        kv_committed += int(res["kv_keep_inputs"])
                        logit_evals += int(res["logit_evals"])
                        if ff_splice_flag:
                            total_ff_in_window += int(res["ff_accepted_in_window"])
                            total_ff_tail += int(res["ff_appended_tail"])
                        gen_ids.extend(res["emitted"])
                        if res["hit_eos"]:
                            hit_eos = True
                        next_pending = list(res["next_pending"])
                        if hit_eos or res["stopped"] or not next_pending or len(gen_ids) >= tok_cap:
                            pending_tokens = []
                            break
                        pending_tokens = next_pending
                        assert kv_committed + len(pending_tokens) == len(gen_ids)
                        continue

                # Ordinary step when drafter returned empty plan or `rem < 2`.
                kv_committed += len(pending_tokens)
                lg = logits_fn(gen_ids)
                logit_evals += 1
                nxt_tok, _ = gh.pick_valid_token(spy, lg, int(np.argmax(lg)), temperature=0.0)
                if nxt_tok in stop_ids:
                    hit_eos = True
                    pending_tokens = []
                    break
                gen_ids.append(int(nxt_tok))
                pending_tokens = [int(nxt_tok)]
                assert spy.consume_token(nxt_tok)
                if spy.is_stopped():
                    pending_tokens = []
                    break
                if ff_splice_flag:
                    ff_ord = take_ff_prefix(spy, stop_ids)
                    if ff_ord:
                        used = ff_ord[: max(0, tok_cap - len(gen_ids))]
                        if used:
                            assert spy.consume_tokens(used)
                            gen_ids.extend(used)
                            pending_tokens.extend(used)
                            if spy.is_stopped():
                                pending_tokens = []
                                break

            assert spy.deep_copy_calls == 0, f"{name} (ff_splice={ff_splice_flag}): unexpected deep_copy()"
            assert gen_ids == base_out, (
                f"{name} (ff_splice={ff_splice_flag}): token divergence vs baseline!\n"
                f"got={tok.decode(gen_ids)!r}\nexp={tok.decode(base_out)!r}"
            )
            assert base_reason == "stop"
            parsed = json.loads(tok.decode(gen_ids))
            validate_json_against_schema(parsed, sch)
            assert parsed == target_obj
            if ff_splice_flag:
                total_gaad_logit_evals += logit_evals

    assert total_multi_pending_spec_rounds > 0, "Multi-token pending_tokens must enter speculation"
    assert total_ff_in_window > 0, "GaaD draft splicing must verify FF tokens inside speculative window"
    assert total_ff_tail > 0, "Post-mismatch / post-bonus FF splicing must fire across schemas"
    assert total_gaad_logit_evals < total_base_logit_evals


def test_qwen4_mtp_gaad_zero_token_divergence_across_22_schemas_cpu() -> None:
    """KILL Gate Part A (Qwen4 MTP): `0` token divergence vs un-spliced `T=0` baseline on 22 schemas + `0` `deep_copy()`."""
    assert len(_REPRESENTATIVE_SCHEMAS_22) >= 20
    tok = _RichJsonByteLevelTokenizer()
    stop_ids = frozenset({tok.eos_token_id})

    total_ff_bypassed = 0
    total_ff_spliced = 0
    total_multi_pending_rounds = 0
    total_prefix_flushes = 0
    total_mtp_choose_evals = 0
    total_base_choose_evals = 0

    for idx, (name, sch, target_obj, ws_flex) in enumerate(_REPRESENTATIVE_SCHEMAS_22):
        # Use Qwen4GrammarHelper (with real WhitespaceGuardedMatcher, ZERO CanonBPE Tier-A!).
        helper = Qwen4GrammarHelper(
            tok,
            sch,
            np.arange(tok.vocab_size, dtype=np.int32),
            whitespace_flexible=ws_flex,
            eos_token_id=tok.eos_token_id,
        )
        assert helper.canon_bpe_tier_a is False  # Probe #3 Scope Fence
        seps = helper.separators
        gt_str = json.dumps(target_obj, separators=seps, ensure_ascii=False)
        gt_ids = tok.encode(gt_str)
        logits_fn = _make_scripted_logits_fn(
            gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=2000 + idx
        )

        # 1. Exact un-spliced T=0 baseline from token 0.
        m_base = helper.new_matcher(consume_upfront=False)
        base_out, base_reason, base_evals = _run_unspliced_t0_baseline(
            helper,
            m_base,
            logits_fn,
            max_tokens=len(gt_ids) + 16,
            stop_ids=stop_ids,
        )
        total_base_choose_evals += base_evals

        # 2. Simulate full Qwen4 MTP constrained decode (`_ConstrainedMtpWalker` + `_verify_constrained_mtp_round`)
        #    with BOTH `max_verify_rows=5` (`exact_order=True`) and `ff_splice=True/False`.
        for ff_splice_flag in (True, False):
            spy = _DeepCopySpyMatcher(helper.new_matcher(consume_upfront=True))
            output: list[int] = list(helper.upfront_ff)
            prompt_ids = tok.encode(f"Extract JSON: {gt_str}")
            context: list[int] = list(prompt_ids) + list(output)
            p = len(context)
            remaining = (len(gt_ids) + 16) - len(output)
            reason = "length"
            choose_evals = 0

            # Step 0 anchor (mirrors `run_decode_mtp` Step 0).
            pending_tokens: list[int] = []
            if remaining > 0 and not spy.is_stopped():
                lg0 = logits_fn(output)
                choose_evals += 1
                p0, _ = helper.pick_valid_token(spy, lg0, int(np.argmax(lg0)), temperature=0.0)
                if p0 < 0:
                    reason = "invalid_logits"
                elif not spy.validate_tokens([p0]):
                    reason = "no_valid_token"
                elif p0 in stop_ids:
                    reason = "stop"
                else:
                    assert spy.consume_token(p0)
                    output.append(int(p0))
                    remaining -= 1
                    if spy.is_stopped():
                        reason = "stop"
                    elif remaining <= 0:
                        reason = "stop" if spy.is_accepting() else "length"
                    else:
                        pending_tokens = [int(p0)]
            elif spy.is_stopped() or spy.is_accepting():
                reason = "stop"

            t3, t2 = build_prompt_ngrams(context)
            walker = _ConstrainedMtpWalker(
                spy,
                tok.vocab_size,
                stop_ids,
                t3,
                t2,
                ff_splice=ff_splice_flag,
            )
            max_verify_rows = 5
            k_cfg = 3
            round_idx = 0

            while pending_tokens and remaining > 0:
                if spy.is_stopped():
                    reason = "stop"
                    break
                round_idx += 1

                # Mirror `run_decode_mtp` prefix flush when multi-pending FF run reaches `max_verify_rows`.
                if len(pending_tokens) >= max_verify_rows and (
                    remaining > 1 or len(pending_tokens) > max_verify_rows
                ):
                    prefix = pending_tokens[:-1]
                    context.extend(prefix)
                    p += len(prefix)
                    pending_tokens = [pending_tokens[-1]]
                    if ff_splice_flag:
                        total_prefix_flushes += 1

                m_pend = len(pending_tokens)
                if ff_splice_flag and m_pend > 1:
                    total_multi_pending_rounds += 1
                k_eff = min(k_cfg, max_verify_rows - m_pend, remaining - 1)

                # Build top-M MTP candidates with periodic deliberate mismatches to force post-mismatch FF paths!
                cands_host: list[list[int]] = []
                for step_j in range(max(0, k_eff)):
                    pos_j = len(output) + step_j
                    alt_tok = tok.encode("Q")[0]
                    if pos_j < len(gt_ids):
                        true_tok = gt_ids[pos_j]
                        if (round_idx + step_j) % 3 == 0:
                            cands_host.append([alt_tok, true_tok, tok.encode("x")[0]])
                        else:
                            cands_host.append([true_tok, alt_tok, tok.encode("x")[0]])
                    else:
                        cands_host.append([tok.eos_token_id, alt_tok])

                draft_path = (
                    walker.build_draft(cands_host, context + list(pending_tokens), k_eff)
                    if k_eff >= 1
                    else []
                )
                verify_inputs = list(pending_tokens) + list(draft_path)
                assert 1 <= len(verify_inputs) <= max_verify_rows

                # Precompute exact target logits per row `0 .. len(verify_inputs) - 1`.
                # Row `r` corresponds to history `context[len(prompt_ids):] + verify_inputs[:r+1]`.
                base_out_len = len(context) - len(prompt_ids)
                row_logits = [
                    logits_fn(output[:base_out_len] + verify_inputs[: r + 1])
                    for r in range(len(verify_inputs))
                ]

                def _choose_row(row_i: int, _out_so_far: list[int]) -> int:
                    lg = row_logits[row_i]
                    picked_t, _ = helper.pick_valid_token(
                        spy, lg, int(np.argmax(lg)), temperature=0.0
                    )
                    return int(picked_t)

                v_res = _verify_constrained_mtp_round(
                    spy,
                    pending_tokens,
                    draft_path,
                    _choose_row,
                    output_prefix=output,
                    remaining=remaining,
                    stop_ids=stop_ids,
                    stop_reason_fn=lambda _t: "stop",
                    ff_splice=ff_splice_flag,
                    default_reason=reason,
                )
                choose_evals += int(v_res["choose_evals"])
                if ff_splice_flag:
                    total_ff_bypassed += int(v_res["ff_bypassed"])
                    total_ff_spliced += int(v_res["ff_spliced"])

                keep_c = int(v_res["keep_c"])
                assert keep_c == m_pend + int(v_res["accepted_drafts"])
                assert int(v_res["next_seed_row"]) == keep_c - 1
                committed = verify_inputs[:keep_c]
                output.extend(v_res["staged_output"])
                remaining -= len(v_res["staged_output"])
                context.extend(committed)
                p += keep_c
                if v_res["done"]:
                    reason = str(v_res["reason"])
                    pending_tokens = []
                    break
                pending_tokens = list(v_res["next_pending"])
                assert pending_tokens
                # Cache + unfed pending tokens must ALWAYS match `prompt + output` exactly!
                assert p + len(pending_tokens) == len(prompt_ids) + len(output)

            if reason == "length" and spy.is_accepting() and len(output) >= len(helper.upfront_ff):
                reason = "stop"

            assert spy.deep_copy_calls == 0, f"{name} (ff_splice={ff_splice_flag}): unexpected deep_copy()"
            assert output == base_out, (
                f"{name} (ff_splice={ff_splice_flag}): MTP token divergence vs baseline!\n"
                f"got={tok.decode(output)!r}\nexp={tok.decode(base_out)!r}"
            )
            assert reason == base_reason == "stop"
            parsed = json.loads(tok.decode(output))
            validate_json_against_schema(parsed, sch)
            assert parsed == target_obj
            if ff_splice_flag:
                total_mtp_choose_evals += choose_evals

    assert total_ff_bypassed > 0, "Deterministic FF slots inside verify window must bypass chooser"
    assert total_ff_spliced > 0, "Post-mismatch / post-bonus FF splicing must populate next_pending"
    assert total_multi_pending_rounds > 0, "Multi-token pending_tokens anchor runs must execute"
    assert total_prefix_flushes > 0, "Long FF runs >= max_verify_rows must exercise prefix flush"
    assert total_mtp_choose_evals < total_base_choose_evals


def test_boundaries_stop_tokens_truncation_loop_aborts_and_pruned_vocab_cpu() -> None:
    """Verify exact parity on stop-token, max_tokens truncation, loop abort, pruned vocab, and rollback exceptions."""
    tok = _RichJsonByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    stop_ids = frozenset({tok.eos_token_id})

    sch = {
        "type": "object",
        "properties": {
            "first_field": {"type": "string"},
            "second_long_forced_key": {"type": "integer"},
        },
        "required": ["first_field", "second_long_forced_key"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, sch, whitespace_flexible=False, separators=(",", ": "))
    q4_gh = Qwen4GrammarHelper(
        tok,
        sch,
        np.arange(tok.vocab_size, dtype=np.int32),
        whitespace_flexible=None,
        eos_token_id=tok.eos_token_id,
    )
    gt_str = '{"first_field": "hi","second_long_forced_key": 42}'
    gt_ids = tok.encode(gt_str)
    q4_gt_str = json.dumps({"first_field": "hi", "second_long_forced_key": 42}, separators=q4_gh.separators)
    q4_gt_ids = tok.encode(q4_gt_str)
    logits_fn = _make_scripted_logits_fn(
        gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=777
    )
    q4_logits_fn = _make_scripted_logits_fn(
        q4_gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=778
    )

    # 1. `max_tokens` truncation across EVERY token budget `1 .. len(gt_ids) + 2` (cutting upfront, mid-draft, mid-FF!).
    for budget in range(1, len(gt_ids) + 3):
        base_out, base_reason, _ = _run_unspliced_t0_baseline(
            gh,
            llguidance.LLMatcher(ltok, gh.gram),
            logits_fn,
            max_tokens=budget,
            stop_ids=stop_ids,
        )

        # OvisOCR GaaD under tight budget `budget`
        spy_o = _DeepCopySpyMatcher(gh.new_matcher())
        ver_o = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=tok.vocab_size, json_gram=gh)
        pld = PromptLookupDrafter(gt_ids, max_k=4)
        out_o: list[int] = []
        pend_o: list[int] = []
        if gh.upfront_ff:
            for ft in gh.upfront_ff:
                if len(out_o) >= budget:
                    break
                out_o.append(int(ft))
                pend_o.append(int(ft))
            if len(out_o) < len(gh.upfront_ff):
                spy_o.rollback(len(gh.upfront_ff) - len(out_o))
        if len(out_o) < budget and not spy_o.is_stopped():
            pend_o = []
            lg0 = logits_fn(out_o)
            t0, _ = gh.pick_valid_token(spy_o, lg0, int(np.argmax(lg0)), temperature=0.0)
            if t0 not in stop_ids:
                assert spy_o.consume_token(t0)
                out_o.append(t0)
                pend_o = [t0]
                if not spy_o.is_stopped():
                    ff0 = take_ff_prefix(spy_o, stop_ids)[: max(0, budget - len(out_o))]
                    if ff0:
                        assert spy_o.consume_tokens(ff0)
                        out_o.extend(ff0)
                        pend_o.extend(ff0)
        while pend_o and len(out_o) < budget and not spy_o.is_stopped():
            rem = budget - len(out_o)
            plan = _plan_ovis_json_gaad_drafts(
                ver_o, spy_o, out_o, pld, mode="vision+self", k_draft=4, rem=rem, ff_splice=True
            )
            if plan:
                d_toks = [t for t, _ in plan]
                res_o = _verify_ovis_json_gaad_round(
                    ver_o,
                    spy_o,
                    pend_o,
                    plan,
                    lambda sj, cm, _h, d=d_toks: int(
                        gh.pick_valid_token(
                            cm, logits_fn(out_o + d[:sj]), int(np.argmax(logits_fn(out_o + d[:sj]))), temperature=0.0
                        )[0]
                    ),
                    emitted_history=out_o,
                    max_new_tokens=rem,
                    ff_splice=True,
                )
                out_o.extend(res_o["emitted"])
                if res_o["hit_eos"] or res_o["stopped"] or not res_o["next_pending"]:
                    break
                pend_o = list(res_o["next_pending"])
            else:
                lg = logits_fn(out_o)
                tn, _ = gh.pick_valid_token(spy_o, lg, int(np.argmax(lg)), temperature=0.0)
                if tn in stop_ids:
                    break
                assert spy_o.consume_token(tn)
                out_o.append(tn)
                pend_o = [tn]
                if not spy_o.is_stopped():
                    ffn = take_ff_prefix(spy_o, stop_ids)[: max(0, budget - len(out_o))]
                    if ffn:
                        assert spy_o.consume_tokens(ffn)
                        out_o.extend(ffn)
                        pend_o.extend(ffn)
        assert spy_o.deep_copy_calls == 0
        assert out_o == base_out, f"OvisOCR truncation divergence at budget={budget}"

        # Qwen4 MTP under tight budget `budget`
        q4_base_out, q4_base_reason, _ = _run_unspliced_t0_baseline(
            q4_gh,
            q4_gh.new_matcher(consume_upfront=False),
            q4_logits_fn,
            max_tokens=budget,
            stop_ids=stop_ids,
        )
        spy_q = _DeepCopySpyMatcher(q4_gh.new_matcher(consume_upfront=True))
        out_q = list(q4_gh.upfront_ff[:budget])
        if len(out_q) < len(q4_gh.upfront_ff):
            spy_q.rollback(len(q4_gh.upfront_ff) - len(out_q))
        rem_q = budget - len(out_q)
        reason_q = "stop" if spy_q.is_stopped() else ("stop" if (rem_q == 0 and spy_q.is_accepting()) else "length")
        pend_q: list[int] = [out_q[-1]] if out_q else [tok.encode("{")[0]]
        while rem_q > 0 and not spy_q.is_stopped():
            draft_q = q4_gt_ids[len(out_q) : len(out_q) + min(3, max(0, rem_q - 1))]
            v_q = _verify_constrained_mtp_round(
                spy_q,
                pend_q,
                draft_q,
                lambda r_i, _o, d=draft_q, mp=len(pend_q): int(
                    q4_gh.pick_valid_token(
                        spy_q,
                        q4_logits_fn(out_q + d[: max(0, r_i - (mp - 1))]),
                        int(np.argmax(q4_logits_fn(out_q + d[: max(0, r_i - (mp - 1))]))),
                        temperature=0.0,
                    )[0]
                ),
                output_prefix=out_q,
                remaining=rem_q,
                stop_ids=stop_ids,
                stop_reason_fn=lambda _t: "stop",
                ff_splice=True,
                default_reason=reason_q,
            )
            out_q.extend(v_q["staged_output"])
            rem_q -= len(v_q["staged_output"])
            if v_q["done"]:
                reason_q = str(v_q["reason"])
                break
            pend_q = list(v_q["next_pending"])
        if reason_q == "length" and spy_q.is_accepting():
            reason_q = "stop"
        assert spy_q.deep_copy_calls == 0
        assert out_q == q4_base_out, f"Qwen4 MTP truncation divergence at budget={budget}"
        assert reason_q == q4_base_reason

    # 2. Stop-token / EOS boundaries: EOS at draft 0, EOS at mismatch, EOS at bonus, EOS inside FF.
    m_eos = _DeepCopySpyMatcher(gh.new_matcher())
    ver_eos = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=tok.vocab_size, json_gram=gh)
    t_h = tok.encode("h")[0]
    t_i = tok.encode("i")[0]
    t_q = tok.encode('"')[0]

    # EOS returned at slot 0 -> hit_eos=True, emitted=[], kv_keep_inputs=len(pending_tokens)
    res_eos0 = _verify_ovis_json_gaad_round(
        ver_eos,
        m_eos,
        [t_q, t_h],
        [(t_i, False)],
        lambda _j, _m, _h: tok.eos_token_id,
        emitted_history=list(gh.upfront_ff),
        max_new_tokens=10,
        ff_splice=True,
    )
    assert res_eos0["hit_eos"] is True
    assert res_eos0["stopped"] is True
    assert res_eos0["emitted"] == []
    assert res_eos0["kv_keep_inputs"] == 2
    assert m_eos.deep_copy_calls == 0

    # EOS at bonus slot on Qwen4 MTP (top-level integer schema where digit + EOS are both valid!).
    int_gh = Qwen4GrammarHelper(
        tok,
        {"type": "integer"},
        np.arange(tok.vocab_size, dtype=np.int32),
        whitespace_flexible=False,
        eos_token_id=tok.eos_token_id,
    )
    t_4 = tok.encode("4")[0]
    t_2 = tok.encode("2")[0]
    m_qeos = _DeepCopySpyMatcher(int_gh.new_matcher())
    res_qeos = _verify_constrained_mtp_round(
        m_qeos,
        [t_4],
        [t_4, t_2],
        lambda r_i, _o: [t_4, t_2, tok.eos_token_id][r_i],
        output_prefix=[],
        remaining=10,
        stop_ids=stop_ids,
        stop_reason_fn=lambda _t: "think_close",
        ff_splice=True,
    )
    assert res_qeos["done"] is True
    assert res_qeos["reason"] == "think_close"
    assert res_qeos["staged_output"] == [t_4, t_2]
    assert res_qeos["accepted_drafts"] == 2
    assert res_qeos["keep_c"] == 3
    assert m_qeos.deep_copy_calls == 0

    # 3. Loop abort mid-FF-span exact parity in `_verify_constrained_mtp_round`.
    m_loop_ref = q4_gh.new_matcher()
    m_loop_gaad = _DeepCopySpyMatcher(q4_gh.new_matcher())
    # Advance through opening `"` + `h` so closing `"` triggers long FF span `,"second_long_forced_key": `!
    assert m_loop_ref.consume_tokens([t_q, t_h])
    assert m_loop_gaad.consume_tokens([t_q, t_h])
    ff_after_q_probe = m_loop_ref.deep_copy()
    assert ff_after_q_probe.consume_token(t_q)
    ff_len = len(take_ff_prefix(ff_after_q_probe, stop_ids))
    assert ff_len >= 4
    abort_at_len = len(q4_gh.upfront_ff) + 2 + 1 + 2  # abort after 2nd FF token!

    def _abort_mid_ff(seq: list[int]) -> bool:
        return len(seq) >= abort_at_len

    # Run spliced (`ff_splice=True`) when `"` triggers mismatch + FF tail!
    res_loop_gaad = _verify_constrained_mtp_round(
        m_loop_gaad,
        [t_h],
        [t_i],  # mismatches with `t_q`, triggering post-mismatch FF tail!
        lambda _r, _o: t_q,
        output_prefix=list(q4_gh.upfront_ff) + [t_q, t_h],
        remaining=30,
        stop_ids=stop_ids,
        stop_reason_fn=lambda _t: "stop",
        is_repeat_abort_fn=_abort_mid_ff,
        ff_splice=True,
    )
    assert res_loop_gaad["done"] is True
    assert res_loop_gaad["reason"] == "loop"
    assert len(q4_gh.upfront_ff) + 2 + len(res_loop_gaad["staged_output"]) == abort_at_len
    assert res_loop_gaad["next_pending"] == []
    assert m_loop_gaad.deep_copy_calls == 0

    # 4. Pruned-vocab guard: when `can_bypass_ff_fn` returns False for a pruned FF token,
    #    `_verify_constrained_mtp_round` delegates to `choose_row_fn` instead of bypassing!
    m_pruned = _DeepCopySpyMatcher(q4_gh.new_matcher())
    assert m_pruned.consume_tokens([t_q, t_h, t_q])
    ff_pruned = take_ff_prefix(m_pruned, stop_ids)
    assert len(ff_pruned) >= 2
    chooser_called: list[int] = []

    def _pruned_choose(row_i: int, _o: list[int]) -> int:
        chooser_called.append(row_i)
        return tok.eos_token_id  # simulates pruned vocab with no cold head returning EOS!

    res_pruned = _verify_constrained_mtp_round(
        m_pruned,
        [t_q],
        [ff_pruned[0]],
        _pruned_choose,
        output_prefix=list(q4_gh.upfront_ff) + [t_q, t_h, t_q],
        remaining=10,
        stop_ids=stop_ids,
        stop_reason_fn=lambda _t: "stop",
        can_bypass_ff_fn=lambda tid: tid != ff_pruned[0],
        ff_splice=True,
    )
    assert chooser_called == [0]
    assert res_pruned["done"] is True
    assert res_pruned["reason"] == "no_valid_token"
    assert res_pruned["ff_bypassed"] == 0

    # 5. Exception-triggered rollback leaves matcher state bit-identical to pre-round oracle
    #    (covering BOTH `_verify_constrained_mtp_round` AND `_verify_ovis_json_gaad_round(ff_splice=False)` with `matcher_consumed > 0`!).
    for fail_on_call in (1, 2):
        m_ex_live = q4_gh.new_matcher()
        m_ex_oracle = m_ex_live.deep_copy()
        calls = [0]

        class _BoomAfterN:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, n: str) -> Any:
                return getattr(self._inner, n)

            def consume_token(self, tid: int) -> bool:
                calls[0] += 1
                if calls[0] == fail_on_call:
                    raise RuntimeError(f"boom_{fail_on_call}")
                return bool(self._inner.consume_token(tid))

        with pytest.raises(RuntimeError, match=f"boom_{fail_on_call}"):
            _verify_constrained_mtp_round(
                _BoomAfterN(m_ex_live),
                [t_q],
                [t_q, t_h],
                lambda r_i, _o: [t_q, t_h, t_q][r_i],
                output_prefix=list(q4_gh.upfront_ff),
                remaining=16,
                stop_ids=stop_ids,
                stop_reason_fn=lambda _t: "stop",
                ff_splice=True,
            )
        _assert_matcher_state_equal(m_ex_live, m_ex_oracle, tok.vocab_size)

    # Also test `_verify_ovis_json_gaad_round(..., ff_splice=False)` raising AFTER consuming token 0 (`matcher_consumed > 0`)!
    m_ovis_unspl = _DeepCopySpyMatcher(gh.new_matcher())
    m_ovis_unspl_oracle = gh.new_matcher()
    ver_unspl = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=tok.vocab_size, json_gram=gh)
    ovis_slot_calls = [0]

    def _boom_on_second_slot(slot_j: int, _cm: Any, _hist: list[int]) -> int:
        ovis_slot_calls[0] += 1
        if ovis_slot_calls[0] == 2:
            raise RuntimeError("ovis_unspliced_slot2_boom")
        return t_q

    with pytest.raises(RuntimeError, match="ovis_unspliced_slot2_boom"):
        _verify_ovis_json_gaad_round(
            ver_unspl,
            m_ovis_unspl,
            [gh.upfront_ff[-1]],
            [(t_q, False), (t_h, False)],
            _boom_on_second_slot,
            emitted_history=list(gh.upfront_ff),
            max_new_tokens=10,
            ff_splice=False,
        )
    assert ovis_slot_calls[0] == 2
    assert m_ovis_unspl.deep_copy_calls == 0
    _assert_matcher_state_equal(m_ovis_unspl, m_ovis_unspl_oracle, tok.vocab_size)


def test_500_random_rollback_vs_deepcopy_equivalence_cpu() -> None:
    """KILL Gate Part A: `500` randomized `rollback(k)` vs `deep_copy()` equivalence checks with `0` state divergence."""
    tok = _RichJsonByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    ws_prof = get_whitespace_profile(ltok)
    stop_ids = frozenset({tok.eos_token_id})
    rng = np.random.default_rng(20261210)

    # Precompile all 22 schemas once so 500 trials execute in well under a second!
    compiled: list[tuple[GrammarHelper, list[int], bool]] = []
    for _name, sch, target_obj, ws_flex in _REPRESENTATIVE_SCHEMAS_22:
        seps = (",", ": ") if not ws_flex else (",", ":")
        gh = GrammarHelper(tok, sch, whitespace_flexible=ws_flex, separators=seps)
        gt_ids = tok.encode(json.dumps(target_obj, separators=seps, ensure_ascii=False))
        compiled.append((gh, gt_ids, ws_flex))

    # Build a SyncMatcher pair (narrow const/enum vs wider std schema) for wrapped SyncMatcher trials.
    std_sync_gh = GrammarHelper(
        tok,
        {
            "type": "object",
            "properties": {"k": {"enum": ["Alice", "LATTE"]}, "v": {"type": "integer"}},
            "required": ["k", "v"],
            "additionalProperties": False,
        },
        whitespace_flexible=False,
        separators=(",", ": "),
    )
    narrow_sync_gh = GrammarHelper(
        tok,
        {
            "type": "object",
            "properties": {"k": {"const": "Alice"}, "v": {"const": 42}},
            "required": ["k", "v"],
            "additionalProperties": False,
        },
        whitespace_flexible=False,
        separators=(",", ": "),
    )
    sync_gt = tok.encode('{"k": "Alice","v": 42}')

    n_trials = 500
    for trial in range(n_trials):
        mode_kind = trial % 3  # 0=raw LLMatcher, 1=WhitespaceGuardedMatcher, 2=SyncMatcher
        if mode_kind == 2:
            gh = narrow_sync_gh
            gt_ids = sync_gt
            raw_k = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, narrow_sync_gh.gram), WhitespaceGuard(32, ws_prof))
            raw_s = WhitespaceGuardedMatcher(llguidance.LLMatcher(ltok, std_sync_gh.gram), WhitespaceGuard(32, ws_prof))
            base_m: Any = SyncMatcher(raw_k, raw_s)
        else:
            gh, gt_ids, _ = compiled[int(rng.integers(0, len(compiled)))]
            raw_m = llguidance.LLMatcher(ltok, gh.gram)
            base_m = (
                WhitespaceGuardedMatcher(raw_m, WhitespaceGuard(32, ws_prof))
                if mode_kind == 1
                else raw_m
            )

        # Advance to a random valid prefix (including 0, mid-object, last-token, and fully stopped!).
        prefix_len = int(rng.integers(0, len(gt_ids) + 1))
        if prefix_len > 0:
            taken_p = base_m.try_consume_tokens(gt_ids[:prefix_len])
            # Re-align prefix_len with actual consumed count.
            prefix_len = int(taken_p)

        # Snapshot oracle via deep_copy() BEFORE wrapping live matcher in Zero-Clone Spy!
        oracle = base_m.deep_copy()
        spy = _DeepCopySpyMatcher(base_m)
        verifier = ZeroCloneGaaDSpeculativeVerifier(stop_ids, vocab_size=tok.vocab_size, json_gram=gh)

        rem_gt = gt_ids[prefix_len:]
        op_choice = int(rng.integers(0, 6))

        if op_choice == 0:
            # Empty-draft & stop-token boundary filtering (`splice_ff` True & False)
            cand = [] if (trial % 2 == 0) else [tok.eos_token_id] + rem_gt[:3]
            _ = _filter_json_safe_drafts(
                spy,
                gh,
                cand,
                vocab_size=tok.vocab_size,
                stop_ids=stop_ids,
                new_to_old=gh.new_to_old,
                splice_ff=bool(trial & 1),
            )
        elif op_choice == 1:
            # Random mix of valid, invalid, and stop tokens through `filter_drafts_with_grammar(splice_ff=True)`
            noisy = list(rem_gt[: int(rng.integers(0, 7))])
            if noisy and int(rng.integers(0, 2)) == 1:
                noisy[int(rng.integers(0, len(noisy)))] = int(rng.choice([0, tok.eos_token_id, tok.vocab_size - 1]))
            _ = filter_drafts_with_grammar(
                noisy,
                spy,
                stop_ids,
                json_gram=gh,
                vocab_size=tok.vocab_size,
                new_to_old=gh.new_to_old,
                splice_ff=True,
                max_total_len=int(rng.integers(0, 16)),
            )
        elif op_choice == 2:
            # OvisOCR `_plan_ovis_json_gaad_drafts` with PLD cursor snapshot/restore
            pld = PromptLookupDrafter(gt_ids, max_k=4)
            pld_before = pld.snapshot_state()
            _ = _plan_ovis_json_gaad_drafts(
                verifier,
                spy,
                gt_ids[:prefix_len],
                pld,
                mode="vision+self",
                k_draft=int(rng.integers(1, 6)),
                rem=int(rng.integers(1, 12)),
                ff_splice=bool(trial & 1),
            )
            if bool(trial & 1):
                assert pld.snapshot_state() == pld_before
        elif op_choice == 3:
            # Qwen4 `_ConstrainedMtpWalker.build_draft` with mixed valid/invalid/EOS candidates
            t3, t2 = build_prompt_ngrams(gt_ids)
            walker = _ConstrainedMtpWalker(
                spy, tok.vocab_size, stop_ids, t3, t2, ff_splice=bool(trial & 1)
            )
            cands = []
            for s in range(4):
                row = [int(rng.integers(0, tok.vocab_size)) for _ in range(4)]
                if s < len(rem_gt):
                    row[int(rng.integers(0, 4))] = rem_gt[s]
                row.append(tok.eos_token_id)
                cands.append(row)
            _ = walker.build_draft(cands, gt_ids[:prefix_len], max_draft=int(rng.integers(0, 5)))
        elif op_choice == 4:
            # Direct random speculative consume + full `rollback(k)` (including across `is_stopped() == True`!)
            spec_len = int(rng.integers(0, len(rem_gt) + 3))
            probe_seq = list(rem_gt[:spec_len]) + [0, tok.eos_token_id]
            k_taken = spy.try_consume_tokens(probe_seq)
            _ = spy.compute_ff_tokens()  # Peek Purity check mid-speculation
            if k_taken > 0:
                # Test split rollback: roll back in 1 or 2 pieces summing to k_taken!
                part1 = int(rng.integers(0, k_taken + 1))
                part2 = k_taken - part1
                if part1 > 0:
                    spy.rollback(part1)
                if part2 > 0:
                    spy.rollback(part2)
        else:
            # Exception-triggered rollback inside `_verify_ovis_json_gaad_round` or `_verify_constrained_mtp_round`!
            if not spy.is_stopped():
                use_splice = bool((trial // 2) & 1)
                pend_arg = [gt_ids[prefix_len - 1]] if prefix_len > 0 else [tok.encode("{")[0]]
                if trial % 2 == 0:
                    try:
                        res_rb = _verify_ovis_json_gaad_round(
                            verifier,
                            spy,
                            pend_arg,
                            [(t, False) for t in rem_gt[:3]],
                            lambda _j, _m, _h: (_ for _ in ()).throw(RuntimeError("injected_rb")),
                            emitted_history=gt_ids[:prefix_len],
                            max_new_tokens=8,
                            ff_splice=use_splice,
                        )
                    except RuntimeError as exc:
                        assert "injected_rb" in str(exc)
                    else:
                        # Only possible when `use_splice=True` bypassed chooser via deterministic FF; roll it back!
                        assert use_splice is True and res_rb["logit_evals"] == 0
                        if res_rb["emitted"]:
                            spy.rollback(len(res_rb["emitted"]))
                else:
                    try:
                        res_rb2 = _verify_constrained_mtp_round(
                            spy,
                            pend_arg,
                            rem_gt[:3],
                            lambda _r, _o: (_ for _ in ()).throw(RuntimeError("injected_rb")),
                            output_prefix=gt_ids[:prefix_len],
                            remaining=8,
                            stop_ids=stop_ids,
                            stop_reason_fn=lambda _t: "stop",
                            ff_splice=use_splice,
                        )
                    except RuntimeError as exc:
                        assert "injected_rb" in str(exc)
                    else:
                        assert use_splice is True and res_rb2["choose_evals"] == 0
                        if res_rb2["staged_output"]:
                            spy.rollback(len(res_rb2["staged_output"]))

        assert spy.deep_copy_calls == 0, f"trial={trial}: zero-clone path called deep_copy()"
        _assert_matcher_state_equal(spy, oracle, tok.vocab_size)

        # Also verify identical validation behavior on 3 random probe tokens (valid + invalid + EOS).
        probe_toks = [tok.eos_token_id, 0]
        if rem_gt:
            probe_toks.append(rem_gt[0])
        for pt in probe_toks:
            assert bool(spy.validate_tokens([pt])) == bool(oracle.validate_tokens([pt]))


def test_ff_splice_policy_t0_default_on_t_gt_0_logprob_audit_and_probe3_scope_fence_cpu() -> None:
    """Verify `arXiv:2605.07698v1` `T=0` default-on / `T>0` & logprob-audit disablement & Probe #3 Scope Fence."""
    # 1. OvisOCR FF-splice policy (aligned with `_resolve_mtp_ff_splice`)
    assert _resolve_ovis_ff_splice(None, temperature=0.0, conf_mode="auto") is True
    assert _resolve_ovis_ff_splice(None, temperature=0.0, conf_mode="off") is True
    assert _resolve_ovis_ff_splice(None, temperature=0.0, conf_mode="on") is False
    assert _resolve_ovis_ff_splice(False, temperature=0.0, conf_mode="auto") is False
    assert _resolve_ovis_ff_splice(True, temperature=0.0, conf_mode="on") is True
    # On T > 0: auto-disables across all confidence modes unless explicitly opted in.
    assert _resolve_ovis_ff_splice(None, temperature=0.7, conf_mode="on") is False
    assert _resolve_ovis_ff_splice(None, temperature=0.7, conf_mode="auto") is False
    assert _resolve_ovis_ff_splice(None, temperature=0.7, conf_mode="off") is False
    assert _resolve_ovis_ff_splice(False, temperature=0.7, conf_mode="off") is False
    assert _resolve_ovis_ff_splice(True, temperature=0.7, conf_mode="on") is True

    # 2. Qwen4 MTP FF-splice policy
    assert _resolve_mtp_ff_splice(None, temperature=0.0, telemetry=None) is True
    assert _resolve_mtp_ff_splice(False, temperature=0.0, telemetry=None) is False
    assert _resolve_mtp_ff_splice(None, temperature=0.6, telemetry=None) is False
    assert _resolve_mtp_ff_splice(None, temperature=0.0, telemetry=()) is False
    assert _resolve_mtp_ff_splice(True, temperature=0.6, telemetry=None) is True

    # 3. Locally-projected `T > 0` parity on deterministic FF slots:
    #    on every forced FF slot, `pick_valid_token(temperature=0.8)` draws the unique forced token
    #    with probability 1.0, while `ff_splice=False` evaluates logits on every slot for exact auditing!
    tok = _RichJsonByteLevelTokenizer()
    ltok = tok.llguidance_tokenizer()
    stop_ids = frozenset({tok.eos_token_id})
    sch = {
        "type": "object",
        "properties": {"k": {"const": "Alice"}, "v": {"const": 7}},
        "required": ["k", "v"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, sch, whitespace_flexible=False, separators=(",", ": "))
    ff_all = list(gh.upfront_ff)
    assert len(ff_all) >= 6

    m_t_gt_0 = llguidance.LLMatcher(ltok, gh.gram)
    rng = np.random.default_rng(123)
    sampled_ids: list[int] = []
    for _ in range(len(ff_all)):
        rand_logits = rng.normal(0.0, 5.0, size=(tok.vocab_size,)).astype(np.float32)
        picked, _ = gh.pick_valid_token(
            m_t_gt_0, rand_logits, int(np.argmax(rand_logits)), temperature=0.8, top_p=0.9, rng=rng
        )
        assert m_t_gt_0.consume_token(picked)
        sampled_ids.append(int(picked))
    assert sampled_ids == ff_all
    assert m_t_gt_0.is_stopped() and m_t_gt_0.is_accepting()

    # 4. Probe #3 Scope Fence: verify neither Qwen4GrammarHelper nor OvisOCR enables Gemma-4's Tier-A CanonBPE mask!
    q4_helper = Qwen4GrammarHelper(
        tok, sch, np.arange(tok.vocab_size, dtype=np.int32), eos_token_id=tok.eos_token_id
    )
    assert q4_helper.canon_bpe_tier_a is False
    assert getattr(q4_helper, "_canon_bpe_profile", None) is None

    import fast_ocr.ovis_engine as ovis_mod
    import fast_qwen4.grammar as q4_gram_mod
    import fast_qwen4.mtp as q4_mtp_mod

    for mod in (ovis_mod, q4_gram_mod, q4_mtp_mod):
        src = inspect.getsource(mod)
        assert "canon_bpe_tier_a" not in src
        assert "CanonBPEGuardedMatcher" not in src
        assert "get_canon_bpe_profile" not in src


class _NpArray(np.ndarray):
    """Pure-NumPy array stand-in supporting `.astype(dtype)` and `.item()` without MLX execution."""

    def astype(self, dtype: Any, *args: Any, **kwargs: Any) -> Any:
        np_dt = np.float32 if dtype in ("float32", np.float32) else (np.int32 if dtype in ("int32", np.int32) else dtype)
        return np.asarray(self, dtype=np_dt).view(_NpArray)


class _PureNumpyMxShim:
    """Zero-MLX pure-NumPy drop-in shim for testing `ovis_engine.ocr_image` and `mtp.run_decode_mtp` on CPU."""

    int32 = np.int32
    float32 = np.float32
    bfloat16 = np.float32

    @staticmethod
    def array(obj: Any, dtype: Any = None) -> _NpArray:
        return np.asarray(obj, dtype=dtype).view(_NpArray)

    @staticmethod
    def arange(start: int, stop: int | None = None, step: int = 1, dtype: Any = np.int32) -> _NpArray:
        if stop is None:
            arr = np.arange(start, dtype=dtype)
        else:
            arr = np.arange(start, stop, step, dtype=dtype)
        return arr.view(_NpArray)

    @staticmethod
    def stack(arrs: Sequence[Any], axis: int = 0) -> _NpArray:
        return np.stack([np.asarray(a) for a in arrs], axis=axis).view(_NpArray)

    @staticmethod
    def concatenate(arrs: Sequence[Any], axis: int = 0) -> _NpArray:
        return np.concatenate([np.asarray(a) for a in arrs], axis=axis).view(_NpArray)

    @staticmethod
    def take(arr: Any, idx: Any, axis: int = 0) -> _NpArray:
        return np.take(np.asarray(arr), np.asarray(idx), axis=axis).view(_NpArray)

    @staticmethod
    def eval(*_args: Any, **_kwargs: Any) -> None:
        return None

    @staticmethod
    def async_eval(*_args: Any, **_kwargs: Any) -> None:
        return None

    @staticmethod
    def clear_cache() -> None:
        return None

    @staticmethod
    def get_peak_memory() -> int:
        return 0


def test_ovis_ocr_image_end_to_end_gaad_zero_clone_and_ff_splice_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive real `FastOvisOCREngine.ocr_image` end-to-end with pure-NumPy fakes (ZERO MLX execution)."""
    from pathlib import Path
    from PIL import Image

    import fast_ocr.ovis_engine as ovis_mod
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_ocr.preprocess import QwenVisionInputs
    from fast_ocr.types import OCRBox, OCRLine, OCRResult

    tok = _RichJsonByteLevelTokenizer()
    sch = {
        "type": "object",
        "properties": {
            "item": {"type": "string"},
            "price": {"type": "number"},
            "status": {"enum": ["PAID", "DUE"]},
        },
        "required": ["item", "price", "status"],
        "additionalProperties": False,
    }
    gt_obj = {"item": "LATTE", "price": 5.5, "status": "PAID"}
    gt_str = json.dumps(gt_obj, separators=(",", ":"))
    gt_ids = tok.encode(gt_str)
    logits_fn = _make_scripted_logits_fn(gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=4242)

    class _FakeKVCache:
        def __init__(self) -> None:
            self.offset = 0
            self.tokens: list[int] = []

        def rewind_to(self, pos: int) -> None:
            assert 0 <= pos <= self.offset
            self.offset = int(pos)
            del self.tokens[pos:]

    class _FakeDeltaCache:
        def __init__(self) -> None:
            self.offset = 0
            self.tokens: list[int] = []
            self.record_verify_trace = False
            self._verify_trace: int | None = None
            self._tree_wy_pending = None
            self.rollbacks = 0
            self.full_commits = 0

        def commit_full_accepted(self, _conv_k: int) -> None:
            self.full_commits += 1
            self._verify_trace = None
            self.record_verify_trace = False

        def rollback_to_accepted(self, accepted: int, _conv_k: int) -> None:
            assert self._verify_trace is not None
            self.rollbacks += 1
            new_off = self._verify_trace + int(accepted)
            self.offset = new_off
            del self.tokens[new_off:]
            self._verify_trace = None
            self.record_verify_trace = False

        def eval_arrays(self) -> list[Any]:
            return []

    class _FakeOvisLM:
        def __init__(self) -> None:
            self.vocab_n = tok.vocab_size
            self.has_full_vocab_fallback = False
            self.cfg = type("Cfg", (), {"rot_dims": 8, "rope_theta": 10000.0, "head_dim": 64, "hidden_size": 16, "linear_conv_kernel_dim": 4})()
            self.forward_lens: list[int] = []
            self.prompt_len: int | None = None
            self.expected_gt: list[int] = list(gt_ids)
            self.active_logits_fn = logits_fn
            self.active_new_to_old: np.ndarray | None = None

        def embed_tokens(self, arr: Any) -> _NpArray:
            a = np.asarray(arr)
            return np.zeros((a.shape[0], a.shape[1], 16), dtype=np.float32).view(_NpArray)

        def forward_hidden(self, inp: Any = None, cache: Any = None, **kwargs: Any) -> _NpArray:
            if "inputs_embeds" in kwargs and kwargs["inputs_embeds"] is not None:
                t_len = int(np.asarray(kwargs["inputs_embeds"]).shape[1])
                self.prompt_len = t_len
                fed_toks = [-1] * t_len
            else:
                fed_toks = [int(x) for x in np.asarray(inp).reshape(-1).tolist()]
                t_len = len(fed_toks)
                self.forward_lens.append(t_len)
            prev_off = int(cache[0].offset)
            for entry in cache:
                if isinstance(entry, _FakeDeltaCache) and entry.record_verify_trace:
                    entry._verify_trace = prev_off
                entry.offset += t_len
                entry.tokens.extend(fed_toks)
            # Encode generated-token count `pos` AND verify prefix token consistency on non-draft positions!
            assert self.prompt_len is not None
            h = np.zeros((1, t_len, 16), dtype=np.float32)
            for j in range(t_len):
                gen_pos = (prev_off + j + 1) - self.prompt_len
                # Record hash of fed history in channel 1 so mismatched draft prefixes change logits!
                hist_slice = cache[0].tokens[self.prompt_len : prev_off + j + 1]
                prefix_ok = hist_slice == self.expected_gt[: len(hist_slice)]
                h[0, j, 0] = float(gen_pos)
                h[0, j, 1] = 1.0 if prefix_ok else -1.0
            return h.view(_NpArray)

        def project_logits(self, hidden: Any, full_vocab: bool = False) -> _NpArray:
            h = np.asarray(hidden)
            b, t, _ = h.shape
            out = np.zeros((b, t, tok.vocab_size), dtype=np.float32)
            for j in range(t):
                pos = max(0, int(round(float(h[0, j, 0]))))
                if float(h[0, j, 1]) < 0.0:
                    # Corrupted prefix -> shift logits deterministically so wrong inputs cannot hide!
                    out[0, j] = np.full((tok.vocab_size,), -5.0, dtype=np.float32)
                    out[0, j, tok.eos_token_id] = 9.0
                else:
                    out[0, j] = self.active_logits_fn([0] * pos)
            if not full_vocab and self.active_new_to_old is not None:
                out = out[:, :, self.active_new_to_old]
            return out.view(_NpArray)

    monkeypatch.setattr(ovis_mod, "mx", _PureNumpyMxShim)
    monkeypatch.setattr(ovis_mod, "GrowingKVCache", _FakeKVCache)
    monkeypatch.setattr(ovis_mod, "DeltaSlotCache", _FakeDeltaCache)
    monkeypatch.setattr(
        ovis_mod,
        "gpu_argmax_nan",
        lambda l2d: np.argmax(np.asarray(l2d), axis=-1).astype(np.int32).view(_NpArray),
    )
    monkeypatch.setattr(
        ovis_mod,
        "gpu_argmax_conf",
        lambda l2d: (
            np.argmax(np.asarray(l2d), axis=-1).astype(np.int32).view(_NpArray),
            np.zeros((np.asarray(l2d).shape[0], 3), dtype=np.float32).view(_NpArray),
        ),
    )
    monkeypatch.setattr(
        ovis_mod,
        "build_qwen_vision_inputs",
        lambda _img, **_kw: QwenVisionInputs(
            pixel_values=np.zeros((1, 4, 4, 3), dtype=np.float32),
            grid_thw=(1, 4, 4),
            resized_height=56,
            resized_width=56,
            num_visual_tokens=4,
        ),
    )
    monkeypatch.setattr(
        ovis_mod,
        "compute_mrope_positions",
        lambda prompt_ids, **_kw: (np.zeros((3, 1, len(prompt_ids)), dtype=np.int32), 0),
    )
    monkeypatch.setattr(
        ovis_mod,
        "precompute_mrope_trig",
        lambda pos_3d, **_kw: (
            np.zeros((1, 1, pos_3d.shape[2], 8), dtype=np.float32).view(_NpArray),
            np.zeros((1, 1, pos_3d.shape[2], 8), dtype=np.float32).view(_NpArray),
        ),
    )

    caches_created: list[list[Any]] = []

    def _fake_make_cache(*_a: Any, **_kw: Any) -> list[Any]:
        c = [_FakeKVCache(), _FakeDeltaCache()]
        caches_created.append(c)
        return c

    monkeypatch.setattr(ovis_mod, "_make_hybrid_cache", _fake_make_cache)

    spies_created: list[_DeepCopySpyMatcher] = []
    orig_gh_cls = GrammarHelper

    class _SpyGrammarHelper(orig_gh_cls):
        def new_matcher(self) -> Any:
            s = _DeepCopySpyMatcher(super().new_matcher())
            spies_created.append(s)
            return s

    monkeypatch.setattr(ovis_mod, "GrammarHelper", _SpyGrammarHelper)

    class _StubVision:
        spatial_merge_size = 2

        def __call__(self, _px: Any, _grid: Any) -> _NpArray:
            return np.zeros((4, 16), dtype=np.float32).view(_NpArray)

    lm = _FakeOvisLM()
    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = Path("toy-ovis")
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    eng.output_format = "raw"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.deskew = "off"
    eng.drop_white_patches = False
    eng.speculative = "vision+self"
    eng.draft_k = 4
    eng.prefill_chunk_size = 0
    eng.max_tokens = 128
    eng.auto_loop_recover = False
    eng.loop_breaker = False
    eng.collect_logprob_confidence = "off"
    eng.script_head_routing = False
    eng.kv_i8 = False
    eng.gdn_state_mode = "fp32"
    eng.image_token_id = 2
    eng.vision_start_token_id = 0
    eng.vision_end_token_id = 1
    eng.video_token_id = 0
    eng.tokenizer = tok  # type: ignore[assignment]
    eng.vocab_remap = None  # type: ignore[assignment]
    eng._new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng.vision_model = _StubVision()  # type: ignore[assignment]
    eng.lm = lm  # type: ignore[assignment]
    eng._vision_prepass = None
    eng._build_prompt_ids = lambda num_vis, _inst: [0, 0] + ([2] * num_vis) + [0, 0]  # type: ignore[method-assign]

    pre_vis = OCRResult(
        text=gt_str,
        raw_text=gt_str,
        backend_used="apple-vision",
        lines=(OCRLine(text=gt_str, confidence=0.99, box=OCRBox(0.1, 0.2, 0.9, 0.3)),),
    )
    img = Image.new("RGB", (64, 64), (255, 255, 255))

    # A. Baseline: speculative="off", ff_splice=False (pure un-spliced step-by-step greedy!)
    res_base = eng.ocr_image(img, schema=sch, speculative="off", ff_splice=False, pre_analysis=pre_vis)
    # B. GaaD default: speculative="vision+self", ff_splice=None (auto-on for T=0!)
    lm.forward_lens.clear()
    res_gaad = eng.ocr_image(img, schema=sch, speculative="vision+self", pre_analysis=pre_vis)
    gaad_fwd_lens = list(lm.forward_lens)
    # C. Zero-clone un-spliced speculative: speculative="vision+self", ff_splice=False
    res_unspliced_spec = eng.ocr_image(
        img, schema=sch, speculative="vision+self", ff_splice=False, pre_analysis=pre_vis
    )

    assert res_base.raw_text == gt_str
    assert res_gaad.raw_text == res_base.raw_text
    assert res_unspliced_spec.raw_text == res_base.raw_text
    assert res_gaad.timings.drafted_tokens > 0
    assert res_gaad.timings.accepted_draft_tokens > 0
    assert res_gaad.timings.verify_passes > 0
    assert max(gaad_fwd_lens) >= 3  # multi-token pending + drafts in single pass!
    assert all(s.deep_copy_calls == 0 for s in spies_created)
    assert json.loads(res_gaad.raw_text) == gt_obj

    # D. P1 #5 regression: `OCRPLDDrafter._cursor` & `_self_indexed_upto` advance monotonically (never frozen at 0)!
    drafters_created: list[Any] = []
    orig_pld_cls = ovis_mod.OCRPLDDrafter

    class _SpyPLD(orig_pld_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            drafters_created.append(self)

    monkeypatch.setattr(ovis_mod, "OCRPLDDrafter", _SpyPLD)
    res_pld_track = eng.ocr_image(img, schema=sch, speculative="vision+self", pre_analysis=pre_vis)
    assert res_pld_track.raw_text == gt_str
    assert len(drafters_created) == 1
    assert drafters_created[0]._self_indexed_upto > 0
    assert drafters_created[0]._cursor > 0

    # E. All-constant schema under `ff_splice=False` rolls back `upfront_ff` from `is_stopped() == True` cleanly!
    const_sch = {
        "type": "object",
        "properties": {"ok": {"const": True}, "ver": {"const": 1}},
        "required": ["ok", "ver"],
        "additionalProperties": False,
    }
    const_str = '{"ok":true,"ver":1}'
    const_ids = tok.encode(const_str)
    lm.expected_gt = list(const_ids)
    lm.active_logits_fn = _make_scripted_logits_fn(const_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=4243)
    res_const_off = eng.ocr_image(img, schema=const_sch, speculative="off", ff_splice=False, pre_analysis=pre_vis)
    res_const_on = eng.ocr_image(img, schema=const_sch, speculative="vision+self", ff_splice=True, pre_analysis=pre_vis)
    assert res_const_off.raw_text == const_str
    assert res_const_on.raw_text == const_str

    # F. P1 #4 regression: pruned-vocab (`_old_to_new[ftok] == -1`, `has_full_vocab_fallback=False`) exact parity!
    lm.expected_gt = list(gt_ids)
    lm.active_logits_fn = logits_fn
    price_tok = tok.encode("price")[0]
    pruned_old_to_new = np.arange(tok.vocab_size, dtype=np.int32)
    pruned_old_to_new[price_tok] = -1
    pruned_new_to_old = np.array([i for i in range(tok.vocab_size) if i != price_tok], dtype=np.int32)
    # Remap remaining positions densely in old_to_new
    for new_i, old_i in enumerate(pruned_new_to_old):
        pruned_old_to_new[int(old_i)] = new_i
    orig_n2o, orig_o2n = eng._new_to_old, eng._old_to_new
    try:
        eng._new_to_old = pruned_new_to_old
        eng._old_to_new = pruned_old_to_new
        lm.active_new_to_old = pruned_new_to_old
        lm.has_full_vocab_fallback = False
        res_pruned_base = eng.ocr_image(img, schema=sch, speculative="off", ff_splice=False, pre_analysis=pre_vis)
        res_pruned_gaad = eng.ocr_image(img, schema=sch, speculative="vision+self", ff_splice=True, pre_analysis=pre_vis)
        assert res_pruned_gaad.raw_text == res_pruned_base.raw_text
        assert "price" not in res_pruned_gaad.raw_text
    finally:
        eng._new_to_old = orig_n2o
        eng._old_to_new = orig_o2n
        lm.active_new_to_old = None

    # G. Exception rollback inside `ocr_image` GaaD verify unwinds cache AND matcher cleanly:
    #    (G1) failure inside `_verify_ovis_json_gaad_round` AND (G2) failure AFTER verify returns (`gaad_emitted_n > 0`)!
    caches_before_ex = len(caches_created)
    spies_before_ex = len(spies_created)
    orig_verify_fn = ovis_mod._verify_ovis_json_gaad_round

    def _boom_verify(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("ovis_gaad_verify_boom")

    monkeypatch.setattr(ovis_mod, "_verify_ovis_json_gaad_round", _boom_verify)
    with pytest.raises(RuntimeError, match="ovis_gaad_verify_boom"):
        eng.ocr_image(img, schema=sch, speculative="vision+self", ff_splice=True, pre_analysis=pre_vis)
    monkeypatch.setattr(ovis_mod, "_verify_ovis_json_gaad_round", orig_verify_fn)
    ex_cache = caches_created[caches_before_ex]
    assert ex_cache[0].offset == ex_cache[1].offset
    assert ex_cache[1].record_verify_trace is False
    assert ex_cache[1]._verify_trace is None
    assert spies_created[spies_before_ex].deep_copy_calls == 0

    # G2: Post-verify failure in cache commit/rewind (`gaad_emitted_n > 0`) rolls back `json_matcher`!
    caches_before_g2 = len(caches_created)
    spies_before_g2 = len(spies_created)
    pre_verify_masks: list[np.ndarray] = []
    orig_commit_full = _FakeDeltaCache.commit_full_accepted
    orig_rb_acc = _FakeDeltaCache.rollback_to_accepted

    def _spy_verify_capture(ver: Any, jm: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        pre_verify_masks.append(_mask_u32(jm, tok.vocab_size).copy())
        return orig_verify_fn(ver, jm, *args, **kwargs)

    def _boom_cache_commit(self: Any, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("post_verify_cache_boom")

    monkeypatch.setattr(ovis_mod, "_verify_ovis_json_gaad_round", _spy_verify_capture)
    monkeypatch.setattr(_FakeDeltaCache, "commit_full_accepted", _boom_cache_commit)
    monkeypatch.setattr(_FakeDeltaCache, "rollback_to_accepted", _boom_cache_commit)
    with pytest.raises(RuntimeError, match="post_verify_cache_boom"):
        eng.ocr_image(img, schema=sch, speculative="vision+self", ff_splice=True, pre_analysis=pre_vis)
    monkeypatch.setattr(ovis_mod, "_verify_ovis_json_gaad_round", orig_verify_fn)
    monkeypatch.setattr(_FakeDeltaCache, "commit_full_accepted", orig_commit_full)
    monkeypatch.setattr(_FakeDeltaCache, "rollback_to_accepted", orig_rb_acc)
    assert pre_verify_masks
    spy_g2 = spies_created[spies_before_g2]
    assert spy_g2.deep_copy_calls == 0
    assert np.array_equal(_mask_u32(spy_g2, tok.vocab_size), pre_verify_masks[-1])

    # H. P1-1 regression: long `>= 20`-token FF key keeps EVERY forward pass `<= _OVIS_GAAD_MAX_VERIFY_SEQ` (16)!
    long_sch = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "extremely_long_forced_json_key_name_exceeding_sixteen_tokens": {"type": "integer"},
            "b": {"type": "string"},
        },
        "required": ["a", "extremely_long_forced_json_key_name_exceeding_sixteen_tokens", "b"],
        "additionalProperties": False,
    }
    long_obj = {"a": "x", "extremely_long_forced_json_key_name_exceeding_sixteen_tokens": 9, "b": "y"}
    long_str = json.dumps(long_obj, separators=(",", ":"))
    long_ids = tok.encode(long_str)
    lm.expected_gt = list(long_ids)
    lm.active_logits_fn = _make_scripted_logits_fn(long_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=4244)
    long_vis = OCRResult(
        text=long_str,
        raw_text=long_str,
        backend_used="apple-vision",
        lines=(OCRLine(text=long_str, confidence=0.99, box=OCRBox(0.1, 0.2, 0.9, 0.3)),),
    )
    lm.forward_lens.clear()
    res_long_gaad = eng.ocr_image(img, schema=long_sch, speculative="vision+self", ff_splice=True, pre_analysis=long_vis)
    assert res_long_gaad.raw_text == long_str
    assert lm.forward_lens and max(lm.forward_lens) <= _OVIS_GAAD_MAX_VERIFY_SEQ

    # I. P2-1 regression: repeated n-gram vision corpus NEVER drifts `drafter._cursor` backward!
    rep_corpus = [50, 51, 52] * 80  # hits of (50, 51) at 0, 3, 6, ..., 237
    pld_rep = PromptLookupDrafter(rep_corpus, max_k=4)
    pld_rep._cursor = 200
    _sync_pld_committed_state(pld_rep, [10, 11, 50, 51], mode="vision+self")
    assert pld_rep._cursor == 200  # `_sync_pld_committed_state` never drags `_cursor` backward!
    _advance_pld_cursor_committed(pld_rep, [10, 11, 50, 51], mode="vision+self")
    assert pld_rep._cursor >= 200  # strictly monotonic forward!

    # J. P2-2 regression: `upfront_ff` containing trailing stop token at exact `tok_cap` sets `hit_eos=False` (`hit_length=True`)!
    class _UpfrontStopGH(orig_gh_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.upfront_ff = [tok.encode("{")[0], tok.encode('"')[0], tok.eos_token_id]

        def new_matcher(self) -> Any:
            m = llguidance.LLMatcher(self.ltok, self.gram)
            m.consume_tokens(self.upfront_ff[:2])
            return _DeepCopySpyMatcher(m)

    monkeypatch.setattr(ovis_mod, "GrammarHelper", _UpfrontStopGH)
    lm.expected_gt = list(gt_ids)
    lm.active_logits_fn = logits_fn
    res_cap_up = eng.ocr_image(img, schema=sch, speculative="off", max_tokens=2, ff_splice=True, pre_analysis=pre_vis)
    assert res_cap_up.raw_text == '{"'
    assert res_cap_up.timings.generated_tokens == 2
    assert res_cap_up.finish_reason == "length"
    res_stop_up = eng.ocr_image(img, schema=sch, speculative="off", max_tokens=3, ff_splice=True, pre_analysis=pre_vis)
    assert res_stop_up.raw_text == '{"'
    assert res_stop_up.timings.generated_tokens == 3  # 2 decoded tokens + 1 stop token (`hit_eos=True`)
    assert res_stop_up.finish_reason == "stop"
    monkeypatch.setattr(ovis_mod, "GrammarHelper", _SpyGrammarHelper)

    # K. P2-3 regression: `ocr_images([img, img], schema=sch, ff_splice=False)` routes through exact un-spliced B=1 path!
    batched_called = [False]
    monkeypatch.setattr(
        ovis_mod,
        "batched_multimodal_generate",
        lambda *_a, **_kw: batched_called.__setitem__(0, True),
    )
    res_b2_off = eng.ocr_images(
        [img, img],
        schema=sch,
        speculative="off",
        ff_splice=False,
        batch_size=2,
        pre_analyses=[pre_vis, pre_vis],
    )
    assert batched_called[0] is False
    assert [r.raw_text for r in res_b2_off] == [gt_str, gt_str]

    # Verify `_filter_json_safe_drafts` backward-compat (`splice_ff=False`) vs `splice_ff=True`!
    gh_chk = GrammarHelper(tok, sch, whitespace_flexible=False, separators=(",", ": "))
    m_chk = _DeepCopySpyMatcher(gh_chk.new_matcher())
    # Advance through opening `"` + `"LATTE"` then test drafts starting at closing `"` -> triggers FF `","price": `!
    t_q = tok.encode('"')[0]
    t_latte = tok.encode("LATTE")[0]
    assert m_chk.consume_tokens([t_q, t_latte])
    assert _filter_json_safe_drafts(
        m_chk, gh_chk, [t_q, tok.encode("5")[0]], vocab_size=tok.vocab_size, stop_ids=tok.stop_token_ids, new_to_old=gh_chk.new_to_old
    ) == []  # default splice_ff=False preserves legacy stop-before-FF semantics
    spliced = _filter_json_safe_drafts(
        m_chk,
        gh_chk,
        [t_q, tok.encode("5")[0]],
        vocab_size=tok.vocab_size,
        stop_ids=tok.stop_token_ids,
        new_to_old=gh_chk.new_to_old,
        splice_ff=True,
    )
    assert tok.decode(spliced).startswith('","price": 5')
    assert m_chk.deep_copy_calls == 0


def test_qwen4_run_decode_mtp_end_to_end_gaad_multi_pending_and_flush_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive real `fast_qwen4.mtp.run_decode_mtp` end-to-end with pure-NumPy fakes (ZERO MLX execution)."""
    import threading
    from types import SimpleNamespace

    import fast_qwen4.mtp as mtp_mod
    from fast_qwen4.mtp import MtpCircuitBreakerConfig, _MtpDraftTracker, run_decode_mtp
    from fast_qwen4.rolling import Qwen4B1State

    tok = _RichJsonByteLevelTokenizer()
    sch = {
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "very_long_second_forced_key": {"type": "integer"},
            "c": {"enum": ["yes", "no"]},
        },
        "required": ["a", "very_long_second_forced_key", "c"],
        "additionalProperties": False,
    }
    helper = Qwen4GrammarHelper(
        tok,
        sch,
        np.arange(tok.vocab_size, dtype=np.int32),
        whitespace_flexible=None,
        eos_token_id=tok.eos_token_id,
    )
    gt_obj = {"a": "hi", "very_long_second_forced_key": 42, "c": "yes"}
    gt_str = json.dumps(gt_obj, separators=helper.separators)
    gt_ids = tok.encode(gt_str)
    prompt_ids = tok.encode("Extract:")
    logits_fn = _make_scripted_logits_fn(gt_ids, vocab_size=tok.vocab_size, eos_id=tok.eos_token_id, seed=9090)

    monkeypatch.setattr(mtp_mod, "mx", _PureNumpyMxShim)

    class _FakeQsaCache:
        def __init__(self, cap: int) -> None:
            self.cap = int(cap)
            self.offsets = [0]
            self.left_padding = [0]
            self.tokens: list[int] = []
            self.rotary_positions: list[int] = []

        def trim(self, drop: int, slot_ids: tuple[int, ...] = (0,)) -> tuple[int, ...]:
            _ = slot_ids
            d = int(drop)
            assert 0 <= d <= self.offsets[0]
            self.offsets[0] -= d
            if d > 0:
                del self.rotary_positions[-d:]
            return (d,)

    monkeypatch.setattr(mtp_mod, "BatchQSAKVCache", _FakeQsaCache)

    class _FakeMtpHead:
        def __init__(self) -> None:
            self.size = tok.vocab_size
            self.sample_indices: np.ndarray | None = None
            self.old_to_new: np.ndarray | None = None

        def __call__(self, x: Any) -> _NpArray:
            pos = max(0, int(round(float(np.asarray(x).reshape(-1)[0]))))
            lg = logits_fn([0] * pos)
            if self.sample_indices is not None:
                lg = lg[self.sample_indices]
            return lg.view(_NpArray)

    class _FakeMtpModule:
        def __init__(self, force_wrong_draft: bool = False) -> None:
            self.force_wrong_draft = force_wrong_draft

        def make_cache(self, capacity: int, batch_size: int = 1, dtype: Any = None) -> _FakeQsaCache:
            _ = (batch_size, dtype)
            return _FakeQsaCache(capacity)

        def __call__(self, emb: Any, streams: Any, cache: _FakeQsaCache | None = None, position_ids: Any = None) -> tuple[_NpArray, _NpArray]:
            t = int(np.asarray(emb).shape[1])
            pos_arr = np.asarray(position_ids, dtype=np.int32).reshape(-1)
            if cache is not None:
                # Assert P0 #2 invariant: MTP tracker rotary positions MUST be strictly contiguous (zero holes!).
                for rp in pos_arr.tolist():
                    if cache.rotary_positions:
                        assert int(rp) == cache.rotary_positions[-1] + 1, (
                            f"MTP tracker rotary hole! prev={cache.rotary_positions[-1]}, got={rp}"
                        )
                    cache.rotary_positions.append(int(rp))
                cache.offsets[0] += t
            # Encode predicted output position from `position_ids` (MTP pos `p - 1` predicts output at `p + 1 - len(prompt_ids)`!)
            out = np.zeros((1, t, 8), dtype=np.float32)
            for j in range(t):
                gen_pos = int(pos_arr[j]) + 2 - len(prompt_ids)
                out[0, j, 0] = float(-999 if self.force_wrong_draft else gen_pos)
            return out.view(_NpArray), out.view(_NpArray)

    class _FakeTx:
        def __init__(self, cache: Any, pre_off: int, t: int) -> None:
            self.cache = cache
            self.pre_off = pre_off
            self.t = t

        def commit(self, keep_c: int, _committed: Any = None) -> None:
            new_off = self.pre_off + int(keep_c)
            self.cache.layers[0].offsets[0] = new_off
            del self.cache.layers[0].tokens[new_off:]

        def rollback(self) -> None:
            self.cache.layers[0].offsets[0] = self.pre_off
            del self.cache.layers[0].tokens[self.pre_off:]

    class _FakeQwen4Model:
        def __init__(self, *, force_wrong_draft: bool = False) -> None:
            self.config = SimpleNamespace(vocab_size=tok.vocab_size, hidden_size=8)
            self.layers: list[Any] = []
            self.sample_indices = None
            self._cold_lm_head = None
            self.lm_head = _FakeMtpHead()
            self.mtp = _FakeMtpModule(force_wrong_draft=force_wrong_draft)
            self.verify_lens: list[int] = []
            self.forward_streams_calls = 0

        def _activation_dtype(self) -> Any:
            return np.float32

        def embed_tokens(self, arr: Any) -> _NpArray:
            a = np.asarray(arr)
            return np.zeros((a.shape[0], a.shape[1], 8), dtype=np.float32).view(_NpArray)

        def hyper_connection_mixer(self, streams: Any, exact: bool = True) -> _NpArray:
            _ = exact
            return np.asarray(streams, dtype=np.float32).view(_NpArray)

        def forward_streams(self, inputs: Any, cache: Any, position_ids: Any = None, **_kw: Any) -> _NpArray:
            # P0 #1 guard: multi-token flushes MUST use exact `forward_verify_mtp`, never non-exact `forward_streams`!
            self.forward_streams_calls += 1
            raise AssertionError("run_decode_mtp must use exact forward_verify_mtp, not non-exact forward_streams")

        def forward_hidden(self, inputs: Any, cache: Any, position_ids: Any = None, **_kw: Any) -> _NpArray:
            fed = [int(x) for x in np.asarray(inputs).reshape(-1).tolist()]
            t = len(fed)
            assert t == 1, "P0 #1 guard: multi-token forward_hidden in tail breaks 0.0 ULP exactness!"
            cache.layers[0].offsets[0] += t
            cache.layers[0].tokens.extend(fed)
            pos_arr = np.asarray(position_ids, dtype=np.int32).reshape(-1)
            out = np.zeros((1, t, 8), dtype=np.float32)
            gen_pos = int(pos_arr[0]) + 1 - len(prompt_ids)
            hist_slice = cache.layers[0].tokens[len(prompt_ids) :]
            out[0, 0, 0] = float(gen_pos)
            out[0, 0, 1] = 1.0 if hist_slice == gt_ids[: len(hist_slice)] else -1.0
            return out.view(_NpArray)

        def forward_verify_mtp(self, inputs: Any, cache: Any, position_ids: Any = None, exact_order: bool = True, **_kw: Any) -> tuple[tuple[_NpArray, _NpArray], _NpArray, _FakeTx]:
            fed = [int(x) for x in np.asarray(inputs).reshape(-1).tolist()]
            t = len(fed)
            max_r = 5 if exact_order else 32
            assert 1 <= t <= max_r, f"forward_verify_mtp R={t} out of [1, {max_r}]"
            self.verify_lens.append(t)
            pre_off = int(cache.layers[0].offsets[0])
            cache.layers[0].offsets[0] = pre_off + t
            cache.layers[0].tokens.extend(fed)
            pos_arr = np.asarray(position_ids, dtype=np.int32).reshape(-1)
            streams = np.zeros((1, t, 8), dtype=np.float32)
            am = np.zeros((1, t), dtype=np.int32)
            for j in range(t):
                gen_pos = int(pos_arr[j]) + 1 - len(prompt_ids)
                hist_slice = cache.layers[0].tokens[len(prompt_ids) : pre_off + j + 1]
                prefix_ok = hist_slice == gt_ids[: len(hist_slice)]
                streams[0, j, 0] = float(gen_pos)
                streams[0, j, 1] = 1.0 if prefix_ok else -1.0
                if prefix_ok:
                    lg_v = logits_fn([0] * max(0, gen_pos))
                    if self.sample_indices is not None:
                        am[0, j] = int(np.argmax(lg_v[self.sample_indices]))
                    else:
                        am[0, j] = int(np.argmax(lg_v))
                else:
                    eos_o2n = self.lm_head.old_to_new
                    am[0, j] = (
                        int(eos_o2n[tok.eos_token_id])
                        if eos_o2n is not None and int(eos_o2n[tok.eos_token_id]) >= 0
                        else tok.eos_token_id
                    )
            tx = _FakeTx(cache, pre_off, t)
            return (streams.view(_NpArray), streams.view(_NpArray)), am.view(_NpArray), tx

    def _fake_topk_row(row_vec: Any, lm_head: Any, k: int = 16) -> _NpArray:
        pos = int(round(float(np.asarray(row_vec).reshape(-1)[0])))
        s_idx = getattr(lm_head, "sample_indices", None)
        o2n = getattr(lm_head, "old_to_new", None)
        if pos < 0:
            # Deliberately wrong draft candidates to force mismatches & post-mismatch FF splicing!
            wrong = [tok.encode("Z")[0], tok.encode("Q")[0], tok.encode("W")[0], tok.encode("x")[0]]
            if o2n is not None:
                wrong = [int(o2n[t]) for t in wrong if int(o2n[t]) >= 0]
            return np.asarray(wrong[:k], dtype=np.int32).view(_NpArray)
        lg = logits_fn([0] * pos)
        if s_idx is not None:
            lg = lg[s_idx]
        # Put a deliberate mismatch at every odd position to exercise mismatch + FF tail!
        if pos % 2 == 1:
            q_tok = tok.encode("Q")[0]
            q_act = int(o2n[q_tok]) if o2n is not None else q_tok
            top = ([q_act] if q_act >= 0 else []) + [int(i) for i in np.argsort(-lg)[: max(0, k - 1)]]
            return np.asarray(top[:k], dtype=np.int32).view(_NpArray)
        return np.argsort(-lg)[:k].astype(np.int32).view(_NpArray)

    monkeypatch.setattr(mtp_mod, "lm_head_topk_row", _fake_topk_row)

    class _FakeQwen4Engine:
        def __init__(self, model: _FakeQwen4Model) -> None:
            self.model = model
            self.tokenizer = tok
            self._lock = threading.RLock()
            self._closed = False
            self.new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
            self.old_to_new = np.arange(tok.vocab_size, dtype=np.int32)
            self.stop_ids = tok.stop_token_ids
            self.last_mtp_stats: dict[str, Any] | None = None
            self.choose_calls = 0

        def _decode(self, tok_id: int, cache: Any) -> _NpArray:
            pos = int(cache.layers[0].offsets[0])
            cache.layers[0].offsets[0] += 1
            cache.layers[0].tokens.append(int(tok_id))
            hist_slice = cache.layers[0].tokens[len(prompt_ids) :]
            out = np.zeros((1, 8), dtype=np.float32)
            out[0, 0] = float(pos + 1 - len(prompt_ids))
            out[0, 1] = 1.0 if hist_slice == gt_ids[: len(hist_slice)] else -1.0
            return out.view(_NpArray)

        def _choose(self, hidden: Any, _ids: Any, helper_arg: Any, matcher_arg: Any, **kwargs: Any) -> tuple[int, None]:
            self.choose_calls += 1
            h_flat = np.asarray(hidden).reshape(-1)
            pos = max(0, int(round(float(h_flat[0]))))
            if float(h_flat[1]) < 0.0:
                lg = np.full((tok.vocab_size,), -5.0, dtype=np.float32)
                lg[tok.eos_token_id] = 9.0
            else:
                lg = logits_fn([0] * pos)
            if self.model.sample_indices is not None:
                lg = lg[self.model.sample_indices]
            picked, _ = helper_arg.pick_valid_token(
                matcher_arg, lg, int(np.argmax(lg)), temperature=float(kwargs.get("temperature", 0.0))
            )
            return int(picked), None

    class _FakeQsaCacheWrap:
        def __init__(self, qsa_layer: Any) -> None:
            self.layers = [qsa_layer]
            self.ple_states: dict[int, Any] = {}
            self.flush_replay_calls = 0

        def flush_replay_rings(self) -> None:
            self.flush_replay_calls += 1

    def _run_one(
        *,
        ff_splice: bool,
        force_wrong_draft: bool = False,
        breaker_cfg: Any = None,
        deferred_replay: bool = False,
        mtp_cap: int = 256,
        pruned_tok_id: int | None = None,
    ) -> tuple[Any, dict[str, Any], _FakeQwen4Model, _FakeQwen4Engine, _DeepCopySpyMatcher, _FakeQsaCacheWrap]:
        model = _FakeQwen4Model(force_wrong_draft=force_wrong_draft)
        eng = _FakeQwen4Engine(model)
        eff_helper = helper
        if pruned_tok_id is not None:
            keep_ids = np.array([i for i in range(tok.vocab_size) if i != pruned_tok_id], dtype=np.int32)
            o2n = np.full(tok.vocab_size, -1, dtype=np.int32)
            for ni, oi in enumerate(keep_ids):
                o2n[int(oi)] = ni
            eng.new_to_old = keep_ids
            eng.old_to_new = o2n
            model.sample_indices = keep_ids
            model.lm_head.size = len(keep_ids)
            model.lm_head.sample_indices = keep_ids
            model.lm_head.old_to_new = o2n
            model._cold_lm_head = None
            eff_helper = Qwen4GrammarHelper(
                tok, sch, keep_ids, whitespace_flexible=None, eos_token_id=tok.eos_token_id
            )
        spy = _DeepCopySpyMatcher(eff_helper.new_matcher(consume_upfront=True))
        init_ctx = list(prompt_ids) + list(eff_helper.upfront_ff)
        qsa = _FakeQsaCache(256)
        qsa.offsets[0] = len(init_ctx)
        qsa.tokens = list(init_ctx)
        cache = _FakeQsaCacheWrap(qsa)
        tracker = _MtpDraftTracker(model, mtp_cap)  # type: ignore[arg-type]
        tracker.cache.offsets[0] = len(init_ctx) - 1
        tracker.cache.rotary_positions = list(range(len(init_ctx) - 1))
        seed_s = np.zeros((1, 1, 8), dtype=np.float32)
        seed_s[0, 0, 0] = float(len(eff_helper.upfront_ff))
        seed_s[0, 0, 1] = 1.0
        state = Qwen4B1State(
            doc_index=0,
            phase="answer",
            cache=cache,  # type: ignore[arg-type]
            next_position=len(init_ctx),
            last_streams=seed_s.view(_NpArray),  # type: ignore[arg-type]
            context_ids=tuple(init_ctx),
            output_ids=tuple(eff_helper.upfront_ff),
            remaining_tokens=128,
            grammar=eff_helper,
            matcher=spy,
            rng=np.random.default_rng(0),
            temperature=0.0,
            top_p=1.0,
            stop_ids=frozenset((eff_helper.eos_token_id,)),
            loop_abort=False,
            telemetry=None,
        )
        res = run_decode_mtp(
            eng,  # type: ignore[arg-type]
            state,
            draft_k=3,
            mtp_tracker=tracker,
            breaker_config=breaker_cfg,
            deferred_replay=deferred_replay,
            ff_splice=ff_splice,
        )
        assert eng.last_mtp_stats is not None
        return res, dict(eng.last_mtp_stats), model, eng, spy, cache

    # 1. Exact parity: `ff_splice=True` (GaaD default) vs `ff_splice=False` (un-spliced baseline)
    res_off, stats_off, _m_off, eng_off, spy_off, _c_off = _run_one(ff_splice=False)
    res_on, stats_on, m_on, eng_on, spy_on, _c_on = _run_one(ff_splice=True)

    assert res_off.token_ids == gt_ids
    assert res_on.token_ids == res_off.token_ids
    assert res_on.text == res_off.text == gt_str
    assert res_on.finish_reason == res_off.finish_reason == "stop"
    assert spy_off.deep_copy_calls == 0
    assert spy_on.deep_copy_calls == 0
    assert stats_on["ff_bypassed"] + stats_on["ff_spliced"] > 0
    assert stats_on["ff_spliced"] > 0  # post-mismatch/post-bonus FF spliced into next_pending!
    assert stats_on["ff_prefix_flushes"] >= 1  # `very_long_second_forced_key` exceeded max_verify_rows=5!
    assert m_on.forward_streams_calls == 0  # P0 #1: exact forward_verify_mtp chunks ONLY!
    assert eng_on.choose_calls < eng_off.choose_calls  # bypassed redundant grammar mask evals!

    # 2. P2 #6 regression: realistic breaker threshold (`min_tokens_per_round=1.75`) MUST trip on 0%-accept drafter
    #    even with long FF keys, AND multi-pending circuit-breaker tail preserves 0.0 ULP exactness & 0 divergence
    #    (both `deferred_replay=False` and `deferred_replay=True` with `flush_replay_rings`)!
    trip_cfg = MtpCircuitBreakerConfig(min_rounds=2, window_size=4, min_tokens_per_round=1.75, max_zero_accept_streak=2)
    for dr_trip in (False, True):
        res_trip, stats_trip, m_trip, _eng_trip, spy_trip, c_trip = _run_one(
            ff_splice=True, force_wrong_draft=True, breaker_cfg=trip_cfg, deferred_replay=dr_trip
        )
        assert res_trip.token_ids == res_off.token_ids
        assert res_trip.finish_reason == "stop"
        assert spy_trip.deep_copy_calls == 0
        assert stats_trip["circuit_breaker_tripped"] is True
        assert m_trip.forward_streams_calls == 0  # P0 #1: tail uses exact forward_verify_mtp chunks!
        if dr_trip:
            assert c_trip.flush_replay_calls >= 2  # flushed on breaker handoff AND on exit!

    # 3. P0 #2 regression: tight `mtp_cap` forcing `1 <= free_mtp <= m_pend - 1` NEVER creates a rotary hole!
    init_len = len(prompt_ids) + len(helper.upfront_ff)
    for tight_extra in (1, 2, 3, 5, 8):
        res_tight, _st_tight, m_tight, _e_tight, spy_tight, _c_tight = _run_one(
            ff_splice=True, mtp_cap=init_len + tight_extra
        )
        assert res_tight.token_ids == res_off.token_ids
        assert res_tight.finish_reason == "stop"
        assert spy_tight.deep_copy_calls == 0
        assert m_tight.forward_streams_calls == 0

    # 4. `deferred_replay=True` (`max_verify_rows=32`): long FF key executes in ONE verify call (`ff_prefix_flushes == 0`)!
    res_dr, stats_dr, m_dr, _e_dr, spy_dr, _c_dr = _run_one(ff_splice=True, deferred_replay=True)
    assert res_dr.token_ids == res_off.token_ids
    assert res_dr.finish_reason == "stop"
    assert spy_dr.deep_copy_calls == 0
    assert stats_dr["ff_prefix_flushes"] == 0
    assert max(m_dr.verify_lens) > 5  # multi-pending > 5 verified in a single `deferred_replay=True` pass!

    # 5. End-to-end `_can_bypass_ff_tok` pruned-vocab parity inside `run_decode_mtp` (no cold head):
    #    pruning a forced FF key token `'v'` forces identical early termination on both `ff_splice=False` and `True`!
    v_tok = tok.encode("v")[0]
    res_pr_off, _st_po, _m_po, _e_po, spy_po, _c_po = _run_one(ff_splice=False, pruned_tok_id=v_tok)
    res_pr_on, _st_pn, _m_pn, _e_pn, spy_pn, _c_pn = _run_one(ff_splice=True, pruned_tok_id=v_tok)
    assert res_pr_on.token_ids == res_pr_off.token_ids
    assert res_pr_on.finish_reason == res_pr_off.finish_reason
    assert spy_po.deep_copy_calls == 0 and spy_pn.deep_copy_calls == 0
