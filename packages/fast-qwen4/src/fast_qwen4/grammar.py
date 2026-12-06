"""Qwen4 JSON generation with shared grammar masking and whitespace tracking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    SyncMatcher,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    compute_rolling_doc_order,
    get_whitespace_profile,
    normalize_json_schema,
)

from .tokenizer import EOS_TOKEN_ID


class Qwen4GrammarHelper(GrammarHelper):
    """Default to spaced JSON and the Qwen4 chat stop token."""

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict,
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int = DEFAULT_MAX_WHITESPACE_RUN,
        eos_token_id: int | None = None,
    ) -> None:
        if max_whitespace_run < 0:
            raise ValueError("max_whitespace_run must be nonnegative")
        self.max_whitespace_run = max_whitespace_run
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            separators=(", ", ": ") if whitespace_flexible is None else (",", ":"),
            whitespace_flexible=whitespace_flexible,
            eos_token_id=eos_token_id
            if eos_token_id is not None
            else getattr(
                tokenizer, "eos_token_id", getattr(tokenizer, "eos_token", EOS_TOKEN_ID)
            ),
        )
        self._ws_profile: WhitespaceProfile | None = (
            get_whitespace_profile(self.ltok) if max_whitespace_run else None
        )

    def new_matcher(self, *, consume_upfront: bool = True):
        if consume_upfront:
            matcher = super().new_matcher()
        else:
            matcher = self._llguidance.LLMatcher(self.ltok, self.gram)
        if self._ws_profile is None:
            return matcher
        guard = WhitespaceGuard(self.max_whitespace_run, self._ws_profile)
        if consume_upfront:
            guard.accept_many(self.upfront_ff)
        return WhitespaceGuardedMatcher(matcher, guard)

    def active_valid_mask(self, matcher):
        """Snapshot the current grammar and whitespace mask in output-row order."""
        with self._mask_lock:
            matcher.unsafe_compute_mask_ptr(self._mask_ptr, self._mask_nbytes)
            return ((self._mask_buf[self.k_word] >> self.k_bit) & 1) != 0


def _helper_identity(helper: Qwen4GrammarHelper) -> tuple[Any, ...]:
    return (
        helper.schema_str,
        helper.separators,
        helper.whitespace_flexible,
        helper.max_whitespace_run,
        helper.eos_token_id,
    )


class PerDocGrammarHelper:
    """Route each document in a rolling batch to its compiled `Qwen4GrammarHelper`.

    Uses `SyncMatcher` only when a standard helper has a non-empty forced prefix that
    is an exact prefix of the document's forced prefix (`doc_up[:len(std_up)] == std_up`).
    The document's own matcher remains authoritative for validity, stop, and whitespace.
    """

    def __init__(
        self,
        doc_helpers: Sequence[Qwen4GrammarHelper | None],
        *,
        std_helper: Qwen4GrammarHelper | None = None,
        sync_ff_with_std: bool = True,
    ) -> None:
        self._doc_helpers: list[Qwen4GrammarHelper | None] = list(doc_helpers)
        self._sync_ff_with_std = bool(sync_ff_with_std)

        group_map: dict[tuple[Any, ...], int] = {}
        unique_helpers: list[Qwen4GrammarHelper] = []
        unique_first: dict[int, int] = {}
        unique_counts: dict[int, int] = {}
        self._schema_groups: list[int | None] = []
        for idx, h in enumerate(self._doc_helpers):
            if h is None:
                self._schema_groups.append(None)
                continue
            ident = _helper_identity(h)
            gid = group_map.get(ident)
            if gid is None:
                gid = len(group_map)
                group_map[ident] = gid
                unique_helpers.append(h)
                unique_first[gid] = idx
                unique_counts[gid] = 0
            unique_counts[gid] += 1
            self._schema_groups.append(gid)

        if std_helper is not None:
            self.std_helper: Qwen4GrammarHelper | None = std_helper
        elif unique_helpers:
            best_h = unique_helpers[0]
            best_key = (-1, -1, 0, 0)
            for gid, cand in enumerate(unique_helpers):
                cand_up = cand.upfront_ff
                if cand_up:
                    prefix_docs = sum(
                        1
                        for h in self._doc_helpers
                        if h is not None
                        and len(cand_up) <= len(h.upfront_ff)
                        and h.upfront_ff[: len(cand_up)] == cand_up
                    )
                else:
                    prefix_docs = 0
                score = (
                    prefix_docs,
                    unique_counts[gid],
                    -len(cand_up),
                    -unique_first[gid],
                )
                if score > best_key:
                    best_key = score
                    best_h = cand
            self.std_helper = best_h
        else:
            self.std_helper = None

        self._std_ident = (
            _helper_identity(self.std_helper) if self.std_helper is not None else None
        )
        self._sync_idents: set[tuple[Any, ...]] = set()
        if self._sync_ff_with_std and self.std_helper is not None:
            std_up = self.std_helper.upfront_ff
            if std_up:
                n_std = len(std_up)
                for h in unique_helpers:
                    ident = _helper_identity(h)
                    if ident == self._std_ident:
                        continue
                    if len(h.upfront_ff) >= n_std and h.upfront_ff[:n_std] == std_up:
                        self._sync_idents.add(ident)

    @classmethod
    def from_schemas(
        cls,
        tokenizer: Any,
        schemas: Sequence[str | dict | None],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int = DEFAULT_MAX_WHITESPACE_RUN,
        eos_token_id: int | None = None,
        std_schema: str | dict | None = None,
        sync_ff_with_std: bool = True,
    ) -> "PerDocGrammarHelper":
        compiled: dict[str, Qwen4GrammarHelper] = {}

        def compile_one(schema: str | dict) -> Qwen4GrammarHelper:
            key = normalize_json_schema(schema)
            helper = compiled.get(key)
            if helper is None:
                helper = Qwen4GrammarHelper(
                    tokenizer,
                    key,
                    new_to_old,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                    eos_token_id=eos_token_id,
                )
                compiled[key] = helper
            return helper

        doc_helpers = [None if s is None else compile_one(s) for s in schemas]
        std_helper = None if std_schema is None else compile_one(std_schema)
        return cls(
            doc_helpers, std_helper=std_helper, sync_ff_with_std=sync_ff_with_std
        )

    def __len__(self) -> int:
        return len(self._doc_helpers)

    def helper_for_doc(self, doc_idx: int) -> Qwen4GrammarHelper | None:
        return self._doc_helpers[int(doc_idx)]

    def schema_group_for_doc(self, doc_idx: int) -> int | None:
        return self._schema_groups[int(doc_idx)]

    def uses_sync_for_doc(self, doc_idx: int) -> bool:
        h = self._doc_helpers[int(doc_idx)]
        return h is not None and _helper_identity(h) in self._sync_idents

    def upfront_ff_for_doc(self, doc_idx: int) -> list[int]:
        h = self._doc_helpers[int(doc_idx)]
        if h is None:
            return []
        if _helper_identity(h) in self._sync_idents:
            assert self.std_helper is not None
            return list(self.std_helper.upfront_ff)
        return list(h.upfront_ff)

    def new_matcher_for_doc(
        self, doc_idx: int, *, consume_upfront: bool = True
    ) -> Any | None:
        h = self._doc_helpers[int(doc_idx)]
        if h is None:
            return None
        if _helper_identity(h) in self._sync_idents:
            assert self.std_helper is not None
            kind_m = h.new_matcher(consume_upfront=False)
            std_m = self.std_helper.new_matcher(consume_upfront=False)
            sm = SyncMatcher(kind_m, std_m)
            if consume_upfront and self.std_helper.upfront_ff:
                sm.consume_tokens(self.std_helper.upfront_ff)
            return sm
        return h.new_matcher(consume_upfront=consume_upfront)

    def validate_token_sequence_for_doc(
        self, doc_idx: int, full_ids: Sequence[int]
    ) -> bool:
        h = self._doc_helpers[int(doc_idx)]
        if h is None:
            return True
        return bool(h.validate_token_sequence(full_ids))


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "PerDocGrammarHelper",
    "Qwen4GrammarHelper",
    "SyncMatcher",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "compute_rolling_doc_order",
    "get_whitespace_profile",
]
