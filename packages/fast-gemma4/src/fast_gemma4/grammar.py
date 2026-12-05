"""Gemma-4 `llguidance` grammar helper with zero-bloat runtime `WhitespaceGuard` for flexible JSON."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper as _BaseGrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    _sample_from_logits,
    get_whitespace_profile,
    normalize_json_schema as _normalize_schema,
    sample_unconstrained,
    validate_json_against_schema,
)


class GrammarHelper(_BaseGrammarHelper):
    """Pruned-vocab `llguidance` helper with default `WhitespaceGuard` cap (`32`) in flexible JSON mode."""

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        super().__init__(
            tokenizer,
            schema,
            new_to_old,
            # A fixed space lets Gemma finish the key delimiter before predicting a string value.
            separators=(",", ": ") if whitespace_flexible is None else (",", ":"),
            whitespace_flexible=bool(whitespace_flexible),
            eos_token_id=eos_token_id,
        )
        self.whitespace_flexible = bool(whitespace_flexible)
        if not self.whitespace_flexible:
            self.max_whitespace_run = 0
        elif max_whitespace_run is None:
            self.max_whitespace_run = DEFAULT_MAX_WHITESPACE_RUN
        else:
            if int(max_whitespace_run) < 0:
                raise ValueError(f"max_whitespace_run must be >= 0 (0 disables), got {max_whitespace_run}")
            self.max_whitespace_run = int(max_whitespace_run)
        self._ws_profile: WhitespaceProfile | None = (
            get_whitespace_profile(self.ltok) if self.max_whitespace_run > 0 else None
        )

    def new_matcher(self):
        inner = self._llguidance.LLMatcher(self.ltok, self.gram)
        if self._ws_profile is not None and self.max_whitespace_run > 0:
            m: Any = WhitespaceGuardedMatcher(inner, WhitespaceGuard(self.max_whitespace_run, self._ws_profile))
            if self.upfront_ff:
                m.consume_tokens(self.upfront_ff)
            return m
        if self.upfront_ff:
            inner.consume_tokens(self.upfront_ff)
        return inner


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GrammarHelper",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "_normalize_schema",
    "_sample_from_logits",
    "get_whitespace_profile",
    "sample_unconstrained",
    "validate_json_against_schema",
]
