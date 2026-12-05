"""Qwen4 JSON generation with shared grammar masking and whitespace tracking."""

from __future__ import annotations

from typing import Any

import numpy as np

from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    WhitespaceGuard,
    WhitespaceGuardedMatcher,
    WhitespaceProfile,
    get_whitespace_profile,
)

from .tokenizer import EOS_TOKEN_ID


class Qwen4GrammarHelper(GrammarHelper):
    """Default to a space after JSON colons and the Qwen4 chat stop token."""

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
            separators=(",", ": ") if whitespace_flexible is None else (",", ":"),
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

    def new_matcher(self):
        matcher = super().new_matcher()
        if self._ws_profile is None:
            return matcher
        guard = WhitespaceGuard(self.max_whitespace_run, self._ws_profile)
        guard.accept_many(self.upfront_ff)
        return WhitespaceGuardedMatcher(matcher, guard)


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "Qwen4GrammarHelper",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "get_whitespace_profile",
]
