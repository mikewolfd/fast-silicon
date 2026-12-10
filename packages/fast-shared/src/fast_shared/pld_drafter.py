"""Shared cursor-tracked n-gram PromptLookupDrafter and grammar-safe draft prefix filtering."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence
from typing import AbstractSet, Any

import numpy as np

from .grammar import ZeroCloneGaaDSpeculativeVerifier, _effective_rollback_cap, take_ff_prefix

_CORPUS_SENTINEL = -1


class PromptLookupDrafter:
    """Zero-parameter speculative drafter combining:
      1. Cursor-tracked prompt/context corpus n-gram lookup (disambiguates repeated n-grams monotonically).
      2. Incremental O(1) online Self-PLD over already generated tokens (captures repeating structure
         such as JSON keys, HTML/Markdown rows, and repeated phrases without O(N) Python scans).
    """

    def __init__(
        self,
        vision_token_ids: Sequence[int] = (),
        *,
        extra_token_ids: Sequence[Sequence[int]] = (),
        max_ngram: int = 4,
        min_ngram: int = 2,
        max_k: int = 6,
        max_hits_per_ngram: int = 32,
        use_cursor: bool = True,
        window_relock: bool = True,
    ) -> None:
        self.max_ngram = max(2, int(max_ngram))
        self.min_ngram = max(1, min(self.max_ngram, int(min_ngram)))
        self.max_k = max(1, int(max_k))
        self.max_hits_per_ngram = max(1, int(max_hits_per_ngram))
        self.use_cursor = bool(use_cursor)
        self.window_relock = bool(window_relock)

        merged: list[int] = []
        primary = [int(t) for t in vision_token_ids if int(t) >= 0]
        if primary:
            merged.extend(primary)
        for extra in extra_token_ids:
            clean = [int(t) for t in extra if int(t) >= 0]
            if clean:
                if merged:
                    merged.append(_CORPUS_SENTINEL)
                merged.extend(clean)
        self._vision_ids: list[int] = merged
        self._vision_index: dict[tuple[int, ...], list[int]] = {}
        self._cursor: int = 0
        self._self_indexed_upto: int = 0
        self._self_anchors: list[tuple[int, int]] = []
        self._self_index: dict[tuple[int, ...], int] = {}
        if self._vision_ids:
            self._index_vision_tokens()

    def reset_cursor(self) -> None:
        """Reset monotonic reading-order cursor and incremental self-history index."""
        self._cursor = 0
        self._self_indexed_upto = 0
        self._self_anchors.clear()
        self._self_index.clear()

    def snapshot_state(self) -> tuple[int, int, list[tuple[int, int]], dict[tuple[int, ...], int]]:
        """Capture mutable cursor and incremental self-index state for speculative rollback."""
        return (
            int(self._cursor),
            int(self._self_indexed_upto),
            list(self._self_anchors),
            dict(self._self_index),
        )

    def restore_state(
        self,
        snapshot: tuple[int, int, list[tuple[int, int]], dict[tuple[int, ...], int]] | None,
    ) -> None:
        """Restore mutable cursor and incremental self-index state from `snapshot_state()`."""
        if snapshot is None:
            return
        cursor, upto, anchors, self_idx = snapshot
        self._cursor = int(cursor)
        self._self_indexed_upto = int(upto)
        self._self_anchors = list(anchors)
        self._self_index = dict(self_idx)

    def _index_vision_tokens(self) -> None:
        n = len(self._vision_ids)
        v = self._vision_ids
        cap = self.max_hits_per_ngram
        for ng in range(self.min_ngram, self.max_ngram + 1):
            for pos in range(0, n - ng):
                span = v[pos : pos + ng]
                if _CORPUS_SENTINEL in span or v[pos + ng] == _CORPUS_SENTINEL:
                    continue
                key = tuple(span)
                slots = self._vision_index.setdefault(key, [])
                if len(slots) < cap:
                    slots.append(pos)

    def _self_prefix_matches(self, generated_ids: Sequence[int]) -> bool:
        n = self._self_indexed_upto
        if n == 0:
            return True
        if len(generated_ids) < n:
            return False
        for idx, val in self._self_anchors:
            if int(generated_ids[idx]) != val:
                return False
        return True

    def _sync_self_index(self, generated_ids: Sequence[int]) -> None:
        g_len = len(generated_ids)
        if not self._self_prefix_matches(generated_ids):
            self._self_indexed_upto = 0
            self._self_anchors.clear()
            self._self_index.clear()
        start_from = self._self_indexed_upto
        for ng in range(self.min_ngram, self.max_ngram + 1):
            lo = max(0, start_from - ng)
            hi = g_len - ng
            for pos in range(lo, hi):
                key = tuple(int(generated_ids[pos + off]) for off in range(ng))
                self._self_index[key] = pos
        self._self_indexed_upto = g_len
        if g_len > 0:
            anchor_idxs = sorted({0, g_len // 2, max(0, g_len - 2), g_len - 1})
            self._self_anchors = [(idx, int(generated_ids[idx])) for idx in anchor_idxs]
        else:
            self._self_anchors.clear()

    def _pick_vision_hit(self, hits: list[int], ng: int) -> int:
        if not self.use_cursor or len(hits) == 1:
            chosen = hits[0]
        else:
            floor = max(0, self._cursor - 32)
            idx = bisect_left(hits, floor)
            chosen = hits[idx] if idx < len(hits) else hits[-1]
        if self.use_cursor:
            self._cursor = chosen + ng
        return chosen

    def _slice_vision_draft(self, start: int, k: int) -> list[int]:
        v = self._vision_ids
        end = min(len(v), start + k)
        out: list[int] = []
        for idx in range(start, end):
            tok = v[idx]
            if tok == _CORPUS_SENTINEL:
                break
            out.append(tok)
        return out

    def draft(
        self,
        generated_ids: Sequence[int],
        *,
        mode: str = "vision+self",
        max_k: int | None = None,
    ) -> list[int]:
        """Propose up to `k` speculative next token IDs using longest n-gram match."""
        k = self.max_k if max_k is None else max(1, int(max_k))
        g_len = len(generated_ids)
        if g_len < self.min_ngram:
            return []

        use_self = mode in ("self", "vision+self")
        use_vision = mode in ("vision", "vision+self") and bool(self._vision_ids)
        if use_self:
            self._sync_self_index(generated_ids)

        for ng in range(min(self.max_ngram, g_len), self.min_ngram - 1, -1):
            needle = tuple(int(t) for t in generated_ids[-ng:])

            if use_self and g_len >= ng + 1:
                self_pos = self._self_index.get(needle)
                if self_pos is not None and self_pos < g_len - ng:
                    end = min(g_len, self_pos + ng + k)
                    if end > self_pos + ng:
                        return [int(generated_ids[idx]) for idx in range(self_pos + ng, end)]

            if use_vision:
                vis_hits = self._vision_index.get(needle)
                if vis_hits:
                    chosen = self._pick_vision_hit(vis_hits, ng)
                    cand = self._slice_vision_draft(chosen + ng, k)
                    if cand:
                        return cand

        if self.window_relock and self.use_cursor and use_vision and g_len >= 1:
            last_tok = int(generated_ids[-1])
            lo = max(0, self._cursor - 8)
            hi = min(len(self._vision_ids) - 1, self._cursor + 48)
            relock_hits = [p for p in range(lo, hi) if self._vision_ids[p] == last_tok]
            if len(relock_hits) == 1:
                pos = relock_hits[0]
                if self._vision_ids[pos + 1] != _CORPUS_SENTINEL:
                    cand = self._slice_vision_draft(pos + 1, k)
                    if cand:
                        self._cursor = pos + 1
                        return cand

        return []


def _matcher_has_any_pruned_token(
    matcher: Any,
    json_gram: Any,
    new_to_old: np.ndarray | None,
) -> bool:
    """Return True if at least one token in `new_to_old` is legal under `matcher`."""
    _ = new_to_old
    if json_gram is None:
        return True
    mask_lock = getattr(json_gram, "_mask_lock", None)
    mask_ptr = getattr(json_gram, "_mask_ptr", None)
    mask_nbytes = getattr(json_gram, "_mask_nbytes", None)
    mask_buf = getattr(json_gram, "_mask_buf", None)
    k_word = getattr(json_gram, "k_word", None)
    k_bit = getattr(json_gram, "k_bit", None)
    if (
        mask_lock is not None
        and mask_ptr is not None
        and mask_nbytes is not None
        and mask_buf is not None
        and k_word is not None
        and k_bit is not None
    ):
        with mask_lock:
            matcher.unsafe_compute_mask_ptr(mask_ptr, mask_nbytes)
            allowed = ((mask_buf[k_word] >> k_bit) & 1) != 0
            return bool(np.any(allowed))
    probe_fn = getattr(json_gram, "has_any_allowed", None)
    if callable(probe_fn):
        return bool(probe_fn(matcher))
    return True


def _token_in_draft_bounds(
    dt: int,
    stop_token_ids: AbstractSet[int],
    vocab_size: int | None,
    old_to_new: np.ndarray | None,
) -> bool:
    if dt in stop_token_ids or dt < 0 or (vocab_size is not None and dt >= int(vocab_size)):
        return False
    if old_to_new is not None and (dt >= len(old_to_new) or int(old_to_new[dt]) < 0):
        return False
    return True


def _splice_ff_drafts_zero_clone(
    drafts: Sequence[int],
    matcher: Any,
    stop_token_ids: AbstractSet[int],
    *,
    json_gram: Any,
    vocab_size: int | None,
    new_to_old: np.ndarray | None,
    old_to_new: np.ndarray | None,
    limit: int,
    total_cap: int,
) -> list[int]:
    """Splice deterministic `compute_ff_tokens()` seamlessly into `drafts` with zero `deep_copy()` calls."""
    if matcher.is_stopped():
        return []
    rb_cap = _effective_rollback_cap(matcher, total_cap)
    if rb_cap <= 0:
        return []
    draft_seq = [int(t) for t in drafts[:limit]]
    safe: list[int] = []
    consumed = 0
    idx = 0
    try:
        while len(safe) < rb_cap and not matcher.is_stopped():
            ff = take_ff_prefix(matcher, stop_token_ids)
            if ff:
                clean_ff: list[int] = []
                for t in ff[: rb_cap - len(safe)]:
                    if not _token_in_draft_bounds(t, stop_token_ids, vocab_size, old_to_new):
                        break
                    clean_ff.append(t)
                if not clean_ff:
                    break
                if not matcher.consume_tokens(clean_ff):
                    break
                consumed += len(clean_ff)
                safe.extend(clean_ff)
                m_skip = 0
                while (
                    m_skip < len(clean_ff)
                    and (idx + m_skip) < len(draft_seq)
                    and draft_seq[idx + m_skip] == clean_ff[m_skip]
                ):
                    m_skip += 1
                idx += m_skip
                continue

            if idx >= len(draft_seq):
                break
            if not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
                break
            dt = draft_seq[idx]
            if not _token_in_draft_bounds(dt, stop_token_ids, vocab_size, old_to_new):
                break
            if int(matcher.try_consume_tokens([dt])) != 1:
                break
            consumed += 1
            safe.append(dt)
            idx += 1
    finally:
        if consumed > 0:
            matcher.rollback(consumed)
    return safe


def filter_drafts_with_grammar(
    drafts: Sequence[int],
    matcher: Any,
    stop_token_ids: AbstractSet[int] = frozenset(),
    *,
    json_gram: Any = None,
    vocab_size: int | None = None,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    max_len: int | None = None,
    splice_ff: bool = False,
    max_total_len: int | None = None,
) -> list[int]:
    """Prefix-filter `drafts` so every speculative step matches greedy `LLMatcher` semantics.

    Uses atomic non-poisoning `try_consume_tokens` + `try/finally: rollback` (ZERO `deep_copy()`
    calls) whenever `matcher` supports `try_consume_tokens` and `rollback`, falling back to
    `deep_copy()` only for legacy minimal mocks lacking those methods.

    When `splice_ff=False` (default, 100% backward-compatible): stops BEFORE any token that is
    outside bounds/`old_to_new`, rejected by `matcher`, would put `matcher` into `is_stopped()`,
    would emit non-empty `compute_ff_tokens()`, or would leave zero valid tokens in `new_to_old`.

    When `splice_ff=True`: seamlessly splices deterministic `compute_ff_tokens()` runs without
    aborting (`0` `ff_breaks`), bounded by `max_total_len` (default `128`) and the matcher's
    safe rollback capacity.
    """
    if splice_ff:
        if max_total_len is not None and int(max_total_len) <= 0:
            return []
    else:
        if not drafts:
            return []
        if max_len is not None and int(max_len) <= 0:
            return []
    limit = len(drafts) if max_len is None else min(len(drafts), max(0, int(max_len)))
    if matcher is None:
        if not drafts or limit == 0:
            return []
        safe_unconstrained: list[int] = []
        for raw_dt in drafts[:limit]:
            dt = int(raw_dt)
            if not _token_in_draft_bounds(dt, stop_token_ids, vocab_size, old_to_new):
                break
            safe_unconstrained.append(dt)
        return safe_unconstrained

    if matcher.is_stopped():
        return []

    has_zero_clone = callable(getattr(matcher, "try_consume_tokens", None)) and callable(
        getattr(matcher, "rollback", None)
    )
    if splice_ff:
        if not has_zero_clone:
            raise TypeError("filter_drafts_with_grammar(splice_ff=True) requires try_consume_tokens and rollback")
        eff_total = 128 if max_total_len is None else int(max_total_len)
        return _splice_ff_drafts_zero_clone(
            drafts,
            matcher,
            stop_token_ids,
            json_gram=json_gram,
            vocab_size=vocab_size,
            new_to_old=new_to_old,
            old_to_new=old_to_new,
            limit=limit,
            total_cap=eff_total,
        )

    if limit == 0:
        return []
    if not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
        return []

    if has_zero_clone:
        rb_cap = _effective_rollback_cap(matcher, limit)
        if rb_cap <= 0:
            return []
        safe: list[int] = []
        consumed = 0
        try:
            for raw_dt in drafts[:rb_cap]:
                dt = int(raw_dt)
                if not _token_in_draft_bounds(dt, stop_token_ids, vocab_size, old_to_new):
                    break
                if int(matcher.try_consume_tokens([dt])) != 1:
                    break
                consumed += 1
                if matcher.is_stopped():
                    break
                if take_ff_prefix(matcher, stop_token_ids):
                    break
                if not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
                    break
                safe.append(dt)
        finally:
            if consumed > 0:
                matcher.rollback(consumed)
        return safe

    # Legacy fallback for minimal test mocks lacking `try_consume_tokens`/`rollback`.
    sim = matcher.deep_copy()
    safe_legacy: list[int] = []
    for raw_dt in drafts[:limit]:
        dt = int(raw_dt)
        if not _token_in_draft_bounds(dt, stop_token_ids, vocab_size, old_to_new):
            break
        if not sim.validate_tokens([dt]):
            break
        if not sim.consume_token(dt):
            break
        if sim.is_stopped():
            break
        if take_ff_prefix(sim, stop_token_ids):
            break
        if not _matcher_has_any_pruned_token(sim, json_gram, new_to_old):
            break
        safe_legacy.append(dt)
    return safe_legacy


def plan_gaad_draft_window(
    matcher: Any,
    sim_ctx: Sequence[int],
    propose_fn: Callable[[Sequence[int], int], Sequence[int]] | None = None,
    *,
    pld_drafter: PromptLookupDrafter | None = None,
    pld_mode: str = "vision+self",
    stop_token_ids: AbstractSet[int] = frozenset(),
    json_gram: Any = None,
    vocab_size: int | None = None,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    max_model_tokens: int = 6,
    max_total_tokens: int = 12,
    max_rollback_depth: int = 128,
) -> list[tuple[int, bool]]:
    """Build an interleaved `(token_id, is_forced_ff)` GaaD draft window with ZERO `deep_copy()` calls.

    Splices deterministic `compute_ff_tokens()` runs directly into the draft plan without
    `ff_breaks`, rolling back both `matcher` and optional `pld_drafter` state atomically on exit.
    """
    if propose_fn is None:
        if pld_drafter is None:
            def _empty_propose(_ctx: Sequence[int], _k: int) -> Sequence[int]:
                return ()
            eff_propose: Callable[[Sequence[int], int], Sequence[int]] = _empty_propose
        else:
            def _pld_propose(ctx: Sequence[int], rem_k: int) -> Sequence[int]:
                return pld_drafter.draft(ctx, mode=pld_mode, max_k=rem_k)
            eff_propose = _pld_propose
    else:
        eff_propose = propose_fn

    verifier = ZeroCloneGaaDSpeculativeVerifier(
        stop_token_ids,
        vocab_size=vocab_size,
        new_to_old=new_to_old,
        old_to_new=old_to_new,
        json_gram=json_gram,
        max_rollback_depth=max_rollback_depth,
    )
    return verifier.build_gaad_draft_plan(
        matcher,
        sim_ctx,
        eff_propose,
        max_model_tokens=max_model_tokens,
        max_total_tokens=max_total_tokens,
        pld_drafter=pld_drafter,
    )


OCRPLDDrafter = PromptLookupDrafter

__all__ = [
    "OCRPLDDrafter",
    "PromptLookupDrafter",
    "filter_drafts_with_grammar",
    "plan_gaad_draft_window",
]
