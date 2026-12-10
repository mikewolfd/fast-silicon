"""Zero-VRAM bounded-LRU Session+Dynamic Suffix-Tree Drafter & Grammar-Safe Tree Pruner.

Clean-room synthesis for B=1 dense speculative verification (ticket `fs-da1y`):
  - Bounded `<= 4 MiB` fixed-capacity flat `array('i')` ring buffer + multi-order (2/3/4-gram)
    hash chains. Memory stays strictly constant O(1) even after 1,000,000+ streamed tokens.
  - Strict monotonic logical addressing with deferred indexing (n-grams ending at `p` are only
    indexed once `p + 1` exists and is non-sentinel), eliminating EOF self-match bugs and
    stale ring-wrap reads by construction.
  - Empirical frequency-weighted greedy tree builder emitting coherent observed continuations
    (0 chimeras) in topological order `(tokens, parent_ids, depths, causal_mask)` for
    `T_tree in {6, 8, 12}` (or any `budget >= 1`).
  - Grammar-safe node pruning via zero-clone `try_consume_tokens`/`rollback` (with automatic
    `LLMatcher.deep_copy()` fallback for minimal mocks) without violating `compute_ff_tokens()`
    boundaries, supporting both integrated grammar-guided expansion and standalone tree pruning.
  - Adaptive confidence gate with online acceptance-rate hysteresis falling back cleanly to
    linear / `K=0` (`T_tree=1`) on non-repetitive cold prose.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, AbstractSet, Any

import numpy as np

if TYPE_CHECKING:
    from .mtp_breaker import MtpCircuitBreaker

from .grammar import (
    _effective_rollback_cap,
    matcher_has_any_pruned_token as _matcher_has_any_pruned_token,
    rollback_matcher_exact,
    supports_deep_copy,
    supports_zero_clone_rollback,
)

_SENTINEL: int = -1
_DEFAULT_MAX_BYTES: int = 4 * 1024 * 1024  # 4 MiB hard cap

# 32-bit integer mixing constants (unsigned bitmask applied after each op)
_M1: int = 0x9E3779B1
_M2: int = 0x85EBCA77
_M3: int = 0xC2B2AE3D
_M4: int = 0x27D4EB2F


@dataclass(frozen=True)
class DraftTree:
    """Speculative verification tree rooted at `tokens[0]` (depth 0, `parent_ids[0] == -1`).

    Nodes are strictly topologically ordered (`parent_ids[j] < j` for all `j >= 1`).
    `causal_mask` is a `[T_tree, T_tree]` boolean ancestor matrix where `causal_mask[q, k]` is
    True iff node `k` is an ancestor of node `q` (including `k == q`).
    """

    tokens: tuple[int, ...]
    parent_ids: tuple[int, ...]
    depths: tuple[int, ...]
    causal_mask: np.ndarray
    confidence: float
    match_len: int
    hit_count: int
    is_linear: bool
    mode: str  # "tree" | "linear" | "fallback_k0"

    @property
    def size(self) -> int:
        return len(self.tokens)

    @property
    def num_drafts(self) -> int:
        return max(0, len(self.tokens) - 1)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    def additive_mask(self, dtype: Any = np.float32) -> np.ndarray:
        """Return `[T_tree, T_tree]` additive `0.0 / -inf` attention mask."""
        out = np.full(self.causal_mask.shape, -np.inf, dtype=dtype)
        out[self.causal_mask] = 0.0
        return out

    def ancestor_table(self) -> np.ndarray:
        """Return `[T_tree, max_depth + 1]` int32 table mapping `(node, depth) -> ancestor_id`."""
        t_n = len(self.tokens)
        max_d = self.max_depth
        table = np.zeros((t_n, max_d + 1), dtype=np.int32)
        for j in range(t_n):
            cur = j
            while cur >= 0:
                table[j, self.depths[cur]] = cur
                cur = self.parent_ids[cur]
        return table

    def children_map(self) -> list[list[int]]:
        """Return adjacency list `children[u] -> [child_node_ids]`."""
        children: list[list[int]] = [[] for _ in range(len(self.tokens))]
        for j in range(1, len(self.tokens)):
            children[self.parent_ids[j]].append(j)
        return children


def build_causal_mask(parent_ids: Sequence[int]) -> np.ndarray:
    """Build `[T, T]` boolean causal ancestor mask from topologically ordered `parent_ids`."""
    t_n = len(parent_ids)
    mask = np.zeros((t_n, t_n), dtype=np.bool_)
    if t_n == 0:
        return mask
    mask[0, 0] = True
    for j in range(1, t_n):
        p = int(parent_ids[j])
        if p < 0 or p >= j:
            raise ValueError(f"parent_ids must be topologically ordered with 0 <= p < j, got parent_ids[{j}]={p}")
        mask[j] = mask[p]
        mask[j, j] = True
    return mask


def _is_linear_parents(parent_ids: Sequence[int]) -> bool:
    for j in range(1, len(parent_ids)):
        if int(parent_ids[j]) != j - 1:
            return False
    return True


def _resolve_eff_vocab_size(vocab_size: int | None, json_gram: Any) -> int | None:
    if vocab_size is not None:
        return int(vocab_size)
    if json_gram is not None:
        ltok = getattr(json_gram, "ltok", None)
        v = getattr(ltok, "vocab_size", None) if ltok is not None else None
        if v is not None:
            return int(v)
    return None


def _token_in_bounds(
    tok: int,
    stop_token_ids: AbstractSet[int],
    vocab_size: int | None,
    old_to_new: np.ndarray | None,
) -> bool:
    if tok < 0 or tok in stop_token_ids:
        return False
    if vocab_size is not None and tok >= int(vocab_size):
        return False
    if old_to_new is not None and (tok >= len(old_to_new) or int(old_to_new[tok]) < 0):
        return False
    return True


def prune_tree_with_grammar(
    tree: DraftTree,
    matcher: Any,
    stop_token_ids: AbstractSet[int] = frozenset(),
    *,
    json_gram: Any = None,
    vocab_size: int | None = None,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    strict_ff_boundary: bool = False,
) -> DraftTree:
    """Prune `tree` via zero-clone `rollback` (or `deep_copy()` fallback) so every branch is grammar-valid.

    Assumes `matcher` has ALREADY consumed `tree.tokens[0]` (the root token), matching
    `fast_gemma4.speculative` and `fast_shared.pld_drafter.filter_drafts_with_grammar`.

    FF-token boundary invariant:
      - No node is EVER kept as a child of a token that triggers non-empty `compute_ff_tokens()`
        or puts `matcher` into `is_stopped()`.
      - When `strict_ff_boundary=True`, any node that triggers non-empty `compute_ff_tokens()`,
        `is_stopped()`, or zero allowed pruned tokens is pruned itself (identical to
        `filter_drafts_with_grammar`).
      - When `strict_ff_boundary=False` (default), a valid token that triggers `compute_ff_tokens()`
        or `is_stopped()` may be kept strictly as a **leaf** (zero descendants), allowing the
        verifier to accept that boundary token in the same forward pass and immediately consume
        its forced tokens without sampling past the boundary.
    """
    if tree.size <= 1:
        return tree

    root_tok = int(tree.tokens[0])
    if matcher is None:
        kept_toks: list[int] = [root_tok]
        kept_parents: list[int] = [-1]
        kept_depths: list[int] = [0]
        old_to_kept: dict[int, int] = {0: 0}
        for j in range(1, tree.size):
            p_old = int(tree.parent_ids[j])
            p_new = old_to_kept.get(p_old)
            if p_new is None:
                continue
            dt = int(tree.tokens[j])
            if not _token_in_bounds(dt, stop_token_ids, vocab_size, old_to_new):
                continue
            new_idx = len(kept_toks)
            old_to_kept[j] = new_idx
            kept_toks.append(dt)
            kept_parents.append(p_new)
            kept_depths.append(kept_depths[p_new] + 1)
        return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths)

    eff_vocab_size = _resolve_eff_vocab_size(vocab_size, json_gram)
    if matcher.is_stopped() or not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
        return _singleton_tree(root_tok, match_len=tree.match_len, hit_count=tree.hit_count)

    max_d = tree.max_depth
    use_zc = supports_zero_clone_rollback(matcher, max_d)
    eff_max_d = max_d
    if not use_zc and not supports_deep_copy(matcher):
        rb_cap = _effective_rollback_cap(matcher, max_d)
        if rb_cap <= 0 or not supports_zero_clone_rollback(matcher, rb_cap):
            return _singleton_tree(root_tok, match_len=tree.match_len, hit_count=tree.hit_count)
        eff_max_d = rb_cap
        use_zc = True

    if use_zc:
        children = tree.children_map()
        survived: set[int] = {0}
        stack: list[tuple[int, int]] = [(0, 0)]
        consumed_depth = 0
        try:
            while stack:
                u, pos = stack[-1]
                ch = children[u]
                if pos >= len(ch):
                    stack.pop()
                    if u != 0:
                        rollback_matcher_exact(matcher, 1)
                        consumed_depth -= 1
                    continue
                stack[-1] = (u, pos + 1)
                j = ch[pos]
                dt = int(tree.tokens[j])
                if not _token_in_bounds(dt, stop_token_ids, eff_vocab_size, old_to_new):
                    continue
                if int(matcher.try_consume_tokens([dt])) != 1:
                    continue
                consumed_depth += 1
                stopped = bool(matcher.is_stopped())
                ff = [] if stopped else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                has_pruned = (
                    (not stopped)
                    and (not ff)
                    and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                )
                is_terminal = stopped or bool(ff) or (not has_pruned)
                if strict_ff_boundary and is_terminal:
                    rollback_matcher_exact(matcher, 1)
                    consumed_depth -= 1
                    continue
                survived.add(j)
                if is_terminal or not children[j] or consumed_depth >= eff_max_d:
                    rollback_matcher_exact(matcher, 1)
                    consumed_depth -= 1
                else:
                    stack.append((j, 0))
        finally:
            if consumed_depth > 0:
                rollback_matcher_exact(matcher, consumed_depth)

        kept_toks = [root_tok]
        kept_parents = [-1]
        kept_depths = [0]
        old_to_kept = {0: 0}
        for j in range(1, tree.size):
            if j not in survived:
                continue
            p_new = old_to_kept[int(tree.parent_ids[j])]
            new_idx = len(kept_toks)
            old_to_kept[j] = new_idx
            kept_toks.append(int(tree.tokens[j]))
            kept_parents.append(p_new)
            kept_depths.append(kept_depths[p_new] + 1)
        return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths)

    kept_toks = [root_tok]
    kept_parents = [-1]
    kept_depths = [0]
    old_to_kept = {0: 0}
    # Legacy fallback for minimal mocks lacking `try_consume_tokens`/`rollback` or exceeding rollback cap.
    sim_states: dict[int, Any] = {0: matcher.deep_copy()}
    # Count remaining children in original tree so we can move (skip final deep_copy) on last child.
    rem_children = [0] * tree.size
    for j in range(1, tree.size):
        rem_children[int(tree.parent_ids[j])] += 1

    for j in range(1, tree.size):
        p_old = int(tree.parent_ids[j])
        rem_children[p_old] -= 1
        p_new = old_to_kept.get(p_old)
        if p_new is None:
            continue
        sim_parent = sim_states.get(p_new)
        if sim_parent is None:
            continue

        dt = int(tree.tokens[j])
        if not _token_in_bounds(dt, stop_token_ids, eff_vocab_size, old_to_new):
            continue
        if not sim_parent.validate_tokens([dt]):
            continue

        # Reuse parent's sim on its last original child to halve deep_copy overhead.
        if rem_children[p_old] == 0:
            sim_child = sim_parent
            sim_states[p_new] = None
        else:
            sim_child = sim_parent.deep_copy()

        if not sim_child.consume_token(dt):
            continue

        stopped = bool(sim_child.is_stopped())
        ff = [] if stopped else [int(t) for t in sim_child.compute_ff_tokens() if int(t) not in stop_token_ids]
        has_pruned = (not stopped) and (not ff) and _matcher_has_any_pruned_token(sim_child, json_gram, new_to_old)
        is_terminal = stopped or bool(ff) or (not has_pruned)

        if strict_ff_boundary and is_terminal:
            continue

        new_idx = len(kept_toks)
        old_to_kept[j] = new_idx
        kept_toks.append(dt)
        kept_parents.append(p_new)
        kept_depths.append(kept_depths[p_new] + 1)
        sim_states[new_idx] = None if is_terminal else sim_child

    return _rebuild_tree(tree, kept_toks, kept_parents, kept_depths)


def _singleton_tree(root_tok: int, *, match_len: int = 0, hit_count: int = 0) -> DraftTree:
    return DraftTree(
        tokens=(int(root_tok),),
        parent_ids=(-1,),
        depths=(0,),
        causal_mask=np.ones((1, 1), dtype=np.bool_),
        confidence=0.0,
        match_len=int(match_len),
        hit_count=int(hit_count),
        is_linear=True,
        mode="fallback_k0",
    )


def _rebuild_tree(
    orig: DraftTree,
    kept_toks: list[int],
    kept_parents: list[int],
    kept_depths: list[int],
) -> DraftTree:
    if len(kept_toks) <= 1:
        return _singleton_tree(kept_toks[0], match_len=orig.match_len, hit_count=orig.hit_count)
    is_lin = _is_linear_parents(kept_parents)
    mode = "linear" if is_lin else "tree"
    return DraftTree(
        tokens=tuple(kept_toks),
        parent_ids=tuple(kept_parents),
        depths=tuple(kept_depths),
        causal_mask=build_causal_mask(kept_parents),
        confidence=orig.confidence,
        match_len=orig.match_len,
        hit_count=orig.hit_count,
        is_linear=is_lin,
        mode=mode,
    )


def verify_tree_greedy(
    tree: DraftTree,
    predicted_tokens: Sequence[int],
    *,
    stop_token_ids: AbstractSet[int] = frozenset(),
) -> tuple[list[int], list[int], int]:
    """Exact greedy root-to-leaf verification against target `predicted_tokens[0..T_tree-1]`.

    Returns `(accepted_node_ids, accepted_draft_tokens, bonus_token)`:
      - `accepted_node_ids`: `[0, u_1, ..., u_k]` (length `k + 1`, depths `0..k`), whose KV
        vectors must be compacted in-place into cache slots `[off, off + k + 1)`.
      - `accepted_draft_tokens`: `[tree.tokens[u_1], ..., tree.tokens[u_k]]` (length `k`).
      - `bonus_token`: `predicted_tokens[accepted_node_ids[-1]]` (the next token predicted from
        the deepest accepted node; becomes root node 0 of the next step unless it is a stop token).
    """
    if len(predicted_tokens) < tree.size:
        raise ValueError(f"Expected >= {tree.size} predicted tokens, got {len(predicted_tokens)}")
    children = tree.children_map()
    accepted_nodes: list[int] = [0]
    accepted_drafts: list[int] = []
    cur = 0
    while True:
        pred = int(predicted_tokens[cur])
        if pred in stop_token_ids:
            return accepted_nodes, accepted_drafts, pred
        matched_child = -1
        for child in children[cur]:
            if int(tree.tokens[child]) == pred:
                matched_child = child
                break
        if matched_child < 0:
            return accepted_nodes, accepted_drafts, pred
        accepted_drafts.append(pred)
        accepted_nodes.append(matched_child)
        cur = matched_child


class SessionSuffixTree:
    """Zero-VRAM bounded-LRU Session+Dynamic Suffix-Tree Drafter (`<= 4 MiB` hard cap).

    Maintains a fixed-size flat `int32` circular token buffer plus 2/3/4-gram hash chains:
      - Total backing array memory is strictly bounded `<= max_bytes` (default `1.75 MiB <= 4 MiB`)
        regardless of how many millions of tokens are streamed across turns.
      - Deferred indexing (`end_pos = write_pos - 1` is only indexed once `write_pos` is written
        with a non-sentinel continuation) guarantees 0 EOF self-match bugs by construction.
      - Frequency-weighted greedy best-first expansion maximizes expected accepted tokens under
        `T_tree` node budget (default `T_tree in {6, 8, 12}`), emitting only observed coherent
        continuations (0 chimeras).
    """

    def __init__(
        self,
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        ring_cap: int | None = None,
        hash_size: int | None = None,
        max_ngram: int = 4,
        min_ngram: int = 2,
        max_chain_walk: int = 40,
        max_matched_hits: int = 24,
        max_back_ext: int = 12,
        depth_discount: float = 0.92,
        adaptive_gate: bool = True,
    ) -> None:
        self.max_bytes = max(65_536, int(max_bytes))
        self.max_ngram = max(2, min(4, int(max_ngram)))
        self.min_ngram = max(2, min(self.max_ngram, int(min_ngram)))
        self.max_chain_walk = max(4, int(max_chain_walk))
        self.max_matched_hits = max(4, int(max_matched_hits))
        self.max_back_ext = max(0, int(max_back_ext))
        self.depth_discount = float(depth_discount)
        self.adaptive_gate = bool(adaptive_gate)

        # Size backing arrays to stay comfortably within `max_bytes` (target <= 85% for headroom).
        # 4 arrays of size `ring_cap` (ring + prev2/3/4) + 3 arrays of size `hash_size` (head2/3/4), 4 B each.
        if ring_cap is None or hash_size is None:
            budget_ints = int((self.max_bytes * 0.85) // 4)
            # Pick equal power-of-2 ring_cap & hash_size: 7 * cap <= budget_ints -> cap <= budget_ints // 7.
            cap_pow2 = 1 << max(10, (max(1024, budget_ints // 7)).bit_length() - 1)
            cap_pow2 = min(cap_pow2, 65_536)
            eff_ring = cap_pow2 if ring_cap is None else int(ring_cap)
            eff_hash = cap_pow2 if hash_size is None else int(hash_size)
        else:
            eff_ring = int(ring_cap)
            eff_hash = int(hash_size)

        if eff_ring < 256 or (eff_ring & (eff_ring - 1)) != 0:
            raise ValueError(f"ring_cap must be a power of 2 >= 256, got {eff_ring}")
        if eff_hash < 256 or (eff_hash & (eff_hash - 1)) != 0:
            raise ValueError(f"hash_size must be a power of 2 >= 256, got {eff_hash}")
        total_arr_bytes = (4 * eff_ring + 3 * eff_hash) * 4
        if total_arr_bytes > self.max_bytes:
            raise ValueError(
                f"Backing array footprint {total_arr_bytes} B exceeds max_bytes={self.max_bytes} B"
            )

        self._ring_cap: int = eff_ring
        self._ring_mask: int = eff_ring - 1
        self._hash_size: int = eff_hash
        self._hash_mask: int = eff_hash - 1

        self._ring: array = array("i", [_SENTINEL]) * eff_ring
        self._prev2: array = array("i", [_SENTINEL]) * eff_ring
        self._prev3: array = array("i", [_SENTINEL]) * eff_ring
        self._prev4: array = array("i", [_SENTINEL]) * eff_ring
        self._head2: array = array("i", [_SENTINEL]) * eff_hash
        self._head3: array = array("i", [_SENTINEL]) * eff_hash
        self._head4: array = array("i", [_SENTINEL]) * eff_hash

        # Monotonic logical stream position (never wraps; mapped into ring via `& _ring_mask`).
        self._write_pos: int = 0
        self._run_len: int = 0  # non-sentinel consecutive tokens ending at `_write_pos - 1`
        self._turns_ingested: int = 0

        # Active request tracking for incremental O(delta) `draft_tree(context)` sync.
        self._req_start_pos: int = 0
        self._req_len: int = 0
        self._req_anchors: list[tuple[int, int]] = []

        # Online adaptive confidence-gate state (per request).
        self._ema_accept: float = 1.0
        self._consecutive_misses: int = 0
        self._total_attempts: int = 0
        self._total_accepted: int = 0
        self._k0_fallbacks: int = 0

    @property
    def ring_cap(self) -> int:
        return self._ring_cap

    @property
    def total_tokens_streamed(self) -> int:
        return self._write_pos

    def memory_bytes(self) -> int:
        """Exact resident byte size of all flat index buffers."""
        return (
            len(self._ring)
            + len(self._prev2)
            + len(self._prev3)
            + len(self._prev4)
            + len(self._head2)
            + len(self._head3)
            + len(self._head4)
        ) * self._ring.itemsize

    def reset_session(self) -> None:
        """Clear all session history, active request state, and adaptive gate stats."""
        cap = self._ring_cap
        hs = self._hash_size
        self._ring = array("i", [_SENTINEL]) * cap
        self._prev2 = array("i", [_SENTINEL]) * cap
        self._prev3 = array("i", [_SENTINEL]) * cap
        self._prev4 = array("i", [_SENTINEL]) * cap
        self._head2 = array("i", [_SENTINEL]) * hs
        self._head3 = array("i", [_SENTINEL]) * hs
        self._head4 = array("i", [_SENTINEL]) * hs
        self._write_pos = 0
        self._run_len = 0
        self._turns_ingested = 0
        self.reset_request_state()

    def reset_request_state(self) -> None:
        """Reset per-request tracking & adaptive confidence gate while keeping session history."""
        self._req_start_pos = self._write_pos
        self._req_len = 0
        self._req_anchors.clear()
        self._ema_accept = 1.0
        self._consecutive_misses = 0

    def _append_sentinel(self) -> None:
        if self._run_len == 0:
            return
        slot = self._write_pos & self._ring_mask
        self._ring[slot] = _SENTINEL
        self._prev2[slot] = _SENTINEL
        self._prev3[slot] = _SENTINEL
        self._prev4[slot] = _SENTINEL
        self._write_pos += 1
        self._run_len = 0

    def _append_tokens(self, tokens: Sequence[int]) -> None:
        """Stream `tokens` into the bounded ring with deferred n-gram indexing.

        Invariant: when token `t` is written at `pos`, n-grams ending at `end_pos = pos - 1`
        are indexed ONLY because `t` (a non-sentinel continuation) now exists at `end_pos + 1`.
        Thus `end_pos == _write_pos - 1` (tail EOF) is NEVER present in `_head2/_head3/_head4`.
        """
        ring = self._ring
        prev2 = self._prev2
        prev3 = self._prev3
        prev4 = self._prev4
        head2 = self._head2
        head3 = self._head3
        head4 = self._head4
        rmask = self._ring_mask
        hmask = self._hash_mask
        wp = self._write_pos
        rlen = self._run_len
        max_ng = self.max_ngram
        m1 = _M1
        m2 = _M2
        m3 = _M3
        m4 = _M4

        for raw_t in tokens:
            t = int(raw_t)
            if t < 0:
                if rlen > 0:
                    slot = wp & rmask
                    ring[slot] = _SENTINEL
                    prev2[slot] = _SENTINEL
                    prev3[slot] = _SENTINEL
                    prev4[slot] = _SENTINEL
                    wp += 1
                    rlen = 0
                continue

            # Index n-grams ending at `end_pos = wp - 1` now that continuation `t` is arriving at `wp`.
            if rlen >= 2:
                end_pos = wp - 1
                eslot = end_pos & rmask
                t1 = ring[eslot]
                t0 = ring[(end_pos - 1) & rmask]
                h2 = ((t0 * m1) ^ (t1 * m2)) & hmask
                prev2[eslot] = head2[h2]
                head2[h2] = end_pos

                if rlen >= 3 and max_ng >= 3:
                    tm1 = ring[(end_pos - 2) & rmask]
                    h3 = ((((tm1 * m1) ^ (t0 * m2)) * m3) ^ t1) & hmask
                    prev3[eslot] = head3[h3]
                    head3[h3] = end_pos

                    if rlen >= 4 and max_ng >= 4:
                        tm2 = ring[(end_pos - 3) & rmask]
                        h4 = ((((((tm2 * m1) ^ (tm1 * m2)) * m3) ^ t0) * m4) ^ t1) & hmask
                        prev4[eslot] = head4[h4]
                        head4[h4] = end_pos

            slot = wp & rmask
            ring[slot] = t
            prev2[slot] = _SENTINEL
            prev3[slot] = _SENTINEL
            prev4[slot] = _SENTINEL
            wp += 1
            rlen += 1

        self._write_pos = wp
        self._run_len = rlen

    def add_session_tokens(self, tokens: Sequence[int]) -> None:
        """Ingest a completed turn / file / prior context into the bounded session ring."""
        if not tokens:
            return
        self._append_sentinel()
        self._append_tokens(tokens)
        self._append_sentinel()
        self._turns_ingested += 1
        # Invalidate active request tracking so next `draft_tree` starts a fresh request segment.
        self._req_len = 0
        self._req_anchors.clear()
        self._req_start_pos = self._write_pos

    def begin_request(self, prompt_tokens: Sequence[int]) -> None:
        """Start a new active request (keeps prior session corpus, inserts boundary sentinel)."""
        self._append_sentinel()
        self.reset_request_state()
        self._req_start_pos = self._write_pos
        if prompt_tokens:
            self._append_tokens(prompt_tokens)
            self._req_len = len(prompt_tokens)
            self._update_req_anchors(prompt_tokens)

    def commit_tokens(self, new_tokens: Sequence[int]) -> None:
        """Append newly verified/accepted tokens to the active request stream."""
        if not new_tokens:
            return
        self._append_tokens(new_tokens)
        self._req_len += len(new_tokens)

    def _update_req_anchors(self, context: Sequence[int]) -> None:
        n = len(context)
        if n == 0:
            self._req_anchors.clear()
            return
        idxs = sorted({0, n // 2, max(0, n - 2), n - 1})
        self._req_anchors = [(idx, int(context[idx])) for idx in idxs]

    def _sync_context(self, context: Sequence[int]) -> None:
        """Incrementally sync `context` (prompt + accepted tokens) into the ring in O(delta)."""
        c_len = len(context)
        if c_len == 0:
            return
        matches_active = self._req_len > 0 and c_len >= self._req_len
        if matches_active:
            for idx, val in self._req_anchors:
                if int(context[idx]) != val:
                    matches_active = False
                    break
        if matches_active:
            if c_len > self._req_len:
                self._append_tokens(context[self._req_len :])
                self._req_len = c_len
                self._update_req_anchors(context)
        else:
            self.begin_request(context)

    def record_outcome(self, n_draft_proposed: int, n_draft_accepted: int) -> None:
        """Update online adaptive confidence gate after a verification step."""
        prop = max(0, int(n_draft_proposed))
        acc = max(0, int(n_draft_accepted))
        if prop <= 0:
            return
        self._total_attempts += 1
        self._total_accepted += acc
        self._ema_accept = 0.70 * self._ema_accept + 0.30 * float(acc)
        if acc == 0:
            self._consecutive_misses += 1
        else:
            self._consecutive_misses = 0

    def stats(self) -> dict[str, Any]:
        return {
            "memory_bytes": self.memory_bytes(),
            "max_bytes": self.max_bytes,
            "ring_cap": self._ring_cap,
            "hash_size": self._hash_size,
            "tokens_streamed": self._write_pos,
            "turns_ingested": self._turns_ingested,
            "total_attempts": self._total_attempts,
            "total_accepted": self._total_accepted,
            "mean_draft_accepted": (
                float(self._total_accepted) / float(self._total_attempts)
                if self._total_attempts > 0
                else 0.0
            ),
            "ema_accept": round(self._ema_accept, 4),
            "consecutive_misses": self._consecutive_misses,
            "k0_fallbacks": self._k0_fallbacks,
        }

    def _lookup_occurrences(
        self,
        context: Sequence[int],
    ) -> tuple[list[tuple[int, int]], int]:
        """Find verified suffix occurrences `(occ_end_pos, match_len)` and `max_match_len`."""
        c_len = len(context)
        if c_len < self.min_ngram or self._write_pos <= self.min_ngram:
            return [], 0

        ring = self._ring
        rmask = self._ring_mask
        hmask = self._hash_mask
        wp = self._write_pos
        eof_pos = wp - 1  # Tail EOF: strictly excluded from matching!
        min_live = max(0, wp - self._ring_cap)
        max_walk = self.max_chain_walk
        max_hits = self.max_matched_hits
        max_ext = self.max_back_ext

        t1 = int(context[-1])
        t0 = int(context[-2])

        # Try longest available order first (4 -> 3 -> 2).
        max_order = min(self.max_ngram, c_len)
        for ng in range(max_order, self.min_ngram - 1, -1):
            if ng == 4:
                tm1 = int(context[-3])
                tm2 = int(context[-4])
                h = ((((((tm2 * _M1) ^ (tm1 * _M2)) * _M3) ^ t0) * _M4) ^ t1) & hmask
                occ = self._head4[h]
                prev_arr = self._prev4
            elif ng == 3:
                tm1 = int(context[-3])
                h = ((((tm1 * _M1) ^ (t0 * _M2)) * _M3) ^ t1) & hmask
                occ = self._head3[h]
                prev_arr = self._prev3
                tm2 = 0
            else:
                h = ((t0 * _M1) ^ (t1 * _M2)) & hmask
                occ = self._head2[h]
                prev_arr = self._prev2
                tm1 = 0
                tm2 = 0

            min_valid_end = min_live + ng - 1
            hits: list[tuple[int, int]] = []
            max_mlen = 0
            steps = 0
            while occ >= min_valid_end and steps < max_walk:
                steps += 1
                nxt_occ = prev_arr[occ & rmask]
                # Guard: never self-match at tail EOF and ensure continuation exists and is non-sentinel.
                if occ < eof_pos and ring[(occ + 1) & rmask] != _SENTINEL:
                    # Verify exact n-gram tokens (eliminates hash collisions).
                    if (
                        ring[occ & rmask] == t1
                        and ring[(occ - 1) & rmask] == t0
                        and (ng < 3 or ring[(occ - 2) & rmask] == tm1)
                        and (ng < 4 or ring[(occ - 3) & rmask] == tm2)
                    ):
                        # Extend backwards up to `max_ext` tokens to measure exact suffix match length.
                        mlen = ng
                        ext_cap = min(max_ext, c_len - ng, occ - min_live - ng + 1)
                        for ek in range(ext_cap):
                            pos_b = occ - ng - ek
                            rb = ring[pos_b & rmask]
                            if rb == _SENTINEL or rb != int(context[c_len - 1 - ng - ek]):
                                break
                            mlen += 1
                        hits.append((occ, mlen))
                        if mlen > max_mlen:
                            max_mlen = mlen
                        if len(hits) >= max_hits:
                            break
                if nxt_occ >= occ:
                    # Defensive cycle guard against any corrupted chain.
                    break
                occ = nxt_occ

            if hits:
                return hits, max_mlen

        return [], 0

    def _effective_budget(
        self,
        budget: int,
        max_mlen: int,
        hit_count: int,
        top_share: float,
        has_recent_hit: bool,
    ) -> int:
        """Adaptive confidence gate: return `1` (`K=0`) on low-confidence cold prose."""
        if budget <= 1 or hit_count <= 0:
            return 1
        if not self.adaptive_gate:
            return budget

        cm = self._consecutive_misses
        ema = self._ema_accept

        if max_mlen >= 4:
            if cm >= 6 and max_mlen == 4 and hit_count == 1:
                return min(budget, 4)
            return budget

        if max_mlen == 3:
            if cm >= 3 and hit_count == 1 and not has_recent_hit:
                return 1
            if cm >= 4 and top_share < 0.65:
                return 1
            if cm >= 2:
                return min(budget, 4)
            if ema >= 0.8 or hit_count >= 2 or has_recent_hit:
                return budget
            return min(budget, 8)

        # max_mlen == 2: high collision rate on cold English prose -> strictly gated!
        # Cross-turn session 2-grams require high EMA/multi-hit confidence, whereas an
        # active-request in-prompt 2-gram (`has_recent_hit`) with zero consecutive misses
        # (`cm == 0`) recovers unique grounded-QA/code copies while 1 miss immediately gates it.
        if cm >= 2:
            return 1
        if cm == 1 and not (hit_count >= 3 and top_share >= 0.70 and ema >= 1.2):
            return 1
        if ema >= 1.2 and (hit_count >= 2 or has_recent_hit):
            return min(budget, 6)
        if hit_count >= 2 and top_share >= 0.60:
            return min(budget, 6)
        if has_recent_hit and cm == 0:
            return min(budget, 5)
        return 1

    def draft_tree(
        self,
        context: Sequence[int],
        *,
        budget: int = 12,
        matcher: Any = None,
        stop_token_ids: AbstractSet[int] = frozenset(),
        json_gram: Any = None,
        vocab_size: int | None = None,
        new_to_old: np.ndarray | None = None,
        old_to_new: np.ndarray | None = None,
        strict_ff_boundary: bool = False,
        auto_sync: bool = True,
        linear_only: bool = False,
    ) -> DraftTree:
        """Build a frequency-ranked speculative `DraftTree` rooted at `context[-1]`.

        Returns a `DraftTree` of size `1 <= T_tree <= budget`, with `tokens[0] == context[-1]`,
        `parent_ids[0] == -1`, `depths[0] == 0`, and `[T_tree, T_tree]` boolean `causal_mask`.
        When `matcher` is provided, invalid / stopped / post-ff branches are pruned on the fly
        during greedy expansion so grammar-valid alternatives receive the full node budget.
        """
        if not context:
            raise ValueError("context must contain at least 1 token (root token)")
        root_tok = int(context[-1])
        eff_req_budget = max(1, int(budget))
        if auto_sync:
            self._sync_context(context)
        if eff_req_budget <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        hits, max_mlen = self._lookup_occurrences(context)
        if not hits:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        ring = self._ring
        rmask = self._ring_mask
        wp = self._write_pos
        req_start = self._req_start_pos

        # Filter to high-precision matches near `max_mlen` and compute occurrence weights.
        mlen_floor = max(self.min_ngram, max_mlen - 1) if max_mlen >= 5 else max_mlen
        weighted_hits: list[tuple[int, float]] = []
        first_tok_weights: dict[int, float] = {}
        total_w = 0.0
        has_recent = False
        for occ, mlen in hits:
            if mlen < mlen_floor:
                continue
            w = 1.0 if mlen == max_mlen else 0.35
            if occ >= req_start:
                w *= 1.15
                has_recent = True
            nt = ring[(occ + 1) & rmask]
            if nt == _SENTINEL:
                continue
            weighted_hits.append((occ, w))
            first_tok_weights[nt] = first_tok_weights.get(nt, 0.0) + w
            total_w += w

        if not weighted_hits or total_w <= 0.0:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok)

        top_share = max(first_tok_weights.values()) / total_w
        eff_budget = self._effective_budget(
            eff_req_budget, max_mlen, len(weighted_hits), top_share, has_recent
        )
        if eff_budget <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok, match_len=max_mlen, hit_count=len(weighted_hits))

        # Check grammar root precondition before spending time expanding the trie.
        eff_vocab_size = _resolve_eff_vocab_size(vocab_size, json_gram)
        max_depth = eff_budget - 1
        use_zc_matcher = False
        root_sim: Any = None
        if matcher is not None:
            if matcher.is_stopped() or not _matcher_has_any_pruned_token(matcher, json_gram, new_to_old):
                self._k0_fallbacks += 1
                return _singleton_tree(root_tok, match_len=max_mlen, hit_count=len(weighted_hits))
            use_zc_matcher = supports_zero_clone_rollback(matcher, max_depth)
            if not use_zc_matcher and not supports_deep_copy(matcher):
                rb_cap = _effective_rollback_cap(matcher, max_depth)
                if rb_cap <= 0 or not supports_zero_clone_rollback(matcher, rb_cap):
                    self._k0_fallbacks += 1
                    return _singleton_tree(root_tok, match_len=max_mlen, hit_count=len(weighted_hits))
                max_depth = rb_cap
                use_zc_matcher = True
            if not use_zc_matcher:
                root_sim = matcher.deep_copy()

        # Build compact local continuation trie (only coherent empirically observed paths!).
        # Flat arrays for local trie nodes:
        #   trie_tok[nid], trie_w[nid], trie_children[nid]: dict[tok -> child_nid]
        trie_tok: list[int] = [root_tok]
        trie_w: list[float] = [total_w]
        trie_children: list[dict[int, int]] = [{}]

        for occ, w in weighted_hits:
            cur = 0
            max_d = min(max_depth, wp - 1 - occ)
            for d in range(1, max_d + 1):
                tok = ring[(occ + d) & rmask]
                if tok == _SENTINEL:
                    break
                ch_map = trie_children[cur]
                nxt = ch_map.get(tok)
                if nxt is None:
                    nxt = len(trie_tok)
                    ch_map[tok] = nxt
                    trie_tok.append(tok)
                    trie_w.append(w)
                    trie_children.append({})
                else:
                    trie_w[nxt] += w
                cur = nxt

        # Frequency-ranked greedy best-first expansion (or single best chain if `linear_only=True`).
        out_tokens: list[int] = [root_tok]
        out_parents: list[int] = [-1]
        out_depths: list[int] = [0]
        sim_by_out: list[Any] = [root_sim]
        gamma = self.depth_discount
        gamma_pow = [gamma**d for d in range(max_depth + 2)]

        if linear_only:
            if use_zc_matcher and matcher is not None:
                cur_trie = 0
                consumed_depth = 0
                try:
                    while len(out_tokens) < eff_budget:
                        ch_map = trie_children[cur_trie]
                        if not ch_map:
                            break
                        # Timsort is stable: preserves exact insertion-order tie-breaking of `cw > best_w`.
                        ordered_ch = sorted(ch_map.items(), key=lambda kv: -trie_w[kv[1]])
                        best_child = -1
                        best_terminal = False
                        for tok, cnid in ordered_ch:
                            if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                                continue
                            if int(matcher.try_consume_tokens([tok])) != 1:
                                continue
                            consumed_depth += 1
                            stopped = bool(matcher.is_stopped())
                            ff = (
                                []
                                if stopped
                                else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                            )
                            has_p = (
                                (not stopped)
                                and (not ff)
                                and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                            )
                            term = stopped or bool(ff) or (not has_p)
                            if strict_ff_boundary and term:
                                rollback_matcher_exact(matcher, 1)
                                consumed_depth -= 1
                                continue
                            best_child = cnid
                            best_terminal = term
                            break
                        if best_child < 0:
                            break
                        cur_out = len(out_tokens)
                        out_tokens.append(trie_tok[best_child])
                        out_parents.append(cur_out - 1)
                        out_depths.append(out_depths[-1] + 1)
                        if best_terminal:
                            break
                        cur_trie = best_child
                finally:
                    if consumed_depth > 0:
                        rollback_matcher_exact(matcher, consumed_depth)
            else:
                cur_trie = 0
                cur_out = 0
                while len(out_tokens) < eff_budget:
                    ch_map = trie_children[cur_trie]
                    if not ch_map:
                        break
                    # Pick highest-weight valid child.
                    best_child = -1
                    best_w = -1.0
                    best_sim = None
                    best_terminal = False
                    for tok, cnid in ch_map.items():
                        cw = trie_w[cnid]
                        if cw <= best_w:
                            continue
                        if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                            continue
                        if matcher is not None:
                            p_sim = sim_by_out[cur_out]
                            if p_sim is None or not p_sim.validate_tokens([tok]):
                                continue
                            c_sim = p_sim.deep_copy()
                            if not c_sim.consume_token(tok):
                                continue
                            stopped = bool(c_sim.is_stopped())
                            ff = [] if stopped else [int(t) for t in c_sim.compute_ff_tokens() if int(t) not in stop_token_ids]
                            has_p = (not stopped) and (not ff) and _matcher_has_any_pruned_token(c_sim, json_gram, new_to_old)
                            term = stopped or bool(ff) or (not has_p)
                            if strict_ff_boundary and term:
                                continue
                            best_sim = None if term else c_sim
                            best_terminal = term
                        best_w = cw
                        best_child = cnid
                    if best_child < 0:
                        break
                    cur_out = len(out_tokens)
                    out_tokens.append(trie_tok[best_child])
                    out_parents.append(cur_out - 1)
                    out_depths.append(out_depths[-1] + 1)
                    sim_by_out.append(best_sim)
                    if best_terminal:
                        break
                    cur_trie = best_child
        else:
            # Max-heap entries: (-score, depth, tie_seq, trie_nid, parent_out_id)
            heap: list[tuple[float, int, int, int, int]] = []
            tie_seq = 0
            for tok, cnid in trie_children[0].items():
                score = (trie_w[cnid] / total_w) * gamma_pow[1]
                tie_seq += 1
                heapq.heappush(heap, (-score, 1, tie_seq, cnid, 0))

            if use_zc_matcher and matcher is not None:
                out_paths: list[tuple[int, ...]] = [()]
                out_can_expand: list[bool] = [True]
                cur_path: list[int] = []
                try:
                    while heap and len(out_tokens) < eff_budget:
                        _neg_sc, depth, _ts, cnid, parent_out = heapq.heappop(heap)
                        tok = trie_tok[cnid]
                        if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                            continue
                        if not out_can_expand[parent_out]:
                            continue

                        target_path = out_paths[parent_out]
                        lca = 0
                        lim = min(len(cur_path), len(target_path))
                        while lca < lim and cur_path[lca] == target_path[lca]:
                            lca += 1
                        if len(cur_path) > lca:
                            rollback_matcher_exact(matcher, len(cur_path) - lca)
                            del cur_path[lca:]
                        if lca < len(target_path):
                            need = list(target_path[lca:])
                            n_ok = int(matcher.try_consume_tokens(need))
                            cur_path.extend(need[:n_ok])
                            if n_ok != len(need):
                                raise RuntimeError(
                                    f"Zero-clone suffix tree replay failed: consumed {n_ok}/{len(need)} parent tokens."
                                )

                        if int(matcher.try_consume_tokens([tok])) != 1:
                            continue
                        cur_path.append(tok)
                        stopped = bool(matcher.is_stopped())
                        ff = (
                            []
                            if stopped
                            else [int(t) for t in matcher.compute_ff_tokens() if int(t) not in stop_token_ids]
                        )
                        has_p = (
                            (not stopped)
                            and (not ff)
                            and _matcher_has_any_pruned_token(matcher, json_gram, new_to_old)
                        )
                        is_term = stopped or bool(ff) or (not has_p)
                        if strict_ff_boundary and is_term:
                            rollback_matcher_exact(matcher, 1)
                            cur_path.pop()
                            continue

                        can_expand = not is_term
                        new_out = len(out_tokens)
                        out_tokens.append(tok)
                        out_parents.append(parent_out)
                        out_depths.append(depth)
                        out_paths.append(target_path + (tok,))
                        out_can_expand.append(can_expand)

                        if can_expand and depth < max_depth:
                            ch_map = trie_children[cnid]
                            if ch_map:
                                nd = depth + 1
                                gp = gamma_pow[nd]
                                for _ctok, grand_nid in ch_map.items():
                                    sc = (trie_w[grand_nid] / total_w) * gp
                                    tie_seq += 1
                                    heapq.heappush(heap, (-sc, nd, tie_seq, grand_nid, new_out))
                finally:
                    if cur_path:
                        rollback_matcher_exact(matcher, len(cur_path))
            else:
                while heap and len(out_tokens) < eff_budget:
                    _neg_sc, depth, _ts, cnid, parent_out = heapq.heappop(heap)
                    tok = trie_tok[cnid]
                    if not _token_in_bounds(tok, stop_token_ids, eff_vocab_size, old_to_new):
                        continue

                    child_sim: Any = None
                    can_expand = True
                    if matcher is not None:
                        p_sim = sim_by_out[parent_out]
                        if p_sim is None or not p_sim.validate_tokens([tok]):
                            continue
                        c_sim = p_sim.deep_copy()
                        if not c_sim.consume_token(tok):
                            continue
                        stopped = bool(c_sim.is_stopped())
                        ff = [] if stopped else [int(t) for t in c_sim.compute_ff_tokens() if int(t) not in stop_token_ids]
                        has_p = (not stopped) and (not ff) and _matcher_has_any_pruned_token(c_sim, json_gram, new_to_old)
                        is_term = stopped or bool(ff) or (not has_p)
                        if strict_ff_boundary and is_term:
                            continue
                        can_expand = not is_term
                        child_sim = c_sim if can_expand else None

                    new_out = len(out_tokens)
                    out_tokens.append(tok)
                    out_parents.append(parent_out)
                    out_depths.append(depth)
                    sim_by_out.append(child_sim)

                    if can_expand and depth < max_depth:
                        ch_map = trie_children[cnid]
                        if ch_map:
                            nd = depth + 1
                            gp = gamma_pow[nd]
                            for _ctok, grand_nid in ch_map.items():
                                sc = (trie_w[grand_nid] / total_w) * gp
                                tie_seq += 1
                                heapq.heappush(heap, (-sc, nd, tie_seq, grand_nid, new_out))

        if len(out_tokens) <= 1:
            self._k0_fallbacks += 1
            return _singleton_tree(root_tok, match_len=max_mlen, hit_count=len(weighted_hits))

        is_lin = _is_linear_parents(out_parents)
        mode = "linear" if is_lin else "tree"
        confidence = min(1.0, top_share * min(1.0, float(max_mlen) / 4.0))
        return DraftTree(
            tokens=tuple(out_tokens),
            parent_ids=tuple(out_parents),
            depths=tuple(out_depths),
            causal_mask=build_causal_mask(out_parents),
            confidence=confidence,
            match_len=max_mlen,
            hit_count=len(weighted_hits),
            is_linear=is_lin,
            mode=mode,
        )


# Measured Qwen4-35B-A3B 256-expert MoE relative target verify cost C_tgt(w) for w drafted tokens
# (L_q = w + 1 tokens verified in parallel). Shared across fs-e6uu (Suffix -> MTP Cascade) and
# fs-3c4l (HybridSpec draft-side Dinkelbach dynamic length selector).
MOE_C_TGT: Mapping[int, float] = MappingProxyType(
    {
        0: 1.00,
        1: 1.20,
        2: 1.48,
        3: 1.73,
        4: 2.02,
        5: 2.18,
        6: 2.38,
        7: 2.55,
    }
)
MOE_SUFFIX_MAX_DRAFT_K: int = 3  # L_q <= 4 default cap on 256E MoE (avoids L_q=5 expert-union cliff)
MOE_SUFFIX_MIN_MATCH_LEN: int = 3
MOE_CPU_SUFFIX_COST: float = 0.002  # ~0.047 ms CPU lookup vs ~22 ms target MoE verify step


def _reject_bool_numeric(val: Any, name: str) -> None:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a numeric value, not bool; got {val!r}")


def select_dinkelbach_draft_len(
    p_hat: float,
    max_avail: int,
    *,
    cost_curve: Mapping[int, float] | None = None,
    max_w: int = MOE_SUFFIX_MAX_DRAFT_K,
    base_rows: int = 1,
    draft_overhead_per_tok: float = 0.0,
    fixed_overhead: float = MOE_CPU_SUFFIX_COST,
    min_rate: float | None = None,
) -> int:
    """Select Dinkelbach marginal-utility draft length `w*(p_hat) = argmax_w E[tok(w, p_hat)] / C(w)`.

    Under geometric per-token acceptance probability `p_hat in [0, 1]`, verifying `w` drafted
    tokens on top of `base_rows >= 1` pending anchor rows (`L_q = base_rows + w`) emits
    `E[tok(w, p_hat)] = sum_{i=0}^{w} p_hat^i` new tokens at relative cost
    `cost_curve[(base_rows - 1) + w] + fixed_overhead + w * draft_overhead_per_tok`.

    Returns `w* in [0, min(max_avail, max_w)]`. Fails closed (returns `0`) on non-finite / negative
    overheads, `min_rate=NaN/+inf`, `base_rows < 1`, or when no `w >= 1` strictly beats baseline
    `w = 0` (`1.0 / cost_curve[base_rows - 1]`) and `min_rate`. Rejects `bool` numeric arguments.
    """
    _reject_bool_numeric(p_hat, "p_hat")
    _reject_bool_numeric(max_avail, "max_avail")
    _reject_bool_numeric(max_w, "max_w")
    _reject_bool_numeric(base_rows, "base_rows")
    _reject_bool_numeric(draft_overhead_per_tok, "draft_overhead_per_tok")
    _reject_bool_numeric(fixed_overhead, "fixed_overhead")
    if min_rate is not None:
        _reject_bool_numeric(min_rate, "min_rate")

    eff_max_avail = int(max_avail)
    eff_max_w = int(max_w)
    eff_base_rows = int(base_rows)
    if eff_max_avail <= 0 or eff_max_w <= 0 or eff_base_rows < 1:
        return 0
    try:
        p_raw = float(p_hat)
        per_tok_oh = float(draft_overhead_per_tok)
        fix_oh = float(fixed_overhead)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(p_raw) or p_raw <= 0.0:
        return 0
    if not math.isfinite(per_tok_oh) or per_tok_oh < 0.0:
        return 0
    if not math.isfinite(fix_oh) or fix_oh < 0.0:
        return 0
    p = min(1.0, p_raw)

    curve = MOE_C_TGT if cost_curve is None else cost_curve
    base_idx = eff_base_rows - 1
    base_cost = curve.get(base_idx)
    if base_cost is None:
        return 0
    _reject_bool_numeric(base_cost, f"cost_curve[{base_idx}]")
    try:
        base_cost_f = float(base_cost)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(base_cost_f) or base_cost_f <= 0.0:
        return 0

    best_w = 0
    best_rate = 1.0 / base_cost_f
    if min_rate is not None:
        try:
            mr_val = float(min_rate)
        except (TypeError, ValueError):
            return 0
        if math.isnan(mr_val) or (math.isinf(mr_val) and mr_val > 0.0):
            return 0
        best_rate = max(best_rate, mr_val)

    cap = min(eff_max_avail, eff_max_w)
    p_pow = 1.0
    exp_tok = 1.0
    for w in range(1, cap + 1):
        c_raw = curve.get(base_idx + w)
        if c_raw is None:
            break
        _reject_bool_numeric(c_raw, f"cost_curve[{base_idx + w}]")
        try:
            c_val = float(c_raw)
        except (TypeError, ValueError):
            break
        if not math.isfinite(c_val) or c_val <= 0.0:
            break
        p_pow *= p
        exp_tok += p_pow
        total_cost = c_val + fix_oh + float(w) * per_tok_oh
        if not math.isfinite(total_cost) or total_cost <= 0.0:
            continue
        rate = exp_tok / total_cost
        if rate > best_rate:
            best_rate = rate
            best_w = w
    return best_w


@dataclass(frozen=True)
class PendingMtpPair:
    """One deferred `(token_id, prev_hidden, rope_pos)` input for stateful MTP KV catch-up (`fs-306e` / `fs-e6uu`)."""

    token_id: int
    prev_hidden: Any
    rope_pos: int


def _concat_hidden_axis1(arrays: Sequence[Any]) -> Any:
    """Concatenate `[1, 1, D]` hidden tensors along axis 1 without importing MLX eagerly."""
    h_list = [
        a.reshape(1, 1, -1) if getattr(a, "ndim", 3) != 3 else a
        for a in arrays
    ]
    if len(h_list) == 1:
        return h_list[0]
    first = h_list[0]
    if isinstance(first, np.ndarray):
        return np.concatenate(h_list, axis=1)
    if type(first).__module__.startswith("mlx"):
        import mlx.core as mx

        return mx.concatenate(h_list, axis=1)
    return np.concatenate([np.asarray(x) for x in h_list], axis=1)


class LazyMtpCatchupTracker:
    """Bounded lazy batched KV catch-up buffer (`<= 64` tail tokens) for stateful neural MTP drafters (`fs-306e` / `fs-e6uu`).

    During `SessionSuffixTree` streaks, accepted `(token_id, prev_hidden, rope_pos)` pairs are queued
    with `0` MTP forward passes. On a `suffix -> MTP` transition, `flush()` runs ONE batched catch-up
    pass.

    Overflow semantics:
      - When `auto_flush_fn` is provided (either on `__init__` or on `enqueue`/`enqueue_many`), hitting
        `max_pending` automatically flushes the full `<= max_pending` chunk in ONE batched pass so
        stateful MTP KV stays `0.0 ULP` exact with zero truncation and `cache_resets == 0` across
        arbitrary-length verbatim streaks (`>= 128` tokens).
      - When `auto_flush_fn` is `None`, the buffer keeps the most recent `max_pending` pairs and sets
        `overflowed=True` so the next `flush()` signals `reset_cache=True`.
    """

    def __init__(
        self,
        *,
        max_pending: int = 64,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        _reject_bool_numeric(max_pending, "max_pending")
        if int(max_pending) <= 0:
            raise ValueError(f"max_pending must be positive, got {max_pending}")
        self.max_pending: int = int(max_pending)
        self._auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = auto_flush_fn
        self.pending_pairs: list[PendingMtpPair] = []
        self.overflowed: bool = False
        self.catchup_calls: int = 0
        self.catchup_tokens: int = 0
        self.cache_resets: int = 0
        self.auto_flushes: int = 0

    def enqueue(
        self,
        token_id: int,
        prev_hidden: Any,
        rope_pos: int,
        *,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        """Queue one accepted token + pre-token hidden state without invoking the MTP drafter."""
        cb = auto_flush_fn if auto_flush_fn is not None else self._auto_flush_fn
        if cb is not None:
            if len(self.pending_pairs) >= self.max_pending:
                self.flush(cb)
                self.auto_flushes += 1
            self.pending_pairs.append(PendingMtpPair(int(token_id), prev_hidden, int(rope_pos)))
            if len(self.pending_pairs) >= self.max_pending:
                self.flush(cb)
                self.auto_flushes += 1
            return

        self.pending_pairs.append(PendingMtpPair(int(token_id), prev_hidden, int(rope_pos)))
        if len(self.pending_pairs) > self.max_pending:
            del self.pending_pairs[: len(self.pending_pairs) - self.max_pending]
            self.overflowed = True

    def enqueue_many(
        self,
        tokens: Sequence[int],
        hiddens: Sequence[Any],
        start_pos: int,
        *,
        auto_flush_fn: Callable[[list[int], Any, list[int], bool], None] | None = None,
    ) -> None:
        """Queue a contiguous accepted span starting at `start_pos`."""
        if len(tokens) != len(hiddens):
            raise ValueError(f"Mismatched tokens ({len(tokens)}) vs hiddens ({len(hiddens)})")
        cb = auto_flush_fn if auto_flush_fn is not None else self._auto_flush_fn
        if cb is not None and self.pending_pairs and (len(self.pending_pairs) + len(tokens)) > self.max_pending:
            self.flush(cb)
            self.auto_flushes += 1
        base = int(start_pos)
        for idx, (tok, h_i) in enumerate(zip(tokens, hiddens)):
            self.enqueue(int(tok), h_i, base + idx, auto_flush_fn=cb)

    def flush(
        self,
        warm_fn: Callable[[list[int], Any, list[int], bool], None],
    ) -> int:
        """Execute ONE batched catch-up pass for all queued pairs; returns flushed token count."""
        if not self.pending_pairs:
            return 0
        toks = [p.token_id for p in self.pending_pairs]
        positions = [p.rope_pos for p in self.pending_pairs]
        h_cat = _concat_hidden_axis1([p.prev_hidden for p in self.pending_pairs])
        need_reset = self.overflowed
        warm_fn(toks, h_cat, positions, need_reset)
        n_flushed = len(toks)
        self.catchup_calls += 1
        self.catchup_tokens += n_flushed
        if need_reset:
            self.cache_resets += 1
        self.pending_pairs.clear()
        self.overflowed = False
        return n_flushed

    def clear(self) -> None:
        self.pending_pairs.clear()
        self.overflowed = False


class CascadeRouterState:
    """Cost-calibrated `SessionSuffixTree -> MTP -> L_q=1` per-step route & telemetry controller (`fs-306e` / `fs-e6uu`)."""

    def __init__(
        self,
        *,
        hysteresis_k0: int = 1,
        mtp_breaker: MtpCircuitBreaker | Any | None = None,
    ) -> None:
        _reject_bool_numeric(hysteresis_k0, "hysteresis_k0")
        if int(hysteresis_k0) < 1:
            raise ValueError(f"hysteresis_k0 must be >= 1, got {hysteresis_k0}")
        self.hysteresis_k0: int = int(hysteresis_k0)
        self.mtp_breaker: MtpCircuitBreaker | Any | None = mtp_breaker
        self.consec_suffix_misses: int = 0
        self.suffix_verify_calls: int = 0
        self.mtp_verify_calls: int = 0
        self.k0_steps: int = 0
        self.hysteresis_suppressed_steps: int = 0
        self.suffix_proposed: int = 0
        self.suffix_accepted: int = 0
        self.mtp_proposed: int = 0
        self.mtp_accepted: int = 0
        self.transitions_suffix_to_mtp: int = 0
        self.transitions_mtp_to_suffix: int = 0
        self._last_spec_route: str | None = None

    def choose_route(
        self,
        suffix_drafts: Sequence[int],
        *,
        has_mtp: bool,
        seed_valid: bool,
        safe_k_mtp: int,
    ) -> str:
        """Select `'suffix'`, `'mtp'`, or `'k0'` using cost-calibrated hysteresis + circuit breaker."""
        if suffix_drafts:
            if self._last_spec_route == "mtp":
                self.transitions_mtp_to_suffix += 1
            self._last_spec_route = "suffix"
            self.consec_suffix_misses = 0
            return "suffix"

        self.consec_suffix_misses += 1
        if not has_mtp or not seed_valid or int(safe_k_mtp) <= 0:
            self.k0_steps += 1
            return "k0"
        if self.mtp_breaker is not None and self.mtp_breaker.tripped:
            self.k0_steps += 1
            return "k0"
        if self.consec_suffix_misses < self.hysteresis_k0:
            self.hysteresis_suppressed_steps += 1
            self.k0_steps += 1
            return "k0"

        if self._last_spec_route == "suffix":
            self.transitions_suffix_to_mtp += 1
        self._last_spec_route = "mtp"
        return "mtp"

    def record_suffix(self, n_proposed: int, n_accepted: int, drafter: SessionSuffixTree | None = None) -> None:
        self.suffix_verify_calls += 1
        self.suffix_proposed += int(n_proposed)
        self.suffix_accepted += int(n_accepted)
        if drafter is not None:
            drafter.record_outcome(int(n_proposed), int(n_accepted))

    def record_mtp(self, n_proposed: int, n_accepted: int, *, observe_breaker: bool = True) -> None:
        self.mtp_verify_calls += 1
        self.mtp_proposed += int(n_proposed)
        self.mtp_accepted += int(n_accepted)
        if observe_breaker and self.mtp_breaker is not None:
            self.mtp_breaker.observe(int(n_proposed), int(n_accepted))


__all__ = [
    "CascadeRouterState",
    "DraftTree",
    "LazyMtpCatchupTracker",
    "MOE_CPU_SUFFIX_COST",
    "MOE_C_TGT",
    "MOE_SUFFIX_MAX_DRAFT_K",
    "MOE_SUFFIX_MIN_MATCH_LEN",
    "PendingMtpPair",
    "SessionSuffixTree",
    "build_causal_mask",
    "prune_tree_with_grammar",
    "select_dinkelbach_draft_len",
    "verify_tree_greedy",
]
