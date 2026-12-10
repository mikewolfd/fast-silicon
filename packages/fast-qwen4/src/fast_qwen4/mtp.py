"""Chip-aware Lightning MTP speculative decoding for Qwen4 (`B == 1` only)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence, Set as AbstractSet
from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from fast_shared.grammar import (
    _effective_rollback_cap,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    take_ff_prefix,
)
from fast_shared.hw_check import probe_host_hardware, supports_apple10_nax
from fast_shared.mtp_breaker import (
    MtpCircuitBreaker as _MtpCircuitBreaker,
    MtpCircuitBreakerConfig,
    clear_mtp_breaker_hw_cache,
    is_apple9_hw as _is_apple9,
    recommended_mtp_breaker_config as _shared_recommended_mtp_breaker_config,
)
from fast_shared.suffix_drafter import (
    MOE_CPU_SUFFIX_COST,
    MOE_C_TGT,
    MOE_SUFFIX_MAX_DRAFT_K,
    MOE_SUFFIX_MIN_MATCH_LEN,
    CascadeRouterState,
    SessionSuffixTree,
    select_dinkelbach_draft_len,
)

from ._head import lm_head_argmax_rows, lm_head_topk_row
from .engine import GenerationItem, _is_repeat_abort
from .qsa import BatchQSAKVCache

if TYPE_CHECKING:
    from .engine import FastQwen4Engine
    from .model import Qwen4Cache, Qwen4LanguageModel
    from .rolling import Qwen4B1State

MAX_MTP_DRAFT_K = 4
MAX_MTP_VERIFY_ROWS = 5
_TOP_M_CONSTRAINED = 16
# Canonical Qwen4 vision control/pad IDs (`QWEN4_VISION_START_ID`, `QWEN4_VISION_END_ID`,
# `QWEN4_IMAGE_TOKEN_ID` from `.vision`, kept inline here to avoid importing PIL on text paths).
_QWEN4_VISION_TOKEN_IDS: frozenset[int] = frozenset((248053, 248054, 248056))


def _require_non_bool_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool; got {val!r}")
    return int(val)


def _sanitize_suffix_tokens(
    tokens: Sequence[int],
    excluded_ids: AbstractSet[int],
) -> list[int]:
    """Collapse contiguous vision/control spans into a single `-1` sentinel boundary."""
    if not excluded_ids:
        return [int(t) for t in tokens]
    out: list[int] = []
    in_excluded = False
    for raw_t in tokens:
        t = int(raw_t)
        if t in excluded_ids:
            if not in_excluded:
                out.append(-1)
                in_excluded = True
        else:
            out.append(t)
            in_excluded = False
    return out

_CACHED_HOST_HW: dict[str, Any] | None = None


def clear_mtp_probe_cache() -> None:
    """Clear the cached host hardware probe (used by tests)."""
    global _CACHED_HOST_HW
    _CACHED_HOST_HW = None
    clear_mtp_breaker_hw_cache()


def _get_host_hw() -> dict[str, Any]:
    global _CACHED_HOST_HW
    if _CACHED_HOST_HW is None:
        _CACHED_HOST_HW = probe_host_hardware()
    return _CACHED_HOST_HW


def recommended_mtp_draft_k(
    batch_size: int,
    *,
    has_grammar: bool = False,
    apple10_nax: bool | None = None,
    hw: dict[str, Any] | None = None,
) -> int:
    """Select Qwen4 Lightning MTP draft depth `K` strictly at `B == 1` (`0` for `B != 1`).

    Dispatches on active batch size BEFORE probing host hardware, loading MTP weights,
    or allocating draft caches:
    - `B != 1`: returns `0` immediately (auto-bypassed to avoid 256-expert MoE verify fan-out).
    - `B == 1` on Apple10+ NAX (M5): `K = 3` (prose & constrained JSON).
    - `B == 1` on positively identified Apple9 (M4): `K = 4` (prose) / `K = 3` (JSON).
    - Unknown / unsupported host: `0` (false NAX never implies M4).
    """
    if int(batch_size) != 1:
        return 0
    if apple10_nax is True:
        return 3
    info = hw if hw is not None else _get_host_hw()
    if apple10_nax is None and supports_apple10_nax(info):
        return 3
    if _is_apple9(info):
        return 3 if has_grammar else 4
    return 0


def recommended_mtp_breaker_config(
    *,
    has_grammar: bool = False,
    single_submission: bool = False,
    apple10_nax: bool | None = None,
    hw: dict[str, Any] | None = None,
) -> MtpCircuitBreakerConfig:
    """Return chip- and mode-aware break-even circuit breaker thresholds for `auto` MTP."""
    return _shared_recommended_mtp_breaker_config(
        has_grammar=has_grammar,
        single_submission=single_submission,
        apple10_nax=apple10_nax,
        hw=hw if hw is not None else _get_host_hw(),
    )


def can_use_single_submission_mtp(model: Qwen4LanguageModel) -> bool:
    """True iff every active PLE table supports device-side lookup with zero host token read."""
    ple_layers = [
        i
        for i, layer in enumerate(model.layers)
        if getattr(layer, "ple", None) is not None
    ]
    if not ple_layers:
        return True
    tables = getattr(model, "ple_embeddings", None) or {}
    return all(
        i in tables and bool(getattr(tables[i], "is_device_readable", False))
        for i in ple_layers
    )


def build_prompt_ngrams(
    token_ids: Sequence[int],
    *,
    max_per_key: int = 4,
) -> tuple[dict[tuple[int, int, int], list[int]], dict[tuple[int, int], list[int]]]:
    """Index original-ID trigram and bigram continuations for prompt lookup during DFS."""
    t3: dict[tuple[int, int, int], list[int]] = {}
    t2: dict[tuple[int, int], list[int]] = {}
    ids = [int(t) for t in token_ids]
    n = len(ids)
    # Iterate newest-first so recent prompt phrasing takes priority.
    for i in range(n - 1, 1, -1):
        nxt = ids[i]
        k2 = (ids[i - 2], ids[i - 1])
        bucket2 = t2.setdefault(k2, [])
        if nxt not in bucket2 and len(bucket2) < max_per_key:
            bucket2.append(nxt)
        if i >= 3:
            k3 = (ids[i - 3], ids[i - 2], ids[i - 1])
            bucket3 = t3.setdefault(k3, [])
            if nxt not in bucket3 and len(bucket3) < max_per_key:
                bucket3.append(nxt)
    return t3, t2


class _ConstrainedMtpWalker:
    """Splash-style single-matcher DFS walker (`compute_ff_tokens` + prompt n-grams + MTP spine)."""

    def __init__(
        self,
        matcher: Any,
        vocab_size: int,
        stop_token_ids: frozenset[int],
        t3: dict[tuple[int, int, int], list[int]],
        t2: dict[tuple[int, int], list[int]],
        *,
        ff_splice: bool = True,
    ) -> None:
        self.matcher = matcher
        self.vocab_size = int(vocab_size)
        self.stop_token_ids = stop_token_ids
        self.t3 = t3
        self.t2 = t2
        self.ff_splice = bool(ff_splice)

    def _reach(self, rows_rem: int) -> tuple[int, ...]:
        if rows_rem <= 0 or not self.ff_splice:
            return ()
        raw = take_ff_prefix(self.matcher, self.stop_token_ids)
        out: list[int] = []
        for tid in raw:
            if not (0 <= tid < self.vocab_size):
                break
            out.append(tid)
            if len(out) >= rows_rem:
                break
        return tuple(out)

    def _prompt_lookup_candidates(self, ctx: Sequence[int]) -> list[int]:
        if len(ctx) >= 3:
            hit = self.t3.get((int(ctx[-3]), int(ctx[-2]), int(ctx[-1])))
            if hit:
                return [int(t) for t in hit]
        if len(ctx) >= 2:
            hit2 = self.t2.get((int(ctx[-2]), int(ctx[-1])))
            if hit2:
                return [int(t) for t in hit2]
        return []

    def _walk(
        self,
        cand_step: int,
        slots_rem: int,
        cands_by_step: Sequence[Sequence[int]],
        ctx: list[int],
        shifted: bool,
        *,
        max_branch: int = 4,
    ) -> tuple[list[int], bool]:
        if slots_rem <= 0:
            return [], False

        ff = self._reach(slots_rem)
        if ff:
            n_ff = int(self.matcher.try_consume_tokens(list(ff)))
            if n_ff > 0:
                taken = [int(t) for t in ff[:n_ff]]
                ctx.extend(taken)
                try:
                    accepting = bool(
                        self.matcher.is_stopped() and self.matcher.is_accepting()
                    )
                    if accepting or n_ff >= slots_rem:
                        return taken, accepting
                    tail, tail_acc = self._walk(
                        cand_step,
                        slots_rem - n_ff,
                        cands_by_step,
                        ctx,
                        True,
                        max_branch=max_branch,
                    )
                    return taken + tail, tail_acc
                finally:
                    del ctx[-n_ff:]
                    self.matcher.rollback(n_ff)

        pl = self._prompt_lookup_candidates(ctx)
        step_i = min(cand_step, len(cands_by_step) - 1) if cands_by_step else 0
        dr = [int(t) for t in cands_by_step[step_i]] if cands_by_step else []

        ordered: list[tuple[int, bool, int]] = []
        seen: set[int] = set()
        if not shifted and dr:
            t0 = dr[0]
            if 0 <= t0 < self.vocab_size and t0 not in self.stop_token_ids:
                seen.add(t0)
                ordered.append((t0, False, cand_step + 1))
        for pt in pl:
            if (
                pt not in seen
                and 0 <= pt < self.vocab_size
                and pt not in self.stop_token_ids
            ):
                seen.add(pt)
                ordered.append((pt, True, cand_step))
        for dt in dr:
            if (
                dt not in seen
                and 0 <= dt < self.vocab_size
                and dt not in self.stop_token_ids
            ):
                seen.add(dt)
                ordered.append(
                    (dt, shifted or not dr or dt != dr[0], cand_step + 1)
                )

        best_path: list[int] = []
        best_acc = False
        tried = 0
        branch_limit = (
            max_branch if cand_step == 0 and not shifted else min(2, max_branch)
        )
        for tok, child_shifted, next_cand_step in ordered:
            n_tok = int(self.matcher.try_consume_tokens([tok]))
            if n_tok <= 0:
                continue
            tried += 1
            ctx.append(tok)
            try:
                accepting = bool(
                    self.matcher.is_stopped() and self.matcher.is_accepting()
                )
                if accepting or slots_rem == 1:
                    cand_path, cand_acc = [tok], accepting
                else:
                    tail, cand_acc = self._walk(
                        next_cand_step,
                        slots_rem - 1,
                        cands_by_step,
                        ctx,
                        child_shifted,
                        max_branch=branch_limit,
                    )
                    cand_path = [tok] + tail
            finally:
                ctx.pop()
                self.matcher.rollback(n_tok)

            if (len(cand_path) > len(best_path)) or (
                cand_acc and not best_acc and len(cand_path) == len(best_path)
            ):
                best_path = cand_path
                best_acc = cand_acc
            if (
                len(best_path) >= slots_rem
                or tried >= branch_limit
                or (not child_shifted and best_path)
            ):
                break
        return best_path, best_acc

    def build_draft(
        self,
        cands_by_step: Sequence[Sequence[int]],
        ctx: Sequence[int],
        max_draft: int,
    ) -> list[int]:
        eff_max = min(int(max_draft), _effective_rollback_cap(self.matcher, int(max_draft)))
        if eff_max <= 0 or (
            self.matcher.is_stopped() and self.matcher.is_accepting()
        ):
            return []
        guard = getattr(self.matcher, "whitespace_guard", None)
        pre_live = None
        pre_hist = None
        if guard is not None:
            pre_live = (guard.in_string, guard.escaped, guard.run)
            pre_hist = list(guard._history)
        try:
            path, _ = self._walk(
                0, eff_max, cands_by_step, [int(t) for t in ctx], False
            )
            return path[:eff_max]
        finally:
            if guard is not None and pre_hist is not None:
                if (guard.in_string, guard.escaped, guard.run) != pre_live:
                    raise RuntimeError(
                        "WhitespaceGuard live state drifted across speculative DFS rollback"
                    )
                # Preserve caller's pre-walk rollback history entries that temporary DFS
                # probes might otherwise age out at the 256-entry history cap.
                guard._history[:] = pre_hist


def _resolve_mtp_ff_splice(
    ff_splice: bool | None,
    *,
    temperature: float = 0.0,
    telemetry: Any | None = None,
) -> bool:
    """Resolve GaaD FF-splicing policy for Qwen4 MTP (`arXiv:2605.07698v1`).

    Default-on for greedy (`T <= 0`) without per-token logprob telemetry; defaults off when
    `temperature > 0` or exact logprob telemetry auditing is active, and may always be
    overridden explicitly via `ff_splice=True/False`.
    """
    if ff_splice is not None:
        return bool(ff_splice)
    return float(temperature) <= 0.0 and telemetry is None


def _verify_constrained_mtp_round(
    matcher: Any,
    pending_tokens: Sequence[int],
    draft_path: Sequence[int],
    choose_row_fn: Callable[[int, list[int]], int],
    *,
    output_prefix: Sequence[int],
    remaining: int,
    stop_ids: AbstractSet[int],
    stop_reason_fn: Callable[[int], str],
    is_repeat_abort_fn: Callable[[list[int]], bool] | None = None,
    can_bypass_ff_fn: Callable[[int], bool] | None = None,
    ff_splice: bool = True,
    default_reason: str = "length",
) -> dict[str, Any]:
    """Verify `pending_tokens + draft_path` in-place on `matcher` with zero `deep_copy()` calls.

    When `ff_splice=True` (default for greedy `T=0`):
      - Deterministic single-choice `take_ff_prefix(matcher, stop_ids)` slots bypass
        `choose_row_fn` (zero redundant grammar mask applications / `lm_head` projections).
      - Post-mismatch and post-bonus deterministic FF runs fold directly into `next_pending`
        so multi-token anchor runs sustain speculation across JSON key boundaries.
      - Any exception unwinds `matcher.rollback(matcher_consumed)` atomically before re-raising.
    """
    m_pend = len(pending_tokens)
    if m_pend < 1:
        raise ValueError("_verify_constrained_mtp_round requires len(pending_tokens) >= 1")
    draft_toks = [int(t) for t in draft_path]
    k_len = len(draft_toks)
    rem_cap = max(0, int(remaining))

    if matcher.is_stopped():
        return {
            "staged_output": [],
            "accepted_drafts": 0,
            "keep_c": m_pend,
            "next_pending": [],
            "next_seed_row": m_pend - 1,
            "done": True,
            "reason": "stop",
            "matcher_consumed": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "choose_evals": 0,
        }
    if rem_cap <= 0:
        return {
            "staged_output": [],
            "accepted_drafts": 0,
            "keep_c": m_pend,
            "next_pending": [],
            "next_seed_row": m_pend - 1,
            "done": True,
            "reason": "stop" if matcher.is_accepting() else "length",
            "matcher_consumed": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "choose_evals": 0,
        }

    staged_output: list[int] = []
    out_buf = [int(t) for t in output_prefix]
    accepted_drafts = 0
    matcher_consumed = 0
    ff_bypassed = 0
    ff_spliced = 0
    choose_evals = 0
    done = False
    staged_reason = default_reason
    next_pending: list[int] = []

    def _can_bypass(tid: int) -> bool:
        if tid in stop_ids:
            return False
        if can_bypass_ff_fn is not None and not bool(can_bypass_ff_fn(tid)):
            return False
        return bool(matcher.validate_tokens([tid]))

    def _splice_ff_tail(target_pending: list[int]) -> None:
        nonlocal matcher_consumed, ff_spliced, done, staged_reason
        if done or matcher.is_stopped() or (rem_cap - len(staged_output)) <= 0:
            return
        for raw_ft in take_ff_prefix(matcher, stop_ids):
            ftok = int(raw_ft)
            if not _can_bypass(ftok):
                break
            if not matcher.consume_token(ftok):
                raise RuntimeError(f"Deterministic FF consume_token failed on {ftok}")
            matcher_consumed += 1
            staged_output.append(ftok)
            out_buf.append(ftok)
            target_pending.append(ftok)
            ff_spliced += 1
            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                staged_reason = "loop"
                done = True
                target_pending.clear()
                break
            if matcher.is_stopped():
                staged_reason = "stop"
                done = True
                target_pending.clear()
                break
            if rem_cap - len(staged_output) <= 0:
                staged_reason = "stop" if matcher.is_accepting() else "length"
                done = True
                target_pending.clear()
                break

    try:
        j = 0
        while j <= k_len:
            if matcher.is_stopped():
                staged_reason = "stop"
                done = True
                break

            if ff_splice:
                ff_cur = take_ff_prefix(matcher, stop_ids)
                if ff_cur:
                    if j < k_len:
                        ftok = int(ff_cur[0])
                        if _can_bypass(ftok):
                            if not matcher.consume_token(ftok):
                                raise RuntimeError(
                                    f"Deterministic FF consume_token failed on {ftok}"
                                )
                            matcher_consumed += 1
                            staged_output.append(ftok)
                            out_buf.append(ftok)
                            ff_bypassed += 1
                            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                                staged_reason = "loop"
                                done = True
                                break
                            if matcher.is_stopped():
                                staged_reason = "stop"
                                done = True
                                break
                            if rem_cap - len(staged_output) <= 0:
                                staged_reason = (
                                    "stop" if matcher.is_accepting() else "length"
                                )
                                done = True
                                break
                            if ftok == draft_toks[j]:
                                accepted_drafts += 1
                                j += 1
                                continue
                            next_pending = [ftok]
                            _splice_ff_tail(next_pending)
                            break
                    else:
                        _splice_ff_tail(next_pending)
                        if done or next_pending:
                            break

            verify_row = (m_pend - 1) + j
            choose_evals += 1
            picked = int(choose_row_fn(verify_row, out_buf))
            if picked < 0:
                staged_reason = "invalid_logits"
                done = True
                break
            if not matcher.validate_tokens([picked]):
                staged_reason = "no_valid_token"
                done = True
                break
            if picked in stop_ids:
                staged_reason = stop_reason_fn(picked)
                done = True
                break
            if not matcher.consume_token(picked):
                raise RuntimeError(f"choose_row_fn returned unconsumable token {picked}")
            matcher_consumed += 1
            staged_output.append(picked)
            out_buf.append(picked)
            if is_repeat_abort_fn is not None and is_repeat_abort_fn(out_buf):
                staged_reason = "loop"
                done = True
                break
            if matcher.is_stopped():
                staged_reason = "stop"
                done = True
                break
            if rem_cap - len(staged_output) <= 0:
                staged_reason = "stop" if matcher.is_accepting() else "length"
                done = True
                break
            if j < k_len and picked == draft_toks[j]:
                accepted_drafts += 1
                j += 1
                continue
            next_pending = [picked]
            if ff_splice:
                _splice_ff_tail(next_pending)
            break
    except BaseException:
        if matcher_consumed > 0:
            matcher.rollback(matcher_consumed)
        raise

    keep_c = m_pend + accepted_drafts
    return {
        "staged_output": staged_output,
        "accepted_drafts": accepted_drafts,
        "keep_c": keep_c,
        "next_pending": next_pending,
        "next_seed_row": keep_c - 1,
        "done": done,
        "reason": staged_reason,
        "matcher_consumed": matcher_consumed,
        "ff_bypassed": ff_bypassed,
        "ff_spliced": ff_spliced,
        "choose_evals": choose_evals,
    }


class _MtpDraftTracker:
    """Manage MTP QSA physical/rotary offsets, warmup pairs, bounded lazy catch-up, and rollback."""

    def __init__(
        self,
        model: Qwen4LanguageModel,
        capacity: int,
        *,
        max_pending_catchup: int = 64,
    ) -> None:
        if model.mtp is None:
            raise ValueError("MTP tracker requires model.mtp to be loaded")
        eff_capacity = _require_non_bool_int(capacity, "capacity")
        eff_max_pending = _require_non_bool_int(
            max_pending_catchup, "max_pending_catchup"
        )
        if eff_max_pending <= 0:
            raise ValueError(
                f"max_pending_catchup must be positive, got {max_pending_catchup}"
            )
        self.model = model
        self.cache = model.mtp.make_cache(
            max(eff_capacity, 16), batch_size=1, dtype=model._activation_dtype()
        )
        self.max_pending_catchup: int = eff_max_pending
        self.pending_pairs: list[tuple[int, mx.array, int]] = []
        self.catchup_calls: int = 0
        self.catchup_tokens: int = 0
        self.auto_flushes: int = 0
        self._saved_phys: int | None = None
        self._saved_pending: list[tuple[int, mx.array, int]] | None = None
        self._saved_catchup_calls: int = 0
        self._saved_catchup_tokens: int = 0

    def free_columns(self) -> int:
        return max(0, int(self.cache.cap) - int(self.cache.offsets[0]))

    def warm_chunk(
        self,
        token_ids: Sequence[int],
        target_streams: mx.array,
        start_rotary_pos: int,
    ) -> None:
        """Warm MTP cache with shifted `(embed(tok[i]), target_streams[:, i])` at rotary positions."""
        t = len(token_ids)
        if t <= 0:
            return
        tok_mx = mx.array([list(token_ids)], dtype=mx.int32)
        emb = self.model.embed_tokens(tok_mx)
        pos_mx = mx.arange(
            int(start_rotary_pos), int(start_rotary_pos) + t, dtype=mx.int32
        )[None, :]
        self.model.mtp(emb, target_streams, cache=self.cache, position_ids=pos_mx)

    def warm_chunk_embeds(
        self,
        embeds: mx.array,
        target_streams: mx.array,
        position_ids: mx.array,
    ) -> None:
        """Warm MTP cache with pre-spliced multimodal embeddings and explicit 1D/3D rotary positions."""
        if int(embeds.shape[1]) <= 0:
            return
        self.model.mtp(embeds, target_streams, cache=self.cache, position_ids=position_ids)

    def _trim_cache_to(self, target_phys: int) -> None:
        cur_phys = int(self.cache.offsets[0])
        drop = cur_phys - int(target_phys)
        if drop > 0:
            applied = self.cache.trim(drop, slot_ids=(0,))
            applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
            if applied_int != drop:
                raise RuntimeError(
                    f"MTP cache rollback trim applied {applied_int}, expected {drop}"
                )

    def flush_pending(self, *, async_eval: bool = False) -> int:
        """Flush all queued `(tok, prev_stream, rot_pos)` pairs in ONE batched MTP forward pass."""
        if not self.pending_pairs:
            return 0
        pre_phys = int(self.cache.offsets[0])
        n_flushed = len(self.pending_pairs)
        toks = [pair[0] for pair in self.pending_pairs]
        streams = (
            self.pending_pairs[0][1]
            if n_flushed == 1
            else mx.concatenate([pair[1] for pair in self.pending_pairs], axis=1)
        )
        pos_mx = mx.array(
            [[pair[2] for pair in self.pending_pairs]], dtype=mx.int32
        )
        try:
            emb = self.model.embed_tokens(mx.array([toks], dtype=mx.int32))
            res = self.model.mtp(emb, streams, cache=self.cache, position_ids=pos_mx)
            if async_eval:
                out_h = res[1] if isinstance(res, tuple) and len(res) >= 2 else res
                if isinstance(out_h, mx.array):
                    mx.async_eval(out_h)
        except BaseException:
            self._trim_cache_to(pre_phys)
            raise
        self.pending_pairs.clear()
        self.catchup_calls += 1
        self.catchup_tokens += n_flushed
        return n_flushed

    def enqueue_committed_pairs(
        self,
        committed_inputs: Sequence[int],
        seed_streams: mx.array,
        target_streams: mx.array,
        round_start_pos: int,
        *,
        max_pending: int | None = None,
    ) -> int:
        """Queue committed `(tok, prev_stream, rot_pos)` pairs with <=64-tok auto-flush-on-full."""
        if max_pending is None:
            limit = self.max_pending_catchup
        else:
            limit = _require_non_bool_int(max_pending, "max_pending")
            if limit <= 0:
                raise ValueError(f"max_pending must be positive, got {max_pending}")
        n_new = len(committed_inputs)
        if n_new <= 0:
            return 0
        pre_phys = int(self.cache.offsets[0])
        pre_pending = list(self.pending_pairs)
        pre_catchup_calls = self.catchup_calls
        pre_catchup_tokens = self.catchup_tokens
        pre_auto_flushes = self.auto_flushes
        try:
            flushed = 0
            if self.pending_pairs and (len(self.pending_pairs) + n_new) > limit:
                flushed += self.flush_pending(async_eval=True)
                self.auto_flushes += 1
            base_pos = int(round_start_pos)
            for idx_p, ptok in enumerate(committed_inputs):
                stream_i = (
                    seed_streams
                    if idx_p == 0
                    else target_streams[:, idx_p - 1 : idx_p, :]
                )
                self.pending_pairs.append((int(ptok), stream_i, base_pos + idx_p - 1))
                if len(self.pending_pairs) >= limit:
                    flushed += self.flush_pending(async_eval=True)
                    self.auto_flushes += 1
            return flushed
        except BaseException:
            self._trim_cache_to(pre_phys)
            self.pending_pairs = pre_pending
            self.catchup_calls = pre_catchup_calls
            self.catchup_tokens = pre_catchup_tokens
            self.auto_flushes = pre_auto_flushes
            raise

    def begin_round(self) -> None:
        """Save round-start boundary and lazily flush any pending committed pairs."""
        self._saved_phys = int(self.cache.offsets[0])
        self._saved_pending = list(self.pending_pairs)
        self._saved_catchup_calls = self.catchup_calls
        self._saved_catchup_tokens = self.catchup_tokens
        try:
            self.flush_pending(async_eval=False)
        except BaseException:
            self.rollback()
            raise

    def commit(
        self,
        *,
        fed_inputs: Sequence[int],
        committed_inputs: Sequence[int],
        round_seed_stream: mx.array,
        target_streams: mx.array,
        round_start_pos: int,
    ) -> None:
        """Keep common prefix of `fed_inputs` and `committed_inputs`, trim rest, queue repairs."""
        if self._saved_phys is None or self._saved_pending is None:
            raise RuntimeError("MTP tracker commit called without begin_round")
        n_flushed = len(self._saved_pending)
        draft_base_phys = self._saved_phys + n_flushed
        common = 0
        limit = min(len(fed_inputs), len(committed_inputs))
        while common < limit and int(fed_inputs[common]) == int(
            committed_inputs[common]
        ):
            common += 1
        cur_phys = int(self.cache.offsets[0])
        target_phys = draft_base_phys + common
        drop = cur_phys - target_phys
        if drop < 0:
            raise RuntimeError(
                f"MTP cache physical offset {cur_phys} < target {target_phys}"
            )
        if drop > 0:
            applied = self.cache.trim(drop, slot_ids=(0,))
            applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
            if applied_int != drop:
                raise RuntimeError(
                    f"MTP cache trim applied {applied_int}, expected {drop}"
                )
        new_pending: list[tuple[int, mx.array, int]] = []
        for idx in range(common, len(committed_inputs)):
            tok = int(committed_inputs[idx])
            if idx == 0:
                stream_i = round_seed_stream
                rot_pos = int(round_start_pos) - 1
            else:
                stream_i = target_streams[:, idx - 1 : idx, :]
                rot_pos = int(round_start_pos) + idx - 1
            new_pending.append((tok, stream_i, rot_pos))
        self.pending_pairs = new_pending
        self._saved_phys = None
        self._saved_pending = None

    def rollback(self) -> None:
        """Atomically restore MTP QSA physical offset and pending pairs to round start."""
        if self._saved_phys is None:
            return
        self._trim_cache_to(self._saved_phys)
        if self._saved_pending is not None:
            self.pending_pairs = list(self._saved_pending)
        self.catchup_calls = self._saved_catchup_calls
        self.catchup_tokens = self._saved_catchup_tokens
        self._saved_phys = None
        self._saved_pending = None


def _free_target_columns(cache: Qwen4Cache) -> int:
    caps = [
        int(layer_cache.cap) - int(layer_cache.offsets[0])
        for layer_cache in cache.layers
        if isinstance(layer_cache, BatchQSAKVCache)
    ]
    return min(caps) if caps else 1_000_000


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if `fn` accepts keyword argument `name` or `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _stop_reason(state: Qwen4B1State, picked: int) -> str:
    if (
        state.phase == "think"
        and state.think_close_id is not None
        and picked == state.think_close_id
    ):
        return "think_close"
    return "stop"


def _draft_suffix_candidates(
    suffix_drafter: SessionSuffixTree,
    draft_ctx: Sequence[int],
    *,
    suffix_avail: int,
    m_pend: int,
    eff_suffix_max_k: int,
    eff_suffix_min_match_len: int,
    ewma_suffix_p: float,
    matcher: Any,
    stop_ids: AbstractSet[int],
    helper: Any,
    vocab_size: int,
    new_to_old: np.ndarray | None,
    old_to_new: np.ndarray | None,
) -> list[int]:
    """Build MoE Dinkelbach-optimal linear suffix drafts with zero-clone `WhitespaceGuard` preservation."""
    if suffix_avail < 1 or not draft_ctx or int(draft_ctx[-1]) < 0:
        return []
    guard = getattr(matcher, "whitespace_guard", None) if matcher is not None else None
    pre_live = None
    pre_hist = None
    if guard is not None:
        pre_live = (guard.in_string, guard.escaped, guard.run)
        pre_hist = list(guard._history)
    try:
        cand = suffix_drafter.draft_tree(
            draft_ctx,
            budget=1 + suffix_avail,
            matcher=matcher,
            stop_token_ids=stop_ids,
            json_gram=helper,
            vocab_size=vocab_size,
            new_to_old=new_to_old,
            old_to_new=old_to_new,
            strict_ff_boundary=False,
            auto_sync=False,
            linear_only=True,
        )
    finally:
        if guard is not None and pre_hist is not None:
            if (guard.in_string, guard.escaped, guard.run) != pre_live:
                raise RuntimeError(
                    "WhitespaceGuard live state drifted across speculative suffix rollback"
                )
            guard._history[:] = pre_hist

    if cand.num_drafts <= 0 or cand.match_len < eff_suffix_min_match_len:
        return []
    raw_drafts = [int(t) for t in cand.tokens[1:]]
    p_hat = min(0.97, max(0.0, 0.5 * ewma_suffix_p + 0.5 * float(cand.confidence)))
    w_opt = select_dinkelbach_draft_len(
        p_hat,
        min(len(raw_drafts), suffix_avail),
        cost_curve=MOE_C_TGT,
        max_w=eff_suffix_max_k,
        base_rows=m_pend,
        fixed_overhead=MOE_CPU_SUFFIX_COST,
    )
    return raw_drafts[:w_opt] if w_opt > 0 else []


def _iter_decode_mtp(
    engine: FastQwen4Engine,
    state: Qwen4B1State,
    *,
    draft_k: int,
    mtp_tracker: _MtpDraftTracker | None = None,
    require_single_submission: bool = False,
    adaptive_circuit_breaker: bool = False,
    breaker_config: MtpCircuitBreakerConfig | None = None,
    deferred_replay: bool | None = None,
    ff_splice: bool | None = None,
    ple_packed_caches: dict[int, Any] | None = None,
    suffix_drafter: SessionSuffixTree | None = None,
    preserve_session: bool = False,
    suffix_max_draft_k: int = MOE_SUFFIX_MAX_DRAFT_K,
    suffix_min_match_len: int = MOE_SUFFIX_MIN_MATCH_LEN,
    cascade_hysteresis_k0: int = 1,
    max_pending_catchup: int = 64,
    suffix_excluded_ids: AbstractSet[int] | None = None,
) -> Iterator[tuple[list[int], GenerationItem | None]]:
    """Stream verified token batches for exact `B == 1` Lightning MTP (+ optional `SessionSuffixTree` cascade)."""
    if state.temperature > 0.0:
        raise ValueError("Lightning MTP requires greedy decoding (temperature == 0.0)")
    if state.telemetry is not None:
        raise ValueError("Lightning MTP does not run when telemetry collection is enabled")
    if ple_packed_caches is not None and not isinstance(ple_packed_caches, dict):
        raise TypeError(
            "ple_packed_caches must be a dict or None; "
            f"got {type(ple_packed_caches).__name__}"
        )
    k_cfg = _require_non_bool_int(draft_k, "draft_k")
    if not (1 <= k_cfg <= MAX_MTP_DRAFT_K):
        raise ValueError(
            f"draft_k must be in [1, {MAX_MTP_DRAFT_K}]; got {draft_k}"
        )
    eff_suffix_max_k = _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
    if not (1 <= eff_suffix_max_k <= MOE_SUFFIX_MAX_DRAFT_K):
        raise ValueError(
            f"suffix_max_draft_k must be in [1, {MOE_SUFFIX_MAX_DRAFT_K}]; got {suffix_max_draft_k}"
        )
    eff_suffix_min_match_len = max(
        2, _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
    )
    eff_hysteresis_k0 = _require_non_bool_int(
        cascade_hysteresis_k0, "cascade_hysteresis_k0"
    )
    if eff_hysteresis_k0 < 1:
        raise ValueError(
            f"cascade_hysteresis_k0 must be >= 1; got {cascade_hysteresis_k0}"
        )
    eff_max_pending_catchup = _require_non_bool_int(
        max_pending_catchup, "max_pending_catchup"
    )
    if eff_max_pending_catchup < 1:
        raise ValueError(
            f"max_pending_catchup must be >= 1; got {max_pending_catchup}"
        )
    eff_excluded_suffix_ids: frozenset[int] = (
        _QWEN4_VISION_TOKEN_IDS
        if suffix_excluded_ids is None
        else (frozenset(int(t) for t in suffix_excluded_ids) | _QWEN4_VISION_TOKEN_IDS)
    )

    with engine._lock:
        if engine._closed:
            raise RuntimeError("Qwen4 engine is closed")
        model = engine.model
        if model.mtp is None:
            raise RuntimeError("Qwen4 MTP module is not loaded")

        helper = state.grammar
        matcher = state.matcher
        stop_ids = state.stop_ids
        cache = state.cache
        if deferred_replay is None:
            # fs-9sq4: keep B=1 FP32/BF16 on exact_order=True (100% baseline B=1 throughput & 0.0 ULP);
            # auto-enable deferred ReplaySSM on RAM-constrained quantized GDN states (int8_ef4/int8_blk32)
            # to eliminate per-round requantization drift across MTP verify/rollback cycles.
            eff_deferred_replay = any(
                getattr(lc, "state_mode", None) in ("int8_blk32", "int8_ef4")
                for lc in cache.layers
            )
        else:
            eff_deferred_replay = bool(deferred_replay)
        eff_verify_exact = not eff_deferred_replay
        eff_ff_splice = _resolve_mtp_ff_splice(
            ff_splice,
            temperature=state.temperature,
            telemetry=state.telemetry,
        )
        single_sub = can_use_single_submission_mtp(model)
        if helper is None and require_single_submission and not single_sub:
            raise RuntimeError(
                "Single-submission MTP prose path requires a device-readable PLE backend"
            )

        mode = (
            "constrained_walker"
            if helper is not None
            else ("single_submission" if single_sub else "two_sync_staged")
        )
        breaker: _MtpCircuitBreaker | None = None
        if adaptive_circuit_breaker or breaker_config is not None:
            eff_breaker_cfg = (
                breaker_config
                if breaker_config is not None
                else recommended_mtp_breaker_config(
                    has_grammar=(helper is not None),
                    single_submission=bool(helper is None and single_sub),
                )
            )
            breaker = _MtpCircuitBreaker(eff_breaker_cfg)

        router = CascadeRouterState(
            hysteresis_k0=eff_hysteresis_k0,
            mtp_breaker=breaker,
        )
        ewma_suffix_p: float = 0.85
        max_lq_observed: int = 1
        max_suffix_lq_observed: int = 0

        mtp_stats: dict[str, Any] = {
            "mode": mode,
            "single_submission": bool(helper is None and single_sub),
            "draft_k": k_cfg,
            "rounds": 0,
            "drafted": 0,
            "accepted": 0,
            "ordinary_steps": 0,
            "penalty_fallbacks": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "ff_prefix_flushes": 0,
            "circuit_breaker_enabled": bool(breaker is not None),
            "circuit_breaker_tripped": False,
            "circuit_breaker_trip_round": None,
            "circuit_breaker_reason": None,
            "circuit_breaker_threshold": (
                breaker.config.min_tokens_per_round if breaker is not None else None
            ),
            "circuit_breaker_trailing_tpr": None,
            "deferred_replay": eff_deferred_replay,
            "cascade_enabled": bool(suffix_drafter is not None),
            "suffix_max_draft_k": eff_suffix_max_k if suffix_drafter is not None else 0,
            "suffix_rounds": 0,
            "suffix_drafted": 0,
            "suffix_accepted": 0,
            "mtp_rounds": 0,
            "mtp_drafted": 0,
            "mtp_accepted": 0,
            "k0_steps": 0,
            "hysteresis_suppressed_steps": 0,
            "transitions_suffix_to_mtp": 0,
            "transitions_mtp_to_suffix": 0,
            "mtp_catchup_calls": 0,
            "mtp_catchup_tokens": 0,
            "mtp_auto_flushes": 0,
            "max_lq_observed": 1,
            "max_suffix_lq_observed": 0,
            "suffix_ring_bytes": (
                int(suffix_drafter.memory_bytes()) if suffix_drafter is not None else 0
            ),
        }
        engine.last_mtp_stats = mtp_stats
        if suffix_drafter is not None and not preserve_session:
            suffix_drafter.reset_session()

        output = list(state.output_ids)
        init_out_len = len(output)
        context = list(state.context_ids)
        remaining = int(state.remaining_tokens)
        p = int(state.next_position)
        seed_streams = state.last_streams.reshape(1, 1, -1)
        reason = "length"

        # Step 0: Check immediate completion or emit the initial unfed anchor `a`.
        anchor: int | None = None
        if remaining > 0 and (matcher is None or not matcher.is_stopped()):
            mixed_0 = model.hyper_connection_mixer(seed_streams, exact=True)[:, 0, :]
            picked_0, _ = engine._choose(
                mixed_0[0],
                output,
                helper,
                matcher,
                temperature=0.0,
                top_p=state.top_p,
                rng=state.rng,
                telemetry=False,
                loop_abort=state.loop_abort,
            )
            if picked_0 < 0:
                reason = "invalid_logits"
            elif matcher is not None and not matcher.validate_tokens([picked_0]):
                reason = "no_valid_token"
            elif picked_0 in stop_ids:
                reason = _stop_reason(state, picked_0)
            else:
                if matcher is not None:
                    matcher.consume_token(picked_0)
                output.append(picked_0)
                remaining -= 1
                if state.loop_abort and _is_repeat_abort(
                    output, matcher, engine.tokenizer
                ):
                    reason = "loop"
                elif matcher is not None and matcher.is_stopped():
                    reason = "stop"
                elif remaining <= 0:
                    reason = (
                        "stop"
                        if (matcher is not None and matcher.is_accepting())
                        else "length"
                    )
                else:
                    anchor = int(picked_0)
        elif matcher is not None and (matcher.is_stopped() or matcher.is_accepting()):
            reason = "stop"

        if anchor is None:
            if (
                reason == "length"
                and matcher is not None
                and matcher.is_accepting()
                and (helper is None or len(output) >= len(helper.upfront_ff))
            ):
                reason = "stop"
            new_step0 = output[init_out_len:]
            if suffix_drafter is not None:
                if preserve_session:
                    suffix_drafter.begin_request(
                        _sanitize_suffix_tokens(
                            context + new_step0, eff_excluded_suffix_ids
                        )
                    )
                else:
                    suffix_drafter.reset_session()
            if new_step0:
                yield list(new_step0), None
            text = engine.tokenizer.decode(output, skip_special_tokens=True)
            yield [], GenerationItem(text, output, reason, None)
            return

        yield [int(anchor)], None

        tracker = mtp_tracker or _MtpDraftTracker(
            model,
            max(remaining + MAX_MTP_DRAFT_K + 4, 16),
            max_pending_catchup=eff_max_pending_catchup,
        )
        explicit_ple_caches = ple_packed_caches is not None
        if not explicit_ple_caches:
            get_ple_caches = getattr(engine, "_get_ple_packed_caches", None)
            resolved = get_ple_caches() if callable(get_ple_caches) else None
            ple_packed_caches = resolved if isinstance(resolved, dict) else None
        ple_cache_kw: dict[str, Any] = (
            {"ple_packed_caches": ple_packed_caches}
            if ple_packed_caches
            and (
                explicit_ple_caches
                or _accepts_kwarg(
                    getattr(model, "forward_verify_mtp", None), "ple_packed_caches"
                )
            )
            else {}
        )
        ple_hidden_kw: dict[str, Any] = (
            {"ple_packed_caches": ple_packed_caches}
            if ple_packed_caches
            and (
                explicit_ple_caches
                or _accepts_kwarg(
                    getattr(model, "forward_hidden", None), "ple_packed_caches"
                )
            )
            else {}
        )
        remap_mx = (
            mx.array(engine.new_to_old, dtype=mx.int32)
            if model.sample_indices is not None
            else None
        )
        walker: _ConstrainedMtpWalker | None = None
        if helper is not None:
            t3, t2 = build_prompt_ngrams(context)
            walker = _ConstrainedMtpWalker(
                matcher,
                model.config.vocab_size,
                stop_ids,
                t3,
                t2,
                ff_splice=eff_ff_splice,
            )

        has_cold_head = (
            model.sample_indices is not None
            and getattr(model, "_cold_lm_head", None) is not None
        )
        eng_old_to_new = getattr(engine, "old_to_new", None)
        model_vocab_sz = int(model.config.vocab_size)
        suffix_n2o = None if has_cold_head else getattr(engine, "new_to_old", None)
        suffix_o2n = None if has_cold_head else eng_old_to_new

        def _can_bypass_ff_tok(tid: int) -> bool:
            if tid in stop_ids or not (0 <= tid < model_vocab_sz):
                return False
            if eng_old_to_new is None:
                return True
            if 0 <= tid < len(eng_old_to_new) and int(eng_old_to_new[tid]) >= 0:
                return True
            return bool(has_cold_head)

        def _check_repeat_abort(seq: list[int]) -> bool:
            return bool(
                state.loop_abort and _is_repeat_abort(seq, matcher, engine.tokenizer)
            )

        pending_tokens: list[int] = [int(anchor)]
        draft_ctx: list[int] = list(context) + list(pending_tokens)
        suffix_stop_ids: frozenset[int] = stop_ids | eff_excluded_suffix_ids
        suffix_ctx: list[int] = (
            _sanitize_suffix_tokens(draft_ctx, eff_excluded_suffix_ids)
            if suffix_drafter is not None
            else []
        )
        max_verify_rows = MAX_MTP_VERIFY_ROWS if eff_verify_exact else 32
        mtp_exhausted = False
        breaker_handoff = False

        def _commit_suffix_tokens(new_toks: Sequence[int]) -> None:
            if suffix_drafter is None or not new_toks:
                return
            san = _sanitize_suffix_tokens(new_toks, eff_excluded_suffix_ids)
            if san:
                suffix_ctx.extend(san)
                suffix_drafter.commit_tokens(san)

        def _sync_cascade_stats() -> None:
            mtp_stats["suffix_rounds"] = router.suffix_verify_calls
            mtp_stats["suffix_drafted"] = router.suffix_proposed
            mtp_stats["suffix_accepted"] = router.suffix_accepted
            mtp_stats["mtp_rounds"] = router.mtp_verify_calls
            mtp_stats["mtp_drafted"] = router.mtp_proposed
            mtp_stats["mtp_accepted"] = router.mtp_accepted
            mtp_stats["k0_steps"] = router.k0_steps
            mtp_stats["hysteresis_suppressed_steps"] = router.hysteresis_suppressed_steps
            mtp_stats["transitions_suffix_to_mtp"] = router.transitions_suffix_to_mtp
            mtp_stats["transitions_mtp_to_suffix"] = router.transitions_mtp_to_suffix
            mtp_stats["mtp_catchup_calls"] = tracker.catchup_calls
            mtp_stats["mtp_catchup_tokens"] = tracker.catchup_tokens
            mtp_stats["mtp_auto_flushes"] = tracker.auto_flushes
            mtp_stats["max_lq_observed"] = max_lq_observed
            mtp_stats["max_suffix_lq_observed"] = max_suffix_lq_observed

        try:
            if suffix_drafter is not None:
                if not preserve_session:
                    suffix_drafter.reset_session()
                suffix_drafter.begin_request(suffix_ctx)
            while remaining > 0:
                if matcher is not None and matcher.is_stopped():
                    reason = "stop"
                    break

                # When a spliced FF pending run fills/exceeds `max_verify_rows`, flush its prefix
                # in exact-verify chunks (`<= max_verify_rows`) via `forward_verify_mtp` to preserve
                # 0.0 ULP exact parity with `T=1` decode and keep cache commits transactionally atomic.
                if len(pending_tokens) >= max_verify_rows and (
                    remaining > 1 or len(pending_tokens) > max_verify_rows
                ):
                    prefix = pending_tokens[:-1]
                    for off in range(0, len(prefix), max_verify_rows):
                        chunk = prefix[off : off + max_verify_rows]
                        c_len = len(chunk)
                        max_lq_observed = max(max_lq_observed, c_len)
                        chunk_np = np.asarray([chunk], dtype=np.int32)
                        chunk_pos = mx.arange(p, p + c_len, dtype=mx.int32)[None, :]
                        x_pre, _, tx_pre = model.forward_verify_mtp(
                            mx.array(chunk_np, dtype=mx.int32),
                            cache,
                            position_ids=chunk_pos,
                            host_token_ids=chunk_np,
                            exact_order=eff_verify_exact,
                            deferred_replay=eff_deferred_replay,
                            **ple_cache_kw,
                        )
                        try:
                            mx.eval(x_pre[1])  # guard: allow-eval
                            streams_pre = x_pre[1]
                            tx_pre.commit(c_len, chunk)
                            if not (breaker is not None and breaker.tripped):
                                if not mtp_exhausted and c_len <= (
                                    tracker.free_columns() - len(tracker.pending_pairs)
                                ):
                                    tracker.enqueue_committed_pairs(
                                        chunk,
                                        seed_streams,
                                        streams_pre,
                                        p,
                                        max_pending=eff_max_pending_catchup,
                                    )
                                else:
                                    mtp_exhausted = True
                        except BaseException:
                            tx_pre.rollback()
                            raise
                        context.extend(chunk)
                        p += c_len
                        seed_streams = streams_pre[:, -1:, :]
                    pending_tokens = [pending_tokens[-1]]
                    mtp_stats["ff_prefix_flushes"] += 1

                m_pend = len(pending_tokens)
                free_target = _free_target_columns(cache)
                free_mtp = (
                    0
                    if mtp_exhausted
                    else (tracker.free_columns() - len(tracker.pending_pairs))
                )
                k_eff = min(
                    k_cfg,
                    MAX_MTP_DRAFT_K,
                    max_verify_rows - m_pend,
                    remaining - 1,
                    free_target - m_pend,
                    free_mtp - (m_pend - 1),
                )
                if breaker is not None and breaker.tripped:
                    k_eff = 0

                suffix_drafts: list[int] = []
                if suffix_drafter is not None:
                    suffix_max_rows = min(max_verify_rows, 1 + eff_suffix_max_k)
                    suffix_avail = min(
                        eff_suffix_max_k,
                        suffix_max_rows - m_pend,
                        remaining - 1,
                        free_target - m_pend,
                    )
                    if suffix_avail >= 1:
                        suffix_drafts = _draft_suffix_candidates(
                            suffix_drafter,
                            suffix_ctx,
                            suffix_avail=suffix_avail,
                            m_pend=m_pend,
                            eff_suffix_max_k=eff_suffix_max_k,
                            eff_suffix_min_match_len=eff_suffix_min_match_len,
                            ewma_suffix_p=ewma_suffix_p,
                            matcher=matcher,
                            stop_ids=suffix_stop_ids,
                            helper=helper,
                            vocab_size=model_vocab_sz,
                            new_to_old=suffix_n2o,
                            old_to_new=suffix_o2n,
                        )

                if suffix_drafter is not None:
                    route = router.choose_route(
                        suffix_drafts,
                        has_mtp=(not mtp_exhausted),
                        seed_valid=True,
                        safe_k_mtp=max(0, k_eff),
                    )
                else:
                    route = "mtp" if k_eff >= 1 else "k0"

                if route == "k0":
                    # Ordinary exact step for the final token, tight boundary, hysteresis k0, or multi-pending tail.
                    verify_inputs = list(pending_tokens)
                    max_lq_observed = max(max_lq_observed, m_pend)
                    in_mx = mx.array([verify_inputs], dtype=mx.int32)
                    pos_mx = mx.arange(p, p + m_pend, dtype=mx.int32)[None, :]
                    host_ids = (
                        None
                        if (helper is None and single_sub)
                        else np.asarray([verify_inputs], dtype=np.int32)
                    )
                    x_step, am_mx, tx = model.forward_verify_mtp(
                        in_mx,
                        cache,
                        position_ids=pos_mx,
                        host_token_ids=host_ids,
                        exact_order=eff_verify_exact,
                        deferred_replay=eff_deferred_replay,
                        **ple_cache_kw,
                    )
                    matcher_consumed = 0
                    staged_to_yield: list[int] = []
                    k0_done = False
                    k0_reason = reason
                    try:
                        mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                        act_last = int(am_mx[0, m_pend - 1].item())
                        mixed_step, streams_step = x_step
                        if helper is not None and matcher is not None:
                            v_ord = _verify_constrained_mtp_round(
                                matcher,
                                pending_tokens,
                                (),
                                lambda row_idx, out_so_far: _choose_verify_row(
                                    engine,
                                    mixed_step[0, row_idx],
                                    act_last,
                                    out_so_far,
                                    helper,
                                    matcher,
                                    state,
                                    mtp_stats,
                                ),
                                output_prefix=output,
                                remaining=remaining,
                                stop_ids=stop_ids,
                                stop_reason_fn=lambda tok: _stop_reason(state, tok),
                                is_repeat_abort_fn=_check_repeat_abort
                                if state.loop_abort
                                else None,
                                can_bypass_ff_fn=_can_bypass_ff_tok,
                                ff_splice=eff_ff_splice,
                                default_reason=reason,
                            )
                            matcher_consumed = int(v_ord["matcher_consumed"])
                            tx.commit(m_pend, verify_inputs)
                            if not v_ord["done"] and not (
                                breaker is not None and breaker.tripped
                            ):
                                if not mtp_exhausted and m_pend <= (
                                    tracker.free_columns() - len(tracker.pending_pairs)
                                ):
                                    tracker.enqueue_committed_pairs(
                                        verify_inputs,
                                        seed_streams,
                                        streams_step,
                                        p,
                                        max_pending=eff_max_pending_catchup,
                                    )
                                else:
                                    mtp_exhausted = True
                            tx = None
                            matcher_consumed = 0
                            staged_ord = list(v_ord["staged_output"])
                            output.extend(staged_ord)
                            remaining -= len(staged_ord)
                            context.extend(verify_inputs)
                            draft_ctx.extend(staged_ord)
                            _commit_suffix_tokens(staged_ord)
                            p += m_pend
                            mtp_stats["ordinary_steps"] += 1
                            mtp_stats["ff_bypassed"] += int(v_ord["ff_bypassed"])
                            mtp_stats["ff_spliced"] += int(v_ord["ff_spliced"])
                            staged_to_yield = staged_ord
                            if v_ord["done"]:
                                k0_done = True
                                k0_reason = str(v_ord["reason"])
                            else:
                                next_pend = list(v_ord["next_pending"])
                                assert next_pend
                                pending_tokens = next_pend
                                seed_streams = streams_step[:, m_pend - 1 : m_pend, :]
                        else:
                            picked = _choose_verify_row(
                                engine,
                                mixed_step[0, m_pend - 1],
                                act_last,
                                output,
                                helper,
                                matcher,
                                state,
                                mtp_stats,
                            )
                            done = False
                            staged_reason = reason
                            staged_tok: int | None = None
                            if picked < 0:
                                staged_reason = "invalid_logits"
                                done = True
                            elif picked in stop_ids:
                                staged_reason = _stop_reason(state, picked)
                                done = True
                            else:
                                staged_tok = picked
                                cand_out = output + [picked]
                                if state.loop_abort and _is_repeat_abort(
                                    cand_out, matcher, engine.tokenizer
                                ):
                                    staged_reason = "loop"
                                    done = True
                                elif remaining - 1 <= 0:
                                    staged_reason = "length"
                                    done = True
                            tx.commit(m_pend, verify_inputs)
                            if not done and not (
                                breaker is not None and breaker.tripped
                            ):
                                if not mtp_exhausted and m_pend <= (
                                    tracker.free_columns() - len(tracker.pending_pairs)
                                ):
                                    tracker.enqueue_committed_pairs(
                                        verify_inputs,
                                        seed_streams,
                                        streams_step,
                                        p,
                                        max_pending=eff_max_pending_catchup,
                                    )
                                else:
                                    mtp_exhausted = True
                            tx = None
                            if staged_tok is not None:
                                output.append(staged_tok)
                                remaining -= 1
                                draft_ctx.append(staged_tok)
                                _commit_suffix_tokens([staged_tok])
                                staged_to_yield = [staged_tok]
                            context.extend(verify_inputs)
                            p += m_pend
                            mtp_stats["ordinary_steps"] += 1
                            if done:
                                k0_done = True
                                k0_reason = staged_reason
                            else:
                                assert staged_tok is not None
                                pending_tokens = [staged_tok]
                                seed_streams = streams_step[:, m_pend - 1 : m_pend, :]
                    except BaseException:
                        if matcher_consumed > 0 and matcher is not None:
                            matcher.rollback(matcher_consumed)
                        if tx is not None:
                            tx.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if k0_done:
                        reason = k0_reason
                        break
                    if (
                        breaker is not None
                        and breaker.tripped
                        and (
                            suffix_drafter is None
                            or router.suffix_verify_calls == 0
                            or router.consec_suffix_misses >= 4
                        )
                    ):
                        breaker_handoff = True
                        break
                    continue

                is_suffix_route = route == "suffix"

                if helper is None:
                    # --- Unconstrained prose: zero-cost Suffix linear verify OR Lightning MTP ---
                    anchor = pending_tokens[0]
                    tracker_active = False
                    tx = None
                    staged_to_yield = []
                    round_done = False
                    round_reason = reason
                    try:
                        if not is_suffix_route:
                            tracker_active = True
                            tracker.begin_round()
                        drafts_mx: mx.array | None = None
                        if is_suffix_route:
                            draft_ids = list(suffix_drafts)
                            n_draft = len(draft_ids)
                            verify_inputs = [anchor] + draft_ids
                            max_lq_observed = max(max_lq_observed, len(verify_inputs))
                            max_suffix_lq_observed = max(
                                max_suffix_lq_observed, len(verify_inputs)
                            )
                            pos_verify = mx.arange(
                                p, p + n_draft + 1, dtype=mx.int32
                            )[None, :]
                        else:
                            n_draft = k_eff
                            max_lq_observed = max(max_lq_observed, 1 + n_draft)
                            cur_tok_mx = mx.array([[anchor]], dtype=mx.int32)
                            cur_streams = seed_streams
                            draft_toks_mx: list[mx.array] = []
                            for j in range(n_draft):
                                pos_j = mx.array([[p - 1 + j]], dtype=mx.int32)
                                emb_j = model.embed_tokens(cur_tok_mx)
                                d_mixed, cur_streams = model.mtp(
                                    emb_j,
                                    cur_streams,
                                    cache=tracker.cache,
                                    position_ids=pos_j,
                                )
                                act_idx = lm_head_argmax_rows(d_mixed, model.lm_head)
                                safe_idx = mx.maximum(
                                    act_idx, mx.array(0, dtype=mx.int32)
                                )
                                orig_tok = (
                                    safe_idx
                                    if remap_mx is None
                                    else remap_mx[safe_idx]
                                )
                                draft_tok_mx = mx.where(
                                    act_idx < 0,
                                    mx.array(-1, dtype=mx.int32),
                                    orig_tok,
                                )
                                draft_toks_mx.append(draft_tok_mx)
                                cur_tok_mx = orig_tok
                            drafts_mx = mx.concatenate(draft_toks_mx, axis=1)  # [1, K]
                            pos_verify = mx.arange(
                                p, p + n_draft + 1, dtype=mx.int32
                            )[None, :]

                        if single_sub:
                            # True single-submission zero-sync graph: ONE mx.eval before any host ID read!
                            if drafts_mx is None:
                                verify_in = mx.array([verify_inputs], dtype=mx.int32)
                            else:
                                safe_drafts = mx.where(
                                    drafts_mx < 0,
                                    mx.array(0, dtype=mx.int32),
                                    drafts_mx,
                                )
                                verify_in = mx.concatenate(
                                    [
                                        mx.array([[anchor]], dtype=mx.int32),
                                        safe_drafts,
                                    ],
                                    axis=1,
                                )
                            x_step, am_mx, tx = model.forward_verify_mtp(
                                verify_in,
                                cache,
                                position_ids=pos_verify,
                                exact_order=eff_verify_exact,
                                deferred_replay=eff_deferred_replay,
                                **ple_cache_kw,
                            )
                            if drafts_mx is None:
                                mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                            else:
                                mx.eval(drafts_mx, am_mx, x_step[0], x_step[1])  # guard: allow-eval
                                draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                                verify_inputs = [anchor] + [
                                    max(t, 0) for t in draft_ids
                                ]
                        else:
                            # Host-backed PLE: 1 eval on suffix (CPU drafts already known) or 2 evals on MTP.
                            if drafts_mx is not None:
                                mx.eval(drafts_mx)  # guard: allow-eval
                                draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                                verify_inputs = [anchor] + [
                                    max(t, 0) for t in draft_ids
                                ]
                            verify_np = np.asarray([verify_inputs], dtype=np.int32)
                            x_step, am_mx, tx = model.forward_verify_mtp(
                                mx.array(verify_np, dtype=mx.int32),
                                cache,
                                position_ids=pos_verify,
                                host_token_ids=verify_np,
                                exact_order=eff_verify_exact,
                                deferred_replay=eff_deferred_replay,
                                **ple_cache_kw,
                            )
                            mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval

                        am_host = [int(v) for v in am_mx[0].tolist()]
                        mixed_step, streams_step = x_step

                        staged_output: list[int] = []
                        accepted_drafts = 0
                        done = False
                        staged_reason = reason
                        next_anchor: int | None = None
                        next_seed: mx.array | None = None

                        for j in range(n_draft + 1):
                            picked = _choose_verify_row(
                                engine,
                                mixed_step[0, j],
                                am_host[j],
                                output + staged_output,
                                None,
                                None,
                                state,
                                mtp_stats,
                            )
                            if picked < 0:
                                staged_reason = "invalid_logits"
                                done = True
                                break
                            if picked in stop_ids:
                                staged_reason = _stop_reason(state, picked)
                                done = True
                                break
                            staged_output.append(picked)
                            if state.loop_abort and _is_repeat_abort(
                                output + staged_output, None, engine.tokenizer
                            ):
                                staged_reason = "loop"
                                done = True
                                break
                            if remaining - len(staged_output) <= 0:
                                staged_reason = "length"
                                done = True
                                break
                            if (
                                j < n_draft
                                and draft_ids[j] >= 0
                                and picked == draft_ids[j]
                            ):
                                accepted_drafts += 1
                                continue
                            next_anchor = picked
                            next_seed = streams_step[:, j : j + 1, :]
                            break

                        keep_c = 1 + accepted_drafts
                        committed_inputs = verify_inputs[:keep_c]
                        tx.commit(keep_c, committed_inputs)
                        if is_suffix_route:
                            if not done and not (
                                breaker is not None and breaker.tripped
                            ):
                                if not mtp_exhausted and keep_c <= (
                                    tracker.free_columns() - len(tracker.pending_pairs)
                                ):
                                    tracker.enqueue_committed_pairs(
                                        committed_inputs,
                                        seed_streams,
                                        streams_step,
                                        p,
                                        max_pending=eff_max_pending_catchup,
                                    )
                                else:
                                    mtp_exhausted = True
                            tx = None
                            ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                float(accepted_drafts) / float(max(1, n_draft))
                            )
                            router.record_suffix(n_draft, accepted_drafts, suffix_drafter)
                        else:
                            fed_inputs = [anchor] + [
                                max(t, 0) for t in draft_ids[: n_draft - 1]
                            ]
                            tracker.commit(
                                fed_inputs=fed_inputs,
                                committed_inputs=committed_inputs,
                                round_seed_stream=seed_streams,
                                target_streams=streams_step,
                                round_start_pos=p,
                            )
                            tx = None
                            tracker_active = False
                            router.record_mtp(
                                n_draft, accepted_drafts, observe_breaker=False
                            )
                        output.extend(staged_output)
                        remaining -= len(staged_output)
                        context.extend(committed_inputs)
                        draft_ctx.extend(staged_output)
                        _commit_suffix_tokens(staged_output)
                        p += keep_c
                        mtp_stats["rounds"] += 1
                        mtp_stats["drafted"] += n_draft
                        mtp_stats["accepted"] += accepted_drafts
                        if not is_suffix_route and breaker is not None:
                            tripped = breaker.observe(
                                n_draft,
                                accepted_drafts,
                                allow_trip=bool(not done and remaining > 0),
                            )
                            if breaker.last_trailing_tpr is not None:
                                mtp_stats["circuit_breaker_trailing_tpr"] = round(
                                    breaker.last_trailing_tpr, 4
                                )
                            if tripped:
                                mtp_stats["circuit_breaker_tripped"] = True
                                mtp_stats["circuit_breaker_trip_round"] = (
                                    breaker.trip_round
                                )
                                mtp_stats["circuit_breaker_reason"] = (
                                    breaker.trip_reason
                                )
                        staged_to_yield = staged_output
                        round_done = done
                        round_reason = staged_reason
                        if not done:
                            assert next_anchor is not None and next_seed is not None
                            pending_tokens = [next_anchor]
                            seed_streams = next_seed
                    except BaseException:
                        if tx is not None:
                            tx.rollback()
                        if tracker_active:
                            tracker.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if round_done:
                        reason = round_reason
                        break
                    if (
                        not is_suffix_route
                        and breaker is not None
                        and breaker.tripped
                        and (
                            suffix_drafter is None
                            or router.suffix_verify_calls == 0
                            or router.consec_suffix_misses >= 4
                        )
                    ):
                        breaker_handoff = True
                        break
                else:
                    # --- Constrained JSON path: zero-cost Suffix linear verify OR `_ConstrainedMtpWalker` ---
                    assert walker is not None and matcher is not None
                    tracker_active = False
                    tx = None
                    matcher_consumed = 0
                    staged_to_yield = []
                    round_done = False
                    round_reason = reason
                    try:
                        if not is_suffix_route:
                            tracker_active = True
                            tracker.begin_round()
                        fed_inputs: list[int] = []
                        if is_suffix_route:
                            draft_path = list(suffix_drafts)
                        else:
                            cur_streams = seed_streams
                            # Teacher-force any multi-token pending FF anchor prefix through MTP cache.
                            for p_idx in range(m_pend - 1):
                                pos_p = mx.array([[p - 1 + p_idx]], dtype=mx.int32)
                                emb_p = model.embed_tokens(
                                    mx.array([[pending_tokens[p_idx]]], dtype=mx.int32)
                                )
                                _, cur_streams = model.mtp(
                                    emb_p,
                                    cur_streams,
                                    cache=tracker.cache,
                                    position_ids=pos_p,
                                )
                            cur_tok_mx = mx.array(
                                [[pending_tokens[-1]]], dtype=mx.int32
                            )
                            top_m = min(_TOP_M_CONSTRAINED, model.lm_head.size)
                            cands_list: list[mx.array] = []
                            for j in range(k_eff):
                                pos_j = mx.array(
                                    [[p - 1 + (m_pend - 1) + j]], dtype=mx.int32
                                )
                                emb_j = model.embed_tokens(cur_tok_mx)
                                d_mixed, cur_streams = model.mtp(
                                    emb_j,
                                    cur_streams,
                                    cache=tracker.cache,
                                    position_ids=pos_j,
                                )
                                top_act = lm_head_topk_row(
                                    d_mixed[0, 0], model.lm_head, k=top_m
                                )
                                top_orig = (
                                    top_act
                                    if remap_mx is None
                                    else remap_mx[top_act]
                                )
                                cands_list.append(top_orig)
                                cur_tok_mx = top_orig[0:1].reshape(1, 1)
                            cands_mx = mx.stack(cands_list, axis=0)[
                                None, :, :
                            ]  # [1, K, top_m]
                            mx.eval(cands_mx)  # guard: allow-eval
                            cands_host = [
                                [int(v) for v in row] for row in cands_mx[0].tolist()
                            ]
                            fed_inputs = list(pending_tokens) + [
                                cands_host[j][0] for j in range(k_eff - 1)
                            ]
                            draft_path = walker.build_draft(
                                cands_host, draft_ctx, k_eff
                            )

                        verify_inputs = list(pending_tokens) + list(draft_path)
                        max_lq_observed = max(max_lq_observed, len(verify_inputs))
                        if is_suffix_route:
                            max_suffix_lq_observed = max(
                                max_suffix_lq_observed, len(verify_inputs)
                            )
                        verify_np = np.asarray([verify_inputs], dtype=np.int32)
                        pos_verify = mx.arange(
                            p, p + len(verify_inputs), dtype=mx.int32
                        )[None, :]
                        x_step, am_mx, tx = model.forward_verify_mtp(
                            mx.array(verify_np, dtype=mx.int32),
                            cache,
                            position_ids=pos_verify,
                            host_token_ids=verify_np,
                            exact_order=eff_verify_exact,
                            deferred_replay=eff_deferred_replay,
                            **ple_cache_kw,
                        )
                        mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                        am_host = [int(v) for v in am_mx[0].tolist()]
                        mixed_step, streams_step = x_step

                        v_res = _verify_constrained_mtp_round(
                            matcher,
                            pending_tokens,
                            draft_path,
                            lambda row_idx, out_so_far: _choose_verify_row(
                                engine,
                                mixed_step[0, row_idx],
                                am_host[row_idx],
                                out_so_far,
                                helper,
                                matcher,
                                state,
                                mtp_stats,
                            ),
                            output_prefix=output,
                            remaining=remaining,
                            stop_ids=stop_ids,
                            stop_reason_fn=lambda tok: _stop_reason(state, tok),
                            is_repeat_abort_fn=_check_repeat_abort
                            if state.loop_abort
                            else None,
                            can_bypass_ff_fn=_can_bypass_ff_tok,
                            ff_splice=eff_ff_splice,
                            default_reason=reason,
                        )
                        matcher_consumed = int(v_res["matcher_consumed"])
                        staged_output = list(v_res["staged_output"])
                        accepted_drafts = int(v_res["accepted_drafts"])
                        done = bool(v_res["done"])
                        staged_reason = str(v_res["reason"])
                        keep_c = int(v_res["keep_c"])
                        committed_inputs = verify_inputs[:keep_c]
                        tx.commit(keep_c, committed_inputs)
                        if is_suffix_route:
                            if not done and not (
                                breaker is not None and breaker.tripped
                            ):
                                if not mtp_exhausted and keep_c <= (
                                    tracker.free_columns() - len(tracker.pending_pairs)
                                ):
                                    tracker.enqueue_committed_pairs(
                                        committed_inputs,
                                        seed_streams,
                                        streams_step,
                                        p,
                                        max_pending=eff_max_pending_catchup,
                                    )
                                else:
                                    mtp_exhausted = True
                            tx = None
                            matcher_consumed = 0
                            ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                float(accepted_drafts)
                                / float(max(1, len(draft_path)))
                            )
                            router.record_suffix(
                                len(draft_path), accepted_drafts, suffix_drafter
                            )
                        else:
                            tracker.commit(
                                fed_inputs=fed_inputs,
                                committed_inputs=committed_inputs,
                                round_seed_stream=seed_streams,
                                target_streams=streams_step,
                                round_start_pos=p,
                            )
                            tx = None
                            matcher_consumed = 0
                            tracker_active = False
                            router.record_mtp(
                                len(draft_path), accepted_drafts, observe_breaker=False
                            )
                        output.extend(staged_output)
                        remaining -= len(staged_output)
                        context.extend(committed_inputs)
                        draft_ctx.extend(staged_output)
                        _commit_suffix_tokens(staged_output)
                        p += keep_c
                        mtp_stats["rounds"] += 1
                        mtp_stats["drafted"] += len(draft_path)
                        mtp_stats["accepted"] += accepted_drafts
                        mtp_stats["ff_bypassed"] += int(v_res["ff_bypassed"])
                        mtp_stats["ff_spliced"] += int(v_res["ff_spliced"])
                        if not is_suffix_route and breaker is not None:
                            tripped = breaker.observe(
                                len(draft_path),
                                accepted_drafts,
                                allow_trip=bool(not done and remaining > 0),
                            )
                            if breaker.last_trailing_tpr is not None:
                                mtp_stats["circuit_breaker_trailing_tpr"] = round(
                                    breaker.last_trailing_tpr, 4
                                )
                            if tripped:
                                mtp_stats["circuit_breaker_tripped"] = True
                                mtp_stats["circuit_breaker_trip_round"] = (
                                    breaker.trip_round
                                )
                                mtp_stats["circuit_breaker_reason"] = (
                                    breaker.trip_reason
                                )
                        staged_to_yield = staged_output
                        round_done = done
                        round_reason = staged_reason
                        if not done:
                            next_pending_list = list(v_res["next_pending"])
                            assert next_pending_list
                            next_seed_row = int(v_res["next_seed_row"])
                            pending_tokens = next_pending_list
                            seed_streams = streams_step[
                                :, next_seed_row : next_seed_row + 1, :
                            ]
                    except BaseException:
                        if matcher_consumed > 0:
                            matcher.rollback(matcher_consumed)
                        if tx is not None:
                            tx.rollback()
                        if tracker_active:
                            tracker.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if round_done:
                        reason = round_reason
                        break
                    if (
                        not is_suffix_route
                        and breaker is not None
                        and breaker.tripped
                        and (
                            suffix_drafter is None
                            or router.suffix_verify_calls == 0
                            or router.consec_suffix_misses >= 4
                        )
                    ):
                        breaker_handoff = True
                        break

            if breaker_handoff and remaining > 0:
                # Circuit breaker suspended MTP drafting for the remainder of the request:
                # continue cleanly on the fast ordinary B=1 decode path with 100% bit-exact parity.
                if eff_deferred_replay and hasattr(cache, "flush_replay_rings"):
                    cache.flush_replay_rings()
                pos_matches_cache = all(
                    int(lc.offsets[0]) == p and int(lc.left_padding[0]) == 0
                    for lc in cache.layers
                    if isinstance(lc, BatchQSAKVCache)
                )
                while remaining > 0:
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    if (
                        len(pending_tokens) == 1
                        and pos_matches_cache
                        and not explicit_ple_caches
                        and (not ple_packed_caches or bool(ple_hidden_kw))
                    ):
                        hidden_step = engine._decode(pending_tokens[0], cache)
                        context.append(pending_tokens[0])
                        p += 1
                    elif len(pending_tokens) == 1:
                        tok_np = np.asarray([pending_tokens], dtype=np.int32)
                        pos_kw = (
                            {}
                            if pos_matches_cache
                            else {"position_ids": mx.array([[p]], dtype=mx.int32)}
                        )
                        hidden_step = model.forward_hidden(
                            mx.array(tok_np, dtype=mx.int32),
                            cache,
                            host_token_ids=tok_np,
                            **pos_kw,
                            **ple_hidden_kw,
                        )[:, -1, :]
                        mx.async_eval(hidden_step)
                        context.append(pending_tokens[0])
                        p += 1
                    else:
                        # Multi-token pending FF run: advance via exact `forward_verify_mtp` chunks
                        # (`<= MAX_MTP_VERIFY_ROWS`) to preserve 0.0 ULP bit-exactness with `T=1` decode.
                        hidden_step = None
                        for off in range(0, len(pending_tokens), MAX_MTP_VERIFY_ROWS):
                            chunk = pending_tokens[off : off + MAX_MTP_VERIFY_ROWS]
                            c_len = len(chunk)
                            max_lq_observed = max(max_lq_observed, c_len)
                            chunk_np = np.asarray([chunk], dtype=np.int32)
                            chunk_pos = mx.arange(p, p + c_len, dtype=mx.int32)[None, :]
                            x_tail, _, tx_tail = model.forward_verify_mtp(
                                mx.array(chunk_np, dtype=mx.int32),
                                cache,
                                position_ids=chunk_pos,
                                host_token_ids=chunk_np,
                                exact_order=True,
                                deferred_replay=False,
                                **ple_cache_kw,
                            )
                            try:
                                mx.eval(x_tail[0])  # guard: allow-eval
                                tx_tail.commit(c_len, chunk)
                            except BaseException:
                                tx_tail.rollback()
                                raise
                            hidden_step = x_tail[0][:, -1, :]
                            context.extend(chunk)
                            p += c_len
                        assert hidden_step is not None
                    mtp_stats["ordinary_steps"] += 1
                    if helper is not None and matcher is not None:
                        v_tail = _verify_constrained_mtp_round(
                            matcher,
                            pending_tokens,
                            (),
                            lambda _row_idx, out_so_far: int(
                                engine._choose(
                                    hidden_step,
                                    out_so_far,
                                    helper,
                                    matcher,
                                    temperature=0.0,
                                    top_p=state.top_p,
                                    rng=state.rng,
                                    telemetry=False,
                                    loop_abort=state.loop_abort,
                                )[0]
                            ),
                            output_prefix=output,
                            remaining=remaining,
                            stop_ids=stop_ids,
                            stop_reason_fn=lambda tok: _stop_reason(state, tok),
                            is_repeat_abort_fn=_check_repeat_abort
                            if state.loop_abort
                            else None,
                            can_bypass_ff_fn=_can_bypass_ff_tok,
                            ff_splice=eff_ff_splice,
                            default_reason=reason,
                        )
                        staged_tail = list(v_tail["staged_output"])
                        output.extend(staged_tail)
                        remaining -= len(staged_tail)
                        if suffix_drafter is not None and preserve_session and staged_tail:
                            _commit_suffix_tokens(staged_tail)
                        mtp_stats["ff_bypassed"] += int(v_tail["ff_bypassed"])
                        mtp_stats["ff_spliced"] += int(v_tail["ff_spliced"])
                        if staged_tail:
                            yield staged_tail, None
                        if v_tail["done"]:
                            reason = str(v_tail["reason"])
                            break
                        pending_tokens = list(v_tail["next_pending"])
                        assert pending_tokens
                    else:
                        picked, _ = engine._choose(
                            hidden_step,
                            output,
                            helper,
                            matcher,
                            temperature=0.0,
                            top_p=state.top_p,
                            rng=state.rng,
                            telemetry=False,
                            loop_abort=state.loop_abort,
                        )
                        if picked < 0:
                            reason = "invalid_logits"
                            break
                        if picked in stop_ids:
                            reason = _stop_reason(state, picked)
                            break
                        output.append(picked)
                        remaining -= 1
                        if suffix_drafter is not None and preserve_session:
                            _commit_suffix_tokens([picked])
                        yield [int(picked)], None
                        if state.loop_abort and _is_repeat_abort(
                            output, matcher, engine.tokenizer
                        ):
                            reason = "loop"
                            break
                        if remaining <= 0:
                            reason = "length"
                            break
                        pending_tokens = [int(picked)]
        finally:
            _sync_cascade_stats()
            if suffix_drafter is not None and not preserve_session:
                suffix_drafter.reset_session()
            if eff_deferred_replay and hasattr(cache, "flush_replay_rings"):
                cache.flush_replay_rings()

        if (
            reason == "length"
            and matcher is not None
            and matcher.is_accepting()
            and (helper is None or len(output) >= len(helper.upfront_ff))
        ):
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        yield [], GenerationItem(text, output, reason, None)


def run_decode_mtp(
    engine: FastQwen4Engine,
    state: Qwen4B1State,
    *,
    draft_k: int,
    mtp_tracker: _MtpDraftTracker | None = None,
    require_single_submission: bool = False,
    adaptive_circuit_breaker: bool = False,
    breaker_config: MtpCircuitBreakerConfig | None = None,
    deferred_replay: bool | None = None,
    ff_splice: bool | None = None,
    ple_packed_caches: dict[int, Any] | None = None,
    suffix_drafter: SessionSuffixTree | None = None,
    preserve_session: bool = False,
    suffix_max_draft_k: int = MOE_SUFFIX_MAX_DRAFT_K,
    suffix_min_match_len: int = MOE_SUFFIX_MIN_MATCH_LEN,
    cascade_hysteresis_k0: int = 1,
    max_pending_catchup: int = 64,
    suffix_excluded_ids: AbstractSet[int] | None = None,
) -> GenerationItem:
    """Run exact `B == 1` Lightning MTP (+ optional MoE-calibrated `SessionSuffixTree` cascade) decode."""
    final_item: GenerationItem | None = None
    for _toks, item in _iter_decode_mtp(
        engine,
        state,
        draft_k=draft_k,
        mtp_tracker=mtp_tracker,
        require_single_submission=require_single_submission,
        adaptive_circuit_breaker=adaptive_circuit_breaker,
        breaker_config=breaker_config,
        deferred_replay=deferred_replay,
        ff_splice=ff_splice,
        ple_packed_caches=ple_packed_caches,
        suffix_drafter=suffix_drafter,
        preserve_session=preserve_session,
        suffix_max_draft_k=suffix_max_draft_k,
        suffix_min_match_len=suffix_min_match_len,
        cascade_hysteresis_k0=cascade_hysteresis_k0,
        max_pending_catchup=max_pending_catchup,
        suffix_excluded_ids=suffix_excluded_ids,
    ):
        if item is not None:
            final_item = item
    assert final_item is not None
    return final_item


def _choose_verify_row(
    engine: FastQwen4Engine,
    mixed_row: mx.array,
    argmax_idx: int,
    ids: list[int],
    helper: Any | None,
    matcher: Any | None,
    state: Qwen4B1State,
    mtp_stats: dict[str, Any],
) -> int:
    """Resolve one verified row using exact engine chooser semantics with lazy head fallback."""
    if helper is not None:
        picked, _ = engine._choose(
            mixed_row,
            ids,
            helper,
            matcher,
            temperature=0.0,
            top_p=state.top_p,
            rng=state.rng,
            telemetry=False,
            loop_abort=state.loop_abort,
            scored_argmax=argmax_idx,
        )
        return int(picked)

    # Unconstrained greedy prose: zero extra lm_head calls unless loop-breaker predicate fires!
    orig_id = int(engine.new_to_old[argmax_idx]) if argmax_idx >= 0 else -1
    tok = getattr(engine, "tokenizer", None)
    tok_decode = getattr(tok, "decode", None)
    decode_fn = (lambda seq: tok_decode(list(seq))) if callable(tok_decode) else None
    penalties = (
        compute_loop_breaker_penalties(
            ids,
            window=96,
            min_prior_hits=4,
            stop_token_ids=state.stop_ids,
            decode_fn=decode_fn,
        )
        if state.loop_abort
        else {}
    )
    if penalties and (argmax_idx < 0 or orig_id in penalties):
        mtp_stats["penalty_fallbacks"] += 1
        row_logits = engine.model.lm_head(mixed_row.reshape(-1))
        _, adj_idx = apply_loop_breaker_penalties_1d(
            np.asarray(row_logits.astype(mx.float32)),
            penalties,
            engine.old_to_new,
        )
        return int(engine.new_to_old[adj_idx]) if adj_idx >= 0 else -1
    return orig_id


__all__ = [
    "MAX_MTP_DRAFT_K",
    "MAX_MTP_VERIFY_ROWS",
    "MtpCircuitBreakerConfig",
    "_ConstrainedMtpWalker",
    "_MtpCircuitBreaker",
    "_MtpDraftTracker",
    "_iter_decode_mtp",
    "_resolve_mtp_ff_splice",
    "_verify_constrained_mtp_round",
    "build_prompt_ngrams",
    "can_use_single_submission_mtp",
    "clear_mtp_probe_cache",
    "recommended_mtp_breaker_config",
    "recommended_mtp_draft_k",
    "run_decode_mtp",
]
