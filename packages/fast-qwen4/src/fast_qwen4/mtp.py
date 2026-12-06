"""Chip-aware Lightning MTP speculative decoding for Qwen4 (`B == 1` only)."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from fast_shared.grammar import (
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
)
from fast_shared.hw_check import probe_host_hardware, supports_apple10_nax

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

_CACHED_HOST_HW: dict[str, Any] | None = None


def clear_mtp_probe_cache() -> None:
    """Clear the cached host hardware probe (used by tests)."""
    global _CACHED_HOST_HW
    _CACHED_HOST_HW = None


def _get_host_hw() -> dict[str, Any]:
    global _CACHED_HOST_HW
    if _CACHED_HOST_HW is None:
        _CACHED_HOST_HW = probe_host_hardware()
    return _CACHED_HOST_HW


def _is_apple9(hw: dict[str, Any]) -> bool:
    """Positively identify Apple9 (M4-family) Silicon; a false NAX probe never implies M4."""
    sys_name = hw.get("system")
    machine = hw.get("machine")
    if sys_name is not None and sys_name != "Darwin":
        return False
    if machine is not None and machine != "arm64":
        return False
    gpu_fam = str(hw.get("gpu_family") or "")
    brand = str(hw.get("brand") or "")
    arch = str(hw.get("mlx_architecture") or "")
    return (
        gpu_fam == "Apple9"
        or "M4" in brand
        or arch.startswith("applegpu_g16")
    )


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


@dataclass(frozen=True)
class MtpCircuitBreakerConfig:
    """Deterministic acceptance-rate circuit breaker settings for `speculative='auto'`."""

    min_rounds: int = 4
    window_size: int = 6
    min_tokens_per_round: float = 1.90
    max_zero_accept_streak: int = 4

    def __post_init__(self) -> None:
        if self.min_rounds < 1:
            raise ValueError(f"min_rounds must be >= 1; got {self.min_rounds}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1; got {self.window_size}")
        if self.min_tokens_per_round < 1.0:
            raise ValueError(
                f"min_tokens_per_round must be >= 1.0; got {self.min_tokens_per_round}"
            )
        if self.max_zero_accept_streak < 1:
            raise ValueError(
                f"max_zero_accept_streak must be >= 1; got {self.max_zero_accept_streak}"
            )


def recommended_mtp_breaker_config(
    *,
    has_grammar: bool = False,
    single_submission: bool = False,
    apple10_nax: bool | None = None,
    hw: dict[str, Any] | None = None,
) -> MtpCircuitBreakerConfig:
    """Return chip- and mode-aware break-even circuit breaker thresholds for `auto` MTP.

    - Constrained JSON (`has_grammar=True`) uses a longer warmup (`6` rounds), wider window (`8`),
      and lower break-even threshold so short low-accept value spans between forced JSON keys
      never prematurely suspend high-acceptance structured decoding.
    - Apple10 (M5) MoE unconstrained decode has a higher `T=4` verify cost ratio (especially in
      `two_sync_staged` with host-backed PLE), so its break-even threshold (`2.15` staged /
      `1.90` single-submission) suspends low-accept prose (~`32%` accept, `~1.95` tok/round)
      while keeping grounded/structured wins active.
    """
    info = hw if hw is not None else _get_host_hw()
    is_a10 = (
        apple10_nax
        if apple10_nax is not None
        else bool(supports_apple10_nax(info))
    )
    if has_grammar:
        if is_a10:
            return MtpCircuitBreakerConfig(
                min_rounds=6,
                window_size=8,
                min_tokens_per_round=1.75,
                max_zero_accept_streak=6,
            )
        if _is_apple9(info):
            return MtpCircuitBreakerConfig(
                min_rounds=6,
                window_size=8,
                min_tokens_per_round=1.55,
                max_zero_accept_streak=6,
            )
        return MtpCircuitBreakerConfig(
            min_rounds=6,
            window_size=8,
            min_tokens_per_round=1.60,
            max_zero_accept_streak=6,
        )
    if is_a10:
        return MtpCircuitBreakerConfig(
            min_rounds=4,
            window_size=6,
            min_tokens_per_round=1.90 if single_submission else 2.15,
            max_zero_accept_streak=4,
        )
    if _is_apple9(info):
        return MtpCircuitBreakerConfig(
            min_rounds=4,
            window_size=6,
            min_tokens_per_round=1.65 if single_submission else 1.80,
            max_zero_accept_streak=4,
        )
    return MtpCircuitBreakerConfig(
        min_rounds=4,
        window_size=6,
        min_tokens_per_round=1.90,
        max_zero_accept_streak=4,
    )


class _MtpCircuitBreaker:
    """Deterministic sliding-window acceptance-rate breaker for `B == 1` MTP `auto` mode."""

    def __init__(self, config: MtpCircuitBreakerConfig) -> None:
        self.config = config
        self._window: deque[int] = deque(maxlen=config.window_size)
        self.rounds: int = 0
        self.zero_accept_streak: int = 0
        self.tripped: bool = False
        self.trip_round: int | None = None
        self.trip_reason: str | None = None
        self.last_trailing_tpr: float | None = None

    def observe(self, drafted: int, accepted: int, *, allow_trip: bool = True) -> bool:
        """Record one speculative round (`committed = 1 + accepted`) and return True if tripped."""
        if self.tripped:
            return True
        if int(drafted) <= 0:
            return False
        acc = int(accepted)
        self.rounds += 1
        self._window.append(1 + acc)
        if acc == 0:
            self.zero_accept_streak += 1
        else:
            self.zero_accept_streak = 0
        trailing = sum(self._window) / len(self._window)
        self.last_trailing_tpr = trailing
        if not allow_trip or self.rounds < self.config.min_rounds:
            return False
        if trailing < self.config.min_tokens_per_round:
            self.tripped = True
            self.trip_round = self.rounds
            self.trip_reason = "below_breakeven"
            return True
        if self.zero_accept_streak >= self.config.max_zero_accept_streak:
            self.tripped = True
            self.trip_round = self.rounds
            self.trip_reason = "zero_accept_streak"
            return True
        return False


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
    ) -> None:
        self.matcher = matcher
        self.vocab_size = int(vocab_size)
        self.stop_token_ids = stop_token_ids
        self.t3 = t3
        self.t2 = t2

    def _reach(self, rows_rem: int) -> tuple[int, ...]:
        if rows_rem <= 0:
            return ()
        raw = self.matcher.compute_ff_tokens()
        out: list[int] = []
        for raw_tid in raw:
            tid = int(raw_tid)
            if tid in self.stop_token_ids or not (0 <= tid < self.vocab_size):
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
        if max_draft <= 0 or (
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
                0, int(max_draft), cands_by_step, [int(t) for t in ctx], False
            )
            return path[: int(max_draft)]
        finally:
            if guard is not None and pre_hist is not None:
                if (guard.in_string, guard.escaped, guard.run) != pre_live:
                    raise RuntimeError(
                        "WhitespaceGuard live state drifted across speculative DFS rollback"
                    )
                # Preserve caller's pre-walk rollback history entries that temporary DFS
                # probes might otherwise age out at the 256-entry history cap.
                guard._history[:] = pre_hist


class _MtpDraftTracker:
    """Manage MTP QSA physical/rotary offsets, warmup pairs, pending repairs, and rollback."""

    def __init__(self, model: Qwen4LanguageModel, capacity: int) -> None:
        if model.mtp is None:
            raise ValueError("MTP tracker requires model.mtp to be loaded")
        self.model = model
        self.cache = model.mtp.make_cache(
            max(int(capacity), 16), batch_size=1, dtype=model._activation_dtype()
        )
        self.pending_pairs: list[tuple[int, mx.array, int]] = []
        self._saved_phys: int | None = None
        self._saved_pending: list[tuple[int, mx.array, int]] | None = None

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

    def begin_round(self) -> None:
        """Save round-start boundary and lazily flush any pending committed pairs."""
        self._saved_phys = int(self.cache.offsets[0])
        self._saved_pending = list(self.pending_pairs)
        if self.pending_pairs:
            toks = [pair[0] for pair in self.pending_pairs]
            streams = (
                self.pending_pairs[0][1]
                if len(self.pending_pairs) == 1
                else mx.concatenate([pair[1] for pair in self.pending_pairs], axis=1)
            )
            pos_mx = mx.array(
                [[pair[2] for pair in self.pending_pairs]], dtype=mx.int32
            )
            emb = self.model.embed_tokens(mx.array([toks], dtype=mx.int32))
            self.model.mtp(emb, streams, cache=self.cache, position_ids=pos_mx)
            self.pending_pairs.clear()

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
        cur_phys = int(self.cache.offsets[0])
        drop = cur_phys - self._saved_phys
        if drop > 0:
            applied = self.cache.trim(drop, slot_ids=(0,))
            applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
            if applied_int != drop:
                raise RuntimeError(
                    f"MTP cache rollback trim applied {applied_int}, expected {drop}"
                )
        if self._saved_pending is not None:
            self.pending_pairs = list(self._saved_pending)
        self._saved_phys = None
        self._saved_pending = None


def _free_target_columns(cache: Qwen4Cache) -> int:
    caps = [
        int(layer_cache.cap) - int(layer_cache.offsets[0])
        for layer_cache in cache.layers
        if isinstance(layer_cache, BatchQSAKVCache)
    ]
    return min(caps) if caps else 1_000_000


def _stop_reason(state: Qwen4B1State, picked: int) -> str:
    if (
        state.phase == "think"
        and state.think_close_id is not None
        and picked == state.think_close_id
    ):
        return "think_close"
    return "stop"


def run_decode_mtp(
    engine: FastQwen4Engine,
    state: Qwen4B1State,
    *,
    draft_k: int,
    mtp_tracker: _MtpDraftTracker | None = None,
    require_single_submission: bool = False,
    adaptive_circuit_breaker: bool = False,
    breaker_config: MtpCircuitBreakerConfig | None = None,
) -> GenerationItem:
    """Run exact `B == 1` Lightning MTP speculative decode from a `Qwen4B1State`."""
    if state.temperature > 0.0:
        raise ValueError("Lightning MTP requires greedy decoding (temperature == 0.0)")
    if state.telemetry is not None:
        raise ValueError("Lightning MTP does not run when telemetry collection is enabled")
    k_cfg = int(draft_k)
    if not (1 <= k_cfg <= MAX_MTP_DRAFT_K):
        raise ValueError(
            f"draft_k must be in [1, {MAX_MTP_DRAFT_K}]; got {draft_k}"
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

        mtp_stats: dict[str, Any] = {
            "mode": mode,
            "single_submission": bool(helper is None and single_sub),
            "draft_k": k_cfg,
            "rounds": 0,
            "drafted": 0,
            "accepted": 0,
            "ordinary_steps": 0,
            "penalty_fallbacks": 0,
            "circuit_breaker_enabled": bool(breaker is not None),
            "circuit_breaker_tripped": False,
            "circuit_breaker_trip_round": None,
            "circuit_breaker_reason": None,
            "circuit_breaker_threshold": (
                breaker.config.min_tokens_per_round if breaker is not None else None
            ),
            "circuit_breaker_trailing_tpr": None,
        }
        engine.last_mtp_stats = mtp_stats

        output = list(state.output_ids)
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
            text = engine.tokenizer.decode(output, skip_special_tokens=True)
            return GenerationItem(text, output, reason, None)

        tracker = mtp_tracker or _MtpDraftTracker(
            model, max(remaining + MAX_MTP_DRAFT_K + 4, 16)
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
                matcher, model.config.vocab_size, stop_ids, t3, t2
            )

        while remaining > 0:
            if matcher is not None and matcher.is_stopped():
                reason = "stop"
                break

            free_target = _free_target_columns(cache)
            free_mtp = tracker.free_columns() - len(tracker.pending_pairs)
            k_eff = min(
                k_cfg,
                MAX_MTP_DRAFT_K,
                remaining - 1,
                free_target - 1,
                free_mtp,
            )

            if k_eff < 1:
                # Ordinary exact single-token step for the final token or tight boundary.
                verify_inputs = [anchor]
                in_mx = mx.array([verify_inputs], dtype=mx.int32)
                pos_mx = mx.array([[p]], dtype=mx.int32)
                host_ids = (
                    None
                    if (helper is None and single_sub)
                    else np.asarray([verify_inputs], dtype=np.int32)
                )
                x_step, am_mx, tx = model.forward_verify_mtp(
                    in_mx, cache, position_ids=pos_mx, host_token_ids=host_ids
                )
                mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                act_0 = int(am_mx[0, 0].item())
                mixed_step, streams_step = x_step
                matcher_consumed = 0
                try:
                    picked = _choose_verify_row(
                        engine,
                        mixed_step[0, 0],
                        act_0,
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
                    elif matcher is not None and not matcher.validate_tokens([picked]):
                        staged_reason = "no_valid_token"
                        done = True
                    elif picked in stop_ids:
                        staged_reason = _stop_reason(state, picked)
                        done = True
                    else:
                        if matcher is not None:
                            matcher.consume_token(picked)
                            matcher_consumed = 1
                        staged_tok = picked
                        cand_out = output + [picked]
                        if state.loop_abort and _is_repeat_abort(
                            cand_out, matcher, engine.tokenizer
                        ):
                            staged_reason = "loop"
                            done = True
                        elif matcher is not None and matcher.is_stopped():
                            staged_reason = "stop"
                            done = True
                        elif remaining - 1 <= 0:
                            staged_reason = (
                                "stop"
                                if (matcher is not None and matcher.is_accepting())
                                else "length"
                            )
                            done = True
                    tx.commit(1, verify_inputs)
                    if staged_tok is not None:
                        output.append(staged_tok)
                        remaining -= 1
                    context.append(anchor)
                    p += 1
                    mtp_stats["ordinary_steps"] += 1
                    if done:
                        reason = staged_reason
                        break
                    assert staged_tok is not None
                    anchor = staged_tok
                    seed_streams = streams_step[:, 0:1, :]
                except BaseException:
                    if matcher_consumed > 0 and matcher is not None:
                        matcher.rollback(matcher_consumed)
                    tx.rollback()
                    raise
                continue

            if helper is None:
                # --- Unconstrained prose: single-submission (when device-readable PLE) or two-sync staged ---
                tracker.begin_round()
                tx = None
                try:
                    cur_tok_mx = mx.array([[anchor]], dtype=mx.int32)
                    cur_streams = seed_streams
                    draft_toks_mx: list[mx.array] = []
                    for j in range(k_eff):
                        pos_j = mx.array([[p - 1 + j]], dtype=mx.int32)
                        emb_j = model.embed_tokens(cur_tok_mx)
                        d_mixed, cur_streams = model.mtp(
                            emb_j, cur_streams, cache=tracker.cache, position_ids=pos_j
                        )
                        act_idx = lm_head_argmax_rows(d_mixed, model.lm_head)
                        safe_idx = mx.maximum(act_idx, mx.array(0, dtype=mx.int32))
                        orig_tok = (
                            safe_idx if remap_mx is None else remap_mx[safe_idx]
                        )
                        draft_tok_mx = mx.where(
                            act_idx < 0, mx.array(-1, dtype=mx.int32), orig_tok
                        )
                        draft_toks_mx.append(draft_tok_mx)
                        cur_tok_mx = orig_tok
                    drafts_mx = mx.concatenate(draft_toks_mx, axis=1)  # [1, K]
                    pos_verify = mx.arange(p, p + k_eff + 1, dtype=mx.int32)[None, :]

                    if single_sub:
                        # True single-submission zero-sync graph: ONE mx.eval before any host ID read!
                        safe_drafts = mx.where(
                            drafts_mx < 0, mx.array(0, dtype=mx.int32), drafts_mx
                        )
                        verify_in = mx.concatenate(
                            [mx.array([[anchor]], dtype=mx.int32), safe_drafts], axis=1
                        )
                        x_step, am_mx, tx = model.forward_verify_mtp(
                            verify_in, cache, position_ids=pos_verify
                        )
                        mx.eval(drafts_mx, am_mx, x_step[0], x_step[1])  # guard: allow-eval
                        draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                        verify_inputs = [anchor] + [max(t, 0) for t in draft_ids]
                    else:
                        # Explicitly labeled two-sync staged path for host-backed PLE.
                        mx.eval(drafts_mx)  # guard: allow-eval
                        draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                        verify_inputs = [anchor] + [max(t, 0) for t in draft_ids]
                        verify_np = np.asarray([verify_inputs], dtype=np.int32)
                        x_step, am_mx, tx = model.forward_verify_mtp(
                            mx.array(verify_np, dtype=mx.int32),
                            cache,
                            position_ids=pos_verify,
                            host_token_ids=verify_np,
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

                    for j in range(k_eff + 1):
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
                        if j < k_eff and draft_ids[j] >= 0 and picked == draft_ids[j]:
                            accepted_drafts += 1
                            continue
                        next_anchor = picked
                        next_seed = streams_step[:, j : j + 1, :]
                        break

                    keep_c = 1 + accepted_drafts
                    committed_inputs = verify_inputs[:keep_c]
                    fed_inputs = [anchor] + [max(t, 0) for t in draft_ids[: k_eff - 1]]
                    tx.commit(keep_c, committed_inputs)
                    tracker.commit(
                        fed_inputs=fed_inputs,
                        committed_inputs=committed_inputs,
                        round_seed_stream=seed_streams,
                        target_streams=streams_step,
                        round_start_pos=p,
                    )
                    output.extend(staged_output)
                    remaining -= len(staged_output)
                    context.extend(committed_inputs)
                    p += keep_c
                    mtp_stats["rounds"] += 1
                    mtp_stats["drafted"] += k_eff
                    mtp_stats["accepted"] += accepted_drafts
                    if breaker is not None:
                        tripped = breaker.observe(
                            k_eff,
                            accepted_drafts,
                            allow_trip=bool(not done and remaining > 0),
                        )
                        if breaker.last_trailing_tpr is not None:
                            mtp_stats["circuit_breaker_trailing_tpr"] = round(
                                breaker.last_trailing_tpr, 4
                            )
                        if tripped:
                            mtp_stats["circuit_breaker_tripped"] = True
                            mtp_stats["circuit_breaker_trip_round"] = breaker.trip_round
                            mtp_stats["circuit_breaker_reason"] = breaker.trip_reason
                    if done:
                        reason = staged_reason
                        break
                    assert next_anchor is not None and next_seed is not None
                    anchor = next_anchor
                    seed_streams = next_seed
                    if breaker is not None and breaker.tripped:
                        break
                except BaseException:
                    if tx is not None:
                        tx.rollback()
                    tracker.rollback()
                    raise
            else:
                # --- Constrained JSON walker path (`_ConstrainedMtpWalker`) ---
                assert walker is not None and matcher is not None
                tracker.begin_round()
                tx = None
                matcher_consumed = 0
                try:
                    cur_tok_mx = mx.array([[anchor]], dtype=mx.int32)
                    cur_streams = seed_streams
                    top_m = min(_TOP_M_CONSTRAINED, model.lm_head.size)
                    cands_list: list[mx.array] = []
                    for j in range(k_eff):
                        pos_j = mx.array([[p - 1 + j]], dtype=mx.int32)
                        emb_j = model.embed_tokens(cur_tok_mx)
                        d_mixed, cur_streams = model.mtp(
                            emb_j, cur_streams, cache=tracker.cache, position_ids=pos_j
                        )
                        top_act = lm_head_topk_row(
                            d_mixed[0, 0], model.lm_head, k=top_m
                        )
                        top_orig = (
                            top_act if remap_mx is None else remap_mx[top_act]
                        )
                        cands_list.append(top_orig)
                        cur_tok_mx = top_orig[0:1].reshape(1, 1)
                    cands_mx = mx.stack(cands_list, axis=0)[None, :, :]  # [1, K, top_m]
                    mx.eval(cands_mx)  # guard: allow-eval
                    cands_host = [
                        [int(v) for v in row] for row in cands_mx[0].tolist()
                    ]
                    fed_inputs = [anchor] + [
                        cands_host[j][0] for j in range(k_eff - 1)
                    ]

                    walk_ctx = context + [anchor]
                    draft_path = walker.build_draft(cands_host, walk_ctx, k_eff)
                    verify_inputs = [anchor] + list(draft_path)
                    verify_np = np.asarray([verify_inputs], dtype=np.int32)
                    pos_verify = mx.arange(
                        p, p + len(verify_inputs), dtype=mx.int32
                    )[None, :]
                    x_step, am_mx, tx = model.forward_verify_mtp(
                        mx.array(verify_np, dtype=mx.int32),
                        cache,
                        position_ids=pos_verify,
                        host_token_ids=verify_np,
                    )
                    mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                    am_host = [int(v) for v in am_mx[0].tolist()]
                    mixed_step, streams_step = x_step

                    staged_output = []
                    accepted_drafts = 0
                    done = False
                    staged_reason = reason
                    next_anchor = None
                    next_seed = None

                    for j in range(len(verify_inputs)):
                        if matcher.is_stopped():
                            staged_reason = "stop"
                            done = True
                            break
                        picked = _choose_verify_row(
                            engine,
                            mixed_step[0, j],
                            am_host[j],
                            output + staged_output,
                            helper,
                            matcher,
                            state,
                            mtp_stats,
                        )
                        if picked < 0:
                            staged_reason = "invalid_logits"
                            done = True
                            break
                        if not matcher.validate_tokens([picked]):
                            staged_reason = "no_valid_token"
                            done = True
                            break
                        if picked in stop_ids:
                            staged_reason = _stop_reason(state, picked)
                            done = True
                            break
                        matcher.consume_token(picked)
                        matcher_consumed += 1
                        staged_output.append(picked)
                        if state.loop_abort and _is_repeat_abort(
                            output + staged_output, matcher, engine.tokenizer
                        ):
                            staged_reason = "loop"
                            done = True
                            break
                        if matcher.is_stopped():
                            staged_reason = "stop"
                            done = True
                            break
                        if remaining - len(staged_output) <= 0:
                            staged_reason = (
                                "stop" if matcher.is_accepting() else "length"
                            )
                            done = True
                            break
                        if j < len(draft_path) and picked == draft_path[j]:
                            accepted_drafts += 1
                            continue
                        next_anchor = picked
                        next_seed = streams_step[:, j : j + 1, :]
                        break

                    keep_c = 1 + accepted_drafts
                    committed_inputs = verify_inputs[:keep_c]
                    tx.commit(keep_c, committed_inputs)
                    tracker.commit(
                        fed_inputs=fed_inputs,
                        committed_inputs=committed_inputs,
                        round_seed_stream=seed_streams,
                        target_streams=streams_step,
                        round_start_pos=p,
                    )
                    output.extend(staged_output)
                    remaining -= len(staged_output)
                    context.extend(committed_inputs)
                    p += keep_c
                    mtp_stats["rounds"] += 1
                    mtp_stats["drafted"] += len(draft_path)
                    mtp_stats["accepted"] += accepted_drafts
                    if breaker is not None:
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
                            mtp_stats["circuit_breaker_trip_round"] = breaker.trip_round
                            mtp_stats["circuit_breaker_reason"] = breaker.trip_reason
                    if done:
                        reason = staged_reason
                        break
                    assert next_anchor is not None and next_seed is not None
                    anchor = next_anchor
                    seed_streams = next_seed
                    if breaker is not None and breaker.tripped:
                        break
                except BaseException:
                    if matcher_consumed > 0:
                        matcher.rollback(matcher_consumed)
                    if tx is not None:
                        tx.rollback()
                    tracker.rollback()
                    raise

        if remaining > 0 and breaker is not None and breaker.tripped:
            # Circuit breaker suspended MTP drafting for the remainder of the request:
            # continue cleanly on the fast ordinary B=1 decode path with 100% bit-exact parity.
            pos_matches_cache = all(
                int(lc.offsets[0]) == p and int(lc.left_padding[0]) == 0
                for lc in cache.layers
                if isinstance(lc, BatchQSAKVCache)
            )
            while remaining > 0:
                if matcher is not None and matcher.is_stopped():
                    reason = "stop"
                    break
                if pos_matches_cache:
                    hidden_step = engine._decode(anchor, cache)
                else:
                    tok_np = np.asarray([[anchor]], dtype=np.int32)
                    hidden_step = model.forward_hidden(
                        mx.array(tok_np, dtype=mx.int32),
                        cache,
                        host_token_ids=tok_np,
                        position_ids=mx.array([[p]], dtype=mx.int32),
                    )[:, -1, :]
                    mx.async_eval(hidden_step)
                context.append(anchor)
                p += 1
                mtp_stats["ordinary_steps"] += 1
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
                if matcher is not None and not matcher.validate_tokens([picked]):
                    reason = "no_valid_token"
                    break
                if picked in stop_ids:
                    reason = _stop_reason(state, picked)
                    break
                if matcher is not None:
                    matcher.consume_token(picked)
                output.append(picked)
                remaining -= 1
                if state.loop_abort and _is_repeat_abort(
                    output, matcher, engine.tokenizer
                ):
                    reason = "loop"
                    break
                if matcher is not None and matcher.is_stopped():
                    reason = "stop"
                    break
                if remaining <= 0:
                    reason = (
                        "stop"
                        if (matcher is not None and matcher.is_accepting())
                        else "length"
                    )
                    break
                anchor = int(picked)

        if (
            reason == "length"
            and matcher is not None
            and matcher.is_accepting()
            and (helper is None or len(output) >= len(helper.upfront_ff))
        ):
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        return GenerationItem(text, output, reason, None)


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
    penalties = (
        compute_loop_breaker_penalties(
            ids,
            window=96,
            min_prior_hits=4,
            stop_token_ids=state.stop_ids,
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
    "build_prompt_ngrams",
    "can_use_single_submission_mtp",
    "clear_mtp_probe_cache",
    "recommended_mtp_breaker_config",
    "recommended_mtp_draft_k",
    "run_decode_mtp",
]
