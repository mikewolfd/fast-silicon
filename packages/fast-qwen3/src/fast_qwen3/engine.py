"""High-throughput `FastQwen3Engine` for Qwen3.5 & Qwen3.6 (`0.8B`..`35B-A3B`) on Apple Silicon M4 & M5."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.argmax import gpu_argmax_conf, stats_to_logprob_margin
from fast_shared.bench import apply_safe_wired_limit, restore_wired_limit
from fast_shared.grammar import (
    GrammarHelper,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    detect_catastrophic_token_loop,
    gather_topk_stats_mlx,
    _effective_rollback_cap,
    normalize_json_schema,
    rollback_matcher_exact,
    safe_argmax_1d,
    sample_unconstrained,
    supports_deep_copy,
    supports_zero_clone_rollback,
    try_sample_topk_row,
    validate_json_against_schema,
)
from fast_shared.hw_check import host_phys_memory_bytes
from fast_shared.kv_quant import (
    KVMode,
    QuantizedKVCache,
    estimate_uma_headroom_bytes,
    normalize_kv_mode,
    should_defer_seal_bf16_kv,
)
from fast_shared.pld_drafter import PromptLookupDrafter, filter_drafts_with_grammar
from fast_shared.prefix_tree import (
    DEFAULT_CHUNK_TOKENS,
    ROOT_KEY,
    PrefixTree,
    chain_key,
    dequantize_gdn_state_block32,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)
from fast_shared.runtime_lessons import LiveMemoryGovernor
from fast_shared.suffix_drafter import (
    MOE_SUFFIX_MAX_DRAFT_K,
    CascadeRouterState,
    SessionSuffixTree,
)

from .gdn_kernels import dequantize_gdn_state_ef4, quantize_gdn_state_ef4
from .model import (
    DeltaSlotCache,
    FastQwen3Model,
    GrowingKVCache,
    HybridPrefixSnapshot,
    PermutedTiedEmbedding,
    compact_hybrid_cache,
    exact_verify_context,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
)
from .multimodal_batch import (
    _make_loop_decode_fn,
    batched_multimodal_generate,
    pack_length_waves,
)
from .mtp_drafter import (
    CASCADE_SUFFIX_MIN_MATCH_LEN,
    DEFAULT_MAX_PENDING_CATCHUP,
    DENSE_SUFFIX_MAX_DRAFT_K,
    Qwen3MtpCatchupController,
    Qwen3MtpDrafter,
    _find_whitespace_guards,
    _fn_accepts_kwarg,
    _preserve_whitespace_guard,
    _require_non_bool_int,
    _restore_target_cache,
    _snapshot_target_cache,
    draft_suffix_candidates_qwen3,
    recommended_draft_k,
    resolve_qwen3_vision_excluded_ids,
    sanitize_suffix_tokens,
    should_use_speculative_qwen,
    verify_draft_sequence_b1,
)
from .paths import DEFAULT_HF_REPO, Qwen3Paths, resolve_paths
from .rolling import RollingHybridCache, run_qwen3_decode_rolling
from .tokenizer import (
    FastQwen3Tokenizer,
    QwenVocabRemapper,
    inject_reasoning_prefix_property,
    validate_thinking_budget,
)

PromptInput = str | Sequence[Mapping[str, Any]]


@dataclass
class GenerationItem:
    text: str
    parsed: Any | None
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    valid_json: bool
    valid_schema: bool
    finish_reason: str
    reasoning: str | None = None
    telemetry: list[dict[str, float]] | None = None


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any] = field(default_factory=dict)


def split_lcp_ids(prompt_ids_list: Sequence[Sequence[int]], *, min_lcp: int = 32) -> tuple[list[int], list[list[int]]]:
    """Extract longest common token prefix (`>= min_lcp`) leaving at least 1 suffix token per prompt."""
    if len(prompt_ids_list) < 2:
        return [], [list(x) for x in prompt_ids_list]
    min_len = min(len(x) for x in prompt_ids_list)
    if min_len <= min_lcp:
        return [], [list(x) for x in prompt_ids_list]

    first = prompt_ids_list[0]
    lcp = min_len - 1
    for other in prompt_ids_list[1:]:
        cur = 0
        lim = min(lcp, len(other) - 1)
        while cur < lim and first[cur] == other[cur]:
            cur += 1
        lcp = cur
        if lcp < min_lcp:
            return [], [list(x) for x in prompt_ids_list]
    return list(first[:lcp]), [list(x[lcp:]) for x in prompt_ids_list]


_REAL_MX_ARRAY = mx.array


def _gpu_stats_to_step_telemetry(
    top1_val: float,
    top2_val: float,
    lse: float,
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Convert GPU-native `(top1_val, top2_val, lse)` scalars into `ExtractConf`-compatible step telemetry."""
    t1 = float(top1_val)
    t2 = float(top2_val)
    lse_f = float(lse)
    lp, margin = stats_to_logprob_margin(t1, t2, lse_f)
    margin = max(0.0, float(margin))
    p1 = math.exp(max(-60.0, min(0.0, lp)))
    if math.isfinite(t2) and math.isfinite(lse_f) and t2 > -1e29:
        lp2 = min(0.0, t2 - lse_f)
        p2 = min(math.exp(max(-60.0, lp2)), max(0.0, 1.0 - p1))
    else:
        p2 = 0.0
    p_rest = max(0.0, 1.0 - p1 - p2)
    # Exact 3-bucket Shannon entropy lower bound H(p1, p2, 1-p1-p2) <= H(p)
    h_lb = 0.0
    for pk in (p1, p2, p_rest):
        if pk > 1e-12:
            h_lb -= pk * math.log(pk)
    out: dict[str, float] = {
        "logprob": float(lp),
        "prob": float(p1),
        "margin": margin,
        "top2_margin": margin,
        "entropy": max(0.0, h_lb),
        "h_pre": max(0.0, h_lb),
        "mask_fallback": 1.0 if was_masked else 0.0,
    }
    if math.isfinite(lse_f):
        out["lse_all"] = lse_f
    return out


def _compute_step_telemetry(
    logits_1d: np.ndarray,
    chosen_idx: int,
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Compute exact pre-mask step telemetry (`ExtractConf` + legacy logprob/prob/entropy keys)."""
    arr = np.asarray(logits_1d, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if arr.size == 0 or not bool(np.any(finite_mask)):
        return {
            "logprob": -60.0,
            "prob": 0.0,
            "margin": 0.0,
            "top2_margin": 0.0,
            "entropy": 0.0,
            "h_pre": 0.0,
            "mask_fallback": 1.0 if was_masked else 0.0,
        }
    fin_arr = np.where(finite_mask, arr, -np.inf)
    mx_v = float(np.max(fin_arr))
    shifted = np.where(finite_mask, arr - mx_v, -np.inf)
    exp_v = np.where(finite_mask, np.exp(shifted), 0.0)
    z = float(np.sum(exp_v))
    lse_all = float(mx_v + math.log(max(z, 1e-30)))
    probs = exp_v / max(z, 1e-30)
    p_tok = (
        float(probs[chosen_idx])
        if (0 <= chosen_idx < len(probs) and bool(finite_mask[chosen_idx]))
        else 0.0
    )
    nz = probs[probs > 1e-12]
    entropy = max(0.0, float(-np.sum(nz * np.log(nz)))) if nz.size > 0 else 0.0
    if arr.size >= 2:
        top1_idx = int(np.argmax(fin_arr))
        top1_val = float(fin_arr[top1_idx])
        other_max = -np.inf
        if top1_idx > 0:
            other_max = max(other_max, float(np.max(fin_arr[:top1_idx])))
        if top1_idx + 1 < arr.size:
            other_max = max(other_max, float(np.max(fin_arr[top1_idx + 1 :])))
        top2_margin = (
            max(0.0, float(top1_val - other_max)) if math.isfinite(other_max) else 0.0
        )
    else:
        top2_margin = 0.0
    return {
        "logprob": float(math.log(max(p_tok, 1e-30))),
        "prob": p_tok,
        "margin": top2_margin,
        "top2_margin": top2_margin,
        "entropy": entropy,
        "h_pre": entropy,
        "lse_all": lse_all,
        "mask_fallback": 1.0 if was_masked else 0.0,
    }


def _safe_argmax_conf_with_nan_guard(logits_2d: mx.array) -> tuple[mx.array, mx.array]:
    """Compute `(top1_idx[M], stats[M, 3])` on GPU via `gpu_argmax_conf` with spy-array CPU fallback."""
    if isinstance(logits_2d, _REAL_MX_ARRAY):
        return gpu_argmax_conf(logits_2d)
    arr = np.asarray(logits_2d, dtype=np.float64)
    rows, vocab_n = int(arr.shape[0]), int(arr.shape[1])
    idx_np = np.full((rows,), -1, dtype=np.int32)
    stats_np = np.full((rows, 3), np.nan, dtype=np.float32)
    for r in range(rows):
        row = arr[r]
        if vocab_n == 0 or bool(np.any(np.isnan(row))):
            continue
        pos_inf = row == np.inf
        has_pos_inf = bool(np.any(pos_inf))
        top1_i = int(np.argmax(row))
        top1_v = float(row[top1_i])
        if vocab_n == 1:
            top2_v = float("-inf")
        else:
            other = -np.inf
            if top1_i > 0:
                other = max(other, float(np.max(row[:top1_i])))
            if top1_i + 1 < vocab_n:
                other = max(other, float(np.max(row[top1_i + 1 :])))
            top2_v = other
        if has_pos_inf:
            lse_v = float("inf")
        else:
            fin = np.isfinite(row)
            if bool(np.any(fin)):
                mv = float(np.max(row[fin]))
                lse_v = mv + math.log(float(np.sum(np.exp(row[fin] - mv))))
            else:
                lse_v = float("-inf")
        idx_np[r] = top1_i
        stats_np[r, 0] = top1_v
        stats_np[r, 1] = top2_v
        stats_np[r, 2] = lse_v
    return (
        mx.array(idx_np, dtype=mx.int32),
        mx.array(stats_np, dtype=mx.float32),  # guard: allow-fp32
    )


def _safe_argmax_with_nan_guard(logits_2d: mx.array) -> mx.array:
    """Compute `int32` argmax along `axis=-1`, returning `-1` for any row containing `NaN`."""
    am = mx.argmax(logits_2d, axis=-1).astype(mx.int32)
    isnan_fn = getattr(mx, "isnan", None)
    any_fn = getattr(mx, "any", None)
    where_fn = getattr(mx, "where", None)
    full_fn = getattr(mx, "full", None)
    if callable(isnan_fn) and callable(any_fn) and callable(where_fn) and callable(full_fn):
        has_nan = any_fn(isnan_fn(logits_2d), axis=-1)
        neg1 = full_fn(am.shape, -1, dtype=mx.int32)
        am = where_fn(has_nan, neg1, am)
    return am


# `rolling="auto"` engages continuous rolling batching only on hosts where it was measured to win: Apple10
# (Base M5) with <= 28 GB, 16-64 slots (lab 2026-11-28: 1.13-1.46x the static default on extraction,
# skewed and tool-call sets, Cat-4 300 at 1.25x EOT with equal quality; the older 0.81x Base M5 B=16 receipt
# predates micro-cohort admission). Other hosts keep static waves (not re-measured). Set False to restore
# static-only `auto`; `rolling=False` always forces static waves.
_ENABLE_ROLLING_AUTO: bool = True
_ROLLING_AUTO_MIN_B: int = 16
_ROLLING_AUTO_MAX_B: int = 64  # largest slot count measured on the M5; raise it when a larger one is measured
_ROLLING_AUTO_MAX_HOST_GB: int = 28

_AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS: int = 512
_AUTO_ANSWER_RESERVE_MAX_TOKENS: int = 128

# Adaptive B=1 prefill chunking (`fs-3u0l`): decouples internal prefill chunk width from
# 256-tok PrefixTree boundaries (preserved strictly when `should_write=True`), eliminating
# the 7.85x weight-DRAM sweep & O(L^2 / C) quantized-KV dequantization amplification cliff.
_DEFAULT_PREFILL_CHUNK_HIGH_RAM: int = 2048
_DEFAULT_PREFILL_CHUNK_LOW_RAM: int = 1024
_DEFAULT_PREFILL_CHUNK_TIGHT_UMA_BYTES: int = 4 << 30
_DEFER_SEAL_CLEAR_CACHE_MIN_BYTES: int = 256 << 20


def _resolve_qwen3_thinking_budget(
    *,
    max_tokens: int,
    enable_thinking: bool,
    thinking_budget_tokens: int | None,
    default_thinking_budget: int = 0,
    allow_short_thinking_budget: bool = False,
    auto_answer_reserve: bool = True,
) -> tuple[int, bool]:
    """Resolve `(thinking_budget, bound_answer_to_total)` honoring Qwen3's 384-tok valley guard.

    When `enable_thinking=True`, no explicit `thinking_budget_tokens` (or positive engine default)
    is given, `auto_answer_reserve=True`, and `max_tokens >= 512`, reserves
    `min(128, max_tokens // 4)` tail tokens so thinking closes cleanly before `max_tokens`
    exhaustion (`thinking_budget >= 384`). Otherwise preserves exact legacy semantics.
    """
    explicit_budget = thinking_budget_tokens is not None or int(default_thinking_budget) > 0
    if (
        auto_answer_reserve
        and enable_thinking
        and not explicit_budget
        and int(max_tokens) >= _AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS
    ):
        eff_max = int(max_tokens)
        reserve = min(_AUTO_ANSWER_RESERVE_MAX_TOKENS, eff_max // 4)
        eff_think_budget = validate_thinking_budget(
            eff_max - reserve,
            enable_thinking=True,
            allow_short_thinking_budget=allow_short_thinking_budget,
        )
        return eff_think_budget, True

    raw_budget = int(default_thinking_budget) if thinking_budget_tokens is None else int(thinking_budget_tokens)
    eff_budget = validate_thinking_budget(
        raw_budget if raw_budget > 0 else (None if enable_thinking else 0),
        enable_thinking=enable_thinking,
        allow_short_thinking_budget=allow_short_thinking_budget,
    )
    return eff_budget, False


_DEFAULT_AUTO_SUFFIX_CASCADE: bool = True
_MAX_SESSION_DRAFTER_BYTES: int = 4 * 1024 * 1024


def _normalize_suffix_cascade(suffix_cascade: bool | str | None) -> bool | None:
    if suffix_cascade is None or suffix_cascade == "auto":
        return None
    if isinstance(suffix_cascade, bool):
        return suffix_cascade
    raise ValueError(
        f"suffix_cascade must be None, 'auto', False, or True; got {suffix_cascade!r}"
    )


class _MatcherRoundTx:
    """Atomic round transaction for a grammar matcher (`zero-clone` fast path + `deep_copy` cap fallback)."""

    __slots__ = (
        "_orig",
        "work",
        "_using_live",
        "_has_zc",
        "_zc_consumed",
        "_staged_tokens",
        "_guard_snaps",
    )

    def __init__(self, matcher: Any | None) -> None:
        self._orig = matcher
        self._zc_consumed = 0
        self._staged_tokens: list[int] = []
        self._guard_snaps: list[tuple[Any, tuple[Any, Any, Any], list[Any]]] = []
        self._has_zc = False
        if matcher is None:
            self.work = None
            self._using_live = False
        elif supports_zero_clone_rollback(matcher, 1):
            self.work = matcher
            self._using_live = True
            self._has_zc = True
            self._guard_snaps = [
                (g, (g.in_string, g.escaped, g.run), list(g._history))
                for g in _find_whitespace_guards(matcher)
            ]
        elif supports_deep_copy(matcher):
            self.work = matcher.deep_copy()
            self._using_live = False
        else:
            self.work = matcher
            self._using_live = True

    def _restore_guards(self) -> None:
        for g, pre_live, pre_hist in self._guard_snaps:
            g.in_string, g.escaped, g.run = pre_live
            g._history[:] = pre_hist

    def _promote_to_copy_if_needed(self, add_count: int) -> None:
        if not self._using_live or self.work is None or not self._has_zc:
            return
        needed = self._zc_consumed + add_count
        if supports_zero_clone_rollback(self._orig, needed):
            return
        if not supports_deep_copy(self._orig):
            raise RuntimeError(
                f"Grammar matcher rollback capacity exceeded ({needed} tokens) without deep_copy support"
            )
        # Roll back live matcher while still within its rollback window, then replay on a deep_copy.
        if self._zc_consumed > 0:
            rollback_matcher_exact(self._orig, self._zc_consumed)
        self._restore_guards()
        self._zc_consumed = 0
        self._using_live = False
        clone = self._orig.deep_copy()
        if self._staged_tokens:
            ok = clone.consume_tokens(self._staged_tokens)
            if ok is False:
                raise RuntimeError("Cloned grammar matcher failed to replay staged tokens")
        self.work = clone

    @staticmethod
    def _unwrap_base_matcher(matcher: Any) -> Any:
        """Unwrap guard / sync wrappers (`kind_m`, `_inner`) down to the unguarded base matcher."""
        cur = matcher
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            kind_m = getattr(cur, "kind_m", None)
            if kind_m is not None:
                cur = kind_m
                continue
            inner = getattr(cur, "_inner", None)
            if inner is not None:
                cur = inner
                continue
            break
        return cur

    @classmethod
    def _base_matcher_accepts_token(cls, work: Any, tok_id: int) -> bool:
        """Non-destructively verify whether the unguarded base matcher accepts `tok_id`."""
        base = cls._unwrap_base_matcher(work)
        if base is None or base is work:
            return False
        val_fn = getattr(base, "validate_tokens", None)
        if callable(val_fn):
            raw = val_fn([int(tok_id)])
            return raw if isinstance(raw, bool) else (int(raw) == 1)
        try_fn = getattr(base, "try_consume_tokens", None)
        rb_fn = getattr(base, "rollback", None)
        if callable(try_fn) and callable(rb_fn):
            n_probe = int(try_fn([int(tok_id)]))
            if n_probe == 1:
                rollback_matcher_exact(base, 1)
                return True
            return False
        return False

    def _consume_live_zc_span(self, toks: list[int]) -> None:
        """Consume `toks` via non-poisoning `try_consume_tokens`, permitting guard-only fail-open / forced FF commits."""
        pos = 0
        total = len(toks)
        while pos < total:
            rem = toks[pos:]
            n_ok = int(self.work.try_consume_tokens(rem))
            if n_ok > 0:
                self._zc_consumed += n_ok
                self._staged_tokens.extend(rem[:n_ok])
                pos += n_ok
                if pos >= total:
                    return
            rem_tok = toks[pos]
            if self._base_matcher_accepts_token(self.work, rem_tok):
                ok = self.work.consume_token(rem_tok)
                if ok is False:
                    raise RuntimeError(
                        f"Grammar matcher failed to commit guard-overridden token {rem_tok} (consumed {pos}/{total})"
                    )
                self._zc_consumed += 1
                self._staged_tokens.append(rem_tok)
                pos += 1
            else:
                raise RuntimeError(
                    f"Grammar matcher failed to consume token {rem_tok} (consumed {pos}/{total})"
                )

    def consume_token(self, tok_id: int) -> None:
        if self.work is None:
            return
        tid = int(tok_id)
        self._promote_to_copy_if_needed(1)
        if self._using_live and self._has_zc:
            self._consume_live_zc_span([tid])
        else:
            ok = self.work.consume_token(tid)
            if ok is False:
                raise RuntimeError(f"Grammar matcher failed to consume token {tid}")
            self._staged_tokens.append(tid)

    def consume_tokens(self, tok_ids: Sequence[int]) -> None:
        if self.work is None or not tok_ids:
            return
        toks = [int(t) for t in tok_ids]
        self._promote_to_copy_if_needed(len(toks))
        if self._using_live and self._has_zc:
            self._consume_live_zc_span(toks)
        else:
            ok = self.work.consume_tokens(toks)
            if ok is False:
                raise RuntimeError(f"Grammar matcher failed to consume token span of length {len(toks)}")
            self._staged_tokens.extend(toks)

    def rollback(self) -> None:
        if self._using_live and self._has_zc and self._orig is not None:
            if self._zc_consumed > 0 and supports_zero_clone_rollback(self._orig, self._zc_consumed):
                rollback_matcher_exact(self._orig, self._zc_consumed)
            self._restore_guards()
        self._zc_consumed = 0
        self._staged_tokens.clear()

    def commit(self) -> Any:
        self._zc_consumed = 0
        self._staged_tokens.clear()
        return self.work


def should_use_session_suffix_b1_qwen(
    model: Any,
    *,
    batch_size: int,
    temperature: float,
    speculative: bool | None,
    has_native_mtp: bool = False,
    collect_telemetry: bool = False,
    has_session_context: bool = False,
    allow_cascade: bool = False,
) -> bool:
    """Strict `B == 1` gate for promoted `SessionSuffixTree(linear_only=True, adaptive_gate=True)`.

    Hard-excludes `B != 1`, `temperature > 0.0`, `speculative=False`, and `collect_telemetry=True`.
    In standalone mode (`allow_cascade=False`), excludes sparse MoE (`cfg.is_moe`) and yields to
    active native `Qwen3MtpDrafter` (`has_native_mtp=True`), activating automatically on dense `>= 2B`
    Qwen3.5 (`hidden_size >= 2048`, excluding `<= 0.8B` per kill-list) or when `session_id` /
    `session_drafter` is provided.
    In cascade mode (`allow_cascade=True` with `has_native_mtp=True`), enables `SessionSuffixTree`
    in front of native neural MTP on both dense (`k_suffix<=7` / `W=8`) and MoE (`k_suffix<=3` /
    `L_q<=4` Dinkelbach) models.
    """
    if int(batch_size) != 1 or float(temperature) > 0.0 or speculative is False or bool(collect_telemetry):
        return False
    cfg = getattr(model, "cfg", None)
    is_moe = bool(getattr(cfg, "is_moe", False) or int(getattr(cfg, "num_experts", 0) or 0) > 1)
    if bool(has_native_mtp):
        return bool(allow_cascade)
    if is_moe:
        return False
    if speculative is True or bool(has_session_context):
        return True
    hidden_size = getattr(cfg, "hidden_size", None)
    if hidden_size is not None and int(hidden_size) < 2048:
        return False
    return True


def _call_forward_hidden_keep_from_col(
    model: Any,
    step_arr: mx.array,
    cache: Any,
    *,
    rope_offset_delta: int = 0,
    keep_from_col: int = 0,
) -> mx.array:
    if keep_from_col > 0:
        try:
            return model.forward_hidden(
                step_arr,
                cache,
                rope_offset_delta=rope_offset_delta,
                keep_from_col=int(keep_from_col),
            )
        except TypeError:
            pass
    return model.forward_hidden(step_arr, cache, rope_offset_delta=rope_offset_delta)


class FastQwen3Engine:
    """Unified Qwen3.5 / Qwen3.6 inference & structured-extraction engine (`M4` / `M5`)."""

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        model_dir: str | Path | None = None,
        repo_id: str | None = None,
        model: FastQwen3Model | None = None,
        tokenizer: FastQwen3Tokenizer | None = None,
        mtp_drafter: Qwen3MtpDrafter | bool | None = None,
        lora_adapter: str | Path | None = None,
        vocab_out: int | None = None,
        default_mode: str = "auto",
        default_enable_thinking: bool = False,
        default_thinking_budget: int = 0,
        max_prefix_cache_entries: int = 8,
        prefix_cache_mb: int | str | None = "auto",
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_precision: str = "fp32",
        prefix_disk_snapshot_codec: str = "auto",
        suffix_cascade: bool | str | None = "auto",
        session_drafter_max_bytes: int = _MAX_SESSION_DRAFTER_BYTES,
        max_drafter_sessions: int = 8,
        kv_i8: bool | str = "auto",
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        mlx_cache_limit_mb: int = 256,
        max_b_slots: int | None = None,
        local_files_only: bool = True,
        allow_oversubscribe: bool = False,
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        xort_dir: str | Path | None = None,
        proud_basis: str | Path | None = None,
        warmup: bool = True,
    ) -> None:
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"Unsupported l5_backend={l5_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
            )
        norm_suffix_cascade = _normalize_suffix_cascade(suffix_cascade)
        if (
            isinstance(session_drafter_max_bytes, (bool, np.bool_))
            or int(session_drafter_max_bytes) < 65_536
            or int(session_drafter_max_bytes) > _MAX_SESSION_DRAFTER_BYTES
        ):
            raise ValueError(
                "session_drafter_max_bytes must be in [65536, 4194304]; "
                f"got {session_drafter_max_bytes!r}"
            )
        if isinstance(max_drafter_sessions, (bool, np.bool_)) or int(max_drafter_sessions) < 1:
            raise ValueError(
                f"max_drafter_sessions must be >= 1; got {max_drafter_sessions!r}"
            )
        self.paths: Qwen3Paths = resolve_paths(home)
        self.default_mode = str(default_mode)
        self.default_enable_thinking = bool(default_enable_thinking)
        self.default_thinking_budget = int(default_thinking_budget)
        self.max_prefix_cache_entries = max(0, int(max_prefix_cache_entries))
        self.kv_i8_mode = kv_i8
        self.kv_sketch_k: int | None = None if kv_sketch_k is None else int(kv_sketch_k)
        self.kv_sketch_min_len: int = int(kv_sketch_min_len)
        self.kv_sketch_n_sinks: int = int(kv_sketch_n_sinks)
        self.kv_sketch_n_local: int = int(kv_sketch_n_local)
        if self.kv_sketch_k is not None:
            if self.kv_sketch_k <= self.kv_sketch_n_sinks + self.kv_sketch_n_local:
                raise ValueError("kv_sketch_k must exceed kv_sketch_n_sinks + kv_sketch_n_local")
            if not isinstance(kv_i8, bool) and str(kv_i8).strip().lower() != "auto":
                normalize_kv_mode(kv_i8)
        self._mlx_cache_limit_mb = int(mlx_cache_limit_mb)
        self._lock = threading.RLock()
        self._grammar_cache: OrderedDict[tuple[str, bool | None], GrammarHelper] = OrderedDict()
        self._prefix_cache: OrderedDict[tuple[int, ...], HybridPrefixSnapshot] = OrderedDict()
        self._suffix_cascade_policy: bool | None = norm_suffix_cascade
        self._session_drafter_max_bytes: int = int(session_drafter_max_bytes)
        self._max_drafter_sessions: int = int(max_drafter_sessions)
        self._session_drafters: OrderedDict[str, SessionSuffixTree] = OrderedDict()
        self._ephemeral_suffix_drafter: SessionSuffixTree | None = None
        self._active_stream: bool = False
        self.last_spec_stats: dict[str, Any] | None = None
        self._vision_model: Any | None = None
        self._memory_governor = LiveMemoryGovernor(min_b_slots=1)

        host_ram_bytes = host_phys_memory_bytes(default=24 * (1 << 30))
        self._is_low_ram: bool = 0 < host_ram_bytes <= (32 * (1 << 30))
        try:
            from fast_shared.hw_check import supports_apple10_nax

            self._is_apple10: bool = bool(supports_apple10_nax())
        except Exception:
            self._is_apple10 = False
        self._rolling_auto_host: bool = self._is_apple10 and 0 < host_ram_bytes <= _ROLLING_AUTO_MAX_HOST_GB * (1 << 30)
        self.default_max_b_slots: int = (
            max(1, int(max_b_slots)) if max_b_slots is not None else (8 if self._is_low_ram else 64)
        )
        if prefix_cache_mb is None or prefix_cache_mb == 0:
            tree_budget = 0
            tree_admission_min_hits = 2
        elif str(prefix_cache_mb).strip().lower() == "auto":
            tree_budget = recommended_prefix_budget_bytes(host_ram_bytes)
            tree_admission_min_hits = 2
        else:
            tree_budget = max(0, int(prefix_cache_mb)) << 20
            tree_admission_min_hits = 1
        self.prefix_disk_snapshot_stride: int = max(0, int(prefix_disk_snapshot_stride))
        snap_prec_norm = str(prefix_disk_snapshot_precision).strip().lower()
        if snap_prec_norm not in ("fp32", "int8_ef4"):
            raise ValueError(
                f"Unsupported prefix_disk_snapshot_precision={prefix_disk_snapshot_precision!r}; "
                "expected 'fp32' or 'int8_ef4'"
            )
        self.prefix_disk_snapshot_precision: str = snap_prec_norm
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prefix_disk_store: Any | None = None
        if prefix_disk_dir is not None and tree_budget > 0:
            from fast_shared.prefix_disk import PrefixDiskStore

            self.prefix_disk_store = PrefixDiskStore(
                prefix_disk_dir,
                disk_byte_budget=max(0, int(prefix_disk_budget_mb)) << 20,
                min_disk_tokens=int(prefix_disk_min_tokens),
                admission_min_hits=int(prefix_disk_admission_min_hits),
                pin_session=bool(prefix_disk_pin_sessions),
                snapshot_codec=self.prefix_disk_snapshot_codec,
            )
        self.prefix_tree: PrefixTree | None = (
            PrefixTree(
                chunk_tokens=DEFAULT_CHUNK_TOKENS,
                byte_budget=tree_budget,
                admission_min_hits=tree_admission_min_hits,
                disk_store=self.prefix_disk_store,
            )
            if tree_budget > 0
            else None
        )

        self._prev_cache_limit: int | None = None
        if mlx_cache_limit_mb > 0 and hasattr(mx, "set_cache_limit"):
            try:
                self._prev_cache_limit = int(mx.set_cache_limit(int(mlx_cache_limit_mb) << 20))
            except Exception:
                self._prev_cache_limit = None

        _applied_wl, self._prev_wired_limit = apply_safe_wired_limit(mx_mod=mx)

        self._governor_shed_cb = self._on_memory_shed
        self._memory_governor.register_shed_callback(self._governor_shed_cb)

        if model is not None and tokenizer is not None:
            self.model_dir: Path | None = model.model_dir
            self.model = model
            self.tokenizer = tokenizer
            self.mtp_drafter = None if isinstance(mtp_drafter, bool) else mtp_drafter
            self.model_name = str(repo_id or (model.model_dir.name if model.model_dir else "fast-qwen3"))
        else:
            resolved_dir = self.paths.resolve_model_dir(
                model_dir,
                repo_id=repo_id or DEFAULT_HF_REPO,
                local_files_only=local_files_only,
            )
            self.model_dir = resolved_dir
            self.model_name = str(repo_id or resolved_dir.name)
            tok_path = self.paths.resolve_tokenizer_json(resolved_dir)
            raw_cfg = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
            tcfg = raw_cfg.get("text_config") or raw_cfg
            full_v = int(tcfg.get("vocab_size", 248320))
            self.tokenizer = tokenizer or FastQwen3Tokenizer(tok_path, full_vocab_size=full_v)

            remap: QwenVocabRemapper | None = None
            if vocab_out is not None and 0 < int(vocab_out) < full_v:
                remap = QwenVocabRemapper.build_ascii_latin_subset(
                    self.tokenizer.backend_tokenizer,
                    full_vocab_size=full_v,
                    target_size=int(vocab_out),
                )

            loaded_model, mtp_w = FastQwen3Model.from_pretrained(
                resolved_dir,
                vocab_remap=remap,
                load_mtp_tensors=(mtp_drafter is not False),
                allow_oversubscribe=allow_oversubscribe,
                l5_dir=l5_dir,
                l5_backend=l5_backend,
            )
            self.model = loaded_model
            if mtp_drafter is False:
                self.mtp_drafter = None
            elif mtp_drafter is None or mtp_drafter is True:
                self.mtp_drafter = Qwen3MtpDrafter.from_mtp_weights(loaded_model, mtp_w)
            else:
                self.mtp_drafter = mtp_drafter

        self._l5_dir: Path | None = getattr(self.model, "_l5_dir", None)
        self._l5_backend: str | None = getattr(self.model, "_l5_backend", None)
        self._xort_dir: Path | None = None
        if xort_dir is not None:
            from fast_shared.xort_io import install_xort_adapters_from_dir

            install_xort_adapters_from_dir(self.model, xort_dir)
            self._xort_dir = Path(xort_dir).expanduser().resolve()

        if lora_adapter is not None:
            self.model.load_lora_adapter(lora_adapter)
        self.proud_runtime: Any | None = None
        if proud_basis is not None:
            from fast_shared.subspace_adapter import ProudAdapterRuntime, load_proud_adapter_npz

            self.proud_runtime = ProudAdapterRuntime(self.model, load_proud_adapter_npz(proud_basis))

        tok_real_vocab = int(self.tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens=True))
        self._new_to_old: np.ndarray = (
            self.model.vocab_remap.new_to_old
            if self.model.vocab_remap is not None
            else np.arange(min(self.model.vocab_n, tok_real_vocab), dtype=np.int32)
        )
        self._new_to_old_mx: mx.array | None = (
            mx.array(self._new_to_old, dtype=mx.int32) if self.model.vocab_remap is not None else None
        )

        if warmup:
            self._run_warmup()

    def _run_warmup(self) -> None:
        cache = self.model.make_cache(kv_step=32)
        dummy = mx.array([[1, 2]], dtype=mx.int32)
        logits = self.model(dummy, cache)
        mx.eval(logits)
        mx.clear_cache()

    def _engine_lock(self) -> Any:
        lock = getattr(self, "_lock", None)
        return lock if lock is not None else nullcontext()

    def _check_no_active_stream(self, op_name: str) -> None:
        """Fail closed if a `generate_stream` generator is currently active on this engine."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                f"Cannot call {op_name} while a generate_stream is active on this engine"
            )

    @contextmanager
    def _no_active_stream_scope(self, op_name: str) -> Iterator[None]:
        self._check_no_active_stream(op_name)
        yield

    @contextmanager
    def _stream_scope(self) -> Iterator[None]:
        """Fail closed on same-thread re-entrant `generate_stream` interleaving."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                "Concurrent or re-entrant generate_stream iteration on the same "
                "FastQwen3Engine is not supported"
            )
        self._active_stream = True
        try:
            yield
        finally:
            self._active_stream = False

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Release cached prompt state without unloading model weights."""
        with self._engine_lock():
            self._check_no_active_stream("clear_prefix_cache")
            self._prefix_cache.clear()
            if self.prefix_tree is None:
                return 0
            freed = self.prefix_tree.clear()
            if clear_disk and self.prefix_tree.disk_store is not None:
                self.prefix_tree.disk_store.clear()
            return freed

    def _on_memory_shed(self, *_args: Any) -> None:
        with self._engine_lock():
            self._grammar_cache.clear()
            self._prefix_cache.clear()
            if not getattr(self, "_active_stream", False):
                self.clear_session_drafters()
            if self.prefix_tree is not None:
                self.prefix_tree.clear()
            if hasattr(self, "model") and hasattr(self.model, "clear_mpp_packed_weights"):
                self.model.clear_mpp_packed_weights()

    def close(self) -> None:
        with self._engine_lock():
            self._check_no_active_stream("close")
            cb = getattr(self, "_governor_shed_cb", None)
            if cb is not None and hasattr(self, "_memory_governor"):
                self._memory_governor.unregister_shed_callback(cb)
            self._prefix_cache.clear()
            self.clear_session_drafters()
            if self.prefix_tree is not None:
                if getattr(self.prefix_tree, "disk_store", None) is not None:
                    try:
                        self.prefix_tree.flush_to_disk()
                    except Exception:
                        pass
                self.prefix_tree.clear()
            self._grammar_cache.clear()
            self._vision_model = None
            if hasattr(self, "model"):
                if hasattr(self.model, "close"):
                    self.model.close()
                elif hasattr(self.model, "clear_mpp_packed_weights"):
                    self.model.clear_mpp_packed_weights()
            gc.collect()
            prev_cl = getattr(self, "_prev_cache_limit", None)
            if prev_cl is not None and hasattr(mx, "set_cache_limit"):
                try:
                    mx.set_cache_limit(prev_cl)
                except Exception:
                    pass
                self._prev_cache_limit = None
            prev_wl = getattr(self, "_prev_wired_limit", None)
            if prev_wl is not None:
                restore_wired_limit(prev_wl, mx_mod=mx)
                self._prev_wired_limit = None
            mx.clear_cache()

    def __enter__(self) -> FastQwen3Engine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def _proud_batch_scope(
        self,
        *,
        enable_thinking: bool = False,
        use_proud_adapter: bool = True,
    ) -> Iterator[int]:
        """Activate reversible batch-scoped PROUD bypass strictly when non-thinking (`fs-bdfx`)."""
        pr_rt = getattr(self, "proud_runtime", None)
        if pr_rt is None or not bool(use_proud_adapter) or bool(enable_thinking):
            yield 0
            return
        with pr_rt.batch_scope(enabled=True) as n_wrapped:
            yield n_wrapped

    def _kv_sketch_kwargs(self, batch_size: int = 1) -> dict[str, Any]:
        if self.kv_sketch_k is None or int(batch_size) != 1:
            return {}
        return {
            "kv_sketch_k": self.kv_sketch_k,
            "kv_sketch_min_len": self.kv_sketch_min_len,
            "kv_sketch_n_sinks": self.kv_sketch_n_sinks,
            "kv_sketch_n_local": self.kv_sketch_n_local,
        }

    def _resolve_kv_i8(self, batch_size: int, kv_alloc: int) -> KVMode:
        """Resolve lossless KV precision (`'bf16'` short, `'q4_quarot'` long/heavy batch `3.56x` KV & `2.13x` faster than `q8`)."""
        if isinstance(self.kv_i8_mode, bool):
            return "q8" if self.kv_i8_mode else "bf16"
        mode_s = str(self.kv_i8_mode).strip().lower()
        if mode_s == "auto":
            q_ctx_cutoff = (
                (16384 if self._is_low_ram else 32768)
                if self._is_apple10
                else (8192 if self._is_low_ram else 16384)
            )
            pressure_cutoff = 262_144 if self._is_low_ram else 524_288
            bs = max(1, int(batch_size))
            ctx = max(1, int(kv_alloc))
            if ctx >= q_ctx_cutoff or (bs * ctx) >= pressure_cutoff:
                return "q4_quarot" if (int(self.model.cfg.head_dim) % 64 == 0) else "q8"
            return "bf16"
        return normalize_kv_mode(mode_s)

    def get_grammar(
        self,
        schema: str | Mapping[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        **_ignored: Any,
    ) -> GrammarHelper:
        with self._engine_lock():
            self._check_no_active_stream("get_grammar")
            return self._get_grammar_helper(schema, whitespace_flexible)

    def _get_grammar(
        self,
        schema: str | Mapping[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        **_ignored: Any,
    ) -> GrammarHelper:
        return self._get_grammar_helper(schema, whitespace_flexible)

    def _get_grammar_helper(
        self,
        schema: str | Mapping[str, Any],
        whitespace_flexible: bool | None,
    ) -> GrammarHelper:
        norm_s = normalize_json_schema(dict(schema) if isinstance(schema, Mapping) else schema)
        key = (norm_s, whitespace_flexible)
        with self._engine_lock():
            if key in self._grammar_cache:
                self._grammar_cache.move_to_end(key)
                return self._grammar_cache[key]
            gh = GrammarHelper(
                self.tokenizer,
                norm_s,
                new_to_old=self._new_to_old,
                whitespace_flexible=whitespace_flexible,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            self._grammar_cache[key] = gh
            if len(self._grammar_cache) > 32:
                self._grammar_cache.popitem(last=False)
            return gh

    def pin_prefix_session(self, token_ids: Sequence[int], *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        if self.prefix_tree is None:
            return False
        return bool(self.prefix_tree.pin_session(token_ids, pinned=pinned))

    def release_prefix_session(self, session_id: str, *, evict: bool = False) -> int:
        """Mark completed single-session prefix leaves reclaimable without disturbing shared multi-session prefixes."""
        if self.prefix_tree is None:
            return 0
        return int(self.prefix_tree.release_session(session_id, evict=evict))

    def _ensure_session_drafter_state(self) -> OrderedDict[str, SessionSuffixTree]:
        sessions = getattr(self, "_session_drafters", None)
        if sessions is None:
            sessions = OrderedDict()
            self._session_drafters = sessions
        if not hasattr(self, "_session_drafter_max_bytes"):
            self._session_drafter_max_bytes = _MAX_SESSION_DRAFTER_BYTES
        if not hasattr(self, "_max_drafter_sessions"):
            self._max_drafter_sessions = 8
        if not hasattr(self, "_ephemeral_suffix_drafter"):
            self._ephemeral_suffix_drafter = None
        return sessions

    def _get_or_create_session_drafter_locked(self, session_id: str) -> SessionSuffixTree:
        """Internal helper (caller holds `_engine_lock()`): return or lazily allocate a session drafter."""
        sessions = self._ensure_session_drafter_state()
        sid = str(session_id)
        existing = sessions.get(sid)
        if existing is not None:
            sessions.move_to_end(sid)
            return existing
        max_sess = max(1, int(getattr(self, "_max_drafter_sessions", 8)))
        while len(sessions) >= max_sess:
            sessions.popitem(last=False)
        max_b = max(
            65_536,
            min(
                _MAX_SESSION_DRAFTER_BYTES,
                int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
            ),
        )
        drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
        sessions[sid] = drafter
        return drafter

    def get_or_create_session_drafter(self, session_id: str) -> SessionSuffixTree:
        """Return (or lazily allocate) a bounded-LRU `SessionSuffixTree` (`<=4 MiB`) for `session_id`."""
        with self._engine_lock():
            self._check_no_active_stream("get_or_create_session_drafter")
            return self._get_or_create_session_drafter_locked(session_id)

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Clear one `session_id` or all cached `SessionSuffixTree` buffers (and ephemeral buffer)."""
        with self._engine_lock():
            self._check_no_active_stream("clear_session_drafters")
            sessions = getattr(self, "_session_drafters", None)
            if session_id is not None:
                if sessions is None:
                    return 0
                return 1 if sessions.pop(str(session_id), None) is not None else 0
            freed = len(sessions) if sessions is not None else 0
            if sessions is not None:
                sessions.clear()
            self._ephemeral_suffix_drafter = None
            return freed

    def reset_session_drafters(self, session_id: str | None = None) -> int:
        """Alias for `clear_session_drafters` resetting cached per-session suffix drafters."""
        return self.clear_session_drafters(session_id=session_id)

    def _resolve_session_suffix_drafter(
        self,
        *,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree, bool]:
        with self._engine_lock():
            if session_drafter is not None:
                return session_drafter, True
            if session_id is not None:
                return self._get_or_create_session_drafter_locked(session_id), True
            self._ensure_session_drafter_state()
            if self._ephemeral_suffix_drafter is None:
                max_b = max(
                    65_536,
                    min(
                        _MAX_SESSION_DRAFTER_BYTES,
                        int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
                    ),
                )
                self._ephemeral_suffix_drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
            else:
                self._ephemeral_suffix_drafter.reset_session()
            return self._ephemeral_suffix_drafter, False

    def _resolve_cascade_drafter(
        self,
        *,
        suffix_cascade: bool | str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree | None, bool]:
        """Resolve `SessionSuffixTree` for Suffix->MTP cascade honoring engine/request opt-in precedence."""
        req_policy = _normalize_suffix_cascade(suffix_cascade)
        if req_policy is False:
            return None, False
        with self._engine_lock():
            if req_policy is True:
                eff_enabled = True
            else:
                eng_policy = getattr(self, "_suffix_cascade_policy", None)
                if eng_policy is False:
                    eff_enabled = False
                elif eng_policy is True or session_drafter is not None or session_id is not None:
                    eff_enabled = True
                else:
                    eff_enabled = bool(_DEFAULT_AUTO_SUFFIX_CASCADE)
            if not eff_enabled:
                return None, False
            return self._resolve_session_suffix_drafter(
                session_drafter=session_drafter,
                session_id=session_id,
            )

    def _restore_from_tree_and_advance_chunks(
        self,
        token_ids: Sequence[int],
        *,
        kv_alloc: int,
        use_kvi8: bool | str,
        limit: int,
        sightings: int = 1,
        prefix_profile: str = "auto",
        request_stats: dict[str, Any] | None = None,
    ) -> tuple[list[DeltaSlotCache | GrowingKVCache], int]:
        """Restore longest cached `PrefixTree` branch and atomically publish newly crossed `256`-tok chunks."""
        ptree = self.prefix_tree
        ct = ptree.chunk_tokens if ptree is not None else 0
        sketch_kw = self._kv_sketch_kwargs(1)
        if ptree is None or ct <= 0 or limit < ct:
            return self.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw), 0

        ids_list = [int(t) for t in token_ids]
        ds = ptree.disk_store
        match = (
            ptree.match(ids_list, limit=limit, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
            if ds is not None
            else ptree.match(ids_list, limit=limit, needs_snapshot=True)
        )
        n_full_chunks = limit // ct
        if not match.is_empty and match.snapshot is not None:
            ptree.record(match, restored=True)
            cache = self.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw)
            gdn_idx = 0
            kv_idx = 0
            for entry in cache:
                if isinstance(entry, DeltaSlotCache):
                    snap_item = match.snapshot[gdn_idx]
                    conv = snap_item[0]
                    entry.conv_state = conv
                    if len(snap_item) == 4:
                        _, codes, scales, ef = snap_item
                        entry.rec_state = (
                            dequantize_gdn_state_ef4(codes, scales, ef, dtype=mx.float32)
                            if codes is not None
                            else None
                        )
                    elif len(snap_item) == 3:
                        _, codes, scales = snap_item
                        entry.rec_state = (
                            dequantize_gdn_state_block32(codes, scales, out_dtype=mx.float32)
                            if codes is not None
                            else None
                        )
                    else:
                        _, rec_raw = snap_item
                        entry.rec_state = (
                            rec_raw if (rec_raw is None or rec_raw.dtype == mx.float32) else rec_raw.astype(mx.float32)
                        )
                    gdn_idx += 1
                elif isinstance(entry, GrowingKVCache):
                    entry.append_chunk_payloads([ch[kv_idx] for ch in match.chunks])
                    kv_idx += 1
            start_pos = match.reused_tokens
            if request_stats is not None:
                request_stats["cache_read_input_tokens"] = int(start_pos)
            parent_key: str | None = match.keys[-1]
            depth = len(match.keys)
            should_write = bool(ptree.should_write_snapshots()) and n_full_chunks > depth
        else:
            cache = self.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw)
            start_pos = 0
            parent_key = None
            depth = 0
            if n_full_chunks > 0:
                admit_fn = getattr(ptree, "admit_prefix", None)
                should_write = (
                    bool(admit_fn(ids_list, profile=prefix_profile, sightings=sightings))
                    if callable(admit_fn)
                    else bool(ptree.should_write_snapshots())
                )
            else:
                should_write = False
            ptree.record(
                match,
                restored=False,
                count_for_circuit_breaker=(
                    should_write
                    or ptree.circuit_breaker_open
                    or getattr(ptree, "admission_min_hits", 1) <= 1
                ),
            )

        # Publish each newly crossed chunk atomically with strided GDN snapshots (roll back if budget exceeded).
        if should_write and n_full_chunks > depth:
            total_tok = n_full_chunks * ct
            disk_snap_depths: set[int] = set()
            if total_tok <= 1024:
                ram_snap_depths = set(range(depth + 1, n_full_chunks + 1))
            else:
                is_quant = bool(use_kvi8) and str(use_kvi8).strip().lower() not in ("false", "bf16", "0", "none")
                snap_stride = 16 if is_quant else 8
                snap_pos = snapshot_boundaries(
                    depth * ct,
                    total_tok,
                    chunk_tokens=ct,
                    snapshot_stride=snap_stride,
                    include_deepest=True,
                )
                ram_snap_depths = {p // ct for p in snap_pos}
                if (
                    ds is not None
                    and self.prefix_disk_snapshot_stride > 0
                    and ds.is_admitted(
                        first_chunk_key=chain_key(ROOT_KEY, ids_list[:ct]),
                        total_tokens=total_tok,
                    )
                ):
                    # HiState (arXiv:2610.41508): demote fine-grained stride=2 (512-tok) GDN checkpoints
                    # straight to SSD while keeping RAM snapshots sparse (deepest-only) so KV chunks stay hot in RAM.
                    d_pos = snapshot_boundaries(
                        depth * ct,
                        total_tok,
                        chunk_tokens=ct,
                        snapshot_stride=self.prefix_disk_snapshot_stride,
                        include_deepest=True,
                    )
                    ram_snap_depths = {n_full_chunks}
                    disk_snap_depths = {p // ct for p in d_pos} - ram_snap_depths

            def _capture_gdn_snapshot(*, exact_fp32: bool) -> tuple[tuple[Any, ...], ...]:
                gdn_snap: list[tuple[Any, ...]] = []
                gdn_to_eval: list[mx.array] = []
                for layer_idx, entry in enumerate(cache):
                    if isinstance(entry, DeltaSlotCache):
                        cv = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
                        if cv is not None:
                            gdn_to_eval.append(cv)
                        rec = entry.rec_state
                        if rec is None:
                            gdn_snap.append((cv, None))
                        elif exact_fp32 or layer_idx == 0 or int(rec.shape[-1]) < 32 or (int(rec.shape[-1]) % 32) != 0:
                            # Keep model layer 0 (and non-multiple-of-32 Dk or exact SSD snapshots) FP32 (`fs-qwk2`, `fs-h2bc`).
                            rec_f32 = mx.contiguous(rec if rec.dtype == mx.float32 else rec.astype(mx.float32))
                            gdn_to_eval.append(rec_f32)
                            gdn_snap.append((cv, rec_f32))
                        else:
                            q_c, s_c, ef_c = quantize_gdn_state_ef4(rec)
                            gdn_to_eval.extend((q_c, s_c, ef_c))
                            gdn_snap.append((cv, q_c, s_c, ef_c))
                if gdn_to_eval:
                    mx.eval(*gdn_to_eval)  # guard: allow-eval
                return tuple(gdn_snap)

            use_fp32_disk = self.prefix_disk_snapshot_precision == "fp32"
            uncommitted_keys: list[str] = []
            for d in range(depth + 1, n_full_chunks + 1):
                c_start = (d - 1) * ct
                c_end = d * ct
                c_toks = ids_list[c_start:c_end]
                _ = self.model.forward_hidden(mx.array([c_toks], dtype=mx.int32), cache)
                kv_payload: list[tuple[Any, ...]] = []
                for entry in cache:
                    if isinstance(entry, GrowingKVCache) and entry.offset >= c_end:
                        kv_payload.append(entry.extract_chunk_payload(c_start, c_end))
                new_key = ptree.insert(parent=parent_key, tokens=c_toks, depth=d, chunk=tuple(kv_payload))
                if new_key is None:
                    if uncommitted_keys:
                        ptree.rollback_keys(uncommitted_keys)
                    start_pos = c_end
                    break
                uncommitted_keys.append(new_key)
                if d in disk_snap_depths:
                    gdn_snap_t = _capture_gdn_snapshot(exact_fp32=use_fp32_disk)
                    if ptree.demote_snapshot_to_disk(new_key, snapshot=gdn_snap_t, session_tokens=total_tok):
                        uncommitted_keys.clear()
                elif d in ram_snap_depths:
                    gdn_snap_t = _capture_gdn_snapshot(exact_fp32=False)
                    if not ptree.attach_snapshot(new_key, gdn_snap_t, rollback_keys_on_fail=uncommitted_keys):
                        start_pos = c_end
                        break
                    uncommitted_keys.clear()
                parent_key = new_key
                start_pos = c_end

        return cache, start_pos

    def _resolve_prefill_chunk_size(
        self,
        total_tokens: int,
        *,
        uma_headroom_bytes: int | None = None,
    ) -> int:
        """Select adaptive `B=1` prefill chunk width (`1024` Apple9/low-RAM/MoE/tight-UMA, `2048` high-RAM Apple10 dense).

        Empirically on Apple9 (unfused `D=256` SDPA + 24 MiB SLC), `1024` beats `2048` on both
        prefill latency (`+9.2%` at 34K) and peak RAM (`-1.0 GB`), whereas high-RAM Apple10 uses
        fused `D=256` SDPA (`O(1)` score RAM) and benefits from `2048`. Only used outside
        `PrefixTree` `should_write=True` chunk publication (`fs-3u0l`); callers publishing
        `PrefixTree` chunks keep exact `ptree.chunk_tokens` (`256`) boundaries.
        """
        env_raw = os.environ.get("FAST_SILICON_QWEN3_PREFILL_CHUNK", "").strip()
        if env_raw:
            try:
                env_val = int(env_raw)
                if env_val > 0:
                    return env_val
            except ValueError:
                pass
        _ = total_tokens
        cfg = getattr(self.model, "cfg", None)
        is_moe = bool(getattr(cfg, "is_moe", False))
        hidden_size = int(getattr(cfg, "hidden_size", 2560) or 2560)
        is_apple10 = bool(getattr(self, "_is_apple10", False))
        if (
            not is_apple10
            or bool(getattr(self, "_is_low_ram", False))
            or is_moe
            or hidden_size >= 4096
        ):
            return _DEFAULT_PREFILL_CHUNK_LOW_RAM
        if (
            uma_headroom_bytes is not None
            and int(uma_headroom_bytes) < _DEFAULT_PREFILL_CHUNK_TIGHT_UMA_BYTES
        ):
            return _DEFAULT_PREFILL_CHUNK_LOW_RAM
        return _DEFAULT_PREFILL_CHUNK_HIGH_RAM

    def _estimate_deferred_kv_bytes(
        self,
        n_quant_layers: int,
        total_tokens: int,
        *,
        batch_size: int = 1,
    ) -> int:
        if n_quant_layers <= 0 or total_tokens <= 0:
            return 0
        cfg = getattr(self.model, "cfg", None)
        h_kv = int(getattr(cfg, "num_key_value_heads", 4) or 4)
        d_head = int(getattr(cfg, "head_dim", 256) or 256)
        return int(n_quant_layers) * max(1, int(batch_size)) * int(total_tokens) * 2 * h_kv * d_head * 2

    def _prefill_tail_chunked(
        self,
        cache: list[DeltaSlotCache | GrowingKVCache],
        run_ids: Sequence[int],
        *,
        chunk_size: int | None = None,
        keep_tail_hidden: int = 129,
        defer_seal: bool | None = None,
        seal_after: bool = True,
        uma_headroom_bytes: int | None = None,
    ) -> mx.array:
        """Prefill `run_ids` with adaptive `1024/2048` chunking and UMA-gated BF16 defer-seal (`fs-3u0l`).

        Preserves exact 256-tok `PrefixTree` alignment strictly inside `_restore_from_tree_and_advance_chunks`
        when `should_write=True`; all cold and warm-tail prefills routed here use `1024`/`2048` chunks
        and defer `q4_quarot`/`q8` quantization to a single layer-by-layer seal pass at prefill end
        whenever `uma_headroom >= 2.5x bf16_kv_bytes` (skipping caches with `kv_sketch_k` enabled so
        sparse sketch decode never reads unsealed quantized buffers).

        Throwaway-cache contract (`seal_after=False`): intended strictly for single-pass scoring callers
        such as `first_token_logits()` that discard `cache` immediately after reading `out_h`; deferred
        BF16 staging buffers are dropped via `discard_deferred_prefill()` once `out_h` is evaluated,
        leaving deferred layers at their pre-call offset rather than committing quantized KV.
        """
        ids = [int(t) for t in run_ids]
        qcaches: list[QuantizedKVCache] = [
            entry._qcache
            for entry in cache
            if isinstance(entry, GrowingKVCache)
            and entry._qcache is not None
            and not getattr(entry, "kv_sketch_k", None)
            and getattr(entry, "_sketch", None) is None
        ]

        eff_headroom = uma_headroom_bytes
        if eff_headroom is None and (len(ids) > _DEFAULT_PREFILL_CHUNK_LOW_RAM or bool(qcaches)):
            eff_headroom = estimate_uma_headroom_bytes()

        eff_chunk = (
            max(1, int(chunk_size))
            if chunk_size is not None
            else self._resolve_prefill_chunk_size(len(ids), uma_headroom_bytes=eff_headroom)
        )

        prev_offset = max((int(qc.offset) for qc in qcaches), default=0)
        total_tokens = prev_offset + len(ids)
        bf16_kv_bytes = self._estimate_deferred_kv_bytes(len(qcaches), total_tokens, batch_size=1)
        use_defer_seal = False
        if qcaches and defer_seal is not False:
            max_fused = max(int(qc.max_fused_q_len) for qc in qcaches)
            worthwhile = (prev_offset == 0 and len(ids) > max_fused) or (len(ids) > eff_chunk)
            if worthwhile:
                if defer_seal is True:
                    use_defer_seal = True
                else:
                    use_defer_seal = should_defer_seal_bf16_kv(
                        bf16_kv_bytes,
                        uma_headroom_bytes=eff_headroom,
                    )

        started_defer: list[QuantizedKVCache] = []
        if use_defer_seal:
            for qc in qcaches:
                if not qc.defer_seal_active and qc.begin_deferred_prefill(expected_total_tokens=total_tokens):
                    started_defer.append(qc)

        def _maybe_clear_defer_cache() -> None:
            if (
                bf16_kv_bytes >= _DEFER_SEAL_CLEAR_CACHE_MIN_BYTES
                and callable(getattr(mx, "clear_cache", None))
            ):
                mx.clear_cache()

        try:
            if len(ids) <= eff_chunk:
                h = self.model.forward_hidden(mx.array([ids], dtype=mx.int32), cache)
                out_h = h[:, -keep_tail_hidden:, :] if int(h.shape[1]) > keep_tail_hidden else h
                if started_defer:
                    mx.eval(out_h)  # guard: allow-eval
            else:
                eff_keep = max(1, int(keep_tail_hidden))
                keep_start = max(0, len(ids) - eff_keep)
                tail_parts: list[mx.array] = []
                for c0 in range(0, len(ids), eff_chunk):
                    c1 = min(len(ids), c0 + eff_chunk)
                    chunk_ids = ids[c0:c1]
                    ch_h = self.model.forward_hidden(mx.array([chunk_ids], dtype=mx.int32), cache)
                    mx.eval(ch_h)  # guard: allow-eval
                    if c1 > keep_start:
                        local_s = max(0, keep_start - c0)
                        tail_parts.append(mx.contiguous(ch_h[:, local_s:, :]))
                    del ch_h
                if not tail_parts:
                    raise RuntimeError("Empty tail_parts after chunked prefill")
                out_h = tail_parts[0] if len(tail_parts) == 1 else mx.concatenate(tail_parts, axis=1)
                if started_defer or len(tail_parts) > 1:
                    mx.eval(out_h)  # guard: allow-eval
        except BaseException:
            for qc in started_defer:
                qc.discard_deferred_prefill()
            if started_defer:
                _maybe_clear_defer_cache()
            raise

        if started_defer:
            if seal_after:
                try:
                    for qc in started_defer:
                        qc.seal_deferred_prefill(eval_on_seal=True)
                except BaseException:
                    for qc in started_defer:
                        qc.discard_deferred_prefill()
                    _maybe_clear_defer_cache()
                    raise
            else:
                for qc in started_defer:
                    qc.discard_deferred_prefill()
            _maybe_clear_defer_cache()

        return out_h

    def _lookup_or_build_prefix(self, prefix_ids: Sequence[int], *, sightings: int = 1) -> HybridPrefixSnapshot:
        key = tuple(int(t) for t in prefix_ids)
        if key in self._prefix_cache:
            self._prefix_cache.move_to_end(key)
            return self._prefix_cache[key]
        use_kvi8 = self._resolve_kv_i8(1, max(256, len(key) + 64))
        c1, start_pos = self._restore_from_tree_and_advance_chunks(
            key,
            kv_alloc=max(256, len(key) + 64),
            use_kvi8=use_kvi8,
            limit=max(0, len(key) - 1),
            sightings=sightings,
        )
        tail = list(key[start_pos:])
        if tail:
            h = self._prefill_tail_chunked(c1, tail, keep_tail_hidden=1)
            mx.eval(h)
        # Never INT8-compress the single O(1) shared-prefix GDN snapshot (`fs-qwk2`):
        # compressing it injects INT8 drift into all B files for negligible RAM savings.
        snap = snapshot_hybrid_cache(key, c1, compress_gdn_int8=False)
        if self.max_prefix_cache_entries > 0:
            self._prefix_cache[key] = snap
            while len(self._prefix_cache) > self.max_prefix_cache_entries:
                self._prefix_cache.popitem(last=False)
        return snap

    def _loop_decode_fn(self) -> Callable[[Sequence[int]], str] | None:
        return _make_loop_decode_fn(getattr(self, "tokenizer", None))

    def _select_next_token_with_meta(
        self,
        logits_1d: np.ndarray,
        *,
        full_hidden_1d: mx.array | None,
        matcher: Any | None,
        gram: GrammarHelper | None,
        recent_tokens: Sequence[int],
        temperature: float,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        repeat_penalty: bool,
        collect_telemetry: bool,
    ) -> tuple[int, dict[str, float] | None, bool]:
        work = logits_1d[: len(self._new_to_old)] if (self.model.vocab_remap is None and len(logits_1d) > len(self._new_to_old)) else logits_1d
        argmax_idx = safe_argmax_1d(work)
        if repeat_penalty:
            min_hits = 5 if matcher is not None else 4
            pen = compute_loop_breaker_penalties(
                recent_tokens,
                window=96,
                min_prior_hits=min_hits,
                base_penalty=8.0,
                stop_token_ids=self.tokenizer.stop_token_ids,
                decode_fn=self._loop_decode_fn(),
            )
            if pen:
                old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
                work, argmax_idx = apply_loop_breaker_penalties_1d(work, pen, old_to_new)

        was_masked = False
        if matcher is not None and gram is not None:
            def _lazy_full() -> np.ndarray:
                assert full_hidden_1d is not None
                fl = self.model.project_logits(full_hidden_1d[None, None, :], full_vocab=True)
                mx.eval(fl)
                return np.asarray(fl[0, 0].astype(mx.float32))

            def _lazy_full_candidates(valid_ids: np.ndarray) -> np.ndarray | None:
                assert full_hidden_1d is not None
                cfg_v = getattr(getattr(self.model, "cfg", None), "vocab_size", None)
                if cfg_v is not None:
                    max_v = int(cfg_v)
                elif self.model.vocab_remap is not None:
                    max_v = int(self.model.vocab_remap.full_vocab_size)
                else:
                    max_v = int(len(self._new_to_old))
                if len(valid_ids) == 0 or int(np.max(valid_ids)) >= max_v:
                    return None
                fl = self.model.project_candidate_logits_fp32(
                    full_hidden_1d[None, None, :],
                    mx.array(valid_ids, dtype=mx.int32),
                    full_vocab=True,
                )
                mx.eval(fl)
                return np.asarray(fl[0, 0].astype(mx.float32))

            can_fallback = bool(self.model.has_full_vocab_fallback and full_hidden_1d is not None)
            can_cand_fallback = bool(
                can_fallback and callable(getattr(self.model, "project_candidate_logits_fp32", None))
            )
            tok_id, was_masked = gram.pick_valid_token(
                matcher,
                work,
                argmax_idx,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=can_fallback,
                full_logits_1d=_lazy_full if can_fallback else None,
                full_candidate_logits_fn=_lazy_full_candidates if can_cand_fallback else None,
            )
        else:
            tok_id = sample_unconstrained(
                work,
                self._new_to_old,
                argmax_idx,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
            )

        tel: dict[str, float] | None = None
        if collect_telemetry:
            old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
            c_idx = int(old_to_new[tok_id]) if old_to_new is not None else int(tok_id)
            tel = _compute_step_telemetry(
                work,
                c_idx if 0 <= c_idx < len(work) else -1,
                was_masked=bool(was_masked),
            )
        return int(tok_id), tel, bool(was_masked)

    def _select_next_token(
        self,
        logits_1d: np.ndarray,
        *,
        full_hidden_1d: mx.array | None,
        matcher: Any | None,
        gram: GrammarHelper | None,
        recent_tokens: Sequence[int],
        temperature: float,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        repeat_penalty: bool,
        collect_telemetry: bool,
    ) -> tuple[int, dict[str, float] | None]:
        tok_id, tel, _ = self._select_next_token_with_meta(
            logits_1d,
            full_hidden_1d=full_hidden_1d,
            matcher=matcher,
            gram=gram,
            recent_tokens=recent_tokens,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            repeat_penalty=repeat_penalty,
            collect_telemetry=collect_telemetry,
        )
        return tok_id, tel

    def _project_logits_for_rows(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
    ) -> mx.array:
        """Project active rows through `lm_head` and slice to `len(_new_to_old)` lazily on GPU."""
        if len(need_rows) == row_count:
            sl_raw = self.model.project_logits(h_2d[:, None, :])[:, 0, :]
        else:
            idx_mx = mx.array(need_rows, dtype=mx.int32)
            sub_h = mx.take(h_2d, idx_mx, axis=0)[:, None, :]
            sl_raw = self.model.project_logits(sub_h)[:, 0, :]

        v_limit = len(self._new_to_old)
        return (
            sl_raw[:, :v_limit]
            if (self.model.vocab_remap is None and int(sl_raw.shape[-1]) > v_limit)
            else sl_raw
        )

    def _project_needed_rows(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        eager_fp32: bool = False,
    ) -> tuple[mx.array | None, dict[int, int], dict[int, np.ndarray]]:
        """Project active rows; evaluate `[M]` GPU argmax only when `eager_fp32=False`."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        if eager_fp32:
            sl_f32 = sl_eff.astype(mx.float32)
            mx.eval(h_2d, sl_f32)  # guard: allow-eval
            arr = np.asarray(sl_f32)
            return None, {}, {r: arr[pos] for pos, r in enumerate(need_rows)}

        am_mx = _safe_argmax_with_nan_guard(sl_eff)
        mx.eval(h_2d, am_mx)  # guard: allow-eval
        am_list = [int(x) for x in am_mx.tolist()]
        return sl_eff, {r: am_list[pos] for pos, r in enumerate(need_rows)}, {}

    def _project_needed_rows_conf(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
    ) -> tuple[mx.array | None, dict[int, int], dict[int, tuple[float, float, float]]]:
        """Project active rows and evaluate compact `[M]` argmax + `[M, 3]` `(top1, top2, lse)` on GPU."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        am_mx, stats_mx = _safe_argmax_conf_with_nan_guard(sl_eff)
        mx.eval(h_2d, am_mx, stats_mx)  # guard: allow-eval
        am_list = [int(x) for x in am_mx.tolist()]
        st_rows = stats_mx.tolist()
        greedy_map = {r: am_list[pos] for pos, r in enumerate(need_rows)}
        stats_map = {
            r: (float(st_rows[pos][0]), float(st_rows[pos][1]), float(st_rows[pos][2]))
            for pos, r in enumerate(need_rows)
        }
        return sl_eff, greedy_map, stats_map

    def _project_needed_rows_topk(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        temperature: float,
        top_k: int = 128,
    ) -> tuple[mx.array | None, dict[int, tuple[np.ndarray, np.ndarray, float]] | None]:
        """Project active rows and gather compact `[M, top_k]` + `logsumexp` stats on GPU."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        gathered = gather_topk_stats_mlx(
            sl_eff,
            temperature=float(temperature),
            top_k=int(top_k),
            sync_arrays=(h_2d,),
        )
        if gathered is None:
            return sl_eff, None
        ti_arr, tv_arr, lse_arr = gathered
        topk_map = {
            r: (ti_arr[pos], tv_arr[pos], float(lse_arr[pos]))
            for pos, r in enumerate(need_rows)
        }
        return sl_eff, topk_map

    @staticmethod
    def _try_sample_topk_row(
        top_idx: np.ndarray,
        top_vals: np.ndarray,
        lse: float,
        new_to_old: np.ndarray,
        *,
        temperature: float,
        top_p: float,
        rng: np.random.Generator | None,
    ) -> int | None:
        """Delegate exact top-K nucleus/categorical sampling to shared `try_sample_topk_row`."""
        return try_sample_topk_row(
            top_idx,
            top_vals,
            lse,
            new_to_old,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )

    def _select_tokens_from_hidden(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        matchers: Sequence[Any | None],
        grammars: Sequence[GrammarHelper | None],
        recent_tokens_by_row: Sequence[Sequence[int]],
        rngs: Sequence[np.random.Generator | None],
        temperature: float,
        top_p: float,
        repeat_penalty: bool,
        collect_telemetry: bool,
    ) -> tuple[dict[int, int], dict[int, dict[str, float] | None], int]:
        """Select next tokens via lazy GPU argmax or exact GPU top-K sampling, copying FP32 logits only for constrained or fallback rows."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return {}, {}, 0

        constrained_pos_rows = [(pos, r) for pos, r in enumerate(need_rows) if matchers[r] is not None]
        unconstrained_pos_rows = [(pos, r) for pos, r in enumerate(need_rows) if matchers[r] is None]
        use_gpu_topk = bool(
            float(temperature) > 0.0
            and not collect_telemetry
            and len(unconstrained_pos_rows) > 0
        )
        mixed_grammar_topk = bool(use_gpu_topk and len(constrained_pos_rows) > 0)
        use_gpu_conf = bool(float(temperature) == 0.0 and collect_telemetry)
        eager_fp32 = bool(float(temperature) > 0.0 and not use_gpu_topk)
        sl_eff: mx.array | None = None
        greedy_map: dict[int, int] = {}
        stats_map: dict[int, tuple[float, float, float]] = {}
        logits_map: dict[int, np.ndarray] = {}
        topk_map: dict[int, tuple[np.ndarray, np.ndarray, float]] | None = None
        if mixed_grammar_topk:
            # Slice grammar FP32 host copies strictly to active constrained rows (`fs-1tuc`),
            # keeping unconstrained rows on compact GPU top-K stats in a single coalesced eval.
            sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
            c_pos_mx = mx.array([pos for pos, _ in constrained_pos_rows], dtype=mx.int32)
            u_pos_mx = mx.array([pos for pos, _ in unconstrained_pos_rows], dtype=mx.int32)
            c_f32 = mx.take(sl_eff, c_pos_mx, axis=0).astype(mx.float32)
            u_sl = mx.take(sl_eff, u_pos_mx, axis=0)
            gathered = gather_topk_stats_mlx(
                u_sl,
                temperature=float(temperature),
                top_k=128,
                sync_arrays=(h_2d, c_f32),
            )
            if gathered is not None:
                c_arr = np.asarray(c_f32)
                for idx_c, (_, r) in enumerate(constrained_pos_rows):
                    logits_map[r] = c_arr[idx_c]
                ti_arr, tv_arr, lse_arr = gathered
                topk_map = {
                    r: (ti_arr[idx_u], tv_arr[idx_u], float(lse_arr[idx_u]))
                    for idx_u, (_, r) in enumerate(unconstrained_pos_rows)
                }
            else:
                u_f32 = u_sl.astype(mx.float32)
                mx.eval(h_2d, c_f32, u_f32)  # guard: allow-eval
                c_arr = np.asarray(c_f32)
                u_arr = np.asarray(u_f32)
                for idx_c, (_, r) in enumerate(constrained_pos_rows):
                    logits_map[r] = c_arr[idx_c]
                for idx_u, (_, r) in enumerate(unconstrained_pos_rows):
                    logits_map[r] = u_arr[idx_u]
                use_gpu_topk = False
                eager_fp32 = True
                del sl_eff
                sl_eff = None
        elif use_gpu_topk:
            sl_eff, topk_map = self._project_needed_rows_topk(
                h_2d,
                need_rows,
                row_count,
                temperature=float(temperature),
            )
            if topk_map is None and sl_eff is not None:
                sl_f32 = sl_eff.astype(mx.float32)
                mx.eval(sl_f32)  # guard: allow-eval
                arr = np.asarray(sl_f32)
                logits_map = {r: arr[pos] for pos, r in enumerate(need_rows)}
                use_gpu_topk = False
                eager_fp32 = True
                del sl_eff
                sl_eff = None
        elif use_gpu_conf:
            sl_eff, greedy_map, stats_map = self._project_needed_rows_conf(
                h_2d,
                need_rows,
                row_count,
            )
        else:
            sl_eff, greedy_map, logits_map = self._project_needed_rows(
                h_2d,
                need_rows,
                row_count,
                eager_fp32=eager_fp32,
            )

        picked_tid: dict[int, int] = {}
        picked_tel: dict[int, dict[str, float] | None] = {}
        mask_fallbacks = 0
        loop_decode_fn = self._loop_decode_fn() if repeat_penalty else None

        if use_gpu_topk:
            assert topk_map is not None
            fb_rows_k: list[tuple[int, int]] = []
            for pos, r in unconstrained_pos_rows:
                has_pen = False
                if repeat_penalty:
                    pen = compute_loop_breaker_penalties(
                        recent_tokens_by_row[r],
                        window=96,
                        min_prior_hits=4,
                        base_penalty=8.0,
                        stop_token_ids=self.tokenizer.stop_token_ids,
                        decode_fn=loop_decode_fn,
                    )
                    has_pen = bool(pen)
                if not has_pen:
                    ti, tv, lse = topk_map[r]
                    sampled = self._try_sample_topk_row(
                        ti,
                        tv,
                        lse,
                        self._new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rngs[r],
                    )
                    if sampled is not None and sampled >= 0:
                        picked_tid[r] = sampled
                        picked_tel[r] = None
                        continue
                fb_rows_k.append((pos, r))

            if fb_rows_k:
                assert sl_eff is not None
                fb_pos_mx = mx.array([pos for pos, _ in fb_rows_k], dtype=mx.int32)
                fb_f32 = mx.take(sl_eff, fb_pos_mx, axis=0).astype(mx.float32)
                mx.eval(fb_f32)  # guard: allow-eval
                fb_arr = np.asarray(fb_f32)
                for k_idx, (_, r) in enumerate(fb_rows_k):
                    logits_map[r] = fb_arr[k_idx]
            del sl_eff
        elif not eager_fp32:
            n_vocab = len(self._new_to_old)
            fb_rows: list[tuple[int, int]] = []
            for pos, r in enumerate(need_rows):
                argmax_idx = greedy_map[r]
                m = matchers[r]
                if 0 <= argmax_idx < n_vocab:
                    cand_tid = int(self._new_to_old[argmax_idx])
                    is_penalized = False
                    if repeat_penalty:
                        min_hits = 5 if m is not None else 4
                        pen = compute_loop_breaker_penalties(
                            recent_tokens_by_row[r],
                            window=96,
                            min_prior_hits=min_hits,
                            base_penalty=8.0,
                            stop_token_ids=self.tokenizer.stop_token_ids,
                            decode_fn=loop_decode_fn,
                        )
                        is_penalized = bool(pen and cand_tid in pen)
                    if not is_penalized and (m is None or bool(m.validate_tokens([cand_tid]))):
                        picked_tid[r] = cand_tid
                        if use_gpu_conf:
                            t1, t2, lse_v = stats_map[r]
                            picked_tel[r] = _gpu_stats_to_step_telemetry(
                                t1,
                                t2,
                                lse_v,
                                was_masked=False,
                            )
                        else:
                            picked_tel[r] = None
                        continue
                fb_rows.append((pos, r))

            if fb_rows:
                assert sl_eff is not None
                fb_pos_mx = mx.array([pos for pos, _ in fb_rows], dtype=mx.int32)
                fb_f32 = mx.take(sl_eff, fb_pos_mx, axis=0).astype(mx.float32)
                mx.eval(fb_f32)  # guard: allow-eval
                fb_arr = np.asarray(fb_f32)
                for k_idx, (_, r) in enumerate(fb_rows):
                    logits_map[r] = fb_arr[k_idx]
            del sl_eff

        for r in need_rows:
            if r in picked_tid:
                continue
            tid, tel, was_masked = self._select_next_token_with_meta(
                logits_map[r],
                full_hidden_1d=h_2d[r],
                matcher=matchers[r],
                gram=grammars[r],
                recent_tokens=recent_tokens_by_row[r],
                temperature=temperature,
                top_p=top_p,
                rng=rngs[r],
                repeat_penalty=repeat_penalty,
                collect_telemetry=collect_telemetry,
            )
            picked_tid[r] = tid
            picked_tel[r] = tel
            if was_masked:
                mask_fallbacks += 1

        return picked_tid, picked_tel, mask_fallbacks

    def _finalize_item(
        self,
        *,
        prompt_tokens: int,
        answer_ids: list[int],
        reasoning_text: str | None,
        hit_max_tokens: bool,
        schema_obj: dict[str, Any] | None,
        telemetry: list[dict[str, float]] | None,
    ) -> GenerationItem:
        clean_ids = [t for t in answer_ids if t not in self.tokenizer.stop_token_ids]
        text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)
        parsed: Any | None = None
        valid_json = False
        valid_schema = False
        if schema_obj is not None:
            try:
                parsed = json.loads(text)
                valid_json = True
                validate_json_against_schema(parsed, schema_obj)
                valid_schema = True
            except Exception:
                pass
        else:
            stripped = text.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                    valid_json = True
                    valid_schema = True
                except Exception:
                    pass

        # Preserve `finish_reason="length"` whenever `max_tokens` was exhausted, even under active grammars!
        finish_reason = "length" if hit_max_tokens else "stop"
        return GenerationItem(
            text=text,
            parsed=parsed,
            token_ids=clean_ids,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=len(clean_ids) + (len(self.tokenizer.encode(reasoning_text)) if reasoning_text else 0),
            valid_json=valid_json,
            valid_schema=valid_schema,
            finish_reason=finish_reason,
            reasoning=reasoning_text,
            telemetry=telemetry,
        )

    def _prefill_single_with_caches(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        max_tokens: int,
        extra_tail_ids: Sequence[int] = (),
        prefix_profile: str = "auto",
        request_stats: dict[str, Any] | None = None,
    ) -> tuple[list[DeltaSlotCache | GrowingKVCache], mx.array, list[int]]:
        """Prefill `B=1` using `prefix_snap` (`>=32` LCP), `PrefixTree` (`256`-tok chunks), or cold chunked publish."""
        ext = [int(t) for t in extra_tail_ids]
        kv_alloc = max(256, len(prompt_ids) + len(ext) + max_tokens + 64)
        use_kvi8 = self._resolve_kv_i8(1, kv_alloc)

        if prefix_snap is not None:
            sketch_kw = self._kv_sketch_kwargs(1)
            if sketch_kw:
                sketch_kw["kv_sketch_profile"] = self.model._kv_sketch_rope_profile()
            cache = restore_hybrid_cache(
                prefix_snap, batch_size=1, kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw
            )
            run_ids = list(suffix_ids) + ext
            hidden = self._prefill_tail_chunked(cache, run_ids)
            return cache, hidden, run_ids

        cache, start_pos = self._restore_from_tree_and_advance_chunks(
            prompt_ids,
            kv_alloc=kv_alloc,
            use_kvi8=use_kvi8,
            limit=max(0, len(prompt_ids) - 1),
            prefix_profile=prefix_profile,
            request_stats=request_stats,
        )
        tail_ids = list(prompt_ids[start_pos:]) + ext
        hidden = self._prefill_tail_chunked(cache, tail_ids)
        return cache, hidden, tail_ids

    def _iter_decode_single(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        gram: GrammarHelper | None,
        schema_obj: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int | None = None,
        thinking_budget: int,
        bound_answer_to_total: bool = False,
        speculative: bool | None,
        collect_telemetry: bool,
        inputs_embeds: mx.array | None = None,
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        fallback_counter: list[int] | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        allow_session_suffix: bool = True,
        prefix_profile: str = "auto",
        spec_stats: dict[str, Any] | None = None,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
    ) -> Iterator[tuple[list[int], GenerationItem | None]]:
        """Stream verified token batches and final `GenerationItem` for `B == 1` decode (+ Suffix->MTP cascade)."""
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if eff_max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
        req_cascade_policy = _normalize_suffix_cascade(suffix_cascade)
        is_moe = bool(
            getattr(self.model.cfg, "is_moe", False)
            or int(getattr(self.model.cfg, "num_experts", 0) or 0) > 1
        )
        hard_suffix_k = MOE_SUFFIX_MAX_DRAFT_K if is_moe else DENSE_SUFFIX_MAX_DRAFT_K
        if suffix_max_draft_k is not None:
            eff_user_max_k: int | None = _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
            if not (1 <= eff_user_max_k <= hard_suffix_k):
                raise ValueError(
                    f"suffix_max_draft_k must be in [1, {hard_suffix_k}] for is_moe={is_moe}; "
                    f"got {suffix_max_draft_k}"
                )
        else:
            eff_user_max_k = None
        if suffix_min_match_len is not None:
            eff_user_min_match: int | None = _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
            if eff_user_min_match < 2:
                raise ValueError(f"suffix_min_match_len must be >= 2; got {suffix_min_match_len}")
        else:
            eff_user_min_match = None
        eff_hysteresis_k0 = _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        if eff_hysteresis_k0 < 1:
            raise ValueError(f"cascade_hysteresis_k0 must be >= 1; got {cascade_hysteresis_k0}")
        eff_max_pending_catchup = _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if eff_max_pending_catchup < 1:
            raise ValueError(f"max_pending_catchup must be >= 1; got {max_pending_catchup}")
        eff_excluded_suffix_ids = resolve_qwen3_vision_excluded_ids(self.tokenizer, suffix_excluded_ids)

        rng = np.random.default_rng(int(seed)) if seed is not None else None
        matcher = gram.new_matcher() if gram is not None else None
        telemetry: list[dict[str, float]] | None = [] if collect_telemetry else None
        single_mask_fallbacks = 0
        self.last_spec_stats = None

        if eff_max_tokens <= 0:
            yield [], self._finalize_item(
                prompt_tokens=len(prompt_ids),
                answer_ids=[],
                reasoning_text=None,
                hit_max_tokens=not (matcher is not None and matcher.is_accepting()),
                schema_obj=schema_obj,
                telemetry=telemetry,
            )
            return

        folded_ff: list[int] = []
        if thinking_budget <= 0 and matcher is not None and gram is not None and gram.upfront_ff:
            hit_stop_up = False
            for t in gram.upfront_ff:
                ti = int(t)
                if ti in self.tokenizer.stop_token_ids:
                    hit_stop_up = True
                    break
                folded_ff.append(ti)
            if len(folded_ff) >= eff_max_tokens:
                cap_ff = folded_ff[:eff_max_tokens]
                is_done_ok = len(folded_ff) == eff_max_tokens and (
                    hit_stop_up or (matcher.is_stopped() and matcher.is_accepting())
                )
                if cap_ff:
                    yield list(cap_ff), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=cap_ff,
                    reasoning_text=None,
                    hit_max_tokens=not is_done_ok,
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                )
                return
            if hit_stop_up or matcher.is_stopped():
                if folded_ff:
                    yield list(folded_ff), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=folded_ff,
                    reasoning_text=None,
                    hit_max_tokens=False,
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                )
                return

        if inputs_embeds is not None:
            est_mm_ctx = len(prompt_ids) + len(folded_ff) + eff_max_tokens + 64
            kv_alloc = max(256, min(512, est_mm_ctx))
            use_kvi8 = self._resolve_kv_i8(1, est_mm_ctx)
            cache = self.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **self._kv_sketch_kwargs(1))
            h_mm = self.model.forward_hidden(
                None,
                cache,
                inputs_embeds=inputs_embeds,
                rope_trig=rope_trig,
                rope_offset_delta=rope_offset_delta,
            )
            hidden = h_mm[:, -129:, :] if int(h_mm.shape[1]) > 129 else h_mm
            mx.eval(hidden)
            prefill_in = list(prompt_ids)
            if folded_ff:
                hidden = (
                    self._prefill_tail_chunked(cache, folded_ff)
                    if rope_offset_delta == 0
                    else self.model.forward_hidden(
                        mx.array([folded_ff], dtype=mx.int32),
                        cache,
                        rope_offset_delta=rope_offset_delta,
                    )
                )
                prefill_in.extend(folded_ff)
        else:
            cache, hidden, prefill_in = self._prefill_single_with_caches(
                prompt_ids,
                prefix_snap=prefix_snap,
                suffix_ids=suffix_ids,
                max_tokens=eff_max_tokens,
                extra_tail_ids=folded_ff,
                prefix_profile=prefix_profile,
                request_stats=spec_stats,
            )
        last_h = hidden[:, -1:, :]
        logits: mx.array | None = None
        reasoning_text: str | None = None
        think_tokens_used = 0
        # Optional Phase 1: Two-phase budgeted thinking (`thinking_budget >= 384`)
        if thinking_budget > 0:
            logits = self.model.project_logits(last_h)
            mx.eval(last_h, logits)
            think_ids: list[int] = []
            closed_naturally = False
            cur_logits = np.asarray(logits[0, 0].astype(mx.float32))
            cur_h = last_h[0, 0]
            for _ in range(thinking_budget):
                tid, _ = self._select_next_token(
                    cur_logits,
                    full_hidden_1d=cur_h,
                    matcher=None,
                    gram=None,
                    recent_tokens=think_ids,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    repeat_penalty=True,
                    collect_telemetry=False,
                )
                if tid in self.tokenizer.stop_token_ids:
                    closed_naturally = True
                    break
                think_ids.append(tid)
                if self.tokenizer.think_close_id is not None and tid == self.tokenizer.think_close_id:
                    closed_naturally = True
                    break
                # Check string-level `</think>` for multi-token BPE splits
                if len(think_ids) >= 2 and "</think>" in self.tokenizer.decode(think_ids[-4:], skip_special_tokens=False):
                    closed_naturally = True
                    break
                step_in = mx.array([[tid]], dtype=mx.int32)
                sh = self.model.forward_hidden(step_in, cache, rope_offset_delta=rope_offset_delta)
                sl = self.model.project_logits(sh)
                mx.eval(sh, sl)  # guard: allow-eval
                cur_h = sh[0, 0]
                cur_logits = np.asarray(sl[0, 0].astype(mx.float32))

            think_tokens_used = len(think_ids)
            raw_think = self.tokenizer.decode(think_ids, skip_special_tokens=False)
            reasoning_text = raw_think.split("</think>")[0].strip()
            close_suffix = (
                self.tokenizer.encode("\n\n", add_special_tokens=False)
                if closed_naturally
                else self.tokenizer.encode_think_close_suffix(trailing_newline_before_close=True)
            )
            suf_arr = mx.array([close_suffix], dtype=mx.int32)
            sh = self.model.forward_hidden(suf_arr, cache, rope_offset_delta=rope_offset_delta)
            last_h = sh[:, -1:, :]
            logits = self.model.project_logits(last_h)
            mx.eval(last_h, logits)

        answer_max_tokens = (
            max(1, eff_max_tokens - think_tokens_used)
            if (thinking_budget > 0 and bound_answer_to_total)
            else eff_max_tokens
        )
        answer_ids: list[int] = list(folded_ff)
        hit_max_tokens = False

        # When two-phase thinking ran first, advance over upfront deterministic grammar prefix after `</think>\n\n`
        if thinking_budget > 0 and matcher is not None and gram is not None and gram.upfront_ff:
            ff0: list[int] = []
            hit_stop_t = False
            for t in gram.upfront_ff:
                ti = int(t)
                if ti in self.tokenizer.stop_token_ids:
                    hit_stop_t = True
                    break
                ff0.append(ti)
            ff0_cap = ff0[:answer_max_tokens]
            answer_ids.extend(ff0_cap)
            if len(answer_ids) >= answer_max_tokens:
                hit_max_tokens = not (
                    len(ff0) == answer_max_tokens and (hit_stop_t or (matcher.is_stopped() and matcher.is_accepting()))
                )
            elif hit_stop_t or matcher.is_stopped():
                if answer_ids:
                    yield list(answer_ids), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=answer_ids,
                    reasoning_text=reasoning_text,
                    hit_max_tokens=False,
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                )
                return
            elif ff0_cap:
                ff_arr = mx.array([ff0_cap], dtype=mx.int32)
                sh = self.model.forward_hidden(ff_arr, cache, rope_offset_delta=rope_offset_delta)
                last_h = sh[:, -1:, :]
                logits = self.model.project_logits(last_h)
                mx.eval(last_h, logits)

        if answer_ids:
            yield list(answer_ids), None

        matcher_rollback_ok = bool(
            matcher is None or supports_zero_clone_rollback(matcher) or supports_deep_copy(matcher)
        )
        use_native_mtp = (
            self.mtp_drafter is not None
            and should_use_speculative_qwen(
                1,
                temperature,
                speculative=speculative,
                has_drafter_or_lookup=True,
                has_native_mtp=True,
                hidden_size=self.model.cfg.hidden_size,
                is_moe=is_moe,
            )
            and (matcher is None or (speculative is True and matcher_rollback_ok))
            and not collect_telemetry
        )

        suffix_drafter: SessionSuffixTree | None = None
        keep_session = False
        use_suffix_cascade_init = False
        if use_native_mtp:
            # Remove mutual exclusion (`fs-e6uu` Part A): cascade `SessionSuffixTree` -> lazy-catchup MTP!
            if (
                bool(allow_session_suffix)
                and matcher_rollback_ok
                and should_use_session_suffix_b1_qwen(
                    self.model,
                    batch_size=1,
                    temperature=temperature,
                    speculative=speculative,
                    has_native_mtp=True,
                    collect_telemetry=collect_telemetry,
                    has_session_context=(session_drafter is not None or session_id is not None),
                    allow_cascade=True,
                )
            ):
                suffix_drafter, keep_session = self._resolve_cascade_drafter(
                    suffix_cascade=suffix_cascade,
                    session_drafter=session_drafter,
                    session_id=session_id,
                )
                use_suffix_cascade_init = suffix_drafter is not None
        else:
            eng_cascade_off = req_cascade_policy is False or (
                req_cascade_policy is None and getattr(self, "_suffix_cascade_policy", None) is False
            )
            use_session_suffix = (
                (not eng_cascade_off)
                and bool(allow_session_suffix)
                and matcher_rollback_ok
                and should_use_session_suffix_b1_qwen(
                    self.model,
                    batch_size=1,
                    temperature=temperature,
                    speculative=speculative,
                    has_native_mtp=False,
                    collect_telemetry=collect_telemetry,
                    has_session_context=(session_drafter is not None or session_id is not None),
                    allow_cascade=False,
                )
            )
            if use_session_suffix:
                suffix_drafter, keep_session = self._resolve_session_suffix_drafter(
                    session_drafter=session_drafter,
                    session_id=session_id,
                )

        use_spec = bool(use_native_mtp or suffix_drafter is not None)
        had_spec_mode = use_spec
        eff_suffix_max_k = eff_user_max_k if eff_user_max_k is not None else hard_suffix_k
        eff_suffix_min_match_len = (
            eff_user_min_match
            if eff_user_min_match is not None
            else (CASCADE_SUFFIX_MIN_MATCH_LEN if use_native_mtp else 2)
        )

        old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
        mtp_cache = self.mtp_drafter.make_cache() if (use_native_mtp and self.mtp_drafter is not None) else None
        mtp_breaker = (
            self.mtp_drafter.make_circuit_breaker(
                has_grammar=(matcher is not None),
                single_submission=True,
                apple10_nax=getattr(self, "_is_apple10", None),
            )
            if (
                use_native_mtp
                and speculative is None
                and self.mtp_drafter is not None
                and hasattr(self.mtp_drafter, "make_circuit_breaker")
            )
            else None
        )
        router = CascadeRouterState(
            hysteresis_k0=eff_hysteresis_k0,
            mtp_breaker=mtp_breaker,
        )
        history_ids = list(prompt_ids) + list(answer_ids)
        _decode_tokens = self._loop_decode_fn()
        suffix_stop_ids: frozenset[int] = self.tokenizer.stop_token_ids | eff_excluded_suffix_ids
        suffix_ctx: list[int] = []
        ewma_suffix_p: float = 0.85

        def _commit_suffix_tokens(new_toks: Sequence[int]) -> None:
            if suffix_drafter is None or not new_toks:
                return
            san = sanitize_suffix_tokens(new_toks, eff_excluded_suffix_ids)
            if san:
                suffix_ctx.extend(san)
                suffix_drafter.commit_tokens(san)

        spec_backend: str | None = (
            "suffix_mtp_cascade"
            if (use_native_mtp and suffix_drafter is not None)
            else ("mtp" if use_native_mtp else ("session_suffix_linear" if suffix_drafter is not None else None))
        )
        extra_k0_steps = 0
        spec_verify_calls = 0
        total_draft_proposed = 0
        total_draft_accepted = 0
        ff_jump_steps = 0
        ff_jump_tokens = 0
        max_lq_observed = 1
        max_suffix_lq_observed = 0
        n_vocab_eff = len(self._new_to_old)
        use_exact_b1 = not is_moe
        mtp_catchup: Qwen3MtpCatchupController | None = None
        breaker_handoff = False
        stopped_final = False

        try:
            # Sample first non-FF token from prefill logits (lazy GPU argmax when thinking_budget <= 0)
            step0_emitted: list[int] = []
            if len(answer_ids) < answer_max_tokens and (matcher is None or not matcher.is_stopped()):
                if logits is not None:
                    cur_h_1d = last_h[0, 0]
                    cur_logits_1d = np.asarray(logits[0, 0].astype(mx.float32))
                    first_tok, first_tel, first_masked = self._select_next_token_with_meta(
                        cur_logits_1d,
                        full_hidden_1d=cur_h_1d,
                        matcher=matcher,
                        gram=gram,
                        recent_tokens=answer_ids,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        repeat_penalty=True,
                        collect_telemetry=collect_telemetry,
                    )
                    if first_masked:
                        single_mask_fallbacks += 1
                else:
                    h_2d_0 = last_h[:, 0, :]
                    tids0, tels0, fb0 = self._select_tokens_from_hidden(
                        h_2d_0,
                        [0],
                        1,
                        matchers=[matcher],
                        grammars=[gram],
                        recent_tokens_by_row=[answer_ids],
                        rngs=[rng],
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=True,
                        collect_telemetry=collect_telemetry,
                    )
                    single_mask_fallbacks += fb0
                    cur_h_1d = h_2d_0[0]
                    first_tok, first_tel = tids0[0], tels0[0]
                if first_tel is not None and telemetry is not None:
                    telemetry.append(first_tel)
                if first_tok >= 0 and first_tok not in self.tokenizer.stop_token_ids:
                    answer_ids.append(first_tok)
                    history_ids.append(first_tok)
                    step0_emitted.append(first_tok)
                    if matcher is not None:
                        matcher.consume_token(first_tok)
                        if not matcher.is_stopped():
                            ff_more = [
                                int(t)
                                for t in matcher.compute_ff_tokens()
                                if int(t) not in self.tokenizer.stop_token_ids
                            ]
                            if ff_more:
                                rem = answer_max_tokens - len(answer_ids)
                                used_ff = ff_more[:rem]
                                if used_ff:
                                    matcher.consume_tokens(used_ff)
                                    answer_ids.extend(used_ff)
                                    history_ids.extend(used_ff)
                                    step0_emitted.extend(used_ff)
                                if matcher.is_stopped() or len(answer_ids) >= answer_max_tokens:
                                    pending_tokens = []
                                    stopped_final = True
                                else:
                                    pending_tokens = [first_tok] + used_ff
                            elif len(answer_ids) >= answer_max_tokens:
                                pending_tokens = []
                                stopped_final = True
                            else:
                                pending_tokens = [first_tok]
                        else:
                            pending_tokens = []
                            stopped_final = True
                    elif len(answer_ids) >= answer_max_tokens:
                        pending_tokens = []
                        stopped_final = True
                    else:
                        pending_tokens = [first_tok]
                else:
                    pending_tokens = []
                    stopped_final = True
            else:
                if logits is None:
                    mx.eval(last_h)
                cur_h_1d = last_h[0, 0]
                pending_tokens = []
                stopped_final = True

            if suffix_drafter is not None:
                if not keep_session:
                    suffix_drafter.reset_session()
                suffix_ctx = sanitize_suffix_tokens(history_ids, eff_excluded_suffix_ids)
                suffix_drafter.begin_request(suffix_ctx)

            if step0_emitted:
                yield step0_emitted, None

            mtp_fh = getattr(self.mtp_drafter, "forward_hidden", None) if self.mtp_drafter is not None else None
            mtp_accepts_rope = bool(mtp_fh is not None and _fn_accepts_kwarg(mtp_fh, "rope_offset_delta"))
            mtp_accepts_exact = bool(mtp_fh is not None and _fn_accepts_kwarg(mtp_fh, "exact_verify"))
            if (
                not stopped_final
                and mtp_cache is not None
                and self.mtp_drafter is not None
                and thinking_budget <= 0
                and len(prefill_in) >= 2
                and int(hidden.shape[1]) >= 2
            ):
                # Seed 1-layer MTP cache over prompt tail (capped to 128 tokens and bounded by chunked hidden buffer)
                tail_n = min(len(prefill_in) - 1, int(hidden.shape[1]) - 1, 128)
                seed_next = mx.array([prefill_in[-tail_n:]], dtype=mx.int32)
                seed_prev_h = hidden[:, -(tail_n + 1) : -1, :]
                seed_kw: dict[str, Any] = {}
                if mtp_accepts_rope and rope_offset_delta != 0:
                    seed_kw["rope_offset_delta"] = rope_offset_delta
                if mtp_accepts_exact and mtp_exact_catchup:
                    seed_kw["exact_verify"] = True
                if seed_kw:
                    _ = self.mtp_drafter.forward_hidden(seed_next, seed_prev_h, self.model, mtp_cache, **seed_kw)
                else:
                    _ = self.mtp_drafter.forward_hidden(seed_next, seed_prev_h, self.model, mtp_cache)

            if use_native_mtp and mtp_cache is not None and self.mtp_drafter is not None:
                mtp_catchup = Qwen3MtpCatchupController(
                    self.mtp_drafter,
                    self.model,
                    mtp_cache,
                    max_pending=eff_max_pending_catchup,
                    rope_offset_delta=rope_offset_delta,
                    exact_verify=bool(mtp_exact_catchup),
                )

            draft_k = recommended_draft_k(1, has_grammar=gram is not None) if use_native_mtp else 0
            mtp_pos = len(prefill_in)

            for _step in range(answer_max_tokens):
                if (
                    stopped_final
                    or not pending_tokens
                    or len(answer_ids) >= answer_max_tokens
                    or (matcher is not None and matcher.is_stopped())
                ):
                    stopped_final = True
                    pending_tokens = []
                    break
                if len(answer_ids) >= 24 and detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_tokens) is not None:
                    hit_max_tokens = True
                    stopped_final = True
                    pending_tokens = []
                    break

                step_router_snap = (
                    router._last_spec_route,
                    router.transitions_suffix_to_mtp,
                    router.transitions_mtp_to_suffix,
                    router.consec_suffix_misses,
                    router.k0_steps,
                    router.hysteresis_suppressed_steps,
                    extra_k0_steps,
                )
                if (
                    use_spec
                    and len(pending_tokens) == 1
                    and (answer_max_tokens - len(answer_ids)) >= 2
                    and (matcher is None or not matcher.is_stopped())
                ):
                    last_tok = pending_tokens[0]
                    rem_draft_room = answer_max_tokens - len(answer_ids) - 1
                    pen_near = (
                        compute_loop_breaker_penalties(
                            answer_ids,
                            window=96,
                            min_prior_hits=3,
                            base_penalty=8.0,
                            stop_token_ids=self.tokenizer.stop_token_ids,
                            decode_fn=_decode_tokens,
                        )
                        if use_native_mtp
                        else {}
                    )

                    suffix_drafts: list[int] = []
                    if suffix_drafter is not None and not pen_near:
                        suffix_cap_k = min(eff_suffix_max_k, rem_draft_room)
                        if suffix_cap_k >= 1:
                            suffix_drafts = draft_suffix_candidates_qwen3(
                                suffix_drafter,
                                suffix_ctx,
                                cap_k=suffix_cap_k,
                                is_moe=is_moe,
                                min_match_len=eff_suffix_min_match_len,
                                max_draft_k=eff_suffix_max_k,
                                ewma_suffix_p=ewma_suffix_p,
                                base_rows=1,
                                matcher=matcher,
                                stop_ids=suffix_stop_ids,
                                gram=gram,
                                vocab_size=self.model.vocab_n,
                                new_to_old=self._new_to_old,
                                old_to_new=old_to_new,
                                strict_ff_boundary=True,
                            )

                    cap_k_mtp = min(draft_k, rem_draft_room) if use_native_mtp else 0
                    route = router.choose_route(
                        suffix_drafts,
                        has_mtp=bool(use_native_mtp and mtp_catchup is not None and self.mtp_drafter is not None),
                        seed_valid=True,
                        safe_k_mtp=max(0, cap_k_mtp),
                    )

                    if route in ("suffix", "mtp"):
                        is_suffix_route = route == "suffix"
                        target_snap = _snapshot_target_cache(cache)
                        mtp_round_active = False
                        mtp_draft_base_off = 0
                        matcher_tx: _MatcherRoundTx | None = None
                        staged_to_yield: list[int] = []
                        round_stopped = False
                        round_hit_max = False
                        round_next_pending: list[int] = []
                        round_mask_fallbacks = 0
                        fell_through_to_k0 = False
                        drafts: list[int] = []
                        acc_h: mx.array | None = None
                        n_drafts_matched = 0
                        try:
                            if is_suffix_route:
                                drafts = list(suffix_drafts)
                            else:
                                assert self.mtp_drafter is not None and mtp_cache is not None and mtp_catchup is not None
                                mtp_round_active = True
                                mtp_draft_base_off = mtp_catchup.begin_round()
                                mtp_kw: dict[str, Any] = (
                                    {"rope_offset_delta": rope_offset_delta}
                                    if (mtp_accepts_rope and rope_offset_delta != 0)
                                    else {}
                                )
                                if not pen_near:
                                    d_tok_mx = mx.array([[last_tok]], dtype=mx.int32)
                                    d_prev_h = cur_h_1d[None, None, :]
                                    step_arrs: list[tuple[mx.array, mx.array]] = []
                                    for _ in range(cap_k_mtp):
                                        dh = (
                                            self.mtp_drafter.forward_hidden(
                                                d_tok_mx, d_prev_h, self.model, mtp_cache, **mtp_kw
                                            )
                                            if mtp_kw
                                            else self.mtp_drafter.forward_hidden(
                                                d_tok_mx, d_prev_h, self.model, mtp_cache
                                            )
                                        )
                                        dl = self.model.project_logits(dh)
                                        dl_row = dl[0, 0, :n_vocab_eff] if int(dl.shape[-1]) > n_vocab_eff else dl[0, 0]
                                        idx_m = mx.argmax(dl_row, axis=-1)
                                        has_nan_m = mx.any(mx.isnan(dl_row))
                                        nxt_m = (
                                            self._new_to_old_mx[idx_m] if self._new_to_old_mx is not None else idx_m
                                        ).astype(mx.int32)
                                        step_arrs.append((nxt_m, has_nan_m))
                                        d_tok_mx = nxt_m.reshape(1, 1)
                                        d_prev_h = dh
                                    mx.eval(*[arr for pair in step_arrs for arr in pair])  # guard: allow-eval
                                    for nxt_m, has_nan_m in step_arrs:
                                        if bool(np.asarray(has_nan_m).item()):
                                            break
                                        d_next = int(np.asarray(nxt_m).item())
                                        drafts.append(d_next)
                                        if d_next in self.tokenizer.stop_token_ids:
                                            break
                                else:
                                    d_tok = last_tok
                                    d_prev_h = cur_h_1d[None, None, :]
                                    for _ in range(cap_k_mtp):
                                        dh = (
                                            self.mtp_drafter.forward_hidden(
                                                mx.array([[d_tok]], dtype=mx.int32),
                                                d_prev_h,
                                                self.model,
                                                mtp_cache,
                                                **mtp_kw,
                                            )
                                            if mtp_kw
                                            else self.mtp_drafter.forward_hidden(
                                                mx.array([[d_tok]], dtype=mx.int32),
                                                d_prev_h,
                                                self.model,
                                                mtp_cache,
                                            )
                                        )
                                        dl = self.model.project_logits(dh)
                                        mx.eval(dh, dl)  # guard: allow-eval
                                        dl_np = np.asarray(dl[0, 0].astype(mx.float32))
                                        if dl_np.shape[-1] > n_vocab_eff:
                                            dl_np = dl_np[:n_vocab_eff]
                                        d_pen = compute_loop_breaker_penalties(
                                            answer_ids + drafts,
                                            window=96,
                                            min_prior_hits=4,
                                            base_penalty=8.0,
                                            stop_token_ids=self.tokenizer.stop_token_ids,
                                            decode_fn=_decode_tokens,
                                        )
                                        if d_pen:
                                            dl_np, d_idx = apply_loop_breaker_penalties_1d(dl_np, d_pen, old_to_new)
                                        else:
                                            d_idx = safe_argmax_1d(dl_np)
                                        if d_idx < 0 or d_idx >= n_vocab_eff:
                                            break
                                        d_next = int(self._new_to_old[d_idx])
                                        drafts.append(d_next)
                                        if d_next in self.tokenizer.stop_token_ids:
                                            break
                                        d_tok = d_next
                                        d_prev_h = dh

                                if matcher is not None and drafts:
                                    with _preserve_whitespace_guard(matcher):
                                        drafts = filter_drafts_with_grammar(
                                            drafts,
                                            matcher,
                                            self.tokenizer.stop_token_ids,
                                            json_gram=gram,
                                            vocab_size=self.model.vocab_n,
                                            new_to_old=self._new_to_old,
                                            old_to_new=old_to_new,
                                        )

                            if (
                                drafts
                                and matcher is not None
                                and not supports_zero_clone_rollback(matcher, len(drafts))
                                and not supports_deep_copy(matcher)
                            ):
                                drafts = drafts[: _effective_rollback_cap(matcher, len(drafts))]

                            if not drafts:
                                if mtp_round_active and mtp_cache is not None and mtp_catchup is not None:
                                    mtp_cache.rewind_to(mtp_draft_base_off)
                                    mtp_catchup.clear_round_checkpoint()
                                    mtp_round_active = False
                                fell_through_to_k0 = True
                            else:
                                use_zc_spec = (
                                    matcher is not None
                                    and supports_zero_clone_rollback(matcher, len(drafts))
                                )
                                spec_matcher = (
                                    matcher
                                    if use_zc_spec
                                    else (matcher.deep_copy() if matcher is not None else None)
                                )
                                spec_consumed = 0

                                def _pick_greedy_gpu(
                                    step_idx: int,
                                    top1_idx: int,
                                    _stats: tuple[float, float, float] | None,
                                    lazy_logits_fn: Callable[[], np.ndarray],
                                ) -> int:
                                    nonlocal round_mask_fallbacks, spec_consumed
                                    hist_slice = answer_ids + drafts[:step_idx]
                                    cand_ok = False
                                    t_out = -1
                                    if 0 <= top1_idx < n_vocab_eff:
                                        cand_tid = int(self._new_to_old[top1_idx])
                                        is_pen = False
                                        if cand_tid not in self.tokenizer.stop_token_ids:
                                            min_hits = 5 if spec_matcher is not None else 4
                                            pen = compute_loop_breaker_penalties(
                                                hist_slice,
                                                window=96,
                                                min_prior_hits=min_hits,
                                                base_penalty=8.0,
                                                stop_token_ids=self.tokenizer.stop_token_ids,
                                                decode_fn=_decode_tokens,
                                            )
                                            is_pen = bool(pen and cand_tid in pen)
                                        if (not is_pen) and (
                                            spec_matcher is None or bool(spec_matcher.validate_tokens([cand_tid]))
                                        ):
                                            t_out = cand_tid
                                            cand_ok = True
                                    if not cand_ok:
                                        step_logits = lazy_logits_fn()
                                        t_out, _, was_masked = self._select_next_token_with_meta(
                                            step_logits,
                                            full_hidden_1d=getattr(lazy_logits_fn, "hidden_1d", None),
                                            matcher=spec_matcher,
                                            gram=(gram if spec_matcher is not None else None),
                                            recent_tokens=hist_slice,
                                            temperature=0.0,
                                            repeat_penalty=True,
                                            collect_telemetry=False,
                                        )
                                        if was_masked:
                                            round_mask_fallbacks += 1
                                    if (
                                        step_idx < len(drafts)
                                        and t_out >= 0
                                        and t_out == int(drafts[step_idx])
                                        and t_out not in self.tokenizer.stop_token_ids
                                        and spec_matcher is not None
                                    ):
                                        if use_zc_spec:
                                            if int(spec_matcher.try_consume_tokens([t_out])) != 1:
                                                raise RuntimeError(
                                                    f"Speculative grammar matcher failed to consume verified token {t_out}"
                                                )
                                            spec_consumed += 1
                                        else:
                                            if spec_matcher.consume_token(t_out) is False:
                                                raise RuntimeError(
                                                    f"Speculative grammar matcher failed to consume verified token {t_out}"
                                                )
                                    return t_out

                                with _preserve_whitespace_guard(matcher, enabled=use_zc_spec):
                                    try:
                                        emitted, acc_h, n_drafts_matched = verify_draft_sequence_b1(
                                            self.model,
                                            cache,
                                            last_tok,
                                            drafts,
                                            pick_token_gpu_fn=_pick_greedy_gpu,
                                            stop_token_ids=self.tokenizer.stop_token_ids,
                                            rope_offset_delta=rope_offset_delta,
                                            vocab_limit=(n_vocab_eff if self.model.vocab_remap is None else None),
                                            exact_order=(True if use_exact_b1 else None),
                                            exact_verify=use_exact_b1,
                                        )
                                    finally:
                                        if use_zc_spec and spec_consumed > 0 and matcher is not None:
                                            rollback_matcher_exact(matcher, spec_consumed)

                                matcher_tx = _MatcherRoundTx(matcher)
                                cand_answer_ids = list(answer_ids)
                                last_emitted: int | None = None
                                for idx_e, etok in enumerate(emitted):
                                    last_e = idx_e == (len(emitted) - 1)
                                    if etok < 0 or etok in self.tokenizer.stop_token_ids:
                                        round_stopped = True
                                        break
                                    if len(cand_answer_ids) >= answer_max_tokens:
                                        round_hit_max = True
                                        round_stopped = True
                                        break
                                    cand_answer_ids.append(etok)
                                    staged_to_yield.append(etok)
                                    last_emitted = etok
                                    round_next_pending = [etok]
                                    if matcher_tx.work is not None:
                                        matcher_tx.consume_token(etok)
                                        if matcher_tx.work.is_stopped():
                                            round_next_pending = []
                                            round_stopped = True
                                            break
                                        if last_e:
                                            ff_more = [
                                                int(t)
                                                for t in matcher_tx.work.compute_ff_tokens()
                                                if int(t) not in self.tokenizer.stop_token_ids
                                            ]
                                            if ff_more:
                                                rem_toks = max(0, answer_max_tokens - len(cand_answer_ids))
                                                used_ff = ff_more[:rem_toks]
                                                if used_ff:
                                                    matcher_tx.consume_tokens(used_ff)
                                                    cand_answer_ids.extend(used_ff)
                                                    staged_to_yield.extend(used_ff)
                                                    round_next_pending.extend(used_ff)
                                                if matcher_tx.work.is_stopped():
                                                    round_next_pending = []
                                                    round_stopped = True
                                                    break
                                    if len(cand_answer_ids) >= answer_max_tokens:
                                        round_stopped = True
                                        round_next_pending = []
                                        if not (
                                            matcher_tx.work is not None
                                            and matcher_tx.work.is_stopped()
                                            and matcher_tx.work.is_accepting()
                                        ):
                                            round_hit_max = True
                                        break
                                    if (
                                        len(cand_answer_ids) >= 24
                                        and detect_catastrophic_token_loop(cand_answer_ids, decode_fn=_decode_tokens)
                                        is not None
                                    ):
                                        round_stopped = True
                                        round_hit_max = True
                                        round_next_pending = []
                                        break
                                if not round_stopped and (last_emitted is None or not round_next_pending):
                                    round_stopped = True
                                    round_next_pending = []

                                # Lazy catch-up / commit MTP state as final self-atomic step inside `try`.
                                if is_suffix_route:
                                    if (
                                        use_native_mtp
                                        and mtp_catchup is not None
                                        and not round_stopped
                                        and not (mtp_breaker is not None and mtp_breaker.tripped)
                                    ):
                                        assert acc_h is not None
                                        committed_inputs = [last_tok] + [int(d) for d in drafts[:n_drafts_matched]]
                                        h_pairs = [cur_h_1d[None, None, :]] + [
                                            acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)
                                        ]
                                        mtp_catchup.enqueue_pairs(committed_inputs, h_pairs, start_pos=mtp_pos)
                                else:
                                    assert mtp_catchup is not None and acc_h is not None
                                    accepted_h_list = [acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)]
                                    mtp_catchup.commit_after_mtp_verify(
                                        mtp_draft_base_off,
                                        drafts[:n_drafts_matched],
                                        accepted_h_list,
                                        start_pos=mtp_pos + 1,
                                        stopped=round_stopped,
                                    )
                                    mtp_round_active = False
                        except BaseException:
                            (
                                router._last_spec_route,
                                router.transitions_suffix_to_mtp,
                                router.transitions_mtp_to_suffix,
                                router.consec_suffix_misses,
                                router.k0_steps,
                                router.hysteresis_suppressed_steps,
                                extra_k0_steps,
                            ) = step_router_snap
                            if matcher_tx is not None:
                                matcher_tx.rollback()
                            _restore_target_cache(cache, target_snap)
                            if mtp_round_active and mtp_catchup is not None:
                                mtp_catchup.rollback()
                            raise

                        # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                        if fell_through_to_k0:
                            (
                                router._last_spec_route,
                                router.transitions_suffix_to_mtp,
                                router.transitions_mtp_to_suffix,
                            ) = step_router_snap[:3]
                            extra_k0_steps += 1
                        else:
                            if matcher_tx is not None:
                                matcher = matcher_tx.commit()
                            assert acc_h is not None
                            lq_cur = 1 + len(drafts)
                            max_lq_observed = max(max_lq_observed, lq_cur)
                            if is_suffix_route:
                                max_suffix_lq_observed = max(max_suffix_lq_observed, lq_cur)
                            single_mask_fallbacks += round_mask_fallbacks
                            spec_verify_calls += 1
                            total_draft_proposed += len(drafts)
                            total_draft_accepted += n_drafts_matched
                            cur_h_1d = acc_h[0, -1]
                            mtp_pos += 1 + n_drafts_matched
                            answer_ids.extend(staged_to_yield)
                            history_ids.extend(staged_to_yield)
                            _commit_suffix_tokens(staged_to_yield)
                            if round_hit_max:
                                hit_max_tokens = True

                            if is_suffix_route:
                                ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                    float(n_drafts_matched) / float(max(1, len(drafts)))
                                )
                                router.record_suffix(len(drafts), n_drafts_matched, suffix_drafter)
                            else:
                                router.record_mtp(len(drafts), n_drafts_matched, observe_breaker=False)
                                if mtp_breaker is not None and use_native_mtp:
                                    tripped = mtp_breaker.observe(
                                        len(drafts),
                                        n_drafts_matched,
                                        allow_trip=bool(not round_stopped and len(answer_ids) < answer_max_tokens),
                                    )
                                    if tripped:
                                        use_native_mtp = False
                                        if suffix_drafter is not None and not is_moe:
                                            spec_backend = "session_suffix_linear_fallback"
                                            if eff_user_min_match is None:
                                                eff_suffix_min_match_len = 2
                                        else:
                                            use_spec = False
                                            if not round_stopped:
                                                breaker_handoff = True

                            if staged_to_yield:
                                yield staged_to_yield, None
                            if round_stopped:
                                stopped_final = True
                                pending_tokens = []
                                break
                            pending_tokens = round_next_pending
                            if breaker_handoff:
                                break
                            continue

                # Standard 1-step (or multi-FF-token) `K=0` advance — atomic rollback, commit & yield strictly outside `try`!
                target_snap_k0 = _snapshot_target_cache(cache)
                matcher_tx_k0: _MatcherRoundTx | None = None
                staged_k0: list[int] = []
                k0_stopped = False
                k0_hit_max = False
                k0_next_pending: list[int] = []
                prev_h_before = cur_h_1d
                k0_span = list(pending_tokens)
                k_span = len(k0_span)
                k0_ff_jump_steps = 0
                k0_ff_jump_tokens = 0
                step_fb = 0
                nxt_tel: dict[str, float] | None = None
                h_2d: mx.array | None = None
                try:
                    all_h_k0: mx.array | None = None
                    if k_span == 1:
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = self.model.forward_hidden(
                            step_arr,
                            cache,
                            rope_offset_delta=rope_offset_delta,
                            exact_order=(True if (had_spec_mode and use_exact_b1) else None),
                        )
                        all_h_k0 = sh
                        last_h = sh[:, -1:, :]
                    elif use_native_mtp and mtp_catchup is not None:
                        # Keep full intermediate hidden states across FF spans so MTP catch-up stays 0-gap aligned.
                        if allow_ff_jump or not use_exact_b1:
                            step_arr = mx.array([k0_span], dtype=mx.int32)
                            all_h_k0 = self.model.forward_hidden(
                                step_arr,
                                cache,
                                rope_offset_delta=rope_offset_delta,
                            )
                            last_h = all_h_k0[:, -1:, :]
                            if allow_ff_jump:
                                k0_ff_jump_steps = 1
                                k0_ff_jump_tokens = k_span
                        else:
                            parts_h: list[mx.array] = []
                            with exact_verify_context(True):
                                for pos_sp in range(0, k_span, 8):
                                    chunk = k0_span[pos_sp : pos_sp + 8]
                                    ch_h = self.model.forward_hidden(
                                        mx.array([chunk], dtype=mx.int32),
                                        cache,
                                        rope_offset_delta=rope_offset_delta,
                                        exact_order=True,
                                    )
                                    parts_h.append(ch_h)
                            all_h_k0 = parts_h[0] if len(parts_h) == 1 else mx.concatenate(parts_h, axis=1)
                            last_h = all_h_k0[:, -1:, :]
                    elif allow_ff_jump:
                        # Opt-in fast FF jump: single native pass across pure `compute_ff_tokens()` span,
                        # slicing `keep_from_col` before final RMSNorm & `lm_head` (`0` wasted logit rows).
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = _call_forward_hidden_keep_from_col(
                            self.model,
                            step_arr,
                            cache,
                            rope_offset_delta=rope_offset_delta,
                            keep_from_col=k_span - 1,
                        )
                        last_h = sh[:, -1:, :]
                        k0_ff_jump_steps = 1
                        k0_ff_jump_tokens = k_span
                    elif use_exact_b1:
                        # Exact mode (`allow_ff_jump=False`): chunk forced span to `<= 8` inside `exact_verify_context`
                        # so `multi_row_qmv_exact_bf16` + `exact_gdn_order` + singleton SDPA preserve 0.0 ULP parity
                        # while still slicing `keep_from_col` before final RMSNorm & `lm_head`.
                        with exact_verify_context(True):
                            for pos_sp in range(0, k_span, 8):
                                chunk = k0_span[pos_sp : pos_sp + 8]
                                k_c = len(chunk)
                                chunk_arr = mx.array([chunk], dtype=mx.int32)
                                sh = _call_forward_hidden_keep_from_col(
                                    self.model,
                                    chunk_arr,
                                    cache,
                                    rope_offset_delta=rope_offset_delta,
                                    keep_from_col=k_c - 1,
                                )
                                last_h = sh[:, -1:, :]
                    else:
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = self.model.forward_hidden(step_arr, cache, rope_offset_delta=rope_offset_delta)
                        last_h = sh[:, -1:, :]

                    h_2d = last_h[:, 0, :]
                    tids_step, tels_step, step_fb = self._select_tokens_from_hidden(
                        h_2d,
                        [0],
                        1,
                        matchers=[matcher],
                        grammars=[gram],
                        recent_tokens_by_row=[answer_ids],
                        rngs=[rng],
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=True,
                        collect_telemetry=collect_telemetry,
                    )
                    nxt_tok, nxt_tel = tids_step[0], tels_step[0]
                    matcher_tx_k0 = _MatcherRoundTx(matcher)
                    if nxt_tok < 0 or nxt_tok in self.tokenizer.stop_token_ids:
                        k0_stopped = True
                    else:
                        cand_ans_k0 = list(answer_ids)
                        cand_ans_k0.append(nxt_tok)
                        staged_k0.append(nxt_tok)
                        if matcher_tx_k0.work is not None:
                            matcher_tx_k0.consume_token(nxt_tok)
                            if matcher_tx_k0.work.is_stopped():
                                k0_stopped = True
                            else:
                                ff_more = [
                                    int(t)
                                    for t in matcher_tx_k0.work.compute_ff_tokens()
                                    if int(t) not in self.tokenizer.stop_token_ids
                                ]
                                if ff_more and len(cand_ans_k0) < answer_max_tokens:
                                    rem = answer_max_tokens - len(cand_ans_k0)
                                    used_ff = ff_more[:rem]
                                    if used_ff:
                                        matcher_tx_k0.consume_tokens(used_ff)
                                        cand_ans_k0.extend(used_ff)
                                        staged_k0.extend(used_ff)
                                    if matcher_tx_k0.work.is_stopped():
                                        k0_stopped = True
                                    else:
                                        k0_next_pending = [nxt_tok] + used_ff
                                else:
                                    k0_next_pending = [nxt_tok]
                        else:
                            k0_next_pending = [nxt_tok]

                        if not k0_stopped and len(cand_ans_k0) >= answer_max_tokens:
                            k0_stopped = True
                            k0_next_pending = []
                            if not (
                                matcher_tx_k0.work is not None
                                and matcher_tx_k0.work.is_stopped()
                                and matcher_tx_k0.work.is_accepting()
                            ):
                                k0_hit_max = True
                        elif not k0_stopped and (
                            len(cand_ans_k0) >= 24
                            and detect_catastrophic_token_loop(cand_ans_k0, decode_fn=_decode_tokens) is not None
                        ):
                            k0_stopped = True
                            k0_hit_max = True
                            k0_next_pending = []

                    if (
                        use_native_mtp
                        and mtp_catchup is not None
                        and not k0_stopped
                        and not (mtp_breaker is not None and mtp_breaker.tripped)
                    ):
                        assert all_h_k0 is not None
                        h_pairs_k0 = [prev_h_before[None, None, :]] + [
                            all_h_k0[:, i : i + 1, :] for i in range(k_span - 1)
                        ]
                        mtp_catchup.enqueue_pairs(k0_span, h_pairs_k0, start_pos=mtp_pos)
                except BaseException:
                    (
                        router._last_spec_route,
                        router.transitions_suffix_to_mtp,
                        router.transitions_mtp_to_suffix,
                        router.consec_suffix_misses,
                        router.k0_steps,
                        router.hysteresis_suppressed_steps,
                        extra_k0_steps,
                    ) = step_router_snap
                    if matcher_tx_k0 is not None:
                        matcher_tx_k0.rollback()
                    _restore_target_cache(cache, target_snap_k0)
                    raise

                # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                if matcher_tx_k0 is not None:
                    matcher = matcher_tx_k0.commit()
                assert h_2d is not None
                max_lq_observed = max(max_lq_observed, k_span)
                ff_jump_steps += k0_ff_jump_steps
                ff_jump_tokens += k0_ff_jump_tokens
                single_mask_fallbacks += step_fb
                cur_h_1d = h_2d[0]
                mtp_pos += k_span
                if nxt_tel is not None and telemetry is not None:
                    telemetry.append(nxt_tel)
                if staged_k0:
                    answer_ids.extend(staged_k0)
                    history_ids.extend(staged_k0)
                    _commit_suffix_tokens(staged_k0)
                if k0_hit_max:
                    hit_max_tokens = True

                if staged_k0:
                    yield staged_k0, None
                if k0_stopped:
                    stopped_final = True
                    pending_tokens = []
                    break
                pending_tokens = k0_next_pending
                if (
                    mtp_breaker is not None
                    and mtp_breaker.tripped
                    and (is_moe or suffix_drafter is None)
                ):
                    breaker_handoff = True
                    break

            # Explicit breaker_handoff guard: NEVER resurrect tokens after EOS / stop / loop / invalid_logits!
            if (
                breaker_handoff
                and not stopped_final
                and pending_tokens
                and len(answer_ids) < answer_max_tokens
                and (matcher is None or not matcher.is_stopped())
            ):
                for _tail_step in range(answer_max_tokens):
                    if (
                        not pending_tokens
                        or len(answer_ids) >= answer_max_tokens
                        or (matcher is not None and matcher.is_stopped())
                    ):
                        break
                    if (
                        len(answer_ids) >= 24
                        and detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_tokens) is not None
                    ):
                        hit_max_tokens = True
                        pending_tokens = []
                        break
                    target_snap_bh = _snapshot_target_cache(cache)
                    matcher_tx_bh: _MatcherRoundTx | None = None
                    staged_bh: list[int] = []
                    bh_stopped = False
                    bh_hit_max = False
                    bh_next_pending: list[int] = []
                    bh_span = list(pending_tokens)
                    k_span = len(bh_span)
                    bh_ff_jump_steps = 0
                    bh_ff_jump_tokens = 0
                    step_fb = 0
                    nxt_tel = None
                    try:
                        if k_span == 1:
                            sh = self.model.forward_hidden(
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                                exact_order=(True if (had_spec_mode and use_exact_b1) else None),
                            )
                            last_h = sh[:, -1:, :]
                        elif allow_ff_jump:
                            sh = _call_forward_hidden_keep_from_col(
                                self.model,
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                                keep_from_col=k_span - 1,
                            )
                            last_h = sh[:, -1:, :]
                            bh_ff_jump_steps = 1
                            bh_ff_jump_tokens = k_span
                        elif use_exact_b1:
                            with exact_verify_context(True):
                                for pos_sp in range(0, k_span, 8):
                                    chunk = bh_span[pos_sp : pos_sp + 8]
                                    k_c = len(chunk)
                                    sh = _call_forward_hidden_keep_from_col(
                                        self.model,
                                        mx.array([chunk], dtype=mx.int32),
                                        cache,
                                        rope_offset_delta=rope_offset_delta,
                                        keep_from_col=k_c - 1,
                                    )
                                    last_h = sh[:, -1:, :]
                        else:
                            sh = self.model.forward_hidden(
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                            )
                            last_h = sh[:, -1:, :]

                        h_2d = last_h[:, 0, :]
                        tids_step, tels_step, step_fb = self._select_tokens_from_hidden(
                            h_2d,
                            [0],
                            1,
                            matchers=[matcher],
                            grammars=[gram],
                            recent_tokens_by_row=[answer_ids],
                            rngs=[rng],
                            temperature=temperature,
                            top_p=top_p,
                            repeat_penalty=True,
                            collect_telemetry=collect_telemetry,
                        )
                        nxt_tok, nxt_tel = tids_step[0], tels_step[0]
                        matcher_tx_bh = _MatcherRoundTx(matcher)
                        if nxt_tok < 0 or nxt_tok in self.tokenizer.stop_token_ids:
                            bh_stopped = True
                        else:
                            cand_ans_bh = list(answer_ids)
                            cand_ans_bh.append(nxt_tok)
                            staged_bh.append(nxt_tok)
                            if matcher_tx_bh.work is not None:
                                matcher_tx_bh.consume_token(nxt_tok)
                                if matcher_tx_bh.work.is_stopped():
                                    bh_stopped = True
                                else:
                                    ff_more = [
                                        int(t)
                                        for t in matcher_tx_bh.work.compute_ff_tokens()
                                        if int(t) not in self.tokenizer.stop_token_ids
                                    ]
                                    if ff_more and len(cand_ans_bh) < answer_max_tokens:
                                        rem = answer_max_tokens - len(cand_ans_bh)
                                        used_ff = ff_more[:rem]
                                        if used_ff:
                                            matcher_tx_bh.consume_tokens(used_ff)
                                            cand_ans_bh.extend(used_ff)
                                            staged_bh.extend(used_ff)
                                        if matcher_tx_bh.work.is_stopped():
                                            bh_stopped = True
                                        else:
                                            bh_next_pending = [nxt_tok] + used_ff
                                    else:
                                        bh_next_pending = [nxt_tok]
                            else:
                                bh_next_pending = [nxt_tok]

                            if not bh_stopped and len(cand_ans_bh) >= answer_max_tokens:
                                bh_stopped = True
                                bh_next_pending = []
                                if not (
                                    matcher_tx_bh.work is not None
                                    and matcher_tx_bh.work.is_stopped()
                                    and matcher_tx_bh.work.is_accepting()
                                ):
                                    bh_hit_max = True
                            elif not bh_stopped and (
                                len(cand_ans_bh) >= 24
                                and detect_catastrophic_token_loop(cand_ans_bh, decode_fn=_decode_tokens) is not None
                            ):
                                bh_stopped = True
                                bh_hit_max = True
                                bh_next_pending = []
                    except BaseException:
                        if matcher_tx_bh is not None:
                            matcher_tx_bh.rollback()
                        _restore_target_cache(cache, target_snap_bh)
                        raise

                    # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                    if matcher_tx_bh is not None:
                        matcher = matcher_tx_bh.commit()
                    max_lq_observed = max(max_lq_observed, k_span)
                    ff_jump_steps += bh_ff_jump_steps
                    ff_jump_tokens += bh_ff_jump_tokens
                    single_mask_fallbacks += step_fb
                    extra_k0_steps += 1
                    if nxt_tel is not None and telemetry is not None:
                        telemetry.append(nxt_tel)
                    if staged_bh:
                        answer_ids.extend(staged_bh)
                        history_ids.extend(staged_bh)
                        if keep_session:
                            _commit_suffix_tokens(staged_bh)
                    if bh_hit_max:
                        hit_max_tokens = True

                    if staged_bh:
                        yield staged_bh, None
                    if bh_stopped:
                        stopped_final = True
                        pending_tokens = []
                        break
                    pending_tokens = bh_next_pending
        finally:
            if suffix_drafter is not None and not keep_session:
                suffix_drafter.reset_session()
            total_k0 = int(router.k0_steps) + int(extra_k0_steps)
            run_stats: dict[str, Any] = {}
            if spec_backend is not None:
                run_stats.update(
                    {
                        "speculative": True,
                        "speculative_backend": spec_backend,
                        "cascade_enabled": bool(use_suffix_cascade_init),
                        "k0_steps": total_k0,
                        "spec_verify_calls": spec_verify_calls,
                        "total_draft_proposed": total_draft_proposed,
                        "total_draft_accepted": total_draft_accepted,
                        "suffix_rounds": int(router.suffix_verify_calls),
                        "suffix_drafted": int(router.suffix_proposed),
                        "suffix_accepted": int(router.suffix_accepted),
                        "mtp_rounds": int(router.mtp_verify_calls),
                        "mtp_drafted": int(router.mtp_proposed),
                        "mtp_accepted": int(router.mtp_accepted),
                        "hysteresis_suppressed_steps": int(router.hysteresis_suppressed_steps),
                        "transitions_suffix_to_mtp": int(router.transitions_suffix_to_mtp),
                        "transitions_mtp_to_suffix": int(router.transitions_mtp_to_suffix),
                        "mtp_catchup_calls": int(mtp_catchup.catchup_calls) if mtp_catchup is not None else 0,
                        "mtp_catchup_tokens": int(mtp_catchup.catchup_tokens) if mtp_catchup is not None else 0,
                        "mtp_auto_flushes": int(mtp_catchup.auto_flushes) if mtp_catchup is not None else 0,
                        "mtp_cache_resets": int(mtp_catchup.cache_resets) if mtp_catchup is not None else 0,
                        "max_lq_observed": int(max_lq_observed),
                        "max_suffix_lq_observed": int(max_suffix_lq_observed),
                        "circuit_breaker_tripped": bool(mtp_breaker is not None and mtp_breaker.tripped),
                        "breaker_handoff": bool(breaker_handoff),
                    }
                )
                if suffix_drafter is not None:
                    run_stats["suffix_memory_bytes"] = int(suffix_drafter.memory_bytes())
            if ff_jump_steps > 0:
                run_stats["ff_jump_steps"] = ff_jump_steps
                run_stats["ff_jump_tokens"] = ff_jump_tokens
            self.last_spec_stats = run_stats if run_stats else None
            if spec_stats is not None:
                if spec_backend is not None:
                    spec_stats["speculative"] = True
                    spec_stats["speculative_backend"] = spec_backend
                    spec_stats["cascade_enabled"] = bool(use_suffix_cascade_init)
                    spec_stats["k0_steps"] = int(spec_stats.get("k0_steps", 0)) + total_k0
                    spec_stats["spec_verify_calls"] = int(spec_stats.get("spec_verify_calls", 0)) + spec_verify_calls
                    spec_stats["total_draft_proposed"] = (
                        int(spec_stats.get("total_draft_proposed", 0)) + total_draft_proposed
                    )
                    spec_stats["total_draft_accepted"] = (
                        int(spec_stats.get("total_draft_accepted", 0)) + total_draft_accepted
                    )
                    spec_stats["suffix_rounds"] = int(spec_stats.get("suffix_rounds", 0)) + int(
                        router.suffix_verify_calls
                    )
                    spec_stats["suffix_drafted"] = int(spec_stats.get("suffix_drafted", 0)) + int(
                        router.suffix_proposed
                    )
                    spec_stats["suffix_accepted"] = int(spec_stats.get("suffix_accepted", 0)) + int(
                        router.suffix_accepted
                    )
                    spec_stats["mtp_rounds"] = int(spec_stats.get("mtp_rounds", 0)) + int(router.mtp_verify_calls)
                    spec_stats["mtp_drafted"] = int(spec_stats.get("mtp_drafted", 0)) + int(router.mtp_proposed)
                    spec_stats["mtp_accepted"] = int(spec_stats.get("mtp_accepted", 0)) + int(router.mtp_accepted)
                    spec_stats["hysteresis_suppressed_steps"] = int(
                        spec_stats.get("hysteresis_suppressed_steps", 0)
                    ) + int(router.hysteresis_suppressed_steps)
                    spec_stats["transitions_suffix_to_mtp"] = int(
                        spec_stats.get("transitions_suffix_to_mtp", 0)
                    ) + int(router.transitions_suffix_to_mtp)
                    spec_stats["transitions_mtp_to_suffix"] = int(
                        spec_stats.get("transitions_mtp_to_suffix", 0)
                    ) + int(router.transitions_mtp_to_suffix)
                    spec_stats["mtp_catchup_calls"] = int(spec_stats.get("mtp_catchup_calls", 0)) + (
                        int(mtp_catchup.catchup_calls) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_catchup_tokens"] = int(spec_stats.get("mtp_catchup_tokens", 0)) + (
                        int(mtp_catchup.catchup_tokens) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_auto_flushes"] = int(spec_stats.get("mtp_auto_flushes", 0)) + (
                        int(mtp_catchup.auto_flushes) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_cache_resets"] = int(spec_stats.get("mtp_cache_resets", 0)) + (
                        int(mtp_catchup.cache_resets) if mtp_catchup is not None else 0
                    )
                    spec_stats["max_lq_observed"] = max(int(spec_stats.get("max_lq_observed", 1)), int(max_lq_observed))
                    spec_stats["max_suffix_lq_observed"] = max(
                        int(spec_stats.get("max_suffix_lq_observed", 0)), int(max_suffix_lq_observed)
                    )
                    spec_stats["circuit_breaker_tripped"] = bool(
                        spec_stats.get("circuit_breaker_tripped", False)
                        or (mtp_breaker is not None and mtp_breaker.tripped)
                    )
                    spec_stats["breaker_handoff"] = bool(spec_stats.get("breaker_handoff", False) or breaker_handoff)
                    if suffix_drafter is not None:
                        spec_stats["suffix_memory_bytes"] = int(suffix_drafter.memory_bytes())
                if ff_jump_steps > 0:
                    spec_stats["ff_jump_steps"] = int(spec_stats.get("ff_jump_steps", 0)) + ff_jump_steps
                    spec_stats["ff_jump_tokens"] = int(spec_stats.get("ff_jump_tokens", 0)) + ff_jump_tokens

        if len(answer_ids) >= answer_max_tokens and not (
            matcher is not None and matcher.is_stopped() and matcher.is_accepting()
        ):
            hit_max_tokens = True

        if fallback_counter is not None:
            fallback_counter[0] += single_mask_fallbacks

        yield [], self._finalize_item(
            prompt_tokens=len(prompt_ids),
            answer_ids=answer_ids,
            reasoning_text=reasoning_text,
            hit_max_tokens=hit_max_tokens,
            schema_obj=schema_obj,
            telemetry=telemetry,
        )

    def _decode_single(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        gram: GrammarHelper | None,
        schema_obj: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int | None = None,
        thinking_budget: int,
        bound_answer_to_total: bool = False,
        speculative: bool | None,
        collect_telemetry: bool,
        inputs_embeds: mx.array | None = None,
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        fallback_counter: list[int] | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        allow_session_suffix: bool = True,
        prefix_profile: str = "auto",
        spec_stats: dict[str, Any] | None = None,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
    ) -> GenerationItem:
        final_item: GenerationItem | None = None
        for _toks, item in self._iter_decode_single(
            prompt_ids,
            prefix_snap=prefix_snap,
            suffix_ids=suffix_ids,
            gram=gram,
            schema_obj=schema_obj,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            thinking_budget=thinking_budget,
            bound_answer_to_total=bound_answer_to_total,
            speculative=speculative,
            collect_telemetry=collect_telemetry,
            inputs_embeds=inputs_embeds,
            rope_trig=rope_trig,
            rope_offset_delta=rope_offset_delta,
            fallback_counter=fallback_counter,
            session_drafter=session_drafter,
            session_id=session_id,
            allow_ff_jump=allow_ff_jump,
            allow_session_suffix=allow_session_suffix,
            prefix_profile=prefix_profile,
            spec_stats=spec_stats,
            suffix_cascade=suffix_cascade,
            suffix_max_draft_k=suffix_max_draft_k,
            suffix_min_match_len=suffix_min_match_len,
            cascade_hysteresis_k0=cascade_hysteresis_k0,
            max_pending_catchup=max_pending_catchup,
            suffix_excluded_ids=suffix_excluded_ids,
            mtp_exact_catchup=mtp_exact_catchup,
        ):
            if item is not None:
                final_item = item
        assert final_item is not None
        return final_item

    def _decode_wave_batched(
        self,
        wave_prompt_ids: list[list[int]],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        wave_suffix_ids: list[list[int]],
        grammars: list[GrammarHelper | None],
        schema_objs: list[dict[str, Any] | None],
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        slot_seeds: Sequence[int | None] | None = None,
        collect_telemetry: bool,
        compact_active: bool = True,
        fallback_counter: list[int] | None = None,
    ) -> list[GenerationItem]:
        """Right-padded batched prefill + multi-token FF + active-row `lm_head` decode wave (`B >= 2`, zero pad leakage)."""
        b_sz = len(wave_prompt_ids)
        rngs = [
            np.random.default_rng(int(slot_seeds[i])) if (slot_seeds is not None and slot_seeds[i] is not None) else None
            for i in range(b_sz)
        ]
        pad_id = self.tokenizer.eos_token_id
        matchers = [g.new_matcher() if g is not None else None for g in grammars]
        ans_ids: list[list[int]] = [[] for _ in range(b_sz)]
        tels: list[list[dict[str, float]] | None] = [
            ([] if collect_telemetry else None) for _ in range(b_sz)
        ]
        done = [False] * b_sz
        hit_max = [False] * b_sz

        # Fold each slot's deterministic `upfront_ff` directly into its prefill suffix (saves 1 forward + 1 lm_head!)
        aug_sufs: list[list[int]] = []
        for i in range(b_sz):
            g = grammars[i]
            m = matchers[i]
            up_clean: list[int] = []
            hit_stop_up = False
            if g is not None and g.upfront_ff:
                for t in g.upfront_ff:
                    ti = int(t)
                    if ti in self.tokenizer.stop_token_ids:
                        hit_stop_up = True
                        break
                    up_clean.append(ti)
            if len(up_clean) >= max_tokens:
                ans_ids[i] = up_clean[:max_tokens]
                done[i] = True
                is_done_ok = len(up_clean) == max_tokens and (
                    hit_stop_up or (m is not None and m.is_stopped() and m.is_accepting())
                )
                hit_max[i] = not is_done_ok
                aug_sufs.append(list(wave_suffix_ids[i]))
            elif hit_stop_up or (m is not None and m.is_stopped()):
                ans_ids[i] = up_clean
                done[i] = True
                aug_sufs.append(list(wave_suffix_ids[i]))
            else:
                ans_ids[i] = list(up_clean)
                aug_sufs.append(list(wave_suffix_ids[i]) + up_clean)

        if all(done):
            return [
                self._finalize_item(
                    prompt_tokens=len(wave_prompt_ids[i]),
                    answer_ids=ans_ids[i],
                    reasoning_text=None,
                    hit_max_tokens=hit_max[i],
                    schema_obj=schema_objs[i],
                    telemetry=tels[i],
                )
                for i in range(b_sz)
            ]

        suf_lens = [len(s) for s in aug_sufs]
        min_suf = min(suf_lens)
        max_suf = max(suf_lens)
        any_ragged = any(sl < max_suf for sl in suf_lens)
        padded_suf = [s + [pad_id] * (max_suf - len(s)) for s in aug_sufs]

        lcp_len = len(prefix_snap.prefix_tokens) if prefix_snap is not None else 0
        est_ctx = lcp_len + max_suf + max_tokens + 64
        kv_alloc = max(256, min(512, est_ctx))
        use_kvi8 = self._resolve_kv_i8(b_sz, est_ctx)
        sketch_kw = self._kv_sketch_kwargs(b_sz)
        if prefix_snap is not None:
            if sketch_kw:
                sketch_kw["kv_sketch_profile"] = self.model._kv_sketch_rope_profile()
            cache = restore_hybrid_cache(
                prefix_snap, batch_size=b_sz, kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw
            )
        else:
            cache = self.model.make_cache(kv_step=kv_alloc, kv_i8=use_kvi8, batch_size=b_sz, **sketch_kw)

        # Right-padded suffixes stay contiguous with `LCP[-3:]` (`0` conv1d boundary corruption, `"causal"` SDPA!)
        if any_ragged:
            valid_2d = np.zeros((b_sz, max_suf, 1), dtype=np.float32)
            for i, sl in enumerate(suf_lens):
                valid_2d[i, :sl, 0] = 1.0
            valid_scale: mx.array | None = mx.array(valid_2d, dtype=mx.bfloat16)
            valid_lens_mx: mx.array | None = mx.array(suf_lens, dtype=mx.int32)
        else:
            valid_scale = None
            valid_lens_mx = None

        if max_suf <= 512:
            inp = mx.array(padded_suf, dtype=mx.int32)
            h = self.model.forward_hidden(
                inp,
                cache,
                valid_token_scale=valid_scale,
                valid_lengths=valid_lens_mx,
                attn_mask="causal",
                rope_trig=None,
            )
            if any_ragged:
                last_idx = mx.array([sl - 1 for sl in suf_lens], dtype=mx.int32)
                cur_h = mx.take_along_axis(h, last_idx[:, None, None], axis=1)[:, 0, :]
            else:
                cur_h = h[:, -1, :]
        else:
            # Chunked 512-token wave prefill bounds `S > 2048` peak intermediate RAM while capturing exact last-token `h[i]`.
            slot_cur_h: list[mx.array | None] = [None] * b_sz
            for c0 in range(0, max_suf, 512):
                c1 = min(max_suf, c0 + 512)
                inp_c = mx.array([row[c0:c1] for row in padded_suf], dtype=mx.int32)
                chunk_has_pad = any_ragged and (c1 > min_suf)
                v_scale_c = valid_scale[:, c0:c1, :] if (chunk_has_pad and valid_scale is not None) else None
                v_lens_c = (
                    mx.array([max(0, min(sl - c0, c1 - c0)) for sl in suf_lens], dtype=mx.int32)
                    if chunk_has_pad
                    else None
                )
                ch_h = self.model.forward_hidden(
                    inp_c,
                    cache,
                    valid_token_scale=v_scale_c,
                    valid_lengths=v_lens_c,
                    attn_mask="causal",
                    rope_trig=None,
                )
                mx.eval(ch_h)  # guard: allow-eval
                for i, sl in enumerate(suf_lens):
                    pos_i = max(0, sl - 1)
                    if c0 <= pos_i < c1:
                        slot_cur_h[i] = ch_h[i, pos_i - c0, :]
            cur_h = mx.stack([slot_cur_h[i] for i in range(b_sz)], axis=0)  # type: ignore[misc]

        true_pos = [lcp_len + sl for sl in suf_lens]
        kv_cursor = lcp_len + max_suf
        live_rows = list(range(b_sz))
        any_ragged_live = any_ragged
        suf_end_arr = (
            mx.array([lcp_len + suf_lens[w_i] for w_i in live_rows], dtype=mx.int32)[:, None, None, None]
            if any_ragged_live
            else None
        )
        pending_q: list[list[int]] = [[] for _ in range(b_sz)]
        wave_mask_fallbacks = 0
        def _decode_tokens(tids: Sequence[int]) -> str:
            return self.tokenizer.decode(tids)

        for _step in range(max_tokens + 1):
            cur_b = len(live_rows)
            need_rows: list[int] = []
            for r in range(cur_b):
                w_i = live_rows[r]
                if done[w_i] or pending_q[w_i]:
                    continue
                m = matchers[w_i]
                if len(ans_ids[w_i]) >= max_tokens:
                    done[w_i] = True
                    hit_max[w_i] = not (m is not None and m.is_stopped() and m.is_accepting())
                    continue
                if m is not None and m.is_stopped():
                    done[w_i] = True
                    continue
                need_rows.append(r)

            picked_tid, picked_tel, step_fb = self._select_tokens_from_hidden(
                cur_h,
                need_rows,
                cur_b,
                matchers=[matchers[w_i] for w_i in live_rows],
                grammars=[grammars[w_i] for w_i in live_rows],
                recent_tokens_by_row=[ans_ids[w_i] for w_i in live_rows],
                rngs=[rngs[w_i] for w_i in live_rows],
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=True,
                collect_telemetry=collect_telemetry,
            )
            wave_mask_fallbacks += step_fb

            for r in need_rows:
                w_i = live_rows[r]
                m = matchers[w_i]
                tid = picked_tid[r]
                tel = picked_tel[r]
                if tel is not None and tels[w_i] is not None:
                    tels[w_i].append(tel)  # type: ignore[union-attr]
                if tid in self.tokenizer.stop_token_ids:
                    done[w_i] = True
                    continue
                ans_ids[w_i].append(tid)

                if m is not None:
                    m.consume_token(tid)
                    if m.is_stopped():
                        done[w_i] = True
                        continue
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    ff_clean: list[int] = []
                    stopped_by_ff = False
                    for ft in m.compute_ff_tokens():
                        fti = int(ft)
                        if fti in self.tokenizer.stop_token_ids:
                            stopped_by_ff = True
                            break
                        if len(ans_ids[w_i]) + len(ff_clean) >= max_tokens:
                            break
                        ff_clean.append(fti)
                    if ff_clean:
                        m.consume_tokens(ff_clean)
                        ans_ids[w_i].extend(ff_clean)
                    if stopped_by_ff or m.is_stopped():
                        done[w_i] = True
                        continue
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    if (
                        len(ans_ids[w_i]) >= 24
                        and detect_catastrophic_token_loop(ans_ids[w_i], decode_fn=_decode_tokens) is not None
                    ):
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    pending_q[w_i] = [tid] + ff_clean
                else:
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    if (
                        len(ans_ids[w_i]) >= 24
                        and detect_catastrophic_token_loop(ans_ids[w_i], decode_fn=_decode_tokens) is not None
                    ):
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    pending_q[w_i] = [tid]

            alive_r = [r for r, w_i in enumerate(live_rows) if not done[w_i]]
            if not alive_r:
                break

            if compact_active and cur_b >= 4 and len(alive_r) < cur_b:
                if len(alive_r) <= (cur_b * 5) // 8 or (cur_b - len(alive_r)) >= 4:
                    compact_hybrid_cache(cache, alive_r)
                    live_rows = [live_rows[r] for r in alive_r]
                    cur_b = len(live_rows)
                    alive_r = list(range(cur_b))
                    any_ragged_live = any(suf_lens[w_i] < max_suf for w_i in live_rows)
                    suf_end_arr = (
                        mx.array([lcp_len + suf_lens[w_i] for w_i in live_rows], dtype=mx.int32)[:, None, None, None]
                        if any_ragged_live
                        else None
                    )

            # Advance `step_w >= 1` common queued tokens across all alive slots in a single forward pass!
            step_w = min(len(pending_q[live_rows[r]]) for r in alive_r)
            step_rows: list[list[int]] = []
            for r in range(cur_b):
                w_i = live_rows[r]
                if done[w_i]:
                    step_rows.append([pad_id] * step_w)
                else:
                    step_rows.append(pending_q[w_i][:step_w])
                    del pending_q[w_i][:step_w]

            step_inp = mx.array(step_rows, dtype=mx.int32)
            kv_prev = kv_cursor
            kv_now = kv_prev + step_w
            kv_cursor = kv_now

            has_ragged_qcache = any(
                isinstance(c, GrowingKVCache) and c._qcache is not None and c._qcache.row_ends is not None
                for c in cache
            )
            step_valid_lens: mx.array | None = None
            if has_ragged_qcache:
                p_mat = np.array([true_pos[w_i] for w_i in live_rows], dtype=np.int32)[:, None] + np.arange(step_w, dtype=np.int32)[None, :]
                r_trig_s: tuple[mx.array, mx.array] | None = self.model.precompute_rope_trig(mx.array(p_mat, dtype=mx.int32))
                d_mask_s: str | mx.array = "causal"
                if len(alive_r) < cur_b:
                    step_valid_lens = mx.array(
                        [0 if done[live_rows[r]] else step_w for r in range(cur_b)],
                        dtype=mx.int32,
                    )
            elif any_ragged_live:
                assert suf_end_arr is not None
                p_mat = np.array([true_pos[w_i] for w_i in live_rows], dtype=np.int32)[:, None] + np.arange(step_w, dtype=np.int32)[None, :]
                r_trig_s = self.model.precompute_rope_trig(mx.array(p_mat, dtype=mx.int32))
                k_pos = mx.arange(kv_now, dtype=mx.int32)[None, None, None, :]
                in_pad = (k_pos >= suf_end_arr) & (k_pos < (lcp_len + max_suf))
                if step_w == 1:
                    allow = ~in_pad
                else:
                    q_kv = mx.arange(step_w, dtype=mx.int32)[None, None, :, None] + kv_prev
                    allow = (~in_pad) & (k_pos <= q_kv)
                d_mask_s = mx.where(
                    allow, mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16)
                )
            else:
                r_trig_s = None
                d_mask_s = "causal"

            v_scale_s = (
                mx.array([[[0.0] if done[live_rows[r]] else [1.0]] * step_w for r in range(cur_b)], dtype=mx.bfloat16)
                if len(alive_r) < cur_b
                else None
            )
            sh = self.model.forward_hidden(
                step_inp,
                cache,
                valid_token_scale=v_scale_s,
                valid_lengths=step_valid_lens,
                attn_mask=d_mask_s,
                rope_trig=r_trig_s,
            )
            cur_h = sh[:, -1, :]
            for w_i in live_rows:
                if not done[w_i]:
                    true_pos[w_i] += step_w

        if fallback_counter is not None:
            fallback_counter[0] += wave_mask_fallbacks

        return [
            self._finalize_item(
                prompt_tokens=len(wave_prompt_ids[i]),
                answer_ids=ans_ids[i],
                reasoning_text=None,
                hit_max_tokens=hit_max[i],
                schema_obj=schema_objs[i],
                telemetry=tels[i],
            )
            for i in range(b_sz)
        ]

    def generate_batch(
        self,
        prompts: Sequence[PromptInput],
        *,
        use_chat_template: bool = True,
        fim_suffix: str | None = None,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        json_schemas: Sequence[str | Mapping[str, Any] | None] | None = None,
        per_doc_grammars: Sequence[str | Mapping[str, Any] | GrammarHelper | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        batch_size: int | None = None,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        compact_active: bool = True,
        max_pad_ratio: float | None = 1.8,
        max_wave_tokens: int | None = None,
        rolling: bool | str = "auto",
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        **_ignored_kwargs: Any,
    ) -> GenerationBatchResult:
        """Generate structured or free-text completions over a batch of prompts with LCP hybrid caching."""
        _normalize_suffix_cascade(suffix_cascade)
        _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if fim_suffix is not None:
            if not isinstance(fim_suffix, str):
                raise ValueError("suffix must be a string")
            use_chat_template = False
        if not use_chat_template:
            if images is not None or system_prompt or not all(isinstance(p, str) for p in prompts):
                raise ValueError("Raw completions require plain text prompts")
            enable_thinking = False
            thinking_budget_tokens = 0
        n_docs = len(prompts)
        if per_doc_grammars is not None and len(per_doc_grammars) != n_docs:
            raise ValueError(f"per_doc_grammars len {len(per_doc_grammars)} != prompts len {n_docs}")
        if per_doc_grammars is None and json_schemas is not None and len(json_schemas) != n_docs:
            raise ValueError(f"json_schemas len {len(json_schemas)} != prompts len {n_docs}")
        if images is not None and len(images) != n_docs:
            raise ValueError(f"images len {len(images)} != prompts len {n_docs}")

        if not prompts:
            with self._engine_lock(), self._no_active_stream_scope("generate_batch"):
                return GenerationBatchResult(
                    items=[],
                    stats={
                        "docs": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "mask_fallbacks": 0,
                        "elapsed_sec": 0.0,
                    },
                )

        t0 = time.perf_counter()
        eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
        eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
            max_tokens=int(max_tokens),
            enable_thinking=eff_think,
            thinking_budget_tokens=thinking_budget_tokens,
            default_thinking_budget=self.default_thinking_budget,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
        )
        use_two_phase = eff_budget > 0

        norm_images: list[list[Any]] | None = None
        if images is not None:

            def _norm_item_images(raw: Any) -> list[Any]:
                if raw is None:
                    return []
                if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, np.ndarray)):
                    return list(raw)
                return [raw]

            norm_images = [_norm_item_images(x) for x in images]

        extra_stats: dict[str, Any] = {}
        if bound_answer_to_total:
            extra_stats["auto_answer_reserve"] = True
            extra_stats["thinking_budget"] = eff_budget
        with self._engine_lock(), self._no_active_stream_scope("generate_batch"), self._proud_batch_scope(
            enable_thinking=bool(eff_think or use_two_phase),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            grammars: list[GrammarHelper | None] = []
            schema_objs: list[dict[str, Any] | None] = []
            if per_doc_grammars is not None:
                for g_spec in per_doc_grammars:
                    if g_spec is None:
                        grammars.append(None)
                        schema_objs.append(None)
                    elif isinstance(g_spec, GrammarHelper):
                        grammars.append(g_spec)
                        schema_objs.append(g_spec.schema_obj)
                    else:
                        gh = self._get_grammar_helper(g_spec, whitespace_flexible)
                        grammars.append(gh)
                        schema_objs.append(gh.schema_obj)
            else:
                per_item_schemas: list[str | Mapping[str, Any] | None] = (
                    list(json_schemas) if json_schemas is not None else [json_schema] * n_docs
                )
                for sch in per_item_schemas:
                    if sch is None:
                        grammars.append(None)
                        schema_objs.append(None)
                    else:
                        eff_sch = (
                            inject_reasoning_prefix_property(sch, field_name=reasoning_prefix_field)
                            if reasoning_prefix_field
                            else sch
                        )
                        gh = self._get_grammar_helper(eff_sch, whitespace_flexible)
                        grammars.append(gh)
                        schema_objs.append(gh.schema_obj)
            base_wave_bs = int(batch_size) if batch_size is not None else min(n_docs, self.default_max_b_slots)
            eff_wave_bs = self._memory_governor.adapt(
                max(1, base_wave_bs),
                base_cache_limit_mb=self._mlx_cache_limit_mb,
                apply_mlx=True,
            ).b_slots
            results: list[GenerationItem | None] = [None] * n_docs
            max_lcp_seen = 0
            fb_counter = [0]
            cascade_kw: dict[str, Any] = {
                "suffix_cascade": suffix_cascade,
                "suffix_max_draft_k": suffix_max_draft_k,
                "suffix_min_match_len": suffix_min_match_len,
                "cascade_hysteresis_k0": cascade_hysteresis_k0,
                "max_pending_catchup": max_pending_catchup,
                "suffix_excluded_ids": suffix_excluded_ids,
                "mtp_exact_catchup": bool(mtp_exact_catchup),
            }

            if norm_images is not None:
                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    for idx in range(n_docs):
                        seed_i = (int(seed) + idx) if seed is not None else None
                        if norm_images[idx]:
                            p_ids, inp_emb, r_trig, r_delta = self._prepare_multimodal_prefill(
                                prompts[idx],
                                norm_images[idx],
                                system_prompt=system_prompt,
                                enable_thinking=use_two_phase,
                            )
                            results[idx] = self._decode_single(
                                p_ids,
                                prefix_snap=None,
                                suffix_ids=[],
                                gram=grammars[idx],
                                schema_obj=schema_objs[idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=seed_i,
                                thinking_budget=eff_budget,
                                bound_answer_to_total=bound_answer_to_total,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                inputs_embeds=inp_emb,
                                rope_trig=r_trig,
                                rope_offset_delta=r_delta,
                                fallback_counter=fb_counter,
                                session_drafter=(session_drafter if n_docs == 1 else None),
                                session_id=(session_id if n_docs == 1 else None),
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                spec_stats=(extra_stats if n_docs == 1 else None),
                                **cascade_kw,
                            )
                        else:
                            enc_i = self.tokenizer.encode_chat(
                                prompts[idx],
                                system_prompt=system_prompt,
                                enable_thinking=use_two_phase,
                            )
                            results[idx] = self._decode_single(
                                enc_i,
                                prefix_snap=None,
                                suffix_ids=enc_i,
                                gram=grammars[idx],
                                schema_obj=schema_objs[idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=seed_i,
                                thinking_budget=eff_budget,
                                bound_answer_to_total=bound_answer_to_total,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                fallback_counter=fb_counter,
                                session_drafter=(session_drafter if n_docs == 1 else None),
                                session_id=(session_id if n_docs == 1 else None),
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                spec_stats=(extra_stats if n_docs == 1 else None),
                                **cascade_kw,
                            )
                else:
                    has_any_images = any(bool(xs) for xs in norm_images)
                    vis = self._ensure_vision_model() if has_any_images else None
                    img_pad_id, vis_start_id, vis_end_id, user_hdr_ids, nl_ids = self._mm_special_ids()
                    if img_pad_id is None:
                        raise ValueError("Tokenizer is missing `<|image_pad|>` token required for multimodal prompts")

                    def _mm_prompt_builder(item_idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
                        return self._expand_multimodal_prompt_ids(
                            prompts[item_idx],
                            vis_counts,
                            system_prompt=system_prompt,
                            enable_thinking=False,
                            img_pad_id=int(img_pad_id),
                            vis_start_id=vis_start_id,
                            vis_end_id=vis_end_id,
                            user_hdr_ids=user_hdr_ids,
                            nl_ids=nl_ids,
                        )

                    old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
                    mm_items, extra_stats = batched_multimodal_generate(
                        lm=self.model,
                        vision_model=vis,
                        tokenizer=self.tokenizer,
                        images_per_item=norm_images,
                        prompt_builder=_mm_prompt_builder,
                        image_token_id=int(img_pad_id),
                        new_to_old=self._new_to_old,
                        old_to_new=old_to_new,
                        grammars=grammars,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        slot_seeds=[(int(seed) + i) if seed is not None else None for i in range(n_docs)],
                        repeat_penalty=True,
                        collect_telemetry=collect_telemetry,
                        batch_size=eff_wave_bs,
                        kv_step=512,
                        kv_i8_resolver=self._resolve_kv_i8,
                        compact_active=compact_active,
                        max_pad_ratio=max_pad_ratio,
                        max_wave_tokens=max_wave_tokens,
                        stop_ids=self.tokenizer.stop_token_ids,
                        pad_token_id=self.tokenizer.eos_token_id,
                        prefill_chunk_size=512,
                    )
                    for idx, mm_res in enumerate(mm_items):
                        results[idx] = self._finalize_item(
                            prompt_tokens=mm_res.prompt_tokens,
                            answer_ids=mm_res.generated_ids,
                            reasoning_text=None,
                            hit_max_tokens=mm_res.hit_max_tokens,
                            schema_obj=schema_objs[idx],
                            telemetry=mm_res.telemetry,
                        )
            else:
                if fim_suffix is not None:
                    encoded = [self.tokenizer.encode_infill(p, fim_suffix) for p in prompts]
                elif not use_chat_template:
                    encoded = [self.tokenizer.encode(p) for p in prompts]
                else:
                    encoded = [
                        self.tokenizer.encode_chat(p, system_prompt=system_prompt, enable_thinking=use_two_phase)
                        for p in prompts
                    ]

                sys_prefix_ids: list[int] = (
                    self.tokenizer.encode(
                        f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
                        add_special_tokens=False,
                    )
                    if system_prompt and all(isinstance(p, str) for p in prompts)
                    else []
                )

                min_roll_docs = 2 if rolling is True else 16
                roll_b = (
                    min(eff_wave_bs, 32)
                    if (not self._is_low_ram and batch_size is None)
                    else eff_wave_bs
                )
                roll_req = rolling is True or (
                    isinstance(rolling, str)
                    and rolling.strip().lower() == "auto"
                    and _ENABLE_ROLLING_AUTO
                    and self._rolling_auto_host
                    and roll_b >= _ROLLING_AUTO_MIN_B
                )
                max_roll_pf = max((len(e) for e in encoded), default=0)
                eff_roll_cap = max(128, max_roll_pf + int(max_tokens) + 16)
                # Rolling slots hold BF16 KV only. When `B_slots x Cap` crosses the KV-pressure cutoff, shrink
                # `B_slots` until BF16 fits instead of silently dropping to static waves (recorded below).
                roll_b_requested = roll_b
                if roll_req and roll_b >= 2 and self._resolve_kv_i8(roll_b, eff_roll_cap) != "bf16":
                    while roll_b > 2 and self._resolve_kv_i8(roll_b, eff_roll_cap) != "bf16":
                        roll_b -= 1
                if roll_req and rolling is not True and (
                    not _ROLLING_AUTO_MIN_B <= roll_b <= _ROLLING_AUTO_MAX_B or n_docs < min_roll_docs
                ):
                    roll_req, roll_b = False, roll_b_requested  # `auto` stays inside the measured region
                can_roll = (
                    roll_req
                    and n_docs >= min_roll_docs
                    and roll_b >= 2
                    and not use_two_phase
                    and self._resolve_kv_i8(roll_b, eff_roll_cap) == "bf16"
                )
                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    extra_stats["decode_path"] = "sequential"
                elif can_roll:
                    extra_stats["decode_path"] = "rolling" if roll_b == roll_b_requested else "rolling_b_reduced_for_kv"
                    extra_stats["rolling_b_slots"] = roll_b
                elif roll_req:
                    extra_stats["decode_path"] = "static_fallback"
                else:
                    extra_stats["decode_path"] = "static"

                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    b1_snap: HybridPrefixSnapshot | None = None
                    if (
                        (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None)
                        and len(sys_prefix_ids) >= 32
                        and all(len(enc) > len(sys_prefix_ids) and enc[: len(sys_prefix_ids)] == sys_prefix_ids for enc in encoded)
                    ):
                        b1_snap = self._lookup_or_build_prefix(sys_prefix_ids)
                        max_lcp_seen = len(sys_prefix_ids)
                    for idx in range(n_docs):
                        suf_i = encoded[idx][len(sys_prefix_ids) :] if b1_snap is not None else encoded[idx]
                        results[idx] = self._decode_single(
                            encoded[idx],
                            # Cache full chunks on the first keystroke. Keep normal disk admission.
                            prefix_profile="interactive" if not use_chat_template and n_docs == 1 else "auto",
                            prefix_snap=b1_snap,
                            suffix_ids=suf_i,
                            gram=grammars[idx],
                            schema_obj=schema_objs[idx],
                            max_tokens=int(max_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            seed=(int(seed) + idx if seed is not None else None),
                            thinking_budget=eff_budget,
                            bound_answer_to_total=bound_answer_to_total,
                            speculative=speculative,
                            collect_telemetry=collect_telemetry,
                            fallback_counter=fb_counter,
                            session_drafter=(session_drafter if n_docs == 1 else None),
                            session_id=(session_id if n_docs == 1 else None),
                            allow_ff_jump=bool(allow_ff_jump),
                            allow_session_suffix=(n_docs == 1),
                            spec_stats=(extra_stats if n_docs == 1 else None),
                            **cascade_kw,
                        )
                elif can_roll:
                    roll_pfx_cache: list[DeltaSlotCache | GrowingKVCache] | None = None
                    roll_pfx_len = 0
                    if (
                        (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None)
                        and len(sys_prefix_ids) >= 32
                        and any(len(enc) > len(sys_prefix_ids) and enc[: len(sys_prefix_ids)] == sys_prefix_ids for enc in encoded)
                    ):
                        roll_snap = self._lookup_or_build_prefix(sys_prefix_ids, sightings=n_docs)
                        if roll_snap is not None:
                            roll_pfx_len = len(sys_prefix_ids)
                            max_lcp_seen = max(max_lcp_seen, roll_pfx_len)
                            roll_pfx_cache = restore_hybrid_cache(
                                roll_snap, batch_size=1, kv_step=eff_roll_cap, kv_i8="bf16"
                            )

                    def _roll_prefix_restore(
                        full_ids: Sequence[int], rcache: RollingHybridCache, slot_id: int
                    ) -> int:
                        if (
                            roll_pfx_cache is not None
                            and roll_pfx_len > 0
                            and len(full_ids) > roll_pfx_len
                            and list(full_ids[:roll_pfx_len]) == sys_prefix_ids
                        ):
                            return rcache.restore_slot_from_hybrid_cache(slot_id, roll_pfx_cache)
                        return 0

                    all_share_roll_pfx = (
                        roll_pfx_cache is not None
                        and roll_pfx_len > 0
                        and roll_b > 1
                        and all(
                            len(enc) > roll_pfx_len and list(enc[:roll_pfx_len]) == sys_prefix_ids
                            for enc in encoded
                        )
                    )
                    roll_items, roll_stats = run_qwen3_decode_rolling(
                        self.model,
                        self.tokenizer,
                        encoded,
                        grammars,
                        schema_objs,
                        self._finalize_item,
                        self._select_tokens_from_hidden,
                        B_slots=roll_b,
                        Cap=eff_roll_cap,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        slot_seeds=[(int(seed) + i) if seed is not None else None for i in range(n_docs)],
                        gdn_state_mode="auto",
                        collect_telemetry=collect_telemetry,
                        prefill_chunk_size=512,
                        prefix_restore_fn=_roll_prefix_restore if roll_pfx_cache is not None else None,
                        shared_prefix_cache=roll_pfx_cache if all_share_roll_pfx else None,
                    )
                    for idx, item in enumerate(roll_items):
                        results[idx] = item
                    extra_stats["rolling"] = True
                    extra_stats["rolling_stats"] = roll_stats
                    extra_stats["mask_fallbacks"] = int(roll_stats.get("mask_fallbacks", 0) or 0)
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                else:
                    # Bucket by prompt length (`128`-tok buckets) first to bound ragged pad waste across mixed-schema batches,
                    # then group identical GrammarHelper instances inside each length bucket so FF steps align cleanly.
                    order = sorted(
                        range(n_docs),
                        key=lambda i: (len(encoded[i]) // 128, 0 if grammars[i] is None else id(grammars[i]), len(encoded[i])),
                    )
                    cursor = 0
                    for _wave in range(n_docs):
                        if cursor >= n_docs:
                            break
                        cur_bs = self._memory_governor.adapt(
                            eff_wave_bs,
                            base_cache_limit_mb=self._mlx_cache_limit_mb,
                            apply_mlx=True,
                        ).b_slots
                        apply_pad_ratio = any(
                            len(encoded[i]) > 512 for i in order[cursor : cursor + max(1, cur_bs)]
                        )
                        packed = pack_length_waves(
                            order[cursor:],
                            lambda idx: len(encoded[idx]),
                            max(1, cur_bs),
                            max_pad_ratio=(max_pad_ratio if apply_pad_ratio else None),
                            max_wave_tokens=max_wave_tokens,
                        )
                        chunk_idx = packed[0] if packed else order[cursor : cursor + 1]
                        cursor += len(chunk_idx)
                        if len(chunk_idx) == 1:
                            i0 = chunk_idx[0]
                            b1_s = (
                                self._lookup_or_build_prefix(sys_prefix_ids)
                                if (
                                    (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None)
                                    and len(sys_prefix_ids) >= 32
                                    and len(encoded[i0]) > len(sys_prefix_ids)
                                    and encoded[i0][: len(sys_prefix_ids)] == sys_prefix_ids
                                )
                                else None
                            )
                            if b1_s is not None:
                                max_lcp_seen = max(max_lcp_seen, len(sys_prefix_ids))
                            results[i0] = self._decode_single(
                                encoded[i0],
                                prefix_snap=b1_s,
                                suffix_ids=encoded[i0][len(sys_prefix_ids) :] if b1_s is not None else encoded[i0],
                                gram=grammars[i0],
                                schema_obj=schema_objs[i0],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=(int(seed) + i0 if seed is not None else None),
                                thinking_budget=0,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                fallback_counter=fb_counter,
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                **cascade_kw,
                            )
                        else:
                            wave_encs = [encoded[i] for i in chunk_idx]
                            w_lcp, w_sufs = split_lcp_ids(wave_encs, min_lcp=32)
                            w_snap = (
                                self._lookup_or_build_prefix(w_lcp, sightings=len(wave_encs))
                                if (w_lcp and (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None))
                                else None
                            )
                            if w_snap is None and w_lcp:
                                w_sufs = wave_encs
                            elif w_snap is not None:
                                max_lcp_seen = max(max_lcp_seen, len(w_lcp))
                            wave_items = self._decode_wave_batched(
                                wave_encs,
                                prefix_snap=w_snap,
                                wave_suffix_ids=w_sufs,
                                grammars=[grammars[i] for i in chunk_idx],
                                schema_objs=[schema_objs[i] for i in chunk_idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                slot_seeds=[(int(seed) + i) if seed is not None else None for i in chunk_idx],
                                collect_telemetry=collect_telemetry,
                                compact_active=compact_active,
                                fallback_counter=fb_counter,
                            )
                            for i, it in zip(chunk_idx, wave_items):
                                results[i] = it
                        if cursor < n_docs and hasattr(mx, "clear_cache"):
                            mx.clear_cache()

        elapsed = time.perf_counter() - t0
        final_items = [r for r in results if r is not None]
        total_prompt = sum(it.prompt_tokens for it in final_items)
        total_comp = sum(it.completion_tokens for it in final_items)
        total_mask_fallbacks = fb_counter[0] + int(extra_stats.get("mask_fallbacks", 0) or 0)
        stats: dict[str, Any] = {
            "docs": n_docs,
            "lcp_tokens": max_lcp_seen,
            "prefix_tree_reused_tokens": int(self.prefix_tree.reused_tokens) if self.prefix_tree is not None else 0,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "mask_fallbacks": total_mask_fallbacks,
            "elapsed_sec": round(elapsed, 4),
            "docs_per_sec": round(n_docs / max(elapsed, 1e-9), 3),
            "decode_tok_s": round(total_comp / max(elapsed, 1e-9), 2),
            "mode": mode or self.default_mode,
        }
        if extra_stats:
            stats.update(extra_stats)
        pds = getattr(self, "prefix_disk_store", None)
        if pds is not None:
            stats["prefix_disk"] = pds.stats()
        return GenerationBatchResult(items=final_items, stats=stats)

    def _ensure_vision_model(self) -> Any:
        if self._vision_model is None:
            if self.model_dir is None:
                raise ValueError(
                    "Multimodal image inputs require a model checkpoint directory (`model_dir`) with `vision_config`"
                )
            cfg_p = Path(self.model_dir) / "config.json"
            if not cfg_p.is_file():
                raise ValueError(f"Checkpoint config.json missing in {self.model_dir}")
            raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if "vision_config" not in raw_cfg:
                raise ValueError(
                    f"Checkpoint {self.model_dir} is text-only (missing 'vision_config' in config.json)"
                )
            from fast_shared.qwen35_vision import FastQwen35VisionModel

            self._vision_model = FastQwen35VisionModel.from_pretrained(self.model_dir, dtype=mx.bfloat16)
        return self._vision_model

    def _mm_special_ids(self) -> tuple[int | None, int | None, int | None, list[int], list[int]]:
        bt = self.tokenizer.backend_tokenizer
        return (
            bt.token_to_id("<|image_pad|>"),
            bt.token_to_id("<|vision_start|>"),
            bt.token_to_id("<|vision_end|>"),
            self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False),
            self.tokenizer.encode("\n", add_special_tokens=False),
        )

    def _expand_multimodal_prompt_ids(
        self,
        prompt: PromptInput,
        vis_token_counts: Sequence[int],
        *,
        system_prompt: str | None,
        enable_thinking: bool,
        img_pad_id: int,
        vis_start_id: int | None,
        vis_end_id: int | None,
        user_hdr_ids: list[int],
        nl_ids: list[int],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Sanitize ChatML prompt markers and expand image placeholders into token IDs + visual spans."""
        placeholder = "\x00__FAST_QWEN3_IMG_PAD__\x00"
        has_explicit_markers = False
        if isinstance(prompt, str):
            has_explicit_markers = "<|image_pad|>" in prompt
            san_prompt: PromptInput = (
                prompt.replace("<|vision_start|>", "")
                .replace("<|vision_end|>", "")
                .replace("<|image_pad|>", placeholder)
                if has_explicit_markers
                else prompt
            )
        else:
            msgs_out: list[dict[str, Any]] = []
            for m in prompt:
                md = dict(m)
                raw_c = md.get("content", "")
                if isinstance(raw_c, list):
                    norm_parts: list[dict[str, Any]] = []
                    for part in raw_c:
                        if isinstance(part, Mapping) and part.get("type") == "image":
                            has_explicit_markers = True
                            norm_parts.append({"type": "text", "text": placeholder})
                        elif isinstance(part, Mapping):
                            txt = str(part.get("text", ""))
                            if "<|image_pad|>" in txt:
                                has_explicit_markers = True
                                txt = (
                                    txt.replace("<|vision_start|>", "")
                                    .replace("<|vision_end|>", "")
                                    .replace("<|image_pad|>", placeholder)
                                )
                            norm_parts.append({"type": "text", "text": txt})
                    md["content"] = norm_parts
                else:
                    s_c = str(raw_c)
                    if "<|image_pad|>" in s_c:
                        has_explicit_markers = True
                        md["content"] = (
                            s_c.replace("<|vision_start|>", "")
                            .replace("<|vision_end|>", "")
                            .replace("<|image_pad|>", placeholder)
                        )
                msgs_out.append(md)
            san_prompt = msgs_out

        rendered = self.tokenizer.format_chat(
            san_prompt,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            sanitize=True,
        )
        expanded_ids: list[int] = []
        vis_spans: list[tuple[int, int]] = []
        img_cursor = 0

        if has_explicit_markers:
            for seg_idx, seg in enumerate(rendered.split(placeholder)):
                if seg_idx > 0 and img_cursor < len(vis_token_counts):
                    if vis_start_id is not None:
                        expanded_ids.append(int(vis_start_id))
                    n_vis_i = int(vis_token_counts[img_cursor])
                    s0 = len(expanded_ids)
                    expanded_ids.extend([int(img_pad_id)] * n_vis_i)
                    vis_spans.append((s0, s0 + n_vis_i))
                    if vis_end_id is not None:
                        expanded_ids.append(int(vis_end_id))
                    img_cursor += 1
                if seg:
                    expanded_ids.extend(self.tokenizer.encode(seg, add_special_tokens=False))
        else:
            base_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            insert_at = 0
            hdr_len = len(user_hdr_ids)
            for idx in range(len(base_ids) - hdr_len, -1, -1):
                if base_ids[idx : idx + hdr_len] == user_hdr_ids:
                    insert_at = idx + hdr_len
                    break
            expanded_ids.extend(base_ids[:insert_at])
            for n_vis_raw in vis_token_counts:
                n_vis_i = int(n_vis_raw)
                if vis_start_id is not None:
                    expanded_ids.append(int(vis_start_id))
                s0 = len(expanded_ids)
                expanded_ids.extend([int(img_pad_id)] * n_vis_i)
                vis_spans.append((s0, s0 + n_vis_i))
                if vis_end_id is not None:
                    expanded_ids.append(int(vis_end_id))
                expanded_ids.extend(nl_ids)
                img_cursor += 1
            expanded_ids.extend(base_ids[insert_at:])

        if img_cursor != len(vis_token_counts):
            raise ValueError(
                f"Expected {len(vis_token_counts)} `<|image_pad|>` marker(s) in prompt, expanded {img_cursor}"
            )
        return expanded_ids, vis_spans

    def _prepare_multimodal_prefill(
        self,
        prompt: PromptInput,
        images: Sequence[Any],
        *,
        system_prompt: str | None,
        enable_thinking: bool,
    ) -> tuple[list[int], mx.array, tuple[mx.array, mx.array], int]:
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions, precompute_mrope_trig

        vis = self._ensure_vision_model()
        img_pad_id, vis_start_id, vis_end_id, user_hdr_ids, nl_ids = self._mm_special_ids()
        if img_pad_id is None:
            raise ValueError("Tokenizer is missing `<|image_pad|>` token required for multimodal prompts")

        vinputs = [
            build_qwen_vision_inputs(
                im,
                patch_size=int(vis.cfg.patch_size),
                temporal_patch_size=int(vis.cfg.temporal_patch_size),
                merge_size=int(vis.cfg.spatial_merge_size),
            )
            for im in images
        ]
        px_cat = mx.array(np.concatenate([vi.pixel_values for vi in vinputs], axis=0))
        grids = [vi.grid_thw for vi in vinputs]
        vis_feats = vis(px_cat, grids)

        expanded_ids, vis_spans = self._expand_multimodal_prompt_ids(
            prompt,
            [vi.num_visual_tokens for vi in vinputs],
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            img_pad_id=int(img_pad_id),
            vis_start_id=vis_start_id,
            vis_end_id=vis_end_id,
            user_hdr_ids=user_hdr_ids,
            nl_ids=nl_ids,
        )

        base_emb = self.model.embed_tokens(mx.array([expanded_ids], dtype=mx.int32))
        parts: list[mx.array] = []
        vf_cursor = 0
        tok_cursor = 0
        for s0, s1 in vis_spans:
            if s0 > tok_cursor:
                parts.append(base_emb[:, tok_cursor:s0, :])
            slen = s1 - s0
            parts.append(vis_feats[None, vf_cursor : vf_cursor + slen, :].astype(base_emb.dtype))
            vf_cursor += slen
            tok_cursor = s1
        if tok_cursor < len(expanded_ids):
            parts.append(base_emb[:, tok_cursor:, :])
        inputs_embeds = mx.concatenate(parts, axis=1)

        pos_3d, rope_delta = compute_mrope_positions(
            expanded_ids,
            image_grid_thw=grids,
            image_token_id=int(img_pad_id),
            spatial_merge_size=int(vis.cfg.spatial_merge_size),
        )
        rope_cos, rope_sin = precompute_mrope_trig(
            pos_3d,
            rot_dims=int(self.model.cfg.rot_dims),
            rope_theta=float(self.model.cfg.rope_theta),
            mrope_section=getattr(self.model.cfg, "mrope_section", (11, 11, 10)),
            dtype=inputs_embeds.dtype,
        )
        return expanded_ids, inputs_embeds, (rope_cos, rope_sin), rope_delta

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        v_full = int(self.model.cfg.vocab_size)
        prompt_list = list(prompts)
        if not prompt_list:
            with self._engine_lock():
                self._check_no_active_stream("first_token_logits")
            return np.empty((0, v_full), dtype=np.float32)

        eff_bs = max(1, int(batch_size))
        fallback_tok = int(getattr(self.tokenizer, "eos_token_id", None) or 1)
        prompt_ids_list = [
            self.tokenizer.encode_chat(
                p,
                system_prompt=system_prompt,
                enable_thinking=False,
            )
            or [fallback_tok]
            for p in prompt_list
        ]

        out_chunks: list[np.ndarray] = []

        def _run_waves() -> None:
            n_total = len(prompt_ids_list)
            is_permuted_tied = (
                isinstance(self.model.embed_tokens, PermutedTiedEmbedding)
                and getattr(self.model, "lm_head", None) is None
                and getattr(self.model, "_cold_lm_head", None) is None
            )
            needs_pruned_scatter = (
                getattr(self.model, "vocab_remap", None) is not None
                and not getattr(self.model, "has_full_vocab_fallback", False)
            )
            for start in range(0, n_total, eff_bs):
                wave_ids = prompt_ids_list[start : start + eff_bs]
                b_sz = len(wave_ids)
                h_rows: list[mx.array] = []
                for ids in wave_ids:
                    kv_alloc = max(256, len(ids) + 16)
                    cache = self.model.make_cache(
                        batch_size=1,
                        kv_step=kv_alloc,
                        kv_i8=self._resolve_kv_i8(1, kv_alloc),
                    )
                    h_last = self._prefill_tail_chunked(
                        cache,
                        ids,
                        keep_tail_hidden=1,
                        seal_after=False,
                    )[:, -1:, :]
                    h_rows.append(h_last)
                    del cache
                h_wave = mx.concatenate(h_rows, axis=0) if len(h_rows) > 1 else h_rows[0]
                lg_proj = self.model.project_logits(h_wave, full_vocab=True)
                lg_2d = lg_proj[:, 0, :] if getattr(lg_proj, "ndim", len(lg_proj.shape)) == 3 else lg_proj
                lg_f32 = lg_2d.astype(mx.float32)
                mx.eval(lg_f32)  # guard: allow-eval
                raw = np.asarray(lg_f32, dtype=np.float32)  # guard: allow-sync

                if is_permuted_tied:
                    raw = raw[:, self.model.embed_tokens.old_to_perm]
                elif needs_pruned_scatter:
                    full_wave = np.full((b_sz, v_full), -1e9, dtype=np.float32)
                    n2o = np.asarray(self._new_to_old, dtype=np.int64)
                    full_wave[:, n2o] = raw[:, : len(n2o)]
                    raw = full_wave

                if raw.shape[1] > v_full:
                    raw = raw[:, :v_full]
                elif raw.shape[1] < v_full:
                    padded = np.full((b_sz, v_full), -1e9, dtype=np.float32)
                    padded[:, : raw.shape[1]] = raw
                    raw = padded

                out_chunks.append(raw)
                if n_total > eff_bs and callable(getattr(mx, "clear_cache", None)):
                    mx.clear_cache()

        with self._engine_lock():
            self._check_no_active_stream("first_token_logits")
            _run_waves()

        return np.ascontiguousarray(np.concatenate(out_chunks, axis=0), dtype=np.float32)

    def generate_stream(
        self,
        prompt: PromptInput,
        *,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
    ) -> Iterator[tuple[list[int], GenerationItem | None]]:
        """Stream verified `(token_ids_batch, final_item_or_none)` chunks for `B == 1` generation."""
        _normalize_suffix_cascade(suffix_cascade)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
        eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
            max_tokens=eff_max_tokens,
            enable_thinking=eff_think,
            thinking_budget_tokens=thinking_budget_tokens,
            default_thinking_budget=self.default_thinking_budget,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
        )

        with self._engine_lock(), self._stream_scope(), self._proud_batch_scope(
            enable_thinking=bool(eff_think or eff_budget > 0),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            gram: GrammarHelper | None = None
            schema_obj: dict[str, Any] | None = None
            if json_schema is not None:
                eff_sch = (
                    inject_reasoning_prefix_property(json_schema, field_name=reasoning_prefix_field)
                    if reasoning_prefix_field
                    else json_schema
                )
                gram = self._get_grammar_helper(eff_sch, whitespace_flexible)
                schema_obj = gram.schema_obj
            if images:
                prompt_ids, inputs_embeds, rope_trig, rope_delta = self._prepare_multimodal_prefill(
                    prompt,
                    list(images),
                    system_prompt=system_prompt,
                    enable_thinking=(eff_budget > 0),
                )
                suffix_ids: list[int] = []
            else:
                prompt_ids = self.tokenizer.encode_chat(
                    prompt,
                    system_prompt=system_prompt,
                    enable_thinking=(eff_budget > 0),
                )
                inputs_embeds = None
                rope_trig = None
                rope_delta = 0
                suffix_ids = prompt_ids

            yield from self._iter_decode_single(
                prompt_ids,
                prefix_snap=None,
                suffix_ids=suffix_ids,
                gram=gram,
                schema_obj=schema_obj,
                max_tokens=eff_max_tokens,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=seed,
                thinking_budget=eff_budget,
                bound_answer_to_total=bound_answer_to_total,
                speculative=speculative,
                collect_telemetry=collect_telemetry,
                inputs_embeds=inputs_embeds,
                rope_trig=rope_trig,
                rope_offset_delta=rope_delta,
                session_drafter=session_drafter,
                session_id=session_id,
                allow_ff_jump=bool(allow_ff_jump),
                suffix_cascade=suffix_cascade,
                suffix_max_draft_k=suffix_max_draft_k,
                suffix_min_match_len=suffix_min_match_len,
                cascade_hysteresis_k0=cascade_hysteresis_k0,
                max_pending_catchup=max_pending_catchup,
                suffix_excluded_ids=suffix_excluded_ids,
                mtp_exact_catchup=bool(mtp_exact_catchup),
            )

    def generate(
        self,
        prompt: PromptInput,
        *,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        **extra_kwargs: Any,
    ) -> GenerationItem:
        _normalize_suffix_cascade(suffix_cascade)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if images:
            eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
            eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
                max_tokens=eff_max_tokens,
                enable_thinking=eff_think,
                thinking_budget_tokens=thinking_budget_tokens,
                default_thinking_budget=self.default_thinking_budget,
                allow_short_thinking_budget=allow_short_thinking_budget,
                auto_answer_reserve=auto_answer_reserve,
            )
            with self._engine_lock(), self._no_active_stream_scope("generate"), self._proud_batch_scope(
                enable_thinking=bool(eff_think or eff_budget > 0),
                use_proud_adapter=bool(use_proud_adapter),
            ):
                gram: GrammarHelper | None = None
                schema_obj: dict[str, Any] | None = None
                if json_schema is not None:
                    eff_sch = (
                        inject_reasoning_prefix_property(json_schema, field_name=reasoning_prefix_field)
                        if reasoning_prefix_field
                        else json_schema
                    )
                    gram = self._get_grammar_helper(eff_sch, whitespace_flexible)
                    schema_obj = gram.schema_obj
                prompt_ids, inputs_embeds, rope_trig, rope_delta = self._prepare_multimodal_prefill(
                    prompt,
                    list(images),
                    system_prompt=system_prompt,
                    enable_thinking=(eff_budget > 0),
                )
                return self._decode_single(
                    prompt_ids,
                    prefix_snap=None,
                    suffix_ids=[],
                    gram=gram,
                    schema_obj=schema_obj,
                    max_tokens=eff_max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    seed=seed,
                    thinking_budget=eff_budget,
                    bound_answer_to_total=bound_answer_to_total,
                    speculative=speculative,
                    collect_telemetry=collect_telemetry,
                    inputs_embeds=inputs_embeds,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_delta,
                    session_drafter=session_drafter,
                    session_id=session_id,
                    allow_ff_jump=bool(allow_ff_jump),
                    suffix_cascade=suffix_cascade,
                    suffix_max_draft_k=suffix_max_draft_k,
                    suffix_min_match_len=suffix_min_match_len,
                    cascade_hysteresis_k0=cascade_hysteresis_k0,
                    max_pending_catchup=max_pending_catchup,
                    suffix_excluded_ids=suffix_excluded_ids,
                    mtp_exact_catchup=bool(mtp_exact_catchup),
                )

        batch_res = self.generate_batch(
            [prompt],
            system_prompt=system_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            batch_size=1,
            mode=mode,
            speculative=speculative,
            whitespace_flexible=whitespace_flexible,
            enable_thinking=enable_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
            reasoning_prefix_field=reasoning_prefix_field,
            collect_telemetry=collect_telemetry,
            use_proud_adapter=use_proud_adapter,
            session_drafter=session_drafter,
            session_id=session_id,
            allow_ff_jump=bool(allow_ff_jump),
            suffix_cascade=suffix_cascade,
            suffix_max_draft_k=suffix_max_draft_k,
            suffix_min_match_len=suffix_min_match_len,
            cascade_hysteresis_k0=cascade_hysteresis_k0,
            max_pending_catchup=max_pending_catchup,
            suffix_excluded_ids=suffix_excluded_ids,
            mtp_exact_catchup=bool(mtp_exact_catchup),
            **extra_kwargs,
        )
        return batch_res.items[0]
