"""Native 1-Layer Qwen3.5/3.6 `MTP` Drafter + `PromptLookup` fallback + Zero-GEMM GDN Rollback."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import contextmanager, nullcontext
import inspect
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.suffix_drafter import (
    MOE_CPU_SUFFIX_COST,
    MOE_C_TGT,
    MOE_SUFFIX_MAX_DRAFT_K,
    MOE_SUFFIX_MIN_MATCH_LEN,
    LazyMtpCatchupTracker,
    SessionSuffixTree,
    select_dinkelbach_draft_len,
)

from .kernels import gpu_argmax_conf, gpu_argmax_nan
from .model import (
    DeltaSlotCache,
    FastQwen3Model,
    GrowingKVCache,
    Qwen3Config,
    Qwen3DecoderBlock,
    _apply_maybe_exact_linear,
    build_linear_from_weights,
    exact_verify_context,
)

MAX_MTP_BATCH_APPLE9: int = 4
DENSE_SUFFIX_MAX_DRAFT_K: int = 7  # W = 8 matching n_rows <= 8 exact QMV ceiling for dense Qwen3
CASCADE_SUFFIX_MIN_MATCH_LEN: int = MOE_SUFFIX_MIN_MATCH_LEN  # >= 3 so weak 1-2 tok hits never steal from MTP
DEFAULT_MAX_PENDING_CATCHUP: int = 64

# Canonical Qwen3.5/3.6 vision control & pad token IDs (`<|vision_start|>`, `<|vision_end|>`,
# `<|vision_pad|>`, `<|image_pad|>`, `<|video_pad|>`), kept inline to avoid importing PIL on text paths.
QWEN3_VISION_TOKEN_IDS: frozenset[int] = frozenset((248053, 248054, 248055, 248056, 248057))
QWEN3_VISION_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


def _require_non_bool_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool; got {val!r}")
    return int(val)


def sanitize_suffix_tokens(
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


def resolve_qwen3_vision_excluded_ids(
    tokenizer: Any = None,
    extra_excluded_ids: AbstractSet[int] | None = None,
) -> frozenset[int]:
    """Return canonical + tokenizer-resolved Qwen3.5/3.6 vision/pad token IDs excluded from suffix indexing."""
    ids: set[int] = set(QWEN3_VISION_TOKEN_IDS)
    bt = getattr(tokenizer, "backend_tokenizer", None) if tokenizer is not None else None
    tok_to_id = getattr(bt, "token_to_id", None) if bt is not None else None
    if callable(tok_to_id):
        for tok_str in QWEN3_VISION_SPECIAL_TOKENS:
            tid = tok_to_id(tok_str)
            if tid is not None:
                ids.add(int(tid))
    if extra_excluded_ids is not None:
        for raw_t in extra_excluded_ids:
            ids.add(_require_non_bool_int(raw_t, "suffix_excluded_ids element"))
    return frozenset(ids)


def _fn_accepts_kwarg(fn: Any, name: str) -> bool:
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


_CACHED_APPLE10_NAX: bool | None = None


def _host_supports_apple10_nax() -> bool:
    global _CACHED_APPLE10_NAX
    if _CACHED_APPLE10_NAX is None:
        try:
            from fast_shared.hw_check import supports_apple10_nax

            _CACHED_APPLE10_NAX = bool(supports_apple10_nax())
        except Exception:
            _CACHED_APPLE10_NAX = False
    return _CACHED_APPLE10_NAX


def should_use_speculative_qwen(
    batch_size: int,
    temperature: float,
    *,
    speculative: bool | None = None,
    has_drafter_or_lookup: bool = True,
    has_native_mtp: bool = False,
    hidden_size: int | None = None,
    is_moe: bool = False,
    apple10_nax: bool | None = None,
) -> bool:
    """Gate speculative drafting to `B == 1` on Apple10 NAX, `1 <= B <= 4` on Apple9 (`T == 0`), and `>=9B` dense native MTP in `auto`."""
    if not has_drafter_or_lookup or speculative is False or temperature > 0.0:
        return False
    if speculative is None:
        # Empirical ABBA gate: on <=4B models (H <= 2560) or sparse MoE, verify lm_head / expert overhead exceeds single-step decode,
        # and PromptLookup without native MTP regresses non-repetitive prompts on M4 Pro (0.863x). Auto-enable only on >=9B dense native MTP.
        if is_moe or not has_native_mtp or (hidden_size is not None and int(hidden_size) < 3584):
            return False
    is_nax = _host_supports_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    max_b = 1 if is_nax else MAX_MTP_BATCH_APPLE9
    if speculative is None and int(batch_size) > 1 and is_nax:
        return False
    return 1 <= int(batch_size) <= max_b


def recommended_draft_k(
    batch_size: int,
    *,
    has_grammar: bool = False,
    apple10_nax: bool | None = None,
) -> int:
    b = int(batch_size)
    is_nax = _host_supports_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    max_b = 1 if is_nax else MAX_MTP_BATCH_APPLE9
    if not (1 <= b <= max_b):
        raise ValueError(f"Speculative drafting unsupported for batch_size={b} (max_b={max_b})")
    if b == 1:
        # k=3 outperforms k=4 by +10-13% for 1-layer MTP on both M4 Pro and Base M5 (with or without grammar).
        return 3
    return 2


def detect_mtp_norm_add_one(
    mtp_weights: Mapping[str, mx.array],
    *,
    fallback: bool = False,
) -> bool:
    """Detect zero-centered `(1 + w)` vs pre-shifted `w` independently on `mtp.*` tensors.

    Quantized conversions (e.g., `OptiQ`) may fold `+1.0` into main-model RMSNorm weights
    while shipping `optiq/mtp.safetensors` with raw zero-centered `(1 + w)` HF weights.
    """
    probe_keys = (
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    )
    means: list[float] = []
    pre_fc_means: list[float] = []
    min_val = float("inf")
    for k in probe_keys:
        w = mtp_weights.get(k)
        if w is None:
            continue
        arr = np.asarray(w.astype(mx.float32))
        m = float(np.mean(arr))
        means.append(m)
        min_val = min(min_val, float(np.min(arr)))
        if k.startswith("mtp.pre_fc_norm_"):
            pre_fc_means.append(m)
    if not means:
        return bool(fallback)
    # Raw HF pre-FC norms sit negative (~ -0.5..-0.2); pre-shifted norms sit > +0.5 with min > 0.
    if pre_fc_means and (min(pre_fc_means) < 0.15 or min_val < -0.15):
        return True
    overall_mean = sum(means) / len(means)
    return abs(overall_mean - 1.0) > abs(overall_mean)


class Qwen3MtpDrafter(nn.Module):
    """Native 1-layer Qwen3.5 / Qwen3.6 Multi-Token Predictor (`mtp.*` / `optiq/mtp.safetensors`).

    Architecture verified against `Qwen/Qwen3.5-*` and `mlx-community/Qwen3.5-*-OptiQ`:
      - `pre_fc_norm_embedding` (`RMSNorm[H]`) + `pre_fc_norm_hidden` (`RMSNorm[H]`)
      - `fc`: `Linear(2 * H -> H)` over `concat([norm_emb(next_tok), norm_hid(prev_hidden)], axis=-1)`
      - `layers.0`: 1 Full-Attention `Qwen3DecoderBlock` (`force_full_attention=True`)
      - `norm`: `RMSNorm[H]`, projected through `target_model.project_logits`
    """

    def __init__(
        self,
        cfg: Qwen3Config,
        mtp_weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool,
        use_apple10_force_fused: bool = False,
        enable_fusion: bool = True,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        self.fp32_router = bool(fp32_router)
        hidden = int(cfg.hidden_size)
        eps = float(cfg.rms_norm_eps)

        self.pre_fc_norm_embedding = nn.RMSNorm(hidden, eps=eps)
        ew = mtp_weights["mtp.pre_fc_norm_embedding.weight"].astype(mx.float32)
        self.pre_fc_norm_embedding.weight = (ew + 1.0 if norm_add_one else ew).astype(mx.bfloat16)

        self.pre_fc_norm_hidden = nn.RMSNorm(hidden, eps=eps)
        hw = mtp_weights["mtp.pre_fc_norm_hidden.weight"].astype(mx.float32)
        self.pre_fc_norm_hidden.weight = (hw + 1.0 if norm_add_one else hw).astype(mx.bfloat16)

        self.fc = build_linear_from_weights(mtp_weights, "mtp.fc", 2 * hidden, hidden)
        self.block = Qwen3DecoderBlock(
            0,
            cfg,
            mtp_weights,
            norm_add_one=norm_add_one,
            use_apple10_force_fused=use_apple10_force_fused,
            layer_prefix="mtp.layers.0",
            force_full_attention=True,
            enable_fusion=enable_fusion,
            fp32_router=fp32_router,
        )
        self.norm = nn.RMSNorm(hidden, eps=eps)
        nw = mtp_weights["mtp.norm.weight"].astype(mx.float32)
        self.norm.weight = (nw + 1.0 if norm_add_one else nw).astype(mx.bfloat16)

    @staticmethod
    def make_circuit_breaker(
        *,
        has_grammar: bool = False,
        single_submission: bool = False,
        apple10_nax: bool | None = None,
    ) -> Any:
        """Build a chip-aware `fast_shared.mtp_breaker.MtpCircuitBreaker` (`fs-28m1`)."""
        from fast_shared.mtp_breaker import MtpCircuitBreaker, recommended_mtp_breaker_config

        cfg_b = recommended_mtp_breaker_config(
            has_grammar=has_grammar,
            single_submission=single_submission,
            apple10_nax=apple10_nax,
        )
        return MtpCircuitBreaker(cfg_b)

    @classmethod
    def from_mtp_weights(
        cls,
        target_model: FastQwen3Model,
        mtp_weights: Mapping[str, mx.array],
        *,
        fp32_router: bool | None = None,
    ) -> Qwen3MtpDrafter | None:
        required = (
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.fc.weight",
            "mtp.norm.weight",
        )
        if not all(k in mtp_weights for k in required):
            return None
        mtp_norm_add_one = detect_mtp_norm_add_one(mtp_weights, fallback=target_model.norm_add_one)
        eff_fp32_router = (
            bool(getattr(target_model, "fp32_router", True))
            if fp32_router is None
            else bool(fp32_router)
        )
        return cls(
            target_model.cfg,
            mtp_weights,
            norm_add_one=mtp_norm_add_one,
            use_apple10_force_fused=target_model.use_apple10_force_fused,
            enable_fusion=getattr(target_model, "enable_fusion", True),
            fp32_router=eff_fp32_router,
        )

    def make_cache(self, *, kv_step: int = 256) -> GrowingKVCache:
        return GrowingKVCache(step=kv_step)

    def forward_hidden(
        self,
        next_token_ids: mx.array,
        prev_hidden: mx.array,
        target_model: FastQwen3Model,
        cache: GrowingKVCache | None = None,
        *,
        rope_offset_delta: int = 0,
        exact_verify: bool = False,
    ) -> mx.array:
        s_len = int(next_token_ids.shape[1]) if next_token_ids.ndim >= 2 else 1
        if exact_verify and s_len > 1:
            chunks: list[mx.array] = []
            with exact_verify_context(True):
                for off in range(0, s_len, 16):
                    end = min(s_len, off + 16)
                    emb_c = target_model.embed_tokens(next_token_ids[:, off:end])
                    ne_c = self.pre_fc_norm_embedding(emb_c)
                    nh_c = self.pre_fc_norm_hidden(prev_hidden[:, off:end, :])
                    fused_c = _apply_maybe_exact_linear(self.fc, mx.concatenate([ne_c, nh_c], axis=-1))
                    out_c = self.block(fused_c, cache, rope_offset_delta=rope_offset_delta)
                    chunks.append(self.norm(out_c))
            return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)

        emb = target_model.embed_tokens(next_token_ids)
        ne = self.pre_fc_norm_embedding(emb)
        nh = self.pre_fc_norm_hidden(prev_hidden)
        fused_in = _apply_maybe_exact_linear(self.fc, mx.concatenate([ne, nh], axis=-1))
        out = self.block(fused_in, cache, rope_offset_delta=rope_offset_delta)
        return self.norm(out)

    def warm_chunk(
        self,
        token_ids: Sequence[int],
        prev_hidden: mx.array,
        target_model: FastQwen3Model,
        cache: GrowingKVCache,
        *,
        rope_offset_delta: int = 0,
        exact_verify: bool = False,
    ) -> mx.array | None:
        """Warm MTP KV cache over a contiguous `(token_ids, prev_hidden)` chunk in one batched pass."""
        if not token_ids:
            return None
        tok_mx = mx.array([[int(t) for t in token_ids]], dtype=mx.int32)
        return self.forward_hidden(
            tok_mx,
            prev_hidden,
            target_model,
            cache,
            rope_offset_delta=rope_offset_delta,
            exact_verify=exact_verify,
        )


def _find_whitespace_guards(matcher: Any) -> list[Any]:
    """Locate all wrapped `WhitespaceGuard` instances across `_inner`, `kind_m`, and `std_m` links."""
    guards: list[Any] = []
    seen_m: set[int] = set()
    seen_g: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen_m:
            continue
        seen_m.add(id(cur))
        guard = getattr(cur, "whitespace_guard", None)
        if guard is not None and hasattr(guard, "_history") and hasattr(guard, "in_string") and id(guard) not in seen_g:
            seen_g.add(id(guard))
            guards.append(guard)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return guards


@contextmanager
def _preserve_whitespace_guard(matcher: Any, *, enabled: bool = True) -> Iterator[None]:
    """Save/restore `WhitespaceGuard._history` (and live state on error) across zero-clone probes.

    Prevents `_HISTORY_LIMIT=256` erosion on long guarded JSON streams without masking active exceptions.
    Asserts live-state invariance only when the wrapped probe exits normally.
    """
    guards = _find_whitespace_guards(matcher) if (enabled and matcher is not None) else []
    if not guards:
        yield
        return
    saved = [(g, (g.in_string, g.escaped, g.run), list(g._history)) for g in guards]
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        for g, pre_live, pre_hist in saved:
            g._history[:] = pre_hist
            if not succeeded:
                g.in_string, g.escaped, g.run = pre_live
    for g, pre_live, _ in saved:
        if (g.in_string, g.escaped, g.run) != pre_live:
            raise RuntimeError("WhitespaceGuard live state drifted across speculative rollback")


def _snapshot_kv_cache(cache: Any, *, copy_buffers: bool = False) -> tuple[Any, ...]:
    """Capture O(1) snapshot of a `GrowingKVCache` (or stub) for atomic rollback.

    By default (`copy_buffers=False`), records ONLY the integer offset (zero `mx.array` references!)
    so append-only paths preserve MLX in-place `SliceUpdate` buffer donation (`refcount == 1`).
    Pass `copy_buffers=True` ONLY on destructive `need_reset=True` paths where slots `< pre_off`
    may be overwritten; uses `arr[:]` independent COW views to preserve original slots.
    """
    mock_hist = getattr(cache, "_mock_history", None)
    hist_copy = [list(row) for row in mock_hist] if mock_hist is not None else None
    if isinstance(cache, GrowingKVCache):
        if not copy_buffers:
            return ("growing_off", int(cache.offset), hist_copy)
        if cache._qcache is not None and int(cache.offset) > 0:
            raise RuntimeError(
                "copy_buffers=True snapshot is unsupported on non-empty quantized GrowingKVCache"
            )
        k_ref = cache.keys[:] if cache.keys is not None else None
        v_ref = cache.values[:] if cache.values is not None else None
        ks_ref = cache.k_scales[:] if cache.k_scales is not None else None
        vs_ref = cache.v_scales[:] if cache.v_scales is not None else None
        return (
            "growing_buf",
            int(cache.offset),
            int(cache._offset),
            k_ref,
            v_ref,
            ks_ref,
            vs_ref,
            cache._shared_prefix_bf16,
            hist_copy,
        )
    return ("stub", int(cache.offset), hist_copy)


def _restore_kv_cache(cache: Any, snap: tuple[Any, ...]) -> None:
    """Atomically restore a `GrowingKVCache` (or stub) without ever calling `rewind_to` forward."""
    kind = snap[0]
    if kind == "growing_off" and isinstance(cache, GrowingKVCache):
        _, full_off, hist_copy = snap
        cur_off = int(cache.offset)
        if cur_off > full_off:
            cache.rewind_to(full_off)
        elif cur_off < full_off:
            raise RuntimeError(
                f"Cannot restore offset-only GrowingKVCache snapshot forward ({cur_off} -> {full_off}); "
                "destructive reset paths must snapshot with copy_buffers=True"
            )
        if hist_copy is not None:
            cache._mock_history = [list(row) for row in hist_copy]  # type: ignore[attr-defined]
    elif kind == "growing_buf" and isinstance(cache, GrowingKVCache):
        _, full_off, local_off, k_ref, v_ref, ks_ref, vs_ref, shared_bf16, hist_copy = snap
        if cache._qcache is not None:
            cur_off = int(cache.offset)
            if cur_off > full_off:
                cache.rewind_to(full_off)
            elif cur_off < full_off:
                raise RuntimeError(
                    f"Cannot restore quantized GrowingKVCache forward ({cur_off} -> {full_off}) "
                    "without quantized buffer snapshot"
                )
        else:
            cache.keys = k_ref
            cache.values = v_ref
            cache.k_scales = ks_ref
            cache.v_scales = vs_ref
            cache._shared_prefix_bf16 = shared_bf16
            cache._offset = int(local_off)
            if cache._sketch is not None and full_off < cache._sketch.offset:
                cache._sketch.rewind_to(full_off)
        if hist_copy is not None:
            cache._mock_history = [list(row) for row in hist_copy]  # type: ignore[attr-defined]
    else:
        _, full_off, hist_copy = snap
        cur_off = int(cache.offset)
        if cur_off > full_off and hasattr(cache, "rewind_to"):
            cache.rewind_to(full_off)
        elif cur_off != full_off:
            if hasattr(cache, "_offset"):
                cache._offset = int(full_off)
            else:
                cache.offset = int(full_off)
        if hist_copy is not None:
            cache._mock_history = [list(row) for row in hist_copy]  # type: ignore[attr-defined]


class Qwen3MtpCatchupController:
    """Bounded lazy batched KV catch-up + atomic round rollback controller for `Qwen3MtpDrafter` (`fs-e6uu`).

    During `SessionSuffixTree` streaks, committed `(token_id, prev_hidden_bf16)` pairs are buffered in
    `LazyMtpCatchupTracker` (`max_pending=64`, auto-flush on full) with ZERO neural MTP forward calls.
    On the first `K=0` suffix miss transitioning into neural MTP drafting, `begin_round()` flushes all
    pending pairs in ONE batched `forward_hidden` / `warm_chunk` pass before drafting MTP tokens.

    Any `BaseException` during auto-flush, round catch-up, MTP drafting, or post-verify commit rolls
    back `cache.offset`, `tracker.pending_pairs`, and telemetry counters atomically.
    """

    def __init__(
        self,
        drafter: Any,
        target_model: Any,
        cache: GrowingKVCache,
        *,
        max_pending: int = DEFAULT_MAX_PENDING_CATCHUP,
        rope_offset_delta: int = 0,
        exact_verify: bool = False,
    ) -> None:
        eff_max_pending = _require_non_bool_int(max_pending, "max_pending")
        if eff_max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        eff_rope_delta = _require_non_bool_int(rope_offset_delta, "rope_offset_delta")
        self.drafter = drafter
        self.target_model = target_model
        self.cache = cache
        self.max_pending: int = eff_max_pending
        self.rope_offset_delta: int = eff_rope_delta
        self.exact_verify: bool = bool(exact_verify)
        fh = getattr(drafter, "forward_hidden", None)
        self._accepts_rope_delta: bool = _fn_accepts_kwarg(fh, "rope_offset_delta")
        self._accepts_exact_verify: bool = _fn_accepts_kwarg(fh, "exact_verify")
        self.tracker = LazyMtpCatchupTracker(
            max_pending=eff_max_pending,
            auto_flush_fn=self._warm_batch_async,
        )
        self._saved_state: tuple[tuple[Any, ...], list[Any], bool, int, int, int, int] | None = None

    def snapshot(
        self,
        *,
        copy_buffers: bool | None = None,
    ) -> tuple[tuple[Any, ...], list[Any], bool, int, int, int, int]:
        """Capture O(1) snapshot of MTP KV cache and `LazyMtpCatchupTracker` for atomic rollback.

        Defaults to offset-only (`copy_buffers=False`, zero `mx.array` refs) unless `tracker.overflowed`
        is `True`, preserving MLX in-place KV buffer donation on all normal append-only steps.
        """
        tr = self.tracker
        eff_copy = bool(tr.overflowed) if copy_buffers is None else bool(copy_buffers)
        return (
            _snapshot_kv_cache(self.cache, copy_buffers=eff_copy),
            list(tr.pending_pairs),
            bool(tr.overflowed),
            int(tr.catchup_calls),
            int(tr.catchup_tokens),
            int(tr.cache_resets),
            int(tr.auto_flushes),
        )

    def restore(self, snap: tuple[tuple[Any, ...], list[Any], bool, int, int, int, int]) -> None:
        """Atomically restore MTP KV cache (buffers + offset) and `LazyMtpCatchupTracker`."""
        kv_snap, pending, overflowed, calls, toks, resets, auto_f = snap
        _restore_kv_cache(self.cache, kv_snap)
        tr = self.tracker
        tr.pending_pairs = list(pending)
        tr.overflowed = bool(overflowed)
        tr.catchup_calls = int(calls)
        tr.catchup_tokens = int(toks)
        tr.cache_resets = int(resets)
        tr.auto_flushes = int(auto_f)

    def _snapshot(self) -> tuple[tuple[Any, ...], list[Any], bool, int, int, int, int]:
        return self.snapshot()

    def _restore(self, snap: tuple[tuple[Any, ...], list[Any], bool, int, int, int, int]) -> None:
        self.restore(snap)

    def _call_forward_hidden(self, tok_mx: mx.array, h_cat: mx.array) -> mx.array:
        kw: dict[str, Any] = {}
        if self._accepts_rope_delta and self.rope_offset_delta != 0:
            kw["rope_offset_delta"] = self.rope_offset_delta
        if self._accepts_exact_verify and self.exact_verify:
            kw["exact_verify"] = True
        if kw:
            return self.drafter.forward_hidden(tok_mx, h_cat, self.target_model, self.cache, **kw)
        return self.drafter.forward_hidden(tok_mx, h_cat, self.target_model, self.cache)

    def _warm_batch(
        self,
        toks: list[int],
        h_cat: Any,
        _positions: list[int],
        need_reset: bool,
        *,
        async_eval: bool,
    ) -> None:
        if not toks:
            return
        pre_off = int(self.cache.offset)
        kv_snap = _snapshot_kv_cache(self.cache, copy_buffers=bool(need_reset and pre_off > 0))
        try:
            if need_reset and pre_off > 0:
                self.cache.rewind_to(0)
            tok_mx = mx.array([toks], dtype=mx.int32)
            out = self._call_forward_hidden(tok_mx, h_cat)
            if async_eval and isinstance(out, mx.array):
                getattr(mx, "async_eval", mx.eval)(out)
        except BaseException:
            _restore_kv_cache(self.cache, kv_snap)
            raise

    def _warm_batch_async(
        self,
        toks: list[int],
        h_cat: Any,
        positions: list[int],
        need_reset: bool,
    ) -> None:
        self._warm_batch(toks, h_cat, positions, need_reset, async_eval=True)

    def _warm_batch_sync(
        self,
        toks: list[int],
        h_cat: Any,
        positions: list[int],
        need_reset: bool,
    ) -> None:
        self._warm_batch(toks, h_cat, positions, need_reset, async_eval=False)

    def enqueue_pairs(
        self,
        tokens: Sequence[int],
        hiddens: Sequence[Any],
        start_pos: int,
    ) -> int:
        """Atomically enqueue committed `(tok, prev_h)` pairs with bounded `<= max_pending` auto-flush."""
        if not tokens:
            return 0
        snap = self._snapshot()
        before_tokens = int(self.tracker.catchup_tokens)
        try:
            self.tracker.enqueue_many(tokens, hiddens, int(start_pos), auto_flush_fn=self._warm_batch_async)
            return int(self.tracker.catchup_tokens) - before_tokens
        except BaseException:
            self._restore(snap)
            raise

    def flush(self) -> int:
        """Atomically flush all pending pairs in ONE batched MTP pass; returns flushed token count."""
        if not self.tracker.pending_pairs:
            return 0
        snap = self._snapshot()
        try:
            return int(self.tracker.flush(self._warm_batch_sync))
        except BaseException:
            self._restore(snap)
            raise

    def begin_round(self) -> int:
        """Save atomic round checkpoint and flush all pending pairs; returns `draft_base_offset`."""
        self._saved_state = self._snapshot()
        try:
            self.flush()
            return int(self.cache.offset)
        except BaseException:
            self.rollback()
            raise

    def commit_after_mtp_verify(
        self,
        draft_base_offset: int,
        accepted_drafts: Sequence[int],
        accepted_target_hiddens: Sequence[Any],
        start_pos: int,
        *,
        stopped: bool = False,
    ) -> None:
        """Retain exact root KV column at `draft_base_offset`, trim speculative drafts, queue exact accepted pairs."""
        fallback_snap = self._saved_state if self._saved_state is not None else self._snapshot()
        try:
            target_off = min(int(self.cache.offset), int(draft_base_offset) + 1)
            if int(self.cache.offset) != target_off:
                self.cache.rewind_to(target_off)
            if accepted_drafts and not stopped:
                self.enqueue_pairs(accepted_drafts, accepted_target_hiddens, int(start_pos))
        except BaseException:
            self._saved_state = None
            self._restore(fallback_snap)
            raise
        self._saved_state = None

    def clear_round_checkpoint(self) -> None:
        self._saved_state = None

    def rollback(self) -> None:
        """Atomically restore `cache.offset`, `tracker.pending_pairs`, and counters to round start."""
        if self._saved_state is None:
            return
        snap = self._saved_state
        self._saved_state = None
        self._restore(snap)

    @property
    def pending_count(self) -> int:
        return len(self.tracker.pending_pairs)

    @property
    def catchup_calls(self) -> int:
        return int(self.tracker.catchup_calls)

    @property
    def catchup_tokens(self) -> int:
        return int(self.tracker.catchup_tokens)

    @property
    def auto_flushes(self) -> int:
        return int(self.tracker.auto_flushes)

    @property
    def cache_resets(self) -> int:
        return int(self.tracker.cache_resets)


def draft_suffix_candidates_qwen3(
    suffix_drafter: SessionSuffixTree,
    suffix_ctx: Sequence[int],
    *,
    cap_k: int,
    is_moe: bool,
    min_match_len: int,
    max_draft_k: int,
    ewma_suffix_p: float = 0.85,
    base_rows: int = 1,
    matcher: Any = None,
    stop_ids: AbstractSet[int] = frozenset(),
    gram: Any = None,
    vocab_size: int | None = None,
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    strict_ff_boundary: bool = True,
) -> list[int]:
    """Build dense (`k<=7` / `W=8`) or MoE Dinkelbach (`k<=3` / `L_q<=4`) linear suffix drafts safely.

    Preserves `WhitespaceGuard` live state and rollback history across zero-clone grammar probing.
    """
    eff_cap_k = _require_non_bool_int(cap_k, "cap_k")
    eff_min_match_len = _require_non_bool_int(min_match_len, "min_match_len")
    eff_max_k = _require_non_bool_int(max_draft_k, "max_draft_k")
    eff_base_rows = _require_non_bool_int(base_rows, "base_rows")
    if eff_min_match_len < 2:
        raise ValueError(f"min_match_len must be >= 2, got {min_match_len}")
    hard_cap = MOE_SUFFIX_MAX_DRAFT_K if is_moe else DENSE_SUFFIX_MAX_DRAFT_K
    if not (1 <= eff_max_k <= hard_cap):
        raise ValueError(f"max_draft_k must be in [1, {hard_cap}] for is_moe={is_moe}, got {max_draft_k}")
    if eff_base_rows < 1:
        raise ValueError(f"base_rows must be >= 1, got {base_rows}")

    req_k = min(eff_cap_k, eff_max_k)
    if req_k < 1 or len(suffix_ctx) < eff_min_match_len or int(suffix_ctx[-1]) < 0:
        return []

    orig_min_ngram = getattr(suffix_drafter, "min_ngram", None)
    max_ngram = getattr(suffix_drafter, "max_ngram", None)
    clamped_min = False
    if orig_min_ngram is not None and max_ngram is not None:
        eff_lookup_min = max(int(orig_min_ngram), min(eff_min_match_len, int(max_ngram)))
        if eff_lookup_min != int(orig_min_ngram):
            suffix_drafter.min_ngram = eff_lookup_min
            clamped_min = True
    try:
        with _preserve_whitespace_guard(matcher):
            cand = suffix_drafter.draft_tree(
                suffix_ctx,
                budget=1 + req_k,
                matcher=matcher,
                stop_token_ids=stop_ids,
                json_gram=gram,
                vocab_size=vocab_size,
                new_to_old=new_to_old,
                old_to_new=old_to_new,
                strict_ff_boundary=strict_ff_boundary,
                auto_sync=False,
                linear_only=True,
            )
    finally:
        if clamped_min:
            suffix_drafter.min_ngram = int(orig_min_ngram)

    if cand.num_drafts <= 0 or cand.match_len < eff_min_match_len:
        return []

    raw_drafts = [int(t) for t in cand.tokens[1:]]
    if is_moe:
        p_hat = min(0.97, max(0.0, 0.5 * float(ewma_suffix_p) + 0.5 * float(cand.confidence)))
        w_opt = select_dinkelbach_draft_len(
            p_hat,
            min(len(raw_drafts), req_k),
            cost_curve=MOE_C_TGT,
            max_w=eff_max_k,
            base_rows=eff_base_rows,
            fixed_overhead=MOE_CPU_SUFFIX_COST,
        )
        return raw_drafts[:w_opt] if w_opt > 0 else []

    # Dense Qwen3: W=8 (k<=7) exact QMV ceiling; standalone single-hit 2-grams cap to W=4 (<=3 drafts).
    if eff_min_match_len <= 2 and cand.match_len <= 2 and cand.hit_count <= 1 and len(raw_drafts) > 3:
        return raw_drafts[:3]
    return raw_drafts[:req_k]


def _snapshot_target_cache(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
) -> list[tuple[str, Any]]:
    """Capture O(1) reference-only pre-round snapshot of hybrid KV + GDN target cache for atomic rollback."""
    snap: list[tuple[str, Any]] = []
    for entry in cache:
        if isinstance(entry, GrowingKVCache):
            snap.append(("kv", _snapshot_kv_cache(entry)))
        elif isinstance(entry, DeltaSlotCache):
            ring = entry._replay_ring
            ring_snap = (
                (
                    list(ring._k_chunks),
                    list(ring._vt_chunks),
                    list(ring._lg_chunks),
                    int(ring._length),
                    list(ring._slot_lengths) if ring._slot_lengths is not None else None,
                    ring._cached_packed,
                    int(ring.total_appended_tokens),
                    int(ring.total_flushes),
                    int(ring.total_rollbacks),
                )
                if ring is not None
                else None
            )
            snap.append(
                (
                    "gdn",
                    (
                        entry.conv_state,
                        entry._raw_rec_base(),
                        ring_snap,
                    ),
                )
            )
        else:
            snap.append(("other", None))
    return snap


def _restore_target_cache(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    snap: Sequence[tuple[str, Any]],
) -> None:
    """Atomically restore hybrid KV + GDN target cache to a snapshot captured by `_snapshot_target_cache`."""
    for entry, (kind, state) in zip(cache, snap):
        if kind == "kv" and isinstance(entry, GrowingKVCache):
            _restore_kv_cache(entry, state)
        elif kind == "gdn" and isinstance(entry, DeltaSlotCache):
            conv_s, rec_base, ring_snap = state
            entry.conv_state = conv_s
            entry._store_rec_output(rec_base)
            entry.clear_verify_trace(discard_pending=True)
            if ring_snap is not None and entry._replay_ring is not None:
                (
                    k_ch,
                    vt_ch,
                    lg_ch,
                    length,
                    slot_lens,
                    cached_p,
                    tot_app,
                    tot_fl,
                    tot_rb,
                ) = ring_snap
                ring = entry._replay_ring
                ring._k_chunks = list(k_ch)
                ring._vt_chunks = list(vt_ch)
                ring._lg_chunks = list(lg_ch)
                ring._length = length
                ring._slot_lengths = list(slot_lens) if slot_lens is not None else None
                ring._cached_packed = cached_p
                ring.total_appended_tokens = tot_app
                ring.total_flushes = tot_fl
                ring.total_rollbacks = tot_rb
            elif ring_snap is None and entry._replay_ring is not None:
                entry._replay_ring.reset()


def draft_prompt_lookup_tokens(
    history_ids: Sequence[int],
    max_k: int,
    *,
    max_ngram: int = 4,
    min_ngram: int = 2,
) -> list[int]:
    """Zero-parameter prompt/history `n`-gram lookup drafter when a checkpoint omits `mtp.*` weights."""
    n = len(history_ids)
    if n < min_ngram + 1 or max_k <= 0:
        return []
    for ng in range(min(max_ngram, n - 1), min_ngram - 1, -1):
        needle = tuple(history_ids[-ng:])
        # Search most recent match first
        for pos in range(n - ng - 1, -1, -1):
            if tuple(history_ids[pos : pos + ng]) == needle:
                end = min(n, pos + ng + max_k)
                return [int(t) for t in history_ids[pos + ng : end]]
    return []


def verify_draft_sequence_b1(
    target_model: FastQwen3Model,
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    last_verified_token: int,
    draft_tokens: Sequence[int],
    *,
    pick_token_fn: Any = None,
    stop_token_ids: frozenset[int],
    rope_offset_delta: int = 0,
    pick_token_gpu_fn: (
        Callable[[int, int, tuple[float, float, float] | None, Callable[[], np.ndarray]], int] | None
    ) = None,
    need_conf: bool = False,
    vocab_limit: int | None = None,
    slice_fallback_margin: float | None = None,
    slice_leading_k: int | None = None,
    slice_byte_fallback_ids: AbstractSet[int] | None = None,
    on_slice_fallback: Callable[[], None] | None = None,
    on_slice_tail_hit: Callable[[], None] | None = None,
    exact_order: bool | None = None,
    exact_verify: bool = False,
) -> tuple[list[int], mx.array, int]:
    """Verify `K` draft tokens on `target_model` (`B=1`) in one `L_q = K + 1` pass with exact GDN rollback.

    Invariants:
      1. Before the verify pass (`S = K + 1`), every `GrowingKVCache` records `kv_prev_offset` and
         every `DeltaSlotCache` sets `record_verify_trace = True`.
      2. All linear/MoE/conv/attention projections execute ONCE across `[last_verified_token, *draft_tokens]`.
      3. At each draft step `i in 0..K-1`, `pick_token_fn(step_idx=i, logits_1d=...)` or
         `pick_token_gpu_fn(step_idx, top1_idx, stats, lazy_logits_fn)` selects the exact greedy
         (or grammar-constrained greedy) target token `t_target`.
      4. If all `K` drafts match (`n_accepted_drafts == K`), `cache` already holds the exact state after
         all `K + 1` input tokens, and we emit `[d_0, ..., d_{K-1}, bonus_tok]` (`K + 1` tokens in 1 pass,
         `0` rollback ops!).
      5. If mismatch (or EOS) occurs at draft `j < K`, we emit `[d_0, ..., d_{j-1}, t_target_j]`, rewind
         every `GrowingKVCache` to `kv_prev_offset + j + 1`, and advance every `DeltaSlotCache` over only
         the `j + 1` verified steps using its cached `(q, k, v, g, beta)` slices (`0` GEMM recompute!).
    """
    k_len = len(draft_tokens)
    seq = [int(last_verified_token)] + [int(d) for d in draft_tokens]
    inp = mx.array([seq], dtype=mx.int32)

    pre_snap = _snapshot_target_cache(cache)
    kv_prev_offsets: list[int] = []
    for entry in cache:
        if isinstance(entry, GrowingKVCache):
            kv_prev_offsets.append(entry.offset)
        elif isinstance(entry, DeltaSlotCache):
            entry.record_verify_trace = True

    try:
        eff_exact_order = True if (exact_verify and exact_order is None) else exact_order
        verify_ctx = exact_verify_context(True) if exact_verify else nullcontext()
        with verify_ctx:
            hidden = target_model.forward_hidden(
                inp, cache, rope_offset_delta=rope_offset_delta, exact_order=eff_exact_order
            )
            logits = target_model.project_logits(hidden)

        emitted: list[int] = []
        consumed_inputs = 0  # How many tokens of `seq` remain valid in `cache`

        if pick_token_gpu_fn is not None:
            logits_2d = logits[0]
            if vocab_limit is not None and int(logits_2d.shape[-1]) > int(vocab_limit):
                logits_2d = logits_2d[:, : int(vocab_limit)]
            use_slice_fb = slice_fallback_margin is not None
            if need_conf or use_slice_fb:
                idx_mx, stats_mx = gpu_argmax_conf(logits_2d)
                mx.eval(hidden, idx_mx, stats_mx)  # guard: allow-eval
                idx_list = idx_mx.tolist()  # guard: allow-sync
                stats_list: list[list[float]] | None = stats_mx.tolist()  # guard: allow-sync
            else:
                idx_mx = gpu_argmax_nan(logits_2d)
                mx.eval(hidden, idx_mx)  # guard: allow-eval
                idx_list = idx_mx.tolist()  # guard: allow-sync
                stats_list = None

            def _lazy_row_np(row_src: mx.array) -> np.ndarray:
                row_f32 = row_src.astype(mx.float32)
                mx.eval(row_f32)  # guard: allow-eval
                return np.asarray(row_f32)  # guard: allow-sync

            def _pick_step(step_i: int) -> int:
                raw_idx = int(idx_list[step_i])
                raw_row = stats_list[step_i] if stats_list is not None else None
                st_i = (
                    (float(raw_row[0]), float(raw_row[1]), float(raw_row[2]))
                    if (need_conf and raw_row is not None)
                    else None
                )
                row_mx = logits_2d[step_i]
                if use_slice_fb and raw_row is not None:
                    margin_i = float(raw_row[0]) - float(raw_row[1])
                    if margin_i < float(slice_fallback_margin) or (
                        slice_byte_fallback_ids is not None and raw_idx in slice_byte_fallback_ids
                    ):
                        if on_slice_fallback is not None:
                            on_slice_fallback()
                        full_mx = target_model.project_logits(hidden[:, step_i : step_i + 1, :], full_vocab=True)
                        full_l2d = full_mx[0]
                        if vocab_limit is not None and int(full_l2d.shape[-1]) > int(vocab_limit):
                            full_l2d = full_l2d[:, : int(vocab_limit)]
                        if need_conf:
                            fi_mx, fs_mx = gpu_argmax_conf(full_l2d)
                            mx.eval(fi_mx, fs_mx)  # guard: allow-eval
                            raw_idx = int(fi_mx.tolist()[0])  # guard: allow-sync
                            fs_row = fs_mx.tolist()[0]  # guard: allow-sync
                            st_i = (float(fs_row[0]), float(fs_row[1]), float(fs_row[2]))
                        else:
                            fi_mx = gpu_argmax_nan(full_l2d)
                            mx.eval(fi_mx)  # guard: allow-eval
                            raw_idx = int(fi_mx.tolist()[0])  # guard: allow-sync
                        row_mx = full_l2d[0]
                        if slice_leading_k is not None and raw_idx >= int(slice_leading_k) and on_slice_tail_hit is not None:
                            on_slice_tail_hit()

                def _lazy_step_logits(r: mx.array = row_mx) -> np.ndarray:
                    return _lazy_row_np(r)

                _lazy_step_logits.hidden_1d = hidden[0, step_i]  # type: ignore[attr-defined]
                return int(pick_token_gpu_fn(step_i, raw_idx, st_i, _lazy_step_logits))

            for i in range(k_len):
                target_tok = _pick_step(i)
                consumed_inputs = i + 1
                if target_tok >= 0 and target_tok == int(draft_tokens[i]):
                    emitted.append(target_tok)
                    if target_tok in stop_token_ids:
                        break
                else:
                    emitted.append(target_tok)
                    break
            else:
                bonus_tok = _pick_step(k_len)
                emitted.append(bonus_tok)
                consumed_inputs = k_len + 1
        else:
            if pick_token_fn is None:
                raise ValueError("verify_draft_sequence_b1 requires pick_token_fn or pick_token_gpu_fn")
            mx.eval(hidden, logits)  # guard: allow-eval
            logits_np = np.asarray(logits[0].astype(mx.float32))  # guard: allow-sync

            for i in range(k_len):
                target_tok = int(pick_token_fn(i, logits_np[i]))
                consumed_inputs = i + 1
                if target_tok >= 0 and target_tok == int(draft_tokens[i]):
                    emitted.append(target_tok)
                    if target_tok in stop_token_ids:
                        break
                else:
                    emitted.append(target_tok)
                    break
            else:
                # All K drafts matched without hitting stop_token_ids -> sample bonus token K!
                bonus_tok = int(pick_token_fn(k_len, logits_np[k_len]))
                emitted.append(bonus_tok)
                consumed_inputs = k_len + 1

        total_verify_len = k_len + 1
        conv_k = target_model.cfg.linear_conv_kernel_dim
        if consumed_inputs == total_verify_len:
            full_eval: list[mx.array] = []
            for entry in cache:
                if isinstance(entry, DeltaSlotCache):
                    had_tree_wy = entry._tree_wy_pending is not None
                    entry.commit_full_accepted(conv_k)
                    if had_tree_wy:
                        full_eval.extend(entry.eval_arrays())
            if full_eval:
                mx.eval(*full_eval)  # guard: allow-eval
        else:
            kv_idx = 0
            for entry in cache:
                if isinstance(entry, GrowingKVCache):
                    entry.rewind_to(kv_prev_offsets[kv_idx] + consumed_inputs)
                    kv_idx += 1
                elif isinstance(entry, DeltaSlotCache):
                    rb_exact = True if (exact_verify and entry._tree_wy_pending is None) else None
                    entry.rollback_to_accepted(consumed_inputs, conv_k, exact_order=rb_exact)
            # Ensure rolled-back GDN state / pending ReplaySSM ring buffers are evaluated cleanly without flushing
            to_eval: list[mx.array] = []
            for e in cache:
                if isinstance(e, DeltaSlotCache):
                    to_eval.extend(e.eval_arrays())
            if to_eval:
                mx.eval(*to_eval)  # guard: allow-eval
    except BaseException:
        _restore_target_cache(cache, pre_snap)
        raise

    accepted_hidden = hidden[:, :consumed_inputs, :]
    return emitted, accepted_hidden, consumed_inputs - 1
