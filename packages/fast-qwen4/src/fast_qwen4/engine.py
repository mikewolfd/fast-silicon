"""Single-request text, chat, and constrained JSON generation for Qwen4."""

from contextlib import ExitStack
from dataclasses import dataclass
import json
from threading import RLock

import mlx.core as mx
import numpy as np

from fast_shared.grammar import (
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    gather_topk_stats_mlx,
    safe_argmax_1d,
    sample_unconstrained,
    try_sample_topk_row,
)
from fast_shared.hw_check import host_phys_memory_bytes

from ._checkpoint import MTPWeightsMissingError, load_qwen4_mtp
from ._head import _logit_tile
from .chat import THINK_O, Qwen4ChatEncoder
from .grammar import Qwen4GrammarHelper
from .model import load_qwen4_model
from .paths import resolve_paths
from .ple import PrefillPLEPrefetcher
from .tokenizer import Qwen4Tokenizer
from .vocab import Qwen4VocabRemapper

_CACHE_LIMIT = 256 << 20
_LIMIT_LOCK = RLock()
_LIMIT_USERS = 0
_LIMIT_RESTORE = []


def _metal_active():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _set_cap(name, limit, *, zero_is_unset=False):
    setter = getattr(mx, name, None)
    if not callable(setter) or limit <= 0:
        return
    try:
        old = setter(limit)
        if (old != 0 or not zero_is_unset) and old <= limit:
            setter(old)
        else:
            _LIMIT_RESTORE.append((setter, old))
    except (RuntimeError, ValueError, NotImplementedError):
        pass


class Qwen4MemoryLimits:
    """Share process-wide MLX memory caps and restore them after the last user."""

    def __init__(self):
        self._active = False

    def __enter__(self):
        global _LIMIT_USERS
        with _LIMIT_LOCK:
            if self._active or not _metal_active():
                return self
            if _LIMIT_USERS == 0:
                _set_cap("set_cache_limit", _CACHE_LIMIT)
                try:
                    rec = int(
                        mx.device_info().get("max_recommended_working_set_size", 0)
                    )
                    host = host_phys_memory_bytes(default=0)
                    _set_cap(
                        "set_wired_limit",
                        min(rec, 72 * host // 100),
                        zero_is_unset=True,
                    )
                except (
                    AttributeError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    NotImplementedError,
                ):
                    pass
            _LIMIT_USERS += 1
            self._active = True
        return self

    def __exit__(self, *_):
        global _LIMIT_USERS
        with _LIMIT_LOCK:
            if self._active:
                self._active = False
                _LIMIT_USERS -= 1
                if _LIMIT_USERS == 0:
                    while _LIMIT_RESTORE:
                        setter, limit = _LIMIT_RESTORE.pop()
                        try:
                            setter(limit)
                        except (RuntimeError, ValueError, NotImplementedError):
                            pass


@dataclass
class GenerationItem:
    text: str
    token_ids: list[int]
    finish_reason: str
    telemetry: list[list[float]] | None = None
    message: dict | None = None


def _json_brackets_open(data):
    depth = 0
    quoted = escaped = False
    for b in data:
        if quoted:
            if escaped:
                escaped = False
            elif b == ord("\\"):
                escaped = True
            elif b == ord('"'):
                quoted = False
        elif b == ord('"'):
            quoted = True
        elif b in b"[{":
            depth += 1
        elif b in b"]}":
            depth -= 1
    return quoted or depth > 0


class FastQwen4Engine:
    """Load a local checkpoint or preset and reuse it across generation requests."""

    def __init__(
        self,
        model_dir=None,
        *,
        local_files_only=True,
        model=None,
        tokenizer=None,
        vocab_out=None,
        home=None,
        prefill_chunk_size=512,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        load_mtp="auto",
        **load_options,
    ):
        if prefill_chunk_size < 1:
            raise ValueError("prefill_chunk_size must be positive")
        if load_mtp not in ("auto", False, True):
            raise ValueError(
                f"load_mtp must be 'auto', False, or True; got {load_mtp!r}"
            )
        self._lock = RLock()
        self._limits = Qwen4MemoryLimits()
        self._closed = False
        self.model = None
        self.prefill_chunk_size = prefill_chunk_size
        self.gdn_state_mode = gdn_state_mode
        self.kv_mode = kv_mode
        self._load_mtp_policy = load_mtp
        self._mtp_unavailable = False
        self._model_dir = None
        self.last_mtp_stats = None
        self._limits.__enter__()
        try:
            if model is None:
                paths = resolve_paths(home)
                directory = paths.resolve_model_dir(
                    model_dir, local_files_only=local_files_only
                )
                self._model_dir = directory
                tokenizer = tokenizer or Qwen4Tokenizer(directory)
                if vocab_out not in (None, "full", "off"):
                    load_options["vocab_remapper"] = Qwen4VocabRemapper(
                        tokenizer,
                        profile=vocab_out,
                        cache_dir=paths.vocab_dir,
                    )
                # Exclude checkpoint padding rows from text and grammar sampling.
                load_options.setdefault(
                    "active_vocab_size", tokenizer.mapped_vocab_size
                )
                # Defer MTP tensor loading until the first eligible B=1 request.
                load_options["load_mtp"] = False
                model = load_qwen4_model(directory, **load_options)
            else:
                self._model_dir = getattr(model, "_model_dir", None)
            self.model = model
            if tokenizer is None:
                raise ValueError(
                    "A tokenizer is required when passing a prebuilt Qwen4 model"
                )
            self.tokenizer = tokenizer
            self.new_to_old = (
                np.arange(model.active_vocab_size, dtype=np.int32)
                if model.sample_indices is None
                else model.sample_indices
            )
            self.old_to_new = np.full(model.active_vocab_size, -1, dtype=np.int32)
            self.old_to_new[self.new_to_old] = np.arange(
                len(self.new_to_old), dtype=np.int32
            )
            self.stop_ids = frozenset(
                (
                    tokenizer.eos_token_id,
                    tokenizer.endoftext_id,
                    model.config.eos_id,
                )
            )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Qwen4 engine is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    if self.model is not None:
                        try:
                            self.model.close()
                        finally:
                            self.model = None
                finally:
                    self._limits.__exit__(None, None, None)

    def ensure_mtp_loaded(self, *, required: bool | None = None) -> bool:
        """Lazily load `mtp.*` tensors on the first eligible `B == 1` request."""
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("Qwen4 engine is closed")
            if self._load_mtp_policy is False:
                if required:
                    raise RuntimeError("MTP loading is prohibited (load_mtp=False)")
                return False
            if self.model.mtp is not None:
                return True
            need = (self._load_mtp_policy is True) if required is None else bool(required)
            if self._mtp_unavailable and not need:
                return False
            if self._model_dir is None:
                self._mtp_unavailable = True
                if need:
                    raise MTPWeightsMissingError(
                        "MTP required but prebuilt model has no mtp module or checkpoint directory"
                    )
                return False
            try:
                load_qwen4_mtp(
                    self.model,
                    self._model_dir,
                    fp32_router=bool(getattr(self.model, "_fp32_router", False)),
                )
            except MTPWeightsMissingError:
                self._mtp_unavailable = True
                if need:
                    raise
                return False
            return True

    def _resolve_mtp_draft_k(
        self,
        *,
        has_grammar: bool,
        speculative: bool | None,
    ) -> int:
        """Resolve B=1 draft depth `K` and lazily load MTP only when eligible."""
        if speculative is False:
            return 0
        if self._load_mtp_policy is False:
            if speculative is True:
                raise RuntimeError("speculative=True conflicts with load_mtp=False")
            return 0
        from .mtp import recommended_mtp_draft_k

        chip_k = recommended_mtp_draft_k(1, has_grammar=has_grammar)
        if chip_k < 1:
            if speculative is True:
                chip_k = 3 if has_grammar else 4
            else:
                return 0
        required = bool(self._load_mtp_policy is True or speculative is True)
        if not self.ensure_mtp_loaded(required=required):
            return 0
        return chip_k

    def _forward(self, tokens, cache, precomputed=None):
        inputs = mx.array(tokens, dtype=mx.int32)
        hidden = self.model.forward_hidden(
            inputs,
            cache,
            host_token_ids=tokens,
            ple_embeds_override=precomputed,
        )[:, -1, :]
        mx.async_eval(hidden)
        return hidden

    def _prefill(self, ids, cache):
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
            }
            for start in range(0, len(ids), size):
                sl = slice(start, min(start + size, len(ids)))
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                hidden = self._forward(tokens[:, sl], cache, embeds)
            return hidden

    def _prefill_with_streams(self, ids, cache, mtp_tracker):
        """Prefill target cache chunkwise while warming MTP with shifted `(tok[i+1], stream[i])` pairs."""
        tokens = np.asarray([ids], dtype=np.int32)
        size = self.prefill_chunk_size
        prev_stream = None
        mtp_pos = 0
        with ExitStack() as stack:
            plans = {
                i: iter(
                    stack.enter_context(
                        PrefillPLEPrefetcher(
                            table,
                            tokens,
                            cache.ple_states[i].prev_tokens,
                            chunk_size=size,
                        )
                    )
                )
                for i, table in self.model.ple_embeddings.items()
            }
            for start in range(0, len(ids), size):
                stop = min(start + size, len(ids))
                sl = slice(start, stop)
                embeds = {}
                for i, plan in plans.items():
                    _, embeds[i], cache.ple_states[i].prev_tokens = next(plan)
                chunk_np = tokens[:, sl]
                _, streams_chunk = self.model.forward_hidden(
                    mx.array(chunk_np, dtype=mx.int32),
                    cache,
                    host_token_ids=chunk_np,
                    ple_embeds_override=embeds,
                    return_streams=True,
                )
                chunk_ids = ids[start:stop]
                w = len(chunk_ids)
                if prev_stream is not None:
                    warm_streams = (
                        prev_stream
                        if w == 1
                        else mx.concatenate(
                            [prev_stream, streams_chunk[:, :-1, :]], axis=1
                        )
                    )
                    mtp_tracker.warm_chunk(chunk_ids, warm_streams, mtp_pos)
                    mtp_pos += w
                elif w > 1:
                    mtp_tracker.warm_chunk(
                        chunk_ids[1:], streams_chunk[:, :-1, :], mtp_pos
                    )
                    mtp_pos += w - 1
                prev_stream = streams_chunk[:, -1:, :]
            return prev_stream

    def _decode(self, token_id, cache):
        # PLEState hashes original IDs and maintains the previous two tokens.
        # Delegate lookup to forward_hidden so Layer 0 GPU overlaps PLE lookup.
        tokens = np.asarray([[token_id]], dtype=np.int32)
        return self._forward(tokens, cache)

    def _choose(
        self,
        hidden,
        ids,
        helper,
        matcher,
        *,
        temperature,
        top_p,
        rng,
        telemetry,
        loop_abort=True,
        scored_logits=None,
        scored_argmax=None,
    ):
        row = hidden.reshape(-1)
        logits = None if scored_logits is None else scored_logits.reshape(-1)
        stats = None
        allowed = (
            helper.active_valid_mask(matcher)
            if helper is not None and telemetry
            else None
        )
        mask = mx.array(allowed) if allowed is not None else None
        idx = None
        precomputed_argmax = None
        if logits is not None:
            if telemetry:
                idx, summary = _logit_tile(logits, 0, True, mask)
                stats = mx.stack(
                    (summary[2], summary[3], summary[0] - summary[1], summary[4])
                )
                stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                mx.async_eval(idx, stats)
            elif temperature == 0:
                if scored_argmax is not None:
                    precomputed_argmax = int(scored_argmax)
                else:
                    best_idx = mx.argmax(logits).astype(mx.int32)
                    idx = mx.where(mx.any(mx.isnan(logits)), -1, best_idx)
                    mx.async_eval(idx)
            else:
                mx.async_eval(logits)
        elif scored_argmax is not None and temperature == 0 and not telemetry:
            precomputed_argmax = int(scored_argmax)
        elif temperature == 0:
            result = self.model.lm_head_argmax(
                row, telemetry=telemetry, valid_mask=mask
            )
            idx = result[1]
            stats = result[2] if telemetry else None
            mx.async_eval(idx) if stats is None else mx.async_eval(idx, stats)
        else:
            logits = self.model.lm_head(row)
            if telemetry:
                idx, summary = _logit_tile(logits, 0, True, mask)
                stats = mx.stack(
                    (summary[2], summary[3], summary[0] - summary[1], summary[4])
                )
                stats = mx.where(idx < 0, mx.full_like(stats, mx.nan), stats)
                mx.async_eval(idx, stats)
            else:
                mx.async_eval(logits)

        penalties = (
            compute_loop_breaker_penalties(
                ids,
                window=96,
                min_prior_hits=5 if helper is not None else 4,
                stop_token_ids=self.stop_ids,
            )
            if loop_abort
            else {}
        )
        if precomputed_argmax is not None:
            argmax = precomputed_argmax
        else:
            argmax = -1 if idx is None else int(idx.item())

        def active_logits():
            nonlocal logits
            if logits is None:
                logits = self.model.lm_head(row)
            return np.asarray(logits.astype(mx.float32))

        if penalties and (
            temperature > 0 or argmax < 0 or int(self.new_to_old[argmax]) in penalties
        ):
            work, argmax = apply_loop_breaker_penalties_1d(
                active_logits(), penalties, self.old_to_new
            )
        else:
            work = None
        if helper is not None:
            # A masked greedy winner may expose a repeated *allowed* token.
            def adjusted_logits():
                if work is not None:
                    return work
                raw = active_logits()
                return (
                    apply_loop_breaker_penalties_1d(raw, penalties, self.old_to_new)[0]
                    if penalties
                    else raw
                )

            def full_logits():
                raw = np.asarray(
                    self.model.compute_full_logits_1d(row).astype(mx.float32)
                )
                pad = max(0, helper.ltok.vocab_size - raw.size)
                return np.pad(raw, (0, pad), constant_values=-np.inf) if pad else raw

            picked, _ = helper.pick_valid_token(
                matcher,
                adjusted_logits,
                argmax,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=self.model.sample_indices is not None
                and self.model._cold_lm_head is not None,
                full_logits_1d=full_logits,
            )
        elif temperature == 0:
            picked = int(self.new_to_old[argmax]) if argmax >= 0 else -1
        else:
            picked = None
            if work is None and top_p < 1:
                gathered = gather_topk_stats_mlx(
                    logits[None], temperature=temperature, top_k=128
                )
                if gathered is not None:
                    top_idx, top_vals, lse = gathered
                    picked = try_sample_topk_row(
                        top_idx[0],
                        top_vals[0],
                        lse[0],
                        self.new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                    )
            if picked is None:
                work = active_logits() if work is None else work
                picked = sample_unconstrained(
                    work,
                    self.new_to_old,
                    safe_argmax_1d(work),
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                )
        return int(picked), None if stats is None else stats.tolist()

    def generate(
        self,
        prompt,
        *,
        max_tokens=512,
        temperature=0.0,
        top_p=1.0,
        seed=None,
        json_schema=None,
        whitespace_flexible=None,
        collect_telemetry=False,
        loop_abort=True,
        speculative=None,
    ):
        """Generate from raw text or original token IDs. Chat applies the chat template."""
        if (
            max_tokens < 0
            or not np.isfinite(temperature)
            or temperature < 0
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid generation limits or sampling parameters")
        if speculative not in (None, False, True):
            raise ValueError(
                f"speculative must be None, False, or True; got {speculative!r}"
            )
        with self._lock:
            if self._closed:
                raise RuntimeError("Qwen4 engine is closed")
            self.last_mtp_stats = None
            tokens = (
                self.tokenizer.encode(prompt)
                if isinstance(prompt, str)
                else list(prompt)
            )
            if not tokens:
                tokens = [self.tokenizer.bos_token_id or self.model.config.eos_id]
            helper = matcher = None
            output = []
            if json_schema is not None:
                helper = Qwen4GrammarHelper(
                    self.tokenizer,
                    json_schema,
                    self.new_to_old,
                    whitespace_flexible=whitespace_flexible,
                )
                matcher = helper.new_matcher()
                output = list(helper.upfront_ff[:max_tokens])
            stats = [] if collect_telemetry else None
            reason = "length"
            if len(output) < max_tokens and (
                matcher is None or not matcher.is_stopped()
            ):
                cap = len(tokens) + max_tokens
                if cap > self.model.config.max_position_embeddings:
                    raise ValueError(
                        "Prompt and generation budget exceed the configured context"
                    )
                if (
                    speculative is not False
                    and temperature == 0
                    and not collect_telemetry
                    and (max_tokens - len(output)) > 1
                ):
                    draft_k = self._resolve_mtp_draft_k(
                        has_grammar=(helper is not None),
                        speculative=speculative,
                    )
                    if draft_k > 0:
                        from .mtp import (
                            MAX_MTP_DRAFT_K,
                            _MtpDraftTracker,
                            run_decode_mtp,
                        )
                        from .rolling import Qwen4B1State

                        cache = self.model.make_cache(
                            cap,
                            gdn_state_mode=self.gdn_state_mode,
                            kv_mode=self.kv_mode,
                        )
                        prompt_in = tokens + output
                        mtp_tracker = _MtpDraftTracker(
                            self.model, cap + MAX_MTP_DRAFT_K + 4
                        )
                        last_streams = self._prefill_with_streams(
                            prompt_in, cache, mtp_tracker
                        )
                        b1_state = Qwen4B1State(
                            doc_index=0,
                            phase="answer",
                            cache=cache,
                            next_position=len(prompt_in),
                            last_streams=last_streams,
                            context_ids=tuple(prompt_in),
                            output_ids=tuple(output),
                            remaining_tokens=max_tokens - len(output),
                            grammar=helper,
                            matcher=matcher,
                            rng=np.random.default_rng(seed),
                            temperature=0.0,
                            top_p=float(top_p),
                            stop_ids=(
                                self.stop_ids
                                if helper is None
                                else frozenset((helper.eos_token_id,))
                            ),
                            loop_abort=bool(loop_abort),
                            telemetry=None,
                        )
                        return run_decode_mtp(
                            self,
                            b1_state,
                            draft_k=draft_k,
                            mtp_tracker=mtp_tracker,
                        )
                cache = self.model.make_cache(
                    cap, gdn_state_mode=self.gdn_state_mode, kv_mode=self.kv_mode
                )
                hidden = self._prefill(tokens + output, cache)
                rng = np.random.default_rng(seed)
                pipelined = (
                    temperature == 0
                    and helper is None
                    and not collect_telemetry
                    and not loop_abort
                    and self.model.can_use_fast_b1_decode(cache)
                )
                tok_arr = None
                if pipelined:
                    remap = (
                        mx.array(self.new_to_old)
                        if self.model.sample_indices is not None
                        else None
                    )
                    _, tok_arr = self.model.lm_head_argmax(hidden)
                    mx.async_eval(tok_arr)
                while len(output) < max_tokens:
                    next_layer = None
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    if pipelined:
                        # The token stays on the GPU for layer 0. The host reads
                        # the same token to check stop IDs and fetch PLE rows.
                        if len(output) + 1 < max_tokens:
                            safe_id = mx.maximum(tok_arr, 0)
                            input_id = safe_id if remap is None else remap[safe_id]
                            next_layer = self.model.start_decode_b1(
                                input_id.reshape(1, 1), cache
                            )
                        idx = int(tok_arr.item())
                        picked, step = (
                            (int(self.new_to_old[idx]) if idx >= 0 else -1),
                            None,
                        )
                    else:
                        picked, step = self._choose(
                            hidden,
                            output,
                            helper,
                            matcher,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                            telemetry=collect_telemetry,
                            loop_abort=loop_abort,
                        )
                    if picked < 0:
                        reason = "invalid_logits"
                        break
                    if matcher is not None and not matcher.validate_tokens([picked]):
                        reason = "no_valid_token"
                        break
                    if picked in (
                        self.stop_ids if matcher is None else {helper.eos_token_id}
                    ):
                        reason = "stop"
                        break
                    if matcher is not None:
                        matcher.consume_token(picked)
                    output.append(picked)
                    if stats is not None:
                        stats.append(step)
                    if loop_abort and _is_repeat_abort(output, matcher, self.tokenizer):
                        reason = "loop"
                        break
                    if matcher is not None and matcher.is_stopped():
                        reason = "stop"
                        break
                    if next_layer is not None:
                        hidden = self.model.finish_decode_b1(
                            next_layer, cache, np.asarray([[picked]], dtype=np.int32)
                        )
                        _, tok_arr = self.model.lm_head_argmax(hidden)
                        mx.async_eval(tok_arr)
                    elif len(output) < max_tokens:
                        hidden = self._decode(picked, cache)
            if (
                reason == "length"
                and matcher is not None
                and matcher.is_accepting()
                and len(output) >= len(helper.upfront_ff)
            ):
                reason = "stop"
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            return GenerationItem(text, output, reason, stats)

    def chat(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **options,
    ):
        if enable_thinking is None and reasoning_effort is None:
            enable_thinking = False
        effort = Qwen4ChatEncoder.normalize_thinking_controls(
            enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
        )
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        result = self.generate(prompt, **options)
        if options.get("json_schema") is None and result.finish_reason == "stop":
            body = result.token_ids
            if effort != "off":
                body = self.tokenizer.encode(THINK_O, allow_special=True) + body
            result.message = self.tokenizer.parse_assistant_response_ids(
                body, tools=tools
            )
            result.text = result.message["content"] or ""
        return result

    def extract_json(self, prompt, schema, **options):
        """Generate and parse one complete schema-constrained JSON value."""
        result = self.generate(prompt, json_schema=schema, **options)
        if result.finish_reason != "stop":
            raise ValueError(
                f"Qwen4 did not finish JSON generation ({result.finish_reason})"
            )
        return json.loads(result.text)


def _is_repeat_abort(ids, matcher, tokenizer):
    hits = 5 if matcher is not None else 4
    if len(ids) < 4 * (hits + 1):
        return False
    tail = ids[-96:]
    gram = tail[-4:]
    # Count non-overlapping prior copies. Penalties already handle shorter cycles.
    count = pos = 0
    while pos <= len(tail) - 8:
        if tail[pos : pos + 4] == gram:
            count += 1
            pos += 4
        else:
            pos += 1
    if count < hits:
        return False
    if matcher is not None and not matcher.is_accepting():
        return False
    body = tokenizer.decode_bytes(ids)
    is_json = matcher is not None or body.lstrip().startswith((b"{", b"["))
    return not (is_json and _json_brackets_open(body))


__all__ = ["FastQwen4Engine", "GenerationItem", "Qwen4MemoryLimits"]
