"""Shared `llguidance` structured JSON grammar compiler, zero-alloc bitmask helper, and schema validator."""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import json
import os
import re
import threading
from typing import AbstractSet, Any, Callable, Sequence

import numpy as np


DEFAULT_MAX_WHITESPACE_RUN: int = 32
_JSON_WS_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D))  # space, tab, LF, CR
_PROFILE_CACHE_LOCK = threading.Lock()
_PROFILE_CACHE: OrderedDict[tuple[int, int], "WhitespaceProfile"] = OrderedDict()
_MAX_PROFILE_CACHE = 4


class WhitespaceProfile:
    """Precomputed per-token JSON leading-whitespace lengths and lazy `uint32` exclusion bitmasks.

    Costs `~512 KiB` (`uint16[262144]`) plus `32 KiB` per distinct remaining-run bitmask lazily,
    preventing infinite indentation runaway in flexible JSON without expanding compiled grammars
    (contrast XGrammar `max_whitespace_cnt=32` inflating 262K grammars from `0.3 MiB` to `1.2 GiB`).
    """

    def __init__(self, ltok: Any) -> None:
        self.ltok = ltok
        vocab_size = int(ltok.vocab_size)
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        used = vocab_size % 32
        self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))

        leading = np.zeros(vocab_size, dtype=np.uint16)
        decode_bytes = ltok.decode_bytes
        ws = _JSON_WS_BYTES
        for tid in range(vocab_size):
            raw = decode_bytes([tid])
            if raw and raw[0] in ws:
                cnt = 0
                for b in raw:
                    if b in ws:
                        cnt += 1
                    else:
                        break
                leading[tid] = min(cnt, 65535)
        self.leading_ws = leading
        self._mask_lock = threading.Lock()
        self._exceed_masks: dict[int, np.ndarray] = {}

    def token_bytes(self, token_id: int) -> bytes:
        if 0 <= token_id < self.vocab_size:
            return bytes(self.ltok.decode_bytes([int(token_id)]))
        return b""

    def exceeding_mask(self, remaining: int) -> np.ndarray:
        """Return `uint32[words]` bitmask with bit `tid` set iff `leading_ws[tid] > remaining`."""
        rem = max(0, int(remaining))
        with self._mask_lock:
            cached = self._exceed_masks.get(rem)
            if cached is not None:
                return cached
        bad_ids = np.flatnonzero(self.leading_ws > rem).astype(np.int64)
        mask = np.zeros(self.words, dtype=np.uint32)
        if bad_ids.size > 0:
            np.bitwise_or.at(mask, bad_ids >> 5, np.uint32(1) << (bad_ids & 31).astype(np.uint32))
        mask.setflags(write=False)
        with self._mask_lock:
            self._exceed_masks[rem] = mask
        return mask

    @property
    def cached_mask_bytes(self) -> int:
        with self._mask_lock:
            return int(self.leading_ws.nbytes) + sum(int(m.nbytes) for m in self._exceed_masks.values())


def get_whitespace_profile(ltok: Any) -> WhitespaceProfile:
    """Return process-cached `WhitespaceProfile` for `ltok`."""
    key = (id(ltok), int(ltok.vocab_size))
    with _PROFILE_CACHE_LOCK:
        prof = _PROFILE_CACHE.get(key)
        if prof is not None and prof.ltok is ltok:
            _PROFILE_CACHE.move_to_end(key)
            return prof
    prof = WhitespaceProfile(ltok)
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE[key] = prof
        _PROFILE_CACHE.move_to_end(key)
        while len(_PROFILE_CACHE) > _MAX_PROFILE_CACHE:
            _PROFILE_CACHE.popitem(last=False)
    return prof


class WhitespaceGuard:
    """Tracks inter-token JSON whitespace runs (ignoring strings) and caps consecutive whitespace at `limit`."""

    _HISTORY_LIMIT = 256

    def __init__(self, limit: int, profile: WhitespaceProfile) -> None:
        if int(limit) <= 0:
            raise ValueError(f"WhitespaceGuard limit must be positive, got {limit}")
        self.limit = int(limit)
        self.profile = profile
        self.in_string = False
        self.escaped = False
        self.run = 0
        self._history: list[tuple[bool, bool, int]] = []

    def reset(self) -> None:
        self.in_string = False
        self.escaped = False
        self.run = 0
        self._history.clear()

    def deep_copy(self) -> WhitespaceGuard:
        """Return an independent copy preserving whitespace-run, string/escape, and rollback history state."""
        cloned = type(self)(self.limit, self.profile)
        cloned.in_string = self.in_string
        cloned.escaped = self.escaped
        cloned.run = self.run
        cloned._history = list(self._history)
        return cloned

    def _advance_bytes(
        self,
        raw: bytes,
        in_string: bool,
        escaped: bool,
        run: int,
    ) -> tuple[bool, bool, int]:
        ws = _JSON_WS_BYTES
        for b in raw:
            if in_string:
                if escaped:
                    escaped = False
                elif b == 0x5C:  # backslash
                    escaped = True
                elif b == 0x22:  # quote
                    in_string = False
                    run = 0
            elif b == 0x22:  # quote
                in_string = True
                run = 0
            elif b in ws:
                run += 1
            else:
                run = 0
        return in_string, escaped, run

    def accept(self, token_id: int) -> None:
        self._history.append((self.in_string, self.escaped, self.run))
        if len(self._history) > self._HISTORY_LIMIT:
            del self._history[: len(self._history) - self._HISTORY_LIMIT]
        raw = self.profile.token_bytes(int(token_id))
        self.in_string, self.escaped, self.run = self._advance_bytes(raw, self.in_string, self.escaped, self.run)

    def accept_many(self, token_ids: Sequence[int]) -> None:
        for tid in token_ids:
            self.accept(int(tid))

    def rollback(self, count: int) -> None:
        n = int(count)
        if n <= 0:
            return
        if n <= len(self._history):
            self.in_string, self.escaped, self.run = self._history[-n]
            del self._history[-n:]
        else:
            self.reset()

    def would_exceed(self, token_id: int) -> bool:
        if self.in_string:
            return False
        tid = int(token_id)
        if not (0 <= tid < self.profile.vocab_size):
            return False
        remaining = max(0, self.limit - self.run)
        return int(self.profile.leading_ws[tid]) > remaining

    def would_exceed_sequence(self, token_ids: Sequence[int]) -> bool:
        if not token_ids:
            return False
        if len(token_ids) == 1:
            return self.would_exceed(int(token_ids[0]))
        in_str, esc, run = self.in_string, self.escaped, self.run
        lim = self.limit
        lead = self.profile.leading_ws
        vsz = self.profile.vocab_size
        for tid_raw in token_ids:
            tid = int(tid_raw)
            if not in_str and 0 <= tid < vsz and int(lead[tid]) > max(0, lim - run):
                return True
            in_str, esc, run = self._advance_bytes(self.profile.token_bytes(tid), in_str, esc, run)
        return False

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        """Clear tokens that would exceed `limit` from `mask_u32` in place, unless that leaves zero survivors."""
        if self.in_string:
            return False
        remaining = max(0, self.limit - self.run)
        blocked = self.profile.exceeding_mask(remaining)
        n_words = min(len(mask_u32), len(blocked))
        if n_words == 0:
            return False
        survivors = mask_u32[:n_words] & (~blocked[:n_words])
        if n_words == self.profile.words:
            survivors[n_words - 1] &= self.profile.last_word_mask
        if not bool(np.any(survivors != 0)):
            return False
        mask_u32[:n_words] = survivors
        return True


class WhitespaceGuardedMatcher:
    """Drop-in `LLMatcher` wrapper applying `WhitespaceGuard` to token validation and bitmasks."""

    __slots__ = ("_inner", "_guard")

    def __init__(self, inner: Any, guard: WhitespaceGuard) -> None:
        self._inner = inner
        self._guard = guard

    @property
    def whitespace_guard(self) -> WhitespaceGuard:
        return self._guard

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        if self._guard.would_exceed_sequence(toks):
            return False
        raw = self._inner.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        if len(toks) == 1:
            t0 = toks[0]
            if self._guard.would_exceed(t0):
                return 0
            n = int(self._inner.try_consume_tokens(toks))
            if n == 1:
                self._guard.accept(t0)
            return n
        # Multi-token: single-pass prefix scan caching intermediate states so accepted tokens
        # do not invoke `_advance_bytes` a second time.
        guard = self._guard
        in_str, esc, run = guard.in_string, guard.escaped, guard.run
        lim = guard.limit
        lead = guard.profile.leading_ws
        vsz = guard.profile.vocab_size
        tok_bytes = guard.profile.token_bytes
        adv = guard._advance_bytes
        states: list[tuple[bool, bool, int]] = [(in_str, esc, run)]
        allowed_len = 0
        for tid in toks:
            if not in_str and 0 <= tid < vsz and int(lead[tid]) > max(0, lim - run):
                break
            in_str, esc, run = adv(tok_bytes(tid), in_str, esc, run)
            states.append((in_str, esc, run))
            allowed_len += 1
        if allowed_len == 0:
            return 0
        n = int(self._inner.try_consume_tokens(toks[:allowed_len]))
        if n > 0:
            eff_n = min(n, allowed_len)
            hist = guard._history
            hist.extend(states[:eff_n])
            if len(hist) > guard._HISTORY_LIMIT:
                del hist[: len(hist) - guard._HISTORY_LIMIT]
            guard.in_string, guard.escaped, guard.run = states[eff_n]
        return n

    def consume_token(self, tok_id: int) -> bool:
        ok = bool(self._inner.consume_token(int(tok_id)))
        if ok:
            self._guard.accept(int(tok_id))
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        ok = bool(self._inner.consume_tokens(toks))
        if ok:
            self._guard.accept_many(toks)
        return ok

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if self._inner.rollback(n) is False:
            return False
        self._guard.rollback(n)
        return True

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)
        n_words = int(nbytes) // 4
        if n_words > 0:
            c_arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            mask_view = np.ctypeslib.as_array(c_arr)
            self._guard.restrict_mask_u32(mask_view)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> WhitespaceGuardedMatcher:
        """Return an independent `WhitespaceGuardedMatcher` cloning both `_inner` and `_guard`."""
        inner_copy = self._inner.deep_copy() if self._inner is not None else None
        return type(self)(inner_copy, self._guard.deep_copy())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def normalize_json_schema(schema: str | dict[str, Any]) -> str:
    if isinstance(schema, str):
        return schema
    return json.dumps(schema, ensure_ascii=False)


def validate_json_against_schema(
    val: Any,
    sch: dict[str, Any],
    root: dict[str, Any] | None = None,
    path: str = "$",
) -> None:
    """Lightweight recursive JSON Schema subset validator (object/array/string/int/num/bool/enum/$ref)."""
    eff_root = root if root is not None else sch
    if "$ref" in sch:
        ref = sch["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
            raise ValueError(f"{path}: unsupported $ref {ref!r}")
        sch = eff_root["$defs"][ref[len("#/$defs/") :]]
    t = sch.get("type")
    if t == "object":
        if not isinstance(val, dict):
            raise ValueError(f"{path}: expected object, got {type(val).__name__}")
        for req in sch.get("required", []):
            if req not in val:
                raise ValueError(f"{path}: missing required key {req!r}")
        props = sch.get("properties", {})
        if sch.get("additionalProperties") is False:
            extra = set(val.keys()) - set(props.keys())
            if extra:
                raise ValueError(f"{path}: unexpected keys {sorted(extra)}")
        for k, v in val.items():
            if k in props:
                validate_json_against_schema(v, props[k], eff_root, f"{path}.{k}")
    elif t == "array":
        if not isinstance(val, list):
            raise ValueError(f"{path}: expected array, got {type(val).__name__}")
        if "maxItems" in sch and len(val) > sch["maxItems"]:
            raise ValueError(f"{path}: len {len(val)} > maxItems {sch['maxItems']}")
        if "items" in sch:
            for idx, item in enumerate(val):
                validate_json_against_schema(item, sch["items"], eff_root, f"{path}[{idx}]")
    elif t == "string":
        if not isinstance(val, str):
            raise ValueError(f"{path}: expected string, got {type(val).__name__}")
    elif t == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{path}: expected integer, got {type(val).__name__}")
        if "minimum" in sch and val < sch["minimum"]:
            raise ValueError(f"{path}: {val} < minimum {sch['minimum']}")
        if "maximum" in sch and val > sch["maximum"]:
            raise ValueError(f"{path}: {val} > maximum {sch['maximum']}")
    elif t == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{path}: expected number, got {type(val).__name__}")
    elif t == "boolean":
        if not isinstance(val, bool):
            raise ValueError(f"{path}: expected boolean, got {type(val).__name__}")
    elif t == "null":
        if val is not None:
            raise ValueError(f"{path}: expected null, got {type(val).__name__}")
    if "enum" in sch and val not in sch["enum"]:
        raise ValueError(f"{path}: {val!r} not in enum {sch['enum']}")


def safe_argmax_1d(logits_1d: Any) -> int:
    """Return `int(np.argmax(logits_1d))`, or `-1` when empty or any `NaN` entry is present."""
    arr = np.asarray(logits_1d)
    if arr.size == 0 or bool(np.isnan(arr).any()):
        return -1
    return int(np.argmax(arr))


def _sample_from_logits(
    logits_1d: np.ndarray,
    new_to_old: np.ndarray,
    *,
    temperature: float,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    if bool(np.isnan(logits_1d).any()):
        return -1
    gen = rng if rng is not None else np.random.default_rng()
    eff_t = float(temperature)
    max_logit = float(np.max(logits_1d))
    if not np.isfinite(max_logit):
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1

    # Exact top-K argpartition fast path: when top_p < 1.0 and top-256 already covers
    # strictly >= top_p mass (with zero boundary ties), sort only 256 items instead of 248K.
    n_vocab = int(logits_1d.shape[0])
    p_top = float(top_p)
    if p_top < 1.0 and n_vocab > 256:
        k_sub = 256
        top_idx = np.argpartition(logits_1d, n_vocab - k_sub)[n_vocab - k_sub :]
        top_scaled = (logits_1d[top_idx].astype(np.float64) - max_logit) / eff_t
        top_exp = np.exp(top_scaled)
        # Compute exact full-vocab partition sum Z in float32/float64 only when needed.
        scaled_all = (logits_1d.astype(np.float32) - np.float32(max_logit)) / np.float32(eff_t)
        total_sum = float(np.sum(np.exp(scaled_all), dtype=np.float64))
        if np.isfinite(total_sum) and total_sum > 0.0:
            sub_probs = top_exp / total_sum
            sub_order = np.lexsort((top_idx, -sub_probs))
            sorted_sub_p = sub_probs[sub_order]
            # Exclude the entire boundary tie group so argpartition ties never bias selection.
            strict_n = int(np.sum(sorted_sub_p > sorted_sub_p[-1]))
            if strict_n >= 1 and float(np.sum(sorted_sub_p[:strict_n])) > p_top:
                cdf = np.cumsum(sorted_sub_p[:strict_n])
                cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
                keep_n = max(1, min(cutoff, strict_n))
                keep = top_idx[sub_order[:keep_n]]
                keep_p = sorted_sub_p[:keep_n]
                keep_p = keep_p / float(keep_p.sum())
                j = int(gen.choice(keep, p=keep_p))
                return int(new_to_old[j])

    scaled = (logits_1d.astype(np.float64) - max_logit) / eff_t
    probs = np.exp(scaled)
    s = float(probs.sum())
    if not np.isfinite(s) or s <= 0.0:
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    probs /= s
    if p_top < 1.0:
        order = np.argsort(-probs)
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
        keep = order[: max(1, cutoff)]
        sub_p = probs[keep]
        sub_p /= sub_p.sum()
        j = int(gen.choice(keep, p=sub_p))
        return int(new_to_old[j])
    j = int(gen.choice(len(probs), p=probs))
    return int(new_to_old[j])


def sample_unconstrained(
    logits_1d: np.ndarray,
    new_to_old: np.ndarray,
    argmax_idx: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        if 0 <= argmax_idx < len(new_to_old):
            return int(new_to_old[argmax_idx])
        best = safe_argmax_1d(logits_1d)
        return int(new_to_old[best]) if best >= 0 else -1
    return _sample_from_logits(logits_1d, new_to_old, temperature=temperature, top_p=top_p, rng=rng)


def try_sample_topk_row(
    top_idx: np.ndarray,
    top_vals: np.ndarray,
    lse: float,
    new_to_old: np.ndarray,
    *,
    temperature: float,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> int | None:
    """Exact top-K nucleus/categorical sample from GPU top-K stats; return None if fallback needed."""
    eff_t = float(temperature)
    if (
        eff_t <= 0.0
        or not np.isfinite(eff_t)
        or not np.isfinite(lse)
        or top_vals.size < 2
        or bool(np.isnan(top_vals).any())
        or not bool(np.all(np.isfinite(top_vals)))
    ):
        return None
    probs = np.exp(top_vals.astype(np.float64) / eff_t - float(lse))
    if not bool(np.all(np.isfinite(probs))):
        return None
    order = np.lexsort((top_idx, -probs))
    sorted_p = probs[order]
    sorted_idx = top_idx[order]
    p_top = float(top_p)
    # Exclude the entire boundary tie group so argpartition ties never bias nucleus selection.
    strict_n = int(np.sum(sorted_p > sorted_p[-1]))
    if p_top < 1.0:
        if strict_n < 1 or float(np.sum(sorted_p[:strict_n])) <= p_top:
            return None
        cdf = np.cumsum(sorted_p[:strict_n])
        cutoff = int(np.searchsorted(cdf, p_top, side="right")) + 1
        keep_n = max(1, min(cutoff, strict_n))
        keep = sorted_idx[:keep_n]
        sub_p = sorted_p[:keep_n]
        sub_sum = float(sub_p.sum())
        if not np.isfinite(sub_sum) or sub_sum <= 0.0:
            return None
        sub_p = sub_p / sub_sum
        gen = rng if rng is not None else np.random.default_rng()
        j = int(gen.choice(keep, p=sub_p))
        return int(new_to_old[j]) if 0 <= j < len(new_to_old) else None

    # Unclipped categorical (top_p >= 1.0): accept only when tail mass outside top-K is negligible.
    if float(np.sum(sorted_p[:-1])) < 0.9999:
        return None
    sub_sum = float(sorted_p.sum())
    if not np.isfinite(sub_sum) or sub_sum <= 0.0:
        return None
    sub_p = sorted_p / sub_sum
    gen = rng if rng is not None else np.random.default_rng()
    j = int(gen.choice(sorted_idx, p=sub_p))
    return int(new_to_old[j]) if 0 <= j < len(new_to_old) else None


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    return bool(val and val.strip().lower() in ("1", "true", "yes", "on"))


def gather_topk_stats_mlx(
    logits_2d: Any,
    *,
    temperature: float,
    top_k: int = 128,
    sync_arrays: tuple[Any, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Gather compact `[M, top_k]` `(top_idx, top_vals, lse)` on GPU, avoiding full-vocab host copies."""
    import mlx.core as mx

    eff_t = float(temperature)
    if not np.isfinite(eff_t) or eff_t <= 0.0 or not hasattr(mx, "argpartition") or not hasattr(mx, "logsumexp"):
        return None
    v_dim = int(logits_2d.shape[-1])
    k_eff = min(max(2, int(top_k)), v_dim)
    if v_dim <= k_eff:
        return None
    sl_f32 = logits_2d.astype(mx.float32)
    lse_mx = mx.logsumexp(sl_f32 / eff_t, axis=-1)
    n_rows = int(sl_f32.shape[0]) if sl_f32.ndim == 2 else 0
    use_hist11 = False
    if n_rows > 1 and not _cpu_only_env():
        from .topk_metal import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal  # noqa: PLC0415

        use_hist11 = should_use_hist11_topk_metal(n_rows, v_dim, k_eff)
    if use_hist11:
        top_idx_mx = hist11_fp16bin_topk_f32_metal(sl_f32, k=k_eff)
    else:
        top_idx_mx = mx.argpartition(sl_f32, kth=-k_eff, axis=-1)[:, -k_eff:]
    top_vals_mx = mx.take_along_axis(sl_f32, top_idx_mx, axis=-1)
    mx.eval(*sync_arrays, top_idx_mx, top_vals_mx, lse_mx)  # guard: allow-eval
    return np.asarray(top_idx_mx), np.asarray(top_vals_mx), np.asarray(lse_mx)


def _import_llguidance():
    try:
        import llguidance
    except ImportError as exc:
        raise ImportError(
            "llguidance is required for GrammarHelper (install `fast-shared[llm]` or `llguidance>=1.0.0`)."
        ) from exc
    return llguidance


class GrammarHelper:
    """Thread-safe pruned-vocab `llguidance` matcher with zero-allocation bitmask mapping."""

    def __init__(
        self,
        tokenizer: Any,
        schema: str | dict[str, Any],
        new_to_old: np.ndarray | None = None,
        *,
        whitespace_flexible: bool | None = False,
        eos_token_id: int | None = None,
        separators: tuple[str, str] | None = None,
        canon_bpe_tier_a: bool = False,
    ) -> None:
        llguidance = _import_llguidance()
        self.tokenizer = tokenizer
        self.schema_str = normalize_json_schema(schema)
        self.schema_obj: dict[str, Any] = json.loads(self.schema_str)
        self.ltok = tokenizer.llguidance_tokenizer() if hasattr(tokenizer, "llguidance_tokenizer") else tokenizer
        self.eos_token_id = int(
            eos_token_id
            if eos_token_id is not None
            else getattr(tokenizer, "eos_token_id", getattr(self.ltok, "eos_token", 0))
        )
        eff_separators = (
            separators
            if separators is not None
            else ((",", ": ") if whitespace_flexible is None else (",", ":"))
        )
        eff_whitespace_flexible = bool(whitespace_flexible)
        self.separators = eff_separators
        self.whitespace_flexible = eff_whitespace_flexible
        self.gram = llguidance.JsonCompiler(
            separators=eff_separators,
            whitespace_flexible=eff_whitespace_flexible,
        ).compile(self.schema_str)
        m = llguidance.LLMatcher(self.ltok, self.gram)
        self.upfront_ff: list[int] = list(m.compute_ff_tokens())
        if new_to_old is None:
            self.new_to_old = np.arange(int(self.ltok.vocab_size), dtype=np.int32)
        else:
            self.new_to_old = np.asarray(new_to_old, dtype=np.int32)
        self.k_word = self.new_to_old >> 5
        self.k_bit = self.new_to_old & 31
        n_words = (int(self.ltok.vocab_size) + 31) // 32
        self._mask_lock = threading.Lock()
        self._mask_buf = np.empty(n_words, dtype=np.uint32)
        self._mask_ptr = int(self._mask_buf.ctypes.data)
        self._mask_nbytes = int(self._mask_buf.nbytes)
        self._llguidance = llguidance
        self.canon_bpe_tier_a = bool(canon_bpe_tier_a)
        self._canon_bpe_profile: CanonBPEProfile | None = (
            get_canon_bpe_profile(self.ltok, include_other_valid=False) if self.canon_bpe_tier_a else None
        )

    def new_matcher(self):
        m: Any = self._llguidance.LLMatcher(self.ltok, self.gram)
        if self._canon_bpe_profile is not None:
            m = CanonBPEGuardedMatcher(
                m,
                CanonBPEStaticGuard(self._canon_bpe_profile, eos_token_id=self.eos_token_id),
                enforce_dynamic=False,
            )
        if self.upfront_ff:
            m.consume_tokens(self.upfront_ff)
        return m

    def pick_valid_token(
        self,
        matcher: Any,
        logits_1d: np.ndarray | Callable[[], np.ndarray],
        argmax_idx: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        fallback_to_full_vocab: bool = False,
        full_logits_1d: np.ndarray | Callable[[], np.ndarray] | None = None,
        full_candidate_logits_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
    ) -> tuple[int, bool]:
        vocab_sz = int(self.ltok.vocab_size)
        if temperature <= 0.0:
            if 0 <= argmax_idx < len(self.new_to_old):
                orig_id = int(self.new_to_old[argmax_idx])
                if matcher.validate_tokens([orig_id]):
                    return orig_id, False
            elif fallback_to_full_vocab and 0 <= argmax_idx < vocab_sz:
                if matcher.validate_tokens([int(argmax_idx)]):
                    return int(argmax_idx), False

        # Protect shared `_mask_buf` across concurrent threads; copy bit slices before releasing lock.
        with self._mask_lock:
            matcher.unsafe_compute_mask_ptr(self._mask_ptr, self._mask_nbytes)
            allowed = ((self._mask_buf[self.k_word] >> self.k_bit) & 1) != 0
            any_allowed = bool(np.any(allowed))
            valid_ids: np.ndarray | None = None
            argmax_full_allowed: bool | None = None
            if not any_allowed and fallback_to_full_vocab:
                bit_shifts = np.arange(32, dtype=np.uint32)
                valid_mask = ((self._mask_buf[:, None] >> bit_shifts) & 1).ravel()[:vocab_sz] != 0
                valid_ids = np.flatnonzero(valid_mask).astype(np.int32)
            elif any_allowed and not (0 <= argmax_idx < len(allowed)) and 0 <= argmax_idx < vocab_sz:
                argmax_full_allowed = bool((self._mask_buf[argmax_idx >> 5] >> (argmax_idx & 31)) & 1)

        if not any_allowed:
            if fallback_to_full_vocab:
                if valid_ids is not None and len(valid_ids) > 0:
                    cand_logits: np.ndarray | None = None
                    if (
                        full_candidate_logits_fn is not None
                        and len(valid_ids) <= 4096
                    ):
                        raw_cand = full_candidate_logits_fn(valid_ids)
                        if raw_cand is not None:
                            cand_arr = np.asarray(raw_cand, dtype=np.float32)
                            if cand_arr.ndim == 1 and len(cand_arr) == len(valid_ids):
                                cand_logits = cand_arr
                    if cand_logits is None:
                        full_arr: np.ndarray | None = None
                        if full_logits_1d is not None:
                            full_arr = np.asarray(
                                full_logits_1d() if callable(full_logits_1d) else full_logits_1d,
                                dtype=np.float32,
                            )
                        else:
                            logits_arr = np.asarray(
                                logits_1d() if callable(logits_1d) else logits_1d,
                                dtype=np.float32,
                            )
                            if len(logits_arr) >= vocab_sz:
                                full_arr = logits_arr
                        if full_arr is not None and len(full_arr) >= vocab_sz:
                            cand_logits = full_arr[valid_ids]
                    if cand_logits is not None:
                        eos_allowed = int(self.eos_token_id) in {int(v) for v in valid_ids}
                        fallback_id = int(self.eos_token_id) if eos_allowed else int(valid_ids[0])
                        if temperature <= 0.0:
                            best_f = safe_argmax_1d(cand_logits)
                            return (int(valid_ids[best_f]) if best_f >= 0 else fallback_id), True
                        picked_f = _sample_from_logits(
                            cand_logits,
                            valid_ids,
                            temperature=temperature,
                            top_p=top_p,
                            rng=rng,
                        )
                        return (picked_f if picked_f >= 0 else fallback_id), True
                    if int(self.eos_token_id) in set(int(v) for v in valid_ids):
                        return self.eos_token_id, True
                    raise ValueError(
                        "Pruned vocabulary yielded no grammar-allowed tokens; fallback_to_full_vocab=True "
                        "requires `full_logits_1d` (or unpruned `logits_1d`) to score full-vocab candidates."
                    )
            return self.eos_token_id, True

        def _nan_safe_valid_fallback(mask: np.ndarray) -> int:
            eos_orig = int(self.eos_token_id)
            eos_new_matches = np.flatnonzero(self.new_to_old == eos_orig)
            if len(eos_new_matches) > 0:
                eos_new = int(eos_new_matches[0])
                if 0 <= eos_new < len(mask) and bool(mask[eos_new]):
                    return eos_orig
            valid_new = np.flatnonzero(mask)
            if len(valid_new) > 0:
                return int(self.new_to_old[int(valid_new[0])])
            return eos_orig

        logits_arr = logits_1d() if callable(logits_1d) else logits_1d
        pruned_logits = (
            logits_arr[self.new_to_old]
            if len(logits_arr) >= vocab_sz and len(self.new_to_old) < len(logits_arr)
            else logits_arr
        )
        if 0 <= argmax_idx < len(allowed):
            was_masked = not bool(allowed[argmax_idx])
        elif len(logits_arr) >= vocab_sz and argmax_full_allowed is not None:
            was_masked = not argmax_full_allowed
        else:
            raw_best = safe_argmax_1d(pruned_logits)
            was_masked = True if raw_best < 0 else (not bool(allowed[raw_best]))
        masked = np.where(allowed, pruned_logits, -1e9)
        if temperature <= 0.0:
            best_j = safe_argmax_1d(masked)
            if best_j < 0:
                return _nan_safe_valid_fallback(allowed), True
            return int(self.new_to_old[best_j]), bool(was_masked)
        picked = _sample_from_logits(masked, self.new_to_old, temperature=temperature, top_p=top_p, rng=rng)
        if picked < 0:
            return _nan_safe_valid_fallback(allowed), True
        return picked, bool(was_masked)

    def validate_token_sequence(self, full_ids: Sequence[int]) -> bool:
        """Verify that `full_ids` is strictly accepted from initial state and stops in an accepting state."""
        m = self._llguidance.LLMatcher(self.ltok, self.gram)
        idx = 0
        n = len(full_ids)
        while idx < n:
            ff = m.compute_ff_tokens()
            if ff and list(full_ids[idx : idx + len(ff)]) == ff:
                m.consume_tokens(ff)
                idx += len(ff)
                continue
            tid = int(full_ids[idx])
            if not m.validate_tokens([tid]):
                return False
            m.consume_token(tid)
            idx += 1
        return bool(m.is_stopped() and m.is_accepting())


_BENIGN_STRUCTURAL_MARKERS: tuple[str, ...] = (
    "\\frac",
    "frac{",
    "\\sqrt",
    "sqrt{",
    "\\left",
    "\\right",
    "\\begin",
    "\\end",
    "\\text",
    "\\cdot",
    "\\times",
    "\\sum",
    "\\prod",
    "\\int",
    "\\lim",
    "\\log",
    "\\sin",
    "\\cos",
    "\\tan",
    "\\boxed",
    "}{",
    "^{",
    "_{",
    "\\\\",
    "$$",
    "<td",
    "</td",
    "<tr",
    "</tr",
    "<th",
    "</th",
    "|",
    "if ",
    "elif ",
    "else:",
    "return",
    "for ",
    "while ",
    "def ",
    "case ",
    '": ',
    '", "',
    '":{',
    '":[',
)


def _is_benign_structural_motif(txt: str) -> bool:
    """Return True for valid LaTeX math, Markdown/HTML tables, code, JSON, or punctuation motifs."""
    if not txt:
        return False
    low = txt.lower()
    if any(m in low for m in _BENIGN_STRUCTURAL_MARKERS):
        return True
    compact = "".join(txt.split())
    if not compact:
        return True
    if all(not ch.isalpha() for ch in compact):
        return True
    return False


def compute_loop_breaker_penalties(
    token_ids: Sequence[int] | None,
    *,
    window: int = 96,
    min_prior_hits: int = 4,
    base_penalty: float = 8.0,
    stop_token_ids: frozenset[int] = frozenset(),
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> dict[int, float]:
    """Return `{next_token_id: penalty}` on cyclic (`p=1..8`) or dense 4-gram degenerate repeat loops (`A4_v2`).

    When `decode_fn` is provided, Part 2 (non-consecutive 4-gram penalty) spares benign structural
    LaTeX/Markdown/table/code/JSON motifs while Part 1 still breaks exact back-to-back periodic cycles.
    """
    if not token_ids:
        return {}
    n = len(token_ids)
    out: dict[int, float] = {}

    # 1. Exact consecutive periodic suffix detector (`p=1..8`)
    if n >= 6:
        tail = [int(t) for t in token_ids[-min(n, 32) :]]
        nt = len(tail)
        if nt >= 6 and all(t == tail[-1] for t in tail[-6:-1]):
            d = tail[-1]
            if d not in stop_token_ids:
                out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)
        if nt >= 8 and tail[-2:] == tail[-4:-2] == tail[-6:-4] == tail[-8:-6]:
            d = tail[-2]
            if d not in stop_token_ids:
                out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)
        for p in range(3, 9):
            if nt >= 3 * p:
                pat = tail[-p:]
                if tail[-2 * p : -p] == pat and tail[-3 * p : -2 * p] == pat:
                    d = pat[0]
                    if d not in stop_token_ids:
                        out[d] = max(out.get(d, 0.0), float(base_penalty) * 2.0)

    # 2. Trailing-window 4-gram frequency check (fires on `(min_prior_hits + 1)`-th occurrence)
    if n >= (3 + min_prior_hits):
        start = max(0, n - int(window))
        a, b, c = int(token_ids[-3]), int(token_ids[-2]), int(token_ids[-1])
        if c in token_ids[start : n - 1]:
            hits: dict[int, int] = {}
            for i in range(start, n - 3):
                if int(token_ids[i]) == a and int(token_ids[i + 1]) == b and int(token_ids[i + 2]) == c:
                    d = int(token_ids[i + 3])
                    if d not in stop_token_ids:
                        hits[d] = hits.get(d, 0) + 1
            for d, cnt in hits.items():
                if cnt >= min_prior_hits:
                    if decode_fn is not None and _is_benign_structural_motif(decode_fn((a, b, c, d))):
                        continue
                    pen = float(base_penalty) * float(min(cnt - min_prior_hits + 1, 3))
                    out[d] = max(out.get(d, 0.0), pen)
    return out


def apply_loop_breaker_penalties_1d(
    row_logits: np.ndarray,
    penalties: dict[int, float],
    old_to_new: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Copy a 1D logit vector, subtract `penalties` in active-vocab space, and return `(adjusted, argmax_idx)`."""
    adj = np.array(row_logits, copy=True)
    n_o2n = int(len(old_to_new)) if old_to_new is not None else -1
    v_len = int(adj.shape[0])
    for orig_id, pen in penalties.items():
        idx = int(old_to_new[orig_id]) if (old_to_new is not None and 0 <= orig_id < n_o2n) else int(orig_id)
        if 0 <= idx < v_len:
            adj[idx] = np.float32(float(adj[idx]) - float(pen))
    return adj, safe_argmax_1d(adj)


_TABLE_MARKUP_MARKERS: tuple[str, ...] = ("<td", "</td", "<tr", "</tr", "<th", "</th", "|")
_SEPARATOR_PUNCT_CHARS: frozenset[str] = frozenset({"-", "=", "_", ".", ":", "|"})
_DIGIT_RUN_RE = re.compile(r"\d+")
_MULTI_WS_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[a-z]{2,}")


def _is_table_or_separator_pattern(txt: str) -> bool:
    """Return True for HTML/GFM table markup or pure Markdown/table divider punctuation."""
    if any(m in txt for m in _TABLE_MARKUP_MARKERS):
        return True
    compact = "".join(txt.split())
    return bool(compact) and set(compact).issubset(_SEPARATOR_PUNCT_CHARS)


def _has_incrementing_line_loop(tail_txt: str) -> bool:
    """Detect incrementing-counter clause/list hallucination loops (e.g. `14. ... 15. ... 23. ...`).

    Normalizes digit runs to `#` so incrementing numbers cannot defeat repetition detection,
    while requiring long prose lines (`>= 28` chars, `>= 3` alphabetic words), `>= 6` repeats,
    `>= 280` repeated characters, and majority tail dominance to avoid false positives on
    legitimate numbered lists, indexes, or forms.
    """
    lines = [ln.strip() for ln in tail_txt.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False
    counts: dict[str, int] = {}
    for ln in lines:
        norm = _MULTI_WS_RE.sub(" ", _DIGIT_RUN_RE.sub("#", ln)).strip().lower()
        if len(norm) < 28 or _is_table_or_separator_pattern(norm):
            continue
        if len(_ALPHA_WORD_RE.findall(norm)) < 3:
            continue
        cnt = counts.get(norm, 0) + 1
        counts[norm] = cnt
        if cnt >= 6 and (cnt * len(norm)) >= 280 and cnt >= (0.5 * len(lines)):
            return True
    return False


def _token_tail_repeat_4gram_rate(token_ids: Sequence[int], *, tail_len: int = 256) -> float:
    """Fraction of repeated 4-grams in the trailing `tail_len` tokens (catches longer-period loops)."""
    n = len(token_ids)
    if n < 16:
        return 0.0
    sub = token_ids[max(0, n - int(tail_len)) :]
    m = len(sub) - 3
    if m <= 0:
        return 0.0
    seen: set[tuple[int, int, int, int]] = set()
    dups = 0
    for i in range(m):
        gram = (int(sub[i]), int(sub[i + 1]), int(sub[i + 2]), int(sub[i + 3]))
        if gram in seen:
            dups += 1
        else:
            seen.add(gram)
    return float(dups) / float(m)


def detect_catastrophic_token_loop(
    token_ids: Sequence[int],
    *,
    min_repeats: int = 16,
    max_period: int = 8,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    table_min_repeats: int = 40,
    tail_window: int = 128,
    min_tail_tokens: int = 192,
    tail_repeat_rate_threshold: float = 0.60,
    table_tail_repeat_rate_threshold: float = 0.82,
    long_max_period: int = 64,
) -> tuple[int, int] | None:
    """Detect extreme consecutive periodic collapse (`p=1..max_period`) or long-period tail collapse.

    Returns `(period, consecutive_repeats)` (or `(0, len(token_ids))` for aperiodic/tail-4gram collapse)
    without false-flagging normal dense HTML/GFM table markup, else `None`.
    """
    n = len(token_ids)
    req_base = max(4, int(min_repeats))
    if n < req_base:
        return None
    req_tbl = max(req_base, int(table_min_repeats))
    for p in range(1, max(1, int(max_period)) + 1):
        if n < p * req_base:
            continue
        pat = [int(t) for t in token_ids[n - p : n]]
        reps = 1
        pos = n - 2 * p
        while pos >= 0:
            ok = True
            for j in range(p):
                if int(token_ids[pos + j]) != pat[j]:
                    ok = False
                    break
            if not ok:
                break
            reps += 1
            if reps >= req_tbl:
                break
            pos -= p
        if reps >= req_base:
            if decode_fn is not None and reps < req_tbl:
                txt = decode_fn(pat).lower()
                if _is_table_or_separator_pattern(txt):
                    continue
            return (p, reps)

    eff_min_tail = max(int(min_tail_tokens), int(tail_window), 16)
    if n >= eff_min_tail:
        win = max(16, int(tail_window))
        long_win = win * 2
        rep4 = _token_tail_repeat_4gram_rate(token_ids, tail_len=win)
        eval_win = win
        if n >= long_win:
            rep4_long = _token_tail_repeat_4gram_rate(token_ids, tail_len=long_win)
            if rep4_long > rep4:
                rep4 = rep4_long
                eval_win = long_win
        long_match: tuple[int, int] | None = None
        last_tok = int(token_ids[n - 1])
        for p in range(max(1, int(max_period)) + 1, int(long_max_period) + 1):
            if n < 3 * p:
                break
            if int(token_ids[n - 1 - p]) != last_tok:
                continue
            pat = [int(t) for t in token_ids[n - p : n]]
            reps = 1
            pos = n - 2 * p
            while pos >= 0:
                ok = True
                for j in range(p):
                    if int(token_ids[pos + j]) != pat[j]:
                        ok = False
                        break
                if not ok:
                    break
                reps += 1
                pos -= p
            if reps >= 3 and (p * reps) >= 144:
                long_match = (p, reps)
                break

        inc_line_loop = False
        tail_txt_lower: str | None = None
        if long_match is None and rep4 < float(tail_repeat_rate_threshold) and rep4 >= 0.30 and decode_fn is not None:
            chk_win = min(n, max(eval_win, long_win))
            tail_txt_raw = decode_fn(token_ids[-chk_win:])
            tail_txt_lower = tail_txt_raw.lower()
            if not any(m in tail_txt_lower for m in _TABLE_MARKUP_MARKERS):
                inc_line_loop = _has_incrementing_line_loop(tail_txt_raw)

        if long_match is not None or rep4 >= float(tail_repeat_rate_threshold) or inc_line_loop:
            has_table_markup = False
            if decode_fn is not None:
                if tail_txt_lower is None:
                    tail_txt_lower = decode_fn(token_ids[-min(n, eval_win) :]).lower()
                has_table_markup = any(m in tail_txt_lower for m in _TABLE_MARKUP_MARKERS)
            if not has_table_markup:
                return long_match if long_match is not None else (0, n)
            if long_match is not None and long_match[1] >= 6 and (long_match[0] * long_match[1]) >= eff_min_tail:
                return long_match
            if rep4 >= float(table_tail_repeat_rate_threshold):
                return (0, n)
    return None


def is_repeat_loop_abort(
    token_ids: Sequence[int],
    *,
    min_consecutive_4gram: int = 5,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
) -> bool:
    """Return True only on genuine consecutive periodic cycles or catastrophic tail/line loops (`fs-noar`).

    Unlike naive non-consecutive 4-gram counting (which falsely aborts LaTeX `\\frac{1}{`,
    Markdown tables, and Python `if` chains), requires either:
      1. Exact back-to-back repetition of the trailing 4-gram (`>= min_consecutive_4gram` times,
         sparing table/separator punctuation via `decode_fn`), OR
      2. Catastrophic loop detection via `detect_catastrophic_token_loop` (`p=1..64`, tail
         4-gram collapse over >=192 tokens, or incrementing-line hallucination loops).
    """
    n = len(token_ids)
    k = max(2, int(min_consecutive_4gram))
    if n >= 4 * k:
        gram = [int(t) for t in token_ids[n - 4 : n]]
        if all(
            [int(t) for t in token_ids[n - 4 * (r + 1) : n - 4 * r]] == gram
            for r in range(1, k)
        ):
            if decode_fn is None or not _is_table_or_separator_pattern(decode_fn(gram).lower()):
                return True
    return detect_catastrophic_token_loop(token_ids, decode_fn=decode_fn) is not None


class SyncMatcher:
    """Keep a document's narrow matcher aligned with a shared standard matcher without mutating on peek.

    `kind_m` always decides validity, stop state, and accepting state. `compute_ff_tokens()` returns the
    standard matcher's forced prefix whenever it is a prefix of `kind_m`'s forced tokens while synced,
    without mutating `_synced` so speculative peeks and rollbacks preserve exact synchronization history.
    """

    __slots__ = ("kind_m", "std_m", "_synced", "_sync_history")

    def __init__(self, kind_m: Any, std_m: Any) -> None:
        self.kind_m = kind_m
        self.std_m = std_m
        self._synced = std_m is not None
        self._sync_history: list[tuple[bool, bool]] = []

    def _record_consumed(self, tokens: Sequence[int]) -> None:
        toks = [int(t) for t in tokens]
        n = len(toks)
        if n <= 0:
            return
        if self._synced and self.std_m is not None:
            s = int(self.std_m.try_consume_tokens(toks))
            for i in range(n):
                prev_synced = self._synced
                std_did = prev_synced and (i < s)
                self._sync_history.append((prev_synced, std_did))
                if not std_did:
                    self._synced = False
        else:
            for _ in range(n):
                self._sync_history.append((False, False))

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        n = int(self.kind_m.try_consume_tokens(toks))
        if n <= 0:
            return 0
        self._record_consumed(toks[:n])
        return n

    def consume_token(self, tok_id: int) -> bool:
        tid = int(tok_id)
        ok = bool(self.kind_m.consume_token(tid))
        if ok:
            self._record_consumed([tid])
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        ok = bool(self.kind_m.consume_tokens(toks))
        if ok:
            self._record_consumed(toks)
        return ok

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if self.kind_m.rollback(n) is False:
            return False
        if n <= len(self._sync_history):
            popped = self._sync_history[-n:]
            std_rb = sum(1 for _, did_std in popped if did_std)
            if std_rb > 0 and self.std_m is not None:
                if self.std_m.rollback(std_rb) is False:
                    return False
            del self._sync_history[-n:]
            self._synced = popped[0][0]
        else:
            all_std_rb = sum(1 for _, did_std in self._sync_history if did_std)
            if all_std_rb > 0 and self.std_m is not None:
                if self.std_m.rollback(all_std_rb) is False:
                    return False
            self._sync_history.clear()
            self._synced = self.std_m is not None
        return True

    def compute_ff_tokens(self) -> list[int]:
        k_ff = list(self.kind_m.compute_ff_tokens())
        if not self._synced or self.std_m is None or not k_ff:
            return k_ff
        s_ff = list(self.std_m.compute_ff_tokens())
        if len(s_ff) <= len(k_ff) and k_ff[: len(s_ff)] == s_ff:
            return s_ff
        return k_ff

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self.kind_m.unsafe_compute_mask_ptr(ptr, nbytes)

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        raw = self.kind_m.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def is_stopped(self) -> bool:
        return bool(self.kind_m.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self.kind_m.is_accepting())

    def deep_copy(self) -> SyncMatcher:
        """Return an independent `SyncMatcher` cloning `kind_m`, `std_m`, and sync state."""
        kind_copy = self.kind_m.deep_copy() if self.kind_m is not None else None
        std_copy = self.std_m.deep_copy() if self.std_m is not None else None
        cloned = type(self)(kind_copy, std_copy)
        cloned._synced = self._synced
        cloned._sync_history = list(self._sync_history)
        return cloned

    def __getattr__(self, name: str) -> Any:
        return getattr(self.kind_m, name)


def compute_rolling_doc_order(
    suf_ids_list: Sequence[Sequence[int]],
    *,
    b_slots: int = 256,
    sort_by_length: bool = True,
) -> list[int]:
    """Longest-first admission order (preserving input order on ties) when docs outnumber slots."""
    n_docs = len(suf_ids_list)
    if n_docs == 0:
        return []
    eff_b_slots = max(1, min(int(b_slots), n_docs))
    if sort_by_length and n_docs > eff_b_slots:
        return sorted(range(n_docs), key=lambda d: -len(suf_ids_list[d]))
    return list(range(n_docs))


_CANON_PROFILE_LOCK = threading.Lock()
_CANON_PROFILE_CACHE: OrderedDict[tuple[int, int, bool], "CanonBPEProfile"] = OrderedDict()
_MAX_CANON_PROFILE_CACHE = 4

# Structural/whitespace bytes that safely anchor JSON pre-tokenizer reset barriers.
_CANON_BARRIER_LEAD_BYTES = frozenset((0x20, 0x09, 0x0A, 0x0D, 0x7B, 0x7D, 0x5B, 0x5D, 0x2C, 0x3A, 0x22))


def take_ff_prefix(matcher: Any, stop_token_ids: AbstractSet[int] = frozenset()) -> list[int]:
    """Return `matcher.compute_ff_tokens()` truncated strictly BEFORE the first stop token."""
    out: list[int] = []
    for raw_t in matcher.compute_ff_tokens():
        tid = int(raw_t)
        if tid in stop_token_ids:
            break
        out.append(tid)
    return out


def _effective_rollback_cap(matcher: Any, requested_cap: int) -> int:
    """Bound speculative rollback depth by the minimum `H_buf - W_max` across any wrapped guards."""
    cap = max(0, int(requested_cap))
    seen: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        for g_attr in ("_guard", "whitespace_guard", "canon_guard"):
            guard = getattr(cur, g_attr, None)
            if guard is None:
                continue
            h_lim = getattr(guard, "_HISTORY_LIMIT", None)
            if isinstance(h_lim, int) and h_lim > 0:
                buf_lim = getattr(guard, "_buf_limit", None)
                w_max = int(getattr(guard, "max_window_tokens", 0) or 0)
                safe_depth = max(0, buf_lim - w_max) if (isinstance(buf_lim, int) and buf_lim > 0) else h_lim
                cap = min(cap, safe_depth)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return cap


def _iter_wrapped_matchers(matcher: Any) -> list[Any]:
    nodes: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [matcher]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        nodes.append(cur)
        for child_attr in ("_inner", "kind_m", "std_m"):
            child = getattr(cur, child_attr, None)
            if child is not None:
                stack.append(child)
    return nodes


def supports_deep_copy(matcher: Any) -> bool:
    """Return True iff `matcher` and every wrapped inner matcher expose callable `deep_copy`."""
    if matcher is None:
        return False
    return all(callable(getattr(node, "deep_copy", None)) for node in _iter_wrapped_matchers(matcher))


def supports_zero_clone_rollback(matcher: Any, required_depth: int = 1) -> bool:
    """Return True iff `matcher` and every wrapped inner matcher support `try_consume_tokens` + `rollback`."""
    if matcher is None:
        return False
    for node in _iter_wrapped_matchers(matcher):
        if not (
            callable(getattr(node, "try_consume_tokens", None))
            and callable(getattr(node, "rollback", None))
        ):
            return False
    req = max(0, int(required_depth))
    if req == 0:
        return True
    return _effective_rollback_cap(matcher, req) >= req


def rollback_matcher_exact(matcher: Any, count: int) -> None:
    """Roll back `count` consumed tokens on `matcher`, failing closed on explicit `False`."""
    n = int(count)
    if n <= 0:
        return
    res = matcher.rollback(n)
    if res is False:
        raise RuntimeError(f"Grammar matcher rollback({n}) returned False.")


def _has_active_dynamic_guard(matcher: Any) -> bool:
    """Return True if any wrapped guard can dynamically mask tokens (WhitespaceGuard at limit or Tier-B CanonBPE)."""
    for cur in _iter_wrapped_matchers(matcher):
        for g_attr in ("_guard", "whitespace_guard", "canon_guard"):
            guard = getattr(cur, g_attr, None)
            if guard is None:
                continue
            if getattr(guard, "_buf_limit", None) is not None:
                return True
            ws_limit = getattr(guard, "limit", None)
            if (
                isinstance(ws_limit, int)
                and not getattr(guard, "in_string", False)
                and int(getattr(guard, "run", 0)) >= ws_limit
            ):
                return True
    return False


def matcher_has_any_pruned_token(
    matcher: Any,
    json_gram: Any,
    new_to_old: np.ndarray | None,
) -> bool:
    """Return True if at least one token in `new_to_old` is legal under `matcher`.

    Skips full 152K-262K vocab bitmask scans when the vocabulary is unpruned and no dynamic guard
    is actively restricting tokens (`~137x-197x` speedup on unpruned speculative tree/linear drafting).
    """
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
        ltok = getattr(json_gram, "ltok", None)
        full_v = getattr(ltok, "vocab_size", None) if ltok is not None else None
        gram_n2o = getattr(json_gram, "new_to_old", None)
        unpruned_caller = (new_to_old is None) or (full_v is not None and len(new_to_old) >= int(full_v))
        unpruned_gram = (gram_n2o is None) or (full_v is not None and len(gram_n2o) >= int(full_v))
        if full_v is not None and unpruned_caller and unpruned_gram and not _has_active_dynamic_guard(matcher):
            return True
        with mask_lock:
            matcher.unsafe_compute_mask_ptr(mask_ptr, mask_nbytes)
            allowed = ((mask_buf[k_word] >> k_bit) & 1) != 0
            return bool(np.any(allowed))
    probe_fn = getattr(json_gram, "has_any_allowed", None)
    if callable(probe_fn):
        return bool(probe_fn(matcher))
    return True


def _incomplete_utf8_tail_len(raw: bytes) -> int:
    """Return byte length (`> 0`) of a trailing incomplete/invalid UTF-8 sequence, or `0` if complete/ASCII."""
    n = len(raw)
    if n == 0 or raw[-1] < 0x80:
        return 0
    cont = 0
    idx = n - 1
    while idx >= 0 and cont < 4 and (raw[idx] & 0xC0) == 0x80:
        cont += 1
        idx -= 1
    if idx < 0:
        return min(n, 3)
    lead = raw[idx]
    if lead < 0x80:
        return 0
    if 0xC2 <= lead <= 0xDF:
        expected = 2
    elif 0xE0 <= lead <= 0xEF:
        expected = 3
    elif 0xF0 <= lead <= 0xF4:
        expected = 4
    else:
        return n - idx
    tail = n - idx
    return tail if tail < expected else 0


def _ends_with_incomplete_utf8(raw: bytes) -> bool:
    return _incomplete_utf8_tail_len(raw) > 0


def _is_valid_utf8(raw: bytes) -> bool:
    try:
        raw.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _is_unused_placeholder_token(txt: str) -> bool:
    if txt == "[multimodal]":
        return True
    return txt.startswith("<unused") and txt.endswith(">") and len(txt) > 8 and txt[7:-1].isdigit()


class CanonBPEProfile:
    """Precomputed static Canonical-BPE exclusion bitmask (`~32 KiB`) and compact token-byte table.

    Tier-A default static exclusion (`include_other_valid=False`) bans ONLY unambiguously dead /
    non-canonical vocabulary artifacts:
      - Duplicate byte-fallback aliases (e.g. Gemma-4's `110` `<0xNN>` tokens; Qwen3.5: `0`)
      - Unmarked `<unusedN>` + `[multimodal]` placeholders (e.g. Gemma-4's `6,227 + 1 = 6,228`; Qwen3.5: `0`).

    Explicitly PRESERVED by default:
      - Gemma-4's `70` SentencePiece user-defined HTML/OCR layout tokens (`IDs 168..237`: `<table>`,
        `<tr>`, `<td>`, `</table>`, `<h1>..<h6>`, `<bbox>`, `</bbox>`, etc., plus other valid tokens)
      - All partial/invalid UTF-8 multibyte fragments (preventing multi-token UTF-8 regressions)
      - All special and EOS tokens.
    """

    __slots__ = (
        "ltok",
        "vocab_size",
        "words",
        "last_word_mask",
        "include_other_valid",
        "static_blocked_mask",
        "static_blocked_ids",
        "dup_alias_ids",
        "unused_ids",
        "other_valid_noncanon_ids",
        "dup_alias_count",
        "unused_count",
        "other_valid_noncanon_count",
        "partial_utf8_preserved_count",
        "_flat_bytes",
        "_offsets",
        "_lead_is_barrier",
    )

    def __init__(self, ltok: Any, *, include_other_valid: bool = False) -> None:
        self.ltok = ltok
        self.include_other_valid = bool(include_other_valid)
        vocab_size = int(ltok.vocab_size)
        self.vocab_size = vocab_size
        self.words = (vocab_size + 31) // 32
        used = vocab_size % 32
        self.last_word_mask = np.uint32(0xFFFFFFFF if used == 0 else ((1 << used) - 1))

        decode_bytes = ltok.decode_bytes
        tokenize_bytes = ltok.tokenize_bytes
        is_special = getattr(ltok, "is_special_token", lambda _tid: False)
        eos_tok = getattr(ltok, "eos_token", None)
        eos_id = int(eos_tok) if eos_tok is not None else -1

        flat = bytearray()
        offsets = np.empty(vocab_size + 1, dtype=np.uint32)
        lead_barrier = np.zeros(vocab_size, dtype=np.bool_)
        by_bytes: dict[bytes, list[int]] = {}
        special_flags = np.zeros(vocab_size, dtype=np.bool_)

        for tid in range(vocab_size):
            offsets[tid] = len(flat)
            spec = bool(is_special(tid)) or (tid == eos_id)
            special_flags[tid] = spec
            raw = bytes(decode_bytes([tid]))
            if raw:
                flat.extend(raw)
                if raw[0] in _CANON_BARRIER_LEAD_BYTES:
                    lead_barrier[tid] = True
                if not spec and len(raw) <= 4:
                    by_bytes.setdefault(raw, []).append(tid)
        offsets[vocab_size] = len(flat)

        self._flat_bytes = bytes(flat)
        self._offsets = offsets
        self._lead_is_barrier = lead_barrier

        dup_aliases: set[int] = set()
        for raw, ids in by_bytes.items():
            if len(ids) > 1:
                re_c = list(tokenize_bytes(raw))
                canon_id = int(re_c[0]) if len(re_c) == 1 else ids[0]
                for x in ids:
                    if x != canon_id:
                        dup_aliases.add(x)

        dup_list: list[int] = []
        unused_list: list[int] = []
        other_list: list[int] = []
        partial_utf8_cnt = 0

        for tid in range(vocab_size):
            s0 = int(offsets[tid])
            s1 = int(offsets[tid + 1])
            if s0 == s1 or bool(special_flags[tid]):
                continue
            raw = self._flat_bytes[s0:s1]
            re_t = list(tokenize_bytes(raw))
            if len(re_t) != 1 or int(re_t[0]) != tid:
                if _is_valid_utf8(raw):
                    if tid in dup_aliases:
                        dup_list.append(tid)
                    else:
                        txt = raw.decode("utf-8")
                        if _is_unused_placeholder_token(txt):
                            unused_list.append(tid)
                        else:
                            other_list.append(tid)
                else:
                    partial_utf8_cnt += 1

        blocked_ids = list(dup_list) + list(unused_list)
        if self.include_other_valid:
            blocked_ids.extend(other_list)

        mask = np.zeros(self.words, dtype=np.uint32)
        if blocked_ids:
            arr = np.asarray(blocked_ids, dtype=np.int64)
            np.bitwise_or.at(mask, arr >> 5, np.uint32(1) << (arr & 31).astype(np.uint32))
        mask.setflags(write=False)

        self.static_blocked_mask = mask
        self.static_blocked_ids = frozenset(blocked_ids)
        self.dup_alias_ids = frozenset(dup_list)
        self.unused_ids = frozenset(unused_list)
        self.other_valid_noncanon_ids = frozenset(other_list)
        self.dup_alias_count = len(dup_list)
        self.unused_count = len(unused_list)
        self.other_valid_noncanon_count = len(other_list)
        self.partial_utf8_preserved_count = partial_utf8_cnt

    def token_bytes(self, token_id: int) -> bytes:
        tid = int(token_id)
        if 0 <= tid < self.vocab_size:
            return self._flat_bytes[int(self._offsets[tid]) : int(self._offsets[tid + 1])]
        return b""

    def is_barrier_token(self, token_id: int) -> bool:
        tid = int(token_id)
        if 0 <= tid < self.vocab_size:
            return bool(self._lead_is_barrier[tid])
        return False

    @property
    def cached_mask_bytes(self) -> int:
        return int(self.static_blocked_mask.nbytes)

    @property
    def total_profile_bytes(self) -> int:
        return (
            int(self.static_blocked_mask.nbytes)
            + len(self._flat_bytes)
            + int(self._offsets.nbytes)
            + int(self._lead_is_barrier.nbytes)
        )


def get_canon_bpe_profile(ltok: Any, *, include_other_valid: bool = False) -> CanonBPEProfile:
    """Return process-cached `CanonBPEProfile` for `ltok`."""
    key = (id(ltok), int(ltok.vocab_size), bool(include_other_valid))
    with _CANON_PROFILE_LOCK:
        prof = _CANON_PROFILE_CACHE.get(key)
        if prof is not None and prof.ltok is ltok:
            _CANON_PROFILE_CACHE.move_to_end(key)
            return prof
    prof = CanonBPEProfile(ltok, include_other_valid=include_other_valid)
    with _CANON_PROFILE_LOCK:
        _CANON_PROFILE_CACHE[key] = prof
        _CANON_PROFILE_CACHE.move_to_end(key)
        while len(_CANON_PROFILE_CACHE) > _MAX_CANON_PROFILE_CACHE:
            _CANON_PROFILE_CACHE.popitem(last=False)
    return prof


def _restrict_static_canon_mask_u32(
    profile: CanonBPEProfile,
    mask_u32: np.ndarray,
    *,
    eos_token_id: int = -1,
) -> bool:
    """Clear Tier-A static blocked bits in place, preserving `eos_token_id` and failing open if zero survivors remain."""
    if not profile.static_blocked_ids:
        return False
    blocked = profile.static_blocked_mask
    n_words = min(len(mask_u32), len(blocked))
    if n_words == 0:
        return False
    survivors = mask_u32[:n_words] & (~blocked[:n_words])
    if 0 <= eos_token_id < profile.vocab_size:
        ew = eos_token_id >> 5
        if ew < n_words:
            ebit = np.uint32(1) << np.uint32(eos_token_id & 31)
            if int(mask_u32[ew]) & int(ebit):
                survivors[ew] |= ebit
    if n_words == profile.words:
        survivors[n_words - 1] &= profile.last_word_mask
    if not bool(np.any(survivors != 0)):
        return False
    mask_u32[:n_words] = survivors
    return True


class CanonBPEStaticGuard:
    """Zero-history Tier-A static Canonical-BPE guard (`~32 KiB` shared bitmask, fail-open).

    Designed for opt-in production hygiene on tokenizers with dead/duplicate byte-fallback or
    `<unusedN>` artifacts (e.g., Gemma-4's `6,338` dead/duplicate tokens) while explicitly
    preserving SentencePiece HTML/OCR layout tokens (`IDs 168..237`). Adds zero per-token
    history allocation and zero rollback depth ceiling (`H_buf = inf`).
    """

    __slots__ = ("profile", "eos_token_id")

    def __init__(self, profile: CanonBPEProfile, *, eos_token_id: int | None = None) -> None:
        self.profile = profile
        raw_eos = eos_token_id if eos_token_id is not None else getattr(profile.ltok, "eos_token", None)
        self.eos_token_id = int(raw_eos) if raw_eos is not None else -1

    def reset(self) -> None:
        return None

    def deep_copy(self) -> CanonBPEStaticGuard:
        return type(self)(self.profile, eos_token_id=self.eos_token_id)

    def accept(self, token_id: int) -> None:
        _ = token_id

    def accept_many(self, token_ids: Sequence[int]) -> None:
        _ = token_ids

    def rollback(self, count: int) -> None:
        _ = count

    def is_static_blocked(self, token_id: int) -> bool:
        tid = int(token_id)
        if tid == self.eos_token_id:
            return False
        return tid in self.profile.static_blocked_ids

    def is_canonical_next(self, token_id: int) -> bool:
        return not self.is_static_blocked(token_id)

    def is_canonical_sequence(self, token_ids: Sequence[int]) -> bool:
        return not any(self.is_static_blocked(t) for t in token_ids)

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        return _restrict_static_canon_mask_u32(self.profile, mask_u32, eos_token_id=self.eos_token_id)


class CanonBPEGuard:
    """Two-tier Canonical-BPE guard with pre-tokenizer reset-barrier bounded left-ripple check.

    Retains `_HISTORY_LIMIT + max_window_tokens` (`268`) entries so Axiom A3 holds strictly for
    every speculative rollback depth `L_spec <= _HISTORY_LIMIT` (`256`), preserving a full
    `max_window_tokens` lookbehind window even after rolling back 256 tokens.

    When closing a multi-token UTF-8 character (`inc_utf8 == True`), performs a differential
    comparison anchored before the trailing incomplete UTF-8 span (`stable_bytes`), so any
    left-edge truncation artifact cancels identically on both sides.
    """

    _HISTORY_LIMIT = 256
    __slots__ = (
        "profile",
        "max_window_tokens",
        "max_window_bytes",
        "eos_token_id",
        "_buf_limit",
        "_tokens",
        "_cached_anchor_len",
        "_cached_anchor_bytes",
        "_cached_anchor_re",
        "_cached_stable_bytes",
        "_cached_stable_re",
        "_cached_open_toks",
        "_cached_inc_utf8",
    )

    def __init__(
        self,
        profile: CanonBPEProfile,
        *,
        max_window_tokens: int = 12,
        max_window_bytes: int = 128,
        eos_token_id: int | None = None,
    ) -> None:
        if int(max_window_tokens) < 2:
            raise ValueError(f"max_window_tokens must be >= 2, got {max_window_tokens}")
        self.profile = profile
        self.max_window_tokens = int(max_window_tokens)
        self.max_window_bytes = max(16, int(max_window_bytes))
        raw_eos = eos_token_id if eos_token_id is not None else getattr(profile.ltok, "eos_token", None)
        self.eos_token_id = int(raw_eos) if raw_eos is not None else -1
        # Retain `HISTORY_LIMIT + max_window_tokens` so `rollback(256)` still leaves >= `max_window_tokens`.
        self._buf_limit = self._HISTORY_LIMIT + self.max_window_tokens
        self._tokens: list[int] = []
        self._cached_anchor_len: int = -1
        self._cached_anchor_bytes: bytes = b""
        self._cached_anchor_re: list[int] = []
        self._cached_stable_bytes: bytes = b""
        self._cached_stable_re: list[int] = []
        self._cached_open_toks: list[int] = []
        self._cached_inc_utf8: bool = False

    def _invalidate_cache(self) -> None:
        self._cached_anchor_len = -1
        self._cached_anchor_bytes = b""
        self._cached_anchor_re = []
        self._cached_stable_bytes = b""
        self._cached_stable_re = []
        self._cached_open_toks = []
        self._cached_inc_utf8 = False

    def reset(self) -> None:
        self._tokens.clear()
        self._invalidate_cache()

    def deep_copy(self) -> CanonBPEGuard:
        cloned = type(self)(
            self.profile,
            max_window_tokens=self.max_window_tokens,
            max_window_bytes=self.max_window_bytes,
            eos_token_id=self.eos_token_id,
        )
        cloned._tokens = list(self._tokens)
        return cloned

    def accept(self, token_id: int) -> None:
        self._tokens.append(int(token_id))
        if len(self._tokens) > self._buf_limit:
            del self._tokens[: len(self._tokens) - self._buf_limit]
        self._invalidate_cache()

    def accept_many(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        self._tokens.extend(int(t) for t in token_ids)
        if len(self._tokens) > self._buf_limit:
            del self._tokens[: len(self._tokens) - self._buf_limit]
        self._invalidate_cache()

    def rollback(self, count: int) -> None:
        n = int(count)
        if n <= 0:
            return
        if n <= len(self._tokens):
            del self._tokens[-n:]
        else:
            self._tokens.clear()
        self._invalidate_cache()

    def is_static_blocked(self, token_id: int) -> bool:
        tid = int(token_id)
        if tid == self.eos_token_id:
            return False
        return tid in self.profile.static_blocked_ids

    def _select_anchor_slice(self, tokens: Sequence[int]) -> list[int]:
        """Select a bounded suffix `[cut:n]` anchored at a certified reset barrier (`<= W_max`)."""
        n = len(tokens)
        if n == 0:
            return []
        lo = max(0, n - self.max_window_tokens)
        prof = self.profile
        start = lo
        if n >= 2:
            for idx in range(lo, n - 1):
                if prof.is_barrier_token(tokens[idx]):
                    start = idx
                    break
        byte_sum = 0
        cut = n
        for idx in range(n - 1, start - 1, -1):
            blen = len(prof.token_bytes(tokens[idx]))
            if cut < n and (byte_sum + blen) > self.max_window_bytes:
                break
            byte_sum += blen
            cut = idx
        return [int(t) for t in tokens[cut:n]]

    def _split_incomplete_utf8_span(self, w_toks: list[int]) -> tuple[bytes, list[int], list[int]]:
        """Split `w_toks` into `(stable_bytes, stable_re, open_toks)` prior to the trailing open UTF-8 char."""
        prof = self.profile
        split_idx = len(w_toks) - 1
        while split_idx > 0:
            pref_b = b"".join(prof.token_bytes(t) for t in w_toks[:split_idx])
            if not _ends_with_incomplete_utf8(pref_b):
                return (
                    pref_b,
                    [int(t) for t in prof.ltok.tokenize_bytes(pref_b)] if pref_b else [],
                    w_toks[split_idx:],
                )
            split_idx -= 1
        return b"", [], list(w_toks)

    def _ensure_anchor_cache(self) -> tuple[bytes, list[int], bool, bytes, list[int], list[int]]:
        if self._cached_anchor_len == len(self._tokens):
            return (
                self._cached_anchor_bytes,
                self._cached_anchor_re,
                self._cached_inc_utf8,
                self._cached_stable_bytes,
                self._cached_stable_re,
                self._cached_open_toks,
            )
        w_toks = self._select_anchor_slice(self._tokens)
        if not w_toks:
            self._cached_anchor_len = len(self._tokens)
            self._cached_anchor_bytes = b""
            self._cached_anchor_re = []
            self._cached_inc_utf8 = False
            self._cached_stable_bytes = b""
            self._cached_stable_re = []
            self._cached_open_toks = []
            return b"", [], False, b"", [], []
        w_bytes = b"".join(self.profile.token_bytes(t) for t in w_toks)
        inc_utf8 = _ends_with_incomplete_utf8(w_bytes)
        if inc_utf8:
            base_re: list[int] = []
            stable_b, stable_re, open_toks = self._split_incomplete_utf8_span(w_toks)
        else:
            base_re = [int(t) for t in self.profile.ltok.tokenize_bytes(w_bytes)]
            stable_b, stable_re, open_toks = w_bytes, base_re, []
        self._cached_anchor_len = len(self._tokens)
        self._cached_anchor_bytes = w_bytes
        self._cached_anchor_re = base_re
        self._cached_inc_utf8 = inc_utf8
        self._cached_stable_bytes = stable_b
        self._cached_stable_re = stable_re
        self._cached_open_toks = open_toks
        return w_bytes, base_re, inc_utf8, stable_b, stable_re, open_toks

    def is_canonical_next(self, token_id: int) -> bool:
        """Return True iff appending `token_id` preserves canonical BPE under the bounded guard."""
        tid = int(token_id)
        if tid == self.eos_token_id or tid < 0 or tid >= self.profile.vocab_size:
            return True
        is_special = getattr(self.profile.ltok, "is_special_token", None)
        if callable(is_special) and bool(is_special(tid)):
            return True
        if tid in self.profile.static_blocked_ids:
            return False
        v_bytes = self.profile.token_bytes(tid)
        if not v_bytes:
            return True

        w_bytes, base_re, inc_utf8, _stable_b, stable_re, open_toks = self._ensure_anchor_cache()
        comb = w_bytes + v_bytes
        if _ends_with_incomplete_utf8(comb):
            return True
        ext_re = [int(t) for t in self.profile.ltok.tokenize_bytes(comb)]
        if inc_utf8:
            expected_tail = open_toks + [tid]
            return (
                len(ext_re) == len(stable_re) + len(expected_tail)
                and ext_re[: len(stable_re)] == stable_re
                and ext_re[len(stable_re) :] == expected_tail
            )
        return len(ext_re) == len(base_re) + 1 and ext_re[-1] == tid and ext_re[:-1] == base_re

    def is_canonical_sequence(self, token_ids: Sequence[int]) -> bool:
        """Return True iff every token in `token_ids` preserves canonical BPE sequentially."""
        if not token_ids:
            return True
        if len(token_ids) == 1:
            return self.is_canonical_next(int(token_ids[0]))
        saved_len = len(self._tokens)
        if saved_len + len(token_ids) <= self._buf_limit:
            pushed = 0
            try:
                for raw_tid in token_ids:
                    tid = int(raw_tid)
                    if not self.is_canonical_next(tid):
                        return False
                    self.accept(tid)
                    pushed += 1
                return True
            finally:
                if pushed > 0:
                    self.rollback(pushed)
        probe = CanonBPEGuard(
            self.profile,
            max_window_tokens=self.max_window_tokens,
            max_window_bytes=self.max_window_bytes,
            eos_token_id=self.eos_token_id,
        )
        probe._tokens = list(self._tokens[-self.max_window_tokens :])
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if not probe.is_canonical_next(tid):
                return False
            probe.accept(tid)
        return True

    def restrict_mask_u32(self, mask_u32: np.ndarray) -> bool:
        return _restrict_static_canon_mask_u32(self.profile, mask_u32, eos_token_id=self.eos_token_id)


class CanonBPEGuardedMatcher:
    """Drop-in `LLMatcher` wrapper conforming strictly to `grammar.py`'s 10-method `__slots__` protocol.

    Matches `WhitespaceGuardedMatcher` fail-open semantics:
      - `unsafe_compute_mask_ptr`, `validate_tokens`, and `try_consume_tokens` enforce the guard.
      - `consume_token` and `consume_tokens` delegate to `_inner` and record accepted tokens in
        `_guard` without rejecting fail-open mask picks or deterministic `compute_ff_tokens()` runs.
      - Defaults to `enforce_dynamic=False` (opt-in Tier-A static hygiene only).
    """

    __slots__ = ("_inner", "_guard", "_enforce_dynamic")

    def __init__(
        self,
        inner: Any,
        guard: CanonBPEStaticGuard | CanonBPEGuard,
        *,
        enforce_dynamic: bool = False,
    ) -> None:
        if enforce_dynamic and not isinstance(guard, CanonBPEGuard):
            raise TypeError("CanonBPEGuardedMatcher(enforce_dynamic=True) requires CanonBPEGuard")
        self._inner = inner
        self._guard = guard
        self._enforce_dynamic = bool(enforce_dynamic)

    @property
    def canon_guard(self) -> CanonBPEStaticGuard | CanonBPEGuard:
        return self._guard

    def validate_tokens(self, tokens: Sequence[int]) -> bool:
        toks = [int(t) for t in tokens]
        if not toks:
            return True
        if self._enforce_dynamic:
            if not self._guard.is_canonical_sequence(toks):
                return False
        else:
            if any(self._guard.is_static_blocked(tid) for tid in toks):
                return False
        raw = self._inner.validate_tokens(toks)
        if isinstance(raw, bool):
            return raw
        return int(raw) == len(toks)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = [int(t) for t in tokens]
        if not toks:
            return 0
        if len(toks) == 1:
            t0 = toks[0]
            if self._enforce_dynamic:
                if not self._guard.is_canonical_next(t0):
                    return 0
            elif self._guard.is_static_blocked(t0):
                return 0
            n = int(self._inner.try_consume_tokens(toks))
            if n == 1:
                self._guard.accept(t0)
            return n
        allowed_len = 0
        if self._enforce_dynamic:
            assert isinstance(self._guard, CanonBPEGuard)
            if len(self._guard._tokens) + len(toks) <= self._guard._buf_limit:
                try:
                    for tid in toks:
                        if not self._guard.is_canonical_next(tid):
                            break
                        self._guard.accept(tid)
                        allowed_len += 1
                finally:
                    if allowed_len > 0:
                        self._guard.rollback(allowed_len)
            else:
                probe = CanonBPEGuard(
                    self._guard.profile,
                    max_window_tokens=self._guard.max_window_tokens,
                    max_window_bytes=self._guard.max_window_bytes,
                    eos_token_id=self._guard.eos_token_id,
                )
                probe._tokens = list(self._guard._tokens[-self._guard.max_window_tokens :])
                for tid in toks:
                    if not probe.is_canonical_next(tid):
                        break
                    probe.accept(tid)
                    allowed_len += 1
        else:
            for tid in toks:
                if self._guard.is_static_blocked(tid):
                    break
                allowed_len += 1
        if allowed_len == 0:
            return 0
        n = int(self._inner.try_consume_tokens(toks[:allowed_len]))
        if n > 0:
            self._guard.accept_many(toks[: min(n, allowed_len)])
        return n

    def consume_token(self, tok_id: int) -> bool:
        """Delegate unconditionally like `WhitespaceGuardedMatcher.consume_token` so fail-open picks commit."""
        tid = int(tok_id)
        ok = bool(self._inner.consume_token(tid))
        if ok:
            self._guard.accept(tid)
        return ok

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        """Delegate unconditionally like `WhitespaceGuardedMatcher.consume_tokens` so forced FF commits."""
        toks = [int(t) for t in tokens]
        ok = bool(self._inner.consume_tokens(toks))
        if ok:
            self._guard.accept_many(toks)
        return ok

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        if self._inner.rollback(n) is False:
            return False
        self._guard.rollback(n)
        return True

    def compute_ff_tokens(self) -> list[int]:
        return list(self._inner.compute_ff_tokens())

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)
        n_words = int(nbytes) // 4
        if n_words > 0:
            c_arr = (ctypes.c_uint32 * n_words).from_address(int(ptr))
            mask_view = np.ctypeslib.as_array(c_arr)
            self._guard.restrict_mask_u32(mask_view)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> CanonBPEGuardedMatcher:
        inner_copy = self._inner.deep_copy() if self._inner is not None else None
        return type(self)(
            inner_copy,
            self._guard.deep_copy(),
            enforce_dynamic=self._enforce_dynamic,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _snapshot_pld_state(pld: Any) -> Any:
    if pld is None:
        return None
    snap_fn = getattr(pld, "snapshot_state", None)
    if callable(snap_fn):
        return snap_fn()
    if all(hasattr(pld, attr) for attr in ("_cursor", "_self_indexed_upto", "_self_anchors", "_self_index")):
        return (
            int(pld._cursor),
            int(pld._self_indexed_upto),
            list(pld._self_anchors),
            dict(pld._self_index),
        )
    return None


def _restore_pld_state(pld: Any, snap: Any) -> None:
    if pld is None or snap is None:
        return
    restore_fn = getattr(pld, "restore_state", None)
    if callable(restore_fn):
        restore_fn(snap)
        return
    cursor, upto, anchors, self_idx = snap
    pld._cursor = int(cursor)
    pld._self_indexed_upto = int(upto)
    pld._self_anchors = list(anchors)
    pld._self_index = dict(self_idx)


class ZeroCloneGaaDSpeculativeVerifier:
    """Zero-clone Grammar-as-a-Drafter (`GaaD`) speculative drafter & in-place verifier.

    Eliminates `LLMatcher.deep_copy()` during both speculative draft planning
    (`build_gaad_draft_plan`: atomic non-poisoning `try_consume_tokens` + `try/finally: rollback`)
    and multi-token verification (`verify_plan_in_place`: in-place advance +
    `except BaseException: rollback`), enforcing bisimulation axioms (A1-A3) across raw and
    wrapped matchers (`WhitespaceGuardedMatcher`, `SyncMatcher`, `CanonBPEGuardedMatcher`).
    """

    __slots__ = (
        "stop_token_ids",
        "vocab_size",
        "old_to_new",
        "new_to_old",
        "json_gram",
        "max_rollback_depth",
    )

    def __init__(
        self,
        stop_token_ids: AbstractSet[int] = frozenset(),
        *,
        vocab_size: int | None = None,
        new_to_old: np.ndarray | None = None,
        old_to_new: np.ndarray | None = None,
        json_gram: Any = None,
        max_rollback_depth: int = 128,
    ) -> None:
        if int(max_rollback_depth) < 1:
            raise ValueError(f"max_rollback_depth must be >= 1, got {max_rollback_depth}")
        self.stop_token_ids = frozenset(int(t) for t in stop_token_ids)
        self.vocab_size = None if vocab_size is None else int(vocab_size)
        self.new_to_old = new_to_old
        self.old_to_new = old_to_new
        self.json_gram = json_gram
        self.max_rollback_depth = int(max_rollback_depth)

    def _token_in_bounds(self, tok: int) -> bool:
        if tok in self.stop_token_ids or tok < 0:
            return False
        if self.vocab_size is not None and tok >= self.vocab_size:
            return False
        if self.old_to_new is not None and (tok >= len(self.old_to_new) or int(self.old_to_new[tok]) < 0):
            return False
        return True

    def _has_pruned_token(self, matcher: Any) -> bool:
        return matcher_has_any_pruned_token(matcher, self.json_gram, self.new_to_old)

    def filter_drafts_zero_clone(
        self,
        drafts: Sequence[int],
        matcher: Any,
        *,
        max_len: int | None = None,
        stop_on_ff: bool = True,
    ) -> list[int]:
        """Drop-in zero-clone replacement for `filter_drafts_with_grammar` (exact bisimulation)."""
        if not drafts:
            return []
        limit = len(drafts) if max_len is None else max(0, int(max_len))
        if limit == 0:
            return []
        if matcher is None:
            out: list[int] = []
            for raw_dt in drafts[:limit]:
                dt = int(raw_dt)
                if not self._token_in_bounds(dt):
                    break
                out.append(dt)
            return out
        if matcher.is_stopped():
            return []
        if not self._has_pruned_token(matcher):
            return []

        cap = min(limit, _effective_rollback_cap(matcher, self.max_rollback_depth))
        if cap <= 0:
            return []
        safe: list[int] = []
        consumed = 0
        try:
            for raw_dt in drafts[:cap]:
                dt = int(raw_dt)
                if not self._token_in_bounds(dt):
                    break
                n_acc = int(matcher.try_consume_tokens([dt]))
                if n_acc != 1:
                    break
                consumed += 1
                if matcher.is_stopped():
                    break
                if stop_on_ff and take_ff_prefix(matcher, self.stop_token_ids):
                    break
                if not self._has_pruned_token(matcher):
                    break
                safe.append(dt)
        finally:
            if consumed > 0:
                matcher.rollback(consumed)
        return safe

    def build_gaad_draft_plan(
        self,
        matcher: Any,
        sim_ctx: Sequence[int],
        propose_fn: Callable[[Sequence[int], int], Sequence[int]],
        *,
        max_model_tokens: int = 6,
        max_total_tokens: int = 12,
        pld_drafter: Any = None,
    ) -> list[tuple[int, bool]]:
        """Build interleaved `(token_id, is_forced_ff)` draft plan with ZERO `deep_copy()` calls.

        Guarantees both `matcher` state (`try/finally: rollback`) and optional `pld_drafter`
        `_cursor`/`_self_index` state are restored cleanly on exit (including on exceptions).
        """
        if matcher is None or matcher.is_stopped():
            return []
        eff_total = min(int(max_total_tokens), _effective_rollback_cap(matcher, self.max_rollback_depth))
        eff_model = max(0, int(max_model_tokens))
        if eff_total <= 0:
            return []

        pld_snap = _snapshot_pld_state(pld_drafter)
        plan: list[tuple[int, bool]] = []
        ctx = [int(t) for t in sim_ctx]
        model_used = 0
        consumed = 0
        try:
            while len(plan) < eff_total and not matcher.is_stopped():
                ff = take_ff_prefix(matcher, self.stop_token_ids)
                if ff:
                    clean_take: list[int] = []
                    for t in ff[: eff_total - len(plan)]:
                        if not self._token_in_bounds(t):
                            break
                        clean_take.append(t)
                    if not clean_take:
                        break
                    if not matcher.consume_tokens(clean_take):
                        break
                    consumed += len(clean_take)
                    for t in clean_take:
                        plan.append((t, True))
                        ctx.append(t)
                    continue

                if model_used >= eff_model:
                    break
                if not self._has_pruned_token(matcher):
                    break
                rem_m = min(eff_model - model_used, eff_total - len(plan))
                cands = propose_fn(ctx, rem_m)
                if not cands:
                    break
                added_any = False
                for raw_dt in cands:
                    if model_used >= eff_model or len(plan) >= eff_total:
                        break
                    dt = int(raw_dt)
                    if not self._token_in_bounds(dt):
                        break
                    if int(matcher.try_consume_tokens([dt])) != 1:
                        break
                    consumed += 1
                    plan.append((dt, False))
                    ctx.append(dt)
                    model_used += 1
                    added_any = True
                    if matcher.is_stopped():
                        break
                    if take_ff_prefix(matcher, self.stop_token_ids):
                        break
                    if not self._has_pruned_token(matcher):
                        break
                if not added_any:
                    break
        finally:
            if consumed > 0:
                matcher.rollback(consumed)
            _restore_pld_state(pld_drafter, pld_snap)
        return plan

    def verify_plan_in_place(
        self,
        matcher: Any,
        pending_tokens: Sequence[int],
        draft_plan: Sequence[tuple[int, bool]],
        pick_token_fn: Callable[[int, Any, list[int]], int],
        *,
        emitted_history: Sequence[int],
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Verify `draft_plan` IN-PLACE on live `matcher` with ZERO `deep_copy()` calls.

        Preconditions:
          - `len(pending_tokens) >= 1` (anchor token + any committed FF prefix).
          - `pick_token_fn(slot_idx, matcher, emitted_history)` MUST return either a token in
            `stop_token_ids` or a grammar-valid token for the current `matcher` state (e.g. via
            `GrammarHelper.pick_valid_token`); returning a grammar-invalid token raises
            `RuntimeError` and may leave raw `LLMatcher` in an error state.
        """
        m_pend = len(pending_tokens)
        if m_pend < 1:
            raise ValueError("verify_plan_in_place requires len(pending_tokens) >= 1")
        draft_toks = [int(t) for t, _ in draft_plan]
        k_len = len(draft_toks)
        rem_cap = max(0, int(max_new_tokens))

        if rem_cap == 0 or matcher.is_stopped():
            return {
                "emitted": [],
                "next_pending": [],
                "accepted_drafts": 0,
                "ff_accepted_in_window": 0,
                "ff_appended_tail": 0,
                "logit_evals": 0,
                "kv_keep_inputs": m_pend,
                "kv_rewound_cols": k_len,
                "stopped": True,
            }

        emitted: list[int] = []
        hist = [int(t) for t in emitted_history]
        next_pending: list[int] = []
        accepted_drafts = 0
        ff_accepted_in_window = 0
        ff_appended_tail = 0
        logit_evals = 0
        stopped = False
        matcher_consumed = 0

        def _commit_ff_tokens(ff_slice: list[int]) -> int:
            nonlocal matcher_consumed
            if not ff_slice:
                return 0
            if not matcher.consume_tokens(ff_slice):
                raise RuntimeError(f"Deterministic FF consume failed on {len(ff_slice)} tokens")
            matcher_consumed += len(ff_slice)
            return len(ff_slice)

        try:
            j = 0
            while j < k_len and len(emitted) < rem_cap:
                if matcher.is_stopped():
                    stopped = True
                    break

                ff_cur = take_ff_prefix(matcher, self.stop_token_ids)
                if ff_cur:
                    n_in = 0
                    while (
                        n_in < len(ff_cur)
                        and (j + n_in) < k_len
                        and draft_toks[j + n_in] == ff_cur[n_in]
                        and (len(emitted) + n_in) < rem_cap
                    ):
                        n_in += 1
                    if n_in > 0:
                        ff_in = ff_cur[:n_in]
                        _commit_ff_tokens(ff_in)
                        emitted.extend(ff_in)
                        hist.extend(ff_in)
                        accepted_drafts += n_in
                        ff_accepted_in_window += n_in
                    ff_rem = ff_cur[n_in : max(n_in, min(len(ff_cur), n_in + (rem_cap - len(emitted))))]
                    if ff_rem:
                        _commit_ff_tokens(ff_rem)
                        emitted.extend(ff_rem)
                        hist.extend(ff_rem)
                        ff_appended_tail += len(ff_rem)
                    if matcher.is_stopped() or len(emitted) >= rem_cap:
                        stopped = True
                        break
                    if ff_rem:
                        next_pending = list(ff_rem)
                        break
                    j += n_in
                    continue

                logit_evals += 1
                target_tok = int(pick_token_fn(j, matcher, hist))
                if target_tok in self.stop_token_ids:
                    stopped = True
                    break
                if not matcher.consume_token(target_tok):
                    raise RuntimeError(f"pick_token_fn returned grammar-invalid token {target_tok}")
                matcher_consumed += 1
                emitted.append(target_tok)
                hist.append(target_tok)

                if target_tok == draft_toks[j]:
                    accepted_drafts += 1
                    if matcher.is_stopped() or len(emitted) >= rem_cap:
                        stopped = True
                        break
                    j += 1
                    continue

                if matcher.is_stopped() or len(emitted) >= rem_cap:
                    stopped = True
                    break
                next_pending = [target_tok]
                ff_after = take_ff_prefix(matcher, self.stop_token_ids)
                if ff_after and len(emitted) < rem_cap:
                    used = ff_after[: rem_cap - len(emitted)]
                    _commit_ff_tokens(used)
                    emitted.extend(used)
                    hist.extend(used)
                    ff_appended_tail += len(used)
                    next_pending.extend(used)
                if matcher.is_stopped() or len(emitted) >= rem_cap:
                    stopped = True
                    next_pending = []
                break
            else:
                if not stopped and not matcher.is_stopped() and len(emitted) < rem_cap:
                    ff_end = take_ff_prefix(matcher, self.stop_token_ids)
                    if ff_end:
                        used = ff_end[: rem_cap - len(emitted)]
                        _commit_ff_tokens(used)
                        emitted.extend(used)
                        hist.extend(used)
                        ff_appended_tail += len(used)
                        if matcher.is_stopped() or len(emitted) >= rem_cap:
                            stopped = True
                        else:
                            next_pending = list(used)
                    else:
                        logit_evals += 1
                        bonus_tok = int(pick_token_fn(k_len, matcher, hist))
                        if bonus_tok in self.stop_token_ids:
                            stopped = True
                        else:
                            if not matcher.consume_token(bonus_tok):
                                raise RuntimeError(f"bonus pick_token_fn returned grammar-invalid token {bonus_tok}")
                            matcher_consumed += 1
                            emitted.append(bonus_tok)
                            hist.append(bonus_tok)
                            if matcher.is_stopped() or len(emitted) >= rem_cap:
                                stopped = True
                            else:
                                next_pending = [bonus_tok]
                                ff_bonus = take_ff_prefix(matcher, self.stop_token_ids)
                                if ff_bonus and len(emitted) < rem_cap:
                                    used = ff_bonus[: rem_cap - len(emitted)]
                                    _commit_ff_tokens(used)
                                    emitted.extend(used)
                                    hist.extend(used)
                                    ff_appended_tail += len(used)
                                    next_pending.extend(used)
                                if matcher.is_stopped() or len(emitted) >= rem_cap:
                                    stopped = True
                                    next_pending = []
        except BaseException:
            if matcher_consumed > 0:
                matcher.rollback(matcher_consumed)
            raise

        kv_keep_inputs = m_pend + accepted_drafts
        return {
            "emitted": emitted,
            "next_pending": next_pending,
            "accepted_drafts": accepted_drafts,
            "ff_accepted_in_window": ff_accepted_in_window,
            "ff_appended_tail": ff_appended_tail,
            "logit_evals": logit_evals,
            "kv_keep_inputs": kv_keep_inputs,
            "kv_rewound_cols": k_len - accepted_drafts,
            "stopped": stopped,
        }


GaaDZeroCloneVerifier = ZeroCloneGaaDSpeculativeVerifier


__all__ = [
    "CanonBPEGuard",
    "CanonBPEGuardedMatcher",
    "CanonBPEProfile",
    "CanonBPEStaticGuard",
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GaaDZeroCloneVerifier",
    "GrammarHelper",
    "SyncMatcher",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "ZeroCloneGaaDSpeculativeVerifier",
    "apply_loop_breaker_penalties_1d",
    "compute_loop_breaker_penalties",
    "compute_rolling_doc_order",
    "detect_catastrophic_token_loop",
    "gather_topk_stats_mlx",
    "get_canon_bpe_profile",
    "get_whitespace_profile",
    "is_repeat_loop_abort",
    "matcher_has_any_pruned_token",
    "normalize_json_schema",
    "rollback_matcher_exact",
    "safe_argmax_1d",
    "sample_unconstrained",
    "supports_deep_copy",
    "supports_zero_clone_rollback",
    "take_ff_prefix",
    "try_sample_topk_row",
    "validate_json_against_schema",
]
