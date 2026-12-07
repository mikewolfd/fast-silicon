"""Shared `llguidance` structured JSON grammar compiler, zero-alloc bitmask helper, and schema validator."""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import json
import re
import threading
from typing import Any, Callable, Sequence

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
        toks = list(tokens)
        if self._guard.would_exceed_sequence(toks):
            return False
        return bool(self._inner.validate_tokens(toks))

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        toks = list(tokens)
        if not toks:
            return 0
        if len(toks) == 1:
            if self._guard.would_exceed(toks[0]):
                return 0
            n = int(self._inner.try_consume_tokens(toks))
            if n == 1:
                self._guard.accept(toks[0])
            return n
        # Multi-token: allow only longest prefix within whitespace cap.
        allowed_len = 0
        in_str, esc, run = self._guard.in_string, self._guard.escaped, self._guard.run
        lim = self._guard.limit
        lead = self._guard.profile.leading_ws
        vsz = self._guard.profile.vocab_size
        for tid_raw in toks:
            tid = int(tid_raw)
            if not in_str and 0 <= tid < vsz and int(lead[tid]) > max(0, lim - run):
                break
            in_str, esc, run = self._guard._advance_bytes(self._guard.profile.token_bytes(tid), in_str, esc, run)
            allowed_len += 1
        if allowed_len == 0:
            return 0
        n = int(self._inner.try_consume_tokens(toks[:allowed_len]))
        if n > 0:
            self._guard.accept_many(toks[:n])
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

    def rollback(self, count: int) -> None:
        n = int(count)
        if n <= 0:
            return
        self._guard.rollback(n)
        self._inner.rollback(n)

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
    top_idx_mx = mx.argpartition(-sl_f32, kth=k_eff - 1, axis=-1)[:, :k_eff]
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

    def new_matcher(self):
        m = self._llguidance.LLMatcher(self.ltok, self.gram)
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

    def rollback(self, count: int) -> None:
        n = int(count)
        if n <= 0:
            return
        self.kind_m.rollback(n)
        if n <= len(self._sync_history):
            popped = self._sync_history[-n:]
            del self._sync_history[-n:]
            std_rb = sum(1 for _, did_std in popped if did_std)
            if std_rb > 0 and self.std_m is not None:
                self.std_m.rollback(std_rb)
            self._synced = popped[0][0]
        else:
            all_std_rb = sum(1 for _, did_std in self._sync_history if did_std)
            if all_std_rb > 0 and self.std_m is not None:
                self.std_m.rollback(all_std_rb)
            self._sync_history.clear()
            self._synced = self.std_m is not None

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
        return bool(self.kind_m.validate_tokens(list(tokens)))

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


__all__ = [
    "DEFAULT_MAX_WHITESPACE_RUN",
    "GrammarHelper",
    "SyncMatcher",
    "WhitespaceGuard",
    "WhitespaceGuardedMatcher",
    "WhitespaceProfile",
    "apply_loop_breaker_penalties_1d",
    "compute_loop_breaker_penalties",
    "compute_rolling_doc_order",
    "detect_catastrophic_token_loop",
    "gather_topk_stats_mlx",
    "get_whitespace_profile",
    "is_repeat_loop_abort",
    "normalize_json_schema",
    "safe_argmax_1d",
    "sample_unconstrained",
    "try_sample_topk_row",
    "validate_json_against_schema",
]
