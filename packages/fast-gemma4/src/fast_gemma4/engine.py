"""High-throughput Gemma-4 E2B/E4B inference engine (Metal 4 MPP GPU + CoreML ANE + llguidance + PromptLookup)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence
import warnings

import mlx.core as mx
import numpy as np

from fast_shared.bench import apply_safe_wired_limit, restore_wired_limit
from fast_shared.grammar import detect_catastrophic_token_loop
from fast_shared.prefix_tree import (
    DEFAULT_CHUNK_TOKENS,
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    chain_key,
    recommended_prefix_budget_bytes,
)
from fast_shared.suffix_drafter import SessionSuffixTree

from .ane_pipeline import (
    ANE_CHUNK_S,
    ANE_P_FULL,
    ANE_P_SWA,
    AnePrefixRunner,
    AnePrefixWorker,
    AsyncHybridPrefillRing,
    can_use_ane_prefix,
    ingest_ane_finish_tail_and_last,
    is_ane_resident_bundle,
    is_w8_bundle_calibrated,
)
from .grammar import DEFAULT_MAX_WHITESPACE_RUN, GrammarHelper
from .model import FastGemma4Model, _next_pow2
from .mtp_drafter import (
    DEFAULT_MTP_DRAFTER_REPO,
    DEFAULT_MTP_TOP_K,
    Gemma4MtpDrafter,
    _resolve_apple10_nax,
    resolve_mtp_drafter_dir,
    run_decode_mtp,
    select_mtp_drafter_repo,
    should_use_mtp_drafter,
)
from .paths import Gemma4Paths, resolve_paths
from .speculative import (
    _host_ram_gib,
    _parse_use_ane_ring,
    compute_safe_spec_swa_ring_cap,
    run_decode_batch,
    run_decode_prompt_lookup,
    run_decode_rolling,
    run_decode_session_suffix_b1,
    run_decode_suffix_mtp_cascade_b1,
)
from .tokenizer import FastGemma4Tokenizer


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
    telemetry: list[dict[str, float]] | None = None
    reasoning: str | None = None


def _decode_answer_and_reasoning(tokenizer: Any, full_out_ids: Sequence[int]) -> tuple[str, str | None, list[int]]:
    dec_fn = getattr(tokenizer, "decode_answer_and_reasoning", None)
    if callable(dec_fn):
        return dec_fn(full_out_ids)
    return str(tokenizer.decode(list(full_out_ids), skip_special_tokens=True)), None, list(full_out_ids)


_AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS: int = 512
_AUTO_ANSWER_RESERVE_MAX_TOKENS: int = 128


def _resolve_auto_answer_reserve(
    *,
    max_tokens: int,
    enable_thinking: bool,
    explicit_thinking_budget: int | None,
    explicit_reasoning_budget: int | None,
    auto_answer_reserve: bool = True,
) -> tuple[int, int] | None:
    """Return `(thinking_budget, answer_reserve)` for default tail-reserve thinking, else `None`."""
    if not auto_answer_reserve or not enable_thinking:
        return None
    if explicit_thinking_budget is not None or explicit_reasoning_budget is not None:
        return None
    eff_max = int(max_tokens)
    if eff_max < _AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS:
        return None
    reserve = min(_AUTO_ANSWER_RESERVE_MAX_TOKENS, eff_max // 4)
    return eff_max - reserve, reserve


def _compute_lcp_and_suffixes(seqs: Sequence[Sequence[int]]) -> tuple[list[int], list[list[int]]]:
    """Split token sequences into `(sys_ids, suf_ids_list)` leaving `>= 1` token per suffix."""
    if not seqs:
        return [], []
    if len(seqs) == 1:
        s0 = [int(t) for t in seqs[0]]
        cut = max(0, len(s0) - 1)
        return s0[:cut], [s0[cut:]]
    lcp = min(len(x) for x in seqs)
    for k in range(lcp):
        t0_k = int(seqs[0][k])
        if any(int(x[k]) != t0_k for x in seqs[1:]):
            lcp = k
            break
    min_len = min(len(x) for x in seqs)
    if lcp >= min_len:
        lcp = max(0, min_len - 1)
    return [int(t) for t in seqs[0][:lcp]], [[int(t) for t in x[lcp:]] for x in seqs]


def _compute_unsplit_vision_chunks(
    vis_groups_list: Sequence[np.ndarray],
    pre_lens: Sequence[int],
    max_pre: int,
    eff_step: int,
) -> list[tuple[int, int]]:
    """Partition `[0, max_pre)` into `(t0, t1)` chunks without ever splitting any doc's bidirectional image span."""
    if max_pre <= 0:
        return []
    step = max(1, int(eff_step))
    chunks: list[tuple[int, int]] = []
    t0 = 0
    while t0 < max_pre:
        t1 = min(max_pre, t0 + step)
        if t1 < max_pre:
            # Try pulling boundary back so no doc splits an image group across (t1-1 | t1).
            cand = t1
            while cand > t0:
                next_start = cand
                for r, vg in enumerate(vis_groups_list):
                    plen = int(pre_lens[r])
                    if cand < plen:
                        g_edge = int(vg[cand - 1])
                        if g_edge >= 0 and int(vg[cand]) == g_edge:
                            st = cand - 1
                            while st > t0 and int(vg[st - 1]) == g_edge:
                                st -= 1
                            if st < next_start:
                                next_start = st
                if next_start == cand:
                    break
                cand = next_start
            if cand > t0:
                t1 = cand
            else:
                # Pulling back reached t0; extend forward past all crossing image spans.
                while t1 < max_pre:
                    next_end = t1
                    for r, vg in enumerate(vis_groups_list):
                        plen = int(pre_lens[r])
                        if t1 < plen:
                            g_edge = int(vg[t1 - 1])
                            if g_edge >= 0 and int(vg[t1]) == g_edge:
                                en = t1
                                while en < plen and int(vg[en]) == g_edge:
                                    en += 1
                                if en > next_end:
                                    next_end = en
                    if next_end == t1:
                        break
                    t1 = next_end
        chunks.append((t0, t1))
        t0 = t1
    return chunks


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any] = field(default_factory=dict)


PromptInput = str | Sequence[dict[str, Any]]


class _MultimodalLoopAbort(Exception):
    """Internal control-flow signal raised by `_MultimodalLoopGuardModel` on runaway cycles."""

    def __init__(self, committed_tokens: list[int], *, period: int, repeats: int) -> None:
        super().__init__(f"multimodal catastrophic loop detected (period={period}, repeats={repeats})")
        self.committed_tokens = committed_tokens
        self.period = int(period)
        self.repeats = int(repeats)


class _MultimodalLoopGuardModel:
    """Transparent `B=1` model proxy that tracks committed tokens online and aborts catastrophic loops."""

    _OWN_ATTRS = frozenset(
        {"_inner", "_decode_fn", "_committed", "_pending_tokens", "_prev_off", "_next_loop_check"}
    )
    _STEP_METHODS = frozenset(
        {"forward_step_ragged", "forward_step_slot", "forward_verify_mtp_slot", "forward_ff_jump_slot"}
    )

    def __init__(self, inner: Any, *, decode_fn: Callable[[Sequence[int]], str] | None = None) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_decode_fn", decode_fn)
        object.__setattr__(self, "_committed", [])
        object.__setattr__(self, "_pending_tokens", None)
        object.__setattr__(self, "_prev_off", None)
        object.__setattr__(self, "_next_loop_check", 16)

    def _track_and_guard(self, toks_mx: Any, off_cur: Any) -> None:
        cur_toks_raw = toks_mx.tolist() if hasattr(toks_mx, "tolist") else np.asarray(toks_mx).tolist()
        cur_toks = [
            int(t)
            for t in (cur_toks_raw[0] if cur_toks_raw and isinstance(cur_toks_raw[0], list) else cur_toks_raw)
        ]
        cur_off_raw = off_cur.tolist() if hasattr(off_cur, "tolist") else np.asarray(off_cur).tolist()
        cur_off = int(cur_off_raw[0] if isinstance(cur_off_raw, list) else cur_off_raw)

        if self._pending_tokens is not None and self._prev_off is not None:
            n_acc = max(0, min(len(self._pending_tokens), cur_off - self._prev_off))
            if n_acc > 0:
                self._committed.extend(self._pending_tokens[:n_acc])

        object.__setattr__(self, "_pending_tokens", cur_toks)
        object.__setattr__(self, "_prev_off", cur_off)

        if cur_toks:
            snapshot = self._committed + [cur_toks[0]]
            if len(snapshot) >= self._next_loop_check:
                hit = detect_catastrophic_token_loop(snapshot, decode_fn=self._decode_fn)
                if hit is not None:
                    raise _MultimodalLoopAbort(snapshot, period=hit[0], repeats=hit[1])
                object.__setattr__(self, "_next_loop_check", len(snapshot) + 8)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if name in self._STEP_METHODS and callable(attr):

            def _guarded(*args: Any, **kwargs: Any) -> Any:
                toks_mx = args[0] if len(args) >= 1 else kwargs.get("toks", kwargs.get("toks_mx", kwargs.get("input_ids")))
                off_cur = args[2] if len(args) >= 3 else kwargs.get("off_b", kwargs.get("offsets", kwargs.get("off_cur")))
                if toks_mx is not None and off_cur is not None:
                    self._track_and_guard(toks_mx, off_cur)
                return attr(*args, **kwargs)

            return _guarded
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN_ATTRS:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


def _normalize_schema_key(
    json_schema: str | dict[str, Any],
    whitespace_flexible: bool | None,
    max_whitespace_run: int | None = None,
    canon_bpe_tier_a: bool = True,
) -> tuple[str, bool | None, int, bool]:
    eff_ws = (
        0
        if not whitespace_flexible
        else (DEFAULT_MAX_WHITESPACE_RUN if max_whitespace_run is None else max(0, int(max_whitespace_run)))
    )
    eff_canon = bool(canon_bpe_tier_a)
    if isinstance(json_schema, str):
        return json_schema, whitespace_flexible, eff_ws, eff_canon
    return json.dumps(json_schema, ensure_ascii=False), whitespace_flexible, eff_ws, eff_canon


def select_execution_plan(
    mode: str,
    ane_available: bool,
    lcp: int,
    max_suf: int,
    n_docs: int,
    batch_size: int | None,
    *,
    max_b_slots: int = 256,
) -> tuple[bool, int]:
    """Choose `(use_ane, wave_bs)`: auto prefers V4 rolling GPU (`<=max_b_slots`); explicit `hetero` enables ANE+GPU."""
    eff_mode = mode.lower()
    ane_ok = ane_available and can_use_ane_prefix(lcp, max_suf)
    use_ane = bool(eff_mode == "hetero" and ane_ok)
    cap_slots = max(1, int(max_b_slots))
    if batch_size is not None:
        wave_bs = int(batch_size)
    elif use_ane:
        wave_bs = min(64, cap_slots) if n_docs >= 128 else min(n_docs, cap_slots)
    else:
        wave_bs = cap_slots if n_docs > cap_slots else n_docs
    return use_ane, wave_bs


def should_use_speculative(
    speculative: bool | None,
    use_ane: bool,
    batch_w: int,
    temperature: float,
) -> bool:
    """Enable PromptLookup automatically only in low-B bandwidth regime (<=4) where L_q=4 beats L_q=1."""
    if temperature > 0.0:
        return False
    if speculative is not None:
        return bool(speculative)
    return (not use_ane) and batch_w <= 4


VALID_SPECULATIVE_MODES: tuple[str, ...] = ("auto", "cascade", "mtp", "suffix")


def normalize_speculative_mode(speculative_mode: str | None) -> str:
    """Normalize `speculative_mode` to one of `'auto'`, `'cascade'`, `'mtp'`, or `'suffix'`."""
    if speculative_mode is None:
        return "auto"
    norm = str(speculative_mode).strip().lower()
    if norm not in VALID_SPECULATIVE_MODES:
        raise ValueError(
            f"Unsupported speculative_mode={speculative_mode!r}; expected one of {VALID_SPECULATIVE_MODES}"
        )
    return norm


def should_use_session_suffix_b1(
    model: Any,
    *,
    batch_w: int,
    use_ane: bool,
    temperature: float,
    speculative: bool | None,
    mtp_drafter_active: bool,
) -> bool:
    """Strict `B == 1` dense-only gate for promoted `SessionSuffixTree(linear_only=True, adaptive_gate=True)`."""
    if int(batch_w) != 1 or bool(use_ane) or bool(mtp_drafter_active):
        return False
    if bool(getattr(model, "enable_moe", False)):
        return False
    if not (
        hasattr(model, "make_slot_cache")
        and hasattr(model, "prefill_slots_lazy_lg")
        and hasattr(model, "forward_verify_mtp_slot")
        and hasattr(model, "forward_decode_step_slot")
    ):
        return False
    return should_use_speculative(speculative, False, 1, temperature)


def should_use_suffix_mtp_cascade_b1(
    model: Any,
    *,
    batch_w: int,
    use_ane: bool,
    temperature: float,
    speculative: bool | None,
    mtp_drafter_active: bool,
    speculative_mode: str = "auto",
    has_session_context: bool = False,
) -> bool:
    """Strict `B == 1` dense-only gate for promoted `SessionSuffixTree -> stateless MTP` cascade (`fs-306e`).

    Activates when `B == 1`, dense non-MoE, GPU slot-verify path, `T == 0`, `mtp_drafter_active=True`, and
    either `speculative_mode == 'cascade'` OR (`speculative_mode == 'auto'` with `has_session_context=True`).
    Preserves `100%` backward compatibility for legacy MTP-only callers (`speculative_mode='auto'` without
    session context, or `speculative_mode='mtp'`).
    """
    eff_mode = normalize_speculative_mode(speculative_mode)
    if eff_mode not in ("auto", "cascade"):
        return False
    if eff_mode == "auto" and not bool(has_session_context):
        return False
    if int(batch_w) != 1 or bool(use_ane) or not bool(mtp_drafter_active):
        return False
    if bool(getattr(model, "enable_moe", False)):
        return False
    if not (
        hasattr(model, "make_slot_cache")
        and hasattr(model, "prefill_slots_lazy_lg")
        and hasattr(model, "forward_verify_mtp_slot")
        and hasattr(model, "forward_decode_step_slot")
    ):
        return False
    return should_use_speculative(speculative, False, 1, temperature)


def _probe_host_hardware_safe() -> dict[str, Any] | None:
    """Probe host hardware via `fast_shared.hw_check.probe_host_hardware()`, returning None on failure."""
    try:
        import fast_shared.hw_check as _hw_check

        hw = _hw_check.probe_host_hardware()
        return dict(hw) if isinstance(hw, dict) else None
    except Exception:
        return None


def _extract_host_mem_gb(hw: dict[str, Any] | None, *, fallback_ram_gib: float = 0.0) -> float:
    """Extract host RAM in GiB/GB from probed hardware metadata with fallback to `_host_ram_gib()`."""
    if isinstance(hw, dict):
        if "mem_gb" in hw and hw["mem_gb"] is not None:
            try:
                return float(hw["mem_gb"])
            except (TypeError, ValueError):
                pass
        if "mem_bytes" in hw and hw["mem_bytes"] is not None:
            try:
                mem_b = float(hw["mem_bytes"])
                if mem_b > 0.0:
                    return mem_b / (1024.0**3)
            except (TypeError, ValueError):
                pass
    if fallback_ram_gib > 0.0:
        return float(fallback_ram_gib)
    return float(_host_ram_gib())


def _resolve_ane_bundle_safe(
    paths: Any,
    variant: str,
    *,
    model_dir: Any,
    local_files_only: bool,
    exit_layer: int,
) -> Path | None:
    if paths is None:
        return None
    try:
        return paths.resolve_ane_bundle(
            variant,
            model_dir=model_dir,
            local_files_only=local_files_only,
            exit_layer=exit_layer,
        )
    except TypeError:
        return paths.resolve_ane_bundle(
            variant,
            model_dir=model_dir,
            local_files_only=local_files_only,
        )


def _select_auto_ane_ring_variant(
    paths: Any,
    *,
    model_dir: Any,
    local_files_only: bool = True,
    exit_layer: int = 14,
    hw: dict[str, Any] | None = None,
    fallback_ram_gib: float = 0.0,
) -> tuple[str, Any | None]:
    """Resolve `ane_ring_variant='auto'` via `probe_host_hardware()` + `DynamicSiliconPolicy`.

    On `0 < host_mem_gb <= 24`, selects `"w8"` only when a staged `w8` ring bundle exists and
    `is_w8_bundle_calibrated(...)` is `True`; otherwise falls back cleanly to `"fp16"`.
    """
    hw_info = _probe_host_hardware_safe() if hw is None else dict(hw)
    host_mem_gb = _extract_host_mem_gb(hw_info, fallback_ram_gib=fallback_ram_gib)

    has_calibrated_w8 = False
    if 0.0 < host_mem_gb <= 24.0:
        w8_cand = _resolve_ane_bundle_safe(
            paths,
            "w8",
            model_dir=model_dir,
            local_files_only=local_files_only,
            exit_layer=exit_layer,
        )
        has_calibrated_w8 = bool(w8_cand is not None and is_w8_bundle_calibrated(w8_cand))

    variant = "w8" if (0.0 < host_mem_gb <= 24.0 and has_calibrated_w8) else "fp16"
    policy: Any | None = None
    if host_mem_gb > 0.0:
        try:
            from fast_shared.runtime_lessons import DynamicSiliconPolicy

            policy = DynamicSiliconPolicy(
                hw=hw_info if hw_info is not None else {},
                host_mem_gb=host_mem_gb,
                has_calibrated_ane_w8=has_calibrated_w8,
            )
            variant = str(policy.host.ane_ring_variant)
        except Exception:
            pass
    return variant, policy


class FastGemma4Engine:
    """Thread-safe hardware-limit Gemma-4 E2B/E4B/12B/26B-A4B/31B engine for Apple Silicon (M4 / M5+)."""

    DEFAULT_CACHE_LIMIT_BYTES: int = 256 * 1024 * 1024

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        model_dir: str | Path | None = None,
        default_mode: str = "auto",
        profile: str = "auto",
        ane_variant: str = "fp16",
        ane_ring_variant: str = "auto",
        vocab_out: int | None = None,
        allow_english_vocab_prune: bool = False,
        lm_head_mode: str = "q4",
        mlp_dtype: str = "auto",
        use_mpp: bool = True,
        kv_i8: bool | str = "auto",
        kv_sketch_k: int | None = None,
        kv_sketch_min_seq_len: int | None = None,
        ple_mmap: bool | str = "auto",
        vec4_reduce: bool = True,
        mpp_m32_cutoff: int = 96,
        use_fused_softcap_argmax: bool = True,
        max_prefix_cache: int | None = None,
        prefix_cache_mb: int | str | None = "auto",
        prefix_chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        max_b_slots: int | None = None,
        allow_ane_on_low_ram: bool = False,
        mtp_drafter: str | Path | bool | None = "auto",
        mtp_top_k: int = DEFAULT_MTP_TOP_K,
        mtp_draft_k: int | None = None,
        speculative_mode: str = "auto",
        cascade_hysteresis_k0: int = 1,
        session_drafter_max_bytes: int = 4 * 1024 * 1024,
        max_drafter_sessions: int = 8,
        playbook_adapter: str | Path | None = None,
        playbook_id: str | None = None,
        proud_basis: str | Path | None = None,
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        xort_dir: str | Path | None = None,
        canon_bpe_tier_a: bool = True,
        local_files_only: bool = True,
        warmup: bool = True,
        warmup_ane: bool = False,
    ) -> None:
        if default_mode not in ("auto", "gpu", "hetero"):
            raise ValueError(f"Unsupported default_mode={default_mode!r}")
        if profile not in ("auto", "interactive", "throughput"):
            raise ValueError(f"Unsupported profile={profile!r}")
        if ane_variant not in ("fp16", "w8", "auto"):
            raise ValueError(f"Unsupported ane_variant={ane_variant!r}")
        if ane_ring_variant not in ("fp16", "w8", "auto"):
            raise ValueError(f"Unsupported ane_ring_variant={ane_ring_variant!r}")
        if not isinstance(kv_i8, bool) and str(kv_i8).strip().lower() != "auto":
            raise ValueError(f"Unsupported kv_i8={kv_i8!r}; expected bool or 'auto'")
        if not isinstance(ple_mmap, bool) and str(ple_mmap).strip().lower() != "auto":
            raise ValueError(f"Unsupported ple_mmap={ple_mmap!r}; expected bool or 'auto'")
        self.speculative_mode: str = normalize_speculative_mode(speculative_mode)
        if int(cascade_hysteresis_k0) < 1:
            raise ValueError(f"cascade_hysteresis_k0 must be >= 1, got {cascade_hysteresis_k0}")
        self.cascade_hysteresis_k0: int = int(cascade_hysteresis_k0)

        self.profile = profile
        self._kv_i8_requested: bool | str = kv_i8
        self.kv_sketch_k: int | None = None if kv_sketch_k is None or int(kv_sketch_k) <= 0 else int(kv_sketch_k)
        self.kv_sketch_min_seq_len: int | None = (
            None if kv_sketch_min_seq_len is None else int(kv_sketch_min_seq_len)
        )
        if self.kv_sketch_k is not None and self.kv_sketch_k < 512:
            raise ValueError(f"kv_sketch_k must be >= 512 for Gemma-4 D=512 global layers, got {self.kv_sketch_k}")
        self._ple_mmap_requested: bool | str = ple_mmap
        self._host_ram_gib = _host_ram_gib()
        self._is_low_ram = 0.0 < self._host_ram_gib < 32.0
        self._allow_ane_on_low_ram = bool(allow_ane_on_low_ram)
        self._b1_gc_skip_count: int = 0
        # Part C (`fs-w1gy`): opt-in B=1 slot KV buffer pool. Default False per M4 Pro ABBA
        # (+0.02 ms median / +0.40 ms mean < 1.5 ms kill gate once Part B's 384 MiB Metal watermark
        # keeps MLX's own 256 MiB buffer pool hot, while adding +4.81 MiB peak UMA).
        self._reuse_b1_slot_cache: bool = False
        self._b1_slot_cache_buf: dict[str, Any] | None = None
        self._b1_slot_cache_hits: int = 0
        self._b1_slot_cache_misses: int = 0
        self.default_max_b_slots = int(max_b_slots) if max_b_slots is not None else (128 if self._is_low_ram else 256)
        eff_prefix_cache = (2 if self._is_low_ram else 8) if max_prefix_cache is None else int(max_prefix_cache)

        # Bound MLX buffer allocator cache to 256 MB (`16.9 GB -> ~5.5 GB` RSS hygiene; restored in close()).
        self._prev_cache_limit: int | None = None
        set_cl = getattr(mx, "set_cache_limit", None)
        if callable(set_cl):
            try:
                self._prev_cache_limit = int(set_cl(self.DEFAULT_CACHE_LIMIT_BYTES))
            except Exception:
                self._prev_cache_limit = None

        # Pin Metal wired working set cleanly (restored in close()) to eliminate macOS swap/page-fault jitter.
        _applied_wl, self._prev_wired_limit = apply_safe_wired_limit(mx_mod=mx)

        try:
            self.paths: Gemma4Paths = resolve_paths(home)
            self._vision_model: Any = None
            self._vision_init_lock = threading.Lock()
            self.last_multimodal_stats: dict[str, Any] | None = None
            model_kwargs: dict[str, Any] = {
                "paths": self.paths,
                "model_dir": model_dir,
                "mlp_dtype": mlp_dtype,
                "vocab_out": vocab_out,
                "use_mpp": use_mpp,
                "lm_head_mode": lm_head_mode,
                "local_files_only": local_files_only,
                "kv_i8": kv_i8,
                "ple_mmap": ple_mmap,
                "ple_profile": profile,
                "vec4_reduce": vec4_reduce,
                "mpp_m32_cutoff": mpp_m32_cutoff,
                "use_fused_softcap_argmax": use_fused_softcap_argmax,
                "l5_dir": l5_dir,
                "l5_backend": l5_backend,
                "xort_dir": xort_dir,
            }
            if allow_english_vocab_prune:
                model_kwargs["allow_english_vocab_prune"] = True
            self.model = FastGemma4Model(**model_kwargs)
            self.tokenizer = FastGemma4Tokenizer(self.model.tokenizer_json)
            self.playbook_gate: Any | None = None
            self.default_playbook_id: str | None = playbook_id
            if playbook_adapter is not None:
                from .playbook_compiler import load_playbook_runtime_gate

                self.playbook_gate = load_playbook_runtime_gate(
                    self.model, playbook_adapter, playbook_id=playbook_id
                )
                if self.default_playbook_id is None:
                    self.default_playbook_id = self.playbook_gate.loaded_playbook_id
            self.proud_runtime: Any | None = None
            if proud_basis is not None:
                from fast_shared.subspace_adapter import ProudAdapterRuntime, load_proud_adapter_npz

                self.proud_runtime = ProudAdapterRuntime(
                    self.model, load_proud_adapter_npz(proud_basis)
                )
            if bool(getattr(self.model, "enable_moe", False)):
                self.model_name = "google/gemma-4-26B-A4B-it"
            elif getattr(self.model, "hidden_size", 1536) >= 5120 or getattr(self.model, "num_layers", 35) >= 60:
                self.model_name = "google/gemma-4-31B-it"
            elif (
                getattr(self.model, "hidden_size", 1536) >= 2560
                or getattr(self.model, "num_layers", 35) >= 42
                or getattr(self.model, "n_kv_heads", 1) >= 2
            ):
                self.model_name = "google/gemma-4-E4B-it"
            else:
                self.model_name = "google/gemma-4-E2B-it"
            self.default_mode = default_mode
            self.ane_variant = ane_variant
            self.max_prefix_cache = max(1, eff_prefix_cache)

            self._gpu_lock = threading.Lock()
            if prefix_cache_mb is None or prefix_cache_mb == 0:
                tree_budget = 0
                tree_admission_min_hits = 2
            elif str(prefix_cache_mb).strip().lower() == "auto":
                host_ram_bytes = int(self._host_ram_gib * (1 << 30)) if self._host_ram_gib > 0.0 else 0
                tree_budget = recommended_prefix_budget_bytes(host_ram_bytes)
                tree_admission_min_hits = 2
            else:
                tree_budget = max(0, int(prefix_cache_mb)) << 20
                tree_admission_min_hits = 1
            self.prefix_disk_store: Any | None = None
            if prefix_disk_dir is not None and tree_budget > 0:
                from fast_shared.prefix_disk import PrefixDiskStore

                self.prefix_disk_store = PrefixDiskStore(
                    prefix_disk_dir,
                    disk_byte_budget=max(0, int(prefix_disk_budget_mb)) << 20,
                    min_disk_tokens=int(prefix_disk_min_tokens),
                    admission_min_hits=int(prefix_disk_admission_min_hits),
                    pin_session=bool(prefix_disk_pin_sessions),
                )
            self.prefix_tree: PrefixTree | None = (
                PrefixTree(
                    chunk_tokens=int(prefix_chunk_tokens),
                    byte_budget=tree_budget,
                    admission_min_hits=tree_admission_min_hits,
                    disk_store=self.prefix_disk_store,
                )
                if tree_budget > 0
                else None
            )
            self._last_prefix_stats: dict[str, Any] = {"hit": False, "reused_tokens": 0, "l_sys": 0}
            self.canon_bpe_tier_a: bool = bool(canon_bpe_tier_a)
            self._session_drafter_max_bytes: int = max(65_536, int(session_drafter_max_bytes))
            self._max_drafter_sessions: int = max(1, int(max_drafter_sessions))
            self._session_drafters: OrderedDict[str, SessionSuffixTree] = OrderedDict()
            self._ephemeral_suffix_drafter: SessionSuffixTree | None = None
            self._grammar_cache: dict[tuple[str, bool | None, int, bool], GrammarHelper] = {}
            self._ane_runner: AnePrefixRunner | None = None
            self._ane_ring_runner: AnePrefixRunner | None = None
            self._ane_ring_checked: bool = False
            self._ane_ring_bundle: Path | None = None
            self._w_emb: np.ndarray | None = None
            self._w_pli14: np.ndarray | None = None
            self._ane_workers: OrderedDict[tuple[int, ...], AnePrefixWorker] = OrderedDict()
            self._ane_rings: OrderedDict[tuple[int, ...], AsyncHybridPrefillRing] = OrderedDict()
            self._prefix_ane_tree_keys: dict[tuple[int, ...], tuple[str, ...]] = {}
            self._prefix_eviction_callbacks: list[Callable[[tuple[tuple[int, ...], ...]], None]] = []
            self._local_files_only = bool(local_files_only)

            exit_layer = getattr(self.model, "first_kv_shared", 15) - 1
            self._ane_ring_variant_requested = ane_ring_variant
            self._host_hw: dict[str, Any] | None = None
            self.silicon_policy: Any | None = None
            if ane_ring_variant == "auto":
                self._host_hw = _probe_host_hardware_safe()
                self.ane_ring_variant, self.silicon_policy = _select_auto_ane_ring_variant(
                    self.paths,
                    model_dir=self.model.model_dir,
                    local_files_only=local_files_only,
                    exit_layer=exit_layer,
                    hw=self._host_hw,
                    fallback_ram_gib=self._host_ram_gib,
                )
            else:
                self.ane_ring_variant = ane_ring_variant

            eff_var = "fp16" if ane_variant == "auto" else ane_variant
            bundle = self.paths.resolve_ane_bundle(
                eff_var, model_dir=self.model.model_dir, local_files_only=local_files_only, exit_layer=exit_layer
            )
            if bundle is None and eff_var != "fp16":
                bundle = self.paths.resolve_ane_bundle(
                    "fp16", model_dir=self.model.model_dir, local_files_only=local_files_only, exit_layer=exit_layer
                )
            if bundle is None and eff_var != "w8":
                bundle = self.paths.resolve_ane_bundle(
                    "w8", model_dir=self.model.model_dir, local_files_only=local_files_only, exit_layer=exit_layer
                )
            self._ane_bundle = bundle
            low_ram_ane_disabled = self._is_low_ram and not self._allow_ane_on_low_ram and default_mode != "hetero"
            self.ane_available = bool(
                (not low_ram_ane_disabled) and bundle is not None and self.paths.lib_ane_prefix.exists()
            )

            self.mtp_drafter: Gemma4MtpDrafter | None = None
            self.mtp_draft_k: int | None = None if mtp_draft_k is None else int(mtp_draft_k)
            self._mtp_top_k: int = int(mtp_top_k)
            self._mtp_drafter_auto: bool = False
            self._mtp_drafter_auto_attempted: bool = False
            if isinstance(mtp_drafter, str) and mtp_drafter.strip().lower() == "auto":
                self._mtp_drafter_auto = True
            elif mtp_drafter:
                drafter_ref: str | Path = select_mtp_drafter_repo(self.model) if mtp_drafter is True else mtp_drafter
                self.mtp_drafter = Gemma4MtpDrafter(
                    self.model,
                    drafter_ref,
                    top_k=self._mtp_top_k,
                    local_files_only=local_files_only,
                )

            if warmup:
                self.warmup(enable_ane=warmup_ane)
        except BaseException:
            self.close()
            raise

    def _loop_decode_fn(self) -> Callable[[Sequence[int]], str] | None:
        tok = getattr(self, "tokenizer", None)
        dec = getattr(tok, "decode", None)
        if not callable(dec):
            return None

        def _decode(tids: Sequence[int]) -> str:
            ids = list(tids)
            try:
                return str(dec(ids, skip_special_tokens=True))
            except TypeError:
                return str(dec(ids))

        return _decode

    def resolve_call_kv_i8(
        self,
        *,
        has_schema: bool,
        kv_i8_override: bool | str | None = None,
        require_ane_ring: bool = False,
    ) -> bool:
        """Resolve `kv_i8='auto'` per call: `False` on unconstrained/reasoning, `True` on schema extraction."""
        if isinstance(kv_i8_override, bool):
            return kv_i8_override
        if kv_i8_override is not None and str(kv_i8_override).strip().lower() == "auto":
            return True if require_ane_ring else bool(has_schema)
        req = getattr(self, "_kv_i8_requested", None)
        if isinstance(req, bool):
            return req
        if req is not None and str(req).strip().lower() == "auto":
            return True if require_ane_ring else bool(has_schema)
        if getattr(self.model, "kv_i8_mode", "explicit") == "auto":
            return True if require_ane_ring else bool(has_schema)
        return bool(getattr(self.model, "kv_i8", False))

    def release_ane_resources(self) -> None:
        """Close native ANE runners and free the ~2.68 GiB host FP16 ANE embedding/PLE tables."""
        if getattr(self, "_ane_runner", None) is not None:
            self._ane_runner.close()  # type: ignore[union-attr]
            self._ane_runner = None
        if getattr(self, "_ane_ring_runner", None) is not None:
            self._ane_ring_runner.close()  # type: ignore[union-attr]
            self._ane_ring_runner = None
        model = getattr(self, "model", None)
        if model is not None:
            for attr in ("_auto_ane_w8_runner", "_auto_ane_runner"):
                auto_r = getattr(model, attr, None)
                if auto_r is not None:
                    auto_r.close()
                    setattr(model, attr, None)
            if getattr(model, "_auto_cpu_ane_tables", None) is not None:
                model._auto_cpu_ane_tables = None  # type: ignore[attr-defined]
        if hasattr(self, "_ane_workers"):
            self._ane_workers.clear()
        if hasattr(self, "_ane_rings"):
            self._ane_rings.clear()
        if hasattr(self, "_prefix_ane_tree_keys"):
            self._prefix_ane_tree_keys.clear()
        self._w_emb = None
        self._w_pli14 = None
        gc.collect()

    def pin_prefix_session(self, token_ids: Sequence[int] | str, *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return False
        return bool(ptree.pin_session(token_ids, pinned=pinned))

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Clear all cached `PrefixTree` KV chunks and dependent ANE prefix workers/rings."""
        freed = 0
        ptree = getattr(self, "prefix_tree", None)
        if ptree is not None:
            freed = int(ptree.clear())
        if clear_disk:
            pds = getattr(self, "prefix_disk_store", None)
            if pds is None and ptree is not None:
                pds = getattr(ptree, "disk_store", None)
            if pds is not None:
                pds.clear()
        evicted_keys: list[tuple[int, ...]] = []
        tracked = getattr(self, "_prefix_ane_tree_keys", None)
        if tracked:
            evicted_keys = list(tracked.keys())
            tracked.clear()
        if hasattr(self, "_ane_workers"):
            self._ane_workers.clear()
        if hasattr(self, "_ane_rings"):
            self._ane_rings.clear()
        self._b1_slot_cache_buf = None
        if evicted_keys:
            for cb in getattr(self, "_prefix_eviction_callbacks", ()):
                try:
                    cb(tuple(evicted_keys))
                except Exception:
                    pass
        if freed > 0:
            gc.collect()
            if callable(getattr(mx, "clear_cache", None)):
                mx.clear_cache()
        return freed

    def _ensure_session_drafter_state(self) -> OrderedDict[str, SessionSuffixTree]:
        sessions = getattr(self, "_session_drafters", None)
        if sessions is None:
            sessions = OrderedDict()
            self._session_drafters = sessions
        if not hasattr(self, "_session_drafter_max_bytes"):
            self._session_drafter_max_bytes = 4 * 1024 * 1024
        if not hasattr(self, "_max_drafter_sessions"):
            self._max_drafter_sessions = 8
        if not hasattr(self, "_ephemeral_suffix_drafter"):
            self._ephemeral_suffix_drafter = None
        return sessions

    def get_or_create_session_drafter(self, session_id: str) -> SessionSuffixTree:
        """Return (or lazily allocate) a bounded-LRU `SessionSuffixTree` (`<=4 MiB`) for `session_id`."""
        sessions = self._ensure_session_drafter_state()
        sid = str(session_id)
        existing = sessions.get(sid)
        if existing is not None:
            sessions.move_to_end(sid)
            return existing
        max_sess = max(1, int(getattr(self, "_max_drafter_sessions", 8)))
        while len(sessions) >= max_sess:
            sessions.popitem(last=False)
        max_b = max(65_536, int(getattr(self, "_session_drafter_max_bytes", 4 * 1024 * 1024)))
        drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
        sessions[sid] = drafter
        return drafter

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Clear one `session_id` or all cached `SessionSuffixTree` buffers (and ephemeral buffer)."""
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

    def _resolve_session_suffix_drafter(
        self,
        *,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree, bool]:
        if session_drafter is not None:
            return session_drafter, True
        if session_id is not None:
            return self.get_or_create_session_drafter(session_id), True
        self._ensure_session_drafter_state()
        if self._ephemeral_suffix_drafter is None:
            max_b = max(65_536, int(getattr(self, "_session_drafter_max_bytes", 4 * 1024 * 1024)))
            self._ephemeral_suffix_drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
        return self._ephemeral_suffix_drafter, False

    def prefix_tree_stats(self) -> dict[str, Any]:
        """Return live `PrefixTree` byte/hit/eviction statistics (with `prefix_disk` telemetry when enabled)."""
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return {
                "chunk_tokens": DEFAULT_CHUNK_TOKENS,
                "node_count": 0,
                "snapshot_count": 0,
                "bytes_held": 0,
                "byte_budget": 0,
                "hits": 0,
                "misses": 0,
                "hit_rate": 0.0,
                "rolling_hit_rate": 0.0,
                "circuit_breaker_open": False,
                "reused_tokens": 0,
                "matched_but_replayed_tokens": 0,
                "evicted_nodes": 0,
                "seen_first_chunks": 0,
                "admission_min_hits": 2,
            }
        out: dict[str, Any] = dict(ptree.stats())
        pds = getattr(self, "prefix_disk_store", None)
        if pds is None:
            pds = getattr(ptree, "disk_store", None)
        if pds is not None:
            out["prefix_disk"] = pds.stats()
        return out

    def close(self) -> None:
        self.mtp_drafter = None
        self._mtp_drafter_auto_attempted = False
        self._vision_model = None
        self.clear_session_drafters()
        self._b1_slot_cache_buf = None
        ptree = getattr(self, "prefix_tree", None)
        if ptree is not None:
            flush_fn = getattr(ptree, "flush_to_disk", None)
            if callable(flush_fn):
                try:
                    flush_fn()
                except Exception:
                    pass
            ptree.clear()
        self.release_ane_resources()
        model = getattr(self, "model", None)
        if model is not None:
            if hasattr(model, "release_lazy_bf16_mlp_weights"):
                model.release_lazy_bf16_mlp_weights()
            if getattr(model, "_ple_mmap_i8", None) is not None:
                model._ple_mmap_i8 = None  # type: ignore[attr-defined]
            if getattr(model, "_ple_mmap_scales", None) is not None:
                model._ple_mmap_scales = None  # type: ignore[attr-defined]
        prev_cl = getattr(self, "_prev_cache_limit", None)
        if prev_cl is not None:
            set_cl = getattr(mx, "set_cache_limit", None)
            if callable(set_cl):
                try:
                    set_cl(prev_cl)
                except Exception:
                    pass
            self._prev_cache_limit = None
        prev_wl = getattr(self, "_prev_wired_limit", None)
        if prev_wl is not None:
            restore_wired_limit(prev_wl, mx_mod=mx)
            self._prev_wired_limit = None
        if callable(getattr(mx, "clear_cache", None)):
            mx.clear_cache()

    def _ensure_ane_ready(self) -> tuple[AnePrefixRunner, np.ndarray, np.ndarray]:
        if not self.ane_available or self._ane_bundle is None:
            raise RuntimeError("ANE Early14 bundle or libgemma4_ane_prefix.dylib is unavailable.")
        if self._ane_runner is None:
            self._ane_runner = AnePrefixRunner(self.paths.lib_ane_prefix, self._ane_bundle)
        if self._w_emb is None or self._w_pli14 is None:
            self._w_emb, self._w_pli14 = self.model.build_cpu_ane_embed_tables()
        return self._ane_runner, self._w_emb, self._w_pli14

    def warmup(self, *, enable_ane: bool = False) -> None:
        with self._gpu_lock:
            emb_rows = int(getattr(getattr(self.model, "embed_tokens", None), "weight", np.zeros((262144,))).shape[0])
            raw_toks = [self.tokenizer.bos_token_id, 14937, 4818, 12375]
            toks = [int(t) % max(1, emb_rows) for t in raw_toks]
            min_swa = _next_pow2(max(512, int(getattr(self.model, "window_size", 512))))
            pkv = self.model.prefill_prefix(toks[:2])
            cache = self.model.make_batch_cache(pkv, batch_size=1, doc_cap_full=64, swa_ring_cap=min_swa)
            lg, ob = self.model.prefill_suffix_batch([toks[2:]], cache, group_size=1)
            mx.eval(lg, ob)
            del cache
            sc = self.model.make_slot_cache(pkv, batch_size=2, doc_cap_full=64, swa_ring_cap=min_swa)
            xs, am, _ = self.model.prefill_slots_lazy_lg([toks[2:], toks[2:]], [0, 1], sc, group_size=2)
            mx.eval(xs, am)
            if self.model.kv_i8:
                self.model.forward_early14_slot(
                    mx.array([[toks[2]]], dtype=mx.int32),
                    sc,
                    mx.array([2], dtype=mx.int32),
                    mx.array([0], dtype=mx.int32),
                )
            del sc
            if callable(getattr(mx, "clear_cache", None)):
                mx.clear_cache()
            if enable_ane and self.ane_available:
                self._ensure_ane_ready()

    def get_grammar(
        self,
        json_schema: str | dict[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
    ) -> GrammarHelper:
        """Use fixed colon-space separators by default, False for minified JSON, or True for flexible whitespace."""
        eff_canon = bool(getattr(self, "canon_bpe_tier_a", True)) if canon_bpe_tier_a is None else bool(canon_bpe_tier_a)
        key = _normalize_schema_key(
            json_schema,
            whitespace_flexible,
            max_whitespace_run,
            canon_bpe_tier_a=eff_canon,
        )
        gh = self._grammar_cache.get(key)
        if gh is None:
            gh = GrammarHelper(
                self.tokenizer,
                json_schema,
                self.model.new_to_old,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run,
                canon_bpe_tier_a=eff_canon,
            )
            self._grammar_cache[key] = gh
        return gh

    _B1_SLOT_CACHE_CAP_QUANTUM: int = 256
    _B1_SLOT_CACHE_MAX_FULL_CAP: int = 2048
    _B1_SLOT_CACHE_MAX_FULL_CAP_LOW_RAM: int = 1536
    _B1_SLOT_CACHE_MAX_SWA_CAP: int = 1024

    def _b1_gc_watermark_bytes(self) -> int:
        """High-pressure Python GC watermark for steady-state `B=1` waves: `min(10% host RAM, 1/2 GiB)`."""
        host_gib = float(getattr(self, "_host_ram_gib", 0.0) or 0.0)
        is_low_ram = bool(getattr(self, "_is_low_ram", False))
        if host_gib > 0.0:
            cap = (1 << 30) if is_low_ram else (2 << 30)
            return max(512 << 20, min(int(host_gib * 0.10 * (1 << 30)), cap))
        return (512 << 20) if is_low_ram else (2 << 30)

    def _acquire_b1_slot_cache(
        self,
        pkv: dict[str, Any],
        *,
        doc_cap_full: int,
        swa_ring_cap: int,
        kv_i8: bool,
        drain_slack: int = 16,
        kv_sketch_k: int | None = None,
        kv_sketch_min_seq_len: int | None = None,
    ) -> dict[str, Any]:
        """Acquire a `B=1` slot KV cache, reusing a single pooled buffer when layout & capacity match."""
        reuse_enabled = bool(getattr(self, "_reuse_b1_slot_cache", False))
        req_doc_cap = int(doc_cap_full)
        req_slack = int(drain_slack)
        req_full_cap = req_doc_cap + req_slack
        req_swa_cap = int(swa_ring_cap)
        req_kv_i8 = bool(kv_i8)
        max_full = (
            self._B1_SLOT_CACHE_MAX_FULL_CAP_LOW_RAM
            if bool(getattr(self, "_is_low_ram", False))
            else self._B1_SLOT_CACHE_MAX_FULL_CAP
        )

        if reuse_enabled and kv_sketch_k is None and "k_sys" in pkv and "v_sys" in pkv:
            buf = getattr(self, "_b1_slot_cache_buf", None)
            if (
                buf is not None
                and "k_sys" in buf
                and "v_sys" in buf
                and int(buf.get("batch_size", 0)) == 1
                and int(buf.get("swa_cap", 0)) == req_swa_cap
                and bool(buf.get("kv_i8", False)) == req_kv_i8
                and buf.get("kv_sketch_k") is None
                and int(buf.get("full_cap", 0)) >= req_full_cap
                and bool(buf.get("layers"))
            ):
                self._b1_slot_cache_buf = None
                prev_l_sys = int(buf.get("l_sys", -1))
                prev_doc_cap = int(buf.get("doc_cap_full", buf["full_cap"]))
                new_l_sys = int(pkv["l_sys"])
                phys_full_cap = int(buf["full_cap"])
                new_doc_cap = max(req_doc_cap, phys_full_cap - req_slack)
                if (prev_l_sys + prev_doc_cap >= 16384) != (new_l_sys + new_doc_cap >= 16384):
                    mc = buf.get("meta_cache")
                    if isinstance(mc, dict):
                        mc.clear()
                    else:
                        buf["meta_cache"] = {}
                buf["l_sys"] = new_l_sys
                buf["k_sys"] = pkv["k_sys"]
                buf["v_sys"] = pkv["v_sys"]
                buf["doc_cap_full"] = new_doc_cap
                buf["drain_slack"] = req_slack
                buf.pop("_last_x_in", None)
                buf.pop("_last_telemetry", None)
                self._b1_slot_cache_hits = int(getattr(self, "_b1_slot_cache_hits", 0)) + 1
                return buf

        if getattr(self, "_b1_slot_cache_buf", None) is not None:
            self._b1_slot_cache_buf = None

        alloc_doc_cap = req_doc_cap
        if (
            reuse_enabled
            and kv_sketch_k is None
            and req_swa_cap <= self._B1_SLOT_CACHE_MAX_SWA_CAP
            and req_full_cap <= max_full
        ):
            q = self._B1_SLOT_CACHE_CAP_QUANTUM
            rounded_full = min(max_full, ((req_full_cap + q - 1) // q) * q)
            alloc_doc_cap = max(req_doc_cap, rounded_full - req_slack)

        self._b1_slot_cache_misses = int(getattr(self, "_b1_slot_cache_misses", 0)) + 1
        return self.model.make_slot_cache(
            pkv,
            batch_size=1,
            doc_cap_full=alloc_doc_cap,
            swa_ring_cap=req_swa_cap,
            kv_i8=req_kv_i8,
            drain_slack=req_slack,
            kv_sketch_k=kv_sketch_k,
            kv_sketch_min_seq_len=kv_sketch_min_seq_len,
        )

    def _release_b1_slot_cache(self, cache: dict[str, Any] | None) -> None:
        """Detach per-turn refs and return a bounded `B=1` slot KV cache buffer to the 1-entry pool."""
        if cache is None:
            return
        if "k_sys" not in cache or "v_sys" not in cache:
            return
        cache["k_sys"] = None
        cache["v_sys"] = None
        cache.pop("_last_x_in", None)
        cache.pop("_last_telemetry", None)
        if not bool(getattr(self, "_reuse_b1_slot_cache", False)):
            return
        max_full = (
            self._B1_SLOT_CACHE_MAX_FULL_CAP_LOW_RAM
            if bool(getattr(self, "_is_low_ram", False))
            else self._B1_SLOT_CACHE_MAX_FULL_CAP
        )
        if (
            int(cache.get("batch_size", 0)) == 1
            and cache.get("kv_sketch_k") is None
            and int(cache.get("swa_cap", 0)) <= self._B1_SLOT_CACHE_MAX_SWA_CAP
            and 0 < int(cache.get("full_cap", 0)) <= max_full
            and bool(cache.get("layers"))
        ):
            self._b1_slot_cache_buf = cache

    def _maybe_reclaim_wave_memory(
        self,
        *,
        batch_w: int,
        n_docs: int,
        cap_full: int = 0,
        prompt_tokens: int = 0,
        clear_mlx_on_small_batch: bool = True,
    ) -> bool:
        """Decouple fast `<0.2 ms` `mx.clear_cache()` from stop-the-world `gc.collect()` on `B=1` turns."""
        gate_enabled = bool(getattr(self, "_gate_b1_wave_gc", True))
        cache_bytes = 0
        get_cm = getattr(mx, "get_cache_memory", None)
        if callable(get_cm):
            try:
                cache_bytes = int(get_cm())
            except Exception:
                cache_bytes = 0
        is_low_ram = bool(getattr(self, "_is_low_ram", False))
        # Set explicit flush watermark strictly above MLX's 256 MiB cache limit (`DEFAULT_CACHE_LIMIT_BYTES`)
        # so MLX manages steady-state B=1 buffer reuse organically without +2.5 ms full-pool `tlbi` flushes.
        metal_watermark = (192 << 20) if is_low_ram else (384 << 20)
        if not gate_enabled:
            gc.collect()
            self._b1_gc_skip_count = 0
            if callable(getattr(mx, "clear_cache", None)):
                mx.clear_cache()
            return True

        large_wave = (
            int(batch_w) > 1
            or int(n_docs) > 1
            or int(cap_full) >= 2048
            or int(prompt_tokens) >= 4096
        )
        gc_watermark = self._b1_gc_watermark_bytes()
        active_bytes = 0
        get_am = getattr(mx, "get_active_memory", None)
        if callable(get_am):
            try:
                active_bytes = int(get_am())
            except Exception:
                active_bytes = 0
        host_gib = float(getattr(self, "_host_ram_gib", 0.0) or 0.0)
        uma_pressure = host_gib > 0.0 and (active_bytes + cache_bytes) > int(host_gib * 0.72 * (1 << 30))
        severe_gc_pressure = cache_bytes > gc_watermark or uma_pressure

        period = int(getattr(self, "_b1_gc_period", 64))
        periodic_due = False
        if not large_wave and not severe_gc_pressure and period > 0:
            skip_cnt = int(getattr(self, "_b1_gc_skip_count", 0)) + 1
            if skip_cnt >= period:
                periodic_due = True
                self._b1_gc_skip_count = 0
            else:
                self._b1_gc_skip_count = skip_cnt

        did_gc = False
        if large_wave or severe_gc_pressure or periodic_due:
            gc.collect()
            self._b1_gc_skip_count = 0
            did_gc = True
            if not clear_mlx_on_small_batch and callable(get_cm):
                try:
                    cache_bytes = int(get_cm())
                except Exception:
                    pass

        did_clear = False
        should_clear_mlx = (
            cache_bytes > metal_watermark
            or uma_pressure
            or int(n_docs) >= 8
            or int(cap_full) >= 2048
            or int(prompt_tokens) >= 4096
            or (did_gc and clear_mlx_on_small_batch)
        )
        if should_clear_mlx and callable(getattr(mx, "clear_cache", None)):
            mx.clear_cache()
            did_clear = True

        return did_gc or did_clear

    def _can_use_prefix_tree(self) -> bool:
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None or int(getattr(ptree, "chunk_tokens", 0)) <= 0:
            return False
        m = getattr(self, "model", None)
        return bool(
            m is not None
            and int(getattr(m, "first_kv_shared", 0)) > 0
            and callable(getattr(m, "extend_prefix_kv", None))
        )

    def _build_pkv_from_match(self, match: PrefixMatch) -> dict[str, Any]:
        """Materialize a shared `pkv` dict from matched `PrefixTree` KV chunks (`0` recompute)."""
        reused = int(match.reused_tokens)
        n_kv_layers = int(self.model.first_kv_shared)
        if len(match.chunks) == 1:
            ch0 = match.chunks[0]
            k_list = [ch0[i][0] for i in range(n_kv_layers)]
            v_list = [ch0[i][1] for i in range(n_kv_layers)]
            return {"l_sys": reused, "k_sys": k_list, "v_sys": v_list}
        k_list = [mx.concatenate([ch[i][0] for ch in match.chunks], axis=0) for i in range(n_kv_layers)]
        v_list = [mx.concatenate([ch[i][1] for ch in match.chunks], axis=0) for i in range(n_kv_layers)]
        mx.eval(*k_list, *v_list)
        return {"l_sys": reused, "k_sys": k_list, "v_sys": v_list}

    def _ram_chain_keys(self, ptree: PrefixTree, tokens: Sequence[int]) -> tuple[str, ...]:
        """Return currently RAM-resident `PrefixTree` chain keys for `tokens` without triggering L2 disk reads."""
        ct = int(ptree.chunk_tokens)
        if ct <= 0 or len(tokens) < ct:
            return ()
        n_chunks = len(tokens) // ct
        nodes = getattr(ptree, "_nodes", None)
        if not isinstance(nodes, dict):
            live = ptree.match(tokens, limit=n_chunks * ct, needs_snapshot=False)
            return live.keys
        lock = getattr(ptree, "_lock", None)
        key = ROOT_KEY
        ram_keys: list[str] = []
        if lock is not None:
            with lock:
                for depth in range(n_chunks):
                    chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                    key = chain_key(key, chunk_tup)
                    node = nodes.get(key)
                    if node is not None and node.tokens == chunk_tup:
                        ram_keys.append(key)
        else:
            for depth in range(n_chunks):
                chunk_tup = tuple(int(t) for t in tokens[depth * ct : (depth + 1) * ct])
                key = chain_key(key, chunk_tup)
                node = nodes.get(key)
                if node is not None and node.tokens == chunk_tup:
                    ram_keys.append(key)
        return tuple(ram_keys)

    def _prune_evicted_ane_entries(self, ptree: PrefixTree) -> list[tuple[int, ...]]:
        """Drop cached ANE workers/rings whose underlying RAM `PrefixTree` chain was evicted (or spilled to SSD)."""
        tracked = getattr(self, "_prefix_ane_tree_keys", None)
        if not tracked:
            return []
        evicted_sys_keys: list[tuple[int, ...]] = []
        if getattr(ptree, "disk_store", None) is not None and isinstance(getattr(ptree, "_nodes", None), dict):
            nodes = ptree._nodes
            lock = getattr(ptree, "_lock", None)
            if lock is not None:
                with lock:
                    for sys_key, expected_keys in list(tracked.items()):
                        if expected_keys and not all(k in nodes for k in expected_keys):
                            evicted_sys_keys.append(sys_key)
            else:
                for sys_key, expected_keys in list(tracked.items()):
                    if expected_keys and not all(k in nodes for k in expected_keys):
                        evicted_sys_keys.append(sys_key)
        else:
            ct = int(ptree.chunk_tokens)
            for sys_key, expected_keys in list(tracked.items()):
                if not expected_keys:
                    continue
                limit = (len(sys_key) // ct) * ct
                live = ptree.match(sys_key, limit=limit, needs_snapshot=False)
                if live.keys[: len(expected_keys)] != expected_keys:
                    evicted_sys_keys.append(sys_key)
        if evicted_sys_keys:
            workers = getattr(self, "_ane_workers", None)
            rings = getattr(self, "_ane_rings", None)
            for sys_key in evicted_sys_keys:
                tracked.pop(sys_key, None)
                if workers is not None:
                    workers.pop(sys_key, None)
                if rings is not None:
                    rings.pop(sys_key, None)
            for cb in getattr(self, "_prefix_eviction_callbacks", ()):
                try:
                    cb(tuple(evicted_sys_keys))
                except Exception:
                    pass
        return evicted_sys_keys

    def _track_ane_prefix_key(self, key: tuple[int, ...]) -> None:
        """Bind an ANE worker/ring entry to its live RAM `PrefixTree` chain keys for eviction invalidation."""
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None or int(ptree.chunk_tokens) <= 0 or len(key) < int(ptree.chunk_tokens):
            return
        if getattr(ptree, "disk_store", None) is not None:
            keys = self._ram_chain_keys(ptree, key)
        else:
            ct = int(ptree.chunk_tokens)
            limit = (len(key) // ct) * ct
            live = ptree.match(key, limit=limit, needs_snapshot=False)
            keys = live.keys
        if keys:
            if not hasattr(self, "_prefix_ane_tree_keys"):
                self._prefix_ane_tree_keys = {}
            self._prefix_ane_tree_keys[key] = keys

    def _resolve_prefix_kv(
        self,
        sys_ids: Sequence[int],
        *,
        sightings: int = 1,
        profile: str = "auto",
    ) -> dict[str, Any]:
        """Call `get_prefix_kv`, preserving compatibility with 1-arg test monkeypatches."""
        if sightings == 1 and profile == "auto":
            return self.get_prefix_kv(sys_ids)
        try:
            return self.get_prefix_kv(sys_ids, sightings=sightings, profile=profile)
        except TypeError:
            return self.get_prefix_kv(sys_ids)

    def get_prefix_kv(
        self,
        sys_ids: Sequence[int],
        *,
        sightings: int = 1,
        profile: str = "auto",
    ) -> dict[str, Any]:
        """Resolve `pkv` via `fast_shared.PrefixTree` (LCP radix reuse, 2-hit admission, byte budget)."""
        ids_list = [int(x) for x in sys_ids]
        l_sys = len(ids_list)
        if l_sys == 0:
            self._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
            return self.model.prefill_prefix([])
        if not self._can_use_prefix_tree():
            if l_sys >= 512:
                self._b1_slot_cache_buf = None
            self._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": l_sys}
            return self.model.prefill_prefix(tuple(ids_list))

        ptree = self.prefix_tree
        assert ptree is not None
        ct = int(ptree.chunk_tokens)
        if l_sys < ct:
            if l_sys >= 512:
                self._b1_slot_cache_buf = None
            self._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": l_sys}
            return self.model.prefill_prefix(tuple(ids_list))

        n_full_chunks = l_sys // ct
        limit = n_full_chunks * ct
        match = ptree.match(ids_list, limit=limit, needs_snapshot=False)
        n_kv_layers = int(self.model.first_kv_shared)
        evicted_before = int(ptree.evicted_nodes)

        def _make_publish_cb(start_parent: str | None) -> Callable[[int, int, list[mx.array], list[mx.array]], None]:
            state: dict[str, Any] = {"parent": start_parent, "stopped": False}

            def _on_chunk(s0: int, s1: int, k_sys_l: list[mx.array], v_sys_l: list[mx.array]) -> None:
                if state["stopped"] or (s1 - s0) != ct or (s0 % ct) != 0:
                    return
                depth = s1 // ct
                chunk_layers: list[tuple[mx.array, mx.array]] = []
                eval_bufs: list[mx.array] = []
                for i in range(n_kv_layers):
                    kc = mx.contiguous(k_sys_l[i][s0:s1])
                    vc = mx.contiguous(v_sys_l[i][s0:s1])
                    chunk_layers.append((kc, vc))
                    eval_bufs.extend((kc, vc))
                if eval_bufs:
                    mx.eval(*eval_bufs)  # guard: allow-eval (detach PrefixTree chunk from full prefix buffer)
                new_key = ptree.insert(
                    parent=state["parent"],
                    tokens=ids_list[s0:s1],
                    depth=depth,
                    chunk=tuple(chunk_layers),
                )
                if new_key is None:
                    state["stopped"] = True
                else:
                    state["parent"] = new_key

            return _on_chunk

        if not match.is_empty:
            ptree.record(match, restored=True, count_for_circuit_breaker=True)
            reused = int(match.reused_tokens)
            parent_pkv = self._build_pkv_from_match(match)
            if reused == l_sys:
                self._last_prefix_stats = {"hit": True, "reused_tokens": reused, "l_sys": l_sys}
                return parent_pkv
            depth = len(match.keys)
            publish_cb = (
                _make_publish_cb(match.keys[-1])
                if (n_full_chunks > depth and ptree.should_write_snapshots(profile))
                else None
            )
            if (l_sys - reused) >= 512:
                self._b1_slot_cache_buf = None
            pkv = self.model.extend_prefix_kv(
                ids_list,
                parent_pkv=parent_pkv,
                chunk_sz=ct,
                on_chunk=publish_cb,
            )
            if int(ptree.evicted_nodes) > evicted_before:
                self._prune_evicted_ane_entries(ptree)
            self._last_prefix_stats = {"hit": True, "reused_tokens": reused, "l_sys": l_sys}
            return pkv

        pds = getattr(ptree, "disk_store", None)
        if pds is not None and pds.is_pinned(chain_key(ROOT_KEY, ids_list[:ct])):
            should_write = bool(
                ptree.admit_prefix(ids_list, profile=profile, sightings=sightings, admission_min_hits=1)
            )
        else:
            should_write = bool(ptree.admit_prefix(ids_list, profile=profile, sightings=sightings))
        ptree.record(
            match,
            restored=False,
            count_for_circuit_breaker=(
                should_write or ptree.circuit_breaker_open or ptree.admission_min_hits <= 1
            ),
        )
        publish_cb = _make_publish_cb(None) if should_write else None
        if l_sys >= 512:
            self._b1_slot_cache_buf = None
        pkv = self.model.extend_prefix_kv(
            ids_list,
            parent_pkv=None,
            chunk_sz=ct,
            on_chunk=publish_cb,
        )
        if int(ptree.evicted_nodes) > evicted_before:
            self._prune_evicted_ane_entries(ptree)
        self._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": l_sys}
        return pkv

    def _get_ane_worker(self, sys_ids: Sequence[int], pkv: dict[str, Any]) -> AnePrefixWorker:
        runner, w_emb, w_pli14 = self._ensure_ane_ready()
        key = tuple(int(x) for x in sys_ids)
        worker = self._ane_workers.get(key)
        if worker is not None:
            if isinstance(self._ane_workers, OrderedDict):
                self._ane_workers.move_to_end(key)
            return worker
        worker = AnePrefixWorker(self.model, runner, pkv, w_emb, w_pli14)
        self._ane_workers[key] = worker
        self._track_ane_prefix_key(key)
        cap = max(1, int(getattr(self, "max_prefix_cache", 2)))
        while len(self._ane_workers) > cap:
            old_k = next(iter(self._ane_workers))
            self._ane_workers.pop(old_k, None)
            if old_k not in getattr(self, "_ane_rings", ()):
                getattr(self, "_prefix_ane_tree_keys", {}).pop(old_k, None)
        return worker

    @property
    def ane_ring_bundle(self) -> Path | None:
        """Bundle the hybrid prefill ring runs on; None until a ring engaged, and when it fell back to GPU only."""
        return getattr(self, "_ane_ring_bundle", None)

    def _effective_ane_ring_variant(self) -> str:
        """Return concrete `'fp16'` or `'w8'` ring variant, resolving `'auto'` dynamically if needed."""
        variant = getattr(self, "ane_ring_variant", "fp16")
        if variant != "auto":
            return variant
        paths = getattr(self, "paths", None)
        local_only = bool(getattr(self, "_local_files_only", True))
        exit_layer = getattr(self.model, "first_kv_shared", 15) - 1
        resolved, policy = _select_auto_ane_ring_variant(
            paths,
            model_dir=getattr(self.model, "model_dir", None),
            local_files_only=local_only,
            exit_layer=exit_layer,
            hw=getattr(self, "_host_hw", None),
            fallback_ram_gib=float(getattr(self, "_host_ram_gib", 0.0)),
        )
        self._ane_ring_variant_requested = "auto"
        self.ane_ring_variant = resolved
        if policy is not None:
            self.silicon_policy = policy
        return resolved

    def _engine_apple10_nax(self) -> bool | None:
        pol = getattr(self, "silicon_policy", None)
        hw = getattr(self, "_host_hw", None)
        has_chip_hw = isinstance(hw, dict) and any(
            k in hw for k in ("supports_apple10", "gpu_family", "brand", "mlx_architecture")
        )
        if pol is not None and has_chip_hw:
            return bool(pol.host.apple10_nax)
        if has_chip_hw:
            try:
                from fast_shared.hw_check import supports_apple10_nax

                probe_dict = dict(hw)  # type: ignore[arg-type]
                probe_dict.setdefault("system", "Darwin")
                probe_dict.setdefault("machine", "arm64")
                return bool(supports_apple10_nax(probe_dict))
            except Exception:
                pass
        return None

    def _has_mtp_drafter_candidate(self) -> bool:
        return getattr(self, "mtp_drafter", None) is not None or (
            bool(getattr(self, "_mtp_drafter_auto", False))
            and not bool(getattr(self, "_mtp_drafter_auto_attempted", False))
        )

    def _maybe_ensure_mtp_drafter(
        self,
        *,
        use_ane: bool,
        batch_w: int,
        temperature: float,
        speculative: bool | None = None,
        has_grammar: bool = False,
    ) -> Gemma4MtpDrafter | None:
        """Return active MTP drafter for this wave, lazy-loading once under `mtp_drafter='auto'`."""
        apple10_nax = self._engine_apple10_nax()
        existing = getattr(self, "mtp_drafter", None)
        if existing is not None:
            return (
                existing
                if should_use_mtp_drafter(
                    existing,
                    use_ane,
                    batch_w,
                    temperature,
                    speculative=speculative,
                    apple10_nax=apple10_nax,
                    has_grammar=has_grammar,
                )
                else None
            )
        if not getattr(self, "_mtp_drafter_auto", False) or getattr(self, "_mtp_drafter_auto_attempted", False):
            return None
        if not should_use_mtp_drafter(
            True,
            use_ane,
            batch_w,
            temperature,
            speculative=speculative,
            apple10_nax=apple10_nax,
            has_grammar=has_grammar,
        ):
            return None

        self._mtp_drafter_auto_attempted = True
        if (
            int(getattr(self.model, "hidden_size", 1536)) != 1536
            or int(getattr(self.model, "n_kv_heads", 1)) != 1
        ):
            return None
        try:
            drafter_dir = resolve_mtp_drafter_dir(select_mtp_drafter_repo(self.model), local_files_only=True)
        except Exception:
            return None
        if drafter_dir is None:
            return None
        try:
            self.mtp_drafter = Gemma4MtpDrafter(
                self.model,
                drafter_dir,
                top_k=int(getattr(self, "_mtp_top_k", DEFAULT_MTP_TOP_K)),
                local_files_only=True,
            )
        except Exception:
            self.mtp_drafter = None
            return None
        return self.mtp_drafter

    def _resolve_ane_ring_runner(self, *, require: bool) -> AnePrefixRunner | None:
        """Runner for the `ane_ring_variant` bundle, or None when that bundle is missing or not fully on the ANE."""
        auto_mode = (
            getattr(self, "_ane_ring_variant_requested", None) == "auto"
            or getattr(self, "ane_ring_variant", "fp16") == "auto"
        )
        variant = self._effective_ane_ring_variant()
        if not getattr(self, "_ane_ring_checked", False):
            paths = getattr(self, "paths", None)
            local_only = bool(getattr(self, "_local_files_only", True))
            exit_layer = getattr(self.model, "first_kv_shared", 15) - 1
            cand = _resolve_ane_bundle_safe(
                paths,
                variant,
                model_dir=self.model.model_dir,
                local_files_only=local_only,
                exit_layer=exit_layer,
            )
            resident_cand = (
                cand if (paths is not None and is_ane_resident_bundle(paths.lib_ane_prefix, cand)) else None
            )
            if resident_cand is None and auto_mode and variant == "w8":
                fp16_cand = _resolve_ane_bundle_safe(
                    paths,
                    "fp16",
                    model_dir=self.model.model_dir,
                    local_files_only=local_only,
                    exit_layer=exit_layer,
                )
                resident_cand = (
                    fp16_cand
                    if (paths is not None and is_ane_resident_bundle(paths.lib_ane_prefix, fp16_cand))
                    else None
                )
                if resident_cand is not None:
                    variant = "fp16"
                    self.ane_ring_variant = "fp16"
            self._ane_ring_bundle = resident_cand
            self._ane_ring_checked = True
        if self._ane_ring_bundle is None:
            if require:
                raise RuntimeError(
                    f"No valid {variant} ANE ring bundle (`0` CPU runtime ops) available for {self.model.model_dir}."
                )
            return None
        if variant == "w8" and not is_w8_bundle_calibrated(self._ane_ring_bundle):
            warnings.warn(
                f"ANE ring bundle {self._ane_ring_bundle.name} is Linear-W8 without a domain-corpus/QAT "
                "calibration manifest; use ane_ring_variant='fp16' or rebuild with `--awq-mse --calib-file ...` "
                "to avoid repeat-loop regressions.",
                UserWarning,
                stacklevel=2,
            )
        if getattr(self, "_ane_ring_runner", None) is None:
            self._ane_ring_runner = AnePrefixRunner(
                self.paths.lib_ane_prefix, self._ane_ring_bundle, pipe_depth=4, out_ring_slots=96
            )
        return self._ane_ring_runner

    def _maybe_get_ane_ring(
        self,
        sys_ids: Sequence[int],
        pkv: dict[str, Any],
        suf_ids_list: Sequence[Sequence[int]],
        *,
        use_ane_ring: bool | str,
        kv_i8: bool,
        ane_cohort_size: int = 16,
        mode: str = "auto",
    ) -> AsyncHybridPrefillRing | None:
        want_ane, require_ane = _parse_use_ane_ring(use_ane_ring)
        if not want_ane:
            return None
        if not require_ane:
            if str(mode).strip().lower() == "gpu":
                return None
            if _resolve_apple10_nax(self._engine_apple10_nax()):
                return None
            if getattr(self, "_is_low_ram", False) and not getattr(self, "_allow_ane_on_low_ram", False):
                return None
        if not kv_i8:
            if require_ane:
                raise ValueError("use_ane_ring=True requires kv_i8=True.")
            return None
        l_sys = int(pkv["l_sys"])
        if l_sys > ANE_P_FULL - ANE_CHUNK_S:
            if require_ane:
                raise ValueError(
                    f"Prefix length l_sys={l_sys} exceeds ANE Full geometry (max {ANE_P_FULL - ANE_CHUNK_S} for P_FULL={ANE_P_FULL})."
                )
            return None
        min_auto_batch = max(16, int(ane_cohort_size))
        max_suf = max((len(s) for s in suf_ids_list), default=0)
        if not require_ane and (len(suf_ids_list) < min_auto_batch or max_suf < 64):
            return None

        runner = self._resolve_ane_ring_runner(require=require_ane)
        if runner is None:
            return None
        if getattr(self, "_w_emb", None) is None or getattr(self, "_w_pli14", None) is None:
            self._w_emb, self._w_pli14 = self.model.build_cpu_ane_embed_tables()
        if not hasattr(self, "_ane_rings"):
            self._ane_rings = OrderedDict()
        key = tuple(int(x) for x in sys_ids)
        ring = self._ane_rings.get(key)
        if ring is not None:
            if isinstance(self._ane_rings, OrderedDict):
                self._ane_rings.move_to_end(key)
            return ring
        ring = AsyncHybridPrefillRing(self.model, runner, pkv, self._w_emb, self._w_pli14)
        self._ane_rings[key] = ring
        self._track_ane_prefix_key(key)
        cap = max(1, int(getattr(self, "max_prefix_cache", 2)))
        while len(self._ane_rings) > cap:
            old_k = next(iter(self._ane_rings))
            self._ane_rings.pop(old_k, None)
            if old_k not in getattr(self, "_ane_workers", ()):
                getattr(self, "_prefix_ane_tree_keys", {}).pop(old_k, None)
        return ring

    def encode_prompts(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
    ) -> list[list[int]]:
        raw_texts: list[str] = []
        for item in prompts:
            if isinstance(item, str):
                if use_chat_template:
                    content = f"{system_prompt}\n\n{item}" if system_prompt else item
                    raw_texts.append(
                        self.tokenizer.format_chat(
                            [{"role": "user", "content": content}],
                            add_generation_prompt=True,
                            enable_thinking=enable_thinking,
                        )
                    )
                else:
                    raw_texts.append(f"{system_prompt}\n\n{item}" if system_prompt else item)
            else:
                msgs = list(item)
                if system_prompt and msgs and msgs[0].get("role") not in ("system", "developer"):
                    msgs = [{"role": "system", "content": system_prompt}] + msgs
                raw_texts.append(
                    self.tokenizer.format_chat(
                        msgs,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )
        return self.tokenizer.encode_batch(raw_texts, add_special_tokens=False)

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        full_head = getattr(self.model, "_full_lm_head", self.model.embed_tokens)
        v_full = int(full_head.weight.shape[0])
        prompt_list = list(prompts)
        if not prompt_list:
            return np.empty((0, v_full), dtype=np.float32)

        eff_bs = max(1, int(batch_size))
        prompt_ids_list = self.encode_prompts(
            prompt_list,
            system_prompt=system_prompt,
            use_chat_template=True,
            enable_thinking=False,
        )
        fallback_tok = int(getattr(self.tokenizer, "bos_token_id", None) or 2)
        prompt_ids_list = [ids if ids else [fallback_tok] for ids in prompt_ids_list]

        out_rows: list[np.ndarray] = []

        def _run_waves() -> None:
            pkv = self.model.prefill_prefix([])
            win = max(1, int(getattr(self.model, "window_size", 512)))
            swa_cap = 1 << max(9, (win - 1).bit_length())
            has_remapper = getattr(self.model, "remapper", None) is not None
            n_total = len(prompt_ids_list)
            for start in range(0, n_total, eff_bs):
                wave_ids = prompt_ids_list[start : start + eff_bs]
                b_sz = len(wave_ids)
                doc_cap = max(64, max(len(x) for x in wave_ids) + 16)
                cache = self.model.make_batch_cache(
                    pkv,
                    b_sz,
                    doc_cap_full=doc_cap,
                    swa_ring_cap=swa_cap,
                )
                lg, _ = self.model.prefill_suffix_batch(
                    wave_ids,
                    cache,
                    apply_softcap=True,
                )
                if has_remapper:
                    x_in = cache["_last_x_in"]
                    for b in range(b_sz):
                        row = np.asarray(
                            self.model.compute_full_vocab_logits_1d(
                                x_in[b, 0],
                                apply_softcap=True,
                            ),
                            dtype=np.float32,
                        ).reshape(-1)
                        out_rows.append(row[:v_full])
                else:
                    lg_2d = lg[:, 0, :] if getattr(lg, "ndim", len(lg.shape)) == 3 else lg
                    lg_f32 = lg_2d.astype(mx.float32)
                    mx.eval(lg_f32)  # guard: allow-eval
                    wave_np = np.asarray(lg_f32, dtype=np.float32)  # guard: allow-sync
                    for b in range(b_sz):
                        out_rows.append(wave_np[b, :v_full])
                del cache
                if n_total > eff_bs and callable(getattr(mx, "clear_cache", None)):
                    mx.clear_cache()

        lock = getattr(self, "_gpu_lock", None)
        if lock is not None:
            with lock:
                _run_waves()
        else:
            _run_waves()

        return np.ascontiguousarray(np.stack(out_rows, axis=0), dtype=np.float32)

    def _ensure_vision_model(self) -> Any:
        if self._vision_model is None:
            with self._vision_init_lock:
                if self._vision_model is None:
                    from fast_shared.gemma4_vision import FastGemma4VisionModel

                    self._vision_model = FastGemma4VisionModel.from_pretrained(self.model.model_dir, dtype=mx.bfloat16)
        return self._vision_model

    def _expand_multimodal_prompt_ids(
        self,
        prompt: PromptInput,
        vis_token_counts: Sequence[int],
        *,
        system_prompt: str | None,
        use_chat_template: bool,
        enable_thinking: bool,
        boi_token_id: int,
        image_token_id: int,
        eoi_token_id: int,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Format Gemma-4 prompt and expand `<|image|>` / image parts into `boi + img*n + eoi`."""
        placeholder = "\x00__FAST_GEMMA4_IMG__\x00"
        has_explicit = False
        if isinstance(prompt, str):
            san = prompt.replace("<|image><|image|><image|>", "<|image|>")
            if "<|image|>" in san:
                has_explicit = True
                san_prompt: PromptInput = san.replace("<|image|>", placeholder)
            else:
                san_prompt = prompt
            if use_chat_template:
                content = f"{system_prompt}\n\n{san_prompt}" if system_prompt else san_prompt
                rendered = self.tokenizer.format_chat(
                    [{"role": "user", "content": content}],
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            else:
                rendered = f"{system_prompt}\n\n{san_prompt}" if system_prompt else str(san_prompt)
        else:
            msgs_out: list[dict[str, Any]] = []
            for m in prompt:
                md = dict(m)
                raw_c = md.get("content", "")
                if isinstance(raw_c, list):
                    parts_out: list[dict[str, Any]] = []
                    for part in raw_c:
                        if isinstance(part, dict) and part.get("type") == "image":
                            has_explicit = True
                            parts_out.append({"type": "text", "text": placeholder})
                        elif isinstance(part, dict):
                            txt = str(part.get("text", ""))
                            if "<|image|>" in txt:
                                has_explicit = True
                                txt = txt.replace("<|image><|image|><image|>", placeholder).replace("<|image|>", placeholder)
                            parts_out.append({"type": "text", "text": txt})
                    md["content"] = parts_out
                else:
                    s_c = str(raw_c).replace("<|image><|image|><image|>", "<|image|>")
                    if "<|image|>" in s_c:
                        has_explicit = True
                        md["content"] = s_c.replace("<|image|>", placeholder)
                msgs_out.append(md)
            if system_prompt and msgs_out and msgs_out[0].get("role") not in ("system", "developer"):
                msgs_out = [{"role": "system", "content": system_prompt}] + msgs_out
            rendered = self.tokenizer.format_chat(
                msgs_out,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )

        expanded_ids: list[int] = []
        vis_spans: list[tuple[int, int]] = []
        img_cursor = 0

        if has_explicit:
            for seg_idx, seg in enumerate(rendered.split(placeholder)):
                if seg_idx > 0 and img_cursor < len(vis_token_counts):
                    n_vis_i = int(vis_token_counts[img_cursor])
                    expanded_ids.append(int(boi_token_id))
                    s0 = len(expanded_ids)
                    expanded_ids.extend([int(image_token_id)] * n_vis_i)
                    vis_spans.append((s0, s0 + n_vis_i))
                    expanded_ids.append(int(eoi_token_id))
                    img_cursor += 1
                if seg:
                    expanded_ids.extend(self.tokenizer.encode(seg, add_special_tokens=False))
        else:
            base_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            user_hdr_ids = self.tokenizer.encode("<|turn>user\n", add_special_tokens=False)
            insert_at = 1 if (base_ids and base_ids[0] == int(self.tokenizer.bos_token_id)) else 0
            hdr_len = len(user_hdr_ids)
            if hdr_len > 0:
                for idx in range(len(base_ids) - hdr_len, -1, -1):
                    if base_ids[idx : idx + hdr_len] == user_hdr_ids:
                        insert_at = idx + hdr_len
                        break
            expanded_ids.extend(base_ids[:insert_at])
            for n_vis_raw in vis_token_counts:
                n_vis_i = int(n_vis_raw)
                expanded_ids.append(int(boi_token_id))
                s0 = len(expanded_ids)
                expanded_ids.extend([int(image_token_id)] * n_vis_i)
                vis_spans.append((s0, s0 + n_vis_i))
                expanded_ids.append(int(eoi_token_id))
                img_cursor += 1
            expanded_ids.extend(base_ids[insert_at:])

        if img_cursor != len(vis_token_counts):
            raise ValueError(
                f"Expected {len(vis_token_counts)} `<|image|>` marker(s) in prompt, expanded {img_cursor}"
            )
        return expanded_ids, vis_spans

    def _prepare_multimodal_prefill(
        self,
        prompt: PromptInput,
        images: Sequence[Any],
        *,
        system_prompt: str | None,
        use_chat_template: bool,
        enable_thinking: bool,
        max_soft_tokens: int | None,
    ) -> tuple[list[int], mx.array, float, int]:
        from fast_shared.gemma4_vision import preprocess_gemma4_image

        vis = self._ensure_vision_model()
        eff_soft = int(max_soft_tokens) if max_soft_tokens is not None else int(vis.cfg.default_output_length)
        vinputs = [
            preprocess_gemma4_image(
                im,
                patch_size=int(vis.cfg.patch_size),
                pooling_kernel_size=int(vis.cfg.pooling_kernel_size),
                max_soft_tokens=eff_soft,
            )
            for im in images
        ]
        tv0 = time.perf_counter()
        vis_feats = vis.encode_images(vinputs, batch_size=8)
        vision_sec = time.perf_counter() - tv0

        boi_id = int(getattr(vis.cfg, "boi_token_id", getattr(self.model, "boi_token_id", 255999)))
        img_id = int(getattr(vis.cfg, "image_token_id", getattr(self.model, "image_token_id", 258880)))
        eoi_id = int(getattr(vis.cfg, "eoi_token_id", getattr(self.model, "eoi_token_id", 258882)))

        vis_counts = [int(vi.num_soft_tokens) for vi in vinputs]
        expanded_ids, vis_spans = self._expand_multimodal_prompt_ids(
            prompt,
            vis_counts,
            system_prompt=system_prompt,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            boi_token_id=boi_id,
            image_token_id=img_id,
            eoi_token_id=eoi_id,
        )

        text_ids = [0 if int(t) == img_id else int(t) for t in expanded_ids]
        base_emb = self.model.embed_tokens(mx.array([text_ids], dtype=mx.int32)) * self.model.embed_scale
        parts: list[mx.array] = []
        tok_cursor = 0
        for img_idx, (s0, s1) in enumerate(vis_spans):
            if s0 > tok_cursor:
                parts.append(base_emb[:, tok_cursor:s0, :])
            slen = s1 - s0
            vf = vis_feats[img_idx][:slen]
            parts.append(vf[None, :, :].astype(base_emb.dtype))
            tok_cursor = s1
        if tok_cursor < len(expanded_ids):
            parts.append(base_emb[:, tok_cursor:, :])
        inputs_embeds = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        return expanded_ids, inputs_embeds, vision_sec, sum(vis_counts)

    def _generate_multimodal(
        self,
        prompt: PromptInput,
        images: Sequence[Any],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        max_soft_tokens: int | None = None,
    ) -> GenerationItem:
        eff_thinking = bool(enable_thinking)
        if not eff_thinking and json_schema is None:
            if reasoning_effort is not None and str(reasoning_effort).strip().lower() not in ("", "none", "skip", "off", "0"):
                eff_thinking = True
            elif reasoning_budget is not None and int(reasoning_budget) > 0:
                eff_thinking = True

        with self._gpu_lock:
            self._b1_slot_cache_buf = None
            t_all0 = time.perf_counter()
            prompt_ids, inputs_embeds, vision_sec, vis_toks = self._prepare_multimodal_prefill(
                prompt,
                images,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                enable_thinking=eff_thinking,
                max_soft_tokens=max_soft_tokens,
            )
            grammar = (
                self.get_grammar(
                    json_schema,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                    canon_bpe_tier_a=canon_bpe_tier_a,
                )
                if json_schema is not None
                else None
            )
            upfront_ff = list(grammar.upfront_ff) if grammar is not None else []
            if upfront_ff:
                up_emb = self.model.embed_tokens(mx.array([upfront_ff], dtype=mx.int32)) * self.model.embed_scale
                prefill_ids = prompt_ids + upfront_ff
                prefill_embeds = mx.concatenate([inputs_embeds, up_emb.astype(inputs_embeds.dtype)], axis=1)
            else:
                prefill_ids = prompt_ids
                prefill_embeds = inputs_embeds

            min_swa = _next_pow2(max(512, int(getattr(self.model, "window_size", 512))))
            cap_full = max(len(prefill_ids) + int(max_tokens) + 64, 128)
            swa_cap = max(min_swa, 512 if cap_full <= int(getattr(self.model, "window_size", 512)) else 1024)
            pkv = self.model.prefill_prefix([])
            cache = self.model.make_batch_cache(pkv, batch_size=1, doc_cap_full=cap_full, swa_ring_cap=swa_cap)
            try:
                tp0 = time.perf_counter()
                lg0, ob0 = self.model.prefill_multimodal_b1(
                    prefill_ids,
                    prefill_embeds,
                    cache,
                    apply_softcap=True,
                )
                prefill_sec = time.perf_counter() - tp0
                mtp_drafter = self._maybe_ensure_mtp_drafter(
                    use_ane=False,
                    batch_w=1,
                    temperature=float(temperature),
                    speculative=speculative,
                    has_grammar=(grammar is not None),
                )
                decode_fn = self._loop_decode_fn() if grammar is None else None
                # Never abort schema-constrained JSON mid-object; valid long lists repeat keys legitimately.
                guarded_model = self.model if grammar is not None else _MultimodalLoopGuardModel(self.model, decode_fn=decode_fn)
                t_dec_guard0 = time.perf_counter()
                try:
                    if mtp_drafter is not None and cache.get("_last_x_in") is not None:
                        dec_res = run_decode_mtp(
                            guarded_model,
                            mtp_drafter,
                            self.tokenizer.stop_token_ids,
                            grammar,
                            lg0,
                            ob0,
                            cache,
                            1,
                            max_tokens=int(max_tokens),
                            draft_k=getattr(self, "mtp_draft_k", None),
                            enable_ff_jump=True,
                            doc_prompts=[prefill_ids],
                            doc_indices=[0],
                            apple10_nax=self._engine_apple10_nax(),
                            decode_fn=self._loop_decode_fn(),
                        )
                    else:
                        dec_res = run_decode_batch(
                            guarded_model,
                            self.tokenizer.stop_token_ids,
                            grammar,
                            lg0,
                            ob0,
                            cache,
                            1,
                            max_tokens=int(max_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            seed=int(seed),
                            compact=False,
                            tail_handoff_b=0,
                            enable_ff_jump=True,
                            decode_fn=self._loop_decode_fn(),
                        )
                except _MultimodalLoopAbort as abort:
                    used_mtp = bool(mtp_drafter is not None and cache.get("_last_x_in") is not None)
                    dec_res = {
                        "decode_sec": time.perf_counter() - t_dec_guard0,
                        "gen_toks": [list(abort.committed_tokens)],
                        "used_speculative": used_mtp,
                        "speculative_backend": ("mtp" if used_mtp else None),
                        "loop_aborted": True,
                        "loop_period": abort.period,
                        "loop_repeats": abort.repeats,
                    }
            finally:
                del cache
                gc.collect()
                if callable(getattr(mx, "clear_cache", None)):
                    mx.clear_cache()

            g_toks = list(dec_res["gen_toks"][0])
            full_out_ids = upfront_ff + g_toks
            txt, reasoning_text, _ = _decode_answer_and_reasoning(self.tokenizer, full_out_ids)
            parsed = None
            is_json = False
            is_schema = grammar is None
            try:
                parsed = json.loads(txt)
                is_json = True
            except Exception:
                pass
            if grammar is not None:
                is_schema = bool(grammar.validate_token_sequence(full_out_ids))
            finish_reason = (
                "length"
                if (bool(dec_res.get("loop_aborted")) or len(g_toks) >= int(max_tokens))
                and not (grammar is not None and is_schema)
                else "stop"
            )
            elapsed = time.perf_counter() - t_all0
            dec_sec = float(dec_res.get("decode_sec", 0.0))
            self.last_multimodal_stats = {
                "images": len(images),
                "vision_tokens": vis_toks,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(full_out_ids),
                "vision_sec": vision_sec,
                "prefill_sec": prefill_sec,
                "decode_sec": dec_sec,
                "elapsed_sec": elapsed,
                "decode_tok_s": len(g_toks) / max(dec_sec, 1e-9),
                "used_speculative": bool(dec_res.get("used_speculative", False)),
                "speculative_backend": dec_res.get("speculative_backend"),
                "mtp_accept_rate": float(dec_res.get("mtp_accept_rate", 0.0) or 0.0),
                "loop_aborted": bool(dec_res.get("loop_aborted", False)),
                "peak_gb": mx.get_peak_memory() / (1024**3),
            }
            if dec_res.get("loop_aborted"):
                self.last_multimodal_stats["loop_period"] = int(dec_res.get("loop_period", 0))
                self.last_multimodal_stats["loop_repeats"] = int(dec_res.get("loop_repeats", 0))
            return GenerationItem(
                text=txt,
                parsed=parsed,
                token_ids=full_out_ids,
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(full_out_ids),
                valid_json=is_json,
                valid_schema=is_schema,
                finish_reason=finish_reason,
                telemetry=None,
                reasoning=reasoning_text,
            )

    def generate_multimodal_batch(
        self,
        prompts: Sequence[PromptInput],
        images_list: Sequence[Sequence[Any] | Any | None],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        batch_size: int | None = None,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        max_soft_tokens: int | None = None,
        kv_i8: bool | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
    ) -> GenerationBatchResult:
        """Execute batched continuous multimodal rolling (`n >= 2`) or `B=1` MTP (`n == 1` / `batch_size == 1`)."""
        if len(images_list) != len(prompts):
            raise ValueError(f"Mismatched images_list={len(images_list)} vs prompts={len(prompts)}")
        if per_doc_grammars is not None and len(per_doc_grammars) != len(prompts):
            raise ValueError(f"Mismatched per_doc_grammars={len(per_doc_grammars)} vs prompts={len(prompts)}")

        n_docs = len(prompts)
        if n_docs == 0:
            return GenerationBatchResult(items=[], stats={"docs": 0, "docs_per_sec": 0.0, "decode_tok_s": 0.0})

        norm_imgs: list[list[Any]] = []
        for entry in images_list:
            if entry is None:
                norm_imgs.append([])
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                norm_imgs.append(list(entry))
            else:
                norm_imgs.append([entry])

        eff_thinking = bool(enable_thinking)
        if not eff_thinking and json_schema is None and per_doc_grammars is None:
            if reasoning_effort is not None and str(reasoning_effort).strip().lower() not in ("", "none", "skip", "off", "0"):
                eff_thinking = True
            elif reasoning_budget is not None and int(reasoning_budget) > 0:
                eff_thinking = True

        # Fall back to single-item path for n=1, explicit batch_size=1, sampling, or mixed empty-image batches.
        if (
            n_docs == 1
            or (batch_size is not None and int(batch_size) <= 1)
            or float(temperature) > 0.0
            or any(not ims for ims in norm_imgs)
        ):
            t_all0 = time.perf_counter()
            items: list[GenerationItem] = []
            tot_pre = 0.0
            tot_dec = 0.0
            tot_vis = 0.0
            tot_prompt = 0
            tot_comp = 0
            valid_json_cnt = 0
            valid_schema_cnt = 0
            for idx in range(n_docs):
                doc_schema = per_doc_grammars[idx] if (per_doc_grammars is not None and isinstance(per_doc_grammars[idx], (str, dict))) else json_schema
                if norm_imgs[idx]:
                    it = self._generate_multimodal(
                        prompts[idx],
                        norm_imgs[idx],
                        system_prompt=system_prompt,
                        json_schema=doc_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed + idx,
                        speculative=speculative,
                        use_chat_template=use_chat_template,
                        enable_thinking=eff_thinking,
                        reasoning_effort=reasoning_effort,
                        reasoning_budget=reasoning_budget,
                        whitespace_flexible=whitespace_flexible,
                        max_whitespace_run=max_whitespace_run,
                        canon_bpe_tier_a=canon_bpe_tier_a,
                        max_soft_tokens=max_soft_tokens,
                    )
                    st = self.last_multimodal_stats
                    tot_vis += float(st.get("vision_sec", 0.0))
                    tot_pre += float(st.get("prefill_sec", 0.0))
                    tot_dec += float(st.get("decode_sec", 0.0))
                else:
                    it = self.generate(
                        prompts[idx],
                        system_prompt=system_prompt,
                        json_schema=doc_schema,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed + idx,
                        speculative=speculative,
                        use_chat_template=use_chat_template,
                        enable_thinking=eff_thinking,
                        reasoning_effort=reasoning_effort,
                        reasoning_budget=reasoning_budget,
                        whitespace_flexible=whitespace_flexible,
                        max_whitespace_run=max_whitespace_run,
                        canon_bpe_tier_a=canon_bpe_tier_a,
                    )
                items.append(it)
                tot_prompt += int(it.prompt_tokens)
                tot_comp += int(it.completion_tokens)
                if it.valid_json:
                    valid_json_cnt += 1
                if it.valid_schema:
                    valid_schema_cnt += 1
            elapsed = time.perf_counter() - t_all0
            return GenerationBatchResult(
                items=items,
                stats={
                    "mode_requested": "gpu",
                    "mode_used": "gpu",
                    "multimodal_rolling": False,
                    "rolling": False,
                    "docs": n_docs,
                    "vision_sec": tot_vis,
                    "prefill_sec": tot_pre,
                    "decode_sec": tot_dec,
                    "elapsed_sec": elapsed,
                    "decode_tok_s": tot_comp / max(tot_dec, 1e-9),
                    "docs_per_sec": n_docs / max(elapsed, 1e-9),
                    "prompt_tokens": tot_prompt,
                    "completion_tokens": tot_comp,
                    "valid_json_count": valid_json_cnt,
                    "valid_schema_count": valid_schema_cnt,
                },
            )

        from fast_shared.gemma4_vision import preprocess_gemma4_image

        with self._gpu_lock:
            self._b1_slot_cache_buf = None
            t_all0 = time.perf_counter()
            vis = self._ensure_vision_model()
            boi_id = int(getattr(vis.cfg, "boi_token_id", getattr(self.model, "boi_token_id", 255999)))
            img_id = int(getattr(vis.cfg, "image_token_id", getattr(self.model, "image_token_id", 258880)))
            eoi_id = int(getattr(vis.cfg, "eoi_token_id", getattr(self.model, "eoi_token_id", 258882)))
            eff_soft = int(max_soft_tokens) if max_soft_tokens is not None else int(vis.cfg.default_output_length)
            patch_sz = int(getattr(vis.cfg, "patch_size", 16))
            pool_k = int(getattr(vis.cfg, "pooling_kernel_size", 3))

            default_cap = 8 if getattr(self, "_is_low_ram", False) else 16
            eff_b_slots = min(
                n_docs,
                max(1, int(batch_size)) if batch_size is not None else default_cap,
                int(getattr(self, "default_max_b_slots", 256)),
            )

            tv0 = time.perf_counter()
            flat_vinputs: list[Any] = []
            doc_img_slices: list[tuple[int, int]] = []
            doc_vis_counts: list[list[int]] = []
            for ims in norm_imgs:
                s0 = len(flat_vinputs)
                cnts: list[int] = []
                for im in ims:
                    vi = preprocess_gemma4_image(
                        im,
                        patch_size=patch_sz,
                        pooling_kernel_size=pool_k,
                        max_soft_tokens=eff_soft,
                    )
                    flat_vinputs.append(vi)
                    cnts.append(int(vi.num_soft_tokens))
                doc_img_slices.append((s0, len(flat_vinputs)))
                doc_vis_counts.append(cnts)

            flat_feats = vis.encode_images(flat_vinputs, batch_size=min(8, max(1, eff_b_slots)))
            if flat_feats:
                mx.eval(*flat_feats)
            vision_sec = time.perf_counter() - tv0

            grammar = (
                self.get_grammar(
                    json_schema,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                    canon_bpe_tier_a=canon_bpe_tier_a,
                )
                if (json_schema is not None and per_doc_grammars is None)
                else None
            )
            resolved_grammars: list[Any] | None = None
            if per_doc_grammars is not None:
                resolved_grammars = []
                for g_spec in per_doc_grammars:
                    if g_spec is None:
                        resolved_grammars.append(None)
                    elif isinstance(g_spec, (str, dict)):
                        resolved_grammars.append(
                            self.get_grammar(
                                g_spec,
                                whitespace_flexible=whitespace_flexible,
                                max_whitespace_run=max_whitespace_run,
                                canon_bpe_tier_a=canon_bpe_tier_a,
                            )
                        )
                    else:
                        resolved_grammars.append(g_spec)

            expanded_list: list[list[int]] = []
            spans_list: list[list[tuple[int, int]]] = []
            first_img_pos = 10**9
            for d in range(n_docs):
                exp_ids, v_spans = self._expand_multimodal_prompt_ids(
                    prompts[d],
                    doc_vis_counts[d],
                    system_prompt=system_prompt,
                    use_chat_template=use_chat_template,
                    enable_thinking=eff_thinking,
                    boi_token_id=boi_id,
                    image_token_id=img_id,
                    eoi_token_id=eoi_id,
                )
                if v_spans:
                    first_img_pos = min(first_img_pos, int(v_spans[0][0]))
                expanded_list.append(exp_ids)
                spans_list.append(v_spans)

            lcp = min(len(x) for x in expanded_list)
            for k_i in range(lcp):
                t0_k = expanded_list[0][k_i]
                if any(x[k_i] != t0_k for x in expanded_list[1:]):
                    lcp = k_i
                    break
            lcp = max(1, min(lcp, first_img_pos))
            sys_ids = expanded_list[0][:lcp]
            pkv = self._resolve_prefix_kv(sys_ids, sightings=n_docs)
            mm_prefix_stats = dict(getattr(self, "_last_prefix_stats", {}))

            use_bidir_vis = bool(getattr(self.model, "use_bidirectional_vision", False))
            doc_pre_embeds: list[mx.array] = []
            doc_pre_ple: list[mx.array] = []
            doc_vis_groups: list[np.ndarray] = []
            tagged_sufs: list[list[int]] = []
            upfront_lists: list[list[int]] = []
            max_suf_len = 0
            for d in range(n_docs):
                doc_g = resolved_grammars[d] if resolved_grammars is not None else grammar
                up_ff = list(getattr(doc_g, "upfront_ff", ())) if doc_g is not None else []
                upfront_lists.append(up_ff)
                full_ids = expanded_list[d] + up_ff
                text_ids = [0 if int(t) == img_id else int(t) for t in full_ids]
                base_emb = (
                    self.model.embed_tokens(mx.array([text_ids], dtype=mx.int32))
                    * self.model.embed_scale
                )
                fs0, _ = doc_img_slices[d]
                parts: list[mx.array] = []
                cursor = 0
                for img_local_i, (s0, s1) in enumerate(spans_list[d]):
                    if s0 > cursor:
                        parts.append(base_emb[:, cursor:s0, :])
                    slen = s1 - s0
                    vf = flat_feats[fs0 + img_local_i][:slen]
                    parts.append(vf[None, :, :].astype(base_emb.dtype))
                    cursor = s1
                if cursor < len(text_ids):
                    parts.append(base_emb[:, cursor:, :])
                full_emb = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)

                suf_emb = full_emb[:, lcp:, :]
                suf_ple = mx.array([text_ids[lcp:]], dtype=mx.int32)
                mx.eval(suf_emb, suf_ple)
                doc_pre_embeds.append(suf_emb)
                doc_pre_ple.append(suf_ple)
                if use_bidir_vis:
                    suf_len_d = len(full_ids) - lcp
                    vg_d = np.full((suf_len_d,), -1, dtype=np.int32)
                    for img_local_i, (s0, s1) in enumerate(spans_list[d]):
                        rs0 = max(0, int(s0) - lcp)
                        rs1 = min(suf_len_d, int(s1) - lcp)
                        if rs1 > rs0:
                            vg_d[rs0:rs1] = img_local_i
                    doc_vis_groups.append(vg_d)

                real_suf = list(full_ids[lcp:])
                max_suf_len = max(max_suf_len, len(real_suf))
                tagged = list(real_suf)
                tagged[0] = -(d + 1)
                tagged_sufs.append(tagged)

            total_max_len = lcp + max_suf_len
            eff_kv_i8 = bool(kv_i8) if kv_i8 is not None else (total_max_len > 1024)
            swa_cap_req = 1 << max(10, (total_max_len + 32 - 1).bit_length())
            doc_cap_req = total_max_len + int(max_tokens) + 64

            orig_prefill = self.model.prefill_slots_lazy_lg

            def _mm_prefill_slots(
                sub_sufs: list[list[int]],
                slot_indices: list[int],
                cache: dict[str, Any],
                *,
                group_size: int = 16,
                return_logits: bool = True,
                async_eval: bool = False,
                collect_telemetry: bool = False,
                valid_mask_u32: mx.array | None = None,
            ) -> tuple[mx.array, mx.array, list[int]]:
                k_act = len(sub_sufs)
                l_sys_i = int(cache["l_sys"])
                doc_ids = [-int(s[0]) - 1 for s in sub_sufs]
                pre_lens = [len(s) - 1 for s in sub_sufs]
                max_pre = max(pre_lens)
                if max_pre > 0:
                    h_dim = int(self.model.hidden_size)
                    emb_rows: list[mx.array] = []
                    ple_rows: list[mx.array] = []
                    batch_vg: list[np.ndarray] | None = [] if use_bidir_vis else None
                    for r, d_idx in enumerate(doc_ids):
                        plen = pre_lens[r]
                        e_d = doc_pre_embeds[d_idx][:, :plen, :]
                        p_d = doc_pre_ple[d_idx][:, :plen]
                        if plen < max_pre:
                            e_d = mx.concatenate(
                                [e_d, mx.zeros((1, max_pre - plen, h_dim), dtype=e_d.dtype)],
                                axis=1,
                            )
                            p_d = mx.concatenate(
                                [p_d, mx.zeros((1, max_pre - plen), dtype=mx.int32)],
                                axis=1,
                            )
                        emb_rows.append(e_d)
                        ple_rows.append(p_d)
                        if batch_vg is not None:
                            vg_r = doc_vis_groups[d_idx][:plen]
                            if plen < max_pre:
                                vg_r = np.concatenate(
                                    [vg_r, np.full((max_pre - plen,), -1, dtype=np.int32)]
                                )
                            batch_vg.append(vg_r)
                    batch_emb = mx.concatenate(emb_rows, axis=0)
                    batch_ple = mx.concatenate(ple_rows, axis=0)
                    slot_mx_pre = mx.array(slot_indices, dtype=mx.int32)
                    chunk_sz = 128
                    if use_bidir_vis and batch_vg is not None:
                        chunks = _compute_unsplit_vision_chunks(
                            batch_vg, pre_lens, max_pre, eff_step=max(chunk_sz, 2048)
                        )
                        for t0, t1 in chunks:
                            off_val = l_sys_i + t0
                            off_b = mx.full((k_act,), off_val, dtype=mx.int32)
                            self.model.forward_embeds_into_slots(
                                batch_emb[:, t0:t1, :],
                                batch_ple[:, t0:t1],
                                cache,
                                off_b,
                                slot_mx_pre,
                                vis_group_ids=batch_vg,
                                off_start=off_val,
                            )
                    else:
                        for t0 in range(0, max_pre, chunk_sz):
                            t1 = min(max_pre, t0 + chunk_sz)
                            off_val = l_sys_i + t0
                            off_b = mx.full((k_act,), off_val, dtype=mx.int32)
                            self.model.forward_embeds_into_slots(
                                batch_emb[:, t0:t1, :],
                                batch_ple[:, t0:t1],
                                cache,
                                off_b,
                                slot_mx_pre,
                                off_start=off_val,
                            )

                last_toks = mx.array([sub_sufs[r][-1] for r in range(k_act)], dtype=mx.int32)[:, None]
                last_off = mx.array([l_sys_i + pre_lens[r] for r in range(k_act)], dtype=mx.int32)
                slot_mx = mx.array(slot_indices, dtype=mx.int32)
                want_telem = bool(collect_telemetry or valid_mask_u32 is not None)
                if want_telem:
                    x_or_lg, am = self.model.forward_decode_step_slot(
                        last_toks,
                        cache,
                        last_off,
                        slot_mx,
                        n_keep=k_act,
                        return_logits=return_logits,
                        collect_telemetry=collect_telemetry,
                        valid_mask_u32=valid_mask_u32,
                    )
                else:
                    x_or_lg, am = self.model.forward_decode_step_slot(
                        last_toks,
                        cache,
                        last_off,
                        slot_mx,
                        n_keep=k_act,
                        return_logits=return_logits,
                    )
                next_offs = [l_sys_i + len(sub_sufs[r]) for r in range(k_act)]
                telem_mx = cache.get("_last_telemetry") if want_telem else None
                if async_eval:
                    if telem_mx is not None:
                        mx.async_eval(x_or_lg, am, telem_mx)
                    else:
                        mx.async_eval(x_or_lg, am)
                else:
                    if telem_mx is not None:
                        mx.eval(x_or_lg, am, telem_mx)
                    else:
                        mx.eval(x_or_lg, am)
                return x_or_lg, am, next_offs

            roll_extra_kw: dict[str, Any] = {}
            if collect_telemetry or collect_valid_lse:
                roll_extra_kw["collect_telemetry"] = bool(collect_telemetry)
                roll_extra_kw["collect_valid_lse"] = bool(collect_valid_lse)

            self.model.prefill_slots_lazy_lg = _mm_prefill_slots  # type: ignore[method-assign]
            try:
                roll_res = run_decode_rolling(
                    self.model,
                    self.tokenizer.stop_token_ids,
                    grammar,
                    pkv,
                    tagged_sufs,
                    max_tokens=int(max_tokens),
                    b_slots=eff_b_slots,
                    doc_cap_full=doc_cap_req,
                    swa_ring_cap=swa_cap_req,
                    kv_i8=eff_kv_i8,
                    temperature=0.0,
                    top_p=float(top_p),
                    seed=int(seed),
                    per_doc_grammars=resolved_grammars,
                    use_ane_ring=False,
                    decode_fn=self._loop_decode_fn(),
                    **roll_extra_kw,
                )
            finally:
                self.model.prefill_slots_lazy_lg = orig_prefill  # type: ignore[method-assign]

            gen_toks_all = roll_res["gen_toks"]
            roll_telem = roll_res.get("telemetry")
            roll_valid_schemas = roll_res.get("valid_schemas")
            items_out: list[GenerationItem] = []
            valid_json_cnt = 0
            valid_schema_cnt = 0
            tot_prompt = 0
            tot_comp = 0
            for d in range(n_docs):
                g_d = list(gen_toks_all[d])
                full_out_ids = upfront_lists[d] + g_d
                doc_g = resolved_grammars[d] if resolved_grammars is not None else grammar
                txt, reasoning_text, _ = _decode_answer_and_reasoning(self.tokenizer, full_out_ids)
                parsed = None
                is_json = False
                is_schema = doc_g is None
                try:
                    parsed = json.loads(txt)
                    is_json = True
                    valid_json_cnt += 1
                except Exception:
                    pass
                if doc_g is not None:
                    if roll_valid_schemas is not None:
                        is_schema = bool(roll_valid_schemas[d])
                    else:
                        is_schema = bool(doc_g.validate_token_sequence(full_out_ids))
                if is_schema:
                    valid_schema_cnt += 1
                finish_reason = (
                    "length"
                    if len(g_d) >= int(max_tokens) and not (doc_g is not None and is_schema)
                    else "stop"
                )
                p_len = len(expanded_list[d])
                c_len = len(full_out_ids)
                tot_prompt += p_len
                tot_comp += c_len
                telem_d = roll_telem[d] if (roll_telem is not None and d < len(roll_telem)) else None
                items_out.append(
                    GenerationItem(
                        text=txt,
                        parsed=parsed,
                        token_ids=full_out_ids,
                        prompt_tokens=p_len,
                        completion_tokens=c_len,
                        valid_json=is_json,
                        valid_schema=is_schema,
                        finish_reason=finish_reason,
                        telemetry=telem_d,
                        reasoning=reasoning_text,
                    )
                )

            elapsed = time.perf_counter() - t_all0
            dec_sec = float(roll_res.get("decode_sec", 0.0))
            tot_out_tok = int(roll_res.get("tot_out_tok", 0))
            stats = {
                "mode_requested": "gpu",
                "mode_used": "gpu",
                "multimodal_rolling": True,
                "rolling": True,
                "b_slots": eff_b_slots,
                "kv_i8": eff_kv_i8,
                "swa_ring_cap": swa_cap_req,
                "docs": n_docs,
                "lcp": lcp,
                "prefix_cache_hit": bool(mm_prefix_stats.get("hit", False)),
                "prefix_reused_tokens": int(mm_prefix_stats.get("reused_tokens", 0)),
                "vision_sec": vision_sec,
                "prefill_sec": float(roll_res.get("prefill_sec", 0.0)),
                "decode_sec": dec_sec,
                "elapsed_sec": elapsed,
                "decode_tok_s": tot_out_tok / max(dec_sec, 1e-9),
                "docs_per_sec": n_docs / max(elapsed, 1e-9),
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_comp,
                "ff_tokens": int(roll_res.get("ff_tokens", 0)),
                "valid_json_count": valid_json_cnt,
                "valid_schema_count": valid_schema_cnt,
                "peak_gb": mx.get_peak_memory() / (1024**3),
            }
            pds = getattr(self, "prefix_disk_store", None)
            if pds is None and getattr(self, "prefix_tree", None) is not None:
                pds = getattr(self.prefix_tree, "disk_store", None)
            if pds is not None:
                stats["prefix_disk"] = pds.stats()
            if n_docs >= 8 and callable(getattr(mx, "clear_cache", None)):
                mx.clear_cache()
            return GenerationBatchResult(items=items_out, stats=stats)

    def generate(
        self,
        prompt: PromptInput,
        *,
        images: Sequence[Any] | None = None,
        max_soft_tokens: int | None = None,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        mode: str | None = None,
        speculative: bool | None = None,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        auto_answer_reserve: bool = True,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        kv_i8: bool | str | None = None,
        profile: str | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        playbook_id: str | None = None,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        speculative_mode: str | None = None,
        cascade_hysteresis_k0: int | None = None,
    ) -> GenerationItem:
        if images:
            return self._generate_multimodal(
                prompt,
                images,
                system_prompt=system_prompt,
                json_schema=json_schema,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                speculative=speculative,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                reasoning_budget=thinking_budget_tokens if thinking_budget_tokens is not None else reasoning_budget,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run,
                canon_bpe_tier_a=canon_bpe_tier_a,
                max_soft_tokens=max_soft_tokens,
            )
        res = self.generate_batch(
            [prompt],
            system_prompt=system_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            mode=mode,
            speculative=speculative,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            reasoning_budget=reasoning_budget,
            thinking_budget_tokens=thinking_budget_tokens,
            answer_max_tokens=answer_max_tokens,
            auto_answer_reserve=auto_answer_reserve,
            whitespace_flexible=whitespace_flexible,
            max_whitespace_run=max_whitespace_run,
            canon_bpe_tier_a=canon_bpe_tier_a,
            kv_i8=kv_i8,
            profile=profile,
            collect_telemetry=collect_telemetry,
            collect_valid_lse=collect_valid_lse,
            playbook_id=playbook_id,
            use_proud_adapter=use_proud_adapter,
            session_drafter=session_drafter,
            session_id=session_id,
            speculative_mode=speculative_mode,
            cascade_hysteresis_k0=cascade_hysteresis_k0,
        )
        return res.items[0]

    def extract_kie(
        self,
        task_prompt: str,
        images: Sequence[Any],
        *,
        transcript: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 512,
        max_soft_tokens: int | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> GenerationItem:
        """Joint image+transcript schema-constrained KIE (`fast_gemma4.kie`, `fs-nglf`)."""
        from .kie import build_joint_kie_prompt

        joint_prompt = build_joint_kie_prompt(task_prompt, transcript)
        return self.generate(
            joint_prompt,
            images=images,
            max_soft_tokens=max_soft_tokens,
            system_prompt=system_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

    def score_multi_question(
        self,
        document_text: str,
        questions: Sequence[str],
        *,
        system_prompt: str | None = None,
        return_logits: bool = True,
        drop_state_after_kv_layers: bool = True,
        rope_mode: str = "auto",
        candidate_ids: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Single-pass block-isolated `[State | Q_1 | ... | Q_K]` scoring on Gemma-4 (`fast_gemma4.block_isolated`, `fs-lscu`).

        When `candidate_ids` is supplied (and `return_logits=True`), projects only the `K` requested token rows
        via `O(K)` candidate slicing instead of all `262,144` vocab rows, keeping 100% backward compatibility
        when `candidate_ids is None`.
        """
        from .block_isolated import prefill_block_isolated_gemma4

        if not questions:
            empty_res: dict[str, Any] = {"num_questions": 0, "hidden": None, "logits": None}
            if candidate_ids is not None:
                empty_res["candidate_ids"] = [int(c) for c in candidate_ids]
            return empty_res
        prefix_str = f"{system_prompt}\n\n{document_text}" if system_prompt else document_text
        state_ids = self.tokenizer.encode(prefix_str)
        branch_ids_list = [self.tokenizer.encode(q) for q in questions]
        with self._gpu_lock:
            out = prefill_block_isolated_gemma4(
                self.model,
                state_ids,
                branch_ids_list,
                drop_state_after_kv_layers=drop_state_after_kv_layers,
                rope_mode=rope_mode,  # type: ignore[arg-type]
                return_logits=return_logits,
                return_layout=True,
                candidate_ids=candidate_ids,
            )
        if return_logits:
            hidden, logits, layout = out  # type: ignore[misc]
        else:
            hidden, layout = out  # type: ignore[misc]
            logits = None
        res: dict[str, Any] = {
            "num_questions": len(questions),
            "state_len": int(layout.state_len),
            "total_len": int(layout.total_len),
            "hidden": hidden,
            "logits": logits,
        }
        if candidate_ids is not None:
            res["candidate_ids"] = [int(c) for c in candidate_ids]
        return res

    def _enter_batch_adapters(
        self,
        *,
        playbook_id: str | None,
        enable_thinking: bool,
        use_proud_adapter: bool,
    ) -> tuple[Any | None, Any | None]:
        """Activate reversible batch-scoped playbook & PROUD adapters (`fs-bdfx`, `fs-6d0m`)."""
        pb_gate = getattr(self, "playbook_gate", None)
        pb_decision = None
        if pb_gate is not None:
            eff_pb = playbook_id if playbook_id is not None else getattr(self, "default_playbook_id", None)
            pb_decision = pb_gate.apply_request_gate(
                playbook_id=eff_pb,
                enable_thinking=bool(enable_thinking),
            )
            if pb_decision.active and not pb_gate.is_merged:
                pb_gate.merge_for_batch(playbook_id=eff_pb, enable_thinking=bool(enable_thinking))
        pr_rt = getattr(self, "proud_runtime", None)
        if pr_rt is not None and use_proud_adapter and not bool(enable_thinking):
            pr_rt.merge_for_batch()
        return pb_gate, pr_rt

    @staticmethod
    def _exit_batch_adapters(pb_gate: Any | None, pr_rt: Any | None) -> None:
        if pr_rt is not None and pr_rt.is_merged:
            pr_rt.unmerge_after_batch()
        if pb_gate is not None:
            if pb_gate.is_merged:
                pb_gate.unmerge_after_batch()
            pb_gate.bundle.set_enabled(False)

    def run_rolling(
        self,
        *,
        sys_ids: Sequence[int],
        suf_ids_list: Sequence[Sequence[int]],
        max_tokens: int = 512,
        B_slots: int = 256,
        refill_min: int | None = None,
        doc_cap_full: int = 0,
        swa_ring_cap: int = 512,
        group_size: int = 16,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        gh: Any = None,
        per_doc_grammars: Sequence[Any] | None = None,
        sort_by_length: bool = True,
        kv_i8: bool | str | None = None,
        use_ane_ring: bool | str = False,
        ane_cohort_size: int = 16,
        enable_ff_jump: bool = True,
        override_memory_cap: bool = False,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        mode: str | None = None,
        cache_prefix: bool = True,
        **_compat_kwargs: Any,
    ) -> dict[str, Any]:
        """Thread-safe GPU (+ optional Hybrid ANE) rolling decode entrypoint."""
        with self._gpu_lock:
            self._b1_slot_cache_buf = None
            pkv = (
                self._resolve_prefix_kv(sys_ids, sightings=max(1, len(suf_ids_list)))
                if cache_prefix
                else self.model.prefill_prefix(tuple(int(x) for x in sys_ids))
            )
            has_schema = (gh is not None) or (
                per_doc_grammars is not None and any(g is not None for g in per_doc_grammars)
            )
            _, req_ane = _parse_use_ane_ring(use_ane_ring)
            eff_kv_i8 = self.resolve_call_kv_i8(
                has_schema=has_schema,
                kv_i8_override=kv_i8,
                require_ane_ring=req_ane,
            )
            eff_b_slots = (
                int(B_slots)
                if override_memory_cap
                else min(int(B_slots), int(getattr(self, "default_max_b_slots", 256)))
            )
            min_swa = _next_pow2(max(512, int(getattr(self.model, "window_size", 512))))
            eff_swa_cap = max(int(swa_ring_cap), min_swa)
            ring = self._maybe_get_ane_ring(
                sys_ids,
                pkv,
                suf_ids_list,
                use_ane_ring=use_ane_ring,
                kv_i8=eff_kv_i8,
                ane_cohort_size=ane_cohort_size,
                mode=mode or "auto",
            )
            extra_kw: dict[str, Any] = {}
            if collect_telemetry or collect_valid_lse:
                extra_kw["collect_telemetry"] = bool(collect_telemetry)
                extra_kw["collect_valid_lse"] = bool(collect_valid_lse)
            return run_decode_rolling(
                self.model,
                self.tokenizer.stop_token_ids,
                gh,
                pkv,
                suf_ids_list,
                max_tokens=max_tokens,
                b_slots=eff_b_slots,
                refill_min=refill_min,
                swa_ring_cap=eff_swa_cap,
                group_size=group_size,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                sort_by_length=sort_by_length,
                kv_i8=eff_kv_i8,
                doc_cap_full=doc_cap_full,
                per_doc_grammars=per_doc_grammars,
                use_ane_ring=use_ane_ring if ring is not None else False,
                ane_ring=ring,
                ane_cohort_size=ane_cohort_size,
                enable_ff_jump=enable_ff_jump,
                ane_ring_variant=self._effective_ane_ring_variant(),
                decode_fn=self._loop_decode_fn(),
                **extra_kw,
            )

    def _generate_two_pass_bounded_thinking(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None,
        thinking_budget: int,
        answer_budget: int,
        temperature: float,
        top_p: float,
        seed: int,
        mode: str | None,
        speculative: bool | None,
        batch_size: int | None,
        compact: bool,
        use_chat_template: bool,
        reasoning_effort: str | None,
        use_ane_ring: bool | str,
        ane_cohort_size: int,
        enable_ff_jump: bool,
        kv_i8: bool | str | None,
        profile: str | None,
        auto_answer_reserve_applied: bool = False,
    ) -> GenerationBatchResult:
        """Run rolling Pass-1 thinking up to `thinking_budget`, then close unclosed `<|channel>` and decode `answer_budget`."""
        t0 = time.perf_counter()
        n_docs = len(prompts)
        prompt1_ids = self.encode_prompts(
            prompts,
            system_prompt=system_prompt,
            use_chat_template=use_chat_template,
            enable_thinking=True,
        )
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if bos_id is not None:
            prompt1_ids = [x if x else [int(bos_id)] for x in prompt1_ids]
        res1 = self.generate_batch(
            prompts,
            system_prompt=system_prompt,
            max_tokens=int(thinking_budget),
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            mode=mode,
            speculative=speculative,
            batch_size=batch_size,
            compact=compact,
            use_chat_template=use_chat_template,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            reasoning_budget=None,
            thinking_budget_tokens=None,
            auto_answer_reserve=False,
            use_ane_ring=use_ane_ring,
            ane_cohort_size=ane_cohort_size,
            enable_ff_jump=enable_ff_jump,
            kv_i8=kv_i8,
            profile=profile,
        )

        open_id = getattr(self.tokenizer, "channel_open_id", None)
        close_id = getattr(self.tokenizer, "channel_close_id", None)
        close_fn = getattr(self.tokenizer, "encode_channel_close_suffix", None)
        close_suffix = (
            list(close_fn())
            if callable(close_fn)
            else list(self.tokenizer.encode("\n<channel|>", add_special_tokens=False))
        )
        stop_ids = getattr(self.tokenizer, "stop_token_ids", frozenset())

        items_out: list[GenerationItem | None] = [None] * n_docs
        pass2_indices: list[int] = []
        pass2_prompts: list[list[int]] = []
        pass2_prefixes: list[list[int]] = []
        pass2_injected_counts: list[int] = []
        pass2_forced_close = 0

        for d, it1 in enumerate(res1.items):
            if it1.finish_reason != "length" or int(answer_budget) <= 0:
                items_out[d] = it1
                continue
            g1 = list(it1.token_ids)
            last_open = (
                (len(g1) - 1 - g1[::-1].index(int(open_id)))
                if (open_id is not None and int(open_id) in g1)
                else -1
            )
            last_close = (
                (len(g1) - 1 - g1[::-1].index(int(close_id)))
                if (close_id is not None and int(close_id) in g1)
                else -1
            )
            if last_open > last_close:
                prefix = g1 + close_suffix
                injected_n = len(close_suffix)
                pass2_forced_close += 1
            else:
                prefix = g1
                injected_n = 0
            pass2_indices.append(d)
            pass2_prompts.append(list(prompt1_ids[d]) + prefix)
            pass2_prefixes.append(prefix)
            pass2_injected_counts.append(injected_n)

        pass2_dec_sec = 0.0
        pass2_pre_sec = 0.0
        pass2_out_tok = 0
        pass2_ane = False
        if pass2_indices and int(answer_budget) > 0:
            if callable(getattr(mx, "clear_cache", None)):
                mx.clear_cache()
            sys_ids, suf_ids_list = _compute_lcp_and_suffixes(pass2_prompts)
            cap_b = int(batch_size) if batch_size is not None else int(getattr(self, "default_max_b_slots", 256))
            roll2 = self.run_rolling(
                sys_ids=sys_ids,
                suf_ids_list=suf_ids_list,
                max_tokens=int(answer_budget),
                B_slots=min(max(1, cap_b), len(pass2_indices)),
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                kv_i8=kv_i8,
                use_ane_ring=use_ane_ring,
                ane_cohort_size=ane_cohort_size,
                enable_ff_jump=enable_ff_jump,
                mode=mode,
                cache_prefix=(len(pass2_indices) > 1),
            )
            pass2_pre_sec = float(roll2.get("prefill_sec", 0.0) or 0.0)
            pass2_dec_sec = float(roll2.get("decode_sec", 0.0) or 0.0)
            pass2_out_tok = int(roll2.get("tot_out_tok", 0) or 0)
            pass2_ane = bool(roll2.get("used_ane_ring", False))
            for j, d in enumerate(pass2_indices):
                g2 = [int(t) for t in roll2["gen_toks"][j]]
                full_out_ids = pass2_prefixes[j] + g2
                txt, reasoning_text, _ = _decode_answer_and_reasoning(self.tokenizer, full_out_ids)
                parsed = None
                is_json = False
                try:
                    parsed = json.loads(txt)
                    is_json = True
                except Exception:
                    pass
                stopped = bool(g2) and (g2[-1] in stop_ids)
                finish_reason = "length" if (len(g2) >= int(answer_budget) and not stopped) else "stop"
                items_out[d] = GenerationItem(
                    text=txt,
                    parsed=parsed,
                    token_ids=full_out_ids,
                    prompt_tokens=len(prompt1_ids[d]),
                    completion_tokens=len(full_out_ids) - pass2_injected_counts[j],
                    valid_json=is_json,
                    valid_schema=True,
                    finish_reason=finish_reason,
                    telemetry=None,
                    reasoning=reasoning_text,
                )

        final_items = [it for it in items_out if it is not None]
        elapsed = time.perf_counter() - t0
        tot_prompt = sum(it.prompt_tokens for it in final_items)
        tot_dec_sec = float(res1.stats.get("decode_sec", 0.0) or 0.0) + pass2_dec_sec
        tot_pre_sec = float(res1.stats.get("prefill_sec", 0.0) or 0.0) + pass2_pre_sec
        tot_out_tok = int(res1.stats.get("completion_tokens", 0) or 0) + pass2_out_tok
        valid_json_cnt = sum(1 for it in final_items if it.valid_json)
        valid_schema_cnt = sum(1 for it in final_items if it.valid_schema)
        mode_used = (
            "hetero_ane_gpu"
            if (res1.stats.get("mode_used") == "hetero_ane_gpu" or pass2_ane)
            else "gpu"
        )
        stats = dict(res1.stats)
        stats.update(
            {
                "mode_used": mode_used,
                "two_pass_thinking": True,
                "auto_answer_reserve": bool(auto_answer_reserve_applied),
                "thinking_budget": int(thinking_budget),
                "answer_max_tokens": int(answer_budget),
                "pass1_done_count": sum(1 for it in res1.items if it.finish_reason != "length"),
                "pass2_count": len(pass2_indices),
                "pass2_forced_close": pass2_forced_close,
                "injected_close_tokens": sum(pass2_injected_counts),
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_out_tok,
                "valid_json_count": valid_json_cnt,
                "valid_schema_count": valid_schema_cnt,
                "prefill_sec": tot_pre_sec,
                "decode_sec": tot_dec_sec,
                "elapsed_sec": elapsed,
                "decode_tok_s": tot_out_tok / max(tot_dec_sec, 1e-9),
                "total_tok_s": (tot_prompt + tot_out_tok) / max(elapsed, 1e-9),
                "docs_per_sec": n_docs / max(elapsed, 1e-9),
                "peak_gb": mx.get_peak_memory() / (1024**3),
            }
        )
        return GenerationBatchResult(items=final_items, stats=stats)

    def generate_batch(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        mode: str | None = None,
        speculative: bool | None = None,
        batch_size: int | None = None,
        compact: bool = True,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        auto_answer_reserve: bool = True,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        images_list: Sequence[Sequence[Any] | Any | None] | None = None,
        max_soft_tokens: int | None = None,
        use_ane_ring: bool | str = "auto",
        ane_cohort_size: int = 16,
        enable_ff_jump: bool = True,
        kv_i8: bool | str | None = None,
        profile: str | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        playbook_id: str | None = None,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        speculative_mode: str | None = None,
        cascade_hysteresis_k0: int | None = None,
    ) -> GenerationBatchResult:
        if not prompts:
            return GenerationBatchResult(items=[], stats={"docs_per_sec": 0.0, "decode_tok_s": 0.0})

        pb_gate, pr_rt = self._enter_batch_adapters(
            playbook_id=playbook_id,
            enable_thinking=bool(enable_thinking),
            use_proud_adapter=bool(use_proud_adapter),
        )
        try:
            return self._generate_batch_inner(
                prompts,
                system_prompt=system_prompt,
                json_schema=json_schema,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                mode=mode,
                speculative=speculative,
                batch_size=batch_size,
                compact=compact,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                reasoning_budget=reasoning_budget,
                thinking_budget_tokens=thinking_budget_tokens,
                answer_max_tokens=answer_max_tokens,
                auto_answer_reserve=auto_answer_reserve,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=max_whitespace_run,
                canon_bpe_tier_a=canon_bpe_tier_a,
                per_doc_grammars=per_doc_grammars,
                images_list=images_list,
                max_soft_tokens=max_soft_tokens,
                use_ane_ring=use_ane_ring,
                ane_cohort_size=ane_cohort_size,
                enable_ff_jump=enable_ff_jump,
                kv_i8=kv_i8,
                profile=profile,
                collect_telemetry=collect_telemetry,
                collect_valid_lse=collect_valid_lse,
                session_drafter=session_drafter,
                session_id=session_id,
                speculative_mode=speculative_mode,
                cascade_hysteresis_k0=cascade_hysteresis_k0,
            )
        finally:
            self._exit_batch_adapters(pb_gate, pr_rt)

    def _generate_batch_inner(
        self,
        prompts: Sequence[PromptInput],
        *,
        system_prompt: str | None = None,
        json_schema: str | dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        mode: str | None = None,
        speculative: bool | None = None,
        batch_size: int | None = None,
        compact: bool = True,
        use_chat_template: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        reasoning_budget: int | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        auto_answer_reserve: bool = True,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        canon_bpe_tier_a: bool | None = None,
        per_doc_grammars: Sequence[str | dict[str, Any] | Any | None] | None = None,
        images_list: Sequence[Sequence[Any] | Any | None] | None = None,
        max_soft_tokens: int | None = None,
        use_ane_ring: bool | str = "auto",
        ane_cohort_size: int = 16,
        enable_ff_jump: bool = True,
        kv_i8: bool | str | None = None,
        profile: str | None = None,
        collect_telemetry: bool = False,
        collect_valid_lse: bool = False,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        speculative_mode: str | None = None,
        cascade_hysteresis_k0: int | None = None,
    ) -> GenerationBatchResult:

        if images_list is not None:
            if len(images_list) != len(prompts):
                raise ValueError(f"Mismatched images_list={len(images_list)} vs prompts={len(prompts)}")
            has_any_image = any(
                (item is not None and (not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) > 0))
                for item in images_list
            )
            if has_any_image:
                return self.generate_multimodal_batch(
                    prompts,
                    images_list,
                    system_prompt=system_prompt,
                    json_schema=json_schema,
                    per_doc_grammars=per_doc_grammars,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    batch_size=batch_size,
                    speculative=speculative,
                    use_chat_template=use_chat_template,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    reasoning_budget=thinking_budget_tokens if thinking_budget_tokens is not None else reasoning_budget,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                    canon_bpe_tier_a=canon_bpe_tier_a,
                    max_soft_tokens=max_soft_tokens,
                    kv_i8=kv_i8 if isinstance(kv_i8, bool) else None,
                    collect_telemetry=collect_telemetry,
                    collect_valid_lse=collect_valid_lse,
                )

        if per_doc_grammars is not None and len(per_doc_grammars) != len(prompts):
            raise ValueError(f"Mismatched per_doc_grammars={len(per_doc_grammars)} vs prompts={len(prompts)}")

        eff_mode = (mode or self.default_mode).lower()
        if eff_mode not in ("auto", "gpu", "hetero"):
            raise ValueError(f"Unsupported mode={eff_mode!r}")

        eff_profile = str(profile if profile is not None else getattr(self, "profile", "auto")).strip().lower()
        if eff_profile in ("throughput", "backfill") and speculative is None:
            eff_spec: bool | None = False
        else:
            eff_spec = speculative
        eff_spec_mode = normalize_speculative_mode(
            speculative_mode if speculative_mode is not None else getattr(self, "speculative_mode", "auto")
        )
        eff_hysteresis_k0 = int(
            cascade_hysteresis_k0
            if cascade_hysteresis_k0 is not None
            else getattr(self, "cascade_hysteresis_k0", 1)
        )
        if eff_hysteresis_k0 < 1:
            raise ValueError(f"cascade_hysteresis_k0 must be >= 1, got {eff_hysteresis_k0}")
        has_session_ctx = (session_drafter is not None) or (session_id is not None)

        raw_two_pass = thinking_budget_tokens
        eff_two_pass_budget = (
            int(raw_two_pass) if (raw_two_pass is not None and int(raw_two_pass) > 0) else None
        )
        eff_thinking = bool(enable_thinking)
        if not eff_thinking and json_schema is None and per_doc_grammars is None:
            if reasoning_effort is not None and str(reasoning_effort).strip().lower() not in ("", "none", "skip", "off", "0"):
                eff_thinking = True
            elif eff_two_pass_budget is not None or (reasoning_budget is not None and int(reasoning_budget) > 0):
                eff_thinking = True

        auto_reserve_pair = (
            _resolve_auto_answer_reserve(
                max_tokens=int(max_tokens),
                enable_thinking=eff_thinking,
                explicit_thinking_budget=raw_two_pass,
                explicit_reasoning_budget=reasoning_budget,
                auto_answer_reserve=auto_answer_reserve,
            )
            if (
                json_schema is None
                and per_doc_grammars is None
                and not collect_telemetry
                and not collect_valid_lse
            )
            else None
        )
        auto_reserve_used = auto_reserve_pair is not None
        auto_reserve_tokens: int | None = None
        if auto_reserve_pair is not None:
            eff_two_pass_budget, auto_reserve_tokens = auto_reserve_pair

        if (
            eff_thinking
            and eff_two_pass_budget is not None
            and json_schema is None
            and per_doc_grammars is None
            and not collect_telemetry
            and not collect_valid_lse
        ):
            if answer_max_tokens is not None:
                eff_answer_budget = int(answer_max_tokens)
            elif auto_reserve_tokens is not None:
                eff_answer_budget = int(auto_reserve_tokens)
            else:
                eff_answer_budget = int(max_tokens)
            return self._generate_two_pass_bounded_thinking(
                prompts,
                system_prompt=system_prompt,
                thinking_budget=eff_two_pass_budget,
                answer_budget=eff_answer_budget,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                mode=mode,
                speculative=eff_spec,
                batch_size=batch_size,
                compact=compact,
                use_chat_template=use_chat_template,
                reasoning_effort=reasoning_effort,
                use_ane_ring=use_ane_ring,
                ane_cohort_size=ane_cohort_size,
                enable_ff_jump=enable_ff_jump,
                kv_i8=kv_i8,
                profile=profile,
                auto_answer_reserve_applied=auto_reserve_used,
            )

        with self._gpu_lock:
            t_all0 = time.perf_counter()

            prompt_ids_list = self.encode_prompts(
                prompts,
                system_prompt=system_prompt,
                use_chat_template=use_chat_template,
                enable_thinking=eff_thinking,
            )
            grammar = (
                self.get_grammar(
                    json_schema,
                    whitespace_flexible=whitespace_flexible,
                    max_whitespace_run=max_whitespace_run,
                    canon_bpe_tier_a=canon_bpe_tier_a,
                )
                if (json_schema is not None and per_doc_grammars is None)
                else None
            )
            resolved_grammars: list[Any] | None = None
            if per_doc_grammars is not None:
                resolved_grammars = []
                for g_spec in per_doc_grammars:
                    if g_spec is None:
                        resolved_grammars.append(None)
                    elif isinstance(g_spec, (str, dict)):
                        resolved_grammars.append(
                            self.get_grammar(
                                g_spec,
                                whitespace_flexible=whitespace_flexible,
                                max_whitespace_run=max_whitespace_run,
                                canon_bpe_tier_a=canon_bpe_tier_a,
                            )
                        )
                    else:
                        resolved_grammars.append(g_spec)

            has_schema = (grammar is not None) or (
                resolved_grammars is not None and any(g is not None for g in resolved_grammars)
            )
            _, req_ane_batch = _parse_use_ane_ring(use_ane_ring)
            eff_kv_i8 = self.resolve_call_kv_i8(
                has_schema=has_schema,
                kv_i8_override=kv_i8,
                require_ane_ring=req_ane_batch,
            )

            def _upfront_for(i_doc: int) -> list[int]:
                if resolved_grammars is not None:
                    gd = resolved_grammars[i_doc]
                    if gd is None:
                        return []
                    up_fn = getattr(gd, "upfront_ff_for_doc", None)
                    return list(up_fn(i_doc)) if callable(up_fn) else list(getattr(gd, "upfront_ff", ()))
                return list(grammar.upfront_ff) if grammar is not None else []

            upfront_by_doc = [_upfront_for(i) for i in range(len(prompts))]
            bos_id = int(self.tokenizer.bos_token_id)
            prompt_ids_list = [x if (x or upfront_by_doc[i]) else [bos_id] for i, x in enumerate(prompt_ids_list)]

            # Longest shared prompt prefix across batch (`KV_sys` reuse + ANE chunking)
            lcp = min(len(x) for x in prompt_ids_list)
            for k in range(lcp):
                t0_k = prompt_ids_list[0][k]
                if any(x[k] != t0_k for x in prompt_ids_list[1:]):
                    lcp = k
                    break
            # Always keep >= 1 token per suffix so `LastTok` has an input token
            min_raw_len = min(len(x) for x in prompt_ids_list)
            has_empty_upfront = any(not u for u in upfront_by_doc)
            if has_empty_upfront and lcp >= min_raw_len:
                lcp = max(0, min_raw_len - 1)
            # Align B=1 GPU lcp to PrefixTree `chunk_tokens` boundary (or 0 when prefix tree
            # is disabled) so uncacheable `< chunk_tokens` tails run once inside slot prefill
            # instead of incurring a discarded `extend_prefix_kv` pass + 1-token `LastTok` pass.
            if len(prompt_ids_list) == 1 and bool(getattr(self, "_align_b1_lcp", True)):
                if self._can_use_prefix_tree():
                    assert self.prefix_tree is not None
                    ct = int(self.prefix_tree.chunk_tokens)
                    if ct > 0:
                        lcp = (lcp // ct) * ct
                elif not (eff_mode == "hetero" and self.ane_available):
                    lcp = 0

            sys_ids = prompt_ids_list[0][:lcp]
            t_pkv0 = time.perf_counter()
            pkv = self._resolve_prefix_kv(sys_ids, sightings=len(prompts), profile=eff_profile)
            pkv_sec = time.perf_counter() - t_pkv0
            prefix_stats = dict(getattr(self, "_last_prefix_stats", {}))
            full_prompts = [x + upfront_by_doc[i] for i, x in enumerate(prompt_ids_list)]
            suf_all = [x[lcp:] + upfront_by_doc[i] for i, x in enumerate(prompt_ids_list)]

            n_docs = len(prompts)
            max_suf = max(len(s) for s in suf_all)
            min_swa = _next_pow2(max(512, int(getattr(self.model, "window_size", 512))))
            ring_for_batch = self._maybe_get_ane_ring(
                sys_ids,
                pkv,
                suf_all,
                use_ane_ring=use_ane_ring,
                kv_i8=eff_kv_i8,
                ane_cohort_size=ane_cohort_size,
                mode=eff_mode,
            )
            use_ane, wave_bs = select_execution_plan(
                eff_mode,
                self.ane_available,
                lcp,
                max_suf,
                n_docs,
                batch_size,
                max_b_slots=int(getattr(self, "default_max_b_slots", 256)),
            )
            if ring_for_batch is not None:
                use_ane = False
            waves = [list(range(i0, min(n_docs, i0 + wave_bs))) for i0 in range(0, n_docs, wave_bs)]

            all_gen_toks: list[list[int]] = [[] for _ in range(n_docs)]
            all_telemetry: list[list[dict[str, float]] | None] = [None for _ in range(n_docs)]
            tot_pre_sec = 0.0
            tot_dec_sec = 0.0
            tot_out_toks = 0
            tot_ff_toks = 0
            any_spec_used = False
            rolling_used = False
            used_ane_ring_flag = False
            actual_kv_i8_used = False
            roll_valid_schemas: list[bool] | None = None
            extra_roll_stats: dict[str, Any] = {}

            def _decode_wave(w_indices: list[int], lg0: mx.array, ob0: mx.array, cache: dict[str, Any]) -> dict[str, Any]:
                nonlocal any_spec_used
                Bw = len(w_indices)
                mtp_drafter = self._maybe_ensure_mtp_drafter(
                    use_ane=use_ane,
                    batch_w=Bw,
                    temperature=temperature,
                    speculative=eff_spec,
                    has_grammar=(grammar is not None),
                )
                if mtp_drafter is not None:
                    any_spec_used = True
                    return run_decode_mtp(
                        self.model,
                        mtp_drafter,
                        self.tokenizer.stop_token_ids,
                        grammar,
                        lg0,
                        ob0,
                        cache,
                        Bw,
                        max_tokens=max_tokens,
                        draft_k=getattr(self, "mtp_draft_k", None),
                        enable_ff_jump=enable_ff_jump,
                        doc_prompts=[full_prompts[idx] for idx in w_indices],
                        doc_indices=w_indices,
                        apple10_nax=self._engine_apple10_nax(),
                        decode_fn=self._loop_decode_fn(),
                    )
                use_spec = (
                    False
                    if getattr(self, "mtp_drafter", None) is not None
                    else should_use_speculative(eff_spec, use_ane, Bw, temperature)
                )
                if use_spec:
                    any_spec_used = True
                    w_prompts = [full_prompts[idx] for idx in w_indices]
                    return run_decode_prompt_lookup(
                        self.model,
                        self.tokenizer.stop_token_ids,
                        grammar,
                        lg0,
                        ob0,
                        cache,
                        w_prompts,
                        Bw,
                        max_tokens=max_tokens,
                        enable_ff_jump=enable_ff_jump,
                        decode_fn=self._loop_decode_fn(),
                    )
                dec_res = run_decode_batch(
                    self.model,
                    self.tokenizer.stop_token_ids,
                    grammar,
                    lg0,
                    ob0,
                    cache,
                    Bw,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    compact=compact,
                    tail_handoff_b=0 if eff_spec is False else 4,
                    doc_prompts=[suf_all[idx] for idx in w_indices],
                    enable_ff_jump=enable_ff_jump,
                    decode_fn=self._loop_decode_fn(),
                )
                if dec_res.get("used_speculative"):
                    any_spec_used = True
                return dec_res

            _apple10_nax = self._engine_apple10_nax()
            _can_slot_mtp = hasattr(self.model, "make_slot_cache") and hasattr(
                self.model, "prefill_slots_lazy_lg"
            )

            def _should_enter_mtp_spec_waves() -> bool:
                if ring_for_batch is not None or collect_telemetry or collect_valid_lse:
                    return False
                if eff_spec_mode == "suffix":
                    return should_use_speculative(eff_spec, False, min(n_docs, wave_bs), temperature)
                has_any_grammar = (grammar is not None) or (resolved_grammars is not None)
                mtp_gate = should_use_mtp_drafter(
                    True if self._has_mtp_drafter_candidate() else None,
                    False,
                    min(n_docs, wave_bs),
                    temperature,
                    speculative=eff_spec,
                    apple10_nax=_apple10_nax,
                    has_grammar=has_any_grammar,
                )
                if resolved_grammars is not None:
                    if not mtp_gate or not _can_slot_mtp:
                        return False
                    return (
                        self._maybe_ensure_mtp_drafter(
                            use_ane=False,
                            batch_w=min(n_docs, wave_bs),
                            temperature=temperature,
                            speculative=eff_spec,
                            has_grammar=True,
                        )
                        is not None
                    )
                if getattr(self, "mtp_drafter", None) is not None and not mtp_gate:
                    return False
                return mtp_gate or should_use_speculative(eff_spec, False, min(n_docs, wave_bs), temperature)

            if use_ane and resolved_grammars is None and ring_for_batch is None:
                self._b1_slot_cache_buf = None
                ane_worker = self._get_ane_worker(sys_ids, pkv)
                ane_cur = ane_worker.run_wave_cpu_ane([suf_all[i] for i in waves[0]])
                for w_idx, w_docs in enumerate(waves):
                    Bw = len(w_docs)
                    sufs_w = [suf_all[i] for i in w_docs]
                    cap_full = max(max(len(s) for s in sufs_w) + max_tokens + 64, 128)
                    wave_swa_cap = max(
                        min_swa,
                        512 if (eff_spec is False or cap_full <= self.model.window_size) else 1024,
                    )
                    cache = self.model.make_batch_cache(
                        pkv, batch_size=Bw, doc_cap_full=cap_full, swa_ring_cap=wave_swa_cap
                    )

                    tp0 = time.perf_counter()
                    lg0, ob0, _, _, _ = ingest_ane_finish_tail_and_last(self.model, cache, sufs_w, ane_cur, lcp)
                    tot_pre_sec += time.perf_counter() - tp0

                    # Overlap next wave's CPU+ANE prefill concurrently while GPU decodes current wave!
                    next_box: dict[str, Any] = {}
                    next_err: list[BaseException] = []
                    t_bg: threading.Thread | None = None
                    if w_idx + 1 < len(waves):
                        nxt_docs = waves[w_idx + 1]
                        nxt_sufs = [suf_all[i] for i in nxt_docs]

                        def _run_next() -> None:
                            try:
                                next_box.update(ane_worker.run_wave_cpu_ane(nxt_sufs))
                            except BaseException as exc:
                                next_err.append(exc)

                        t_bg = threading.Thread(target=_run_next, daemon=True)
                        t_bg.start()

                    dec_res = _decode_wave(w_docs, lg0, ob0, cache)
                    tot_dec_sec += dec_res["decode_sec"]
                    tot_out_toks += dec_res["tot_out_tok"]
                    tot_ff_toks += dec_res["ff_tokens"]
                    for r, doc_i in enumerate(w_docs):
                        all_gen_toks[doc_i] = dec_res["gen_toks"][r]

                    del cache
                    self._maybe_reclaim_wave_memory(
                        batch_w=Bw,
                        n_docs=n_docs,
                        cap_full=cap_full,
                        prompt_tokens=sum(len(prompt_ids_list[d]) for d in w_docs),
                        clear_mlx_on_small_batch=True,
                    )

                    if t_bg is not None:
                        t_wait0 = time.perf_counter()
                        t_bg.join()
                        tot_pre_sec += time.perf_counter() - t_wait0
                        if next_err:
                            raise next_err[0]
                        ane_cur = next_box
            elif _should_enter_mtp_spec_waves():
                can_slot_mtp = _can_slot_mtp
                wave_valid_schemas: list[bool | None] = [None] * n_docs
                for w_docs in waves:
                    Bw = len(w_docs)
                    sufs_w = [suf_all[i] for i in w_docs]
                    w_doc_grammars = (
                        [resolved_grammars[d] for d in w_docs] if resolved_grammars is not None else None
                    )
                    has_wave_grammar = (grammar is not None) or (
                        w_doc_grammars is not None and any(g is not None for g in w_doc_grammars)
                    )
                    cap_full = max(max(len(s) for s in sufs_w) + max_tokens + 64, 128)
                    mtp_drafter_w = (
                        None
                        if eff_spec_mode == "suffix"
                        else self._maybe_ensure_mtp_drafter(
                            use_ane=False,
                            batch_w=Bw,
                            temperature=temperature,
                            speculative=eff_spec,
                            has_grammar=has_wave_grammar,
                        )
                    )
                    reusable_b1_cache = False
                    if mtp_drafter_w is not None and can_slot_mtp and should_use_suffix_mtp_cascade_b1(
                        self.model,
                        batch_w=Bw,
                        use_ane=use_ane,
                        temperature=temperature,
                        speculative=eff_spec,
                        mtp_drafter_active=True,
                        speculative_mode=eff_spec_mode,
                        has_session_context=has_session_ctx,
                    ):
                        any_spec_used = True
                        actual_kv_i8_used = eff_kv_i8
                        eff_drafter, keep_sess = self._resolve_session_suffix_drafter(
                            session_drafter=session_drafter,
                            session_id=session_id,
                        )
                        spec_swa_cap = max(
                            min_swa,
                            compute_safe_spec_swa_ring_cap(
                                int(getattr(self.model, "window_size", 512)), max_draft_k=7
                            ),
                        )
                        cache = self._acquire_b1_slot_cache(
                            pkv,
                            doc_cap_full=cap_full,
                            swa_ring_cap=spec_swa_cap,
                            kv_i8=eff_kv_i8,
                            drain_slack=32,
                            kv_sketch_k=getattr(self, "kv_sketch_k", None),
                            kv_sketch_min_seq_len=getattr(self, "kv_sketch_min_seq_len", None),
                        )
                        reusable_b1_cache = True
                        tp0 = time.perf_counter()
                        x0, am0, next_offs = self.model.prefill_slots_lazy_lg(
                            sufs_w,
                            [0],
                            cache,
                            group_size=8,
                            return_logits=False,
                        )
                        ob0 = mx.array(next_offs, dtype=mx.int32)
                        tot_pre_sec += time.perf_counter() - tp0
                        doc_g = w_doc_grammars[0] if w_doc_grammars is not None else grammar
                        dec_res = run_decode_suffix_mtp_cascade_b1(
                            self.model,
                            self.tokenizer.stop_token_ids,
                            doc_g,
                            x0,
                            am0,
                            ob0,
                            cache,
                            full_prompts[w_docs[0]],
                            suffix_drafter=eff_drafter,
                            mtp_drafter=mtp_drafter_w,
                            max_tokens=max_tokens,
                            max_verify_tokens=8,
                            mtp_draft_k=getattr(self, "mtp_draft_k", None),
                            hysteresis_k0=eff_hysteresis_k0,
                            enable_ff_jump=enable_ff_jump,
                            preserve_session=keep_sess,
                            apple10_nax=_apple10_nax,
                            decode_fn=self._loop_decode_fn(),
                        )
                    elif mtp_drafter_w is not None and can_slot_mtp:
                        any_spec_used = True
                        actual_kv_i8_used = eff_kv_i8
                        mtp_swa_cap = max(min_swa, 1024 if cap_full > self.model.window_size else min_swa)
                        if Bw == 1:
                            cache = self._acquire_b1_slot_cache(
                                pkv,
                                doc_cap_full=cap_full,
                                swa_ring_cap=mtp_swa_cap,
                                kv_i8=eff_kv_i8,
                                drain_slack=16,
                                kv_sketch_k=getattr(self, "kv_sketch_k", None),
                                kv_sketch_min_seq_len=getattr(self, "kv_sketch_min_seq_len", None),
                            )
                            reusable_b1_cache = True
                        else:
                            self._b1_slot_cache_buf = None
                            cache = self.model.make_slot_cache(
                                pkv,
                                batch_size=Bw,
                                doc_cap_full=cap_full,
                                swa_ring_cap=mtp_swa_cap,
                                kv_i8=eff_kv_i8,
                                kv_sketch_k=getattr(self, "kv_sketch_k", None),
                                kv_sketch_min_seq_len=getattr(self, "kv_sketch_min_seq_len", None),
                            )
                        tp0 = time.perf_counter()
                        x_or_lg0, am0, next_offs = self.model.prefill_slots_lazy_lg(
                            sufs_w,
                            list(range(Bw)),
                            cache,
                            group_size=8 if Bw <= 32 else 16,
                            return_logits=has_wave_grammar,
                        )
                        ob0 = mx.array(next_offs, dtype=mx.int32)
                        tot_pre_sec += time.perf_counter() - tp0
                        dec_res = run_decode_mtp(
                            self.model,
                            mtp_drafter_w,
                            self.tokenizer.stop_token_ids,
                            grammar,
                            x_or_lg0,
                            ob0,
                            cache,
                            Bw,
                            max_tokens=max_tokens,
                            draft_k=getattr(self, "mtp_draft_k", None),
                            enable_ff_jump=enable_ff_jump,
                            init_am=am0,
                            per_doc_grammars=w_doc_grammars,
                            doc_prompts=[full_prompts[d] for d in w_docs],
                            doc_indices=w_docs,
                            apple10_nax=_apple10_nax,
                            decode_fn=self._loop_decode_fn(),
                        )
                    elif should_use_session_suffix_b1(
                        self.model,
                        batch_w=Bw,
                        use_ane=use_ane,
                        temperature=temperature,
                        speculative=eff_spec,
                        mtp_drafter_active=False,
                    ):
                        any_spec_used = True
                        actual_kv_i8_used = eff_kv_i8
                        eff_drafter, keep_sess = self._resolve_session_suffix_drafter(
                            session_drafter=session_drafter,
                            session_id=session_id,
                        )
                        spec_swa_cap = max(
                            min_swa,
                            compute_safe_spec_swa_ring_cap(
                                int(getattr(self.model, "window_size", 512)), max_draft_k=7
                            ),
                        )
                        cache = self._acquire_b1_slot_cache(
                            pkv,
                            doc_cap_full=cap_full,
                            swa_ring_cap=spec_swa_cap,
                            kv_i8=eff_kv_i8,
                            drain_slack=32,
                            kv_sketch_k=getattr(self, "kv_sketch_k", None),
                            kv_sketch_min_seq_len=getattr(self, "kv_sketch_min_seq_len", None),
                        )
                        reusable_b1_cache = True
                        tp0 = time.perf_counter()
                        x0, am0, next_offs = self.model.prefill_slots_lazy_lg(
                            sufs_w,
                            [0],
                            cache,
                            group_size=8,
                            return_logits=False,
                        )
                        ob0 = mx.array(next_offs, dtype=mx.int32)
                        tot_pre_sec += time.perf_counter() - tp0
                        doc_g = w_doc_grammars[0] if w_doc_grammars is not None else grammar
                        dec_res = run_decode_session_suffix_b1(
                            self.model,
                            self.tokenizer.stop_token_ids,
                            doc_g,
                            x0,
                            ob0,
                            cache,
                            full_prompts[w_docs[0]],
                            init_am=am0,
                            max_tokens=max_tokens,
                            max_verify_tokens=8,
                            drafter=eff_drafter,
                            preserve_session=keep_sess,
                            enable_ff_jump=enable_ff_jump,
                            decode_fn=self._loop_decode_fn(),
                        )
                    else:
                        self._b1_slot_cache_buf = None
                        wave_swa_cap = max(
                            min_swa, 512 if cap_full <= self.model.window_size else 1024
                        )
                        cache = self.model.make_batch_cache(
                            pkv, batch_size=Bw, doc_cap_full=cap_full, swa_ring_cap=wave_swa_cap
                        )
                        tp0 = time.perf_counter()
                        lg0, ob0 = self.model.prefill_suffix_batch(
                            sufs_w,
                            cache,
                            group_size=8 if Bw <= 32 else 16,
                            apply_softcap=True,
                        )
                        tot_pre_sec += time.perf_counter() - tp0
                        dec_res = _decode_wave(w_docs, lg0, ob0, cache)
                    tot_dec_sec += dec_res["decode_sec"]
                    tot_out_toks += dec_res["tot_out_tok"]
                    tot_ff_toks += dec_res["ff_tokens"]
                    if "ff_jump_steps" in dec_res:
                        extra_roll_stats["ff_jump_steps"] = extra_roll_stats.get("ff_jump_steps", 0) + int(
                            dec_res.get("ff_jump_steps", 0)
                        )
                        extra_roll_stats["ff_jump_tokens"] = extra_roll_stats.get("ff_jump_tokens", 0) + int(
                            dec_res.get("ff_jump_tokens", 0)
                        )
                    if dec_res.get("speculative_backend") == "mtp":
                        extra_roll_stats["speculative_backend"] = "mtp"
                        extra_roll_stats["mtp_rounds"] = extra_roll_stats.get("mtp_rounds", 0) + int(
                            dec_res.get("mtp_rounds", 0)
                        )
                        extra_roll_stats["mtp_accepted"] = extra_roll_stats.get("mtp_accepted", 0) + int(
                            dec_res.get("mtp_accepted", 0)
                        )
                        extra_roll_stats["mtp_proposed"] = extra_roll_stats.get("mtp_proposed", 0) + int(
                            dec_res.get("mtp_proposed", 0)
                        )
                        extra_roll_stats["mtp_accept_rate"] = extra_roll_stats["mtp_accepted"] / max(
                            extra_roll_stats["mtp_proposed"], 1
                        )
                    elif dec_res.get("speculative_backend") == "suffix_mtp_cascade":
                        extra_roll_stats["speculative_backend"] = "suffix_mtp_cascade"
                        extra_roll_stats["k0_steps"] = extra_roll_stats.get("k0_steps", 0) + int(
                            dec_res.get("k0_steps", 0)
                        )
                        extra_roll_stats["suffix_verify_calls"] = extra_roll_stats.get(
                            "suffix_verify_calls", 0
                        ) + int(dec_res.get("suffix_verify_calls", 0))
                        extra_roll_stats["mtp_verify_calls"] = extra_roll_stats.get(
                            "mtp_verify_calls", 0
                        ) + int(dec_res.get("mtp_verify_calls", 0))
                        extra_roll_stats["mtp_rounds"] = extra_roll_stats.get("mtp_rounds", 0) + int(
                            dec_res.get("mtp_rounds", 0)
                        )
                        extra_roll_stats["suffix_proposed"] = extra_roll_stats.get(
                            "suffix_proposed", 0
                        ) + int(dec_res.get("suffix_proposed", 0))
                        extra_roll_stats["suffix_accepted"] = extra_roll_stats.get(
                            "suffix_accepted", 0
                        ) + int(dec_res.get("suffix_accepted", 0))
                        extra_roll_stats["mtp_proposed"] = extra_roll_stats.get("mtp_proposed", 0) + int(
                            dec_res.get("mtp_proposed", 0)
                        )
                        extra_roll_stats["mtp_accepted"] = extra_roll_stats.get("mtp_accepted", 0) + int(
                            dec_res.get("mtp_accepted", 0)
                        )
                        extra_roll_stats["mtp_accept_rate"] = extra_roll_stats["mtp_accepted"] / max(
                            extra_roll_stats["mtp_proposed"], 1
                        )
                        extra_roll_stats["spec_verify_calls"] = (
                            extra_roll_stats["suffix_verify_calls"] + extra_roll_stats["mtp_verify_calls"]
                        )
                        extra_roll_stats["transitions_suffix_to_mtp"] = extra_roll_stats.get(
                            "transitions_suffix_to_mtp", 0
                        ) + int(dec_res.get("transitions_suffix_to_mtp", 0))
                        extra_roll_stats["transitions_mtp_to_suffix"] = extra_roll_stats.get(
                            "transitions_mtp_to_suffix", 0
                        ) + int(dec_res.get("transitions_mtp_to_suffix", 0))
                        extra_roll_stats["mtp_breaker_tripped"] = bool(
                            extra_roll_stats.get("mtp_breaker_tripped", False)
                            or dec_res.get("mtp_breaker_tripped", False)
                        )
                        extra_roll_stats["max_lq_observed"] = max(
                            int(extra_roll_stats.get("max_lq_observed", 1)),
                            int(dec_res.get("max_lq_observed", 1)),
                        )
                        extra_roll_stats["suffix_memory_bytes"] = int(
                            dec_res.get("suffix_memory_bytes", 0)
                        )
                    elif dec_res.get("speculative_backend") == "session_suffix_linear":
                        extra_roll_stats["speculative_backend"] = "session_suffix_linear"
                        extra_roll_stats["k0_steps"] = extra_roll_stats.get("k0_steps", 0) + int(
                            dec_res.get("k0_steps", 0)
                        )
                        extra_roll_stats["spec_verify_calls"] = extra_roll_stats.get(
                            "spec_verify_calls", 0
                        ) + int(dec_res.get("spec_verify_calls", 0))
                        extra_roll_stats["suffix_memory_bytes"] = int(
                            dec_res.get("suffix_memory_bytes", 0)
                        )
                    w_valids = dec_res.get("valid_schemas")
                    for r, doc_i in enumerate(w_docs):
                        all_gen_toks[doc_i] = dec_res["gen_toks"][r]
                        if w_valids is not None:
                            wave_valid_schemas[doc_i] = bool(w_valids[r])
                    if reusable_b1_cache:
                        self._release_b1_slot_cache(cache)
                    del cache
                    self._maybe_reclaim_wave_memory(
                        batch_w=Bw,
                        n_docs=n_docs,
                        cap_full=cap_full,
                        prompt_tokens=sum(len(prompt_ids_list[d]) for d in w_docs),
                        clear_mlx_on_small_batch=True,
                    )
                if all(v is not None for v in wave_valid_schemas):
                    roll_valid_schemas = [bool(v) for v in wave_valid_schemas]
            else:
                self._b1_slot_cache_buf = None
                rolling_used = True
                actual_kv_i8_used = eff_kv_i8
                roll_slots = max(1, wave_bs)
                roll_swa_cap = max(
                    min_swa,
                    1024
                    if (
                        enable_ff_jump
                        and n_docs <= 4
                        and (max_suf + max_tokens + 64) > self.model.window_size
                    )
                    else 512,
                )
                roll_extra_kw: dict[str, Any] = {}
                if collect_telemetry or collect_valid_lse:
                    roll_extra_kw["collect_telemetry"] = bool(collect_telemetry)
                    roll_extra_kw["collect_valid_lse"] = bool(collect_valid_lse)
                if getattr(self, "kv_sketch_k", None) is not None:
                    roll_extra_kw["kv_sketch_k"] = getattr(self, "kv_sketch_k", None)
                    roll_extra_kw["kv_sketch_min_seq_len"] = getattr(self, "kv_sketch_min_seq_len", None)
                roll_res = run_decode_rolling(
                    self.model,
                    self.tokenizer.stop_token_ids,
                    grammar,
                    pkv,
                    suf_all,
                    max_tokens=max_tokens,
                    b_slots=roll_slots,
                    swa_ring_cap=roll_swa_cap,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    kv_i8=eff_kv_i8,
                    per_doc_grammars=resolved_grammars,
                    use_ane_ring=use_ane_ring if ring_for_batch is not None else False,
                    ane_ring=ring_for_batch,
                    ane_cohort_size=ane_cohort_size,
                    enable_ff_jump=enable_ff_jump,
                    ane_ring_variant=self._effective_ane_ring_variant(),
                    decode_fn=self._loop_decode_fn(),
                    **roll_extra_kw,
                )
                all_gen_toks = roll_res["gen_toks"]
                roll_telem = roll_res.get("telemetry")
                if roll_telem is not None:
                    for idx_t in range(min(n_docs, len(roll_telem))):
                        all_telemetry[idx_t] = roll_telem[idx_t]
                roll_valid_schemas = roll_res.get("valid_schemas")
                tot_pre_sec = roll_res["prefill_sec"]
                tot_dec_sec = roll_res["decode_sec"]
                tot_out_toks = roll_res["tot_out_tok"]
                tot_ff_toks = roll_res["ff_tokens"]
                used_ane_ring_flag = bool(roll_res.get("used_ane_ring", False))
                extra_roll_stats = {
                    "llm_steps": roll_res["llm_steps"],
                    "ff_early14_steps": roll_res["ff_early14_steps"],
                    "ff_jump_steps": int(roll_res.get("ff_jump_steps", 0)),
                    "ff_jump_tokens": int(roll_res.get("ff_jump_tokens", 0)),
                    "mask_fallbacks": roll_res["mask_fallbacks"],
                    "used_ane_ring": used_ane_ring_flag,
                    "ane_cohorts": int(roll_res.get("ane_cohorts", 0)),
                    "ane_busy_sec": float(roll_res.get("ane_busy_sec", 0.0)),
                    "ane_nan_fallbacks": int(roll_res.get("ane_nan_fallbacks", 0)),
                    "gpu_boot_cohorts": int(roll_res.get("gpu_boot_cohorts", 0)),
                }
                if roll_res.get("used_speculative"):
                    any_spec_used = True
                self._maybe_reclaim_wave_memory(
                    batch_w=roll_slots,
                    n_docs=n_docs,
                    cap_full=max_suf + max_tokens + 64,
                    prompt_tokens=sum(len(x) for x in prompt_ids_list),
                    clear_mlx_on_small_batch=False,
                )

            items: list[GenerationItem] = []
            valid_json_cnt = 0
            valid_schema_cnt = 0
            for idx in range(n_docs):
                g_toks = all_gen_toks[idx]
                doc_g = resolved_grammars[idx] if resolved_grammars is not None else grammar
                full_out_ids = upfront_by_doc[idx] + g_toks
                txt, reasoning_text, _ = _decode_answer_and_reasoning(self.tokenizer, full_out_ids)
                parsed = None
                is_json = False
                is_schema = doc_g is None
                try:
                    parsed = json.loads(txt)
                    is_json = True
                    valid_json_cnt += 1
                except Exception:
                    pass
                if doc_g is not None:
                    if roll_valid_schemas is not None:
                        is_schema = bool(roll_valid_schemas[idx])
                    else:
                        is_schema = bool(doc_g.validate_token_sequence(full_out_ids))
                if is_schema:
                    valid_schema_cnt += 1
                finish_reason = "length" if len(g_toks) >= max_tokens and not (doc_g is not None and is_schema) else "stop"
                items.append(
                    GenerationItem(
                        text=txt,
                        parsed=parsed,
                        token_ids=full_out_ids,
                        prompt_tokens=len(prompt_ids_list[idx]),
                        completion_tokens=len(full_out_ids),
                        valid_json=is_json,
                        valid_schema=is_schema,
                        finish_reason=finish_reason,
                        telemetry=all_telemetry[idx],
                        reasoning=reasoning_text,
                    )
                )

            elapsed = time.perf_counter() - t_all0
            prompt_tok_tot = sum(len(x) for x in prompt_ids_list)
            peak_gb = mx.get_peak_memory() / (1024**3)
            stats = {
                "mode_requested": eff_mode,
                "mode_used": "hetero_ane_gpu" if (use_ane or used_ane_ring_flag) else "gpu",
                "rolling": rolling_used,
                "kv_i8": actual_kv_i8_used,
                "speculative": any_spec_used,
                "docs": n_docs,
                "waves": 1 if rolling_used else len(waves),
                "lcp": lcp,
                "prefix_cache_hit": bool(prefix_stats.get("hit", False)),
                "prefix_reused_tokens": int(prefix_stats.get("reused_tokens", 0)),
                "prefix_kv_sec": pkv_sec,
                "prompt_tokens": prompt_tok_tot,
                "completion_tokens": tot_out_toks,
                "ff_tokens": tot_ff_toks,
                "prefill_sec": tot_pre_sec,
                "decode_sec": tot_dec_sec,
                "elapsed_sec": elapsed,
                "decode_tok_s": tot_out_toks / max(tot_dec_sec, 1e-9),
                "total_tok_s": (prompt_tok_tot + tot_out_toks) / max(elapsed, 1e-9),
                "docs_per_sec": n_docs / max(elapsed, 1e-9),
                "valid_json_count": valid_json_cnt,
                "valid_schema_count": valid_schema_cnt,
                "peak_gb": peak_gb,
                **extra_roll_stats,
            }
            pds = getattr(self, "prefix_disk_store", None)
            if pds is None and getattr(self, "prefix_tree", None) is not None:
                pds = getattr(self.prefix_tree, "disk_store", None)
            if pds is not None:
                stats["prefix_disk"] = pds.stats()
            if n_docs >= 8 and mx.get_cache_memory() > (256 << 20):
                mx.clear_cache()
            return GenerationBatchResult(items=items, stats=stats)
