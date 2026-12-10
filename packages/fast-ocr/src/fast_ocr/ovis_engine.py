"""Zero-training Qwen3.5 VLM OCR engine (`OvisOCR3`, `OvisOCR2`, `NuExtract3`) built on `fast-qwen3`."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import AbstractSet, Any, Callable, Iterator, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from fast_shared.grammar import (
    GrammarHelper,
    ZeroCloneGaaDSpeculativeVerifier,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    _effective_rollback_cap,
    _token_tail_repeat_4gram_rate,
    detect_catastrophic_token_loop,
    normalize_json_schema,
    rollback_matcher_exact,
    safe_argmax_1d,
    sample_unconstrained,
    supports_deep_copy,
    supports_zero_clone_rollback,
    take_ff_prefix,
)
try:
    from fast_shared.grammar import _effective_rollback_cap
except ImportError:  # pragma: no cover
    def _effective_rollback_cap(_matcher: Any, requested_cap: int) -> int:
        return max(0, int(requested_cap))
from fast_shared.pld_drafter import (
    _matcher_has_any_pruned_token as _shared_matcher_has_any_pruned_token,
    filter_drafts_with_grammar,
)
from fast_shared.suffix_drafter import SessionSuffixTree
from fast_shared.kv_quant import KVMode, normalize_kv_mode
from fast_qwen3.kernels import gpu_argmax_conf, gpu_argmax_nan, stats_to_logprob_margin
from fast_qwen3.model import DeltaSlotCache, FastQwen3Model, GrowingKVCache, Qwen3Config
from fast_qwen3.mtp_drafter import verify_draft_sequence_b1
from fast_qwen3.multimodal_batch import (
    _make_hybrid_cache,
    _make_loop_decode_fn,
    batched_multimodal_generate,
    compute_safe_white_patch_keep_mask,
    host_phys_memory_gb,
)
from fast_qwen3.tokenizer import ENDOFTEXT, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, FastQwen3Tokenizer, QwenVocabRemapper

from .apple_vision import AppleVisionOCR, deskew_document_image, normalize_deskew_mode
from .markdown_struct import (
    DynamicTableRowGrammar,
    canonicalize_markdown,
    extract_and_strip_bbox_img_tags,
    validate_markdown,
)
from .mrope import compute_mrope_positions, precompute_mrope_trig
from .numeric_recovery import (
    align_json_values_to_lines,
    check_zoom_append_guard,
    compute_missing_numeric_crop_boxes_px,
    find_filtered_missing_numbers,
    find_recovered_numbers,
    should_trigger_confidence_zoom,
)
from .paths import (
    DEFAULT_OVIS_GFM_REPO,
    DEFAULT_OVIS_REPO,
    OCR_MODEL_PRESETS,
    OCR_PRESET_FALLBACKS,
    SCRIPT_HEAD_LEAD_FILENAME,
    _find_local_hf_snapshot,
    resolve_ocr_model_dir,
    resolve_v7final_local_dir,
)
from .pld_drafter import OCRPLDDrafter
from .preprocess import (
    build_qwen_vision_inputs,
    crop_to_ink,
    load_image,
    normalize_faded_scan_image,
    render_pdf_pages,
    rotate_image_cw,
    smart_resize_qwen,
    strip_running_headers_footers,
)
from .table_qa import (
    audit_table_alignment,
    detect_row_alignment_drift,
    detect_vertical_split_tables,
    parse_tables_from_text,
    recover_truncated_table_amounts,
)
from .region_router import (
    REGION_CROP_MIN_PIXELS,
    build_ordered_pld_corpus,
    compute_adaptive_max_pixels,
    compute_adaptive_min_pixels,
)
from .types import (
    DEFAULT_TABLE_MODE,
    LogprobConfidence,
    MarkdownTableMode,
    MarkdownValidation,
    OCRResult,
    OCRTimings,
    OutputFormat,
    SpeculativeMode,
    ZoomRecoverMode,
    coerce_zoom_recover_setting,
    normalize_zoom_recover_mode,
    summarize_logprob_confidence,
)
from .vision import FastQwen35VisionModel

DEFAULT_OVIS_PROMPT: str = (
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single Markdown document. For charts or images, represent them using an HTML image tag: "
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are '
    "bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: "
    "<table>...</table>. Transcribe all other text as standard Markdown. "
    "Preserve the original text without translation or paraphrasing."
)

DEFAULT_GFM_STRICT_PROMPT: str = (
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single GitHub-Flavored Markdown document. Format every table strictly as a standard GFM pipe table "
    "(| col1 | col2 |). Format formulas as LaTeX. Preserve all original text and numbers verbatim."
)


def build_ovis_prompt_parts(
    instruction: str,
    *,
    prompt_first: bool = False,
) -> tuple[str, str]:
    """Return `(prefix_before_image_tokens, suffix_after_image_tokens)` for OvisOCR.

    ``prompt_first=False`` (default) keeps legacy image-first order; ``prompt_first=True``
    (opt-in, ``fs-xzgh``) moves ``instruction`` ahead of ``<|vision_start|>`` so same-prompt /
    different-page batches share ``>=80%`` of instruction tokens as a common prefix.
    """
    if prompt_first:
        return (
            f"<|im_start|>user\n{instruction}\n<|vision_start|>",
            "<|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    return (
        "<|im_start|>user\n<|vision_start|>",
        f"<|vision_end|>\n{instruction}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )


def _default_instruction(strict_md: bool, table_mode: MarkdownTableMode) -> str:
    """Prompt when the caller gives none. The strict grammar is a GFM column lock, so it keeps its GFM prompt
    under the hybrid default and only an explicit html mode opts out (fs-i1hm: strict_markdown_grammar=True
    behaves as it did when gfm was the default)."""
    return DEFAULT_GFM_STRICT_PROMPT if (strict_md and table_mode != "html") else DEFAULT_OVIS_PROMPT


_OCR_EXTRA_CHARS: str = (
    "\u2014\u2013\u201c\u201d\u2018\u2019\u2022\u00a7\u00b6\u00b0\u00b1\u00d7\u00f7\u20ac\u00a3\u00a5\u00a2\u00bd\u00bc\u00be\u00a9\u00ae\u2122\u2713\u2714\u2717\u2610\u2611"
    "\u2212\u2192\u2190\u2191\u2193\u2264\u2265\u2260\u2248\u221e\u221a\u2211\u222b\u2020\u2021\u2011"
    "\u03b1\u03b2\u03b3\u03b4\u03b5\u03b6\u03b7\u03b8\u03bb\u03bc\u03bd\u03be\u03c0\u03c1\u03c3\u03c4\u03c6\u03c7\u03c8\u03c9\u0394\u0398\u039b\u039e\u03a0\u03a3\u03a6\u03a8\u03a9"
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
)

_LATIN_LANG_CODES: frozenset[str] = frozenset({
    "en", "eng", "fr", "fra", "fre", "de", "deu", "ger", "es", "spa", "pt", "por",
    "it", "ita", "nl", "nld", "dut", "da", "dan", "sv", "swe", "no", "nob", "nno",
    "nb", "nn", "fi", "fin", "is", "isl", "pl", "pol", "cs", "ces", "cze", "sk",
    "slk", "slo", "sl", "slv", "hr", "hrv", "hu", "hun", "ro", "ron", "rum",
    "tr", "tur", "az", "aze", "et", "est", "lv", "lav", "lt", "lit", "ca", "cat",
    "eu", "eus", "gl", "glg", "ga", "gle", "cy", "cym", "mt", "mlt", "sq", "sqi",
    "id", "ind", "ms", "msa", "tl", "tgl", "sw", "swa", "af", "afr", "la", "lat",
    "latin", "latn",
})
_NON_LATIN_SCRIPTS: frozenset[str] = frozenset({
    "hans", "hant", "jpan", "kore", "arab", "cyrl", "deva", "grek", "hebr",
    "thai", "hang", "kana", "hira", "beng", "taml", "telu", "gujr", "guru",
    "knda", "mlym", "orya", "sinh", "mymr", "khmr", "laoo", "geor", "armn", "ethi",
})


def _attach_row_alignment_qa(
    metadata: dict[str, Any],
    *,
    rendered: str,
    vision_res: OCRResult | None,
    rot_cw: int,
    table_mode: MarkdownTableMode,
) -> None:
    """Attach explicit drift flags when rendered tables show row-alignment or amount-count drift."""
    drift_rot = ((int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360) if vision_res is not None else 0
    drift_issues = detect_row_alignment_drift(
        rendered,
        vision_res.lines if vision_res is not None else None,
        line_rotation_cw=drift_rot,
    )
    if not drift_issues:
        return
    metadata["table_row_alignment_drift"] = True
    metadata["table_row_alignment_qa"] = {
        "drift_detected": True,
        "issue_count": len(drift_issues),
        "table_mode": table_mode,
        "vision_anchored": bool(vision_res is not None and vision_res.lines),
        "issues": [iss.to_dict() for iss in drift_issues],
    }


def _render_postprocessed_markdown(
    raw_text: str,
    *,
    table_mode: MarkdownTableMode,
    strip_headers_footers: bool,
    vision_res: OCRResult | None,
    rot_cw: int,
    stripped_furniture: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]], MarkdownValidation]:
    """Canonicalize VLM output, extract figure bboxes before HF stripping, strip edge furniture, and validate."""
    rendered = canonicalize_markdown(raw_text, table_mode=table_mode)
    rendered, figure_boxes = extract_and_strip_bbox_img_tags(rendered)
    if strip_headers_footers:
        hf_rot = (
            ((int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360)
            if vision_res is not None
            else 0
        )
        rendered = strip_running_headers_footers(
            rendered,
            vision_lines=(vision_res.lines if vision_res is not None else None),
            line_rotation_cw=hf_rot,
            dropped=stripped_furniture,
        )
    validation = validate_markdown(rendered, allow_html_tables=(table_mode in ("html", "hybrid")))
    return rendered, figure_boxes, validation


def _languages_use_latin_only(languages: Sequence[str] | None) -> bool:
    """Return False when `languages` contains any non-Latin language or script tag."""
    if not languages:
        return True
    for raw in languages:
        tag = str(raw or "").strip().lower()
        if not tag:
            continue
        parts = [p for p in re.split(r"[-_]", tag) if p]
        if not parts:
            continue
        if "latn" in parts:
            continue
        if any(p in _NON_LATIN_SCRIPTS for p in parts):
            return False
        if parts[0] not in _LATIN_LANG_CODES:
            return False
    return True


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


def resolve_ovis_kv_mode(
    kv_i8: KVMode | bool | str,
    *,
    batch_size: int,
    alloc_ctx: int,
    host_mem_gb: float | None = None,
    head_dim: int = 256,
    apple10_nax: bool | None = None,
) -> KVMode:
    """Resolve KV cache precision for Ovis OCR, keeping NAX/medium batches on BF16 and guarding extreme pressure."""
    if isinstance(kv_i8, bool):
        return "q8" if kv_i8 else "bf16"
    raw_s = str(kv_i8).strip().lower()
    if raw_s != "auto":
        return normalize_kv_mode(kv_i8)
    if int(head_dim) % 64 != 0:
        return "bf16"
    host_gb = float(host_mem_gb) if host_mem_gb is not None else host_phys_memory_gb()
    is_nax = _host_supports_apple10_nax() if apple10_nax is None else bool(apple10_nax)
    bs = max(1, int(batch_size))
    ctx = max(1, int(alloc_ctx))
    if is_nax:
        # OvisOCR2 has only 6 Full-Attn KV layers (18 GDN): Apple10 NAX BF16 SDPA beats q4_quarot through L=5120 / B=64.
        if host_gb <= 28.0:
            if ctx >= 16384 or (bs * ctx) >= 262_144:
                return "q4_quarot"
        elif ctx >= 32768 or (bs * ctx) >= 524_288:
            return "q4_quarot"
        return "bf16"
    ctx_cutoff = 8192 if host_gb <= 28.0 else 16384
    pressure_cutoff = 262_144 if host_gb <= 28.0 else 524_288
    if ctx >= ctx_cutoff or (bs * ctx) >= pressure_cutoff:
        return "q4_quarot"
    return "bf16"


def resolve_ovis_gdn_state_mode(
    gdn_state_mode: str | None,
    *,
    batch_size: int,
    hidden_size: int,
    host_gb: float | None = None,
) -> str:
    """Resolve GDN state mode for Ovis OCR, keeping compact VLMs in `fp32` where RAM allows and `int8_ef4` otherwise.

    Preserves explicit caller overrides and non-`'auto'` `FAST_QWEN3_GDN_STATE_MODE` env overrides.
    Compact OCR VLMs (`~19 MB/slot` FP32 GDN state) keep exact `fp32` through `B <= 8` on all hosts
    and through `B <= 32` (`304-608 MiB`) on `>= 36 GB` UMA hosts; larger batches or larger models
    defer to `'auto'` (`int8_ef4` with Layer-0 FP32 protected when quantized, never silent `int8_blk32`).
    """
    raw = "" if gdn_state_mode is None else str(gdn_state_mode).strip()
    if raw and raw.lower() != "auto":
        return raw
    env_raw = os.environ.get("FAST_QWEN3_GDN_STATE_MODE", "").strip()
    if env_raw and env_raw.lower() != "auto":
        return env_raw
    b = max(1, int(batch_size))
    if int(hidden_size) <= 1536:
        if b <= 8:
            return "fp32"
        eff_host_gb = host_phys_memory_gb() if host_gb is None else float(host_gb)
        if eff_host_gb >= 36.0 and b <= 32:
            return "fp32"
    return "auto"


def _resolve_ovis_min_pixels(
    image_size: tuple[int, int],
    *,
    min_pixels: int | None,
    max_pixels: int | None,
    output_format: OutputFormat = "markdown",
    schema: Any = None,
) -> int:
    """Resolve `min_pixels` for ViT preprocessing, auto-upscaling compact Markdown tables (<150K px) when unpinned."""
    if min_pixels is not None:
        return max(1024, int(min_pixels))
    if max_pixels is None and output_format == "markdown" and schema is None:
        w, h = int(image_size[0]), int(image_size[1])
        area = w * h
        min_side = min(w, h)
        if 50_000 <= area < 150_000 and min_side >= 100 and (float(max(w, h)) / float(min_side)) <= 4.0:
            return 262_144
    return 65_536


def resolve_ocr_mlx_limits(
    *,
    host_mem_gb: float | None = None,
    metal_working_set_gb: float | None = None,
    memory_limit_gb: float | None = None,
    cache_limit_gb: float | None = None,
) -> tuple[int | None, int | None, Any | None]:
    """Compute recommended MLX memory and wired-cache byte limits for Apple Silicon OCR workloads."""
    from fast_shared.runtime_lessons import recommend_silicon_budget

    eff_host_gb = float(host_mem_gb) if host_mem_gb is not None else 0.0
    if eff_host_gb <= 0.0:
        try:
            from fast_shared.hw_check import probe_host_hardware

            hw = probe_host_hardware()
            raw_gb = hw.get("mem_gb") or (float(hw.get("mem_bytes", 0)) / float(1024**3))
            eff_host_gb = float(raw_gb or 0.0)
        except Exception:
            eff_host_gb = 0.0

    eff_metal_ws_gb = metal_working_set_gb
    if eff_metal_ws_gb is None:
        try:
            dev_info = mx.device_info()
            ws_bytes = float(dev_info.get("max_recommended_working_set_size") or 0.0)
            if ws_bytes > 0.0:
                eff_metal_ws_gb = ws_bytes / float(1024**3)
        except Exception:
            eff_metal_ws_gb = None

    budget = (
        recommend_silicon_budget(
            eff_host_gb,
            metal_working_set_gb=eff_metal_ws_gb,
            workload="extraction",
        )
        if eff_host_gb > 0.0
        else None
    )

    mem_gb = memory_limit_gb if memory_limit_gb is not None else (budget.memory_limit_gb if budget is not None else None)
    cache_gb = cache_limit_gb if cache_limit_gb is not None else (budget.cache_limit_gb if budget is not None else None)

    mem_bytes = int(round(float(mem_gb) * float(1024**3))) if (mem_gb is not None and float(mem_gb) > 0.0) else None
    cache_bytes = int(round(float(cache_gb) * float(1024**3))) if (cache_gb is not None and float(cache_gb) > 0.0) else None
    return mem_bytes, cache_bytes, budget


def _resolve_latin_only(latin_only: bool, vocab_size: int | None) -> bool:
    """An explicit pruned `vocab_size` only exists inside the Latin subset, so it implies `latin_only`."""
    return bool(latin_only) or vocab_size is not None


def build_ocr_vocab_subset(
    tokenizer: FastQwen3Tokenizer,
    *,
    full_vocab_size: int,
    special_ids: Sequence[int] = (),
    target_size: int | None = None,
    latin_only: bool = True,
    languages: Sequence[str] | None = None,
) -> QwenVocabRemapper | None:
    """Build a lossless OCR vocabulary subset preserving special tokens, HTML/LaTeX markup, and symbols.

    Returns `None` (keep full vocabulary) when `latin_only=False` or `languages` includes non-Latin scripts.
    """
    if not latin_only or not _languages_use_latin_only(languages):
        return None
    base = QwenVocabRemapper.build_ascii_latin_subset(
        tokenizer.backend_tokenizer,
        full_vocab_size=int(full_vocab_size),
        target_size=target_size,
    )
    if target_size is None:
        # Ensure explicit vision/ChatML specials & OCR symbols (bare and space-prefixed) are never dropped
        extra_keep: set[int] = {int(x) for x in base.new_to_old.tolist()}
        for sid in special_ids:
            if 0 <= int(sid) < int(full_vocab_size):
                extra_keep.add(int(sid))
        for sym in _OCR_EXTRA_CHARS:
            for cand in (sym, " " + sym):
                for tid in tokenizer.encode(cand, add_special_tokens=False):
                    if 0 <= int(tid) < int(full_vocab_size):
                        extra_keep.add(int(tid))
        for tok_str in (IM_START, IM_END, ENDOFTEXT, THINK_OPEN, THINK_CLOSE):
            tid = tokenizer.backend_tokenizer.token_to_id(tok_str)
            if tid is not None and 0 <= int(tid) < int(full_vocab_size):
                extra_keep.add(int(tid))
        if len(extra_keep) == base.vocab_size:
            return base
        return QwenVocabRemapper(np.array(sorted(extra_keep), dtype=np.int32), full_vocab_size=int(full_vocab_size))
    return base


_SCRIPT_HEAD_FALLBACK_MARGIN: float = 4.0


def _is_non_latin_script_char(ch: str) -> bool:
    """Return True for characters outside Latin, Latin Extended Additional, and math/symbol punctuation blocks."""
    o = ord(ch)
    if o < 0x0400:
        return False
    if (0x1E00 <= o <= 0x1EFF) or (0x2000 <= o <= 0x2BFF) or (0xFB00 <= o <= 0xFEFF):
        return False
    return True


def _is_hard_non_latin_script_char(ch: str) -> bool:
    """Return True for CJK, Kana, Hangul, Arabic, Hebrew, Indic, and other non-Cyrillic non-Latin scripts."""
    return _is_non_latin_script_char(ch) and not (0x0400 <= ord(ch) <= 0x052F)


def _has_non_latin_script(text: str) -> bool:
    """Return True if `text` contains non-Latin scripts while ignoring Latin Extended and symbol blocks."""
    return any(_is_non_latin_script_char(ch) for ch in (text or ""))


def should_use_latin_head_slice(
    vision_res: OCRResult | None,
    *,
    native_pdf_text: str | None = None,
    schema: Any = None,
    temperature: float = 0.0,
) -> bool:
    """Whitelist Latin leading-head routing only when Vision or native PDF proves confident ASCII/Latin text."""
    if schema is not None or float(temperature) > 0.0:
        return False
    if native_pdf_text and _has_non_latin_script(native_pdf_text):
        return False
    vis_txt = (vision_res.raw_text or vision_res.text or "") if vision_res is not None else ""
    if vis_txt and any(_is_hard_non_latin_script_char(ch) for ch in vis_txt):
        return False

    if native_pdf_text:
        non_ws = [c for c in native_pdf_text if not c.isspace()]
        if len(non_ws) >= 20:
            ascii_alnum = sum(1 for c in non_ws if ("a" <= c <= "z") or ("A" <= c <= "Z") or ("0" <= c <= "9"))
            if (ascii_alnum / float(len(non_ws))) >= 0.50:
                return True

    if vision_res is not None and vis_txt:
        non_ws = [c for c in vis_txt if not c.isspace()]
        if len(non_ws) >= 20:
            pa = getattr(vision_res, "analysis", None)
            mean_conf = (
                float(getattr(pa, "mean_confidence", 0.0) or 0.0)
                if pa is not None
                else (
                    float(np.mean([float(ln.confidence) for ln in vision_res.lines]))
                    if vision_res.lines
                    else 0.0
                )
            )
            if mean_conf >= 0.70:
                ascii_alnum = sum(1 for c in non_ws if ("a" <= c <= "z") or ("A" <= c <= "Z") or ("0" <= c <= "9"))
                cyrillic_cnt = sum(1 for c in non_ws if _is_non_latin_script_char(c))
                if (ascii_alnum / float(len(non_ws))) >= 0.65 and (cyrillic_cnt / float(len(non_ws))) <= 0.02:
                    return True
    return False


def _collect_raw_non_ascii_byte_indices(
    tokenizer: FastQwen3Tokenizer,
    perm_to_old: np.ndarray,
    leading_k: int,
) -> frozenset[int]:
    """Return permuted indices in `[0..leading_k)` whose standalone decode contains U+FFFD UTF-8 fragments."""
    out: list[int] = []
    for idx in range(int(leading_k)):
        orig_id = int(perm_to_old[idx])
        if "\ufffd" in tokenizer.decode([orig_id], skip_special_tokens=False):
            out.append(idx)
    return frozenset(out)


def compute_latin_leading_permutation(
    tokenizer: FastQwen3Tokenizer,
    vocab_size: int,
    special_ids: Sequence[int],
) -> tuple[np.ndarray, int] | None:
    """Return `(perm_to_old, k_latin)` for the leading Latin head slice, or `None` when not applicable.

    The x4v converter must produce bit-identical sidecar rows for the permutation this engine installs,
    so both call this one function.
    """
    lead_remap = build_ocr_vocab_subset(
        tokenizer,
        full_vocab_size=vocab_size,
        special_ids=tuple(special_ids),
        target_size=None,
        latin_only=True,
        languages=None,
    )
    if lead_remap is None or not (0 < lead_remap.vocab_size < int(vocab_size)):
        return None
    lat_keep = lead_remap.new_to_old
    k_raw = int(lat_keep.size)
    pad_n = (64 - (k_raw % 64)) % 64
    if k_raw + pad_n >= int(vocab_size):
        return None
    lat_set = set(int(x) for x in lat_keep.tolist())
    tail_ids = np.array(
        [i for i in range(int(vocab_size)) if i not in lat_set],
        dtype=np.int32,
    )
    perm_to_old = np.concatenate([lat_keep, tail_ids]).astype(np.int32)
    return perm_to_old, k_raw + pad_n


def script_head_perm_sha256(perm_to_old: np.ndarray) -> str:
    """SHA-256 over the little-endian int32 bytes of `perm_to_old`, used to pin sidecar rows to a permutation."""
    import hashlib

    arr = np.ascontiguousarray(np.asarray(perm_to_old, dtype="<i4"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def attach_script_head_lead_sidecar(
    lm: FastQwen3Model,
    model_dir: Path,
    perm_to_old: np.ndarray,
    k_latin: int,
) -> bool:
    """Attach the x4v W4 leading-slice sidecar to an installed `PermutedTiedEmbedding`, verifying its pins.

    A sidecar whose `k` or permutation hash does not match what this engine computed is staging drift:
    it is skipped with a warning and the engine keeps the base-precision slice views.
    """
    side = Path(model_dir) / SCRIPT_HEAD_LEAD_FILENAME
    if not side.is_file():
        return False
    import warnings

    try:
        tensors, meta = mx.load(str(side), return_metadata=True)
    except Exception as exc:
        warnings.warn(f"Failed to read {side.name}: {exc}; using base-precision head slice.", stacklevel=2)
        return False
    meta = meta or {}
    want_k = str(int(k_latin))
    want_hash = script_head_perm_sha256(perm_to_old)
    if meta.get("k") != want_k or meta.get("perm_sha256") != want_hash:
        warnings.warn(
            f"{side.name} pins k={meta.get('k')}, perm_sha256={str(meta.get('perm_sha256'))[:12]}... but this "
            f"engine computed k={want_k}, perm_sha256={want_hash[:12]}...; using base-precision head slice.",
            stacklevel=2,
        )
        return False
    emb = lm.embed_tokens
    if not hasattr(emb, "attach_lead_override"):
        return False
    try:
        emb.attach_lead_override(
            tensors["script_head_lead.weight"],
            tensors["script_head_lead.scales"],
            tensors["script_head_lead.biases"],
            bits=int(meta.get("bits", "4")),
            group_size=int(meta.get("group_size", "64")),
            mode=str(meta.get("mode", "affine")),
        )
    except (KeyError, ValueError) as exc:
        warnings.warn(f"Invalid {side.name}: {exc}; using base-precision head slice.", stacklevel=2)
        return False
    return True


def resolve_vision_rotation_cw(vision_res: OCRResult | None, *, auto_orient: bool) -> int:
    """Resolve required clockwise rotation (0/90/180/270) from either raw or auto-oriented pre-analysis."""
    if not auto_orient or vision_res is None:
        return 0
    applied = int(vision_res.rotation_applied_cw) % 360
    if applied != 0:
        return applied
    if vision_res.analysis is not None:
        return int(vision_res.analysis.inferred_rotation_cw) % 360
    return 0


def _filter_table_safe_drafts(
    table_gram: DynamicTableRowGrammar,
    drafts: Sequence[int],
    *,
    decode_fn: Callable[[Sequence[int]], str],
    vocab_size: int,
    stop_ids: AbstractSet[int] = (),
    old_to_new: np.ndarray | None = None,
) -> list[int]:
    """Prefix-filter `drafts` so every step is table-grammar legal and triggers zero FF tokens."""
    if not drafts:
        return []
    sim = table_gram.clone()
    safe: list[int] = []
    for raw_dt in drafts:
        dt = int(raw_dt)
        if dt in stop_ids or dt < 0 or dt >= int(vocab_size):
            break
        if old_to_new is not None and (dt >= len(old_to_new) or int(old_to_new[dt]) < 0):
            break
        mask = sim.prepare_mask(vocab_size=vocab_size)
        if mask is not None and (dt >= mask.shape[0] or not bool(mask[dt])):
            break
        # Stop before any lock-activating or row-closing FF token so the verify bonus token inserts FF cleanly.
        if sim.advance_text_and_maybe_lock(decode_fn([dt]), dt):
            break
        safe.append(dt)
    return safe


def _consume_table_token_and_ff(
    table_gram: DynamicTableRowGrammar,
    token_id: int,
    *,
    decode_fn: Callable[[Sequence[int]], str],
    stop_ids: AbstractSet[int],
) -> list[int]:
    """Advance `table_gram` by `token_id` and return filtered fast-forward token IDs."""
    delta = decode_fn([int(token_id)])
    return [int(t) for t in table_gram.advance_text_and_maybe_lock(delta, int(token_id)) if int(t) not in stop_ids]


def _resolve_ovis_ff_splice(
    ff_splice: bool | None,
    *,
    temperature: float,
    conf_mode: str,
) -> bool:
    """Resolve GaaD FF-splicing policy (`arXiv:2605.07698v1`).

    Default-on for greedy (`T <= 0`) unless explicit per-token logprob auditing
    (`collect_logprob_confidence="on"`) is requested. Auto-disables on stochastic
    sampling (`T > 0`) and explicit logprob auditing so every token's logits are scored;
    callers may always override explicitly via `ff_splice=True/False`.
    """
    if ff_splice is not None:
        return bool(ff_splice)
    return float(temperature) <= 0.0 and conf_mode != "on"


def _ovis_can_bypass_ff_token(
    tid: int,
    *,
    stop_ids: AbstractSet[int],
    vocab_size: int | None,
    old_to_new: np.ndarray | None,
    has_full_vocab_fallback: bool,
) -> bool:
    """Return True iff deterministic FF token `tid` matches `pick_valid_token` with `0` divergence."""
    t = int(tid)
    if t in stop_ids or t < 0 or (vocab_size is not None and t >= int(vocab_size)):
        return False
    if old_to_new is None or has_full_vocab_fallback:
        return True
    return t < len(old_to_new) and int(old_to_new[t]) >= 0


_OVIS_GAAD_MAX_VERIFY_SEQ: int = 16  # Matches `fast_qwen3.model._GDN_EXACT_AUTO_MAX_T` for 0.0 ULP exact GDN


def _take_bypassable_ovis_ff(
    matcher: Any,
    stop_ids: AbstractSet[int],
    *,
    vocab_size: int | None = None,
    old_to_new: np.ndarray | None = None,
    has_full_vocab_fallback: bool = True,
) -> list[int]:
    """Return `take_ff_prefix(matcher, stop_ids)` truncated before any out-of-bounds or pruned non-fallback token."""
    raw_ff = take_ff_prefix(matcher, stop_ids)
    if not raw_ff:
        return []
    out: list[int] = []
    for t in raw_ff:
        if not _ovis_can_bypass_ff_token(
            t,
            stop_ids=stop_ids,
            vocab_size=vocab_size,
            old_to_new=old_to_new,
            has_full_vocab_fallback=has_full_vocab_fallback,
        ):
            break
        out.append(int(t))
    return out


class _BypassFilteredFFMatcher:
    """Zero-clone proxy truncating `compute_ff_tokens()` before pruned tokens when no full-vocab fallback exists."""

    __slots__ = ("_inner", "_stop_ids", "_vocab_size", "_old_to_new")

    def __init__(
        self,
        inner: Any,
        *,
        stop_ids: AbstractSet[int],
        vocab_size: int | None,
        old_to_new: np.ndarray,
    ) -> None:
        self._inner = inner
        self._stop_ids = stop_ids
        self._vocab_size = vocab_size
        self._old_to_new = old_to_new

    def compute_ff_tokens(self) -> list[int]:
        return _take_bypassable_ovis_ff(
            self._inner,
            self._stop_ids,
            vocab_size=self._vocab_size,
            old_to_new=self._old_to_new,
            has_full_vocab_fallback=False,
        )

    def validate_tokens(self, tokens: Sequence[int]) -> Any:
        return self._inner.validate_tokens(tokens)

    def try_consume_tokens(self, tokens: Sequence[int]) -> int:
        return int(self._inner.try_consume_tokens(tokens))

    def consume_token(self, tok_id: int) -> bool:
        return bool(self._inner.consume_token(tok_id))

    def consume_tokens(self, tokens: Sequence[int]) -> bool:
        return bool(self._inner.consume_tokens(tokens))

    def rollback(self, count: int) -> bool:
        n = int(count)
        if n <= 0:
            return True
        return self._inner.rollback(n) is not False

    def unsafe_compute_mask_ptr(self, ptr: int, nbytes: int) -> None:
        self._inner.unsafe_compute_mask_ptr(ptr, nbytes)

    def is_stopped(self) -> bool:
        return bool(self._inner.is_stopped())

    def is_accepting(self) -> bool:
        return bool(self._inner.is_accepting())

    def deep_copy(self) -> Any:
        return self._inner.deep_copy()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


_DEFAULT_PDF_SUFFIX_MAX_BYTES: int = 4 * 1024 * 1024  # 4 MiB hard cap (fs-xg7a)


class _DocumentSessionPLDDrafter:
    """Composite per-page `OCRPLDDrafter` + bounded per-PDF `SessionSuffixTree` (`fs-xg7a`).

    Priority & ReCue safety invariants (`arXiv:2611.40301v1`):
      1. Always queries the page-local `OCRPLDDrafter` (Vision/native hints + current-page self)
         FIRST so visual content on the current page is never overridden by prior-page text.
      2. Falls back to the document-scoped `SessionSuffixTree` (`linear_only=True`,
         `auto_sync=False`, `adaptive_gate=True`) ONLY when the page-local drafter returns `[]`,
         capturing recurring cross-page table/form/header markup at base `max_k` (`K=4`).
      3. Never mutates `session_tree` with speculative or unverified tokens (`auto_sync=False`);
         completed pages are ingested only after clean decode via `add_session_tokens()`.
      4. Routes `record_outcome()` to `session_tree` strictly when the last draft originated from
         `session_tree`, letting `adaptive_gate=True` drop heterogeneous pages to `K=0`.
    """

    __slots__ = (
        "local",
        "session_tree",
        "max_k",
        "last_draft_source",
        "_round_used_session",
        "local_draft_calls",
        "session_draft_calls",
        "session_draft_tokens",
        "session_accepted_tokens",
        "session_k0_fallbacks",
    )

    def __init__(
        self,
        local: OCRPLDDrafter,
        session_tree: SessionSuffixTree | None,
        *,
        max_k: int = 4,
    ) -> None:
        self.local = local
        self.session_tree = session_tree
        self.max_k = max(1, int(max_k))
        self.last_draft_source: str = "none"
        self._round_used_session: bool = False
        self.local_draft_calls: int = 0
        self.session_draft_calls: int = 0
        self.session_draft_tokens: int = 0
        self.session_accepted_tokens: int = 0
        self.session_k0_fallbacks: int = 0

    @property
    def _vision_ids(self) -> Any:
        return getattr(self.local, "_vision_ids", None)

    @property
    def _vision_index(self) -> Any:
        return getattr(self.local, "_vision_index", None)

    @property
    def use_cursor(self) -> bool:
        return bool(getattr(self.local, "use_cursor", False))

    @property
    def min_ngram(self) -> int:
        return int(getattr(self.local, "min_ngram", 2))

    @property
    def max_ngram(self) -> int:
        return int(getattr(self.local, "max_ngram", 4))

    @property
    def _cursor(self) -> int:
        return int(getattr(self.local, "_cursor", 0))

    @_cursor.setter
    def _cursor(self, value: int) -> None:
        self.local._cursor = int(value)

    def _sync_self_index(self, gen_ids: Sequence[int]) -> None:
        sync_fn = getattr(self.local, "_sync_self_index", None)
        if callable(sync_fn):
            sync_fn(gen_ids)

    def draft(
        self,
        gen_ids: Sequence[int],
        *,
        mode: str = "vision+self",
        max_k: int | None = None,
    ) -> list[int]:
        eff_k = self.max_k if max_k is None else max(0, int(max_k))
        if eff_k <= 0 or mode == "off":
            self.last_draft_source = "none"
            return []

        local_drafts = self.local.draft(gen_ids, mode=mode, max_k=eff_k)
        if local_drafts:
            self.last_draft_source = "local"
            self.local_draft_calls += 1
            return list(local_drafts)

        st = self.session_tree
        if (
            st is not None
            and mode in ("self", "vision+self")
            and len(gen_ids) >= st.min_ngram
            and st.total_tokens_streamed > st.min_ngram
        ):
            tree = st.draft_tree(
                gen_ids,
                budget=eff_k + 1,
                linear_only=True,
                auto_sync=False,
            )
            if tree.size > 1:
                drafts = [int(t) for t in tree.tokens[1 : eff_k + 1]]
                self.last_draft_source = "session_suffix"
                self._round_used_session = True
                self.session_draft_calls += 1
                self.session_draft_tokens += len(drafts)
                return drafts
            self.session_k0_fallbacks += 1

        self.last_draft_source = "none"
        return []

    def record_outcome(self, n_proposed: int, n_accepted: int) -> None:
        used_session = self._round_used_session or self.last_draft_source == "session_suffix"
        self._round_used_session = False
        if used_session and self.session_tree is not None and int(n_proposed) > 0:
            acc = max(0, int(n_accepted))
            self.session_accepted_tokens += acc
            self.session_tree.record_outcome(int(n_proposed), acc)

    def summary(self) -> dict[str, Any]:
        st = self.session_tree
        st_stats = st.stats() if st is not None else {}
        return {
            "active": st is not None,
            "memory_bytes": int(st_stats.get("memory_bytes", 0)),
            "max_bytes": int(st_stats.get("max_bytes", 0)),
            "turns_ingested": int(st_stats.get("turns_ingested", 0)),
            "local_draft_calls": int(self.local_draft_calls),
            "session_draft_calls": int(self.session_draft_calls),
            "session_draft_tokens": int(self.session_draft_tokens),
            "session_accepted_tokens": int(self.session_accepted_tokens),
            "session_k0_fallbacks": int(self.session_k0_fallbacks),
            "ema_accept": float(st_stats.get("ema_accept", 1.0)),
        }


def _sync_pld_committed_state(
    drafter: Any,
    gen_ids: Sequence[int],
    *,
    mode: str,
) -> None:
    """Incrementally sync `drafter`'s self-history index on committed `gen_ids` (`O(delta)`).

    Leaves `_cursor` untouched prior to drafting so repeated vision n-grams never suffer
    double-invocation backward cursor drift; `_advance_pld_cursor_committed` advances
    `_cursor` monotonically forward after verification commits emitted tokens.
    """
    if drafter is None:
        return
    if mode in ("self", "vision+self") and callable(getattr(drafter, "_sync_self_index", None)):
        drafter._sync_self_index(gen_ids)


def _advance_pld_cursor_committed(
    drafter: Any,
    gen_ids: Sequence[int],
    *,
    mode: str,
) -> None:
    """Monotonically advance `drafter._cursor` forward on committed `gen_ids` after verify."""
    if drafter is None:
        return
    g_len = len(gen_ids)
    use_vision = mode in ("vision", "vision+self") and bool(getattr(drafter, "_vision_ids", None))
    if not (use_vision and bool(getattr(drafter, "use_cursor", False))):
        return
    min_ng = int(getattr(drafter, "min_ngram", 2))
    max_ng = min(int(getattr(drafter, "max_ngram", 4)), g_len)
    if g_len < min_ng:
        return
    vis_index = getattr(drafter, "_vision_index", None)
    if not isinstance(vis_index, dict):
        return
    cur = int(getattr(drafter, "_cursor", 0))
    for ng in range(max_ng, min_ng - 1, -1):
        needle = tuple(int(t) for t in gen_ids[-ng:])
        vis_hits = vis_index.get(needle)
        if vis_hits:
            from bisect import bisect_left

            idx = bisect_left(vis_hits, max(0, cur - 32))
            chosen = vis_hits[idx] if idx < len(vis_hits) else vis_hits[-1]
            nxt_cur = int(chosen) + ng
            if nxt_cur > cur:
                drafter._cursor = nxt_cur
            break


def _matcher_supports_zero_clone(matcher: Any) -> bool:
    """Return True when `matcher` exposes atomic `try_consume_tokens`, `consume_tokens`, and `rollback`."""
    return (
        matcher is not None
        and callable(getattr(matcher, "try_consume_tokens", None))
        and callable(getattr(matcher, "consume_tokens", None))
        and callable(getattr(matcher, "rollback", None))
    )


def _bonus_slot_has_allowed_token(
    matcher: Any,
    json_gram: Any,
    new_to_old: np.ndarray | None,
) -> bool:
    """Return True if the bonus slot has an allowed token without scanning full unpruned bitmasks."""
    if json_gram is None:
        return True
    if new_to_old is None:
        probe_fn = getattr(json_gram, "has_any_allowed", None)
        return bool(probe_fn(matcher)) if callable(probe_fn) else True
    return bool(_shared_matcher_has_any_pruned_token(matcher, json_gram, new_to_old))


def _trim_json_drafts_for_verify_b1(
    json_matcher: Any,
    json_gram: Any,
    drafts: Sequence[int],
    *,
    stop_ids: AbstractSet[int],
    new_to_old: np.ndarray | None = None,
) -> list[int]:
    """Trim trailing draft tokens that stop the matcher or expose a pruned-vocab dead-end at the bonus slot.

    Operates strictly in-place via non-poisoning FF replay + `try_consume_tokens` + `rollback()`,
    bounded by `_effective_rollback_cap` (zero `deep_copy()` calls, never overflows guard history).
    """
    if not drafts or json_matcher is None:
        return list(drafts) if drafts else []
    rb_cap = _effective_rollback_cap(json_matcher, len(drafts))
    if rb_cap <= 0:
        return []
    n_d = min(len(drafts), rb_cap)
    trimmed: list[int] = []
    trimmed_is_ff: list[bool] = []
    consumed = 0
    try:
        idx = 0
        while idx < n_d and not json_matcher.is_stopped():
            ff = take_ff_prefix(json_matcher, stop_ids)
            if ff:
                m_ff = 0
                while m_ff < len(ff) and (idx + m_ff) < n_d and int(drafts[idx + m_ff]) == ff[m_ff]:
                    m_ff += 1
                if m_ff > 0:
                    chunk = ff[:m_ff]
                    if json_matcher.consume_tokens(chunk) is False:
                        break
                    consumed += m_ff
                    trimmed.extend(chunk)
                    trimmed_is_ff.extend([True] * m_ff)
                    idx += m_ff
                    continue
            dt = int(drafts[idx])
            if int(json_matcher.try_consume_tokens([dt])) != 1:
                break
            consumed += 1
            trimmed.append(dt)
            trimmed_is_ff.append(False)
            idx += 1

        while consumed > 0:
            if json_matcher.is_stopped():
                # If a trailing deterministic FF span led straight to `is_stopped()`, pop that entire
                # stopping FF suffix plus its single triggering model token so `verify_draft_sequence_b1`'s
                # bonus slot emits the triggering token and post-verify appends the stopping FF in 1 pass
                # without feeding trailing FF tokens into `forward_hidden` or advancing KV cache past AR.
                if trimmed_is_ff[-1]:
                    while consumed > 0 and trimmed_is_ff[-1]:
                        json_matcher.rollback(1)
                        consumed -= 1
                        trimmed.pop()
                        trimmed_is_ff.pop()
                    if consumed > 0:
                        json_matcher.rollback(1)
                        consumed -= 1
                        trimmed.pop()
                        trimmed_is_ff.pop()
                else:
                    json_matcher.rollback(1)
                    consumed -= 1
                    trimmed.pop()
                    trimmed_is_ff.pop()
                continue
            if take_ff_prefix(json_matcher, stop_ids):
                break
            if _bonus_slot_has_allowed_token(json_matcher, json_gram, new_to_old):
                break
            # Bonus slot after `trimmed` has neither deterministic FF nor any pruned-vocab allowed token,
            # so `verify_draft_sequence_b1` (`hidden_1d=None`) cannot run full-vocab fallback there.
            json_matcher.rollback(1)
            consumed -= 1
            trimmed.pop()
            trimmed_is_ff.pop()
    finally:
        if consumed > 0:
            json_matcher.rollback(consumed)
    return trimmed


def _filter_json_safe_drafts(
    json_matcher: Any,
    json_gram: Any,
    drafts: Sequence[int],
    *,
    vocab_size: int,
    stop_ids: AbstractSet[int] = (),
    new_to_old: np.ndarray | None = None,
    old_to_new: np.ndarray | None = None,
    splice_ff: bool = False,
    max_total_len: int | None = None,
    require_safe_bonus_slot: bool = False,
) -> list[int]:
    """Prefix-filter `drafts` so every speculative step matches greedy `json_matcher` semantics.

    When `splice_ff=True` and `json_matcher` supports atomic `try_consume_tokens` + `rollback`,
    splices deterministic multi-token `compute_ff_tokens()` spans with zero `deep_copy()` calls.
    Falls back cleanly to `splice_ff=False` for minimal custom/mock matchers lacking rollback.
    """
    use_splice = bool(splice_ff) and _matcher_supports_zero_clone(json_matcher)
    safe = filter_drafts_with_grammar(
        drafts,
        json_matcher,
        stop_ids,
        json_gram=json_gram,
        vocab_size=vocab_size,
        new_to_old=new_to_old,
        old_to_new=old_to_new,
        splice_ff=use_splice,
        max_total_len=(max_total_len if use_splice else None),
    )
    if use_splice and require_safe_bonus_slot and safe:
        is_pruned = old_to_new is not None or (new_to_old is not None and len(new_to_old) < int(vocab_size))
        safe = _trim_json_drafts_for_verify_b1(
            json_matcher,
            json_gram,
            safe,
            stop_ids=stop_ids,
            new_to_old=(new_to_old if is_pruned else None),
        )
    return safe


def _trim_stopping_suffix_from_gaad_plan(
    json_matcher: Any,
    plan: list[tuple[int, bool]],
) -> list[tuple[int, bool]]:
    """Trim any trailing stopping token (or stopping FF span + its triggering token) in-place with 0 clones.

    Prevents feeding tokens leading directly into `json_matcher.is_stopped()` through `forward_hidden`:
    `_verify_ovis_json_gaad_round`'s bonus slot + `ff_bonus` tail emits the triggering token and full
    stopping FF suffix in the same single pass with exact AR `cache.offset` parity and 0 wasted forward tokens.
    """
    if not plan or json_matcher is None:
        return plan
    out = list(plan)
    consumed = 0
    try:
        for tok, is_ff in out:
            if is_ff:
                if json_matcher.consume_tokens([int(tok)]) is False:
                    break
            else:
                if int(json_matcher.try_consume_tokens([int(tok)])) != 1:
                    break
            consumed += 1
        del out[consumed:]
        while consumed > 0 and json_matcher.is_stopped():
            if out[-1][1]:
                while consumed > 0 and out[-1][1]:
                    json_matcher.rollback(1)
                    consumed -= 1
                    out.pop()
                if consumed > 0:
                    json_matcher.rollback(1)
                    consumed -= 1
                    out.pop()
            else:
                json_matcher.rollback(1)
                consumed -= 1
                out.pop()
    finally:
        if consumed > 0:
            json_matcher.rollback(consumed)
    return out


def _plan_ovis_json_gaad_drafts(
    verifier: ZeroCloneGaaDSpeculativeVerifier,
    json_matcher: Any,
    gen_ids: Sequence[int],
    drafter: Any,
    *,
    mode: str,
    k_draft: int,
    rem: int,
    ff_splice: bool = True,
    pending_len: int = 1,
    max_verify_len: int = _OVIS_GAAD_MAX_VERIFY_SEQ,
) -> list[tuple[int, bool]]:
    """Plan zero-clone JSON drafts `(token_id, is_forced_ff)`, splicing FF runs when enabled."""
    if rem < 2 or json_matcher.is_stopped():
        return []
    verify_room = max(0, int(max_verify_len) - max(1, int(pending_len)))
    if verify_room <= 0:
        return []
    max_model_k = min(int(k_draft), int(rem) - 1, verify_room)
    if max_model_k <= 0:
        return []
    if ff_splice:
        max_total_k = min(max(int(k_draft) * 2, int(k_draft) + 8), int(rem) - 1, verify_room)
        plan = verifier.build_gaad_draft_plan(
            json_matcher,
            gen_ids,
            lambda ctx, rk: drafter.draft(ctx, mode=mode, max_k=rk),
            max_model_tokens=max_model_k,
            max_total_tokens=max_total_k,
            pld_drafter=drafter,
        )
        return _trim_stopping_suffix_from_gaad_plan(json_matcher, plan)
    raw_drafts = drafter.draft(gen_ids, mode=mode, max_k=max_model_k)
    if not raw_drafts:
        return []
    safe = verifier.filter_drafts_zero_clone(
        raw_drafts,
        json_matcher,
        max_len=max_model_k,
        stop_on_ff=True,
    )
    return [(int(t), False) for t in safe]


def _verify_ovis_json_gaad_round(
    verifier: ZeroCloneGaaDSpeculativeVerifier,
    json_matcher: Any,
    pending_tokens: Sequence[int],
    draft_plan: Sequence[tuple[int, bool]],
    pick_token_fn: Callable[[int, Any, list[int]], int],
    *,
    emitted_history: Sequence[int],
    max_new_tokens: int,
    ff_splice: bool = True,
    has_full_vocab_fallback: bool = True,
) -> dict[str, Any]:
    """Verify `pending_tokens + draft_plan` in-place on `json_matcher` with zero `deep_copy()` calls."""
    stop_ids = verifier.stop_token_ids
    hit_eos = False

    def _tracked_pick(slot_j: int, cur_matcher: Any, hist: list[int]) -> int:
        nonlocal hit_eos
        eff_matcher = cur_matcher._inner if isinstance(cur_matcher, _BypassFilteredFFMatcher) else cur_matcher
        tok = int(pick_token_fn(slot_j, eff_matcher, hist))
        if tok in stop_ids:
            hit_eos = True
        return tok

    if ff_splice:
        eff_m: Any = (
            _BypassFilteredFFMatcher(
                json_matcher,
                stop_ids=stop_ids,
                vocab_size=verifier.vocab_size,
                old_to_new=verifier.old_to_new,
            )
            if (verifier.old_to_new is not None and not has_full_vocab_fallback)
            else json_matcher
        )
        res = verifier.verify_plan_in_place(
            eff_m,
            pending_tokens,
            draft_plan,
            _tracked_pick,
            emitted_history=emitted_history,
            max_new_tokens=max_new_tokens,
        )
        res["hit_eos"] = hit_eos
        return res

    # Un-spliced zero-clone verification (for `ff_splice=False` / exact logprob auditing).
    m_pend = len(pending_tokens)
    if m_pend < 1:
        raise ValueError("_verify_ovis_json_gaad_round requires len(pending_tokens) >= 1")
    draft_toks = [int(t) for t, _ in draft_plan]
    k_len = len(draft_toks)
    rem_cap = max(0, int(max_new_tokens))
    if rem_cap == 0 or json_matcher.is_stopped():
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
            "hit_eos": False,
        }

    emitted: list[int] = []
    hist = [int(t) for t in emitted_history]
    next_pending: list[int] = []
    accepted_drafts = 0
    logit_evals = 0
    stopped = False
    matcher_consumed = 0
    try:
        for j in range(k_len):
            if json_matcher.is_stopped() or len(emitted) >= rem_cap:
                stopped = True
                break
            logit_evals += 1
            target_tok = _tracked_pick(j, json_matcher, hist)
            if target_tok in stop_ids:
                stopped = True
                break
            if not json_matcher.consume_token(target_tok):
                raise RuntimeError(f"pick_token_fn returned grammar-invalid token {target_tok}")
            matcher_consumed += 1
            emitted.append(target_tok)
            hist.append(target_tok)
            if target_tok == draft_toks[j]:
                accepted_drafts += 1
                if json_matcher.is_stopped() or len(emitted) >= rem_cap:
                    stopped = True
                    break
                continue
            if json_matcher.is_stopped() or len(emitted) >= rem_cap:
                stopped = True
                break
            next_pending = [target_tok]
            break
        else:
            if not stopped and not json_matcher.is_stopped() and len(emitted) < rem_cap:
                logit_evals += 1
                bonus_tok = _tracked_pick(k_len, json_matcher, hist)
                if bonus_tok in stop_ids:
                    stopped = True
                else:
                    if not json_matcher.consume_token(bonus_tok):
                        raise RuntimeError(f"bonus pick_token_fn returned grammar-invalid token {bonus_tok}")
                    matcher_consumed += 1
                    emitted.append(bonus_tok)
                    hist.append(bonus_tok)
                    if json_matcher.is_stopped() or len(emitted) >= rem_cap:
                        stopped = True
                    else:
                        next_pending = [bonus_tok]
    except BaseException:
        if matcher_consumed > 0:
            json_matcher.rollback(matcher_consumed)
        raise

    return {
        "emitted": emitted,
        "next_pending": next_pending,
        "accepted_drafts": accepted_drafts,
        "ff_accepted_in_window": 0,
        "ff_appended_tail": 0,
        "logit_evals": logit_evals,
        "kv_keep_inputs": m_pend + accepted_drafts,
        "kv_rewound_cols": k_len - accepted_drafts,
        "stopped": stopped,
        "hit_eos": hit_eos,
    }


def _normalize_per_item_int(
    value: int | Sequence[int | None] | None,
    n_items: int,
    name: str,
) -> tuple[int | None, list[int | None] | None]:
    """Normalize a scalar or per-item int sequence into `(scalar_override, per_item_list)`."""
    if value is None:
        return None, None
    if isinstance(value, (int, np.integer)):
        return int(value), None
    seq = [None if x is None else int(x) for x in value]
    if len(seq) != n_items:
        raise ValueError(f"Expected {n_items} {name} entries, got {len(seq)}")
    return None, seq


def _normalize_confidence_mode(mode: bool | str | None, *, default: str = "auto") -> str:
    if mode is None:
        return default
    if isinstance(mode, bool):
        return "on" if mode else "off"
    norm = str(mode).strip().lower()
    if norm in {"auto", "on", "true", "1", "yes"}:
        return "auto" if norm == "auto" else "on"
    if norm in {"off", "false", "0", "no", "none"}:
        return "off"
    raise ValueError(f"Invalid collect_logprob_confidence mode {mode!r}; expected 'auto', True, or False")


def _load_accelerate_vdsp() -> Any | None:
    if sys.platform != "darwin":
        return None
    try:
        acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        acc.vDSP_maxv.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_ulong]
        acc.vDSP_vsadd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_ulong,
        ]
        acc.vvexpf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        acc.vDSP_sve.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_ulong]
        return acc
    except Exception:
        return None


_VDSP_LIB: Any | None = _load_accelerate_vdsp()

# Last loop-recovery retry: a loop must persist this long before decoding stops (a quarter of the 8,192 default cap), so a
# retry that repeats for a while and then finishes on its own is left alone. The trimmed tail backs off by the detector's
# default tail window when the hit is aperiodic.
_FINAL_LOOP_STOP_TOKENS: int = 2048
_LOOP_TRIM_BACKOFF_TOKENS: int = 128
# At the token cap, trim only a loop that has lasted at least one detector tail window: a run that starts in the last
# few checks would relabel a still-looping page "stop" after cutting a sliver (seen at 8,190 of 8,192 tokens).
_CAP_TRIM_MIN_RUN_TOKENS: int = 128
# Retries the post-cap rule may trigger in one page's chain. The rule fires at the token cap when no in-decode loop check
# fired and the tail 4-gram repeat is >= 0.35. A dense page that runs out of tokens without looping used to decode up to
# 3 x the cap. In-decode loop retries are not limited by this. 2 restores the old behaviour (the depth limit stops there).
# Measured 2026-11-28 with the shipped defaults: one page in every traced run reaches this rule, a dense newspaper page,
# 187.8 -> 123.2 s with its score unchanged. Every other page was byte-identical, and no page was rescued by a second
# post-cap retry.
_MAX_POST_CAP_RETRIES: int = 1


class _StepConfidenceState:
    """Reusable per-thread scratch & Accelerate vDSP kernels for zero-copy step logprob + margin."""

    def __init__(self) -> None:
        self._vdsp = _VDSP_LIB
        self._scratch = np.empty(160_000, dtype=np.float32)
        self._c_max = ctypes.c_float()
        self._c_shift = ctypes.c_float()
        self._c_sum = ctypes.c_float()
        self._c_m_l = ctypes.c_float()
        self._c_m_r = ctypes.c_float()
        self._c_n = ctypes.c_int()

    def compute(self, logits_1d: np.ndarray, chosen_idx: int) -> tuple[float, float]:
        n = int(logits_1d.shape[0]) if getattr(logits_1d, "ndim", 0) == 1 else 0
        if n <= 0 or chosen_idx < 0 or chosen_idx >= n:
            return 0.0, 0.0
        arr = (
            logits_1d
            if (logits_1d.dtype == np.float32 and logits_1d.flags.c_contiguous)
            else np.ascontiguousarray(logits_1d, dtype=np.float32)
        )
        chosen = float(arr[chosen_idx])
        if not math.isfinite(chosen):
            return -60.0, 0.0

        vdsp = self._vdsp
        if vdsp is not None and n >= 64:
            if n > int(self._scratch.shape[0]):
                self._scratch = np.empty(n, dtype=np.float32)
            ptr = arr.ctypes.data
            sptr = self._scratch.ctypes.data
            vdsp.vDSP_maxv(ptr, 1, ctypes.byref(self._c_max), n)
            m = float(self._c_max.value)
            if not math.isfinite(m):
                m = chosen
            self._c_shift.value = -m
            vdsp.vDSP_vsadd(ptr, 1, ctypes.byref(self._c_shift), sptr, 1, n)
            self._c_n.value = n
            vdsp.vvexpf(sptr, sptr, ctypes.byref(self._c_n))
            vdsp.vDSP_sve(sptr, 1, ctypes.byref(self._c_sum), n)
            z = float(self._c_sum.value)
            lse = m + math.log(max(z, 1e-30))
            lp = min(0.0, chosen - lse)

            other_max = -1e30
            if chosen_idx > 0:
                vdsp.vDSP_maxv(ptr, 1, ctypes.byref(self._c_m_l), chosen_idx)
                v_l = float(self._c_m_l.value)
                if v_l > other_max:
                    other_max = v_l
            if chosen_idx + 1 < n:
                vdsp.vDSP_maxv(ptr + (chosen_idx + 1) * 4, 1, ctypes.byref(self._c_m_r), n - chosen_idx - 1)
                v_r = float(self._c_m_r.value)
                if v_r > other_max:
                    other_max = v_r
            margin = (chosen - other_max) if other_max > -1e29 else 0.0
            return lp, margin

        m = float(np.max(arr))
        z = float(np.sum(np.exp(arr - m)))
        lse = m + math.log(max(z, 1e-30))
        lp = min(0.0, chosen - lse)
        other_max = -1e30
        if chosen_idx > 0:
            other_max = max(other_max, float(np.max(arr[:chosen_idx])))
        if chosen_idx + 1 < n:
            other_max = max(other_max, float(np.max(arr[chosen_idx + 1 :])))
        margin = (chosen - other_max) if other_max > -1e29 else 0.0
        return lp, margin


def compute_step_logprob_margin(logits_1d: np.ndarray, chosen_idx: int) -> tuple[float, float]:
    """Compute `(logprob, logit_margin)` for a single step without full-softmax float64 copies."""
    return _StepConfidenceState().compute(logits_1d, chosen_idx)


class _StepConfidenceWorker:
    """Persistent single background thread computing step logprobs/margins overlapped with GPU steps."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        self._state = _StepConfidenceState()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="fast-ocr-logprob-worker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            kind = item[0]
            if kind == "stop":
                return
            if kind == "flush":
                item[1].set()
                continue
            _, arr, chosen_idx, out_lps, out_margins = item
            lp, margin = self._state.compute(arr, chosen_idx)
            out_lps.append(lp)
            out_margins.append(margin)

    def submit(
        self,
        logits_1d: np.ndarray,
        chosen_idx: int,
        out_lps: list[float],
        out_margins: list[float],
    ) -> None:
        if self._closed:
            lp, margin = self._state.compute(logits_1d, chosen_idx)
            out_lps.append(lp)
            out_margins.append(margin)
            return
        self._queue.put(("step", logits_1d, int(chosen_idx), out_lps, out_margins))

    def flush(self) -> None:
        if self._closed:
            return
        done = threading.Event()
        self._queue.put(("flush", done))
        done.wait()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(("stop",))
        self._thread.join(timeout=1.0)


class _StepConfidenceSession:
    """Per-page accumulator backed by GPU scalar stats, `_StepConfidenceWorker`, or synchronous evaluation."""

    def __init__(self, worker: _StepConfidenceWorker | None) -> None:
        self._worker = worker
        self._sync_state = _StepConfidenceState() if worker is None else None
        self._used_worker = False
        self.logprobs: list[float] = []
        self.margins: list[float] = []

    def submit(self, logits_1d: np.ndarray, chosen_idx: int) -> None:
        n = int(logits_1d.shape[0]) if getattr(logits_1d, "ndim", 0) == 1 else 0
        if n <= 0 or chosen_idx < 0 or chosen_idx >= n:
            return
        if self._worker is not None:
            self._used_worker = True
            self._worker.submit(logits_1d, chosen_idx, self.logprobs, self.margins)
        else:
            assert self._sync_state is not None
            lp, margin = self._sync_state.compute(logits_1d, chosen_idx)
            self.logprobs.append(lp)
            self.margins.append(margin)

    def record_direct(self, lp: float, margin: float) -> None:
        """Append GPU-computed `(logprob, margin)` directly, flushing any prior CPU-fallback worker items first."""
        if self._used_worker and self._worker is not None:
            self._worker.flush()
        self.logprobs.append(float(lp))
        self.margins.append(float(margin))

    def finish(self) -> LogprobConfidence:
        if self._used_worker and self._worker is not None:
            self._worker.flush()
        return summarize_logprob_confidence(self.logprobs, margins=self.margins)


class FastOvisOCREngine:
    """Zero-training high-speed Qwen3.5 VLM OCR engine built on `fast-qwen3` + `FastQwen35VisionModel`."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        output_format: OutputFormat = "markdown",
        table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
        strict_markdown_grammar: bool = False,
        zoom_recover: ZoomRecoverMode = False,
        crop_margins: bool = True,
        crop_pad_px: int = 24,
        auto_orient: bool = True,
        adaptive_resolution: bool = True,
        deskew: bool | str = "auto",
        speculative: SpeculativeMode = "auto",
        draft_k: int = 4,
        cross_page_suffix: bool = True,
        session_suffix_max_bytes: int = _DEFAULT_PDF_SUFFIX_MAX_BYTES,
        vocab_size: int | None = None,
        vit_quant_bits: int | None = None,
        prefill_chunk_size: int = 1024,
        max_tokens: int = 8192,
        loop_breaker: bool = False,
        auto_loop_recover: bool = True,
        strip_headers_footers: bool = True,
        normalize_faded_scans: bool = True,
        continue_on_truncation: bool = False,
        kv_i8: KVMode | bool | str = "auto",
        gdn_state_mode: str = "auto",
        drop_white_patches: bool = False,
        latin_only: bool = False,
        script_head_routing: bool = True,
        low_confidence_escape: bool = False,
        languages: Sequence[str] | None = None,
        enable_fusion: bool = True,
        warmup: bool = False,
        memory_limit_gb: float | None = None,
        cache_limit_gb: float | None = None,
        apply_memory_limits: bool = True,
        collect_logprob_confidence: bool | str = "auto",
        prompt_first: bool = False,
    ) -> None:
        self._prev_mlx_memory_limit: int | None = None
        self._prev_mlx_cache_limit: int | None = None
        self._mlx_budget: Any | None = None
        if apply_memory_limits:
            mem_bytes, cache_bytes, budget = resolve_ocr_mlx_limits(
                memory_limit_gb=memory_limit_gb,
                cache_limit_gb=cache_limit_gb,
            )
            self._mlx_budget = budget
            if mem_bytes is not None and callable(getattr(mx, "set_memory_limit", None)):
                self._prev_mlx_memory_limit = int(mx.set_memory_limit(mem_bytes))
            if cache_bytes is not None and callable(getattr(mx, "set_cache_limit", None)):
                self._prev_mlx_cache_limit = int(mx.set_cache_limit(cache_bytes))

        if not isinstance(kv_i8, bool) and str(kv_i8).strip().lower() != "auto":
            _ = normalize_kv_mode(kv_i8)

        self.model_dir = resolve_ocr_model_dir(model_path)
        self.raw_config: dict[str, Any] = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.output_format: OutputFormat = output_format
        self.table_mode: MarkdownTableMode = table_mode
        self.strict_markdown_grammar: bool = bool(strict_markdown_grammar)
        self.zoom_recover: ZoomRecoverMode = coerce_zoom_recover_setting(zoom_recover)
        self.crop_margins: bool = bool(crop_margins)
        self.crop_pad_px: int = max(0, int(crop_pad_px))
        self.auto_orient: bool = bool(auto_orient)
        self.adaptive_resolution: bool = bool(adaptive_resolution)
        self.deskew: str = normalize_deskew_mode(deskew)
        self.speculative: SpeculativeMode = speculative
        self.draft_k: int = max(1, int(draft_k))
        self.cross_page_suffix: bool = bool(cross_page_suffix)
        self.session_suffix_max_bytes: int = min(
            _DEFAULT_PDF_SUFFIX_MAX_BYTES,
            max(65_536, int(session_suffix_max_bytes)),
        )
        self._doc_suffix_tree: SessionSuffixTree | None = None
        self._doc_suffix_active: bool = False
        self.vit_quant_bits: int | None = vit_quant_bits
        self.prefill_chunk_size: int = max(0, int(prefill_chunk_size))
        self.max_tokens: int = max(1, int(max_tokens))
        self.loop_breaker: bool = bool(loop_breaker)
        self.auto_loop_recover: bool = bool(auto_loop_recover)
        self.strip_headers_footers: bool = bool(strip_headers_footers)
        self.normalize_faded_scans: bool = bool(normalize_faded_scans)
        self.continue_on_truncation: bool = bool(continue_on_truncation)
        self.kv_i8: KVMode | bool | str = kv_i8
        self.gdn_state_mode: str = str(gdn_state_mode)
        self.prompt_first: bool = bool(prompt_first)
        self.drop_white_patches: bool = bool(drop_white_patches)
        # Full output head by default: an owner decision of 2026-11-28, measured on OvisOCR3.
        # - CJK pages: 13W/0L, mean 0.21 -> 0.70.
        # - Latin pages: text near-identical (byte-identical on FinTabNet 30/30 and 148/148, 22/23 OmniDoc, 38/42 olmOCR,
        #   each changed page within +-0.004); wall 1.045-1.096x; MLX peak slightly lower (no separate subset head).
        # The same switch governs the OvisOCR2 fallback, which shows the same trade: FinTabNet(30) 30/30 byte-identical,
        # wall 1.075x, MLX peak 1.97 -> 1.82 GB; CJK 0.10 -> 0.55 (11W/0L/2T); cap-length pages 4 -> 2.
        # The 140K Latin subset stays opt-in (latin_only=True) for known Latin-only corpora. A pruned vocab_size implies it.
        self.latin_only: bool = _resolve_latin_only(latin_only, vocab_size)
        self.script_head_routing: bool = bool(script_head_routing)
        self.low_confidence_escape: bool = bool(low_confidence_escape)
        self.languages: tuple[str, ...] | None = tuple(languages) if languages is not None else None
        self.collect_logprob_confidence: str = _normalize_confidence_mode(collect_logprob_confidence)
        self._confidence_worker: _StepConfidenceWorker | None = None

        self.image_token_id: int = int(self.raw_config.get("image_token_id", 248056))
        self.vision_start_token_id: int = int(self.raw_config.get("vision_start_token_id", 248053))
        self.vision_end_token_id: int = int(self.raw_config.get("vision_end_token_id", 248054))
        self.video_token_id: int = int(self.raw_config.get("video_token_id", 248057))

        lm_cfg = Qwen3Config.from_dict(self.raw_config)
        self.tokenizer = FastQwen3Tokenizer(self.model_dir, full_vocab_size=lm_cfg.vocab_size)
        specials = (
            self.image_token_id,
            self.vision_start_token_id,
            self.vision_end_token_id,
            self.video_token_id,
        )
        self.vocab_remap: QwenVocabRemapper | None = build_ocr_vocab_subset(
            self.tokenizer,
            full_vocab_size=lm_cfg.vocab_size,
            special_ids=specials,
            target_size=vocab_size,
            latin_only=self.latin_only,
            languages=self.languages,
        )
        if self.vocab_remap is not None and self.vocab_remap.vocab_size >= lm_cfg.vocab_size:
            self.vocab_remap = None

        self.vision_model = FastQwen35VisionModel.from_pretrained(
            self.model_dir,
            quantize_bits=vit_quant_bits,
        )
        self.lm, _ = FastQwen3Model.from_pretrained(
            self.model_dir,
            vocab_remap=self.vocab_remap,
            enable_fusion=enable_fusion,
            load_mtp_tensors=False,
        )
        self._new_to_old: np.ndarray = (
            self.vocab_remap.new_to_old
            if self.vocab_remap is not None
            else np.arange(self.lm.cfg.vocab_size, dtype=np.int32)
        )
        self._new_to_old_mx: mx.array | None = (
            mx.array(self.vocab_remap.new_to_old, dtype=mx.int32)
            if self.vocab_remap is not None
            else None
        )
        self._old_to_new: np.ndarray | None = (
            self.vocab_remap.old_to_new if self.vocab_remap is not None else None
        )
        self._script_head_k: int | None = None
        self._script_byte_fallback_ids: frozenset[int] = frozenset()
        if (
            self.script_head_routing
            and self.vocab_remap is None
            and self.lm.cfg.tie_word_embeddings
            and getattr(self.lm, "lm_head", None) is None
            and hasattr(self.lm, "install_leading_vocab_permutation")
            and _languages_use_latin_only(self.languages)
        ):
            lead_perm = compute_latin_leading_permutation(
                self.tokenizer,
                int(lm_cfg.vocab_size),
                specials,
            )
            if lead_perm is not None:
                perm_to_old, k_latin = lead_perm
                self.lm.install_leading_vocab_permutation(perm_to_old, k_latin)
                attach_script_head_lead_sidecar(self.lm, self.model_dir, perm_to_old, k_latin)
                old_to_perm = np.empty(int(lm_cfg.vocab_size), dtype=np.int32)
                old_to_perm[perm_to_old] = np.arange(int(lm_cfg.vocab_size), dtype=np.int32)
                self._new_to_old = perm_to_old
                self._new_to_old_mx = mx.array(perm_to_old, dtype=mx.int32)
                self._old_to_new = old_to_perm
                self._script_head_k = k_latin
                self._script_byte_fallback_ids = _collect_raw_non_ascii_byte_indices(
                    self.tokenizer,
                    perm_to_old,
                    k_latin,
                )
        self._vision_prepass: AppleVisionOCR | None = None
        if warmup:
            self._warmup()

    def _get_confidence_worker(self) -> _StepConfidenceWorker:
        worker = getattr(self, "_confidence_worker", None)
        if worker is None:
            worker = _StepConfidenceWorker()
            self._confidence_worker = worker
        return worker

    def _get_vision_prepass(self) -> AppleVisionOCR:
        if self._vision_prepass is None:
            # 3-band inaccurate/fast-LC Vision gives ~98% token recall for PLD + accurate 360-deg orientation
            self._vision_prepass = AppleVisionOCR(
                level="accurate",
                bands=3,
                language_correction=False,
                auto_orient=False,
            )
        return self._vision_prepass

    def _warmup(self) -> None:
        tiny = Image.new("RGB", (64, 64), (255, 255, 255))
        _ = self.ocr_image(
            tiny,
            output_format="raw",
            crop_margins=False,
            auto_orient=False,
            speculative="off",
            max_tokens=2,
        )
        mx.clear_cache()

    def _build_prompt_ids(
        self,
        num_visual_tokens: int,
        instruction: str,
        *,
        prompt_first: bool | None = None,
    ) -> list[int]:
        use_pf = bool(getattr(self, "prompt_first", False)) if prompt_first is None else bool(prompt_first)
        prefix, suffix = build_ovis_prompt_parts(instruction, prompt_first=use_pf)
        pre_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suf_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        return pre_ids + ([self.image_token_id] * int(num_visual_tokens)) + suf_ids

    def _resolve_uma_cand_view(self) -> Any:
        """Return a lazy-cached zero-copy UMA candidate head view when supported (`fs-9pxn`)."""
        if getattr(self.lm, "_cold_lm_head", None) is not None:
            return None
        tie = bool(getattr(getattr(self.lm, "cfg", None), "tie_word_embeddings", True))
        head_mod = (
            getattr(self.lm, "embed_tokens", None)
            if (getattr(self.lm, "vocab_remap", None) is not None and tie)
            else (getattr(self.lm, "lm_head", None) or getattr(self.lm, "embed_tokens", None))
        )
        if head_mod is None:
            return None
        cache = getattr(self, "_uma_cand_head_cache", None)
        if cache is not None and cache[0] == id(head_mod):
            return cache[1]
        from fast_shared.cold_head import UmaCandidateHeadView  # noqa: PLC0415

        view = UmaCandidateHeadView(head_mod)
        eff = view if view.supported else None
        self._uma_cand_head_cache = (id(head_mod), eff)
        return eff

    def _score_full_vocab_candidates(
        self, hidden_1d: mx.array, valid_ids: np.ndarray
    ) -> np.ndarray | None:
        """Score `O(K)` full-vocab grammar candidates without scanning all `V` rows (`fs-9pxn`)."""
        cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        uma_view = self._resolve_uma_cand_view()
        if uma_view is not None:
            uma_out = uma_view.score_1d(hidden_1d, cids, round_to_bf16=True)
            if uma_out is not None:
                return uma_out
        cand_proj = getattr(self.lm, "project_candidate_logits_fp32", None)
        if not callable(cand_proj):
            return None
        cfg_v = getattr(getattr(self.lm, "cfg", None), "vocab_size", None)
        if cfg_v is not None:
            max_v = int(cfg_v)
        elif getattr(self, "vocab_remap", None) is not None:
            max_v = int(self.vocab_remap.full_vocab_size)
        else:
            max_v = int(len(self._new_to_old))
        in_bounds = (cids >= 0) & (cids < max_v)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)
        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        fl = cand_proj(
            hidden_1d[None, None, :],
            mx.array(np.ascontiguousarray(ids_in, dtype=np.int32), dtype=mx.int32),
            full_vocab=True,
        )
        mx.eval(fl)  # guard: allow-eval (rare cold-vocab grammar fallback)
        scored = np.asarray(fl[0, 0].astype(mx.float32))
        if bool(np.all(in_bounds)):
            return scored
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = scored
        return out

    def begin_document(self, *, reset: bool = True) -> SessionSuffixTree | None:
        """Open a per-PDF bounded `SessionSuffixTree` scope (<= 4 MiB, `adaptive_gate=True`).

        Always resets prior document state when `reset=True` (default) so there is zero
        cross-PDF leakage across back-to-back documents (ReCue invariant).
        """
        if not bool(getattr(self, "cross_page_suffix", True)):
            self._doc_suffix_active = False
            self._doc_suffix_tree = None
            return None
        max_b = min(
            _DEFAULT_PDF_SUFFIX_MAX_BYTES,
            max(65_536, int(getattr(self, "session_suffix_max_bytes", _DEFAULT_PDF_SUFFIX_MAX_BYTES))),
        )
        existing = getattr(self, "_doc_suffix_tree", None)
        if existing is None or int(getattr(existing, "max_bytes", 0)) != max_b:
            self._doc_suffix_tree = SessionSuffixTree(
                max_bytes=max_b,
                max_ngram=4,
                min_ngram=2,
                adaptive_gate=True,
            )
        elif reset:
            existing.reset_session()
        self._doc_suffix_active = True
        return self._doc_suffix_tree

    def reset_document_suffix_tree(self) -> None:
        """Clear and deactivate the per-PDF `SessionSuffixTree` (0 residual cross-PDF state)."""
        existing = getattr(self, "_doc_suffix_tree", None)
        if existing is not None:
            existing.reset_session()
        self._doc_suffix_tree = None
        self._doc_suffix_active = False

    @contextmanager
    def document_suffix_scope(self) -> Iterator[SessionSuffixTree | None]:
        """Re-entrant per-PDF scope that always resets the suffix tree on outer exit."""
        if bool(getattr(self, "_doc_suffix_active", False)):
            yield getattr(self, "_doc_suffix_tree", None)
            return
        tree = self.begin_document(reset=True)
        try:
            yield tree
        finally:
            self.reset_document_suffix_tree()

    def _active_document_suffix_tree(self) -> SessionSuffixTree | None:
        if not bool(getattr(self, "cross_page_suffix", True)):
            return None
        if not bool(getattr(self, "_doc_suffix_active", False)):
            return None
        return getattr(self, "_doc_suffix_tree", None)

    def _ingest_document_suffix_tokens(self, gen_ids: Sequence[int]) -> None:
        st = self._active_document_suffix_tree()
        if st is not None and len(gen_ids) >= st.min_ngram:
            st.add_session_tokens(gen_ids)

    def ocr_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int = 0,
        prompt: str | None = None,
        schema: str | Mapping[str, Any] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        strict_markdown_grammar: bool | None = None,
        zoom_recover: ZoomRecoverMode | None = None,
        crop_margins: bool | None = None,
        auto_orient: bool | None = None,
        adaptive_resolution: bool | None = None,
        deskew: bool | str | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        drop_white_patches: bool | None = None,
        native_pdf_text: str | None = None,
        speculative: SpeculativeMode | None = None,
        draft_k: int | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        pre_analysis: OCRResult | None = None,
        auto_loop_recover: bool | None = None,
        strip_headers_footers: bool | None = None,
        normalize_faded_scans: bool | None = None,
        continue_on_truncation: bool | None = None,
        collect_logprob_confidence: bool | str | None = None,
        ff_splice: bool | None = None,
        _force_loop_breaker: bool = False,
        _loop_retry_depth: int = 0,
        _post_cap_retries: int = 0,
        _continuation_depth: int = 0,
        _vertical_split_retry_depth: int = 0,
        _precomputed_prefill: Mapping[str, Any] | None = None,
    ) -> OCRResult:
        """Run end-to-end OCR on one image with Stage-0 crop/orient/adaptive-res, MRoPE VLM decode, PLD, and Markdown cleanup."""
        fmt: OutputFormat = output_format or self.output_format
        tmode: MarkdownTableMode = table_mode or self.table_mode
        strict_md = self.strict_markdown_grammar if strict_markdown_grammar is None else bool(strict_markdown_grammar)
        zoom_mode = normalize_zoom_recover_mode(self.zoom_recover if zoom_recover is None else zoom_recover)
        if schema is not None:
            zoom_mode = "off"
        do_zoom = zoom_mode != "off"
        do_crop = self.crop_margins if crop_margins is None else bool(crop_margins)
        do_orient = self.auto_orient if auto_orient is None else bool(auto_orient)
        do_adaptive = bool(getattr(self, "adaptive_resolution", True)) if adaptive_resolution is None else bool(adaptive_resolution)
        do_strip_hf = bool(getattr(self, "strip_headers_footers", True)) if strip_headers_footers is None else bool(strip_headers_footers)
        do_norm_scan = bool(getattr(self, "normalize_faded_scans", True)) if normalize_faded_scans is None else bool(normalize_faded_scans)
        do_cont_trunc = bool(getattr(self, "continue_on_truncation", False)) if continue_on_truncation is None else bool(continue_on_truncation)
        eff_deskew = normalize_deskew_mode(getattr(self, "deskew", "off") if deskew is None else deskew)
        eff_drop_white = (
            bool(getattr(self, "drop_white_patches", False))
            if drop_white_patches is None
            else bool(drop_white_patches)
        )
        spec_req: SpeculativeMode = self.speculative if speculative is None else speculative
        has_native_pdf = bool(native_pdf_text and str(native_pdf_text).strip())
        if draft_k is None:
            k_draft = max(self.draft_k, 6) if has_native_pdf else self.draft_k
        else:
            k_draft = max(1, int(draft_k))
        tok_cap = self.max_tokens if max_tokens is None else max(1, int(max_tokens))
        do_loop_recover = bool(getattr(self, "auto_loop_recover", True)) if auto_loop_recover is None else bool(auto_loop_recover)
        eff_loop_breaker = bool(getattr(self, "loop_breaker", False) or _force_loop_breaker)
        eff_conf_mode = _normalize_confidence_mode(
            getattr(self, "collect_logprob_confidence", "auto")
            if collect_logprob_confidence is None
            else collect_logprob_confidence
        )
        eff_ff_splice = _resolve_ovis_ff_splice(
            ff_splice,
            temperature=temperature,
            conf_mode=eff_conf_mode,
        )
        conf_session = (
            _StepConfidenceSession(self._get_confidence_worker())
            if eff_conf_mode in ("auto", "on")
            else None
        )

        instruction = str(prompt) if prompt is not None else _default_instruction(strict_md, tmode)

        mx.clear_cache()
        if hasattr(getattr(self, "lm", None), "set_leading_vocab_slice"):
            self.lm.set_leading_vocab_slice(False)
        t_total0 = time.perf_counter()

        t_prep0 = time.perf_counter()
        if _precomputed_prefill is not None:
            vision_res = _precomputed_prefill["vision_res"]
            vision_ms = float(_precomputed_prefill["vision_ms"])
            deskew_meta: dict[str, Any] | None = _precomputed_prefill["deskew_meta"]
            post_deskew_img = _precomputed_prefill["post_deskew_img"]
            rot_cw = int(_precomputed_prefill["rot_cw"])
            norm_scan_meta: dict[str, Any] | None = _precomputed_prefill["norm_scan_meta"]
            oriented_img = _precomputed_prefill["oriented_img"]
            crop_box: tuple[int, int, int, int] | None = _precomputed_prefill["crop_box"]
            eff_max_pixels = int(_precomputed_prefill["eff_max_pixels"])
            vi = _precomputed_prefill["vi"]
            prompt_ids = _precomputed_prefill["prompt_ids"]
            inputs_embeds = _precomputed_prefill["inputs_embeds"]
            cos_a = _precomputed_prefill["cos_a"]
            sin_a = _precomputed_prefill["sin_a"]
            rope_delta = int(_precomputed_prefill["rope_delta"])
            n_dropped_vis = int(_precomputed_prefill["n_dropped_vis"])
            n_vis_toks = int(_precomputed_prefill["n_vis_toks"])
            seq_len = len(prompt_ids)
            prep_ms = 0.0
            vit_ms = 0.0
            t_prefill0 = time.perf_counter()
        else:
            img = load_image(source)
            vision_res = pre_analysis
            deskew_meta: dict[str, Any] | None = None
            if eff_deskew != "off":
                try:
                    img, d_meta = deskew_document_image(img, mode=eff_deskew)
                    if d_meta.get("applied"):
                        vision_res = None
                        deskew_meta = d_meta
                    elif eff_deskew == "on":
                        deskew_meta = d_meta
                except Exception:
                    if eff_deskew == "on":
                        deskew_meta = {"applied": False, "reason": "deskew_error"}
            vision_ms = float(vision_res.timings.apple_vision_ms) if vision_res is not None else 0.0
            post_deskew_img = img

            # Run lightweight ANE Vision pre-pass when needed for orientation, zoom recovery, or vision+self speculative drafting
            if vision_res is None and (do_orient or do_zoom or spec_req in ("auto", "vision+self")):
                try:
                    vision_res = self._get_vision_prepass().recognize_image(img, page_index=page_index, output_format="raw")
                    vision_ms = float(vision_res.timings.apple_vision_ms)
                except Exception:
                    vision_res = None

            rot_cw = resolve_vision_rotation_cw(vision_res, auto_orient=do_orient)
            if rot_cw != 0:
                img = rotate_image_cw(img, rot_cw)
            norm_scan_meta: dict[str, Any] | None = None
            if do_norm_scan:
                img, norm_scan_meta = normalize_faded_scan_image(img)
            oriented_img = img

            crop_box: tuple[int, int, int, int] | None = None
            if do_crop:
                img, crop_box = crop_to_ink(img, pad_px=self.crop_pad_px)

            if max_pixels is not None:
                eff_max_pixels = max(65_536 if min_pixels is None else max(1024, int(min_pixels)), int(max_pixels))
            elif do_adaptive and vision_res is not None and vision_res.analysis is not None:
                eff_max_pixels = compute_adaptive_max_pixels(
                    vision_res.analysis,
                    oriented_img.size,
                    cropped_size=img.size,
                    low_confidence_escape=bool(getattr(self, "low_confidence_escape", False)),
                )
            else:
                eff_max_pixels = 16_777_216

            eff_min_pixels = _resolve_ovis_min_pixels(
                img.size,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                output_format=fmt,
                schema=schema,
            )
            if (
                do_adaptive
                and min_pixels is None
                and max_pixels is None
                and fmt == "markdown"
                and schema is None
                and vision_res is not None
                and vision_res.analysis is not None
            ):
                up_min = compute_adaptive_min_pixels(
                    vision_res.analysis,
                    oriented_img.size,
                    max_pixels=eff_max_pixels,
                )
                if up_min is not None:
                    eff_min_pixels = max(eff_min_pixels, min(eff_max_pixels, up_min))
            eff_max_pixels = max(eff_min_pixels, eff_max_pixels)

            if eff_min_pixels == 65_536 and eff_max_pixels == 16_777_216:
                vi = build_qwen_vision_inputs(img)
            else:
                vi = build_qwen_vision_inputs(img, min_pixels=eff_min_pixels, max_pixels=eff_max_pixels)
            prompt_ids = self._build_prompt_ids(vi.num_visual_tokens, instruction)
            pos_3d, rope_delta = compute_mrope_positions(
                prompt_ids,
                image_grid_thw=[vi.grid_thw],
                image_token_id=self.image_token_id,
                spatial_merge_size=self.vision_model.spatial_merge_size,
            )
            mrope_sec = self.raw_config.get("text_config", {}).get("rope_parameters", {}).get("mrope_section", (11, 11, 10))
            cos_a, sin_a = precompute_mrope_trig(
                pos_3d,
                rot_dims=self.lm.cfg.rot_dims,
                rope_theta=self.lm.cfg.rope_theta,
                mrope_section=tuple(int(x) for x in mrope_sec),
                dtype=mx.bfloat16,
            )
            patch_sz = int(getattr(getattr(self.vision_model, "cfg", None), "patch_size", 16))
            merge_sz = int(getattr(self.vision_model, "spatial_merge_size", 2))
            block_sz = patch_sz * merge_sz
            keep_mask: np.ndarray | None = None
            if (
                eff_drop_white
                and block_sz > 0
                and vi.resized_height > 0
                and vi.resized_width > 0
                and (vi.resized_height % block_sz) == 0
                and (vi.resized_width % block_sz) == 0
                and ((vi.resized_height // block_sz) * (vi.resized_width // block_sz)) == vi.num_visual_tokens
            ):
                km = compute_safe_white_patch_keep_mask(
                    img,
                    vi.resized_height,
                    vi.resized_width,
                    patch_size=patch_sz,
                    merge_size=merge_sz,
                )
                if int(km.sum()) < vi.num_visual_tokens:
                    keep_mask = km

            px_mx = mx.array(vi.pixel_values)
            mx.eval(cos_a, sin_a, px_mx)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            t_vit0 = time.perf_counter()
            vis_feats = self.vision_model(px_mx, [vi.grid_thw])
            mx.eval(vis_feats)
            vit_ms = (time.perf_counter() - t_vit0) * 1000.0

            t_prefill0 = time.perf_counter()
            img_start = prompt_ids.index(self.image_token_id)
            n_full_vis = int(vis_feats.shape[0])
            n_dropped_vis = 0
            if keep_mask is not None and len(keep_mask) == n_full_vis:
                kept_vis_idx = np.flatnonzero(keep_mask).astype(np.int32)
                n_kept_vis = int(kept_vis_idx.size)
                if 0 < n_kept_vis < n_full_vis:
                    n_dropped_vis = n_full_vis - n_kept_vis
                    full_seq_len = len(prompt_ids)
                    vis_feats = mx.take(vis_feats, mx.array(kept_vis_idx, dtype=mx.int32), axis=0)
                    prompt_ids = (
                        prompt_ids[:img_start]
                        + ([self.image_token_id] * n_kept_vis)
                        + prompt_ids[img_start + n_full_vis :]
                    )
                    seq_keep = np.concatenate(
                        [
                            np.arange(0, img_start, dtype=np.int32),
                            int(img_start) + kept_vis_idx,
                            np.arange(img_start + n_full_vis, full_seq_len, dtype=np.int32),
                        ],
                        axis=0,
                    )
                    seq_keep_mx = mx.array(seq_keep, dtype=mx.int32)
                    cos_a = mx.take(cos_a, seq_keep_mx, axis=2)
                    sin_a = mx.take(sin_a, seq_keep_mx, axis=2)
                    rope_delta = int(rope_delta) + int(n_dropped_vis)

            seq_len = len(prompt_ids)
            n_vis_toks = int(vis_feats.shape[0])
            prompt_mx = mx.array([prompt_ids], dtype=mx.int32)
            text_emb = self.lm.embed_tokens(prompt_mx)
            img_end = img_start + n_vis_toks
            inputs_embeds = mx.concatenate(
                [
                    text_emb[:, :img_start, :],
                    vis_feats[None, :, :].astype(text_emb.dtype),
                    text_emb[:, img_end:, :],
                ],
                axis=1,
            )
            del vis_feats

        kv_step = max(256, min(512, seq_len + tok_cap + 64))
        head_dim = int(getattr(getattr(self.lm, "cfg", None), "head_dim", 256))
        use_kv_mode = resolve_ovis_kv_mode(
            getattr(self, "kv_i8", "auto"),
            batch_size=1,
            alloc_ctx=seq_len + tok_cap,
            head_dim=head_dim,
        )
        lm_hidden = int(getattr(getattr(self.lm, "cfg", None), "hidden_size", 1024))
        use_gdn_mode = resolve_ovis_gdn_state_mode(
            getattr(self, "gdn_state_mode", "auto"),
            batch_size=1,
            hidden_size=lm_hidden,
        )
        cache = _make_hybrid_cache(
            self.lm,
            kv_step=kv_step,
            kv_i8=use_kv_mode,
            gdn_state_mode=use_gdn_mode,
            batch_size=1,
        )
        if self.prefill_chunk_size > 0 and seq_len > self.prefill_chunk_size:
            last_h: mx.array | None = None
            for c0 in range(0, seq_len, self.prefill_chunk_size):
                c1 = min(seq_len, c0 + self.prefill_chunk_size)
                ch = self.lm.forward_hidden(
                    inputs_embeds=inputs_embeds[:, c0:c1, :],
                    cache=cache,
                    rope_trig=(cos_a[:, :, c0:c1, :], sin_a[:, :, c0:c1, :]),
                )
                mx.eval(ch)  # guard: allow-eval
                last_h = ch[:, -1:, :]
            assert last_h is not None
        else:
            h_full = self.lm.forward_hidden(
                inputs_embeds=inputs_embeds,
                cache=cache,
                rope_trig=(cos_a, sin_a),
            )
            last_h = h_full[:, -1:, :]

        vocab_limit = len(self._new_to_old) if getattr(self, "vocab_remap", None) is None else None
        need_conf = conf_session is not None
        script_head_k = getattr(self, "_script_head_k", None)
        byte_fb_ids: frozenset[int] = getattr(self, "_script_byte_fallback_ids", frozenset())
        page_routed_slice = bool(
            schema is None
            and script_head_k is not None
            and getattr(self, "script_head_routing", False)
            and hasattr(self.lm, "set_leading_vocab_slice")
            and should_use_latin_head_slice(
                vision_res,
                native_pdf_text=native_pdf_text,
                schema=schema,
                temperature=temperature,
            )
        )
        page_slice_active = page_routed_slice
        slice_fallback_steps = 0
        slice_tail_latched = False
        if hasattr(self.lm, "set_leading_vocab_slice"):
            self.lm.set_leading_vocab_slice(page_slice_active)

        def _on_slice_fallback() -> None:
            nonlocal slice_fallback_steps
            slice_fallback_steps += 1

        def _on_slice_tail_hit() -> None:
            nonlocal page_slice_active, slice_tail_latched
            page_slice_active = False
            slice_tail_latched = True
            if hasattr(self.lm, "set_leading_vocab_slice"):
                self.lm.set_leading_vocab_slice(False)

        def _eval_logits_argmax(
            logits_mx: mx.array,
            h_keep: mx.array,
        ) -> tuple[int, tuple[float, float, float] | None, mx.array]:
            nonlocal page_slice_active, slice_fallback_steps, slice_tail_latched
            l2d = logits_mx[0]
            if vocab_limit is not None and int(l2d.shape[-1]) > vocab_limit:
                l2d = l2d[:, :vocab_limit]
            if need_conf or page_slice_active:
                i_mx, s_mx = gpu_argmax_conf(l2d)
                mx.eval(h_keep, i_mx, s_mx)  # guard: allow-eval
                i_val = int(i_mx.tolist()[0])  # guard: allow-sync
                s_row = s_mx.tolist()[0]  # guard: allow-sync
                st: tuple[float, float, float] | None = (float(s_row[0]), float(s_row[1]), float(s_row[2]))
                if page_slice_active and (
                    (float(s_row[0]) - float(s_row[1])) < _SCRIPT_HEAD_FALLBACK_MARGIN or i_val in byte_fb_ids
                ):
                    slice_fallback_steps += 1
                    full_mx = self.lm.project_logits(h_keep, full_vocab=True)
                    full_l2d = full_mx[0]
                    if vocab_limit is not None and int(full_l2d.shape[-1]) > vocab_limit:
                        full_l2d = full_l2d[:, :vocab_limit]
                    if need_conf:
                        fi_mx, fs_mx = gpu_argmax_conf(full_l2d)
                        mx.eval(fi_mx, fs_mx)  # guard: allow-eval
                        i_val = int(fi_mx.tolist()[0])  # guard: allow-sync
                        fs_row = fs_mx.tolist()[0]  # guard: allow-sync
                        st = (float(fs_row[0]), float(fs_row[1]), float(fs_row[2]))
                    else:
                        fi_mx = gpu_argmax_nan(full_l2d)
                        mx.eval(fi_mx)  # guard: allow-eval
                        i_val = int(fi_mx.tolist()[0])  # guard: allow-sync
                        st = None
                    l2d = full_l2d
                    if script_head_k is not None and i_val >= int(script_head_k):
                        page_slice_active = False
                        slice_tail_latched = True
                        if hasattr(self.lm, "set_leading_vocab_slice"):
                            self.lm.set_leading_vocab_slice(False)
                return i_val, (st if need_conf else None), l2d
            i_mx = gpu_argmax_nan(l2d)
            mx.eval(h_keep, i_mx)  # guard: allow-eval
            return int(i_mx.tolist()[0]), None, l2d  # guard: allow-sync

        try:
            logits0_mx = self.lm.project_logits(last_h)
            idx0_val, stats0_val, logits0_2d = _eval_logits_argmax(logits0_mx, last_h)
        except BaseException:
            if hasattr(self.lm, "set_leading_vocab_slice"):
                self.lm.set_leading_vocab_slice(False)
            raise
        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0

        # Prepare grammars / drafter for decode
        t_dec0 = time.perf_counter()
        stop_ids = self.tokenizer.stop_token_ids

        json_gram: GrammarHelper | None = None
        json_matcher: Any | None = None
        gaad_verifier: ZeroCloneGaaDSpeculativeVerifier | None = None
        if schema is not None:
            schema_norm = normalize_json_schema(schema)
            json_gram = GrammarHelper(self.tokenizer.llguidance_tokenizer(), schema_norm, new_to_old=self._new_to_old)
            json_matcher = json_gram.new_matcher()
            if _matcher_supports_zero_clone(json_matcher):
                gaad_stop_ids = frozenset(int(t) for t in stop_ids) | frozenset((int(json_gram.eos_token_id),))
                gaad_verifier = ZeroCloneGaaDSpeculativeVerifier(
                    gaad_stop_ids,
                    vocab_size=self.tokenizer.vocab_size,
                    new_to_old=self._new_to_old,
                    old_to_new=self._old_to_new,
                    json_gram=json_gram,
                )

        table_gram: DynamicTableRowGrammar | None = (
            DynamicTableRowGrammar(self.tokenizer.llguidance_tokenizer())
            if (strict_md and json_matcher is None)
            else None
        )

        primary_pld_ids: list[int] = []
        extra_pld_ids: list[list[int]] = []
        primary_pld_txt, extra_pld_txts = build_ordered_pld_corpus(
            vision_res,
            native_pdf_text=native_pdf_text,
        )
        if primary_pld_txt:
            primary_pld_ids = self.tokenizer.encode(primary_pld_txt, add_special_tokens=False)
        for extra_txt in extra_pld_txts:
            eids = self.tokenizer.encode(extra_txt, add_special_tokens=False)
            if eids:
                extra_pld_ids.append(eids)

        if spec_req == "off" or float(temperature) > 0.0:
            eff_spec = "off"
        elif spec_req == "auto":
            eff_spec = "vision+self" if primary_pld_ids else "self"
        elif spec_req == "vision+self" and not primary_pld_ids:
            eff_spec = "self"
        else:
            eff_spec = spec_req

        doc_suffix_tree = self._active_document_suffix_tree()
        if doc_suffix_tree is not None:
            doc_suffix_tree.begin_request(())

        local_drafter = (
            OCRPLDDrafter(
                primary_pld_ids if eff_spec == "vision+self" else (),
                extra_token_ids=extra_pld_ids if eff_spec == "vision+self" else (),
                max_ngram=4,
                min_ngram=2,
                max_k=k_draft,
            )
            if eff_spec != "off"
            else None
        )
        drafter: Any = (
            _DocumentSessionPLDDrafter(local_drafter, doc_suffix_tree, max_k=k_draft)
            if (local_drafter is not None and doc_suffix_tree is not None)
            else local_drafter
        )

        def _decode_tokens(tids: Sequence[int]) -> str:
            return self.tokenizer.decode(list(tids), skip_special_tokens=False)

        _loop_decode_fn = _make_loop_decode_fn(self.tokenizer)

        def _pick_token(
            step_logits_1d: np.ndarray,
            *,
            hidden_1d: mx.array | None,
            recent_tokens: Sequence[int],
            table_gram_override: DynamicTableRowGrammar | None = None,
            json_matcher_override: Any | None = None,
        ) -> int:
            work = step_logits_1d
            if self.vocab_remap is None and len(work) > len(self._new_to_old):
                work = work[: len(self._new_to_old)]
            argmax_idx = safe_argmax_1d(work)
            if eff_loop_breaker:
                pen = compute_loop_breaker_penalties(
                    recent_tokens,
                    window=96,
                    min_prior_hits=4,
                    base_penalty=8.0,
                    stop_token_ids=stop_ids,
                    decode_fn=_loop_decode_fn,
                )
                if pen:
                    work, argmax_idx = apply_loop_breaker_penalties_1d(work, pen, self._old_to_new)

            active_json_matcher = json_matcher_override if json_matcher_override is not None else json_matcher
            chosen_tok: int | None = None
            if active_json_matcher is not None and json_gram is not None:
                def _lazy_full() -> np.ndarray:
                    assert hidden_1d is not None
                    fl = self.lm.project_logits(hidden_1d[None, None, :], full_vocab=True)
                    mx.eval(fl)  # guard: allow-eval (rare cold-vocab grammar fallback)
                    return np.asarray(fl[0, 0].astype(mx.float32))

                def _lazy_full_candidates(valid_ids: np.ndarray) -> np.ndarray | None:
                    assert hidden_1d is not None
                    return self._score_full_vocab_candidates(hidden_1d, valid_ids)

                can_fb = bool(self.lm.has_full_vocab_fallback and hidden_1d is not None)
                can_cand = bool(
                    can_fb
                    and (
                        callable(getattr(self.lm, "project_candidate_logits_fp32", None))
                        or self._resolve_uma_cand_view() is not None
                    )
                )
                tok_i, _ = json_gram.pick_valid_token(
                    active_json_matcher,
                    work,
                    argmax_idx,
                    temperature=temperature,
                    top_p=1.0,
                    fallback_to_full_vocab=can_fb,
                    full_logits_1d=_lazy_full if can_fb else None,
                    full_candidate_logits_fn=_lazy_full_candidates if can_cand else None,
                )
                chosen_tok = int(tok_i)
            else:
                active_table_gram = table_gram_override if table_gram_override is not None else table_gram
                if active_table_gram is not None and active_table_gram.is_active:
                    full_mask = active_table_gram.prepare_mask(vocab_size=self.tokenizer.vocab_size)
                    if full_mask is not None:
                        active_mask = full_mask[self._new_to_old[: len(work)]]
                        if np.any(active_mask):
                            masked = np.where(active_mask, work, -1e9)
                            chosen_tok = int(self._new_to_old[safe_argmax_1d(masked)])

            if chosen_tok is None:
                if float(temperature) <= 0.0:
                    chosen_tok = int(self._new_to_old[argmax_idx])
                else:
                    chosen_tok = int(
                        sample_unconstrained(
                            work,
                            self._new_to_old,
                            argmax_idx,
                            temperature=temperature,
                            top_p=1.0,
                        )
                    )

            if conf_session is not None and chosen_tok not in stop_ids:
                old_to_new = self._old_to_new
                c_idx = int(old_to_new[chosen_tok]) if old_to_new is not None else int(chosen_tok)
                conf_session.submit(work, c_idx)
            return chosen_tok

        def _pick_token_gpu(
            top1_idx: int,
            stats: tuple[float, float, float] | None,
            lazy_logits_fn: Callable[[], np.ndarray],
            *,
            hidden_1d: mx.array | None,
            recent_tokens: Sequence[int],
            table_gram_override: DynamicTableRowGrammar | None = None,
            json_matcher_override: Any | None = None,
        ) -> int:
            vocab_len = len(self._new_to_old)
            if float(temperature) > 0.0 or top1_idx < 0 or top1_idx >= vocab_len:
                return _pick_token(
                    lazy_logits_fn(),
                    hidden_1d=hidden_1d,
                    recent_tokens=recent_tokens,
                    table_gram_override=table_gram_override,
                    json_matcher_override=json_matcher_override,
                )

            if eff_loop_breaker:
                pen = compute_loop_breaker_penalties(
                    recent_tokens,
                    window=96,
                    min_prior_hits=4,
                    base_penalty=8.0,
                    stop_token_ids=stop_ids,
                    decode_fn=_loop_decode_fn,
                )
                if pen:
                    orig_top1 = int(self._new_to_old[top1_idx])
                    top1_pen = float(pen.get(orig_top1, 0.0))
                    # Penalties in `pen` are strictly positive subtractions: when top-1 is unpenalized,
                    # or its top1-top2 margin exceeds its penalty, argmax is mathematically invariant.
                    can_skip_pen = top1_pen <= 0.0 or (
                        stats is not None
                        and math.isfinite(stats[0])
                        and stats[1] > -1e29
                        and (float(stats[0]) - float(stats[1])) > (top1_pen + 1e-4)
                    )
                    if not can_skip_pen:
                        return _pick_token(
                            lazy_logits_fn(),
                            hidden_1d=hidden_1d,
                            recent_tokens=recent_tokens,
                            table_gram_override=table_gram_override,
                            json_matcher_override=json_matcher_override,
                        )

            active_json_matcher = json_matcher_override if json_matcher_override is not None else json_matcher
            if active_json_matcher is not None and json_gram is not None:
                return _pick_token(
                    lazy_logits_fn(),
                    hidden_1d=hidden_1d,
                    recent_tokens=recent_tokens,
                    table_gram_override=table_gram_override,
                    json_matcher_override=json_matcher_override,
                )

            active_table_gram = table_gram_override if table_gram_override is not None else table_gram
            if active_table_gram is not None and active_table_gram.is_active:
                full_mask = active_table_gram.prepare_mask(vocab_size=self.tokenizer.vocab_size)
                if full_mask is not None:
                    cand_tok = int(self._new_to_old[top1_idx])
                    if not bool(full_mask[cand_tok]):
                        return _pick_token(
                            lazy_logits_fn(),
                            hidden_1d=hidden_1d,
                            recent_tokens=recent_tokens,
                            table_gram_override=table_gram_override,
                            json_matcher_override=json_matcher_override,
                        )

            chosen_tok = int(self._new_to_old[top1_idx])
            if conf_session is not None and chosen_tok not in stop_ids and stats is not None:
                lp, margin = stats_to_logprob_margin(stats[0], stats[1], stats[2])
                conf_session.record_direct(lp, margin)
            return chosen_tok

        gen_ids: list[int] = []
        drafted_tokens = 0
        accepted_draft_tokens = 0
        verify_passes = 0
        hit_eos = False

        # Fold any deterministic upfront JSON grammar prefix before sampling first token
        has_full_vocab_fb = bool(getattr(self.lm, "has_full_vocab_fallback", False))
        pending_tokens: list[int] = []
        if json_matcher is not None and json_gram is not None and json_gram.upfront_ff:
            if not eff_ff_splice and callable(getattr(json_matcher, "rollback", None)):
                json_matcher.rollback(len(json_gram.upfront_ff))
            else:
                for ft in json_gram.upfront_ff:
                    fti = int(ft)
                    if len(gen_ids) >= tok_cap:
                        break
                    if fti in stop_ids:
                        hit_eos = True
                        break
                    if not _ovis_can_bypass_ff_token(
                        fti,
                        stop_ids=stop_ids,
                        vocab_size=self.tokenizer.vocab_size,
                        old_to_new=self._old_to_new,
                        has_full_vocab_fallback=has_full_vocab_fb,
                    ):
                        break
                    gen_ids.append(fti)
                    pending_tokens.append(fti)
                if len(gen_ids) < len(json_gram.upfront_ff) and callable(getattr(json_matcher, "rollback", None)):
                    json_matcher.rollback(len(json_gram.upfront_ff) - len(gen_ids))

        if not hit_eos and len(gen_ids) < tok_cap and not (json_matcher is not None and json_matcher.is_stopped()):
            if pending_tokens:
                for up_off in range(0, len(pending_tokens), _OVIS_GAAD_MAX_VERIFY_SEQ):
                    up_chunk = pending_tokens[up_off : up_off + _OVIS_GAAD_MAX_VERIFY_SEQ]
                    sh_up = self.lm.forward_hidden(
                        mx.array([up_chunk], dtype=mx.int32),
                        cache,
                        rope_offset_delta=rope_delta,
                    )
                    last_h = sh_up[:, -1:, :]
                logits0_mx = self.lm.project_logits(last_h)
                idx0_val, stats0_val, logits0_2d = _eval_logits_argmax(logits0_mx, last_h)
                pending_tokens = []

            def _lazy0() -> np.ndarray:
                f32 = logits0_2d[0].astype(mx.float32)
                mx.eval(f32)  # guard: allow-eval
                return np.asarray(f32)  # guard: allow-sync

            first_tok = _pick_token_gpu(
                idx0_val,
                stats0_val,
                _lazy0,
                hidden_1d=last_h[0, 0],
                recent_tokens=gen_ids,
            )
            del logits0_mx, logits0_2d
            if first_tok in stop_ids:
                hit_eos = True
            else:
                gen_ids.append(first_tok)
                pending_tokens = [first_tok]
                if json_matcher is not None:
                    json_matcher.consume_token(first_tok)
                    if not json_matcher.is_stopped():
                        if eff_ff_splice:
                            ff = _take_bypassable_ovis_ff(
                                json_matcher,
                                stop_ids,
                                vocab_size=self.tokenizer.vocab_size,
                                old_to_new=self._old_to_new,
                                has_full_vocab_fallback=has_full_vocab_fb,
                            )
                            if ff:
                                used = ff[: max(0, tok_cap - len(gen_ids))]
                                if used:
                                    json_matcher.consume_tokens(used)
                                    gen_ids.extend(used)
                                    pending_tokens.extend(used)
                                    if json_matcher.is_stopped():
                                        pending_tokens = []
                    else:
                        pending_tokens = []
                elif table_gram is not None:
                    ff = _consume_table_token_and_ff(
                        table_gram,
                        first_tok,
                        decode_fn=_decode_tokens,
                        stop_ids=stop_ids,
                    )
                    if ff:
                        used = ff[: max(0, tok_cap - len(gen_ids))]
                        gen_ids.extend(used)
                        pending_tokens.extend(used)

        can_loop_recover = bool(
            do_loop_recover
            and int(_loop_retry_depth) < 2
            and float(temperature) <= 0.0
            and tok_cap >= 32
            and (crop_box is not None or not eff_loop_breaker)
        )
        # The last retry (loop breaker forced, or depth 2) cannot retry again; without this guard it decodes unchecked to
        # the cap. It keeps the same check and stops once a loop has persisted for `_FINAL_LOOP_STOP_TOKENS`.
        guard_last_retry = bool(
            do_loop_recover
            and int(_loop_retry_depth) >= 1
            and not can_loop_recover
            and float(temperature) <= 0.0
            and tok_cap >= 32
        )
        loop_run: tuple[int, tuple[int, int]] | None = None  # (gen length at the run's first firing check, that hit)
        loop_miss_streak = 0
        stopped_on_loop = False
        aborted_loop: tuple[int, int] | None = None
        next_loop_check = 16

        while pending_tokens and len(gen_ids) < tok_cap and not hit_eos:
            if json_matcher is not None and json_matcher.is_stopped():
                break
            if can_loop_recover and len(gen_ids) >= next_loop_check:
                aborted_loop = detect_catastrophic_token_loop(gen_ids, decode_fn=_decode_tokens)
                if aborted_loop is not None:
                    break
                next_loop_check = len(gen_ids) + 8
            elif guard_last_retry and len(gen_ids) >= next_loop_check:
                hit = detect_catastrophic_token_loop(gen_ids, decode_fn=_decode_tokens)
                if hit is None:
                    if loop_run is not None:
                        loop_miss_streak += 1
                        if loop_miss_streak >= 3:
                            loop_run = None
                            loop_miss_streak = 0
                else:
                    loop_miss_streak = 0
                    if loop_run is None:
                        loop_run = (len(gen_ids), hit)
                    if len(gen_ids) - loop_run[0] >= _FINAL_LOOP_STOP_TOKENS:
                        stopped_on_loop = True
                        break
                next_loop_check = len(gen_ids) + 8
            rem = tok_cap - len(gen_ids)
            if (
                drafter is not None
                and json_matcher is not None
                and json_gram is not None
                and gaad_verifier is not None
                and rem >= 2
            ):
                # Keep every verify forward pass `<= _OVIS_GAAD_MAX_VERIFY_SEQ` (16) so FP32 GDN
                # stays strictly on the 0.0 ULP exact-order decode kernel.
                if len(pending_tokens) >= _OVIS_GAAD_MAX_VERIFY_SEQ:
                    pend_prefix = pending_tokens[:-1]
                    for p_off in range(0, len(pend_prefix), _OVIS_GAAD_MAX_VERIFY_SEQ):
                        p_chunk = pend_prefix[p_off : p_off + _OVIS_GAAD_MAX_VERIFY_SEQ]
                        _ = self.lm.forward_hidden(
                            mx.array([p_chunk], dtype=mx.int32),
                            cache,
                            rope_offset_delta=rope_delta,
                        )
                    pending_tokens = [pending_tokens[-1]]
                if eff_ff_splice:
                    _sync_pld_committed_state(drafter, gen_ids, mode=eff_spec)
                draft_plan = _plan_ovis_json_gaad_drafts(
                    gaad_verifier,
                    json_matcher,
                    gen_ids,
                    drafter,
                    mode=eff_spec,
                    k_draft=k_draft,
                    rem=rem,
                    ff_splice=eff_ff_splice,
                    pending_len=len(pending_tokens),
                    max_verify_len=_OVIS_GAAD_MAX_VERIFY_SEQ,
                )
                if draft_plan:
                    draft_toks = [int(t) for t, _ in draft_plan]
                    m_pend = len(pending_tokens)
                    k_len = len(draft_toks)
                    drafted_tokens += k_len
                    verify_passes += 1

                    seq = [int(t) for t in pending_tokens] + draft_toks
                    inp = mx.array([seq], dtype=mx.int32)
                    kv_prev_offsets: list[int] = []
                    for entry in cache:
                        if isinstance(entry, GrowingKVCache):
                            kv_prev_offsets.append(entry.offset)
                        elif isinstance(entry, DeltaSlotCache):
                            entry.record_verify_trace = True

                    conv_k = self.lm.cfg.linear_conv_kernel_dim
                    gaad_emitted_n = 0
                    try:
                        hidden = self.lm.forward_hidden(inp, cache, rope_offset_delta=rope_delta)
                        verify_hidden = hidden[:, m_pend - 1 :, :]
                        logits = self.lm.project_logits(verify_hidden)
                        logits_2d = logits[0]
                        if vocab_limit is not None and int(logits_2d.shape[-1]) > int(vocab_limit):
                            logits_2d = logits_2d[:, : int(vocab_limit)]
                        if need_conf:
                            idx_mx, stats_mx = gpu_argmax_conf(logits_2d)
                            mx.eval(verify_hidden, idx_mx, stats_mx)  # guard: allow-eval
                            idx_list = idx_mx.tolist()  # guard: allow-sync
                            stats_list: list[list[float]] | None = stats_mx.tolist()  # guard: allow-sync
                        else:
                            idx_mx = gpu_argmax_nan(logits_2d)
                            mx.eval(verify_hidden, idx_mx)  # guard: allow-eval
                            idx_list = idx_mx.tolist()  # guard: allow-sync
                            stats_list = None

                        def _lazy_gaad_row(row_src: mx.array) -> np.ndarray:
                            row_f32 = row_src.astype(mx.float32)
                            mx.eval(row_f32)  # guard: allow-eval
                            return np.asarray(row_f32)  # guard: allow-sync

                        def _pick_gaad_slot(slot_j: int, cur_matcher: Any, hist: list[int]) -> int:
                            raw_idx = int(idx_list[slot_j])
                            raw_row = stats_list[slot_j] if stats_list is not None else None
                            st_i = (
                                (float(raw_row[0]), float(raw_row[1]), float(raw_row[2]))
                                if (need_conf and raw_row is not None)
                                else None
                            )
                            row_mx = logits_2d[slot_j]
                            return _pick_token_gpu(
                                raw_idx,
                                st_i,
                                lambda r=row_mx: _lazy_gaad_row(r),
                                hidden_1d=verify_hidden[0, slot_j],
                                recent_tokens=hist,
                                json_matcher_override=cur_matcher,
                            )

                        gaad_res = _verify_ovis_json_gaad_round(
                            gaad_verifier,
                            json_matcher,
                            pending_tokens,
                            draft_plan,
                            _pick_gaad_slot,
                            emitted_history=gen_ids,
                            max_new_tokens=rem,
                            ff_splice=eff_ff_splice,
                            has_full_vocab_fallback=has_full_vocab_fb,
                        )
                        gaad_emitted_n = len(gaad_res["emitted"])
                        consumed_inputs = int(gaad_res["kv_keep_inputs"])
                        total_verify_len = m_pend + k_len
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
                                    entry.rollback_to_accepted(consumed_inputs, conv_k)
                            to_eval: list[mx.array] = []
                            for entry in cache:
                                if isinstance(entry, DeltaSlotCache):
                                    to_eval.extend(entry.eval_arrays())
                            if to_eval:
                                mx.eval(*to_eval)  # guard: allow-eval
                    except BaseException:
                        if gaad_emitted_n > 0:
                            json_matcher.rollback(gaad_emitted_n)
                        kv_idx = 0
                        for entry in cache:
                            if isinstance(entry, GrowingKVCache) and kv_idx < len(kv_prev_offsets):
                                entry.rewind_to(kv_prev_offsets[kv_idx])
                                kv_idx += 1
                            elif isinstance(entry, DeltaSlotCache):
                                if entry._verify_trace is not None or entry._tree_wy_pending is not None:
                                    entry.rollback_to_accepted(0, conv_k)
                                else:
                                    entry.record_verify_trace = False
                        raise

                    accepted_draft_tokens += int(gaad_res["accepted_drafts"])
                    if isinstance(drafter, _DocumentSessionPLDDrafter):
                        drafter.record_outcome(k_len, int(gaad_res["accepted_drafts"]))
                    gen_ids.extend(gaad_res["emitted"])
                    if eff_ff_splice:
                        _advance_pld_cursor_committed(drafter, gen_ids, mode=eff_spec)
                    if gaad_res["hit_eos"]:
                        hit_eos = True
                    next_pending = list(gaad_res["next_pending"])
                    if hit_eos or gaad_res["stopped"] or not next_pending or len(gen_ids) >= tok_cap:
                        break
                    pending_tokens = next_pending
                    continue
            elif drafter is not None and len(pending_tokens) == 1 and rem >= 2:
                drafts = drafter.draft(gen_ids, mode=eff_spec, max_k=min(k_draft, rem - 1))
                if json_matcher is not None and json_gram is not None and drafts:
                    # Legacy clone-only fallback (matchers exposing `try_consume_tokens`/`consume_tokens`/`rollback`
                    # take the unified zero-clone `gaad_verifier` branch above).
                    drafts = _filter_json_safe_drafts(
                        json_matcher,
                        json_gram,
                        drafts,
                        vocab_size=self.tokenizer.vocab_size,
                        stop_ids=stop_ids,
                        new_to_old=self._new_to_old,
                        old_to_new=self._old_to_new,
                        splice_ff=False,
                    )
                elif table_gram is not None and drafts:
                    drafts = _filter_table_safe_drafts(
                        table_gram,
                        drafts,
                        decode_fn=_decode_tokens,
                        vocab_size=self.tokenizer.vocab_size,
                        stop_ids=stop_ids,
                        old_to_new=self._old_to_new,
                    )
                if drafts and json_matcher is not None and not supports_zero_clone_rollback(json_matcher, len(drafts)) and not supports_deep_copy(json_matcher):
                    drafts = drafts[: _effective_rollback_cap(json_matcher, len(drafts))]
                if drafts:
                    last_tok = pending_tokens[0]
                    drafted_tokens += len(drafts)
                    verify_passes += 1
                    spec_gram = table_gram.clone() if table_gram is not None else None
                    use_zc_json = (
                        json_matcher is not None
                        and supports_zero_clone_rollback(json_matcher, len(drafts))
                    )
                    spec_json_matcher = (
                        json_matcher
                        if use_zc_json
                        else (json_matcher.deep_copy() if json_matcher is not None else None)
                    )
                    spec_json_consumed = 0
                    spec_json_stopped_early = False
                    json_stop_sentinel: int = (
                        int(json_gram.eos_token_id)
                        if (json_gram is not None and int(getattr(json_gram, "eos_token_id", -1)) in stop_ids)
                        else (next(iter(stop_ids)) if stop_ids else -1)
                    )

                    def _pick_spec_gpu(
                        step_idx: int,
                        top1_idx: int,
                        stats: tuple[float, float, float] | None,
                        lazy_fn: Callable[[], np.ndarray],
                    ) -> int:
                        nonlocal spec_json_stopped_early, spec_json_consumed
                        if spec_json_matcher is not None and spec_json_matcher.is_stopped():
                            spec_json_stopped_early = True
                            return json_stop_sentinel

                        tok = _pick_token_gpu(
                            top1_idx,
                            stats,
                            lazy_fn,
                            hidden_1d=None,
                            recent_tokens=gen_ids + drafts[:step_idx],
                            table_gram_override=spec_gram,
                            json_matcher_override=spec_json_matcher,
                        )
                        if step_idx < len(drafts) and tok == int(drafts[step_idx]) and tok not in stop_ids:
                            if spec_gram is not None:
                                _ = spec_gram.advance_text_and_maybe_lock(_decode_tokens([tok]), tok)
                            if spec_json_matcher is not None:
                                if use_zc_json:
                                    if int(spec_json_matcher.try_consume_tokens([tok])) != 1:
                                        raise RuntimeError(
                                            f"Speculative JSON matcher failed to consume verified token {tok}"
                                        )
                                    spec_json_consumed += 1
                                else:
                                    if spec_json_matcher.consume_token(tok) is False:
                                        raise RuntimeError(
                                            f"Speculative JSON matcher failed to consume verified token {tok}"
                                        )
                        return tok

                    try:
                        emitted, _acc_h, n_matched = verify_draft_sequence_b1(
                            self.lm,
                            cache,
                            last_tok,
                            drafts,
                            pick_token_gpu_fn=_pick_spec_gpu,
                            need_conf=need_conf,
                            vocab_limit=vocab_limit,
                            stop_token_ids=stop_ids,
                            rope_offset_delta=rope_delta,
                            slice_fallback_margin=(_SCRIPT_HEAD_FALLBACK_MARGIN if page_slice_active else None),
                            slice_leading_k=script_head_k,
                            slice_byte_fallback_ids=(byte_fb_ids if page_slice_active else None),
                            on_slice_fallback=_on_slice_fallback,
                            on_slice_tail_hit=_on_slice_tail_hit,
                        )
                    finally:
                        if use_zc_json and spec_json_consumed > 0 and json_matcher is not None:
                            rollback_matcher_exact(json_matcher, spec_json_consumed)
                    accepted_draft_tokens += int(n_matched)
                    if isinstance(drafter, _DocumentSessionPLDDrafter):
                        drafter.record_outcome(len(drafts), int(n_matched))
                    next_pending: list[int] = []
                    for idx_e, etok in enumerate(emitted):
                        last_e = idx_e == (len(emitted) - 1)
                        if last_e and spec_json_stopped_early:
                            next_pending = []
                            break
                        if etok in stop_ids:
                            hit_eos = True
                            break
                        if len(gen_ids) >= tok_cap:
                            break
                        gen_ids.append(etok)
                        next_pending = [etok]
                        if json_matcher is not None:
                            json_matcher.consume_token(etok)
                            if json_matcher.is_stopped():
                                if last_e:
                                    next_pending = []
                                    break
                                continue
                            if last_e and eff_ff_splice:
                                ff = _take_bypassable_ovis_ff(
                                    json_matcher,
                                    stop_ids,
                                    vocab_size=self.tokenizer.vocab_size,
                                    old_to_new=self._old_to_new,
                                    has_full_vocab_fallback=has_full_vocab_fb,
                                )
                                if ff:
                                    used = ff[: max(0, tok_cap - len(gen_ids))]
                                    if used:
                                        json_matcher.consume_tokens(used)
                                        gen_ids.extend(used)
                                        next_pending.extend(used)
                                        if json_matcher.is_stopped():
                                            next_pending = []
                                            break
                        elif table_gram is not None:
                            ff = _consume_table_token_and_ff(
                                table_gram,
                                etok,
                                decode_fn=_decode_tokens,
                                stop_ids=stop_ids,
                            )
                            if last_e and ff:
                                used = ff[: max(0, tok_cap - len(gen_ids))]
                                gen_ids.extend(used)
                                next_pending.extend(used)
                    if hit_eos or not next_pending or len(gen_ids) >= tok_cap:
                        break
                    pending_tokens = next_pending
                    continue

            if len(pending_tokens) > _OVIS_GAAD_MAX_VERIFY_SEQ:
                ord_prefix = pending_tokens[:-1]
                for o_off in range(0, len(ord_prefix), _OVIS_GAAD_MAX_VERIFY_SEQ):
                    o_chunk = ord_prefix[o_off : o_off + _OVIS_GAAD_MAX_VERIFY_SEQ]
                    _ = self.lm.forward_hidden(
                        mx.array([o_chunk], dtype=mx.int32),
                        cache,
                        rope_offset_delta=rope_delta,
                    )
                pending_tokens = [pending_tokens[-1]]
            step_arr = mx.array([pending_tokens], dtype=mx.int32)
            sh = self.lm.forward_hidden(step_arr, cache, rope_offset_delta=rope_delta)
            last_h = sh[:, -1:, :]
            step_logits_mx = self.lm.project_logits(last_h)
            s_idx_val, s_stats_val, step_logits_2d = _eval_logits_argmax(step_logits_mx, last_h)

            def _lazy_step() -> np.ndarray:
                f32 = step_logits_2d[0].astype(mx.float32)
                mx.eval(f32)  # guard: allow-eval
                return np.asarray(f32)  # guard: allow-sync

            nxt_tok = _pick_token_gpu(
                s_idx_val,
                s_stats_val,
                _lazy_step,
                hidden_1d=last_h[0, 0],
                recent_tokens=gen_ids,
            )
            del step_logits_mx, step_logits_2d
            if nxt_tok in stop_ids:
                hit_eos = True
                break
            gen_ids.append(nxt_tok)
            pending_tokens = [nxt_tok]
            if json_matcher is not None:
                json_matcher.consume_token(nxt_tok)
                if json_matcher.is_stopped():
                    pending_tokens = []
                    break
                if eff_ff_splice:
                    ff = _take_bypassable_ovis_ff(
                        json_matcher,
                        stop_ids,
                        vocab_size=self.tokenizer.vocab_size,
                        old_to_new=self._old_to_new,
                        has_full_vocab_fallback=has_full_vocab_fb,
                    )
                    if ff:
                        used = ff[: max(0, tok_cap - len(gen_ids))]
                        if used:
                            json_matcher.consume_tokens(used)
                            gen_ids.extend(used)
                            pending_tokens.extend(used)
                            if json_matcher.is_stopped():
                                pending_tokens = []
                                break
            elif table_gram is not None:
                ff = _consume_table_token_and_ff(
                    table_gram,
                    nxt_tok,
                    decode_fn=_decode_tokens,
                    stop_ids=stop_ids,
                )
                if ff:
                    used = ff[: max(0, tok_cap - len(gen_ids))]
                    gen_ids.extend(used)
                    pending_tokens.extend(used)

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        if hasattr(self.lm, "set_leading_vocab_slice"):
            self.lm.set_leading_vocab_slice(False)
        peak_gb = float(mx.get_peak_memory() / 1e9)
        hit_length = (not hit_eos) and not (json_matcher is not None and json_matcher.is_stopped())
        tail_rep4 = max(
            _token_tail_repeat_4gram_rate(gen_ids, tail_len=256),
            _token_tail_repeat_4gram_rate(gen_ids, tail_len=128),
        )
        post_cap_abort = False
        if (
            aborted_loop is None
            and can_loop_recover
            and hit_length
            and len(gen_ids) >= tok_cap
            and tail_rep4 >= 0.35
            and int(_post_cap_retries) < _MAX_POST_CAP_RETRIES
        ):
            aborted_loop = (0, len(gen_ids))
            post_cap_abort = True

        n_decoded = len(gen_ids)
        loop_trim: dict[str, Any] | None = None
        if guard_last_retry and loop_run is not None and (
            stopped_on_loop
            or (hit_length and n_decoded >= tok_cap and n_decoded - loop_run[0] >= _CAP_TRIM_MIN_RUN_TOKENS)
        ):
            run_at, (run_period, run_repeats) = loop_run
            back = int(run_period) * int(run_repeats) if int(run_period) > 0 else _LOOP_TRIM_BACKOFF_TOKENS
            keep = max(0, int(run_at) - back)
            loop_trim = {
                "action": "trim_last_retry",
                "decoded_tokens": int(n_decoded),
                "kept_tokens": int(keep),
                "detected_at_tokens": int(run_at),
                "detected_period": int(run_period),
                "detected_repeats": int(run_repeats),
            }
            del gen_ids[keep:]
            hit_length = False

        if aborted_loop is not None and can_loop_recover:
            if conf_session is not None:
                conf_session.finish()
            aborted_tokens = len(gen_ids)
            del cache
            mx.clear_cache()
            if crop_box is not None and int(_loop_retry_depth) == 0:
                retry_action = "retry_uncropped"
                retry_crop = False
                retry_lb = False
                reuse_prefill: dict[str, Any] | None = None
            else:
                retry_action = "retry_loop_breaker"
                retry_crop = False
                retry_lb = True
                # Same uncropped image & vision inputs: reuse ViT + MRoPE + embeddings losslessly.
                reuse_prefill = (
                    {
                        "vision_res": vision_res,
                        "vision_ms": vision_ms,
                        "deskew_meta": deskew_meta,
                        "post_deskew_img": post_deskew_img,
                        "rot_cw": 0,
                        "norm_scan_meta": norm_scan_meta,
                        "oriented_img": oriented_img,
                        "crop_box": None,
                        "eff_max_pixels": eff_max_pixels,
                        "vi": vi,
                        "prompt_ids": prompt_ids,
                        "inputs_embeds": inputs_embeds,
                        "cos_a": cos_a,
                        "sin_a": sin_a,
                        "rope_delta": rope_delta,
                        "n_dropped_vis": n_dropped_vis,
                        "n_vis_toks": n_vis_toks,
                    }
                    if crop_box is None
                    else None
                )
            retry_res = self.ocr_image(
                oriented_img,
                page_index=page_index,
                prompt=prompt,
                schema=schema,
                output_format=fmt,
                table_mode=tmode,
                strict_markdown_grammar=strict_md,
                zoom_recover=(zoom_mode if do_zoom else False),
                crop_margins=retry_crop,
                auto_orient=False,
                adaptive_resolution=adaptive_resolution,
                deskew=False,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                drop_white_patches=eff_drop_white,
                native_pdf_text=native_pdf_text,
                speculative=spec_req,
                draft_k=k_draft,
                max_tokens=tok_cap,
                temperature=temperature,
                pre_analysis=vision_res,
                auto_loop_recover=do_loop_recover,
                strip_headers_footers=do_strip_hf,
                normalize_faded_scans=do_norm_scan,
                continue_on_truncation=do_cont_trunc,
                collect_logprob_confidence=collect_logprob_confidence,
                ff_splice=ff_splice,
                _force_loop_breaker=retry_lb,
                _loop_retry_depth=int(_loop_retry_depth) + 1,
                _post_cap_retries=int(_post_cap_retries) + (1 if post_cap_abort else 0),
                _vertical_split_retry_depth=int(_vertical_split_retry_depth),
                _precomputed_prefill=reuse_prefill,
            )
            rt = retry_res.timings
            merged_dec_ms = decode_ms + float(rt.decode_ms)
            merged_gen = int(rt.generated_tokens)
            merged_timings = replace(
                rt,
                preprocess_ms=round(prep_ms + float(rt.preprocess_ms), 3),
                apple_vision_ms=round(vision_ms, 3),
                vit_ms=round(vit_ms + float(rt.vit_ms), 3),
                prefill_ms=round(prefill_ms + float(rt.prefill_ms), 3),
                decode_ms=round(merged_dec_ms, 3),
                total_ms=round((time.perf_counter() - t_total0) * 1000.0, 3),
                decode_tps=round((merged_gen / (merged_dec_ms / 1000.0)) if merged_dec_ms > 0.0 else 0.0, 2),
                peak_memory_gb=round(max(peak_gb, float(rt.peak_memory_gb)), 4),
            )
            merged_meta = dict(retry_res.metadata)
            merged_meta["loop_recovery"] = {
                "action": retry_action,
                "aborted_at_tokens": aborted_tokens,
                "detected_period": int(aborted_loop[0]),
                "detected_repeats": int(aborted_loop[1]),
                "prior_crop_box": list(crop_box) if crop_box is not None else None,
            }
            return replace(
                retry_res,
                rotation_applied_cw=rot_cw,
                timings=merged_timings,
                metadata=merged_meta,
            )

        total_gen = n_decoded + (1 if hit_eos else 0)
        decode_tps = (total_gen / (decode_ms / 1000.0)) if decode_ms > 0.0 else 0.0

        t_post0 = time.perf_counter()
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        validation = None
        table_qa_rec_meta: dict[str, Any] | None = None
        figure_boxes: list[dict[str, Any]] = []
        stripped_furniture: list[str] = []
        if fmt == "markdown" and schema is None:
            rendered, figure_boxes, validation = _render_postprocessed_markdown(
                raw_text,
                table_mode=tmode,
                strip_headers_footers=do_strip_hf,
                vision_res=vision_res,
                rot_cw=rot_cw,
                stripped_furniture=stripped_furniture,
            )
        else:
            rendered = raw_text
        conf_summary = conf_session.finish() if conf_session is not None else None
        post_ms = (time.perf_counter() - t_post0) * 1000.0

        cont_meta: dict[str, Any] | None = None
        if (
            do_cont_trunc
            and int(_continuation_depth) == 0
            and hit_length
            and (not hit_eos)
            and aborted_loop is None
            and tail_rep4 < 0.15
            and tok_cap >= 1024
            and fmt == "markdown"
            and schema is None
        ):
            rendered, raw_text, c_res, cont_meta = self._continue_truncated_ocr_image(
                oriented_img,
                vision_res,
                rot_cw=rot_cw,
                rendered=rendered,
                raw_text=raw_text,
                page_index=page_index,
                table_mode=tmode,
                strict_markdown_grammar=strict_md,
                do_strip_hf=do_strip_hf,
                speculative=spec_req,
                draft_k=k_draft,
                max_tokens=tok_cap,
                temperature=temperature,
            )
            if c_res is not None:
                prep_ms += float(c_res.timings.preprocess_ms)
                vit_ms += float(c_res.timings.vit_ms)
                prefill_ms += float(c_res.timings.prefill_ms)
                decode_ms += float(c_res.timings.decode_ms)
                post_ms += float(c_res.timings.postprocess_ms)
                total_gen += int(c_res.timings.generated_tokens)
                drafted_tokens += int(c_res.timings.drafted_tokens)
                accepted_draft_tokens += int(c_res.timings.accepted_draft_tokens)
                verify_passes += int(c_res.timings.verify_passes)
                peak_gb = max(peak_gb, float(c_res.timings.peak_memory_gb))
                if decode_ms > 0.0:
                    decode_tps = total_gen / (decode_ms / 1000.0)
                if c_res.finish_reason == "stop":
                    hit_eos = True
                validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))

        zoom_meta: dict[str, Any] | None = None
        if do_zoom and vision_res is not None and vision_res.lines:
            rendered, raw_text, z_res, zoom_meta = self._run_zoom_recovery(
                oriented_img,
                vision_res,
                rot_cw=rot_cw,
                rendered=rendered,
                raw_text=raw_text,
                page_index=page_index,
                prompt=prompt,
                output_format=fmt,
                table_mode=tmode,
                strict_markdown_grammar=strict_md,
                speculative=spec_req,
                draft_k=k_draft,
                max_tokens=tok_cap,
                temperature=temperature,
                mode=zoom_mode,
                conf_summary=conf_summary,
            )
            if z_res is not None:
                prep_ms += float(z_res.timings.preprocess_ms)
                vit_ms += float(z_res.timings.vit_ms)
                prefill_ms += float(z_res.timings.prefill_ms)
                decode_ms += float(z_res.timings.decode_ms)
                post_ms += float(z_res.timings.postprocess_ms)
                total_gen += int(z_res.timings.generated_tokens)
                drafted_tokens += int(z_res.timings.drafted_tokens)
                accepted_draft_tokens += int(z_res.timings.accepted_draft_tokens)
                verify_passes += int(z_res.timings.verify_passes)
                peak_gb = max(peak_gb, float(z_res.timings.peak_memory_gb))
                if decode_ms > 0.0:
                    decode_tps = total_gen / (decode_ms / 1000.0)
                if fmt == "markdown" and schema is None and zoom_meta and zoom_meta.get("appended"):
                    validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))

        pre_rec_rendered = rendered
        if fmt == "markdown" and schema is None and vision_res is not None and vision_res.lines:
            t_tqa0 = time.perf_counter()
            rec_rot = (int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360
            rendered, table_qa_rec_meta = recover_truncated_table_amounts(
                pre_rec_rendered,
                vision_res.lines,
                line_rotation_cw=rec_rot,
            )
            if (
                rec_rot != 0
                and (table_qa_rec_meta is None or not table_qa_rec_meta.get("qa_ok_after"))
                and any(
                    iss.kind == "detail_missing_amount"
                    or (iss.kind == "subtotal_mismatch" and iss.actual is None)
                    for iss in audit_table_alignment(rendered).issues
                )
            ):
                try:
                    upright_vis = self._get_vision_prepass().recognize_image(
                        oriented_img,
                        page_index=page_index,
                        output_format="raw",
                    )
                    up_rendered, up_meta = recover_truncated_table_amounts(
                        pre_rec_rendered,
                        upright_vis.lines,
                        line_rotation_cw=0,
                    )
                    if up_meta is not None and (
                        table_qa_rec_meta is None
                        or int(up_meta["issues_after"]) < int(table_qa_rec_meta["issues_after"])
                    ):
                        rendered = up_rendered
                        table_qa_rec_meta = dict(up_meta, upright_vision_fallback=True)
                except Exception:
                    pass
            if table_qa_rec_meta is not None:
                validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))
            post_ms += (time.perf_counter() - t_tqa0) * 1000.0

        if (
            int(_vertical_split_retry_depth) == 0
            and int(_continuation_depth) == 0
            and int(_loop_retry_depth) == 0
            and fmt == "markdown"
            and tmode in ("html", "hybrid")
            and schema is None
            and float(temperature) <= 0.0
        ):
            split_issues_before = detect_vertical_split_tables(pre_rec_rendered)
            if split_issues_before:
                retry_norm_scan = do_norm_scan
                retry_crop = do_crop
                retry_variant: str | None = None
                if norm_scan_meta is not None:
                    retry_norm_scan = False
                    retry_variant = "b1_no_faded_norm"
                elif crop_box is not None:
                    retry_crop = False
                    retry_variant = "b1_no_crop"
                if retry_variant is not None:
                    retry_res = self.ocr_image(
                        post_deskew_img,
                        page_index=page_index,
                        prompt=prompt,
                        schema=None,
                        output_format=fmt,
                        table_mode=tmode,
                        strict_markdown_grammar=strict_md,
                        zoom_recover=(zoom_mode if do_zoom else False),
                        crop_margins=retry_crop,
                        auto_orient=do_orient,
                        adaptive_resolution=do_adaptive,
                        deskew=False,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels,
                        drop_white_patches=eff_drop_white,
                        native_pdf_text=native_pdf_text,
                        speculative=spec_req,
                        draft_k=draft_k,
                        max_tokens=tok_cap,
                        temperature=temperature,
                        pre_analysis=vision_res,
                        auto_loop_recover=do_loop_recover,
                        strip_headers_footers=do_strip_hf,
                        normalize_faded_scans=retry_norm_scan,
                        continue_on_truncation=do_cont_trunc,
                        collect_logprob_confidence=collect_logprob_confidence,
                        _loop_retry_depth=int(_loop_retry_depth),
                        _post_cap_retries=int(_post_cap_retries),
                        _vertical_split_retry_depth=1,
                    )
                    rt_tqa = retry_res.metadata.get("table_qa_recovery")
                    if isinstance(rt_tqa, dict) and "split_issues_before" in rt_tqa:
                        split_count_after = int(rt_tqa["split_issues_before"])
                        tables_after = len(parse_tables_from_text(retry_res.text))
                    else:
                        retry_check_text = (
                            canonicalize_markdown(retry_res.raw_text, table_mode=tmode)
                            if (isinstance(rt_tqa, dict) and retry_res.raw_text)
                            else retry_res.text
                        )
                        split_count_after = len(detect_vertical_split_tables(retry_check_text))
                        tables_after = len(parse_tables_from_text(retry_check_text))
                    if split_count_after < len(split_issues_before):
                        rt = retry_res.timings
                        merged_dec = decode_ms + float(rt.decode_ms)
                        merged_gen = int(rt.generated_tokens)
                        merged_prep = prep_ms + float(rt.preprocess_ms)
                        merged_vit = vit_ms + float(rt.vit_ms)
                        merged_pf = prefill_ms + float(rt.prefill_ms)
                        merged_post = post_ms + float(rt.postprocess_ms)
                        merged_total = (time.perf_counter() - t_total0) * 1000.0
                        merged_timings = replace(
                            rt,
                            preprocess_ms=round(merged_prep, 3),
                            apple_vision_ms=round(vision_ms, 3),
                            vit_ms=round(merged_vit, 3),
                            prefill_ms=round(merged_pf, 3),
                            decode_ms=round(merged_dec, 3),
                            postprocess_ms=round(merged_post, 3),
                            total_ms=round(merged_total, 3),
                            decode_tps=round(
                                (merged_gen / (merged_dec / 1000.0)) if merged_dec > 0.0 else 0.0,
                                2,
                            ),
                            peak_memory_gb=round(max(peak_gb, float(rt.peak_memory_gb)), 4),
                        )
                        merged_meta = dict(retry_res.metadata)
                        if deskew_meta is not None and "deskew" not in merged_meta:
                            merged_meta["deskew"] = deskew_meta
                        merged_meta["vertical_split_b1_fallback"] = True
                        merged_meta["vertical_split_recovery"] = {
                            "tables_before": len(parse_tables_from_text(pre_rec_rendered)),
                            "tables_after": tables_after,
                            "split_issues_before": len(split_issues_before),
                            "split_issues_after": split_count_after,
                            "retry_variant": retry_variant,
                        }
                        return replace(
                            retry_res,
                            timings=merged_timings,
                            metadata=merged_meta,
                        )

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        metadata: dict[str, Any] = {
            "grid_thw": list(vi.grid_thw),
            "rope_delta": int(rope_delta),
            "speculative_mode": eff_spec,
            "vocab_size": int(self.lm.vocab_n),
            "kv_mode": use_kv_mode,
            "dropped_visual_tokens": int(n_dropped_vis),
        }
        if eff_max_pixels < 16_777_216:
            metadata["adaptive_max_pixels"] = int(eff_max_pixels)
        if deskew_meta is not None:
            metadata["deskew"] = deskew_meta
        if figure_boxes:
            metadata["figures"] = figure_boxes
        if stripped_furniture:
            metadata["stripped_furniture"] = stripped_furniture
        if schema is not None and vision_res is not None:
            line_rot = (int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360
            metadata["field_boxes"] = align_json_values_to_lines(
                raw_text,
                vision_res.lines,
                image_size=oriented_img.size,
                rotation_cw=line_rot,
            )
        if zoom_meta is not None:
            metadata["zoom_recovery"] = zoom_meta
        if norm_scan_meta is not None:
            metadata["faded_scan_normalized"] = norm_scan_meta
        if cont_meta is not None:
            metadata["truncation_continuation"] = cont_meta
        if table_qa_rec_meta is not None:
            metadata["table_qa_recovery"] = table_qa_rec_meta
        if fmt == "markdown" and schema is None:
            _attach_row_alignment_qa(
                metadata,
                rendered=rendered,
                vision_res=vision_res,
                rot_cw=rot_cw,
                table_mode=tmode,
            )
        if conf_summary is not None:
            metadata["logprob_confidence"] = conf_summary.to_dict()
        if loop_trim is not None:
            metadata["loop_trim"] = loop_trim
        if script_head_k is not None:
            metadata["script_head_slice"] = {
                "routed": bool(page_routed_slice),
                "tail_latched_full": bool(slice_tail_latched),
                "fallback_steps": int(slice_fallback_steps),
                "k_latin": int(script_head_k),
            }

        if (
            aborted_loop is None
            and int(_loop_retry_depth) == 0
            and int(_continuation_depth) == 0
            and int(_vertical_split_retry_depth) == 0
            and gen_ids
        ):
            self._ingest_document_suffix_tokens(gen_ids)

        if isinstance(drafter, _DocumentSessionPLDDrafter):
            metadata["speculative_session_suffix"] = drafter.summary()

        finish_reason = (
            "stop"
            if (hit_eos or loop_trim is not None or (json_matcher is not None and json_matcher.is_stopped()))
            else "length"
        )
        return OCRResult(
            text=rendered,
            raw_text=raw_text,
            backend_used=f"ovis:{self.model_dir.name}",
            page_index=int(page_index),
            output_format=fmt,
            table_mode=tmode,
            rotation_applied_cw=rot_cw,
            cropped_box_px=crop_box,
            lines=vision_res.lines if vision_res is not None else (),
            analysis=vision_res.analysis if vision_res is not None else None,
            markdown_validation=validation,
            timings=OCRTimings(
                preprocess_ms=round(prep_ms, 3),
                apple_vision_ms=round(vision_ms, 3),
                vit_ms=round(vit_ms, 3),
                prefill_ms=round(prefill_ms, 3),
                decode_ms=round(decode_ms, 3),
                postprocess_ms=round(post_ms, 3),
                total_ms=round(total_ms, 3),
                decode_tps=round(decode_tps, 2),
                prompt_tokens=int(seq_len),
                visual_tokens=int(n_vis_toks),
                generated_tokens=int(total_gen),
                drafted_tokens=int(drafted_tokens),
                accepted_draft_tokens=int(accepted_draft_tokens),
                verify_passes=int(verify_passes),
                peak_memory_gb=round(peak_gb, 4),
            ),
            finish_reason=finish_reason,
            metadata=metadata,
        )

    @staticmethod
    def _stitch_continuation_markdown(
        prefix_md: str,
        suffix_md: str,
        *,
        table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
    ) -> str:
        """Stitch a truncated Markdown continuation onto `prefix_md` while removing repeated overlap."""
        raw_tail = suffix_md.lstrip("\r\n")
        head = prefix_md.rstrip()
        tail = raw_tail.lstrip()
        if not tail:
            return head
        if not head:
            return tail

        # Remove exact character suffix-prefix overlap (e.g. if VLM repeated the final 1-2 lines)
        max_ov = min(280, len(head), len(raw_tail))
        overlap_len = 0
        for cand_len in range(max_ov, 15, -1):
            if head[-cand_len:] == raw_tail[:cand_len]:
                overlap_len = cand_len
                break
        if overlap_len > 0:
            after_ov = raw_tail[overlap_len:]
            if after_ov and not after_ov[0].isspace() and head[-1:] and not head[-1:].isspace():
                return canonicalize_markdown(f"{head}{after_ov}", table_mode=table_mode)
            if after_ov.startswith(" ") and not after_ov.startswith("\n"):
                return canonicalize_markdown(f"{head}{after_ov}", table_mode=table_mode)
            tail = after_ov.lstrip("\r\n")

        # If inside an unclosed GFM table and continuation starts with a repeated header+separator, skip header+sep.
        head_lines = [ln.rstrip() for ln in head.splitlines() if ln.strip()]
        tail_lines = tail.splitlines()
        if head_lines and head_lines[-1].strip().startswith("|") and len(tail_lines) >= 2:
            t0 = tail_lines[0].strip()
            t1 = tail_lines[1].strip()
            if t0.startswith("|") and t1.startswith("|") and set(t1.replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                if len([c for c in t1.split("|") if c.strip()]) >= 2:
                    tail = "\n".join(tail_lines[2:]).lstrip("\r\n")

        if not tail:
            return head
        sep = "\n" if (head_lines and head_lines[-1].strip().startswith("|") and tail.lstrip().startswith("|")) else "\n\n"
        return canonicalize_markdown(f"{head}{sep}{tail}", table_mode=table_mode)

    def _continue_truncated_ocr_image(
        self,
        oriented_img: Image.Image,
        vision_res: OCRResult | None,
        *,
        rot_cw: int,
        rendered: str,
        raw_text: str,
        page_index: int,
        table_mode: MarkdownTableMode,
        strict_markdown_grammar: bool,
        do_strip_hf: bool,
        speculative: SpeculativeMode,
        draft_k: int,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, str, OCRResult | None, dict[str, Any]]:
        """Run one bounded continuation pass after a non-looping `finish_reason='length'` truncation."""
        tail_anchor = rendered[-320:].strip()
        cont_prompt = (
            "Continue transcribing ONLY the remaining untranscribed content from the image starting "
            "immediately after the excerpt below. Do not repeat rows or lines already present in the excerpt. "
            f"Keep the exact same table and Markdown formatting.\n\nExcerpt:\n{tail_anchor}"
        )
        cont_cap = min(2048, max(512, int(max_tokens)))
        c_res = self.ocr_image(
            oriented_img,
            page_index=page_index,
            prompt=cont_prompt,
            output_format="markdown",
            table_mode=table_mode,
            strict_markdown_grammar=strict_markdown_grammar,
            zoom_recover=False,
            crop_margins=False,
            auto_orient=False,
            adaptive_resolution=True,
            deskew=False,
            normalize_faded_scans=False,
            strip_headers_footers=False,
            continue_on_truncation=False,
            speculative=speculative,
            draft_k=draft_k,
            max_tokens=cont_cap,
            temperature=temperature,
            pre_analysis=vision_res,
            auto_loop_recover=True,
            _continuation_depth=1,
        )
        merged = self._stitch_continuation_markdown(rendered, c_res.text, table_mode=table_mode)
        cont_furniture: list[str] = []
        if do_strip_hf:
            hf_rot = ((int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360) if vision_res is not None else 0
            merged = strip_running_headers_footers(
                merged,
                vision_lines=(vision_res.lines if vision_res is not None else None),
                line_rotation_cw=hf_rot,
                dropped=cont_furniture,
            )
        merged_raw = f"{raw_text}\n{c_res.raw_text}" if c_res.raw_text else raw_text
        meta = {
            "applied": True,
            "continuation_tokens": int(c_res.timings.generated_tokens),
            "continuation_finish_reason": str(c_res.finish_reason),
        }
        if cont_furniture:
            meta["stripped_furniture"] = cont_furniture
        return merged, merged_raw, c_res, meta

    def _run_zoom_recovery(
        self,
        oriented_img: Image.Image,
        vision_res: OCRResult,
        *,
        rot_cw: int,
        rendered: str,
        raw_text: str,
        page_index: int,
        prompt: str | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        strict_markdown_grammar: bool,
        speculative: SpeculativeMode,
        draft_k: int,
        max_tokens: int,
        temperature: float,
        mode: ZoomRecoverMode = "append",
        conf_summary: LogprobConfidence | Mapping[str, Any] | None = None,
    ) -> tuple[str, str, OCRResult | None, dict[str, Any] | None]:
        """Run targeted 2x zoom crop pass(es) when ANE Vision detects multi-digit numbers absent from VLM text."""
        zoom_mode = normalize_zoom_recover_mode(mode)
        if zoom_mode == "off":
            return rendered, raw_text, None, None
        conf_gate_meta: dict[str, Any] | None = None
        if zoom_mode == "auto":
            should_zoom, conf_gate_meta = should_trigger_confidence_zoom(conf_summary)
            if not should_zoom:
                return rendered, raw_text, None, None
        vision_text = vision_res.text or vision_res.raw_text
        missing_nums = find_filtered_missing_numbers(vision_text, rendered)
        if not missing_nums:
            return rendered, raw_text, None, None
        line_rot = (int(rot_cw) - int(vision_res.rotation_applied_cw)) % 360
        crop_boxes = compute_missing_numeric_crop_boxes_px(
            vision_res.lines,
            missing_nums,
            oriented_img.size,
            rotation_cw=line_rot,
            max_crops=2,
        )
        if not crop_boxes:
            return rendered, raw_text, None, None

        z_spec: SpeculativeMode = "off" if speculative == "off" else "self"
        cur_raw = raw_text
        cur_rendered = rendered
        remaining_missing = list(missing_nums)
        all_recovered: list[str] = []
        recovered_texts: list[str] = []
        crop_records: list[dict[str, Any]] = []
        skip_reasons: list[str] = []
        appended = False
        z_results: list[OCRResult] = []
        used_boxes: list[list[int]] = []

        for zoom_box in crop_boxes:
            crop = oriented_img.crop(zoom_box)
            if min(crop.size) < 400:
                crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
            z_res = self.ocr_image(
                crop,
                page_index=page_index,
                prompt=prompt,
                schema=None,
                output_format=output_format,
                table_mode=table_mode,
                strict_markdown_grammar=strict_markdown_grammar,
                zoom_recover=False,
                crop_margins=False,
                auto_orient=False,
                adaptive_resolution=False,
                deskew=False,
                min_pixels=REGION_CROP_MIN_PIXELS,
                speculative=z_spec,
                draft_k=draft_k,
                max_tokens=min(max_tokens, 2048),
                temperature=temperature,
                normalize_faded_scans=False,
                _vertical_split_retry_depth=1,
            )
            z_results.append(z_res)
            used_boxes.append(list(zoom_box))
            crop_text = z_res.text.strip()
            crop_raw = z_res.raw_text.strip()
            crop_recovered = find_recovered_numbers(remaining_missing, z_res.text)
            crop_appended = False
            skip_reason: str | None = None
            if crop_recovered and crop_text:
                for rec in crop_recovered:
                    if rec not in all_recovered:
                        all_recovered.append(rec)
                rec_set = set(crop_recovered)
                remaining_missing = [m for m in remaining_missing if m not in rec_set]
                recovered_texts.append(crop_text)

                if zoom_mode == "metadata":
                    skip_reason = "metadata_only"
                else:
                    skip_reason = check_zoom_append_guard(cur_rendered, crop_text)
                    if skip_reason is None:
                        crop_appended = True
                        appended = True
                        cur_raw = f"{cur_raw.rstrip()}\n\n{crop_raw}".strip() if crop_raw else cur_raw
                        cur_rendered = f"{cur_rendered.rstrip()}\n\n{crop_text}".strip()
                        if output_format == "markdown":
                            cur_rendered = canonicalize_markdown(cur_rendered, table_mode=table_mode)
                if skip_reason is not None:
                    skip_reasons.append(skip_reason)

            crop_records.append(
                {
                    "crop_box_px": list(zoom_box),
                    "text": crop_text,
                    "raw_text": crop_raw,
                    "recovered_numbers": list(crop_recovered),
                    "appended": crop_appended,
                    "skipped_append_reason": skip_reason,
                }
            )
            if crop_recovered and crop_text and not remaining_missing:
                break

        if not z_results:
            return rendered, raw_text, None, None
        if len(z_results) == 1:
            agg_z_res = z_results[0]
        else:
            sum_dec_ms = sum(float(r.timings.decode_ms) for r in z_results)
            sum_gen = sum(int(r.timings.generated_tokens) for r in z_results)
            agg_timings = OCRTimings(
                preprocess_ms=sum(float(r.timings.preprocess_ms) for r in z_results),
                apple_vision_ms=sum(float(r.timings.apple_vision_ms) for r in z_results),
                vit_ms=sum(float(r.timings.vit_ms) for r in z_results),
                prefill_ms=sum(float(r.timings.prefill_ms) for r in z_results),
                decode_ms=sum_dec_ms,
                postprocess_ms=sum(float(r.timings.postprocess_ms) for r in z_results),
                total_ms=sum(float(r.timings.total_ms) for r in z_results),
                decode_tps=(sum_gen / (sum_dec_ms / 1000.0)) if sum_dec_ms > 0.0 else 0.0,
                prompt_tokens=sum(int(r.timings.prompt_tokens) for r in z_results),
                visual_tokens=sum(int(r.timings.visual_tokens) for r in z_results),
                generated_tokens=sum_gen,
                drafted_tokens=sum(int(r.timings.drafted_tokens) for r in z_results),
                accepted_draft_tokens=sum(int(r.timings.accepted_draft_tokens) for r in z_results),
                verify_passes=sum(int(r.timings.verify_passes) for r in z_results),
                peak_memory_gb=max(float(r.timings.peak_memory_gb) for r in z_results),
            )
            agg_z_res = replace(z_results[-1], timings=agg_timings)

        meta: dict[str, Any] = {
            "triggered": True,
            "mode": zoom_mode,
            "appended": appended,
            "missing_numbers": missing_nums,
            "recovered_numbers": all_recovered,
            "recovered_text": "\n\n".join(recovered_texts),
            "crops": crop_records,
            "crop_box_px": used_boxes[0],
            "crop_boxes_px": used_boxes,
            "zoom_ms": round(float(agg_z_res.timings.total_ms), 3),
        }
        if conf_gate_meta is not None:
            meta["confidence_gate"] = conf_gate_meta
        if not appended:
            if skip_reasons:
                meta["skipped_append_reason"] = skip_reasons[0]
            elif zoom_mode == "metadata":
                meta["skipped_append_reason"] = "metadata_only"
        return cur_rendered, cur_raw, agg_z_res, meta

    def ocr_images(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int] | None = None,
        prompt: str | None = None,
        prompts: Sequence[str | None] | None = None,
        schema: str | Mapping[str, Any] | None = None,
        schemas: Sequence[str | Mapping[str, Any] | None] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        strict_markdown_grammar: bool | None = None,
        zoom_recover: ZoomRecoverMode | None = None,
        crop_margins: bool | None = None,
        auto_orient: bool | None = None,
        adaptive_resolution: bool | None = None,
        deskew: bool | str | None = None,
        min_pixels: int | Sequence[int | None] | None = None,
        max_pixels: int | Sequence[int | None] | None = None,
        drop_white_patches: bool | None = None,
        native_pdf_texts: Sequence[str | None] | None = None,
        speculative: SpeculativeMode | None = None,
        draft_k: int | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        pre_analyses: Sequence[OCRResult | None] | None = None,
        batch_size: int | None = 16,
        compact_active: bool = True,
        max_pad_ratio: float | None = 1.8,
        max_wave_tokens: int | None = None,
        auto_loop_recover: bool | None = None,
        strip_headers_footers: bool | None = None,
        normalize_faded_scans: bool | None = None,
        continue_on_truncation: bool | None = None,
        collect_logprob_confidence: bool | str | None = None,
        ff_splice: bool | None = None,
        same_document: bool = False,
    ) -> list[OCRResult]:
        """Process multiple images: true `B >= 2` batched VLM waves or double-buffered ANE+PLD when `B=1`."""
        if not sources:
            return []
        if same_document and not bool(getattr(self, "_doc_suffix_active", False)):
            with self.document_suffix_scope():
                return self.ocr_images(
                    sources,
                    page_indices=page_indices,
                    prompt=prompt,
                    prompts=prompts,
                    schema=schema,
                    schemas=schemas,
                    output_format=output_format,
                    table_mode=table_mode,
                    strict_markdown_grammar=strict_markdown_grammar,
                    zoom_recover=zoom_recover,
                    crop_margins=crop_margins,
                    auto_orient=auto_orient,
                    adaptive_resolution=adaptive_resolution,
                    deskew=deskew,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    drop_white_patches=drop_white_patches,
                    native_pdf_texts=native_pdf_texts,
                    speculative=speculative,
                    draft_k=draft_k,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    pre_analyses=pre_analyses,
                    batch_size=batch_size,
                    compact_active=compact_active,
                    max_pad_ratio=max_pad_ratio,
                    max_wave_tokens=max_wave_tokens,
                    auto_loop_recover=auto_loop_recover,
                    strip_headers_footers=strip_headers_footers,
                    normalize_faded_scans=normalize_faded_scans,
                    continue_on_truncation=continue_on_truncation,
                    collect_logprob_confidence=collect_logprob_confidence,
                    ff_splice=ff_splice,
                    same_document=False,
                )
        n_sources = len(sources)
        indices = list(range(n_sources)) if page_indices is None else [int(i) for i in page_indices]
        if len(indices) != n_sources:
            raise ValueError(f"Expected {n_sources} page_indices, got {len(indices)}")

        pre_seq: list[OCRResult | None] = (
            list(pre_analyses) if pre_analyses is not None else [None] * n_sources
        )
        if len(pre_seq) != n_sources:
            raise ValueError(f"Expected {n_sources} pre_analyses, got {len(pre_seq)}")

        prompt_seq: list[str | None] = (
            list(prompts) if prompts is not None else [prompt] * n_sources
        )
        if len(prompt_seq) != n_sources:
            raise ValueError(f"Expected {n_sources} prompts, got {len(prompt_seq)}")

        schema_seq: list[str | Mapping[str, Any] | None] = (
            list(schemas) if schemas is not None else [schema] * n_sources
        )
        if len(schema_seq) != n_sources:
            raise ValueError(f"Expected {n_sources} schemas, got {len(schema_seq)}")

        native_seq: list[str | None] = (
            list(native_pdf_texts) if native_pdf_texts is not None else [None] * n_sources
        )
        if len(native_seq) != n_sources:
            raise ValueError(f"Expected {n_sources} native_pdf_texts, got {len(native_seq)}")

        min_px_scalar, min_px_per_item = _normalize_per_item_int(min_pixels, n_sources, "min_pixels")
        max_px_scalar, max_px_per_item = _normalize_per_item_int(max_pixels, n_sources, "max_pixels")

        fmt: OutputFormat = output_format or self.output_format
        tmode: MarkdownTableMode = table_mode or self.table_mode
        strict_md = self.strict_markdown_grammar if strict_markdown_grammar is None else bool(strict_markdown_grammar)
        zoom_mode_req = normalize_zoom_recover_mode(self.zoom_recover if zoom_recover is None else zoom_recover)
        do_zoom_req = zoom_mode_req != "off"
        do_crop = self.crop_margins if crop_margins is None else bool(crop_margins)
        do_orient = self.auto_orient if auto_orient is None else bool(auto_orient)
        do_adaptive = bool(getattr(self, "adaptive_resolution", True)) if adaptive_resolution is None else bool(adaptive_resolution)
        eff_deskew = normalize_deskew_mode(getattr(self, "deskew", "off") if deskew is None else deskew)
        eff_drop_white = (
            bool(getattr(self, "drop_white_patches", False))
            if drop_white_patches is None
            else bool(drop_white_patches)
        )
        spec_req: SpeculativeMode = self.speculative if speculative is None else speculative
        k_draft = self.draft_k if draft_k is None else max(1, int(draft_k))
        tok_cap = self.max_tokens if max_tokens is None else max(1, int(max_tokens))
        do_loop_recover = bool(getattr(self, "auto_loop_recover", True)) if auto_loop_recover is None else bool(auto_loop_recover)
        do_strip_hf = bool(getattr(self, "strip_headers_footers", True)) if strip_headers_footers is None else bool(strip_headers_footers)
        do_norm_scan = bool(getattr(self, "normalize_faded_scans", True)) if normalize_faded_scans is None else bool(normalize_faded_scans)
        do_cont_trunc = bool(getattr(self, "continue_on_truncation", False)) if continue_on_truncation is None else bool(continue_on_truncation)
        eff_conf_mode = _normalize_confidence_mode(
            getattr(self, "collect_logprob_confidence", "auto")
            if collect_logprob_confidence is None
            else collect_logprob_confidence
        )
        eff_loop_breaker = bool(getattr(self, "loop_breaker", False))
        eff_bs = 1 if batch_size is None else max(1, int(batch_size))
        eff_min_pixels = 65_536 if min_px_scalar is None else max(1024, int(min_px_scalar))
        eff_max_pixels = 16_777_216 if max_px_scalar is None else max(eff_min_pixels, int(max_px_scalar))

        def _item_min_px(pos_i: int) -> int | None:
            if min_px_per_item is not None:
                return min_px_per_item[pos_i]
            return min_px_scalar

        def _item_max_px(pos_i: int) -> int | None:
            if max_px_per_item is not None:
                return max_px_per_item[pos_i]
            return max_px_scalar

        eff_conf_batch = _normalize_confidence_mode(
            getattr(self, "collect_logprob_confidence", "auto")
            if collect_logprob_confidence is None
            else collect_logprob_confidence
        )
        force_b1_for_ff_splice = any(sc is not None for sc in schema_seq) and (
            not _resolve_ovis_ff_splice(
                ff_splice,
                temperature=temperature,
                conf_mode=eff_conf_batch,
            )
        )

        # Single image or explicit B=1 path keeps double-buffered ANE Vision + B=1 PLD fast path
        if n_sources == 1 or eff_bs <= 1 or force_b1_for_ff_splice:
            need_ane_prepass = do_orient or (do_zoom_req and any(sc is None for sc in schema_seq)) or spec_req in ("auto", "vision+self")
            if n_sources == 1 or eff_deskew != "off" or not need_ane_prepass or all(p is not None for p in pre_seq):
                return [
                    self.ocr_image(
                        src,
                        page_index=idx,
                        prompt=pr_i,
                        schema=sc_i,
                        output_format=fmt,
                        table_mode=tmode,
                        strict_markdown_grammar=strict_md,
                        zoom_recover=(zoom_mode_req if (do_zoom_req and sc_i is None) else False),
                        crop_margins=do_crop,
                        auto_orient=do_orient,
                        adaptive_resolution=do_adaptive,
                        deskew=eff_deskew,
                        min_pixels=_item_min_px(pos_i),
                        max_pixels=_item_max_px(pos_i),
                        drop_white_patches=eff_drop_white,
                        native_pdf_text=nat_i,
                        speculative=spec_req,
                        draft_k=draft_k,
                        max_tokens=tok_cap,
                        temperature=temperature,
                        pre_analysis=pre,
                        auto_loop_recover=do_loop_recover,
                        strip_headers_footers=do_strip_hf,
                        normalize_faded_scans=do_norm_scan,
                        continue_on_truncation=do_cont_trunc,
                        collect_logprob_confidence=collect_logprob_confidence,
                        ff_splice=ff_splice,
                    )
                    for pos_i, (src, idx, pre, pr_i, sc_i, nat_i) in enumerate(
                        zip(sources, indices, pre_seq, prompt_seq, schema_seq, native_seq)
                    )
                ]

            def _run_ane(src: Any, idx: int) -> OCRResult | None:
                try:
                    return self._get_vision_prepass().recognize_image(src, page_index=idx, output_format="raw")
                except Exception:
                    return None

            results_b1: list[OCRResult] = []
            with ThreadPoolExecutor(max_workers=1) as pool:
                cur_pre = pre_seq[0] if pre_seq[0] is not None else _run_ane(sources[0], indices[0])
                for pos in range(n_sources):
                    nxt_fut: Future[OCRResult | None] | None = None
                    if pos + 1 < n_sources and pre_seq[pos + 1] is None:
                        nxt_fut = pool.submit(_run_ane, sources[pos + 1], indices[pos + 1])
                    sc_pos = schema_seq[pos]
                    results_b1.append(
                        self.ocr_image(
                            sources[pos],
                            page_index=indices[pos],
                            prompt=prompt_seq[pos],
                            schema=sc_pos,
                            output_format=fmt,
                            table_mode=tmode,
                            strict_markdown_grammar=strict_md,
                            zoom_recover=(zoom_mode_req if (do_zoom_req and sc_pos is None) else False),
                            crop_margins=do_crop,
                            auto_orient=do_orient,
                            adaptive_resolution=do_adaptive,
                            deskew=False,
                            min_pixels=_item_min_px(pos),
                            max_pixels=_item_max_px(pos),
                            drop_white_patches=eff_drop_white,
                            native_pdf_text=native_seq[pos],
                            speculative=spec_req,
                            draft_k=draft_k,
                            max_tokens=tok_cap,
                            temperature=temperature,
                            pre_analysis=cur_pre,
                            auto_loop_recover=do_loop_recover,
                            strip_headers_footers=do_strip_hf,
                            normalize_faded_scans=do_norm_scan,
                            continue_on_truncation=do_cont_trunc,
                            collect_logprob_confidence=collect_logprob_confidence,
                            ff_splice=ff_splice,
                        )
                    )
                    if nxt_fut is not None:
                        cur_pre = nxt_fut.result()
                    elif pos + 1 < n_sources:
                        cur_pre = pre_seq[pos + 1]
            return results_b1

        # Batched `B >= 2` path: parallel ANE prepass + shared `batched_multimodal_generate` + per-page recovery
        mx.clear_cache()
        n_items = len(sources)

        t_load0 = time.perf_counter()
        raw_imgs = [load_image(src) for src in sources]
        deskew_metas: list[dict[str, Any] | None] = [None] * n_items
        if eff_deskew != "off":
            for i in range(n_items):
                try:
                    warped_i, d_meta = deskew_document_image(raw_imgs[i], mode=eff_deskew)
                    if d_meta.get("applied"):
                        deskew_metas[i] = d_meta
                        raw_imgs[i] = warped_i
                        pre_seq[i] = None
                    elif eff_deskew == "on":
                        deskew_metas[i] = d_meta
                except Exception:
                    if eff_deskew == "on":
                        deskew_metas[i] = {"applied": False, "reason": "deskew_error"}
        load_ms_each = ((time.perf_counter() - t_load0) * 1000.0) / max(1, n_items)

        can_gpu_conf = bool(
            float(temperature) <= 0.0
            and not strict_md
            and all(sc is None for sc in schema_seq)
            and not eff_loop_breaker
        )
        rolling_eligible = bool(can_gpu_conf and not eff_drop_white)
        use_batch_pld = bool(rolling_eligible and spec_req != "off")

        need_batch_ane = (
            do_orient
            or (do_zoom_req and any(sc is None for sc in schema_seq))
            or any(sc is not None for sc in schema_seq)
            or (use_batch_pld and spec_req in ("auto", "vision+self"))
        )
        if need_batch_ane:
            missing_pos = [i for i, pre in enumerate(pre_seq) if pre is None]
            if missing_pos:
                par_res: list[OCRResult] | None = None
                try:
                    from .pipeline import run_vision_batch_parallel

                    par_res = run_vision_batch_parallel(
                        self._get_vision_prepass(),
                        [raw_imgs[p] for p in missing_pos],
                        [indices[p] for p in missing_pos],
                        output_format="raw",
                        workers=4,
                    )
                except Exception:
                    par_res = None
                if par_res is not None:
                    for pos_i, vis_r in zip(missing_pos, par_res):
                        pre_seq[pos_i] = vis_r
                else:
                    vp = self._get_vision_prepass()
                    for pos_i in missing_pos:
                        try:
                            pre_seq[pos_i] = vp.recognize_image(
                                raw_imgs[pos_i],
                                page_index=indices[pos_i],
                                output_format="raw",
                            )
                        except Exception:
                            pre_seq[pos_i] = None

        oriented_imgs: list[Image.Image] = []
        proc_imgs: list[Image.Image] = []
        rot_cws: list[int] = []
        crop_boxes: list[tuple[int, int, int, int] | None] = []
        norm_scan_metas: list[dict[str, Any] | None] = []
        adaptive_caps: list[int | None] = []
        vision_ms_arr: list[float] = []
        prep_ms_arr: list[float] = []

        for i in range(n_items):
            t_p0 = time.perf_counter()
            im = raw_imgs[i]
            pre_i = pre_seq[i]
            vision_ms_arr.append(float(pre_i.timings.apple_vision_ms) if pre_i is not None else 0.0)
            rot_cw = resolve_vision_rotation_cw(pre_i, auto_orient=do_orient)
            if rot_cw != 0:
                im = rotate_image_cw(im, rot_cw)
            norm_meta_i: dict[str, Any] | None = None
            if do_norm_scan:
                im, norm_meta_i = normalize_faded_scan_image(im)
            norm_scan_metas.append(norm_meta_i)
            oriented_imgs.append(im)
            crop_box: tuple[int, int, int, int] | None = None
            if do_crop:
                im, crop_box = crop_to_ink(im, pad_px=self.crop_pad_px)
            adap_cap: int | None = None
            if max_px_scalar is None and max_px_per_item is None and do_adaptive and pre_i is not None and pre_i.analysis is not None:
                apx = compute_adaptive_max_pixels(
                    pre_i.analysis,
                    oriented_imgs[i].size,
                    cropped_size=im.size,
                    low_confidence_escape=bool(getattr(self, "low_confidence_escape", False)),
                )
                if apx < 16_777_216:
                    adap_cap = apx
                    if im.width * im.height > apx:
                        eff_item_min_px = _item_min_px(i)
                        eff_adapt_min_px = _resolve_ovis_min_pixels(
                            im.size,
                            min_pixels=eff_item_min_px,
                            max_pixels=_item_max_px(i),
                            output_format=fmt,
                            schema=schema_seq[i],
                        )
                        rh, rw = smart_resize_qwen(
                            im.height,
                            im.width,
                            factor=32,
                            min_pixels=eff_adapt_min_px,
                            max_pixels=apx,
                        )
                        if (rw, rh) != im.size:
                            im = im.resize((rw, rh), Image.Resampling.BICUBIC)
            proc_imgs.append(im)
            rot_cws.append(rot_cw)
            crop_boxes.append(crop_box)
            adaptive_caps.append(adap_cap)
            prep_ms_arr.append(load_ms_each + (time.perf_counter() - t_p0) * 1000.0)

        default_instruction = _default_instruction(strict_md, tmode)
        use_prompt_first = bool(getattr(self, "prompt_first", False))
        parts_cache: dict[str, tuple[list[int], list[int]]] = {}
        pre_ids_per_item: list[list[int]] = []
        suf_ids_per_item: list[list[int]] = []
        for pr_i in prompt_seq:
            inst_i = str(pr_i) if pr_i is not None else default_instruction
            cached_parts = parts_cache.get(inst_i)
            if cached_parts is None:
                pre_txt, suf_txt = build_ovis_prompt_parts(inst_i, prompt_first=use_prompt_first)
                cached_parts = (
                    self.tokenizer.encode(pre_txt, add_special_tokens=False),
                    self.tokenizer.encode(suf_txt, add_special_tokens=False),
                )
                parts_cache[inst_i] = cached_parts
            pre_ids_per_item.append(cached_parts[0])
            suf_ids_per_item.append(cached_parts[1])

        def _prompt_builder(item_idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
            nv = int(vis_counts[0]) if vis_counts else 0
            pre_i = pre_ids_per_item[item_idx]
            s0 = len(pre_i)
            suf_i = suf_ids_per_item[item_idx]
            return pre_i + ([self.image_token_id] * nv) + suf_i, ([(s0, s0 + nv)] if nv > 0 else [])

        gram_cache: dict[str, GrammarHelper] = {}
        json_grams: list[GrammarHelper | None] = []
        for sc_i in schema_seq:
            if sc_i is None:
                json_grams.append(None)
                continue
            schema_norm = normalize_json_schema(sc_i)
            cache_k = (
                schema_norm
                if isinstance(schema_norm, str)
                else json.dumps(schema_norm, sort_keys=True, separators=(",", ":"))
            )
            gh = gram_cache.get(cache_k)
            if gh is None:
                gh = GrammarHelper(self.tokenizer.llguidance_tokenizer(), schema_norm, new_to_old=self._new_to_old)
                gram_cache[cache_k] = gh
            json_grams.append(gh)

        table_grammars = (
            [
                DynamicTableRowGrammar(self.tokenizer.llguidance_tokenizer()) if g_i is None else None
                for g_i in json_grams
            ]
            if (strict_md and any(g_i is None for g_i in json_grams))
            else None
        )
        mrope_sec = tuple(
            int(x)
            for x in self.raw_config.get("text_config", {}).get("rope_parameters", {}).get("mrope_section", (11, 11, 10))
        )

        kv_req = getattr(self, "kv_i8", "auto")
        head_dim = int(getattr(getattr(self.lm, "cfg", None), "head_dim", 256))
        lm_hidden = int(getattr(getattr(self.lm, "cfg", None), "hidden_size", 1024))

        def _ovis_kv_i8(b_slots: int, alloc_ctx: int) -> KVMode:
            return resolve_ovis_kv_mode(
                kv_req,
                batch_size=b_slots,
                alloc_ctx=alloc_ctx,
                head_dim=head_dim,
            )

        eff_min_px_per_item = min_px_per_item
        if min_px_scalar is None and min_px_per_item is None:
            auto_mins: list[int] = []
            for i in range(n_items):
                base_min_i = _resolve_ovis_min_pixels(
                    proc_imgs[i].size,
                    min_pixels=None,
                    max_pixels=_item_max_px(i),
                    output_format=fmt,
                    schema=schema_seq[i],
                )
                if (
                    do_adaptive
                    and _item_max_px(i) is None
                    and fmt == "markdown"
                    and schema_seq[i] is None
                    and pre_seq[i] is not None
                    and pre_seq[i].analysis is not None
                ):
                    item_cap = adaptive_caps[i] if adaptive_caps[i] is not None else eff_max_pixels
                    up_min = compute_adaptive_min_pixels(
                        pre_seq[i].analysis,
                        oriented_imgs[i].size,
                        max_pixels=item_cap,
                    )
                    if up_min is not None:
                        base_min_i = max(base_min_i, min(item_cap, up_min))
                auto_mins.append(base_min_i)
            if any(m != eff_min_pixels for m in auto_mins):
                eff_min_px_per_item = auto_mins

        eff_rolling_max = 8
        if (
            rolling_eligible
            and int(eff_bs) >= 16
            and n_items >= 16
            and int(tok_cap) <= 2048
            and host_phys_memory_gb() > 28.0
        ):
            est_vis = [
                (
                    lambda hw: (hw[0] // 32) * (hw[1] // 32)
                )(
                    smart_resize_qwen(
                        proc_imgs[i].height,
                        proc_imgs[i].width,
                        factor=32,
                        min_pixels=(
                            eff_min_px_per_item[i]
                            if eff_min_px_per_item is not None and eff_min_px_per_item[i] is not None
                            else eff_min_pixels
                        ),
                        max_pixels=(
                            max_px_per_item[i]
                            if max_px_per_item is not None and max_px_per_item[i] is not None
                            else eff_max_pixels
                        ),
                    )
                )
                for i in range(n_items)
            ]
            if max(est_vis, default=0) <= 512:
                # MS4b: uniform compact tables run faster at B=16 AR (K=0) than B=8 PLD.
                eff_rolling_max = min(int(eff_bs), 16)
                use_batch_pld = False

        if rolling_eligible:
            eff_host_gb = host_phys_memory_gb()
            ram_cap = (
                (2 if (lm_hidden > 1536 and int(tok_cap) >= 8192) else 4)
                if eff_host_gb <= 28.0
                else int(eff_rolling_max)
            )
            eff_concurrent_b = max(1, min(int(eff_bs), int(eff_rolling_max), int(ram_cap), int(n_items)))
        else:
            eff_concurrent_b = max(1, min(int(eff_bs), int(n_items)))
        use_gdn_mode = resolve_ovis_gdn_state_mode(
            getattr(self, "gdn_state_mode", "auto"),
            batch_size=eff_concurrent_b,
            hidden_size=lm_hidden,
        )

        has_any_native = any(bool(n and str(n).strip()) for n in native_seq)
        batch_k_draft = max(k_draft, 6) if (draft_k is None and has_any_native) else k_draft
        doc_suffix_tree_batch = self._active_document_suffix_tree()
        if doc_suffix_tree_batch is not None:
            doc_suffix_tree_batch.begin_request(())
        batch_drafters: list[Any | None] | None = None
        batch_spec_modes: list[str] | None = None
        if use_batch_pld:
            batch_drafters = []
            batch_spec_modes = []
            for i in range(n_items):
                primary_ids: list[int] = []
                extra_ids: list[list[int]] = []
                if spec_req in ("auto", "vision+self"):
                    primary_txt, extra_txts = build_ordered_pld_corpus(
                        pre_seq[i],
                        native_pdf_text=native_seq[i],
                    )
                    if primary_txt:
                        primary_ids = self.tokenizer.encode(primary_txt, add_special_tokens=False)
                    for extra_t in extra_txts:
                        eids = self.tokenizer.encode(extra_t, add_special_tokens=False)
                        if eids:
                            extra_ids.append(eids)
                eff_sp = "vision+self" if primary_ids else "self"
                batch_spec_modes.append(eff_sp)
                local_dr = OCRPLDDrafter(
                    primary_ids if eff_sp == "vision+self" else (),
                    extra_token_ids=extra_ids if eff_sp == "vision+self" else (),
                    max_ngram=4,
                    min_ngram=2,
                    max_k=batch_k_draft,
                )
                batch_drafters.append(
                    _DocumentSessionPLDDrafter(local_dr, doc_suffix_tree_batch, max_k=batch_k_draft)
                    if doc_suffix_tree_batch is not None
                    else local_dr
                )

        can_loop_recover_per_item = [
            bool(
                do_loop_recover
                and tok_cap >= 32
                and float(temperature) <= 0.0
                and (not eff_loop_breaker or crop_boxes[i] is not None or rot_cws[i] != 0)
            )
            for i in range(n_items)
        ]

        if hasattr(getattr(self, "lm", None), "set_leading_vocab_slice"):
            self.lm.set_leading_vocab_slice(False)
        mm_results, mm_stats = batched_multimodal_generate(
            lm=self.lm,
            vision_model=self.vision_model,
            tokenizer=self.tokenizer,
            images_per_item=[[im] for im in proc_imgs],
            prompt_builder=_prompt_builder,
            image_token_id=self.image_token_id,
            new_to_old=self._new_to_old,
            old_to_new=self._old_to_new,
            grammars=json_grams,
            table_grammars=table_grammars,
            drafters=batch_drafters,
            spec_modes=batch_spec_modes,
            draft_k=batch_k_draft,
            rolling=("auto" if rolling_eligible else False),
            rolling_max_batch_size=eff_rolling_max,
            max_tokens=tok_cap,
            temperature=temperature,
            repeat_penalty=eff_loop_breaker,
            collect_telemetry=(eff_conf_mode == "on" or (eff_conf_mode == "auto" and can_gpu_conf)),
            batch_size=eff_bs,
            kv_step=512,
            kv_i8_resolver=_ovis_kv_i8,
            compact_active=compact_active,
            max_pad_ratio=max_pad_ratio,
            max_wave_tokens=max_wave_tokens,
            min_pixels=eff_min_pixels,
            max_pixels=eff_max_pixels,
            drop_white_patches=eff_drop_white,
            min_pixels_per_item=eff_min_px_per_item,
            max_pixels_per_item=max_px_per_item,
            gdn_state_mode=use_gdn_mode,
            stop_ids=self.tokenizer.stop_token_ids,
            pad_token_id=self.tokenizer.eos_token_id,
            prefill_chunk_size=min(512, int(self.prefill_chunk_size)) if self.prefill_chunk_size > 0 else 512,
            mrope_section=(int(mrope_sec[0]), int(mrope_sec[1]), int(mrope_sec[2])),
            detect_loops=can_loop_recover_per_item,
            loop_check_interval=64,
        )
        batch_peak_gb = float(mx.get_peak_memory() / 1e9)
        vocab_n = int(getattr(self.lm, "vocab_n", len(self._new_to_old)))
        decode_fn = lambda tids: self.tokenizer.decode(tids, skip_special_tokens=True)

        results: list[OCRResult] = []
        for i, mm_res in enumerate(mm_results):
            gen_ids = mm_res.generated_ids
            can_loop_recover = can_loop_recover_per_item[i]
            evicted_loop = getattr(mm_res, "evicted_loop", None)
            mm_finish_reason = getattr(mm_res, "finish_reason", None)
            if can_loop_recover:
                if evicted_loop is not None:
                    aborted_loop: tuple[int, int] | None = evicted_loop
                else:
                    aborted_loop = detect_catastrophic_token_loop(gen_ids, decode_fn=decode_fn)
            else:
                aborted_loop = None
            hit_length = bool(mm_res.hit_max_tokens) or (
                (not mm_res.hit_eos)
                and evicted_loop is None
                and mm_finish_reason != "loop"
                and len(gen_ids) >= tok_cap
                and schema_seq[i] is None
            )
            post_cap_abort = False
            if aborted_loop is None and can_loop_recover and hit_length and _MAX_POST_CAP_RETRIES > 0:
                tail_rep4 = max(
                    _token_tail_repeat_4gram_rate(gen_ids, tail_len=256),
                    _token_tail_repeat_4gram_rate(gen_ids, tail_len=128),
                )
                if tail_rep4 >= 0.35:
                    aborted_loop = (0, len(gen_ids))
                    post_cap_abort = True

            vision_res = pre_seq[i]
            if aborted_loop is not None and can_loop_recover:
                retry_rot_reset = rot_cws[i] != 0
                retry_src = raw_imgs[i] if retry_rot_reset else oriented_imgs[i]
                retry_crop = False
                retry_lb = (crop_boxes[i] is None) and (not retry_rot_reset)
                if retry_rot_reset:
                    retry_action = "retry_unrotated"
                elif crop_boxes[i] is not None:
                    retry_action = "retry_uncropped"
                else:
                    retry_action = "retry_loop_breaker"
                retry_res = self.ocr_image(
                    retry_src,
                    page_index=indices[i],
                    prompt=prompt_seq[i],
                    schema=schema_seq[i],
                    output_format=fmt,
                    table_mode=tmode,
                    strict_markdown_grammar=strict_md,
                    zoom_recover=(zoom_mode_req if (do_zoom_req and schema_seq[i] is None) else False),
                    crop_margins=retry_crop,
                    auto_orient=False,
                    adaptive_resolution=do_adaptive,
                    deskew=False,
                    min_pixels=_item_min_px(i),
                    max_pixels=_item_max_px(i),
                    drop_white_patches=eff_drop_white,
                    native_pdf_text=native_seq[i],
                    speculative=spec_req,
                    draft_k=draft_k,
                    max_tokens=tok_cap,
                    temperature=temperature,
                    pre_analysis=(None if retry_rot_reset else vision_res),
                    auto_loop_recover=True,
                    strip_headers_footers=do_strip_hf,
                    normalize_faded_scans=do_norm_scan,
                    continue_on_truncation=do_cont_trunc,
                    collect_logprob_confidence=collect_logprob_confidence,
                    ff_splice=ff_splice,
                    _force_loop_breaker=retry_lb,
                    _loop_retry_depth=1,
                    _post_cap_retries=1 if post_cap_abort else 0,
                )
                rt = retry_res.timings
                merged_dec = mm_res.decode_ms + float(rt.decode_ms)
                merged_gen = int(rt.generated_tokens)
                merged_timings = replace(
                    rt,
                    preprocess_ms=round(prep_ms_arr[i] + float(rt.preprocess_ms), 3),
                    apple_vision_ms=round(vision_ms_arr[i], 3),
                    vit_ms=round(mm_res.vit_ms + float(rt.vit_ms), 3),
                    prefill_ms=round(mm_res.prefill_ms + float(rt.prefill_ms), 3),
                    decode_ms=round(merged_dec, 3),
                    decode_tps=round((merged_gen / (merged_dec / 1000.0)) if merged_dec > 0.0 else 0.0, 2),
                    peak_memory_gb=round(max(batch_peak_gb, float(rt.peak_memory_gb)), 4),
                )
                merged_meta = dict(retry_res.metadata)
                merged_meta["loop_recovery"] = {
                    "action": retry_action,
                    "aborted_at_tokens": len(gen_ids),
                    "detected_period": int(aborted_loop[0]),
                    "detected_repeats": int(aborted_loop[1]),
                    "evicted_in_decode": bool(evicted_loop is not None),
                    "prior_crop_box": list(crop_boxes[i]) if crop_boxes[i] is not None else None,
                    "prior_rotation_cw": int(rot_cws[i]),
                }
                results.append(
                    replace(
                        retry_res,
                        rotation_applied_cw=(0 if retry_rot_reset else rot_cws[i]),
                        timings=merged_timings,
                        metadata=merged_meta,
                    )
                )
                continue

            t_post0 = time.perf_counter()
            raw_text = decode_fn(gen_ids)
            validation = None
            figure_boxes_i: list[dict[str, Any]] = []
            stripped_furniture_i: list[str] = []
            if fmt == "markdown" and schema_seq[i] is None:
                rendered, figure_boxes_i, validation = _render_postprocessed_markdown(
                    raw_text,
                    table_mode=tmode,
                    strip_headers_footers=do_strip_hf,
                    vision_res=vision_res,
                    rot_cw=rot_cws[i],
                    stripped_furniture=stripped_furniture_i,
                )
            else:
                rendered = raw_text
            post_ms = (time.perf_counter() - t_post0) * 1000.0

            prep_ms = prep_ms_arr[i]
            vit_ms = mm_res.vit_ms
            prefill_ms = mm_res.prefill_ms
            dec_ms = mm_res.decode_ms
            total_gen = len(gen_ids) + (1 if mm_res.hit_eos else 0)
            drafted_tokens = int(getattr(mm_res, "drafted_tokens", 0))
            accepted_draft_tokens = int(getattr(mm_res, "accepted_draft_tokens", 0))
            verify_passes = int(getattr(mm_res, "verify_passes", 0))
            peak_gb = batch_peak_gb
            decode_tps = (total_gen / (dec_ms / 1000.0)) if dec_ms > 0.0 else 0.0
            eff_finish_reason = (
                "loop"
                if (evicted_loop is not None or mm_finish_reason == "loop")
                else ("length" if mm_res.hit_max_tokens else "stop")
            )

            cont_meta: dict[str, Any] | None = None
            if (
                do_cont_trunc
                and hit_length
                and (not mm_res.hit_eos)
                and aborted_loop is None
                and tok_cap >= 1024
                and fmt == "markdown"
                and schema_seq[i] is None
            ):
                tail_rep4_item = max(
                    _token_tail_repeat_4gram_rate(gen_ids, tail_len=256),
                    _token_tail_repeat_4gram_rate(gen_ids, tail_len=128),
                )
                if tail_rep4_item < 0.15:
                    rendered, raw_text, c_res, cont_meta = self._continue_truncated_ocr_image(
                        oriented_imgs[i],
                        vision_res,
                        rot_cw=rot_cws[i],
                        rendered=rendered,
                        raw_text=raw_text,
                        page_index=indices[i],
                        table_mode=tmode,
                        strict_markdown_grammar=strict_md,
                        do_strip_hf=do_strip_hf,
                        speculative=spec_req,
                        draft_k=k_draft,
                        max_tokens=tok_cap,
                        temperature=temperature,
                    )
                    if c_res is not None:
                        prep_ms += float(c_res.timings.preprocess_ms)
                        vit_ms += float(c_res.timings.vit_ms)
                        prefill_ms += float(c_res.timings.prefill_ms)
                        dec_ms += float(c_res.timings.decode_ms)
                        post_ms += float(c_res.timings.postprocess_ms)
                        total_gen += int(c_res.timings.generated_tokens)
                        drafted_tokens += int(c_res.timings.drafted_tokens)
                        accepted_draft_tokens += int(c_res.timings.accepted_draft_tokens)
                        verify_passes += int(c_res.timings.verify_passes)
                        peak_gb = max(peak_gb, float(c_res.timings.peak_memory_gb))
                        if dec_ms > 0.0:
                            decode_tps = total_gen / (dec_ms / 1000.0)
                        if c_res.finish_reason == "stop":
                            eff_finish_reason = "stop"
                        validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))

            mm_tel = getattr(mm_res, "telemetry", None)
            conf_summary_i: LogprobConfidence | None = (
                summarize_logprob_confidence(
                    [float(step["logprob"]) for step in mm_tel],
                    probs=[float(step["prob"]) for step in mm_tel] if all("prob" in step for step in mm_tel) else None,
                    margins=[float(step["margin"]) for step in mm_tel] if all("margin" in step for step in mm_tel) else None,
                    entropies=[float(step["entropy"]) for step in mm_tel] if all("entropy" in step for step in mm_tel) else None,
                )
                if mm_tel
                else None
            )

            zoom_meta: dict[str, Any] | None = None
            if do_zoom_req and (schema_seq[i] is None) and vision_res is not None and vision_res.lines:
                rendered, raw_text, z_res, zoom_meta = self._run_zoom_recovery(
                    oriented_imgs[i],
                    vision_res,
                    rot_cw=rot_cws[i],
                    rendered=rendered,
                    raw_text=raw_text,
                    page_index=indices[i],
                    prompt=prompt_seq[i],
                    output_format=fmt,
                    table_mode=tmode,
                    strict_markdown_grammar=strict_md,
                    speculative=spec_req,
                    draft_k=k_draft,
                    max_tokens=tok_cap,
                    temperature=temperature,
                    mode=zoom_mode_req,
                    conf_summary=conf_summary_i,
                )
                if z_res is not None:
                    prep_ms += float(z_res.timings.preprocess_ms)
                    vit_ms += float(z_res.timings.vit_ms)
                    prefill_ms += float(z_res.timings.prefill_ms)
                    dec_ms += float(z_res.timings.decode_ms)
                    post_ms += float(z_res.timings.postprocess_ms)
                    total_gen += int(z_res.timings.generated_tokens)
                    drafted_tokens += int(z_res.timings.drafted_tokens)
                    accepted_draft_tokens += int(z_res.timings.accepted_draft_tokens)
                    verify_passes += int(z_res.timings.verify_passes)
                    peak_gb = max(peak_gb, float(z_res.timings.peak_memory_gb))
                    if dec_ms > 0.0:
                        decode_tps = total_gen / (dec_ms / 1000.0)
                    if fmt == "markdown" and schema_seq[i] is None and zoom_meta and zoom_meta.get("appended"):
                        validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))

            table_qa_rec_meta: dict[str, Any] | None = None
            pre_rec_rendered = rendered
            if fmt == "markdown" and schema_seq[i] is None and vision_res is not None and vision_res.lines:
                rec_rot = (int(rot_cws[i]) - int(vision_res.rotation_applied_cw)) % 360
                rendered, table_qa_rec_meta = recover_truncated_table_amounts(
                    pre_rec_rendered,
                    vision_res.lines,
                    line_rotation_cw=rec_rot,
                )
                if (
                    rec_rot != 0
                    and (table_qa_rec_meta is None or not table_qa_rec_meta.get("qa_ok_after"))
                    and any(
                        iss.kind == "detail_missing_amount"
                        or (iss.kind == "subtotal_mismatch" and iss.actual is None)
                        for iss in audit_table_alignment(rendered).issues
                    )
                ):
                    try:
                        upright_vis = self._get_vision_prepass().recognize_image(
                            oriented_imgs[i],
                            page_index=indices[i],
                            output_format="raw",
                        )
                        up_rendered, up_meta = recover_truncated_table_amounts(
                            pre_rec_rendered,
                            upright_vis.lines,
                            line_rotation_cw=0,
                        )
                        if up_meta is not None and (
                            table_qa_rec_meta is None
                            or int(up_meta["issues_after"]) < int(table_qa_rec_meta["issues_after"])
                        ):
                            rendered = up_rendered
                            table_qa_rec_meta = dict(up_meta, upright_vision_fallback=True)
                    except Exception:
                        pass
                if table_qa_rec_meta is not None:
                    validation = validate_markdown(rendered, allow_html_tables=(tmode in ("html", "hybrid")))

            if (
                fmt == "markdown"
                and tmode in ("html", "hybrid")
                and schema_seq[i] is None
                and float(temperature) <= 0.0
            ):
                # Evaluate split detector BEFORE Vision table_qa_recovery mutates table 0 so
                # filled-in amounts cannot mask dangling right-half fragment tables.
                split_issues_before = detect_vertical_split_tables(pre_rec_rendered)
                if split_issues_before:
                    retry_norm_scan = do_norm_scan
                    retry_crop = do_crop
                    retry_variant = "b1_fp32" if (use_gdn_mode == "fp32" or lm_hidden <= 1536) else "b1_rerun"
                    if use_gdn_mode == "fp32":
                        if norm_scan_metas[i] is not None:
                            retry_norm_scan = False
                            retry_variant = "b1_no_faded_norm"
                        elif crop_boxes[i] is not None:
                            retry_crop = False
                            retry_variant = "b1_no_crop"
                    orig_gdn_attr = getattr(self, "gdn_state_mode", "auto")
                    if lm_hidden <= 1536:
                        self.gdn_state_mode = "fp32"
                    try:
                        b1_res = self.ocr_image(
                            raw_imgs[i],
                            page_index=indices[i],
                            prompt=prompt_seq[i],
                            schema=None,
                            output_format=fmt,
                            table_mode=tmode,
                            strict_markdown_grammar=strict_md,
                            zoom_recover=(zoom_mode_req if do_zoom_req else False),
                            crop_margins=retry_crop,
                            auto_orient=do_orient,
                            adaptive_resolution=do_adaptive,
                            deskew=False,
                            min_pixels=_item_min_px(i),
                            max_pixels=_item_max_px(i),
                            drop_white_patches=eff_drop_white,
                            native_pdf_text=native_seq[i],
                            speculative=spec_req,
                            draft_k=draft_k,
                            max_tokens=tok_cap,
                            temperature=temperature,
                            pre_analysis=vision_res,
                            auto_loop_recover=do_loop_recover,
                            strip_headers_footers=do_strip_hf,
                            normalize_faded_scans=retry_norm_scan,
                            continue_on_truncation=do_cont_trunc,
                            collect_logprob_confidence=collect_logprob_confidence,
                            _vertical_split_retry_depth=1,
                        )
                    finally:
                        self.gdn_state_mode = orig_gdn_attr
                    b1_tqa = b1_res.metadata.get("table_qa_recovery")
                    if isinstance(b1_tqa, dict) and "split_issues_before" in b1_tqa:
                        split_count_after = int(b1_tqa["split_issues_before"])
                        tables_after = len(parse_tables_from_text(b1_res.text))
                    else:
                        b1_check_text = (
                            canonicalize_markdown(b1_res.raw_text, table_mode=tmode)
                            if (isinstance(b1_tqa, dict) and b1_res.raw_text)
                            else b1_res.text
                        )
                        split_count_after = len(detect_vertical_split_tables(b1_check_text))
                        tables_after = len(parse_tables_from_text(b1_check_text))
                    if split_count_after < len(split_issues_before):
                        bt = b1_res.timings
                        merged_dec = dec_ms + float(bt.decode_ms)
                        merged_gen = int(bt.generated_tokens)
                        merged_prep = prep_ms + float(bt.preprocess_ms)
                        merged_vit = vit_ms + float(bt.vit_ms)
                        merged_pf = prefill_ms + float(bt.prefill_ms)
                        merged_post = post_ms + float(bt.postprocess_ms)
                        merged_total = (
                            merged_prep
                            + vision_ms_arr[i]
                            + merged_vit
                            + merged_pf
                            + merged_dec
                            + merged_post
                        )
                        merged_timings = replace(
                            bt,
                            preprocess_ms=round(merged_prep, 3),
                            apple_vision_ms=round(vision_ms_arr[i], 3),
                            vit_ms=round(merged_vit, 3),
                            prefill_ms=round(merged_pf, 3),
                            decode_ms=round(merged_dec, 3),
                            postprocess_ms=round(merged_post, 3),
                            total_ms=round(merged_total, 3),
                            decode_tps=round(
                                (merged_gen / (merged_dec / 1000.0)) if merged_dec > 0.0 else 0.0,
                                2,
                            ),
                            peak_memory_gb=round(max(peak_gb, float(bt.peak_memory_gb)), 4),
                        )
                        merged_meta = dict(b1_res.metadata)
                        if deskew_metas[i] is not None and "deskew" not in merged_meta:
                            merged_meta["deskew"] = deskew_metas[i]
                        merged_meta["vertical_split_b1_fallback"] = True
                        merged_meta["vertical_split_recovery"] = {
                            "tables_before": len(parse_tables_from_text(pre_rec_rendered)),
                            "tables_after": tables_after,
                            "split_issues_before": len(split_issues_before),
                            "split_issues_after": split_count_after,
                            "retry_variant": retry_variant,
                        }
                        results.append(
                            replace(
                                b1_res,
                                timings=merged_timings,
                                metadata=merged_meta,
                            )
                        )
                        continue

            grid_thw = list(mm_res.image_grids[0]) if mm_res.image_grids else [1, 0, 0]
            full_vis_toks = (grid_thw[0] * grid_thw[1] * grid_thw[2]) // 4 if len(grid_thw) == 3 else 0
            dropped_vis = int(getattr(mm_res, "dropped_visual_tokens", 0))
            vis_toks = max(0, full_vis_toks - dropped_vis)
            metadata: dict[str, Any] = {
                "grid_thw": grid_thw,
                "speculative_mode": "batched",
                "vocab_size": vocab_n,
                "wave_stats": mm_stats,
                "dropped_visual_tokens": dropped_vis,
            }
            if adaptive_caps[i] is not None:
                metadata["adaptive_max_pixels"] = int(adaptive_caps[i])  # type: ignore[arg-type]
            if deskew_metas[i] is not None:
                metadata["deskew"] = deskew_metas[i]
            if figure_boxes_i:
                metadata["figures"] = figure_boxes_i
            if stripped_furniture_i:
                metadata["stripped_furniture"] = stripped_furniture_i
            if schema_seq[i] is not None and vision_res is not None:
                line_rot = (int(rot_cws[i]) - int(vision_res.rotation_applied_cw)) % 360
                metadata["field_boxes"] = align_json_values_to_lines(
                    raw_text,
                    vision_res.lines,
                    image_size=oriented_imgs[i].size,
                    rotation_cw=line_rot,
                )
            if zoom_meta is not None:
                metadata["zoom_recovery"] = zoom_meta
            if norm_scan_metas[i] is not None:
                metadata["faded_scan_normalized"] = norm_scan_metas[i]
            if cont_meta is not None:
                metadata["truncation_continuation"] = cont_meta
            if table_qa_rec_meta is not None:
                metadata["table_qa_recovery"] = table_qa_rec_meta
            if fmt == "markdown" and schema_seq[i] is None:
                _attach_row_alignment_qa(
                    metadata,
                    rendered=rendered,
                    vision_res=vision_res,
                    rot_cw=rot_cws[i],
                    table_mode=tmode,
                )
            if conf_summary_i is not None:
                metadata["logprob_confidence"] = conf_summary_i.to_dict()
            if doc_suffix_tree_batch is not None and aborted_loop is None and gen_ids:
                self._ingest_document_suffix_tokens(gen_ids)
            if batch_drafters is not None and i < len(batch_drafters) and isinstance(batch_drafters[i], _DocumentSessionPLDDrafter):
                metadata["speculative_session_suffix"] = batch_drafters[i].summary()

            item_total_ms = prep_ms + vision_ms_arr[i] + vit_ms + prefill_ms + dec_ms + post_ms
            results.append(
                OCRResult(
                    text=rendered,
                    raw_text=raw_text,
                    backend_used=f"ovis:{self.model_dir.name}",
                    page_index=int(indices[i]),
                    output_format=fmt,
                    table_mode=tmode,
                    rotation_applied_cw=rot_cws[i],
                    cropped_box_px=crop_boxes[i],
                    lines=vision_res.lines if vision_res is not None else (),
                    analysis=vision_res.analysis if vision_res is not None else None,
                    markdown_validation=validation,
                    timings=OCRTimings(
                        preprocess_ms=round(prep_ms, 3),
                        apple_vision_ms=round(vision_ms_arr[i], 3),
                        vit_ms=round(vit_ms, 3),
                        prefill_ms=round(prefill_ms, 3),
                        decode_ms=round(dec_ms, 3),
                        postprocess_ms=round(post_ms, 3),
                        total_ms=round(item_total_ms, 3),
                        decode_tps=round(decode_tps, 2),
                        prompt_tokens=int(mm_res.prompt_tokens),
                        visual_tokens=int(vis_toks),
                        generated_tokens=int(total_gen),
                        drafted_tokens=int(drafted_tokens),
                        accepted_draft_tokens=int(accepted_draft_tokens),
                        verify_passes=int(verify_passes),
                        peak_memory_gb=round(peak_gb, 4),
                    ),
                    finish_reason=eff_finish_reason,
                    metadata=metadata,
                )
            )
        return results

    def ocr_pdf(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 300,
        page_indices: Sequence[int] | None = None,
        prompt: str | None = None,
        schema: str | Mapping[str, Any] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        strict_markdown_grammar: bool | None = None,
        zoom_recover: ZoomRecoverMode | None = None,
    ) -> list[OCRResult]:
        """Render a PDF via `pypdfium2` and run double-buffered Qwen3.5 VLM OCR across pages."""
        rendered = render_pdf_pages(pdf_path, dpi=int(dpi), page_indices=page_indices, include_native_text=True)
        valid_pages = [rp for rp in rendered if rp.image is not None]
        imgs = [rp.image for rp in valid_pages]
        idxs = [rp.page_index for rp in valid_pages]
        nat_hints = [
            rp.native_text.strip()
            if (
                rp.native_control_char_count == 0
                and rp.native_garbled_ratio < 0.02
                and rp.native_text
                and len(rp.native_text.strip()) >= 20
            )
            else None
            for rp in valid_pages
        ]
        with self.document_suffix_scope():
            return self.ocr_images(
                imgs,
                page_indices=idxs,
                prompt=prompt,
                schema=schema,
                output_format=output_format,
                table_mode=table_mode,
                strict_markdown_grammar=strict_markdown_grammar,
                zoom_recover=zoom_recover,
                native_pdf_texts=nat_hints if any(nat_hints) else None,
            )

    def close(self) -> None:
        """Clear MLX caches and restore any host memory/cache limits applied at init."""
        self.reset_document_suffix_tree()
        worker = getattr(self, "_confidence_worker", None)
        if worker is not None:
            worker.close()
            self._confidence_worker = None
        prev_mem = getattr(self, "_prev_mlx_memory_limit", None)
        if prev_mem is not None and callable(getattr(mx, "set_memory_limit", None)):
            mx.set_memory_limit(int(prev_mem))
            self._prev_mlx_memory_limit = None
        prev_cache = getattr(self, "_prev_mlx_cache_limit", None)
        if prev_cache is not None and callable(getattr(mx, "set_cache_limit", None)):
            mx.set_cache_limit(int(prev_cache))
            self._prev_mlx_cache_limit = None
        mx.clear_cache()

    def __enter__(self) -> FastOvisOCREngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
