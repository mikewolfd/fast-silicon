"""Opt-in Qwen4-35B-A3B 27L vision tower, M-RoPE multimodal prefill, and sequential OCR escalation (`fs-ygtw`)."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image

from fast_shared.qwen35_vision import (
    FastQwen35VisionModel,
    build_qwen_vision_inputs,
    compute_mrope_positions,
    rotate_image_cw,
)

QWEN4_VISION_START_ID: int = 248053
QWEN4_VISION_END_ID: int = 248054
QWEN4_IMAGE_TOKEN_ID: int = 248056

QWEN4_OCR_PROMPT: str = (
    "Transcribe all visible text, tables, and mathematical equations from this document page into clean Markdown. "
    "If the image shows a two-page spread or multiple columns, transcribe strictly left page first, then right page, "
    "in natural top-to-bottom reading order. "
    "Use HTML <table> tags for tables with merged cells (colspan/rowspan) and LaTeX ($...$ / $$...$$) for math. "
    "Preserve exact numbers, dates, names, and spellings. "
    "Output ONLY the raw transcription with no introductory remarks, no explanations, and no wrapping markdown code fences."
)

_LEADING_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n")
_TRAILING_FENCE_RE = re.compile(r"\n\s*```\s*$")
_OCR_WORD_RE = re.compile(r"[A-Za-z0-9]+")

DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD: float = 2.5
DEFAULT_OCR_MIN_VISION_WORDS: int = 10


class VisionWeightsMissingError(ValueError):
    """Raised when a Qwen4 checkpoint directory has no vision tower config or tensors."""


def strip_ocr_wrapper(text: str) -> str:
    """Strip outer markdown code-fence wrappers while preserving inner transcription verbatim."""
    s = (text or "").strip()
    if s.startswith("```"):
        m = _LEADING_FENCE_RE.match(s)
        if m:
            s = s[m.end() :]
            s = _TRAILING_FENCE_RE.sub("", s)
    return s.strip()


def load_qwen4_vision_tower(
    model_dir: str | Path,
    *,
    dtype: mx.Dtype = mx.bfloat16,
) -> FastQwen35VisionModel:
    """Load the cached Qwen4-35B-A3B 27L x 1152d vision tower via `FastQwen35VisionModel`."""
    directory = Path(model_dir)
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        raise VisionWeightsMissingError(f"Missing config.json in Qwen4 directory {directory}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw_cfg.get("vision_config"), dict):
        raise VisionWeightsMissingError(f"Checkpoint {directory} does not define vision_config")
    try:
        return FastQwen35VisionModel.from_pretrained(directory, dtype=dtype)
    except Exception as exc:
        raise VisionWeightsMissingError(
            f"Failed to load Qwen4 vision tower from {directory}: {exc}"
        ) from exc


def build_qwen4_multimodal_prompt(
    tokenizer: Any,
    n_vis: int,
    prompt_text: str = QWEN4_OCR_PROMPT,
    *,
    enable_thinking: bool = False,
    prompt_first: bool = False,
    vision_start_id: int = QWEN4_VISION_START_ID,
    vision_end_id: int = QWEN4_VISION_END_ID,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
) -> list[int]:
    """Build exact Qwen4 multimodal chat token IDs with contiguous `<|image_pad|>` placeholders.

    When ``prompt_first=True`` (opt-in, ``fs-xzgh``), places ``prompt_text`` ahead of
    ``<|vision_start|>`` so batched OCR pages share the identical instruction prefix.
    """
    if n_vis < 1:
        raise ValueError(f"n_vis must be >= 1, got {n_vis}")
    im_start = list(tokenizer.encode("<|im_start|>", allow_special=True))
    im_end = list(tokenizer.encode("<|im_end|>", allow_special=True))
    nl = list(tokenizer.encode("\n", allow_special=False))
    user_hdr = list(tokenizer.encode("user\n", allow_special=False))
    asst_suffix = "assistant\n<think>\n" if enable_thinking else "assistant\n<think>\n\n</think>\n\n"
    asst_hdr = list(tokenizer.encode(asst_suffix, allow_special=True))
    body = list(tokenizer.encode(prompt_text, allow_special=False))
    if prompt_first:
        return (
            im_start
            + user_hdr
            + body
            + nl
            + [int(vision_start_id)]
            + ([int(image_token_id)] * int(n_vis))
            + [int(vision_end_id)]
            + im_end
            + nl
            + im_start
            + asst_hdr
        )
    return (
        im_start
        + user_hdr
        + [int(vision_start_id)]
        + ([int(image_token_id)] * int(n_vis))
        + [int(vision_end_id)]
        + body
        + im_end
        + nl
        + im_start
        + asst_hdr
    )


def build_multimodal_embeddings(
    model: Any,
    prompt_ids: Sequence[int],
    vision_embeds: mx.array,
    *,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
) -> mx.array:
    """Embed `prompt_ids` and splice `vision_embeds` `[n_vis, H]` over the contiguous `image_token_id` span."""
    ids_list = [int(t) for t in prompt_ids]
    n_vis = int(vision_embeds.shape[0])
    try:
        start_idx = ids_list.index(int(image_token_id))
    except ValueError as exc:
        raise ValueError(f"image_token_id {image_token_id} not found in prompt_ids") from exc
    if ids_list[start_idx : start_idx + n_vis] != [int(image_token_id)] * n_vis:
        raise ValueError("image_token_id span in prompt_ids must be contiguous and match vision_embeds length")

    inputs = mx.array([ids_list], dtype=mx.int32)
    embeddings = model.embed_tokens(inputs)
    vis_cast = vision_embeds.astype(embeddings.dtype)
    parts: list[mx.array] = []
    if start_idx > 0:
        parts.append(embeddings[:, :start_idx, :])
    parts.append(vis_cast[None, :, :])
    if start_idx + n_vis < len(ids_list):
        parts.append(embeddings[:, start_idx + n_vis :, :])
    return mx.concatenate(parts, axis=1)


def _slice_position_ids(position_ids: mx.array, sl: slice) -> mx.array:
    if position_ids.ndim == 3:
        return position_ids[:, :, sl]
    if position_ids.ndim == 2:
        return position_ids[:, sl]
    return position_ids[sl]


def qwen4_multimodal_prefill(
    model: Any,
    prompt_ids: Sequence[int],
    vision_embeds: mx.array,
    position_ids: mx.array,
    cache: Any,
    *,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
    chunk_size: int = 512,
    mtp_tracker: Any = None,
    return_streams: bool = False,
    rope_offset_delta: int = 0,
    use_fused_prefill: bool | None = None,
) -> mx.array | tuple[mx.array, mx.array]:
    """Chunkwise M-RoPE multimodal prefill on `Qwen4LanguageModel` with optional Lightning MTP warming.

    When `mtp_tracker` is supplied, feeds shifted `(inputs_embeds[:, i+1], target_streams[:, i], pos[:, :, i+1])`
    into `mtp_tracker.warm_chunk_embeds(...)` so native Lightning MTP decodes seamlessly after multimodal prefill.
    When `rope_offset_delta` is supplied, stamps it onto every `BatchQSAKVCache` in `cache.layers` so subsequent
    `B=1` decode calls can pass `position_ids=None` and stay on `start_decode_b1` + zero-copy sparse QSA (`fs-cf80`).
    """
    ids_list = [int(t) for t in prompt_ids]
    total_len = len(ids_list)
    if total_len < 1:
        raise ValueError("prompt_ids cannot be empty")
    embeddings = build_multimodal_embeddings(
        model, ids_list, vision_embeds, image_token_id=image_token_id
    )
    tokens_host = np.asarray([ids_list], dtype=np.int32)
    size = max(1, int(chunk_size))
    c = model.config
    hc_count = int(c.hc_count)
    can_fuse = (
        bool(use_fused_prefill)
        if use_fused_prefill is not None
        else (
            bool(model.layers)
            and hasattr(model.layers[0], "prefill_fused")
            and embeddings.dtype == mx.bfloat16
            and (int(c.hidden_size), hc_count, int(c.num_experts_per_tok)) == (2048, 4, 8)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )
    )

    prev_stream: mx.array | None = None
    last_streams: mx.array | None = None
    last_mixed: mx.array | None = None

    for start in range(0, total_len, size):
        stop = min(start + size, total_len)
        sl = slice(start, stop)
        emb_chunk = embeddings[:, sl, :]
        pos_chunk = _slice_position_ids(position_ids, sl)
        tok_chunk = tokens_host[:, sl]
        hidden = mx.tile(emb_chunk, (1, 1, hc_count))
        chunk_fused = can_fuse and (stop - start > 1) and hidden.dtype == mx.bfloat16
        normed = None

        for i, layer in enumerate(model.layers):
            state = cache.ple_states.get(i) if cache is not None else None
            precomputed = None
            if getattr(layer, "ple", None) is not None:
                table = model.ple_embeddings[i]
                precomputed = (
                    state.lookup_cpu(table, tok_chunk)
                    if state is not None
                    else table.lookup_cpu(tok_chunk)[0]
                )
            if chunk_fused:
                next_hc = (
                    model.hyper_connection_mixer
                    if i + 1 == len(model.layers)
                    else model.layers[i + 1].attn_hyper_connection
                    if getattr(model.layers[i + 1], "ple", None) is None
                    else None
                )
                hidden, normed = layer.prefill_fused(
                    hidden,
                    normed,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=pos_chunk,
                    next_norm=next_hc.hc_norm if next_hc is not None else None,
                )
                if (i + 1) % 8 == 0:
                    mx.async_eval(hidden, normed) if normed is not None else mx.async_eval(hidden)
            else:
                hidden = layer(
                    hidden,
                    cache.layers[i] if cache is not None else None,
                    ple_state=state,
                    ple_embeds_override=precomputed,
                    position_ids=pos_chunk,
                )
                if (i + 1) % 8 == 0:
                    mx.async_eval(hidden)

        if mtp_tracker is not None:
            w = stop - start
            if prev_stream is not None:
                warm_streams = (
                    prev_stream
                    if w == 1
                    else mx.concatenate([prev_stream, hidden[:, :-1, :]], axis=1)
                )
                mtp_tracker.warm_chunk_embeds(emb_chunk, warm_streams, pos_chunk)
            elif w > 1:
                mtp_tracker.warm_chunk_embeds(
                    emb_chunk[:, 1:, :],
                    hidden[:, :-1, :],
                    _slice_position_ids(pos_chunk, slice(1, None)),
                )
            prev_stream = hidden[:, -1:, :]

        last_streams = hidden[:, -1:, :]
        if stop == total_len:
            last_mixed = model.hyper_connection_mixer(last_streams)

    if cache is not None:
        if rope_offset_delta != 0:
            for entry in cache.layers:
                if hasattr(entry, "rope_offset_delta"):
                    entry.rope_offset_delta = int(rope_offset_delta)
        rel = getattr(cache, "release_prefill_pooled_bf16", None)
        if callable(rel):
            rel()
        else:
            for entry in getattr(cache, "layers", ()):
                entry_rel = getattr(entry, "release_prefill_pooled_bf16", None)
                if callable(entry_rel):
                    entry_rel()

    assert last_streams is not None and last_mixed is not None
    if return_streams:
        return last_mixed, last_streams
    return last_mixed


def _extract_vision_text(ocr_result: Any, vision_text: str | None) -> str | None:
    if vision_text is not None:
        return str(vision_text)
    lines = getattr(ocr_result, "lines", None)
    if not lines:
        return None
    parts = [str(getattr(ln, "text", "")) for ln in lines]
    joined = "\n".join(p for p in parts if p)
    return joined or None


def compute_ocr_word_disagreement(
    vision_text: str | None,
    ovis_text: str | None,
    *,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
) -> float | None:
    """Compute `1 - Jaccard(vision_words, ovis_words)` (`<= 0.25 ms` CPU) or `None` when Vision text is sparse."""
    if not vision_text:
        return None
    av_words = {w.lower() for w in _OCR_WORD_RE.findall(vision_text)}
    if len(av_words) < max(1, int(min_vision_words)):
        return None
    ov_words = {w.lower() for w in _OCR_WORD_RE.findall(ovis_text or "")}
    union = av_words | ov_words
    if not union:
        return 0.0
    return 1.0 - (len(av_words & ov_words) / float(len(union)))


def should_escalate_ocr_result(
    ocr_result: Any,
    *,
    low_conf_threshold: float = 0.08,
    mean_margin_threshold: float = 7.0,
    min_window_margin_threshold: float | None = DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    vision_text: str | None = None,
    word_disagree_threshold: float | None = None,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
) -> tuple[bool, str]:
    """Return `(should_escalate, reason)` from zero-overhead `logprob_confidence` + opt-in Vision disagreement.

    Disjoint Stage-0 validation (`fs-iz0d`, `N=68` unseen pages across clean digital, dense tables,
    degraded smartphone photos, and handwriting/archival scans) promoted `0.00 ms`
    `min_window_margin < 2.5` (`+18.2 pp` all-error recall, `+50.0 pp` confident-error recall at
    `2.5%` clean FPR, `0/40` new clean FPs, `+0.00 MiB` swap). Unconditional `word_disagree` stays
    strictly opt-in (`word_disagree_threshold=None`) because Tier-1 AppleVision garbles hard
    photocopies/math where OvisOCR3 succeeds (Weak-Judge Paradox: `15.0%` clean FPR on `N=68`).
    """
    finish_reason = str(getattr(ocr_result, "finish_reason", "") or "").strip().lower()
    if finish_reason in ("length", "loop"):
        return True, f"finish_reason={finish_reason}"
    meta = getattr(ocr_result, "metadata", None) or {}
    conf = meta.get("logprob_confidence") if isinstance(meta, Mapping) else None
    if not isinstance(conf, Mapping):
        return False, "no_confidence_metadata"
    if "n_tokens" in conf and int(conf.get("n_tokens") or 0) <= 0:
        return False, "empty_confidence_metadata"
    lcf = conf.get("low_conf_frac")
    if lcf is not None:
        lcf_f = float(lcf)
        if math.isfinite(lcf_f) and lcf_f > float(low_conf_threshold):
            return True, f"low_conf_frac={lcf_f:.4f}>{float(low_conf_threshold):.2f}"
    margin = conf.get("mean_margin")
    if margin is not None:
        margin_f = float(margin)
        if math.isfinite(margin_f) and margin_f < float(mean_margin_threshold):
            return True, f"mean_margin={margin_f:.2f}<{float(mean_margin_threshold):.1f}"
    if min_window_margin_threshold is not None:
        min_wm = conf.get("min_window_margin")
        if min_wm is not None:
            min_wm_f = float(min_wm)
            if math.isfinite(min_wm_f) and min_wm_f < float(min_window_margin_threshold):
                return True, f"min_window_margin={min_wm_f:.2f}<{float(min_window_margin_threshold):.2f}"
    if word_disagree_threshold is not None:
        eff_vision = _extract_vision_text(ocr_result, vision_text)
        ovis_text = getattr(ocr_result, "text", None)
        wd = compute_ocr_word_disagreement(
            eff_vision,
            str(ovis_text) if ovis_text is not None else "",
            min_vision_words=min_vision_words,
        )
        if wd is not None and math.isfinite(wd) and wd > float(word_disagree_threshold):
            return True, f"word_disagree={wd:.4f}>{float(word_disagree_threshold):.2f}"
    return False, "below_threshold"


def escalate_flagged_ocr_pages(
    ovis_results: Sequence[Any],
    images: Sequence[Image.Image | str | Path],
    *,
    model_dir: str | Path | None = None,
    release_ovis_fn: Callable[[], None] | None = None,
    engine_factory: Callable[..., Any] | None = None,
    low_conf_threshold: float = 0.08,
    mean_margin_threshold: float = 7.0,
    min_window_margin_threshold: float | None = DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD,
    vision_texts: Sequence[str | None] | None = None,
    word_disagree_threshold: float | None = None,
    min_vision_words: int = DEFAULT_OCR_MIN_VISION_WORDS,
    max_tokens: int = 2048,
    max_pixels: int = 2_097_152,
    speculative: bool | str | None = False,
    loop_abort: bool = False,
    prompt: str = QWEN4_OCR_PROMPT,
    batch_size: int = 4,
    prompt_first: bool = True,
    **engine_kwargs: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Two-phase sequential-handoff OCR escalation to `Qwen4-35B-A3B` 27L VLM + native Lightning MTP.

    1. Scans `ovis_results` using `should_escalate_ocr_result(...)`.
    2. If zero pages are flagged, returns immediately with 0 ms overhead and never loads Qwen4.
    3. Otherwise calls `release_ovis_fn()` + `mx.clear_cache()` BEFORE loading `FastQwen4Engine`
       with `load_vision=True` so OvisOCR3 and Qwen4-35B never overlap in unified RAM (24 GB M5 safe).
    """
    if len(ovis_results) != len(images):
        raise ValueError(
            f"ovis_results ({len(ovis_results)}) and images ({len(images)}) must have the same length"
        )
    if vision_texts is not None and len(vision_texts) != len(ovis_results):
        raise ValueError(
            f"vision_texts ({len(vision_texts)}) and ovis_results ({len(ovis_results)}) must have the same length"
        )
    merged = list(ovis_results)
    flagged: list[tuple[int, str]] = []
    for idx, res in enumerate(ovis_results):
        flag, reason = should_escalate_ocr_result(
            res,
            low_conf_threshold=low_conf_threshold,
            mean_margin_threshold=mean_margin_threshold,
            min_window_margin_threshold=min_window_margin_threshold,
            vision_text=(vision_texts[idx] if vision_texts is not None else None),
            word_disagree_threshold=word_disagree_threshold,
            min_vision_words=min_vision_words,
        )
        if flag:
            flagged.append((idx, reason))

    summary: dict[str, Any] = {
        "total_pages": len(ovis_results),
        "escalated_count": len(flagged),
        "escalated_indices": [i for i, _ in flagged],
        "reasons": {i: r for i, r in flagged},
    }
    if not flagged:
        return merged, summary

    if release_ovis_fn is not None:
        release_ovis_fn()
    mx.clear_cache()

    if engine_factory is None:
        from .engine import FastQwen4Engine

        engine_factory = FastQwen4Engine

    eff_kwargs = dict(engine_kwargs)
    if speculative is False:
        eff_kwargs.setdefault("load_mtp", False)
    eff_batch = max(1, int(batch_size))
    with engine_factory(model_dir, load_vision=True, **eff_kwargs) as q4_eng:
        flagged_imgs: list[Image.Image] = []
        flagged_rots: list[int] = []
        for idx, _ in flagged:
            src = images[idx]
            pil_img = src if isinstance(src, Image.Image) else Image.open(src).convert("RGB")
            rot_cw = int(getattr(merged[idx], "rotation_applied_cw", 0) or 0) % 360
            if rot_cw in (90, 180, 270):
                pil_img = rotate_image_cw(pil_img, rot_cw)
            flagged_imgs.append(pil_img)
            flagged_rots.append(rot_cw)

        batch_fn = getattr(q4_eng, "ocr_images_batch", None)
        use_batched = len(flagged) > 1 and eff_batch > 1 and callable(batch_fn)
        summary["batched"] = bool(use_batched)
        summary["batch_size"] = min(eff_batch, len(flagged)) if use_batched else 1
        summary["shared_prompt"] = str(prompt)

        if use_batched:
            gens = list(
                batch_fn(
                    flagged_imgs,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    max_pixels=max_pixels,
                    speculative=speculative,
                    loop_abort=loop_abort,
                    batch_size=eff_batch,
                    prompt_first=prompt_first,
                )
            )
        else:
            gens = [
                q4_eng.ocr_image(
                    pil_img,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    max_pixels=max_pixels,
                    speculative=speculative,
                    loop_abort=loop_abort,
                )
                for pil_img in flagged_imgs
            ]

        for (idx, reason), rot_cw, gen in zip(flagged, flagged_rots, gens):
            orig = merged[idx]
            new_meta = dict(getattr(orig, "metadata", None) or {})
            new_meta["qwen4_vlm_escalation"] = {
                "escalated": True,
                "batched": bool(use_batched),
                "reason": reason,
                "rotation_applied_cw": int(rot_cw),
                "model": getattr(q4_eng, "model_name", "fast-qwen4"),
                "prompt_tokens": int(getattr(gen, "prompt_tokens", 0)),
                "completion_tokens": int(getattr(gen, "completion_tokens", 0)),
                "finish_reason": getattr(gen, "finish_reason", "stop"),
                "mtp_stats": getattr(q4_eng, "last_mtp_stats", None),
            }
            if hasattr(orig, "__dataclass_fields__"):
                replace_kw: dict[str, Any] = {
                    "text": gen.text,
                    "raw_text": gen.text,
                    "backend_used": f"qwen4_vlm:{getattr(q4_eng, 'model_name', 'fast-qwen4')}",
                    "finish_reason": getattr(gen, "finish_reason", "stop"),
                    "metadata": new_meta,
                }
                if "markdown_validation" in orig.__dataclass_fields__:
                    out_fmt = getattr(orig, "output_format", "markdown")
                    if out_fmt == "markdown":
                        tmode = getattr(orig, "table_mode", "hybrid")
                        try:
                            from fast_ocr.markdown_struct import validate_markdown

                            replace_kw["markdown_validation"] = validate_markdown(
                                gen.text,
                                allow_html_tables=(tmode in ("html", "hybrid")),
                            )
                        except ImportError:
                            pass
                    else:
                        replace_kw["markdown_validation"] = None
                merged[idx] = replace(orig, **replace_kw)
            else:
                merged[idx] = gen

    mx.clear_cache()
    return merged, summary


__all__ = [
    "DEFAULT_OCR_MIN_VISION_WORDS",
    "DEFAULT_OCR_MIN_WINDOW_MARGIN_THRESHOLD",
    "QWEN4_IMAGE_TOKEN_ID",
    "QWEN4_OCR_PROMPT",
    "QWEN4_VISION_END_ID",
    "QWEN4_VISION_START_ID",
    "VisionWeightsMissingError",
    "build_multimodal_embeddings",
    "build_qwen4_multimodal_prompt",
    "compute_ocr_word_disagreement",
    "escalate_flagged_ocr_pages",
    "load_qwen4_vision_tower",
    "qwen4_multimodal_prefill",
    "should_escalate_ocr_result",
    "strip_ocr_wrapper",
]
