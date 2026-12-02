#!/usr/bin/env python3
"""Deterministic Base M5 bisection for B=8 rolling-batch vs B=1 greedy OCR table-split divergence.

Isolates Stage-0 preprocessing, uniform-grid batched ViT (OCR-6), prefill chunk size (512 vs 1024),
GDN recurrent-state precision (fp32 vs int8_blk32), batched PLD + GDN rollback, and tail compaction.
All image and output paths are CLI-parameterized; `--dry-run` executes zero MLX or GPU calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

from fast_ocr.table_qa import (
    audit_table_alignment,
    detect_vertical_split_tables,
    parse_money_value,
    parse_tables_from_text,
)

_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"})


def summarize_html_tables(text: str) -> dict[str, Any]:
    """Summarize parsed HTML/GFM table structure, vertical-split signature, and `table_qa` status."""
    tables = parse_tables_from_text(text)
    report = audit_table_alignment(text)

    shapes: list[dict[str, Any]] = []
    issue_counts: dict[str, int] = {}
    for iss in report.issues:
        issue_counts[iss.kind] = issue_counts.get(iss.kind, 0) + 1

    missing_amt_by_tbl: dict[int, int] = {}
    for iss in report.issues:
        if iss.kind == "detail_missing_amount":
            missing_amt_by_tbl[iss.table_index] = missing_amt_by_tbl.get(iss.table_index, 0) + 1

    wide_missing_tables = 0
    narrow_money_fragments = 0
    html_table_count = 0

    for idx, tbl in enumerate(tables):
        if tbl.source_format == "html":
            html_table_count += 1
        n_rows = len(tbl.rows)
        n_cols = len(tbl.rows[0]) if n_rows > 0 else 0
        data_rows = tbl.rows[tbl.header_row_count :] if tbl.header_row_count < n_rows else tbl.rows
        money_rows = sum(
            1
            for r in data_rows
            if any(parse_money_value(c) is not None for c in r)
        )
        miss_rows = int(missing_amt_by_tbl.get(idx, 0))
        shapes.append(
            {
                "table_index": idx,
                "format": tbl.source_format,
                "rows": n_rows,
                "cols": n_cols,
                "header_rows": int(tbl.header_row_count),
                "money_rows": int(money_rows),
                "detail_missing_amount_rows": miss_rows,
            }
        )
        if n_cols >= 4 and miss_rows >= 2:
            wide_missing_tables += 1
        if 1 <= n_cols <= 3 and money_rows >= 2:
            narrow_money_fragments += 1

    split_issues = detect_vertical_split_tables(text)
    has_vertical_split = bool(
        split_issues
        or (
            len(tables) >= 2
            and narrow_money_fragments >= 1
            and (
                wide_missing_tables >= 1
                or any(s["cols"] >= 4 and s["money_rows"] == 0 and s["rows"] >= 3 for s in shapes)
            )
        )
    )
    return {
        "table_count": len(tables),
        "html_table_count": html_table_count,
        "table_shapes": shapes,
        "wide_missing_tables": wide_missing_tables,
        "narrow_money_fragments": narrow_money_fragments,
        "has_vertical_split": has_vertical_split,
        "detector_split_count": len(split_issues),
        "qa_ok": bool(report.ok),
        "qa_issue_count": len(report.issues),
        "qa_issue_counts": issue_counts,
        "subtotals_verified": int(report.subtotals_verified),
        "horizontal_rows_verified": int(report.horizontal_rows_verified),
    }


def compare_token_traces(
    ref_ids: Sequence[int],
    cand_ids: Sequence[int],
    *,
    decode_fn: Callable[[Sequence[int]], str] | None = None,
    context_window: int = 12,
) -> dict[str, Any]:
    """Compare two generated token-ID traces and locate the exact first divergent token index."""
    ref = [int(t) for t in ref_ids]
    cand = [int(t) for t in cand_ids]
    min_len = min(len(ref), len(cand))
    first_diff: int | None = None
    for idx in range(min_len):
        if ref[idx] != cand[idx]:
            first_diff = idx
            break
    if first_diff is None and len(ref) != len(cand):
        first_diff = min_len

    out: dict[str, Any] = {
        "exact_match": first_diff is None,
        "ref_len": len(ref),
        "cand_len": len(cand),
        "common_prefix_len": len(ref) if first_diff is None else first_diff,
        "first_divergent_index": first_diff,
        "ref_token": (ref[first_diff] if (first_diff is not None and first_diff < len(ref)) else None),
        "cand_token": (cand[first_diff] if (first_diff is not None and first_diff < len(cand)) else None),
    }
    if first_diff is not None and decode_fn is not None:
        win = max(1, int(context_window))
        pre_s = max(0, first_diff - win)
        out["prefix_tail"] = decode_fn(ref[pre_s:first_diff])
        out["ref_snippet"] = decode_fn(ref[first_diff : min(len(ref), first_diff + win)])
        out["cand_snippet"] = decode_fn(cand[first_diff : min(len(cand), first_diff + win)])
    return out


def select_batch_images(
    target_image: Path,
    batch_dir: Path | None,
    *,
    batch_size: int = 8,
    target_slot: int = 0,
) -> list[Path]:
    """Build a deterministic `batch_size` image list with `target_image` placed at `target_slot`."""
    bs = max(1, int(batch_size))
    slot = max(0, min(bs - 1, int(target_slot)))
    tgt = Path(target_image).resolve()
    if not tgt.is_file():
        raise FileNotFoundError(f"Target image not found: {tgt}")
    if bs == 1:
        return [tgt]

    siblings: list[Path] = []
    search_dir = Path(batch_dir).resolve() if batch_dir is not None else tgt.parent
    if search_dir.is_dir():
        for cand in sorted(search_dir.iterdir(), key=lambda p: p.name):
            if not cand.is_file() or cand.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            resolved = cand.resolve()
            if resolved == tgt:
                continue
            siblings.append(resolved)

    need = bs - 1
    chosen: list[Path] = []
    if siblings:
        for i in range(need):
            chosen.append(siblings[i % len(siblings)])
    else:
        chosen = [tgt] * need

    batch = chosen[:slot] + [tgt] + chosen[slot:]
    return batch


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


class _SingleFrameVisionProxy:
    """Class-level callable proxy splitting multi-grid ViT calls into single-frame calls."""

    def __init__(self, vision_model: Any) -> None:
        self._vision_model = vision_model
        self.single_frame_calls: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._vision_model, name)

    def __call__(self, pixel_values: Any, grid_thw: Sequence[tuple[int, int, int]]) -> Any:
        if len(grid_thw) <= 1:
            self.single_frame_calls += 1
            return self._vision_model(pixel_values, grid_thw)
        parts: list[Any] = []
        cursor = 0
        for g in grid_thw:
            n_patch = int(g[0]) * int(g[1]) * int(g[2])
            self.single_frame_calls += 1
            parts.append(self._vision_model(pixel_values[cursor : cursor + n_patch], [g]))
            cursor += n_patch
        if type(parts[0]).__module__.startswith("numpy"):
            import numpy as np

            return np.concatenate(parts, axis=0)
        import mlx.core as mx

        return mx.concatenate(parts, axis=0)


def _run_stage0_prefill_parity(
    engine: Any,
    batch_paths: Sequence[Path],
    target_slot: int,
    *,
    ocr_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Check Stage-0 preprocess, batched ViT, and first-token `logits0` parity across prefill knobs."""
    import mlx.core as mx
    import numpy as np
    from PIL import Image

    from fast_ocr.apple_vision import deskew_document_image
    from fast_ocr.ovis_engine import (
        DEFAULT_OVIS_PROMPT,
        _resolve_ovis_min_pixels,
        resolve_ovis_kv_mode,
        resolve_vision_rotation_cw,
    )
    from fast_ocr.preprocess import (
        build_qwen_vision_inputs,
        crop_to_ink,
        load_image,
        normalize_faded_scan_image,
        rotate_image_cw,
        smart_resize_qwen,
    )
    from fast_ocr.region_router import build_ordered_pld_corpus, compute_adaptive_max_pixels
    from fast_qwen3.multimodal_batch import _make_hybrid_cache
    from fast_shared.qwen35_vision import compute_mrope_positions, precompute_mrope_trig

    t0 = time.perf_counter()
    target_path = batch_paths[target_slot]

    def _preprocess_one(path: Path, *, batch_style_resize: bool) -> dict[str, Any]:
        img = load_image(path)
        deskew_meta: dict[str, Any] | None = None
        if ocr_kwargs["deskew"] != "off":
            img, d_meta = deskew_document_image(img, mode=ocr_kwargs["deskew"])
            if d_meta.get("applied") or ocr_kwargs["deskew"] == "on":
                deskew_meta = d_meta
        vis_res = engine._get_vision_prepass().recognize_image(img, page_index=0, output_format="raw")
        rot_cw = resolve_vision_rotation_cw(vis_res, auto_orient=ocr_kwargs["auto_orient"])
        if rot_cw != 0:
            img = rotate_image_cw(img, rot_cw)
        norm_meta: dict[str, Any] | None = None
        if ocr_kwargs["normalize_faded_scans"]:
            img, norm_meta = normalize_faded_scan_image(img)
        oriented = img
        crop_box = None
        if ocr_kwargs["crop_margins"]:
            img, crop_box = crop_to_ink(img, pad_px=engine.crop_pad_px)
        eff_min = _resolve_ovis_min_pixels(img.size, min_pixels=None, max_pixels=None, output_format="markdown")
        eff_max = 16_777_216
        if ocr_kwargs["adaptive_resolution"] and vis_res is not None and vis_res.analysis is not None:
            eff_max = compute_adaptive_max_pixels(
                vis_res.analysis,
                oriented.size,
                cropped_size=img.size,
                low_confidence_escape=bool(getattr(engine, "low_confidence_escape", False)),
            )
        if batch_style_resize and eff_max < 16_777_216 and img.width * img.height > eff_max:
            rh, rw = smart_resize_qwen(img.height, img.width, factor=32, min_pixels=eff_min, max_pixels=eff_max)
            if (rw, rh) != img.size:
                img = img.resize((rw, rh), Image.Resampling.BICUBIC)
            vi = build_qwen_vision_inputs(img, min_pixels=eff_min, max_pixels=16_777_216)
        else:
            vi = build_qwen_vision_inputs(img, min_pixels=eff_min, max_pixels=eff_max)
        pld_primary, pld_extra = build_ordered_pld_corpus(vis_res)
        pld_blob = "\n---\n".join([pld_primary] + list(pld_extra))
        return {
            "img": img,
            "vi": vi,
            "deskew": deskew_meta,
            "norm": norm_meta,
            "rot_cw": rot_cw,
            "crop_box": list(crop_box) if crop_box is not None else None,
            "adaptive_max_pixels": eff_max,
            "proc_img_sha": _sha256_bytes(img.tobytes()),
            "pixel_values_sha": _sha256_bytes(np.ascontiguousarray(vi.pixel_values).tobytes()),
            "pld_sha": _sha256_bytes(pld_blob.encode("utf-8")),
        }

    b1_prep = _preprocess_one(target_path, batch_style_resize=False)
    b8_prep = _preprocess_one(target_path, batch_style_resize=True)
    pv1 = b1_prep["vi"].pixel_values
    pv8 = b8_prep["vi"].pixel_values
    same_shape = tuple(pv1.shape) == tuple(pv8.shape)
    pv_max_diff = float(np.max(np.abs(pv1 - pv8))) if same_shape else -1.0

    # Collect sibling pixel_values sharing target grid_thw for uniform-grid ViT batching check.
    tgt_grid = b1_prep["vi"].grid_thw
    same_grid_pvs: list[Any] = [pv1]
    same_grid_names: list[str] = [target_path.name]
    for idx_p, bp in enumerate(batch_paths):
        if idx_p == target_slot:
            continue
        p_info = _preprocess_one(bp, batch_style_resize=True)
        if p_info["vi"].grid_thw == tgt_grid:
            same_grid_pvs.append(p_info["vi"].pixel_values)
            same_grid_names.append(bp.name)
    vit_batch_synthetic = False
    if len(same_grid_pvs) == 1:
        same_grid_pvs = [pv1, pv1, pv1, pv1]
        vit_batch_synthetic = True

    mx.clear_cache()
    vf_single = engine.vision_model(mx.array(pv1), [tgt_grid])
    mx.eval(vf_single)  # guard: allow-eval

    px_cat = mx.array(np.concatenate(same_grid_pvs, axis=0))
    vf_cat = engine.vision_model(px_cat, [tgt_grid] * len(same_grid_pvs))
    mx.eval(vf_cat)  # guard: allow-eval
    nv = b1_prep["vi"].num_visual_tokens
    vf_batched = vf_cat[:nv, :]
    mx.eval(vf_batched)  # guard: allow-eval

    vf1_np = np.asarray(vf_single.astype(mx.float32))  # guard: allow-fp32, allow-sync
    vfb_np = np.asarray(vf_batched.astype(mx.float32))  # guard: allow-fp32, allow-sync
    vf_diff = np.abs(vf1_np - vfb_np)
    vf_cos = float(
        np.sum(vf1_np * vfb_np) / max(1e-12, float(np.linalg.norm(vf1_np) * np.linalg.norm(vfb_np)))
    )

    # First-token prefill logits0 parity across chunk size, GDN state mode, and ViT batching.
    prompt_ids = engine._build_prompt_ids(nv, DEFAULT_OVIS_PROMPT)
    seq_len = len(prompt_ids)
    img_start = prompt_ids.index(engine.image_token_id)
    pos_3d, rope_delta = compute_mrope_positions(
        prompt_ids,
        image_grid_thw=[tgt_grid],
        image_token_id=engine.image_token_id,
        spatial_merge_size=engine.vision_model.spatial_merge_size,
    )
    mrope_sec = tuple(
        int(x)
        for x in engine.raw_config.get("text_config", {}).get("rope_parameters", {}).get("mrope_section", (11, 11, 10))
    )
    cos_a, sin_a = precompute_mrope_trig(
        pos_3d,
        rot_dims=engine.lm.cfg.rot_dims,
        rope_theta=engine.lm.cfg.rope_theta,
        mrope_section=mrope_sec,
        dtype=mx.bfloat16,
    )
    text_emb = engine.lm.embed_tokens(mx.array([prompt_ids], dtype=mx.int32))
    img_end = img_start + nv

    def _prefill_logits0(vf_mx: mx.array, *, chunk_sz: int, gdn_mode: str) -> np.ndarray:
        emb = mx.concatenate(
            [
                text_emb[:, :img_start, :],
                vf_mx[None, :, :].astype(text_emb.dtype),
                text_emb[:, img_end:, :],
            ],
            axis=1,
        )
        kv_mode = resolve_ovis_kv_mode(
            getattr(engine, "kv_i8", "auto"),
            batch_size=1,
            alloc_ctx=seq_len + int(ocr_kwargs["max_tokens"]),
            head_dim=int(getattr(engine.lm.cfg, "head_dim", 256)),
        )
        cache = _make_hybrid_cache(
            engine.lm,
            kv_step=max(256, min(512, seq_len + 64)),
            kv_i8=kv_mode,
            gdn_state_mode=gdn_mode,
            batch_size=1,
        )
        last_h: mx.array | None = None
        for c0 in range(0, seq_len, chunk_sz):
            c1 = min(seq_len, c0 + chunk_sz)
            ch = engine.lm.forward_hidden(
                None,
                cache,
                inputs_embeds=emb[:, c0:c1, :],
                attn_mask="causal",
                rope_trig=(cos_a[:, :, c0:c1, :], sin_a[:, :, c0:c1, :]),
            )
            mx.eval(ch)  # guard: allow-eval
            last_h = ch[:, -1:, :]
        assert last_h is not None
        logits = engine.lm.project_logits(last_h)[0, 0]
        if engine.vocab_remap is None and int(logits.shape[-1]) > len(engine._new_to_old):
            logits = logits[: len(engine._new_to_old)]
        f32 = logits.astype(mx.float32)  # guard: allow-fp32
        mx.eval(f32)  # guard: allow-eval
        del cache
        return np.asarray(f32)  # guard: allow-sync

    prefill_configs = [
        ("p0_chunk1024_fp32_vit1", vf_single, 1024, "fp32"),
        ("p1_chunk512_fp32_vit1", vf_single, 512, "fp32"),
        ("p2_chunk512_i8_vit1", vf_single, 512, "int8_blk32"),
        ("p3_chunk512_i8_vitN", vf_batched, 512, "int8_blk32"),
        ("p4_chunk512_fp32_vitN", vf_batched, 512, "fp32"),
    ]
    ref_l0: np.ndarray | None = None
    prefill_rows: dict[str, Any] = {}
    for name, vf_use, csz, gmode in prefill_configs:
        l0 = _prefill_logits0(vf_use, chunk_sz=csz, gdn_mode=gmode)
        if ref_l0 is None:
            ref_l0 = l0
        top5_idx = np.argsort(l0)[-5:][::-1]
        top5_toks = [int(engine._new_to_old[int(i)]) for i in top5_idx]
        top1_margin = float(l0[top5_idx[0]] - l0[top5_idx[1]])
        prefill_rows[name] = {
            "chunk_size": csz,
            "gdn_state_mode": gmode,
            "vit_batched": vf_use is vf_batched,
            "top1_token_id": top5_toks[0],
            "top1_text": engine.tokenizer.decode([top5_toks[0]], skip_special_tokens=False),
            "top1_margin": round(top1_margin, 5),
            "top5_token_ids": top5_toks,
            "max_abs_diff_vs_p0": round(float(np.max(np.abs(l0 - ref_l0))), 6),
            "mean_abs_diff_vs_p0": round(float(np.mean(np.abs(l0 - ref_l0))), 6),
        }

    mx.clear_cache()
    return {
        "wall_s": round(time.perf_counter() - t0, 3),
        "target_grid_thw": list(tgt_grid),
        "visual_tokens": int(nv),
        "prompt_tokens": int(seq_len),
        "rope_delta": int(rope_delta),
        "preprocess_parity": {
            "b1_grid_thw": list(b1_prep["vi"].grid_thw),
            "b8_grid_thw": list(b8_prep["vi"].grid_thw),
            "b1_deskew": b1_prep["deskew"],
            "b8_deskew": b8_prep["deskew"],
            "b1_faded_scan_normalized": b1_prep["norm"],
            "b8_faded_scan_normalized": b8_prep["norm"],
            "b1_crop_box": b1_prep["crop_box"],
            "b8_crop_box": b8_prep["crop_box"],
            "b1_adaptive_max_pixels": b1_prep["adaptive_max_pixels"],
            "b8_adaptive_max_pixels": b8_prep["adaptive_max_pixels"],
            "proc_img_sha_equal": b1_prep["proc_img_sha"] == b8_prep["proc_img_sha"],
            "pixel_values_sha_equal": b1_prep["pixel_values_sha"] == b8_prep["pixel_values_sha"],
            "pixel_values_max_abs_diff": pv_max_diff,
            "pld_corpus_sha_equal": b1_prep["pld_sha"] == b8_prep["pld_sha"],
        },
        "vit_batch_parity": {
            "batched_frame_count": len(same_grid_pvs),
            "synthetic_clone": vit_batch_synthetic,
            "same_grid_files": same_grid_names,
            "exact_equal": bool(np.array_equal(vf1_np, vfb_np)),
            "max_abs_diff": round(float(np.max(vf_diff)), 6),
            "mean_abs_diff": round(float(np.mean(vf_diff)), 6),
            "cosine_sim": round(vf_cos, 8),
        },
        "prefill_logits0": prefill_rows,
    }


def _run_arm_b1(
    engine: Any,
    target_path: Path,
    *,
    gdn_state_mode: str,
    prefill_chunk_size: int,
    speculative: str,
    ocr_kwargs: dict[str, Any],
) -> tuple[Any, list[int], float, dict[str, Any]]:
    """Run one B=1 `ocr_image` arm capturing exact generated token IDs non-invasively."""
    from fast_qwen3.gdn_kernels import resolve_gdn_state_mode

    orig_gdn = engine.gdn_state_mode
    orig_chunk = engine.prefill_chunk_size
    orig_decode = engine.tokenizer.decode
    captured_ids: list[int] = []

    def _tap_decode(tids: Sequence[int], *args: Any, **kwargs: Any) -> str:
        if kwargs.get("skip_special_tokens") is True and len(tids) >= len(captured_ids):
            captured_ids[:] = [int(x) for x in tids]
        return orig_decode(tids, *args, **kwargs)

    engine.gdn_state_mode = gdn_state_mode
    engine.prefill_chunk_size = int(prefill_chunk_size)
    engine.tokenizer.decode = _tap_decode
    t0 = time.perf_counter()
    try:
        res = engine.ocr_image(
            str(target_path),
            output_format="markdown",
            table_mode=ocr_kwargs["table_mode"],
            auto_orient=ocr_kwargs["auto_orient"],
            crop_margins=ocr_kwargs["crop_margins"],
            adaptive_resolution=ocr_kwargs["adaptive_resolution"],
            deskew=ocr_kwargs["deskew"],
            normalize_faded_scans=ocr_kwargs["normalize_faded_scans"],
            strip_headers_footers=ocr_kwargs["strip_headers_footers"],
            zoom_recover=False,
            speculative=speculative,
            max_tokens=ocr_kwargs["max_tokens"],
            temperature=0.0,
        )
    finally:
        wall_s = time.perf_counter() - t0
        engine.tokenizer.decode = orig_decode
        engine.gdn_state_mode = orig_gdn
        engine.prefill_chunk_size = orig_chunk

    if not captured_ids and res.raw_text:
        captured_ids = engine.tokenizer.encode(res.raw_text, add_special_tokens=False)

    resolved_gdn = resolve_gdn_state_mode(
        gdn_state_mode,
        batch_size=1,
        head_k_dim=int(engine.lm.cfg.linear_key_head_dim),
    )
    meta = {
        "mode": "b1_ocr_image",
        "requested_gdn_state_mode": gdn_state_mode,
        "resolved_gdn_state_mode": resolved_gdn,
        "kv_mode": (res.metadata or {}).get("kv_mode"),
        "pool_b": 1,
        "prefill_chunk_size": int(prefill_chunk_size),
        "speculative": speculative,
        "compact_active": False,
    }
    return res, captured_ids, wall_s, meta


def _run_arm_batch(
    engine: Any,
    batch_paths: Sequence[Path],
    target_slot: int,
    *,
    batch_size: int,
    compact_active: bool,
    gdn_state_mode: str,
    speculative: str,
    ocr_kwargs: dict[str, Any],
    force_single_frame_vit: bool = False,
    override_prefill_chunk_size: int | None = None,
) -> tuple[Any, list[int], float, dict[str, Any]]:
    """Run one batched `ocr_images` arm capturing exact target `generated_ids` and resolved modes."""
    import fast_ocr.ovis_engine as oe
    from fast_qwen3.gdn_kernels import resolve_gdn_state_mode

    orig_gdn = engine.gdn_state_mode
    orig_bmg = oe.batched_multimodal_generate

    captured: dict[str, Any] = {
        "gen_ids": [],
        "mm_stats": {},
        "resolved_kv_mode": None,
        "passed_gdn_state_mode": gdn_state_mode,
        "single_frame_vit_calls": 0,
    }

    def _wrapped_bmg(*args: Any, **kwargs: Any) -> Any:
        if override_prefill_chunk_size is not None:
            kwargs["prefill_chunk_size"] = int(override_prefill_chunk_size)
        if "gdn_state_mode" in kwargs:
            captured["passed_gdn_state_mode"] = str(kwargs["gdn_state_mode"])
        vit_proxy: _SingleFrameVisionProxy | None = None
        if force_single_frame_vit and kwargs.get("vision_model") is not None:
            vit_proxy = _SingleFrameVisionProxy(kwargs["vision_model"])
            kwargs["vision_model"] = vit_proxy
        orig_kv_res = kwargs.get("kv_i8_resolver")
        if callable(orig_kv_res):
            def _tap_kv(b_s: int, ctx: int) -> Any:
                val = orig_kv_res(b_s, ctx)
                captured["resolved_kv_mode"] = str(val)
                return val
            kwargs["kv_i8_resolver"] = _tap_kv
        mm_results, mm_stats = orig_bmg(*args, **kwargs)
        captured["gen_ids"] = [int(x) for x in mm_results[target_slot].generated_ids]
        captured["mm_stats"] = dict(mm_stats)
        if vit_proxy is not None:
            captured["single_frame_vit_calls"] = int(vit_proxy.single_frame_calls)
        return mm_results, mm_stats

    engine.gdn_state_mode = gdn_state_mode
    oe.batched_multimodal_generate = _wrapped_bmg
    t0 = time.perf_counter()
    try:
        res_list = engine.ocr_images(
            [str(p) for p in batch_paths],
            batch_size=int(batch_size),
            compact_active=bool(compact_active),
            output_format="markdown",
            table_mode=ocr_kwargs["table_mode"],
            auto_orient=ocr_kwargs["auto_orient"],
            crop_margins=ocr_kwargs["crop_margins"],
            adaptive_resolution=ocr_kwargs["adaptive_resolution"],
            deskew=ocr_kwargs["deskew"],
            normalize_faded_scans=ocr_kwargs["normalize_faded_scans"],
            strip_headers_footers=ocr_kwargs["strip_headers_footers"],
            zoom_recover=False,
            speculative=speculative,
            max_tokens=ocr_kwargs["max_tokens"],
            temperature=0.0,
        )
    finally:
        wall_s = time.perf_counter() - t0
        oe.batched_multimodal_generate = orig_bmg
        engine.gdn_state_mode = orig_gdn

    res = res_list[target_slot]
    used_fallback = bool((res.metadata or {}).get("vertical_split_b1_fallback", False))
    if used_fallback:
        gen_ids = engine.tokenizer.encode(res.raw_text, add_special_tokens=False) if res.raw_text else []
    else:
        gen_ids = captured["gen_ids"]
        if not gen_ids and res.raw_text:
            gen_ids = engine.tokenizer.encode(res.raw_text, add_special_tokens=False)

    mm_stats = captured["mm_stats"]
    pool_b = int(mm_stats.get("b_slots", batch_size))
    passed_gdn = str(captured["passed_gdn_state_mode"])
    resolved_gdn = resolve_gdn_state_mode(
        passed_gdn,
        batch_size=pool_b,
        head_k_dim=int(engine.lm.cfg.linear_key_head_dim),
    )
    all_pages_summary = [
        {
            "slot": idx_p,
            "file": batch_paths[idx_p].name,
            "raw_tables": len(parse_tables_from_text(r_p.raw_text)),
            "rendered_tables": len(parse_tables_from_text(r_p.text)),
            "split_detected_after": bool(detect_vertical_split_tables(r_p.text)),
            "vertical_split_b1_fallback": bool((r_p.metadata or {}).get("vertical_split_b1_fallback", False)),
            "qa_ok": bool(audit_table_alignment(r_p.text).ok),
        }
        for idx_p, r_p in enumerate(res_list)
    ]
    meta = {
        "mode": "batched_ocr_images",
        "batch_size": int(batch_size),
        "num_pages": len(batch_paths),
        "target_slot": int(target_slot),
        "pool_b": pool_b,
        "requested_gdn_state_mode": gdn_state_mode,
        "passed_gdn_state_mode": passed_gdn,
        "resolved_gdn_state_mode": resolved_gdn,
        "kv_mode": captured["resolved_kv_mode"],
        "prefill_chunk_size": int(override_prefill_chunk_size or min(512, int(engine.prefill_chunk_size))),
        "speculative": speculative,
        "compact_active": bool(compact_active),
        "force_single_frame_vit": bool(force_single_frame_vit),
        "single_frame_vit_calls": int(captured["single_frame_vit_calls"]),
        "wave_stats": mm_stats,
        "all_pages_summary": all_pages_summary,
        "batch_split_count_after": sum(1 for x in all_pages_summary if x["split_detected_after"]),
        "batch_fallback_count": sum(1 for x in all_pages_summary if x["vertical_split_b1_fallback"]),
        "control_fallback_count": sum(
            1 for x in all_pages_summary if x["slot"] != int(target_slot) and x["vertical_split_b1_fallback"]
        ),
    }
    return res, gen_ids, wall_s, meta


def _serialize_arm(
    arm_name: str,
    res: Any,
    gen_ids: Sequence[int],
    wall_s: float,
    arm_meta: dict[str, Any],
    *,
    ref_ids: Sequence[int] | None,
    decode_fn: Callable[[Sequence[int]], str],
    save_texts_dir: Path | None,
) -> dict[str, Any]:
    if save_texts_dir is not None:
        save_texts_dir.mkdir(parents=True, exist_ok=True)
        (save_texts_dir / f"{arm_name}.raw.txt").write_text(res.raw_text, encoding="utf-8")
        (save_texts_dir / f"{arm_name}.md").write_text(res.text, encoding="utf-8")

    md = dict(res.metadata or {})
    tim = res.timings
    diff_vs_arm0 = (
        compare_token_traces(ref_ids, gen_ids, decode_fn=decode_fn)
        if ref_ids is not None
        else {"exact_match": True, "ref_len": len(gen_ids), "cand_len": len(gen_ids), "common_prefix_len": len(gen_ids), "first_divergent_index": None}
    )
    return {
        "arm": arm_name,
        "wall_s": round(float(wall_s), 3),
        "config": arm_meta,
        "finish_reason": res.finish_reason,
        "rotation_applied_cw": int(res.rotation_applied_cw),
        "cropped_box_px": list(res.cropped_box_px) if res.cropped_box_px is not None else None,
        "grid_thw": md.get("grid_thw"),
        "deskew": md.get("deskew"),
        "faded_scan_normalized": md.get("faded_scan_normalized"),
        "adaptive_max_pixels": md.get("adaptive_max_pixels"),
        "table_qa_recovery": md.get("table_qa_recovery"),
        "vertical_split_b1_fallback": bool(md.get("vertical_split_b1_fallback", False)),
        "vertical_split_recovery": md.get("vertical_split_recovery"),
        "loop_recovery": md.get("loop_recovery"),
        "timings": {
            "preprocess_ms": float(tim.preprocess_ms),
            "apple_vision_ms": float(tim.apple_vision_ms),
            "vit_ms": float(tim.vit_ms),
            "prefill_ms": float(tim.prefill_ms),
            "decode_ms": float(tim.decode_ms),
            "postprocess_ms": float(tim.postprocess_ms),
            "total_ms": float(tim.total_ms),
            "decode_tps": float(tim.decode_tps),
            "prompt_tokens": int(tim.prompt_tokens),
            "visual_tokens": int(tim.visual_tokens),
            "generated_tokens": int(tim.generated_tokens),
            "drafted_tokens": int(tim.drafted_tokens),
            "accepted_draft_tokens": int(tim.accepted_draft_tokens),
            "verify_passes": int(tim.verify_passes),
            "peak_memory_gb": float(tim.peak_memory_gb),
        },
        "raw_chars": len(res.raw_text),
        "rendered_chars": len(res.text),
        "gen_token_count": len(gen_ids),
        "raw_tables": summarize_html_tables(res.raw_text),
        "rendered_tables": summarize_html_tables(res.text),
        "token_diff_vs_arm0": diff_vs_arm0,
    }


def _print_arm_line(rec: dict[str, Any]) -> None:
    cfg = rec["config"]
    rt = rec["raw_tables"]
    ft = rec["rendered_tables"]
    td = rec["token_diff_vs_arm0"]
    shapes = [(s["rows"], s["cols"]) for s in rt["table_shapes"]]
    print(
        f"  [{rec['arm']:36s}] wall={rec['wall_s']:6.2f}s gdn={str(cfg.get('resolved_gdn_state_mode')):10s} "
        f"kv={str(cfg.get('kv_mode')):4s} pool_b={cfg.get('pool_b')} "
        f"raw_tbls={rt['table_count']} split={rt['has_vertical_split']} shapes={shapes} "
        f"qa_ok={ft['qa_ok']} sub={ft['subtotals_verified']} "
        f"fb={rec.get('vertical_split_b1_fallback')} ctrl_fb={cfg.get('control_fallback_count', 0)} "
        f"tok={rec['gen_token_count']} diff_idx={td['first_divergent_index']}",
        flush=True,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Bisect B=8 rolling-batch vs B=1 greedy OCR table-split divergence.")
    ap.add_argument("--target-image", type=Path, required=True, help="Target dense landscape ledger PNG.")
    ap.add_argument("--batch-dir", type=Path, default=None, help="Directory of sibling panel PNGs for B=8 wave.")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for rolling-batch arms (default: 8).")
    ap.add_argument("--target-slot", type=int, default=0, help="Slot index of target image in batch (default: 0).")
    ap.add_argument("--model", type=str, default=None, help="Optional model preset or local model path.")
    ap.add_argument("--table-mode", type=str, default="html", choices=("html", "gfm"), help="Table mode (default: html).")
    ap.add_argument("--max-tokens", type=int, default=8192, help="Max generated tokens (default: 8192).")
    ap.add_argument("--deskew", type=str, default="auto", choices=("auto", "on", "off"), help="Deskew mode.")
    ap.add_argument("--no-auto-orient", action="store_true", help="Disable auto_orient (for upright inputs).")
    ap.add_argument("--no-crop-margins", action="store_true", help="Disable crop_margins.")
    ap.add_argument("--no-adaptive-resolution", action="store_true", help="Disable adaptive_resolution.")
    ap.add_argument("--no-normalize-faded-scans", action="store_true", help="Disable normalize_faded_scans.")
    ap.add_argument("--no-strip-headers-footers", action="store_true", help="Disable strip_headers_footers.")
    ap.add_argument("--no-latin-only", action="store_true", help="Disable latin_only vocab subset.")
    ap.add_argument("--skip-stage0", action="store_true", help="Skip Stage-0 tensor/logits0 parity probe.")
    ap.add_argument("--verify-fix", action="store_true", help="Run targeted 4-arm fix verification (Part A + Part B + controls).")
    ap.add_argument("--run-arm7", action="store_true", help="Force Arm 7 (single-frame ViT + chunk=1024) even if Arm 4 matches.")
    ap.add_argument("--out-json", type=Path, default=None, help="Path to write JSON bisection receipt.")
    ap.add_argument("--save-texts-dir", type=Path, default=None, help="Optional dir to save per-arm raw/rendered text.")
    ap.add_argument("--dry-run", action="store_true", help="Validate CLI args and batch selection without importing MLX.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    batch_paths = select_batch_images(
        args.target_image,
        args.batch_dir,
        batch_size=args.batch_size,
        target_slot=args.target_slot,
    )
    ocr_kwargs: dict[str, Any] = {
        "table_mode": args.table_mode,
        "max_tokens": int(args.max_tokens),
        "deskew": args.deskew,
        "auto_orient": not args.no_auto_orient,
        "crop_margins": not args.no_crop_margins,
        "adaptive_resolution": not args.no_adaptive_resolution,
        "normalize_faded_scans": not args.no_normalize_faded_scans,
        "strip_headers_footers": not args.no_strip_headers_footers,
        "latin_only": not args.no_latin_only,
    }

    if args.dry_run:
        payload = {
            "dry_run": True,
            "target_image": args.target_image.name,
            "target_slot": int(args.target_slot),
            "batch_size": int(args.batch_size),
            "batch_files": [p.name for p in batch_paths],
            "ocr_kwargs": ocr_kwargs,
            "planned_arms": [
                "arm0_b1_baseline",
                "arm1_b8_default",
                "arm2_b8_gdn_fp32",
                "arm3_b1_gdn_int8_chunk512",
                "arm4_b8_gdn_fp32_no_pld",
                "arm5_b8_gdn_fp32_no_pld_no_compact",
                "arm6_b8_default_no_pld",
                "arm7_b8_gdn_fp32_single_vit_chunk1024",
            ],
        }
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    import fast_ocr
    import fast_qwen3
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_shared.hw_check import probe_host_hardware

    t_all0 = time.perf_counter()
    hw = probe_host_hardware()
    print(
        f"[bisect] host={hw.get('chip', 'unknown')} ram_gb={hw.get('mem_gb')} "
        f"fast_ocr={fast_ocr.__file__} fast_qwen3={fast_qwen3.__file__}",
        flush=True,
    )
    print(f"[bisect] batch({len(batch_paths)}, target_slot={args.target_slot}): {[p.name for p in batch_paths]}", flush=True)

    engine = FastOvisOCREngine(
        model_path=args.model,
        output_format="markdown",
        table_mode=ocr_kwargs["table_mode"],
        crop_margins=ocr_kwargs["crop_margins"],
        auto_orient=ocr_kwargs["auto_orient"],
        adaptive_resolution=ocr_kwargs["adaptive_resolution"],
        deskew=ocr_kwargs["deskew"],
        normalize_faded_scans=ocr_kwargs["normalize_faded_scans"],
        strip_headers_footers=ocr_kwargs["strip_headers_footers"],
        latin_only=ocr_kwargs["latin_only"],
        zoom_recover=False,
        max_tokens=ocr_kwargs["max_tokens"],
        warmup=True,
    )

    decode_fn = lambda tids: engine.tokenizer.decode(tids, skip_special_tokens=False)
    receipt: dict[str, Any] = {
        "host": {
            "chip": hw.get("chip"),
            "mem_gb": hw.get("mem_gb"),
            "model_name": engine.model_dir.name,
            "vocab_size": int(engine.lm.vocab_n),
        },
        "target_image": batch_paths[args.target_slot].name,
        "target_slot": int(args.target_slot),
        "batch_size": int(args.batch_size),
        "batch_files": [p.name for p in batch_paths],
        "ocr_kwargs": ocr_kwargs,
        "stage0": None,
        "arms": {},
    }

    try:
        if not args.skip_stage0:
            print("\n=== Stage 0: Preprocess, Batched ViT, and Prefill Logits0 Parity ===", flush=True)
            s0 = _run_stage0_prefill_parity(engine, batch_paths, args.target_slot, ocr_kwargs=ocr_kwargs)
            receipt["stage0"] = s0
            print(f"  [stage0] preprocess={s0['preprocess_parity']}", flush=True)
            print(f"  [stage0] vit_batch={s0['vit_batch_parity']}", flush=True)
            for pname, pinfo in s0["prefill_logits0"].items():
                print(
                    f"  [stage0] {pname:24s} top1={pinfo['top1_token_id']} ({pinfo['top1_text']!r}) "
                    f"margin={pinfo['top1_margin']:.4f} max_diff={pinfo['max_abs_diff_vs_p0']:.6f}",
                    flush=True,
                )

        print("\n=== Stage 1: End-to-End B=1 vs B=8 Token-Trace Bisection ===", flush=True)
        # Arm 0: B=1 greedy baseline
        r0, ids0, w0, m0 = _run_arm_b1(
            engine,
            batch_paths[args.target_slot],
            gdn_state_mode="auto",
            prefill_chunk_size=1024,
            speculative="auto",
            ocr_kwargs=ocr_kwargs,
        )
        rec0 = _serialize_arm("arm0_b1_baseline", r0, ids0, w0, m0, ref_ids=None, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
        receipt["arms"]["arm0_b1_baseline"] = rec0
        _print_arm_line(rec0)

        # Arm 1: B=8 default rolling batch
        r1, ids1, w1, m1 = _run_arm_batch(
            engine,
            batch_paths,
            args.target_slot,
            batch_size=args.batch_size,
            compact_active=True,
            gdn_state_mode="auto",
            speculative="auto",
            ocr_kwargs=ocr_kwargs,
        )
        rec1 = _serialize_arm("arm1_b8_default", r1, ids1, w1, m1, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
        receipt["arms"]["arm1_b8_default"] = rec1
        _print_arm_line(rec1)

        if args.verify_fix:
            # Verify Part A on the exact stress arm (auto GDN + no_pld)
            r6, ids6, w6, m6 = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=True,
                gdn_state_mode="auto",
                speculative="off",
                ocr_kwargs=ocr_kwargs,
            )
            rec6 = _serialize_arm("arm6_b8_default_no_pld", r6, ids6, w6, m6, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm6_b8_default_no_pld"] = rec6
            _print_arm_line(rec6)

            # Verify Part B live: force int8_blk32 + no_pld and confirm automatic B=1 fallback recovers split with 0 control FPs
            rfb, idsfb, wfb, mfb = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=True,
                gdn_state_mode="int8_blk32",
                speculative="off",
                ocr_kwargs=ocr_kwargs,
            )
            recfb = _serialize_arm(
                "arm_forced_i8_no_pld_fallback",
                rfb,
                idsfb,
                wfb,
                mfb,
                ref_ids=ids0,
                decode_fn=decode_fn,
                save_texts_dir=args.save_texts_dir,
            )
            receipt["arms"]["arm_forced_i8_no_pld_fallback"] = recfb
            _print_arm_line(recfb)
        else:
            # Arm 2: B=8 with gdn_state_mode="fp32"
            r2, ids2, w2, m2 = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=True,
                gdn_state_mode="fp32",
                speculative="auto",
                ocr_kwargs=ocr_kwargs,
            )
            rec2 = _serialize_arm("arm2_b8_gdn_fp32", r2, ids2, w2, m2, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm2_b8_gdn_fp32"] = rec2
            _print_arm_line(rec2)

            # Arm 3: B=1 with gdn_state_mode="int8_blk32" and prefill_chunk_size=512
            r3, ids3, w3, m3 = _run_arm_b1(
                engine,
                batch_paths[args.target_slot],
                gdn_state_mode="int8_blk32",
                prefill_chunk_size=512,
                speculative="auto",
                ocr_kwargs=ocr_kwargs,
            )
            rec3 = _serialize_arm("arm3_b1_gdn_int8_chunk512", r3, ids3, w3, m3, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm3_b1_gdn_int8_chunk512"] = rec3
            _print_arm_line(rec3)

            # Arm 4: B=8 with gdn_state_mode="fp32" and speculative="off"
            r4, ids4, w4, m4 = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=True,
                gdn_state_mode="fp32",
                speculative="off",
                ocr_kwargs=ocr_kwargs,
            )
            rec4 = _serialize_arm("arm4_b8_gdn_fp32_no_pld", r4, ids4, w4, m4, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm4_b8_gdn_fp32_no_pld"] = rec4
            _print_arm_line(rec4)

            # Arm 5: B=8 with gdn_state_mode="fp32", speculative="off", compact_active=False
            r5, ids5, w5, m5 = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=False,
                gdn_state_mode="fp32",
                speculative="off",
                ocr_kwargs=ocr_kwargs,
            )
            rec5 = _serialize_arm("arm5_b8_gdn_fp32_no_pld_no_compact", r5, ids5, w5, m5, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm5_b8_gdn_fp32_no_pld_no_compact"] = rec5
            _print_arm_line(rec5)

            # Arm 6: B=8 default (int8_blk32) with speculative="off"
            r6, ids6, w6, m6 = _run_arm_batch(
                engine,
                batch_paths,
                args.target_slot,
                batch_size=args.batch_size,
                compact_active=True,
                gdn_state_mode="auto",
                speculative="off",
                ocr_kwargs=ocr_kwargs,
            )
            rec6 = _serialize_arm("arm6_b8_default_no_pld", r6, ids6, w6, m6, ref_ids=ids0, decode_fn=decode_fn, save_texts_dir=args.save_texts_dir)
            receipt["arms"]["arm6_b8_default_no_pld"] = rec6
            _print_arm_line(rec6)

            # Arm 7 (conditional): isolate single-frame ViT + chunk=1024 under fp32 rolling batch
            need_arm7 = bool(
                args.run_arm7
                or not rec4["token_diff_vs_arm0"]["exact_match"]
                or rec4["raw_tables"]["has_vertical_split"]
            )
            if need_arm7:
                r7, ids7, w7, m7 = _run_arm_batch(
                    engine,
                    batch_paths,
                    args.target_slot,
                    batch_size=args.batch_size,
                    compact_active=False,
                    gdn_state_mode="fp32",
                    speculative="off",
                    ocr_kwargs=ocr_kwargs,
                    force_single_frame_vit=True,
                    override_prefill_chunk_size=1024,
                )
                rec7 = _serialize_arm(
                    "arm7_b8_gdn_fp32_single_vit_chunk1024",
                    r7,
                    ids7,
                    w7,
                    m7,
                    ref_ids=ids0,
                    decode_fn=decode_fn,
                    save_texts_dir=args.save_texts_dir,
                )
                receipt["arms"]["arm7_b8_gdn_fp32_single_vit_chunk1024"] = rec7
                _print_arm_line(rec7)
    finally:
        engine.close()

    receipt["total_wall_s"] = round(time.perf_counter() - t_all0, 3)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"\n[bisect] wrote receipt -> {args.out_json} (total={receipt['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
