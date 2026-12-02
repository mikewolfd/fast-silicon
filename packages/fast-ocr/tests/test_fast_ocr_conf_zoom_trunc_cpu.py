"""CPU unit tests for OCR-8 confidence-gated numeric zoom recovery and non-loop truncation continuation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

from fast_ocr.numeric_recovery import should_trigger_confidence_zoom
from fast_ocr.ovis_engine import FastOvisOCREngine
from fast_ocr.types import (
    LogprobConfidence,
    OCRBox,
    OCRLine,
    OCRResult,
    OCRTimings,
    coerce_zoom_recover_setting,
    normalize_zoom_recover_mode,
    summarize_logprob_confidence,
)
from fast_qwen3.multimodal_batch import BatchedMMItemResult


def _write_tiny_tokenizer(tok_dir: Path) -> Path:
    from tokenizers import AddedToken, Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|image_pad|>": 5,
    }
    for tok_s in ("Hello", "Ġworld", "|", "ĠItem", "ĠAmount", "1250", "780", "Ġtext"):
        if tok_s not in vocab:
            vocab[tok_s] = len(vocab)
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<think>", special=True),
            AddedToken("</think>", special=True),
            AddedToken("<|image_pad|>", special=True),
        ]
    )
    tok.save(str(tok_dir / "tokenizer.json"))
    return tok_dir


def _sample_vision_table() -> OCRResult:
    return OCRResult(
        text="Office Supplies Paid $1,250.00\nCloud Compute Paid $3,400.50\nTravel Expense Pending $780.25",
        raw_text="Office Supplies Paid $1,250.00\nCloud Compute Paid $3,400.50\nTravel Expense Pending $780.25",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Office Supplies Paid $1,250.00", 0.98, OCRBox(0.08, 0.20, 0.88, 0.24)),
            OCRLine("Cloud Compute Paid $3,400.50", 0.98, OCRBox(0.08, 0.26, 0.88, 0.30)),
            OCRLine("Travel Expense Pending $780.25", 0.97, OCRBox(0.08, 0.32, 0.88, 0.36)),
        ),
    )


def _make_stub_ovis(tmp_path: Path) -> tuple[FastOvisOCREngine, Any]:
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = _write_tiny_tokenizer(tmp_path / "tok")
    ftok = FastQwen3Tokenizer(tok_dir)
    img_tok = int(ftok.backend_tokenizer.token_to_id("<|image_pad|>"))

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.model_dir = tok_dir
    eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [1, 1, 1]}}}
    eng.output_format = "markdown"
    eng.table_mode = "gfm"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.crop_pad_px = 0
    eng.auto_orient = False
    eng.adaptive_resolution = False
    eng.deskew = "off"
    eng.speculative = "off"
    eng.draft_k = 4
    eng.prefill_chunk_size = 512
    eng.max_tokens = 2048
    eng.loop_breaker = False
    eng.auto_loop_recover = True
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.kv_i8 = "bf16"
    eng.gdn_state_mode = "fp32"
    eng.drop_white_patches = False
    eng.collect_logprob_confidence = "auto"
    eng._confidence_worker = None
    eng.vocab_remap = None
    eng.image_token_id = img_tok
    eng.tokenizer = ftok
    eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    eng._new_to_old_mx = None
    eng._old_to_new = None
    eng._vision_prepass = None
    eng.vision_model = object()  # type: ignore[assignment]
    eng.lm = type("LM", (), {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256})()})()  # type: ignore[assignment]
    return eng, ftok


def test_zoom_recover_auto_mode_and_confidence_gate_thresholds_cpu() -> None:
    """Verify `auto`/`confidence` ZoomRecoverMode normalization and `should_trigger_confidence_zoom` boundaries."""
    assert normalize_zoom_recover_mode("auto") == "auto"
    assert normalize_zoom_recover_mode("confidence") == "auto"
    assert normalize_zoom_recover_mode("CONFIDENCE") == "auto"
    assert coerce_zoom_recover_setting("auto") == "auto"
    assert coerce_zoom_recover_setting("confidence") == "auto"

    # Absent or empty telemetry fails closed
    ok_none, info_none = should_trigger_confidence_zoom(None)
    assert ok_none is False and info_none["reason"] == "no_confidence_telemetry"
    ok_empty, info_empty = should_trigger_confidence_zoom(summarize_logprob_confidence([]))
    assert ok_empty is False and info_empty["reason"] == "empty_confidence_telemetry"

    # Clean high-confidence page (p05 ~ -0.00055, strong margin) skips immediately
    clean_conf = LogprobConfidence(
        n_tokens=300,
        mean_logprob=-0.002,
        mean_prob=0.998,
        min_window_logprob=-0.015,
        p05_logprob=-0.00055,
        low_conf_frac=0.0,
        mean_margin=11.5,
        min_window_margin=6.2,
        low_margin_frac=0.0,
    )
    ok_clean, info_clean = should_trigger_confidence_zoom(clean_conf)
    assert ok_clean is False and info_clean["reason"] == "high_confidence_skip" and info_clean["reasons"] == []

    # Degraded financial scan (p05 = -0.382) triggers via p05_logprob (also accepts dict form)
    degraded_conf = LogprobConfidence(
        n_tokens=300,
        mean_logprob=-0.09,
        mean_prob=0.92,
        min_window_logprob=-0.12,
        p05_logprob=-0.382,
        low_conf_frac=0.04,
        mean_margin=6.0,
        min_window_margin=3.5,
        low_margin_frac=0.02,
    )
    ok_deg, info_deg = should_trigger_confidence_zoom(degraded_conf.to_dict())
    assert ok_deg is True and "p05_logprob" in info_deg["reasons"]

    # Localized low min_window_logprob triggers even if global p05 is clean
    win_lp_conf = LogprobConfidence(
        n_tokens=400,
        mean_logprob=-0.02,
        mean_prob=0.98,
        min_window_logprob=-0.28,
        p05_logprob=-0.05,
        low_conf_frac=0.02,
        mean_margin=9.0,
        min_window_margin=3.2,
        low_margin_frac=0.01,
    )
    ok_wlp, info_wlp = should_trigger_confidence_zoom(win_lp_conf)
    assert ok_wlp is True and info_wlp["reasons"] == ["min_window_logprob"]

    # Localized tight top-2 logit margin triggers even when logprobs look moderate
    win_mar_conf = LogprobConfidence(
        n_tokens=400,
        mean_logprob=-0.03,
        mean_prob=0.97,
        min_window_logprob=-0.10,
        p05_logprob=-0.04,
        low_conf_frac=0.0,
        mean_margin=8.0,
        min_window_margin=1.4,
        low_margin_frac=0.03,
    )
    ok_wmar, info_wmar = should_trigger_confidence_zoom(win_mar_conf)
    assert ok_wmar is True and info_wmar["reasons"] == ["min_window_margin"]


def test_confidence_gated_zoom_skips_clean_and_guards_table_overlap_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guardrail 8-A: `zoom_recover='auto'` skips clean pages before missing-number scan and enforces OCR-13 guard."""
    import fast_ocr.ovis_engine as oe

    img = Image.new("RGB", (800, 1000), "white")
    vis = _sample_vision_table()
    base_gfm = (
        "| Item | Status | Amount |\n"
        "| --- | --- | ---: |\n"
        "| Office Supplies | Paid | $1,250.00 |\n"
        "| Cloud Compute | Paid | $3,400.50 |"
    )

    eng = object.__new__(FastOvisOCREngine)
    crop_calls: list[dict[str, Any]] = []
    crop_reply = {"text": "Travel Expense Pending $780.25"}

    def _fake_ocr_image(source: Any, **kw: Any) -> OCRResult:
        crop_calls.append({"size": source.size, **kw})
        return OCRResult(
            text=crop_reply["text"],
            raw_text=crop_reply["text"],
            backend_used="ovis:stub",
            timings=OCRTimings(total_ms=3.0, decode_ms=1.5, generated_tokens=8),
        )

    eng.ocr_image = _fake_ocr_image  # type: ignore[method-assign]

    missing_scan_calls = 0
    orig_find_missing = oe.find_filtered_missing_numbers

    def _spy_find_missing(v_txt: str, c_txt: str) -> list[str]:
        nonlocal missing_scan_calls
        missing_scan_calls += 1
        return orig_find_missing(v_txt, c_txt)

    monkeypatch.setattr(oe, "find_filtered_missing_numbers", _spy_find_missing)

    clean_conf = summarize_logprob_confidence([-0.001] * 32, margins=[10.0] * 32)
    low_conf = summarize_logprob_confidence([-0.001] * 24 + [-0.45] * 8, margins=[10.0] * 24 + [0.8] * 8)

    # 1. Clean page: short-circuits BEFORE find_filtered_missing_numbers (0 scans, 0 crop calls, None meta)
    out_md, out_raw, z_res, meta = eng._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_gfm,
        raw_text=base_gfm,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=clean_conf,
    )
    assert missing_scan_calls == 0
    assert len(crop_calls) == 0
    assert z_res is None and meta is None and out_md == base_gfm and out_raw == base_gfm

    # 2. Low-confidence page with genuine non-overlapping missing line -> appends cleanly (Guardrail 8-A!)
    out_md2, _, z_res2, meta2 = eng._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_gfm,
        raw_text=base_gfm,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
    )
    assert missing_scan_calls == 1
    assert len(crop_calls) == 1
    assert z_res2 is not None and meta2 is not None
    assert meta2["triggered"] is True and meta2["mode"] == "auto" and meta2["appended"] is True
    assert meta2["confidence_gate"]["triggered"] is True
    assert "780.25" in out_md2

    # 3. Low-confidence page where crop returns duplicate table -> OCR-13 blocks append, exposes in metadata
    crop_calls.clear()
    crop_reply["text"] = "| Item | Amount |\n| --- | ---: |\n| Travel Expense | $780.25 |"
    out_md3, out_raw3, z_res3, meta3 = eng._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_gfm,
        raw_text=base_gfm,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="auto",
        conf_summary=low_conf,
    )
    assert len(crop_calls) == 1
    assert z_res3 is not None and meta3 is not None
    assert meta3["appended"] is False and meta3["skipped_append_reason"] == "duplicate_table"
    assert meta3["confidence_gate"]["triggered"] is True
    assert meta3["recovered_numbers"] == ["780.25"]
    assert out_md3 == base_gfm and out_raw3 == base_gfm


def test_ocr_images_batched_confidence_zoom_and_non_loop_truncation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ocr_images` gates `zoom_recover='auto'` using OCR-5 rolling telemetry and runs `continue_on_truncation` only on non-looping truncations."""
    import fast_ocr.ovis_engine as oe

    eng, ftok = _make_stub_ovis(tmp_path)
    vis = _sample_vision_table()

    base_md = (
        "| Item | Status | Amount |\n"
        "| --- | --- | ---: |\n"
        "| Office Supplies | Paid | $1,250.00 |\n"
        "| Cloud Compute | Paid | $3,400.50 |"
    )
    base_ids = ftok.encode(base_md, add_special_tokens=False)
    # 300 distinct non-repeating tokens for genuine truncation (tail_rep4 < 0.15)
    non_loop_trunc_ids = [
        (6 + (k * 7 + (k // 17) * 3) % (ftok.vocab_size - 7))
        for k in range(1024)
    ]
    # Looping tail at cap (tail_rep4 >= 0.9)
    loop_at_cap_ids = [10, 11, 12, 13] * 256

    clean_tel = [{"logprob": -0.001, "prob": 0.999, "margin": 11.0}] * len(base_ids)
    low_tel = [{"logprob": -0.45, "prob": 0.6376, "margin": 0.7}] * len(base_ids)

    def _fake_mm(**_kw: Any):
        return [
            # 0: High-confidence page missing $780.25 -> zoom_recover="auto" MUST skip (0 zoom calls)
            BatchedMMItemResult(
                generated_ids=list(base_ids),
                prompt_tokens=32,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=2.0,
                image_grids=[(1, 4, 4)],
                telemetry=clean_tel,
                finish_reason="stop",
            ),
            # 1: Low-confidence page missing $780.25 -> zoom_recover="auto" MUST trigger cleanly
            BatchedMMItemResult(
                generated_ids=list(base_ids),
                prompt_tokens=32,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=2.0,
                image_grids=[(1, 4, 4)],
                telemetry=low_tel,
                finish_reason="stop",
            ),
            # 2: Genuine non-looping truncation -> continue_on_truncation MUST fire
            BatchedMMItemResult(
                generated_ids=non_loop_trunc_ids,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=True,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=5.0,
                image_grids=[(1, 4, 4)],
                telemetry=[{"logprob": -0.002, "prob": 0.998, "margin": 10.0}] * len(non_loop_trunc_ids),
                finish_reason="length",
            ),
            # 3: OCR-4 evicted loop -> continue_on_truncation MUST NOT fire
            BatchedMMItemResult(
                generated_ids=[10] * 64,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 4, 4)],
                telemetry=[{"logprob": -0.001, "prob": 0.999, "margin": 10.0}] * 64,
                evicted_loop=(1, 64),
                finish_reason="loop",
            ),
            # 4: High-rep4 looping page reaching cap (auto_loop_recover=False) -> continue_on_truncation MUST NOT fire
            BatchedMMItemResult(
                generated_ids=loop_at_cap_ids,
                prompt_tokens=32,
                hit_eos=False,
                hit_max_tokens=True,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=5.0,
                image_grids=[(1, 4, 4)],
                telemetry=[{"logprob": -0.001, "prob": 0.999, "margin": 10.0}] * len(loop_at_cap_ids),
                finish_reason="length",
            ),
        ], {"rolling": True, "waves": 1}

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_mm)

    zoom_crop_calls: list[int] = []
    cont_calls: list[int] = []

    def _spy_ocr_image(source: Any, **kw: Any) -> OCRResult:
        if kw.get("_continuation_depth", 0) == 1:
            cont_calls.append(int(kw["page_index"]))
            return OCRResult(
                text="Final continued paragraph.",
                raw_text="Final continued paragraph.",
                backend_used="ovis:stub",
                finish_reason="stop",
                timings=OCRTimings(decode_ms=2.0, total_ms=3.0, generated_tokens=6),
            )
        zoom_crop_calls.append(int(kw["page_index"]))
        return OCRResult(
            text="Travel Expense Pending $780.25",
            raw_text="Travel Expense Pending $780.25",
            backend_used="ovis:stub",
            finish_reason="stop",
            timings=OCRTimings(decode_ms=1.5, total_ms=2.5, generated_tokens=8),
        )

    monkeypatch.setattr(eng, "ocr_image", _spy_ocr_image)

    imgs = [Image.new("RGB", (800, 1000), "white") for _ in range(5)]
    outs = eng.ocr_images(
        imgs,
        pre_analyses=[vis, vis, vis, vis, vis],
        batch_size=5,
        max_tokens=1024,
        zoom_recover="auto",
        continue_on_truncation=True,
        auto_loop_recover=False,
    )

    # Item 0 (clean) skipped zoom; Item 1 (low-conf) triggered zoom cleanly
    assert zoom_crop_calls == [1]
    assert "zoom_recovery" not in outs[0].metadata
    assert "logprob_confidence" in outs[0].metadata
    assert outs[1].metadata["zoom_recovery"]["triggered"] is True
    assert outs[1].metadata["zoom_recovery"]["mode"] == "auto"
    assert outs[1].metadata["zoom_recovery"]["appended"] is True
    assert outs[1].metadata["zoom_recovery"]["confidence_gate"]["triggered"] is True
    assert "780.25" in outs[1].text

    # Item 2 (non-looping truncation) continued cleanly; Items 3 (OCR-4 evicted) & 4 (loop at cap) did NOT continue
    assert cont_calls == [2]
    assert outs[2].metadata["truncation_continuation"]["applied"] is True
    assert outs[2].finish_reason == "stop"
    assert "Final continued paragraph." in outs[2].text
    assert "truncation_continuation" not in outs[3].metadata and outs[3].finish_reason == "loop"
    assert "truncation_continuation" not in outs[4].metadata and outs[4].finish_reason == "length"
