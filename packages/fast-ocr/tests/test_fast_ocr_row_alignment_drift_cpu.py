"""CPU unit tests for fs-oexw row-alignment drift detection and engine metadata flags."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

from fast_ocr import (
    OCRBox,
    OCRLine,
    OCRResult,
    PageAnalysis,
    audit_table_alignment,
    detect_row_alignment_drift,
)
from fast_ocr.preprocess import rotate_box_normalized


def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
    return [
        OCRLine(text=txt, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98)
        for x0, x1, txt in cells
    ]


def _unruled_wrapped_vision_lines() -> list[OCRLine]:
    lines: list[OCRLine] = []
    lines += _mk_band(0.20, [(0.05, 0.11, "01-14"), (0.14, 0.24, "VCH000101"), (0.28, 0.42, "SMITH JANE"), (0.46, 0.64, "TRAVEL AIRFARE"), (0.86, 0.94, "100.00")])
    lines += _mk_band(0.23, [(0.46, 0.68, "BOSTON TO AUSTIN RT")])
    lines += _mk_band(0.26, [(0.05, 0.11, "01-18"), (0.14, 0.24, "VCH000102"), (0.28, 0.42, "DOE JOHN"), (0.46, 0.64, "LODGING HOTEL"), (0.86, 0.94, "250.00")])
    lines += _mk_band(0.29, [(0.46, 0.68, "AUSTIN TX TWO NIGHTS")])
    lines += _mk_band(0.32, [(0.05, 0.11, "01-22"), (0.14, 0.24, "VCH000103"), (0.28, 0.42, "LEE ALEX"), (0.46, 0.64, "LOCAL TRANSIT"), (0.86, 0.94, "75.00")])
    lines += _mk_band(0.35, [(0.05, 0.11, "01-25"), (0.14, 0.24, "VCH000104"), (0.28, 0.42, "KIM PAT"), (0.46, 0.64, "OFFICE SUPPLIES"), (0.86, 0.94, "90.00")])
    return lines


def test_clean_wrapped_html_gfm_rotated_stacked_and_nonfinancial_pass() -> None:
    vis_lines = _unruled_wrapped_vision_lines()
    clean_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE<br>BOSTON TO AUSTIN RT</td><td>100.00</td></tr>"
        "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>LODGING HOTEL<br>AUSTIN TX TWO NIGHTS</td><td>250.00</td></tr>"
        "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )
    clean_gfm = (
        "| DATE | VOUCHER | PAYEE | DESCRIPTION | AMOUNT |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 01-14 | VCH000101 | SMITH JANE | TRAVEL AIRFARE<br>BOSTON TO AUSTIN RT | 100.00 |\n"
        "| 01-18 | VCH000102 | DOE JOHN | LODGING HOTEL<br>AUSTIN TX TWO NIGHTS | 250.00 |\n"
        "| 01-22 | VCH000103 | LEE ALEX | LOCAL TRANSIT | 75.00 |\n"
        "| 01-25 | VCH000104 | KIM PAT | OFFICE SUPPLIES | 90.00 |\n"
    )

    assert detect_row_alignment_drift(clean_html, vis_lines) == []
    assert detect_row_alignment_drift(clean_gfm, vis_lines) == []
    assert audit_table_alignment(clean_html, vision_lines=vis_lines).ok is True
    assert audit_table_alignment(clean_gfm, vision_lines=vis_lines).ok is True

    # Rotated 90 deg CW Vision coordinates recover identically via line_rotation_cw=90.
    rotated_vis = [
        OCRLine(
            text=ln.text,
            box=OCRBox(*rotate_box_normalized((ln.box.x0, ln.box.y0, ln.box.x1, ln.box.y1), 270)),
            confidence=ln.confidence,
        )
        for ln in vis_lines
    ]
    assert detect_row_alignment_drift(clean_html, rotated_vis, line_rotation_cw=90) == []

    # Stacked multiline amounts matching multiple Vision lines remain valid.
    stacked_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE<br>LODGING</td><td>100.00<br>250.00</td></tr>"
        "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )
    stacked_vis = [
        ln for ln in vis_lines if ln.text not in ("01-18", "VCH000102", "DOE JOHN", "AUSTIN TX TWO NIGHTS")
    ]
    assert detect_row_alignment_drift(stacked_html, stacked_vis) == []

    # Non-financial table with dates/years/codes produces zero drift issues.
    non_fin = (
        "| YEAR | CODE | LOCATION | NOTES |\n"
        "| --- | --- | --- | --- |\n"
        "| 2024 | R001 | NORTH WING | ANNUAL SURVEY |\n"
        "| 2025 | R002 | SOUTH WING | FOLLOW UP CHECK |\n"
    )
    assert audit_table_alignment(non_fin, vision_lines=vis_lines).ok is True


@pytest.mark.parametrize("mode", ["html", "gfm"])
def test_catches_continuation_subline_shifted_onto_next_key_amount(mode: str) -> None:
    vis_lines = _unruled_wrapped_vision_lines()
    # Row 2 attaches Row 1's unpriced continuation ("BOSTON TO AUSTIN RT") onto DOE JOHN / VCH000102 / 250.00.
    if mode == "html":
        drifted = (
            "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
            "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
            "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>BOSTON TO AUSTIN RT<br>LODGING HOTEL</td><td>250.00</td></tr>"
            "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
            "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
            "</tbody></table>"
        )
    else:
        drifted = (
            "| DATE | VOUCHER | PAYEE | DESCRIPTION | AMOUNT |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 01-14 | VCH000101 | SMITH JANE | TRAVEL AIRFARE | 100.00 |\n"
            "| 01-18 | VCH000102 | DOE JOHN | BOSTON TO AUSTIN RT<br>LODGING HOTEL | 250.00 |\n"
            "| 01-22 | VCH000103 | LEE ALEX | LOCAL TRANSIT | 75.00 |\n"
            "| 01-25 | VCH000104 | KIM PAT | OFFICE SUPPLIES | 90.00 |\n"
        )

    assert audit_table_alignment(drifted).ok is True  # Pure formatting QA misses mid-table sync drift.
    issues = detect_row_alignment_drift(drifted, vis_lines)
    assert len(issues) == 1
    assert issues[0].kind == "row_alignment_drift"
    assert issues[0].row_index == 2
    rep = audit_table_alignment(drifted, vision_lines=vis_lines)
    assert rep.ok is False and any(i.kind == "row_alignment_drift" for i in rep.issues)


@pytest.mark.parametrize("mode", ["html", "gfm"])
def test_catches_shifted_amounts_across_matched_rows(mode: str) -> None:
    vis_lines = _unruled_wrapped_vision_lines()
    # All column counts and formats remain valid, but amounts shifted up by one row.
    if mode == "html":
        drifted = (
            "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
            "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>250.00</td></tr>"
            "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>LODGING HOTEL</td><td>75.00</td></tr>"
            "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>90.00</td></tr>"
            "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
            "</tbody></table>"
        )
    else:
        drifted = (
            "| DATE | VOUCHER | PAYEE | DESCRIPTION | AMOUNT |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 01-14 | VCH000101 | SMITH JANE | TRAVEL AIRFARE | 250.00 |\n"
            "| 01-18 | VCH000102 | DOE JOHN | LODGING HOTEL | 75.00 |\n"
            "| 01-22 | VCH000103 | LEE ALEX | LOCAL TRANSIT | 90.00 |\n"
            "| 01-25 | VCH000104 | KIM PAT | OFFICE SUPPLIES | 90.00 |\n"
        )

    assert audit_table_alignment(drifted).ok is True
    issues = detect_row_alignment_drift(drifted, vis_lines)
    assert len(issues) >= 3
    assert all(iss.kind == "row_alignment_drift" for iss in issues)
    assert any(iss.expected == 100.00 and iss.actual == 250.00 for iss in issues)


def test_catches_dropped_amount_merged_categories_and_merged_voucher_pure_text() -> None:
    # 1. Pure-text without Vision: two distinct voucher IDs merged into a cell with 1 amount.
    merged_vouchers_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-18</td><td>VCH000102<br>VCH000103</td><td>LODGING HOTEL<br>LOCAL TRANSIT</td><td>250.00</td></tr>"
        "<tr><td>01-25</td><td>VCH000104</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )
    pure_issues = detect_row_alignment_drift(merged_vouchers_html, vision_lines=None)
    assert len(pure_issues) == 1
    assert pure_issues[0].kind == "row_alignment_drift"
    assert pure_issues[0].row_index == 2

    # 2. Category table without voucher IDs: Vision shows 4 amounts across [min_band..max_band],
    #    while rendered HTML merged two expense categories into one row and dropped 75.00.
    cat_vis: list[OCRLine] = []
    cat_vis += _mk_band(0.20, [(0.08, 0.40, "TRAVEL AIRFARE"), (0.84, 0.92, "100.00")])
    cat_vis += _mk_band(0.25, [(0.08, 0.40, "LODGING HOTEL"), (0.84, 0.92, "250.00")])
    cat_vis += _mk_band(0.30, [(0.08, 0.40, "LOCAL TRANSIT"), (0.84, 0.92, "75.00")])
    cat_vis += _mk_band(0.35, [(0.08, 0.40, "OFFICE SUPPLIES"), (0.84, 0.92, "90.00")])

    merged_cat_html = (
        "<table><thead><tr><th>CATEGORY</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>LODGING HOTEL<br>LOCAL TRANSIT</td><td>250.00</td></tr>"
        "<tr><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )
    span_issues = detect_row_alignment_drift(merged_cat_html, cat_vis)
    assert len(span_issues) == 1
    assert span_issues[0].kind == "row_alignment_drift"
    assert span_issues[0].expected == 4.0 and span_issues[0].actual == 3.0


def test_catches_duplicated_adjacent_amount_against_vision() -> None:
    cat_vis: list[OCRLine] = []
    cat_vis += _mk_band(0.20, [(0.08, 0.40, "TRAVEL AIRFARE"), (0.84, 0.92, "100.00")])
    cat_vis += _mk_band(0.25, [(0.08, 0.40, "LODGING HOTEL"), (0.84, 0.92, "250.00")])
    cat_vis += _mk_band(0.30, [(0.08, 0.40, "LOCAL TRANSIT"), (0.84, 0.92, "75.00")])
    cat_vis += _mk_band(0.35, [(0.08, 0.40, "OFFICE SUPPLIES"), (0.84, 0.92, "90.00")])

    # Even if an unanchored/ambiguous row repeated 250.00 over 75.00, Vision multiset audit flags it.
    dup_gfm = (
        "| CATEGORY | AMOUNT |\n"
        "| --- | --- |\n"
        "| TRAVEL AIRFARE | 100.00 |\n"
        "| LODGING HOTEL | 250.00 |\n"
        "| MISC ITEM | 250.00 |\n"
        "| OFFICE SUPPLIES | 90.00 |\n"
    )
    issues = detect_row_alignment_drift(dup_gfm, cat_vis)
    assert len(issues) == 1
    assert issues[0].kind == "row_alignment_drift"


def test_ovis_engine_ocr_image_and_ocr_images_row_drift_metadata_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    import fast_ocr.ovis_engine as oe
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_qwen3.multimodal_batch import BatchedMMItemResult
    from fast_qwen3.tokenizer import FastQwen3Tokenizer

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    vocab: dict[str, int] = {ch: i for i, ch in enumerate(sorted(ByteLevel.alphabet()))}
    for tok in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>"):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    bt = Tokenizer(BPE(vocab=vocab, merges=[]))
    bt.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bt.decoder = ByteLevelDecoder(add_prefix_space=False)
    bt.save(str(tok_dir / "tokenizer.json"))
    ftok = FastQwen3Tokenizer(tok_dir, full_vocab_size=len(vocab))

    stub_eng = object.__new__(FastOvisOCREngine)
    stub_eng.model_dir = tok_dir
    stub_eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    stub_eng.output_format = "markdown"
    stub_eng.table_mode = "html"
    stub_eng.strict_markdown_grammar = False
    stub_eng.zoom_recover = False
    stub_eng.crop_margins = False
    stub_eng.crop_pad_px = 0
    stub_eng.auto_orient = False
    stub_eng.adaptive_resolution = False
    stub_eng.deskew = "off"
    stub_eng.speculative = "off"
    stub_eng.draft_k = 4
    stub_eng.prefill_chunk_size = 512
    stub_eng.max_tokens = 256
    stub_eng.loop_breaker = False
    stub_eng.auto_loop_recover = False
    stub_eng.strip_headers_footers = False
    stub_eng.normalize_faded_scans = False
    stub_eng.continue_on_truncation = False
    stub_eng.kv_i8 = "auto"
    stub_eng.gdn_state_mode = "auto"
    stub_eng.drop_white_patches = False
    stub_eng.collect_logprob_confidence = "off"
    stub_eng.image_token_id = vocab["<|image_pad|>"]
    stub_eng.tokenizer = ftok
    stub_eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub_eng._old_to_new = None
    stub_eng._vision_prepass = None
    stub_eng.vision_model = object()  # type: ignore[assignment]
    stub_eng.lm = type("LM", (), {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256})()})()  # type: ignore[assignment]

    vis_lines = _unruled_wrapped_vision_lines()
    pa = PageAnalysis(
        width=600,
        height=400,
        line_count=len(vis_lines),
        char_count=200,
        digit_ratio=0.3,
        currency_hits=4,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=0.014,
        inferred_rotation_cw=0,
        ink_crop_box_px=None,
        ink_area_ratio=0.8,
        estimated_columns=5,
        table_score=0.9,
        needs_vlm=True,
        escalation_reasons=("financial_table",),
    )
    pre_res = OCRResult(text="", raw_text="", backend_used="apple-vision:accurate:b3", lines=tuple(vis_lines), analysis=pa)

    drifted_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>BOSTON TO AUSTIN RT<br>LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )
    drifted_gfm = (
        "| DATE | VOUCHER | PAYEE | DESCRIPTION | AMOUNT |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 01-14 | VCH000101 | SMITH JANE | TRAVEL AIRFARE | 100.00 |\n"
        "| 01-18 | VCH000102 | DOE JOHN | BOSTON TO AUSTIN RT<br>LODGING HOTEL | 250.00 |\n"
        "| 01-22 | VCH000103 | LEE ALEX | LOCAL TRANSIT | 75.00 |\n"
        "| 01-25 | VCH000104 | KIM PAT | OFFICE SUPPLIES | 90.00 |\n"
    )
    clean_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE<br>BOSTON TO AUSTIN RT</td><td>100.00</td></tr>"
        "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>LODGING HOTEL<br>AUSTIN TX TWO NIGHTS</td><td>250.00</td></tr>"
        "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "<tr><td>01-25</td><td>VCH000104</td><td>KIM PAT</td><td>OFFICE SUPPLIES</td><td>90.00</td></tr>"
        "</tbody></table>"
    )

    batch_outputs = [drifted_html, clean_html]

    def _fake_mm(**kw: Any):
        return [
            BatchedMMItemResult(
                generated_ids=ftok.encode(batch_outputs[idx], add_special_tokens=False),
                prompt_tokens=16,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 4, 4)],
            )
            for idx in range(len(kw["images_per_item"]))
        ], {"waves": 1}

    monkeypatch.setattr(oe, "batched_multimodal_generate", _fake_mm)
    monkeypatch.setattr(oe.mx, "clear_cache", lambda: None)

    imgs = [Image.new("RGB", (600, 400), (255, 255, 255)), Image.new("RGB", (600, 400), (255, 255, 255))]
    batch_results = stub_eng.ocr_images(imgs, pre_analyses=[pre_res, pre_res], table_mode="html")
    assert len(batch_results) == 2
    assert batch_results[0].metadata.get("table_row_alignment_drift") is True
    qa0 = batch_results[0].metadata.get("table_row_alignment_qa")
    assert isinstance(qa0, dict) and qa0["drift_detected"] is True
    assert qa0["issue_count"] == 1
    assert qa0["table_mode"] == "html"
    assert qa0["vision_anchored"] is True
    assert qa0["issues"][0]["kind"] == "row_alignment_drift"
    assert "table_row_alignment_drift" not in batch_results[1].metadata
    assert "table_row_alignment_qa" not in batch_results[1].metadata

    # Also test single-page `ocr_image` on GFM drifted output vs clean HTML.
    mx = oe.mx
    gfm_ids = ftok.encode(drifted_gfm, add_special_tokens=False) + [next(iter(ftok.stop_token_ids))]
    step_iter = iter(gfm_ids)

    class _FakeVisionModel:
        spatial_merge_size = 2

        def __call__(self, *_a: Any, **_kw: Any) -> Any:
            return mx.zeros((4, 8), dtype=mx.float32)

    class _FakeLM:
        vocab_n = ftok.vocab_size
        cfg = type("Cfg", (), {"rot_dims": 4, "rope_theta": 10000.0, "head_dim": 256, "hidden_size": 1024})()

        def embed_tokens(self, ids: Any) -> Any:
            return mx.zeros((1, int(ids.shape[1]), 8), dtype=mx.float32)

        def forward_hidden(self, *_a: Any, **_kw: Any) -> Any:
            return mx.zeros((1, 1, 8), dtype=mx.float32)

        def project_logits(self, *_a: Any, **_kw: Any) -> Any:
            tok_id = next(step_iter, next(iter(ftok.stop_token_ids)))
            arr = np.full((1, 1, self.vocab_n), -100.0, dtype=np.float32)
            arr[0, 0, tok_id] = 100.0
            return mx.array(arr)

    stub_eng.vision_model = _FakeVisionModel()  # type: ignore[assignment]
    stub_eng.lm = _FakeLM()  # type: ignore[assignment]
    monkeypatch.setattr(
        stub_eng,
        "_build_prompt_ids",
        lambda _n_vis, _instr: [vocab["<|image_pad|>"]] * 4 + [0, 1],
    )
    monkeypatch.setattr(
        oe,
        "build_qwen_vision_inputs",
        lambda *_a, **_kw: type(
            "VI",
            (),
            {
                "grid_thw": (1, 4, 4),
                "num_visual_tokens": 4,
                "pixel_values": np.zeros((16, 3), dtype=np.float32),
                "resized_height": 64,
                "resized_width": 64,
            },
        )(),
    )
    monkeypatch.setattr(
        oe,
        "compute_mrope_positions",
        lambda *_a, **_kw: (np.zeros((3, 1, 6), dtype=np.int32), 0),
    )
    monkeypatch.setattr(
        oe,
        "precompute_mrope_trig",
        lambda *_a, **_kw: (
            mx.zeros((1, 1, 6, 4), dtype=mx.bfloat16),
            mx.zeros((1, 1, 6, 4), dtype=mx.bfloat16),
        ),
    )
    monkeypatch.setattr(oe, "_make_hybrid_cache", lambda *_a, **_kw: None)

    single_gfm = stub_eng.ocr_image(imgs[0], pre_analysis=pre_res, table_mode="gfm")
    assert single_gfm.metadata.get("table_row_alignment_drift") is True
    single_qa = single_gfm.metadata.get("table_row_alignment_qa")
    assert isinstance(single_qa, dict) and single_qa["table_mode"] == "gfm"
    assert single_qa["drift_detected"] is True
    assert single_qa["vision_anchored"] is True
