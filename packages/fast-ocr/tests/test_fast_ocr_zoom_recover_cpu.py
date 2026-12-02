"""CPU-only unit tests for OCR-13 zoom_recover table/dump guards and metadata-only mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

from fast_ocr import FastOCR, check_zoom_append_guard, normalize_zoom_recover_mode
from fast_ocr.cli import main as cli_main
from fast_ocr.markdown_struct import validate_markdown
from fast_ocr.numeric_recovery import contains_table, is_detached_numeric_dump
from fast_ocr.ovis_engine import FastOvisOCREngine
from fast_ocr.types import (
    OCRBox,
    OCRLine,
    OCRResult,
    OCRTimings,
    coerce_zoom_recover_setting,
)


def _make_stub_ovis(crop_outputs: list[str]) -> tuple[FastOvisOCREngine, list[dict[str, Any]]]:
    eng = object.__new__(FastOvisOCREngine)
    calls: list[dict[str, Any]] = []
    idx = 0

    def _fake_ocr_image(source: Any, **kwargs: Any) -> OCRResult:
        nonlocal idx
        out = crop_outputs[min(idx, len(crop_outputs) - 1)]
        idx += 1
        calls.append({"size": getattr(source, "size", None), "kwargs": kwargs})
        return OCRResult(
            text=out,
            raw_text=out,
            backend_used="ovis:stub",
            timings=OCRTimings(total_ms=4.5, decode_ms=2.0, generated_tokens=12),
        )

    eng.ocr_image = _fake_ocr_image  # type: ignore[method-assign]
    return eng, calls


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


def test_zoom_recover_mode_normalization_and_validation() -> None:
    assert normalize_zoom_recover_mode(False) == "off"
    assert normalize_zoom_recover_mode(None) == "off"
    assert normalize_zoom_recover_mode("off") == "off"
    assert normalize_zoom_recover_mode("false") == "off"
    assert normalize_zoom_recover_mode(True) == "append"
    assert normalize_zoom_recover_mode("on") == "append"
    assert normalize_zoom_recover_mode("append") == "append"
    assert normalize_zoom_recover_mode("metadata") == "metadata"
    assert normalize_zoom_recover_mode("METADATA") == "metadata"

    assert coerce_zoom_recover_setting(False) is False
    assert coerce_zoom_recover_setting("off") is False
    assert coerce_zoom_recover_setting(True) is True
    assert coerce_zoom_recover_setting("on") is True
    assert coerce_zoom_recover_setting("append") == "append"
    assert coerce_zoom_recover_setting("metadata") == "metadata"

    with pytest.raises(ValueError, match="Unsupported zoom_recover mode"):
        normalize_zoom_recover_mode("bogus")
    with pytest.raises(ValueError, match="Unsupported zoom_recover mode"):
        coerce_zoom_recover_setting("bogus")


def test_check_zoom_append_guard_cases() -> None:
    html_tbl = (
        "<table><thead><tr><th>Item</th><th>Amount</th></tr></thead>"
        "<tbody><tr><td>Office Supplies</td><td>$1,250.00</td></tr>"
        "<tr><td>Cloud Compute</td><td>$3,400.50</td></tr></tbody></table>"
    )
    gfm_tbl = (
        "| Item | Status | Amount |\n"
        "| --- | --- | ---: |\n"
        "| Office Supplies | Paid | $1,250.00 |"
    )

    assert contains_table(html_tbl) is True
    assert contains_table(gfm_tbl) is True
    assert contains_table("Plain quarterly summary with $1,250.00 total.") is False

    assert is_detached_numeric_dump("$1,250.00\n$3,400.50\n$780.25") is True
    assert is_detached_numeric_dump("$780.25\n$910.40") is True
    assert is_detached_numeric_dump("Amount\n$780.25\n$910.40") is True
    assert is_detached_numeric_dump("Travel Expense Pending $780.25") is False

    assert (
        check_zoom_append_guard(
            html_tbl,
            "<table><tr><td>Cloud Compute</td><td>$3,400.50</td></tr><tr><td>Travel</td><td>$780.25</td></tr></table>",
        )
        == "duplicate_table"
    )
    assert (
        check_zoom_append_guard(
            gfm_tbl,
            "| Item | Amount |\n| --- | ---: |\n| Travel Expense | $780.25 |",
        )
        == "duplicate_table"
    )
    assert (
        check_zoom_append_guard(
            gfm_tbl,
            "| Office Supplies | $1,250.00 |\n| Travel Expense | $780.25 |",
        )
        == "duplicate_table"
    )
    assert check_zoom_append_guard(html_tbl, "$1,250.00\n$3,400.50\n$780.25") == "detached_numeric_dump"
    assert check_zoom_append_guard(html_tbl, "$780.25\n$910.40") == "detached_numeric_dump"
    assert (
        check_zoom_append_guard(html_tbl, "Office Supplies $1,250.00\nTravel Expense $780.25")
        == "overlapping_table_numbers"
    )

    # Genuine non-overlapping missing-number line with label/prose context is allowed.
    assert check_zoom_append_guard(gfm_tbl, "Travel Expense Pending $780.25") is None
    assert check_zoom_append_guard(html_tbl, "Footnote: deferred credit adjustment of $780.25.") is None
    # Non-table pages are not restricted by the table guard.
    assert check_zoom_append_guard("Quarterly summary total $1,250.00.", "$780.25") is None


def test_zoom_recover_blocks_duplicate_html_and_gfm_tables_and_records_metadata() -> None:
    img = Image.new("RGB", (800, 1000), "white")
    vis = _sample_vision_table()

    base_html = (
        "<table>\n"
        "<thead><tr><th>Item</th><th>Status</th><th>Amount</th></tr></thead>\n"
        "<tbody>\n"
        "<tr><td>Office Supplies</td><td>Paid</td><td>$1,250.00</td></tr>\n"
        "<tr><td>Cloud Compute</td><td>Paid</td><td>$3,400.50</td></tr>\n"
        "</tbody>\n"
        "</table>"
    )
    dup_html_crop = (
        "<table>\n"
        "<tr><td>Cloud Compute</td><td>Paid</td><td>$3,400.50</td></tr>\n"
        "<tr><td>Travel Expense</td><td>Pending</td><td>$780.25</td></tr>\n"
        "</table>"
    )
    eng_html, _ = _make_stub_ovis([dup_html_crop])
    out_md, out_raw, z_res, meta = eng_html._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_html,
        raw_text=base_html,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="html",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="append",
    )

    assert z_res is not None
    assert out_md == base_html
    assert out_raw == base_html
    assert out_md.count("<table") == 1
    assert meta is not None
    assert meta["triggered"] is True
    assert meta["mode"] == "append"
    assert meta["appended"] is False
    assert meta["skipped_append_reason"] == "duplicate_table"
    assert meta["recovered_numbers"] == ["780.25"]
    assert "780.25" in meta["recovered_text"]
    assert len(meta["crops"]) == 1
    assert meta["crops"][0]["appended"] is False
    assert meta["crops"][0]["skipped_append_reason"] == "duplicate_table"
    assert meta["crops"][0]["recovered_numbers"] == ["780.25"]
    assert meta["crops"][0]["text"] == dup_html_crop

    # GFM duplicate table is also blocked.
    base_gfm = (
        "| Item | Status | Amount |\n"
        "| --- | --- | ---: |\n"
        "| Office Supplies | Paid | $1,250.00 |\n"
        "| Cloud Compute | Paid | $3,400.50 |"
    )
    dup_gfm_crop = (
        "| Item | Status | Amount |\n"
        "| --- | --- | ---: |\n"
        "| Travel Expense | Pending | $780.25 |"
    )
    eng_gfm, _ = _make_stub_ovis([dup_gfm_crop])
    out_gfm, out_gfm_raw, _, meta_gfm = eng_gfm._run_zoom_recovery(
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
        mode=True,
    )
    assert out_gfm == base_gfm
    assert out_gfm_raw == base_gfm
    assert meta_gfm is not None
    assert meta_gfm["appended"] is False
    assert meta_gfm["skipped_append_reason"] == "duplicate_table"
    assert meta_gfm["recovered_numbers"] == ["780.25"]


@pytest.mark.parametrize(
    ("crop_dump", "expected_reason"),
    [
        ("$1,250.00\n$3,400.50\n$780.25", "detached_numeric_dump"),
        ("$780.25\n$910.40", "detached_numeric_dump"),
        ("Office Supplies $1,250.00\nTravel Expense $780.25", "overlapping_table_numbers"),
    ],
)
def test_zoom_recover_blocks_detached_numeric_dump_below_table(
    crop_dump: str,
    expected_reason: str,
) -> None:
    img = Image.new("RGB", (800, 1000), "white")
    vis = _sample_vision_table()
    base_html = (
        "<table><tr><th>Item</th><th>Amount</th></tr>"
        "<tr><td>Office Supplies</td><td>$1,250.00</td></tr>"
        "<tr><td>Cloud Compute</td><td>$3,400.50</td></tr></table>"
    )
    eng, _ = _make_stub_ovis([crop_dump])
    out_md, out_raw, z_res, meta = eng._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_html,
        raw_text=base_html,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="html",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode=True,
    )

    assert z_res is not None
    assert out_md == base_html
    assert out_raw == base_html
    assert "780.25" not in out_md
    assert meta is not None
    assert meta["appended"] is False
    assert meta["skipped_append_reason"] == expected_reason
    assert "780.25" in meta["recovered_numbers"]
    assert crop_dump in meta["recovered_text"]
    assert meta["crops"][0]["text"] == crop_dump
    assert meta["crops"][0]["skipped_append_reason"] == expected_reason


def test_zoom_recover_metadata_mode_never_mutates_text_and_stops_once_recovered() -> None:
    img = Image.new("RGB", (800, 1000), "white")
    # Two distant vertical bands so compute_missing_numeric_crop_boxes_px emits 2 crop boxes.
    vis = OCRResult(
        text="Alpha $1,250.00\nBeta $780.25\nGamma $910.40",
        raw_text="Alpha $1,250.00\nBeta $780.25\nGamma $910.40",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Alpha $1,250.00", 0.98, OCRBox(0.08, 0.05, 0.85, 0.09)),
            OCRLine("Beta $780.25", 0.97, OCRBox(0.08, 0.12, 0.85, 0.16)),
            OCRLine("Gamma $910.40", 0.97, OCRBox(0.08, 0.82, 0.85, 0.86)),
        ),
    )
    base_md = "| Item | Amount |\n| --- | ---: |\n| Alpha | $1,250.00 |"
    # Crop 1 recovers BOTH missing numbers -> crop 2 must not be redundantly run even though appended=False.
    eng, calls = _make_stub_ovis(["Beta note $780.25 and Gamma note $910.40", "SHOULD_NOT_RUN"])
    out_md, out_raw, z_res, meta = eng._run_zoom_recovery(
        img,
        vis,
        rot_cw=0,
        rendered=base_md,
        raw_text=base_md,
        page_index=0,
        prompt=None,
        output_format="markdown",
        table_mode="gfm",
        strict_markdown_grammar=False,
        speculative="off",
        draft_k=4,
        max_tokens=512,
        temperature=0.0,
        mode="metadata",
    )

    assert z_res is not None
    assert len(calls) == 1
    assert out_md == base_md
    assert out_raw == base_md
    assert meta is not None
    assert meta["triggered"] is True
    assert meta["mode"] == "metadata"
    assert meta["appended"] is False
    assert meta["skipped_append_reason"] == "metadata_only"
    assert set(meta["recovered_numbers"]) == {"780.25", "910.40"}
    assert "780.25" in meta["recovered_text"]
    assert len(meta["crops"]) == 1
    assert meta["crops"][0]["appended"] is False
    assert meta["crops"][0]["skipped_append_reason"] == "metadata_only"
    assert meta["crops"][0]["crop_box_px"] == meta["crop_box_px"]


def test_zoom_recover_append_allows_legitimate_non_overlapping_missing_number() -> None:
    img = Image.new("RGB", (800, 1000), "white")
    vis = OCRResult(
        text="Office Supplies Paid $1,250.00\nTravel Expense Pending $780.25",
        raw_text="Office Supplies Paid $1,250.00\nTravel Expense Pending $780.25",
        backend_used="apple-vision:stub",
        lines=(
            OCRLine("Office Supplies Paid $1,250.00", 0.98, OCRBox(0.08, 0.20, 0.88, 0.24)),
            OCRLine("Travel Expense Pending $780.25", 0.97, OCRBox(0.08, 0.34, 0.88, 0.38)),
        ),
    )
    base_gfm = "| Line Item | Status | Amount |\n| --- | --- | ---: |\n| Office Supplies | Paid | $1,250.00 |"
    eng, _ = _make_stub_ovis(["Travel Expense Pending $780.25"])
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
        mode=True,
    )

    assert z_res is not None
    assert "Travel Expense Pending $780.25" in out_md
    assert "Travel Expense Pending $780.25" in out_raw
    assert validate_markdown(out_md, allow_html_tables=False).valid is True
    assert meta is not None
    assert meta["triggered"] is True
    assert meta["mode"] == "append"
    assert meta["appended"] is True
    assert "skipped_append_reason" not in meta
    assert meta["recovered_numbers"] == ["780.25"]
    assert meta["crops"][0]["appended"] is True
    assert meta["crops"][0]["skipped_append_reason"] is None


def test_zoom_recover_metadata_mode_passthrough_pipeline_cli_and_batched_ovis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_qwen3.multimodal_batch import BatchedMMItemResult
    from fast_qwen3.tokenizer import FastQwen3Tokenizer
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    # 1. Pipeline pass-through preserves "metadata" without coercing to bool.
    seen_ovis_kw: list[dict[str, Any]] = []

    class _SpyOvis:
        def ocr_image(self, _src: Any, **kwargs: Any) -> OCRResult:
            seen_ovis_kw.append(kwargs)
            return OCRResult(text="ok", raw_text="ok", backend_used="ovis:stub")

    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), "white").save(img_path)

    with FastOCR(backend="ovis", ovis_engine=_SpyOvis(), zoom_recover="metadata") as pipe:
        assert pipe.zoom_recover == "metadata"
        _ = pipe.ocr_image(img_path)
    assert seen_ovis_kw[-1]["zoom_recover"] == "metadata"

    # 2. CLI preserves bare --zoom-recover -> True, plus metadata / append / off / on.
    captured_cli: list[Any] = []

    class _SpyCLIFastOCR:
        def __init__(self, **kwargs: Any) -> None:
            captured_cli.append(kwargs["zoom_recover"])

        def __enter__(self) -> _SpyCLIFastOCR:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def ocr_image(self, _path: Path, **_kwargs: object) -> OCRResult:
            return OCRResult(text="ok", raw_text="ok", backend_used="ovis:stub")

        def ocr_images(self, paths: list[Path], **_kwargs: object) -> list[OCRResult]:
            return [OCRResult(text="ok", raw_text="ok", backend_used="ovis:stub") for _ in paths]

    monkeypatch.setattr("fast_ocr.cli.FastOCR", _SpyCLIFastOCR)
    assert cli_main(["run", str(img_path), "--backend", "ovis", "--zoom-recover", "--json"]) == 0
    assert captured_cli[-1] is True
    assert cli_main(["run", str(img_path), "--backend", "ovis", "--zoom-recover", "metadata", "--json"]) == 0
    assert captured_cli[-1] == "metadata"
    assert cli_main(["run", str(img_path), "--backend", "ovis", "--zoom-recover", "append", "--json"]) == 0
    assert captured_cli[-1] == "append"
    assert cli_main(["run", str(img_path), "--backend", "ovis", "--zoom-recover", "off", "--json"]) == 0
    assert captured_cli[-1] is False
    assert cli_main(["run", str(img_path), "--backend", "ovis", "--zoom-recover", "on", "--json"]) == 0
    assert captured_cli[-1] is True

    # 3. Batched FastOvisOCREngine.ocr_images attaches metadata["zoom_recovery"] when appended=False
    #    and keeps markdown validation recompute gated on appended.
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    vocab: dict[str, int] = {"<|endoftext|>": 0, "<|im_end|>": 1, "<|image_pad|>": 2}
    for ch in sorted(ByteLevel.alphabet()):
        if ch not in vocab:
            vocab[ch] = len(vocab)
    bt = Tokenizer(BPE(vocab=vocab, merges=[]))
    bt.pre_tokenizer = ByteLevel(add_prefix_space=False)
    bt.decoder = ByteLevelDecoder(add_prefix_space=False)
    bt.save(str(tok_dir / "tokenizer.json"))
    ftok = FastQwen3Tokenizer(tok_dir, full_vocab_size=len(vocab))

    stub_eng = object.__new__(FastOvisOCREngine)
    stub_eng.model_dir = tok_dir
    stub_eng.raw_config = {"text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}}}
    stub_eng.output_format = "markdown"
    stub_eng.table_mode = "gfm"
    stub_eng.strict_markdown_grammar = False
    stub_eng.zoom_recover = "metadata"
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
    stub_eng.image_token_id = 2
    stub_eng.tokenizer = ftok
    stub_eng._new_to_old = np.arange(ftok.vocab_size, dtype=np.int32)
    stub_eng._old_to_new = None
    stub_eng._vision_prepass = None
    stub_eng.vision_model = object()  # type: ignore[assignment]
    stub_eng.lm = type("LM", (), {"vocab_n": ftok.vocab_size, "cfg": type("Cfg", (), {"head_dim": 256})()})()  # type: ignore[assignment]

    base_md = "| Item | Amount |\n| --- | ---: |\n| Office Supplies | $1,250.00 |"

    def _fake_mm(**kw: Any):
        return [
            BatchedMMItemResult(
                generated_ids=ftok.encode(base_md, add_special_tokens=False),
                prompt_tokens=16,
                hit_eos=True,
                hit_max_tokens=False,
                vit_ms=1.0,
                prefill_ms=1.0,
                decode_ms=1.0,
                image_grids=[(1, 4, 4)],
            )
            for _ in kw["images_per_item"]
        ], {"waves": 1}

    def _fake_crop_ocr(*_args: Any, **_kwargs: Any) -> OCRResult:
        txt = "Travel Expense Pending $780.25"
        return OCRResult(
            text=txt,
            raw_text=txt,
            backend_used="ovis:stub",
            timings=OCRTimings(total_ms=3.0, decode_ms=1.5, generated_tokens=6),
        )

    val_calls = 0
    orig_validate = validate_markdown

    def _counting_validate(text: str, *, allow_html_tables: bool = True):
        nonlocal val_calls
        val_calls += 1
        return orig_validate(text, allow_html_tables=allow_html_tables)

    monkeypatch.setattr("fast_ocr.ovis_engine.batched_multimodal_generate", _fake_mm)
    monkeypatch.setattr("fast_ocr.ovis_engine.validate_markdown", _counting_validate)
    stub_eng.ocr_image = _fake_crop_ocr  # type: ignore[method-assign]

    pre = _sample_vision_table()
    imgs = [Image.new("RGB", (400, 400), "white"), Image.new("RGB", (400, 400), "white")]
    outs = stub_eng.ocr_images(imgs, pre_analyses=[pre, pre], zoom_recover="metadata", batch_size=2)

    assert len(outs) == 2
    assert val_calls == 2  # Once per page; NOT recomputed because appended=False.
    for r in outs:
        assert r.text == base_md
        assert r.raw_text == base_md
        assert "zoom_recovery" in r.metadata
        zm = r.metadata["zoom_recovery"]
        assert zm["mode"] == "metadata"
        assert zm["appended"] is False
        assert zm["skipped_append_reason"] == "metadata_only"
        assert "780.25" in zm["recovered_numbers"]
        assert "Travel Expense Pending $780.25" in zm["recovered_text"]
