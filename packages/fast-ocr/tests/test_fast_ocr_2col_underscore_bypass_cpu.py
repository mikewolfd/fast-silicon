"""Pure-CPU unit and regression tests for clean 2-col prose bypass & underscore rule math fix (`fs-42jv`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from fast_ocr.apple_vision import analyze_page_from_lines
from fast_ocr.pipeline import (
    AutoOCRPipeline,
    FastOCR,
    _is_clean_two_column_native_prose,
)
from fast_ocr.preprocess import RenderedPDFPage, extract_native_pdf_text
from fast_ocr.region_router import _row_is_formula_like, analyze_digital_pdf_splice, extract_escalation_regions
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis


def _write_positioned_pdf(out_pdf: Path, pages: list[list[tuple[float, float, str, float]]]) -> None:
    """Write a minimal valid born-digital PDF with explicitly positioned Helvetica text spans."""
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"",
    ]
    kids: list[str] = []
    font_num = 3 + len(pages) * 2
    for idx, spans in enumerate(pages):
        pg_num = 3 + idx * 2
        ct_num = pg_num + 1
        kids.append(f"{pg_num} 0 R")
        ops: list[str] = []
        for x, y, text, size in spans:
            esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"BT /F1 {size:g} Tf {x:g} {y:g} Td ({esc}) Tj ET")
        stream = "\n".join(ops).encode("latin1")
        objs.append(
            f"{pg_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {ct_num} 0 R >>\nendobj\n".encode("latin1")
        )
        objs.append(
            f"{ct_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1")
            + stream
            + b"\nendstream\nendobj\n"
        )
    objs[1] = f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>\nendobj\n".encode("latin1")
    objs.append(f"{font_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".encode("latin1"))

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1"))
    out_pdf.write_bytes(bytes(buf))


def _make_2col_statute_lines(
    *,
    n_body_rows: int = 18,
    line_height: float = 0.0076,
    include_top_3part_header: bool = True,
    top_header_y: float = 0.048,
    include_bot_3part_footer: bool = False,
    bot_footer_y: float = 0.92,
    currency_rows: int = 0,
    left_x: tuple[float, float] = (0.08, 0.45),
    right_x: tuple[float, float] = (0.55, 0.92),
) -> list[OCRLine]:
    """Build synthetic born-digital 2-column statutory prose lines (like U.S. Code pages)."""
    lines: list[OCRLine] = []
    if include_top_3part_header:
        lines.extend(
            [
                OCRLine("Page 9", 1.0, OCRBox(0.10, top_header_y, 0.18, top_header_y + line_height)),
                OCRLine("TITLE 45 RAILROADS", 1.0, OCRBox(0.38, top_header_y, 0.62, top_header_y + line_height)),
                OCRLine("Sec. 151", 1.0, OCRBox(0.80, top_header_y, 0.90, top_header_y + line_height)),
            ]
        )
    start_y = max(top_header_y + 0.03, 0.08)
    step_y = 0.035 if n_body_rows <= 20 else 0.014
    for i in range(n_body_rows):
        y0 = start_y + i * step_y
        y1 = y0 + line_height
        extra = f" exceeding ${(i + 1) * 50},000" if i < currency_rows else ""
        lines.append(
            OCRLine(
                f"Left statutory provision clause {i:02d} governing carrier duties{extra} in interstate transit.",
                1.0,
                OCRBox(left_x[0], y0, left_x[1], y1),
            )
        )
        lines.append(
            OCRLine(
                f"Right editorial explanation note {i:02d} summarizing historical amendments and effective dates.",
                1.0,
                OCRBox(right_x[0], y0, right_x[1], y1),
            )
        )
    if include_bot_3part_footer:
        lines.extend(
            [
                OCRLine("Rev. 2024", 1.0, OCRBox(0.10, bot_footer_y, 0.22, bot_footer_y + line_height)),
                OCRLine("STATUTORY ARCHIVE EDITION", 1.0, OCRBox(0.36, bot_footer_y, 0.64, bot_footer_y + line_height)),
                OCRLine("Page 9", 1.0, OCRBox(0.80, bot_footer_y, 0.90, bot_footer_y + line_height)),
            ]
        )
    return lines


def _make_page(
    lines: list[OCRLine],
    *,
    image_count: int = 0,
    path_count: int = 0,
    form_widget_count: int = 0,
) -> RenderedPDFPage:
    raw = "\n".join(ln.text for ln in lines)
    return RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text=raw,
        native_char_count=len(raw.replace(" ", "")),
        native_garbled_ratio=0.0,
        image=None,
        image_count=image_count,
        path_count=path_count,
        form_widget_count=form_widget_count,
        native_control_char_count=0,
        native_body_char_count=len(raw.replace(" ", "")),
        lines=tuple(lines),
    )


class _SpyVision:
    def __init__(self, *, needs_vlm: bool = True) -> None:
        self.needs_vlm = needs_vlm
        self.called_pages: list[int] = []

    def recognize_image(
        self,
        _img: object,
        *,
        page_index: int = 0,
        output_format: str = "markdown",
    ) -> OCRResult:
        self.called_pages.append(int(page_index))
        return OCRResult(
            text=f"Vision page {page_index}",
            raw_text=f"Vision page {page_index}",
            backend_used="apple-vision:accurate:b3",
            page_index=int(page_index),
            output_format=output_format,  # type: ignore[arg-type]
            analysis=PageAnalysis(
                width=612,
                height=792,
                line_count=12,
                char_count=300,
                digit_ratio=0.05,
                currency_hits=0,
                mean_confidence=0.95,
                low_conf_line_ratio=0.0,
                median_line_height=0.015,
                inferred_rotation_cw=0,
                ink_crop_box_px=None,
                ink_area_ratio=1.0,
                estimated_columns=3,
                table_score=1.0,
                needs_vlm=self.needs_vlm,
                escalation_reasons=("multi_column_table",) if self.needs_vlm else (),
            ),
        )


class _SpyOvis:
    def __init__(self) -> None:
        self.seen_pages: list[int] = []
        self.crop_calls: int = 0

    def ocr_images(
        self,
        sources: list[object],
        *,
        page_indices: list[int] | None = None,
        prompts: list[str | None] | None = None,
        **_kwargs: Any,
    ) -> list[OCRResult]:
        if prompts is not None:
            self.crop_calls += len(sources)
        idxs = list(page_indices) if page_indices is not None else list(range(len(sources)))
        self.seen_pages.extend(int(i) for i in idxs)
        return [
            OCRResult(
                text=f"VLM page {i}",
                raw_text=f"VLM page {i}",
                backend_used="ovis:stub",
                page_index=int(i),
                finish_reason="stop",
                timings=OCRTimings(generated_tokens=16, decode_ms=10.0, total_ms=10.0),
            )
            for i in idxs
        ]

    def ocr_image(self, _source: object, *, page_index: int = 0, prompt: str | None = None, **_kwargs: Any) -> OCRResult:
        if prompt is not None:
            self.crop_calls += 1
        self.seen_pages.append(int(page_index))
        return OCRResult(
            text=f"VLM single {page_index}",
            raw_text=f"VLM single {page_index}",
            backend_used="ovis:stub",
            page_index=int(page_index),
            finish_reason="stop",
            timings=OCRTimings(generated_tokens=16, decode_ms=10.0, total_ms=10.0),
        )


def test_two_column_body_band_bypass_positive_header_footer_small_font_and_currency() -> None:
    """Clean 2-col prose with 3-part header, footer, or both + small font + <=4 inline currency passes."""
    lines = _make_2col_statute_lines(n_body_rows=18, line_height=0.0076, currency_rows=4)
    page = _make_page(lines, image_count=0, path_count=4, form_widget_count=0)
    pa = analyze_page_from_lines(lines, None, 612, 792, native_text=True)

    assert pa.estimated_columns == 3
    assert set(pa.escalation_reasons) == {"multi_column_table", "tiny_font_scan"}
    assert pa.currency_hits == 4
    assert _is_clean_two_column_native_prose(page, pa) is True

    # Bottom 3-part running footer in bottom margin (y0 >= 0.85) also passes cleanly.
    footer_lines = _make_2col_statute_lines(
        n_body_rows=14,
        line_height=0.011,
        include_top_3part_header=False,
        include_bot_3part_footer=True,
        bot_footer_y=0.92,
    )
    footer_page = _make_page(footer_lines)
    footer_pa = analyze_page_from_lines(footer_lines, None, 612, 792, native_text=True)
    assert footer_pa.estimated_columns == 3
    assert footer_pa.escalation_reasons == ("multi_column_table",)
    assert _is_clean_two_column_native_prose(footer_page, footer_pa) is True

    # Page with BOTH a 3-part top running header AND a 3-part bottom running footer also passes
    # cleanly without hitting overlap_rows == 2 inside _band_delimited_two_column_order.
    both_lines = _make_2col_statute_lines(
        n_body_rows=14,
        line_height=0.0076,
        include_top_3part_header=True,
        include_bot_3part_footer=True,
        bot_footer_y=0.92,
    )
    both_page = _make_page(both_lines)
    both_pa = analyze_page_from_lines(both_lines, None, 612, 792, native_text=True)
    assert both_pa.estimated_columns == 3
    assert _is_clean_two_column_native_prose(both_page, both_pa) is True


def test_two_column_bypass_end_to_end_ocr_pdf_peels_header_footer_and_strips_cleanly(tmp_path: Path) -> None:
    """End-to-end ocr_pdf peels 3-part header & footer intact before/after XY-cut and strips with zero mid-body leaks."""
    # Include BOTH a 3-part top running header (y~0.048) AND a 3-part bottom running footer (y~0.93).
    spans: list[tuple[float, float, str, float]] = [
        (52, 754, "Page 9", 6.0),
        (235, 754, "TITLE 45 RAILROADS", 6.0),
        (510, 754, "Sec. 151", 6.0),
    ]
    # Interleave left and right column spans in PDF content stream to prove XY-cut reorders them cleanly.
    for i in range(18):
        y = 716 - i * 18
        spans.append(
            (
                48,
                y,
                f"Left statutory clause number {i:02d} describing rail carrier obligations clearly.",
                5.5,
            )
        )
        spans.append(
            (
                326,
                y,
                f"Right historical note entry {i:02d} detailing prior statutory revisions cleanly.",
                5.5,
            )
        )
    spans.extend(
        [
            (52, 50, "Rev. 2024", 6.0),
            (225, 50, "STATUTORY ARCHIVE EDITION", 6.0),
            (510, 50, "Page 9", 6.0),
        ]
    )

    pdf_path = tmp_path / "uscode_header_and_footer_2col.pdf"
    _write_positioned_pdf(pdf_path, [spans])

    extracted = extract_native_pdf_text(pdf_path)
    pa = analyze_page_from_lines(extracted[0].lines, None, 612, 792, native_text=True)
    assert pa.estimated_columns == 3
    assert "multi_column_table" in pa.escalation_reasons
    assert "tiny_font_scan" in pa.escalation_reasons

    # 1. strip_headers_footers=False: ALL 3 top header tokens appear L->R BEFORE Left 00,
    #    and ALL 3 bottom footer tokens appear L->R AFTER Right 17 (zero mid-body split!).
    vision_keep = _SpyVision(needs_vlm=True)
    ovis_keep = _SpyOvis()
    with FastOCR(backend="auto", strip_headers_footers=False, vision_ocr=vision_keep, ovis_engine=ovis_keep) as pipe:
        outs_keep = pipe.ocr_pdf(pdf_path, dpi=120)

    assert len(outs_keep) == 1
    res_keep = outs_keep[0]
    assert res_keep.backend_used == "native"
    assert res_keep.metadata["native_reading_order_reordered"] is True
    assert res_keep.metadata["native_estimated_columns"] == 3
    assert vision_keep.called_pages == []
    assert ovis_keep.seen_pages == []

    txt_keep = res_keep.text
    idx_left0 = txt_keep.index("Left statutory clause number 00")
    idx_left17 = txt_keep.index("Left statutory clause number 17")
    idx_right0 = txt_keep.index("Right historical note entry 00")
    idx_right17 = txt_keep.index("Right historical note entry 17")
    assert txt_keep.index("Page 9") < txt_keep.index("TITLE 45 RAILROADS") < txt_keep.index("Sec. 151") < idx_left0
    assert idx_left0 < idx_left17 < idx_right0 < idx_right17
    assert idx_right17 < txt_keep.index("Rev. 2024") < txt_keep.index("STATUTORY ARCHIVE EDITION")
    assert txt_keep.index("STATUTORY ARCHIVE EDITION") < txt_keep.rindex("Page 9")

    # 2. strip_headers_footers=True: both 3-part header and 3-part footer strip cleanly with ZERO mid-body leaks!
    vision_strip = _SpyVision(needs_vlm=True)
    ovis_strip = _SpyOvis()
    with FastOCR(backend="auto", strip_headers_footers=True, vision_ocr=vision_strip, ovis_engine=ovis_strip) as pipe:
        outs_strip = pipe.ocr_pdf(pdf_path, dpi=120)

    assert len(outs_strip) == 1
    res_strip = outs_strip[0]
    assert res_strip.backend_used == "native"
    assert res_strip.metadata["native_reading_order_reordered"] is True
    assert vision_strip.called_pages == []
    assert ovis_strip.seen_pages == []
    for leaked in ("Sec. 151", "TITLE 45 RAILROADS", "Rev. 2024", "STATUTORY ARCHIVE EDITION", "Page 9"):
        assert leaked not in res_strip.text, f"Header/footer token leaked into stripped text: {leaked!r}"
    assert res_strip.text.index("Left statutory clause number 00") < res_strip.text.index("Right historical note entry 00")
    assert res_strip.text.index("Left statutory clause number 17") < res_strip.text.index("Right historical note entry 00")


def test_two_column_bypass_negative_guards_tables_3col_vectors_and_non_prose() -> None:
    """Verify strict rejection of 3-col body tables, borderless metric tables, edge 3-cell body rows, vectors, TOCs, lists."""
    base_lines = _make_2col_statute_lines(n_body_rows=14, line_height=0.0076)
    base_page = _make_page(base_lines)
    base_pa = analyze_page_from_lines(base_lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(base_page, base_pa) is True

    # 1. Non-zero images, paths > 10, or form_widgets > 0 MUST reject.
    assert _is_clean_two_column_native_prose(_make_page(base_lines, image_count=1), base_pa) is False
    assert _is_clean_two_column_native_prose(_make_page(base_lines, path_count=11), base_pa) is False
    assert _is_clean_two_column_native_prose(_make_page(base_lines, form_widget_count=1), base_pa) is False

    # 2. Forbidden escalation reasons (formula_or_math, financial_table, low_vision_confidence, blank_fill_form, dot_leader_toc).
    for bad_reason in ("formula_or_math", "financial_table", "low_vision_confidence", "blank_fill_form", "dot_leader_toc"):
        bad_pa = replace(base_pa, escalation_reasons=("multi_column_table", bad_reason))
        assert _is_clean_two_column_native_prose(base_page, bad_pa) is False

    # 3. Excessive currency (>4) or high digit ratio (>=0.15) MUST reject.
    assert _is_clean_two_column_native_prose(base_page, replace(base_pa, currency_hits=5)) is False
    assert _is_clean_two_column_native_prose(base_page, replace(base_pa, digit_ratio=0.16)) is False

    # 4. Borderless 2-column metrics table with %, €, £, and comma-grouped integers (which _CURRENCY_RE misses)
    #    MUST reject via the interior_table_rows cap even when path_count <= 10 and prose ratio is high!
    metric_vals = [
        "14.5%",
        "€4,500",
        "£3,200",
        "12,500",
        "22.8%",
        "€6,100",
        "£4,800",
        "18,900",
        "31.2%",
        "€7,400",
        "£5,600",
        "24,300",
    ]
    metric_lines: list[OCRLine] = []
    for i, val in enumerate(metric_vals):
        y0 = 0.10 + i * 0.045
        metric_lines.append(
            OCRLine(
                f"Regional operational performance indicator category {i:02d} quarterly summary",
                1.0,
                OCRBox(0.08, y0, 0.45, y0 + 0.012),
            )
        )
        metric_lines.append(
            OCRLine(
                f"Reported audited benchmark figure reached {val} across primary hubs",
                1.0,
                OCRBox(0.55, y0, 0.92, y0 + 0.012),
            )
        )
    metric_page = _make_page(metric_lines, image_count=0, path_count=3, form_widget_count=0)
    metric_pa = analyze_page_from_lines(metric_lines, None, 612, 792, native_text=True)
    assert metric_pa.escalation_reasons == ("two_column_layout",)
    assert metric_pa.currency_hits == 0
    assert metric_pa.digit_ratio < 0.15
    assert _is_clean_two_column_native_prose(metric_page, metric_pa) is False

    # 5. 3-column interior body rows (Federal Register-like 3-col prose) MUST reject even with paths=0, fw=0.
    three_col_lines: list[OCRLine] = []
    for i in range(16):
        y0 = 0.08 + i * 0.035
        y1 = y0 + 0.010
        three_col_lines.extend(
            [
                OCRLine(f"First column agency notice paragraph line {i:02d} text.", 1.0, OCRBox(0.05, y0, 0.30, y1)),
                OCRLine(f"Middle column agency summary paragraph line {i:02d} text.", 1.0, OCRBox(0.36, y0, 0.63, y1)),
                OCRLine(f"Third column regulatory commentary line {i:02d} text.", 1.0, OCRBox(0.68, y0, 0.94, y1)),
            ]
        )
    pa_3col = analyze_page_from_lines(three_col_lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(three_col_lines), pa_3col) is False

    # 6. Even ONE 3-cell row inside the body (rows[1:-1]) MUST reject.
    one_interior_3cell = list(base_lines)
    y_mid = 0.08 + 5 * 0.035
    one_interior_3cell = [ln for ln in one_interior_3cell if abs(ln.box.y0 - y_mid) > 0.005]
    one_interior_3cell.extend(
        [
            OCRLine("Left body cell text here.", 1.0, OCRBox(0.08, y_mid, 0.32, y_mid + 0.0076)),
            OCRLine("Mid table col", 1.0, OCRBox(0.40, y_mid, 0.56, y_mid + 0.0076)),
            OCRLine("Right body cell text here.", 1.0, OCRBox(0.64, y_mid, 0.92, y_mid + 0.0076)),
        ]
    )
    pa_one3 = analyze_page_from_lines(one_interior_3cell, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(one_interior_3cell), pa_one3) is False

    # 7. 3-cell top row sitting inside the page body (y1 > 0.15, not a running header) MUST reject.
    body_top3_lines = _make_2col_statute_lines(n_body_rows=14, line_height=0.010, top_header_y=0.22)
    pa_body_top3 = analyze_page_from_lines(body_top3_lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(body_top3_lines), pa_body_top3) is False

    # 8. Non-prose 2-column list (short labels/values in right column -> rp_ratio < 0.65) MUST reject.
    list_lines: list[OCRLine] = [
        OCRLine("Page 4", 1.0, OCRBox(0.10, 0.05, 0.18, 0.06)),
        OCRLine("DIRECTORY INDEX", 1.0, OCRBox(0.40, 0.05, 0.60, 0.06)),
        OCRLine("Part II", 1.0, OCRBox(0.80, 0.05, 0.90, 0.06)),
    ]
    for i in range(14):
        y0 = 0.10 + i * 0.04
        list_lines.append(
            OCRLine(f"Narrative description for regional facility office {i:02d}.", 1.0, OCRBox(0.08, y0, 0.45, y0 + 0.012))
        )
        list_lines.append(OCRLine(f"Code {i:02d}", 1.0, OCRBox(0.55, y0, 0.70, y0 + 0.012)))
    pa_list = analyze_page_from_lines(list_lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(list_lines), pa_list) is False

    # 9. 2-column dot-leader TOC (both dense and wide-spaced) MUST reject even with a handcrafted PageAnalysis.
    toc_2col = _make_2col_statute_lines(n_body_rows=12, line_height=0.010)
    for k in range(3, 9):
        ln = toc_2col[k]
        toc_2col[k] = OCRLine(f"Chapter section heading .  .  .  .  .  {100 + k}", ln.confidence, ln.box)
    assert _is_clean_two_column_native_prose(_make_page(toc_2col), base_pa) is False

    # 10. Formula row inside 2-column body MUST reject even with a handcrafted PageAnalysis.
    formula_2col = list(base_lines)
    formula_2col[10] = OCRLine("Given x_1 + y_2 = z_3 + alpha_0", 1.0, formula_2col[10].box)
    assert _is_clean_two_column_native_prose(_make_page(formula_2col), base_pa) is False


def test_tight_gutter_two_column_bypass_not_overridden_by_region_routing_splice(tmp_path: Path) -> None:
    """Clean 2-col prose with tight gutter (0.022 < 0.025) and inline currency stays native under region_routing=True."""
    # Place left column spanning [0.13, 0.52] and right column [0.54, 0.94] -> gutter=0.022 (< 0.025 in region_router),
    # with 3 inline `$50,000` citations so analyze_digital_pdf_splice returns "splice_tables" unless skipped via
    # `not two_col_bypassed`.
    spans: list[tuple[float, float, str, float]] = [
        (52, 754, "Page 12", 6.0),
        (235, 754, "TITLE 42 STATUTES", 6.0),
        (510, 754, "Sec. 1982", 6.0),
    ]
    for i in range(18):
        y = 716 - i * 18
        extra = f" cap ${(i + 1) * 50},000" if i < 3 else " standard legal"
        spans.append(
            (
                82,
                y,
                f"Left statutory clause {i:02d} governing{extra} equitable remedies under chapter rules.",
                6.0,
            )
        )
        spans.append(
            (
                331,
                y,
                f"Right historical commentary {i:02d} documenting statutory revisions and effective filing dates.",
                6.0,
            )
        )

    pdf_path = tmp_path / "tight_gutter_2col_region_routing.pdf"
    _write_positioned_pdf(pdf_path, [spans])

    extracted = extract_native_pdf_text(pdf_path)
    pa = analyze_page_from_lines(extracted[0].lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(extracted[0], pa) is True
    specs_raw, disp_raw = analyze_digital_pdf_splice(extracted[0])
    assert disp_raw == "splice_tables" and len(specs_raw) >= 1

    vision = _SpyVision(needs_vlm=True)
    ovis = _SpyOvis()
    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        strip_headers_footers=True,
        vision_ocr=vision,
        ovis_engine=ovis,
    ) as pipe:
        outs = pipe.ocr_pdf(pdf_path, dpi=120)

    assert len(outs) == 1
    assert outs[0].backend_used == "native"
    assert outs[0].metadata["native_reading_order_reordered"] is True
    assert vision.called_pages == []
    assert ovis.seen_pages == []
    assert ovis.crop_calls == 0


def test_underscore_divider_and_citation_rules_ignore_math_but_preserve_latex_subscripts(tmp_path: Path) -> None:
    """Repeated underscore rules (`____`) do not trigger formula_or_math, while single `_` subscripts still do."""
    # SCOTUS-style slip opinion with citation placeholder, legal 4-dot ellipsis, and two horizontal divider rules
    scotus_lines = [
        OCRLine("Cite as: 610 U. S. ____ (2026)", 1.0, OCRBox(0.38, 0.12, 0.62, 0.132)),
        OCRLine("Per Curiam", 1.0, OCRBox(0.45, 0.15, 0.55, 0.162)),
        OCRLine("SUPREME COURT OF THE UNITED STATES", 1.0, OCRBox(0.28, 0.19, 0.72, 0.205)),
        OCRLine("_________________", 1.0, OCRBox(0.44, 0.225, 0.56, 0.228)),
        OCRLine("APPLICATION FOR STAY OF PRELIMINARY INJUNCTION", 1.0, OCRBox(0.24, 0.242, 0.76, 0.254)),
        OCRLine("_________________", 1.0, OCRBox(0.44, 0.265, 0.56, 0.268)),
    ]
    for i in range(16):
        y0 = 0.30 + i * 0.03
        suffix = " relief applies. . . ." if i < 4 else " statutory standard applied by the Court."
        scotus_lines.append(
            OCRLine(
                f"Paragraph line {i:02d} explaining the procedural posture and{suffix}",
                1.0,
                OCRBox(0.14, y0, 0.86, y0 + 0.013),
            )
        )

    pa_native = analyze_page_from_lines(scotus_lines, None, 612, 792, native_text=True)
    pa_vision = analyze_page_from_lines(scotus_lines, None, 612, 792, native_text=False)
    assert pa_native.needs_vlm is False
    assert pa_native.escalation_reasons == ()
    assert pa_vision.needs_vlm is False
    assert pa_vision.escalation_reasons == ()
    assert not any(_row_is_formula_like([ln]) for ln in scotus_lines)

    # Python dunder identifiers (`__init__`, `__class__`) must not falsely trigger formula_or_math or blank_fill_form.
    code_lines = [
        OCRLine(f"def __init__(self, slot_{i}): return self.__class__", 1.0, OCRBox(0.10, 0.10 + i * 0.04, 0.85, 0.115 + i * 0.04))
        for i in range(8)
    ]
    pa_code = analyze_page_from_lines(code_lines, None, 612, 792, native_text=True)
    assert "formula_or_math" not in pa_code.escalation_reasons
    assert "blank_fill_form" not in pa_code.escalation_reasons

    # Genuine LaTeX single-underscore subscripts MUST still trigger formula_or_math on both native and Vision!
    latex_lines = [
        OCRLine("We evaluate the recurrence on indexed variables below.", 1.0, OCRBox(0.10, 0.10, 0.85, 0.12)),
        OCRLine("x_1 + y_2 = z_3 for all bounded sequences", 1.0, OCRBox(0.10, 0.16, 0.85, 0.18)),
        OCRLine("a_1 + b_1 = c_1 where k_0 denotes the baseline", 1.0, OCRBox(0.10, 0.22, 0.85, 0.24)),
        OCRLine("f(x_i) = g(t_i) + h(u_i) under standard norms", 1.0, OCRBox(0.10, 0.28, 0.85, 0.30)),
    ]
    assert "formula_or_math" in analyze_page_from_lines(latex_lines, None, 612, 792, native_text=True).escalation_reasons
    assert "formula_or_math" in analyze_page_from_lines(latex_lines, None, 612, 792, native_text=False).escalation_reasons
    assert _row_is_formula_like([latex_lines[1]]) is True

    # End-to-end born-digital PDF with citation underscore blank & divider rules stays on Tier-0 native bypass!
    spans: list[tuple[float, float, str, float]] = [
        (220, 700, "Cite as: 610 U. S. ____ (2026)", 10),
        (260, 675, "_________________", 10),
        (260, 650, "_________________", 10),
    ]
    for i in range(12):
        spans.append(
            (72, 610 - i * 16, f"Opinion paragraph line {i:02d} addressing jurisdiction and equitable relief.", 10)
        )
    pdf_path = tmp_path / "scotus_underscore_opinion.pdf"
    _write_positioned_pdf(pdf_path, [spans])

    vision = _SpyVision(needs_vlm=True)
    ovis = _SpyOvis()
    with FastOCR(backend="auto", strip_headers_footers=True, vision_ocr=vision, ovis_engine=ovis) as pipe:
        outs = pipe.ocr_pdf(pdf_path, dpi=120)

    assert len(outs) == 1
    assert outs[0].backend_used == "native"
    assert outs[0].metadata["native_reading_order_reordered"] is False
    assert "610 U. S. ____ (2026)" in outs[0].text
    assert vision.called_pages == []
    assert ovis.seen_pages == []


def test_blank_fill_in_forms_and_dot_leader_tocs_stay_escalated_including_region_routing_splice(tmp_path: Path) -> None:
    """Underscore forms (incl. label-less checkboxes) & dot-leader TOCs (incl. wide-spaced) never bypass or splice."""
    # 1. Inline fill-in form (3+ labeled blank bands)
    inline_form = [
        OCRLine("APPLICANT REGISTRATION FORM", 1.0, OCRBox(0.25, 0.08, 0.75, 0.10)),
        OCRLine("Full Legal Name: ______________________________", 1.0, OCRBox(0.10, 0.16, 0.85, 0.18)),
        OCRLine("Street Address: _______________________________", 1.0, OCRBox(0.10, 0.22, 0.85, 0.24)),
        OCRLine("Telephone Number: _____________________________", 1.0, OCRBox(0.10, 0.28, 0.85, 0.30)),
        OCRLine("Authorized Signature: _________________________", 1.0, OCRBox(0.10, 0.34, 0.85, 0.36)),
    ]
    pa_inline = analyze_page_from_lines(inline_form, None, 612, 792, native_text=True)
    assert pa_inline.needs_vlm is True
    assert "blank_fill_form" in pa_inline.escalation_reasons
    assert "formula_or_math" not in pa_inline.escalation_reasons

    # 2. Multi-blank single-row header form (1 band, 3+ blanks, e.g. exam/conference intake strips)
    multi_blank_form = [
        OCRLine("Name: _______________  Candidate ID: ___________  Seat: ________", 1.0, OCRBox(0.08, 0.12, 0.92, 0.14)),
        OCRLine("Answer all questions cleanly in the spaces provided below.", 1.0, OCRBox(0.08, 0.26, 0.88, 0.28)),
    ]
    pa_multi = analyze_page_from_lines(multi_blank_form, None, 612, 792, native_text=True)
    assert "blank_fill_form" in pa_multi.escalation_reasons

    # 3. Labeled checkbox + blank form AND label-less checkbox blank rows (`☐ ______________` x2)
    checkbox_form = [
        OCRLine("☐ Supplemental Statement for the period ending ______________", 1.0, OCRBox(0.10, 0.20, 0.88, 0.22)),
        OCRLine("☐ Other purpose (specify): _________________________________", 1.0, OCRBox(0.10, 0.26, 0.88, 0.28)),
        OCRLine("Complete and sign the certification section below.", 1.0, OCRBox(0.10, 0.34, 0.85, 0.36)),
    ]
    assert "blank_fill_form" in analyze_page_from_lines(checkbox_form, None, 612, 792, native_text=True).escalation_reasons

    labelless_checkbox_form = [
        OCRLine("Select all applicable attachments below.", 1.0, OCRBox(0.10, 0.12, 0.80, 0.14)),
        OCRLine("☐ ______________________________", 1.0, OCRBox(0.10, 0.20, 0.72, 0.22)),
        OCRLine("☐ ______________________________", 1.0, OCRBox(0.10, 0.26, 0.72, 0.28)),
        OCRLine("Return completed packet to the administrative office.", 1.0, OCRBox(0.10, 0.34, 0.85, 0.36)),
    ]
    pa_labelless_chk = analyze_page_from_lines(labelless_checkbox_form, None, 612, 792, native_text=True)
    assert "blank_fill_form" in pa_labelless_chk.escalation_reasons
    assert "formula_or_math" not in pa_labelless_chk.escalation_reasons

    # 4. Stacked standalone blank-line form (4+ blank underscore lines alternating with labels)
    stacked_form = [
        OCRLine("Applicant Name", 1.0, OCRBox(0.10, 0.10, 0.35, 0.115)),
        OCRLine("______________________________", 1.0, OCRBox(0.10, 0.13, 0.80, 0.145)),
        OCRLine("Mailing Address", 1.0, OCRBox(0.10, 0.18, 0.35, 0.195)),
        OCRLine("______________________________", 1.0, OCRBox(0.10, 0.21, 0.80, 0.225)),
        OCRLine("Employer Identification", 1.0, OCRBox(0.10, 0.26, 0.42, 0.275)),
        OCRLine("______________________________", 1.0, OCRBox(0.10, 0.29, 0.80, 0.305)),
        OCRLine("Authorized Signature", 1.0, OCRBox(0.10, 0.34, 0.40, 0.355)),
        OCRLine("______________________________", 1.0, OCRBox(0.10, 0.37, 0.80, 0.385)),
    ]
    assert "blank_fill_form" in analyze_page_from_lines(stacked_form, None, 612, 792, native_text=True).escalation_reasons

    # 5. Dense AND multi-space dot-leader TOC pages (mirrors olmocr b08d6039 and wide-spaced TOCs)
    toc_lines = [
        OCRLine("Table of Contents", 1.0, OCRBox(0.40, 0.06, 0.60, 0.075)),
        OCRLine("__ ________________________________________________________________", 1.0, OCRBox(0.10, 0.085, 0.88, 0.090)),
        OCRLine("14.1 Overview .  .  .  .  .  .  .  .  .  223", 1.0, OCRBox(0.10, 0.14, 0.88, 0.155)),
        OCRLine("14.2 Peer Effects .  .  .  .  .  .  .  .  224", 1.0, OCRBox(0.10, 0.17, 0.88, 0.185)),
        OCRLine("14.3 Sociocultural Factors .  .  .  .  .  225", 1.0, OCRBox(0.10, 0.20, 0.88, 0.215)),
        OCRLine("14.4 Appendix and Index .............................................. 261", 1.0, OCRBox(0.10, 0.23, 0.88, 0.245)),
    ]
    pa_toc = analyze_page_from_lines(toc_lines, None, 612, 792, native_text=True)
    assert pa_toc.needs_vlm is True
    assert "dot_leader_toc" in pa_toc.escalation_reasons
    assert "formula_or_math" not in pa_toc.escalation_reasons

    # 6. Vision-path extract_escalation_regions MUST decline blank_fill_form and dot_leader_toc
    #    even when a compact 3-row embedded fee table is present on the page!
    form_plus_fee_lines = [
        OCRLine("APPLICANT REGISTRATION AND FEE SCHEDULE FORM", 0.99, OCRBox(0.10, 0.06, 0.85, 0.08)),
        OCRLine("Full Legal Name: ______________________________", 0.99, OCRBox(0.10, 0.12, 0.85, 0.14)),
        OCRLine("Street Address: _______________________________", 0.99, OCRBox(0.10, 0.16, 0.85, 0.18)),
        OCRLine("Authorized Signature: _________________________", 0.99, OCRBox(0.10, 0.20, 0.85, 0.22)),
        OCRLine("Please review the statutory filing schedule summarized below.", 0.99, OCRBox(0.10, 0.28, 0.85, 0.30)),
        OCRLine("Standard application processing applies to all submissions.", 0.99, OCRBox(0.10, 0.32, 0.85, 0.34)),
        OCRLine("Item", 0.99, OCRBox(0.10, 0.42, 0.25, 0.44)),
        OCRLine("Fee", 0.99, OCRBox(0.45, 0.42, 0.58, 0.44)),
        OCRLine("Code", 0.99, OCRBox(0.75, 0.42, 0.88, 0.44)),
        OCRLine("Initial Filing", 0.99, OCRBox(0.10, 0.46, 0.32, 0.48)),
        OCRLine("$250.00", 0.99, OCRBox(0.45, 0.46, 0.58, 0.48)),
        OCRLine("F-101", 0.99, OCRBox(0.75, 0.46, 0.88, 0.48)),
        OCRLine("Amendment Fee", 0.99, OCRBox(0.10, 0.50, 0.34, 0.52)),
        OCRLine("$125.00", 0.99, OCRBox(0.45, 0.50, 0.58, 0.52)),
        OCRLine("F-102", 0.99, OCRBox(0.75, 0.50, 0.88, 0.52)),
        OCRLine("All checks must be made payable to the Treasury account.", 0.99, OCRBox(0.10, 0.62, 0.85, 0.64)),
    ]
    pa_form_fee = analyze_page_from_lines(form_plus_fee_lines, None, 1000, 1400, native_text=False)
    assert "blank_fill_form" in pa_form_fee.escalation_reasons
    vis_form_fee = OCRResult(
        text="form",
        raw_text="form",
        backend_used="apple-vision:accurate:b3",
        page_index=0,
        lines=tuple(form_plus_fee_lines),
        analysis=pa_form_fee,
    )
    segs_form, ok_form = extract_escalation_regions(vis_form_fee, (1000, 1400))
    assert ok_form is False and segs_form == []

    toc_plus_3span_lines = [
        OCRLine("Table of Contents", 0.99, OCRBox(0.38, 0.06, 0.62, 0.08)),
        OCRLine("14.1 Overview ........................................................ 223", 0.99, OCRBox(0.10, 0.14, 0.88, 0.16)),
        OCRLine("14.2 Peer Effects .................................................... 224", 0.99, OCRBox(0.10, 0.18, 0.88, 0.20)),
        OCRLine("14.3 Sociocultural Factors ........................................... 225", 0.99, OCRBox(0.10, 0.22, 0.88, 0.24)),
        OCRLine("This index summarizes supplemental chapters and reference tables.", 0.99, OCRBox(0.10, 0.30, 0.86, 0.32)),
        OCRLine("Section", 0.99, OCRBox(0.10, 0.42, 0.24, 0.44)),
        OCRLine("Topic", 0.99, OCRBox(0.42, 0.42, 0.58, 0.44)),
        OCRLine("Page", 0.99, OCRBox(0.76, 0.42, 0.88, 0.44)),
        OCRLine("Appendix A", 0.99, OCRBox(0.10, 0.46, 0.28, 0.48)),
        OCRLine("Tables", 0.99, OCRBox(0.42, 0.46, 0.58, 0.48)),
        OCRLine("261", 0.99, OCRBox(0.76, 0.46, 0.88, 0.48)),
        OCRLine("Appendix B", 0.99, OCRBox(0.10, 0.50, 0.28, 0.52)),
        OCRLine("Index", 0.99, OCRBox(0.42, 0.50, 0.58, 0.52)),
        OCRLine("275", 0.99, OCRBox(0.76, 0.50, 0.88, 0.52)),
    ]
    pa_toc_3span = analyze_page_from_lines(toc_plus_3span_lines, None, 1000, 1400, native_text=False)
    assert "dot_leader_toc" in pa_toc_3span.escalation_reasons
    vis_toc_3span = OCRResult(
        text="toc",
        raw_text="toc",
        backend_used="apple-vision:accurate:b3",
        page_index=1,
        lines=tuple(toc_plus_3span_lines),
        analysis=pa_toc_3span,
    )
    segs_toc, ok_toc = extract_escalation_regions(vis_toc_3span, (1000, 1400))
    assert ok_toc is False and segs_toc == []

    # 7. End-to-end digital PDF ocr_pdf (region_routing=False AND region_routing=True):
    #    a blank form + small 3-row embedded fee table AND a dot-leader TOC + 3-span rows
    #    MUST escalate full-page to VLM (NEVER native bypass, NEVER hybrid splice_tables!).
    form_fee_spans = [
        (72, 740, "APPLICANT REGISTRATION AND FEE SCHEDULE", 11),
        (72, 708, "Full Legal Name: ______________________________", 10),
        (72, 682, "Street Address: _______________________________", 10),
        (72, 656, "Authorized Signature: _________________________", 10),
        (72, 620, "Please review the statutory filing schedule summarized in the table below.", 10),
        (72, 600, "Standard administrative review applies to every submitted registration packet.", 10),
        (72, 560, "Item", 10),
        (260, 560, "Fee", 10),
        (430, 560, "Code", 10),
        (72, 536, "Initial Filing", 10),
        (260, 536, "$250.00", 10),
        (430, 536, "F-101", 10),
        (72, 512, "Amendment Fee", 10),
        (260, 512, "$125.00", 10),
        (430, 512, "F-102", 10),
        (72, 468, "Certification: I declare under penalty of perjury that all fields above are true and complete.", 10),
    ]
    toc_3span_spans = [
        (240, 740, "Table of Contents", 12),
        (72, 720, "__ __________________________________________________________", 10),
        (72, 684, "14.1 Overview .............................................. 223", 10),
        (72, 664, "14.2 Peer Effects .......................................... 224", 10),
        (72, 644, "14.3 Sociocultural Factors ................................. 225", 10),
        (72, 604, "Supplemental reference sections and index tables are summarized below.", 10),
        (72, 584, "Every listed appendix includes corresponding page coordinates for review.", 10),
        (72, 540, "Section", 10),
        (250, 540, "Topic", 10),
        (440, 540, "Page", 10),
        (72, 516, "Appendix A", 10),
        (250, 516, "Tables", 10),
        (440, 516, "261", 10),
        (72, 492, "Appendix B", 10),
        (250, 492, "Index", 10),
        (440, 492, "275", 10),
    ]
    pdf_path = tmp_path / "form_fee_and_toc_3span.pdf"
    _write_positioned_pdf(pdf_path, [form_fee_spans, toc_3span_spans])

    # Confirm raw analyze_digital_pdf_splice WOULD have returned "splice_tables" on both pages without our P1-3 guard!
    ext_ft = extract_native_pdf_text(pdf_path)
    assert analyze_digital_pdf_splice(ext_ft[0])[1] == "splice_tables"
    assert analyze_digital_pdf_splice(ext_ft[1])[1] == "splice_tables"

    for region_routing in (False, True):
        vision = _SpyVision(needs_vlm=True)
        ovis = _SpyOvis()
        with AutoOCRPipeline(
            backend="auto",
            region_routing=region_routing,
            vision_ocr=vision,
            ovis_engine=ovis,
        ) as pipe:
            outs = pipe.ocr_pdf(pdf_path, dpi=100)
        assert [r.backend_used for r in outs] == ["ovis:stub", "ovis:stub"]
        assert vision.called_pages == [0, 1]
        assert ovis.seen_pages == [0, 1]
        assert ovis.crop_calls == 0
