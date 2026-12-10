"""Pure-CPU unit and regression tests for clean 2-col prose bypass & underscore rule math fix (`fs-42jv`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from fast_ocr.apple_vision import analyze_page_from_lines
from fast_ocr.pipeline import (
    AutoOCRPipeline,
    FastOCR,
    _is_clean_two_column_native_prose,
)
from fast_ocr.preprocess import RenderedPDFPage, extract_native_pdf_text
from fast_ocr.region_router import _row_is_formula_like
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
    n_body_rows: int = 16,
    line_height: float = 0.0076,
    include_top_3part_header: bool = True,
    top_header_y: float = 0.048,
    include_bot_3part_footer: bool = False,
    bot_footer_y: float = 0.92,
    currency_rows: int = 0,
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
                OCRBox(0.08, y0, 0.45, y1),
            )
        )
        lines.append(
            OCRLine(
                f"Right editorial explanation note {i:02d} summarizing historical amendments and effective dates.",
                1.0,
                OCRBox(0.55, y0, 0.92, y1),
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

    def ocr_images(
        self,
        sources: list[object],
        *,
        page_indices: list[int] | None = None,
        **_kwargs: Any,
    ) -> list[OCRResult]:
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


def test_two_column_body_band_bypass_positive_header_footer_small_font_and_currency() -> None:
    """Clean 2-col prose with 3-part header/footer, small font, and <=4 inline currency citations passes."""
    lines = _make_2col_statute_lines(n_body_rows=16, line_height=0.0076, currency_rows=4)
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


def test_two_column_bypass_end_to_end_ocr_pdf_reordering(tmp_path: Path) -> None:
    """End-to-end ocr_pdf bypasses 2-col prose with 3-part header & tiny font in exact XY-cut reading order."""
    spans: list[tuple[float, float, str, float]] = [
        (52, 754, "Page 9", 6.0),
        (235, 754, "TITLE 45 RAILROADS", 6.0),
        (510, 754, "Sec. 151", 6.0),
    ]
    # Interleave left and right column spans in PDF content stream to prove XY-cut reorders them cleanly.
    for i in range(18):
        y = 720 - i * 16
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

    pdf_path = tmp_path / "uscode_like_2col.pdf"
    _write_positioned_pdf(pdf_path, [spans])

    extracted = extract_native_pdf_text(pdf_path)
    pa = analyze_page_from_lines(extracted[0].lines, None, 612, 792, native_text=True)
    assert pa.estimated_columns == 3
    assert "multi_column_table" in pa.escalation_reasons
    assert "tiny_font_scan" in pa.escalation_reasons

    vision = _SpyVision(needs_vlm=True)
    ovis = _SpyOvis()
    with FastOCR(backend="auto", strip_headers_footers=False, vision_ocr=vision, ovis_engine=ovis) as pipe:
        outs = pipe.ocr_pdf(pdf_path, dpi=120)

    assert len(outs) == 1
    res = outs[0]
    assert res.backend_used == "native"
    assert res.metadata["native_reading_order_reordered"] is True
    assert res.metadata["native_estimated_columns"] == 3
    assert vision.called_pages == []
    assert ovis.seen_pages == []
    # Full left column must precede right column in reading order.
    assert res.text.index("Left statutory clause number 00") < res.text.index("Left statutory clause number 17")
    assert res.text.index("Left statutory clause number 17") < res.text.index("Right historical note entry 00")
    assert res.text.index("Right historical note entry 00") < res.text.index("Right historical note entry 17")


def test_two_column_bypass_negative_guards_tables_3col_vectors_and_non_prose() -> None:
    """Verify strict rejection of 3-col body tables, edge body 3-cell rows, digits/currency, vectors, TOCs, lists."""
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

    # 4. 3-column interior body rows (Federal Register-like 3-col prose) MUST reject even with paths=0, fw=0.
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

    # 5. Even ONE 3-cell row inside the body (rows[1:-1]) MUST reject.
    one_interior_3cell = list(base_lines)
    # Insert a middle cell into interior body row 5 (same y0 as row 5: 0.08 + 5 * 0.035 = 0.255)
    y_mid = 0.08 + 5 * 0.035
    one_interior_3cell = [
        ln
        for ln in one_interior_3cell
        if abs(ln.box.y0 - y_mid) > 0.005
    ]
    one_interior_3cell.extend(
        [
            OCRLine("Left body cell text here.", 1.0, OCRBox(0.08, y_mid, 0.32, y_mid + 0.0076)),
            OCRLine("Mid table col", 1.0, OCRBox(0.40, y_mid, 0.56, y_mid + 0.0076)),
            OCRLine("Right body cell text here.", 1.0, OCRBox(0.64, y_mid, 0.92, y_mid + 0.0076)),
        ]
    )
    pa_one3 = analyze_page_from_lines(one_interior_3cell, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(one_interior_3cell), pa_one3) is False

    # 6. 3-cell top row sitting inside the page body (y1 > 0.15, not a running header) MUST reject.
    body_top3_lines = _make_2col_statute_lines(n_body_rows=14, line_height=0.010, top_header_y=0.22)
    pa_body_top3 = analyze_page_from_lines(body_top3_lines, None, 612, 792, native_text=True)
    assert _is_clean_two_column_native_prose(_make_page(body_top3_lines), pa_body_top3) is False

    # 7. Non-prose 2-column list (short labels/values in right column -> rp_ratio < 0.65) MUST reject.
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

    # 8. 2-column dot-leader TOC MUST reject even with a handcrafted PageAnalysis.
    toc_2col = _make_2col_statute_lines(n_body_rows=12, line_height=0.010)
    for k in range(3, 9):
        ln = toc_2col[k]
        toc_2col[k] = OCRLine(f"Chapter section heading .......... {100 + k}", ln.confidence, ln.box)
    assert _is_clean_two_column_native_prose(_make_page(toc_2col), base_pa) is False

    # 9. Formula row inside 2-column body MUST reject even with a handcrafted PageAnalysis.
    formula_2col = list(base_lines)
    formula_2col[10] = OCRLine("Given x_1 + y_2 = z_3 + alpha_0", 1.0, formula_2col[10].box)
    assert _is_clean_two_column_native_prose(_make_page(formula_2col), base_pa) is False


def test_underscore_divider_and_citation_rules_ignore_math_but_preserve_latex_subscripts(tmp_path: Path) -> None:
    """Repeated underscore rules (`____`) do not trigger formula_or_math, while single `_` subscripts still do."""
    # SCOTUS-style slip opinion with citation placeholder + two horizontal underscore divider rules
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
        scotus_lines.append(
            OCRLine(
                f"Paragraph line {i:02d} explaining the procedural posture and statutory standard applied by the Court.",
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

    # Python dunder identifiers (`__init__`, `__name__`) must not falsely trigger formula_or_math or blank_fill_form.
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


def test_blank_fill_in_forms_and_dot_leader_tocs_stay_escalated_end_to_end(tmp_path: Path) -> None:
    """Underscore-heavy blank forms (fw=0, paths=0) and dot-leader TOCs must NEVER bypass Tier-0."""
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

    # 3. Checkbox + blank form (2+ checkbox blank bands, like VRDU / PCT forms)
    checkbox_form = [
        OCRLine("☐ Supplemental Statement for the period ending ______________", 1.0, OCRBox(0.10, 0.20, 0.88, 0.22)),
        OCRLine("☐ Other purpose (specify): _________________________________", 1.0, OCRBox(0.10, 0.26, 0.88, 0.28)),
        OCRLine("Complete and sign the certification section below.", 1.0, OCRBox(0.10, 0.34, 0.85, 0.36)),
    ]
    pa_chk = analyze_page_from_lines(checkbox_form, None, 612, 792, native_text=True)
    assert "blank_fill_form" in pa_chk.escalation_reasons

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
    pa_stacked = analyze_page_from_lines(stacked_form, None, 612, 792, native_text=True)
    assert "blank_fill_form" in pa_stacked.escalation_reasons

    # 5. Dot-leader TOC page with top underscore rule (mirrors olmocr b08d6039) MUST escalate with dot_leader_toc!
    toc_lines = [
        OCRLine("Table of Contents", 1.0, OCRBox(0.40, 0.06, 0.60, 0.075)),
        OCRLine("__ ________________________________________________________________", 1.0, OCRBox(0.10, 0.085, 0.88, 0.090)),
        OCRLine("14.1 Overview ........................................................ 223", 1.0, OCRBox(0.10, 0.14, 0.88, 0.155)),
        OCRLine("14.2 Peer Effects .................................................... 224", 1.0, OCRBox(0.10, 0.17, 0.88, 0.185)),
        OCRLine("14.3 Sociocultural Factors ........................................... 225", 1.0, OCRBox(0.10, 0.20, 0.88, 0.215)),
        OCRLine("14.4 Appendix and Index .............................................. 261", 1.0, OCRBox(0.10, 0.23, 0.88, 0.245)),
    ]
    pa_toc = analyze_page_from_lines(toc_lines, None, 612, 792, native_text=True)
    assert pa_toc.needs_vlm is True
    assert "dot_leader_toc" in pa_toc.escalation_reasons
    assert "formula_or_math" not in pa_toc.escalation_reasons

    # 6. End-to-end ocr_pdf (both default and region_routing=True): neither blank form nor dot-leader TOC bypasses Tier-0!
    form_spans = [
        (72, 720, "APPLICANT REGISTRATION FORM", 12),
        (72, 680, "Full Legal Name: ______________________________", 10),
        (72, 650, "Street Address: _______________________________", 10),
        (72, 620, "Telephone Number: _____________________________", 10),
        (72, 590, "Authorized Signature: _________________________", 10),
        (72, 550, "Certification: I declare under penalty of perjury that all fields above are true and complete.", 10),
    ]
    toc_spans = [
        (240, 740, "Table of Contents", 12),
        (72, 720, "__ __________________________________________________________", 10),
        (72, 680, "14.1 Overview .............................................. 223", 10),
        (72, 660, "14.2 Peer Effects .......................................... 224", 10),
        (72, 640, "14.3 Sociocultural Factors ................................. 225", 10),
        (72, 620, "14.4 Appendix and Index .................................... 261", 10),
    ]
    pdf_path = tmp_path / "form_and_toc.pdf"
    _write_positioned_pdf(pdf_path, [form_spans, toc_spans])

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
