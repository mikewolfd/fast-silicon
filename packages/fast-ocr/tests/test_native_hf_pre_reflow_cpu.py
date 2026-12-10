"""Pure-CPU unit and regression tests for pre-reflow native header/footer stripping, short-page split headers, and 0x02 line parity (fs-ohbe)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fast_ocr import AutoOCRPipeline, FastOCR, strip_running_headers_footers
from fast_ocr.pipeline import _format_native_pdf_markdown, _reconstruct_ordered_native_text
from fast_ocr.preprocess import (
    RenderedPDFPage,
    _extract_spatial_hf_candidates,
    _matches_spatial_candidate,
    _norm_hf_cmp,
    count_control_garble_chars,
    extract_native_pdf_lines,
    extract_native_pdf_text,
    strip_invisible,
)
from fast_ocr.types import OCRBox, OCRLine


def _write_positioned_pdf(out_pdf: Path, spans: list[tuple[float, float, str, float]]) -> None:
    """Write a minimal single-page born-digital PDF with positioned Helvetica text spans."""
    ops: list[str] = []
    for x, y, text, size in spans:
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /F1 {size:g} Tf {x:g} {y:g} Td ({esc}) Tj ET")
    stream = "\n".join(ops).encode("latin1")
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>\nendobj\n"
        ),
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1") + stream + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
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


def _make_native_page(native_text: str, lines: tuple[OCRLine, ...]) -> RenderedPDFPage:
    return RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text=native_text,
        native_char_count=len(native_text.replace(" ", "")),
        native_garbled_ratio=0.0,
        image=None,
        lines=lines,
    )


def test_pre_reflow_strips_running_header_before_paragraph_merge() -> None:
    """Running headers immediately followed by body prose must strip before paragraph reflow glues them together."""
    lines = (
        OCRLine("Programs of Graduate Study in the Basic Biological Sciences", 1.0, OCRBox(0.43, 0.055, 0.87, 0.066)),
        OCRLine("1", 1.0, OCRBox(0.92, 0.056, 0.93, 0.063)),
        OCRLine("The Division of the Biological Sciences offers graduate programs leading to the Ph.D.", 1.0, OCRBox(0.09, 0.18, 0.88, 0.191)),
        OCRLine("Graduate curricula span core biology departments and research tracks.", 1.0, OCRBox(0.09, 0.20, 0.84, 0.211)),
        OCRLine("Students complete coursework and original laboratory dissertation research.", 1.0, OCRBox(0.09, 0.22, 0.86, 0.231)),
        OCRLine("Admissions decisions are communicated by the graduate affairs office.", 1.0, OCRBox(0.09, 0.88, 0.82, 0.891)),
    )
    native_text = (
        "Programs of Graduate Study in the Basic Biological Sciences 1\n"
        "The Division of the Biological Sciences offers graduate programs leading to the Ph.D.\n"
        "Graduate curricula span core biology departments and research tracks.\n"
        "Students complete coursework and original laboratory dissertation research.\n"
        "Admissions decisions are communicated by the graduate affairs office."
    )
    page = _make_native_page(native_text, lines)

    pipe_strip = FastOCR(backend="auto", strip_headers_footers=True)
    res_strip = pipe_strip._build_native_result(page, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "Programs of Graduate Study in the Basic Biological Sciences" not in res_strip.text
    assert res_strip.text.startswith("The Division of the Biological Sciences offers graduate programs")
    assert res_strip.metadata["stripped_furniture"] == [
        "Programs of Graduate Study in the Basic Biological Sciences 1"
    ]
    # Unstripped raw_text stays preserved for downstream packet-boundary detection.
    assert "Programs of Graduate Study in the Basic Biological Sciences 1" in res_strip.raw_text

    # strip_headers_footers=False strictly preserves existing behavior and omits stripped_furniture.
    pipe_keep = FastOCR(backend="auto", strip_headers_footers=False)
    res_keep = pipe_keep._build_native_result(page, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "Programs of Graduate Study in the Basic Biological Sciences 1" in res_keep.text
    assert "stripped_furniture" not in res_keep.metadata


def test_pre_reflow_short_chapter_end_page_strips_split_header_without_collapse(tmp_path: Path) -> None:
    """Short chapter-end pages (span_y < 0.20) must detect split headers and strip via spatial matching before reflow."""
    # Mirrors 2f6acb03_page_8 geometry: span_y ~ 0.108, split header ('164' | 'Adam A. Z YCH'), gap ~ 2.6 * med_h.
    # Also exercises PDFium small-caps kerning mismatch ('Adam A. Z YCH' in lines vs 'Adam A. ZYCH' in native_text).
    short_lines = (
        OCRLine("164", 1.0, OCRBox(0.180, 0.138, 0.201, 0.145)),
        OCRLine("Adam A. Z YCH", 1.0, OCRBox(0.454, 0.138, 0.547, 0.145)),
        OCRLine("tal, social, cultural and educational needs of the outgoing generation, the current model of the univer-", 1.0, OCRBox(0.179, 0.171, 0.821, 0.181)),
        OCRLine("sity of the third age requires far-reaching changes and reforms, especially the spread of this idea on the", 1.0, OCRBox(0.179, 0.184, 0.821, 0.194)),
        OCRLine("European scale and a comprehensive programme and organization in order to satisfy such important", 1.0, OCRBox(0.179, 0.198, 0.822, 0.207)),
        OCRLine("human desires as the need to make sense of life, the need of self-realization, creativity, doing good and", 1.0, OCRBox(0.179, 0.211, 0.822, 0.220)),
        OCRLine("living an authentic, not simulated life, regardless old age, which is often seen as a painful shadow in", 1.0, OCRBox(0.179, 0.224, 0.822, 0.233)),
        OCRLine("arduous everyday reality.", 1.0, OCRBox(0.179, 0.237, 0.332, 0.246)),
    )
    top_cands, bot_cands = _extract_spatial_hf_candidates(short_lines)
    assert "164" in top_cands
    assert "adam a z ych" in top_cands
    assert "164 adam a z ych" in top_cands
    assert bot_cands == set()
    # Explicitly verify spatial candidate matching handles small-caps kerning parity directly.
    assert _matches_spatial_candidate(_norm_hf_cmp("164 Adam A. ZYCH"), top_cands)

    native_text = (
        "164 Adam A. ZYCH\n"
        "tal, social, cultural and educational needs of the outgoing generation, the current model of the univer-\n"
        "sity of the third age requires far-reaching changes and reforms, especially the spread of this idea on the\n"
        "European scale and a comprehensive programme and organization in order to satisfy such important\n"
        "human desires as the need to make sense of life, the need of self-realization, creativity, doing good and\n"
        "living an authentic, not simulated life, regardless old age, which is often seen as a painful shadow in\n"
        "arduous everyday reality."
    )
    page = _make_native_page(native_text, short_lines)
    pipe_strip = FastOCR(backend="auto", strip_headers_footers=True)
    res_strip = pipe_strip._build_native_result(page, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "164" not in res_strip.text[:20]
    assert "Adam A. ZYCH" not in res_strip.text
    assert res_strip.text.startswith("tal, social, cultural and educational needs")
    assert "university of the third age" in res_strip.text
    assert res_strip.metadata["stripped_furniture"] == ["164 Adam A. ZYCH"]

    # Low page number + mixed-case header on a short page relies strictly on spatial detection (not text-only rules)
    # and must strip end-to-end through both strip_running_headers_footers and _build_native_result.
    low_num_lines = (
        OCRLine("8", 1.0, OCRBox(0.12, 0.10, 0.14, 0.11)),
        OCRLine("Chapter Four", 1.0, OCRBox(0.44, 0.10, 0.58, 0.11)),
        OCRLine("Concluding observations confirm stable performance across all cohorts.", 1.0, OCRBox(0.12, 0.132, 0.84, 0.142)),
        OCRLine("Further longitudinal trials will examine seasonal variance in detail.", 1.0, OCRBox(0.12, 0.146, 0.82, 0.156)),
        OCRLine("Complete laboratory notebooks are archived with the study protocol.", 1.0, OCRBox(0.12, 0.160, 0.80, 0.170)),
    )
    top_low, _ = _extract_spatial_hf_candidates(low_num_lines)
    assert "8 chapter four" in top_low
    low_text = (
        "8 Chapter Four\n"
        "Concluding observations confirm stable performance across all cohorts.\n"
        "Further longitudinal trials will examine seasonal variance in detail.\n"
        "Complete laboratory notebooks are archived with the study protocol."
    )
    stripped_low = strip_running_headers_footers(low_text, vision_lines=low_num_lines)
    assert "Chapter Four" not in stripped_low
    assert stripped_low.startswith("Concluding observations confirm")
    res_low = pipe_strip._build_native_result(
        _make_native_page(low_text, low_num_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "Chapter Four" not in res_low.text
    assert res_low.text.startswith("Concluding observations confirm")
    assert res_low.metadata["stripped_furniture"] == ["8 Chapter Four"]

    # End-to-end born-digital PDF with short chapter-end layout through AutoOCRPipeline.ocr_pdf (zero GPU).
    pdf_path = tmp_path / "short_chapter_end.pdf"
    _write_positioned_pdf(
        pdf_path,
        [
            (90, 680, "164", 9),
            (270, 680, "Adam A. ZYCH", 9),
            (90, 646, "Concluding remarks summarize the empirical measurements obtained in phase two.", 10),
            (90, 632, "Independent replications reproduced the baseline calibration within tolerance.", 10),
            (90, 618, "Remaining archival tables are filed in the supplemental technical appendix.", 10),
            (90, 604, "All instrument logs passed final quality review.", 10),
        ],
    )
    with AutoOCRPipeline(backend="auto", strip_headers_footers=True) as pipe_on:
        out_on = pipe_on.ocr_pdf(pdf_path, dpi=120)
    assert len(out_on) == 1
    assert out_on[0].backend_used == "native"
    assert "Adam A. ZYCH" not in out_on[0].text
    assert "164" not in out_on[0].text[:15]
    assert "Concluding remarks summarize" in out_on[0].text
    assert out_on[0].metadata.get("stripped_furniture")

    with AutoOCRPipeline(backend="auto", strip_headers_footers=False) as pipe_off:
        out_off = pipe_off.ocr_pdf(pdf_path, dpi=120)
    assert len(out_off) == 1
    assert "Adam A. ZYCH" in out_off[0].text
    assert "stripped_furniture" not in out_off[0].metadata


def test_short_page_and_spatial_veto_guards_end_to_end() -> None:
    """Spatial veto + tightened short-page guards must preserve short blocks, dated memos, display titles, and 2-col tables."""
    pipe = FastOCR(backend="auto", strip_headers_footers=True)

    def _assert_untouched(text: str, lines: tuple[OCRLine, ...], must_keep: str) -> None:
        assert _extract_spatial_hf_candidates(lines) == (set(), set())
        dropped_direct: list[str] = []
        out_direct = strip_running_headers_footers(text, vision_lines=lines, dropped=dropped_direct)
        assert out_direct == text
        assert dropped_direct == []
        res = pipe._build_native_result(
            _make_native_page(text, lines),
            output_format="markdown",
            table_mode="hybrid",
            inspect_ms=0.0,
        )
        assert must_keep in res.text
        assert "stripped_furniture" not in res.metadata

    # 1. Normal single-span title above short body block.
    normal_short_lines = (
        OCRLine("Annual Summary", 1.0, OCRBox(0.35, 0.10, 0.65, 0.112)),
        OCRLine("First body line detailing laboratory equipment inspection outcomes.", 1.0, OCRBox(0.10, 0.145, 0.85, 0.155)),
        OCRLine("Second body line confirming compliance with acoustic noise limits.", 1.0, OCRBox(0.10, 0.160, 0.84, 0.170)),
        OCRLine("Third body line documenting sensor drift across temperature cycles.", 1.0, OCRBox(0.10, 0.175, 0.82, 0.185)),
        OCRLine("Fourth body line closing the summary note.", 1.0, OCRBox(0.10, 0.190, 0.55, 0.200)),
    )
    _assert_untouched(
        "\n".join(ln.text for ln in normal_short_lines),
        normal_short_lines,
        "Annual Summary",
    )

    # 2. tight_gap: split header with gap < 1.5 * med_h must NOT strip in _extract_spatial_hf_candidates,
    #    strip_running_headers_footers, or _build_native_result!
    tight_gap_lines = (
        OCRLine("164", 1.0, OCRBox(0.18, 0.140, 0.21, 0.150)),
        OCRLine("Adam A. ZYCH", 1.0, OCRBox(0.45, 0.140, 0.58, 0.150)),
        OCRLine("Body line one starts immediately below without a header margin gap.", 1.0, OCRBox(0.18, 0.158, 0.82, 0.168)),
        OCRLine("Body line two continues the same short concluding paragraph.", 1.0, OCRBox(0.18, 0.172, 0.82, 0.182)),
        OCRLine("Body line three ends the short page cleanly.", 1.0, OCRBox(0.18, 0.186, 0.60, 0.196)),
    )
    tight_gap_text = (
        "164 Adam A. ZYCH\n"
        "Body line one starts immediately below without a header margin gap.\n"
        "Body line two continues the same short concluding paragraph.\n"
        "Body line three ends the short page cleanly."
    )
    _assert_untouched(tight_gap_text, tight_gap_lines, "164 Adam A. ZYCH")

    # 3. narrow_dx: max_dx < 0.05 must NOT strip end-to-end!
    narrow_dx_lines = (
        OCRLine("164", 1.0, OCRBox(0.18, 0.140, 0.21, 0.150)),
        OCRLine("Adam A. ZYCH", 1.0, OCRBox(0.23, 0.140, 0.38, 0.150)),
        OCRLine("Body line one starts after a vertical gap.", 1.0, OCRBox(0.18, 0.175, 0.82, 0.185)),
        OCRLine("Body line two continues the concluding paragraph.", 1.0, OCRBox(0.18, 0.190, 0.82, 0.200)),
        OCRLine("Body line three ends the short page cleanly.", 1.0, OCRBox(0.18, 0.205, 0.60, 0.215)),
    )
    narrow_dx_text = (
        "164 Adam A. ZYCH\n"
        "Body line one starts after a vertical gap.\n"
        "Body line two continues the concluding paragraph.\n"
        "Body line three ends the short page cleanly."
    )
    _assert_untouched(narrow_dx_text, narrow_dx_lines, "164 Adam A. ZYCH")

    # 4. 2-column table whose row 2 has '0', '$14.50', or '98.4%' (not a page number!) must veto short-page
    #    AND full-page stripping via _band_is_horizontally_split(adjacent).
    for row2_val in ("0", "$14.50", "98.4%"):
        kv_short_lines = (
            OCRLine("Total Units", 1.0, OCRBox(0.12, 0.100, 0.30, 0.110)),
            OCRLine("12", 1.0, OCRBox(0.75, 0.100, 0.79, 0.110)),
            OCRLine("Failed Metric", 1.0, OCRBox(0.12, 0.130, 0.32, 0.140)),
            OCRLine(row2_val, 1.0, OCRBox(0.74, 0.130, 0.80, 0.140)),
            OCRLine("Passed Units", 1.0, OCRBox(0.12, 0.160, 0.31, 0.170)),
            OCRLine("12", 1.0, OCRBox(0.75, 0.160, 0.79, 0.170)),
        )
        kv_text = f"Total Units   12\nFailed Metric   {row2_val}\nPassed Units   12"
        _assert_untouched(kv_text, kv_short_lines, "Total Units")

        # Full-page span_y >= 0.20 version of the same 2-column table.
        kv_full_lines = kv_short_lines + (
            OCRLine("Audit Summary", 1.0, OCRBox(0.12, 0.450, 0.32, 0.460)),
            OCRLine("All values reconciled against monthly ledgers.", 1.0, OCRBox(0.12, 0.470, 0.75, 0.480)),
        )
        kv_full_text = kv_text + "\nAudit Summary\nAll values reconciled against monthly ledgers."
        _assert_untouched(kv_full_text, kv_full_lines, "Total Units")

    # 5. Short memo/title + date/year ('MEMORANDUM | October 12, 2025', 'Annual Summary | 2025', 'Warsaw, | May 2024')
    for left_lbl, right_lbl in (
        ("MEMORANDUM", "October 12, 2025"),
        ("Annual Summary", "2025"),
        ("Warsaw,", "May 2024"),
    ):
        dated_lines = (
            OCRLine(left_lbl, 1.0, OCRBox(0.12, 0.100, 0.34, 0.110)),
            OCRLine(right_lbl, 1.0, OCRBox(0.68, 0.100, 0.86, 0.110)),
            OCRLine("Opening paragraph describing regional deployment benchmarks.", 1.0, OCRBox(0.12, 0.132, 0.84, 0.142)),
            OCRLine("Follow-up paragraph detailing instrumentation tolerance margins.", 1.0, OCRBox(0.12, 0.146, 0.82, 0.156)),
            OCRLine("Closing paragraph confirming milestone delivery.", 1.0, OCRBox(0.12, 0.160, 0.70, 0.170)),
        )
        dated_text = (
            f"{left_lbl}   {right_lbl}\n"
            "Opening paragraph describing regional deployment benchmarks.\n"
            "Follow-up paragraph detailing instrumentation tolerance margins.\n"
            "Closing paragraph confirming milestone delivery."
        )
        _assert_untouched(dated_text, dated_lines, left_lbl)

    # 6. Short 3-column row ('Metric | 2024 | 2025' and '1 | Widget A | $10.00') -> len(band) != 2 rejects!
    for cols_3 in (("Metric", "2024", "2025"), ("1", "Widget A", "$10.00")):
        three_col_lines = (
            OCRLine(cols_3[0], 1.0, OCRBox(0.10, 0.100, 0.22, 0.110)),
            OCRLine(cols_3[1], 1.0, OCRBox(0.42, 0.100, 0.56, 0.110)),
            OCRLine(cols_3[2], 1.0, OCRBox(0.76, 0.100, 0.88, 0.110)),
            OCRLine("Narrative note below the three-column summary header.", 1.0, OCRBox(0.10, 0.135, 0.82, 0.145)),
            OCRLine("Additional explanatory text for archival records.", 1.0, OCRBox(0.10, 0.150, 0.78, 0.160)),
            OCRLine("Final remark closing out the excerpt.", 1.0, OCRBox(0.10, 0.165, 0.58, 0.175)),
        )
        three_col_text = (
            f"{cols_3[0]}   {cols_3[1]}   {cols_3[2]}\n"
            "Narrative note below the three-column summary header.\n"
            "Additional explanatory text for archival records.\n"
            "Final remark closing out the excerpt."
        )
        _assert_untouched(three_col_text, three_col_lines, cols_3[1])

    # 7. Short-page tall display title ('1 | CHAPTER ONE', h >= 1.35 * med_h) -> rejected!
    tall_title_lines = (
        OCRLine("1", 1.0, OCRBox(0.12, 0.095, 0.15, 0.115)),
        OCRLine("CHAPTER ONE", 1.0, OCRBox(0.40, 0.095, 0.68, 0.115)),  # h=0.020 >= 1.35 * 0.010
        OCRLine("First paragraph opens the historical narrative cleanly.", 1.0, OCRBox(0.12, 0.145, 0.84, 0.155)),
        OCRLine("Second line continues the opening scene without breaks.", 1.0, OCRBox(0.12, 0.160, 0.82, 0.170)),
        OCRLine("Third line concludes the short introductory block.", 1.0, OCRBox(0.12, 0.175, 0.70, 0.185)),
    )
    tall_title_text = (
        "1   CHAPTER ONE\n"
        "First paragraph opens the historical narrative cleanly.\n"
        "Second line continues the opening scene without breaks.\n"
        "Third line concludes the short introductory block."
    )
    _assert_untouched(tall_title_text, tall_title_lines, "CHAPTER ONE")

    # 8. Positive control: short-page bottom split footer separated by >= 1.5 * med_h from non-split body prose.
    short_footer = (
        OCRLine("First prose sentence wrapping across the upper portion of a short final page.", 1.0, OCRBox(0.12, 0.100, 0.86, 0.110)),
        OCRLine("Second prose sentence closing out the discussion of experimental error bars.", 1.0, OCRBox(0.12, 0.114, 0.85, 0.124)),
        OCRLine("Third prose sentence citing archival supplementary records.", 1.0, OCRBox(0.12, 0.128, 0.76, 0.138)),
        OCRLine("Section 3 Overview", 1.0, OCRBox(0.12, 0.165, 0.34, 0.175)),
        OCRLine("42", 1.0, OCRBox(0.82, 0.165, 0.86, 0.175)),
    )
    top_f, bot_f = _extract_spatial_hf_candidates(short_footer)
    assert top_f == set()
    assert "section 3 overview 42" in bot_f
    assert "42" in bot_f


def test_pre_reflow_preserves_hard_wrapped_prose_and_numbered_transcripts() -> None:
    """Hard-wrapped body lines ending/starting in integers, transcript lines, and tight bottom prose must never strip."""
    pipe = FastOCR(backend="auto", strip_headers_footers=True)

    # 1. Hard-wrapped top body prose ending in non-year integer ('...across 12', '...Title 42')
    #    and leading integer ('24 States joined...').
    prose_cases = [
        (
            "The panel reviewed proposals submitted across 12",
            "regional offices during the spring budget cycle.",
            "Additional budget allocations were evaluated in open review.",
            "Final recommendations will be transmitted next quarter.",
            "All regional divisions reported timely compliance.",
        ),
        (
            "In accordance with Title 42",
            "of the United States Code, agencies must publish annual audits.",
            "Statutory reporting timelines apply across fiscal years.",
            "Supplemental exhibits appear in the administrative record.",
            "Review boards archive certified findings upon completion.",
        ),
        (
            "24 States joined the amicus brief filed in",
            "the appellate docket challenging the administrative order.",
            "Oral argument focused on statutory text and structure.",
            "Subsequent briefing addressed remedial scope in detail.",
            "The panel issued its opinion at the close of term.",
        ),
    ]
    for tup in prose_cases:
        # Full-page span_y = 0.71 >= 0.20, tight top_gap = 0.004 < 0.012.
        lines = (
            OCRLine(tup[0], 1.0, OCRBox(0.10, 0.100, 0.86, 0.110)),
            OCRLine(tup[1], 1.0, OCRBox(0.10, 0.114, 0.85, 0.124)),
            OCRLine(tup[2], 1.0, OCRBox(0.10, 0.128, 0.84, 0.138)),
            OCRLine(tup[3], 1.0, OCRBox(0.10, 0.142, 0.83, 0.152)),
            OCRLine(tup[4], 1.0, OCRBox(0.10, 0.800, 0.82, 0.810)),
        )
        text = "\n".join(tup)
        dropped: list[str] = []
        assert strip_running_headers_footers(text, vision_lines=lines, dropped=dropped) == text
        assert dropped == []
        res = pipe._build_native_result(
            _make_native_page(text, lines),
            output_format="markdown",
            table_mode="hybrid",
            inspect_ms=0.0,
        )
        assert tup[0] in res.text
        assert "stripped_furniture" not in res.metadata

    # 2. Numbered transcript dialogue lines ('1   MR. SMITH: Good morning...') with tight or wide spacing.
    transcript_lines = (
        OCRLine("1", 1.0, OCRBox(0.08, 0.100, 0.10, 0.110)),
        OCRLine("MR. SMITH: Good morning, let us begin the hearing.", 1.0, OCRBox(0.18, 0.100, 0.84, 0.110)),
        OCRLine("2", 1.0, OCRBox(0.08, 0.126, 0.10, 0.136)),
        OCRLine("MS. JONES: Thank you, the technical exhibits are ready.", 1.0, OCRBox(0.18, 0.126, 0.86, 0.136)),
        OCRLine("3", 1.0, OCRBox(0.08, 0.152, 0.10, 0.162)),
        OCRLine("MR. SMITH: Please enter exhibit one into the record.", 1.0, OCRBox(0.18, 0.152, 0.82, 0.162)),
        OCRLine("4", 1.0, OCRBox(0.08, 0.780, 0.10, 0.790)),
        OCRLine("MS. JONES: Entered and certified by the clerk.", 1.0, OCRBox(0.18, 0.780, 0.80, 0.790)),
    )
    transcript_text = (
        "1   MR. SMITH: Good morning, let us begin the hearing.\n"
        "2   MS. JONES: Thank you, the technical exhibits are ready.\n"
        "3   MR. SMITH: Please enter exhibit one into the record.\n"
        "4   MS. JONES: Entered and certified by the clerk."
    )
    assert _extract_spatial_hf_candidates(transcript_lines) == (set(), set())
    assert strip_running_headers_footers(transcript_text, vision_lines=transcript_lines) == transcript_text
    res_tr = pipe._build_native_result(
        _make_native_page(transcript_text, transcript_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "MR. SMITH: Good morning" in res_tr.text
    assert "stripped_furniture" not in res_tr.metadata

    # 3. Tightly coupled bottom wrapped prose lines: lone integer, URL, or copyright mention in body prose.
    for tail_line in (
        "42",
        "https://docs.example.org/spec",
        "copyright protection extends to factual compilations.",
    ):
        bot_lines = (
            OCRLine("Opening section explains statutory archival requirements.", 1.0, OCRBox(0.10, 0.100, 0.85, 0.110)),
            OCRLine("Second paragraph summarizes quarterly compliance findings.", 1.0, OCRBox(0.10, 0.120, 0.84, 0.130)),
            OCRLine("Third paragraph transitions to concluding statutory citations.", 1.0, OCRBox(0.10, 0.768, 0.84, 0.778)),
            OCRLine("The concluding sentence wraps cleanly onto the final line as", 1.0, OCRBox(0.10, 0.782, 0.84, 0.792)),
            OCRLine(tail_line, 1.0, OCRBox(0.10, 0.796, 0.65, 0.806)),  # tight gap = 0.004 < 0.012
        )
        bot_text = "\n".join(ln.text for ln in bot_lines)
        assert _extract_spatial_hf_candidates(bot_lines) == (set(), set())
        assert strip_running_headers_footers(bot_text, vision_lines=bot_lines) == bot_text
        res_bot = pipe._build_native_result(
            _make_native_page(bot_text, bot_lines),
            output_format="markdown",
            table_mode="hybrid",
            inspect_ms=0.0,
        )
        assert tail_line in res_bot.text
        assert "stripped_furniture" not in res_bot.metadata


def test_multiline_stacked_edge_blocks_with_spatial_geometry() -> None:
    """Stacked 2-3 line footers/headers separated by a real margin gap must strip cleanly with >= 5 vision_lines."""
    pipe = FastOCR(backend="auto", strip_headers_footers=True)

    # (a) 3-line stacked datasheet footer with >= 5 vision_lines (covers both Tier-2 Ovis and Tier-0 pre-reflow).
    ds_lines = (
        OCRLine("Electrical Characteristics", 1.0, OCRBox(0.10, 0.080, 0.50, 0.095)),
        OCRLine("Maximum peak pulse power dissipation is rated at 400 W.", 1.0, OCRBox(0.10, 0.130, 0.85, 0.142)),
        OCRLine("Operating junction temperature ranges from -55 C to 150 C.", 1.0, OCRBox(0.10, 0.148, 0.84, 0.160)),
        OCRLine("Typical reverse standoff voltage remains stable under load.", 1.0, OCRBox(0.10, 0.166, 0.83, 0.178)),
        OCRLine("Product Datasheet/Rev.20171011A1", 1.0, OCRBox(0.10, 0.900, 0.48, 0.910)),
        OCRLine("Http://www.semiware.com.cn", 1.0, OCRBox(0.10, 0.914, 0.44, 0.924)),
        OCRLine("Page 2", 1.0, OCRBox(0.84, 0.928, 0.91, 0.938)),
    )
    ds_text = "\n".join(ln.text for ln in ds_lines)
    top_ds, bot_ds = _extract_spatial_hf_candidates(ds_lines)
    assert top_ds == set()
    assert "product datasheet rev 20171011a1" in bot_ds
    assert "http www semiware com cn" in bot_ds
    assert "page 2" in bot_ds

    ds_tier2 = strip_running_headers_footers(ds_text, vision_lines=ds_lines)
    assert "Product Datasheet" not in ds_tier2
    assert "semiware.com.cn" not in ds_tier2
    assert "Page 2" not in ds_tier2
    assert "Electrical Characteristics" in ds_tier2
    assert "reverse standoff voltage" in ds_tier2

    ds_res = pipe._build_native_result(
        _make_native_page(ds_text, ds_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "Product Datasheet" not in ds_res.text
    assert "semiware.com.cn" not in ds_res.text
    assert "Page 2" not in ds_res.text
    assert len(ds_res.metadata["stripped_furniture"]) == 3

    # (b) 2-line publisher + copyright/ISSN footer where upper publisher line is not standalone boilerplate.
    pub_lines = (
        OCRLine("Modal Analysis of Coupled Beams", 1.0, OCRBox(0.10, 0.080, 0.56, 0.095)),
        OCRLine("Experimental damping ratios were recorded across four harmonics.", 1.0, OCRBox(0.10, 0.140, 0.86, 0.152)),
        OCRLine("Finite element simulations matched measured eigenfrequencies closely.", 1.0, OCRBox(0.10, 0.158, 0.85, 0.170)),
        OCRLine("Boundary clamps were torqued to uniform preload specifications.", 1.0, OCRBox(0.10, 0.176, 0.84, 0.188)),
        OCRLine("JVE INTERNATIONAL LTD., KAUNAS, LITHUANIA", 1.0, OCRBox(0.22, 0.910, 0.78, 0.920)),
        OCRLine("\u00a9 2025 ISSN 1392-8716", 1.0, OCRBox(0.36, 0.924, 0.64, 0.934)),
    )
    pub_text = "\n".join(ln.text for ln in pub_lines)
    _, bot_pub = _extract_spatial_hf_candidates(pub_lines)
    assert "jve international ltd kaunas lithuania" in bot_pub
    assert "2025 issn 1392 8716" in bot_pub

    pub_tier2 = strip_running_headers_footers(pub_text, vision_lines=pub_lines)
    assert "JVE INTERNATIONAL" not in pub_tier2
    assert "ISSN 1392-8716" not in pub_tier2
    assert "Boundary clamps were torqued" in pub_tier2

    pub_res = pipe._build_native_result(
        _make_native_page(pub_text, pub_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "JVE INTERNATIONAL" not in pub_res.text
    assert "ISSN 1392-8716" not in pub_res.text
    assert "Boundary clamps were torqued" in pub_res.text
    assert len(pub_res.metadata["stripped_furniture"]) == 2

    # (c) 3-line wrapped German/publisher license & copyright footer separated by a margin gap.
    de_lines = (
        OCRLine("Abschnitt 4 Ergebnisse", 1.0, OCRBox(0.10, 0.080, 0.45, 0.094)),
        OCRLine("Die Messreihen zeigen eine stabile Entwicklung ueber drei Jahre.", 1.0, OCRBox(0.10, 0.140, 0.84, 0.152)),
        OCRLine("Alle Stichproben wurden nach einheitlichen Kriterien erhoben.", 1.0, OCRBox(0.10, 0.158, 0.83, 0.170)),
        OCRLine("Dieses Dokument ist nur fuer den persoenlichen Gebrauch bestimmt", 1.0, OCRBox(0.08, 0.910, 0.88, 0.920)),
        OCRLine("und darf in keiner Form vervielfaeltigt oder an Dritte weitergegeben werden.", 1.0, OCRBox(0.08, 0.924, 0.90, 0.934)),
        OCRLine("Aus M. Zobel (9783840928307) \u00a9 2017 Hogrefe Verlag, Goettingen.", 1.0, OCRBox(0.16, 0.938, 0.82, 0.948)),
    )
    de_text = "\n".join(ln.text for ln in de_lines)
    de_res = pipe._build_native_result(
        _make_native_page(de_text, de_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "persoenlichen Gebrauch" not in de_res.text
    assert "Dritte weitergegeben" not in de_res.text
    assert "Hogrefe Verlag" not in de_res.text
    assert "einheitlichen Kriterien" in de_res.text
    assert len(de_res.metadata["stripped_furniture"]) == 3


def test_short_page_single_span_boilerplate_and_standalone_page_number() -> None:
    """Short pages (span_y < 0.20, >= 5 lines) must strip separated single-span ISSN headers and standalone Page N footers."""
    pipe = FastOCR(backend="auto", strip_headers_footers=True)

    short_single_lines = (
        OCRLine("\u00a9 2025 ACME PUBLISHING LTD. ISSN 1234-5678", 1.0, OCRBox(0.20, 0.100, 0.78, 0.110)),
        OCRLine("Concluding paragraph summarizes the calibration dataset from phase three.", 1.0, OCRBox(0.12, 0.132, 0.86, 0.142)),
        OCRLine("All residual errors stayed below one tenth of a percent across runs.", 1.0, OCRBox(0.12, 0.146, 0.85, 0.156)),
        OCRLine("Raw telemetry logs are preserved in the supplemental digital archive.", 1.0, OCRBox(0.12, 0.160, 0.83, 0.170)),
        OCRLine("Page 8", 1.0, OCRBox(0.46, 0.192, 0.54, 0.202)),
    )
    # Verify span_y < 0.20 (0.202 - 0.100 = 0.102).
    assert max(ln.box.y1 for ln in short_single_lines) - min(ln.box.y0 for ln in short_single_lines) < 0.20
    short_text = "\n".join(ln.text for ln in short_single_lines)

    top_s, bot_s = _extract_spatial_hf_candidates(short_single_lines)
    assert "2025 acme publishing ltd issn 1234 5678" in top_s
    assert "page 8" in bot_s

    tier2_out = strip_running_headers_footers(short_text, vision_lines=short_single_lines)
    assert "ISSN 1234-5678" not in tier2_out
    assert "Page 8" not in tier2_out
    assert "Concluding paragraph summarizes" in tier2_out

    res = pipe._build_native_result(
        _make_native_page(short_text, short_single_lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "ISSN 1234-5678" not in res.text
    assert "Page 8" not in res.text
    assert "Concluding paragraph summarizes" in res.text
    assert res.metadata["stripped_furniture"] == [
        "\u00a9 2025 ACME PUBLISHING LTD. ISSN 1234-5678",
        "Page 8",
    ]

    # Negative control: tightly coupled short-page lines (gap < 1.5 * med_h) must NOT strip.
    tight_short_lines = (
        OCRLine("Concluding note mentions copyright obligations for licensees.", 1.0, OCRBox(0.12, 0.100, 0.84, 0.110)),
        OCRLine("Second line continues the same compact paragraph tightly.", 1.0, OCRBox(0.12, 0.114, 0.82, 0.124)),
        OCRLine("Third line finishes the discussion without a footer margin.", 1.0, OCRBox(0.12, 0.128, 0.80, 0.138)),
        OCRLine("Fourth line cites appendix figure counts reaching", 1.0, OCRBox(0.12, 0.142, 0.78, 0.152)),
        OCRLine("164", 1.0, OCRBox(0.12, 0.156, 0.18, 0.166)),
    )
    tight_text = "\n".join(ln.text for ln in tight_short_lines)
    assert _extract_spatial_hf_candidates(tight_short_lines) == (set(), set())
    assert strip_running_headers_footers(tight_text, vision_lines=tight_short_lines) == tight_text


def test_cross_edge_boilerplate_isolation_and_first_body_band_rejection() -> None:
    """A plain Page N footer must never enable cross-edge copyright stripping on body line 1."""
    pipe = FastOCR(backend="auto", strip_headers_footers=True)

    lines = (
        OCRLine("12", 1.0, OCRBox(0.12, 0.050, 0.15, 0.060)),
        OCRLine("SUPREME COURT", 1.0, OCRBox(0.42, 0.050, 0.62, 0.060)),
        OCRLine("under federal copyright statutes enacted by the legislature", 1.0, OCRBox(0.12, 0.140, 0.84, 0.151)),
        OCRLine("to promote the progress of science and useful arts.", 1.0, OCRBox(0.12, 0.156, 0.82, 0.167)),
        OCRLine("The lower court properly evaluated fair use factors.", 1.0, OCRBox(0.12, 0.172, 0.80, 0.183)),
        OCRLine("Judgment of the Court of Appeals is therefore affirmed.", 1.0, OCRBox(0.12, 0.188, 0.81, 0.199)),
        OCRLine("Page 5", 1.0, OCRBox(0.47, 0.920, 0.53, 0.930)),
    )
    text = (
        "12 SUPREME COURT\n"
        "under federal copyright statutes enacted by the legislature\n"
        "to promote the progress of science and useful arts.\n"
        "The lower court properly evaluated fair use factors.\n"
        "Judgment of the Court of Appeals is therefore affirmed.\n"
        "Page 5"
    )

    out_direct = strip_running_headers_footers(text, vision_lines=lines)
    assert "12 SUPREME COURT" not in out_direct
    assert "Page 5" not in out_direct
    assert "under federal copyright statutes enacted by the legislature" in out_direct

    res = pipe._build_native_result(
        _make_native_page(text, lines),
        output_format="markdown",
        table_mode="hybrid",
        inspect_ms=0.0,
    )
    assert "12 SUPREME COURT" not in res.text
    assert "Page 5" not in res.text
    assert res.text.startswith("under federal copyright statutes enacted by the legislature")
    assert res.metadata["stripped_furniture"] == ["12 SUPREME COURT", "Page 5"]


def test_extract_native_pdf_lines_soft_hyphen_0x02_parity_and_rejoin() -> None:
    """PDFium line-end and standalone 0x02 soft-hyphen rects normalize to '-' while corrupt control chars stay unmasked."""

    class _MockTextPage:
        def __init__(self, entries: list[tuple[tuple[float, float, float, float], str]]) -> None:
            self._entries = entries

        def count_rects(self) -> int:
            return len(self._entries)

        def get_rect(self, i: int) -> tuple[float, float, float, float]:
            return self._entries[i][0]

        def get_text_bounded(self, l: float, b: float, r: float, t: float) -> str:
            for box, txt in self._entries:
                if box == (l, b, r, t):
                    return txt
            return ""

    # Page 600x800 pt:
    # Line 1: trailing \x02 inside single-line rect (2f6acb03 pattern).
    # Line 2: continuation 'sity...'
    # Line 3: word-ending rect + standalone '\x02' rect on same baseline (uscode/scotus pattern).
    # Line 4: continuation 'volves...'
    tp = _MockTextPage(
        [
            ((60.0, 700.0, 500.0, 712.0), "The current model of the univer\x02"),
            ((60.0, 684.0, 480.0, 696.0), "sity requires careful review."),
            ((60.0, 668.0, 490.0, 680.0), "Where a practice in"),
            ((491.0, 672.0, 495.0, 675.0), "\x02"),
            ((60.0, 652.0, 480.0, 664.0), "volves reasonable accommodation."),
        ]
    )
    lines = extract_native_pdf_lines(tp, 600.0, 800.0)
    assert len(lines) == 4
    assert all("\x02" not in ln.text for ln in lines)
    assert all(count_control_garble_chars(ln.text) == 0 for ln in lines)
    assert lines[0].text == "The current model of the univer-"
    assert lines[2].text == "Where a practice in-"

    reconstructed = _reconstruct_ordered_native_text(lines)
    md = _format_native_pdf_markdown(reconstructed)
    assert "\x02" not in md
    assert "university requires careful review." in md
    assert "Where a practice involves reasonable accommodation." in md

    # Corrupt control-char sequences must remain UNMASKED through BOTH strip_invisible and extract_native_pdf_lines!
    for bad in ("bad\x02\x02burst", "bad\x02\x02", "lone \x02 stx", "\x02leading"):
        assert count_control_garble_chars(strip_invisible(bad)) >= 1
    corrupt_tp = _MockTextPage(
        [
            ((60.0, 700.0, 400.0, 712.0), "bad\x02\x02burst"),
            ((60.0, 680.0, 400.0, 692.0), "bad\x02\x02"),
            ((60.0, 660.0, 400.0, 672.0), "lone \x02 stx"),
            ((60.0, 640.0, 400.0, 652.0), "\x02leading"),
            ((60.0, 620.0, 66.0, 632.0), "\x02"),
            ((60.0, 600.0, 200.0, 612.0), "trailing punct."),
            ((201.0, 603.0, 205.0, 607.0), "\x02"),
        ]
    )
    corrupt_lines = extract_native_pdf_lines(corrupt_tp, 600.0, 800.0)
    assert len(corrupt_lines) == 6
    for ln in corrupt_lines:
        assert "\x02" in ln.text
        assert count_control_garble_chars(ln.text) >= 1


def test_pre_reflow_promotes_real_title_and_never_empties_page() -> None:
    """Stripping boilerplate before reflow lets real titles promote to H1 and respects the non-emptying guard."""
    page = RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text=(
            "\u00a9 2025 ACME PUBLISHING LTD. ISSN 1234-5678\n\n"
            "Quarterly Operating Review\n\n"
            "Revenue increased across all regional divisions during the third quarter."
        ),
        native_char_count=120,
        native_garbled_ratio=0.0,
        image=None,
    )
    pipe = FastOCR(backend="auto", strip_headers_footers=True)
    res = pipe._build_native_result(page, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "ISSN 1234-5678" not in res.text
    assert res.text.startswith("# Quarterly Operating Review")
    assert res.metadata["stripped_furniture"] == ["\u00a9 2025 ACME PUBLISHING LTD. ISSN 1234-5678"]

    # Non-emptying guard: two furniture-like lines must never produce empty output.
    tiny = RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text="Page 1\nPage 2",
        native_char_count=10,
        native_garbled_ratio=0.0,
        image=None,
    )
    res_tiny = pipe._build_native_result(tiny, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert res_tiny.text.strip() != ""


_BENCH_HF_DIR = Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks" / "olmocr_bench" / "bench_data" / "pdfs" / "headers_footers"
_P_2F6 = _BENCH_HF_DIR / "2f6acb03d54deb12611032a78079d40857f90415_page_8.pdf"
_P_6E6 = _BENCH_HF_DIR / "6e6caf4cc9a3e734de43f29aabbb9ff0bf6f5487_page_1.pdf"
_P_4B6 = _BENCH_HF_DIR / "4b6eb432bc6c5d780bd95418be74a5f98ad00feb_page_3.pdf"


@pytest.mark.skipif(
    not (_P_2F6.is_file() and _P_6E6.is_file() and _P_4B6.is_file()),
    reason="Cached olmocr_bench headers_footers PDFs not present on this host",
)
def test_cached_olmocr_headers_footers_native_regressions() -> None:
    """Real cached PDF regression check for 2f6acb03_page_8, 6e6caf4c_page_1, and 4b6eb432_page_3."""
    pipe_strip = FastOCR(backend="auto", strip_headers_footers=True)
    pipe_keep = FastOCR(backend="auto", strip_headers_footers=False)

    # 1. 2f6acb03_page_8: short chapter-end page (span_y=0.108) strips '164 Adam A. ZYCH', zero \x02 in lines.
    p2 = extract_native_pdf_text(_P_2F6, page_indices=[0])[0]
    assert all("\x02" not in ln.text for ln in p2.lines)
    top2, _ = _extract_spatial_hf_candidates(p2.lines)
    assert "164" in top2
    r2 = pipe_strip._build_native_result(p2, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "Adam A. ZYCH" not in r2.text
    assert "164" not in r2.text[:10]
    assert "university of the third age" in r2.text
    assert r2.metadata["stripped_furniture"] == ["164 Adam A. ZYCH"]
    r2_keep = pipe_keep._build_native_result(p2, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "Adam A. ZYCH" in r2_keep.text

    # 2. 6e6caf4c_page_1: pre-reflow strips running header before paragraph merge.
    p6 = extract_native_pdf_text(_P_6E6, page_indices=[0])[0]
    r6 = pipe_strip._build_native_result(p6, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "Programs of Graduate Study in the Basic Biological Sciences" not in r6.text
    assert "The Division of the Biological Sciences offers" in r6.text
    assert r6.metadata.get("stripped_furniture")

    # 3. 4b6eb432_page_3: footer stripped while body titles remain intact.
    p4 = extract_native_pdf_text(_P_4B6, page_indices=[0])[0]
    r4 = pipe_strip._build_native_result(p4, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "ISSN 1392-8716" not in r4.text
    assert "JVE Journal of Vibroengineering" in r4.text
    assert "Aims and Scope" in r4.text
