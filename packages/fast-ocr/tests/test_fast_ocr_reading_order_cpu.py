"""Pure CPU unit tests for OCR-1: invisible-char hygiene, box clipping, spanning-block 2-column reading order, and clean 2-column native bypass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fast_ocr.apple_vision import analyze_page_from_lines
from fast_ocr.markdown_struct import _xy_cut_order, synthesize_markdown_from_lines
from fast_ocr.pipeline import AutoOCRPipeline, _format_native_pdf_markdown
from fast_ocr.preprocess import (
    RenderedPDFPage,
    check_text_hygiene,
    clip_box,
    extract_native_pdf_lines,
    extract_native_pdf_text,
    strip_invisible,
)
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis


def _write_positioned_pdf(out_pdf: Path, pages: list[list[tuple[float, float, str, float]]]) -> None:
    """Write a minimal valid PDF with explicitly positioned Helvetica text spans per page."""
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


def _make_stub_vlm_result(page_index: int = 0, text: str = "VLM output") -> OCRResult:
    return OCRResult(
        text=text,
        raw_text=text,
        backend_used="ovis:stub",
        page_index=page_index,
        finish_reason="stop",
        timings=OCRTimings(generated_tokens=10, decode_ms=12.0, total_ms=12.0),
    )


def test_strip_invisible_and_markdown_native_line_hygiene() -> None:
    dirty = (
        "\ufeff"
        "Alpha\u200e beta\u200f "
        "\u202agamma\u202b\u202c\u202d\u202e "
        "\u2066delta\u2067\u2068\u2069 "
        "soft\u00adhyphen\u200b\u2060."
    )
    assert strip_invisible(dirty) == "Alpha beta gamma delta softhyphen."
    assert strip_invisible("") == ""

    # Invisible-only line becomes a blank paragraph break BEFORE heading/paragraph checks.
    raw_md = "\ufeffQUARTERLY SUMMARY\u200e\n\u202a\u2066\u200f\ufeff\nFirst\u00adword paragraph continues cleanly."
    rendered = _format_native_pdf_markdown(raw_md)
    assert "\ufeff" not in rendered
    assert "\u200e" not in rendered
    assert "\u00ad" not in rendered
    assert "\u202a" not in rendered
    assert "# QUARTERLY SUMMARY" in rendered
    assert "Firstword paragraph continues cleanly." in rendered

    # Purely invisible text yields empty markdown.
    assert _format_native_pdf_markdown("\ufeff\u200e\u200f\u202a\u2066\u00ad\n\u200b\u2060") == ""


def test_clip_box_and_extract_native_pdf_lines_sanitization() -> None:
    # Out-of-bounds clamping
    assert clip_box((-0.25, -0.10, 1.35, 1.20)) == (0.0, 0.0, 1.0, 1.0)
    assert clip_box(OCRBox(-0.05, 0.15, 0.45, 1.15)) == (0.0, 0.15, 0.45, 1.0)

    # Zero-area, inverted, completely off-page, non-finite, and malformed boxes return None
    assert clip_box((0.5, 0.1, 0.5, 0.4)) is None
    assert clip_box((0.1, 0.4, 0.6, 0.4)) is None
    assert clip_box((0.7, 0.1, 0.3, 0.4)) is None
    assert clip_box((0.1, 0.6, 0.4, 0.2)) is None
    assert clip_box((1.1, 0.1, 1.4, 0.5)) is None
    assert clip_box((-0.4, 0.1, -0.1, 0.5)) is None
    assert clip_box((float("nan"), 0.1, 0.5, 0.5)) is None
    assert clip_box((0.1, 0.2, 0.3)) is None

    # Fake pypdfium2 textpage verifying invisible stripping + zero-area drop + partial clamping
    class _FakeTextPage:
        def count_rects(self) -> int:
            return 5

        def get_rect(self, i: int) -> tuple[float, float, float, float]:
            return [
                (700.0, 100.0, 800.0, 120.0),  # entirely off-page right -> dropped
                (72.0, 700.0, 72.0, 720.0),    # zero-width -> dropped
                (72.0, 680.0, 300.0, 695.0),   # invisible-only text -> dropped
                (-20.0, 650.0, 300.0, 670.0),  # partially out-of-bounds left -> clamped x0=0.0
                (72.0, 620.0, 300.0, 638.0),   # valid text with soft hyphen + bidi controls
            ][i]

        def get_text_bounded(self, l: float, b: float, r: float, t: float) -> str:
            if l > 612.0:
                return "Offpage ghost"
            if l == r:
                return "Zero width ghost"
            if b == 680.0:
                return "\ufeff\u200e\u202a\u2066\u00ad"
            if l < 0.0:
                return "\ufeffClamped left margin line"
            return "Clean\u00adword\u200f line"

    lines = extract_native_pdf_lines(_FakeTextPage(), 612.0, 792.0)
    assert len(lines) == 2
    assert [ln.text for ln in lines] == ["Clamped left margin line", "Cleanword line"]
    assert lines[0].box.x0 == 0.0 and lines[0].box.area > 0.0
    assert all(0.0 <= ln.box.x0 < ln.box.x1 <= 1.0 and 0.0 <= ln.box.y0 < ln.box.y1 <= 1.0 for ln in lines)


def test_band_delimited_two_column_ordering_and_three_column_compat() -> None:
    # Tight vertical spacing (gap=0.008 < min_h_gap) across spanning title, mid-banner, and footer,
    # plus an out-of-bounds line and a zero-area ghost line.
    tight_2col = [
        OCRLine("Ghost zero area", 1.0, OCRBox(0.50, 0.02, 0.50, 0.04)),
        OCRLine("\ufeff\u200e", 1.0, OCRBox(0.10, 0.03, 0.80, 0.04)),
        OCRLine("SPANNING DOCUMENT TITLE ACROSS COLUMNS", 1.0, OCRBox(-0.05, 0.05, 1.05, 0.072)),
        OCRLine("Right band1 line 1 prose text.", 1.0, OCRBox(0.54, 0.080, 0.94, 0.098)),
        OCRLine("Left band1 line 1 prose text.", 1.0, OCRBox(0.06, 0.080, 0.46, 0.098)),
        OCRLine("Right band1 line 2 prose text.", 1.0, OCRBox(0.54, 0.105, 0.94, 0.123)),
        OCRLine("Left band1 line 2 prose text.", 1.0, OCRBox(0.06, 0.105, 0.46, 0.123)),
        OCRLine("Right band1 line 3 prose text.", 1.0, OCRBox(0.54, 0.130, 0.94, 0.148)),
        OCRLine("Left band1 line 3 prose text.", 1.0, OCRBox(0.06, 0.130, 0.46, 0.148)),
        OCRLine("SPANNING SECTION TWO BANNER HEADING", 1.0, OCRBox(0.10, 0.156, 0.90, 0.174)),
        OCRLine("Right band2 line 1 prose text.", 1.0, OCRBox(0.54, 0.182, 0.94, 0.200)),
        OCRLine("Left band2 line 1 prose text.", 1.0, OCRBox(0.06, 0.182, 0.46, 0.200)),
        OCRLine("Right band2 line 2 prose text.", 1.0, OCRBox(0.54, 0.207, 0.94, 0.225)),
        OCRLine("Left band2 line 2 prose text.", 1.0, OCRBox(0.06, 0.207, 0.46, 0.225)),
        OCRLine("SPANNING FOOTER NOTE ACROSS PAGE", 1.0, OCRBox(0.18, 0.233, 0.82, 0.251)),
    ]
    ordered = _xy_cut_order(tight_2col)
    texts = [ln.text for ln in ordered]
    assert texts == [
        "SPANNING DOCUMENT TITLE ACROSS COLUMNS",
        "Left band1 line 1 prose text.",
        "Left band1 line 2 prose text.",
        "Left band1 line 3 prose text.",
        "Right band1 line 1 prose text.",
        "Right band1 line 2 prose text.",
        "Right band1 line 3 prose text.",
        "SPANNING SECTION TWO BANNER HEADING",
        "Left band2 line 1 prose text.",
        "Left band2 line 2 prose text.",
        "Right band2 line 1 prose text.",
        "Right band2 line 2 prose text.",
        "SPANNING FOOTER NOTE ACROSS PAGE",
    ]
    # Clamped out-of-bounds title box
    assert ordered[0].box == OCRBox(0.0, 0.05, 1.0, 0.072)

    # 3-column layout WITH spanning title must NOT treat the middle column as spanning banners!
    three_col = [
        OCRLine("THREE COLUMN ANNUAL BRIEF", 1.0, OCRBox(0.10, 0.04, 0.90, 0.07)),
        OCRLine("Col3 row 1", 1.0, OCRBox(0.69, 0.12, 0.94, 0.14)),
        OCRLine("Col2 row 1", 1.0, OCRBox(0.37, 0.12, 0.62, 0.14)),
        OCRLine("Col1 row 1", 1.0, OCRBox(0.05, 0.12, 0.30, 0.14)),
        OCRLine("Col3 row 2", 1.0, OCRBox(0.69, 0.15, 0.94, 0.17)),
        OCRLine("Col2 row 2", 1.0, OCRBox(0.37, 0.15, 0.62, 0.17)),
        OCRLine("Col1 row 2", 1.0, OCRBox(0.05, 0.15, 0.30, 0.17)),
        OCRLine("Col3 row 3", 1.0, OCRBox(0.69, 0.18, 0.94, 0.20)),
        OCRLine("Col2 row 3", 1.0, OCRBox(0.37, 0.18, 0.62, 0.20)),
        OCRLine("Col1 row 3", 1.0, OCRBox(0.05, 0.18, 0.30, 0.20)),
    ]
    ordered_3 = [ln.text for ln in _xy_cut_order(three_col)]
    assert ordered_3 == [
        "THREE COLUMN ANNUAL BRIEF",
        "Col1 row 1",
        "Col1 row 2",
        "Col1 row 3",
        "Col2 row 1",
        "Col2 row 2",
        "Col2 row 3",
        "Col3 row 1",
        "Col3 row 2",
        "Col3 row 3",
    ]

    # Single-column memo with top-right address block + body + bottom-left signature keeps top-to-bottom order
    memo = [
        OCRLine("October 12, 2026", 1.0, OCRBox(0.65, 0.06, 0.90, 0.08)),
        OCRLine("Suite 400 North", 1.0, OCRBox(0.65, 0.09, 0.90, 0.11)),
        OCRLine("Boston, MA 02110", 1.0, OCRBox(0.65, 0.12, 0.90, 0.14)),
        OCRLine("This body sentence spans cleanly across the center of the page.", 1.0, OCRBox(0.08, 0.22, 0.88, 0.24)),
        OCRLine("Another full width sentence follows immediately below it.", 1.0, OCRBox(0.08, 0.25, 0.86, 0.27)),
        OCRLine("Sincerely,", 1.0, OCRBox(0.08, 0.36, 0.24, 0.38)),
        OCRLine("Operations Office", 1.0, OCRBox(0.08, 0.40, 0.32, 0.42)),
        OCRLine("Logistics Division", 1.0, OCRBox(0.08, 0.43, 0.34, 0.45)),
    ]
    ordered_memo = [ln.text for ln in _xy_cut_order(memo)]
    assert ordered_memo.index("October 12, 2026") < ordered_memo.index("This body sentence spans cleanly across the center of the page.")
    assert ordered_memo.index("Another full width sentence follows immediately below it.") < ordered_memo.index("Sincerely,")

    # Verify _build_native_result reorders multi-column pages cleanly and preserves single-column raw text
    pipe = AutoOCRPipeline(backend="auto", strip_headers_footers=False)
    interleaved_raw = "\n".join(ln.text for ln in tight_2col)
    page_2col = RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text=interleaved_raw,
        native_char_count=len(interleaved_raw),
        native_garbled_ratio=0.0,
        image=None,
        image_count=0,
        lines=tuple(tight_2col),
    )
    res_md = pipe._build_native_result(
        page_2col,
        output_format="markdown",
        table_mode="gfm",
        inspect_ms=0.5,
    )
    assert res_md.backend_used == "native"
    assert res_md.metadata["native_reading_order_reordered"] is True
    assert res_md.metadata["native_hygiene_usable"] is True
    assert "|" not in res_md.text
    assert res_md.text.index("SPANNING DOCUMENT TITLE") < res_md.text.index("Left band1 line 1")
    assert res_md.text.index("Left band1 line 3") < res_md.text.index("Right band1 line 1")
    assert res_md.text.index("Right band1 line 3") < res_md.text.index("SPANNING SECTION TWO")
    assert res_md.text.index("Left band2 line 2") < res_md.text.index("Right band2 line 1")
    assert res_md.text.index("Right band2 line 2") < res_md.text.index("SPANNING FOOTER NOTE")
    # Zero-area ghost dropped from returned lines
    assert all(ln.box.area > 0.0 and ln.text != "Ghost zero area" for ln in res_md.lines)

    # Single-column page with invisible chars stays on strip_invisible(page.native_text) without reordering
    page_1col = RenderedPDFPage(
        page_index=1,
        width_pt=612.0,
        height_pt=792.0,
        native_text="\ufeffQUARTERLY OVERVIEW\n\nClean\u00ad single column paragraph text.\u200e",
        native_char_count=55,
        native_garbled_ratio=0.0,
        image=None,
        image_count=0,
        lines=(),
    )
    res_1col = pipe._build_native_result(
        page_1col,
        output_format="markdown",
        table_mode="gfm",
        inspect_ms=0.2,
    )
    assert res_1col.metadata["native_reading_order_reordered"] is False
    assert "# QUARTERLY OVERVIEW" in res_1col.text
    assert "Clean single column paragraph text." in res_1col.text
    assert "\ufeff" not in res_1col.text and "\u00ad" not in res_1col.text and "\u200e" not in res_1col.text

    # synthesize_markdown_from_lines also tolerates zero-area and invisible lines cleanly
    md_synth = synthesize_markdown_from_lines(tight_2col)
    assert "Ghost zero area" not in md_synth
    assert md_synth.index("Left band1 line 3") < md_synth.index("Right band1 line 1")


def test_check_text_hygiene_garble_rejection_and_native_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_ocr import pipeline as pipeline_mod

    # 1. Clean prose passes, including a single U+F0B7 Word/LaTeX bullet (guardrail #2)
    clean_prose = (
        "Semiconductor wafer throughput improved across domestic fabrication sites during the quarter. "
        "\uf0b7 Process yield remained above ninety-eight percent across all baseline lots."
    )
    res_clean = check_text_hygiene(clean_prose)
    assert res_clean.is_usable is True and res_clean.status == "usable" and res_clean.reason is None

    # 2. Invisible-only text fails as empty_text
    res_invis = check_text_hygiene("\ufeff\u200e\u200f\u202a\u2066\u00ad")
    assert res_invis.is_usable is False and res_invis.reason == "empty_text"

    # 3. UTF-8/Latin-1 mojibake fails with mojibake_spike
    mojibake = "The \u00c3\u00a9valuation of \u00e2\u20ac\u0153fiscal\u00e2\u20ac\u009d metrics \u00c2\u00a7102 \u00c3\u00bcber data." * 3
    res_moj = check_text_hygiene(mojibake)
    assert res_moj.is_usable is False and "mojibake_spike" in res_moj.reasons

    # 4. PUA burst fails with control_or_nonprintable
    pua_burst = "Document header text " + ("\ue001\ue002\ue003\ue004" * 10)
    res_pua = check_text_hygiene(pua_burst)
    assert res_pua.is_usable is False and "control_or_nonprintable" in res_pua.reasons

    # 5. Shredded single-character OCR garble fails with garbled_ocr
    shredded = " ".join(list("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"))
    res_shred = check_text_hygiene(shredded)
    assert res_shred.is_usable is False and "garbled_ocr" in res_shred.reasons

    # 6. Replacement char spike fails with replacement_char_spike
    repl_spike = "Normal words " + ("\ufffd" * 18) + " trailing text."
    res_repl = check_text_hygiene(repl_spike)
    assert res_repl.is_usable is False and "replacement_char_spike" in res_repl.reasons

    # 7. Excessive punctuation fails with excessive_punctuation
    punct_noise = "!@#%^&*()[]{};:'\",.<>/?|\\~!@#%^&*()[]{};:'\",.<>/?|\\~abc"
    res_punct = check_text_hygiene(punct_noise, min_alpha_chars=1)
    assert res_punct.is_usable is False and "excessive_punctuation" in res_punct.reasons

    # 8. End-to-end AutoOCRPipeline.ocr_pdf rejects mojibake/shredded pages from Tier-0 native bypass
    #    while keeping short clean divider pages on native.
    pdf_p = tmp_path / "hygiene_gate.pdf"
    _write_positioned_pdf(
        pdf_p,
        [
            [(72, 700, "Placeholder page 0", 12)],
            [(72, 700, "Placeholder page 1", 12)],
            [(72, 700, "Placeholder page 2", 12)],
        ],
    )
    monkeypatch.setattr(
        pipeline_mod,
        "extract_native_pdf_text",
        lambda _p, page_indices=None: [
            RenderedPDFPage(
                page_index=0,
                width_pt=612.0,
                height_pt=792.0,
                native_text=mojibake,
                native_char_count=len(mojibake.replace(" ", "")),
                native_garbled_ratio=0.0,
                image=None,
                image_count=0,
                native_control_char_count=0,
                native_body_char_count=len(mojibake.replace(" ", "")),
            ),
            RenderedPDFPage(
                page_index=1,
                width_pt=612.0,
                height_pt=792.0,
                native_text=shredded,
                native_char_count=len(shredded.replace(" ", "")),
                native_garbled_ratio=0.0,
                image=None,
                image_count=0,
                native_control_char_count=0,
                native_body_char_count=len(shredded.replace(" ", "")),
            ),
            RenderedPDFPage(
                page_index=2,
                width_pt=612.0,
                height_pt=792.0,
                native_text="PART II - EXHIBITS",
                native_char_count=15,
                native_garbled_ratio=0.0,
                image=None,
                image_count=0,
                path_count=4,
                native_control_char_count=0,
                native_body_char_count=15,
            ),
        ],
    )

    vision_seen_pages: list[int] = []

    class _FakeVision:
        def recognize_image(self, _img: object, *, page_index: int = 0, output_format: str = "markdown") -> OCRResult:
            vision_seen_pages.append(page_index)
            return OCRResult(
                text=f"Visual recovery page {page_index}",
                raw_text=f"Visual recovery page {page_index}",
                backend_used="apple-vision:accurate:b1",
                page_index=page_index,
                analysis=PageAnalysis(
                    width=800,
                    height=1000,
                    line_count=2,
                    char_count=30,
                    digit_ratio=0.0,
                    currency_hits=0,
                    mean_confidence=0.98,
                    low_conf_line_ratio=0.0,
                    median_line_height=0.02,
                    inferred_rotation_cw=0,
                    ink_crop_box_px=None,
                    ink_area_ratio=1.0,
                    estimated_columns=1,
                    table_score=0.0,
                    needs_vlm=False,
                    escalation_reasons=(),
                ),
            )

    class _FailOvis:
        def ocr_images(self, *_a: Any, **_kw: Any) -> list[OCRResult]:
            raise AssertionError("Ovis should not run when Vision resolves cleanly")

    with AutoOCRPipeline(backend="auto", vision_ocr=_FakeVision(), ovis_engine=_FailOvis()) as pipe:
        outs = pipe.ocr_pdf(pdf_p, dpi=100)

    assert [r.page_index for r in outs] == [0, 1, 2]
    assert vision_seen_pages == [0, 1]
    assert outs[0].backend_used.startswith("apple-vision")
    assert outs[1].backend_used.startswith("apple-vision")
    assert outs[2].backend_used == "native"


def test_clean_two_column_digital_prose_native_bypass_and_complex_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_ocr import pipeline as pipeline_mod

    # Page 0: Clean born-digital 2-column prose WITH spanning title, deliberately written in interleaved
    #         PDF content-stream order (left row i then right row i) to prove Tier-0 bypass reorders cleanly.
    p0: list[tuple[float, float, str, float]] = [
        (140, 742, "ANNUAL ACOUSTIC ENGINEERING REPORT", 13),
    ]
    left_sents = [
        "Left column paragraph one examines thermal",
        "stability across high density ceramic wafers",
        "under repeated low frequency acoustic loads",
        "measured inside vacuum test chambers daily.",
        "Subsequent calibration runs confirmed low",
        "variance across all production instruments.",
    ]
    right_sents = [
        "Right column paragraph one summarizes field",
        "deployment durability over twelve months in",
        "coastal humidity and variable wind regimes",
        "observed by regional engineering stations.",
        "Maintenance teams reported zero structural",
        "drift across every monitored sensor array.",
    ]
    for i, (ls, rs) in enumerate(zip(left_sents, right_sents)):
        y = 708 - i * 18
        p0.append((44, y, ls, 10))
        p0.append((322, y, rs, 10))

    # Page 1: 2-column born-digital page with numeric/currency table (MUST escalate to VLM!)
    p1: list[tuple[float, float, str, float]] = []
    for i in range(6):
        y = 708 - i * 22
        p1.append((48, y, f"Quarter Metric {i}", 10))
        p1.append((360, y, f"${1200 + i * 50}.00", 10))

    # Page 2: 2-column born-digital prose WITH a key-value non-currency table (MUST escalate to VLM!)
    p2: list[tuple[float, float, str, float]] = []
    kv_pairs = [
        ("Parameter", "Status"),
        ("Voltage", "Nominal"),
        ("Thermal", "Active"),
        ("Cooling", "Standby"),
        ("Archive", "Sealed"),
        ("Telemetry", "Online"),
    ]
    for i, (k, v) in enumerate(kv_pairs):
        y = 708 - i * 22
        p2.append((54, y, k, 10))
        p2.append((350, y, v, 10))

    # Page 3: 2-column born-digital prose WITH math formula lines (MUST escalate to VLM!)
    p3: list[tuple[float, float, str, float]] = list(p0)
    p3.append((60, 560, "Given x_1 + y_2 = a + b + c for all n", 10))
    p3.append((60, 536, "Then f(x_i) = g(t_i) + h(u_i) + k_0", 10))

    pdf_path = tmp_path / "two_col_routing.pdf"
    _write_positioned_pdf(pdf_path, [p0, p1, p2, p3])

    # Confirm Page 0 indeed triggers analyze_page_from_lines two_column_layout (so scanned raster would still escalate)
    extracted = extract_native_pdf_text(pdf_path)
    pa0 = analyze_page_from_lines(extracted[0].lines, None, 612, 792)
    assert pa0.estimated_columns == 2
    assert pa0.needs_vlm is True
    assert pa0.escalation_reasons == ("two_column_layout",)

    real_render = pipeline_mod.render_pdf_pages
    rendered_page_indices: list[list[int]] = []

    def spy_render(path: str | Path, **kwargs: Any) -> list[RenderedPDFPage]:
        idxs = list(kwargs.get("page_indices") or [])
        rendered_page_indices.append(idxs)
        return real_render(path, **kwargs)

    monkeypatch.setattr(pipeline_mod, "render_pdf_pages", spy_render)

    class _EscalateVision:
        def recognize_image(self, _img: object, *, page_index: int = 0, output_format: str = "markdown") -> OCRResult:
            return OCRResult(
                text="",
                raw_text="",
                backend_used="apple-vision:accurate:b3",
                page_index=page_index,
                analysis=PageAnalysis(
                    width=800,
                    height=1000,
                    line_count=12,
                    char_count=200,
                    digit_ratio=0.1,
                    currency_hits=0,
                    mean_confidence=0.95,
                    low_conf_line_ratio=0.0,
                    median_line_height=0.018,
                    inferred_rotation_cw=0,
                    ink_crop_box_px=None,
                    ink_area_ratio=1.0,
                    estimated_columns=2,
                    table_score=0.65,
                    needs_vlm=True,
                    escalation_reasons=("two_column_layout",),
                ),
            )

    vlm_pages: list[int] = []

    class _StubOvis:
        def ocr_images(self, imgs: list[object], **kwargs: Any) -> list[OCRResult]:
            idxs = [int(i) for i in (kwargs.get("page_indices") or range(len(imgs)))]
            vlm_pages.extend(idxs)
            return [_make_stub_vlm_result(page_index=i, text=f"VLM page {i}") for i in idxs]

    with AutoOCRPipeline(backend="auto", vision_ocr=_EscalateVision(), ovis_engine=_StubOvis()) as pipe:
        outs = pipe.ocr_pdf(pdf_path, dpi=120)

    assert [r.page_index for r in outs] == [0, 1, 2, 3]
    # Page 0 NEVER rasterized or sent to VLM!
    assert rendered_page_indices == [[1, 2, 3]]
    assert vlm_pages == [1, 2, 3]

    # Page 0 stayed native in exact reading order (spanning title -> full left col -> full right col)
    r0 = outs[0]
    assert r0.backend_used == "native"
    assert r0.metadata["native_estimated_columns"] == 2
    assert r0.metadata["native_reading_order_reordered"] is True
    assert r0.markdown_validation is not None and r0.markdown_validation.valid is True
    assert "|" not in r0.text
    assert r0.text.index("ANNUAL ACOUSTIC ENGINEERING REPORT") < r0.text.index("Left column paragraph one")
    assert r0.text.index("all production instruments.") < r0.text.index("Right column paragraph one")
    assert r0.text.index("Right column paragraph one") < r0.text.index("monitored sensor array.")

    # Pages 1 (numeric table), 2 (key-value table), and 3 (formula) all escalated to VLM!
    assert outs[1].backend_used == "ovis:stub"
    assert outs[2].backend_used == "ovis:stub"
    assert outs[3].backend_used == "ovis:stub"

    # Also verify region_routing=True keeps Page 0 on Tier-0 native bypass without calling Vision/VLM
    rendered_page_indices.clear()
    vlm_pages.clear()
    with AutoOCRPipeline(
        backend="auto",
        region_routing=True,
        vision_ocr=_EscalateVision(),
        ovis_engine=_StubOvis(),
    ) as pipe_rr:
        outs_rr = pipe_rr.ocr_pdf(pdf_path, dpi=120, page_indices=[0])
    assert len(outs_rr) == 1
    assert outs_rr[0].backend_used == "native"
    assert rendered_page_indices == []
    assert vlm_pages == []
