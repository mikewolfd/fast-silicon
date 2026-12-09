"""Pure-CPU unit and regression tests for pre-reflow native header/footer stripping, short-page split headers, and 0x02 line parity (fs-ohbe)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fast_ocr import AutoOCRPipeline, FastOCR, strip_running_headers_footers
from fast_ocr.pipeline import _format_native_pdf_markdown, _reconstruct_ordered_native_text
from fast_ocr.preprocess import (
    RenderedPDFPage,
    _extract_spatial_hf_candidates,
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
    page = RenderedPDFPage(
        page_index=0,
        width_pt=612.0,
        height_pt=792.0,
        native_text=native_text,
        native_char_count=len(native_text.replace(" ", "")),
        native_garbled_ratio=0.0,
        image=None,
        lines=lines,
    )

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
    """Short chapter-end pages (span_y < 0.20) must detect split headers and strip before 1-line reflow collapse."""
    # Mirrors 2f6acb03_page_8 geometry: span_y ~ 0.108, split header ('164' | 'Adam A. Z YCH'), gap ~ 2.6 * med_h.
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

    native_text = (
        "164 Adam A. ZYCH\n"
        "tal, social, cultural and educational needs of the outgoing generation, the current model of the univer-\n"
        "sity of the third age requires far-reaching changes and reforms, especially the spread of this idea on the\n"
        "European scale and a comprehensive programme and organization in order to satisfy such important\n"
        "human desires as the need to make sense of life, the need of self-realization, creativity, doing good and\n"
        "living an authentic, not simulated life, regardless old age, which is often seen as a painful shadow in\n"
        "arduous everyday reality."
    )
    page = RenderedPDFPage(
        page_index=0,
        width_pt=480.0,
        height_pt=680.0,
        native_text=native_text,
        native_char_count=len(native_text.replace(" ", "")),
        native_garbled_ratio=0.0,
        image=None,
        lines=short_lines,
    )
    pipe_strip = FastOCR(backend="auto", strip_headers_footers=True)
    res_strip = pipe_strip._build_native_result(page, output_format="markdown", table_mode="hybrid", inspect_ms=0.0)
    assert "164" not in res_strip.text[:20]
    assert "Adam A. ZYCH" not in res_strip.text
    assert res_strip.text.startswith("tal, social, cultural and educational needs")
    assert "university of the third age" in res_strip.text
    assert res_strip.metadata["stripped_furniture"] == ["164 Adam A. ZYCH"]

    # Low page number + mixed-case header on a short page relies strictly on spatial detection (not text-only rules).
    low_num_lines = (
        OCRLine("8", 1.0, OCRBox(0.12, 0.10, 0.14, 0.11)),
        OCRLine("Chapter Four", 1.0, OCRBox(0.44, 0.10, 0.58, 0.11)),
        OCRLine("Concluding observations confirm stable performance across all cohorts.", 1.0, OCRBox(0.12, 0.132, 0.84, 0.142)),
        OCRLine("Further longitudinal trials will examine seasonal variance in detail.", 1.0, OCRBox(0.12, 0.146, 0.82, 0.156)),
        OCRLine("Complete laboratory notebooks are archived with the study protocol.", 1.0, OCRBox(0.12, 0.160, 0.80, 0.170)),
    )
    top_low, _ = _extract_spatial_hf_candidates(low_num_lines)
    assert "8 chapter four" in top_low
    stripped_low = strip_running_headers_footers(
        "8 Chapter Four\nConcluding observations confirm stable performance across all cohorts.\nFurther longitudinal trials will examine seasonal variance in detail.",
        vision_lines=low_num_lines,
    )
    assert "Chapter Four" not in stripped_low
    assert stripped_low.startswith("Concluding observations confirm")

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


def test_short_page_split_header_guards_reject_short_blocks_and_compact_tables() -> None:
    """Short-page relaxation must never false-strip normal short titles, tight rows, or 2-column numeric tables."""
    # 1. Normal single-span title above short body block (wide gap, no split page number).
    normal_short = (
        OCRLine("Annual Summary", 1.0, OCRBox(0.35, 0.10, 0.65, 0.112)),
        OCRLine("First body line detailing laboratory equipment inspection outcomes.", 1.0, OCRBox(0.10, 0.145, 0.85, 0.155)),
        OCRLine("Second body line confirming compliance with acoustic noise limits.", 1.0, OCRBox(0.10, 0.160, 0.84, 0.170)),
        OCRLine("Third body line documenting sensor drift across temperature cycles.", 1.0, OCRBox(0.10, 0.175, 0.82, 0.185)),
        OCRLine("Fourth body line closing the summary note.", 1.0, OCRBox(0.10, 0.190, 0.55, 0.200)),
    )
    assert _extract_spatial_hf_candidates(normal_short) == (set(), set())

    # 2. Split page-number band with tight vertical spacing (gap < 1.5 * med_h) -> rejected.
    tight_gap = (
        OCRLine("164", 1.0, OCRBox(0.18, 0.140, 0.21, 0.150)),
        OCRLine("Adam A. ZYCH", 1.0, OCRBox(0.45, 0.140, 0.58, 0.150)),
        OCRLine("Body line one starts immediately below without a header margin gap.", 1.0, OCRBox(0.18, 0.158, 0.82, 0.168)),
        OCRLine("Body line two continues the same short concluding paragraph.", 1.0, OCRBox(0.18, 0.172, 0.82, 0.182)),
        OCRLine("Body line three ends the short page cleanly.", 1.0, OCRBox(0.18, 0.186, 0.60, 0.196)),
    )
    assert _extract_spatial_hf_candidates(tight_gap) == (set(), set())

    # 3. Split header with insufficient horizontal separation (max_dx < 0.05) -> rejected.
    narrow_dx = (
        OCRLine("164", 1.0, OCRBox(0.18, 0.140, 0.21, 0.150)),
        OCRLine("Adam A. ZYCH", 1.0, OCRBox(0.23, 0.140, 0.38, 0.150)),
        OCRLine("Body line one starts after a vertical gap.", 1.0, OCRBox(0.18, 0.175, 0.82, 0.185)),
        OCRLine("Body line two continues the concluding paragraph.", 1.0, OCRBox(0.18, 0.190, 0.82, 0.200)),
        OCRLine("Body line three ends the short page cleanly.", 1.0, OCRBox(0.18, 0.205, 0.60, 0.215)),
    )
    assert _extract_spatial_hf_candidates(narrow_dx) == (set(), set())

    # 4. Compact 2-column numeric key-value block (adjacent band is also split label+num) -> rejected even with wide gap.
    kv_block = (
        OCRLine("Total Units", 1.0, OCRBox(0.12, 0.100, 0.30, 0.110)),
        OCRLine("12", 1.0, OCRBox(0.75, 0.100, 0.79, 0.110)),
        OCRLine("Passed Units", 1.0, OCRBox(0.12, 0.130, 0.32, 0.140)),
        OCRLine("11", 1.0, OCRBox(0.75, 0.130, 0.79, 0.140)),
        OCRLine("Failed Units", 1.0, OCRBox(0.12, 0.160, 0.31, 0.170)),
        OCRLine("1", 1.0, OCRBox(0.76, 0.160, 0.79, 0.170)),
    )
    assert _extract_spatial_hf_candidates(kv_block) == (set(), set())

    # 5. Short-page bottom split footer separated by >= 1.5 * med_h from body prose -> detected cleanly.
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


def test_extract_native_pdf_lines_soft_hyphen_0x02_parity_and_rejoin() -> None:
    """PDFium line-end and standalone 0x02 soft-hyphen rects normalize to '-' with zero control-char leakage."""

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

    # Corrupt control-char sequences must still be flagged by strip_invisible + count_control_garble_chars.
    for bad in ("bad\x02\x02burst", "lone \x02 stx", "\x02leading"):
        assert count_control_garble_chars(strip_invisible(bad)) >= 1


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
