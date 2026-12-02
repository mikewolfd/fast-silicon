"""Pure CPU unit tests for OCR-2: cross-page header/footer stripping, printed page-code preservation, and opt-in PDF packet boundary metadata."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from fast_ocr import (
    AutoOCRPipeline,
    FastOCR,
    detect_pdf_packet_boundaries,
    extract_pdf_horizontal_dividers,
    strip_multipage_headers_footers,
)
from fast_ocr.cli import _build_ocr_from_args, build_parser, main as cli_main
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _write_positioned_pdf_with_rules(
    out_pdf: Path,
    pages: list[dict[str, Any]],
) -> None:
    """Write a minimal valid PDF with positioned Helvetica text spans and optional horizontal vector rules."""
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"",
    ]
    kids: list[str] = []
    font_num = 3 + len(pages) * 2
    for idx, spec in enumerate(pages):
        pg_num = 3 + idx * 2
        ct_num = pg_num + 1
        kids.append(f"{pg_num} 0 R")
        ops: list[str] = []
        for x0, y, x1 in spec.get("rules", ()):
            ops.append(f"q 1 w {x0:g} {y:g} m {x1:g} {y:g} l S Q")
        for x, y, text, size in spec.get("spans", ()):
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


def test_strip_multipage_headers_footers_unnumbered_repetition_and_guards() -> None:
    # 1. Unnumbered running header + footer repeated across 4 pages -> stripped cleanly (including ATX-promoted top header)
    pages_4 = [
        f"# CONFIDENTIAL TECHNICAL REVIEW\n\nBody paragraph {i} explains optical calibration.\n\nInternal Distribution Only"
        for i in range(4)
    ]
    vlines_4 = [
        [
            OCRLine("CONFIDENTIAL TECHNICAL REVIEW", 1.0, OCRBox(0.10, 0.04, 0.65, 0.058)),
            OCRLine(f"Body paragraph {i} explains optical calibration.", 1.0, OCRBox(0.10, 0.22, 0.86, 0.238)),
            OCRLine("Secondary body line continues the methodology discussion.", 1.0, OCRBox(0.10, 0.26, 0.85, 0.278)),
            OCRLine("Internal Distribution Only", 1.0, OCRBox(0.32, 0.93, 0.68, 0.948)),
        ]
        for i in range(4)
    ]
    cleaned_4 = strip_multipage_headers_footers(pages_4, vision_lines_by_page=vlines_4)
    for i, txt in enumerate(cleaned_4):
        assert "CONFIDENTIAL TECHNICAL REVIEW" not in txt
        assert "Internal Distribution Only" not in txt
        assert f"Body paragraph {i} explains optical calibration." in txt

    # 2. 3-page document with cover page + 2 interior pages (>= 50% threshold) strips interior running header
    pages_3 = [
        "# ANNUAL COVER PAGE\n\nExecutive overview for fiscal cycle.",
        "REGIONAL OPERATIONS BRIEF\n\nInterior page two describes wafer yield metrics.",
        "REGIONAL OPERATIONS BRIEF\n\nInterior page three describes assembly scheduling.",
    ]
    cleaned_3 = strip_multipage_headers_footers(pages_3)
    assert "ANNUAL COVER PAGE" in cleaned_3[0]
    assert "REGIONAL OPERATIONS BRIEF" not in cleaned_3[1]
    assert "REGIONAL OPERATIONS BRIEF" not in cleaned_3[2]
    assert "wafer yield metrics." in cleaned_3[1]

    # 3. 2-page document is strictly a no-op
    pages_2 = [
        "SHARED TITLE LINE\n\nFirst page body text.",
        "SHARED TITLE LINE\n\nSecond page body text.",
    ]
    assert strip_multipage_headers_footers(pages_2) == pages_2

    # 4. Spatial guard: large-font display title (h >= 1.35 * med_h) is NOT stripped even when repeated
    tall_vlines = [
        [
            OCRLine("MAJOR SYSTEM SPECIFICATION", 1.0, OCRBox(0.12, 0.04, 0.82, 0.080)),  # h=0.040 >> 1.35 * 0.018
            OCRLine(f"Body paragraph {i} detail sentence one.", 1.0, OCRBox(0.10, 0.20, 0.85, 0.218)),
            OCRLine(f"Body paragraph {i} detail sentence two.", 1.0, OCRBox(0.10, 0.24, 0.85, 0.258)),
            OCRLine(f"Body paragraph {i} detail sentence three.", 1.0, OCRBox(0.10, 0.28, 0.85, 0.298)),
        ]
        for i in range(4)
    ]
    tall_pages = [f"# MAJOR SYSTEM SPECIFICATION\n\nBody paragraph {i} detail sentence one." for i in range(4)]
    assert strip_multipage_headers_footers(tall_pages, vision_lines_by_page=tall_vlines) == tall_pages

    # 5. Repeated table headers (GFM pipe, HTML <thead>, columnar spaces, table caption, multi-cell spatial top band)
    #    and numbered/structural section titles MUST NEVER be stripped!
    gfm_tbl_pages = [
        f"| Metric | FY2025 | FY2026 |\n| --- | ---: | ---: |\n| Row {i} | 100 | 120 |"
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(gfm_tbl_pages) == gfm_tbl_pages

    html_tbl_pages = [
        f"<table>\n<thead>\n<tr><th>Item</th><th>Value</th></tr>\n</thead>\n<tbody><tr><td>R{i}</td><td>{i}</td></tr></tbody>\n</table>"
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(html_tbl_pages) == html_tbl_pages

    caption_tbl_pages = [
        f"Consolidated Summary Grid\n\n| Metric | Amount |\n| --- | ---: |\n| Line {i} | $10.{i}0 |"
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(caption_tbl_pages) == caption_tbl_pages

    columnar_pages = [
        f"Account   Description   FY2026\n\nRow {i} operating expenditure line item."
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(columnar_pages) == columnar_pages

    spatial_tbl_hdr_vlines = [
        [
            OCRLine("Account", 1.0, OCRBox(0.06, 0.05, 0.22, 0.068)),
            OCRLine("Description", 1.0, OCRBox(0.32, 0.05, 0.56, 0.068)),
            OCRLine("Amount", 1.0, OCRBox(0.72, 0.05, 0.90, 0.068)),
            OCRLine(f"Line {i} narrative entry.", 1.0, OCRBox(0.06, 0.20, 0.85, 0.218)),
            OCRLine(f"Line {i} secondary note.", 1.0, OCRBox(0.06, 0.24, 0.85, 0.258)),
        ]
        for i in range(4)
    ]
    spatial_tbl_pages = [f"Account Description Amount\n\nLine {i} narrative entry." for i in range(4)]
    assert strip_multipage_headers_footers(spatial_tbl_pages, vision_lines_by_page=spatial_tbl_hdr_vlines) == spatial_tbl_pages

    section_pages = [
        f"## Section 2: Thermal Controls\n\nParagraph {i} describing valve calibration."
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(section_pages) == section_pages

    numbered_pages = [
        f"## 1.2 Operating Metrics\n\nParagraph {i} describing sensor throughput."
        for i in range(4)
    ]
    assert strip_multipage_headers_footers(numbered_pages) == numbered_pages


def test_strip_headers_footers_false_preserves_printed_page_codes_and_headers(tmp_path: Path) -> None:
    # 4-page born-digital PDF with repeated unnumbered header, unique printed page codes (B-508, D-6, A-2, C-14),
    # and explicit running footer ("Page 1".."Page 4").
    codes = ["B-508", "D-6", "A-2", "C-14"]
    pages_spec: list[dict[str, Any]] = []
    for i, code in enumerate(codes):
        pages_spec.append(
            {
                "spans": [
                    (72, 754, "ANNUAL ARCHIVAL LEDGER", 10),
                    (72, 720, code, 10),
                    (72, 680, f"Schedule entry {i} covers regional capital allocation across facilities.", 11),
                    (72, 658, f"Audit note {i} confirms verified baseline inventory balances.", 11),
                    (72, 636, f"Supplemental summary line {i} documents annual maintenance totals.", 11),
                    (72, 44, f"Page {i + 1}", 10),
                ]
            }
        )
    pdf_path = tmp_path / "archival_codes.pdf"
    _write_positioned_pdf_with_rules(pdf_path, pages_spec)

    # 1. strip_headers_footers=False strictly preserves ALL printed page codes AND repeated headers/footers!
    with AutoOCRPipeline(backend="auto", strip_headers_footers=False) as pipe_keep:
        res_keep = pipe_keep.ocr_pdf(pdf_path, dpi=120)

    assert len(res_keep) == 4
    for i, (res, code) in enumerate(zip(res_keep, codes)):
        assert res.backend_used == "native"
        assert "ANNUAL ARCHIVAL LEDGER" in res.text
        assert code in res.text
        assert f"Page {i + 1}" in res.text
        assert res.metadata.get("multipage_hf_stripped") is not True
        assert res.metadata["text_hygiene"]["is_usable"] is True
        assert res.metadata["text_hygiene"]["status"] == "usable"

    # 2. strip_headers_footers=True strips the repeated unnumbered header and "Page N" footer,
    #    while STILL preserving unique printed page codes B-508, D-6, A-2, C-14!
    with AutoOCRPipeline(backend="auto", strip_headers_footers=True) as pipe_strip:
        res_strip = pipe_strip.ocr_pdf(pdf_path, dpi=120)

    assert len(res_strip) == 4
    for i, (res, code) in enumerate(zip(res_strip, codes)):
        assert "ANNUAL ARCHIVAL LEDGER" not in res.text
        assert f"Page {i + 1}" not in res.text
        assert code in res.text
        assert f"Schedule entry {i}" in res.text
        assert res.metadata.get("multipage_hf_stripped") is True
        assert res.metadata["text_hygiene"]["is_usable"] is True

    # 3. Raster path (use_native_text=False) ALSO respects strip_headers_footers=False and attaches text_hygiene!
    class _StubRasterVision:
        def recognize_image(self, _img: object, *, page_index: int = 0, output_format: str = "markdown") -> OCRResult:
            code = codes[page_index]
            txt = f"ANNUAL ARCHIVAL LEDGER\n\n{code}\n\nRaster body text for page {page_index}."
            return OCRResult(
                text=txt,
                raw_text=txt,
                backend_used="apple-vision:accurate:b1",
                page_index=page_index,
                analysis=PageAnalysis(
                    width=800,
                    height=1000,
                    line_count=3,
                    char_count=len(txt),
                    digit_ratio=0.05,
                    currency_hits=0,
                    mean_confidence=0.98,
                    low_conf_line_ratio=0.0,
                    median_line_height=0.018,
                    inferred_rotation_cw=0,
                    ink_crop_box_px=None,
                    ink_area_ratio=1.0,
                    estimated_columns=1,
                    table_score=0.0,
                    needs_vlm=False,
                    escalation_reasons=(),
                ),
            )

    with AutoOCRPipeline(backend="auto", strip_headers_footers=False, vision_ocr=_StubRasterVision()) as pipe_rk:
        r_keep = pipe_rk.ocr_pdf(pdf_path, dpi=100, use_native_text=False)
    for res, code in zip(r_keep, codes):
        assert "ANNUAL ARCHIVAL LEDGER" in res.text
        assert code in res.text
        assert res.metadata["text_hygiene"]["is_usable"] is True

    with AutoOCRPipeline(backend="auto", strip_headers_footers=True, vision_ocr=_StubRasterVision()) as pipe_rs:
        r_strip = pipe_rs.ocr_pdf(pdf_path, dpi=100, use_native_text=False)
    for res, code in zip(r_strip, codes):
        assert "ANNUAL ARCHIVAL LEDGER" not in res.text
        assert code in res.text
        assert res.metadata.get("multipage_hf_stripped") is True
        assert res.metadata["text_hygiene"]["is_usable"] is True


def test_packet_boundary_detection_resets_exhibits_letters_dividers_and_cohesive_guards(tmp_path: Path) -> None:
    # 1. Page-number reset inside a real multi-page PDF detected EVEN when strip_headers_footers=True!
    reset_pages = [
        {
            "spans": [
                (72, 740, "Technical Specification Overview", 12),
                (72, 700, "Page 1 introduces thermal insulation tolerances for vacuum chambers.", 11),
                (72, 678, "All structural mounts undergo vibration verification prior to shipment.", 11),
                (280, 44, "Page 1", 10),
            ]
        },
        {
            "spans": [
                (72, 700, "Page 2 continues thermal insulation tolerances and pressure sensors.", 11),
                (72, 678, "Cryogenic valve manifolds remain sealed during extended endurance tests.", 11),
                (280, 44, "Page 2", 10),
            ]
        },
        {
            "spans": [
                (72, 700, "Page 3 concludes vacuum chamber endurance tests and signoff steps.", 11),
                (72, 678, "Quality assurance teams archive telemetry charts for compliance.", 11),
                (280, 44, "Page 3", 10),
            ]
        },
        {
            "spans": [
                (72, 740, "Appendix B: Independent Logistics Invoice Schedule", 12),
                (72, 700, "Freight dispatch manifests cover maritime container routing schedules.", 11),
                (72, 678, "Port clearance brokers confirm customs declarations on arrival.", 11),
                (280, 44, "Page 1", 10),
            ]
        },
    ]
    reset_pdf = tmp_path / "packet_reset.pdf"
    _write_positioned_pdf_with_rules(reset_pdf, reset_pages)

    # Default detect_packets=False omits packet_detection metadata
    with AutoOCRPipeline(backend="auto", strip_headers_footers=True) as pipe_off:
        outs_off = pipe_off.ocr_pdf(reset_pdf, dpi=120)
    assert all("packet_detection" not in r.metadata for r in outs_off)
    assert all("text_hygiene" in r.metadata for r in outs_off)

    # Per-call detect_packets=True fires page_reset at page index 3 even though strip_headers_footers=True stripped "Page 1"!
    with AutoOCRPipeline(backend="auto", strip_headers_footers=True) as pipe_on:
        outs_on = pipe_on.ocr_pdf(reset_pdf, dpi=120, detect_packets=True)
    pd0 = outs_on[0].metadata["packet_detection"]
    pd3 = outs_on[3].metadata["packet_detection"]
    assert pd0["is_packet"] is True
    assert pd0["boundary_pages"] == [3]
    assert pd0["is_boundary_page"] is False
    assert pd3["is_boundary_page"] is True
    assert any(c["kind"] == "page_reset" and c["page_index"] == 3 for c in pd3["page_candidates"])

    # 2. Sparse exhibit divider + multi-letter correspondence + cohesive single transcript guard
    exhibit_dec = detect_pdf_packet_boundaries(
        [
            "Opening memorandum detailing regional bridge inspection standards and concrete load tests.",
            "Exhibit A",
            "Attached laboratory concrete core compressive strength dataset and testing logs.",
        ]
    )
    assert exhibit_dec.is_packet is True
    assert any(c.kind == "exhibit_divider" and c.page_index == 1 for c in exhibit_dec.candidates)

    letter_dec = detect_pdf_packet_boundaries(
        [
            "Dear Director:\nWe write regarding coastal buoy maintenance schedules.\nSincerely,\nHarbor Operations",
            "Dear Commissioner:\nPlease review the attached aviation radar procurement estimate.\nBest regards,\nAvionics Group",
        ]
    )
    assert letter_dec.is_packet is True
    assert any(c.kind == "multi_salutation" and c.page_index == 1 for c in letter_dec.candidates)

    transcript_pages = [
        "Mr. Alpha. Good morning everyone, let us review the calibration status.\n"
        "Ms. Beta. Thank you, our team finished the baseline acoustic sweep.\n"
        "Mr. Alpha. Did the pressure gauges hold steady throughout the run?\n"
        "Ms. Beta. Yes, drift remained below one tenth of a percent.\n"
        "Mr. Alpha. Please submit the signed logbook before Friday.\n"
        "Ms. Beta. We will upload the complete archive this afternoon.\n"
        "Page 1",
        "Mr. Alpha. Moving to item two on the agenda regarding power supplies.\n"
        "Ms. Beta. Redundant inverters passed thermal cycling yesterday.\n"
        "Page 2",
        "Mr. Alpha. Thank you for the update.\nPage 3",
        "Page 1\nMr. Alpha. Continuing our technical review session.",
    ]
    cohesive_dec = detect_pdf_packet_boundaries(transcript_pages)
    assert cohesive_dec.is_packet is False
    assert cohesive_dec.cohesive_guard == "transcript"

    # 3. PDF vector horizontal divider extraction + lexical shift + subset page_indices alignment
    div_pdf = tmp_path / "vector_divider.pdf"
    _write_positioned_pdf_with_rules(
        div_pdf,
        [
            {
                # Running header rule at y=740 (norm_y ~ 0.066) on page 0 -> ignored if repeated at same y
                "rules": [(50, 740, 560)],
                "spans": [
                    (72, 700, "Botanical greenhouse irrigation schedule and soil moisture sensor calibration notes.", 11),
                    (72, 678, "Seedling germination rates remained optimal across tropical humidity chambers.", 11),
                ],
            },
            {
                # Same header rule at y=740 PLUS new section divider at y=650 (norm_y ~ 0.179 < 0.35) + sharp lexical shift
                "rules": [(50, 740, 560), (50, 650, 560)],
                "spans": [
                    (72, 620, "EXHIBIT B: Orbital Telemetry Transponder Specifications", 11),
                    (72, 596, "Satellite downlink antenna gain patterns verified across microwave frequencies.", 11),
                    (72, 574, "Solar array voltage regulators passed radiation hardness qualification.", 11),
                ],
            },
        ],
    )
    divs = extract_pdf_horizontal_dividers(div_pdf)
    assert len(divs) == 2
    assert len(divs[0]) == 1 and divs[0][0]["y"] < 0.10
    assert len(divs[1]) == 2 and any(0.15 < d["y"] < 0.25 for d in divs[1])

    with AutoOCRPipeline(backend="auto", detect_packets=True) as pipe_div:
        div_outs = pipe_div.ocr_pdf(div_pdf, dpi=120)
    assert len(div_outs) == 2
    assert div_outs[1].metadata["packet_detection"]["is_packet"] is True
    assert any(
        c["kind"] == "borderline_pdf_divider" and c["page_index"] == 1
        for c in div_outs[1].metadata["packet_detection"]["page_candidates"]
    )
    assert len(div_outs[1].metadata["packet_detection"]["horizontal_dividers"]) == 2

    # Subset page_indices alignment (e.g., [1, 2, 3]) maps candidate page_index to actual PDF page_index
    with AutoOCRPipeline(backend="auto", detect_packets=True) as pipe_sub:
        sub_outs = pipe_sub.ocr_pdf(reset_pdf, dpi=120, page_indices=[1, 2, 3])
    assert [r.page_index for r in sub_outs] == [1, 2, 3]
    assert sub_outs[2].metadata["packet_detection"]["is_packet"] is True
    assert sub_outs[2].metadata["packet_detection"]["boundary_pages"] == [3]

    # Fail-safe divider extraction on missing PDF path
    assert extract_pdf_horizontal_dividers(tmp_path / "does_not_exist.pdf", page_indices=[0, 1]) == [[], []]


def test_cli_detect_packets_and_no_strip_headers_footers_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    args_def = parser.parse_args(["run", "dummy.pdf"])
    assert args_def.detect_packets is False
    assert args_def.no_strip_headers_footers is False

    args_on = parser.parse_args(["run", "dummy.pdf", "--detect-packets", "--no-strip-headers-footers"])
    assert args_on.detect_packets is True
    assert args_on.no_strip_headers_footers is True
    built = _build_ocr_from_args(args_on)
    assert built.detect_packets is True
    assert built.strip_headers_footers is False

    # End-to-end CLI run on a real 3-page native PDF with exhibit divider + printed code B-508
    pdf_p = tmp_path / "cli_packet.pdf"
    _write_positioned_pdf_with_rules(
        pdf_p,
        [
            {
                "spans": [
                    (72, 740, "B-508", 10),
                    (72, 700, "Opening quarterly logistics memorandum reviewing maritime transit schedules.", 11),
                    (72, 678, "Warehouse throughput improved across all coastal distribution centers.", 11),
                ]
            },
            {"spans": [(240, 420, "Exhibit A", 12)]},
            {
                "spans": [
                    (72, 740, "D-6", 10),
                    (72, 700, "Attached calibration report for ultrasonic flow meters and pressure valves.", 11),
                    (72, 678, "All measurements passed laboratory repeatability verification checks.", 11),
                ]
            },
        ],
    )
    rc = cli_main(["run", str(pdf_p), "--detect-packets", "--no-strip-headers-footers", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["page_count"] == 3
    assert "B-508" in payload["results"][0]["text"]
    assert "D-6" in payload["results"][2]["text"]
    assert payload["results"][0]["metadata"]["packet_detection"]["is_packet"] is True
    assert payload["results"][1]["metadata"]["packet_detection"]["is_boundary_page"] is True
    assert payload["results"][0]["metadata"]["text_hygiene"]["is_usable"] is True


def test_packet_detector_zero_mlx_determinism_and_latency_budget(tmp_path: Path) -> None:
    # Build a 10-page native PDF with a packet reset on page 5 and a horizontal vector divider
    pages_10: list[dict[str, Any]] = []
    for i in range(5):
        pages_10.append(
            {
                "spans": [
                    (72, 750, "INTERNAL ENGINEERING DOSSIER", 10),
                    (72, 700, f"Thermal alloy fatigue report section {i} detailing furnace test cycles.", 11),
                    (72, 678, f"Microstructure grain measurements recorded across sample batch {i}.", 11),
                    (280, 44, f"Page {i + 1}", 10),
                ]
            }
        )
    for i in range(5):
        pages_10.append(
            {
                "rules": [(50, 650, 560)] if i == 0 else [],
                "spans": [
                    (72, 750, "INTERNAL ENGINEERING DOSSIER", 10),
                    (72, 700, f"Maritime container freight invoice schedule part {i} for port customs.", 11),
                    (72, 678, f"Vessel berth allocation and crane loading logs for shipment {i}.", 11),
                    (280, 44, f"Page {i + 1}", 10),
                ],
            }
        )
    pdf_10 = tmp_path / "ten_page_packet.pdf"
    _write_positioned_pdf_with_rules(pdf_10, pages_10)

    # 1. Determinism + < 5 ms/page latency budget check (divider extraction + packet detection)
    t0 = time.perf_counter()
    divs_a = extract_pdf_horizontal_dividers(pdf_10)
    raw_pages = [
        "\n".join(txt for _, _, txt, _ in spec["spans"])
        for spec in pages_10
    ]
    dec_a = detect_pdf_packet_boundaries(raw_pages, horizontal_dividers=divs_a)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    dec_b = detect_pdf_packet_boundaries(raw_pages, horizontal_dividers=extract_pdf_horizontal_dividers(pdf_10))

    assert dec_a.is_packet is True
    assert dec_a.to_dict() == dec_b.to_dict()
    assert (elapsed_ms / 10.0) < 5.0, f"Expected < 5 ms/page, got {elapsed_ms / 10.0:.2f} ms/page"

    # 2. Subprocess zero-MLX and zero-fast_decision_models import assertion
    sub_code = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "from fast_ocr import FastOCR, detect_pdf_packet_boundaries, strip_multipage_headers_footers\n"
        f"with FastOCR(backend='auto', detect_packets=True) as ocr:\n"
        f"    res = ocr.ocr_pdf({str(pdf_10)!r}, dpi=120)\n"
        "assert len(res) == 10\n"
        "assert all(r.backend_used == 'native' for r in res)\n"
        "assert res[0].metadata['packet_detection']['is_packet'] is True\n"
        "assert 'INTERNAL ENGINEERING DOSSIER' not in res[0].text\n"
        "assert all(r.metadata['text_hygiene']['is_usable'] is True for r in res)\n"
        "for banned in ('mlx', 'mlx.core', 'fast_ocr.vision', 'fast_ocr.ovis_engine', 'fast_decision_models'):\n"
        "    assert banned not in sys.modules, f'Unexpected import: {banned}'\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
