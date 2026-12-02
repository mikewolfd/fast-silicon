"""Zero-MLX CPU unit tests for gated sub-degree archival scan deskew and table-alignment QA."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.apple_vision import deskew_document_image, is_likely_camera_photo
from fast_ocr.preprocess import deskew_archival_scan_image, estimate_scan_skew_angle, rotate_box_normalized, rotate_image_cw
from fast_ocr.table_qa import (
    audit_table_alignment,
    parse_money_value,
    parse_tables_from_text,
    recover_truncated_table_amounts,
)
from fast_ocr.types import OCRBox, OCRLine

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SHARED_SRC_DIR = Path(__file__).resolve().parents[2] / "fast-shared" / "src"


def _make_synthetic_ledger_image(
    *,
    width: int = 1600,
    height: int = 1000,
    bg_rgb: tuple[int, int, int] = (248, 245, 228),
    tilt_ccw_deg: float = 0.0,
) -> Image.Image:
    """Render a synthetic wide gridless dot-leader ledger image on light archival paper."""
    img = Image.new("RGB", (width, height), bg_rgb)
    draw = ImageDraw.Draw(img)
    ink = (42, 42, 38)
    dot_ink = (90, 88, 80)

    # Draw crisp text-like horizontal rows with dot-leader gaps across 85% page width.
    y = 70
    row_pitch = 26
    for row_idx in range(30):
        if row_idx in (0, 8, 19):
            # Section heading on left only
            draw.rectangle([110, y, 310, y + 10], fill=ink)
            y += row_pitch
            continue
        # Left columns: date + code + vendor block
        draw.rectangle([95, y, 145, y + 9], fill=ink)
        draw.rectangle([165, y, 275, y + 9], fill=ink)
        draw.rectangle([305, y, 490, y + 9], fill=ink)
        # Dot leader across middle gap
        for dx in range(510, 860, 12):
            draw.rectangle([dx, y + 6, dx + 3, y + 8], fill=dot_ink)
        # Right columns: service dates + description + amount
        draw.rectangle([880, y, 975, y + 9], fill=ink)
        draw.rectangle([995, y, 1220, y + 9], fill=ink)
        for dx in range(1240, 1390, 12):
            draw.rectangle([dx, y + 6, dx + 3, y + 8], fill=dot_ink)
        draw.rectangle([1410, y, 1495, y + 9], fill=ink)
        y += row_pitch

    if abs(tilt_ccw_deg) > 1e-6:
        img = img.rotate(
            tilt_ccw_deg,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=bg_rgb,
        )
    return img


@pytest.mark.parametrize("tilt_ccw", [0.0, 0.5, 0.8, 1.2, 2.4, -0.9, -1.8])
def test_estimate_scan_skew_angle_subdegree_accuracy(tilt_ccw: float) -> None:
    img = _make_synthetic_ledger_image(tilt_ccw_deg=tilt_ccw)
    est = estimate_scan_skew_angle(img)
    assert est["eligible"] is True
    assert est["axis"] == "H"
    expected_rot = -tilt_ccw
    assert abs(float(est["angle_deg"]) - expected_rot) <= 0.15
    if abs(tilt_ccw) >= 0.5:
        assert float(est["energy_gain"]) >= 0.35
        assert float(est["peak_to_median"]) >= 2.0


def test_subdegree_deskew_upright_and_sideways_symmetry() -> None:
    tilted_upright = _make_synthetic_ledger_image(tilt_ccw_deg=1.2)
    # Simulate a raw 90-degree sideways PDF scan (270 deg CW -> needs 90 deg CW to be upright).
    tilted_sideways = rotate_image_cw(tilted_upright, 270)

    est_u = estimate_scan_skew_angle(tilted_upright)
    est_s = estimate_scan_skew_angle(tilted_sideways)
    assert est_u["axis"] == "H"
    assert est_s["axis"] == "V"
    assert abs(float(est_u["angle_deg"]) - float(est_s["angle_deg"])) <= 0.15
    assert abs(float(est_u["angle_deg"]) - (-1.2)) <= 0.15

    # Deskewing raw sideways scan BEFORE 90-deg cardinal rotation yields zero residual skew.
    deskewed_sideways, info_s = deskew_archival_scan_image(tilted_sideways)
    assert info_s["applied"] is True
    assert info_s["method"] == "subdegree_projection"
    assert abs(float(info_s["angle_deg"]) - (-1.2)) <= 0.15
    reoriented = rotate_image_cw(deskewed_sideways, 90)
    residual = estimate_scan_skew_angle(reoriented)
    assert abs(float(residual["angle_deg"])) <= 0.15


def test_subdegree_deskew_gates_leave_digital_and_ineligible_pages_untouched() -> None:
    # 0-degree born-digital page stays byte-identical (same PIL object).
    digital_0 = _make_synthetic_ledger_image(bg_rgb=(255, 255, 255), tilt_ccw_deg=0.0)
    out_0, info_0 = deskew_archival_scan_image(digital_0)
    assert out_0 is digital_0
    assert info_0["applied"] is False
    assert info_0["reason"] == "below_min_angle"

    # Tiny negligible jitter below min_angle_deg stays untouched.
    tiny_jitter = _make_synthetic_ledger_image(tilt_ccw_deg=0.15)
    out_j, info_j = deskew_archival_scan_image(tiny_jitter)
    assert out_j is tiny_jitter
    assert info_j["applied"] is False
    assert info_j["reason"] == "below_min_angle"

    # Small cropped table is rejected by size gate.
    small_crop = Image.new("RGB", (300, 200), (255, 255, 255))
    out_sm, info_sm = deskew_archival_scan_image(small_crop)
    assert out_sm is small_crop
    assert info_sm["applied"] is False and info_sm["reason"] == "too_small"

    # High-chroma saturated slide is rejected cleanly.
    chroma_slide = Image.new("RGB", (1000, 700), (20, 40, 235))
    out_ch, info_ch = deskew_archival_scan_image(chroma_slide)
    assert out_ch is chroma_slide
    assert info_ch["applied"] is False and info_ch["reason"] == "high_chroma"

    # Dark background page is rejected cleanly.
    dark_page = Image.new("RGB", (1000, 700), (30, 32, 35))
    out_dk, info_dk = deskew_archival_scan_image(dark_page)
    assert out_dk is dark_page
    assert info_dk["applied"] is False and info_dk["reason"] == "dark_background"

    # Blank white page is rejected cleanly.
    blank_page = Image.new("RGB", (1000, 700), (255, 255, 255))
    out_bl, info_bl = deskew_archival_scan_image(blank_page)
    assert out_bl is blank_page
    assert info_bl["applied"] is False and info_bl["reason"] == "low_contrast"


def test_deskew_document_image_auto_wiring_and_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_ocr.apple_vision as av

    # 1. Slightly skewed cream flatbed ledger deskews automatically under deskew="auto".
    skewed_scan = _make_synthetic_ledger_image(tilt_ccw_deg=1.2)
    assert is_likely_camera_photo(skewed_scan) is False
    deskewed, info = deskew_document_image(skewed_scan, mode="auto")
    assert info["applied"] is True
    assert info["method"] == "subdegree_projection"
    assert abs(float(info["angle_deg"]) - (-1.2)) <= 0.15
    assert abs(float(estimate_scan_skew_angle(deskewed)["angle_deg"])) <= 0.15

    # 2. 0-degree born-digital page stays byte-identical with exact legacy reason="not_camera_photo".
    clean_digital = _make_synthetic_ledger_image(bg_rgb=(255, 255, 255), tilt_ccw_deg=0.0)
    out_clean, info_clean = deskew_document_image(clean_digital, mode="auto")
    assert out_clean is clean_digital
    assert info_clean["applied"] is False
    assert info_clean["reason"] == "not_camera_photo"

    # 3. mode="off" is a strict no-op.
    out_off, info_off = deskew_document_image(skewed_scan, mode="off")
    assert out_off is skewed_scan
    assert info_off["applied"] is False and info_off["reason"] == "disabled"

    # 4. mode="on" with quad_detector=None falls back to archival scan deskew when no quad is found.
    monkeypatch.setattr(av, "detect_document_quad", lambda _im: None)
    out_on, info_on = deskew_document_image(skewed_scan, mode="on")
    assert info_on["applied"] is True
    assert info_on["method"] == "subdegree_projection"
    assert abs(float(info_on["angle_deg"]) - (-1.2)) <= 0.15

    # 5. Explicit quad_detector preserves exact low_confidence / full_frame_area contracts.
    tilted_quad = ((0.1, 0.1), (0.9, 0.12), (0.88, 0.9), (0.12, 0.88))
    out_low, info_low = deskew_document_image(
        skewed_scan,
        mode="on",
        min_confidence=0.80,
        quad_detector=lambda _im: (tilted_quad, 0.40),
    )
    assert out_low is skewed_scan
    assert info_low["applied"] is False and info_low["reason"] == "low_confidence"


def test_zero_mlx_imports_for_deskew_and_table_qa() -> None:
    sub_code = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r}); sys.path.insert(0, {str(SHARED_SRC_DIR)!r})\n"
        "from PIL import Image\n"
        "from fast_ocr.preprocess import deskew_archival_scan_image, estimate_scan_skew_angle\n"
        "from fast_ocr.apple_vision import deskew_document_image\n"
        "from fast_ocr.table_qa import audit_table_alignment\n"
        "im = Image.new('RGB', (400, 400), (255, 255, 255))\n"
        "_, info = deskew_document_image(im, mode='auto')\n"
        "assert info['applied'] is False\n"
        "rep = audit_table_alignment('| A | B |\\n| --- | --- |\\n| x | 1.00 |')\n"
        "assert rep.ok is True\n"
        "assert 'mlx' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", sub_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_parse_money_value_formats_and_rejections() -> None:
    assert parse_money_value("1,234.56") == pytest.approx(1234.56)
    assert parse_money_value("-3,358.02") == pytest.approx(-3358.02)
    assert parse_money_value("(123.45)") == pytest.approx(-123.45)
    assert parse_money_value("$511.50") == pytest.approx(511.50)
    assert parse_money_value("0.00") == pytest.approx(0.0)
    assert parse_money_value("50.00-") == pytest.approx(-50.0)

    for non_money in ("", "01/01/08", "01-31", "2024", "VCH001", "12.5%", "(12.00", "ACME CORP", "100"):
        assert parse_money_value(non_money) is None


def test_table_qa_catches_skewed_row_shift_and_subtotal_errors() -> None:
    # Simulated 1-2 row vertical upward shift on a gridless dot-leader ledger.
    shifted_html = """
    <table>
      <thead>
        <tr><th>OPERATIONS</th><th></th><th></th><th></th><th>01/01/25</th><th>01/31/25</th><th>TRANSIT PASS</th><th>511.50</th></tr>
      </thead>
      <tbody>
        <tr><td>BENEFITS</td><td></td><td></td><td></td><td>01/01/25</td><td>01/31/25</td><th>TRANSIT PASS</th><td>464.27</td></tr>
        <tr><td>01-31</td><td>S7</td><td>VCH000101</td><td></td><td>02/01/25</td><td>02/28/25</td><td>TRANSIT PASS</td><td>401.27</td></tr>
        <tr><td>02-28</td><td>S7</td><td>VCH000102</td><td></td><td>03/01/25</td><td>03/31/25</td><td>TRANSIT PASS</td><td>1,377.04</td></tr>
        <tr><td>03-28</td><td>S7</td><td>VCH000103</td><td></td><td></td><td></td><td>BENEFITS TOTALS</td><td></td></tr>
        <tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td>37.13</td></tr>
        <tr><td>01-14</td><td>P1</td><td>VCH000201</td><td>ACME TRAVEL</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>124.50</td></tr>
        <tr><td>01-23</td><td>P1</td><td>VCH000202</td><td>NORTHWIND AIR</td><td>01/15/25</td><td>01/15/25</td><td>AIRFARE</td><td>123.50</td></tr>
        <tr><td>02-06</td><td>P1</td><td>VCH000203</td><td>NORTHWIND AIR</td><td>01/22/25</td><td>01/23/25</td><td>LODGING</td><td>285.13</td></tr>
        <tr><td>UTILITIES</td><td></td><td></td><td></td><td></td><td></td><td></td><td>45.00</td></tr>
        <tr><td>01-07</td><td>P2</td><td>VCH000301</td><td>METRO TELECOM</td><td>12/11/24</td><td>12/11/24</td><td>DATA LINE</td><td>96.00</td></tr>
        <tr><td>01-23</td><td>S5</td><td>VCH000302</td><td></td><td>12/01/24</td><td>12/31/24</td><td>EQUIP TRANSFER</td><td></td></tr>
      </tbody>
    </table>
    """
    rep = audit_table_alignment(shifted_html)
    assert rep.ok is False
    kinds = [iss.kind for iss in rep.issues]
    assert kinds.count("heading_with_amount") == 4
    assert kinds.count("detail_missing_amount") == 1
    assert kinds.count("subtotal_mismatch") == 1
    assert rep.to_dict()["issue_count"] == 6

    # Explicit subtotal sum mismatch on an aligned section.
    bad_subtotal_html = """
    <table>
      <thead>
        <tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>VENDOR</th><th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr>
      </thead>
      <tbody>
        <tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td>01-14</td><td>P1</td><td>VCH000201</td><td>ACME TRAVEL</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>
        <tr><td>01-23</td><td>P1</td><td>VCH000202</td><td>NORTHWIND AIR</td><td>01/15/25</td><td>01/15/25</td><td>AIRFARE</td><td>250.50</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>399.50</td></tr>
      </tbody>
    </table>
    """
    rep_sub = audit_table_alignment(bad_subtotal_html)
    assert rep_sub.ok is False
    assert len(rep_sub.issues) == 1
    iss = rep_sub.issues[0]
    assert iss.kind == "subtotal_mismatch"
    assert iss.expected == pytest.approx(350.50)
    assert iss.actual == pytest.approx(399.50)


def test_table_qa_passes_clean_ledgers_and_continuations() -> None:
    # Clean HTML ledger with summary block, hierarchical grand total, detail section, and 1-col drifted total.
    clean_html = """
    <table>
      <thead>
        <tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>VENDOR</th><th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr>
      </thead>
      <tbody>
        <tr><td>OPERATIONS SUMMARY</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>SERVICES</td><td>100.00</td><td>40.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>SUPPLIES</td><td>250.50</td><td>60.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>SECTION TOTALS:</td><td>350.50</td><td>100.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>GRAND TOTALS:</td><td>950.50</td><td>300.00</td></tr>
        <tr><td>SERVICES</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td>04-10</td><td>P2</td><td>VCH001001</td><td>ALPHA CORP</td><td>03/01/25</td><td>03/31/25</td><td>HOSTING</td><td>15.25</td></tr>
        <tr><td>04-12</td><td>P2</td><td>VCH001002</td><td>ALPHA CORP</td><td>03/01/25</td><td>03/31/25</td><td>SUPPORT</td><td>24.75</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>SERVICES TOTALS:</td><td>40.00</td><td></td></tr>
      </tbody>
    </table>
    """
    rep = audit_table_alignment(clean_html)
    assert rep.ok is True
    assert rep.issues == ()
    assert rep.subtotals_verified == 2

    # Headerless top-of-page continuation whose partial sum < printed subtotal should not false-alarm.
    continuation_html = """
    <table>
      <thead>
        <tr><th>05-20</th><th>P9</th><th>VCH009001</th><th>BETA LLC</th><th>05/01/25</th><th>05/31/25</th><th>SERVICE</th><th>100.00</th></tr>
      </thead>
      <tbody>
        <tr><td>05-21</td><td>P9</td><td>VCH009002</td><td>BETA LLC</td><td>05/01/25</td><td>05/31/25</td><td>SERVICE</td><td>200.00</td></tr>
        <tr><td>05-22</td><td>P9</td><td>VCH009003</td><td>BETA LLC</td><td>05/01/25</td><td>05/31/25</td><td>SERVICE</td><td>150.00</td></tr>
        <tr><td>SUPPLIES</td><td></td><td></td><td></td><td></td><td></td><td></td><td>SERVICES TOTALS: 1,950.00</td></tr>
      </tbody>
    </table>
    """
    rep_cont = audit_table_alignment(continuation_html)
    assert rep_cont.ok is True
    assert rep_cont.issues == ()

    # Clean GFM pipe table passes and verifies subtotal.
    clean_gfm = (
        "| DATE | CODE | VOUCHER | VENDOR | AMOUNT |\n"
        "| --- | --- | --- | --- | ---: |\n"
        "| TRAVEL | | | | |\n"
        "| 01-10 | P1 | VCH0010 | ACME | 120.00 |\n"
        "| 01-11 | P1 | VCH0011 | ACME | 80.50 |\n"
        "| 01-12 | P1 | VCH0012 | ACME | -10.50 |\n"
        "| | | | TRAVEL TOTALS: | 190.00 |\n"
    )
    rep_gfm = audit_table_alignment(clean_gfm)
    assert rep_gfm.ok is True
    assert rep_gfm.subtotals_verified == 1
    assert len(parse_tables_from_text(clean_gfm)) == 1


def test_table_qa_horizontal_balance_and_non_financial_tables() -> None:
    # Clean horizontal balance grid (Opening + Adj1 + Adj2 + Net == Closing).
    balanced_html = """
    <table>
      <thead>
        <tr><th>FUND</th><th>OPENING AVAILABLE</th><th>TRANSFERS</th><th>ADJUSTMENTS</th><th>NET EXPEND</th><th>CLOSING BALANCE</th></tr>
      </thead>
      <tbody>
        <tr><td>FUND A</td><td>1,000.00</td><td>200.00</td><td>0.00</td><td>-350.25</td><td>849.75</td></tr>
        <tr><td>FUND B</td><td>500.00</td><td>-100.00</td><td>-400.00</td><td>0.00</td><td>0.00</td></tr>
        <tr><td>FUND C</td><td>2,500.50</td><td>0.00</td><td>0.00</td><td>-1,250.50</td><td>1,250.00</td></tr>
        <tr><td>FUND D</td><td>75.00</td><td>25.00</td><td>0.00</td><td>-10.00</td><td>90.00</td></tr>
      </tbody>
    </table>
    """
    rep_ok = audit_table_alignment(balanced_html)
    assert rep_ok.ok is True
    assert rep_ok.horizontal_rows_verified == 4

    # Corrupted grid with 2 bad closing/adjustment digits (e.g., 1-bit ink blot errors).
    corrupted_html = """
    <table>
      <thead>
        <tr><th>FUND</th><th>OPENING AVAILABLE</th><th>TRANSFERS</th><th>ADJUSTMENTS</th><th>NET EXPEND</th><th>CLOSING BALANCE</th></tr>
      </thead>
      <tbody>
        <tr><td>FUND A</td><td>1,000.00</td><td>200.00</td><td>0.00</td><td>-350.25</td><td>849.75</td></tr>
        <tr><td>FUND B</td><td>500.00</td><td>-100.00</td><td>-400.00</td><td>0.88</td><td>0.00</td></tr>
        <tr><td>FUND C</td><td>2,500.50</td><td>0.00</td><td>0.00</td><td>-1,250.50</td><td>1,250.00</td></tr>
        <tr><td>FUND D</td><td>75.00</td><td>25.00</td><td>0.00</td><td>-10.00</td><td>80.00</td></tr>
        <tr><td>FUND E</td><td>300.00</td><td>0.00</td><td>0.00</td><td>-50.00</td><td>250.00</td></tr>
      </tbody>
    </table>
    """
    rep_bad = audit_table_alignment(corrupted_html)
    assert rep_bad.ok is False
    assert rep_bad.horizontal_rows_verified == 3
    assert len(rep_bad.issues) == 2
    assert all(iss.kind == "horizontal_balance_mismatch" for iss in rep_bad.issues)
    assert rep_bad.issues[0].expected == pytest.approx(0.88)
    assert rep_bad.issues[0].actual == pytest.approx(0.00)
    assert rep_bad.issues[1].expected == pytest.approx(90.00)
    assert rep_bad.issues[1].actual == pytest.approx(80.00)

    # Generic non-financial numeric/spec table must never false-trigger.
    generic_md = (
        "| Model | Latency | Memory | Score1 | Score2 | Score3 |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Alpha | 12.40 | 2.10 | 91.20 | 88.50 | 94.10 |\n"
        "| Beta | 18.70 | 3.40 | 93.00 | 90.10 | 95.30 |\n"
        "| Gamma | 9.80 | 1.80 | 87.40 | 85.00 | 89.20 |\n"
        "| Delta | 15.10 | 2.60 | 92.10 | 89.40 | 93.80 |\n"
    )
    rep_gen = audit_table_alignment(generic_md)
    assert rep_gen.ok is True
    assert rep_gen.issues == ()


def test_table_qa_inline_summary_row_and_truncated_column_recovery() -> None:
    # Single merged 7-column HTML table:
    # - Row 0 has inline program label + 2 summary money columns (must NOT false-alarm as heading_with_amount!)
    # - Section 1 (blank payee) fits in 7 columns with valid amounts & subtotal
    # - Section 2 (with payee) truncates the 8th amount column on all 4 detail rows, while printing TRAVEL TOTALS!
    truncated_html = """
    <table>
      <thead>
        <tr><th>OPERATIONS</th><th></th><th></th><th></th><th>COMPENSATION</th><th>1,000.00</th><th>500.00</th></tr>
      </thead>
      <tbody>
        <tr><td></td><td></td><td></td><td></td><td>BENEFITS</td><td>200.00</td><td>50.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td>SUPPLIES</td><td>50.00</td><td>-10.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td>OPERATIONS TOTALS:</td><td>1,250.00</td><td>540.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td>GRAND TOTALS:</td><td>2,500.00</td><td>900.00</td></tr>
        <tr><td>ADMIN</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td>BENEFITS</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td>01-31</td><td>S7</td><td>VCH000101</td><td>01/01/25</td><td>01/31/25</td><td>TRANSIT PASS</td><td>120.00</td></tr>
        <tr><td>02-28</td><td>S7</td><td>VCH000102</td><td>02/01/25</td><td>02/28/25</td><td>TRANSIT PASS</td><td>130.00</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>BENEFITS TOTALS</td><td>250.00</td></tr>
        <tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
        <tr><td>01-14</td><td>P1</td><td>VCH000201</td><td>ACME TRAVEL</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td></tr>
        <tr><td>01-23</td><td>P1</td><td>VCH000202</td><td>NORTHWIND AIR</td><td>01/15/25</td><td>01/15/25</td><td>AIRFARE</td></tr>
        <tr><td>02-06</td><td>P1</td><td>VCH000203</td><td>NORTHWIND AIR</td><td>01/22/25</td><td>01/23/25</td><td>LODGING</td></tr>
        <tr><td>02-14</td><td>P1</td><td>VCH000204</td><td>METRO RAIL</td><td>02/01/25</td><td>02/01/25</td><td>RAIL PASS</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>736.70</td></tr>
      </tbody>
    </table>
    """
    before = audit_table_alignment(truncated_html)
    assert before.ok is False
    assert before.subtotals_verified == 2
    kinds = [iss.kind for iss in before.issues]
    assert "heading_with_amount" not in kinds
    assert kinds.count("detail_missing_amount") == 4
    assert kinds.count("subtotal_mismatch") == 1

    # Synthetic upright Vision prepass lines (including faint-dot artifacts: '249 00', '24321', '3749').
    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    upright_lines: list[OCRLine] = []
    upright_lines += _mk_band(0.30, [(0.08, 0.12, "01-31"), (0.14, 0.22, "VCH000101"), (0.89, 0.94, "120.00")])
    upright_lines += _mk_band(0.33, [(0.08, 0.12, "02-28"), (0.14, 0.22, "VCH000102"), (0.89, 0.94, "130.00")])
    upright_lines += _mk_band(0.36, [(0.72, 0.85, "BENEFITS TOTALS"), (0.89, 0.94, "250.00")])
    upright_lines += _mk_band(0.42, [(0.08, 0.12, "01-14"), (0.14, 0.22, "VCH000201"), (0.24, 0.36, "ACME TRAVEL"), (0.89, 0.94, "207.00")])
    upright_lines += _mk_band(0.45, [(0.08, 0.12, "01-23"), (0.14, 0.22, "VCH000202"), (0.24, 0.36, "NORTHWIND AIR"), (0.89, 0.94, "249 00")])
    upright_lines += _mk_band(0.48, [(0.08, 0.12, "02-06"), (0.14, 0.22, "VCH000203"), (0.24, 0.36, "NORTHWIND AIR"), (0.89, 0.94, "24321")])
    upright_lines += _mk_band(0.51, [(0.08, 0.12, "02-14"), (0.14, 0.22, "VCH000204"), (0.24, 0.36, "METRO RAIL"), (0.89, 0.94, "3749")])
    upright_lines += _mk_band(0.55, [(0.75, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "736.70")])

    recovered, rec_meta = recover_truncated_table_amounts(truncated_html, upright_lines, line_rotation_cw=0)
    assert rec_meta is not None and rec_meta["applied"] is True
    assert rec_meta["recovered_rows"] == 4
    assert rec_meta["issues_before"] == 5 and rec_meta["issues_after"] == 0
    assert rec_meta["qa_ok_after"] is True and rec_meta["subtotals_verified_after"] == 3

    after = audit_table_alignment(recovered)
    assert after.ok is True and after.subtotals_verified == 3
    tbl = parse_tables_from_text(recovered)[0]
    assert all(len(r) == 8 for r in tbl.rows)
    assert tbl.rows[11][-1] == "207.00"
    assert tbl.rows[12][-1] == "249.00"
    assert tbl.rows[13][-1] == "243.21"
    assert tbl.rows[14][-1] == "37.49"

    # Identical recovery when Vision boxes come from a raw 90-deg sideways scan (`line_rotation_cw=90`).
    raw_sideways_lines = [
        OCRLine(
            text=ln.text,
            box=OCRBox(*rotate_box_normalized((ln.box.x0, ln.box.y0, ln.box.x1, ln.box.y1), 270)),
            confidence=ln.confidence,
        )
        for ln in upright_lines
    ]
    rec_raw, meta_raw = recover_truncated_table_amounts(truncated_html, raw_sideways_lines, line_rotation_cw=90)
    assert meta_raw is not None and meta_raw["qa_ok_after"] is True
    assert rec_raw == recovered

    # Already-clean table is a strict no-op.
    noop_txt, noop_meta = recover_truncated_table_amounts(recovered, upright_lines, line_rotation_cw=0)
    assert noop_txt is recovered and noop_meta is None


def test_ovis_engine_step2_table_qa_recovery_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise `FastOvisOCREngine.ocr_images` Step 2 recovery wiring on truncated vs clean HTML ledgers."""
    from typing import Any
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    import fast_ocr.ovis_engine as oe
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_ocr.types import OCRResult, PageAnalysis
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

    truncated_html = (
        "<table><thead><tr><th>OPERATIONS</th><th></th><th></th><th></th>"
        "<th>COMPENSATION</th><th>1,000.00</th><th>500.00</th></tr></thead><tbody>"
        "<tr><td></td><td></td><td></td><td></td><td>BENEFITS</td><td>200.00</td><td>50.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td>OPERATIONS TOTALS:</td><td>1,200.00</td><td>550.00</td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000201</td><td>ACME TRAVEL</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td></tr>"
        "<tr><td>01-23</td><td>P1</td><td>VCH000202</td><td>NORTHWIND AIR</td><td>01/15/25</td><td>01/15/25</td><td>AIRFARE</td></tr>"
        "<tr><td>02-06</td><td>P1</td><td>VCH000203</td><td>NORTHWIND AIR</td><td>01/22/25</td><td>01/23/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>450.00</td></tr>"
        "</tbody></table>"
    )
    clean_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>VENDOR</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000301</td><td>ACME</td><td>100.00</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000302</td><td>ACME</td><td>200.00</td></tr>"
        "<tr><td>01-16</td><td>P1</td><td>VCH000303</td><td>ACME</td><td>50.00</td></tr>"
        "<tr><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>350.00</td></tr>"
        "</tbody></table>"
    )

    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    vis_lines: list[OCRLine] = []
    vis_lines += _mk_band(0.40, [(0.08, 0.12, "01-14"), (0.14, 0.22, "VCH000201"), (0.24, 0.36, "ACME TRAVEL"), (0.89, 0.94, "100.00")])
    vis_lines += _mk_band(0.44, [(0.08, 0.12, "01-23"), (0.14, 0.22, "VCH000202"), (0.24, 0.36, "NORTHWIND AIR"), (0.89, 0.94, "150 00")])
    vis_lines += _mk_band(0.48, [(0.08, 0.12, "02-06"), (0.14, 0.22, "VCH000203"), (0.24, 0.36, "NORTHWIND AIR"), (0.89, 0.94, "200.00")])
    vis_lines += _mk_band(0.52, [(0.75, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "450.00")])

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
        estimated_columns=6,
        table_score=0.9,
        needs_vlm=True,
        escalation_reasons=("financial_table",),
    )
    pre0 = OCRResult(text="", raw_text="", backend_used="apple-vision:accurate:b3", lines=tuple(vis_lines), analysis=pa)
    pre1 = OCRResult(text="", raw_text="", backend_used="apple-vision:accurate:b3", lines=tuple(vis_lines), analysis=pa)

    outputs = [truncated_html, clean_html]

    def _fake_mm(**kw: Any):
        return [
            BatchedMMItemResult(
                generated_ids=ftok.encode(outputs[idx], add_special_tokens=False),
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
    results = stub_eng.ocr_images(imgs, pre_analyses=[pre0, pre1], table_mode="html")
    assert len(results) == 2

    # Item 0: truncated 7-col HTML ledger is automatically repaired to 8 cols with QA pass + metadata.
    r0 = results[0]
    assert r0.metadata.get("table_qa_recovery", {}).get("applied") is True
    assert r0.metadata["table_qa_recovery"]["recovered_rows"] == 3
    assert r0.metadata["table_qa_recovery"]["qa_ok_after"] is True
    assert r0.markdown_validation is not None and r0.markdown_validation.valid is True
    assert audit_table_alignment(r0.text).ok is True

    # Item 1: already-clean HTML ledger stays untouched with zero recovery metadata.
    r1 = results[1]
    assert "table_qa_recovery" not in r1.metadata
    assert audit_table_alignment(r1.text).ok is True

    # Rotated (`rot_cw=90`) scan where sideways Vision dropped 1 right-margin amount triggers
    # upright Vision fallback on `oriented_img` and recovers 100% of rows cleanly.
    sideways_dropped = [
        OCRLine(
            text=ln.text,
            box=OCRBox(*rotate_box_normalized((ln.box.x0, ln.box.y0, ln.box.x1, ln.box.y1), 270)),
            confidence=ln.confidence,
        )
        for ln in vis_lines
        if ln.text != "150 00"
    ]
    # Replace '150 00' with Vision dot-swap '1.500.00' / '150,00' on upright fallback to also test comma-decimal parsing.
    upright_fixed = [
        OCRLine(text=("150,00" if ln.text == "150 00" else ln.text), box=ln.box, confidence=ln.confidence)
        for ln in vis_lines
    ]
    pa_rot90 = PageAnalysis(
        width=400,
        height=600,
        line_count=len(sideways_dropped),
        char_count=180,
        digit_ratio=0.3,
        currency_hits=3,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=0.014,
        inferred_rotation_cw=90,
        ink_crop_box_px=None,
        ink_area_ratio=0.8,
        estimated_columns=6,
        table_score=0.9,
        needs_vlm=True,
        escalation_reasons=("financial_table", "rotated_page"),
    )
    pre_rot = OCRResult(
        text="",
        raw_text="",
        backend_used="apple-vision:accurate:b3",
        lines=tuple(sideways_dropped),
        analysis=pa_rot90,
        rotation_applied_cw=0,
    )
    fallback_calls: list[tuple[int, int]] = []

    class _FakeUprightVision:
        def recognize_image(self, im: Image.Image, **_kw: Any) -> OCRResult:
            fallback_calls.append(im.size)
            return OCRResult(
                text="",
                raw_text="",
                backend_used="apple-vision:accurate:b3",
                lines=tuple(upright_fixed),
                analysis=pa,
                rotation_applied_cw=0,
            )

    stub_eng.auto_orient = True
    stub_eng._vision_prepass = _FakeUprightVision()
    rot_results = stub_eng.ocr_images(
        [Image.new("RGB", (400, 600), (255, 255, 255)), Image.new("RGB", (600, 400), (255, 255, 255))],
        pre_analyses=[pre_rot, pre1],
        table_mode="html",
    )
    assert len(fallback_calls) == 1
    assert fallback_calls[0] == (600, 400)  # oriented_img was rotated 90 deg CW before upright Vision fallback!
    r_rot = rot_results[0]
    assert r_rot.metadata.get("table_qa_recovery", {}).get("applied") is True
    assert r_rot.metadata["table_qa_recovery"].get("upright_vision_fallback") is True
    assert r_rot.metadata["table_qa_recovery"]["recovered_rows"] == 3
    assert r_rot.metadata["table_qa_recovery"]["qa_ok_after"] is True
    assert audit_table_alignment(r_rot.text).ok is True
    assert "table_qa_recovery" not in rot_results[1].metadata


def test_sequential_vouchers_never_steal_neighbors_while_ocr_lookalikes_match() -> None:
    # Sequential voucher IDs differ by 1 digit (`...00085` vs `...00086`) and must never cross-match,
    # whereas an OCR letter/digit lookalike (`VCH0000A6` vs `VCH000046`) and thousands-dot (`2.113.35`) must recover.
    html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>VENDOR</th>"
        "<th>START</th><th>END</th><th>DESC</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>02-15</td><td>P1</td><td>VCH000085</td><td>ACME</td><td>02/06/25</td><td>02/06/25</td><td>AIRFARE</td></tr>"
        "<tr><td>02-15</td><td>P1</td><td>VCH000086</td><td>DO</td><td>02/08/25</td><td>02/08/25</td><td>AIRFARE</td></tr>"
        "<tr><td>02-16</td><td>P1</td><td>VCH0000A6</td><td>DO</td><td>02/09/25</td><td>02/09/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>2,361.35</td></tr>"
        "</tbody></table>"
    )

    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    lines: list[OCRLine] = []
    lines += _mk_band(0.40, [(0.08, 0.12, "02-15"), (0.14, 0.22, "VCH000085"), (0.89, 0.94, "124.50")])
    lines += _mk_band(0.44, [(0.08, 0.12, "02-15"), (0.14, 0.22, "VCH000086"), (0.89, 0.94, "123,50")])
    lines += _mk_band(0.48, [(0.08, 0.12, "02-16"), (0.14, 0.22, "VCH000046"), (0.89, 0.94, "2.113.35")])
    lines += _mk_band(0.52, [(0.75, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "2,361.35")])

    rec, meta = recover_truncated_table_amounts(html, lines, line_rotation_cw=0)
    assert meta is not None and meta["applied"] is True and meta["qa_ok_after"] is True
    tbl = parse_tables_from_text(rec)[0]
    assert tbl.rows[2][-1] == "124.50"
    assert tbl.rows[3][-1] == "123.50"
    assert tbl.rows[4][-1] == "2,113.35"


def test_all_rows_truncated_monetary_header_triggers_audit_and_total_row_recovery() -> None:
    """Tables with explicit monetary <thead> whose entire amount column was truncated must trigger audit + Vision recovery."""
    html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER NO.</th><th>PAYEE</th><th>SERVICE DATES</th>"
        "<th>DESCRIPTION</th><th>YTD AMOUNT</th><th>QUARTERLY AMOUNT</th></tr></thead><tbody>"
        "<tr><td>2008 ACCOUNT—Con.</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>03-28</td><td>P1</td><td>VCH000101</td><td>ACME</td><td>03/01/08</td><td>03/01/08</td><td>UTILITIES</td></tr>"
        "<tr><td>03-28</td><td>P1</td><td>VCH000102</td><td>DO</td><td>03/02/08</td><td>03/02/08</td><td>TELECOM</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>UTILITIES TOTALS:</td></tr>"
        "<tr><td>PRINTING</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>03-29</td><td>P1</td><td>VCH000201</td><td>PRINTCO</td><td>03/10/08</td><td>03/10/08</td><td>BROCHURES</td></tr>"
        "<tr><td>03-29</td><td>P1</td><td>VCH000202</td><td>DO</td><td>03/11/08</td><td>03/11/08</td><td>CARDS</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>PRINTING TOTALS:</td></tr>"
        "</tbody></table>"
    )
    before = audit_table_alignment(html)
    assert before.ok is False
    assert sum(1 for i in before.issues if i.kind == "detail_missing_amount") == 4
    assert sum(1 for i in before.issues if i.kind == "subtotal_mismatch" and i.actual is None) == 2

    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    lines: list[OCRLine] = []
    lines += _mk_band(0.20, [(0.08, 0.12, "03-28"), (0.14, 0.22, "VCH000101"), (0.89, 0.94, "120.00")])
    lines += _mk_band(0.24, [(0.08, 0.12, "03-28"), (0.14, 0.22, "VCH000102"), (0.89, 0.94, "80.00")])
    lines += _mk_band(0.28, [(0.70, 0.85, "UTILITIES TOTALS:"), (0.89, 0.94, "1,500.00")])
    lines += _mk_band(0.36, [(0.08, 0.12, "03-29"), (0.14, 0.22, "VCH000201"), (0.89, 0.94, "300.50")])
    lines += _mk_band(0.40, [(0.08, 0.12, "03-29"), (0.14, 0.22, "VCH000202"), (0.89, 0.94, "49.50")])
    lines += _mk_band(0.44, [(0.70, 0.85, "PRINTING TOTALS:"), (0.89, 0.94, "350.00")])

    rec, meta = recover_truncated_table_amounts(html, lines, line_rotation_cw=0)
    assert meta is not None and meta["applied"] is True
    assert meta["recovered_rows"] == 6
    assert meta["issues_after"] == 0
    assert meta["qa_ok_after"] is True
    assert meta["subtotals_verified_after"] == 1  # complete PRINTING section verified; —Con. section allowed < printed


def test_non_financial_table_without_monetary_header_is_never_falsely_flagged() -> None:
    """Non-financial schedules/logs with no monetary headers and no money values must stay ok=True."""
    html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>TICKET ID</th><th>OWNER</th>"
        "<th>START DATE</th><th>END DATE</th><th>NOTES</th></tr></thead><tbody>"
        "<tr><td>03-28</td><td>S1</td><td>TK000101</td><td>ALICE</td><td>03/01/26</td><td>03/02/26</td><td>INSPECTED</td></tr>"
        "<tr><td>03-28</td><td>S1</td><td>TK000102</td><td>BOB</td><td>03/02/26</td><td>03/03/26</td><td>VERIFIED</td></tr>"
        "<tr><td>03-29</td><td>S1</td><td>TK000103</td><td>CAROL</td><td>03/03/26</td><td>03/04/26</td><td>SHIPPED</td></tr>"
        "</tbody></table>"
    )
    rep = audit_table_alignment(html)
    assert rep.ok is True
    assert rep.issues == ()


def test_left_aligned_summary_block_passes_while_shifted_single_amount_heading_still_fails() -> None:
    """Left-aligned multi-row 2-col summary blocks pass; a vertically shifted single-amount heading still fails."""
    clean_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>YTD AMOUNT</th><th>QTD AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-10</td><td>P1</td><td>VCH00001</td><td>ACME</td><td>01/01/08</td><td>01/01/08</td><td></td><td>10.00</td></tr>"
        "<tr><td>01-11</td><td>P1</td><td>VCH00002</td><td>ACME</td><td>01/02/08</td><td>01/02/08</td><td></td><td>20.00</td></tr>"
        "<tr><td>01-12</td><td>P1</td><td>VCH00003</td><td>ACME</td><td>01/03/08</td><td>01/03/08</td><td></td><td>30.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>DETAIL TOTALS:</td><td>60.00</td></tr>"
        "<tr><td>FRANKED MAIL</td><td></td><td></td><td></td><td></td><td></td><td>100.00</td><td>50.00</td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td>200.00</td><td>75.00</td></tr>"
        "<tr><td>OFFICE TOTALS:</td><td></td><td></td><td></td><td></td><td></td><td>300.00</td><td>125.00</td></tr>"
        "</tbody></table>"
    )
    rep_clean = audit_table_alignment(clean_html)
    assert rep_clean.ok is True
    assert rep_clean.subtotals_verified == 2

    shifted_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>QTD AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-10</td><td>P1</td><td>VCH00001</td><td>ACME</td><td>01/01/08</td><td>01/01/08</td><td>ITEM</td><td>10.00</td></tr>"
        "<tr><td>01-11</td><td>P1</td><td>VCH00002</td><td>ACME</td><td>01/02/08</td><td>01/02/08</td><td>ITEM</td><td>20.00</td></tr>"
        "<tr><td>01-12</td><td>P1</td><td>VCH00003</td><td>ACME</td><td>01/03/08</td><td>01/03/08</td><td>ITEM</td><td>30.00</td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td>37.13</td></tr>"
        "</tbody></table>"
    )
    rep_shifted = audit_table_alignment(shifted_html)
    assert rep_shifted.ok is False
    assert any(i.kind == "heading_with_amount" for i in rep_shifted.issues)


def test_ocr_images_b1_preserves_auto_deskew() -> None:
    """`ocr_images(..., batch_size=1, deskew='auto')` must not silently downgrade deskew to False."""
    from fast_ocr.ovis_engine import FastOvisOCREngine
    from fast_ocr.types import OCRResult

    eng = FastOvisOCREngine.__new__(FastOvisOCREngine)
    eng.output_format = "markdown"
    eng.table_mode = "html"
    eng.strict_markdown_grammar = False
    eng.zoom_recover = False
    eng.crop_margins = False
    eng.auto_orient = True
    eng.adaptive_resolution = True
    eng.deskew = "auto"
    eng.drop_white_patches = False
    eng.speculative = "auto"
    eng.draft_k = 4
    eng.max_tokens = 256
    eng.auto_loop_recover = True
    eng.strip_headers_footers = False
    eng.normalize_faded_scans = False
    eng.continue_on_truncation = False
    eng.collect_logprob_confidence = "auto"
    eng.loop_breaker = False

    seen_deskew: list[object] = []

    def _fake_ocr_image(src: object, **kwargs: object) -> OCRResult:
        seen_deskew.append(kwargs.get("deskew"))
        return OCRResult(text="ok", raw_text="ok", backend_used="ovis")

    eng.ocr_image = _fake_ocr_image  # type: ignore[method-assign]
    imgs = [Image.new("RGB", (64, 64), (255, 255, 255)), Image.new("RGB", (64, 64), (255, 255, 255))]
    eng.ocr_images(imgs, batch_size=1, deskew="auto")
    assert seen_deskew == ["auto", "auto"]


def test_parse_vision_money_token_strips_scan_specks_but_keeps_signs_and_leading_dot() -> None:
    """Scan-speck punctuation around Vision money tokens strips cleanly without mangling signs or `.50`."""
    from fast_ocr.table_qa import _parse_vision_money_token

    assert _parse_vision_money_token("'235.10") == pytest.approx(235.10)
    assert _parse_vision_money_token("12.50.") == pytest.approx(12.50)
    assert _parse_vision_money_token("·-42.00'") == pytest.approx(-42.00)
    assert _parse_vision_money_token("(42.00)") == pytest.approx(-42.00)
    # Leading decimal point must NOT be stripped (stripping `.` would falsely turn `.50` into `50.0`!).
    assert _parse_vision_money_token(".50") is None
    assert _parse_vision_money_token(".50", allow_implied_cents=True) is None


def test_recover_truncated_table_amounts_fills_blank_rightmost_cells_in_place_without_widening() -> None:
    """Existing blank rightmost cells and right-shifted total labels must fill in place without adding a 9th column."""
    from fast_ocr.table_qa import parse_tables_from_text
    from fast_ocr.types import OCRBox, OCRLine

    html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>QTD AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-09</td><td>P1</td><td>VCH00100</td><td>ACME</td><td>01/01/08</td><td>01/01/08</td><td>MEALS</td><td>50.00</td></tr>"
        "<tr><td>01-10</td><td>P1</td><td>VCH00101</td><td>ACME</td><td>01/01/08</td><td>01/01/08</td><td>AIRFARE</td><td>120.00</td></tr>"
        "<tr><td>01-11</td><td>P1</td><td>VCH00102</td><td>DO</td><td>01/02/08</td><td>01/02/08</td><td>LODGING</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td></tr>"
        "</tbody></table>"
    )
    vision_lines = [
        OCRLine(text="01-09 P1 VCH00100 ACME 01/01/08 01/01/08 MEALS", box=OCRBox(0.05, 0.14, 0.78, 0.17), confidence=0.98),
        OCRLine(text="50.00", box=OCRBox(0.85, 0.14, 0.95, 0.17), confidence=0.98),
        OCRLine(text="01-10 P1 VCH00101 ACME 01/01/08 01/01/08 AIRFARE", box=OCRBox(0.05, 0.20, 0.78, 0.23), confidence=0.98),
        OCRLine(text="120.00", box=OCRBox(0.85, 0.20, 0.95, 0.23), confidence=0.98),
        OCRLine(text="01-11 P1 VCH00102 DO 01/02/08 01/02/08 LODGING", box=OCRBox(0.05, 0.28, 0.78, 0.31), confidence=0.98),
        OCRLine(text="80.50", box=OCRBox(0.85, 0.28, 0.95, 0.31), confidence=0.98),
        OCRLine(text="TRAVEL TOTALS:", box=OCRBox(0.60, 0.36, 0.78, 0.39), confidence=0.98),
        OCRLine(text="250.50", box=OCRBox(0.85, 0.36, 0.95, 0.39), confidence=0.98),
    ]
    out, meta = recover_truncated_table_amounts(html, vision_lines)
    assert meta is not None and meta["applied"] is True
    assert meta["qa_ok_after"] is True
    assert meta["recovered_rows"] == 2
    assert meta["subtotals_verified_after"] == 1
    parsed = parse_tables_from_text(out)[0]
    # Table width MUST stay 8 columns (not widened to 9!) and existing rows keep amounts in col 7.
    assert all(len(r) == 8 for r in parsed.rows)
    assert parsed.rows[2][-1] == "50.00"
    assert parsed.rows[3][-1] == "120.00"
    assert parsed.rows[4][-1] == "80.50"
    assert parsed.rows[5][-2] == "TRAVEL TOTALS:"
    assert parsed.rows[5][-1] == "250.50"


def test_parse_money_value_space_dot_thousands_and_stacked_cells() -> None:
    """Space/dot thousands and multi-line stacked cells parse cleanly while ambiguous tokens fail closed."""
    from fast_ocr.table_qa import parse_cell_money_values

    assert parse_money_value("2 140.56") == pytest.approx(2140.56)
    assert parse_money_value("1 234 567.89") == pytest.approx(1234567.89)
    assert parse_money_value("-2 140.56") == pytest.approx(-2140.56)
    assert parse_money_value("(2 140.56)") == pytest.approx(-2140.56)
    assert parse_money_value("28.749.98") == pytest.approx(28749.98)

    # Ambiguous / non-thousands / multi-line strings MUST be rejected by single-value parser.
    for bad in ("35 56", "12 34.56", "0 123.45", "0.100.12", "199.20\n", "199.20\n656.40", r"199.20\n656.40"):
        assert parse_money_value(bad) is None

    # Multi-line stacked amounts support real newlines, literal `\\n`, and `<br>`.
    assert parse_cell_money_values("199.20\n1,631.32\n656.40") == pytest.approx((199.20, 1631.32, 656.40))
    assert parse_cell_money_values(r"199.20\n1,631.32\n656.40") == pytest.approx((199.20, 1631.32, 656.40))
    assert parse_cell_money_values("22.00<br>10.00") == pytest.approx((22.00, 10.00))
    assert parse_cell_money_values(r"1 234.56\n2 345.67") == pytest.approx((1234.56, 2345.67))
    # Any malformed line inside a stacked cell fails closed to ().
    assert parse_cell_money_values("199.20\n1,631 32") == ()
    assert parse_cell_money_values(r"199.20\nN/A") == ()

    # Inline total extraction also supports space/dot thousands.
    from fast_ocr.table_qa import _extract_inline_money

    assert _extract_inline_money("TOTALS: 2 140.56") == pytest.approx(2140.56)
    assert _extract_inline_money("TOTALS: 28.749.98") == pytest.approx(28749.98)


def test_stacked_amounts_space_thousands_and_multiline_parents_never_widen_tables() -> None:
    """Stacked cells, space-thousands, and multi-line parent rows pass QA without false Vision widening."""
    from fast_ocr.table_qa import parse_tables_from_text
    from fast_ocr.types import OCRBox, OCRLine

    clean_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000101</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/30/2025</td>"
        "<td>INCIDENTAL\\nPER DIEM\\nTRANSPORT</td><td>199.20\\n1,631.32\\n656.40</td></tr>"
        "<tr><td>DOC000102</td><td>11/03/2025</td><td>BETA B</td><td>09/24/2025</td><td>09/24/2025</td>"
        "<td>TRANSPORT<br>LOCAL</td><td>22.00<br>10.00</td></tr>"
        "<tr><td>DOC000103</td><td>11/04/2025</td><td>GAMMA C</td><td>09/25/2025</td><td>09/25/2025</td>"
        "<td>EQUIPMENT</td><td>2 140.56</td></tr>"
        "<tr><td>DOC000104</td><td>11/05/2025</td><td>DELTA D</td><td>09/20/2025</td><td>09/22/2025</td>"
        "<td>ITINERARY CITY A TO CITY B</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>PER DIEM</td><td>68.22</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRANSPORTATION</td><td>63.50</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS</td><td>4,791.20</td></tr>"
        "</tbody></table>"
    )
    rep = audit_table_alignment(clean_html)
    assert rep.ok is True
    assert rep.subtotals_verified == 1

    vision_lines = [
        OCRLine(text="DOC000101 10/27/2025 ALPHA A", box=OCRBox(0.05, 0.14, 0.78, 0.17), confidence=0.98),
        OCRLine(text="199.20", box=OCRBox(0.85, 0.14, 0.95, 0.17), confidence=0.98),
        OCRLine(text="DOC000103 11/04/2025 GAMMA C", box=OCRBox(0.05, 0.24, 0.78, 0.27), confidence=0.98),
        OCRLine(text="2,140.56", box=OCRBox(0.85, 0.24, 0.95, 0.27), confidence=0.98),
        OCRLine(text="DOC000104 11/05/2025 DELTA D", box=OCRBox(0.05, 0.30, 0.78, 0.33), confidence=0.98),
        OCRLine(text="68.22", box=OCRBox(0.85, 0.30, 0.95, 0.33), confidence=0.98),
    ]
    out, meta = recover_truncated_table_amounts(clean_html, vision_lines)
    assert out is clean_html and meta is None

    # Partially corrupted stacked cell must fail audit transparently AND refuse to widen the 7-col table.
    partial_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000101</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/30/2025</td>"
        "<td>INCIDENTAL\\nPER DIEM</td><td>199.20\\n1,631 32</td></tr>"
        "<tr><td>DOC000102</td><td>11/03/2025</td><td>BETA B</td><td>09/24/2025</td><td>09/24/2025</td>"
        "<td>TRANSPORT</td><td>22.00</td></tr>"
        "<tr><td>DOC000103</td><td>11/04/2025</td><td>GAMMA C</td><td>09/25/2025</td><td>09/25/2025</td>"
        "<td>EQUIPMENT</td><td>100.00</td></tr>"
        "</tbody></table>"
    )
    rep_partial = audit_table_alignment(partial_html)
    assert rep_partial.ok is False
    assert [iss.kind for iss in rep_partial.issues] == ["detail_missing_amount"]
    out_p, meta_p = recover_truncated_table_amounts(partial_html, vision_lines)
    assert out_p is partial_html and meta_p is None
    assert all(len(r) == 7 for r in parse_tables_from_text(out_p)[0].rows)

    # Genuine missing-amount detail row followed by a blank-amount continuation row or non-TOTAL category subtotal STILL fails.
    genuine_missing_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000201</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/30/2025</td>"
        "<td>TRANSPORT</td><td>100.00</td></tr>"
        "<tr><td>DOC000202</td><td>10/28/2025</td><td>BETA B</td><td>09/25/2025</td><td>09/25/2025</td>"
        "<td>TRANSPORT</td><td>200.00</td></tr>"
        "<tr><td>DOC000203</td><td>10/29/2025</td><td>GAMMA C</td><td>09/26/2025</td><td>09/26/2025</td>"
        "<td>TRANSPORT</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL CATEGORY</td><td>450.00</td></tr>"
        "</tbody></table>"
    )
    rep_miss = audit_table_alignment(genuine_missing_html)
    assert rep_miss.ok is False
    assert any(iss.kind == "detail_missing_amount" and iss.row_index == 3 for iss in rep_miss.issues)

    # Single-line malformed numeric amount (`1,631 32`) must also refuse to widen the 7-col table.
    single_bad_html = partial_html.replace("199.20\\n1,631 32", "1,631 32")
    assert audit_table_alignment(single_bad_html).ok is False
    out_sb, meta_sb = recover_truncated_table_amounts(single_bad_html, vision_lines)
    assert out_sb is single_bad_html and meta_sb is None

    # 1-child multi-line parent whose single child exceeds prior rows passes when proven by next TOTAL row.
    one_child_proven_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000301</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/24/2025</td><td>TAXI</td><td>20.00</td></tr>"
        "<tr><td>DOC000302</td><td>10/28/2025</td><td>BETA B</td><td>09/25/2025</td><td>09/25/2025</td><td>PARKING</td><td>15.00</td></tr>"
        "<tr><td>DOC000303</td><td>10/29/2025</td><td>GAMMA C</td><td>09/26/2025</td><td>09/27/2025</td><td>ITINERARY A TO B</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>AIRFARE</td><td>450.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS</td><td>485.00</td></tr>"
        "</tbody></table>"
    )
    rep_one_child = audit_table_alignment(one_child_proven_html)
    assert rep_one_child.ok is True and rep_one_child.subtotals_verified == 1

    # Edge-case false-negative guards: 1 prior row before non-TOTAL subtotal, and all-credit negative section.
    one_prior_missing_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000401</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/24/2025</td><td>TRANSPORT</td><td>100.00</td></tr>"
        "<tr><td>DOC000402</td><td>10/28/2025</td><td>BETA B</td><td>09/25/2025</td><td>09/25/2025</td><td>TRANSPORT</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TRAVEL CATEGORY</td><td>250.00</td></tr>"
        "<tr><td>DOC000403</td><td>10/29/2025</td><td>GAMMA C</td><td>09/26/2025</td><td>09/26/2025</td><td>OTHER</td><td>50.00</td></tr>"
        "</tbody></table>"
    )
    assert any(iss.kind == "detail_missing_amount" and iss.row_index == 2 for iss in audit_table_alignment(one_prior_missing_html).issues)

    neg_credit_missing_html = (
        "<table><thead><tr><th>DOCUMENT NO.</th><th>DATE POSTED</th><th>PAYEE NAME</th>"
        "<th>START</th><th>END</th><th>DESCRIPTION</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>DOC000501</td><td>10/27/2025</td><td>ALPHA A</td><td>09/24/2025</td><td>09/24/2025</td><td>REFUND</td><td>-100.00</td></tr>"
        "<tr><td>DOC000502</td><td>10/28/2025</td><td>BETA B</td><td>09/25/2025</td><td>09/25/2025</td><td>REFUND</td><td>-200.00</td></tr>"
        "<tr><td>DOC000503</td><td>10/29/2025</td><td>GAMMA C</td><td>09/26/2025</td><td>09/26/2025</td><td>REFUND</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>REFUNDS CATEGORY</td><td>-450.00</td></tr>"
        "</tbody></table>"
    )
    assert any(iss.kind == "detail_missing_amount" and iss.row_index == 3 for iss in audit_table_alignment(neg_credit_missing_html).issues)


def test_space_date_detail_signature_and_vision_band_matching() -> None:
    """Bounded leading `MM DD` dates match ONLY with real detail signatures and never false-match prose numbers."""
    from fast_ocr.table_qa import (
        _cell_looks_like_corrupted_amount,
        _cluster_vision_bands,
        _match_row_to_vision_band,
        _norm_anchor_tokens,
        _row_is_detail_signature,
    )

    # Valid leading MM DD (01..12, 01..31) accompanied by voucher / service-date / alnum short-code.
    assert _row_is_detail_signature(
        ("01 22", "P1", "VCH000101", "ACME TRAVEL", "01/04/25", "01/04/25", "AIRFARE"), 7
    ) is True
    assert _row_is_detail_signature(("02 12", "AP", "VCH000102", "ACME TRAVEL", "AIRFARE"), 5) is True
    assert _row_is_detail_signature(
        ("12 31", "", "", "ACME TRAVEL", "12/01/25", "12/31/25", "RENT"), 7
    ) is True
    assert _row_is_detail_signature(("09 05", "S7", "NORTHWIND", "TRANSIT PASS"), 4) is True
    assert _row_is_detail_signature(("01  22", "P1", "VCH000103", "ACME"), 4) is True

    # Adversarial negative cases: prose numbers, state/word tokens, out-of-bounds month/day, multi-line, total rows.
    for non_detail in (
        ("12 30", "ALPHA CORP", "OFFICE SUPPLIES", "100.00"),
        ("12 30", "Box", "Widget", "50.00"),
        ("12 30", "NY", "WIDGET", "50.00"),
        ("12 30", "15", "20", "50.00"),
        ("12 30", "2pm", "Meeting", "50.00"),
        ("12 30", "", "", "50.00"),
        ("00 15", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("13 01", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("01 00", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("01 32", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("1 22", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("01\n22", "P1", "VCH000101", "ACME", "01/04/25", "AIRFARE"),
        ("01 22", "P1", "VCH000101", "TRAVEL TOTALS:"),
    ):
        assert _row_is_detail_signature(non_detail, len(non_detail)) is False

    # Space-separated numeric amount in rightmost cell (e.g. faint dot '12 30') still counts as corrupted amount.
    assert _cell_looks_like_corrupted_amount("12 30") is True

    # Vision band matching: space-date detail row matches hyphenated/spaced/slashed Vision dates,
    # while rejecting substring lookalikes ('12/01/22', '101 225') and giving zero boost to non-detail prose rows.
    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    # Row has no voucher and 1 service date + 2 word tokens -> 2.5 + 1.6 = 4.1 (< 6.5) without space-date match,
    # and 2.5 + 2.5 + 1.6 = 6.6 (>= 6.5) WITH space-date match!
    row_no_voucher = ("01 22", "P1", "ACME", "01/04/25", "AIRFARE")
    for vision_date in ("01-22", "01 22", "01/22"):
        lines = _mk_band(0.20, [(0.05, 0.70, f"{vision_date} P1 ACME 01/04/25 AIRFARE"), (0.85, 0.95, "125.00")])
        bands = _cluster_vision_bands(lines)
        blobs = [" ".join(ln.text for ln in b).lower() for b in bands]
        toks = [_norm_anchor_tokens(b) for b in blobs]
        assert _match_row_to_vision_band(row_no_voucher, bands, blobs, toks, min_band_idx=0) == 0

    # Embedded lookalike '12/01/22', '101 225', and full service dates '01/22/08' / '01-22-08' must NOT score as '01 22'.
    for bad_date_blob in (
        "12/01/22 P1 ACME 01/04/25 AIRFARE",
        "101 225 P1 ACME 01/04/25 AIRFARE",
        "01/22/08 P1 ACME 01/04/25 AIRFARE",
        "01-22-08 P1 ACME 01/04/25 AIRFARE",
    ):
        lines = _mk_band(0.20, [(0.05, 0.70, bad_date_blob), (0.85, 0.95, "125.00")])
        bands = _cluster_vision_bands(lines)
        blobs = [" ".join(ln.text for ln in b).lower() for b in bands]
        toks = [_norm_anchor_tokens(b) for b in blobs]
        assert _match_row_to_vision_band(row_no_voucher, bands, blobs, toks, min_band_idx=0) is None

    # Wrong-row collision: posting date '01 22' equals another row's service date '01/22/08'.
    # Band 0 (wrong row with posting date '02-01' and service date '01/22/08') MUST NOT steal the match from Band 1 ('01-22')!
    row_collision = ("01 22", "P1", "ACME", "01/22/08", "AIRFARE")
    collision_lines = _mk_band(
        0.20, [(0.05, 0.70, "02-01 P1 ACME 01/22/08 AIRFARE"), (0.85, 0.95, "999.00")]
    ) + _mk_band(
        0.24, [(0.05, 0.70, "01-22 P1 ACME 01/22/08 AIRFARE"), (0.85, 0.95, "125.00")]
    )
    c_bands = _cluster_vision_bands(collision_lines)
    c_blobs = [" ".join(ln.text for ln in b).lower() for b in c_bands]
    c_toks = [_norm_anchor_tokens(b) for b in c_blobs]
    assert _match_row_to_vision_band(row_collision, c_bands, c_blobs, c_toks, min_band_idx=0) == 1

    # Non-detail row starting with '12 30' must NOT receive a space-date boost in _match_row_to_vision_band().
    pure_prose_6 = ("12 30", "ALPHA BETA", "GAMMA DELTA", "EPSILON ZETA", "SUMMARY")
    lines_p6 = _mk_band(
        0.20,
        [(0.05, 0.75, "12-30 ALPHA BETA GAMMA DELTA EPSILON ZETA"), (0.85, 0.95, "100.00")],
    )
    bands_p6 = _cluster_vision_bands(lines_p6)
    blobs_p6 = [" ".join(ln.text for ln in b).lower() for b in bands_p6]
    toks_p6 = [_norm_anchor_tokens(b) for b in blobs_p6]
    # 6 matching tokens * 0.8 = 4.8 (< 6.5); if '12 30' falsely added +2.5 it would reach 7.3 >= 6.5!
    assert _row_is_detail_signature(pure_prose_6, len(pure_prose_6)) is False
    assert _match_row_to_vision_band(pure_prose_6, bands_p6, blobs_p6, toks_p6, min_band_idx=0) is None


def test_space_date_widening_recovery_and_unrecovered_subtotal_alignment() -> None:
    """Space-date truncated rows recover cleanly, and unrecovered label-only subtotals stay in col -2 without qa_ok_after=True."""
    from fast_ocr.table_qa import _patch_html_table_block

    truncated_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>TOTAL AMOUNT</th></tr></thead><tbody>"
        "<tr><td>BENEFITS</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01 10</td><td>S7</td><td>VCH000101</td><td>01/01/25</td><td>01/31/25</td><td>TRANSIT PASS</td><td>120.00</td></tr>"
        "<tr><td>01 20</td><td>S7</td><td>VCH000102</td><td>01/01/25</td><td>01/31/25</td><td>TRANSIT PASS</td><td>130.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>BENEFITS TOTALS:</td><td>250.00</td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01 22</td><td>P1</td><td>VCH000201</td><td>ACME TRAVEL</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td></tr>"
        "<tr><td>02 12</td><td>P1</td><td>VCH000202</td><td>NORTHWIND AIR</td><td>02/01/25</td><td>02/01/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>OFFICE TOTALS:</td></tr>"
        "</tbody></table>"
    )
    before = audit_table_alignment(truncated_html)
    assert before.ok is False
    assert sum(1 for i in before.issues if i.kind == "detail_missing_amount") == 2
    assert sum(1 for i in before.issues if i.kind == "subtotal_mismatch" and i.actual is None) == 2

    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    # Case 1: Vision recovers both space-date detail rows + TRAVEL TOTALS:, while OFFICE TOTALS: is missing from Vision.
    partial_lines: list[OCRLine] = []
    partial_lines += _mk_band(0.20, [(0.08, 0.12, "01-10"), (0.14, 0.22, "VCH000101"), (0.89, 0.94, "120.00")])
    partial_lines += _mk_band(0.24, [(0.08, 0.12, "01-20"), (0.14, 0.22, "VCH000102"), (0.89, 0.94, "130.00")])
    partial_lines += _mk_band(0.28, [(0.70, 0.85, "BENEFITS TOTALS:"), (0.89, 0.94, "250.00")])
    partial_lines += _mk_band(0.36, [(0.08, 0.12, "01-22"), (0.14, 0.22, "VCH000201"), (0.24, 0.36, "ACME TRAVEL"), (0.89, 0.94, "150.00")])
    partial_lines += _mk_band(0.40, [(0.08, 0.12, "02 12"), (0.14, 0.22, "VCH000202"), (0.24, 0.36, "NORTHWIND AIR"), (0.89, 0.94, "225.50")])
    partial_lines += _mk_band(0.44, [(0.70, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "375.50")])

    rec_partial, meta_partial = recover_truncated_table_amounts(truncated_html, partial_lines)
    assert meta_partial is not None and meta_partial["applied"] is True
    assert meta_partial["recovered_rows"] == 3
    assert meta_partial["issues_before"] == 4 and meta_partial["issues_after"] == 1
    # Unrecovered OFFICE TOTALS: MUST prevent qa_ok_after=True AND stay in col -2 (not shifted to col -1!).
    assert meta_partial["qa_ok_after"] is False
    tbl_p = parse_tables_from_text(rec_partial)[0]
    assert all(len(r) == 8 for r in tbl_p.rows)
    assert tbl_p.rows[0][-1] == "TOTAL AMOUNT"  # <thead> column header stays in rightmost amount column
    assert tbl_p.rows[2][3] == "" and tbl_p.rows[2][-1] == "120.00"  # blank-payee space-date row padded at col 3
    assert tbl_p.rows[4][-2] == "BENEFITS TOTALS:" and tbl_p.rows[4][-1] == "250.00"
    assert tbl_p.rows[6][-2] == "AIRFARE" and tbl_p.rows[6][-1] == "150.00"
    assert tbl_p.rows[7][-2] == "LODGING" and tbl_p.rows[7][-1] == "225.50"
    assert tbl_p.rows[8][-2] == "TRAVEL TOTALS:" and tbl_p.rows[8][-1] == "375.50"
    assert tbl_p.rows[9][-2] == "OFFICE TOTALS:" and tbl_p.rows[9][-1] == ""

    # Case 2: Vision also provides OFFICE TOTALS: -> all 4 missing rows recover and qa_ok_after becomes True.
    full_lines = list(partial_lines) + _mk_band(
        0.48, [(0.70, 0.85, "OFFICE TOTALS:"), (0.89, 0.94, "625.50")]
    )
    rec_full, meta_full = recover_truncated_table_amounts(truncated_html, full_lines)
    assert meta_full is not None and meta_full["applied"] is True
    assert meta_full["recovered_rows"] == 4
    assert meta_full["issues_after"] == 0 and meta_full["qa_ok_after"] is True
    tbl_f = parse_tables_from_text(rec_full)[0]
    assert tbl_f.rows[9][-2] == "OFFICE TOTALS:" and tbl_f.rows[9][-1] == "625.50"

    # Case 3: Direct _patch_html_table_block(needs_expand=True) keeps unrecovered space-date detail rows intact,
    # appends trailing blank on label-only subtotals, preserves inline-money subtotals and blank-rightmost subtotals.
    direct_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>TOTAL</th></tr></thead><tbody>"
        "<tr><td>01 22</td><td>P1</td><td>VCH000301</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td></tr>"
        "<tr><td>02 12</td><td>P1</td><td>VCH000302</td><td>BETA</td><td>02/01/25</td><td>02/01/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>SUBTOTAL:</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>SECTION TOTALS: 100.00</td></tr>"
        "</tbody></table>"
    )
    parsed_direct = parse_tables_from_text(direct_html)[0]
    patched_direct = _patch_html_table_block(direct_html, parsed_direct, {1: "100.00"})
    tbl_d = parse_tables_from_text(patched_direct)[0]
    assert all(len(r) == 8 for r in tbl_d.rows)
    assert tbl_d.rows[0][-1] == "TOTAL"  # <thead> header stays rightmost
    assert tbl_d.rows[1][-2] == "AIRFARE" and tbl_d.rows[1][-1] == "100.00"
    assert tbl_d.rows[2][-2] == "LODGING" and tbl_d.rows[2][-1] == ""  # unrecovered space-date detail row keeps cols 0..6
    assert tbl_d.rows[3][-2] == "TRAVEL TOTALS:" and tbl_d.rows[3][-1] == ""  # label-only subtotal stays in col -2
    assert tbl_d.rows[4][-2] == "SUBTOTAL:" and tbl_d.rows[4][-1] == ""  # blank-rightmost subtotal stays in col -2
    assert tbl_d.rows[5][-1] == "SECTION TOTALS: 100.00"  # inline-money total stays in rightmost column

    # Case 4: `<thead><tr><td>...TOTAL AMOUNT</td></tr></thead>` and repeated `<tbody>` header rows keep
    # `TOTAL AMOUNT` in rightmost col -1 during widening, while unrecovered subtotal rows stay in col -2.
    td_header_html = (
        "<table><thead><tr><td>DATE</td><td>CODE</td><td>VOUCHER</td><td>PAYEE</td>"
        "<td>START</td><td>END</td><td>TOTAL AMOUNT</td></tr></thead><tbody>"
        "<tr><td>01 22</td><td>P1</td><td>VCH000311</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td></tr>"
        "<tr><td>DATE</td><td>CODE</td><td>VOUCHER</td><td>PAYEE</td>"
        "<td>START</td><td>END</td><td>TOTAL AMOUNT</td></tr>"
        "<tr><td>02 12</td><td>P1</td><td>VCH000312</td><td>BETA</td><td>02/01/25</td><td>02/01/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td></tr>"
        "</tbody></table>"
    )
    parsed_tdh = parse_tables_from_text(td_header_html)[0]
    patched_tdh = _patch_html_table_block(td_header_html, parsed_tdh, {1: "100.00", 3: "200.00"})
    tbl_tdh = parse_tables_from_text(patched_tdh)[0]
    assert all(len(r) == 8 for r in tbl_tdh.rows)
    assert tbl_tdh.rows[0][-1] == "TOTAL AMOUNT"  # <thead><td> header stays in rightmost amount column
    assert tbl_tdh.rows[2][-1] == "TOTAL AMOUNT"  # repeated <tbody> header stays in rightmost amount column
    assert tbl_tdh.rows[4][-2] == "TRAVEL TOTALS:" and tbl_tdh.rows[4][-1] == ""


def test_audit_unpriced_subtotals_single_row_and_grand_totals_with_zero_fp_controls() -> None:
    """Unpriced subtotals after >=1 detail row or prior subtotal fail QA; empty sections & non-financial tables stay clean."""
    # 1. Single-row section + unpriced subtotal + consecutive unpriced grand total (plus blank spacer before grand total).
    single_row_unpriced_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000101</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000102</td><td>ACME</td><td>01/05/25</td><td>01/05/25</td><td>LODGING</td><td>200.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>300.00</td></tr>"
        "<tr><td>RENT</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-20</td><td>P1</td><td>VCH000103</td><td>LANDLORD CO</td><td>01/01/25</td><td>01/31/25</td><td>OFFICE RENT</td><td>500.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>RENT TOTALS:</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>GRAND TOTALS:</td><td></td></tr>"
        "</tbody></table>"
    )
    rep = audit_table_alignment(single_row_unpriced_html)
    assert rep.ok is False
    unpriced = [iss for iss in rep.issues if iss.kind == "subtotal_mismatch" and iss.actual is None]
    assert len(unpriced) == 2
    assert unpriced[0].row_index == 7 and unpriced[0].expected == pytest.approx(500.00)
    assert unpriced[1].row_index == 9 and unpriced[1].expected is None

    # Vision recovery fills both unpriced totals in place (keeping width=8) and reaches qa_ok_after=True.
    def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
        return [OCRLine(text=t, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98) for x0, x1, t in cells]

    vis_lines = (
        _mk_band(0.20, [(0.08, 0.12, "01-14"), (0.14, 0.22, "VCH000101"), (0.89, 0.94, "100.00")])
        + _mk_band(0.24, [(0.08, 0.12, "01-15"), (0.14, 0.22, "VCH000102"), (0.89, 0.94, "200.00")])
        + _mk_band(0.28, [(0.70, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "300.00")])
        + _mk_band(0.36, [(0.08, 0.12, "01-20"), (0.14, 0.22, "VCH000103"), (0.89, 0.94, "500.00")])
        + _mk_band(0.40, [(0.70, 0.85, "RENT TOTALS:"), (0.89, 0.94, "500.00")])
        + _mk_band(0.46, [(0.70, 0.85, "GRAND TOTALS:"), (0.89, 0.94, "800.00")])
    )
    rec, meta = recover_truncated_table_amounts(single_row_unpriced_html, vis_lines)
    assert meta is not None and meta["applied"] is True
    assert meta["recovered_rows"] == 2 and meta["qa_ok_after"] is True
    parsed_rec = parse_tables_from_text(rec)[0]
    assert all(len(r) == 8 for r in parsed_rec.rows)
    assert parsed_rec.rows[7][-1] == "500.00"
    assert parsed_rec.rows[9][-1] == "800.00"

    # 2. Zero-FP control: empty-section subtotals with 0 prior amounts (both leading and after a fresh empty heading) stay ok=True.
    empty_section_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>PENDING</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>PENDING TOTALS:</td><td></td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000201</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000202</td><td>ACME</td><td>01/05/25</td><td>01/05/25</td><td>LODGING</td><td>200.00</td></tr>"
        "<tr><td>01-16</td><td>P1</td><td>VCH000203</td><td>ACME</td><td>01/06/25</td><td>01/06/25</td><td>MEALS</td><td>50.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>350.00</td></tr>"
        "<tr><td>EQUIPMENT</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>EQUIPMENT TOTALS:</td><td></td></tr>"
        "</tbody></table>"
    )
    rep_empty = audit_table_alignment(empty_section_html)
    assert rep_empty.ok is True and rep_empty.issues == () and rep_empty.subtotals_verified == 1

    # 3. Zero-FP control: non-financial table with a TOTAL row (no money columns, no monetary headers) stays ok=True.
    non_financial_total_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>TICKET ID</th><th>OWNER</th>"
        "<th>START</th><th>END</th><th>STATUS</th></tr></thead><tbody>"
        "<tr><td>03-28</td><td>S1</td><td>TK000101</td><td>ALICE</td><td>03/01/26</td><td>03/02/26</td><td>DONE</td></tr>"
        "<tr><td>03-29</td><td>S1</td><td>TK000102</td><td>BOB</td><td>03/02/26</td><td>03/03/26</td><td>DONE</td></tr>"
        "<tr><td>03-30</td><td>S1</td><td>TK000103</td><td>CAROL</td><td>03/03/26</td><td>03/04/26</td><td>DONE</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td>TOTAL ITEMS:</td><td></td></tr>"
        "</tbody></table>"
    )
    rep_nf = audit_table_alignment(non_financial_total_html)
    assert rep_nf.ok is True and rep_nf.issues == ()

    # 4. Zero-FP control: single-row continuation section with a larger priced subtotal still passes.
    single_row_cont_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000301</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>1,450.00</td></tr>"
        "<tr><td>SUPPLIES</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000302</td><td>ACME</td><td>01/05/25</td><td>01/05/25</td><td>PAPER</td><td>25.00</td></tr>"
        "<tr><td>01-16</td><td>P1</td><td>VCH000303</td><td>ACME</td><td>01/06/25</td><td>01/06/25</td><td>PENS</td><td>75.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>SUPPLIES TOTALS:</td><td>100.00</td></tr>"
        "</tbody></table>"
    )
    rep_cont = audit_table_alignment(single_row_cont_html)
    assert rep_cont.ok is True and rep_cont.issues == () and rep_cont.subtotals_verified == 1

    # 5. All-truncated table with a 1-row section: unpriced 1-row subtotal is flagged BEFORE recovery so partial
    #    recovery of detail rows is not rejected by after_sub_head > before_sub_head, stays in col -2, and keeps qa_ok_after=False.
    all_trunc_one_row_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>AMOUNT ($)</th></tr></thead><tbody>"
        "<tr><td>RENT</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01 15</td><td>P1</td><td>VCH000401</td><td>LANDLORD</td><td>01/01/25</td><td>01/31/25</td><td>OFFICE RENT</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>RENT TOTALS:</td></tr>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01 16</td><td>P1</td><td>VCH000402</td><td>ACME</td><td>01/02/25</td><td>01/02/25</td><td>AIRFARE</td></tr>"
        "<tr><td>01 17</td><td>P1</td><td>VCH000403</td><td>BETA</td><td>01/03/25</td><td>01/03/25</td><td>LODGING</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td></tr>"
        "</tbody></table>"
    )
    rep_at = audit_table_alignment(all_trunc_one_row_html)
    assert rep_at.ok is False
    assert sum(1 for i in rep_at.issues if i.kind == "detail_missing_amount") == 3
    assert sum(1 for i in rep_at.issues if i.kind == "subtotal_mismatch" and i.actual is None) == 2

    at_lines = (
        _mk_band(0.20, [(0.08, 0.12, "01-15"), (0.14, 0.22, "VCH000401"), (0.89, 0.94, "500.00")])
        + _mk_band(0.32, [(0.08, 0.12, "01-16"), (0.14, 0.22, "VCH000402"), (0.89, 0.94, "100.00")])
        + _mk_band(0.36, [(0.08, 0.12, "01-17"), (0.14, 0.22, "VCH000403"), (0.89, 0.94, "200.00")])
        + _mk_band(0.40, [(0.70, 0.85, "TRAVEL TOTALS:"), (0.89, 0.94, "300.00")])
    )
    rec_at, meta_at = recover_truncated_table_amounts(all_trunc_one_row_html, at_lines)
    assert meta_at is not None and meta_at["applied"] is True
    assert meta_at["recovered_rows"] == 4
    assert meta_at["issues_before"] == 5 and meta_at["issues_after"] == 1
    assert meta_at["qa_ok_after"] is False
    tbl_at = parse_tables_from_text(rec_at)[0]
    assert all(len(r) == 8 for r in tbl_at.rows)
    assert tbl_at.rows[3][-2] == "RENT TOTALS:" and tbl_at.rows[3][-1] == ""
    assert tbl_at.rows[7][-2] == "TRAVEL TOTALS:" and tbl_at.rows[7][-1] == "300.00"

    # 6. Empty section closed by unpriced section subtotal followed immediately by unpriced grand total:
    #    EQUIPMENT TOTALS: (empty section) is NOT flagged, while OFFICE TOTALS: (grand total) IS flagged!
    empty_then_grand_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000501</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000502</td><td>ACME</td><td>01/05/25</td><td>01/05/25</td><td>LODGING</td><td>250.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>350.00</td></tr>"
        "<tr><td>EQUIPMENT</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>EQUIPMENT TOTALS:</td><td></td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>OFFICE TOTALS:</td><td></td></tr>"
        "</tbody></table>"
    )
    rep_etg = audit_table_alignment(empty_then_grand_html)
    assert rep_etg.ok is False
    unpriced_etg = [i for i in rep_etg.issues if i.kind == "subtotal_mismatch" and i.actual is None]
    assert len(unpriced_etg) == 1
    assert unpriced_etg[0].row_index == 7 and unpriced_etg[0].expected is None

    # 7. Zero-FP controls: repeated mid-table header rows (`DATE | ... | TOTAL AMOUNT`) and prose footnote rows
    #    (`Note: Totals may not add due to rounding.`) must NOT trigger unpriced subtotal_mismatch or break verification.
    repeated_hdr_and_footnote_html = (
        "<table><thead><tr><th>DATE</th><th>CODE</th><th>VOUCHER</th><th>PAYEE</th>"
        "<th>START</th><th>END</th><th>DESC</th><th>TOTAL AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>01-14</td><td>P1</td><td>VCH000601</td><td>ACME</td><td>01/04/25</td><td>01/04/25</td><td>AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>DATE</td><td>CODE</td><td>VOUCHER</td><td>PAYEE</td>"
        "<td>START</td><td>END</td><td>DESC</td><td>TOTAL AMOUNT</td></tr>"
        "<tr><td>01-15</td><td>P1</td><td>VCH000602</td><td>ACME</td><td>01/05/25</td><td>01/05/25</td><td>LODGING</td><td>200.00</td></tr>"
        "<tr><td></td><td></td><td></td><td></td><td></td><td></td><td>TRAVEL TOTALS:</td><td>300.00</td></tr>"
        "<tr><td>Note: Totals may not add due to rounding.</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "<tr><td>* NOTES: Subtotals reflect adjusted figures.</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>"
        "</tbody></table>"
    )
    rep_rhf = audit_table_alignment(repeated_hdr_and_footnote_html)
    assert rep_rhf.ok is True and rep_rhf.issues == () and rep_rhf.subtotals_verified == 1



