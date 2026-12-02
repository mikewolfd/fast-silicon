"""Zero-MLX CPU unit tests for gated sub-degree archival scan deskew and table-alignment QA."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.apple_vision import deskew_document_image, is_likely_camera_photo
from fast_ocr.preprocess import deskew_archival_scan_image, estimate_scan_skew_angle, rotate_image_cw
from fast_ocr.table_qa import audit_table_alignment, parse_money_value, parse_tables_from_text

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
