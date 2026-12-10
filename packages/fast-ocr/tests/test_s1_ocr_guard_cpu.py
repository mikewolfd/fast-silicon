"""Pure-CPU unit tests for fs-lzrb ([S1] T2B 3-fix OCR guard cleanup).

Covers all 36+ verified adversarial boundary cases plus defensive input/threshold contracts
with strictly zero MLX / zero GPU:
  (a) Contraction- and part-number-aware `is_math_exempt_line` (`[A-Za-z0-9]+(?:['\\u2019][A-Za-z]+)*`).
  (b) `table_qa.detect_row_alignment_drift` Check-3 wrapped-row guard (with strict voucher/date,
      band-amount, adjacency, and anchor-overlap protections).
  (c) Optical Nyquist sub-9px pixel-height guard (`med_line_px_h < (min_med_px_h - 1e-6)`),
      IEEE-754 9.0px boundary tolerance, 90°/180°/270° CW rotation, and non-suppression of
      `table_row_alignment_drift` and `flagged_truncation`.
"""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from fast_ocr import (
    ANEOODGuardDecision,
    DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT,
    OPTICAL_NYQUIST_EPS,
    OCRBox,
    OCRLine,
    compute_median_line_px_height,
    detect_row_alignment_drift,
    evaluate_ane_ood_guard,
    evaluate_composite_ocr_guard,
    is_math_exempt_line,
)
from fast_ocr.preprocess import rotate_box_normalized


def _mk_band(y: float, cells: list[tuple[float, float, str]]) -> list[OCRLine]:
    return [
        OCRLine(text=txt, box=OCRBox(x0, y, x1, y + 0.014), confidence=0.98)
        for x0, x1, txt in cells
    ]


def _mk_prose_lines(n_lines: int, norm_h: float, *, confidence: float = 1.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n_lines):
        y0 = 0.08 + i * (norm_h + 0.015)
        out.append(
            {
                "text": f"Paragraph line number {i + 10} contains revenue figures and quarterly guidance",
                "confidence": confidence,
                "bbox": [0.08, y0, 0.90, y0 + norm_h],
            }
        )
    return out


def _assert_check3_sync_drift(issues: list[Any], context: str) -> None:
    assert len(issues) >= 1, f"{context}: expected Check-3 vertical sync drift issue"
    assert any(
        iss.kind == "row_alignment_drift" and "Vertical column sync drift" in iss.message
        for iss in issues
    ), f"{context}: expected Check-3 sync drift message, got {[i.message for i in issues]}"


def _mk_voucher_ledger_fixture() -> tuple[list[OCRLine], str]:
    vch_vis: list[OCRLine] = []
    vch_vis += _mk_band(
        0.20,
        [
            (0.05, 0.11, "01-14"),
            (0.14, 0.24, "VCH000101"),
            (0.28, 0.42, "SMITH JANE"),
            (0.46, 0.64, "TRAVEL AIRFARE"),
            (0.86, 0.94, "100.00"),
        ],
    )
    vch_vis += _mk_band(0.23, [(0.46, 0.68, "BOSTON TO AUSTIN RT")])
    vch_vis += _mk_band(
        0.26,
        [
            (0.05, 0.11, "01-18"),
            (0.14, 0.24, "VCH000102"),
            (0.28, 0.42, "DOE JOHN"),
            (0.46, 0.64, "LODGING HOTEL"),
            (0.86, 0.94, "250.00"),
        ],
    )
    vch_vis += _mk_band(
        0.32,
        [
            (0.05, 0.11, "01-22"),
            (0.14, 0.24, "VCH000103"),
            (0.28, 0.42, "LEE ALEX"),
            (0.46, 0.64, "LOCAL TRANSIT"),
            (0.86, 0.94, "75.00"),
        ],
    )
    drifted_html = (
        "<table><thead><tr><th>DATE</th><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>01-18</td><td>VCH000102</td><td>DOE JOHN</td><td>BOSTON TO AUSTIN RT<br>LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>01-22</td><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    return vch_vis, drifted_html


# ---------------------------------------------------------------------------
# (a) Contraction & alphanumeric part-number vs math boundary tests (18+ cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case_id", "sample"),
    [
        ("contraction_textbook_lets", "C Let's write."),
        ("contraction_lets_curly", "C Let\u2019s write."),
        ("contraction_obrien", "O'Brien"),
        ("contraction_obriens_double", "O'Brien's"),
        ("contraction_obrien_curly", "O\u2019Brien"),
        ("contraction_dont", "A don't stop"),
        ("contraction_its", "B it's ready"),
        ("contraction_im", "I'm done"),
        ("contraction_im_short_curly", "I\u2019m"),
        ("contraction_its_short_curly", "It\u2019s"),
        ("contraction_hes_short_curly", "He\u2019s"),
        ("contraction_lhopital", "l'Hôpital's Rule,"),
        ("partnum_varistor", "10D180L"),
        ("partnum_code", "T4789"),
        ("partnum_matrix_ids", "A11 A22 A33"),
        ("prose_long_contraction", "We can't approve the $1,250.00 voucher without receipts."),
        ("prose_eq_two_long_words", "revenue = baseline + adjustment"),
    ],
)
def test_fix_a_non_math_contractions_and_part_numbers_not_exempt(case_id: str, sample: str) -> None:
    assert is_math_exempt_line(sample) is False, f"{case_id}: unexpectedly exempted {sample!r}"


@pytest.mark.parametrize(
    ("case_id", "sample"),
    [
        ("math_simple_eq", "a + b = c"),
        ("math_prime_notation", "x' + y' = z'"),
        ("math_prime_curly_notation", "x\u2019 + y\u2019 = z\u2019"),
        ("math_prime_no_sym_branch", "x' y' z'"),
        ("math_func_prime", "f'(x) = g'(x)"),
        ("math_func_prime_curly", "f\u2019(x) = g\u2019(x)"),
        ("math_unicode", "∂u/∂t = ∑ sin(α_k)"),
        ("math_linear", "y = 2*x + 1"),
        ("math_axis_vars", "x y z w"),
        ("math_eq_one_prose_word_branch", "total = cost + tax"),
        ("blank_empty", ""),
        ("blank_spaces", "   \t  "),
        ("punct_only", "---"),
    ],
)
def test_fix_a_true_math_and_prime_notation_exempt(case_id: str, sample: str) -> None:
    assert is_math_exempt_line(sample) is True, f"{case_id}: failed to exempt {sample!r}"


# ---------------------------------------------------------------------------
# (b) Check-3 wrapped-row guard adversarial boundary tests (10+ cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["html", "gfm"])
def test_fix_b_clean_wrapped_non_voucher_2line_table_zero_fp(mode: str) -> None:
    wrap_clean_vis: list[OCRLine] = []
    wrap_clean_vis += _mk_band(
        0.20,
        [(0.05, 0.45, "Net sales revenue"), (0.70, 0.80, "4,890.00"), (0.85, 0.95, "4,616.40")],
    )
    wrap_clean_vis += _mk_band(0.25, [(0.05, 0.48, "Cash dividends declared and paid per")])
    wrap_clean_vis += _mk_band(
        0.28,
        [(0.05, 0.25, "ordinary share"), (0.70, 0.80, "1.34"), (0.85, 0.95, "1.28")],
    )
    wrap_clean_vis += _mk_band(0.33, [(0.05, 0.48, "Cash dividends declared and unpaid per")])
    wrap_clean_vis += _mk_band(
        0.36,
        [(0.05, 0.25, "ordinary share"), (0.70, 0.80, "0.35"), (0.85, 0.95, "0.33")],
    )
    if mode == "html":
        table_text = (
            "<table><thead><tr><th>METRIC</th><th>2016</th><th>2015</th></tr></thead><tbody>"
            "<tr><td>Net sales revenue</td><td>$4,890.00</td><td>$4,616.40</td></tr>"
            "<tr><td>Cash dividends declared and paid per ordinary share</td><td>$1.34</td><td>$1.28</td></tr>"
            "<tr><td>Cash dividends declared and unpaid per ordinary share</td><td>0.35</td><td>0.33</td></tr>"
            "</tbody></table>"
        )
    else:
        table_text = (
            "| METRIC | 2016 | 2015 |\n"
            "| --- | --- | --- |\n"
            "| Net sales revenue | $4,890.00 | $4,616.40 |\n"
            "| Cash dividends declared and paid per ordinary share | $1.34 | $1.28 |\n"
            "| Cash dividends declared and unpaid per ordinary share | 0.35 | 0.33 |\n"
        )
    issues = detect_row_alignment_drift(table_text, vision_lines=wrap_clean_vis)
    assert issues == []


@pytest.mark.parametrize(("label", "sep"), [("br", "<br>"), ("space_flattened", " ")])
def test_fix_b_drift_voucher_and_date_ledger_still_caught(label: str, sep: str) -> None:
    vch_vis, base_html = _mk_voucher_ledger_fixture()
    drifted_html = base_html.replace("<br>", sep)
    issues = detect_row_alignment_drift(drifted_html, vision_lines=vch_vis)
    _assert_check3_sync_drift(issues, f"voucher_and_date_{label}")


@pytest.mark.parametrize(("label", "sep"), [("br", "<br>"), ("space_flattened", " ")])
def test_fix_b_drift_date_only_ledger_no_voucher_still_caught(label: str, sep: str) -> None:
    date_only_vis: list[OCRLine] = []
    date_only_vis += _mk_band(
        0.20,
        [(0.05, 0.12, "01-14"), (0.20, 0.36, "SMITH JANE"), (0.42, 0.64, "TRAVEL AIRFARE"), (0.85, 0.94, "100.00")],
    )
    date_only_vis += _mk_band(0.23, [(0.42, 0.68, "BOSTON TO AUSTIN RT")])
    date_only_vis += _mk_band(
        0.26,
        [(0.05, 0.12, "01-18"), (0.20, 0.36, "DOE JOHN"), (0.42, 0.64, "LODGING HOTEL"), (0.85, 0.94, "250.00")],
    )
    date_only_vis += _mk_band(
        0.32,
        [(0.05, 0.12, "01-22"), (0.20, 0.36, "LEE ALEX"), (0.42, 0.64, "LOCAL TRANSIT"), (0.85, 0.94, "75.00")],
    )
    drifted_html = (
        "<table><thead><tr><th>DATE</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>01-14</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        f"<tr><td>01-18</td><td>DOE JOHN</td><td>BOSTON TO AUSTIN RT{sep}LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>01-22</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    issues = detect_row_alignment_drift(drifted_html, vision_lines=date_only_vis)
    _assert_check3_sync_drift(issues, f"date_only_{label}")


@pytest.mark.parametrize(("label", "sep"), [("br", "<br>"), ("space_flattened", " ")])
def test_fix_b_drift_voucher_only_ledger_no_date_still_caught(label: str, sep: str) -> None:
    vch_only_vis: list[OCRLine] = []
    vch_only_vis += _mk_band(
        0.20,
        [(0.06, 0.18, "VCH000101"), (0.22, 0.38, "SMITH JANE"), (0.42, 0.64, "TRAVEL AIRFARE"), (0.85, 0.94, "100.00")],
    )
    vch_only_vis += _mk_band(0.23, [(0.42, 0.68, "BOSTON TO AUSTIN RT")])
    vch_only_vis += _mk_band(
        0.26,
        [(0.06, 0.18, "VCH000102"), (0.22, 0.38, "DOE JOHN"), (0.42, 0.64, "LODGING HOTEL"), (0.85, 0.94, "250.00")],
    )
    vch_only_vis += _mk_band(
        0.32,
        [(0.06, 0.18, "VCH000103"), (0.22, 0.38, "LEE ALEX"), (0.42, 0.64, "LOCAL TRANSIT"), (0.85, 0.94, "75.00")],
    )
    drifted_html = (
        "<table><thead><tr><th>VOUCHER</th><th>PAYEE</th><th>DESCRIPTION</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>VCH000101</td><td>SMITH JANE</td><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        f"<tr><td>VCH000102</td><td>DOE JOHN</td><td>BOSTON TO AUSTIN RT{sep}LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>VCH000103</td><td>LEE ALEX</td><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    issues = detect_row_alignment_drift(drifted_html, vision_lines=vch_only_vis)
    _assert_check3_sync_drift(issues, f"voucher_only_{label}")


def test_fix_b_drift_non_voucher_br_orphan_bleed_caught() -> None:
    novch_vis: list[OCRLine] = []
    novch_vis += _mk_band(0.20, [(0.08, 0.42, "TRAVEL AIRFARE"), (0.84, 0.94, "100.00")])
    novch_vis += _mk_band(0.23, [(0.08, 0.45, "BOSTON TO AUSTIN RT")])
    novch_vis += _mk_band(0.26, [(0.08, 0.42, "LODGING HOTEL"), (0.84, 0.94, "250.00")])
    novch_vis += _mk_band(0.32, [(0.08, 0.42, "LOCAL TRANSIT"), (0.84, 0.94, "75.00")])
    drifted_html = (
        "<table><thead><tr><th>CATEGORY</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL AIRFARE</td><td>100.00</td></tr>"
        "<tr><td>BOSTON TO AUSTIN RT<br>LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    _assert_check3_sync_drift(
        detect_row_alignment_drift(drifted_html, vision_lines=novch_vis),
        "non_voucher_br_orphan_bleed",
    )


def test_fix_b_drift_prev_band_has_amount_caught() -> None:
    amt_prev_vis: list[OCRLine] = []
    amt_prev_vis += _mk_band(0.20, [(0.08, 0.42, "TRAVEL AIRFARE"), (0.84, 0.94, "100.00")])
    amt_prev_vis += _mk_band(0.26, [(0.08, 0.42, "LODGING HOTEL"), (0.84, 0.94, "250.00")])
    amt_prev_vis += _mk_band(0.32, [(0.08, 0.42, "LOCAL TRANSIT"), (0.84, 0.94, "75.00")])
    merged_html = (
        "<table><thead><tr><th>CATEGORY</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>TRAVEL AIRFARE LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    _assert_check3_sync_drift(
        detect_row_alignment_drift(merged_html, vision_lines=amt_prev_vis),
        "prev_band_has_amount",
    )


def test_fix_b_drift_two_bands_above_caught() -> None:
    gap2_vis: list[OCRLine] = []
    gap2_vis += _mk_band(0.18, [(0.08, 0.48, "OPERATING EXPENSES HEADER LINE")])
    gap2_vis += _mk_band(0.22, [(0.08, 0.48, "UNRELATED INTERVENING BANNER")])
    gap2_vis += _mk_band(0.26, [(0.08, 0.42, "LODGING HOTEL"), (0.84, 0.94, "250.00")])
    gap2_vis += _mk_band(0.32, [(0.08, 0.42, "LOCAL TRANSIT"), (0.84, 0.94, "75.00")])
    gap2_html = (
        "<table><thead><tr><th>CATEGORY</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>OPERATING EXPENSES HEADER LINE LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    _assert_check3_sync_drift(
        detect_row_alignment_drift(gap2_html, vision_lines=gap2_vis),
        "two_bands_above",
    )


@pytest.mark.parametrize(
    ("case_id", "prev_extra", "key_extra"),
    [
        ("band_date_on_key_band", [], [(0.02, 0.07, "01-18")]),
        ("band_date_on_prev_band", [(0.02, 0.07, "01-17")], []),
        ("band_voucher_on_key_band", [], [(0.02, 0.07, "VCH000102")]),
        ("band_voucher_on_prev_band", [(0.02, 0.07, "VCH000101")], []),
    ],
)
def test_fix_b_band_level_date_or_voucher_blocks_wrap_exemption_even_when_omitted_in_html(
    case_id: str,
    prev_extra: list[tuple[float, float, str]],
    key_extra: list[tuple[float, float, str]],
) -> None:
    """Verify band-level date/voucher guards fire even if rendered HTML dropped those columns."""
    vis: list[OCRLine] = []
    vis += _mk_band(0.20, [(0.10, 0.45, "Net sales revenue"), (0.84, 0.94, "100.00")])
    vis += _mk_band(0.24, prev_extra + [(0.10, 0.48, "BOSTON TO AUSTIN RT")])
    vis += _mk_band(0.27, key_extra + [(0.10, 0.45, "LODGING HOTEL"), (0.84, 0.94, "250.00")])
    vis += _mk_band(0.32, [(0.10, 0.45, "LOCAL TRANSIT"), (0.84, 0.94, "75.00")])
    rendered_without_meta_cols = (
        "<table><thead><tr><th>CATEGORY</th><th>AMOUNT</th></tr></thead><tbody>"
        "<tr><td>Net sales revenue</td><td>100.00</td></tr>"
        "<tr><td>BOSTON TO AUSTIN RT LODGING HOTEL</td><td>250.00</td></tr>"
        "<tr><td>LOCAL TRANSIT</td><td>75.00</td></tr>"
        "</tbody></table>"
    )
    issues = detect_row_alignment_drift(rendered_without_meta_cols, vision_lines=vis)
    _assert_check3_sync_drift(issues, case_id)


# ---------------------------------------------------------------------------
# (c) Optical Nyquist sub-9px boundary & non-suppression tests (8+ cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "img_h", "expected_px"),
    [
        ("7p32px", 183, 7.32),
        ("8p60px", 215, 8.6),
        ("8p96px", 224, 8.96),
    ],
)
def test_fix_c_sub9px_thumbnails_abstain_omission(label: str, img_h: int, expected_px: float) -> None:
    prose_lines = _mk_prose_lines(10, 0.04)
    dropped_text = "\n".join(ln["text"] for ln in prose_lines[:6])

    ood = evaluate_ane_ood_guard(prose_lines, image_height=img_h)
    assert isinstance(ood, ANEOODGuardDecision)
    assert ood.ane_ood_abstained is True, label
    assert ood.ane_ood_reason == "optical_nyquist_sub9px", label
    assert ood.median_line_px_height is not None
    assert math.isclose(ood.median_line_px_height, expected_px, abs_tol=1e-6)

    comp = evaluate_composite_ocr_guard(
        prose_lines,
        dropped_text,
        omission_flagged=True,
        d_asym_clust=0.4,
        image_height=img_h,
    )
    assert comp["ane_ood_abstained"] is True
    assert comp["ane_ood_reason"] == "optical_nyquist_sub9px"
    assert comp["median_line_px_height"] == expected_px
    assert comp["flagged_omission"] is False
    assert comp["d_asym_clust"] == 0.0
    assert comp["flagged_truncation"] is False
    assert comp["table_row_alignment_drift"] is False
    assert comp["triggered"] is False


def test_fix_c_sub9px_never_suppresses_truncation() -> None:
    prose_lines = _mk_prose_lines(10, 0.04)
    dropped_text = "\n".join(ln["text"] for ln in prose_lines[:6])

    comp = evaluate_composite_ocr_guard(
        prose_lines,
        dropped_text,
        finish_reason="length",
        omission_flagged=True,
        d_asym_clust=0.4,
        image_height=183,
    )
    assert comp["ane_ood_abstained"] is True
    assert comp["ane_ood_reason"] == "optical_nyquist_sub9px"
    assert comp["flagged_omission"] is False
    assert comp["d_asym_clust"] == 0.0
    assert comp["flagged_truncation"] is True
    assert comp["triggered"] is True


def test_fix_c_sub9px_never_suppresses_table_drift() -> None:
    vch_vis, drifted_vch_html = _mk_voucher_ledger_fixture()
    # norm_h = 0.014 -> image_height = 550 gives 7.70 px (< 9.0 px).
    # Verify both OCRLine inputs and dict inputs behave identically.
    vch_dicts = [
        {"text": ln.text, "confidence": ln.confidence, "bbox": [ln.box.x0, ln.box.y0, ln.box.x1, ln.box.y1]}
        for ln in vch_vis
    ]
    for lines_input in (vch_vis, vch_dicts):
        comp = evaluate_composite_ocr_guard(
            lines_input,
            drifted_vch_html,
            omission_flagged=True,
            d_asym_clust=0.35,
            image_height=550,
        )
        assert comp["median_line_px_height"] == 7.7
        assert comp["ane_ood_abstained"] is True
        assert comp["ane_ood_reason"] == "optical_nyquist_sub9px"
        assert comp["flagged_omission"] is False
        assert comp["d_asym_clust"] == 0.0
        assert comp["table_row_alignment_drift"] is True
        assert comp["table_drift_issue_count"] >= 1
        assert comp["triggered"] is True


def test_fix_c_low_conf_ood_never_suppresses_drift_or_truncation() -> None:
    vch_vis, drifted_vch_html = _mk_voucher_ledger_fixture()
    low_conf_vis = [
        OCRLine(text=ln.text, confidence=0.50, box=ln.box)
        for ln in vch_vis
    ]
    # Legible pixel height (14.0 px), but 100% low confidence (> 0.25 over >= 8 lines).
    comp = evaluate_composite_ocr_guard(
        low_conf_vis,
        drifted_vch_html,
        finish_reason="length",
        omission_flagged=True,
        d_asym_clust=0.45,
        image_height=1000,
    )
    assert comp["ane_ood_abstained"] is True
    assert comp["ane_ood_reason"] == "low_conf_ratio"
    assert comp["flagged_omission"] is False
    assert comp["d_asym_clust"] == 0.0
    assert comp["table_row_alignment_drift"] is True
    assert comp["flagged_truncation"] is True
    assert comp["triggered"] is True


@pytest.mark.parametrize(
    ("label", "img_h", "expected_px"),
    [
        ("9p0px_exact", 225, 9.0),
        ("9p4px_legible", 235, 9.4),
    ],
)
def test_fix_c_legible_tables_and_exact_9px_boundary_do_not_abstain(
    label: str,
    img_h: int,
    expected_px: float,
) -> None:
    prose_lines = _mk_prose_lines(10, 0.04)
    dropped_text = "\n".join(ln["text"] for ln in prose_lines[:6])

    # Explicitly confirm the IEEE-754 boundary case: (0.12 - 0.08) * 225 == 8.999999999999998 < 9.0,
    # yet stays >= (9.0 - OPTICAL_NYQUIST_EPS) so nominal 9.0 px never falsely abstains.
    if img_h == 225:
        raw_h = (prose_lines[0]["bbox"][3] - prose_lines[0]["bbox"][1]) * 225.0
        assert raw_h < DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT
        assert raw_h >= DEFAULT_MIN_MEDIAN_LINE_PX_HEIGHT - OPTICAL_NYQUIST_EPS

    comp = evaluate_composite_ocr_guard(
        prose_lines,
        dropped_text,
        omission_flagged=True,
        d_asym_clust=0.4,
        image_height=img_h,
    )
    assert comp["median_line_px_height"] == expected_px, label
    assert comp["ane_ood_abstained"] is False, label
    assert comp["ane_ood_reason"] is None, label
    assert comp["flagged_omission"] is True, label
    assert comp["d_asym_clust"] == 0.4, label
    assert comp["triggered"] is True, label


@pytest.mark.parametrize("rot_cw", [90, 270, -90])
def test_fix_c_rotated_90_270_cw_uses_image_width_and_forwards_rotation_to_table_drift(rot_cw: int) -> None:
    prose_lines = _mk_prose_lines(10, 0.04)
    dropped_text = "\n".join(ln["text"] for ln in prose_lines[:6])
    rot_lines = [
        {"text": ln["text"], "confidence": 1.0, "bbox": [0.10 + i * 0.06, 0.08, 0.14 + i * 0.06, 0.90]}
        for i, ln in enumerate(prose_lines)
    ]

    # dx = 0.04; image_width=183 -> 7.32 px (< 9.0 -> abstain); image_width=235 -> 9.40 px (legible).
    sub = evaluate_composite_ocr_guard(
        rot_lines,
        dropped_text,
        omission_flagged=True,
        d_asym_clust=0.4,
        line_rotation_cw=rot_cw,
        image_height=1200,
        image_width=183,
    )
    ok = evaluate_composite_ocr_guard(
        rot_lines,
        dropped_text,
        omission_flagged=True,
        d_asym_clust=0.4,
        line_rotation_cw=rot_cw,
        image_height=1200,
        image_width=235,
    )
    assert sub["ane_ood_abstained"] is True
    assert sub["ane_ood_reason"] == "optical_nyquist_sub9px"
    assert sub["median_line_px_height"] == 7.32
    assert sub["flagged_omission"] is False

    assert ok["ane_ood_abstained"] is False
    assert ok["ane_ood_reason"] is None
    assert ok["median_line_px_height"] == 9.4
    assert ok["flagged_omission"] is True
    assert ok["triggered"] is True

    # Rotated 90°/270° with omitted image_height works from image_width alone, and
    # omitting or zeroing image_width falls back to image_height.
    assert math.isclose(
        compute_median_line_px_height(rot_lines, None, line_rotation_cw=rot_cw, image_width=183) or 0.0,
        7.32,
        abs_tol=1e-6,
    )
    assert math.isclose(
        compute_median_line_px_height(rot_lines, 183, line_rotation_cw=rot_cw, image_width=None) or 0.0,
        7.32,
        abs_tol=1e-6,
    )
    assert math.isclose(
        compute_median_line_px_height(rot_lines, 183, line_rotation_cw=rot_cw, image_width=0) or 0.0,
        7.32,
        abs_tol=1e-6,
    )

    # Verify line_rotation_cw is forwarded into detect_row_alignment_drift on an actual rotated table.
    vch_vis, drifted_vch_html = _mk_voucher_ledger_fixture()
    inv_rot = (-rot_cw) % 360
    rot_table_vis = [
        OCRLine(
            text=ln.text,
            confidence=ln.confidence,
            box=OCRBox(*rotate_box_normalized((ln.box.x0, ln.box.y0, ln.box.x1, ln.box.y1), inv_rot)),
        )
        for ln in vch_vis
    ]
    rot_comp = evaluate_composite_ocr_guard(
        rot_table_vis,
        drifted_vch_html,
        omission_flagged=True,
        d_asym_clust=0.35,
        line_rotation_cw=rot_cw,
        image_height=1200,
        image_width=550,  # 0.014 * 550 = 7.70 px (< 9.0 px -> abstains omission, still catches drift!)
    )
    assert rot_comp["median_line_px_height"] == 7.7
    assert rot_comp["ane_ood_abstained"] is True
    assert rot_comp["flagged_omission"] is False
    assert rot_comp["table_row_alignment_drift"] is True
    assert rot_comp["triggered"] is True


def test_fix_c_rotated_180_and_low_conf_boundary_and_defensive_validation() -> None:
    # 1. 180° rotation uses image_height (not image_width).
    prose_lines = _mk_prose_lines(10, 0.04)
    assert math.isclose(
        compute_median_line_px_height(prose_lines, 183, line_rotation_cw=180, image_width=1200) or 0.0,
        7.32,
        abs_tol=1e-6,
    )

    # 2. Exact low_conf_ratio == 0.25 boundary: 2/8 does NOT abstain; 3/8 DOES abstain.
    eight_lines = _mk_prose_lines(8, 0.04, confidence=0.95)
    for i in range(2):
        eight_lines[i]["confidence"] = 0.50
    ood_at_25 = evaluate_ane_ood_guard(eight_lines, image_height=250)
    assert ood_at_25.ane_ood_abstained is False
    assert ood_at_25.ane_low_conf_ratio == 0.25

    eight_lines[2]["confidence"] = 0.50
    ood_above_25 = evaluate_ane_ood_guard(eight_lines, image_height=250)
    assert ood_above_25.ane_ood_abstained is True
    assert ood_above_25.ane_ood_reason == "low_conf_ratio"

    # 3. Both low_conf_ratio and optical_nyquist_sub9px combine cleanly in canonical order.
    low_conf_sub9 = _mk_prose_lines(10, 0.04, confidence=0.50)
    ood_both = evaluate_ane_ood_guard(low_conf_sub9, image_height=183)
    assert ood_both.ane_ood_abstained is True
    assert ood_both.ane_ood_reason == "low_conf_ratio+optical_nyquist_sub9px"
    assert ood_both.to_dict()["ane_low_conf_ratio"] == 1.0

    # 4. Fewer than 8 lines never triggers low_conf_ratio alone, even at 100% low confidence.
    few_low_conf = _mk_prose_lines(7, 0.04, confidence=0.50)
    ood_few = evaluate_ane_ood_guard(few_low_conf, image_height=250)
    assert ood_few.ane_ood_abstained is False
    assert ood_few.ane_ood_reason is None

    # 5. Disabling the OOD gate still computes telemetry without abstaining.
    ood_disabled = evaluate_ane_ood_guard(low_conf_sub9, image_height=183, enable_ane_ood_gate=False)
    assert ood_disabled.ane_ood_abstained is False
    assert ood_disabled.ane_ood_reason is None
    assert ood_disabled.to_dict()["median_line_px_height"] == 7.32

    # 6. Missing, zero, negative, bool (Python & NumPy 2.x), or non-finite dimensions safely yield None.
    assert compute_median_line_px_height([], 1000) is None
    assert compute_median_line_px_height(low_conf_sub9, None) is None
    assert compute_median_line_px_height(low_conf_sub9, 0) is None
    assert compute_median_line_px_height(low_conf_sub9, -100) is None
    assert compute_median_line_px_height(low_conf_sub9, 0, line_rotation_cw=90, image_width=183) is None
    assert compute_median_line_px_height(low_conf_sub9, True) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, np.bool_(True)) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, np.array(True)) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, 1200, line_rotation_cw=90, image_width=True) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, 1200, line_rotation_cw=90, image_width=np.bool_(True)) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, float("nan")) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, float("inf")) is None  # type: ignore[arg-type]
    assert compute_median_line_px_height(low_conf_sub9, 1200, line_rotation_cw=90, image_width=float("nan")) is None  # type: ignore[arg-type]
    # Even-length extreme finite heights that overflow `(a + b) / 2` to inf safely yield None.
    overflow_lines = [
        {"text": "a", "confidence": 0.99, "bbox": [0.0, 0.0, 1.0, 1e307]},
        {"text": "b", "confidence": 0.99, "bbox": [0.0, 0.0, 1.0, 1e307]},
    ]
    assert compute_median_line_px_height(overflow_lines, 10) is None

    # 7. numpy.ndarray bboxes work cleanly; malformed/string/bool/non-sized/None lines are safely ignored.
    np_lines = [
        {"text": "Numpy box line", "confidence": 0.99, "bbox": np.array([0.08, 0.10, 0.90, 0.14], dtype=np.float64)}
    ]
    assert math.isclose(compute_median_line_px_height(np_lines, 250) or 0.0, 10.0, abs_tol=1e-6)

    malformed: list[Any] = [
        None,
        OCRLine(text="none_box", confidence=0.99, box=None),  # type: ignore[arg-type]
        {"text": "bad_nan", "confidence": float("nan"), "bbox": [0.1, float("nan"), 0.5, 0.2]},
        {"text": "empty_span", "confidence": 0.99, "bbox": [0.1, 0.2, 0.5, 0.2]},
        {"text": "short", "confidence": 0.99, "bbox": [0.1, 0.2]},
        {"text": "non_sized", "confidence": 0.99, "bbox": 123},
        {"text": "four_char_str", "confidence": 0.99, "bbox": "0123"},
        {"text": "bool_coords", "confidence": True, "bbox": [False, False, True, True]},
        {"text": "np_bool_bbox", "confidence": 0.99, "bbox": np.array([False, False, True, True])},
        {"text": None, "confidence": 0.99, "bbox": [0.1, 0.2, 0.5, 0.2]},
    ]
    assert compute_median_line_px_height(malformed, 1000) is None

    # Non-finite or Python/NumPy bool confidence is treated fail-closed as 0.0 (< conf_thresh).
    for bad_conf in (float("nan"), True, np.bool_(True), np.array(True)):
        bad_conf_lines = [{"text": "x", "confidence": bad_conf, "bbox": [0.1, 0.1, 0.5, 0.2]}] * 8
        ood_bad = evaluate_ane_ood_guard(bad_conf_lines, image_height=1000)
        assert ood_bad.ane_ood_abstained is True
        assert ood_bad.ane_ood_reason == "low_conf_ratio"

    # 8. OCRLine with NaN/None box is filtered out instead of poisoning table_qa clustering,
    #    dict {"text": None} is coerced to "" (never "None"), and inputs are never mutated.
    vch_vis, drifted_vch_html = _mk_voucher_ledger_fixture()
    poisoned_vis = [
        OCRLine(text="poison_nan", confidence=0.99, box=OCRBox(0.1, float("nan"), 0.5, 0.2)),
        OCRLine(text="poison_none", confidence=0.99, box=None),  # type: ignore[arg-type]
        *vch_vis,
    ]
    comp_poisoned = evaluate_composite_ocr_guard(poisoned_vis, drifted_vch_html, image_height=1000)
    assert comp_poisoned["table_row_alignment_drift"] is True

    dict_lines_ro = [{"text": None, "confidence": 0.99, "bbox": [0.1, 0.1, 0.5, 0.14]}]
    dict_lines_snapshot = copy.deepcopy(dict_lines_ro)
    none_text_comp = evaluate_composite_ocr_guard(
        dict_lines_ro,
        "plain text without table",
        image_height=1000,
    )
    assert none_text_comp["table_row_alignment_drift"] is False
    assert dict_lines_ro == dict_lines_snapshot
    from fast_ocr.conservation_guards import _coerce_ocr_lines

    coerced_none = _coerce_ocr_lines([{"text": None, "confidence": 0.99, "bbox": [0.1, 0.1, 0.5, 0.14]}])
    assert len(coerced_none) == 1 and coerced_none[0].text == ""
    assert _coerce_ocr_lines([OCRLine(text="x", confidence=0.99, box=OCRBox(0.1, float("nan"), 0.5, 0.2))]) == []
    assert _coerce_ocr_lines([OCRLine(text="x", confidence=0.99, box=None)]) == []  # type: ignore[arg-type]

    # 9. Invalid non-finite / negative / Python or NumPy bool / non-cardinal parameters raise ValueError.
    with pytest.raises(ValueError):
        compute_median_line_px_height(prose_lines, 1000, line_rotation_cw=45)
    with pytest.raises(ValueError):
        compute_median_line_px_height(prose_lines, 1000, line_rotation_cw=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_median_line_px_height(prose_lines, 1000, line_rotation_cw=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, conf_thresh=float("nan"))
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, conf_thresh=-0.1)
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, max_ane_low_conf_ratio=float("nan"))
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, max_ane_low_conf_ratio=-0.1)
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, max_ane_low_conf_ratio=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, min_median_line_px_height=float("inf"))
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, min_median_line_px_height=-1.0)
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, min_median_line_px_height=np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, min_lines_for_low_conf=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_ane_ood_guard(prose_lines, image_height=1000, min_lines_for_low_conf=-1)
    with pytest.raises(ValueError):
        evaluate_composite_ocr_guard(prose_lines, "", image_height=1000, d_asym_clust=float("nan"))
    with pytest.raises(ValueError):
        evaluate_composite_ocr_guard(prose_lines, "", image_height=1000, d_asym_clust=-0.1)
    with pytest.raises(ValueError):
        evaluate_composite_ocr_guard(prose_lines, "", image_height=1000, table_drift_tolerance=float("nan"))
    with pytest.raises(ValueError):
        evaluate_composite_ocr_guard(prose_lines, "", image_height=1000, table_drift_tolerance=-0.01)


def test_conservation_guards_zero_mlx_import_isolation() -> None:
    """Importing and running fast_ocr conservation_guards and table_qa must never import MLX."""
    probe = (
        "import sys\n"
        "class _BlockMLX:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'mlx' or fullname.startswith('mlx.'):\n"
        "            raise ImportError(f'ZERO-MLX GUARD BLOCKED IMPORT: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockMLX())\n"
        "import fast_ocr\n"
        "from fast_ocr import conservation_guards, table_qa\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "assert conservation_guards.is_math_exempt_line(\"C Let's write.\") is False\n"
        "assert conservation_guards.is_math_exempt_line(\"x' + y' = z'\") is True\n"
        "lines = [{'text': 'TRAVEL AIRFARE', 'confidence': 0.99, 'bbox': [0.1, 0.2, 0.5, 0.24]}]\n"
        "comp = conservation_guards.evaluate_composite_ocr_guard(\n"
        "    lines, '<table><tr><td>A</td><td>10.00</td></tr><tr><td>B</td><td>20.00</td></tr></table>',\n"
        "    finish_reason='length', omission_flagged=True, d_asym_clust=0.3, image_height=183,\n"
        ")\n"
        "assert comp['ane_ood_abstained'] is True and comp['flagged_truncation'] is True and comp['triggered'] is True\n"
        "assert table_qa.detect_row_alignment_drift('plain text', vision_lines=None) == []\n"
        "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules\n"
        "print('ZERO_MLX_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ZERO_MLX_OK" in proc.stdout
