"""Pure CPU unit tests for `compute_adaptive_max_pixels` dense financial table and rotation guards (OCR-15)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from fast_ocr.region_router import compute_adaptive_max_pixels, estimate_visual_tokens
from fast_ocr.types import PageAnalysis

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _mk_page_analysis(
    *,
    width: int = 1700,
    height: int = 2200,
    line_count: int = 40,
    char_count: int = 2000,
    digit_ratio: float = 0.05,
    currency_hits: int = 0,
    median_line_height: float = 0.015,
    inferred_rotation_cw: int = 0,
    estimated_columns: int = 1,
    table_score: float = 0.0,
    escalation_reasons: tuple[str, ...] = (),
) -> PageAnalysis:
    return PageAnalysis(
        width=width,
        height=height,
        line_count=line_count,
        char_count=char_count,
        digit_ratio=digit_ratio,
        currency_hits=currency_hits,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=median_line_height,
        inferred_rotation_cw=inferred_rotation_cw,
        ink_crop_box_px=None,
        ink_area_ratio=1.0,
        estimated_columns=estimated_columns,
        table_score=table_score,
        needs_vlm=bool(escalation_reasons),
        escalation_reasons=escalation_reasons,
    )


@pytest.mark.parametrize("rot_cw", [90, 270, -90])
def test_rotated_sideways_dense_financial_and_payroll_scans_keep_standard_cap(rot_cw: int) -> None:
    """90/270-deg pre-pass measures text line length as `median_line_height`; never over-downscale."""
    # Wide 8-column landscape financial ledger scanned sideways (raw 2032x3259 -> oriented 3259x2032).
    ledger_pa = _mk_page_analysis(
        width=2032,
        height=3259,
        line_count=301,
        char_count=2433,
        digit_ratio=0.43,
        currency_hits=45,
        median_line_height=0.0328,
        inferred_rotation_cw=rot_cw,
        estimated_columns=9,
        table_score=1.0,
        escalation_reasons=("financial_table", "high_digit_density", "rotated_page"),
    )
    ledger_mp = compute_adaptive_max_pixels(ledger_pa, (3259, 2032), cropped_size=(3259, 2032))
    assert ledger_mp == 3_145_728
    ledger_vis = estimate_visual_tokens((3259, 2032), max_pixels=ledger_mp)
    assert 2_900 <= ledger_vis <= 3_150

    # Dense 29-row sideways payroll scan with ink crop (raw 1690x2747 -> oriented 2747x1690, crop 2618x1520).
    payroll_pa = _mk_page_analysis(
        width=1690,
        height=2747,
        line_count=140,
        char_count=1700,
        digit_ratio=0.19,
        currency_hits=47,
        median_line_height=0.0544,
        inferred_rotation_cw=rot_cw,
        estimated_columns=7,
        table_score=1.0,
        escalation_reasons=("financial_table", "rotated_page"),
    )
    payroll_mp = compute_adaptive_max_pixels(payroll_pa, (2747, 1690), cropped_size=(2618, 1520))
    assert payroll_mp == 3_145_728
    payroll_vis = estimate_visual_tokens((2618, 1520), max_pixels=payroll_mp)
    assert 2_900 <= payroll_vis <= 3_150

    # Sideways non-financial prose page also avoids bogus orthogonal line-length shrinkage, capped at 3.15M.
    rotated_prose_pa = _mk_page_analysis(
        width=2000,
        height=3000,
        line_count=32,
        digit_ratio=0.02,
        median_line_height=0.065,
        inferred_rotation_cw=rot_cw,
        estimated_columns=1,
        table_score=0.1,
        escalation_reasons=("rotated_page",),
    )
    assert compute_adaptive_max_pixels(rotated_prose_pa, (3000, 2000)) == 3_145_728


def test_rotated_owner_decision_precedence_preserved() -> None:
    """`tiny_font_scan` keeps 8.39M (`fs-1qor`) and `low_confidence_escape` keeps 16.78M precedence even on rotated pages."""
    tiny_rot_pa = _mk_page_analysis(
        width=2000,
        height=3200,
        line_count=180,
        digit_ratio=0.45,
        median_line_height=0.008,
        inferred_rotation_cw=90,
        estimated_columns=6,
        table_score=1.0,
        escalation_reasons=("financial_table", "tiny_font_scan", "rotated_page"),
    )
    assert compute_adaptive_max_pixels(tiny_rot_pa, (3200, 2000)) == 8_388_608
    assert compute_adaptive_max_pixels(tiny_rot_pa, (3200, 2000), tiny_font_max_pixels=16_777_216) == 16_777_216

    low_conf_rot_pa = _mk_page_analysis(
        width=2000,
        height=3200,
        line_count=120,
        digit_ratio=0.40,
        median_line_height=0.045,
        inferred_rotation_cw=90,
        estimated_columns=6,
        table_score=1.0,
        escalation_reasons=("financial_table", "low_vision_confidence", "rotated_page"),
    )
    assert compute_adaptive_max_pixels(low_conf_rot_pa, (3200, 2000)) == 3_145_728
    assert compute_adaptive_max_pixels(low_conf_rot_pa, (3200, 2000), low_confidence_escape=True) == 16_777_216


def test_upright_dense_financial_and_payroll_tables_keep_standard_cap() -> None:
    """Upright dense multi-column financial tables avoid over-downscaling even with tall/padded boxes."""
    # Upright 300-DPI wide financial ledger with padded/skew-inflated line height (44 px).
    upright_ledger = _mk_page_analysis(
        width=2747,
        height=1690,
        line_count=147,
        digit_ratio=0.18,
        currency_hits=47,
        median_line_height=0.026,
        inferred_rotation_cw=0,
        estimated_columns=6,
        table_score=1.0,
        escalation_reasons=("financial_table",),
    )
    mp = compute_adaptive_max_pixels(upright_ledger, (2747, 1690), cropped_size=(2618, 1520))
    assert mp == 3_145_728
    assert 2_900 <= estimate_visual_tokens((2618, 1520), max_pixels=mp) <= 3_150

    # Upright dense numeric grid triggered by high_digit_density without explicit currency symbols.
    numeric_grid = _mk_page_analysis(
        width=2697,
        height=1718,
        line_count=156,
        digit_ratio=0.52,
        currency_hits=0,
        median_line_height=0.028,
        inferred_rotation_cw=0,
        estimated_columns=6,
        table_score=1.0,
        escalation_reasons=("multi_column_table", "high_digit_density"),
    )
    assert compute_adaptive_max_pixels(numeric_grid, (2697, 1718), cropped_size=(2580, 1522)) == 3_145_728

    # Clean raster financial grid cropped below 3.15M keeps native resolution rather than shrinking.
    compact_grid = _mk_page_analysis(
        width=2700,
        height=1726,
        line_count=91,
        digit_ratio=0.50,
        currency_hits=70,
        median_line_height=0.0175,
        inferred_rotation_cw=0,
        estimated_columns=8,
        table_score=1.0,
        escalation_reasons=("financial_table", "high_digit_density"),
    )
    compact_mp = compute_adaptive_max_pixels(compact_grid, (2700, 1726), cropped_size=(2188, 1106))
    assert compact_mp == 3_145_728
    assert estimate_visual_tokens((2188, 1106), max_pixels=compact_mp) == estimate_visual_tokens((2188, 1106))

    # Caller-specified caps below 3.15M are still respected cleanly.
    assert compute_adaptive_max_pixels(upright_ledger, (2747, 1690), default_max_pixels=2_000_000) == 2_000_000
    assert compute_adaptive_max_pixels(upright_ledger, (2747, 1690), standard_max_pixels=2_500_000) == 2_500_000


def test_portrait_prose_180_rotation_and_non_dense_tables_keep_downscaling() -> None:
    """Standard portrait prose, 180-deg prose, 2-col scans, and light tables keep existing speedups."""
    portrait_prose = _mk_page_analysis(
        width=2550,
        height=3301,
        line_count=40,
        digit_ratio=0.03,
        median_line_height=0.0175,
        inferred_rotation_cw=0,
        estimated_columns=1,
        table_score=0.40,
        escalation_reasons=(),
    )
    prose_mp = compute_adaptive_max_pixels(portrait_prose, (2550, 3301), cropped_size=(2284, 3126))
    assert 1_000_000 <= prose_mp < 1_400_000

    # 180-deg rotation keeps the vertical line-height axis intact, so downscaling matches 0-deg prose.
    upside_down_prose = _mk_page_analysis(
        width=2550,
        height=3301,
        line_count=40,
        digit_ratio=0.03,
        median_line_height=0.0175,
        inferred_rotation_cw=180,
        estimated_columns=1,
        table_score=0.40,
        escalation_reasons=("rotated_page",),
    )
    assert compute_adaptive_max_pixels(upside_down_prose, (2550, 3301), cropped_size=(2284, 3126)) == prose_mp

    # Large-font two-column historical prose scan keeps shrinking (no olmOCR latency regression).
    two_col_scan = _mk_page_analysis(
        width=5712,
        height=3491,
        line_count=31,
        digit_ratio=0.0,
        median_line_height=0.0364,
        inferred_rotation_cw=0,
        estimated_columns=2,
        table_score=1.0,
        escalation_reasons=("two_column_layout",),
    )
    assert compute_adaptive_max_pixels(two_col_scan, (5712, 3491)) < 1_500_000

    # Dense non-financial multi-column text/math page (low digit_ratio, no financial flag) keeps scaling.
    multi_col_exam = _mk_page_analysis(
        width=1700,
        height=2200,
        line_count=115,
        digit_ratio=0.03,
        median_line_height=0.0137,
        inferred_rotation_cw=0,
        estimated_columns=5,
        table_score=1.0,
        escalation_reasons=("multi_column_table", "formula_or_math"),
    )
    exam_mp = compute_adaptive_max_pixels(multi_col_exam, (1700, 2200), cropped_size=(1448, 1978))
    assert 2_200_000 <= exam_mp < 2_700_000

    # Sparse/narrow table (< 50 lines or < 4 columns) still uses table_line_height_px=28 scaling.
    narrow_fin = _mk_page_analysis(
        width=2550,
        height=3300,
        line_count=53,
        digit_ratio=0.19,
        currency_hits=10,
        median_line_height=0.01345,
        inferred_rotation_cw=0,
        estimated_columns=3,
        table_score=1.0,
        escalation_reasons=("financial_table",),
    )
    narrow_mp = compute_adaptive_max_pixels(narrow_fin, (2550, 3300), cropped_size=(1994, 2816))
    assert 2_000_000 <= narrow_mp < 2_500_000


def test_adaptive_resolution_zero_mlx_import() -> None:
    """Using `compute_adaptive_max_pixels` and `estimate_visual_tokens` must import zero MLX modules."""
    code = (
        f"import sys; sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "from fast_ocr.region_router import compute_adaptive_max_pixels, estimate_visual_tokens\n"
        "from fast_ocr.types import PageAnalysis\n"
        "pa = PageAnalysis(2032, 3259, 250, 2000, 0.45, 40, 0.99, 0.0, 0.035, 90, None, 1.0, 8, 1.0, True, ('financial_table', 'rotated_page'))\n"
        "mp = compute_adaptive_max_pixels(pa, (3259, 2032))\n"
        "assert mp == 3_145_728\n"
        "assert 2900 <= estimate_visual_tokens((3259, 2032), max_pixels=mp) <= 3150\n"
        "assert 'mlx' not in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
