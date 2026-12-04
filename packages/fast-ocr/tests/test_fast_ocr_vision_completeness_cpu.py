"""Pure-CPU unit tests for vertical ink-coverage and interior strip-drop guard (fs-uj1q)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from fast_ocr.apple_vision import (
    AppleVisionOCR,
    analyze_page_from_lines,
    check_vision_vertical_ink_completeness,
)
from fast_ocr.types import OCRBox, OCRLine


def _draw_text_bars_image(
    y_norm_bands: list[tuple[float, float]],
    *,
    width: int = 600,
    height: int = 800,
) -> Image.Image:
    """Render dark simulated text strips (`row_frac` ~0.25) across specified vertical fractions."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    x0 = int(width * 0.12)
    x1 = int(width * 0.37)  # ~25% row ink fraction, inside [0.012, 0.55] text range
    for yn0, yn1 in y_norm_bands:
        y0 = max(0, int(round(yn0 * height)))
        y1 = min(height - 1, int(round(yn1 * height)))
        draw.rectangle([x0, y0, x1, y1], fill=(20, 20, 20))
    return img


def _lines_for_bands(y_norm_bands: list[tuple[float, float]]) -> list[OCRLine]:
    return [
        OCRLine(
            text=f"Sample line {idx}",
            confidence=0.98,
            box=OCRBox(0.12, yn0, 0.85, yn1),
        )
        for idx, (yn0, yn1) in enumerate(y_norm_bands)
    ]


def test_vertical_ink_completeness_guard_and_figure_exemption() -> None:
    bands = [(0.10 + i * 0.04, 0.125 + i * 0.04) for i in range(18)]
    img = _draw_text_bars_image(bands)

    # 1. Complete recognition -> ok.
    full_lines = _lines_for_bands(bands)
    chk_ok = check_vision_vertical_ink_completeness(full_lines, img)
    assert chk_ok["incomplete"] is False
    assert chk_ok["reason"] == "ok"

    # 2. Bottom >20% missing -> edge_gap + incomplete_vision_coverage in analysis.
    edge_lines = _lines_for_bands(bands[:10])
    chk_edge = check_vision_vertical_ink_completeness(edge_lines, img)
    assert chk_edge["incomplete"] is True
    assert chk_edge["reason"] == "edge_gap"
    pa_edge = analyze_page_from_lines(edge_lines, img, 600, 800)
    assert "incomplete_vision_coverage" in pa_edge.escalation_reasons
    assert pa_edge.needs_vlm is True

    # 3. Top and bottom intact, interior strip dropped -> interior_strip_drop.
    interior_lines = _lines_for_bands(bands[:5] + bands[10:])
    chk_int = check_vision_vertical_ink_completeness(interior_lines, img)
    assert chk_int["incomplete"] is True
    assert chk_int["reason"] == "interior_strip_drop"
    pa_int = analyze_page_from_lines(interior_lines, img, 600, 800)
    assert "incomplete_vision_coverage" in pa_int.escalation_reasons

    # 4. Solid dark illustration (>55% row ink) inside an interior gap MUST NOT false-flag.
    top_bot = [(0.10, 0.125), (0.14, 0.165), (0.78, 0.805), (0.82, 0.845)]
    fig_img = _draw_text_bars_image(top_bot)
    draw_fig = ImageDraw.Draw(fig_img)
    draw_fig.rectangle([60, 260, 540, 520], fill=(10, 10, 10))  # 80% dark width (>0.55)
    chk_fig = check_vision_vertical_ink_completeness(_lines_for_bands(top_bot), fig_img)
    assert chk_fig["incomplete"] is False


def test_apple_vision_bands3_auto_retries_bands2_on_strip_drop() -> None:
    bands = [(0.10 + i * 0.04, 0.125 + i * 0.04) for i in range(18)]
    img = _draw_text_bars_image(bands)

    class _StripDropEngine:
        revision = 3

        def __init__(self) -> None:
            self.strip_heights: list[int] = []
            self.last_vectors = None

        def __call__(self, _buf: bytes, _w: int, h: int) -> list[tuple[str, float, list[float]]]:
            self.strip_heights.append(h)
            idx = len(self.strip_heights)
            # First 3 calls come from bands=3: drop middle strip (#2). Next 2 calls come from bands=2: return all text.
            if idx == 2:
                return []
            if idx <= 3:
                return [(f"band3 strip {idx} text", 0.99, [0.12, 0.25, 0.5, 0.35])]
            return [
                (f"band2 line {j}", 0.99, [0.12, 0.10 + j * 0.12, 0.5, 0.08])
                for j in range(6)
            ]

    mock_engine = _StripDropEngine()
    ocr = AppleVisionOCR(bands=3, auto_orient=False, engine=mock_engine)
    res = ocr.recognize_image(img, output_format="raw")

    assert res.backend_used == "apple-vision:accurate:b2"
    assert res.metadata["bands"] == 2
    assert res.metadata["vision_completeness_retry"]["adopted"] is True
    assert res.metadata["vision_completeness_retry"]["reason"] == "interior_strip_drop"
    assert len(mock_engine.strip_heights) == 5

    # Speed check on 300-DPI-equivalent image (strict < 1.5 ms via C-level downsampled projection)
    big = Image.fromarray(np.full((3300, 2550, 3), 255, dtype=np.uint8), mode="RGB")
    big.paste((20, 20, 20), (300, 300, 900, 360))
    _ = check_vision_vertical_ink_completeness(_lines_for_bands([(0.09, 0.11)]), big)  # warmup numpy paths
    res_big = check_vision_vertical_ink_completeness(_lines_for_bands([(0.09, 0.11)]), big)
    assert res_big["ms"] < 1.5
