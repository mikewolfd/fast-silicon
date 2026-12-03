"""Pure CPU unit tests for Docling V2 steals: OCR-18 escalation, OCR-19 fine-route upscale, OCR-20 white RGBA."""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pytest

from fast_ocr.apple_vision import analyze_page_from_lines
from fast_ocr.pipeline import AutoOCRPipeline
from fast_ocr.region_router import (
    compute_adaptive_min_pixels,
    compute_adaptive_max_pixels,
    compute_adaptive_upscale_dpi,
    estimate_visual_tokens,
)
from fast_ocr.types import OCRBox, OCRLine, OCRResult, OCRTimings, PageAnalysis
from fast_shared.vision_preprocess import ensure_rgb_white_background, load_image


def _line(text: str, *, y0: float, x0: float = 0.08, x1: float = 0.85, h: float = 0.02, conf: float = 0.99) -> OCRLine:
    return OCRLine(text=text, box=OCRBox(x0=x0, y0=y0, x1=x1, y1=min(0.99, y0 + h)), confidence=conf)


# ---------------------------------------------------------------------------
# OCR-20: White-background RGBA & transparency compositing
# ---------------------------------------------------------------------------


def test_ocr20_white_background_rgba_la_palette_and_numpy(tmp_path) -> None:
    # 1. RGBA with black text (0, 0, 0, 255) on fully transparent (0, 0, 0, 0) background
    rgba = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([10, 8, 54, 24], fill=(0, 0, 0, 255))
    rgb = ensure_rgb_white_background(rgba)
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((32, 16)) == (0, 0, 0)

    # 2. LA (grayscale + alpha) on disk via load_image
    la_path = tmp_path / "la.png"
    la = Image.new("LA", (40, 40), (0, 0))
    ImageDraw.Draw(la).rectangle([10, 10, 30, 30], fill=(10, 255))
    la.save(la_path)
    loaded_la = load_image(la_path)
    assert loaded_la.mode == "RGB"
    assert loaded_la.getpixel((0, 0)) == (255, 255, 255)
    assert loaded_la.getpixel((20, 20)) == (10, 10, 10)

    # 3. Palette transparency ("P" mode with transparency info)
    pal_path = tmp_path / "pal.png"
    pal_src = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    ImageDraw.Draw(pal_src).rectangle([10, 10, 30, 30], fill=(20, 30, 40, 255))
    pal_src.convert("P", palette=Image.Palette.ADAPTIVE).save(pal_path, transparency=0)
    with Image.open(pal_path) as pal_im:
        pal_rgb = ensure_rgb_white_background(pal_im)
        assert pal_rgb.mode == "RGB"
        assert pal_rgb.getpixel((0, 0)) == (255, 255, 255)
        assert pal_rgb.getpixel((20, 20)) == (20, 30, 40)

    # 4. 4-channel RGBA NumPy array passed to load_image composites over white (never raw slice to black)
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[8:24, 8:24, 3] = 255
    np_rgb = load_image(arr)
    assert np_rgb.getpixel((0, 0)) == (255, 255, 255)
    assert np_rgb.getpixel((16, 16)) == (0, 0, 0)

    # 5. Opaque RGB takes zero-copy fast path
    opaque = Image.new("RGB", (16, 16), (250, 250, 250))
    assert ensure_rgb_white_background(opaque) is opaque


# ---------------------------------------------------------------------------
# OCR-18: Catastrophic low-conf line & multi-line algebraic math escalation
# ---------------------------------------------------------------------------


def test_ocr18_escalates_catastrophic_low_conf_body_line_and_algebraic_equations() -> None:
    # A. Public-law style page: 21 clean lines + 1 severe gibberish line (conf=0.30, ratio=1/22 < 0.20)
    plaw_lines = [_line(f"PUBLIC LAW 118-119 line {i} statutory text.", y0=0.05 + i * 0.035, conf=1.0) for i in range(21)]
    plaw_lines.append(_line("Be kao no ais eregia to ae il troper trcrorl", y0=0.80, conf=0.30))
    pa_plaw = analyze_page_from_lines(plaw_lines, None, 1275, 1651)
    assert pa_plaw.needs_vlm is True
    assert "low_vision_confidence" in pa_plaw.escalation_reasons

    # Short punctuation/artifact low-conf token (<16 non-ws chars) should NOT false-trigger catastrophic rule
    short_noise = [_line(f"Clean court paragraph line {i} with sufficient length.", y0=0.05 + i * 0.04, conf=1.0) for i in range(18)]
    short_noise.append(_line("<pageID>", y0=0.85, conf=0.35))
    pa_noise = analyze_page_from_lines(short_noise, None, 1275, 1651)
    assert "low_vision_confidence" not in pa_noise.escalation_reasons

    # B. Linear algebra slide: >=3 algebraic equation bands with simple "=" equations (conf=1.0)
    slide_lines = [
        _line("SUMMARY OF CHAPTER 7", y0=0.05, h=0.04),
        _line("The transpose AT of a matrix A = [a;k] is AT = [a;k]; rows", y0=0.22, h=0.04),
        _line("become columns and conversely (Sec. 7.2).", y0=0.28, h=0.04),
        _line("If it is and A = AT, then A is called symmetric; if", y0=0.34, h=0.04),
        _line("A =-AT, it is called skew-symmetric.", y0=0.40, h=0.04),
        _line("For a product, (AB)T = BTAT (Sec. 7.2).", y0=0.46, h=0.04),
        _line("Ax=b", y0=0.58, h=0.04),
    ]
    pa_slide = analyze_page_from_lines(slide_lines, None, 2000, 1500)
    assert pa_slide.needs_vlm is True
    assert "formula_or_math" in pa_slide.escalation_reasons

    # C. Negative controls: clean court opinion / statute / key-value prose stays on Vision
    court_lines = [
        _line("SUPREME COURT OF THE UNITED STATES", y0=0.08),
        _line("Case No. 2:11-cr-07-JMS-CMM-01", y0=0.14),
        _line("Document 74 Filed 05/20/21 Page 1 of 11", y0=0.20),
        _line("Upon consideration of the motion for relief under 18 U.S.C. 3582,", y0=0.30),
        _line("the Court grants the request for the reasons stated below.", y0=0.36),
        _line("See United States v. Pope, 12 F.4th 100 (7th Cir. 2021).", y0=0.42),
    ]
    pa_court = analyze_page_from_lines(court_lines, None, 1275, 1651)
    assert pa_court.needs_vlm is False
    assert pa_court.escalation_reasons == ()


# ---------------------------------------------------------------------------
# OCR-19: Adaptive upward resolution (fine-route) for tiny-print dense pages
# ---------------------------------------------------------------------------


def _mk_pa(w: int, h: int, *, line_count: int, med_lh_px: float, rot: int = 0, reasons: tuple[str, ...] = ("two_column_layout",)) -> PageAnalysis:
    return PageAnalysis(
        width=w,
        height=h,
        line_count=line_count,
        char_count=line_count * 40,
        digit_ratio=0.05,
        currency_hits=0,
        mean_confidence=0.98,
        low_conf_line_ratio=0.0,
        median_line_height=med_lh_px / float(h),
        inferred_rotation_cw=rot,
        ink_crop_box_px=None,
        ink_area_ratio=1.0,
        estimated_columns=2,
        table_score=0.5,
        needs_vlm=bool(reasons),
        escalation_reasons=reasons,
    )


def test_ocr19_adaptive_upscale_dpi_and_min_pixels_math_and_guards() -> None:
    # Small tiny-text page (649x407 -> ~10.8px lines at 150 DPI, 112 lines) scales up cleanly <= 360 DPI & <= 3.15M px
    tiny_pdf_pa = _mk_pa(649, 407, line_count=112, med_lh_px=10.8)
    up_dpi = compute_adaptive_upscale_dpi(tiny_pdf_pa, (649, 407), base_dpi=150)
    assert up_dpi is not None and 300 <= up_dpi <= 360

    up_min = compute_adaptive_min_pixels(tiny_pdf_pa, (649, 407))
    assert up_min is not None and up_min >= 1_200_000
    assert estimate_visual_tokens((649, 407), max_pixels=3_145_728) < 400
    assert 1_100 <= estimate_visual_tokens((649, 407), min_pixels=up_min, max_pixels=3_145_728) <= 3_150

    # Normal portrait page (24px lines, 35 lines) gets zero upscale overhead (None)
    normal_pa = _mk_pa(1275, 1651, line_count=35, med_lh_px=24.0)
    assert compute_adaptive_upscale_dpi(normal_pa, (1275, 1651), base_dpi=150) is None
    assert compute_adaptive_min_pixels(normal_pa, (1275, 1651)) is None

    # Sideways 90deg page is guarded off (None)
    rot_pa = _mk_pa(800, 1200, line_count=80, med_lh_px=12.0, rot=90)
    assert compute_adaptive_upscale_dpi(rot_pa, (800, 1200), base_dpi=150) is None
    assert compute_adaptive_min_pixels(rot_pa, (800, 1200)) is None

    # Already >= 3.15M px is guarded off (None)
    huge_pa = _mk_pa(2000, 1700, line_count=120, med_lh_px=14.0)
    assert compute_adaptive_upscale_dpi(huge_pa, (2000, 1700), base_dpi=150) is None

    # Mock SimpleNamespace without full fields must not crash
    assert compute_adaptive_upscale_dpi(SimpleNamespace(needs_vlm=True), (800, 1000), base_dpi=150) is None  # type: ignore[arg-type]
    assert compute_adaptive_min_pixels(SimpleNamespace(needs_vlm=True), (800, 1000)) is None  # type: ignore[arg-type]


def test_ocr19_pipeline_rerenders_only_tiny_escalated_pdf_page(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    tiny_pdf = tmp_path / "tiny_and_normal.pdf"
    tiny_pdf.write_bytes(b"%PDF-1.4 dummy\n")

    render_calls: list[tuple[int, list[int]]] = []

    def _fake_render(_path: Any, *, dpi: int, page_indices: Any = None, **_kw: Any):
        idxs = [0, 1] if page_indices is None else [int(i) for i in page_indices]
        render_calls.append((int(dpi), idxs))
        imgs = [
            Image.new("RGB", (649, 407) if i == 0 and dpi == 150 else ((1300, 814) if i == 0 else (1275, 1651)), "white")
            for i in idxs
        ]
        return imgs, idxs, 1.0

    class _FakeVision:
        def recognize_image(self, src: Image.Image, *, page_index: int = 0, output_format: str = "markdown") -> OCRResult:
            w, h = src.size
            if page_index == 0:
                pa = _mk_pa(w, h, line_count=112, med_lh_px=(10.8 if w < 900 else 24.0))
            else:
                pa = _mk_pa(w, h, line_count=30, med_lh_px=24.0, reasons=())
            return OCRResult(text=f"vision p{page_index}", raw_text="", backend_used="apple-vision", page_index=page_index, analysis=pa)

    ovis_seen: list[tuple[int, tuple[int, int]]] = []

    class _FakeOvis:
        def ocr_images(self, sources: list[Image.Image], **kw: Any) -> list[OCRResult]:
            idxs = list(kw.get("page_indices") or range(len(sources)))
            out: list[OCRResult] = []
            for s, idx in zip(sources, idxs):
                ovis_seen.append((int(idx), s.size))
                out.append(
                    OCRResult(
                        text=f"vlm p{idx}",
                        raw_text=f"vlm p{idx}",
                        backend_used="ovis:stub",
                        page_index=int(idx),
                        timings=OCRTimings(total_ms=10.0),
                    )
                )
            return out

    pipe = AutoOCRPipeline(backend="auto", vision_ocr=_FakeVision(), ovis_engine=_FakeOvis(), adaptive_resolution=True)
    monkeypatch.setattr(pipe, "_render_pdf_subset", _fake_render)

    outs = pipe._run_raster_pdf_pages(
        tiny_pdf,
        dpi=150,
        triage_dpi=None,
        page_indices=[0, 1],
        output_format="markdown",
        table_mode="gfm",
        batch_size=8,
    )
    assert len(outs) == 2
    assert render_calls == [(150, [0, 1]), (333, [0])]
    assert ovis_seen == [(0, (1300, 814))]
    assert outs[0].metadata.get("adaptive_upscale_dpi") == 333
    assert outs[1].backend_used == "apple-vision"
