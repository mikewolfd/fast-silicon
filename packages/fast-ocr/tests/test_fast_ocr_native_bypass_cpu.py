"""CPU regression tests for Tier-0 native PDF bypass scan-coverage gating (OCR-14)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pytest

from fast_ocr.pipeline import AutoOCRPipeline, FastOCR
from fast_ocr.preprocess import (
    _inspect_pdf_page_images,
    _rect_union_area_normalized,
    extract_native_pdf_text,
)
from fast_ocr.types import OCRResult, PageAnalysis


def _make_text_ops(lines: Sequence[str], *, invisible: bool = False) -> str:
    ops = ["BT"]
    if invisible:
        ops.append("3 Tr")
    ops.extend(["/F1 10 Tf", "50 740 Td"])
    for idx, line in enumerate(lines):
        escaped = str(line).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            ops.append("0 -14 Td")
        ops.append(f"({escaped}) Tj")
    ops.append("ET")
    return "\n".join(ops)


def _write_synthetic_pdf(
    path: Path,
    page_specs: Sequence[dict[str, Any]],
) -> None:
    """Write a valid multi-page PDF supporting arbitrary content streams, forms, MediaBox, and Rotate."""
    img_payload = b"\x80\x80\x80"
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve 1 (Catalog) and 2 (Pages)
    add_obj(b"")
    add_obj(b"")
    font_num = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    img_num = add_obj(
        f"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(img_payload)} >>\nstream\n".encode(
            "latin1"
        )
        + img_payload
        + b"\nendstream"
    )

    page_nums: list[int] = []
    for spec in page_specs:
        mediabox = spec.get("mediabox", (0.0, 0.0, 612.0, 792.0))
        rotate = int(spec.get("rotate", 0))
        content_ops = str(spec.get("ops", ""))
        forms: dict[str, dict[str, Any]] = dict(spec.get("forms", {}))

        # Build any Form XObjects in dependency order so outer forms can reference inner forms.
        form_refs: dict[str, int] = {}
        for form_name, form_spec in forms.items():
            form_bbox = form_spec.get("bbox", (0.0, 0.0, 612.0, 792.0))
            form_ops = str(form_spec.get("ops", "")).encode("latin1")
            xobj_entries = [f"/Im1 {img_num} 0 R"]
            for dep_name in form_spec.get("child_forms", ()):
                xobj_entries.append(f"/{dep_name} {form_refs[dep_name]} 0 R")
            form_body = (
                f"<< /Type /XObject /Subtype /Form /BBox [{form_bbox[0]:g} {form_bbox[1]:g} {form_bbox[2]:g} {form_bbox[3]:g}] "
                f"/Resources << /XObject << {' '.join(xobj_entries)} >> >> /Length {len(form_ops)} >>\nstream\n".encode(
                    "latin1"
                )
                + form_ops
                + b"\nendstream"
            )
            form_refs[form_name] = add_obj(form_body)

        stream_bytes = content_ops.encode("latin1")
        content_num = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin1") + stream_bytes + b"\nendstream"
        )
        xobj_parts = [f"/Im1 {img_num} 0 R"] + [f"/{fname} {fnum} 0 R" for fname, fnum in form_refs.items()]
        rot_part = f" /Rotate {rotate}" if rotate else ""
        page_body = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [{mediabox[0]:g} {mediabox[1]:g} {mediabox[2]:g} {mediabox[3]:g}]"
            f"{rot_part} /Resources << /Font << /F1 {font_num} 0 R >> /XObject << {' '.join(xobj_parts)} >> >> "
            f"/Contents {content_num} 0 R >>"
        ).encode("latin1")
        page_nums.append(add_obj(page_body))

    kids = " ".join(f"{num} 0 R" for num in page_nums)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>".encode("latin1")

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("latin1"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1")
    )
    path.write_bytes(bytes(buf))


def _make_prose_lines(count: int = 24, prefix: str = "Quarterly financial summary paragraph") -> list[str]:
    return [
        f"{prefix} line {idx:02d} containing verified body prose for routing coverage validation."
        for idx in range(count)
    ]


class _FakeVisionRouter:
    def __init__(self, *, needs_vlm: bool = False) -> None:
        self.needs_vlm = needs_vlm
        self.called_pages: list[int] = []

    def recognize_image(
        self,
        _img: object,
        *,
        page_index: int = 0,
        output_format: str = "markdown",
    ) -> OCRResult:
        self.called_pages.append(int(page_index))
        pa = PageAnalysis(
            width=612,
            height=792,
            line_count=12,
            char_count=500,
            digit_ratio=0.04,
            currency_hits=0,
            mean_confidence=0.98,
            low_conf_line_ratio=0.0,
            median_line_height=0.02,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.5,
            estimated_columns=1,
            table_score=0.0,
            needs_vlm=self.needs_vlm,
            escalation_reasons=("complex_table",) if self.needs_vlm else (),
        )
        return OCRResult(
            text=f"Visual OCR output page {page_index}",
            raw_text=f"Visual OCR output page {page_index}",
            backend_used="apple-vision",
            page_index=int(page_index),
            output_format=output_format,  # type: ignore[arg-type]
            analysis=pa,
        )


class _SpyOvisEngine:
    def __init__(self) -> None:
        self.seen_page_indices: list[int] = []
        self.seen_native_pdf_texts: list[str | None] = []

    def ocr_images(
        self,
        sources: Sequence[object],
        *,
        page_indices: Sequence[int] | None = None,
        native_pdf_texts: Sequence[str | None] | None = None,
        **_kwargs: Any,
    ) -> list[OCRResult]:
        idxs = list(page_indices) if page_indices is not None else list(range(len(sources)))
        nats = list(native_pdf_texts) if native_pdf_texts is not None else [None] * len(sources)
        self.seen_page_indices.extend(int(i) for i in idxs)
        self.seen_native_pdf_texts.extend(nats)
        return [
            OCRResult(
                text=f"VLM OCR output page {idx}",
                raw_text=f"VLM OCR output page {idx}",
                backend_used="ovis:mock",
                page_index=int(idx),
            )
            for idx in idxs
        ]


def test_full_page_scan_with_hidden_ocr_routes_to_visual_ocr(tmp_path: Path) -> None:
    """(a) Full-page raster scan + ~1,500 chars hidden 3 Tr scanner OCR must bypass Tier-0."""
    pdf_path = tmp_path / "full_page_scan_hidden_ocr.pdf"
    hidden_lines = _make_prose_lines(22, prefix="Hidden scanner OCR line")
    # 580x760 image inside 612x792 page (~90.9% coverage, realistic scanner margins)
    ops = "q 580 0 0 760 16 16 cm /Im1 Do Q\n" + _make_text_ops(hidden_lines, invisible=True)
    _write_synthetic_pdf(pdf_path, [{"ops": ops}])

    pages = extract_native_pdf_text(pdf_path)
    assert len(pages) == 1
    assert pages[0].image_count == 1
    assert (pages[0].native_body_char_count or 0) >= 1400
    assert pages[0].image_area_ratio == pytest.approx((580.0 * 760.0) / (612.0 * 792.0), rel=1e-3)
    assert pages[0].max_image_area_ratio == pytest.approx(pages[0].image_area_ratio, rel=1e-5)

    vision = _FakeVisionRouter(needs_vlm=True)
    ovis = _SpyOvisEngine()
    with FastOCR(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=72)

    assert len(results) == 1
    assert results[0].backend_used == "ovis:mock"
    assert vision.called_pages == [0]
    assert ovis.seen_page_indices == [0]
    # Untrusted hidden scanner OCR must not leak into raster_native_hints for VLM PLD.
    assert ovis.seen_native_pdf_texts == [None]


def test_strip_tiled_full_page_scan_with_hidden_ocr_routes_to_visual_ocr(tmp_path: Path) -> None:
    """(b) Multi-strip archival scan (each strip <70%, union >=70%) + hidden OCR must bypass Tier-0."""
    pdf_path = tmp_path / "strip_tiled_scan_hidden_ocr.pdf"
    hidden_lines = _make_prose_lines(22, prefix="Archival strip scanner OCR")
    # 8 horizontal strips of 580x95 pt: each ~11.4%, union ~90.9%
    strip_ops = "\n".join(f"q 580 0 0 95 16 {16 + i * 95} cm /Im1 Do Q" for i in range(8))
    ops = strip_ops + "\n" + _make_text_ops(hidden_lines, invisible=True)
    _write_synthetic_pdf(pdf_path, [{"ops": ops}])

    pages = extract_native_pdf_text(pdf_path)
    assert len(pages) == 1
    assert pages[0].image_count == 8
    assert (pages[0].native_body_char_count or 0) >= 1400
    assert pages[0].max_image_area_ratio < 0.15
    assert pages[0].image_area_ratio == pytest.approx((580.0 * 760.0) / (612.0 * 792.0), rel=1e-3)

    vision = _FakeVisionRouter(needs_vlm=False)
    ovis = _SpyOvisEngine()
    with FastOCR(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=72)

    assert len(results) == 1
    assert results[0].backend_used.startswith("apple-vision")
    assert vision.called_pages == [0]
    assert ovis.seen_page_indices == []


def test_born_digital_with_inline_images_and_nested_form_logo_stays_native(tmp_path: Path) -> None:
    """(c) Born-digital pages with inline logos, charts, overlapping figures, or scaled Form logos stay Tier-0."""
    pdf_path = tmp_path / "born_digital_inline_images.pdf"
    prose = _make_prose_lines(18, prefix="Born digital report paragraph")
    text_ops = _make_text_ops(prose, invisible=False)

    # Page 0: small header logo (120x120 pt -> ~3.0%) + inline chart (320x220 pt -> ~14.5%), total ~17.5%
    page0_ops = "q 120 0 0 120 50 640 cm /Im1 Do Q\nq 320 0 0 220 140 200 cm /Im1 Do Q\n" + text_ops

    # Page 1: two stacked/overlapping 420x460 images (~39.9% each; naive sum ~79.8% >= 70%, true union ~39.9%)
    page1_ops = (
        "q 420 0 0 460 96 160 cm /Im1 Do Q\n"
        "q 420 0 0 460 96 160 cm /Im1 Do Q\n"
        + text_ops
    )

    # Page 2: two-level nested Form XObject where inner image fills local 612x792 box,
    # outer form rotates 90 deg and scales down to 0.2x (true page coverage ~4.0%).
    page2_forms = {
        "InnerFm": {
            "bbox": (0.0, 0.0, 612.0, 792.0),
            "ops": "q 612 0 0 792 0 0 cm /Im1 Do Q",
        },
        "OuterFm": {
            "bbox": (0.0, 0.0, 792.0, 612.0),
            "child_forms": ("InnerFm",),
            "ops": "q 0 1 -1 0 792 0 cm /InnerFm Do Q",
        },
    }
    page2_ops = "q 0.2 0 0 0.2 40 620 cm /OuterFm Do Q\n" + text_ops

    _write_synthetic_pdf(
        pdf_path,
        [
            {"ops": page0_ops},
            {"ops": page1_ops},
            {"ops": page2_ops, "forms": page2_forms},
        ],
    )

    pages = extract_native_pdf_text(pdf_path)
    assert len(pages) == 3
    assert pages[0].image_count == 2
    assert pages[0].image_area_ratio == pytest.approx((120.0 * 120.0 + 320.0 * 220.0) / (612.0 * 792.0), rel=1e-3)
    assert pages[1].image_count == 2
    assert pages[1].image_area_ratio == pytest.approx((420.0 * 460.0) / (612.0 * 792.0), rel=1e-3)
    assert pages[1].image_area_ratio < 0.45
    assert pages[2].image_count == 1
    assert pages[2].image_area_ratio == pytest.approx(0.04, rel=1e-2)
    assert pages[2].max_image_area_ratio == pytest.approx(0.04, rel=1e-2)

    vision = _FakeVisionRouter(needs_vlm=False)
    ovis = _SpyOvisEngine()
    with FastOCR(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=72)

    assert [r.page_index for r in results] == [0, 1, 2]
    assert all(r.backend_used == "native" for r in results)
    assert vision.called_pages == []
    assert ovis.seen_page_indices == []


def test_use_native_text_false_forces_visual_ocr_on_clean_born_digital_pdf(tmp_path: Path) -> None:
    """(d) use_native_text=False disables Tier-0 bypass even for clean born-digital zero-image PDFs."""
    pdf_path = tmp_path / "clean_born_digital.pdf"
    prose = _make_prose_lines(20, prefix="Clean born digital paragraph")
    _write_synthetic_pdf(pdf_path, [{"ops": _make_text_ops(prose, invisible=False)}])

    vision = _FakeVisionRouter(needs_vlm=False)
    ovis = _SpyOvisEngine()
    with AutoOCRPipeline(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        default_res = pipe.ocr_pdf(pdf_path, dpi=72)
        forced_res = pipe.ocr_pdf(pdf_path, dpi=72, use_native_text=False)

    assert len(default_res) == 1
    assert default_res[0].backend_used == "native"
    assert len(forced_res) == 1
    assert forced_res[0].backend_used.startswith("apple-vision")
    assert vision.called_pages == [0]
    assert ovis.seen_page_indices == []


def test_rotated_offset_and_full_bleed_scan_coverage_edge_cases(tmp_path: Path) -> None:
    """Rotated pages, offset MediaBox origins, and full-bleed images measure clamped coverage accurately."""
    pdf_path = tmp_path / "scan_geometry_edges.pdf"
    hidden_ops = _make_text_ops(_make_prose_lines(20, prefix="Hidden geometry OCR"), invisible=True)

    _write_synthetic_pdf(
        pdf_path,
        [
            # Page 0: /Rotate 90 with portrait full-page scan
            {"ops": "q 580 0 0 760 16 16 cm /Im1 Do Q\n" + hidden_ops, "rotate": 90},
            # Page 1: offset MediaBox [100 100 712 892] with full-page scan
            {
                "ops": "q 580 0 0 760 116 116 cm /Im1 Do Q\n" + hidden_ops,
                "mediabox": (100.0, 100.0, 712.0, 892.0),
            },
            # Page 2: full-bleed scan exceeding MediaBox bounds on all 4 sides
            {"ops": "q 660 0 0 840 -24 -24 cm /Im1 Do Q\n" + hidden_ops},
        ],
    )

    pages = extract_native_pdf_text(pdf_path)
    assert len(pages) == 3
    expected_margin_cov = (580.0 * 760.0) / (612.0 * 792.0)
    assert pages[0].image_area_ratio == pytest.approx(expected_margin_cov, rel=1e-3)
    assert pages[1].image_area_ratio == pytest.approx(expected_margin_cov, rel=1e-3)
    assert pages[2].image_area_ratio == pytest.approx(1.0, abs=1e-6)
    assert pages[2].max_image_area_ratio == pytest.approx(1.0, abs=1e-6)

    vision = _FakeVisionRouter(needs_vlm=False)
    ovis = _SpyOvisEngine()
    with FastOCR(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=72)

    assert [r.page_index for r in results] == [0, 1, 2]
    assert all(r.backend_used.startswith("apple-vision") for r in results)
    assert vision.called_pages == [0, 1, 2]


def test_rect_union_and_inspect_fallback_helpers() -> None:
    """Verify exact union area, >512-rect grid fallback, and graceful degradation on broken page objects."""
    assert _rect_union_area_normalized(()) == 0.0
    assert _rect_union_area_normalized(((0.1, 0.1, 0.6, 0.6),)) == pytest.approx(0.25)
    # Two overlapping squares: 0.25 + 0.25 - 0.04 = 0.46
    assert _rect_union_area_normalized(
        ((0.0, 0.0, 0.5, 0.5), (0.3, 0.3, 0.8, 0.8))
    ) == pytest.approx(0.46)

    # Large mosaic (>512 unique rects) tiling [0, 1] x [0, 0.8] -> ~0.80 via grid fallback
    cols, rows = 24, 24  # 576 rects > 512
    mosaic = [
        (c / cols, 0.8 * r / rows, (c + 1) / cols, 0.8 * (r + 1) / rows)
        for r in range(rows)
        for c in range(cols)
    ]
    assert _rect_union_area_normalized(mosaic) == pytest.approx(0.80, abs=0.02)

    # Unsupported / raising page object must not raise
    class _BrokenPage:
        def get_objects(self, **_kwargs: Any) -> Any:
            raise RuntimeError("unsupported pdfium build")

    assert _inspect_pdf_page_images(_BrokenPage(), 612.0, 792.0) == (0, 0.0, 0.0)


def test_pdfium_soft_hyphen_0x02_normalization_and_corrupt_rejection(tmp_path: Path) -> None:
    """Word-internal 0x02 soft hyphens clean cleanly for Tier-0, while corrupt control bursts stay rejected."""
    from fast_ocr.preprocess import check_text_hygiene, count_control_garble_chars, render_pdf_pages, strip_invisible

    soft = "constitu\x02tional docu\x02\nment wrap"
    cleaned = strip_invisible(soft)
    assert cleaned == "constitutional docu\nment wrap"
    assert count_control_garble_chars(cleaned) == 0

    # Corrupt bursts, standalone STX, and other C0/C1/FFFD control chars must NOT be masked.
    for bad in ("bad\x02\x02burst", "lone \x02 stx", "\x02leading", "nul\x00byte", "rep\ufffd"):
        stripped_bad = strip_invisible(bad)
        assert count_control_garble_chars(stripped_bad) >= 1, f"Expected control garble detection on {bad!r}"
    assert check_text_hygiene(strip_invisible("corrupt\x02\x02" * 20), min_alpha_chars=1).is_usable is False

    # Synthetic born-digital PDF with word-internal 0x02 soft hyphens stays on Tier-0 native bypass.
    clean_pdf = tmp_path / "soft_hyphen_born_digital.pdf"
    lines = _make_prose_lines(14, prefix="Constitu\x02tional slip opin\x02ion")
    _write_synthetic_pdf(clean_pdf, [{"ops": _make_text_ops(lines)}])
    pages = extract_native_pdf_text(clean_pdf)
    assert len(pages) == 1
    assert pages[0].native_control_char_count == 0
    assert "\x02" not in pages[0].native_text
    rendered = render_pdf_pages(clean_pdf, dpi=72, page_indices=[0], include_native_text=True)
    assert "\x02" not in rendered[0].native_text
    assert rendered[0].native_control_char_count == 0

    vision = _FakeVisionRouter(needs_vlm=False)
    ovis = _SpyOvisEngine()
    with FastOCR(backend="auto", vision_ocr=vision, ovis_engine=ovis) as pipe:
        res_clean = pipe.ocr_pdf(clean_pdf, dpi=72)
    assert len(res_clean) == 1
    assert res_clean[0].backend_used == "native"
    assert vision.called_pages == []

    # Full-page scan PDF containing 0x02 soft hyphens in hidden 3 Tr OCR must still bypass Tier-0.
    scan_pdf = tmp_path / "soft_hyphen_scan.pdf"
    scan_ops = "q 580 0 0 760 16 16 cm /Im1 Do Q\n" + _make_text_ops(lines, invisible=True)
    _write_synthetic_pdf(scan_pdf, [{"ops": scan_ops}])
    with FastOCR(backend="auto", vision_ocr=_FakeVisionRouter(needs_vlm=True), ovis_engine=ovis) as pipe:
        res_scan = pipe.ocr_pdf(scan_pdf, dpi=72)
    assert len(res_scan) == 1
    assert res_scan[0].backend_used == "ovis:mock"
    assert ovis.seen_native_pdf_texts == [None]
