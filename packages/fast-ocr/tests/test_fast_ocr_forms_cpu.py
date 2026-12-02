"""Pure CPU regression tests for PDF AcroForm and signature widget rendering in `fast-ocr`."""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pypdfium2 as pdfium
import pytest

from fast_ocr.preprocess import render_pdf_pages


def _build_pdf(objects: list[bytes]) -> bytes:
    """Assemble a minimal valid PDF 1.4 byte stream with exact xref offsets."""
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _make_signature_widget_pdf(
    *,
    page_size: tuple[int, int] = (612, 792),
    widget_rect: tuple[int, int, int, int] = (100, 500, 300, 560),
) -> bytes:
    """Build a 1-page PDF with a digital signature widget (`/FT /Sig`) and `/AP /N` stream."""
    w, h = page_size
    x0, y0, x1, y1 = widget_rect
    bw, bh = x1 - x0, y1 - y0
    ap_stream = f"0 0 0 rg 10 10 {bw - 20} {bh - 20} re f".encode("ascii")
    return _build_pdf(
        [
            # 1: Catalog with AcroForm
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>",
            # 2: Pages
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            # 3: Page (no /Contents; ink comes solely from widget appearance)
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
                f"/Resources << /Font << /F1 4 0 R >> >> /Annots [5 0 R] >>"
            ).encode("ascii"),
            # 4: Font
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            # 5: Signature widget annotation with normal appearance stream
            (
                f"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Signature1) "
                f"/Rect [{x0} {y0} {x1} {y1}] /F 4 /P 3 0 R /AP << /N 7 0 R >> >>"
            ).encode("ascii"),
            # 6: AcroForm dictionary with SigFlags and NeedAppearances
            (
                b"<< /Fields [5 0 R] /SigFlags 3 /NeedAppearances true "
                b"/DR << /Font << /F1 4 0 R >> >> /DA (/F1 12 Tf 0 g) >>"
            ),
            # 7: Normal appearance Form XObject
            (
                f"<< /Type /XObject /Subtype /Form /BBox [0 0 {bw} {bh}] "
                f"/Length {len(ap_stream)} >>\nstream\n".encode("ascii")
                + ap_stream
                + b"\nendstream"
            ),
        ]
    )


def _make_acroform_text_field_pdf(
    *,
    value: str = "APPROVED 2026",
    page_size: tuple[int, int] = (612, 792),
    widget_rect: tuple[int, int, int, int] = (100, 500, 350, 560),
) -> bytes:
    """Build a 1-page PDF with an AcroForm text field relying on `/NeedAppearances true`."""
    w, h = page_size
    x0, y0, x1, y1 = widget_rect
    return _build_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
                f"/Resources << /Font << /F1 4 0 R >> >> /Annots [5 0 R] >>"
            ).encode("ascii"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            (
                f"<< /Type /Annot /Subtype /Widget /FT /Tx /T (StatusField) "
                f"/V ({value}) /DA (/F1 18 Tf 0 g) "
                f"/Rect [{x0} {y0} {x1} {y1}] /F 4 /P 3 0 R >>"
            ).encode("ascii"),
            (
                b"<< /Fields [5 0 R] /NeedAppearances true "
                b"/DR << /Font << /F1 4 0 R >> >> /DA (/F1 18 Tf 0 g) >>"
            ),
        ]
    )


def _make_plain_pdf(
    *,
    page_size: tuple[int, int] = (612, 792),
    rect: tuple[int, int, int, int] = (100, 500, 300, 560),
) -> bytes:
    """Build a 1-page non-form PDF with a filled rectangle in page contents."""
    w, h = page_size
    x0, y0, x1, y1 = rect
    stream = f"0 0 0 rg {x0} {y0} {x1 - x0} {y1 - y0} re f".encode("ascii")
    return _build_pdf(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
                f"/Contents 4 0 R >>"
            ).encode("ascii"),
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream",
        ]
    )


def _pdf_rect_to_px_box(
    rect: tuple[int, int, int, int],
    page_size: tuple[int, int],
    img_shape: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """Convert PDF bottom-left coordinates `(x0, y0, x1, y1)` to image top-left pixel bounds."""
    w_pt, h_pt = page_size
    img_h, img_w, _ = img_shape
    scale_x = img_w / float(w_pt)
    scale_y = img_h / float(h_pt)
    x0, y0, x1, y1 = rect
    px0 = max(0, int(x0 * scale_x))
    px1 = min(img_w, int(np.ceil(x1 * scale_x)))
    py0 = max(0, int((h_pt - y1) * scale_y))
    py1 = min(img_h, int(np.ceil((h_pt - y0) * scale_y)))
    return px0, py0, px1, py1


def test_render_pdf_pages_renders_signature_widget_appearance(tmp_path: Path) -> None:
    """Signature widgets with `/AP /N` must render dark ink inside the widget box."""
    page_size = (612, 792)
    widget_rect = (100, 500, 300, 560)
    pdf_path = tmp_path / "signature_widget.pdf"
    pdf_path.write_bytes(_make_signature_widget_pdf(page_size=page_size, widget_rect=widget_rect))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pages = render_pdf_pages(pdf_path, dpi=150, include_native_text=False)

    assert len(pages) == 1
    assert pages[0].image is not None
    assert not any(issubclass(w.category, DeprecationWarning) for w in caught)

    arr = np.asarray(pages[0].image)
    dark_mask = arr.min(axis=2) < 128
    px0, py0, px1, py1 = _pdf_rect_to_px_box(widget_rect, page_size, arr.shape)

    inside_dark = int(dark_mask[py0:py1, px0:px1].sum())
    total_dark = int(dark_mask.sum())
    assert inside_dark > 5_000, f"Expected dark ink pixels inside signature box, got {inside_dark}"
    assert inside_dark == total_dark, "Ink should appear only inside the signature widget box"


def test_render_pdf_pages_renders_acroform_text_field_need_appearances(tmp_path: Path) -> None:
    """AcroForm text fields with `/NeedAppearances true` (no `/AP`) must render visible ink."""
    page_size = (612, 792)
    widget_rect = (100, 500, 350, 560)
    pdf_path = tmp_path / "acroform_text.pdf"
    pdf_path.write_bytes(
        _make_acroform_text_field_pdf(
            value="APPROVED 2026",
            page_size=page_size,
            widget_rect=widget_rect,
        )
    )

    pages = render_pdf_pages(pdf_path, dpi=150, include_native_text=True)

    assert len(pages) == 1
    assert pages[0].image is not None

    arr = np.asarray(pages[0].image)
    dark_mask = arr.min(axis=2) < 200
    px0, py0, px1, py1 = _pdf_rect_to_px_box(widget_rect, page_size, arr.shape)

    inside_dark = int(dark_mask[py0:py1, px0:px1].sum())
    assert inside_dark > 500, f"Expected dark ink pixels inside text field box, got {inside_dark}"


def test_render_pdf_pages_plain_pdf_without_forms_renders_cleanly(tmp_path: Path) -> None:
    """Non-form PDFs continue to render normally with `init_forms()` as a fast no-op."""
    page_size = (612, 792)
    rect = (100, 500, 300, 560)
    pdf_path = tmp_path / "plain.pdf"
    pdf_path.write_bytes(_make_plain_pdf(page_size=page_size, rect=rect))

    pages = render_pdf_pages(pdf_path, dpi=150, include_native_text=False)

    assert len(pages) == 1
    assert pages[0].image is not None

    arr = np.asarray(pages[0].image)
    dark_mask = arr.min(axis=2) < 128
    px0, py0, px1, py1 = _pdf_rect_to_px_box(rect, page_size, arr.shape)
    assert int(dark_mask[py0:py1, px0:px1].sum()) > 5_000


def test_render_pdf_pages_form_lifecycle_and_cleanup_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `init_forms` -> page render/close -> `close_forms` -> `doc.close` order with no handle leak."""
    pdf_path = tmp_path / "lifecycle_sig.pdf"
    pdf_path.write_bytes(_make_signature_widget_pdf())

    events: list[str] = []
    docs_seen: list[pdfium.PdfDocument] = []
    real_pdf_document = pdfium.PdfDocument

    class TrackingPage:
        def __init__(self, inner: pdfium.PdfPage) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def render(self, *args, **kwargs):
            events.append(f"page.render(may_draw_forms={kwargs.get('may_draw_forms', True)})")
            return self._inner.render(*args, **kwargs)

        def close(self):
            events.append("page.close")
            return self._inner.close()

    class TrackingDocument:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = real_pdf_document(*args, **kwargs)
            docs_seen.append(self._inner)

        def __len__(self) -> int:
            events.append("doc.__len__")
            return len(self._inner)

        def __getitem__(self, idx: int) -> TrackingPage:
            events.append(f"doc[{idx}]")
            return TrackingPage(self._inner[idx])

        @property
        def formenv(self):
            return self._inner.formenv

        def init_forms(self, *args, **kwargs):
            res = self._inner.init_forms(*args, **kwargs)
            events.append(f"doc.init_forms({res})")
            return res

        def close_forms(self, *args, **kwargs):
            res = self._inner.close_forms(*args, **kwargs)
            events.append(f"doc.close_forms({res})")
            return res

        def close(self, *args, **kwargs):
            events.append("doc.close")
            return self._inner.close(*args, **kwargs)

    monkeypatch.setattr(pdfium, "PdfDocument", TrackingDocument)

    pages = render_pdf_pages(pdf_path, dpi=150, include_native_text=False)
    assert len(pages) == 1
    assert len(docs_seen) == 1
    assert docs_seen[0].formenv is None
    assert docs_seen[0].raw is None

    assert events == [
        "doc.init_forms(True)",
        "doc.__len__",
        "doc[0]",
        "page.render(may_draw_forms=True)",
        "page.close",
        "doc.close_forms(True)",
        "doc.close",
    ]


def test_render_pdf_pages_closes_forms_and_doc_on_page_index_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-range page errors must still close both `formenv` and `doc` cleanly."""
    pdf_path = tmp_path / "error_sig.pdf"
    pdf_path.write_bytes(_make_signature_widget_pdf())

    events: list[str] = []
    docs_seen: list[pdfium.PdfDocument] = []
    real_pdf_document = pdfium.PdfDocument

    class TrackingDocument:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = real_pdf_document(*args, **kwargs)
            docs_seen.append(self._inner)

        def __len__(self) -> int:
            return len(self._inner)

        def __getitem__(self, idx: int):
            return self._inner[idx]

        @property
        def formenv(self):
            return self._inner.formenv

        def init_forms(self, *args, **kwargs):
            res = self._inner.init_forms(*args, **kwargs)
            events.append(f"doc.init_forms({res})")
            return res

        def close_forms(self, *args, **kwargs):
            res = self._inner.close_forms(*args, **kwargs)
            events.append(f"doc.close_forms({res})")
            return res

        def close(self, *args, **kwargs):
            events.append("doc.close")
            return self._inner.close(*args, **kwargs)

    monkeypatch.setattr(pdfium, "PdfDocument", TrackingDocument)

    with pytest.raises(IndexError, match="out of range"):
        render_pdf_pages(pdf_path, dpi=150, page_indices=[99], include_native_text=False)

    assert len(docs_seen) == 1
    assert docs_seen[0].formenv is None
    assert docs_seen[0].raw is None
    assert events == [
        "doc.init_forms(True)",
        "doc.close_forms(True)",
        "doc.close",
    ]


def test_render_pdf_pages_guards_close_forms_when_formenv_none_or_init_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip `close_forms` when `formenv is None` (non-form PDF or `init_forms` failure) and still close `doc`."""
    plain_path = tmp_path / "plain_guard.pdf"
    plain_path.write_bytes(_make_plain_pdf())
    real_pdf_document = pdfium.PdfDocument

    # Case 1: non-form PDF (`init_forms()` returns False, `formenv` stays None)
    plain_events: list[str] = []

    class PlainTrackingDocument:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = real_pdf_document(*args, **kwargs)

        def __len__(self) -> int:
            return len(self._inner)

        def __getitem__(self, idx: int):
            return self._inner[idx]

        @property
        def formenv(self):
            return self._inner.formenv

        def init_forms(self, *args, **kwargs):
            res = self._inner.init_forms(*args, **kwargs)
            plain_events.append(f"doc.init_forms({res})")
            return res

        def close_forms(self, *args, **kwargs):
            plain_events.append("doc.close_forms")
            return self._inner.close_forms(*args, **kwargs)

        def close(self, *args, **kwargs):
            plain_events.append("doc.close")
            return self._inner.close(*args, **kwargs)

    monkeypatch.setattr(pdfium, "PdfDocument", PlainTrackingDocument)
    pages = render_pdf_pages(plain_path, dpi=150, include_native_text=False)
    assert len(pages) == 1
    assert plain_events == ["doc.init_forms(False)", "doc.close"]

    # Case 2: `init_forms()` raises mid-way before setting `formenv`
    fail_events: list[str] = []
    docs_seen: list[pdfium.PdfDocument] = []

    class FailingInitFormsDocument:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = real_pdf_document(*args, **kwargs)
            docs_seen.append(self._inner)

        @property
        def formenv(self):
            return self._inner.formenv

        def init_forms(self, *args, **kwargs):
            fail_events.append("doc.init_forms(raise)")
            raise RuntimeError("simulated init_forms failure")

        def close_forms(self, *args, **kwargs):
            fail_events.append("doc.close_forms")
            return self._inner.close_forms(*args, **kwargs)

        def close(self, *args, **kwargs):
            fail_events.append("doc.close")
            return self._inner.close(*args, **kwargs)

    monkeypatch.setattr(pdfium, "PdfDocument", FailingInitFormsDocument)
    with pytest.raises(RuntimeError, match="simulated init_forms failure"):
        render_pdf_pages(plain_path, dpi=150, include_native_text=False)

    assert len(docs_seen) == 1
    assert docs_seen[0].raw is None
    assert fail_events == ["doc.init_forms(raise)", "doc.close"]


def _native_text_stream_ops(lines: tuple[str, ...] | list[str]) -> bytes:
    """Encode clean native Helvetica PDF text operators with >= 120 chars when given prose lines."""
    ops = ["BT", "/F1 12 Tf", "50 720 Td"]
    for idx, line in enumerate(lines):
        escaped = str(line).replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            ops.append("0 -16 Td")
        ops.append(f"({escaped}) Tj")
    ops.append("ET")
    return "\n".join(ops).encode("ascii")


def _make_born_digital_multipage_form_pdf(
    page_kinds: list[str],
    *,
    page_size: tuple[int, int] = (612, 792),
) -> bytes:
    """Build a born-digital zero-image PDF with rich native text plus per-page annot kinds.

    Supported `page_kinds`: `"plain"`, `"link"`, `"acroform_tx"`, `"sig"`.
    """
    w, h = page_size
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    add_obj(b"")  # 1: Catalog
    add_obj(b"")  # 2: Pages
    font_num = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_nums: list[int] = []
    form_field_refs: list[int] = []
    has_sig = False
    for page_idx, kind in enumerate(page_kinds):
        prose_lines = [
            f"Application Section {page_idx + 1}: Certified Borrower Statement and Review Notice.",
            "This born-digital form template contains complete printed instructions and borrower declarations.",
            "Please inspect rendered signature boxes and interactive form fields before automated approval.",
        ]
        stream = _native_text_stream_ops(prose_lines)
        content_num = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        # Reserve Page object number now so widgets can point `/P` if needed.
        page_placeholder_idx = len(objects)
        objects.append(b"")
        page_num = page_placeholder_idx + 1
        annot_refs: list[str] = []

        if kind == "link":
            link_num = add_obj(
                b"<< /Type /Annot /Subtype /Link /Rect [50 660 220 680] "
                b"/Border [0 0 0] /A << /S /URI /URI (https://example.org/help) >> >>"
            )
            annot_refs.append(f"{link_num} 0 R")
        elif kind == "acroform_tx":
            tx_num = add_obj(
                f"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Field{page_idx}) "
                f"/V (APPROVED 2026) /DA (/F1 18 Tf 0 g) "
                f"/Rect [100 500 350 560] /F 4 /P {page_num} 0 R >>".encode("ascii")
            )
            annot_refs.append(f"{tx_num} 0 R")
            form_field_refs.append(tx_num)
        elif kind == "sig":
            has_sig = True
            ap_stream = b"0 0 0 rg 10 10 180 40 re f"
            ap_num = add_obj(
                f"<< /Type /XObject /Subtype /Form /BBox [0 0 200 60] "
                f"/Length {len(ap_stream)} >>\nstream\n".encode("ascii")
                + ap_stream
                + b"\nendstream"
            )
            sig_num = add_obj(
                f"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig{page_idx}) "
                f"/Rect [100 420 300 480] /F 4 /P {page_num} 0 R /AP << /N {ap_num} 0 R >> >>".encode("ascii")
            )
            annot_refs.append(f"{sig_num} 0 R")
            form_field_refs.append(sig_num)
        elif kind != "plain":
            raise ValueError(f"Unsupported page_kind={kind!r}")

        annots_part = f" /Annots [{' '.join(annot_refs)}]" if annot_refs else ""
        objects[page_placeholder_idx] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> "
            f"/Contents {content_num} 0 R{annots_part} >>"
        ).encode("ascii")
        page_nums.append(page_num)

    if form_field_refs:
        fields_str = " ".join(f"{n} 0 R" for n in form_field_refs)
        sig_flags = " /SigFlags 3" if has_sig else ""
        acro_num = add_obj(
            f"<< /Fields [{fields_str}]{sig_flags} /NeedAppearances true "
            f"/DR << /Font << /F1 {font_num} 0 R >> >> /DA (/F1 18 Tf 0 g) >>".encode("ascii")
        )
        objects[0] = f"<< /Type /Catalog /Pages 2 0 R /AcroForm {acro_num} 0 R >>".encode("ascii")
    else:
        objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"

    kids = " ".join(f"{n} 0 R" for n in page_nums)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>".encode("ascii")
    return _build_pdf(objects)


class _FormTestVisionStub:
    """Minimal AppleVisionOCR test double capturing rasterized page images."""

    def __init__(self) -> None:
        from fast_ocr.types import OCRResult, PageAnalysis

        self.called_pages: list[int] = []
        self.captured_images: dict[int, object] = {}
        self._OCRResult = OCRResult
        self._PageAnalysis = PageAnalysis

    def recognize_image(self, _img: object, *, page_index: int = 0, output_format: str = "markdown"):
        self.called_pages.append(int(page_index))
        self.captured_images[int(page_index)] = _img.copy() if hasattr(_img, "copy") else _img
        pa = self._PageAnalysis(
            width=612,
            height=792,
            line_count=4,
            char_count=200,
            digit_ratio=0.05,
            currency_hits=0,
            mean_confidence=0.98,
            low_conf_line_ratio=0.0,
            median_line_height=0.02,
            inferred_rotation_cw=0,
            ink_crop_box_px=None,
            ink_area_ratio=0.5,
            estimated_columns=1,
            table_score=0.0,
            needs_vlm=False,
            escalation_reasons=(),
        )
        return self._OCRResult(
            text=f"Visual form OCR page {page_index}",
            raw_text=f"Visual form OCR page {page_index}",
            backend_used="apple-vision",
            page_index=int(page_index),
            output_format=output_format,  # type: ignore[arg-type]
            analysis=pa,
        )


def test_born_digital_acroform_text_field_disqualifies_native_bypass_cpu(tmp_path: Path) -> None:
    """Born-digital >= 80-char zero-image PDF with an AcroForm `/Tx` widget must skip Tier-0 native bypass."""
    from fast_ocr.pipeline import FastOCR
    from fast_ocr.preprocess import extract_native_pdf_text

    pdf_path = tmp_path / "born_digital_acroform_tx.pdf"
    pdf_path.write_bytes(_make_born_digital_multipage_form_pdf(["acroform_tx"]))

    native_pages = extract_native_pdf_text(pdf_path)
    assert len(native_pages) == 1
    assert native_pages[0].native_char_count >= 120
    assert native_pages[0].image_count == 0
    assert native_pages[0].form_widget_count == 1

    vision = _FormTestVisionStub()
    with FastOCR(backend="auto", vision_ocr=vision) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=150)

    assert len(results) == 1
    assert results[0].backend_used != "native"
    assert results[0].backend_used.startswith("apple-vision")
    assert vision.called_pages == [0]
    arr = np.asarray(vision.captured_images[0])
    px0, py0, px1, py1 = _pdf_rect_to_px_box((100, 500, 350, 560), (612, 792), arr.shape)
    assert int((arr.min(axis=2) < 200)[py0:py1, px0:px1].sum()) > 500


def test_born_digital_signature_widget_disqualifies_native_bypass_cpu(tmp_path: Path) -> None:
    """Born-digital >= 80-char zero-image PDF with a `/Sig` widget must skip Tier-0 native bypass."""
    from fast_ocr.pipeline import FastOCR
    from fast_ocr.preprocess import extract_native_pdf_text

    pdf_path = tmp_path / "born_digital_sig.pdf"
    pdf_path.write_bytes(_make_born_digital_multipage_form_pdf(["sig"]))

    native_pages = extract_native_pdf_text(pdf_path)
    assert len(native_pages) == 1
    assert native_pages[0].native_char_count >= 120
    assert native_pages[0].image_count == 0
    assert native_pages[0].form_widget_count == 1

    vision = _FormTestVisionStub()
    with FastOCR(backend="auto", vision_ocr=vision) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=150)

    assert len(results) == 1
    assert results[0].backend_used != "native"
    assert results[0].backend_used.startswith("apple-vision")
    assert vision.called_pages == [0]
    arr = np.asarray(vision.captured_images[0])
    px0, py0, px1, py1 = _pdf_rect_to_px_box((100, 420, 300, 480), (612, 792), arr.shape)
    assert int((arr.min(axis=2) < 128)[py0:py1, px0:px1].sum()) > 5_000


def test_multipage_pdf_bypasses_link_page_and_only_rasterizes_form_widget_page_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page 0 with `/Link` annotation stays on Tier-0 native bypass; only page 1 with `/Widget` rasterizes."""
    from fast_ocr.pipeline import AutoOCRPipeline, FastOCR
    from fast_ocr.preprocess import extract_native_pdf_text

    pdf_path = tmp_path / "mixed_link_and_acroform.pdf"
    pdf_path.write_bytes(_make_born_digital_multipage_form_pdf(["link", "acroform_tx"]))

    native_pages = extract_native_pdf_text(pdf_path)
    assert len(native_pages) == 2
    assert native_pages[0].native_char_count >= 120
    assert native_pages[0].image_count == 0
    assert native_pages[0].form_widget_count == 0
    assert native_pages[1].native_char_count >= 120
    assert native_pages[1].image_count == 0
    assert native_pages[1].form_widget_count == 1

    raster_calls: list[list[int] | None] = []
    orig_run_raster = AutoOCRPipeline._run_raster_pdf_pages

    def _spy_run_raster(self, *args, **kwargs):
        idxs = kwargs.get("page_indices")
        raster_calls.append(list(idxs) if idxs is not None else None)
        return orig_run_raster(self, *args, **kwargs)

    monkeypatch.setattr(AutoOCRPipeline, "_run_raster_pdf_pages", _spy_run_raster)

    vision = _FormTestVisionStub()
    with FastOCR(backend="auto", vision_ocr=vision) as pipe:
        results = pipe.ocr_pdf(pdf_path, dpi=150)

    assert [r.page_index for r in results] == [0, 1]
    assert results[0].backend_used == "native"
    assert results[1].backend_used.startswith("apple-vision")
    assert raster_calls == [[1]]
    assert vision.called_pages == [1]
