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
