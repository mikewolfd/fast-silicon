"""Independent macOS Apple Vision (`VNRecognizeTextRequest`) ANE OCR backend (zero MLX dependencies)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ctypes
import functools
import math
import os
from pathlib import Path
import plistlib
import platform
import re
import struct
import threading
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np
from PIL import Image

from .preprocess import (
    crop_to_ink,
    deskew_archival_scan_image,
    detect_ink_bbox,
    load_image,
    rotate_box_normalized,
    rotate_image_cw,
)
from .types import OCRBox, OCRLine, OCRResult, OCRTimings, OutputFormat, PageAnalysis

_BAND_OVERLAP = 0.02
_BAND_EDGE = 0.005
_RUNNER_BIND_LOCK = threading.Lock()
_TIFF_RGB_HEADER_BYTES = 140
_TIFF_MAX_RGB_BYTES = (1 << 32) - 1 - _TIFF_RGB_HEADER_BYTES


def _build_uncompressed_rgb_tiff_header(width: int, height: int) -> bytes:
    """Build a 140-byte little-endian baseline uncompressed 24-bit RGB TIFF header."""
    w = int(width)
    h = int(height)
    nbytes = w * h * 3
    entries = (
        (256, 4, 1, w),       # ImageWidth (LONG)
        (257, 4, 1, h),       # ImageLength (LONG)
        (258, 3, 3, 134),     # BitsPerSample (3x SHORT at offset 134 -> 8, 8, 8)
        (259, 3, 1, 1),       # Compression = 1 (None)
        (262, 3, 1, 2),       # PhotometricInterpretation = 2 (RGB)
        (273, 4, 1, 140),     # StripOffsets = 140
        (277, 3, 1, 3),       # SamplesPerPixel = 3
        (278, 4, 1, h),       # RowsPerStrip = height
        (279, 4, 1, nbytes),  # StripByteCounts = w * h * 3
        (284, 3, 1, 1),       # PlanarConfiguration = 1 (Chunky RGB)
    )
    return b"".join(
        (
            struct.pack("<2sHIH", b"II", 42, 8, len(entries)),
            *(struct.pack("<HHII", tag, typ, cnt, val) for tag, typ, cnt, val in entries),
            struct.pack("<IHHH", 0, 8, 8, 8),
        )
    )
_CURRENCY_RE = re.compile(
    r"(?:\$|USD)\s*\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\b|\b\d{1,3}(?:,\d{3})+\.\d{2}\b|\b\d+\.\d{2}\b"
)
_MATH_SYMBOL_RE = re.compile(
    r"[=±×÷≤≥≠≈∞∑∏∫∂∇√∈∉⊂⊃∪∩→←⇒⇔∀∃αβγδεζηθλμνξπρστφχψωΓΔΘΛΞΠΣΦΨΩ^_\\]|"
    r"\b(?:sin|cos|tan|log|ln|exp|lim|sup|inf|min|max|arg|det|dim|ker)\b"
)
# Repeated underscores (`__`, `____`, `___________`) denote citation placeholders, horizontal divider
# rules, fill-in form blanks, or code dunders rather than LaTeX math subscripts (single `_`).
_UNDERSCORE_RULE_RE = re.compile(r"_{2,}")
_FILL_IN_BLANK_RE = re.compile(r"_{3,}")
_FORM_CHECKBOX_RE = re.compile(r"[☐□☑☒]")
_DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s+){4,}")
_ALGEBRAIC_EQ_RE = re.compile(
    r"(?<![A-Za-z0-9_/:?&])"
    r"(?:\([A-Za-z0-9+\-*/,\s]{1,10}\)[A-Za-z0-9']*|[A-Za-z]{1,2}[0-9']{0,2})"
    r"\s*=\s*"
    r"[-+]?(?:\[[^\]]{1,12}\]|[A-Za-z0-9(\\][A-Za-z0-9_^\[\]()+\-*/']{0,12})"
    r"(?![A-Za-z]{4,})"
)
# A free-standing `+` or `=` (whitespace or line edge on both sides). Two or more in one band is an operator
# chain such as `a(1) + c2a(2) + ... + cma(m) = 0`: Vision reads the operands as plain letters and digits and
# drops the math glyphs `_MATH_SYMBOL_RE` looks for, so on Vision lines this is often the only math signal left
# (fs-e9sk). Bullets (`+ item`) give one hit per band and hyphens are excluded on purpose.
_STANDALONE_OPERATOR_RE = re.compile(r"(?<!\S)[+=](?!\S)")
# Anchors: a free-standing ``=`` (or one glued to a short operand, as in ``E=E0``, but never a code kwarg
# such as ``padding=1``) or a structural math glyph. Comparison glyphs are excluded on purpose: datasheet
# and spec tables are full of free-standing ``<=`` bounds, and inequality-only displays are rare (fs-97l8).
_DEQ_GLYPH_RE = re.compile(r"[→←⇒⇔∑∏∫√∂]")
_DEQ_FREE_EQ_RE = re.compile(r"(?<!\S)=(?!\S)|(?<![(,=])\b[A-Za-z][A-Za-z0-9']{0,3}=")
_DEQ_KWARG_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}=[A-Za-z0-9'\"]")
_DEQ_DOTTED_IDENT_RE = re.compile(r"[A-Za-z]\.[A-Za-z]")
_DEQ_TOKEN_STRIP = ".,;:!?()[]{}'\""
_PURE_ALPHA_TOKEN_RE = re.compile(r"^[A-Za-z]+$")
_MATH_FUNC_WORDS = frozenset(
    {"sin", "cos", "tan", "log", "ln", "exp", "lim", "sup", "inf", "min", "max", "arg", "det", "dim", "ker"}
)


def _is_display_equation_band(band_txt: str) -> bool:
    """Whether a Vision band reads as a free-standing display equation (fs-97l8).

    Vision strips most math glyphs from scanned display equations, often leaving one anchor (``=`` or an
    arrow) among short operand tokens, so glyph counting misses pages whose equations sit one per band.
    Prose, citation, caption, and date bands all carry words of 4+ letters, and code listings carry
    kwarg ``=`` and dotted identifiers; display equations do not.
    """
    txt = band_txt.strip()
    if len(txt) < 8:
        return False
    low = txt.lower()
    if "http" in low or "www." in low or "@" in low:
        return False
    if _DEQ_KWARG_RE.search(txt) or _DEQ_DOTTED_IDENT_RE.search(txt):
        return False
    if not (_DEQ_GLYPH_RE.search(txt) or _DEQ_FREE_EQ_RE.search(txt)):
        return False
    if not any(ch.isdigit() for ch in txt):
        return False
    # A display equation carries structure beyond its anchor; figure-legend and stats labels
    # ("a390 = 1.75", "R2 = 0.998") are bare name = number bands with no operators.
    if not any(ch in "+-*/•×^_" for ch in txt) and not _DEQ_GLYPH_RE.search(txt):
        return False
    tokens = txt.split()
    if len(tokens) < 2:
        return False
    for tok in tokens:
        if tok.startswith("/"):
            # An absolute path token (API route, file path): division never starts a math operand.
            return False
        word = tok.strip(_DEQ_TOKEN_STRIP)
        if len(word) >= 4 and _PURE_ALPHA_TOKEN_RE.match(word) and word.lower() not in _MATH_FUNC_WORDS:
            return False
    return True


def _same_line(box_a: list[float], box_b: list[float]) -> bool:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    across = min(ax + aw, bx + bw) - max(ax, bx)
    down = min(ay + ah, by + bh) - max(ay, by)
    return across > min(aw, bw) * 0.5 and down > min(ah, bh) * 0.5


def _infer_rotation_cw_from_detections(
    detections: Sequence[tuple[str, float, list[float]]],
    *,
    vectors: Sequence[tuple[float, float]] | None = None,
) -> int:
    """Infer clockwise rotation needed (`0`, `90`, `180`, or `270`) from Vision detections.

    When oriented baseline vectors (`topLeft -> topRight` in pixel-scaled bottom-left coordinates) are
    available from `_NativeVisionRunner`, distinguishes all four cardinal orientations unambiguously.
    Otherwise falls back to axis-aligned aspect ratio (`h / w > 1.8 -> 90`) for synthetic engines.
    """
    if vectors is not None and len(vectors) == len(detections):
        sum_dx = 0.0
        sum_dy = 0.0
        qualifying = 0
        for (txt, _conf, _box), (dx, dy) in zip(detections, vectors):
            n_chars = len(txt.strip())
            norm = math.hypot(dx, dy)
            if n_chars >= 4 and norm > 1e-6:
                weight = float(min(40, n_chars))
                sum_dx += (dx / norm) * weight
                sum_dy += (dy / norm) * weight
                qualifying += 1
        if qualifying >= 3:
            if abs(sum_dy) > abs(sum_dx) * 1.25:
                return 90 if sum_dy > 0.0 else 270
            if sum_dx < -abs(sum_dy) * 1.25:
                return 180
            return 0

    ratios: list[float] = []
    for txt, _conf, (_x, _y, w, h) in detections:
        if len(txt.strip()) >= 4 and w > 1e-6 and h > 1e-6:
            ratios.append(h / w)
    if len(ratios) >= 4:
        med = float(np.median(np.asarray(ratios, dtype=np.float32)))
        if med > 1.8:
            return 90
    return 0


@functools.lru_cache(maxsize=1)
def _get_macos_vision_provenance() -> dict[str, str]:
    """Return cached macOS version and build strings without importing MLX."""
    info: dict[str, str] = {}
    mac_ver = platform.mac_ver()[0]
    if mac_ver:
        info["macos_version"] = mac_ver
    plist_path = Path("/System/Library/CoreServices/SystemVersion.plist")
    if plist_path.is_file():
        try:
            with plist_path.open("rb") as fh:
                plist = plistlib.load(fh)
            prod_ver = plist.get("ProductVersion")
            prod_build = plist.get("ProductBuildVersion")
            if isinstance(prod_ver, str) and prod_ver:
                info["macos_version"] = prod_ver
            if isinstance(prod_build, str) and prod_build:
                info["macos_build"] = prod_build
        except Exception:
            pass
    return info


class _NativeVisionRunner:
    """Thread-safe PyObjC `VNRecognizeTextRequest` wrapper with per-call request state and zero leak."""

    def __init__(
        self,
        *,
        level: str = "accurate",
        languages: tuple[str, ...] = ("en-US",),
        language_correction: bool = True,
    ) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("AppleVisionOCR requires macOS")
        import Foundation
        import Quartz
        import Vision
        import objc

        self.foundation = Foundation
        self.quartz = Quartz
        self.vision = Vision
        self.objc = objc
        self._level_val = 1 if level == "fast" else 0
        self._languages = tuple(languages)
        self._language_correction = bool(language_correction)
        self._tls = threading.local()
        self._bind_lock = threading.Lock()
        self._bind_objc_symbols()

        with self._autorelease_pool():
            probe_req = self._make_request()
            supported = probe_req.supportedRecognitionLanguagesAndReturnError_(None)[0]
            if not set(self._languages) <= set(supported):
                raise ValueError(f"Unsupported Apple Vision languages {languages}; supported={sorted(supported)}")
            rev_fn = getattr(probe_req, "revision", None)
            self.revision: int | None = int(rev_fn()) if callable(rev_fn) else None
            self._tls.request = probe_req
            # Warm PyObjC lazy bridge & selector bindings on the main thread before any worker threads start.
            if self._ns_mutable_data_cls is not None:
                warm_data = self._make_tiff_nsdata(bytes(12), 2, 2)
                warm_handler = self._vn_handler_cls.alloc().initWithData_options_(warm_data, None)
                _ = getattr(warm_handler, "performRequests_error_", None)
                del warm_handler, warm_data
            else:
                warm_cg = self._make_cgimage(bytes(12), 2, 2)
                warm_handler = self._vn_handler_cls.alloc().initWithCGImage_options_(warm_cg, None)
                _ = getattr(warm_handler, "performRequests_error_", None)
                del warm_handler, warm_cg
            _ = getattr(probe_req, "results", None)
            del probe_req

    def _bind_objc_symbols(self) -> None:
        """Eagerly resolve all PyObjC lazy-imported symbols onto `self` so worker threads never race `funcmap.pop`."""
        q = self.quartz
        f = self.foundation
        v = self.vision
        o = self.objc
        self._ns_data_cls = getattr(f, "NSData", None)
        self._ns_mutable_data_cls = getattr(f, "NSMutableData", None)
        self._cg_provider_create = q.CGDataProviderCreateWithCFData
        self._cg_colorspace_rgb = q.CGColorSpaceCreateDeviceRGB
        self._cg_image_create = q.CGImageCreate
        self._cg_bitmap_info = q.kCGBitmapByteOrderDefault | q.kCGImageAlphaNone
        self._cg_rendering_intent = q.kCGRenderingIntentDefault
        self._vn_text_req_cls = v.VNRecognizeTextRequest
        self._vn_handler_cls = v.VNImageRequestHandler
        self._autorelease_pool = o.autorelease_pool
        self._objc_symbols_bound = True

    def _ensure_objc_symbols(self) -> None:
        if getattr(self, "_objc_symbols_bound", False):
            return
        lock = getattr(self, "_bind_lock", None) or _RUNNER_BIND_LOCK
        with lock:
            if not getattr(self, "_objc_symbols_bound", False):
                self._bind_objc_symbols()

    @property
    def last_vectors(self) -> list[tuple[float, float]]:
        tls = getattr(self, "_tls", None)
        if tls is None:
            return []
        vecs = getattr(tls, "last_vectors", None)
        return list(vecs) if vecs is not None else []

    @last_vectors.setter
    def last_vectors(self, value: Sequence[tuple[float, float]]) -> None:
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        tls.last_vectors = list(value)

    def _make_request(self) -> Any:
        req = self._vn_text_req_cls.alloc().init()
        req.setRecognitionLevel_(self._level_val)
        req.setRecognitionLanguages_(list(self._languages))
        req.setUsesLanguageCorrection_(self._language_correction)
        return req

    def _get_request(self) -> Any:
        """Return one reusable `VNRecognizeTextRequest` per worker thread/process (zero per-call churn)."""
        tls = getattr(self, "_tls", None)
        if tls is None:
            tls = threading.local()
            self._tls = tls
        req = getattr(tls, "request", None)
        if req is None:
            req = self._make_request()
            tls.request = req
        return req

    def _make_tiff_nsdata(
        self,
        rgb_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
    ) -> Any:
        """Wrap contiguous RGB bytes with a 140-byte uncompressed TIFF header in owned `NSMutableData`."""
        buf: bytes | bytearray | memoryview = rgb_bytes
        if isinstance(buf, memoryview) and not buf.c_contiguous:
            buf = bytes(buf)
        nbytes = len(buf)
        hdr = _build_uncompressed_rgb_tiff_header(width, height)
        ns_data = self._ns_mutable_data_cls.alloc().initWithCapacity_(len(hdr) + nbytes)
        ns_data.appendBytes_length_(hdr, len(hdr))
        ns_data.appendBytes_length_(buf, nbytes)
        return ns_data

    def _make_cgimage(self, rgb_bytes: bytes | bytearray | memoryview, width: int, height: int) -> Any:
        buf: bytes | bytearray | memoryview = rgb_bytes
        if isinstance(buf, memoryview) and not buf.c_contiguous:
            buf = bytes(buf)
        alloc_fn = getattr(self._ns_data_cls, "alloc", None)
        if callable(alloc_fn):
            ns_data = alloc_fn().initWithBytes_length_(buf, len(buf))
        else:
            ns_data = self._ns_data_cls.dataWithBytes_length_(buf, len(buf))
        provider = self._cg_provider_create(ns_data)
        color_space = self._cg_colorspace_rgb()
        cg_img = self._cg_image_create(
            width,
            height,
            8,
            24,
            width * 3,
            color_space,
            self._cg_bitmap_info,
            provider,
            None,
            False,
            self._cg_rendering_intent,
        )
        del color_space, provider, ns_data
        return cg_img

    def _run_once(
        self,
        rgb_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
    ) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]]]:
        """Run one isolated Vision request; caller must wrap in `objc.autorelease_pool()`."""
        req = self._get_request()
        ns_data = None
        cg_img = None
        if self._ns_mutable_data_cls is not None and len(rgb_bytes) <= _TIFF_MAX_RGB_BYTES:
            ns_data = self._make_tiff_nsdata(rgb_bytes, width, height)
            handler = self._vn_handler_cls.alloc().initWithData_options_(ns_data, None)
        else:
            cg_img = self._make_cgimage(rgb_bytes, width, height)
            handler = self._vn_handler_cls.alloc().initWithCGImage_options_(cg_img, None)
        try:
            done = handler.performRequests_error_([req], None)
            ok, error = done if isinstance(done, tuple) else (bool(done), None)
            if not ok or error is not None:
                raise RuntimeError(f"Apple Vision recognition failed: {error}")
            out: list[tuple[str, float, list[float]]] = []
            vecs: list[tuple[float, float]] = []
            fw = float(width)
            fh = float(height)
            for res in req.results() or ():
                box = res.boundingBox()
                tl = res.topLeft()
                tr = res.topRight()
                out.append(
                    (
                        str(res.text()),
                        float(res.confidence()),
                        [float(box.origin.x), float(box.origin.y), float(box.size.width), float(box.size.height)],
                    )
                )
                vecs.append(((float(tr.x) - float(tl.x)) * fw, (float(tr.y) - float(tl.y)) * fh))
            return out, vecs
        finally:
            del handler, ns_data, cg_img

    def recognize_with_vectors(
        self,
        rgb_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
    ) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]]]:
        """Thread-safe recognition returning `(detections, vectors)` with zero shared mutable state."""
        self._ensure_objc_symbols()
        with self._autorelease_pool():
            return self._run_once(rgb_bytes, width, height)

    def __call__(self, rgb_bytes: bytes | bytearray | memoryview, width: int, height: int) -> list[tuple[str, float, list[float]]]:
        out, vecs = self.recognize_with_vectors(rgb_bytes, width, height)
        self.last_vectors = vecs
        return out


def _solve_perspective_coeffs(
    src_quad_px: Sequence[tuple[float, float]],
    dst_rect_px: Sequence[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8-coefficient perspective transform mapping `(dst_x, dst_y) -> (src_x, src_y)` for PIL."""
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (sx, sy), (dx, dy) in zip(src_quad_px, dst_rect_px):
        rows.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        rows.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    coeffs = np.linalg.solve(np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return tuple(float(c) for c in coeffs.tolist())


def _polygon_area_norm(quad: Sequence[tuple[float, float]]) -> float:
    acc = 0.0
    n = len(quad)
    for i in range(n):
        x0, y0 = quad[i]
        x1, y1 = quad[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * abs(acc)


def detect_document_quad(
    source: str | Path | Image.Image | np.ndarray,
) -> tuple[tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]], float] | None:
    """Detect the dominant document quadrilateral `(tl, tr, br, bl)` in top-left `[0, 1]` coords via macOS Vision ANE.

    Uses public `VNDetectDocumentSegmentationRequest` with zero-leak `CFData` CGImage wrapping and zero MLX.
    """
    if platform.system() != "Darwin":
        return None
    import Foundation
    import Quartz
    import Vision
    import objc

    img = load_image(source)
    w, h = img.size
    rgb_bytes = img.tobytes()
    with objc.autorelease_pool():
        ns_data = Foundation.NSData.dataWithBytes_length_(rgb_bytes, len(rgb_bytes))
        provider = Quartz.CGDataProviderCreateWithCFData(ns_data)
        cg_img = Quartz.CGImageCreate(
            w,
            h,
            8,
            24,
            w * 3,
            Quartz.CGColorSpaceCreateDeviceRGB(),
            Quartz.kCGBitmapByteOrderDefault | Quartz.kCGImageAlphaNone,
            provider,
            None,
            False,
            Quartz.kCGRenderingIntentDefault,
        )
        req = Vision.VNDetectDocumentSegmentationRequest.alloc().init()
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_img, None)
        done = handler.performRequests_error_([req], None)
        ok, err = done if isinstance(done, tuple) else (bool(done), None)
        if not ok or err is not None:
            return None
        results = list(req.results() or ())
        if not results:
            return None
        best = max(results, key=lambda r: float(r.confidence()))
        # Vision rectangle points use bottom-left origin; convert to top-left normalized `(x, y)`.
        tl = (float(best.topLeft().x), 1.0 - float(best.topLeft().y))
        tr = (float(best.topRight().x), 1.0 - float(best.topRight().y))
        br = (float(best.bottomRight().x), 1.0 - float(best.bottomRight().y))
        bl = (float(best.bottomLeft().x), 1.0 - float(best.bottomLeft().y))
        return (tl, tr, br, bl), float(best.confidence())


def perspective_deskew_image(
    image: Image.Image,
    quad_norm: Sequence[tuple[float, float]],
    *,
    min_area_frac: float = 0.15,
    max_unwarped_area_frac: float = 0.90,
    min_skew_offset: float = 0.025,
) -> tuple[Image.Image, bool]:
    """Perspective-warp `image` from top-left normalized quad `(tl, tr, br, bl)` into an upright rectangle.

    Leaves already-flat, full-frame pages untouched (`(image, False)`) when `quad_norm` fills the
    frame (`area >= max_unwarped_area_frac`) with negligible skew (`max_corner_offset < min_skew_offset`).
    """
    if len(quad_norm) != 4:
        return image, False
    area = _polygon_area_norm(quad_norm)
    if area < float(min_area_frac) or area > 1.05:
        return image, False

    tl, tr, br, bl = [(float(x), float(y)) for x, y in quad_norm]
    # Measure deviation from an axis-aligned rectangle covering the full canvas.
    corner_offsets = (
        math.hypot(tl[0] - 0.0, tl[1] - 0.0),
        math.hypot(tr[0] - 1.0, tr[1] - 0.0),
        math.hypot(br[0] - 1.0, br[1] - 1.0),
        math.hypot(bl[0] - 0.0, bl[1] - 1.0),
    )
    edge_tilt = max(abs(tr[1] - tl[1]), abs(br[1] - bl[1]), abs(bl[0] - tl[0]), abs(br[0] - tr[0]))
    if area >= float(max_unwarped_area_frac) and edge_tilt < float(min_skew_offset) and max(corner_offsets) < float(min_skew_offset) * 1.5:
        return image, False

    w, h = image.size
    src_px = [(x * w, y * h) for x, y in (tl, tr, br, bl)]
    top_w = math.hypot(src_px[1][0] - src_px[0][0], src_px[1][1] - src_px[0][1])
    bot_w = math.hypot(src_px[2][0] - src_px[3][0], src_px[2][1] - src_px[3][1])
    left_h = math.hypot(src_px[3][0] - src_px[0][0], src_px[3][1] - src_px[0][1])
    right_h = math.hypot(src_px[2][0] - src_px[1][0], src_px[2][1] - src_px[1][1])
    out_w = max(64, int(round(max(top_w, bot_w))))
    out_h = max(64, int(round(max(left_h, right_h))))
    dst_px = [(0.0, 0.0), (float(out_w), 0.0), (float(out_w), float(out_h)), (0.0, float(out_h))]
    try:
        coeffs = _solve_perspective_coeffs(src_px, dst_px)
    except np.linalg.LinAlgError:
        return image, False
    warped = image.transform((out_w, out_h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    return warped, True


def is_likely_camera_photo(source: str | Path | Image.Image | np.ndarray) -> bool:
    """Fast zero-MLX NumPy gate distinguishing photographed documents/receipts from flat scans/PDFs/tables.

    Verified on 146 real benchmark images: catches camera receipt photos (`39/39` non-white `CORD-v2`)
    while rejecting `100%` of flatbed archive scans (`0/12`), `OmniDocBench` pages/slides (`0/24`),
    and cropped tables (`0/40`) before ever invoking `VNDetectDocumentSegmentationRequest`.
    """
    img = load_image(source)
    raw = np.asarray(img)
    if raw.ndim == 2:
        raw = np.stack([raw, raw, raw], axis=-1)
    h, w = raw.shape[:2]
    if h < 32 or w < 32:
        return False
    step = max(1, max(h, w) // 160)
    arr = raw[::step, ::step, :3].astype(np.float32)
    sh, sw, _ = arr.shape
    bw = max(2, int(round(min(sh, sw) * 0.04)))
    border = np.concatenate(
        [
            arr[:bw, :, :].reshape(-1, 3),
            arr[-bw:, :, :].reshape(-1, 3),
            arr[bw:-bw, :bw, :].reshape(-1, 3),
            arr[bw:-bw, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    b_luma = 0.299 * border[:, 0] + 0.587 * border[:, 1] + 0.114 * border[:, 2]
    all_luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if float(np.mean(b_luma >= 242.0)) >= 0.40 or float(np.mean(all_luma >= 245.0)) >= 0.45:
        return False
    b_chroma75 = float(np.percentile(np.max(border, axis=1) - np.min(border, axis=1), 75))
    if b_chroma75 >= 140.0:
        return False
    dark_b = float(np.mean(b_luma < 185.0))
    b_std = float(np.std(b_luma))
    return bool(dark_b >= 0.30 and (b_chroma75 >= 10.0 or b_std >= 18.0))


def normalize_deskew_mode(deskew: bool | str) -> Literal["off", "auto", "on"]:
    """Normalize `deskew` flag (`False`/`True`/`'off'`/`'auto'`/`'on'`) to canonical literal."""
    if isinstance(deskew, bool):
        return "on" if deskew else "off"
    low = str(deskew).strip().lower()
    if low in ("off", "false", "0", "none"):
        return "off"
    if low in ("on", "true", "1", "force"):
        return "on"
    if low == "auto":
        return "auto"
    raise ValueError(f"Unsupported deskew mode {deskew!r}; expected False, True, 'off', 'auto', or 'on'")


def deskew_document_image(
    source: str | Path | Image.Image | np.ndarray,
    *,
    mode: bool | Literal["off", "auto", "on"] = "on",
    min_confidence: float = 0.70,
    max_area_ratio: float | None = None,
    quad_detector: Callable[[Image.Image], tuple[Sequence[tuple[float, float]], float] | None] | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Detect and deskew camera-photo quads (ANE) or slightly skewed archival scans (CPU projection).

    When `mode="auto"`, camera photos use `VNDetectDocumentSegmentationRequest` (rejecting full-frame
    quads with `area_ratio > 0.84`), while non-camera flatbed scans run the gated sub-degree
    projection deskew (`deskew_archival_scan_image`) that leaves 0-degree digital pages untouched.
    """
    eff_mode = normalize_deskew_mode(mode)
    img = load_image(source)
    passthrough = (
        source
        if (isinstance(source, Image.Image) and source.size == img.size and source.mode == "RGB")
        else img
    )
    if eff_mode == "off":
        return passthrough, {"applied": False, "reason": "disabled"}

    camera_photo = is_likely_camera_photo(img)
    if eff_mode == "auto" and not camera_photo:
        scan_img, scan_info = deskew_archival_scan_image(passthrough)
        if scan_info.get("applied"):
            return scan_img, scan_info
        return passthrough, {"applied": False, "reason": "not_camera_photo"}

    det = quad_detector(img) if quad_detector is not None else detect_document_quad(img)
    if det is None:
        if quad_detector is None:
            scan_img, scan_info = deskew_archival_scan_image(passthrough)
            if scan_info.get("applied"):
                return scan_img, scan_info
        return passthrough, {"applied": False, "reason": "no_quad_detected"}
    quad, conf = det
    if float(conf) < float(min_confidence):
        if quad_detector is None:
            scan_img, scan_info = deskew_archival_scan_image(passthrough)
            if scan_info.get("applied"):
                return scan_img, scan_info
        return passthrough, {"applied": False, "confidence": round(float(conf), 4), "reason": "low_confidence"}

    area = _polygon_area_norm(quad)
    eff_max_area = (0.84 if eff_mode == "auto" else None) if max_area_ratio is None else float(max_area_ratio)
    if eff_max_area is not None and area > eff_max_area:
        if quad_detector is None:
            scan_img, scan_info = deskew_archival_scan_image(passthrough)
            if scan_info.get("applied"):
                return scan_img, scan_info
        return passthrough, {
            "applied": False,
            "confidence": round(float(conf), 4),
            "area_ratio": round(area, 4),
            "reason": "full_frame_area",
        }

    warped, applied = perspective_deskew_image(img, quad)
    if not applied and quad_detector is None:
        scan_img, scan_info = deskew_archival_scan_image(passthrough)
        if scan_info.get("applied"):
            return scan_img, scan_info
    return (warped if applied else passthrough), {
        "applied": applied,
        "confidence": round(float(conf), 4),
        "area_ratio": round(area, 4),
        "quad_norm": [[round(float(x), 4), round(float(y), 4)] for x, y in quad],
        "orig_size": list(img.size),
        "out_size": list(warped.size),
    }


def _recognize_banded_with_vectors(
    engine: Callable[[Any, int, int], list[tuple[str, float, list[float]]]],
    rgb_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    *,
    bands: int = 1,
) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]] | None]:
    n_bands = max(1, int(bands))
    rec_with_vecs = getattr(engine, "recognize_with_vectors", None)
    if n_bands == 1:
        if callable(rec_with_vecs):
            dets, raw_vecs = rec_with_vecs(rgb_bytes, width, height)
        else:
            dets = engine(rgb_bytes, width, height)
            raw_vecs = getattr(engine, "last_vectors", None)
        vecs = list(raw_vecs) if raw_vecs is not None and len(raw_vecs) == len(dets) else None
        return dets, vecs

    row_bytes = int(width) * 3
    reach = math.ceil(int(height) * _BAND_OVERLAP)
    strips: list[list[tuple[str, float, list[float]]]] = []
    strip_vecs: list[list[tuple[float, float]] | None] = []
    own: list[tuple[int, int]] = []
    other: list[tuple[int, int]] = []
    edge: list[tuple[int, int]] = []

    for i in range(n_bands):
        start = height * i / n_bands
        end = height * (i + 1) / n_bands
        top = max(0, math.floor(start) - reach)
        bottom = min(height, math.ceil(end) + reach)
        strip_h = bottom - top
        strip_bytes = rgb_bytes[top * row_bytes : bottom * row_bytes]
        found: list[tuple[str, float, list[float]]] = []
        try:
            if callable(rec_with_vecs):
                raw_found, raw_vecs = rec_with_vecs(strip_bytes, width, strip_h)
            else:
                raw_found = engine(strip_bytes, width, strip_h)
                raw_vecs = getattr(engine, "last_vectors", None)
        finally:
            if isinstance(strip_bytes, memoryview):
                strip_bytes.release()
            del strip_bytes
        has_vecs = raw_vecs is not None and len(raw_vecs) == len(raw_found)
        strip_vecs.append(list(raw_vecs) if has_vecs else None)
        for text, conf, (x, y, w, h) in raw_found:
            upper = top + (1.0 - y - h) * strip_h
            lower = top + (1.0 - y) * strip_h
            middle = 0.5 * (upper + lower)
            full_box = [x, 1.0 - lower / height, w, (lower - upper) / height]
            j = len(found)
            found.append((text, conf, full_box))
            cut = (top > 0 and (upper - top) < height * _BAND_EDGE) or (
                bottom < height and (bottom - lower) < height * _BAND_EDGE
            )
            if start <= middle < end or (i == n_bands - 1 and middle == end):
                own.append((i, j))
            elif not cut:
                other.append((i, j))
            else:
                edge.append((i, j))
        strips.append(found)

    kept: set[tuple[int, int]] = set()
    for candidates, adjacent_only in ((own + other, True), (edge, False)):
        for i, j in candidates:
            box = strips[i][j][2]
            if not any(
                (abs(k - i) == 1 if adjacent_only else k != i) and _same_line(box, strips[k][m][2])
                for k, m in kept
            ):
                kept.add((i, j))

    all_have_vecs = all(v is not None for v in strip_vecs)
    out_dets: list[tuple[str, float, list[float]]] = []
    out_vecs: list[tuple[float, float]] = []
    for i, found in enumerate(strips):
        sv = strip_vecs[i]
        for j in range(len(found)):
            if (i, j) in kept:
                out_dets.append(found[j])
                if all_have_vecs and sv is not None:
                    out_vecs.append(sv[j])
    return out_dets, (out_vecs if all_have_vecs else None)


def recognize_banded_detections(
    engine: Callable[[bytes, int, int], list[tuple[str, float, list[float]]]],
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    bands: int = 1,
) -> list[tuple[str, float, list[float]]]:
    """Run `engine` across `1` or more overlapping horizontal bands and deduplicate seam lines.

    Input `engine` returns bottom-left normalized `[x, y, w, h]`; output keeps that exact coordinate
    convention before normalization to top-left `OCRBox`.
    """
    dets, _vecs = _recognize_banded_with_vectors(engine, rgb_bytes, width, height, bands=bands)
    return dets


_ISOLATED_DELIMITER_TEXTS: frozenset[str] = frozenset(
    {"(", ")", "[", "]", "{", "}", "|", "\u00a7", "\u2022", "\u00b7", "-", "\u2013", "\u2014"}
)


def check_vision_vertical_ink_completeness(
    lines: Sequence[OCRLine],
    image: Image.Image,
) -> dict[str, Any]:
    """Check in <1 ms whether Vision dropped edge (>20% vertical ink) or interior horizontal text bands."""
    t0 = time.perf_counter()
    w, h = image.size
    if w <= 0 or h <= 0 or not lines:
        return {"ms": (time.perf_counter() - t0) * 1000.0, "incomplete": bool(not lines), "reason": "no_lines"}

    sw = max(16, w // 8)
    sh = max(16, h // 8)
    small = image.resize((sw, sh), resample=Image.Resampling.NEAREST)
    try:
        sub = np.asarray(small)
    finally:
        if small is not image:
            small.close()
    if sub.ndim >= 3:
        fg = (sub[:, :, 0] < 230) | (sub[:, :, 1] < 230) | (sub[:, :, 2] < 230)
    else:
        fg = sub < 230

    sh = int(fg.shape[0])
    row_frac = fg.mean(axis=1)
    ink_rows = np.where(row_frac > 0.008)[0]
    if ink_rows.size == 0:
        return {"ms": (time.perf_counter() - t0) * 1000.0, "incomplete": False, "reason": "blank"}

    ink_y0 = float(ink_rows[0]) / float(sh)
    ink_y1 = float(ink_rows[-1] + 1) / float(sh)
    ink_h = max(1e-6, ink_y1 - ink_y0)

    vis_y0 = min(float(ln.box.y0) for ln in lines)
    vis_y1 = max(float(ln.box.y1) for ln in lines)
    edge_frac = max(max(0.0, vis_y0 - ink_y0), max(0.0, ink_y1 - vis_y1)) / ink_h

    ys = sorted((float(ln.box.y0), float(ln.box.y1)) for ln in lines)
    merged: list[tuple[float, float]] = []
    for y0, y1 in ys:
        if merged and y0 <= merged[-1][1] + 0.004:
            merged[-1] = (merged[-1][0], max(merged[-1][1], y1))
        else:
            merged.append((y0, y1))

    med_lh = float(np.median([float(ln.box.height) for ln in lines if ln.box.height > 0.0] or [0.015]))
    max_missed_interior_frac = 0.0
    max_missed_rows_active = 0
    for idx in range(1, len(merged)):
        g0 = merged[idx - 1][1]
        g1 = merged[idx][0]
        if (g1 - g0) < max(0.045, 2.8 * med_lh):
            continue
        r0 = max(0, min(sh - 1, int(round((g0 + 0.006) * sh))))
        r1 = max(r0 + 1, min(sh, int(round((g1 - 0.006) * sh))))
        band_rf = row_frac[r0:r1]
        active_text_rows = int(np.sum((band_rf >= 0.012) & (band_rf <= 0.55)))
        solid_rows = int(np.sum(band_rf > 0.55))
        if active_text_rows >= max(3, int(round(2.5 * med_lh * sh))) and solid_rows < active_text_rows:
            active_frac = float(active_text_rows) / float(max(1, sh))
            if active_frac > max_missed_interior_frac:
                max_missed_interior_frac = active_frac
                max_missed_rows_active = active_text_rows

    reason = (
        "edge_gap"
        if edge_frac > 0.20
        else ("interior_strip_drop" if max_missed_interior_frac >= 0.032 else "ok")
    )
    return {
        "ms": round((time.perf_counter() - t0) * 1000.0, 4),
        "incomplete": reason != "ok",
        "reason": reason,
        "edge_gap_frac": round(edge_frac, 4),
        "missed_interior_frac": round(max_missed_interior_frac, 4),
        "missed_rows_active": max_missed_rows_active,
    }


def _dets_to_ocr_lines(raw_dets: Sequence[tuple[str, float, list[float]]]) -> list[OCRLine]:
    lines: list[OCRLine] = []
    for txt, conf, (bx, by, bw, bh) in raw_dets:
        # Convert Vision bottom-left [x, y, w, h] -> clamped top-left OCRBox(x0, y0, x1, y1)
        x0 = max(0.0, min(1.0, float(bx)))
        y0 = max(0.0, min(1.0, 1.0 - float(by) - float(bh)))
        x1 = max(0.0, min(1.0, float(bx) + float(bw)))
        y1 = max(0.0, min(1.0, 1.0 - float(by)))
        lines.append(OCRLine(text=str(txt), confidence=float(conf), box=OCRBox(x0, y0, x1, y1)))
    return lines


def analyze_page_from_lines(
    lines: Sequence[OCRLine],
    image: Image.Image | None,
    width: int,
    height: int,
    *,
    raw_detections: Sequence[tuple[str, float, list[float]]] = (),
    vectors: Sequence[tuple[float, float]] | None = None,
    native_text: bool = False,
) -> PageAnalysis:
    """Compute layout complexity, ink crop bbox, orientation, and VLM escalation heuristics from Vision lines.

    `native_text=True` marks lines from a PDF text layer. Those keep real math glyphs, so the operator-chain
    formula signal (which stands in for glyphs Vision drops) is skipped and native routing is unchanged.
    """
    n_lines = len(lines)
    joined = "\n".join(ln.text for ln in lines)
    non_ws = sum(1 for c in joined if not c.isspace())
    digits = sum(1 for c in joined if c.isdigit())
    digit_ratio = digits / max(1, non_ws)
    currency_hits = len(_CURRENCY_RE.findall(joined))

    confs = [float(ln.confidence) for ln in lines]
    mean_conf = float(np.mean(confs)) if confs else 0.0
    low_conf_ratio = (sum(1 for c in confs if c < 0.75) / max(1, len(confs))) if confs else 0.0
    catastrophic_low_conf = any(
        float(ln.confidence) <= 0.50 and len(re.sub(r"\s+", "", ln.text)) >= 16
        for ln in lines
    )
    heights = [ln.box.height for ln in lines if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.0

    # Exclude isolated delimiter tokens (court-caption ')', bullets, brackets) from column/band clustering.
    layout_lines = [
        ln for ln in lines if ln.text.strip() and ln.text.strip() not in _ISOLATED_DELIMITER_TEXTS
    ]
    if not layout_lines:
        layout_lines = list(lines)

    # Estimate horizontal band alignment & column structure
    x_starts = sorted(ln.box.x0 for ln in layout_lines)
    estimated_columns = 1
    multi_cell_bands = 0
    formula_bands = 0
    equation_bands = 0
    operator_bands = 0
    display_equation_bands = 0
    total_math_hits = 0
    total_fill_blanks = 0
    checkbox_blank_bands = 0
    standalone_rule_bands = 0
    dot_leader_bands = 0

    def _accumulate_band(band: Sequence[OCRLine]) -> None:
        nonlocal formula_bands, equation_bands, operator_bands, display_equation_bands, total_math_hits
        nonlocal total_fill_blanks, checkbox_blank_bands, standalone_rule_bands, dot_leader_bands
        band_txt = " ".join(c.text.strip() for c in band if c.text.strip())
        math_txt = _UNDERSCORE_RULE_RE.sub(" ", band_txt)
        m_hits = len(_MATH_SYMBOL_RE.findall(math_txt))
        total_math_hits += m_hits
        if band_txt:
            b_conf = float(np.mean([float(c.confidence) for c in band]))
            if m_hits >= 3 or (m_hits >= 1 and b_conf < 0.72):
                formula_bands += 1
        if _ALGEBRAIC_EQ_RE.search(band_txt):
            equation_bands += 1
        if len(_STANDALONE_OPERATOR_RE.findall(band_txt)) >= 2:
            operator_bands += 1
        if _is_display_equation_band(math_txt):
            display_equation_bands += 1
        if band_txt:
            fill_blanks = _FILL_IN_BLANK_RE.findall(band_txt)
            if fill_blanks:
                has_checkbox = bool(_FORM_CHECKBOX_RE.search(band_txt))
                if has_checkbox:
                    checkbox_blank_bands += 1
                non_blank = _FILL_IN_BLANK_RE.sub("", band_txt).strip()
                if any(ch.isalnum() for ch in non_blank):
                    total_fill_blanks += len(fill_blanks)
                elif not has_checkbox:
                    standalone_rule_bands += 1
            if _DOT_LEADER_RE.search(band_txt):
                dot_leader_bands += 1

    if len(layout_lines) >= 6:
        # Count distinct horizontal bands that contain multiple horizontally separated detections
        sorted_y = sorted(layout_lines, key=lambda ln: ln.box.y0)
        band_tol = max(0.008, med_h * 0.7)
        max_cells_in_band = 1
        cur_band: list[OCRLine] = []
        for ln in sorted_y:
            cy = 0.5 * (ln.box.y0 + ln.box.y1)
            if not cur_band or abs(cy - 0.5 * (cur_band[0].box.y0 + cur_band[0].box.y1)) <= band_tol:
                cur_band.append(ln)
            else:
                _accumulate_band(cur_band)
                if len(cur_band) >= 2:
                    # Check distinct non-overlapping x intervals
                    cur_sorted = sorted(cur_band, key=lambda c: c.box.x0)
                    sep = sum(
                        1
                        for idx in range(1, len(cur_sorted))
                        if cur_sorted[idx].box.x0 > cur_sorted[idx - 1].box.x1 + 0.015
                    ) + 1
                    if sep >= 2:
                        multi_cell_bands += 1
                        max_cells_in_band = max(max_cells_in_band, sep)
                cur_band = [ln]
        if cur_band:
            _accumulate_band(cur_band)
        if len(cur_band) >= 2:
            cur_sorted = sorted(cur_band, key=lambda c: c.box.x0)
            sep = sum(
                1
                for idx in range(1, len(cur_sorted))
                if cur_sorted[idx].box.x0 > cur_sorted[idx - 1].box.x1 + 0.015
            ) + 1
            if sep >= 2:
                multi_cell_bands += 1
                max_cells_in_band = max(max_cells_in_band, sep)
        estimated_columns = max_cells_in_band if multi_cell_bands >= 3 else (2 if len(x_starts) >= 12 and (sum(1 for l in layout_lines if l.box.x0 > 0.48) >= 4 and sum(1 for l in layout_lines if l.box.x1 < 0.48) >= 4) else 1)
        table_score = min(1.0, (multi_cell_bands / 6.0) * 0.6 + min(1.0, currency_hits / 8.0) * 0.4)
    else:
        for ln in layout_lines:
            _accumulate_band((ln,))
        table_score = 0.0

    crop_box = detect_ink_bbox(image) if image is not None else None
    if crop_box is not None and width > 0 and height > 0:
        ink_area = ((crop_box[2] - crop_box[0]) * (crop_box[3] - crop_box[1])) / float(width * height)
    else:
        ink_area = 1.0

    inferred_rot = _infer_rotation_cw_from_detections(raw_detections, vectors=vectors) if raw_detections else 0

    reasons: list[str] = []
    if n_lines == 0 or non_ws < 10:
        reasons.append("empty_or_tiny_vision_text")
    if currency_hits >= 5 and table_score >= 0.35:
        reasons.append("financial_table")
    elif estimated_columns >= 3 and table_score >= 0.4:
        reasons.append("multi_column_table")
    elif estimated_columns == 2 and table_score >= 0.55:
        reasons.append("two_column_layout")
    if digit_ratio >= 0.28 and n_lines >= 10:
        reasons.append("high_digit_density")
    if (low_conf_ratio >= 0.20 and n_lines >= 5) or (catastrophic_low_conf and n_lines >= 5):
        reasons.append("low_vision_confidence")
    if (
        formula_bands >= 2
        or (formula_bands >= 1 and total_math_hits >= 4)
        or equation_bands >= 3
        or (equation_bands >= 2 and total_math_hits >= 4)
        or (not native_text and operator_bands >= 2)
        or (not native_text and display_equation_bands >= 2)
    ):
        reasons.append("formula_or_math")
    if (
        total_fill_blanks >= 3
        or checkbox_blank_bands >= 2
        or standalone_rule_bands >= 4
    ):
        reasons.append("blank_fill_form")
    if dot_leader_bands >= 3:
        reasons.append("dot_leader_toc")
    if (
        width > 0
        and height > 0
        and (width * height) < 160_000
        and n_lines >= 6
        and (digit_ratio >= 0.12 or currency_hits >= 2 or multi_cell_bands >= 2)
    ):
        reasons.append("compact_table_crop")
    if med_h > 0.0 and med_h < 0.0085 and n_lines >= 20:
        reasons.append("tiny_font_scan")
    if inferred_rot != 0:
        reasons.append("rotated_page")
    if image is not None and lines:
        cov = check_vision_vertical_ink_completeness(lines, image)
        if cov["incomplete"]:
            reasons.append("incomplete_vision_coverage")

    return PageAnalysis(
        width=int(width),
        height=int(height),
        line_count=n_lines,
        char_count=non_ws,
        digit_ratio=float(digit_ratio),
        currency_hits=int(currency_hits),
        mean_confidence=float(mean_conf),
        low_conf_line_ratio=float(low_conf_ratio),
        median_line_height=float(med_h),
        inferred_rotation_cw=int(inferred_rot),
        ink_crop_box_px=crop_box,
        ink_area_ratio=float(ink_area),
        estimated_columns=int(estimated_columns),
        table_score=float(table_score),
        needs_vlm=bool(reasons),
        escalation_reasons=tuple(reasons),
    )


def _worker_recognize_batch(args: tuple[str, int, bool, tuple[str, ...], str, tuple[str, ...] | list[str]]) -> list[dict[str, Any]]:
    """Top-level helper for multiprocessing multi-worker ANE scaling across `AppleVisionOCR`."""
    level, bands, language_correction, languages, output_format, paths = args
    ocr = AppleVisionOCR(
        level=level,
        bands=bands,
        language_correction=language_correction,
        languages=languages,
    )
    out: list[dict[str, Any]] = []
    for idx, p in enumerate(paths):
        res = ocr.recognize_image(p, page_index=idx, output_format=output_format)  # type: ignore[arg-type]
        out.append(
            {
                "text": res.text,
                "raw_text": res.raw_text,
                "page_index": idx,
                "total_ms": res.timings.total_ms,
                "valid": res.markdown_validation.valid if res.markdown_validation else True,
            }
        )
    return out


class AppleVisionOCR:
    """First-class independent macOS Neural Engine (`VNRecognizeTextRequest`) OCR provider.

    Imports ZERO MLX or VLM modules and allocates ZERO GPU weights. Safe to construct directly when
    using `--backend apple-vision`, or injected with a synthetic `engine` callable for deterministic CPU tests.
    """

    def __init__(
        self,
        *,
        level: str = "accurate",
        bands: int = 1,
        language_correction: bool = True,
        languages: tuple[str, ...] = ("en-US",),
        auto_orient: bool = False,
        min_long_edge: int = 960,
        engine: Callable[[bytes, int, int], list[tuple[str, float, list[float]]]] | None = None,
    ) -> None:
        if level not in ("accurate", "fast"):
            raise ValueError(f"level must be 'accurate' or 'fast', got {level!r}")
        self.level = level
        self.bands = max(1, int(bands))
        self.language_correction = bool(language_correction)
        self.languages = tuple(languages)
        self.auto_orient = bool(auto_orient)
        self.min_long_edge = max(0, int(min_long_edge))
        self._engine = engine
        self._engine_lock = threading.Lock()

    @staticmethod
    def _prepare_vision_image(
        img: Image.Image,
        *,
        min_long_edge: int = 960,
        min_short_edge: int = 240,
        max_scale: float = 3.0,
    ) -> tuple[Image.Image, float]:
        """Bicubic-upscale tiny low-res crops for macOS Vision ANE stability; full pages pass through untouched."""
        w, h = img.size
        if min_long_edge <= 0 or w <= 0 or h <= 0:
            return img, 1.0
        eff_short = min(int(min_short_edge), int(min_long_edge))
        if max(w, h) >= min_long_edge and min(w, h) >= eff_short:
            return img, 1.0
        scale = min(
            float(max_scale),
            max(1.0, float(min_long_edge) / float(max(w, h)), float(eff_short) / float(min(w, h))),
        )
        if scale <= 1.05:
            return img, 1.0
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        return img.resize((nw, nh), resample=Image.Resampling.BICUBIC), round(scale, 3)

    def _get_engine(self) -> Callable[[bytes, int, int], list[tuple[str, float, list[float]]]]:
        engine = self._engine
        if engine is not None:
            return engine
        lock = getattr(self, "_engine_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._engine_lock = lock
        with lock:
            if self._engine is None:
                self._engine = _NativeVisionRunner(
                    level=self.level,
                    languages=self.languages,
                    language_correction=self.language_correction,
                )
            return self._engine

    def _maybe_retry_banded_completeness(
        self,
        engine: Callable[[bytes, int, int], list[tuple[str, float, list[float]]]],
        rgb_buf: bytes | bytearray | memoryview,
        vw: int,
        vh: int,
        img: Image.Image,
        lines: list[OCRLine],
        raw_dets: list[tuple[str, float, list[float]]],
        raw_vecs: list[tuple[float, float]] | None,
    ) -> tuple[list[OCRLine], list[tuple[str, float, list[float]]], list[tuple[float, float]] | None, int, dict[str, Any] | None]:
        """Retry with `bands=2` when `bands >= 3` drops edge or interior text strips on the page."""
        if self.bands < 3 or not lines:
            return lines, raw_dets, raw_vecs, self.bands, None
        chk = check_vision_vertical_ink_completeness(lines, img)
        if not chk["incomplete"]:
            return lines, raw_dets, raw_vecs, self.bands, None
        dets2, vecs2 = _recognize_banded_with_vectors(engine, rgb_buf, vw, vh, bands=2)
        orig_chars = sum(len(ln.text) for ln in lines)
        retry_chars = sum(len(str(t)) for t, _, _ in dets2)
        adopted = retry_chars > orig_chars or len(dets2) > len(lines)
        retry_meta = {
            "triggered": True,
            "adopted": bool(adopted),
            "reason": chk["reason"],
            "from_bands": self.bands,
            "to_bands": 2,
            "orig_chars": orig_chars,
            "retry_chars": retry_chars,
        }
        if adopted:
            return _dets_to_ocr_lines(dets2), dets2, vecs2, 2, retry_meta
        return lines, raw_dets, raw_vecs, self.bands, retry_meta

    def recognize_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int = 0,
        output_format: OutputFormat = "markdown",
    ) -> OCRResult:
        """Recognize text on one image via ANE Vision, optionally synthesizing structured Markdown."""
        t_start = time.perf_counter()
        t_prep0 = t_start
        img = load_image(source)
        last_rgb_buf: bytes | bytearray | memoryview | None = None
        try:
            w, h = img.size
            vis_img, vis_scale = self._prepare_vision_image(img, min_long_edge=self.min_long_edge)
            vw, vh = vis_img.size
            last_rgb_buf = vis_img.tobytes()
            if vis_img is not img:
                vis_img.close()
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            t_vis0 = time.perf_counter()
            engine = self._get_engine()
            raw_dets, raw_vecs = _recognize_banded_with_vectors(engine, last_rgb_buf, vw, vh, bands=self.bands)
            applied_rot = 0
            if self.auto_orient:
                rot_deg = _infer_rotation_cw_from_detections(raw_dets, vectors=raw_vecs)
                if rot_deg != 0:
                    rot_img = rotate_image_cw(img, rot_deg)
                    if img is not source:
                        img.close()
                    img = rot_img
                    w, h = img.size
                    vis_img, vis_scale = self._prepare_vision_image(img, min_long_edge=self.min_long_edge)
                    vw, vh = vis_img.size
                    last_rgb_buf = vis_img.tobytes()
                    if vis_img is not img:
                        vis_img.close()
                    raw_dets, raw_vecs = _recognize_banded_with_vectors(engine, last_rgb_buf, vw, vh, bands=self.bands)
                    applied_rot = rot_deg

            lines = _dets_to_ocr_lines(raw_dets)
            used_bands = self.bands
            retry_meta: dict[str, Any] | None = None
            if last_rgb_buf is not None:
                lines, raw_dets, raw_vecs, used_bands, retry_meta = self._maybe_retry_banded_completeness(
                    engine, last_rgb_buf, vw, vh, img, lines, raw_dets, raw_vecs
                )
            vis_ms = (time.perf_counter() - t_vis0) * 1000.0

            t_post0 = time.perf_counter()
            raw_text = "\n".join(ln.text for ln in lines)
            analysis = analyze_page_from_lines(lines, img, w, h, raw_detections=raw_dets, vectors=raw_vecs)
        finally:
            del last_rgb_buf
            if img is not source:
                img.close()

        validation = None
        if output_format == "markdown":
            from .markdown_struct import synthesize_markdown_from_lines, validate_markdown

            rendered = synthesize_markdown_from_lines(lines)
            validation = validate_markdown(rendered, allow_html_tables=False)
        else:
            rendered = raw_text

        post_ms = (time.perf_counter() - t_post0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        meta: dict[str, Any] = {
            "bands": used_bands,
            "level": self.level,
            "language_correction": self.language_correction,
            "vision_upscale": vis_scale,
            **_get_macos_vision_provenance(),
            "request_revision": getattr(engine, "revision", None),
        }
        if retry_meta is not None:
            meta["vision_completeness_retry"] = retry_meta
        return OCRResult(
            text=rendered,
            raw_text=raw_text,
            backend_used=f"apple-vision:{self.level}:b{used_bands}",
            page_index=int(page_index),
            output_format=output_format,
            table_mode="gfm",
            rotation_applied_cw=applied_rot,
            lines=tuple(lines),
            analysis=analysis,
            markdown_validation=validation,
            timings=OCRTimings(
                preprocess_ms=prep_ms,
                apple_vision_ms=vis_ms,
                postprocess_ms=post_ms,
                total_ms=total_ms,
            ),
            metadata=meta,
        )

    def recognize_rgb_buffer(
        self,
        rgb_buf: bytes | bytearray | memoryview,
        width: int,
        height: int,
        *,
        page_index: int = 0,
        output_format: OutputFormat = "markdown",
    ) -> OCRResult:
        """Recognize an already EXIF-upright contiguous RGB buffer with zero PIL/tobytes copies."""
        t_start = time.perf_counter()
        t_prep0 = t_start
        w, h = int(width), int(height)
        img = Image.frombuffer("RGB", (w, h), rgb_buf, "raw", "RGB", 0, 1)
        last_rgb_buf: bytes | bytearray | memoryview | None = None
        try:
            vis_img, vis_scale = self._prepare_vision_image(img, min_long_edge=self.min_long_edge)
            vw, vh = vis_img.size
            if vis_img is img:
                last_rgb_buf = rgb_buf
            else:
                last_rgb_buf = vis_img.tobytes()
                vis_img.close()
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0

            t_vis0 = time.perf_counter()
            engine = self._get_engine()
            raw_dets, raw_vecs = _recognize_banded_with_vectors(engine, last_rgb_buf, vw, vh, bands=self.bands)
            applied_rot = 0
            if self.auto_orient:
                rot_deg = _infer_rotation_cw_from_detections(raw_dets, vectors=raw_vecs)
                if rot_deg != 0:
                    rot_img = rotate_image_cw(img, rot_deg)
                    img.close()
                    img = rot_img
                    w, h = img.size
                    vis_img, vis_scale = self._prepare_vision_image(img, min_long_edge=self.min_long_edge)
                    vw, vh = vis_img.size
                    last_rgb_buf = vis_img.tobytes()
                    if vis_img is not img:
                        vis_img.close()
                    raw_dets, raw_vecs = _recognize_banded_with_vectors(engine, last_rgb_buf, vw, vh, bands=self.bands)
                    applied_rot = rot_deg

            lines = _dets_to_ocr_lines(raw_dets)
            used_bands = self.bands
            retry_meta: dict[str, Any] | None = None
            if last_rgb_buf is not None:
                lines, raw_dets, raw_vecs, used_bands, retry_meta = self._maybe_retry_banded_completeness(
                    engine, last_rgb_buf, vw, vh, img, lines, raw_dets, raw_vecs
                )
            vis_ms = (time.perf_counter() - t_vis0) * 1000.0

            t_post0 = time.perf_counter()
            raw_text = "\n".join(ln.text for ln in lines)
            analysis = analyze_page_from_lines(lines, img, w, h, raw_detections=raw_dets, vectors=raw_vecs)
        finally:
            del last_rgb_buf
            img.close()
            del img

        validation = None
        if output_format == "markdown":
            from .markdown_struct import synthesize_markdown_from_lines, validate_markdown

            rendered = synthesize_markdown_from_lines(lines)
            validation = validate_markdown(rendered, allow_html_tables=False)
        else:
            rendered = raw_text

        post_ms = (time.perf_counter() - t_post0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0
        meta: dict[str, Any] = {
            "bands": used_bands,
            "level": self.level,
            "language_correction": self.language_correction,
            "vision_upscale": vis_scale,
            **_get_macos_vision_provenance(),
            "request_revision": getattr(engine, "revision", None),
        }
        if retry_meta is not None:
            meta["vision_completeness_retry"] = retry_meta
        return OCRResult(
            text=rendered,
            raw_text=raw_text,
            backend_used=f"apple-vision:{self.level}:b{used_bands}",
            page_index=int(page_index),
            output_format=output_format,
            table_mode="gfm",
            rotation_applied_cw=applied_rot,
            lines=tuple(lines),
            analysis=analysis,
            markdown_validation=validation,
            timings=OCRTimings(
                preprocess_ms=prep_ms,
                apple_vision_ms=vis_ms,
                postprocess_ms=post_ms,
                total_ms=total_ms,
            ),
            metadata=meta,
        )

    def recognize_image_batch_parallel(
        self,
        image_paths: Sequence[str | Path],
        *,
        workers: int = 8,
        output_format: OutputFormat = "markdown",
    ) -> list[dict[str, Any]]:
        """Process many image paths concurrently across ANE worker processes."""
        paths = [str(Path(p).expanduser()) for p in image_paths]
        if not paths:
            return []
        n_workers = max(1, min(int(workers), len(paths)))
        chunks: list[list[str]] = [paths[i::n_workers] for i in range(n_workers)]
        tasks = [
            (self.level, self.bands, self.language_correction, self.languages, output_format, chunk)
            for chunk in chunks
            if chunk
        ]
        if len(tasks) == 1:
            return _worker_recognize_batch(tasks[0])
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            chunk_results = list(pool.map(_worker_recognize_batch, tasks))
        ordered: list[dict[str, Any]] = [{}] * len(paths)
        for worker_idx, res_list in enumerate(chunk_results):
            for local_i, item in enumerate(res_list):
                orig_idx = worker_idx + local_i * n_workers
                item["page_index"] = orig_idx
                ordered[orig_idx] = item
        return ordered
