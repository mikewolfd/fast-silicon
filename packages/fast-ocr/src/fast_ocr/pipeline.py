"""Unified zero-training OCR pipeline (`AutoOCRPipeline` + `FastOCR`) routing native PDF, ANE Apple Vision, and Qwen3.5 VLM."""

from __future__ import annotations

import atexit
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import replace
import inspect
import io
import math
from multiprocessing import shared_memory
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Iterator, Literal, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps

from .apple_vision import (
    AppleVisionOCR,
    _NativeVisionRunner,
    analyze_page_from_lines,
    deskew_document_image,
    normalize_deskew_mode,
)
from .conformal_escalation import (
    ConformalEscalationRule,
    ConformalGuaranteeType,
    DEFAULT_CONFORMAL_DELTA,
    DEFAULT_CONFORMAL_GRID_SIZE,
    DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    calibrate_conformal_escalation,
    validate_conformal_delta,
    validate_conformal_grid_size,
    validate_conformal_guarantee_type,
)
from .markdown_struct import (
    _band_delimited_two_column_order,
    _group_visual_rows,
    _peel_margin_three_cell_edge_rows,
    _row_separated_cell_count,
    _sanitize_lines_for_order,
    _xy_cut_order,
    canonicalize_markdown,
    validate_markdown,
)
from .packet_boundaries import detect_pdf_packet_boundaries
from .preprocess import (
    DEFAULT_MAX_PDF_PIXELS,
    RenderedPDFPage,
    _is_standalone_page_number_line,
    check_text_hygiene,
    ensure_rgb_white_background,
    extract_native_pdf_text,
    extract_pdf_horizontal_dividers,
    load_image,
    normalize_faded_scan_image,
    render_pdf_pages,
    rotate_image_cw,
    strip_invisible,
    strip_multipage_headers_footers,
    strip_running_headers_footers,
)
from .region_router import (
    REGION_CROP_MIN_PIXELS,
    PageSegment,
    RegionKind,
    _find_vertical_gutter,
    _is_narrative_prose_line,
    _normalize_escalation_reasons,
    _row_is_formula_like,
    _row_is_table_like,
    analyze_digital_pdf_splice,
    compute_adaptive_upscale_dpi,
    extract_escalation_regions,
    merge_region_markdown,
)
from .types import (
    DEFAULT_TABLE_MODE,
    MarkdownTableMode,
    OCRBackend,
    OCRLine,
    OCRResult,
    OCRTimings,
    OutputFormat,
    PageAnalysis,
    SpeculativeMode,
    ZoomRecoverMode,
    coerce_zoom_recover_setting,
)

_VALID_BACKENDS = frozenset({"apple-vision", "ovis", "auto"})
_VALID_OUTPUT_FORMATS = frozenset({"markdown", "raw", "text"})
_VALID_TABLE_MODES = frozenset({"gfm", "html", "hybrid"})
_VALID_SPECULATIVE_MODES = frozenset({"auto", "off", "self", "vision+self"})
_VALID_LEVELS = frozenset({"accurate", "fast"})

_NATIVE_MIN_CHARS = 80
_NATIVE_OUTLINED_TEXT_MAX_PATHS = 200
_NATIVE_OUTLINED_DENSE_MIN_PATHS = 500
_NATIVE_OUTLINED_DENSE_PATH_PER_CHAR = 4
_NATIVE_MAX_GARBLED_RATIO = 0.02
_NATIVE_SCAN_IMAGE_AREA_RATIO = 0.70

_NATIVE_BULLET_RE = re.compile(r"^(?:[-*•·]|(?:\d{1,3}|[a-zA-Z])[.)])\s+")
_NATIVE_ATX_RE = re.compile(r"^#{1,6}\s+")
_ESCALATION_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_ALLOWED_TWO_COL_NATIVE_REASONS = frozenset({"two_column_layout", "multi_column_table", "tiny_font_scan"})
_ALLOWED_SINGLE_COL_CLEAN_REASONS = frozenset({"two_column_layout", "multi_column_table"})
_ALLOWED_DIGITAL_SPLICE_REASONS = frozenset(
    {"two_column_layout", "multi_column_table", "financial_table", "high_digit_density"}
)
_DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s+){4,}")

DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN: float = 2.5
DEFAULT_CONFIDENCE_ESCALATE_MIN_VISION_WORDS: int = 10
_DEFAULT_QWEN4_OCR_PROMPT: str = (
    "Transcribe all visible text, tables, and mathematical equations from this document page into clean Markdown. "
    "If the image shows a two-page spread or multiple columns, transcribe strictly left page first, then right page, "
    "in natural top-to-bottom reading order. "
    "Use HTML <table> tags for tables with merged cells (colspan/rowspan) and LaTeX ($...$ / $$...$$) for math. "
    "Preserve exact numbers, dates, names, and spellings. "
    "Output ONLY the raw transcription with no introductory remarks, no explanations, and no wrapping markdown code fences."
)


def _compute_vision_ovis_word_disagreement(
    vision_text: str | None,
    ovis_text: str | None,
    *,
    min_vision_words: int = DEFAULT_CONFIDENCE_ESCALATE_MIN_VISION_WORDS,
) -> float | None:
    if not vision_text:
        return None
    av_words = {w.lower() for w in _ESCALATION_WORD_RE.findall(vision_text)}
    if len(av_words) < max(1, int(min_vision_words)):
        return None
    ov_words = {w.lower() for w in _ESCALATION_WORD_RE.findall(ovis_text or "")}
    union = av_words | ov_words
    if not union:
        return 0.0
    return 1.0 - (len(av_words & ov_words) / float(len(union)))


def _filter_accepted_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Return only keyword arguments accepted by `fn`, preserving all if `**kwargs` is present."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in candidates.items() if v is not None}

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw:
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


_STDLIB_PROCESS_POOL_EXECUTOR = ProcessPoolExecutor
_DEFAULT_PROCESS_POOL_EXECUTOR = ProcessPoolExecutor
_VISION_POOL_LOCK = threading.Lock()
_VISION_POOL: ProcessPoolExecutor | None = None
_VISION_POOL_WORKERS: int = 0
_VISION_SHM_SLOTS: list[shared_memory.SharedMemory | None] = []
_VISION_SHM_SLOTS_IN_USE: bool = False
_VISION_SHM_STALE_NAMES: dict[str, int] = {}
_VISION_SHM_BYTES_INLINE_LIMIT = 4 * 1024 * 1024
_WORKER_OCR_CACHE: dict[tuple[str, int, bool, tuple[str, ...], bool, int], AppleVisionOCR] = {}
_WORKER_SHM_CACHE: dict[str, shared_memory.SharedMemory] = {}
_WORKER_SHM_CACHE_MAX = 16


def _destroy_shm(shm: shared_memory.SharedMemory | None) -> None:
    if shm is None:
        return
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


def _destroy_shm_slots(slots: list[shared_memory.SharedMemory | None]) -> None:
    for idx, shm in enumerate(slots):
        if shm is not None:
            slots[idx] = None
            _destroy_shm(shm)


def _close_worker_shm_cache() -> None:
    for name in list(_WORKER_SHM_CACHE.keys()):
        shm = _WORKER_SHM_CACHE.pop(name, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


atexit.register(_close_worker_shm_cache)


def _open_worker_shm(name: str) -> shared_memory.SharedMemory:
    shm = _WORKER_SHM_CACHE.get(name)
    if shm is not None:
        return shm
    try:
        shm = shared_memory.SharedMemory(name=name, create=False, track=False)
    except TypeError:
        shm = shared_memory.SharedMemory(name=name, create=False)
    while len(_WORKER_SHM_CACHE) >= _WORKER_SHM_CACHE_MAX:
        old_name = next(iter(_WORKER_SHM_CACHE))
        old_shm = _WORKER_SHM_CACHE.pop(old_name, None)
        if old_shm is not None:
            try:
                old_shm.close()
            except Exception:
                pass
    _WORKER_SHM_CACHE[name] = shm
    return shm


def _close_worker_shm_names(names: Sequence[str]) -> None:
    for name in names:
        shm = _WORKER_SHM_CACHE.pop(name, None)
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass


def _shutdown_vision_pool() -> None:
    global _VISION_POOL, _VISION_POOL_WORKERS, _VISION_SHM_SLOTS_IN_USE
    with _VISION_POOL_LOCK:
        proc_pool = _VISION_POOL
        _VISION_POOL = None
        _VISION_POOL_WORKERS = 0
        slots = list(_VISION_SHM_SLOTS)
        _VISION_SHM_SLOTS.clear()
        _VISION_SHM_STALE_NAMES.clear()
        _VISION_SHM_SLOTS_IN_USE = False
    if proc_pool is not None:
        try:
            proc_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    _destroy_shm_slots(slots)


atexit.register(_shutdown_vision_pool)


def _get_or_create_vision_pool(max_workers: int) -> ProcessPoolExecutor:
    global _VISION_POOL, _VISION_POOL_WORKERS
    req = max(1, int(max_workers))
    with _VISION_POOL_LOCK:
        pool = _VISION_POOL
        if (
            pool is not None
            and _VISION_POOL_WORKERS >= req
            and not bool(getattr(pool, "_broken", False))
            and not bool(getattr(pool, "_shutdown_thread", False))
        ):
            return pool
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        pool = _DEFAULT_PROCESS_POOL_EXECUTOR(max_workers=req)
        _VISION_POOL = pool
        _VISION_POOL_WORKERS = req
        return pool


def _ensure_shm_slot(
    slots: list[shared_memory.SharedMemory | None],
    slot_idx: int,
    min_size: int,
    stale_names: dict[str, int],
    n_workers: int,
) -> shared_memory.SharedMemory:
    needed = max(int(min_size), 1_048_576)
    cur = slots[slot_idx]
    if cur is not None and cur.size >= needed:
        return cur
    if cur is not None:
        stale_names[cur.name] = max(2, int(n_workers) * 2)
        slots[slot_idx] = None
        _destroy_shm(cur)
    shm = shared_memory.SharedMemory(create=True, size=needed)
    slots[slot_idx] = shm
    return shm


def _write_source_to_shm_slot(
    src: Any,
    slots: list[shared_memory.SharedMemory | None],
    slot_idx: int,
    stale_names: dict[str, int],
    n_workers: int,
) -> tuple[Any, bool]:
    """Serialize one source into a bounded `SharedMemory` slot (or tiny inline descriptor)."""
    if isinstance(src, (str, Path)):
        return ("path", str(Path(src).expanduser())), False
    if isinstance(src, (bytes, bytearray, memoryview)):
        nbytes = len(src)
        if nbytes <= _VISION_SHM_BYTES_INLINE_LIMIT:
            return ("bytes", bytes(src)), False
        shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
        mv = shm.buf[:nbytes]
        try:
            mv[:] = src
        finally:
            mv.release()
            del mv
        return ("shm_bytes", shm.name, nbytes), True
    if isinstance(src, np.ndarray):
        arr = np.asarray(src)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        nbytes = h * w * 3
        shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
        dst = np.ndarray((h, w, 3), dtype=np.uint8, buffer=shm.buf)
        try:
            np.copyto(dst, arr)
        finally:
            del dst
        return ("shm_rgb", shm.name, nbytes, w, h), True
    if isinstance(src, Image.Image):
        exif_orient = 1
        try:
            exif_orient = int(src.getexif().get(274, 1) or 1)
        except Exception:
            exif_orient = 1
        transposed = ImageOps.exif_transpose(src) if exif_orient != 1 else src
        rgb_im = ensure_rgb_white_background(transposed)
        try:
            w, h = int(rgb_im.width), int(rgb_im.height)
            nbytes = w * h * 3
            shm = _ensure_shm_slot(slots, slot_idx, nbytes, stale_names, n_workers)
            raw_rgb = rgb_im.tobytes()
            mv = shm.buf[:nbytes]
            try:
                mv[:] = raw_rgb
            finally:
                mv.release()
                del mv, raw_rgb
            return ("shm_rgb", shm.name, nbytes, w, h), True
        finally:
            if rgb_im is not transposed:
                rgb_im.close()
            if transposed is not src:
                transposed.close()
    raise TypeError(f"Unsupported Vision source type: {type(src).__name__}")


def _get_worker_ocr(
    level: str,
    bands: int,
    language_correction: bool,
    languages: tuple[str, ...],
    auto_orient: bool,
    min_long_edge: int,
) -> AppleVisionOCR:
    key = (str(level), int(bands), bool(language_correction), tuple(languages), bool(auto_orient), int(min_long_edge))
    ocr = _WORKER_OCR_CACHE.get(key)
    if ocr is None:
        ocr = AppleVisionOCR(
            level=level,
            bands=bands,
            language_correction=language_correction,
            languages=languages,
            auto_orient=auto_orient,
            min_long_edge=min_long_edge,
        )
        _WORKER_OCR_CACHE[key] = ocr
    return ocr


def _decode_bytes_to_rgb_white(raw_bytes: bytes) -> Image.Image:
    """Decode encoded image bytes with EXIF orientation and white-background transparency compositing."""
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as opened:
        transposed = ImageOps.exif_transpose(opened)
        rgb = ensure_rgb_white_background(transposed)
        out = rgb.copy() if rgb is opened else rgb
        if transposed is not opened and transposed is not rgb:
            transposed.close()
        return out


def _open_bytes_for_vision(
    ocr: AppleVisionOCR,
    raw_bytes: bytes,
    *,
    page_index: int,
    output_format: OutputFormat,
) -> OCRResult:
    with io.BytesIO(raw_bytes) as bio, Image.open(bio) as opened:
        transposed = ImageOps.exif_transpose(opened)
        pil_im = ensure_rgb_white_background(transposed)
        try:
            return ocr.recognize_image(pil_im, page_index=int(page_index), output_format=output_format)
        finally:
            if pil_im is not transposed:
                pil_im.close()
            if transposed is not opened:
                transposed.close()


def _recognize_vision_shm_item(
    args: tuple[str, int, bool, tuple[str, ...], bool, int, OutputFormat, int, Any, tuple[str, ...]],
) -> OCRResult:
    """Top-level picklable worker reading one page from `SharedMemory` with zero RGB pickling."""
    (
        level,
        bands,
        language_correction,
        languages,
        auto_orient,
        min_long_edge,
        output_format,
        page_idx,
        item,
        stale_names,
    ) = args
    if stale_names:
        _close_worker_shm_names(stale_names)
    ocr = _get_worker_ocr(level, bands, language_correction, languages, auto_orient, min_long_edge)
    kind = item[0]
    if kind == "shm_rgb":
        _, shm_name, nbytes, w, h = item
        shm = _open_worker_shm(shm_name)
        mv = shm.buf[: int(nbytes)]
        try:
            return ocr.recognize_rgb_buffer(mv, int(w), int(h), page_index=int(page_idx), output_format=output_format)
        finally:
            mv.release()
            del mv
    if kind == "shm_bytes":
        _, shm_name, nbytes = item
        shm = _open_worker_shm(shm_name)
        mv = shm.buf[: int(nbytes)]
        try:
            raw = bytes(mv)
        finally:
            mv.release()
            del mv
        return _open_bytes_for_vision(ocr, raw, page_index=int(page_idx), output_format=output_format)
    if kind == "bytes":
        _, raw = item
        return _open_bytes_for_vision(ocr, raw, page_index=int(page_idx), output_format=output_format)
    if kind == "path":
        _, path_str = item
        return ocr.recognize_image(path_str, page_index=int(page_idx), output_format=output_format)
    raise ValueError(f"Unsupported shared-memory Vision item kind: {kind!r}")


def _run_vision_batch_shm(
    pool: Any,
    vision: AppleVisionOCR,
    sources: Sequence[Any],
    page_indices: Sequence[int],
    *,
    output_format: OutputFormat,
    n_workers: int,
    persistent_slots: bool = True,
) -> list[OCRResult]:
    """Stream sources through `n_workers` bounded `SharedMemory` slots using `FIRST_COMPLETED`."""
    global _VISION_SHM_SLOTS_IN_USE
    use_global_slots = False
    if persistent_slots:
        with _VISION_POOL_LOCK:
            if not _VISION_SHM_SLOTS_IN_USE:
                _VISION_SHM_SLOTS_IN_USE = True
                use_global_slots = True
                while len(_VISION_SHM_SLOTS) < n_workers:
                    _VISION_SHM_SLOTS.append(None)
                slots = _VISION_SHM_SLOTS
                stale_names = _VISION_SHM_STALE_NAMES
            else:
                slots = [None] * n_workers
                stale_names = {}
    else:
        slots = [None] * n_workers
        stale_names = {}

    cfg = (
        str(vision.level),
        int(vision.bands),
        bool(vision.language_correction),
        tuple(vision.languages),
        bool(vision.auto_orient),
        int(vision.min_long_edge),
        output_format,
    )
    n_total = len(sources)
    ordered: list[OCRResult | None] = [None] * n_total
    free_slots = list(range(n_workers))
    in_flight: dict[Future[OCRResult], tuple[int, int | None]] = {}
    next_pos = 0

    try:
        while next_pos < n_total or in_flight:
            while next_pos < n_total and len(in_flight) < n_workers:
                slot_idx = free_slots.pop(0)
                item_desc, used_slot = _write_source_to_shm_slot(
                    sources[next_pos],
                    slots,
                    slot_idx,
                    stale_names,
                    n_workers,
                )
                if not used_slot:
                    free_slots.append(slot_idx)
                    bound_slot: int | None = None
                else:
                    bound_slot = slot_idx

                stale_tuple: tuple[str, ...] = ()
                if stale_names:
                    stale_tuple = tuple(stale_names.keys())
                    for sname in stale_tuple:
                        rem = stale_names[sname] - 1
                        if rem <= 0:
                            stale_names.pop(sname, None)
                        else:
                            stale_names[sname] = rem

                task = (*cfg, int(page_indices[next_pos]), item_desc, stale_tuple)
                fut = pool.submit(_recognize_vision_shm_item, task)
                in_flight[fut] = (next_pos, bound_slot)
                next_pos += 1

            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                orig_pos, bound_slot = in_flight.pop(fut)
                ordered[orig_pos] = fut.result()
                if bound_slot is not None:
                    free_slots.append(bound_slot)
    except BaseException:
        for fut in in_flight:
            fut.cancel()
        if in_flight:
            try:
                wait(in_flight.keys(), timeout=5.0)
            except Exception:
                pass
        _destroy_shm_slots(slots)
        if use_global_slots:
            with _VISION_POOL_LOCK:
                _VISION_SHM_SLOTS.clear()
                _VISION_SHM_STALE_NAMES.clear()
        raise
    finally:
        if use_global_slots:
            with _VISION_POOL_LOCK:
                _VISION_SHM_SLOTS_IN_USE = False
        else:
            _destroy_shm_slots(slots)

    return [r for r in ordered if r is not None]


def _estimate_source_pixels(src: Any) -> int:
    """Cheaply estimate pixel count (`W * H`) for parallel ANE triage routing."""
    if isinstance(src, Image.Image):
        return int(src.width) * int(src.height)
    if isinstance(src, np.ndarray):
        return (int(src.shape[0]) * int(src.shape[1])) if src.ndim >= 2 else 0
    if isinstance(src, (bytes, bytearray, memoryview)):
        try:
            with io.BytesIO(bytes(src)) as bio, Image.open(bio) as im:
                return int(im.width) * int(im.height)
        except Exception:
            return 0
    if isinstance(src, (str, Path)):
        try:
            with Image.open(Path(src).expanduser()) as im:
                return int(im.width) * int(im.height)
        except Exception:
            return 0
    return 0


def _recognize_vision_worker_chunk(
    args: tuple[str, int, bool, tuple[str, ...], bool, int, OutputFormat, list[tuple[int, Any]]],
) -> list[OCRResult]:
    """Top-level picklable worker running full `AppleVisionOCR.recognize_image` (no MLX import)."""
    level, bands, language_correction, languages, auto_orient, min_long_edge, output_format, chunk = args
    key = (str(level), int(bands), bool(language_correction), tuple(languages), bool(auto_orient), int(min_long_edge))
    ocr = _WORKER_OCR_CACHE.get(key)
    if ocr is None:
        ocr = AppleVisionOCR(
            level=level,
            bands=bands,
            language_correction=language_correction,
            languages=languages,
            auto_orient=auto_orient,
            min_long_edge=min_long_edge,
        )
        _WORKER_OCR_CACHE[key] = ocr
    results: list[OCRResult] = []
    for page_idx, item in chunk:
        if isinstance(item, tuple) and len(item) == 4 and item[0] == "rgb":
            _, raw_rgb, w, h = item
            pil_im = Image.frombytes("RGB", (int(w), int(h)), raw_rgb)
            try:
                results.append(ocr.recognize_image(pil_im, page_index=page_idx, output_format=output_format))
            finally:
                pil_im.close()
        elif isinstance(item, (bytes, bytearray, memoryview)):
            results.append(_open_bytes_for_vision(ocr, bytes(item), page_index=page_idx, output_format=output_format))
        else:
            results.append(ocr.recognize_image(item, page_index=page_idx, output_format=output_format))
    return results


def _default_vision_workers() -> int:
    """Cap ANE multiprocessing workers to `2` on <=28 GB Macs and `4` on >=36 GB hosts."""
    try:
        from fast_shared.hw_check import probe_host_hardware

        mem_gb = float(probe_host_hardware().get("mem_gb") or 24.0)
        return 2 if mem_gb <= 28.0 else 4
    except Exception:
        return 2


def run_vision_batch_parallel(
    vision: Any,
    sources: Sequence[str | Path | Image.Image | np.ndarray | bytes | bytearray | memoryview],
    page_indices: Sequence[int],
    *,
    output_format: OutputFormat,
    workers: int | None = None,
    min_batch: int = 4,
    min_total_pixels: int = 2_000_000,
    ipc_mode: Literal["shm", "pickle"] = "shm",
) -> list[OCRResult] | None:
    """Dispatch `>= min_batch` full-page Apple Vision requests across a reusable `ProcessPoolExecutor` using bounded `SharedMemory` slots, else `None`."""
    if ipc_mode not in ("shm", "pickle"):
        raise ValueError(f"Unsupported vision batch ipc_mode {ipc_mode!r}; expected 'shm' or 'pickle'")
    if len(sources) < min_batch:
        return None
    if not isinstance(vision, AppleVisionOCR):
        return None
    injected_engine = getattr(vision, "_engine", None)
    if injected_engine is not None and not isinstance(injected_engine, _NativeVisionRunner):
        return None
    if sum(_estimate_source_pixels(src) for src in sources) < min_total_pixels:
        return None

    for src in sources:
        if not isinstance(src, (str, Path, bytes, bytearray, memoryview, np.ndarray, Image.Image)):
            return None

    eff_workers = _default_vision_workers() if workers is None else int(workers)
    n_workers = max(1, min(eff_workers, len(sources)))
    if n_workers <= 1:
        return None

    use_legacy_pickle = (
        ipc_mode == "pickle"
        or ProcessPoolExecutor is not _STDLIB_PROCESS_POOL_EXECUTOR
        or _DEFAULT_PROCESS_POOL_EXECUTOR is not _STDLIB_PROCESS_POOL_EXECUTOR
    )

    if not use_legacy_pickle:
        try:
            pool = _get_or_create_vision_pool(n_workers)
            return _run_vision_batch_shm(
                pool,
                vision,
                sources,
                page_indices,
                output_format=output_format,
                n_workers=n_workers,
                persistent_slots=True,
            )
        except (OSError, PermissionError, RuntimeError):
            _shutdown_vision_pool()
            return None

    payloads: list[Any] = []
    for src in sources:
        if isinstance(src, (str, Path)):
            payloads.append(str(Path(src).expanduser()))
        elif isinstance(src, (bytes, bytearray, memoryview)):
            payloads.append(bytes(src))
        elif isinstance(src, np.ndarray):
            pil_im = load_image(src)
            try:
                payloads.append(("rgb", pil_im.tobytes(), int(pil_im.width), int(pil_im.height)))
            finally:
                pil_im.close()
        elif isinstance(src, Image.Image):
            transposed = ImageOps.exif_transpose(src)
            rgb_im = ensure_rgb_white_background(transposed)
            try:
                payloads.append(("rgb", rgb_im.tobytes(), int(rgb_im.width), int(rgb_im.height)))
            finally:
                if rgb_im is not transposed:
                    rgb_im.close()
                if transposed is not src:
                    transposed.close()
        else:
            return None

    indexed = list(zip((int(i) for i in page_indices), payloads))
    chunks = [indexed[w::n_workers] for w in range(n_workers)]
    tasks = [
        (
            str(vision.level),
            int(vision.bands),
            bool(vision.language_correction),
            tuple(vision.languages),
            bool(vision.auto_orient),
            int(vision.min_long_edge),
            output_format,
            chunk,
        )
        for chunk in chunks
        if chunk
    ]
    try:
        if ProcessPoolExecutor is not _DEFAULT_PROCESS_POOL_EXECUTOR:
            with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
                chunk_results = list(pool.map(_recognize_vision_worker_chunk, tasks))
        else:
            pool = _get_or_create_vision_pool(len(tasks))
            chunk_results = list(pool.map(_recognize_vision_worker_chunk, tasks))
    except (OSError, PermissionError, RuntimeError):
        _shutdown_vision_pool()
        return None

    ordered: list[OCRResult | None] = [None] * len(payloads)
    for worker_idx, res_list in enumerate(chunk_results):
        for local_i, res in enumerate(res_list):
            orig_pos = worker_idx + local_i * n_workers
            ordered[orig_pos] = res
    return [r for r in ordered if r is not None]


def _is_likely_native_heading(line: str, *, prev_blank: bool, next_blank: bool) -> bool:
    if not line or len(line) > 80 or line[-1] in ".,;":
        return False
    if _NATIVE_BULLET_RE.match(line) or _NATIVE_ATX_RE.match(line):
        return False
    alpha_count = sum(1 for c in line if c.isalpha())
    if alpha_count < 3:
        return False
    is_all_caps = line.isupper() and alpha_count >= 4
    if is_all_caps and (prev_blank or next_blank):
        return True
    if prev_blank and next_blank and len(line) <= 65:
        words = line.split()
        if 1 <= len(words) <= 9:
            return True
    return False


def _format_native_pdf_markdown(raw_text: str, *, table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE) -> str:
    """Apply lightweight heading, list, de-hyphenation, and paragraph preservation to native PDF text."""
    text = strip_invisible(raw_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""

    raw_lines = [ln.rstrip() for ln in text.split("\n")]
    blocks: list[list[str]] = []
    para_buf: list[str] = []
    heading_count = 0

    def _flush_para() -> None:
        if not para_buf:
            return
        joined = ""
        for frag in para_buf:
            if joined.endswith("-") and frag and frag[0].islower():
                joined = joined[:-1] + frag
            elif joined:
                joined = joined + " " + frag
            else:
                joined = frag
        blocks.append([joined])
        para_buf.clear()

    n = len(raw_lines)
    for idx, raw_ln in enumerate(raw_lines):
        stripped = " ".join(raw_ln.split())
        if not stripped:
            _flush_para()
            continue

        prev_blank = idx == 0 or not raw_lines[idx - 1].strip()
        next_blank = idx + 1 == n or not raw_lines[idx + 1].strip()

        if _NATIVE_ATX_RE.match(stripped):
            _flush_para()
            blocks.append([stripped])
            heading_count += 1
        elif _NATIVE_BULLET_RE.match(stripped):
            _flush_para()
            norm_item = re.sub(r"^[•·*]\s+", "- ", stripped)
            blocks.append([norm_item])
        elif _is_standalone_page_number_line(stripped):
            _flush_para()
            blocks.append([stripped])
        elif _is_likely_native_heading(stripped, prev_blank=prev_blank, next_blank=next_blank):
            _flush_para()
            prefix = "#" if heading_count == 0 and not blocks else "##"
            blocks.append([f"{prefix} {stripped}"])
            heading_count += 1
        else:
            para_buf.append(stripped)

    _flush_para()

    out_lines: list[str] = []
    for idx, blk in enumerate(blocks):
        if idx > 0:
            if (
                len(blk) == 1
                and len(blocks[idx - 1]) == 1
                and _NATIVE_BULLET_RE.match(blk[0])
                and _NATIVE_BULLET_RE.match(blocks[idx - 1][0])
            ):
                pass
            else:
                out_lines.append("")
        out_lines.extend(blk)
    return canonicalize_markdown("\n".join(out_lines), table_mode=table_mode)


def _has_multi_column_native_lines(lines: Sequence[OCRLine]) -> bool:
    """Return True when sanitized native lines exhibit a genuine multi-column layout."""
    if len(lines) < 4:
        return False
    heights = [ln.box.height for ln in lines if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    if _band_delimited_two_column_order(lines, med_h) is not None:
        return True
    split_x = _find_vertical_gutter(lines, min_gutter=0.03)
    if split_x is not None:
        left = [ln for ln in lines if ln.box.x1 <= split_x + 0.005]
        right = [ln for ln in lines if ln.box.x0 >= split_x - 0.005]
        if len(left) >= 2 and len(right) >= 2 and len(left) + len(right) == len(lines):
            return True
    return False


def _reconstruct_ordered_native_text(lines: Sequence[OCRLine]) -> str:
    """Join already reading-ordered native lines with blank breaks on column jumps, spanning transitions, and gaps."""
    ordered = list(lines)
    if not ordered:
        return ""
    heights = [ln.box.height for ln in ordered if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    out_lines: list[str] = []
    prev: OCRLine | None = None
    for ln in ordered:
        txt = " ".join(strip_invisible(ln.text).split())
        if not txt:
            continue
        if prev is not None:
            jumped_col = (ln.box.y0 + 0.05 < prev.box.y0) or (
                (prev.box.x1 <= 0.53 and ln.box.x0 >= 0.47)
                or (prev.box.x0 >= 0.47 and ln.box.x1 <= 0.53)
            )
            prev_span = prev.box.x0 < 0.47 and prev.box.x1 > 0.53
            cur_span = ln.box.x0 < 0.47 and ln.box.x1 > 0.53
            gap_y = ln.box.y0 - prev.box.y1
            if jumped_col or prev_span != cur_span or gap_y > max(0.012, med_h * 1.15):
                out_lines.append("")
        out_lines.append(txt)
        prev = ln
    return "\n".join(out_lines)


def _is_clean_two_column_native_prose(
    page: RenderedPDFPage,
    native_pa: PageAnalysis | None,
    *,
    native_reasons: frozenset[str] | None = None,
) -> bool:
    """Return True iff a born-digital page is clean 2-column narrative prose safe for Tier-0 native bypass."""
    if page.image_count != 0 or native_pa is None or not page.lines:
        return False
    if int(getattr(page, "form_widget_count", 0) or 0) != 0:
        return False
    reasons = (
        _normalize_escalation_reasons(getattr(native_pa, "escalation_reasons", None))
        if native_reasons is None
        else native_reasons
    )
    if not reasons or not reasons.issubset(_ALLOWED_TWO_COL_NATIVE_REASONS):
        return False
    if native_pa.digit_ratio >= 0.15:
        return False
    if not check_text_hygiene(page.native_text, min_alpha_chars=1).is_usable:
        return False

    clean_lines = _sanitize_lines_for_order(page.lines)
    if len(clean_lines) < 6:
        return False
    if sum(1 for ln in clean_lines if _DOT_LEADER_RE.search(ln.text)) >= 3:
        return False
    heights = [ln.box.height for ln in clean_lines if ln.box.height > 0.0]
    med_h = float(np.median(heights)) if heights else 0.015
    if _band_delimited_two_column_order(clean_lines, med_h) is None:
        return False

    rows = _group_visual_rows(clean_lines, med_h)
    if any(_row_is_formula_like(row) for row in rows):
        return False

    _top_hdr, body_lines, _bot_ftr = _peel_margin_three_cell_edge_rows(clean_lines, med_h)
    left = [ln for ln in body_lines if ln.box.x1 <= 0.53 and ln.box.x0 < 0.47]
    right = [ln for ln in body_lines if ln.box.x0 >= 0.47 and ln.box.x1 > 0.53]
    left_prose = sum(1 for ln in left if _is_narrative_prose_line(ln))
    right_prose = sum(1 for ln in right if _is_narrative_prose_line(ln))

    # Preserve existing compact 2-column born-digital prose bypass (strictly `two_column_layout`).
    if reasons == {"two_column_layout"} and native_pa.currency_hits <= 2:
        table_rows = sum(1 for row in rows if _row_is_table_like(row))
        if (
            table_rows < 2
            and len(left) >= 3
            and len(right) >= 3
            and left_prose >= 3
            and right_prose >= 3
            and left_prose * 2 >= len(left)
            and right_prose * 2 >= len(right)
        ):
            return True

    # Body-band 2-column born-digital prose path (fs-42jv): handles clean vector-free 2-col prose
    # where a 3-part running header/footer inflates `estimated_columns` to 3 (`multi_column_table`)
    # and/or small born-digital typography triggers `tiny_font_scan`.
    if page.path_count > 10 or native_pa.currency_hits > 4:
        return False
    if len(clean_lines) < 16 or len(rows) < 10:
        return False
    if _row_separated_cell_count(rows[0]) >= 3 and max(ln.box.y1 for ln in rows[0]) > 0.15:
        return False
    if _row_separated_cell_count(rows[-1]) >= 3 and min(ln.box.y0 for ln in rows[-1]) < 0.85:
        return False
    interior_rows = rows[1:-1]
    if not interior_rows or any(_row_separated_cell_count(row) >= 3 for row in interior_rows):
        return False
    if sum(1 for row in interior_rows if _row_separated_cell_count(row) == 2) < 10:
        return False
    interior_table_rows = sum(1 for row in interior_rows if _row_is_table_like(row))
    if interior_table_rows > 4 or (interior_table_rows / float(len(interior_rows))) > 0.25:
        return False
    if len(left) < 8 or len(right) < 8 or left_prose < 6 or right_prose < 6:
        return False
    return (left_prose / float(len(left))) >= 0.65 and (right_prose / float(len(right))) >= 0.65


def _merge_vision_prepass_timing(result: OCRResult, vision_result: OCRResult | None) -> OCRResult:
    """Fold ANE Vision pre-analysis latency into an escalated VLM `OCRResult` if not already counted."""
    if vision_result is None:
        return result
    vis_ms = float(vision_result.timings.apple_vision_ms)
    if vis_ms <= 0.0 or result.timings.apple_vision_ms > 0.0:
        return result
    updated_timings = replace(
        result.timings,
        apple_vision_ms=vis_ms,
        total_ms=float(result.timings.total_ms) + vis_ms,
    )
    return replace(result, timings=updated_timings)


class AutoOCRPipeline:
    """Hybrid OCR router combining native PDF text bypass, ANE Apple Vision, and lazy Qwen3.5 VLM escalation."""

    def __init__(
        self,
        backend: OCRBackend = "auto",
        output_format: OutputFormat = "markdown",
        table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
        strict_markdown_grammar: bool = False,
        zoom_recover: ZoomRecoverMode = False,
        model_path: str | Path | None = None,
        bands: int | None = None,
        level: str = "accurate",
        language_correction: bool | None = None,
        crop_margins: bool = True,
        auto_orient: bool = True,
        adaptive_resolution: bool = True,
        deskew: bool | str = "auto",
        region_routing: bool = False,
        speculative: SpeculativeMode = "auto",
        vocab_size: int | None = None,
        vit_quant_bits: int | None = None,
        vision_ocr: Any | None = None,
        ovis_engine: Any | None = None,
        draft_k: int = 4,
        cross_page_suffix: bool = True,
        languages: tuple[str, ...] = ("en-US",),
        max_tokens: int = 8192,
        loop_breaker: bool = False,
        auto_loop_recover: bool = True,
        strip_headers_footers: bool = True,
        normalize_faded_scans: bool = True,
        continue_on_truncation: bool = False,
        memory_limit_gb: float | None = None,
        cache_limit_gb: float | None = None,
        kv_i8: bool | str | None = None,
        gdn_state_mode: str | None = None,
        drop_white_patches: bool | None = None,
        latin_only: bool | None = None,
        low_confidence_escape: bool | None = None,
        confidence_escalate_dpi: int | None = None,
        confidence_escalate_threshold: float = -0.15,
        confidence_escalate_min_window_margin: float | None = DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        confidence_escalate_word_disagree: float | None = None,
        detect_packets: bool = False,
        escalate_qwen4: bool = False,
        qwen4_model_dir: str | Path | None = None,
        qwen4_low_conf_threshold: float = 0.08,
        qwen4_mean_margin_threshold: float = 7.0,
        qwen4_min_window_margin_threshold: float | None = DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        qwen4_word_disagree_threshold: float | None = None,
        qwen4_engine_factory: Any | None = None,
        target_unescalated_risk: float | None = None,
        conformal_calibration_path: str | Path | None = None,
        conformal_guarantee: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
        conformal_delta: float = DEFAULT_CONFORMAL_DELTA,
        conformal_grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
        prompt_first: bool = False,
    ) -> None:
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}")
        if output_format not in _VALID_OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output_format {output_format!r}; expected one of {sorted(_VALID_OUTPUT_FORMATS)}")
        if table_mode not in _VALID_TABLE_MODES:
            raise ValueError(f"Unsupported table_mode {table_mode!r}; expected one of {sorted(_VALID_TABLE_MODES)}")
        if speculative not in _VALID_SPECULATIVE_MODES:
            raise ValueError(f"Unsupported speculative mode {speculative!r}; expected one of {sorted(_VALID_SPECULATIVE_MODES)}")
        if level not in _VALID_LEVELS:
            raise ValueError(f"Unsupported Apple Vision level {level!r}; expected one of {sorted(_VALID_LEVELS)}")

        # P3 receipt: `bands=3` + `language_correction=False` catches tight/multi-column tables & gives 98.6% rotated ledger tokens for auto escalation;
        # standalone `apple-vision` keeps `bands=1` + `language_correction=True` for fast clean reading.
        eff_bands = (3 if backend == "auto" else 1) if bands is None else max(1, int(bands))
        eff_lc = (False if backend == "auto" else True) if language_correction is None else bool(language_correction)

        self.backend: OCRBackend = backend
        self.output_format: OutputFormat = output_format
        self.table_mode: MarkdownTableMode = table_mode
        self.strict_markdown_grammar: bool = bool(strict_markdown_grammar)
        self.zoom_recover: ZoomRecoverMode = coerce_zoom_recover_setting(zoom_recover)
        self.model_path: str | Path | None = model_path
        self.bands: int = eff_bands
        self.level: str = level
        self.language_correction: bool = eff_lc
        self.crop_margins: bool = bool(crop_margins)
        self.auto_orient: bool = bool(auto_orient)
        self.adaptive_resolution: bool = bool(adaptive_resolution)
        self.deskew: str = normalize_deskew_mode(deskew)
        self.region_routing: bool = bool(region_routing)
        self.speculative: SpeculativeMode = speculative
        self.vocab_size: int | None = vocab_size
        self.vit_quant_bits: int | None = vit_quant_bits
        self.draft_k: int = max(1, int(draft_k))
        self.cross_page_suffix: bool = bool(cross_page_suffix)
        self._active_pdf_doc_scope: bool = False
        self.languages: tuple[str, ...] = tuple(languages)
        self.max_tokens: int = max(1, int(max_tokens))
        self.loop_breaker: bool = bool(loop_breaker)
        self.auto_loop_recover: bool = bool(auto_loop_recover)
        self.strip_headers_footers: bool = bool(strip_headers_footers)
        self.normalize_faded_scans: bool = bool(normalize_faded_scans)
        self.continue_on_truncation: bool = bool(continue_on_truncation)
        self.memory_limit_gb: float | None = memory_limit_gb
        self.cache_limit_gb: float | None = cache_limit_gb
        self.kv_i8: bool | str | None = kv_i8
        self.gdn_state_mode: str | None = gdn_state_mode
        self.drop_white_patches: bool | None = drop_white_patches
        self.latin_only: bool | None = latin_only
        self.low_confidence_escape: bool | None = low_confidence_escape
        self.confidence_escalate_dpi: int | None = (
            int(confidence_escalate_dpi)
            if (confidence_escalate_dpi is not None and int(confidence_escalate_dpi) > 0)
            else None
        )
        self.confidence_escalate_threshold: float = float(confidence_escalate_threshold)
        self.confidence_escalate_min_window_margin: float | None = (
            float(confidence_escalate_min_window_margin)
            if confidence_escalate_min_window_margin is not None
            else None
        )
        self.confidence_escalate_word_disagree: float | None = (
            float(confidence_escalate_word_disagree)
            if confidence_escalate_word_disagree is not None
            else None
        )
        self.detect_packets: bool = bool(detect_packets)
        self.escalate_qwen4: bool = bool(escalate_qwen4)
        self.qwen4_model_dir: str | Path | None = qwen4_model_dir
        self.qwen4_low_conf_threshold: float = float(qwen4_low_conf_threshold)
        self.qwen4_mean_margin_threshold: float = float(qwen4_mean_margin_threshold)
        self.qwen4_min_window_margin_threshold: float | None = (
            float(qwen4_min_window_margin_threshold)
            if qwen4_min_window_margin_threshold is not None
            else None
        )
        self.qwen4_word_disagree_threshold: float | None = (
            float(qwen4_word_disagree_threshold)
            if qwen4_word_disagree_threshold is not None
            else None
        )
        self._qwen4_engine_factory: Any | None = qwen4_engine_factory
        eff_conformal_guarantee = validate_conformal_guarantee_type(conformal_guarantee)
        eff_conformal_delta = validate_conformal_delta(conformal_delta)
        eff_conformal_grid_size = validate_conformal_grid_size(conformal_grid_size)
        if conformal_calibration_path is not None and target_unescalated_risk is None:
            raise ValueError(
                "conformal_calibration_path requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_guarantee != DEFAULT_CONFORMAL_GUARANTEE_TYPE and target_unescalated_risk is None:
            raise ValueError(
                "conformal_guarantee requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_delta != DEFAULT_CONFORMAL_DELTA and target_unescalated_risk is None:
            raise ValueError(
                "conformal_delta requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_grid_size != DEFAULT_CONFORMAL_GRID_SIZE and target_unescalated_risk is None:
            raise ValueError(
                "conformal_grid_size requires target_unescalated_risk (CLI: --max-error-rate) to be set."
            )
        if eff_conformal_delta != DEFAULT_CONFORMAL_DELTA and eff_conformal_guarantee == "marginal_split_crc":
            raise ValueError(
                "conformal_delta requires conformal_guarantee='pac_conditional_rcps' or 'pac_conditional_dkw'."
            )
        if eff_conformal_grid_size != DEFAULT_CONFORMAL_GRID_SIZE and eff_conformal_guarantee != "pac_conditional_rcps":
            raise ValueError(
                "conformal_grid_size is only valid when conformal_guarantee='pac_conditional_rcps'."
            )
        self.target_unescalated_risk: float | None = None
        self.conformal_calibration_path: Path | None = (
            Path(conformal_calibration_path).expanduser() if conformal_calibration_path is not None else None
        )
        self.conformal_guarantee: ConformalGuaranteeType = eff_conformal_guarantee
        self.conformal_delta: float = eff_conformal_delta
        self.conformal_grid_size: int = eff_conformal_grid_size
        self.conformal_escalation_rule: ConformalEscalationRule | None = None
        if target_unescalated_risk is not None:
            rule = calibrate_conformal_escalation(
                target_unescalated_risk,
                calibration_path=self.conformal_calibration_path,
                guarantee_type=self.conformal_guarantee,
                delta=self.conformal_delta,
                grid_size=self.conformal_grid_size,
            )
            self.target_unescalated_risk = rule.alpha
            self.conformal_escalation_rule = rule
            self.qwen4_min_window_margin_threshold = rule.min_window_margin_cutoff
            self.confidence_escalate_min_window_margin = rule.min_window_margin_cutoff
        self.prompt_first: bool = bool(prompt_first)
        self.last_qwen4_escalation_summary: dict[str, Any] | None = None
        self.last_conformal_escalation_summary: dict[str, Any] | None = None

        self._vision: Any | None = vision_ocr
        self._ovis: Any | None = ovis_engine

    def _release_ovis_engine(self) -> None:
        """Close and drop the cached OvisOCR engine before sequential Qwen4 VLM handoff (24 GB safe)."""
        ovis = getattr(self, "_ovis", None)
        if ovis is not None:
            close_fn = getattr(ovis, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self._ovis = None

    def _maybe_clear_mlx_cache(self) -> None:
        if self._qwen4_engine_factory is None or "mlx.core" in sys.modules:
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass

    def _run_conformal_escalation_and_qwen4(
        self,
        results: list[OCRResult],
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        """Evaluate Split-CRC (`fs-m03c`) decisions and optionally hand off flagged pages to Qwen4 (`fs-xtav`)."""
        rule = self.conformal_escalation_rule
        if rule is None or not results:
            return results

        if self.escalate_qwen4 and len(results) != len(sources):
            raise ValueError(
                f"results ({len(results)}) and sources ({len(sources)}) must have the same length"
            )
        if vision_texts is not None and len(vision_texts) != len(results):
            raise ValueError(
                f"vision_texts ({len(vision_texts)}) and results ({len(results)}) must have the same length"
            )

        # Evaluate Split-CRC on every page (`region_routing` / `hybrid_native` results lacking
        # page-level `logprob_confidence` fail closed by design to preserve risk control).
        annotated: list[OCRResult] = []
        flagged: list[tuple[int, str]] = []
        ovis_pages = 0
        for idx, res in enumerate(results):
            dec = rule.evaluate_result(res)
            if dec.evaluated:
                ovis_pages += 1
                meta = dict(res.metadata)
                meta["conformal_escalation"] = dec.to_dict()
                res = replace(res, metadata=meta)
            annotated.append(res)
            if dec.should_escalate:
                flagged.append((idx, dec.reason))

        summary: dict[str, Any] = {
            "total_pages": len(annotated),
            "ovis_pages": ovis_pages,
            "escalated_count": len(flagged),
            "escalated_indices": [i for i, _ in flagged],
            "reasons": {i: r for i, r in flagged},
            "conformal": rule.summary_dict(),
        }
        self.last_conformal_escalation_summary = summary

        if not self.escalate_qwen4:
            return annotated

        if not flagged:
            self.last_qwen4_escalation_summary = dict(summary)
            return annotated

        self._release_ovis_engine()
        self._maybe_clear_mlx_cache()

        engine_factory = self._qwen4_engine_factory
        if engine_factory is None:
            from fast_qwen4.engine import FastQwen4Engine

            engine_factory = FastQwen4Engine

        if self._qwen4_engine_factory is None or "fast_qwen4.vision" in sys.modules:
            try:
                from fast_qwen4.vision import QWEN4_OCR_PROMPT

                prompt = QWEN4_OCR_PROMPT
            except ImportError:
                prompt = _DEFAULT_QWEN4_OCR_PROMPT
        else:
            prompt = _DEFAULT_QWEN4_OCR_PROMPT

        eff_batch = 4
        max_tokens = min(self.max_tokens, 4096)
        max_pixels = 2_097_152
        merged = list(annotated)
        owned_imgs: list[Image.Image] = []
        try:
            with engine_factory(self.qwen4_model_dir, load_vision=True, load_mtp=False) as q4_eng:
                flagged_imgs: list[Image.Image] = []
                flagged_rots: list[int] = []
                for idx, _ in flagged:
                    src = sources[idx]
                    if isinstance(src, np.ndarray):
                        pil_img = Image.fromarray(src).convert("RGB")
                        owned_imgs.append(pil_img)
                    elif isinstance(src, Image.Image):
                        pil_img = src
                    else:
                        with Image.open(src) as opened:
                            pil_img = opened.convert("RGB")
                        owned_imgs.append(pil_img)
                    rot_cw = int(getattr(merged[idx], "rotation_applied_cw", 0) or 0) % 360
                    if rot_cw in (90, 180, 270):
                        pil_img = rotate_image_cw(pil_img, rot_cw)
                        owned_imgs.append(pil_img)
                    flagged_imgs.append(pil_img)
                    flagged_rots.append(rot_cw)

                batch_fn = getattr(q4_eng, "ocr_images_batch", None)
                use_batched = len(flagged) > 1 and eff_batch > 1 and callable(batch_fn)
                summary["batched"] = bool(use_batched)
                summary["batch_size"] = min(eff_batch, len(flagged)) if use_batched else 1
                summary["shared_prompt"] = str(prompt)

                if use_batched:
                    gens = list(
                        batch_fn(
                            flagged_imgs,
                            prompt=prompt,
                            max_tokens=max_tokens,
                            max_pixels=max_pixels,
                            speculative=False,
                            loop_abort=False,
                            batch_size=eff_batch,
                            prompt_first=True,
                        )
                    )
                else:
                    gens = [
                        q4_eng.ocr_image(
                            pil_img,
                            prompt=prompt,
                            max_tokens=max_tokens,
                            max_pixels=max_pixels,
                            speculative=False,
                            loop_abort=False,
                        )
                        for pil_img in flagged_imgs
                    ]

                for (idx, reason), rot_cw, gen in zip(flagged, flagged_rots, gens):
                    orig = merged[idx]
                    new_meta = dict(orig.metadata)
                    new_meta["qwen4_vlm_escalation"] = {
                        "escalated": True,
                        "batched": bool(use_batched),
                        "reason": reason,
                        "rotation_applied_cw": int(rot_cw),
                        "model": getattr(q4_eng, "model_name", "fast-qwen4"),
                        "prompt_tokens": int(getattr(gen, "prompt_tokens", 0)),
                        "completion_tokens": int(getattr(gen, "completion_tokens", 0)),
                        "finish_reason": getattr(gen, "finish_reason", "stop"),
                        "mtp_stats": getattr(q4_eng, "last_mtp_stats", None),
                    }
                    replace_kw: dict[str, Any] = {
                        "text": gen.text,
                        "raw_text": gen.text,
                        "backend_used": f"qwen4_vlm:{getattr(q4_eng, 'model_name', 'fast-qwen4')}",
                        "finish_reason": getattr(gen, "finish_reason", "stop"),
                        "metadata": new_meta,
                    }
                    if orig.output_format == "markdown":
                        replace_kw["markdown_validation"] = validate_markdown(
                            gen.text,
                            allow_html_tables=(orig.table_mode in ("html", "hybrid")),
                        )
                    else:
                        replace_kw["markdown_validation"] = None
                    merged[idx] = replace(orig, **replace_kw)
        finally:
            for im in owned_imgs:
                try:
                    im.close()
                except Exception:
                    pass
            self._maybe_clear_mlx_cache()

        self.last_qwen4_escalation_summary = dict(summary)
        return merged

    def _maybe_escalate_qwen4_pages(
        self,
        results: list[OCRResult],
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        vision_texts: Sequence[str | None] | None = None,
    ) -> list[OCRResult]:
        """Opt-in sequential hard-page escalation via `fast_qwen4.vision.escalate_flagged_ocr_pages` (`fs-xtav`)."""
        if not results:
            return results
        if self.conformal_escalation_rule is not None:
            return self._run_conformal_escalation_and_qwen4(
                results,
                sources,
                vision_texts=vision_texts,
            )
        if not self.escalate_qwen4:
            return results
        from fast_qwen4.vision import escalate_flagged_ocr_pages

        pil_or_paths: list[Any] = [
            (Image.fromarray(s).convert("RGB") if isinstance(s, np.ndarray) else s)
            for s in sources
        ]
        merged, summary = escalate_flagged_ocr_pages(
            results,
            pil_or_paths,
            model_dir=self.qwen4_model_dir,
            release_ovis_fn=self._release_ovis_engine,
            engine_factory=self._qwen4_engine_factory,
            low_conf_threshold=self.qwen4_low_conf_threshold,
            mean_margin_threshold=self.qwen4_mean_margin_threshold,
            min_window_margin_threshold=self.qwen4_min_window_margin_threshold,
            vision_texts=vision_texts,
            word_disagree_threshold=self.qwen4_word_disagree_threshold,
            max_tokens=min(self.max_tokens, 4096),
        )
        self.last_qwen4_escalation_summary = summary
        return merged

    def _get_vision_ocr(self) -> Any:
        if self._vision is None:
            self._vision = AppleVisionOCR(
                level=self.level,
                bands=self.bands,
                language_correction=self.language_correction,
                languages=self.languages,
                auto_orient=self.auto_orient,
            )
        return self._vision

    def _get_ovis_engine(self) -> Any:
        if self._ovis is None:
            from .ovis_engine import FastOvisOCREngine

            sig = inspect.signature(FastOvisOCREngine.__init__)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            candidates: dict[str, Any] = {
                "model_path": self.model_path,
                "output_format": self.output_format,
                "table_mode": self.table_mode,
                "strict_markdown_grammar": self.strict_markdown_grammar,
                "zoom_recover": self.zoom_recover,
                "crop_margins": self.crop_margins,
                "auto_orient": self.auto_orient,
                "adaptive_resolution": self.adaptive_resolution,
                "deskew": self.deskew,
                "speculative": self.speculative,
                "vocab_size": self.vocab_size,
                "vit_quant_bits": self.vit_quant_bits,
                "draft_k": self.draft_k,
                "cross_page_suffix": self.cross_page_suffix,
                "max_tokens": self.max_tokens,
                "loop_breaker": self.loop_breaker,
                "auto_loop_recover": self.auto_loop_recover,
                "strip_headers_footers": self.strip_headers_footers,
                "normalize_faded_scans": self.normalize_faded_scans,
                "continue_on_truncation": self.continue_on_truncation,
                "memory_limit_gb": self.memory_limit_gb,
                "cache_limit_gb": self.cache_limit_gb,
                "kv_i8": self.kv_i8,
                "gdn_state_mode": self.gdn_state_mode,
                "drop_white_patches": self.drop_white_patches,
                "latin_only": self.latin_only,
                "low_confidence_escape": self.low_confidence_escape,
                "prompt_first": self.prompt_first,
            }
            if not has_var_kw:
                if "model_path" not in params and "model_dir" in params:
                    candidates["model_dir"] = candidates.pop("model_path")
                if "draft_k" not in params and "max_draft_k" in params:
                    candidates["max_draft_k"] = candidates.pop("draft_k")
                if "speculative" not in params and "speculative_mode" in params:
                    candidates["speculative_mode"] = candidates.pop("speculative")
                filtered = {k: v for k, v in candidates.items() if k in params and (v is not None or params[k].default is inspect.Parameter.empty)}
            else:
                filtered = {k: v for k, v in candidates.items() if v is not None}
            self._ovis = FastOvisOCREngine(**filtered)
            if getattr(self, "_active_pdf_doc_scope", False) and self.cross_page_suffix:
                begin_fn = getattr(self._ovis, "begin_document", None)
                if callable(begin_fn):
                    begin_fn(reset=True)
        return self._ovis

    @contextmanager
    def _ovis_document_suffix_scope(self) -> Iterator[None]:
        """Per-PDF document suffix-tree scope (zero eager VLM load; always resets on PDF exit)."""
        if not getattr(self, "cross_page_suffix", True):
            yield
            return
        if getattr(self, "_active_pdf_doc_scope", False):
            yield
            return
        self._active_pdf_doc_scope = True
        ovis = getattr(self, "_ovis", None)
        if ovis is not None:
            begin_fn = getattr(ovis, "begin_document", None)
            if callable(begin_fn):
                begin_fn(reset=True)
        try:
            yield
        finally:
            self._active_pdf_doc_scope = False
            ovis_end = getattr(self, "_ovis", None)
            if ovis_end is not None:
                reset_fn = getattr(ovis_end, "reset_document_suffix_tree", None)
                if callable(reset_fn):
                    reset_fn()

    def _maybe_deskew_source(
        self,
        source: str | Path | Image.Image | np.ndarray,
    ) -> tuple[str | Path | Image.Image | np.ndarray, dict[str, Any] | None]:
        if self.deskew == "off":
            return source, None
        try:
            warped, info = deskew_document_image(source, mode=self.deskew)
            if info.get("applied"):
                return warped, info
            return (source, info) if self.deskew == "on" else (source, None)
        except Exception:
            return (source, {"applied": False, "reason": "deskew_error"}) if self.deskew == "on" else (source, None)

    def _maybe_normalize_faded_source(
        self,
        source: str | Path | Image.Image | np.ndarray,
    ) -> tuple[str | Path | Image.Image | np.ndarray, dict[str, Any] | None]:
        if not self.normalize_faded_scans:
            return source, None
        try:
            norm_img, info = normalize_faded_scan_image(source)
            if info is not None and info.get("applied"):
                return norm_img, info
            return source, None
        except Exception:
            return source, None

    def _run_vision_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int,
        output_format: OutputFormat,
        apply_deskew: bool = True,
    ) -> OCRResult:
        eff_src, deskew_info = self._maybe_deskew_source(source) if apply_deskew else (source, None)
        eff_src, norm_info = self._maybe_normalize_faded_source(eff_src)
        vision = self._get_vision_ocr()
        fn = getattr(vision, "recognize_image", None)
        if fn is None:
            fn = getattr(vision, "ocr_image", None)
        if fn is None:
            raise TypeError("Injected `vision_ocr` must provide `recognize_image` or `ocr_image`")
        kw = _filter_accepted_kwargs(
            fn,
            {
                "page_index": int(page_index),
                "output_format": output_format,
            },
        )
        res = fn(eff_src, **kw)
        if deskew_info is not None or norm_info is not None:
            meta = dict(res.metadata)
            if deskew_info is not None:
                meta["deskew"] = deskew_info
            if norm_info is not None:
                meta["faded_scan_normalized"] = norm_info
            res = replace(res, metadata=meta)
        return res

    def _run_ovis_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        pre_analysis: OCRResult | None = None,
        native_pdf_text: str | None = None,
        deskew_override: bool | None = None,
        crop_margins_override: bool | None = None,
        adaptive_resolution_override: bool | None = None,
    ) -> OCRResult:
        ovis = self._get_ovis_engine()
        fn = getattr(ovis, "ocr_image", None)
        if fn is None:
            fn = getattr(ovis, "recognize_image", None)
        if fn is None:
            raise TypeError("`ovis_engine` must provide `ocr_image` or `recognize_image`")
        candidates: dict[str, Any] = {
            "page_index": int(page_index),
            "output_format": output_format,
            "table_mode": table_mode,
            "strict_markdown_grammar": self.strict_markdown_grammar,
            "zoom_recover": self.zoom_recover,
            "crop_margins": self.crop_margins if crop_margins_override is None else bool(crop_margins_override),
            "auto_orient": self.auto_orient,
            "adaptive_resolution": (
                self.adaptive_resolution
                if adaptive_resolution_override is None
                else bool(adaptive_resolution_override)
            ),
            "deskew": self.deskew if deskew_override is None else bool(deskew_override),
            "speculative": self.speculative,
            "draft_k": self.draft_k,
            "max_tokens": self.max_tokens,
            "strip_headers_footers": self.strip_headers_footers,
            "normalize_faded_scans": self.normalize_faded_scans,
            "continue_on_truncation": self.continue_on_truncation,
        }
        if (
            self.confidence_escalate_dpi is not None
            or self.escalate_qwen4
            or self.conformal_escalation_rule is not None
        ):
            candidates["collect_logprob_confidence"] = True
        if pre_analysis is not None:
            candidates["pre_analysis"] = pre_analysis
        if native_pdf_text:
            candidates["native_pdf_text"] = native_pdf_text
        kw = _filter_accepted_kwargs(fn, candidates)
        res = fn(source, **kw)
        return _merge_vision_prepass_timing(res, pre_analysis)

    def _run_vision_batch(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        page_indices: Sequence[int],
        *,
        output_format: OutputFormat,
        apply_deskew: bool = True,
    ) -> list[OCRResult]:
        eff_sources: Sequence[Any] = sources
        deskew_metas: list[dict[str, Any] | None] | None = None
        if apply_deskew and self.deskew != "off":
            eff_list: list[Any] = []
            meta_list: list[dict[str, Any] | None] = []
            for src in sources:
                ds, dinfo = self._maybe_deskew_source(src)
                eff_list.append(ds)
                meta_list.append(dinfo)
            eff_sources = eff_list
            if any(m is not None for m in meta_list):
                deskew_metas = meta_list
        par = run_vision_batch_parallel(
            self._get_vision_ocr(),
            eff_sources,
            page_indices,
            output_format=output_format,
            workers=4,
        )
        if par is not None:
            if deskew_metas is None:
                return par
            out_par: list[OCRResult] = []
            for r, dm in zip(par, deskew_metas):
                if dm is not None:
                    meta = dict(r.metadata)
                    meta["deskew"] = dm
                    r = replace(r, metadata=meta)
                out_par.append(r)
            return out_par
        out_seq: list[OCRResult] = []
        for pos, (src, idx) in enumerate(zip(eff_sources, page_indices)):
            r = self._run_vision_image(src, page_index=int(idx), output_format=output_format, apply_deskew=False)
            if deskew_metas is not None and deskew_metas[pos] is not None:
                meta = dict(r.metadata)
                meta["deskew"] = deskew_metas[pos]
                r = replace(r, metadata=meta)
            out_seq.append(r)
        return out_seq

    def _run_ovis_batch(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int],
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        pre_analyses: Sequence[OCRResult | None] | None = None,
        native_pdf_texts: Sequence[str | None] | None = None,
        batch_size: int | None = None,
        deskew_override: bool | None = None,
        crop_margins_override: bool | None = None,
        adaptive_resolution_override: bool | None = None,
    ) -> list[OCRResult]:
        if not sources:
            return []
        ovis = self._get_ovis_engine()
        batch_fn = getattr(ovis, "ocr_images", None)
        has_pre = pre_analyses is not None and any(p is not None for p in pre_analyses)
        if callable(batch_fn) and (not has_pre or _supports_kwarg(batch_fn, "pre_analyses")):
            candidates: dict[str, Any] = {
                "page_indices": list(page_indices),
                "output_format": output_format,
                "table_mode": table_mode,
                "strict_markdown_grammar": self.strict_markdown_grammar,
                "zoom_recover": self.zoom_recover,
                "crop_margins": self.crop_margins if crop_margins_override is None else bool(crop_margins_override),
                "auto_orient": self.auto_orient,
                "adaptive_resolution": (
                    self.adaptive_resolution
                    if adaptive_resolution_override is None
                    else bool(adaptive_resolution_override)
                ),
                "deskew": self.deskew if deskew_override is None else bool(deskew_override),
                "speculative": self.speculative,
                "draft_k": self.draft_k,
                "cross_page_suffix": self.cross_page_suffix,
                "max_tokens": self.max_tokens,
                "strip_headers_footers": self.strip_headers_footers,
                "normalize_faded_scans": self.normalize_faded_scans,
                "continue_on_truncation": self.continue_on_truncation,
            }
            if (
                self.confidence_escalate_dpi is not None
                or self.escalate_qwen4
                or self.conformal_escalation_rule is not None
            ):
                candidates["collect_logprob_confidence"] = True
            if batch_size is not None:
                candidates["batch_size"] = int(batch_size)
            if pre_analyses is not None:
                candidates["pre_analyses"] = list(pre_analyses)
            if native_pdf_texts is not None and any(native_pdf_texts):
                candidates["native_pdf_texts"] = list(native_pdf_texts)
            kw = _filter_accepted_kwargs(batch_fn, candidates)
            results = list(batch_fn(list(sources), **kw))
            if pre_analyses is not None:
                results = [_merge_vision_prepass_timing(r, p) for r, p in zip(results, pre_analyses)]
            return results

        out: list[OCRResult] = []
        pre_seq: Sequence[OCRResult | None] = pre_analyses if pre_analyses is not None else [None] * len(sources)
        nat_seq: Sequence[str | None] = native_pdf_texts if native_pdf_texts is not None else [None] * len(sources)
        for src, idx, pre, nat in zip(sources, page_indices, pre_seq, nat_seq):
            out.append(
                self._run_ovis_image(
                    src,
                    page_index=idx,
                    output_format=output_format,
                    table_mode=table_mode,
                    pre_analysis=pre,
                    native_pdf_text=nat,
                    deskew_override=deskew_override,
                    crop_margins_override=crop_margins_override,
                    adaptive_resolution_override=adaptive_resolution_override,
                )
            )
        return out

    def _run_ovis_region_crops(
        self,
        all_crops: Sequence[Image.Image],
        all_prompts: Sequence[str | None],
        *,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
    ) -> list[OCRResult]:
        if not all_crops:
            return []
        ovis = self._get_ovis_engine()
        crop_tok_cap = min(1024, self.max_tokens)
        crop_spec: SpeculativeMode = "off" if self.speculative == "off" else "self"
        batch_fn = getattr(ovis, "ocr_images", None)
        if len(all_crops) >= 2 and callable(batch_fn) and _supports_kwarg(batch_fn, "prompts"):
            batch_kw = _filter_accepted_kwargs(
                batch_fn,
                {
                    "prompts": list(all_prompts),
                    "output_format": "raw",
                    "table_mode": table_mode,
                    "strict_markdown_grammar": False,
                    "zoom_recover": False,
                    "crop_margins": False,
                    "auto_orient": False,
                    "adaptive_resolution": False,
                    "deskew": False,
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "speculative": crop_spec,
                    "draft_k": self.draft_k,
                    "max_tokens": crop_tok_cap,
                    "batch_size": (
                        max(2, len(all_crops))
                        if batch_size is None
                        else max(1, min(int(batch_size), len(all_crops)))
                    ),
                },
            )
            return list(batch_fn(list(all_crops), **batch_kw))
        img_fn = getattr(ovis, "ocr_image", None) or getattr(ovis, "recognize_image", None)
        if img_fn is None:
            return []
        crop_results: list[OCRResult] = []
        for crop_im, crop_pr in zip(all_crops, all_prompts):
            kw = _filter_accepted_kwargs(
                img_fn,
                {
                    "prompt": crop_pr,
                    "output_format": "raw",
                    "table_mode": table_mode,
                    "strict_markdown_grammar": False,
                    "zoom_recover": False,
                    "crop_margins": False,
                    "auto_orient": False,
                    "adaptive_resolution": False,
                    "deskew": False,
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "speculative": crop_spec,
                    "draft_k": self.draft_k,
                    "max_tokens": crop_tok_cap,
                },
            )
            crop_results.append(img_fn(crop_im, **kw))
        return crop_results

    def _try_region_route_pages(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        page_indices: Sequence[int],
        vision_results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
    ) -> dict[int, OCRResult]:
        """Opt-in prose+table region-only VLM escalation (`region_routing=True`, formula pages excluded)."""
        if not self.region_routing or output_format != "markdown" or not sources:
            return {}

        page_plans: list[tuple[int, int, OCRResult, int, list[PageSegment], int, int]] = []
        all_crops: list[Image.Image] = []
        all_prompts: list[str | None] = []

        for pos, (src, idx, v_res) in enumerate(zip(sources, page_indices, vision_results)):
            if not v_res.lines:
                continue
            img = load_image(src)
            rot_cw = 0
            if self.auto_orient:
                applied = int(v_res.rotation_applied_cw) % 360
                if applied != 0:
                    rot_cw = applied
                elif v_res.analysis is not None:
                    rot_cw = int(v_res.analysis.inferred_rotation_cw) % 360
            oriented = rotate_image_cw(img, rot_cw) if rot_cw != 0 else img
            line_rot = (rot_cw - int(v_res.rotation_applied_cw)) % 360
            segs, ok = extract_escalation_regions(
                v_res,
                oriented.size,
                rotation_cw=line_rot,
                allow_formula_regions=False,
            )
            if not ok:
                continue
            start_c = len(all_crops)
            for seg in segs:
                if seg.kind != "prose" and seg.crop_box_px is not None:
                    all_crops.append(oriented.crop(seg.crop_box_px))
                    all_prompts.append(seg.prompt)
            end_c = len(all_crops)
            if end_c > start_c:
                page_plans.append((pos, int(idx), v_res, rot_cw, segs, start_c, end_c))

        if not page_plans:
            return {}

        crop_results = self._run_ovis_region_crops(
            all_crops,
            all_prompts,
            table_mode=table_mode,
            batch_size=batch_size,
        )
        if not crop_results:
            return {}

        routed: dict[int, OCRResult] = {}
        for pos, page_idx, v_res, rot_cw, segs, start_c, end_c in page_plans:
            sub = crop_results[start_c:end_c]
            merged = merge_region_markdown(segs, [r.text for r in sub], table_mode=table_mode)
            validation = validate_markdown(merged, allow_html_tables=(table_mode in ("html", "hybrid")))
            vis_ms = float(v_res.timings.apple_vision_ms)
            prep_ms = sum(float(r.timings.preprocess_ms) for r in sub)
            vit_ms = sum(float(r.timings.vit_ms) for r in sub)
            prefill_ms = sum(float(r.timings.prefill_ms) for r in sub)
            dec_ms = sum(float(r.timings.decode_ms) for r in sub)
            post_ms = sum(float(r.timings.postprocess_ms) for r in sub)
            gen_toks = sum(int(r.timings.generated_tokens) for r in sub)
            tot_ms = vis_ms + sum(float(r.timings.total_ms) for r in sub)
            dec_tps = (gen_toks / (dec_ms / 1000.0)) if dec_ms > 0.0 else 0.0
            meta = dict(v_res.metadata)
            meta["region_routing"] = {
                "enabled": True,
                "crops": len(sub),
                "min_pixels": REGION_CROP_MIN_PIXELS,
                "segment_kinds": [s.kind for s in segs],
            }
            routed[pos] = OCRResult(
                text=merged,
                raw_text=merged,
                backend_used=f"{sub[0].backend_used}+ane-regions",
                page_index=page_idx,
                output_format=output_format,
                table_mode=table_mode,
                rotation_applied_cw=rot_cw,
                lines=v_res.lines,
                analysis=v_res.analysis,
                markdown_validation=validation,
                timings=OCRTimings(
                    preprocess_ms=round(prep_ms, 3),
                    apple_vision_ms=round(vis_ms, 3),
                    vit_ms=round(vit_ms, 3),
                    prefill_ms=round(prefill_ms, 3),
                    decode_ms=round(dec_ms, 3),
                    postprocess_ms=round(post_ms, 3),
                    total_ms=round(tot_ms, 3),
                    decode_tps=round(dec_tps, 2),
                    prompt_tokens=sum(int(r.timings.prompt_tokens) for r in sub),
                    visual_tokens=sum(int(r.timings.visual_tokens) for r in sub),
                    generated_tokens=gen_toks,
                    peak_memory_gb=max((float(r.timings.peak_memory_gb) for r in sub), default=0.0),
                ),
                finish_reason="stop",
                metadata=meta,
            )
        return routed

    def _try_hybrid_native_pdf_pages(
        self,
        pdf_path: str | Path,
        hybrid_entries: Sequence[
            tuple[
                RenderedPDFPage,
                PageAnalysis | None,
                list[tuple[RegionKind, str | None, tuple[float, float, float, float] | None, str | None, int]],
            ]
        ],
        *,
        dpi: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None,
        max_pixels: int | None,
        inspect_ms_per_page: float,
    ) -> dict[int, OCRResult]:
        """Keep verified clean native prose and splice `min_pixels=4096` VLM table crops on digital PDFs."""
        if not self.region_routing or output_format != "markdown" or not hybrid_entries:
            return {}

        page_indices = [p.page_index for p, _pa, _specs in hybrid_entries]
        imgs, idxs, per_page_render = self._render_pdf_subset(
            pdf_path,
            dpi=int(dpi),
            page_indices=page_indices,
            max_pixels=max_pixels,
        )
        img_by_idx = {int(idx): im for idx, im in zip(idxs, imgs)}

        page_plans: list[tuple[RenderedPDFPage, PageAnalysis | None, list[PageSegment], int, int]] = []
        all_crops: list[Image.Image] = []
        all_prompts: list[str | None] = []
        for page, native_pa, specs in hybrid_entries:
            im = img_by_idx.get(page.page_index)
            if im is None:
                continue
            w, h = im.size
            if w <= 0 or h <= 0:
                continue
            segs: list[PageSegment] = []
            start_c = len(all_crops)
            valid_page = True
            for kind, md, nbox, prompt, lc in specs:
                if kind == "prose":
                    segs.append(PageSegment(kind="prose", markdown=md, line_count=lc))
                else:
                    assert nbox is not None
                    x0 = max(0, int(round(nbox[0] * w)))
                    y0 = max(0, int(round(nbox[1] * h)))
                    x1 = min(w, int(round(nbox[2] * w)))
                    y1 = min(h, int(round(nbox[3] * h)))
                    if x1 - x0 < 24 or y1 - y0 < 16:
                        valid_page = False
                        break
                    px_box = (x0, y0, x1, y1)
                    segs.append(PageSegment(kind=kind, crop_box_px=px_box, prompt=prompt, line_count=lc))
                    all_crops.append(im.crop(px_box))
                    all_prompts.append(prompt)
            end_c = len(all_crops)
            if valid_page and end_c > start_c:
                page_plans.append((page, native_pa, segs, start_c, end_c))
            elif end_c > start_c:
                del all_crops[start_c:]
                del all_prompts[start_c:]

        if not page_plans:
            return {}

        crop_results = self._run_ovis_region_crops(
            all_crops,
            all_prompts,
            table_mode=table_mode,
            batch_size=batch_size,
        )
        if not crop_results:
            return {}

        spliced: dict[int, OCRResult] = {}
        for page, native_pa, segs, start_c, end_c in page_plans:
            sub = crop_results[start_c:end_c]
            t_post0 = time.perf_counter()
            merged = merge_region_markdown(segs, [r.text for r in sub], table_mode=table_mode)
            validation = validate_markdown(merged, allow_html_tables=(table_mode in ("html", "hybrid")))
            post_ms = (time.perf_counter() - t_post0) * 1000.0 + sum(float(r.timings.postprocess_ms) for r in sub)
            prep_ms = inspect_ms_per_page + per_page_render + sum(float(r.timings.preprocess_ms) for r in sub)
            vit_ms = sum(float(r.timings.vit_ms) for r in sub)
            prefill_ms = sum(float(r.timings.prefill_ms) for r in sub)
            dec_ms = sum(float(r.timings.decode_ms) for r in sub)
            gen_toks = sum(int(r.timings.generated_tokens) for r in sub)
            tot_ms = inspect_ms_per_page + per_page_render + sum(float(r.timings.total_ms) for r in sub)
            dec_tps = (gen_toks / (dec_ms / 1000.0)) if dec_ms > 0.0 else 0.0
            meta: dict[str, Any] = {
                "native_char_count": page.native_char_count,
                "native_body_char_count": (
                    page.native_body_char_count
                    if page.native_body_char_count is not None
                    else page.native_char_count
                ),
                "native_control_char_count": page.native_control_char_count,
                "image_count": page.image_count,
                "path_count": page.path_count,
                "native_garbled_ratio": page.native_garbled_ratio,
                "width_pt": page.width_pt,
                "height_pt": page.height_pt,
                "region_routing": {
                    "enabled": True,
                    "mode": "digital_pdf_splice",
                    "crops": len(sub),
                    "min_pixels": REGION_CROP_MIN_PIXELS,
                    "segment_kinds": [s.kind for s in segs],
                },
            }
            if native_pa is not None:
                meta["native_estimated_columns"] = int(native_pa.estimated_columns)
                meta["native_table_score"] = float(native_pa.table_score)
            spliced[page.page_index] = OCRResult(
                text=merged,
                raw_text=merged,
                backend_used=f"{sub[0].backend_used}+native-splice",
                page_index=page.page_index,
                output_format=output_format,
                table_mode=table_mode,
                lines=page.lines,
                analysis=native_pa,
                markdown_validation=validation,
                timings=OCRTimings(
                    preprocess_ms=round(prep_ms, 3),
                    vit_ms=round(vit_ms, 3),
                    prefill_ms=round(prefill_ms, 3),
                    decode_ms=round(dec_ms, 3),
                    postprocess_ms=round(post_ms, 3),
                    total_ms=round(tot_ms, 3),
                    decode_tps=round(dec_tps, 2),
                    prompt_tokens=sum(int(r.timings.prompt_tokens) for r in sub),
                    visual_tokens=sum(int(r.timings.visual_tokens) for r in sub),
                    generated_tokens=gen_toks,
                    peak_memory_gb=max((float(r.timings.peak_memory_gb) for r in sub), default=0.0),
                ),
                finish_reason="stop",
                metadata=meta,
            )
        return spliced

    def ocr_image(
        self,
        source: str | Path | Image.Image | np.ndarray,
        *,
        page_index: int = 0,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        pre_analysis: OCRResult | None = None,
    ) -> OCRResult:
        """Run OCR on a single image using the configured backend (`apple-vision`, `ovis`, or `auto`)."""
        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode

        if self.backend == "apple-vision":
            return self._run_vision_image(source, page_index=page_index, output_format=fmt)

        if self.backend == "ovis":
            res = self._run_ovis_image(
                source,
                page_index=page_index,
                output_format=fmt,
                table_mode=tmode,
                pre_analysis=pre_analysis,
            )
            return self._maybe_escalate_qwen4_pages(
                [res],
                [source],
                vision_texts=([getattr(pre_analysis, "text", None)] if pre_analysis is not None else None),
            )[0]

        eff_src, deskew_info = self._maybe_deskew_source(source) if pre_analysis is None else (source, None)
        eff_src, norm_info = self._maybe_normalize_faded_source(eff_src)
        if pre_analysis is not None:
            vision_res = pre_analysis
        else:
            vision = self._get_vision_ocr()
            fn = getattr(vision, "recognize_image", None) or getattr(vision, "ocr_image", None)
            if fn is None:
                raise TypeError("Injected `vision_ocr` must provide `recognize_image` or `ocr_image`")
            kw = _filter_accepted_kwargs(fn, {"page_index": int(page_index), "output_format": fmt})
            vision_res = fn(eff_src, **kw)
            if deskew_info is not None or norm_info is not None:
                meta = dict(vision_res.metadata)
                if deskew_info is not None:
                    meta["deskew"] = deskew_info
                if norm_info is not None:
                    meta["faded_scan_normalized"] = norm_info
                vision_res = replace(vision_res, metadata=meta)

        if vision_res.analysis is not None and vision_res.analysis.needs_vlm:
            if self.region_routing and fmt == "markdown":
                routed = self._try_region_route_pages(
                    [eff_src],
                    [page_index],
                    [vision_res],
                    output_format=fmt,
                    table_mode=tmode,
                )
                if 0 in routed:
                    return self._maybe_escalate_qwen4_pages(
                        [routed[0]],
                        [eff_src],
                        vision_texts=[getattr(vision_res, "text", None)],
                    )[0]
            res = self._run_ovis_image(
                eff_src,
                page_index=page_index,
                output_format=fmt,
                table_mode=tmode,
                pre_analysis=vision_res,
                deskew_override=False if (self.deskew != "off" and pre_analysis is None) else None,
            )
            return self._maybe_escalate_qwen4_pages(
                [res],
                [eff_src],
                vision_texts=[getattr(vision_res, "text", None)],
            )[0]
        return vision_res

    def _ocr_images_core(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        native_pdf_texts: Mapping[int, str] | None = None,
    ) -> tuple[list[OCRResult], Sequence[Any], list[str | None] | None]:
        """Run batched OCR before post-OCR conformal/Qwen4 escalation, returning `(results, eff_sources, vision_texts)`."""
        if not sources:
            return [], sources, None
        indices = list(range(len(sources))) if page_indices is None else [int(i) for i in page_indices]
        if len(indices) != len(sources):
            raise ValueError(f"Expected {len(sources)} page_indices, got {len(indices)}")

        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode
        bs = max(1, int(batch_size))

        if self.backend == "apple-vision":
            return self._run_vision_batch(sources, indices, output_format=fmt), sources, None

        if self.backend == "ovis":
            nat_list = [native_pdf_texts.get(int(idx)) for idx in indices] if native_pdf_texts else None
            outs = self._run_ovis_batch(
                sources,
                page_indices=indices,
                output_format=fmt,
                table_mode=tmode,
                native_pdf_texts=nat_list,
                batch_size=bs,
            )
            return outs, sources, None

        # If deskew is active (`auto` or `on`) in `auto` mode, run once upfront so ANE Vision and VLM share identical coordinates.
        eff_sources, deskew_active = self._prepare_auto_images(sources)

        # `auto` mode: pipeline ANE Vision pre-analysis of batch `k + 1` while VLM runs escalated pages of batch `k`
        batches: list[tuple[Sequence[Any], list[int]]] = [
            (eff_sources[start : start + bs], indices[start : start + bs])
            for start in range(0, len(eff_sources), bs)
        ]

        def _vision_batch(
            batch_srcs: Sequence[str | Path | Image.Image | np.ndarray],
            batch_idxs: list[int],
        ) -> list[OCRResult]:
            return self._run_vision_batch(batch_srcs, batch_idxs, output_format=fmt, apply_deskew=False)

        results: list[OCRResult] = []
        vis_texts_all: list[str | None] = []
        if len(batches) == 1:
            vis_batch = _vision_batch(batches[0][0], batches[0][1])
            vis_texts_all.extend(getattr(v, "text", None) for v in vis_batch)
            results = self._resolve_auto_batch(
                batches[0][0],
                batches[0][1],
                vis_batch,
                output_format=fmt,
                table_mode=tmode,
                batch_size=bs,
                native_pdf_texts=native_pdf_texts,
                deskew_already_applied=deskew_active,
            )
            return results, eff_sources, vis_texts_all

        with ThreadPoolExecutor(max_workers=1) as pool:
            cur_vis = _vision_batch(batches[0][0], batches[0][1])
            for b_idx, (b_srcs, b_idxs) in enumerate(batches):
                next_future: Future[list[OCRResult]] | None = None
                if b_idx + 1 < len(batches):
                    nb_srcs, nb_idxs = batches[b_idx + 1]
                    next_future = pool.submit(_vision_batch, nb_srcs, nb_idxs)
                vis_texts_all.extend(getattr(v, "text", None) for v in cur_vis)
                results.extend(
                    self._resolve_auto_batch(
                        b_srcs,
                        b_idxs,
                        cur_vis,
                        output_format=fmt,
                        table_mode=tmode,
                        batch_size=bs,
                        native_pdf_texts=native_pdf_texts,
                        deskew_already_applied=deskew_active,
                    )
                )
                if next_future is not None:
                    cur_vis = next_future.result()
        return results, eff_sources, vis_texts_all

    def ocr_images(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
        *,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        native_pdf_texts: Mapping[int, str] | None = None,
        _run_qwen4_escalation: bool = True,
    ) -> list[OCRResult]:
        """Run OCR across multiple images, parallelizing ANE pre-analysis and batching VLM escalation."""
        results, eff_sources, vis_texts_all = self._ocr_images_core(
            sources,
            page_indices=page_indices,
            output_format=output_format,
            table_mode=table_mode,
            batch_size=batch_size,
            native_pdf_texts=native_pdf_texts,
        )
        if not results or self.backend == "apple-vision" or not _run_qwen4_escalation:
            return results
        return self._maybe_escalate_qwen4_pages(results, eff_sources, vision_texts=vis_texts_all)

    def _dispatch_escalated_vlm(
        self,
        esc_srcs: Sequence[str | Path | Image.Image | np.ndarray],
        esc_idxs: Sequence[int],
        esc_vis: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
        native_pdf_texts: Mapping[int, str] | None = None,
        deskew_override: bool | None = None,
    ) -> list[OCRResult]:
        """Run opt-in region routing on mixed prose+table pages, then batch remaining pages through Ovis."""
        if not esc_srcs:
            return []
        eff_bs = max(1, int(batch_size)) if batch_size is not None else max(1, len(esc_srcs))
        out: list[OCRResult | None] = [None] * len(esc_srcs)
        rem_pos: list[int] = list(range(len(esc_srcs)))
        rem_srcs: list[str | Path | Image.Image | np.ndarray] = list(esc_srcs)
        rem_idxs: list[int] = [int(i) for i in esc_idxs]
        rem_vis: list[OCRResult] = list(esc_vis)

        if self.region_routing and output_format == "markdown":
            routed_map = self._try_region_route_pages(
                rem_srcs,
                rem_idxs,
                rem_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=eff_bs,
            )
            if routed_map:
                next_pos: list[int] = []
                next_srcs: list[str | Path | Image.Image | np.ndarray] = []
                next_idxs: list[int] = []
                next_vis: list[OCRResult] = []
                for local_i, (orig_pos, src, idx, v_res) in enumerate(
                    zip(rem_pos, rem_srcs, rem_idxs, rem_vis)
                ):
                    if local_i in routed_map:
                        out[orig_pos] = routed_map[local_i]
                    else:
                        next_pos.append(orig_pos)
                        next_srcs.append(src)
                        next_idxs.append(idx)
                        next_vis.append(v_res)
                rem_pos, rem_srcs, rem_idxs, rem_vis = next_pos, next_srcs, next_idxs, next_vis

        if rem_srcs:
            esc_nat = [native_pdf_texts.get(int(idx)) for idx in rem_idxs] if native_pdf_texts else None
            vlm_results = self._run_ovis_batch(
                rem_srcs,
                page_indices=rem_idxs,
                output_format=output_format,
                table_mode=table_mode,
                pre_analyses=rem_vis,
                native_pdf_texts=esc_nat,
                batch_size=min(eff_bs, len(rem_srcs)),
                deskew_override=deskew_override,
            )
            for orig_pos, vlm_res in zip(rem_pos, vlm_results):
                out[orig_pos] = vlm_res

        return [r for r in out if r is not None]

    def _resolve_auto_batch(
        self,
        batch_srcs: Sequence[str | Path | Image.Image | np.ndarray],
        batch_idxs: Sequence[int],
        vision_results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int | None = None,
        native_pdf_texts: Mapping[int, str] | None = None,
        deskew_already_applied: bool = False,
    ) -> list[OCRResult]:
        resolved: list[OCRResult | None] = [None] * len(batch_srcs)
        esc_pos: list[int] = []
        esc_srcs: list[str | Path | Image.Image | np.ndarray] = []
        esc_idxs: list[int] = []
        esc_vis: list[OCRResult] = []

        for pos, (src, idx, v_res) in enumerate(zip(batch_srcs, batch_idxs, vision_results)):
            if v_res.analysis is not None and v_res.analysis.needs_vlm:
                esc_pos.append(pos)
                esc_srcs.append(src)
                esc_idxs.append(idx)
                esc_vis.append(v_res)
            else:
                resolved[pos] = v_res

        if esc_srcs:
            esc_outs = self._dispatch_escalated_vlm(
                esc_srcs,
                esc_idxs,
                esc_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=batch_size,
                native_pdf_texts=native_pdf_texts,
                deskew_override=False if deskew_already_applied else None,
            )
            for pos, vlm_res in zip(esc_pos, esc_outs):
                resolved[pos] = vlm_res

        return [r for r in resolved if r is not None]

    def _build_native_result(
        self,
        page: RenderedPDFPage,
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        inspect_ms: float,
        native_analysis: PageAnalysis | None = None,
    ) -> OCRResult:
        t0 = time.perf_counter()
        sanitized_lines = _sanitize_lines_for_order(page.lines) if page.lines else []
        use_ordered_lines = bool(sanitized_lines) and (
            (native_analysis is not None and native_analysis.estimated_columns >= 2)
            or _has_multi_column_native_lines(sanitized_lines)
        )
        if use_ordered_lines:
            ordered_lines = tuple(_xy_cut_order(sanitized_lines))
            raw_text = _reconstruct_ordered_native_text(ordered_lines)
        else:
            ordered_lines = tuple(sanitized_lines)
            raw_text = strip_invisible(page.native_text)
        hygiene = check_text_hygiene(raw_text, min_alpha_chars=1)
        validation = None
        native_furniture: list[str] = []
        if output_format == "markdown":
            text_for_md = raw_text
            if self.strip_headers_footers and len([ln for ln in text_for_md.splitlines() if ln.strip()]) >= 2:
                text_for_md = strip_running_headers_footers(
                    text_for_md,
                    vision_lines=ordered_lines,
                    dropped=native_furniture,
                    pre_reflow=True,
                )
            rendered = _format_native_pdf_markdown(text_for_md, table_mode=table_mode)
            validation = validate_markdown(rendered, allow_html_tables=(table_mode in ("html", "hybrid")))
        else:
            rendered = raw_text
        post_ms = (time.perf_counter() - t0) * 1000.0
        meta: dict[str, Any] = {
            "native_char_count": page.native_char_count,
            "native_body_char_count": (
                page.native_body_char_count
                if page.native_body_char_count is not None
                else page.native_char_count
            ),
            "native_control_char_count": page.native_control_char_count,
            "image_count": page.image_count,
            "path_count": page.path_count,
            "native_garbled_ratio": page.native_garbled_ratio,
            "native_hygiene_usable": hygiene.is_usable,
            "native_reading_order_reordered": use_ordered_lines,
            "width_pt": page.width_pt,
            "height_pt": page.height_pt,
        }
        if native_furniture:
            meta["stripped_furniture"] = native_furniture
        if not hygiene.is_usable and hygiene.reason is not None:
            meta["native_hygiene_reason"] = hygiene.reason
        if native_analysis is not None:
            meta["native_estimated_columns"] = int(native_analysis.estimated_columns)
            meta["native_table_score"] = float(native_analysis.table_score)
        return OCRResult(
            text=rendered,
            raw_text=raw_text,
            backend_used="native",
            page_index=page.page_index,
            output_format=output_format,
            table_mode=table_mode,
            lines=ordered_lines,
            markdown_validation=validation,
            timings=OCRTimings(
                preprocess_ms=inspect_ms,
                postprocess_ms=post_ms,
                total_ms=inspect_ms + post_ms,
            ),
            metadata=meta,
        )

    def _render_pdf_subset(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        page_indices: Sequence[int] | None,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
    ) -> tuple[list[Image.Image], list[int], float]:
        """Rasterize selected PDF pages at `dpi` (capped by `max_pixels`) and return `(images, page_indices, per_page_ms)`."""
        t_ren0 = time.perf_counter()
        render_kw: dict[str, Any] = {
            "dpi": int(dpi),
            "page_indices": page_indices,
            "include_native_text": False,
        }
        if max_pixels != DEFAULT_MAX_PDF_PIXELS:
            render_kw["max_pixels"] = max_pixels
        rendered_pages = render_pdf_pages(pdf_path, **render_kw)
        ren_ms = (time.perf_counter() - t_ren0) * 1000.0
        if not rendered_pages:
            return [], [], 0.0
        per_page_ren = ren_ms / len(rendered_pages)
        imgs: list[Image.Image] = []
        img_idxs: list[int] = []
        for rp in rendered_pages:
            if rp.image is None:
                raise RuntimeError(f"Failed to rasterize page {rp.page_index} of {pdf_path}")
            imgs.append(rp.image)
            img_idxs.append(rp.page_index)
        return imgs, img_idxs, per_page_ren

    @staticmethod
    def _fold_pdf_overhead(
        result: OCRResult,
        *,
        preprocess_extra_ms: float = 0.0,
        triage_dpi: int | None = None,
    ) -> OCRResult:
        extra = float(preprocess_extra_ms)
        updated_timings = (
            replace(
                result.timings,
                preprocess_ms=float(result.timings.preprocess_ms) + extra,
                total_ms=float(result.timings.total_ms) + extra,
            )
            if extra != 0.0
            else result.timings
        )
        if triage_dpi is None:
            return replace(result, timings=updated_timings)
        updated_meta = dict(result.metadata)
        updated_meta["triage_dpi"] = int(triage_dpi)
        return replace(result, timings=updated_timings, metadata=updated_meta)

    def _maybe_escalate_low_confidence_pdf_pages(
        self,
        pdf_path: str | Path,
        results: Sequence[OCRResult],
        *,
        base_dpi: int,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None,
        native_pdf_texts: Mapping[int, str] | None = None,
        vision_texts: Mapping[int, str] | None = None,
    ) -> list[OCRResult]:
        """Opt-in (`confidence_escalate_dpi` set): re-render flagged low-confidence VLM pages at higher DPI.

        Uses `mean_logprob < confidence_escalate_threshold` plus zero-overhead localized
        `min_window_margin < confidence_escalate_min_window_margin` (`fs-iz0d`: `+18.2 pp`
        all-error recall and `+50.0 pp` confident-error recall on disjoint `N=68` at `0/40` new
        clean FPs), plus strictly opt-in `confidence_escalate_word_disagree` (default `None`).
        """
        esc_dpi = getattr(self, "confidence_escalate_dpi", None)
        if esc_dpi is None or int(esc_dpi) <= int(base_dpi) or not results:
            return list(results)
        thresh = float(getattr(self, "confidence_escalate_threshold", -0.15))
        min_wm_thresh_raw = getattr(
            self,
            "confidence_escalate_min_window_margin",
            DEFAULT_CONFIDENCE_ESCALATE_MIN_WINDOW_MARGIN,
        )
        min_wm_thresh = float(min_wm_thresh_raw) if min_wm_thresh_raw is not None else None
        wd_thresh_raw = getattr(self, "confidence_escalate_word_disagree", None)
        wd_thresh = float(wd_thresh_raw) if wd_thresh_raw is not None else None

        conformal_rule = getattr(self, "conformal_escalation_rule", None)
        flagged_pos: list[int] = []
        flagged_idxs: list[int] = []
        prior_info: dict[int, dict[str, Any]] = {}
        for pos, r in enumerate(results):
            if conformal_rule is not None:
                dec = conformal_rule.evaluate_result(r)
                if not dec.evaluated or not dec.should_escalate:
                    continue
                conf = r.metadata.get("logprob_confidence")
                mean_lp = (
                    float(conf.get("mean_logprob", 0.0))
                    if isinstance(conf, Mapping) and conf.get("mean_logprob") is not None
                    else 0.0
                )
                flagged_pos.append(pos)
                flagged_idxs.append(int(r.page_index))
                info_i: dict[str, Any] = {
                    "reason": dec.reason,
                    "prior_mean_logprob": mean_lp,
                    "conformal_escalation": dec.to_dict(),
                }
                if dec.min_window_margin is not None:
                    info_i["prior_min_window_margin"] = dec.min_window_margin
                if dec.min_window_margin_cutoff is not None:
                    info_i["threshold_min_window_margin"] = dec.min_window_margin_cutoff
                prior_info[pos] = info_i
                continue
            conf = r.metadata.get("logprob_confidence")
            if not (
                str(r.backend_used).startswith("ovis:")
                and isinstance(conf, Mapping)
                and int(conf.get("n_tokens", 0)) > 0
            ):
                continue
            mean_lp = float(conf.get("mean_logprob", 0.0))
            min_wm_raw = conf.get("min_window_margin")
            min_wm = float(min_wm_raw) if min_wm_raw is not None else None

            reason: str | None = None
            prior_wd: float | None = None
            if math.isfinite(mean_lp) and mean_lp < thresh:
                reason = f"mean_logprob={mean_lp:.4f}<{thresh:.2f}"
            elif (
                min_wm_thresh is not None
                and min_wm is not None
                and math.isfinite(min_wm)
                and min_wm < min_wm_thresh
            ):
                reason = f"min_window_margin={min_wm:.2f}<{min_wm_thresh:.2f}"
            elif wd_thresh is not None:
                v_txt = vision_texts.get(int(r.page_index)) if vision_texts is not None else None
                if v_txt is None and r.lines:
                    v_txt = "\n".join(str(ln.text) for ln in r.lines if ln.text)
                prior_wd = _compute_vision_ovis_word_disagreement(v_txt, r.text)
                if prior_wd is not None and math.isfinite(prior_wd) and prior_wd > wd_thresh:
                    reason = f"word_disagree={prior_wd:.4f}>{wd_thresh:.2f}"

            if reason is not None:
                flagged_pos.append(pos)
                flagged_idxs.append(int(r.page_index))
                info_i: dict[str, Any] = {
                    "reason": reason,
                    "prior_mean_logprob": mean_lp,
                }
                if min_wm is not None and math.isfinite(min_wm):
                    info_i["prior_min_window_margin"] = min_wm
                if min_wm_thresh is not None:
                    info_i["threshold_min_window_margin"] = min_wm_thresh
                if prior_wd is not None:
                    info_i["prior_word_disagree"] = round(prior_wd, 6)
                if wd_thresh is not None:
                    info_i["threshold_word_disagree"] = wd_thresh
                prior_info[pos] = info_i
        if not flagged_pos:
            return list(results)

        hi_imgs, hi_idxs, per_page_hi = self._render_pdf_subset(
            pdf_path,
            dpi=int(esc_dpi),
            page_indices=flagged_idxs,
            max_pixels=max_pixels,
        )
        nat_seq = [native_pdf_texts.get(idx) for idx in hi_idxs] if native_pdf_texts is not None else None
        retried = self._run_ovis_batch(
            hi_imgs,
            page_indices=hi_idxs,
            output_format=output_format,
            table_mode=table_mode,
            native_pdf_texts=nat_seq,
            batch_size=max(1, int(batch_size)),
            crop_margins_override=False,
            adaptive_resolution_override=False,
        )
        out = list(results)
        retry_by_idx = {int(r.page_index): r for r in retried}
        for pos, idx in zip(flagged_pos, flagged_idxs):
            new_r = retry_by_idx.get(idx)
            if new_r is None:
                continue
            prev_r = out[pos]
            merged_timings = replace(
                new_r.timings,
                preprocess_ms=round(float(prev_r.timings.preprocess_ms) + float(new_r.timings.preprocess_ms) + per_page_hi, 3),
                apple_vision_ms=round(float(prev_r.timings.apple_vision_ms), 3),
                vit_ms=round(float(prev_r.timings.vit_ms) + float(new_r.timings.vit_ms), 3),
                prefill_ms=round(float(prev_r.timings.prefill_ms) + float(new_r.timings.prefill_ms), 3),
                decode_ms=round(float(prev_r.timings.decode_ms) + float(new_r.timings.decode_ms), 3),
                total_ms=round(float(prev_r.timings.total_ms) + float(new_r.timings.total_ms) + per_page_hi, 3),
                peak_memory_gb=round(max(float(prev_r.timings.peak_memory_gb), float(new_r.timings.peak_memory_gb)), 4),
            )
            meta = dict(new_r.metadata)
            if conformal_rule is not None:
                meta["confidence_escalation"] = {
                    "triggered": True,
                    "base_dpi": int(base_dpi),
                    "escalate_dpi": int(esc_dpi),
                    "conformal_target_unescalated_risk": conformal_rule.alpha,
                    "conformal_guarantee": conformal_rule.guarantee_type,
                    "conformal_risk_semantics": conformal_rule.risk_semantics,
                    "conformal_delta": conformal_rule.delta,
                    "conformal_min_window_margin_cutoff": conformal_rule.finite_min_window_margin_cutoff,
                    "conformal_threshold_kind": conformal_rule.threshold_kind,
                    **prior_info[pos],
                }
            else:
                meta["confidence_escalation"] = {
                    "triggered": True,
                    "base_dpi": int(base_dpi),
                    "escalate_dpi": int(esc_dpi),
                    "threshold_mean_logprob": thresh,
                    **prior_info[pos],
                }
            out[pos] = replace(new_r, timings=merged_timings, metadata=meta)
        return out

    def _prepare_auto_images(
        self,
        sources: Sequence[str | Path | Image.Image | np.ndarray],
    ) -> tuple[list[str | Path | Image.Image | np.ndarray], bool]:
        """Apply configured upfront deskew and faded-scan normalization once before Vision/VLM."""
        deskew_active = self.deskew != "off"
        eff: list[Any] = (
            [self._maybe_deskew_source(src)[0] for src in sources] if deskew_active else list(sources)
        )
        if self.normalize_faded_scans:
            eff = [self._maybe_normalize_faded_source(src)[0] for src in eff]
        return eff, deskew_active

    def _apply_adaptive_pdf_upscale(
        self,
        pdf_path: str | Path,
        imgs: list[Any],
        idxs: Sequence[int],
        vis_results: list[OCRResult],
        *,
        base_dpi: int,
        output_format: OutputFormat,
        max_pixels: int | None,
        apply_pre_filters: bool,
    ) -> tuple[list[Any], list[OCRResult], dict[int, int], dict[int, float]]:
        """Re-render only escalated tiny-print dense PDF pages at adaptive high DPI and refresh Vision."""
        out_imgs = list(imgs)
        out_vis = list(vis_results)
        upscale_dpis: dict[int, int] = {}
        extra_ms_by_idx: dict[int, float] = {}
        if not self.adaptive_resolution:
            return out_imgs, out_vis, upscale_dpis, extra_ms_by_idx

        px_budget = min(int(max_pixels), 3_145_728) if max_pixels is not None else 3_145_728
        for pos, (im, idx, v_res) in enumerate(zip(out_imgs, idxs, out_vis)):
            an = getattr(v_res, "analysis", None)
            if an is None or not getattr(an, "needs_vlm", False):
                continue
            if not hasattr(im, "size"):
                continue
            up_dpi = compute_adaptive_upscale_dpi(
                an,
                im.size,
                base_dpi=int(base_dpi),
                max_pixels=px_budget,
            )
            if up_dpi is None:
                continue
            hi_im_list, _hi_idxs, up_ren_ms = self._render_pdf_subset(
                pdf_path,
                dpi=int(up_dpi),
                page_indices=[int(idx)],
                max_pixels=max_pixels,
            )
            if not hi_im_list:
                continue
            hi_im = hi_im_list[0]
            if apply_pre_filters:
                hi_list, _ = self._prepare_auto_images([hi_im])
                hi_im = hi_list[0]
            refreshed = self._run_vision_batch(
                [hi_im],
                [int(idx)],
                output_format=output_format,
                apply_deskew=False if apply_pre_filters else True,
            )
            out_imgs[pos] = hi_im
            if refreshed:
                out_vis[pos] = refreshed[0]
            upscale_dpis[int(idx)] = int(up_dpi)
            extra_ms_by_idx[int(idx)] = float(up_ren_ms)
        return out_imgs, out_vis, upscale_dpis, extra_ms_by_idx

    @staticmethod
    def _attach_upscale_metadata(
        results: Sequence[OCRResult],
        *,
        base_dpi: int,
        upscale_dpis: Mapping[int, int],
    ) -> list[OCRResult]:
        if not upscale_dpis:
            return list(results)
        out: list[OCRResult] = []
        for r in results:
            up = upscale_dpis.get(int(r.page_index))
            if up is None:
                out.append(r)
                continue
            meta = dict(r.metadata)
            meta["adaptive_upscale_dpi"] = int(up)
            meta["adaptive_base_dpi"] = int(base_dpi)
            out.append(replace(r, metadata=meta))
        return out

    def _run_raster_pdf_pages(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        triage_dpi: int | None,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        native_pdf_texts: Mapping[int, str] | None = None,
    ) -> list[OCRResult]:
        eff_triage = (
            int(triage_dpi)
            if (self.backend == "auto" and triage_dpi is not None and 0 < int(triage_dpi) < int(dpi))
            else None
        )
        if eff_triage is None:
            imgs, img_idxs, per_page_ren = self._render_pdf_subset(
                pdf_path,
                dpi=int(dpi),
                page_indices=page_indices,
                max_pixels=max_pixels,
            )
            if not imgs:
                return []
            if self.backend == "auto" and self.adaptive_resolution:
                eff_imgs, deskew_active = self._prepare_auto_images(imgs)
                vis_results = self._run_vision_batch(
                    eff_imgs,
                    img_idxs,
                    output_format=output_format,
                    apply_deskew=False,
                )
                eff_imgs, vis_results, upscale_dpis, extra_ms = self._apply_adaptive_pdf_upscale(
                    pdf_path,
                    eff_imgs,
                    img_idxs,
                    vis_results,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    max_pixels=max_pixels,
                    apply_pre_filters=True,
                )
                bs = max(1, int(batch_size))
                ocr_outs: list[OCRResult] = []
                for start in range(0, len(eff_imgs), bs):
                    ocr_outs.extend(
                        self._resolve_auto_batch(
                            eff_imgs[start : start + bs],
                            img_idxs[start : start + bs],
                            vis_results[start : start + bs],
                            output_format=output_format,
                            table_mode=table_mode,
                            batch_size=bs,
                            native_pdf_texts=native_pdf_texts,
                            deskew_already_applied=deskew_active,
                        )
                    )
                ocr_outs = self._attach_upscale_metadata(ocr_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis)
                ocr_outs = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path,
                    ocr_outs,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                )
                ocr_outs = self._maybe_escalate_qwen4_pages(
                    ocr_outs,
                    eff_imgs,
                    vision_texts=[getattr(v, "text", None) for v in vis_results],
                )
            else:
                extra_ms = {}
                if self.backend == "auto":
                    ocr_outs, esc_imgs, esc_vis_texts = self._ocr_images_core(
                        imgs,
                        page_indices=img_idxs,
                        output_format=output_format,
                        table_mode=table_mode,
                        batch_size=batch_size,
                        native_pdf_texts=native_pdf_texts,
                    )
                else:
                    ocr_outs = self.ocr_images(
                        imgs,
                        page_indices=img_idxs,
                        output_format=output_format,
                        table_mode=table_mode,
                        batch_size=batch_size,
                        native_pdf_texts=native_pdf_texts,
                        _run_qwen4_escalation=False,
                    )
                    esc_imgs = imgs
                    esc_vis_texts = None
                ocr_outs = self._maybe_escalate_low_confidence_pdf_pages(
                    pdf_path,
                    ocr_outs,
                    base_dpi=int(dpi),
                    output_format=output_format,
                    table_mode=table_mode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=native_pdf_texts,
                )
                if self.backend != "apple-vision":
                    ocr_outs = self._maybe_escalate_qwen4_pages(
                        ocr_outs,
                        esc_imgs,
                        vision_texts=esc_vis_texts,
                    )
            return [
                self._fold_pdf_overhead(r, preprocess_extra_ms=per_page_ren + extra_ms.get(int(r.page_index), 0.0))
                for r in ocr_outs
            ]

        # Two-stage ANE triage: render non-native pages at `triage_dpi` first, and re-render only escalated pages at `dpi`.
        low_imgs, low_idxs, per_page_low = self._render_pdf_subset(
            pdf_path,
            dpi=eff_triage,
            page_indices=page_indices,
            max_pixels=max_pixels,
        )
        if not low_imgs:
            return []

        low_vis = self._run_vision_batch(low_imgs, low_idxs, output_format=output_format)
        by_page: dict[int, OCRResult] = {}
        esc_idxs: list[int] = []
        esc_vis: list[OCRResult] = []
        esc_low_sizes: list[tuple[int, int]] = []
        for low_im, idx, v_res in zip(low_imgs, low_idxs, low_vis):
            if v_res.analysis is not None and v_res.analysis.needs_vlm:
                esc_idxs.append(idx)
                esc_vis.append(v_res)
                esc_low_sizes.append(low_im.size)
            else:
                by_page[idx] = self._fold_pdf_overhead(
                    v_res,
                    preprocess_extra_ms=per_page_low,
                    triage_dpi=eff_triage,
                )

        if esc_idxs:
            hi_imgs, hi_idxs, per_page_hi = self._render_pdf_subset(
                pdf_path,
                dpi=int(dpi),
                page_indices=esc_idxs,
                max_pixels=max_pixels,
            )
            # Blurry low-DPI triage can hallucinate rotation or lose fine lines on small/dense pages
            # (e.g., 254x62 at 100 DPI -> spurious 90deg rotation -> 8192-tok loop). Re-run Vision at hi DPI
            # only on escalated pages whose triage detection looks rotated, low-confidence, or sub-160px.
            refresh_pos: list[int] = []
            for pos_e, (v_res, low_sz) in enumerate(zip(esc_vis, esc_low_sizes)):
                an = getattr(v_res, "analysis", None)
                reasons = (
                    _normalize_escalation_reasons(getattr(an, "escalation_reasons", None))
                    if an is not None
                    else frozenset()
                )
                if (
                    an is None
                    or int(an.inferred_rotation_cw) % 360 != 0
                    or "rotated_page" in reasons
                    or "low_vision_confidence" in reasons
                    or min(low_sz) < 160
                ):
                    refresh_pos.append(pos_e)
            if refresh_pos:
                refreshed = self._run_vision_batch(
                    [hi_imgs[p] for p in refresh_pos],
                    [hi_idxs[p] for p in refresh_pos],
                    output_format=output_format,
                )
                for p_e, hi_r in zip(refresh_pos, refreshed):
                    esc_vis[p_e] = hi_r
            hi_imgs, esc_vis, upscale_dpis, extra_hi_ms = self._apply_adaptive_pdf_upscale(
                pdf_path,
                hi_imgs,
                hi_idxs,
                esc_vis,
                base_dpi=int(dpi),
                output_format=output_format,
                max_pixels=max_pixels,
                apply_pre_filters=False,
            )
            bs = max(1, int(batch_size))
            chunk_outs = self._dispatch_escalated_vlm(
                hi_imgs,
                hi_idxs,
                esc_vis,
                output_format=output_format,
                table_mode=table_mode,
                batch_size=bs,
                native_pdf_texts=native_pdf_texts,
            )
            chunk_outs = self._attach_upscale_metadata(chunk_outs, base_dpi=int(dpi), upscale_dpis=upscale_dpis)
            chunk_outs = self._maybe_escalate_low_confidence_pdf_pages(
                pdf_path,
                chunk_outs,
                base_dpi=int(dpi),
                output_format=output_format,
                table_mode=table_mode,
                batch_size=bs,
                max_pixels=max_pixels,
                native_pdf_texts=native_pdf_texts,
            )
            chunk_outs = self._maybe_escalate_qwen4_pages(
                chunk_outs,
                hi_imgs,
                vision_texts=[getattr(v, "text", None) for v in esc_vis],
            )
            for res in chunk_outs:
                by_page[res.page_index] = self._fold_pdf_overhead(
                    res,
                    preprocess_extra_ms=per_page_low + per_page_hi + extra_hi_ms.get(int(res.page_index), 0.0),
                    triage_dpi=eff_triage,
                )

        return [by_page[idx] for idx in low_idxs]

    def _postprocess_pdf_results(
        self,
        pdf_path: str | Path,
        results: Sequence[OCRResult],
        *,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        detect_packets: bool,
    ) -> list[OCRResult]:
        """Apply document-level cross-page header/footer stripping, per-page hygiene, and opt-in packet metadata."""
        if not results:
            return []

        out = list(results)
        # Preserve pre-stripped text for packet page-number reset detection even when headers/footers are stripped.
        pre_stripped_pages = [r.raw_text or r.text for r in out]

        # 1. Cross-page running header/footer stripping (strictly skipped when strip_headers_footers=False)
        if self.strip_headers_footers and output_format == "markdown" and len(out) >= 3:
            mp_dropped: list[list[str]] = []
            stripped_texts = strip_multipage_headers_footers(
                [r.text for r in out],
                vision_lines_by_page=[r.lines if r.lines else None for r in out],
                dropped_by_page=mp_dropped,
            )
            for pos, (res, new_txt) in enumerate(zip(out, stripped_texts)):
                if new_txt != res.text:
                    meta = dict(res.metadata)
                    meta["multipage_hf_stripped"] = True
                    if pos < len(mp_dropped) and mp_dropped[pos]:
                        meta["stripped_furniture"] = list(meta.get("stripped_furniture") or []) + mp_dropped[pos]
                    val = validate_markdown(new_txt, allow_html_tables=(table_mode in ("html", "hybrid")))
                    out[pos] = replace(res, text=new_txt, markdown_validation=val, metadata=meta)

        # 2. Opt-in structural PDF packet boundary detection (zero MLX, fail-safe PDFium divider scan)
        packet_meta_by_pos: list[dict[str, Any]] | None = None
        if detect_packets:
            req_indices = [int(r.page_index) for r in out]
            divs = extract_pdf_horizontal_dividers(pdf_path, page_indices=req_indices)
            if len(divs) != len(out):
                divs = [[] for _ in out]
            decision = detect_pdf_packet_boundaries(pre_stripped_pages, horizontal_dividers=divs)
            mapped_cands = [
                {
                    "page_index": int(out[c.page_index].page_index) if 0 <= c.page_index < len(out) else int(c.page_index),
                    "kind": c.kind,
                    "score": round(float(c.score), 4),
                    "detail": c.detail,
                }
                for c in decision.candidates
            ]
            boundary_pages = sorted({int(c["page_index"]) for c in mapped_cands})
            packet_meta_by_pos = []
            for pos, res in enumerate(out):
                pg_idx = int(res.page_index)
                pg_cands = [c for c in mapped_cands if int(c["page_index"]) == pg_idx]
                packet_meta_by_pos.append(
                    {
                        "is_packet": bool(decision.is_packet),
                        "score": round(float(decision.score), 4),
                        "cohesive_guard": decision.cohesive_guard,
                        "candidates": mapped_cands,
                        "boundary_pages": boundary_pages,
                        "is_boundary_page": bool(pg_cands),
                        "page_candidates": pg_cands,
                        "horizontal_dividers": divs[pos],
                        "min_lex_cos": decision.min_lex_cos,
                        "max_lex_drop": decision.max_lex_drop,
                    }
                )

        # 3. Attach per-page text_hygiene status (and packet_detection when requested)
        final_out: list[OCRResult] = []
        for pos, res in enumerate(out):
            meta = dict(res.metadata)
            meta["text_hygiene"] = check_text_hygiene(res.text, min_alpha_chars=1).to_dict()
            if packet_meta_by_pos is not None:
                meta["packet_detection"] = packet_meta_by_pos[pos]
            final_out.append(replace(res, metadata=meta))
        return final_out

    def ocr_pdf(
        self,
        pdf_path: str | Path,
        *,
        dpi: int = 300,
        triage_dpi: int | None = None,
        page_indices: Sequence[int] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        batch_size: int = 16,
        use_native_text: bool | None = None,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        detect_packets: bool | None = None,
    ) -> list[OCRResult]:
        """OCR a PDF: emit clean native digital pages without rasterizing, then route remaining pages.

        Args:
            pdf_path: Path to the PDF document.
            dpi: Target rasterization DPI for visual OCR pages.
            triage_dpi: Optional lower DPI for initial Apple Vision layout triage.
            page_indices: Optional subset of 0-based page indices to process.
            output_format: Output format override (`"markdown"`, `"raw"`, or `"text"`).
            table_mode: Markdown table rendering mode (`"hybrid"`, `"gfm"` or `"html"`).
            batch_size: VLM batch size for escalated raster pages.
            use_native_text: Controls Tier-0 native PDF text bypass. When `None` (default),
                enabled only when `self.backend == "auto"`. Clean born-digital pages (including
                pages with small inline logos or charts) stay on Tier-0, whereas full-page or
                strip-tiled scanned pages with raster image coverage >= 70% are disqualified so
                hidden scanner OCR layers never bypass visual OCR. Pass `use_native_text=False`
                to explicitly disable Tier-0 native bypass and force visual OCR even on clean
                born-digital PDFs.
            max_pixels: Optional adaptive render pixel budget cap per page.
            detect_packets: Optional override for opt-in structural PDF packet boundary detection
                (defaults to `self.detect_packets`).
        """
        fmt = output_format or self.output_format
        tmode = table_mode or self.table_mode
        check_native = (self.backend == "auto") if use_native_text is None else bool(use_native_text)
        eff_detect_packets = self.detect_packets if detect_packets is None else bool(detect_packets)

        with self._ovis_document_suffix_scope():
            return self._ocr_pdf_scoped(
                pdf_path,
                dpi=dpi,
                triage_dpi=triage_dpi,
                page_indices=page_indices,
                output_format=fmt,
                table_mode=tmode,
                batch_size=batch_size,
                check_native=check_native,
                max_pixels=max_pixels,
                eff_detect_packets=eff_detect_packets,
            )

    def _ocr_pdf_scoped(
        self,
        pdf_path: str | Path,
        *,
        dpi: int,
        triage_dpi: int | None,
        page_indices: Sequence[int] | None,
        output_format: OutputFormat,
        table_mode: MarkdownTableMode,
        batch_size: int,
        check_native: bool,
        max_pixels: int | None,
        eff_detect_packets: bool,
    ) -> list[OCRResult]:
        fmt = output_format
        tmode = table_mode

        if check_native:
            t0 = time.perf_counter()
            native_pages = extract_native_pdf_text(pdf_path, page_indices=page_indices)
            inspect_ms = (time.perf_counter() - t0) * 1000.0
            per_page_inspect = inspect_ms / max(1, len(native_pages))

            ordered_results: dict[int, OCRResult] = {}
            ordered_indices = [p.page_index for p in native_pages]
            raster_indices: list[int] = []
            raster_native_hints: dict[int, str] = {}
            hybrid_entries: list[
                tuple[
                    RenderedPDFPage,
                    PageAnalysis | None,
                    list[tuple[RegionKind, str | None, tuple[float, float, float, float] | None, str | None, int]],
                ]
            ] = []
            for p in native_pages:
                eff_chars = p.native_body_char_count if p.native_body_char_count is not None else p.native_char_count
                hygiene = check_text_hygiene(p.native_text, min_alpha_chars=1) if eff_chars > 0 else None
                is_clean = (
                    p.native_control_char_count == 0
                    and p.native_garbled_ratio < _NATIVE_MAX_GARBLED_RATIO
                    and (hygiene is not None and hygiene.is_usable)
                )
                native_pa = (
                    analyze_page_from_lines(
                        p.lines,
                        None,
                        int(round(p.width_pt)),
                        int(round(p.height_pt)),
                        native_text=True,
                    )
                    if (is_clean and p.lines)
                    else None
                )
                native_reasons = (
                    _normalize_escalation_reasons(getattr(native_pa, "escalation_reasons", None))
                    if native_pa is not None
                    else frozenset()
                )
                layout_needs_vlm = bool(native_pa is not None and native_pa.needs_vlm)
                two_col_bypassed = bool(
                    layout_needs_vlm
                    and is_clean
                    and _is_clean_two_column_native_prose(p, native_pa, native_reasons=native_reasons)
                )
                if two_col_bypassed:
                    layout_needs_vlm = False
                is_dense_outlined_vector = (
                    p.image_count == 0
                    and p.path_count >= _NATIVE_OUTLINED_DENSE_MIN_PATHS
                    and p.path_count > eff_chars * _NATIVE_OUTLINED_DENSE_PATH_PER_CHAR
                )
                is_full_page_scan = p.image_count >= 1 and (
                    p.image_area_ratio >= _NATIVE_SCAN_IMAGE_AREA_RATIO
                    or p.max_image_area_ratio >= _NATIVE_SCAN_IMAGE_AREA_RATIO
                )
                has_form_widgets = int(getattr(p, "form_widget_count", 0) or 0) > 0
                can_native_eligible = (
                    is_clean
                    and not is_dense_outlined_vector
                    and not is_full_page_scan
                    and not has_form_widgets
                    and (
                        eff_chars >= _NATIVE_MIN_CHARS
                        or (eff_chars > 0 and p.image_count == 0 and p.path_count < _NATIVE_OUTLINED_TEXT_MAX_PATHS)
                    )
                )
                splice_handled = False
                if (
                    self.region_routing
                    and fmt == "markdown"
                    and can_native_eligible
                    and not two_col_bypassed
                    and (not layout_needs_vlm or bool(native_reasons))
                    and native_reasons.issubset(_ALLOWED_DIGITAL_SPLICE_REASONS)
                    and p.lines
                    and p.image_count == 0
                ):
                    specs, disp = analyze_digital_pdf_splice(p)
                    # Fail closed: allow `single_column_clean` to override only non-empty benign
                    # column-count false positives (`two_column_layout` / `multi_column_table`),
                    # never `financial_table`, `high_digit_density`, `formula_or_math`, empty/missing
                    # reasons when `needs_vlm=True`, or any future escalation reason.
                    if (
                        disp == "single_column_clean"
                        and native_reasons
                        and native_reasons.issubset(_ALLOWED_SINGLE_COL_CLEAN_REASONS)
                    ):
                        layout_needs_vlm = False
                    elif disp == "splice_tables" and specs:
                        hybrid_entries.append((p, native_pa, specs))
                        splice_handled = True

                if splice_handled:
                    continue
                if can_native_eligible and (not layout_needs_vlm):
                    ordered_results[p.page_index] = self._build_native_result(
                        p,
                        output_format=fmt,
                        table_mode=tmode,
                        inspect_ms=per_page_inspect,
                        native_analysis=native_pa,
                    )
                else:
                    raster_indices.append(p.page_index)
                    if is_clean and (not is_full_page_scan) and p.native_text and len(p.native_text.strip()) >= 20:
                        raster_native_hints[p.page_index] = p.native_text.strip()

            if hybrid_entries:
                spliced = self._try_hybrid_native_pdf_pages(
                    pdf_path,
                    hybrid_entries,
                    dpi=int(dpi),
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    inspect_ms_per_page=per_page_inspect,
                )
                for p_h, _pa_h, _sp_h in hybrid_entries:
                    if p_h.page_index in spliced:
                        ordered_results[p_h.page_index] = spliced[p_h.page_index]
                    else:
                        raster_indices.append(p_h.page_index)
                        if p_h.native_text and len(p_h.native_text.strip()) >= 20:
                            raster_native_hints[p_h.page_index] = p_h.native_text.strip()

            if raster_indices:
                for res in self._run_raster_pdf_pages(
                    pdf_path,
                    dpi=int(dpi),
                    triage_dpi=triage_dpi,
                    page_indices=raster_indices,
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=batch_size,
                    max_pixels=max_pixels,
                    native_pdf_texts=raster_native_hints or None,
                ):
                    ordered_results[res.page_index] = res

            return self._postprocess_pdf_results(
                pdf_path,
                [ordered_results[idx] for idx in ordered_indices],
                output_format=fmt,
                table_mode=tmode,
                detect_packets=eff_detect_packets,
            )

        raster_results = self._run_raster_pdf_pages(
            pdf_path,
            dpi=int(dpi),
            triage_dpi=triage_dpi,
            page_indices=page_indices,
            output_format=fmt,
            table_mode=tmode,
            batch_size=batch_size,
            max_pixels=max_pixels,
        )
        return self._postprocess_pdf_results(
            pdf_path,
            raster_results,
            output_format=fmt,
            table_mode=tmode,
            detect_packets=eff_detect_packets,
        )

    def ocr_parquet(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        input_col: str | None = None,
        shard_rows: int = 64,
        limit: int | None = None,
        resume: bool = True,
        compression: str = "zstd",
        dpi: int = 180,
        triage_dpi: int = 72,
        max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
        batch_size: int = 16,
        prompt: str | None = None,
        schema: str | dict[str, Any] | None = None,
        output_format: OutputFormat | None = None,
        table_mode: MarkdownTableMode | None = None,
        skip_errors: bool = False,
    ) -> dict[str, Any]:
        """Stream PDF/image rows from Parquet file(s) with atomic sharded checkpoints and resume."""
        import io
        import json
        import os

        import pyarrow as pa
        import pyarrow.parquet as pq
        from fast_shared.parquet_pipeline import (
            _load_manifest,
            _resolve_parquet_compression,
            _save_manifest,
            resolve_input_files,
        )

        files = resolve_input_files(input_path)
        out_raw = str(output_path).strip()
        single_file_target = out_raw.lower().endswith(".parquet")
        out_target = Path(out_raw).expanduser().resolve()
        shard_dir = (
            out_target.parent / f".{out_target.stem}_shards"
            if single_file_target
            else out_target
        )
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = shard_dir / "manifest.json"
        if single_file_target:
            out_target.parent.mkdir(parents=True, exist_ok=True)

        step = max(1, int(shard_rows))
        eff_bs = max(1, int(batch_size))
        row_budget = None if limit is None else max(0, int(limit))
        fmt: OutputFormat = output_format or self.output_format
        tmode: MarkdownTableMode = table_mode or self.table_mode
        schema_cfg = (
            None
            if schema is None
            else (schema if isinstance(schema, str) else json.dumps(schema, sort_keys=True, ensure_ascii=False))
        )
        run_config: dict[str, Any] = {
            "backend": self.backend,
            "output_format": fmt,
            "table_mode": tmode,
            "strict_markdown_grammar": bool(self.strict_markdown_grammar),
            "dpi": int(dpi),
            "triage_dpi": int(triage_dpi),
            "max_pixels": None if max_pixels is None else int(max_pixels),
            "prompt": prompt,
            "schema": schema_cfg,
            "input_col": input_col,
            "shard_rows": step,
            "input_files": [[f.name, int(f.stat().st_size)] for f in files],
        }
        if self.conformal_escalation_rule is not None:
            run_config["target_unescalated_risk"] = self.conformal_escalation_rule.alpha
            if self.conformal_escalation_rule.guarantee_type != DEFAULT_CONFORMAL_GUARANTEE_TYPE:
                run_config["conformal_guarantee"] = self.conformal_escalation_rule.guarantee_type
            if self.conformal_escalation_rule.delta is not None:
                run_config["conformal_delta"] = self.conformal_escalation_rule.delta
            if self.conformal_escalation_rule.grid_size is not None:
                run_config["conformal_grid_size"] = self.conformal_escalation_rule.grid_size
            run_config["conformal_threshold_kind"] = self.conformal_escalation_rule.threshold_kind
            run_config["conformal_threshold"] = self.conformal_escalation_rule.threshold
            run_config["conformal_calibration_sha256"] = self.conformal_escalation_rule.calibration_sha256

        prev_manifest: dict[str, Any] = _load_manifest(manifest_path) if resume else {}
        config_matches = (
            bool(prev_manifest)
            and isinstance(prev_manifest.get("config"), dict)
            and prev_manifest.get("config") == run_config
        )
        if not resume or (prev_manifest and not config_matches):
            completed_shards: dict[str, dict[str, Any]] = {}
            for stale in shard_dir.glob("part-*.parquet"):
                stale.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        else:
            completed_raw = prev_manifest.get("completed_shards")
            completed_shards = dict(completed_raw) if isinstance(completed_raw, dict) else {}

        manifest: dict[str, Any] = {
            "version": 2,
            "input_path": str(input_path),
            "backend": self.backend,
            "output_format": fmt,
            "table_mode": tmode,
            "shard_rows": step,
            "config": run_config,
            "completed_shards": completed_shards,
        }

        total_rows = 0
        processed_rows = 0
        skipped_rows = 0
        valid_rows = 0
        completed_count = 0
        skipped_count = 0
        total_ms = 0.0
        shard_files: list[Path] = []
        global_shard_idx = 0

        def _is_valid_json_text(txt: str) -> bool:
            try:
                json.loads(txt)
                return True
            except Exception:
                return False

        def _resolve_rel_path(raw_val: str, base_file: Path) -> Path:
            p = Path(raw_val).expanduser()
            if not p.is_file():
                rel = base_file.parent / p
                if rel.is_file():
                    return rel
            return p

        def _format_image_outcome(res: OCRResult) -> tuple[str, str, bool, float, dict[str, Any]]:
            if schema is not None:
                is_valid = _is_valid_json_text(res.text)
            elif res.markdown_validation is not None:
                is_valid = bool(res.markdown_validation.valid)
            else:
                is_valid = bool(res.text.strip())
            meta = {
                "page_count": 1,
                "page_index": int(res.page_index),
                "output_format": res.output_format,
                "table_mode": res.table_mode,
                "rotation_applied_cw": int(res.rotation_applied_cw),
                "finish_reason": res.finish_reason,
                "generated_tokens": int(res.timings.generated_tokens),
                "decode_tps": float(res.timings.decode_tps),
                "metadata": res.metadata,
            }
            return res.text, res.backend_used, is_valid, float(res.timings.total_ms), meta

        def _ocr_pdf_row(
            pdf_p: Path,
            page_idxs: list[int] | None,
        ) -> tuple[str, str, bool, float, dict[str, Any]]:
            if schema is not None or prompt is not None:
                if self.backend == "apple-vision":
                    raise ValueError("Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'.")
                rendered_pages = render_pdf_pages(
                    pdf_p,
                    dpi=int(dpi),
                    page_indices=page_idxs,
                    include_native_text=False,
                    max_pixels=max_pixels,
                )
                ovis = self._get_ovis_engine()
                valid_rp = [rp for rp in rendered_pages if rp.image is not None]
                imgs_rp = [rp.image for rp in valid_rp if rp.image is not None]
                idxs_rp = [rp.page_index for rp in valid_rp]
                try:
                    pages = ovis.ocr_images(
                        imgs_rp,
                        page_indices=idxs_rp,
                        prompt=prompt,
                        schema=schema,
                        output_format=fmt,
                        table_mode=tmode,
                        batch_size=eff_bs,
                    )
                finally:
                    for im_rp in imgs_rp:
                        im_rp.close()
            else:
                pages = self.ocr_pdf(
                    pdf_p,
                    dpi=int(dpi),
                    triage_dpi=int(triage_dpi),
                    page_indices=page_idxs,
                    output_format=fmt,
                    table_mode=tmode,
                    batch_size=eff_bs,
                    max_pixels=max_pixels,
                )
            ocr_txt = "\n\n".join(r.text for r in pages)
            backends = ",".join(dict.fromkeys(r.backend_used for r in pages)) if pages else self.backend
            if schema is not None:
                is_valid = bool(pages) and all(_is_valid_json_text(r.text) for r in pages)
            else:
                is_valid = bool(pages) and all(
                    (r.markdown_validation.valid if r.markdown_validation is not None else bool(r.text.strip()))
                    for r in pages
                )
            row_ms = sum(float(r.timings.total_ms) for r in pages)
            meta = {
                "page_count": len(pages),
                "page_indices": [int(r.page_index) for r in pages],
                "output_format": pages[0].output_format if pages else fmt,
                "table_mode": pages[0].table_mode if pages else tmode,
                "finish_reasons": [r.finish_reason for r in pages],
                "generated_tokens": sum(int(r.timings.generated_tokens) for r in pages),
                "metadata": pages[0].metadata if len(pages) == 1 else [r.metadata for r in pages],
            }
            return ocr_txt, backends, is_valid, row_ms, meta

        def _process_shard_table(
            slice_table: pa.Table,
            src_file: Path,
            shard_path: Path,
            shard_key: str,
            row_start: int,
            row_end: int,
        ) -> None:
            nonlocal completed_count, processed_rows, total_rows, valid_rows, total_ms
            shard_len = int(slice_table.num_rows)
            cols = slice_table.to_pydict()
            row_outcomes: list[tuple[str, str, bool, float, dict[str, Any]] | None] = [None] * shard_len
            pending_image_rows: list[tuple[int, Any]] = []

            for r_idx in range(shard_len):
                try:
                    cand_cols = (
                        [input_col]
                        if input_col is not None
                        else [c for c in ("pdf_path", "image_path", "image_bytes", "image") if c in cols]
                    )
                    chosen_col: str | None = None
                    raw_val: Any = None
                    for col_name in cand_cols:
                        if col_name not in cols:
                            raise KeyError(
                                f"Column {col_name!r} not found in {src_file.name}; available={list(cols)}"
                            )
                        val = cols[col_name][r_idx]
                        if val is not None:
                            chosen_col = col_name
                            raw_val = val
                            break
                    if chosen_col is None:
                        raise ValueError(f"No non-null OCR source found at row {r_idx} of {src_file.name}")

                    if chosen_col == "pdf_path" or (
                        isinstance(raw_val, (str, Path)) and str(raw_val).lower().endswith(".pdf")
                    ):
                        pdf_p = _resolve_rel_path(str(raw_val), src_file)
                        page_idxs: list[int] | None = None
                        if "page_index" in cols and cols["page_index"][r_idx] is not None:
                            page_idxs = [int(cols["page_index"][r_idx])]
                        row_outcomes[r_idx] = _ocr_pdf_row(pdf_p, page_idxs)
                    else:
                        pending_image_rows.append((r_idx, raw_val))
                except Exception as exc:
                    if not skip_errors:
                        raise
                    row_outcomes[r_idx] = (
                        "",
                        f"error:{self.backend}",
                        False,
                        0.0,
                        {"error": f"{type(exc).__name__}: {exc}"},
                    )

            for c0 in range(0, len(pending_image_rows), eff_bs):
                chunk = pending_image_rows[c0 : c0 + eff_bs]
                opened_images: list[Image.Image] = []
                batch_items: list[tuple[int, Image.Image | Path]] = []
                try:
                    for r_idx, raw_val in chunk:
                        try:
                            if isinstance(raw_val, dict):
                                if raw_val.get("bytes") is not None:
                                    rgb = _decode_bytes_to_rgb_white(bytes(raw_val["bytes"]))
                                    opened_images.append(rgb)
                                    img_src: Image.Image | Path = rgb
                                elif raw_val.get("path"):
                                    img_src = _resolve_rel_path(str(raw_val["path"]), src_file)
                                else:
                                    raise ValueError(f"Unsupported image dict at row {r_idx}: keys={list(raw_val)}")
                            elif isinstance(raw_val, (bytes, bytearray, memoryview)):
                                rgb = _decode_bytes_to_rgb_white(bytes(raw_val))
                                opened_images.append(rgb)
                                img_src = rgb
                            else:
                                img_src = _resolve_rel_path(str(raw_val), src_file)
                            batch_items.append((r_idx, img_src))
                        except Exception as exc:
                            if not skip_errors:
                                raise
                            row_outcomes[r_idx] = (
                                "",
                                f"error:{self.backend}",
                                False,
                                0.0,
                                {"error": f"{type(exc).__name__}: {exc}"},
                            )

                    if batch_items:
                        batch_srcs = [src for _, src in batch_items]
                        try:
                            if schema is not None or prompt is not None:
                                if self.backend == "apple-vision":
                                    raise ValueError(
                                        "Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'."
                                    )
                                ovis = self._get_ovis_engine()
                                ovis_batch_fn = getattr(ovis, "ocr_images", None)
                                if callable(ovis_batch_fn):
                                    kw = _filter_accepted_kwargs(
                                        ovis_batch_fn,
                                        {
                                            "prompt": prompt,
                                            "schema": schema,
                                            "output_format": fmt,
                                            "table_mode": tmode,
                                            "batch_size": eff_bs,
                                        },
                                    )
                                    batch_res = list(ovis_batch_fn(batch_srcs, **kw))
                                else:
                                    batch_res = [
                                        ovis.ocr_image(
                                            src,
                                            prompt=prompt,
                                            schema=schema,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                        for src in batch_srcs
                                    ]
                            else:
                                batch_res = self.ocr_images(
                                    batch_srcs,
                                    output_format=fmt,
                                    table_mode=tmode,
                                    batch_size=eff_bs,
                                )
                            if len(batch_res) != len(batch_items):
                                raise RuntimeError(
                                    f"ocr_images returned {len(batch_res)} results for {len(batch_items)} rows"
                                )
                            for (r_idx, _), res in zip(batch_items, batch_res):
                                row_outcomes[r_idx] = _format_image_outcome(res)
                        except Exception:
                            if not skip_errors:
                                raise
                            for r_idx, src in batch_items:
                                try:
                                    if schema is not None or prompt is not None:
                                        if self.backend == "apple-vision":
                                            raise ValueError(
                                                "Parquet `schema`/`prompt` extraction requires backend 'ovis' or 'auto'."
                                            )
                                        res = self._get_ovis_engine().ocr_image(
                                            src,
                                            prompt=prompt,
                                            schema=schema,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                    else:
                                        res = self.ocr_image(
                                            src,
                                            output_format=fmt,
                                            table_mode=tmode,
                                        )
                                    row_outcomes[r_idx] = _format_image_outcome(res)
                                except Exception as row_exc:
                                    row_outcomes[r_idx] = (
                                        "",
                                        f"error:{self.backend}",
                                        False,
                                        0.0,
                                        {"error": f"{type(row_exc).__name__}: {row_exc}"},
                                    )
                finally:
                    for opened_rgb in opened_images:
                        opened_rgb.close()

            ocr_texts: list[str] = []
            backends: list[str] = []
            valids: list[bool] = []
            row_times: list[float] = []
            meta_jsons: list[str] = []
            shard_valid = 0
            shard_ms = 0.0
            for outcome in row_outcomes:
                assert outcome is not None
                txt, b_used, ok, r_ms, meta = outcome
                ocr_texts.append(txt)
                backends.append(b_used)
                valids.append(bool(ok))
                row_times.append(round(float(r_ms), 3))
                meta_jsons.append(json.dumps(meta, ensure_ascii=False))
                if ok:
                    shard_valid += 1
                shard_ms += float(r_ms)

            out_cols = {
                name: slice_table.column(name)
                for name in slice_table.column_names
                if name not in ("ocr_text", "backend_used", "ocr_valid", "total_ms", "metadata_json")
            }
            out_cols["ocr_text"] = pa.array(ocr_texts, type=pa.string())
            out_cols["backend_used"] = pa.array(backends, type=pa.string())
            out_cols["ocr_valid"] = pa.array(valids, type=pa.bool_())
            out_cols["total_ms"] = pa.array(row_times, type=pa.float64())
            out_cols["metadata_json"] = pa.array(meta_jsons, type=pa.string())
            out_table = pa.table(out_cols)

            tmp_shard = shard_path.with_name(f".{shard_path.name}.tmp.{os.getpid()}")
            try:
                pq.write_table(
                    out_table,
                    str(tmp_shard),
                    compression=_resolve_parquet_compression(out_table.schema, compression),
                )
                os.replace(tmp_shard, shard_path)
            except BaseException:
                tmp_shard.unlink(missing_ok=True)
                raise

            completed_shards[shard_key] = {
                "file": shard_path.name,
                "source_file": str(src_file),
                "row_start": int(row_start),
                "row_end": int(row_end),
                "rows": int(shard_len),
                "valid_rows": int(shard_valid),
                "total_ms": round(shard_ms, 3),
            }
            _save_manifest(manifest_path, manifest)

            shard_files.append(shard_path)
            completed_count += 1
            processed_rows += shard_len
            total_rows += shard_len
            valid_rows += shard_valid
            total_ms += shard_ms

        for file_idx, src_file in enumerate(files):
            pf = pq.ParquetFile(src_file)
            file_rows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
            if file_rows <= 0:
                continue
            remaining_for_file = file_rows if row_budget is None else min(file_rows, max(0, row_budget - total_rows))
            if remaining_for_file <= 0:
                break

            pending_shards: list[tuple[int, int, str, Path]] = []
            for row_start in range(0, remaining_for_file, step):
                row_end = min(remaining_for_file, row_start + step)
                shard_len = row_end - row_start
                shard_key = f"{file_idx:04d}:{src_file.name}:{row_start}:{row_end}"
                shard_name = f"part-{global_shard_idx:05d}.parquet"
                shard_path = shard_dir / shard_name
                global_shard_idx += 1

                prev_entry = completed_shards.get(shard_key) if resume else None
                if prev_entry is not None:
                    prev_file = shard_dir / str(prev_entry.get("file", shard_name))
                    if (
                        prev_file.is_file()
                        and prev_file.stat().st_size > 0
                        and int(prev_entry.get("rows", shard_len)) == shard_len
                    ):
                        shard_files.append(prev_file)
                        skipped_count += 1
                        skipped_rows += shard_len
                        total_rows += shard_len
                        valid_rows += int(prev_entry.get("valid_rows", 0))
                        total_ms += float(prev_entry.get("total_ms", 0.0))
                        continue

                pending_shards.append((row_start, row_end, shard_key, shard_path))

            if not pending_shards:
                continue

            rg_bounds: list[tuple[int, int, int]] = []
            cur_rg_row = 0
            for rg_idx in range(pf.num_row_groups):
                rg_rows = int(pf.metadata.row_group(rg_idx).num_rows)
                rg_bounds.append((rg_idx, cur_rg_row, cur_rg_row + rg_rows))
                cur_rg_row += rg_rows

            p_idx = 0
            accum_batches: list[pa.RecordBatch] = []
            accum_rows = 0
            for rg_idx, rg_start, rg_end in rg_bounds:
                if p_idx >= len(pending_shards):
                    break
                if not any(s0 < rg_end and s1 > rg_start for s0, s1, _, _ in pending_shards[p_idx:]):
                    continue
                cur_rb_row = rg_start
                for rb in pf.iter_batches(batch_size=step, row_groups=[rg_idx]):
                    rb_start = cur_rb_row
                    rb_end = rb_start + int(rb.num_rows)
                    cur_rb_row = rb_end
                    while p_idx < len(pending_shards):
                        s0, s1, shard_key, shard_path = pending_shards[p_idx]
                        if s0 >= rb_end:
                            break
                        if s1 <= rb_start:
                            p_idx += 1
                            continue
                        ov_start = max(s0, rb_start)
                        ov_end = min(s1, rb_end)
                        need_start = s0 + accum_rows
                        if ov_end > need_start:
                            slice_start = max(0, max(ov_start, need_start) - rb_start)
                            slice_len = ov_end - max(ov_start, need_start)
                            if slice_len > 0:
                                accum_batches.append(rb.slice(slice_start, slice_len))
                                accum_rows += slice_len
                        if accum_rows == (s1 - s0):
                            slice_table = pa.Table.from_batches(accum_batches, schema=rb.schema)
                            accum_batches.clear()
                            accum_rows = 0
                            _process_shard_table(slice_table, src_file, shard_path, shard_key, s0, s1)
                            p_idx += 1
                        else:
                            break

        final_output: Path = out_target if single_file_target else shard_dir
        if single_file_target:
            tmp_final = out_target.with_name(f".{out_target.name}.tmp.{os.getpid()}")
            writer: pq.ParquetWriter | None = None
            try:
                if shard_files:
                    for sp in shard_files:
                        tbl = pq.read_table(sp)
                        if writer is None:
                            writer = pq.ParquetWriter(
                                str(tmp_final),
                                tbl.schema,
                                compression=_resolve_parquet_compression(tbl.schema, compression),
                            )
                        writer.write_table(tbl)
                else:
                    empty_tbl = pa.table(
                        {
                            "ocr_text": pa.array([], type=pa.string()),
                            "backend_used": pa.array([], type=pa.string()),
                            "ocr_valid": pa.array([], type=pa.bool_()),
                            "total_ms": pa.array([], type=pa.float64()),
                            "metadata_json": pa.array([], type=pa.string()),
                        }
                    )
                    pq.write_table(empty_tbl, str(tmp_final))
                if writer is not None:
                    writer.close()
                    writer = None
                os.replace(tmp_final, out_target)
            except BaseException:
                if writer is not None:
                    writer.close()
                tmp_final.unlink(missing_ok=True)
                raise
            shutil.rmtree(shard_dir, ignore_errors=True)

        return {
            "input_files": [str(f) for f in files],
            "output_path": str(final_output),
            "shard_dir": str(shard_dir),
            "manifest_path": str(manifest_path),
            "total_rows": int(total_rows),
            "processed_rows": int(processed_rows),
            "skipped_rows": int(skipped_rows),
            "completed_shards": int(completed_count),
            "skipped_shards": int(skipped_count),
            "valid_rows": int(valid_rows),
            "total_ms": round(total_ms, 3),
            "shard_files": [] if single_file_target else [str(p) for p in shard_files],
        }

    def close(self) -> None:
        """Release the lazily initialized VLM engine if loaded."""
        if self._ovis is not None:
            close_fn = getattr(self._ovis, "close", None)
            if callable(close_fn):
                close_fn()
            self._ovis = None

    def __enter__(self) -> AutoOCRPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class FastOCR(AutoOCRPipeline):
    """High-level facade for zero-training Apple Silicon OCR (`apple-vision`, `ovis`, or `auto`)."""

    @property
    def pipeline(self) -> AutoOCRPipeline:
        return self


def ocr_parquet(
    input_path: str | Path,
    output_path: str | Path,
    *,
    backend: OCRBackend = "auto",
    model_path: str | Path | None = None,
    input_col: str | None = None,
    shard_rows: int = 64,
    limit: int | None = None,
    resume: bool = True,
    compression: str = "zstd",
    dpi: int = 180,
    triage_dpi: int = 72,
    max_pixels: int | None = DEFAULT_MAX_PDF_PIXELS,
    batch_size: int = 16,
    prompt: str | None = None,
    schema: str | dict[str, Any] | None = None,
    output_format: OutputFormat = "markdown",
    table_mode: MarkdownTableMode = DEFAULT_TABLE_MODE,
    strict_markdown_grammar: bool = False,
    zoom_recover: ZoomRecoverMode = False,
    adaptive_resolution: bool = True,
    deskew: bool | str = "auto",
    region_routing: bool = False,
    speculative: SpeculativeMode = "auto",
    kv_i8: bool | str | None = None,
    gdn_state_mode: str | None = None,
    drop_white_patches: bool | None = None,
    latin_only: bool | None = None,
    low_confidence_escape: bool | None = None,
    prompt_first: bool = False,
    target_unescalated_risk: float | None = None,
    conformal_calibration_path: str | Path | None = None,
    conformal_guarantee: ConformalGuaranteeType = DEFAULT_CONFORMAL_GUARANTEE_TYPE,
    conformal_delta: float = DEFAULT_CONFORMAL_DELTA,
    conformal_grid_size: int = DEFAULT_CONFORMAL_GRID_SIZE,
    memory_limit_gb: float | None = None,
    cache_limit_gb: float | None = None,
    skip_errors: bool = False,
    pipeline: AutoOCRPipeline | None = None,
) -> dict[str, Any]:
    """Stream OCR across Parquet document/image rows with sharded checkpoints and resume."""
    if pipeline is not None:
        return pipeline.ocr_parquet(
            input_path,
            output_path,
            input_col=input_col,
            shard_rows=shard_rows,
            limit=limit,
            resume=resume,
            compression=compression,
            dpi=dpi,
            triage_dpi=triage_dpi,
            max_pixels=max_pixels,
            batch_size=batch_size,
            prompt=prompt,
            schema=schema,
            output_format=output_format,
            table_mode=table_mode,
            skip_errors=skip_errors,
        )
    with AutoOCRPipeline(
        backend=backend,
        output_format=output_format,
        table_mode=table_mode,
        strict_markdown_grammar=strict_markdown_grammar,
        zoom_recover=zoom_recover,
        model_path=model_path,
        adaptive_resolution=adaptive_resolution,
        deskew=deskew,
        region_routing=region_routing,
        speculative=speculative,
        kv_i8=kv_i8,
        gdn_state_mode=gdn_state_mode,
        drop_white_patches=drop_white_patches,
        latin_only=latin_only,
        low_confidence_escape=low_confidence_escape,
        prompt_first=prompt_first,
        target_unescalated_risk=target_unescalated_risk,
        conformal_calibration_path=conformal_calibration_path,
        conformal_guarantee=conformal_guarantee,
        conformal_delta=conformal_delta,
        conformal_grid_size=conformal_grid_size,
        memory_limit_gb=memory_limit_gb,
        cache_limit_gb=cache_limit_gb,
    ) as pipe:
        return pipe.ocr_parquet(
            input_path,
            output_path,
            input_col=input_col,
            shard_rows=shard_rows,
            limit=limit,
            resume=resume,
            compression=compression,
            dpi=dpi,
            triage_dpi=triage_dpi,
            max_pixels=max_pixels,
            batch_size=batch_size,
            prompt=prompt,
            schema=schema,
            output_format=output_format,
            table_mode=table_mode,
            skip_errors=skip_errors,
        )


__all__ = [
    "AutoOCRPipeline",
    "FastOCR",
    "ocr_parquet",
]
