"""Pure CPU unit tests for OCR-3 Option B zero-pickle `SharedMemory` parallel Apple Vision batching."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import gc
import io
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
import weakref

import numpy as np
from PIL import Image
import pytest

from fast_ocr.apple_vision import (
    AppleVisionOCR,
    _NativeVisionRunner,
    _build_uncompressed_rgb_tiff_header,
)
import fast_ocr.pipeline as pipe_mod
from fast_ocr.types import OCRResult

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _make_marked_image(page_id: int, rot_cw: int, size: tuple[int, int] = (1000, 800)) -> Image.Image:
    """Create a large RGB image encoding `page_id` in background and `rot_cw` along the left edge."""
    w, h = size
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = (250 - (page_id % 100), 250, 250)
    if rot_cw != 0:
        arr[:, :5] = ((rot_cw // 90) % 4, 200, 50)
    return Image.fromarray(arr, mode="RGB")


def _make_exif_rotated_image(page_id: int, size: tuple[int, int] = (1000, 800)) -> Image.Image:
    """Create a PIL Image carrying EXIF Orientation=6 (90 deg CW) so `exif_transpose` swaps dimensions."""
    im = _make_marked_image(page_id, 0, size=size)
    exif = im.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    im.save(buf, format="PNG", exif=exif.tobytes())
    buf.seek(0)
    loaded = Image.open(buf)
    loaded.load()
    return loaded


class _DeterministicRunner(_NativeVisionRunner):
    """Synthetic `_NativeVisionRunner` subclass accepting `bytes | memoryview` deterministically."""

    def __init__(self, *, jitter: bool = False) -> None:
        self._tls = threading.local()
        self.revision = 3
        self._jitter = jitter
        self.seen_buffer_types: list[str] = []
        self._lock = threading.Lock()

    def _decode_marker(self, rgb_bytes: bytes | bytearray | memoryview, width: int, height: int) -> tuple[int, int]:
        mid_y = height // 2
        off_c = (mid_y * width + (width // 2)) * 3
        page_id = 250 - int(rgb_bytes[off_c])
        off_edge = (mid_y * width + 2) * 3
        er, eg, eb = int(rgb_bytes[off_edge]), int(rgb_bytes[off_edge + 1]), int(rgb_bytes[off_edge + 2])
        rot_needed = int(er) * 90 if (eg == 200 and eb == 50) else 0
        return page_id, rot_needed

    def recognize_with_vectors(
        self,
        rgb_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
    ) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]]]:
        with self._lock:
            self.seen_buffer_types.append(type(rgb_bytes).__name__)
        page_id, rot_needed = self._decode_marker(rgb_bytes, width, height)
        if self._jitter:
            time.sleep(0.003 * (1 + (page_id % 4)))
        vec_map = {
            0: (100.0, 0.0),
            90: (0.0, 100.0),
            180: (-100.0, 0.0),
            270: (0.0, -100.0),
        }
        vec = vec_map.get(rot_needed, (100.0, 0.0))
        dets = [
            (f"Page {page_id} header {width}x{height}", 0.99, [0.10, 0.80, 0.50, 0.04]),
            (f"Page {page_id} body alpha", 0.98, [0.10, 0.65, 0.60, 0.04]),
            (f"Page {page_id} body beta", 0.97, [0.10, 0.50, 0.55, 0.04]),
            (f"Page {page_id} footer tag", 0.96, [0.10, 0.35, 0.45, 0.04]),
        ]
        return dets, [vec] * len(dets)


def test_uncompressed_rgb_tiff_header_roundtrip_even_and_odd_dims_cpu() -> None:
    """Verify the 140-byte baseline RGB TIFF header decodes pixel-identically for even and odd widths."""
    rng = np.random.default_rng(17)
    for w, h in ((64, 48), (1001, 77), (17, 19)):
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        raw = arr.tobytes()
        hdr = _build_uncompressed_rgb_tiff_header(w, h)
        assert len(hdr) == 140
        with io.BytesIO(hdr + raw) as bio, Image.open(bio) as decoded:
            assert decoded.format == "TIFF"
            assert decoded.mode == "RGB"
            assert decoded.size == (w, h)
            assert np.array_equal(np.asarray(decoded, dtype=np.uint8), arr)


def test_native_vision_runner_deterministic_nsdata_teardown_and_request_reuse_cpu() -> None:
    """Verify `NSMutableData` + `initWithData_options_` teardown before pool exit, request reuse, and `object.__new__`."""
    uninit = object.__new__(_NativeVisionRunner)
    assert uninit.last_vectors == []
    uninit.last_vectors = [(1.0, 2.0)]
    assert uninit.last_vectors == [(1.0, 2.0)]

    live_lock = threading.Lock()
    pool_enter_count = 0
    pool_exit_count = 0
    alive_buffers_at_pool_exit: list[int] = []
    request_ids: set[int] = set()
    init_with_data_calls = 0
    init_with_cgimage_calls = 0

    class _TrackedMutableData:
        def __init__(self, cap: int) -> None:
            self.cap = cap
            self.buf = bytearray()

        def appendBytes_length_(self, data: bytes | memoryview, n: int) -> None:
            assert len(data) == n
            self.buf.extend(bytes(data))

    class _FakePoint:
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    class _FakeSize:
        def __init__(self, width: float, height: float) -> None:
            self.width, self.height = width, height

    class _FakeRect:
        def __init__(self, x: float, y: float, w: float, h: float) -> None:
            self.origin = _FakePoint(x, y)
            self.size = _FakeSize(w, h)

    class _FakeObs:
        def __init__(self, text: str) -> None:
            self._text = text

        def text(self) -> str:
            return self._text

        def confidence(self) -> float:
            return 0.99

        def boundingBox(self) -> _FakeRect:
            return _FakeRect(0.1, 0.7, 0.5, 0.05)

        def topLeft(self) -> _FakePoint:
            return _FakePoint(0.1, 0.75)

        def topRight(self) -> _FakePoint:
            return _FakePoint(0.6, 0.75)

    class _FakeReq:
        def __init__(self) -> None:
            self._results: list[_FakeObs] = []

        def setRecognitionLevel_(self, _v: int) -> None:
            pass

        def setRecognitionLanguages_(self, _langs: list[str]) -> None:
            pass

        def setUsesLanguageCorrection_(self, _v: bool) -> None:
            pass

        def results(self) -> list[_FakeObs]:
            return self._results

    class _FakeHandler:
        def __init__(self, tiff_data: _TrackedMutableData) -> None:
            self._tiff_data = tiff_data

        def performRequests_error_(self, reqs: list[_FakeReq], _err: Any) -> tuple[bool, None]:
            # First pixel byte sits immediately after the 140-byte TIFF header
            tag_byte = self._tiff_data.buf[140]
            reqs[0]._results = [_FakeObs(f"tiff-b{tag_byte}")]
            return True, None

    thread_refs = threading.local()

    class _FakeObjc:
        @staticmethod
        @contextmanager
        def autorelease_pool():
            nonlocal pool_enter_count, pool_exit_count
            thread_refs.refs = []
            with live_lock:
                pool_enter_count += 1
            try:
                yield
            finally:
                gc.collect()
                still_alive = sum(1 for r in thread_refs.refs if r() is not None)
                with live_lock:
                    alive_buffers_at_pool_exit.append(still_alive)
                    pool_exit_count += 1

    class _FakeFoundation:
        NSData = object()

        class NSMutableData:
            @staticmethod
            def alloc() -> Any:
                class _Alloc:
                    @staticmethod
                    def initWithCapacity_(cap: int) -> _TrackedMutableData:
                        obj = _TrackedMutableData(cap)
                        thread_refs.refs.append(weakref.ref(obj))
                        return obj

                return _Alloc

    class _FakeQuartz:
        kCGBitmapByteOrderDefault = 0
        kCGImageAlphaNone = 0
        kCGRenderingIntentDefault = 0

        @staticmethod
        def CGDataProviderCreateWithCFData(_ns_data: Any) -> Any:
            raise AssertionError("CGDataProviderCreateWithCFData must not be called on normal TIFF data path")

        @staticmethod
        def CGColorSpaceCreateDeviceRGB() -> Any:
            raise AssertionError("CGColorSpaceCreateDeviceRGB must not be called on normal TIFF data path")

        @staticmethod
        def CGImageCreate(*_a: Any) -> Any:
            raise AssertionError("CGImageCreate must not be called on normal TIFF data path")

    class _FakeVision:
        class VNRecognizeTextRequest:
            @staticmethod
            def alloc() -> Any:
                class _Alloc:
                    @staticmethod
                    def init() -> _FakeReq:
                        req = _FakeReq()
                        with live_lock:
                            request_ids.add(id(req))
                        return req

                return _Alloc

        class VNImageRequestHandler:
            @staticmethod
            def alloc() -> Any:
                class _Alloc:
                    @staticmethod
                    def initWithData_options_(data: _TrackedMutableData, _opts: Any) -> _FakeHandler:
                        nonlocal init_with_data_calls
                        with live_lock:
                            init_with_data_calls += 1
                        h = _FakeHandler(data)
                        thread_refs.refs.append(weakref.ref(h))
                        return h

                    @staticmethod
                    def initWithCGImage_options_(_cg: Any, _opts: Any) -> Any:
                        nonlocal init_with_cgimage_calls
                        with live_lock:
                            init_with_cgimage_calls += 1
                        raise AssertionError("initWithCGImage_options_ must not be called on normal TIFF data path")

                return _Alloc

    runner = object.__new__(_NativeVisionRunner)
    runner.foundation = _FakeFoundation
    runner.quartz = _FakeQuartz
    runner.vision = _FakeVision
    runner.objc = _FakeObjc
    runner._level_val = 0
    runner._languages = ("en-US",)
    runner._language_correction = True
    runner._tls = threading.local()
    runner.revision = 3

    # Test with sliced memoryview across 6 pages (Guardrail 3B-1 + zero per-page buffer retention)
    shm = shared_memory.SharedMemory(create=True, size=20 * 10 * 3 + 64)
    try:
        for i in range(6):
            mv = shm.buf[12 : 12 + 20 * 10 * 3]
            mv[0] = i
            try:
                dets, _vecs = runner.recognize_with_vectors(mv, 20, 10)
            finally:
                mv.release()
                del mv
            assert dets[0][0] == f"tiff-b{i}"
    finally:
        shm.close()
        shm.unlink()

    assert init_with_data_calls == 6
    assert init_with_cgimage_calls == 0
    assert pool_enter_count == 6 and pool_exit_count == 6
    # Every NSMutableData and VNImageRequestHandler must be freed BEFORE autorelease_pool exits!
    assert alive_buffers_at_pool_exit == [0] * 6
    # Single-thread/worker reuses ONE VNRecognizeTextRequest (no per-page request churn)
    assert len(request_ids) == 1


def test_native_vision_runner_nonreentrant_lazyimport_pop_regression_cpu() -> None:
    """Regression test: PyObjC lazy module symbols are resolved once upfront, never racing on `funcmap.pop`."""
    lazy_getattr_tids: list[int] = []

    class _NonReentrantLazyModule:
        def __init__(self, symbols: dict[str, Any]) -> None:
            self._funcmap = dict(symbols)
            self._resolved: dict[str, Any] = {}

        def __getattr__(self, name: str) -> Any:
            if name in self._resolved:
                return self._resolved[name]
            if name not in self._funcmap:
                raise AttributeError(name)
            lazy_getattr_tids.append(threading.get_ident())
            time.sleep(0.005)
            val = self._funcmap.pop(name)
            self._resolved[name] = val
            return val

    class _Pt:
        def __init__(self, x: float, y: float) -> None:
            self.x, self.y = x, y

    class _Sz:
        def __init__(self, w: float, h: float) -> None:
            self.width, self.height = w, h

    class _Rect:
        def __init__(self) -> None:
            self.origin = _Pt(0.1, 0.7)
            self.size = _Sz(0.5, 0.05)

    class _Obs:
        def __init__(self, txt: str) -> None:
            self._txt = txt

        def text(self) -> str:
            return self._txt

        def confidence(self) -> float:
            return 0.99

        def boundingBox(self) -> _Rect:
            return _Rect()

        def topLeft(self) -> _Pt:
            return _Pt(0.1, 0.75)

        def topRight(self) -> _Pt:
            return _Pt(0.6, 0.75)

    class _Req:
        def __init__(self) -> None:
            self._res: list[_Obs] = []

        def setRecognitionLevel_(self, _v: int) -> None:
            pass

        def setRecognitionLanguages_(self, _l: list[str]) -> None:
            pass

        def setUsesLanguageCorrection_(self, _v: bool) -> None:
            pass

        def results(self) -> list[_Obs]:
            return self._res

    class _Handler:
        def __init__(self, tag: int) -> None:
            self._tag = tag

        def performRequests_error_(self, reqs: list[_Req], _err: Any) -> tuple[bool, None]:
            reqs[0]._res = [_Obs(f"lazy-ok-{self._tag}")]
            return True, None

    class _NSData:
        @staticmethod
        def alloc() -> Any:
            return type("_A", (), {"initWithBytes_length_": staticmethod(lambda b, _n: int(b[0]))})

    class _NSMutableData:
        def __init__(self) -> None:
            self.buf = bytearray()

        def appendBytes_length_(self, b: bytes, _n: int) -> None:
            self.buf.extend(b)

        @staticmethod
        def alloc() -> Any:
            return type("_A", (), {"initWithCapacity_": staticmethod(lambda _cap: _NSMutableData())})

    class _ReqCls:
        @staticmethod
        def alloc() -> Any:
            return type("_A", (), {"init": staticmethod(lambda: _Req())})

    class _HandlerCls:
        @staticmethod
        def alloc() -> Any:
            return type(
                "_A",
                (),
                {
                    "initWithData_options_": staticmethod(lambda d, _o: _Handler(int(d.buf[140]))),
                    "initWithCGImage_options_": staticmethod(lambda cg, _o: _Handler(cg)),
                },
            )

    @contextmanager
    def _pool():
        yield

    lazy_f = _NonReentrantLazyModule({"NSData": _NSData, "NSMutableData": _NSMutableData})
    lazy_q = _NonReentrantLazyModule(
        {
            "CGDataProviderCreateWithCFData": lambda d: d,
            "CGColorSpaceCreateDeviceRGB": lambda: "rgb",
            "CGImageCreate": lambda _w, _h, *_rest: _rest[5],
            "kCGBitmapByteOrderDefault": 0,
            "kCGImageAlphaNone": 0,
            "kCGRenderingIntentDefault": 0,
        }
    )
    lazy_v = _NonReentrantLazyModule({"VNRecognizeTextRequest": _ReqCls, "VNImageRequestHandler": _HandlerCls})
    lazy_o = _NonReentrantLazyModule({"autorelease_pool": _pool})

    main_tid = threading.get_ident()
    runner = object.__new__(_NativeVisionRunner)
    runner.foundation = lazy_f
    runner.quartz = lazy_q
    runner.vision = lazy_v
    runner.objc = lazy_o
    runner._level_val = 0
    runner._languages = ("en-US",)
    runner._language_correction = True
    runner._tls = threading.local()
    runner._bind_lock = threading.Lock()
    runner.revision = 3
    runner._bind_objc_symbols()
    assert len(lazy_getattr_tids) > 0 and set(lazy_getattr_tids) == {main_tid}
    lazy_getattr_tids.clear()

    barrier = threading.Barrier(4)

    def _worker(idx: int) -> str:
        barrier.wait()
        buf = bytes([idx]) + b"\x00" * (16 * 16 * 3 - 1)
        dets, _vecs = runner.recognize_with_vectors(buf, 16, 16)
        return dets[0][0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(_worker, range(8)))

    assert outs == [f"lazy-ok-{i}" for i in range(8)]
    assert lazy_getattr_tids == []


def test_recognize_rgb_buffer_zero_copy_parity_and_buffer_release_cpu() -> None:
    """Verify `recognize_rgb_buffer` matches `recognize_image` identically and releases `memoryview` cleanly."""
    for bands in (1, 3):
        for rot_cw in (0, 90, 180, 270):
            im = _make_marked_image(20 + rot_cw // 90, rot_cw, size=(1000, 800))
            raw = im.tobytes()
            w, h = im.size
            nbytes = len(raw)

            r_img = _DeterministicRunner()
            vis_img = AppleVisionOCR(bands=bands, auto_orient=True, engine=r_img)
            exp = vis_img.recognize_image(im, page_index=7, output_format="markdown")

            r_buf = _DeterministicRunner()
            vis_buf = AppleVisionOCR(bands=bands, auto_orient=True, engine=r_buf)
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
            try:
                mv = shm.buf[:nbytes]
                mv[:] = raw
                try:
                    got = vis_buf.recognize_rgb_buffer(mv, w, h, page_index=7, output_format="markdown")
                finally:
                    mv.release()
                    del mv
            finally:
                # Must close cleanly with ZERO BufferError (Guardrail 3B-1)!
                shm.close()
                shm.unlink()

            assert got.page_index == exp.page_index
            assert got.text == exp.text
            assert got.raw_text == exp.raw_text
            assert got.lines == exp.lines
            assert got.rotation_applied_cw == exp.rotation_applied_cw == rot_cw
            assert got.analysis is not None and exp.analysis is not None
            assert got.analysis.inferred_rotation_cw == exp.analysis.inferred_rotation_cw
            assert got.analysis.ink_crop_box_px == exp.analysis.ink_crop_box_px
            # First pass must pass memoryview straight to engine (zero copy!)
            assert r_buf.seen_buffer_types[0] == "memoryview"


def test_shm_ring_buffer_parity_oversize_reallocation_and_zero_leak_cleanup_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bounded `SharedMemory` slot ring, oversize growth, unordered parity, and zero POSIX shm leaks."""
    # Patch worker OCR construction inside pipeline to use our deterministic runner (zero macOS Vision hardware)
    def _make_det_ocr(**kw: Any) -> AppleVisionOCR:
        return AppleVisionOCR(
            level=kw.get("level", "accurate"),
            bands=kw.get("bands", 1),
            language_correction=kw.get("language_correction", True),
            languages=kw.get("languages", ("en-US",)),
            auto_orient=kw.get("auto_orient", False),
            min_long_edge=kw.get("min_long_edge", 960),
            engine=_DeterministicRunner(jitter=True),
        )

    pipe_mod._WORKER_OCR_CACHE.clear()
    pipe_mod._close_worker_shm_cache()
    pipe_mod._shutdown_vision_pool()
    monkeypatch.setattr(pipe_mod, "AppleVisionOCR", _make_det_ocr)

    # Mix sizes (including oversized page forcing slot reallocation!), EXIF-rotated PIL, ndarray, Path, and bytes
    im_0 = _make_marked_image(10, 0, size=(1000, 800))
    im_90 = _make_marked_image(11, 90, size=(1000, 800))
    im_180 = _make_marked_image(12, 180, size=(1000, 800))
    im_big = _make_marked_image(13, 270, size=(1600, 1200))  # Larger than initial slot -> triggers slot resize!
    im_exif = _make_exif_rotated_image(14, size=(1000, 800))
    arr_u8 = np.asarray(_make_marked_image(15, 0, size=(1000, 800)), dtype=np.uint8)
    arr_f32 = np.asarray(_make_marked_image(16, 90, size=(1000, 800)), dtype=np.float32)
    disk_path = tmp_path / "page_17.png"
    _make_marked_image(17, 180, size=(1000, 800)).save(disk_path, format="PNG")
    png_buf = io.BytesIO()
    _make_marked_image(18, 270, size=(1000, 800)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    sources: list[Any] = [im_0, im_90, im_180, im_big, im_exif, arr_u8, arr_f32, disk_path, png_bytes]
    unordered_indices = [42, 3, 19, 0, 7, 1, 9, 4, 99]

    seq_ocr = AppleVisionOCR(bands=3, auto_orient=True, engine=_DeterministicRunner(jitter=False))
    expected: list[OCRResult] = []
    for src, idx in zip(sources, unordered_indices):
        if isinstance(src, bytes):
            with io.BytesIO(src) as bio, Image.open(bio) as opened:
                expected.append(seq_ocr.recognize_image(opened.convert("RGB"), page_index=idx, output_format="markdown"))
        elif isinstance(src, np.ndarray) and src.dtype != np.uint8:
            expected.append(
                seq_ocr.recognize_image(np.clip(src, 0, 255).astype(np.uint8), page_index=idx, output_format="markdown")
            )
        else:
            expected.append(seq_ocr.recognize_image(src, page_index=idx, output_format="markdown"))

    # Spy on submitted tasks to verify ZERO raw RGB bytes are ever pickled over the queue!
    submitted_tasks: list[Any] = []
    created_shm_names: list[str] = []
    orig_shm_cls = shared_memory.SharedMemory

    def _spy_shm(*args: Any, **kwargs: Any) -> shared_memory.SharedMemory:
        s = orig_shm_cls(*args, **kwargs)
        if kwargs.get("create"):
            created_shm_names.append(s.name)
        return s

    monkeypatch.setattr(pipe_mod.shared_memory, "SharedMemory", _spy_shm)

    class _InProcSubmitPool:
        def __init__(self, max_workers: int = 2) -> None:
            self._tp = ThreadPoolExecutor(max_workers=max_workers)

        def submit(self, fn: Any, arg: Any) -> Future[OCRResult]:
            submitted_tasks.append(arg)
            return self._tp.submit(fn, arg)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self._tp.shutdown(wait=wait, cancel_futures=cancel_futures)

    vis_cfg = AppleVisionOCR(bands=3, auto_orient=True, engine=_DeterministicRunner(jitter=False))
    pool = _InProcSubmitPool(max_workers=2)
    try:
        got_list = pipe_mod._run_vision_batch_shm(
            pool,
            vis_cfg,
            sources,
            unordered_indices,
            output_format="markdown",
            n_workers=2,
            persistent_slots=True,
        )
        # Bounded slot ring: at most n_workers=2 live slots!
        assert len(pipe_mod._VISION_SHM_SLOTS) == 2
        # Verify submitted item descriptors contain ONLY tiny metadata (no 2.4+ MB raw RGB bytes!)
        for task in submitted_tasks:
            item_desc = task[8]
            assert item_desc[0] in ("shm_rgb", "path", "bytes", "shm_bytes")
            if item_desc[0] == "shm_rgb":
                assert isinstance(item_desc[1], str) and len(item_desc[1]) <= 31
    finally:
        pool.shutdown(wait=True)
        pipe_mod._close_worker_shm_cache()
        pipe_mod._shutdown_vision_pool()
        pipe_mod._WORKER_OCR_CACHE.clear()

    # Exact parity across all 9 mixed sources (including oversize page + EXIF-rotated PIL!)
    assert len(got_list) == len(expected)
    for got, exp in zip(got_list, expected):
        assert got.page_index == exp.page_index
        assert got.text == exp.text
        assert got.raw_text == exp.raw_text
        assert got.lines == exp.lines
        assert got.rotation_applied_cw == exp.rotation_applied_cw

    # Verify ZERO leaked POSIX shared memory segments after _shutdown_vision_pool()!
    assert len(created_shm_names) >= 2
    for name in created_shm_names:
        with pytest.raises(FileNotFoundError):
            orig_shm_cls(name=name, create=False)

    # Guardrail 3B-2: verify ZERO leaked POSIX shm segments when a worker crashes mid-batch!
    crash_shm_names: list[str] = []

    def _spy_shm_crash(*args: Any, **kwargs: Any) -> shared_memory.SharedMemory:
        s = orig_shm_cls(*args, **kwargs)
        if kwargs.get("create"):
            crash_shm_names.append(s.name)
        return s

    monkeypatch.setattr(pipe_mod.shared_memory, "SharedMemory", _spy_shm_crash)

    class _CrashingPool:
        def __init__(self) -> None:
            self._calls = 0

        def submit(self, _fn: Any, _arg: Any) -> Future[OCRResult]:
            self._calls += 1
            fut: Future[OCRResult] = Future()
            if self._calls == 2:
                fut.set_exception(RuntimeError("simulated worker crash"))
            else:
                fut.set_result(OCRResult(text="ok", raw_text="ok", backend_used="mock", page_index=0))
            return fut

    with pytest.raises(RuntimeError, match="simulated worker crash"):
        pipe_mod._run_vision_batch_shm(
            _CrashingPool(),
            vis_cfg,
            [im_0, im_90, im_180, im_big],
            [0, 1, 2, 3],
            output_format="raw",
            n_workers=2,
            persistent_slots=True,
        )

    assert len(crash_shm_names) >= 1
    assert pipe_mod._VISION_SHM_SLOTS == []
    assert pipe_mod._VISION_SHM_SLOTS_IN_USE is False
    for name in crash_shm_names:
        with pytest.raises(FileNotFoundError):
            orig_shm_cls(name=name, create=False)


def test_run_vision_batch_parallel_guards_ipc_mode_and_zero_mlx_cpu() -> None:
    """Verify `ipc_mode` validation, guards, and zero MLX imports in a fresh subprocess."""
    big_ims = [_make_marked_image(i, 0) for i in range(4)]
    vis_ok = AppleVisionOCR(bands=1, engine=_DeterministicRunner())

    with pytest.raises(ValueError, match="Unsupported vision batch ipc_mode"):
        pipe_mod.run_vision_batch_parallel(
            vis_ok,
            big_ims,
            [0, 1, 2, 3],
            output_format="markdown",
            ipc_mode="invalid",  # type: ignore[arg-type]
        )

    assert pipe_mod.run_vision_batch_parallel(vis_ok, big_ims[:3], [0, 1, 2], output_format="markdown") is None
    assert pipe_mod.run_vision_batch_parallel(vis_ok, big_ims, [0, 1, 2, 3], output_format="markdown", workers=1) is None

    # Subprocess zero-MLX check exercising SharedMemory write/read + recognize_rgb_buffer
    code = (
        "import sys, threading\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from PIL import Image\n"
        "import fast_ocr.apple_vision as av\n"
        "import fast_ocr.pipeline as pm\n"
        "class _Stub(av._NativeVisionRunner):\n"
        "    def __init__(self):\n"
        "        self._tls = threading.local()\n"
        "        self.revision = 3\n"
        "    def recognize_with_vectors(self, rgb, w, h):\n"
        "        return [('Zero MLX shm line.', 0.99, [0.1, 0.8, 0.5, 0.04])], [(100.0, 0.0)]\n"
        "orig = pm.AppleVisionOCR\n"
        "pm.AppleVisionOCR = lambda **kw: orig(**kw, engine=_Stub())\n"
        "vis = orig(bands=1, engine=_Stub())\n"
        "ims = [Image.new('RGB', (1000, 800), (255, 255, 255)) for _ in range(4)]\n"
        "with ThreadPoolExecutor(max_workers=2) as pool:\n"
        "    res = pm._run_vision_batch_shm(pool, vis, ims, [3, 1, 2, 0], output_format='markdown', n_workers=2)\n"
        "pm._close_worker_shm_cache()\n"
        "pm._shutdown_vision_pool()\n"
        "assert [r.page_index for r in res] == [3, 1, 2, 0]\n"
        "assert all(r.text == 'Zero MLX shm line.' for r in res)\n"
        "for banned in ('mlx', 'mlx.core', 'fast_ocr.vision', 'fast_ocr.ovis_engine'):\n"
        "    assert banned not in sys.modules, f'Unexpected import: {banned}'\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
