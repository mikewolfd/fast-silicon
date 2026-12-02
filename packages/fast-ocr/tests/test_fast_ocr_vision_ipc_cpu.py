"""Pure CPU unit tests for OCR-3 zero-IPC parallel Apple Vision batching (`run_vision_batch_parallel`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import io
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

from fast_ocr.apple_vision import AppleVisionOCR, _NativeVisionRunner
import fast_ocr.pipeline as pipe_mod
from fast_ocr.types import OCRResult

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _make_marked_image(page_id: int, rot_cw: int, size: tuple[int, int] = (1000, 800)) -> Image.Image:
    """Create a large RGB image encoding `page_id` in background and `rot_cw` along the left edge."""
    w, h = size
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :] = (250 - (page_id % 100), 250, 250)
    if rot_cw != 0:
        # Left edge stripe is visible in every horizontal band before rotation and moves away after 90/180/270 CW.
        arr[:, :5] = ((rot_cw // 90) % 4, 200, 50)
    return Image.fromarray(arr, mode="RGB")


class _DeterministicThreadSafeRunner(_NativeVisionRunner):
    """Synthetic `_NativeVisionRunner` subclass for deterministic multi-threaded CPU parity tests."""

    def __init__(self, *, jitter: bool = True) -> None:
        self._tls = threading.local()
        self.revision = 3
        self._jitter = jitter
        self.calls: list[tuple[int, int, int]] = []
        self._lock = threading.Lock()
        self.active_threads: set[int] = set()
        self.max_concurrent = 0
        self._cur_concurrent = 0

    def _decode_marker(self, rgb_bytes: bytes, width: int, height: int) -> tuple[int, int]:
        mid_y = height // 2
        off_c = (mid_y * width + (width // 2)) * 3
        page_id = 250 - int(rgb_bytes[off_c])
        off_edge = (mid_y * width + 2) * 3
        er, eg, eb = rgb_bytes[off_edge], rgb_bytes[off_edge + 1], rgb_bytes[off_edge + 2]
        if eg == 200 and eb == 50:
            rot_needed = int(er) * 90
        else:
            rot_needed = 0
        return page_id, rot_needed

    def recognize_with_vectors(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
    ) -> tuple[list[tuple[str, float, list[float]]], list[tuple[float, float]]]:
        tid = threading.get_ident()
        with self._lock:
            self.active_threads.add(tid)
            self._cur_concurrent += 1
            if self._cur_concurrent > self.max_concurrent:
                self.max_concurrent = self._cur_concurrent
            self.calls.append((tid, width, height))
        try:
            page_id, rot_needed = self._decode_marker(rgb_bytes, width, height)
            if self._jitter:
                # Deterministic staggered delay so threads finish out of order
                time.sleep(0.004 * (1 + (page_id % 4)))
            vec_map = {
                0: (100.0, 0.0),
                90: (0.0, 100.0),
                180: (-100.0, 0.0),
                270: (0.0, -100.0),
            }
            vec = vec_map.get(rot_needed, (100.0, 0.0))
            dets = [
                (f"Page {page_id} header line", 0.99, [0.10, 0.80, 0.50, 0.04]),
                (f"Page {page_id} body alpha", 0.98, [0.10, 0.65, 0.60, 0.04]),
                (f"Page {page_id} body beta", 0.97, [0.10, 0.50, 0.55, 0.04]),
                (f"Page {page_id} footer tag", 0.96, [0.10, 0.35, 0.45, 0.04]),
            ]
            vecs = [vec] * len(dets)
            return dets, vecs
        finally:
            with self._lock:
                self._cur_concurrent -= 1


def test_native_vision_runner_thread_safety_autorelease_and_uninit_resilience_cpu() -> None:
    """Verify per-call Vision requests, autorelease teardown before pool exit, and `object.__new__` safety."""
    # Guardrail 3-A: `object.__new__(_NativeVisionRunner)` must handle `last_vectors` cleanly
    uninit = object.__new__(_NativeVisionRunner)
    assert uninit.last_vectors == []
    uninit.last_vectors = [(1.0, 2.0)]
    assert uninit.last_vectors == [(1.0, 2.0)]

    other_thread_seen: list[list[tuple[float, float]]] = []

    def _check_tls() -> None:
        other_thread_seen.append(uninit.last_vectors)
        uninit.last_vectors = [(9.0, 8.0)]
        other_thread_seen.append(uninit.last_vectors)

    t = threading.Thread(target=_check_tls)
    t.start()
    t.join()
    assert other_thread_seen == [[], [(9.0, 8.0)]]
    assert uninit.last_vectors == [(1.0, 2.0)]

    # Verify per-call VNRecognizeTextRequest isolation and object release BEFORE autorelease_pool exit
    live_lock = threading.Lock()
    pool_enter_count = 0
    pool_exit_count = 0
    alive_at_pool_exit: list[int] = []
    request_ids: set[int] = set()
    handler_ids: set[int] = set()

    class _TrackedObj:
        def __init__(self, tag: str) -> None:
            self.tag = tag

    class _FakePoint:
        def __init__(self, x: float, y: float) -> None:
            self.x = x
            self.y = y

    class _FakeSize:
        def __init__(self, width: float, height: float) -> None:
            self.width = width
            self.height = height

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
            self.level = 0
            self.langs: list[str] = []
            self.lc = True

        def setRecognitionLevel_(self, v: int) -> None:
            self.level = v

        def setRecognitionLanguages_(self, langs: list[str]) -> None:
            self.langs = list(langs)

        def setUsesLanguageCorrection_(self, v: bool) -> None:
            self.lc = v

        def results(self) -> list[_FakeObs]:
            return self._results

    class _FakeHandler:
        def __init__(self, cg_img: _TrackedObj) -> None:
            self._cg_img = cg_img

        def performRequests_error_(self, reqs: list[_FakeReq], _err: Any) -> tuple[bool, None]:
            req = reqs[0]
            # Sleep briefly to force overlap across threads
            time.sleep(0.005)
            req._results = [_FakeObs(f"tag-{self._cg_img.tag}")]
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
                    alive_at_pool_exit.append(still_alive)
                    pool_exit_count += 1

    class _FakeFoundation:
        class NSData:
            @staticmethod
            def dataWithBytes_length_(buf: bytes, _n: int) -> _TrackedObj:
                obj = _TrackedObj(f"b{buf[0]}")
                thread_refs.refs.append(weakref.ref(obj))
                return obj

    class _FakeQuartz:
        kCGBitmapByteOrderDefault = 0
        kCGImageAlphaNone = 0
        kCGRenderingIntentDefault = 0

        @staticmethod
        def CGDataProviderCreateWithCFData(ns_data: _TrackedObj) -> _TrackedObj:
            obj = _TrackedObj(ns_data.tag)
            thread_refs.refs.append(weakref.ref(obj))
            return obj

        @staticmethod
        def CGColorSpaceCreateDeviceRGB() -> _TrackedObj:
            obj = _TrackedObj("rgb")
            thread_refs.refs.append(weakref.ref(obj))
            return obj

        @staticmethod
        def CGImageCreate(_w: int, _h: int, *_rest: Any) -> _TrackedObj:
            provider = _rest[5]
            obj = _TrackedObj(provider.tag)
            thread_refs.refs.append(weakref.ref(obj))
            return obj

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
                        thread_refs.refs.append(weakref.ref(req))
                        return req

                return _Alloc

        class VNImageRequestHandler:
            @staticmethod
            def alloc() -> Any:
                class _Alloc:
                    @staticmethod
                    def initWithCGImage_options_(cg_img: _TrackedObj, _opts: Any) -> _FakeHandler:
                        h = _FakeHandler(cg_img)
                        with live_lock:
                            handler_ids.add(id(h))
                        thread_refs.refs.append(weakref.ref(h))
                        return h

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

    def _call_one(idx: int) -> tuple[str, list[tuple[float, float]]]:
        buf = bytes([idx]) + b"\x00" * (20 * 10 * 3 - 1)
        dets, vecs = runner.recognize_with_vectors(buf, 20, 10)
        return dets[0][0], vecs

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call_one, range(12)))

    assert [t for t, _v in results] == [f"tag-b{i}" for i in range(12)]
    assert pool_enter_count == 12 and pool_exit_count == 12
    # Every single ObjC/CF object created in `_run_once` must be released BEFORE `autorelease_pool` exits!
    assert alive_at_pool_exit == [0] * 12
    # At least multiple distinct request/handler instances (never a shared singleton!)
    assert len(request_ids) >= 2 and len(handler_ids) >= 2


def test_native_vision_runner_nonreentrant_lazyimport_pop_regression_cpu() -> None:
    """Regression test: worker threads never hit PyObjC's non-reentrant `funcmap.pop` lazy importer."""
    lazy_getattr_tids: list[int] = []

    class _NonReentrantLazyModule:
        """Simulates PyObjC `objc._lazyimport` where concurrent first lookup races on `funcmap.pop(name)`."""

        def __init__(self, symbols: dict[str, Any]) -> None:
            self._funcmap = dict(symbols)
            self._resolved: dict[str, Any] = {}

        def __getattr__(self, name: str) -> Any:
            if name in self._resolved:
                return self._resolved[name]
            if name not in self._funcmap:
                raise AttributeError(name)
            lazy_getattr_tids.append(threading.get_ident())
            # Yield briefly between check and pop so concurrent callers would raise KeyError!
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
        def dataWithBytes_length_(b: bytes, _n: int) -> int:
            return int(b[0])

    class _ReqCls:
        @staticmethod
        def alloc() -> Any:
            return type("_A", (), {"init": staticmethod(lambda: _Req())})

    class _HandlerCls:
        @staticmethod
        def alloc() -> Any:
            return type("_A", (), {"initWithCGImage_options_": staticmethod(lambda cg, _o: _Handler(cg))})

    @contextmanager
    def _pool():
        yield

    lazy_f = _NonReentrantLazyModule({"NSData": _NSData})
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
    # Eager bind on main thread (mirrors `_NativeVisionRunner.__init__`)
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
    # ZERO lazy module __getattr__ hits from worker threads!
    assert lazy_getattr_tids == []

    # Also verify fallback `_ensure_objc_symbols()` under a 4-thread barrier when `__init__` was bypassed
    lazy_f2 = _NonReentrantLazyModule({"NSData": _NSData})
    lazy_q2 = _NonReentrantLazyModule(
        {
            "CGDataProviderCreateWithCFData": lambda d: d,
            "CGColorSpaceCreateDeviceRGB": lambda: "rgb",
            "CGImageCreate": lambda _w, _h, *_rest: _rest[5],
            "kCGBitmapByteOrderDefault": 0,
            "kCGImageAlphaNone": 0,
            "kCGRenderingIntentDefault": 0,
        }
    )
    lazy_v2 = _NonReentrantLazyModule({"VNRecognizeTextRequest": _ReqCls, "VNImageRequestHandler": _HandlerCls})
    lazy_o2 = _NonReentrantLazyModule({"autorelease_pool": _pool})
    runner2 = object.__new__(_NativeVisionRunner)
    runner2.foundation = lazy_f2
    runner2.quartz = lazy_q2
    runner2.vision = lazy_v2
    runner2.objc = lazy_o2
    runner2._level_val = 0
    runner2._languages = ("en-US",)
    runner2._language_correction = True
    barrier2 = threading.Barrier(4)

    def _worker2(idx: int) -> str:
        barrier2.wait()
        buf = bytes([idx]) + b"\x00" * (16 * 16 * 3 - 1)
        dets, _vecs = runner2.recognize_with_vectors(buf, 16, 16)
        return dets[0][0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs2 = list(pool.map(_worker2, range(4)))
    assert outs2 == [f"lazy-ok-{i}" for i in range(4)]


def test_run_vision_batch_parallel_thread_parity_unordered_and_rotation_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact byte-identical parity across ordered/unordered pages, rotations, and all 4 source types."""
    # Ensure ProcessPoolExecutor is never instantiated in default thread mode
    def _forbid_process_pool_init(self: Any, *_a: Any, **_kw: Any) -> None:
        raise AssertionError("ProcessPoolExecutor must not be instantiated in default thread mode")

    monkeypatch.setattr(pipe_mod._STDLIB_PROCESS_POOL_EXECUTOR, "__init__", _forbid_process_pool_init)

    # Prepare 8 pages: 0/90/180/270 rotations + mixed PIL, repeated PIL, ndarray (uint8 & float32), Path, PNG bytes
    im_0 = _make_marked_image(10, 0)
    im_90 = _make_marked_image(11, 90)
    im_180 = _make_marked_image(12, 180)
    im_270 = _make_marked_image(13, 270)
    arr_uint8 = np.asarray(_make_marked_image(14, 0), dtype=np.uint8)
    arr_float = np.asarray(_make_marked_image(15, 90), dtype=np.float32)

    disk_path = tmp_path / "page_16.png"
    _make_marked_image(16, 180).save(disk_path, format="PNG")

    png_buf = io.BytesIO()
    _make_marked_image(17, 270).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    sources: list[Any] = [im_0, im_90, im_180, im_270, arr_uint8, arr_float, disk_path, png_bytes, im_0]
    unordered_indices = [42, 3, 19, 0, 7, 1, 9, 4, 99]

    seq_runner = _DeterministicThreadSafeRunner(jitter=False)
    seq_vision = AppleVisionOCR(bands=3, auto_orient=True, engine=seq_runner)
    expected: list[OCRResult] = []
    for src, idx in zip(sources, unordered_indices):
        if isinstance(src, bytes):
            with io.BytesIO(src) as bio, Image.open(bio) as opened:
                expected.append(seq_vision.recognize_image(opened.convert("RGB"), page_index=idx, output_format="markdown"))
        elif isinstance(src, np.ndarray) and src.dtype != np.uint8:
            expected.append(
                seq_vision.recognize_image(np.clip(src, 0, 255).astype(np.uint8), page_index=idx, output_format="markdown")
            )
        else:
            expected.append(seq_vision.recognize_image(src, page_index=idx, output_format="markdown"))

    par_runner = _DeterministicThreadSafeRunner(jitter=True)
    par_vision = AppleVisionOCR(bands=3, auto_orient=True, engine=par_runner)

    # Confirm main thread never calls Image.tobytes() eagerly before dispatching to worker threads
    main_tid = threading.get_ident()
    tobytes_tids: list[int] = []
    orig_tobytes = Image.Image.tobytes

    def _spy_tobytes(self: Image.Image, *args: Any, **kwargs: Any) -> bytes:
        tobytes_tids.append(threading.get_ident())
        return orig_tobytes(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "tobytes", _spy_tobytes)
    pipe_mod._shutdown_vision_pool()
    try:
        par_res = pipe_mod.run_vision_batch_parallel(
            par_vision,
            sources,
            unordered_indices,
            output_format="markdown",
            workers=4,
        )
    finally:
        pipe_mod._shutdown_vision_pool()

    assert par_res is not None
    assert len(par_res) == len(expected)
    assert main_tid not in tobytes_tids
    assert len(par_runner.active_threads) >= 2

    for got, exp in zip(par_res, expected):
        assert got.page_index == exp.page_index
        assert got.text == exp.text
        assert got.raw_text == exp.raw_text
        assert got.lines == exp.lines
        assert got.rotation_applied_cw == exp.rotation_applied_cw
        assert got.analysis is not None and exp.analysis is not None
        assert got.analysis.inferred_rotation_cw == exp.analysis.inferred_rotation_cw
        assert got.analysis.escalation_reasons == exp.analysis.escalation_reasons
        assert got.metadata["request_revision"] == exp.metadata["request_revision"]

    assert [r.rotation_applied_cw for r in par_res] == [0, 90, 180, 270, 0, 90, 180, 270, 0]

    # Also verify ordered indices with output_format="raw"
    ordered_indices = list(range(len(sources)))
    par_raw = pipe_mod.run_vision_batch_parallel(
        par_vision,
        sources,
        ordered_indices,
        output_format="raw",
        workers=4,
    )
    pipe_mod._shutdown_vision_pool()
    assert par_raw is not None
    assert [r.page_index for r in par_raw] == ordered_indices
    assert [r.text for r in par_raw] == [r.raw_text for r in expected]
    assert pipe_mod._VISION_POOL is None


def test_run_vision_batch_parallel_thread_pool_reuse_shutdown_and_fallbacks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify thread pool reuse, dual-pool shutdown, decoded PIL close, and graceful `None` fallbacks."""
    big_ims = [_make_marked_image(i, 0) for i in range(4)]

    # Guardrail: invalid executor raises ValueError
    vis_ok = AppleVisionOCR(bands=1, engine=_DeterministicThreadSafeRunner(jitter=False))
    with pytest.raises(ValueError, match="Unsupported vision batch executor"):
        pipe_mod.run_vision_batch_parallel(
            vis_ok,
            big_ims,
            [0, 1, 2, 3],
            output_format="markdown",
            executor="invalid",  # type: ignore[arg-type]
        )

    # Guardrails: < min_batch, < min_total_pixels, workers=1, unsupported source, non-native engine -> None
    assert pipe_mod.run_vision_batch_parallel(vis_ok, big_ims[:3], [0, 1, 2], output_format="markdown") is None
    tiny_ims = [Image.new("RGB", (100, 100), "white") for _ in range(4)]
    assert pipe_mod.run_vision_batch_parallel(vis_ok, tiny_ims, [0, 1, 2, 3], output_format="markdown") is None
    assert pipe_mod.run_vision_batch_parallel(vis_ok, big_ims, [0, 1, 2, 3], output_format="markdown", workers=1) is None
    assert (
        pipe_mod.run_vision_batch_parallel(
            vis_ok,
            [big_ims[0], big_ims[1], big_ims[2], object()],  # type: ignore[list-item]
            [0, 1, 2, 3],
            output_format="markdown",
        )
        is None
    )
    vis_plain_fn = AppleVisionOCR(bands=1, engine=lambda _b, _w, _h: [])
    assert pipe_mod.run_vision_batch_parallel(vis_plain_fn, big_ims, [0, 1, 2, 3], output_format="markdown") is None

    # Thread pool reuse + Guardrail 3-B: _shutdown_vision_pool tears down BOTH process and thread pools
    thread_creations = 0
    thread_shutdowns = 0

    class _ReusableThreadPool:
        def __init__(self, max_workers: int = 1, **_kw: Any) -> None:
            nonlocal thread_creations
            thread_creations += 1
            self.max_workers = int(max_workers)
            self._shutdown = False
            self._real = ThreadPoolExecutor(max_workers=self.max_workers)

        def map(self, fn: Any, iterable: Any) -> Any:
            return self._real.map(fn, iterable)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            nonlocal thread_shutdowns
            thread_shutdowns += 1
            self._shutdown = True
            self._real.shutdown(wait=wait, cancel_futures=cancel_futures)

    proc_shutdowns = 0

    class _DummyProcPool:
        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            nonlocal proc_shutdowns
            _ = (wait, cancel_futures)
            proc_shutdowns += 1

    pipe_mod._shutdown_vision_pool()
    monkeypatch.setattr(pipe_mod, "_DEFAULT_THREAD_POOL_EXECUTOR", _ReusableThreadPool)
    monkeypatch.setattr(pipe_mod, "ThreadPoolExecutor", _ReusableThreadPool)

    r1 = pipe_mod.run_vision_batch_parallel(vis_ok, big_ims, [0, 1, 2, 3], output_format="raw", workers=4)
    r2 = pipe_mod.run_vision_batch_parallel(vis_ok, big_ims, [0, 1, 2, 3], output_format="raw", workers=2)
    assert r1 is not None and r2 is not None
    assert [x.text for x in r1] == [x.text for x in r2]
    assert thread_creations == 1

    # Inject dummy process pool alongside active thread pool and verify single shutdown clears BOTH
    pipe_mod._VISION_POOL = _DummyProcPool()  # type: ignore[assignment]
    pipe_mod._VISION_POOL_WORKERS = 2
    pipe_mod._shutdown_vision_pool()
    assert thread_shutdowns == 1
    assert proc_shutdowns == 1
    assert pipe_mod._VISION_POOL is None and pipe_mod._VISION_THREAD_POOL is None

    # Guardrail 3-B: RuntimeError during _get_engine() or worker execution falls back cleanly to None
    class _FailingRunner(_NativeVisionRunner):
        def __init__(self) -> None:
            self._tls = threading.local()
            self.revision = 1

        def recognize_with_vectors(self, _b: bytes, _w: int, _h: int) -> Any:
            raise RuntimeError("simulated vision failure")

    vis_fail_worker = AppleVisionOCR(bands=1, engine=_FailingRunner())
    assert pipe_mod.run_vision_batch_parallel(vis_fail_worker, big_ims, [0, 1, 2, 3], output_format="raw") is None

    vis_fail_init = AppleVisionOCR(bands=1)
    monkeypatch.setattr(vis_fail_init, "_get_engine", lambda: (_ for _ in ()).throw(RuntimeError("no macOS")))
    assert pipe_mod.run_vision_batch_parallel(vis_fail_init, big_ims, [0, 1, 2, 3], output_format="raw") is None

    # Guardrail 3-A: worker-decoded PIL.Image from bytes payload is always closed in finally
    png_buf = io.BytesIO()
    Image.new("L", (100, 80), 255).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    closed_count = 0
    orig_close = Image.Image.close

    def _spy_close(self: Image.Image) -> None:
        nonlocal closed_count
        closed_count += 1
        orig_close(self)

    monkeypatch.setattr(Image.Image, "close", _spy_close)
    with pytest.raises(RuntimeError, match="simulated vision failure"):
        pipe_mod._recognize_vision_source_in_thread(vis_fail_worker, png_bytes, 0, "raw")
    assert closed_count >= 2


def test_run_vision_batch_parallel_zero_mlx_subprocess_cpu() -> None:
    """Verify default threaded `run_vision_batch_parallel` imports zero MLX or VLM modules."""
    code = (
        "import sys, threading\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "from PIL import Image\n"
        "from fast_ocr.apple_vision import AppleVisionOCR, _NativeVisionRunner\n"
        "from fast_ocr.pipeline import run_vision_batch_parallel, _shutdown_vision_pool\n"
        "class _Stub(_NativeVisionRunner):\n"
        "    def __init__(self):\n"
        "        self._tls = threading.local()\n"
        "        self.revision = 3\n"
        "    def recognize_with_vectors(self, rgb, w, h):\n"
        "        return [('Zero MLX line.', 0.99, [0.1, 0.8, 0.5, 0.04])], [(100.0, 0.0)]\n"
        "vis = AppleVisionOCR(bands=1, engine=_Stub())\n"
        "ims = [Image.new('RGB', (1000, 800), (255, 255, 255)) for _ in range(4)]\n"
        "res = run_vision_batch_parallel(vis, ims, [3, 1, 2, 0], output_format='markdown', workers=4)\n"
        "_shutdown_vision_pool()\n"
        "assert res is not None and [r.page_index for r in res] == [3, 1, 2, 0]\n"
        "assert all(r.text == 'Zero MLX line.' for r in res)\n"
        "for banned in ('mlx', 'mlx.core', 'fast_ocr.vision', 'fast_ocr.ovis_engine'):\n"
        "    assert banned not in sys.modules, f'Unexpected import: {banned}'\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
