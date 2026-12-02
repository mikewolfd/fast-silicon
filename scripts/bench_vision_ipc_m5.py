#!/usr/bin/env python3
"""Paired ABBA Base M5 benchmark for OCR-3 Option B (`run_vision_batch_parallel`: pickle vs shared_memory).

Generates deterministic 300-DPI (`2550x3300` RGB = ~24.08 MiB / 25.25 MB per page) multi-line
document pages, verifies 100% SHA-256 parity (`text`/`raw_text`/`lines`/`rotation_applied_cw`)
against sequential `AppleVisionOCR.recognize_image`, measures paired ABBA throughput and true
process-tree peak RSS (parent + child workers via `ps`), runs an `n=64` full process-tree RSS
leak slope check, and verifies zero leaked POSIX `SharedMemory` segments after shutdown.

Zero MLX imports. Run on Base M5 via `@m5-gpu-exec`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
FAST_OCR_SRC = REPO_ROOT / "packages" / "fast-ocr" / "src"
FAST_SHARED_SRC = REPO_ROOT / "packages" / "fast-shared" / "src"
for _p in (str(FAST_OCR_SRC), str(FAST_SHARED_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_font(size: int) -> Any:
    candidates = (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _make_300dpi_page(page_idx: int, *, width: int = 2550, height: int = 3300) -> Image.Image:
    """Render a crisp 300-DPI multi-line document page (`2550x3300` RGB = 25.25 MB raw)."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    title_font = _load_font(56)
    body_font = _load_font(38)

    y = 140
    draw.text((180, y), f"TECHNICAL REPORT SECTION {page_idx + 1:02d}", fill=(15, 15, 15), font=title_font)
    y += 110
    draw.line([(180, y), (width - 180, y)], fill=(40, 40, 40), width=3)
    y += 60

    paragraphs = [
        f"Page {page_idx + 1} summarizes quarterly throughput, memory utilization, and verification checks across batch runs.",
        f"Batch identifier BATCH-{page_idx:04d} records {120 + page_idx * 7} processed records with 99.{page_idx % 10}% agreement.",
        "Each line is rendered at standard 300 DPI letter dimensions to exercise full 25 MB RGB Vision buffers.",
        f"Checksum reference REF-{(page_idx * 7919) % 100000:05d} validates exact line ordering and text parity.",
    ]
    for rep in range(6):
        for para in paragraphs:
            draw.text((180, y), f"[{rep + 1}] {para}", fill=(20, 20, 20), font=body_font)
            y += 72
        y += 36
    return im


def _sample_process_tree_rss_mb(root_pid: int) -> tuple[float, float]:
    """Return `(tree_rss_mb, root_rss_mb)` using macOS `ps` (KiB -> MiB)."""
    proc = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,rss="],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return 0.0, 0.0
    children: dict[int, list[int]] = {}
    rss_kb: dict[int, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rss_kb[pid] = rss
        children.setdefault(ppid, []).append(pid)

    stack = [root_pid]
    visited: set[int] = set()
    total_kb = 0
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        total_kb += rss_kb.get(cur, 0)
        stack.extend(children.get(cur, ()))

    root_kb = rss_kb.get(root_pid, 0)
    return total_kb / 1024.0, root_kb / 1024.0


class _RSSMonitor:
    """Background process tree RSS peak sampler (parent + all child processes)."""

    def __init__(self, root_pid: int, interval_s: float = 0.025) -> None:
        self._root_pid = root_pid
        self._interval_s = interval_s
        self._stop = threading.Event()
        self.peak_tree_mb = 0.0
        self.peak_root_mb = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            tree_mb, root_mb = _sample_process_tree_rss_mb(self._root_pid)
            if tree_mb > self.peak_tree_mb:
                self.peak_tree_mb = tree_mb
            if root_mb > self.peak_root_mb:
                self.peak_root_mb = root_mb
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        tree_mb, root_mb = _sample_process_tree_rss_mb(self._root_pid)
        self.peak_tree_mb = tree_mb
        self.peak_root_mb = root_mb
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        tree_mb, root_mb = _sample_process_tree_rss_mb(self._root_pid)
        self.peak_tree_mb = max(self.peak_tree_mb, tree_mb)
        self.peak_root_mb = max(self.peak_root_mb, root_mb)
        return self.peak_tree_mb, self.peak_root_mb


def _result_digest(results: list[Any]) -> str:
    payload = []
    for r in results:
        payload.append(
            {
                "page_index": int(r.page_index),
                "text": r.text,
                "raw_text": r.raw_text,
                "rotation_applied_cw": int(r.rotation_applied_cw),
                "lines": [
                    (
                        ln.text,
                        round(float(ln.confidence), 6),
                        round(float(ln.box.x0), 6),
                        round(float(ln.box.y0), 6),
                        round(float(ln.box.x1), 6),
                        round(float(ln.box.y1), 6),
                    )
                    for ln in r.lines
                ],
            }
        )
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _run_single_trial(args: argparse.Namespace) -> dict[str, Any]:
    from fast_ocr.apple_vision import AppleVisionOCR
    import fast_ocr.pipeline as pipe_mod

    assert "mlx" not in sys.modules, "Unexpected MLX import in Vision IPC benchmark"

    n_pages = int(args.pages)
    base_pages = [_make_300dpi_page(i, width=args.width, height=args.height) for i in range(min(8, n_pages))]
    images = [base_pages[i % len(base_pages)].copy() for i in range(n_pages)]
    indices = list(range(n_pages))

    vis = AppleVisionOCR(
        level=args.level,
        bands=args.bands,
        language_correction=not args.no_language_correction,
        auto_orient=args.auto_orient,
    )

    if args.trial_mode == "sequential":
        t0 = time.perf_counter()
        results = [
            vis.recognize_image(im, page_index=idx, output_format=args.output_format)
            for im, idx in zip(images, indices)
        ]
        dt = time.perf_counter() - t0
        return {
            "mode": "sequential",
            "pages": n_pages,
            "elapsed_s": round(dt, 4),
            "pages_per_s": round(n_pages / max(dt, 1e-9), 4),
            "digest": _result_digest(results),
            "line_counts": [len(r.lines) for r in results],
            "mlx_loaded": "mlx" in sys.modules,
        }

    # Warmup batch (4 pages) so pools, Vision ANE models, and shm slots are initialized identically
    warmup_imgs = [base_pages[i % len(base_pages)].copy() for i in range(4)]
    warm_res = pipe_mod.run_vision_batch_parallel(
        vis,
        warmup_imgs,
        [0, 1, 2, 3],
        output_format=args.output_format,
        workers=args.workers,
        ipc_mode=args.trial_mode,
    )
    assert warm_res is not None and len(warm_res) == 4
    del warm_res, warmup_imgs
    gc.collect()

    pre_tree_mb, pre_root_mb = _sample_process_tree_rss_mb(os.getpid())
    mon = _RSSMonitor(os.getpid(), interval_s=0.025)
    mon.start()
    t0 = time.perf_counter()
    results = pipe_mod.run_vision_batch_parallel(
        vis,
        images,
        indices,
        output_format=args.output_format,
        workers=args.workers,
        ipc_mode=args.trial_mode,
    )
    dt = time.perf_counter() - t0
    peak_tree_mb, peak_root_mb = mon.stop()
    assert results is not None and len(results) == n_pages

    shm_names = [s.name for s in pipe_mod._VISION_SHM_SLOTS if s is not None]
    digest = _result_digest(results)
    ru_self_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    pipe_mod._shutdown_vision_pool()

    leaked_shm = 0
    for name in shm_names:
        try:
            probe = shared_memory.SharedMemory(name=name, create=False)
            probe.close()
            leaked_shm += 1
        except FileNotFoundError:
            pass

    return {
        "mode": args.trial_mode,
        "pages": n_pages,
        "workers": args.workers,
        "elapsed_s": round(dt, 4),
        "pages_per_s": round(n_pages / max(dt, 1e-9), 4),
        "pre_tree_rss_mb": round(pre_tree_mb, 2),
        "pre_root_rss_mb": round(pre_root_mb, 2),
        "peak_tree_rss_mb": round(peak_tree_mb, 2),
        "peak_root_rss_mb": round(peak_root_mb, 2),
        "ru_maxrss_self_mb": round(ru_self_mb, 2),
        "shm_slot_count": len(shm_names),
        "leaked_shm_segments": leaked_shm,
        "digest": digest,
        "mlx_loaded": "mlx" in sys.modules,
    }


def _run_leak_check(args: argparse.Namespace) -> dict[str, Any]:
    from fast_ocr.apple_vision import AppleVisionOCR
    import fast_ocr.pipeline as pipe_mod

    total_pages = int(args.leak_pages)
    batch_sz = 8
    n_batches = max(2, total_pages // batch_sz)
    base_pages = [_make_300dpi_page(i, width=args.width, height=args.height) for i in range(batch_sz)]

    vis = AppleVisionOCR(
        level=args.level,
        bands=args.bands,
        language_correction=not args.no_language_correction,
        auto_orient=args.auto_orient,
    )

    tree_rss_after_batches: list[float] = []
    root_rss_after_batches: list[float] = []
    t_all = time.perf_counter()
    for b in range(n_batches):
        batch_imgs = [im.copy() for im in base_pages]
        batch_idxs = [b * batch_sz + i for i in range(batch_sz)]
        res = pipe_mod.run_vision_batch_parallel(
            vis,
            batch_imgs,
            batch_idxs,
            output_format=args.output_format,
            workers=args.workers,
            ipc_mode="shm",
        )
        assert res is not None and len(res) == batch_sz
        for im in batch_imgs:
            im.close()
        del res, batch_imgs
        gc.collect()
        tree_mb, root_mb = _sample_process_tree_rss_mb(os.getpid())
        tree_rss_after_batches.append(round(tree_mb, 2))
        root_rss_after_batches.append(round(root_mb, 2))
    dt = time.perf_counter() - t_all
    shm_names = [s.name for s in pipe_mod._VISION_SHM_SLOTS if s is not None]
    pipe_mod._shutdown_vision_pool()

    leaked_shm = 0
    for name in shm_names:
        try:
            probe = shared_memory.SharedMemory(name=name, create=False)
            probe.close()
            leaked_shm += 1
        except FileNotFoundError:
            pass

    steady_tree = tree_rss_after_batches[1:]
    steady_root = root_rss_after_batches[1:]
    pages_steady = max(1, (len(steady_tree) - 1) * batch_sz)
    tree_drift_mb = round(steady_tree[-1] - steady_tree[0], 2) if len(steady_tree) >= 2 else 0.0
    root_drift_mb = round(steady_root[-1] - steady_root[0], 2) if len(steady_root) >= 2 else 0.0
    tree_slope = round(tree_drift_mb / pages_steady, 4)
    root_slope = round(root_drift_mb / pages_steady, 4)
    return {
        "leak_pages": n_batches * batch_sz,
        "batch_size": batch_sz,
        "n_batches": n_batches,
        "elapsed_s": round(dt, 4),
        "tree_rss_after_batches_mb": tree_rss_after_batches,
        "root_rss_after_batches_mb": root_rss_after_batches,
        "steady_tree_drift_mb": tree_drift_mb,
        "steady_tree_slope_mb_per_page": tree_slope,
        "steady_root_drift_mb": root_drift_mb,
        "steady_root_slope_mb_per_page": root_slope,
        "leaked_shm_segments": leaked_shm,
        "leak_zero": abs(tree_slope) <= 1.0 and abs(root_slope) <= 1.0 and leaked_shm == 0,
        "mlx_loaded": "mlx" in sys.modules,
    }


def _invoke_subtrial(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--trial-mode",
        mode,
        "--pages",
        str(args.pages),
        "--leak-pages",
        str(args.leak_pages),
        "--workers",
        str(args.workers),
        "--bands",
        str(args.bands),
        "--level",
        str(args.level),
        "--output-format",
        str(args.output_format),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
    ]
    if args.no_language_correction:
        cmd.append("--no-language-correction")
    if args.auto_orient:
        cmd.append("--auto-orient")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Subtrial {mode!r} failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired ABBA benchmark for OCR-3 Option B Vision SharedMemory IPC.")
    ap.add_argument("--pages", type=int, default=32)
    ap.add_argument("--leak-pages", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bands", type=int, default=1)
    ap.add_argument("--level", choices=("accurate", "fast"), default="accurate")
    ap.add_argument("--output-format", choices=("markdown", "raw"), default="markdown")
    ap.add_argument("--width", type=int, default=2550)
    ap.add_argument("--height", type=int, default=3300)
    ap.add_argument("--no-language-correction", action="store_true")
    ap.add_argument("--auto-orient", action="store_true")
    ap.add_argument("--skip-leak", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument(
        "--trial-mode",
        choices=("driver", "sequential", "pickle", "shm", "leak"),
        default="driver",
    )
    args = ap.parse_args(argv)

    if args.trial_mode in ("sequential", "pickle", "shm"):
        print(json.dumps(_run_single_trial(args)))
        return 0
    if args.trial_mode == "leak":
        print(json.dumps(_run_leak_check(args)))
        return 0

    seq = _invoke_subtrial(args, "sequential")
    order = ["pickle", "shm", "shm", "pickle"]
    trials = [_invoke_subtrial(args, m) for m in order]
    leak = None if args.skip_leak else _invoke_subtrial(args, "leak")

    a_trials = [t for t in trials if t["mode"] == "pickle"]
    b_trials = [t for t in trials if t["mode"] == "shm"]

    a_pps = statistics.median(t["pages_per_s"] for t in a_trials)
    b_pps = statistics.median(t["pages_per_s"] for t in b_trials)
    speedup = round(b_pps / max(a_pps, 1e-9), 4)

    a_peak_tree = statistics.median(t["peak_tree_rss_mb"] for t in a_trials)
    b_peak_tree = statistics.median(t["peak_tree_rss_mb"] for t in b_trials)
    rss_cut_pct = round(((a_peak_tree - b_peak_tree) / max(a_peak_tree, 1e-9)) * 100.0, 2)

    parity_ok = all(t["digest"] == seq["digest"] for t in trials)
    shm_clean = all(int(t.get("leaked_shm_segments", 0)) == 0 for t in b_trials) and (
        True if leak is None else int(leak.get("leaked_shm_segments", 0)) == 0
    )
    leak_ok = True if leak is None else bool(leak["leak_zero"])
    zero_mlx = (
        (not seq["mlx_loaded"])
        and all(not t["mlx_loaded"] for t in trials)
        and (True if leak is None else (not leak["mlx_loaded"]))
    )

    keep = bool((speedup >= 1.25 or rss_cut_pct >= 30.0) and parity_ok and leak_ok and shm_clean and zero_mlx)
    kill = bool(speedup < 1.10 and rss_cut_pct < 20.0)
    verdict = "KEEP" if keep else ("KILL" if kill else "REVIEW")

    summary = {
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "config": {
            "pages": args.pages,
            "leak_pages": args.leak_pages,
            "workers": args.workers,
            "bands": args.bands,
            "level": args.level,
            "output_format": args.output_format,
            "auto_orient": bool(args.auto_orient),
            "page_size_px": [args.width, args.height],
            "raw_rgb_mb_per_page": round((args.width * args.height * 3) / (1024.0 * 1024.0), 2),
        },
        "sequential_ref": seq,
        "abba_order": order,
        "trials": trials,
        "leak_check": leak,
        "summary": {
            "a_pickle_median_pps": round(a_pps, 4),
            "b_shm_median_pps": round(b_pps, 4),
            "speedup_b_over_a": speedup,
            "a_pickle_median_peak_tree_rss_mb": round(a_peak_tree, 2),
            "b_shm_median_peak_tree_rss_mb": round(b_peak_tree, 2),
            "peak_tree_rss_reduction_pct": rss_cut_pct,
            "parity_100pct": parity_ok,
            "leak_zero": leak_ok,
            "shm_zero_leak": shm_clean,
            "zero_mlx": zero_mlx,
            "verdict": verdict,
        },
    }
    out_text = json.dumps(summary, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0 if (parity_ok and zero_mlx and shm_clean) else 1


if __name__ == "__main__":
    raise SystemExit(main())
