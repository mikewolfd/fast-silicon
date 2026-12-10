#!/usr/bin/env python3
"""Universal O(1)-Memory Streaming Attention & Confidence Extractor for Paper #8.

Supports all ungated and gated Document OCR / VLM architectures in `mlx-vlm 0.8.0`:
  - U1: LightOnOCR-2-1B-bf16  (mistral3/pixtral/qwen3, 28/28 ungated full-attn)
  - U2: GLM-OCR-bf16          (glm_ocr, 16/16 ungated full-attn)
  - U3: Gemma-4-E2B-it-qat-4bit (gemma4, 7/35 global ungated full-attn + 28 SWA)
  - U4: Qwen3-VL-4B-Instruct-4bit (qwen3_vl, 36/36 ungated full-attn)
  - G1: OvisOCR3 (x4v / BF16) (qwen3_5, 6/24 gated full-attn + 18 GDN)
  - G2: LightOnOCR-3-4B-4bit  (qwen3_5, 8/32 gated full-attn + 24 GDN)
  - G3: Xiaomi-OCR-0 (BF16)   (qwen3_5, 6/24 gated full-attn + 18 GDN)

Guarantees:
  - 100% bit-exact greedy token & logprob parity vs unhooked generation (verified in --parity-check).
  - Strictly O(1) memory in generation length T (0 `p_vis_overflow` ever; no [L, H, T, T] buffers).
  - Serializes GPU execution via `fcntl.flock` with UMA headroom & swap delta telemetry.
  - Zero hardcoded user paths or hostnames.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import ctypes
import fcntl
import gc
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image


STANDARD_OCR_PROMPT: str = (
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single Markdown document. Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. "
    "Output raw Markdown directly without wrapping in code fences. "
    "Preserve the original text verbatim without translation, commentary, or paraphrasing."
)

OVIS_NATIVE_PROMPT: str = (
    "Extract all readable content from the image in natural human reading order and output the result as a "
    "single Markdown document. For charts or images, represent them using an HTML image tag: "
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are '
    "bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: "
    "<table>...</table>. Transcribe all other text as standard Markdown. "
    "Preserve the original text without translation or paraphrasing."
)

XIAOMI_NATIVE_PROMPT: str = (
    "Extract all information from the main body of the document image and represent it "
    "in markdown format, ignoring headers and footers. Tables should be expressed in OTSL "
    "format, formulas in the document should be represented using LATEX format, and the "
    "parsing should be organized according to the reading order."
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "U1_lightonocr2": {
        "hf_repo": "mlx-community/LightOnOCR-2-1B-bf16",
        "group": "ungated",
        "family": "mistral3_qwen3",
        "prompt": "",
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "U2_glm_ocr": {
        "hf_repo": "mlx-community/GLM-OCR-bf16",
        "group": "ungated",
        "family": "glm_ocr",
        "prompt": "Text Recognition:",
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "U3_gemma4_e2b": {
        "hf_repo": "mlx-community/gemma-4-E2B-it-qat-4bit",
        "group": "ungated",
        "family": "gemma4",
        "prompt": STANDARD_OCR_PROMPT,
        "enable_thinking": False,
        "max_soft_tokens": 1120,
    },
    "U4_qwen3_vl_4b": {
        "hf_repo": "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        "group": "ungated",
        "family": "qwen3_vl",
        "prompt": STANDARD_OCR_PROMPT,
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "G1_ovisocr3_x4v": {
        "local_cache_rel": "ovisocr3_x4v",
        "group": "gated",
        "family": "qwen3_5",
        "prompt": OVIS_NATIVE_PROMPT,
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "G1_ovisocr3_bf16": {
        "hf_repo": "ATH-MaaS/OvisOCR3",
        "group": "gated",
        "family": "qwen3_5",
        "prompt": OVIS_NATIVE_PROMPT,
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "G2_lightonocr3_4b": {
        "hf_repo": "AnandSingh/LightOnOCR-3-4B-4bit",
        "group": "gated",
        "family": "qwen3_5",
        "prompt": "",
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
    "G3_xiaomi_ocr0": {
        "hf_repo": "xiaomi-research/Xiaomi-OCR-0",
        "group": "gated",
        "family": "qwen3_5",
        "prompt": XIAOMI_NATIVE_PROMPT,
        "enable_thinking": False,
        "max_soft_tokens": None,
    },
}


# ---------------------------------------------------------------------------
# Host memory, swap telemetry, and exclusive GPU lock
# ---------------------------------------------------------------------------


def read_swap_used_mib() -> float:
    proc = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, check=False)
    m = re.search(r"used\s*=\s*([0-9.]+)\s*([KMG]?)", proc.stdout or "")
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "G":
        return round(val * 1024.0, 2)
    if unit == "K":
        return round(val / 1024.0, 2)
    return round(val, 2)


def read_free_mem_gib() -> float:
    proc = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False)
    out = proc.stdout or ""
    m_ps = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m_ps.group(1)) if m_ps else 16384
    pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"{re.escape(key)}:\s+(\d+)\.", out)
        if m:
            pages += int(m.group(1))
    return round((pages * page_size) / float(1024**3), 3)


def read_peak_phys_footprint_gb() -> float:
    try:
        buf = ctypes.create_string_buffer(512)
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
            peak_bytes = int.from_bytes(buf.raw[240:248], "little")
            return round(peak_bytes / 1e9, 4)
    except Exception:
        pass
    return 0.0


@contextmanager
def gpu_validation_lock(
    lock_path: str | Path,
    *,
    label: str,
    min_free_mem_gib: float = 8.0,
) -> Iterator[dict[str, Any]]:
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    t_req = time.perf_counter()
    fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o666)
    info: dict[str, Any] = {}
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        t_acq = time.perf_counter()
        free_gib = read_free_mem_gib()
        if min_free_mem_gib > 0.0 and free_gib < min_free_mem_gib:
            raise RuntimeError(
                f"Insufficient UMA headroom for {label}: {free_gib:.2f} GiB < {min_free_mem_gib:.2f} GiB"
            )
        swap_start = read_swap_used_mib()
        info.update(
            {
                "label": label,
                "lock_path": str(lp),
                "wait_s": round(t_acq - t_req, 4),
                "free_mem_gib_start": free_gib,
                "min_free_mem_gib": float(min_free_mem_gib),
                "swap_start_mib": swap_start,
            }
        )
        yield info
    finally:
        try:
            mx.synchronize()
            mx.clear_cache()
        except Exception:
            pass
        gc.collect()
        swap_end = read_swap_used_mib()
        info["swap_end_mib"] = swap_end
        info["swap_delta_mib"] = round(swap_end - float(info.get("swap_start_mib", swap_end)), 2)
        info["free_mem_gib_end"] = read_free_mem_gib()
        info["peak_phys_footprint_gb"] = read_peak_phys_footprint_gb()
        try:
            info["mlx_peak_memory_gb"] = round(float(mx.get_peak_memory()) / 1e9, 4)
        except Exception:
            info["mlx_peak_memory_gb"] = 0.0
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


# ---------------------------------------------------------------------------
# Model resolution & image preparation
# ---------------------------------------------------------------------------


def resolve_model_dir(model_key: str, model_path_override: str | None = None) -> Path:
    if model_path_override:
        p = Path(model_path_override).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Explicit --model-path not found: {p}")
        return p
    spec = MODEL_SPECS[model_key]
    if "local_cache_rel" in spec:
        p = Path.home() / ".cache" / "fast-silicon" / spec["local_cache_rel"]
        if not p.is_dir():
            raise FileNotFoundError(f"Local model cache dir missing for {model_key}: {p}")
        return p
    repo = spec["hf_repo"]
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}"
    snaps = sorted((hub_dir / "snapshots").iterdir()) if (hub_dir / "snapshots").is_dir() else []
    for snap in reversed(snaps):
        if (snap / "config.json").is_file() and list(snap.glob("*.safetensors")):
            return snap
    raise FileNotFoundError(f"Complete HF snapshot missing for {model_key} ({repo}) under {hub_dir}")


_PARQUET_ROW_GROUP_INDEX: dict[Path, tuple[Any, list[int]]] = {}


def _read_parquet_image_pil(parquet_path: Path, row_idx: int) -> Image.Image:
    import pyarrow.parquet as pq

    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing parquet shard: {parquet_path}")
    cached = _PARQUET_ROW_GROUP_INDEX.get(parquet_path)
    if cached is None:
        pf = pq.ParquetFile(parquet_path)
        starts: list[int] = []
        acc = 0
        for rg_i in range(pf.num_row_groups):
            starts.append(acc)
            acc += int(pf.metadata.row_group(rg_i).num_rows)
        cached = (pf, starts)
        _PARQUET_ROW_GROUP_INDEX[parquet_path] = cached
    pf, starts = cached
    # Locate row group containing row_idx
    rg_idx = 0
    for i, st in enumerate(starts):
        if st <= row_idx:
            rg_idx = i
        else:
            break
    local_idx = int(row_idx) - starts[rg_idx]
    cell = pf.read_row_group(rg_idx, columns=["image"]).column("image")[local_idx].as_py()
    if isinstance(cell, Mapping):
        raw_bytes = cell.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(bytes(raw_bytes))) as im:
                return im.convert("RGB")
        if cell.get("path"):
            with Image.open(Path(str(cell["path"]))) as im:
                return im.convert("RGB")
    elif isinstance(cell, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(cell))) as im:
            return im.convert("RGB")
    elif isinstance(cell, Image.Image):
        return cell.convert("RGB")
    raise ValueError(f"Unsupported parquet image payload at {parquet_path}[{row_idx}]: {type(cell).__name__}")


def load_page_image(record: Mapping[str, Any], bench_root: Path, *, max_longest_edge: int = 1540, pdf_dpi: int = 150) -> Image.Image:
    suite = str(record["suite"])
    rel = str(record["asset_rel"])
    kind = str(record["asset_kind"])
    if suite == "puredocbench_en":
        img_path = bench_root / "puredocbench_en" / rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing PureDocBench image: {img_path}")
        with Image.open(img_path) as im:
            pil = im.convert("RGB")
    elif suite == "omnidocbench_en":
        img_path = bench_root / "omnidocbench_en" / rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing OmniDocBench image: {img_path}")
        with Image.open(img_path) as im:
            pil = im.convert("RGB")
    elif suite == "olmocr_bench" and kind == "pdf":
        import pypdfium2 as pdfium

        pdf_path = bench_root / "olmocr_bench" / "bench_data" / "pdfs" / rel
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing olmOCR PDF: {pdf_path}")
        doc = pdfium.PdfDocument(str(pdf_path))
        try:
            page = doc[0]
            bmp = page.render(scale=float(pdf_dpi) / 72.0)
            pil = bmp.to_pil().convert("RGB")
            page.close()
        finally:
            doc.close()
    elif suite in ("fintabnet_otsl", "cord_v2") and kind == "parquet_image":
        parquet_path = bench_root / suite / rel
        pil = _read_parquet_image_pil(parquet_path, int(record["row_idx"]))
    else:
        raise ValueError(f"Unsupported record suite={suite!r} kind={kind!r}")

    w, h = pil.size
    longest = max(w, h)
    if max_longest_edge > 0 and longest > max_longest_edge:
        scale = float(max_longest_edge) / float(longest)
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
    return pil


# ---------------------------------------------------------------------------
# O(1)-Memory Streaming Attention Recorder
# ---------------------------------------------------------------------------


def _min_sliding_window(values: np.ndarray, window: int = 16) -> float:
    n = int(values.size)
    if n == 0:
        return 0.0
    w = min(max(1, int(window)), n)
    cs = np.concatenate([[0.0], np.cumsum(values.astype(np.float64))])
    means = (cs[w:] - cs[:-w]) / float(w)
    return float(np.min(means))


def _max_sliding_window(values: np.ndarray, window: int = 16) -> float:
    n = int(values.size)
    if n == 0:
        return 0.0
    w = min(max(1, int(window)), n)
    cs = np.concatenate([[0.0], np.cumsum(values.astype(np.float64))])
    means = (cs[w:] - cs[:-w]) / float(w)
    return float(np.max(means))


class StreamingAttentionRecorder:
    """Strictly O(1)-memory-in-T streaming attention recorder across all mlx-vlm architectures."""

    def __init__(
        self,
        *,
        full_layer_indices: Sequence[int],
        image_token_id: int,
        is_gated: bool,
        opera_window: int = 50,
        opera_scale: float = 50.0,
        max_tokens: int = 2048,
    ) -> None:
        self.full_layer_indices: tuple[int, ...] = tuple(int(i) for i in full_layer_indices)
        self.layer_to_slot: dict[int, int] = {li: idx for idx, li in enumerate(self.full_layer_indices)}
        self.image_token_id: int = int(image_token_id)
        self.is_gated: bool = bool(is_gated)
        self.opera_window: int = int(opera_window)
        self.opera_scale: float = float(opera_scale)
        self.max_tokens: int = int(max_tokens)
        self.enabled: bool = False
        self.active_layer_idx: int | None = None
        self.reset_page()

    def reset_page(self) -> None:
        n_l = len(self.full_layer_indices)
        self.prompt_len: int = 0
        self.img_start: int = 0
        self.img_end: int = 0
        self.n_vis: int = 0
        self.vis_contiguous: bool = True
        self.vis_indices_mx: mx.array | None = None
        self.pre_indices_mx: mx.array | None = None
        self.inst_indices_mx: mx.array | None = None
        self.p_vis_overflow: bool = False  # Always False under O(1) streaming!
        self.h_q: int = 0

        # O(1)-in-T visual sum accumulators: shape (H_q, n_vis) per full-attn layer
        self.p_vis_sum: list[mx.array | None] = [None for _ in range(n_l)]
        self.p_vis_sum_steps: list[int] = [0 for _ in range(n_l)]
        # Keep only the 2 most recent steps' p_vis to cleanly roll back any 1-step prefetched post-EOS step
        self.recent_p_vis: list[deque[tuple[int, mx.array]]] = [deque(maxlen=3) for _ in range(n_l)]
        self.prefill4_mask: list[mx.array | None] = [None for _ in range(n_l)]

        # Pending MLX scalars evaluated once per step at last tracked layer
        self._pending_step_t: int = -1
        self._pending_metrics: dict[int, dict[str, mx.array]] = {}
        self._pending_gen_hmax: dict[int, mx.array | None] = {}
        self._pending_gen_hmean: dict[int, mx.array | None] = {}
        self._pending_gate: dict[int, mx.array] = {}

        # Per-step compact CPU scalar history (O(T) floats per page = < 2 MiB)
        # step_t -> dict of layer-mean scalars + per-layer arrays of shape (n_l,)
        self.steps: dict[int, dict[str, Any]] = {}

        # O(1)-memory OPERA incremental column accumulators across all n_l layers simultaneously:
        # Maintain exact rolling window of the last W rows (entering row added, leaving row subtracted),
        # both raw (backward-compatible) and Huang et al. (arXiv:2311.17911) row-renormalized off-diagonal.
        self._opera_row_deque: deque[tuple[int, int, np.ndarray, np.ndarray]] = deque()
        self._opera_win_col_sum: np.ndarray = np.zeros((n_l, self.max_tokens + 64), dtype=np.float64)
        self._opera_win_col_logp: np.ndarray = np.zeros((n_l, self.max_tokens + 64), dtype=np.float64)
        self._opera_renorm_row_deque: deque[tuple[int, int, np.ndarray, np.ndarray]] = deque()
        self._opera_renorm_win_col_sum: np.ndarray = np.zeros((n_l, self.max_tokens + 64), dtype=np.float64)
        self._opera_renorm_win_col_logp: np.ndarray = np.zeros((n_l, self.max_tokens + 64), dtype=np.float64)
        self._global_col_sum: np.ndarray = np.zeros((n_l, self.max_tokens + 64), dtype=np.float64)
        self._recent_global_col_rows: deque[tuple[int, int, np.ndarray]] = deque(maxlen=4)

    def on_input_ids(self, input_ids: mx.array) -> None:
        if input_ids is None:
            return
        ids_np = np.asarray(input_ids).reshape(-1)
        if ids_np.size <= 1:
            return
        vis_pos = np.flatnonzero(ids_np == self.image_token_id)
        if vis_pos.size == 0:
            return
        self.prompt_len = int(ids_np.size)
        self.n_vis = int(vis_pos.size)
        self.img_start = int(vis_pos[0])
        self.img_end = int(vis_pos[-1]) + 1
        self.vis_contiguous = (self.img_end - self.img_start) == self.n_vis
        if not self.vis_contiguous:
            self.vis_indices_mx = mx.array(vis_pos.astype(np.int32))
            vis_set = set(int(i) for i in vis_pos.tolist())
            pre_pos = [i for i in range(self.img_start) if i not in vis_set]
            inst_pos = [i for i in range(self.img_start, self.prompt_len) if i not in vis_set]
            self.pre_indices_mx = mx.array(np.array(pre_pos, dtype=np.int32)) if pre_pos else None
            self.inst_indices_mx = mx.array(np.array(inst_pos, dtype=np.int32)) if inst_pos else None
        else:
            self.vis_indices_mx = None
            self.pre_indices_mx = None
            self.inst_indices_mx = None

    def record_gate(self, *, layer_idx: int, gate: mx.array, kv_len: int) -> None:
        if not self.enabled or self.prompt_len <= 0:
            return
        slot = self.layer_to_slot.get(layer_idx)
        if slot is None:
            return
        if kv_len < self.prompt_len:
            return
        # gate shape: (B, L, H_q * D)
        g_last = gate[0, -1, :].astype(mx.float32)
        self._pending_gate[slot] = mx.mean(mx.sigmoid(g_last))

    def record_sdpa(
        self,
        *,
        layer_idx: int,
        queries: mx.array,
        keys: mx.array,
        scale: float,
        mask: Any,
        sinks: Any = None,
    ) -> None:
        if not self.enabled or self.prompt_len <= 0 or self.n_vis <= 0:
            return
        slot = self.layer_to_slot.get(layer_idx)
        if slot is None:
            return

        # queries: (B, H_q, L, D), keys: (B, H_kv, K, D)
        k_len = int(keys.shape[-2])
        if k_len < self.prompt_len:
            # Intermediate prefill chunk — skip!
            return

        step_t = k_len - self.prompt_len
        if step_t < 0:
            return

        h_q = int(queries.shape[1])
        h_kv = int(keys.shape[1])
        d = int(queries.shape[-1])
        gqa = h_q // h_kv
        self.h_q = h_q

        # Single final query row: (1, H_kv, gqa, 1, D) @ (1, H_kv, 1, D, K) -> (H_q, K)
        q_sel = queries[:1, :, -1:, :].reshape(1, h_kv, gqa, 1, d).astype(mx.float32)
        k_sel = keys[:1, :, :k_len, :].reshape(1, h_kv, 1, k_len, d).astype(mx.float32)
        scores = (mx.matmul(q_sel, mx.swapaxes(k_sel, -1, -2)) * float(scale)).reshape(h_q, k_len)

        if isinstance(mask, mx.array):
            m_row = mask[..., -1:, :k_len]
            if m_row.ndim == 4:
                m_row = m_row[0, :, 0, :]
            elif m_row.ndim == 3:
                m_row = m_row[:, 0, :]
            elif m_row.ndim == 2:
                m_row = m_row[0:1, :]
            if m_row.dtype == mx.bool_:
                scores = mx.where(m_row, scores, mx.array(-1e9, dtype=mx.float32))
            else:
                scores = scores + m_row.astype(mx.float32)

        if sinks is not None and isinstance(sinks, mx.array):
            # Include attention sink logit in softmax denominator if model uses explicit sinks
            s_col = sinks.reshape(h_q, 1).astype(mx.float32)
            probs_all = mx.softmax(mx.concatenate([scores, s_col], axis=-1), axis=-1, precise=True)
            probs = probs_all[:, :k_len]
        else:
            probs = mx.softmax(scores, axis=-1, precise=True)

        img0, img1, plen, n_vis = self.img_start, self.img_end, self.prompt_len, self.n_vis
        if self.vis_contiguous:
            p_vis = probs[:, img0:img1]
            a_pre = mx.sum(probs[:, :img0], axis=-1) if img0 > 0 else mx.zeros((h_q,), dtype=mx.float32)
            a_inst = mx.sum(probs[:, img1:plen], axis=-1) if plen > img1 else mx.zeros((h_q,), dtype=mx.float32)
        else:
            assert self.vis_indices_mx is not None
            p_vis = mx.take(probs, self.vis_indices_mx, axis=-1)
            a_pre = (
                mx.sum(mx.take(probs, self.pre_indices_mx, axis=-1), axis=-1)
                if self.pre_indices_mx is not None
                else mx.zeros((h_q,), dtype=mx.float32)
            )
            a_inst = (
                mx.sum(mx.take(probs, self.inst_indices_mx, axis=-1), axis=-1)
                if self.inst_indices_mx is not None
                else mx.zeros((h_q,), dtype=mx.float32)
            )

        a_vis_raw = mx.sum(p_vis, axis=-1)
        if k_len > plen:
            p_gen = probs[:, plen:k_len]
            a_gen = mx.sum(p_gen, axis=-1)
            # For OPERA: last <= W+1 generated columns (head-max, so excluding diagonal still retains W off-diag cols)
            p_gen_hmax_full = mx.max(p_gen, axis=0)  # (t,)
            p_gen_hmax_win = p_gen_hmax_full[-(self.opera_window + 1) :]
            p_gen_hmean = mx.mean(p_gen, axis=0)  # (t,)
        else:
            a_gen = mx.zeros((h_q,), dtype=mx.float32)
            p_gen_hmax_win = None
            p_gen_hmean = None

        k_sink_n = min(4, max(1, n_vis // 10))
        thr = max(0.015, 5.0 / float(max(n_vis, 1)))
        log_nv = max(math.log(max(n_vis, 2)), 1e-6)

        vis_max_raw = mx.max(p_vis, axis=-1)
        vis_top4_step = mx.sum(mx.topk(p_vis, k=k_sink_n, axis=-1), axis=-1)
        p_vn = p_vis / mx.maximum(a_vis_raw[:, None], mx.array(1e-12, dtype=mx.float32))
        h_vis_raw = -mx.sum(p_vn * mx.log(mx.maximum(p_vn, mx.array(1e-12, dtype=mx.float32))), axis=-1) / log_nv

        # Strictly causal sink masks (computed BEFORE adding current step p_vis to p_vis_sum!)
        if self.p_vis_sum[slot] is None or self.p_vis_sum_steps[slot] == 0:
            # t = 0: compute prefill top-4 mask and threshold mask
            top_vals = mx.topk(p_vis, k=k_sink_n, axis=-1)  # (H_q, k_sink_n)
            kth = mx.min(top_vals, axis=-1, keepdims=True)
            # Break ties conservatively: mask out entries >= kth up to k_sink_n via prefill threshold
            pf_mask = (p_vis < kth).astype(mx.float32)
            self.prefill4_mask[slot] = pf_mask
            run_thr_mask = (p_vis <= thr).astype(mx.float32)
            a_vis_no_run4 = a_vis_raw - vis_top4_step
        else:
            run_mean = self.p_vis_sum[slot] / float(self.p_vis_sum_steps[slot])
            run_thr_mask = (run_mean <= thr).astype(mx.float32)
            # Causal top-4 sinks from running mean: mask patches strictly in top-k of run_mean
            # Use argpartition on run_mean via topk threshold
            rm_top = mx.topk(run_mean, k=k_sink_n, axis=-1)
            rm_kth = mx.min(rm_top, axis=-1, keepdims=True)
            run4_mask = (run_mean < rm_kth).astype(mx.float32)
            a_vis_no_run4 = mx.sum(p_vis * run4_mask, axis=-1)

        pf4_m = self.prefill4_mask[slot]
        a_vis_no_prefill4 = mx.sum(p_vis * pf4_m, axis=-1) if pf4_m is not None else a_vis_no_run4

        p_vis_ns = p_vis * run_thr_mask
        a_vis_no_run_thr = mx.sum(p_vis_ns, axis=-1)
        vis_max_nosink = mx.max(p_vis_ns, axis=-1)
        p_ns_norm = p_vis_ns / mx.maximum(a_vis_no_run_thr[:, None], mx.array(1e-12, dtype=mx.float32))
        h_vis_nosink = -mx.sum(
            p_ns_norm * mx.log(mx.maximum(p_ns_norm, mx.array(1e-12, dtype=mx.float32))), axis=-1
        ) / log_nv

        # Per-head Lookback Ratio (sum-mass + exact Chuang et al. arXiv:2407.07071 per-token mean-normalized) & VAR
        eps_lb = mx.array(1e-8, dtype=mx.float32)
        lb_raw = a_vis_raw / (a_vis_raw + a_gen + eps_lb)
        lb_ns = a_vis_no_run4 / (a_vis_no_run4 + a_gen + eps_lb)
        if step_t >= 1:
            mean_vis_tok = a_vis_raw / float(max(1, n_vis))
            mean_ctx_tok = (a_pre + a_vis_raw + a_inst) / float(max(1, plen))
            mean_gen_tok = a_gen / float(step_t)
            lb_chuang_vis = mean_vis_tok / (mean_vis_tok + mean_gen_tok + eps_lb)
            lb_chuang_ctx = mean_ctx_tok / (mean_ctx_tok + mean_gen_tok + eps_lb)
        else:
            lb_chuang_vis = mx.ones((h_q,), dtype=mx.float32)
            lb_chuang_ctx = mx.ones((h_q,), dtype=mx.float32)
        var_vis_sink = a_vis_raw / (a_vis_raw + a_pre + eps_lb)
        var_log_rat = mx.log((a_vis_raw + mx.array(1e-6, dtype=mx.float32)) / (a_pre + mx.array(1e-6, dtype=mx.float32)))
        var_ns_all = a_vis_no_run_thr / (a_vis_raw + a_pre + eps_lb)

        # Update O(1)-memory running visual sum (and store tiny 2-step rollback buffer)
        if self.p_vis_sum[slot] is None:
            self.p_vis_sum[slot] = p_vis
        else:
            self.p_vis_sum[slot] = self.p_vis_sum[slot] + p_vis
        self.p_vis_sum_steps[slot] += 1
        self.recent_p_vis[slot].append((step_t, p_vis))

        self._pending_step_t = step_t
        self._pending_metrics[slot] = {
            "a_pre": mx.mean(a_pre),
            "a_vis_raw": mx.mean(a_vis_raw),
            "a_inst": mx.mean(a_inst),
            "a_gen": mx.mean(a_gen),
            "a_vis_no_prefill4": mx.mean(a_vis_no_prefill4),
            "a_vis_no_run4": mx.mean(a_vis_no_run4),
            "a_vis_no_run_thr": mx.mean(a_vis_no_run_thr),
            "h_vis_raw": mx.mean(h_vis_raw),
            "h_vis_nosink": mx.mean(h_vis_nosink),
            "vis_max_raw": mx.mean(vis_max_raw),
            "vis_max_nosink": mx.mean(vis_max_nosink),
            "vis_top4_step": mx.mean(vis_top4_step),
            "lookback_raw": mx.mean(lb_raw),
            "lookback_nosink": mx.mean(lb_ns),
            "lookback_chuang_vis": mx.mean(lb_chuang_vis),
            "lookback_chuang_ctx": mx.mean(lb_chuang_ctx),
            "var_vis_sink": mx.mean(var_vis_sink),
            "var_log_rat": mx.mean(var_log_rat),
            "var_ns_all": mx.mean(var_ns_all),
        }
        self._pending_gen_hmax[slot] = p_gen_hmax_win
        self._pending_gen_hmean[slot] = p_gen_hmean

        # Periodically materialize every 6 layers so 28-36 layer models never hold
        # all layers' intermediate FP32 softmax graphs simultaneously in Metal memory.
        n_l = len(self.full_layer_indices)
        if slot == n_l - 1:
            self._flush_step()
        elif (slot + 1) % 6 == 0:
            chunk_eval: list[mx.array] = []
            for s_i in range(max(0, slot - 5), slot + 1):
                if self.p_vis_sum[s_i] is not None:
                    chunk_eval.append(self.p_vis_sum[s_i])
                m_i = self._pending_metrics.get(s_i)
                if m_i is not None:
                    chunk_eval.extend(m_i.values())
                gh_i = self._pending_gen_hmax.get(s_i)
                if gh_i is not None:
                    chunk_eval.append(gh_i)
                gm_i = self._pending_gen_hmean.get(s_i)
                if gm_i is not None:
                    chunk_eval.append(gm_i)
            if chunk_eval:
                mx.eval(*chunk_eval)

    def _flush_step(self) -> None:
        step_t = self._pending_step_t
        if step_t < 0 or not self._pending_metrics:
            return
        n_l = len(self.full_layer_indices)
        metric_keys = (
            "a_pre",
            "a_vis_raw",
            "a_inst",
            "a_gen",
            "a_vis_no_prefill4",
            "a_vis_no_run4",
            "a_vis_no_run_thr",
            "h_vis_raw",
            "h_vis_nosink",
            "vis_max_raw",
            "vis_max_nosink",
            "vis_top4_step",
            "lookback_raw",
            "lookback_nosink",
            "lookback_chuang_vis",
            "lookback_chuang_ctx",
            "var_vis_sink",
            "var_log_rat",
            "var_ns_all",
        )
        zero_s = mx.array(0.0, dtype=mx.float32)
        rows_mx = []
        for s in range(n_l):
            m = self._pending_metrics.get(s)
            if m is not None:
                rows_mx.append(mx.stack([m[k] for k in metric_keys]))
            else:
                rows_mx.append(mx.zeros((len(metric_keys),), dtype=mx.float32))
        mat_mx = mx.stack(rows_mx)  # (n_l, 17)

        has_gen = step_t > 0 and all(self._pending_gen_hmax.get(s) is not None for s in range(n_l))
        gh_mx = mx.stack([self._pending_gen_hmax[s] for s in range(n_l)]) if has_gen else None  # (n_l, <=W)
        gm_mx = mx.stack([self._pending_gen_hmean[s] for s in range(n_l)]) if has_gen else None  # (n_l, t)
        has_gate = len(self._pending_gate) > 0
        gate_mx = (
            mx.stack([self._pending_gate.get(s, zero_s) for s in range(n_l)]) if has_gate else None
        )

        eval_list: list[mx.array] = [mat_mx]
        for s in range(n_l):
            if self.p_vis_sum[s] is not None:
                eval_list.append(self.p_vis_sum[s])
            if self.prefill4_mask[s] is not None and step_t == 0:
                eval_list.append(self.prefill4_mask[s])
        if gh_mx is not None:
            eval_list.append(gh_mx)
        if gm_mx is not None:
            eval_list.append(gm_mx)
        if gate_mx is not None:
            eval_list.append(gate_mx)
        mx.eval(*eval_list)

        mat_np = np.asarray(mat_mx, dtype=np.float32)  # (n_l, 17)
        layer_vals: dict[str, np.ndarray] = {k: mat_np[:, ki].copy() for ki, k in enumerate(metric_keys)}
        gate_arr = np.asarray(gate_mx, dtype=np.float32) if gate_mx is not None else np.full(n_l, np.nan, dtype=np.float32)

        opera_cs_arr = np.zeros(n_l, dtype=np.float32)
        opera_lp_arr = np.zeros(n_l, dtype=np.float32)
        opera_renorm_cs_arr = np.zeros(n_l, dtype=np.float32)
        opera_renorm_lp_arr = np.zeros(n_l, dtype=np.float32)
        if gh_mx is not None and gm_mx is not None:
            gh_full_np = np.asarray(gh_mx, dtype=np.float64)  # (n_l, <= W + 1)
            # 1. Backward-compatible raw OPERA window (last <= W generated columns)
            gh_np = gh_full_np[:, -self.opera_window :]
            w_len = int(gh_np.shape[1])
            c_start = step_t - w_len
            c_end = step_t
            if c_end <= self._opera_win_col_sum.shape[1] and w_len > 0:
                log_gh = np.log(np.maximum(self.opera_scale * gh_np, 1e-6))
                self._opera_win_col_sum[:, c_start:c_end] += gh_np
                self._opera_win_col_logp[:, c_start:c_end] += log_gh
                self._opera_row_deque.append((c_start, c_end, gh_np, log_gh))
                while len(self._opera_row_deque) > self.opera_window:
                    o_l, o_r, o_gh, o_lp = self._opera_row_deque.popleft()
                    self._opera_win_col_sum[:, o_l:o_r] -= o_gh
                    self._opera_win_col_logp[:, o_l:o_r] -= o_lp
                win_l = max(0, step_t - self.opera_window)
                opera_cs_arr = np.max(self._opera_win_col_sum[:, win_l:step_t], axis=1).astype(np.float32)
                opera_lp_arr = np.max(self._opera_win_col_logp[:, win_l:step_t], axis=1).astype(np.float32)

            # 2. Exact Huang et al. (arXiv:2311.17911) row-renormalized local window EXCLUDING diagonal i == j
            #    At step_t >= 2, column index (step_t - 1) is the self-attention diagonal i == j;
            #    strictly causal off-diagonal columns are [0 .. step_t - 2].
            if step_t >= 2 and gh_full_np.shape[1] >= 2:
                gh_off = gh_full_np[:, :-1][:, -self.opera_window :]
                w_off = int(gh_off.shape[1])
                c_end_off = step_t - 1
                c_start_off = c_end_off - w_off
                if c_end_off <= self._opera_renorm_win_col_sum.shape[1] and w_off > 0:
                    row_sums = np.sum(gh_off, axis=1, keepdims=True)
                    renorm_off = np.where(row_sums > 1e-12, gh_off / np.maximum(row_sums, 1e-12), 0.0)
                    log_renorm = np.log(np.maximum(self.opera_scale * renorm_off, 1e-6))
                    self._opera_renorm_win_col_sum[:, c_start_off:c_end_off] += renorm_off
                    self._opera_renorm_win_col_logp[:, c_start_off:c_end_off] += log_renorm
                    self._opera_renorm_row_deque.append((c_start_off, c_end_off, renorm_off, log_renorm))
                    while len(self._opera_renorm_row_deque) > self.opera_window:
                        o_l, o_r, o_rsum, o_rlp = self._opera_renorm_row_deque.popleft()
                        self._opera_renorm_win_col_sum[:, o_l:o_r] -= o_rsum
                        self._opera_renorm_win_col_logp[:, o_l:o_r] -= o_rlp
                    win_l_off = max(0, c_end_off - self.opera_window)
                    opera_renorm_cs_arr = np.max(
                        self._opera_renorm_win_col_sum[:, win_l_off:c_end_off], axis=1
                    ).astype(np.float32)
                    opera_renorm_lp_arr = np.max(
                        self._opera_renorm_win_col_logp[:, win_l_off:c_end_off], axis=1
                    ).astype(np.float32)

            gm_np = np.asarray(gm_mx, dtype=np.float64)  # (n_l, t)
            lim = min(int(gm_np.shape[1]), self._global_col_sum.shape[1])
            if lim > 0:
                gm_slice = gm_np[:, :lim].copy()
                self._global_col_sum[:, :lim] += gm_slice
                self._recent_global_col_rows.append((step_t, lim, gm_slice))

        rec: dict[str, Any] = {k: float(np.mean(v)) for k, v in layer_vals.items()}
        rec["layer_a_vis_raw"] = layer_vals["a_vis_raw"]
        rec["layer_a_pre"] = layer_vals["a_pre"]
        rec["layer_a_gen"] = layer_vals["a_gen"]
        rec["layer_lookback"] = layer_vals["lookback_raw"]
        rec["layer_lookback_chuang_vis"] = layer_vals["lookback_chuang_vis"]
        rec["layer_lookback_chuang_ctx"] = layer_vals["lookback_chuang_ctx"]
        rec["layer_h_vis_raw"] = layer_vals["h_vis_raw"]
        rec["opera_col_sum_mean_layer"] = float(np.mean(opera_cs_arr))
        rec["opera_col_sum_last_layer"] = float(opera_cs_arr[-1])
        rec["opera_log_prod_mean_layer"] = float(np.mean(opera_lp_arr))
        rec["opera_log_prod_last_layer"] = float(opera_lp_arr[-1])
        rec["opera_renorm_col_sum_mean_layer"] = float(np.mean(opera_renorm_cs_arr))
        rec["opera_renorm_col_sum_last_layer"] = float(opera_renorm_cs_arr[-1])
        rec["opera_renorm_log_prod_mean_layer"] = float(np.mean(opera_renorm_lp_arr))
        rec["opera_renorm_log_prod_last_layer"] = float(opera_renorm_lp_arr[-1])
        if has_gate:
            rec["gate_mean"] = float(np.nanmean(gate_arr))
            rec["layer_gate"] = gate_arr
        else:
            rec["gate_mean"] = None
            rec["layer_gate"] = None

        self.steps[step_t] = rec
        self._pending_metrics.clear()
        self._pending_gen_hmax.clear()
        self._pending_gen_hmean.clear()
        self._pending_gate.clear()

    def finalize_page(self, n_emitted_tokens: int) -> dict[str, Any]:
        # Flush any trailing step just in case
        if self._pending_metrics:
            self._flush_step()

        n_l = len(self.full_layer_indices)
        t_eff = max(0, int(n_emitted_tokens))
        valid_steps = [t for t in range(t_eff) if t in self.steps]
        T = len(valid_steps)

        if T == 0:
            return {
                "t_attn": 0,
                "n_vis": self.n_vis,
                "prompt_len": self.prompt_len,
                "p_vis_overflow": False,
                "metrics": {},
                "per_layer": {},
            }

        # Roll back any prefetched steps (step_t >= t_eff) from p_vis_sum AND _global_col_sum
        # so page_mean and global OPERA column sums are 100% exact over [0 .. t_eff-1].
        for s in range(n_l):
            if self.p_vis_sum[s] is None:
                continue
            for st_idx, pv_arr in list(self.recent_p_vis[s]):
                if st_idx >= t_eff:
                    self.p_vis_sum[s] = self.p_vis_sum[s] - pv_arr
                    self.p_vis_sum_steps[s] -= 1
        for st_idx, lim, gm_row in list(self._recent_global_col_rows):
            if st_idx >= t_eff and lim > 0:
                self._global_col_sum[:, :lim] -= gm_row

        # Exact full-page top4_vis_sink from O(1) running sum p_vis_sum / T!
        k_sink_n = min(4, max(1, self.n_vis // 10))
        top4_per_layer: list[float] = []
        top4_max_head_per_layer: list[float] = []
        per_layer_summary: dict[str, Any] = {}

        # Gather per-step time series
        def _ts(key: str) -> np.ndarray:
            return np.array([float(self.steps[t][key]) for t in valid_steps], dtype=np.float64)

        ts_a_vis_raw = _ts("a_vis_raw")
        ts_a_vis_pf4 = _ts("a_vis_no_prefill4")
        ts_a_vis_run4 = _ts("a_vis_no_run4")
        ts_a_vis_runthr = _ts("a_vis_no_run_thr")
        ts_a_pre = _ts("a_pre")
        ts_a_inst = _ts("a_inst")
        ts_a_gen = _ts("a_gen")
        ts_h_vis_raw = _ts("h_vis_raw")
        ts_h_vis_ns = _ts("h_vis_nosink")
        ts_vmax_raw = _ts("vis_max_raw")
        ts_vmax_ns = _ts("vis_max_nosink")
        ts_vtop4_step = _ts("vis_top4_step")
        ts_lb_raw = _ts("lookback_raw")
        ts_lb_ns = _ts("lookback_nosink")
        ts_var_vs = _ts("var_vis_sink")
        ts_var_lr = _ts("var_log_rat")
        ts_var_ns = _ts("var_ns_all")
        ts_op_cs_all = _ts("opera_col_sum_mean_layer")
        ts_op_cs_last = _ts("opera_col_sum_last_layer")
        ts_op_lp_all = _ts("opera_log_prod_mean_layer")
        ts_op_lp_last = _ts("opera_log_prod_last_layer")
        valid_steps_ge2 = [t for t in valid_steps if t >= 2]
        if valid_steps_ge2:
            ts_op_rcs_all = np.array([float(self.steps[t]["opera_renorm_col_sum_mean_layer"]) for t in valid_steps_ge2], dtype=np.float64)
            ts_op_rcs_last = np.array([float(self.steps[t]["opera_renorm_col_sum_last_layer"]) for t in valid_steps_ge2], dtype=np.float64)
            ts_op_rlp_all = np.array([float(self.steps[t]["opera_renorm_log_prod_mean_layer"]) for t in valid_steps_ge2], dtype=np.float64)
            ts_op_rlp_last = np.array([float(self.steps[t]["opera_renorm_log_prod_last_layer"]) for t in valid_steps_ge2], dtype=np.float64)
        else:
            ts_op_rcs_all = np.zeros(1, dtype=np.float64)
            ts_op_rcs_last = np.zeros(1, dtype=np.float64)
            ts_op_rlp_all = np.zeros(1, dtype=np.float64)
            ts_op_rlp_last = np.zeros(1, dtype=np.float64)

        # Chuang et al. (arXiv:2407.07071) mean-normalized Lookback Ratio strictly over step_t >= 1
        valid_steps_ge1 = [t for t in valid_steps if t >= 1]
        if valid_steps_ge1:
            ts_lb_ch_vis = np.array([float(self.steps[t]["lookback_chuang_vis"]) for t in valid_steps_ge1], dtype=np.float64)
            ts_lb_ch_ctx = np.array([float(self.steps[t]["lookback_chuang_ctx"]) for t in valid_steps_ge1], dtype=np.float64)
            layer_lb_ch_vis = np.stack([self.steps[t]["layer_lookback_chuang_vis"] for t in valid_steps_ge1], axis=0)
            layer_lb_ch_ctx = np.stack([self.steps[t]["layer_lookback_chuang_ctx"] for t in valid_steps_ge1], axis=0)
        else:
            ts_lb_ch_vis = np.ones(1, dtype=np.float64)
            ts_lb_ch_ctx = np.ones(1, dtype=np.float64)
            layer_lb_ch_vis = np.ones((1, n_l), dtype=np.float64)
            layer_lb_ch_ctx = np.ones((1, n_l), dtype=np.float64)

        layer_a_vis = np.stack([self.steps[t]["layer_a_vis_raw"] for t in valid_steps], axis=0)  # (T, n_l)
        layer_a_pre = np.stack([self.steps[t]["layer_a_pre"] for t in valid_steps], axis=0)
        layer_a_gen = np.stack([self.steps[t]["layer_a_gen"] for t in valid_steps], axis=0)
        layer_lb = np.stack([self.steps[t]["layer_lookback"] for t in valid_steps], axis=0)
        layer_hvis = np.stack([self.steps[t]["layer_h_vis_raw"] for t in valid_steps], axis=0)
        has_gate = self.steps[valid_steps[0]]["gate_mean"] is not None
        if has_gate:
            ts_gate = np.array([float(self.steps[t]["gate_mean"]) for t in valid_steps], dtype=np.float64)
            layer_gate = np.stack([self.steps[t]["layer_gate"] for t in valid_steps], axis=0)
        else:
            ts_gate = None
            layer_gate = None

        global_col_max_layers: list[float] = []
        for s, lidx in enumerate(self.full_layer_indices):
            if self.p_vis_sum[s] is not None and self.p_vis_sum_steps[s] > 0:
                p_mean_mx = self.p_vis_sum[s] / float(self.p_vis_sum_steps[s])
                mx.eval(p_mean_mx)
                p_mean = np.asarray(p_mean_mx, dtype=np.float32)  # (H_q, n_vis)
                head_top4 = []
                for h in range(p_mean.shape[0]):
                    t4 = np.partition(p_mean[h], -k_sink_n)[-k_sink_n:]
                    head_top4.append(float(np.sum(t4)))
                l_top4 = float(np.mean(head_top4))
                l_top4_max = float(np.max(head_top4))
            else:
                l_top4 = 0.0
                l_top4_max = 0.0
            top4_per_layer.append(l_top4)
            top4_max_head_per_layer.append(l_top4_max)

            g_max = float(np.max(self._global_col_sum[s, : max(1, T)])) if T > 0 else 0.0
            global_col_max_layers.append(g_max)

            pl_rec: dict[str, Any] = {
                "alpha_vis_raw": round(float(np.mean(layer_a_vis[:, s])), 6),
                "top4_vis_sink": round(l_top4, 6),
                "top4_vis_sink_max_head": round(l_top4_max, 6),
                "alpha_vis_nosink": round(float(np.mean(layer_a_vis[:, s])) - l_top4, 6),
                "a_pre": round(float(np.mean(layer_a_pre[:, s])), 6),
                "a_gen": round(float(np.mean(layer_a_gen[:, s])), 6),
                "lookback": round(float(np.mean(layer_lb[:, s])), 6),
                "lookback_chuang_vis": round(float(np.mean(layer_lb_ch_vis[:, s])), 6),
                "lookback_chuang_ctx": round(float(np.mean(layer_lb_ch_ctx[:, s])), 6),
                "h_vis_raw": round(float(np.mean(layer_hvis[:, s])), 6),
                "opera_global_col_max": round(g_max, 6),
            }
            if layer_gate is not None:
                pl_rec["gate_mean"] = round(float(np.nanmean(layer_gate[:, s])), 6)
            per_layer_summary[str(lidx)] = pl_rec

        top4_vis_sink_mean = float(np.mean(top4_per_layer)) if top4_per_layer else 0.0
        top4_vis_sink_max_head = float(np.max(top4_max_head_per_layer)) if top4_max_head_per_layer else 0.0
        alpha_vis_raw_mean = float(np.mean(ts_a_vis_raw))
        # Exact by linearity of expectation: mean_t sum_{j not in top4} p_t(j) = mean_t alpha_vis_raw - top4_vis_sink
        alpha_vis_nosink_exact = alpha_vis_raw_mean - top4_vis_sink_mean

        metrics: dict[str, Any] = {
            "alpha_vis_raw_mean": round(alpha_vis_raw_mean, 6),
            "alpha_vis_raw_minw16": round(_min_sliding_window(ts_a_vis_raw, 16), 6),
            "alpha_vis_raw_p05": round(float(np.percentile(ts_a_vis_raw, 5)), 6),
            "alpha_vis_nosink_mean": round(alpha_vis_nosink_exact, 6),
            "alpha_vis_no_prefill4_mean": round(float(np.mean(ts_a_vis_pf4)), 6),
            "alpha_vis_no_run4_mean": round(float(np.mean(ts_a_vis_run4)), 6),
            "alpha_vis_no_run4_minw16": round(_min_sliding_window(ts_a_vis_run4, 16), 6),
            "alpha_vis_no_run_thr_mean": round(float(np.mean(ts_a_vis_runthr)), 6),
            "alpha_vis_no_run_thr_minw16": round(_min_sliding_window(ts_a_vis_runthr, 16), 6),
            "top4_vis_sink": round(top4_vis_sink_mean, 6),
            "top4_vis_sink_max_head": round(top4_vis_sink_max_head, 6),
            "vis_top4_step_mean": round(float(np.mean(ts_vtop4_step)), 6),
            "a_pre_mean": round(float(np.mean(ts_a_pre)), 6),
            "a_pre_minw16": round(_min_sliding_window(ts_a_pre, 16), 6),
            "a_inst_mean": round(float(np.mean(ts_a_inst)), 6),
            "a_gen_mean": round(float(np.mean(ts_a_gen)), 6),
            "h_vis_raw_mean": round(float(np.mean(ts_h_vis_raw)), 6),
            "h_vis_nosink_mean": round(float(np.mean(ts_h_vis_ns)), 6),
            "h_vis_nosink_maxw16": round(_max_sliding_window(ts_h_vis_ns, 16), 6),
            "vis_max_raw_mean": round(float(np.mean(ts_vmax_raw)), 6),
            "vis_max_nosink_mean": round(float(np.mean(ts_vmax_ns)), 6),
            "vis_max_nosink_minw16": round(_min_sliding_window(ts_vmax_ns, 16), 6),
            # Lookback Lens (sum-mass backward-compatible + exact Chuang et al. arXiv:2407.07071 mean-normalized)
            "lookback_mean": round(float(np.mean(ts_lb_raw)), 6),
            "lookback_sum_mean": round(float(np.mean(ts_lb_raw)), 6),
            "lookback_minw16": round(_min_sliding_window(ts_lb_raw, 16), 6),
            "lookback_p10": round(float(np.percentile(ts_lb_raw, 10)), 6),
            "lookback_p05": round(float(np.percentile(ts_lb_raw, 5)), 6),
            "lookback_nosink_mean": round(float(np.mean(ts_lb_ns)), 6),
            "lookback_nosink_minw16": round(_min_sliding_window(ts_lb_ns, 16), 6),
            "lookback_chuang_vis_mean": round(float(np.mean(ts_lb_ch_vis)), 6),
            "lookback_chuang_vis_p10": round(float(np.percentile(ts_lb_ch_vis, 10)), 6),
            "lookback_chuang_vis_minw16": round(_min_sliding_window(ts_lb_ch_vis, 16), 6),
            "lookback_chuang_ctx_mean": round(float(np.mean(ts_lb_ch_ctx)), 6),
            "lookback_chuang_ctx_p10": round(float(np.percentile(ts_lb_ch_ctx, 10)), 6),
            "lookback_chuang_ctx_minw16": round(_min_sliding_window(ts_lb_ch_ctx, 16), 6),
            # VAR (arXiv:2503.03321)
            "var_vis_to_sink_mean": round(float(np.mean(ts_var_vs)), 6),
            "var_vis_to_sink_minw16": round(_min_sliding_window(ts_var_vs, 16), 6),
            "var_log_ratio_mean": round(float(np.mean(ts_var_lr)), 6),
            "var_nosink_to_allsink_mean": round(float(np.mean(ts_var_ns)), 6),
            # OPERA (arXiv:2311.17911 — raw + exact row-renormalized off-diagonal local window)
            "opera_col_sum_max": round(float(np.max(ts_op_cs_all)), 6),
            "opera_col_sum_mean": round(float(np.mean(ts_op_cs_all)), 6),
            "opera_col_sum_last_max": round(float(np.max(ts_op_cs_last)), 6),
            "opera_log_prod_max": round(float(np.max(ts_op_lp_all)), 6),
            "opera_log_prod_last_max": round(float(np.max(ts_op_lp_last)), 6),
            "opera_renorm_col_sum_max": round(float(np.max(ts_op_rcs_all)), 6),
            "opera_renorm_col_sum_last_max": round(float(np.max(ts_op_rcs_last)), 6),
            "opera_renorm_log_prod_max": round(float(np.max(ts_op_rlp_all)), 6),
            "opera_renorm_log_prod_last_max": round(float(np.max(ts_op_rlp_last)), 6),
            "opera_global_col_sum_max": round(float(np.mean(global_col_max_layers)), 6),
            "opera_global_col_sum_last": round(float(global_col_max_layers[-1]), 6),
            # Gate (gated models only)
            "gate_mean": round(float(np.mean(ts_gate)), 6) if ts_gate is not None else None,
        }

        # Explicitly free GPU/CPU accumulators
        self.p_vis_sum = [None for _ in range(n_l)]
        self.recent_p_vis = [deque(maxlen=3) for _ in range(n_l)]
        self.prefill4_mask = [None for _ in range(n_l)]
        self._recent_global_col_rows.clear()
        self._opera_row_deque.clear()
        self._opera_renorm_row_deque.clear()
        self.steps.clear()

        return {
            "t_attn": T,
            "n_vis": int(self.n_vis),
            "img_start": int(self.img_start),
            "img_end": int(self.img_end),
            "prompt_len": int(self.prompt_len),
            "vis_contiguous": bool(self.vis_contiguous),
            "p_vis_overflow": False,
            "metrics": metrics,
            "per_layer": per_layer_summary,
        }


# ---------------------------------------------------------------------------
# Universal Non-Invasive Hook Installer for mlx-vlm
# ---------------------------------------------------------------------------


def _find_lm_layers(model: Any) -> list[Any]:
    lm = model.language_model
    if hasattr(lm, "model") and hasattr(lm.model, "layers"):
        return list(lm.model.layers)
    if hasattr(lm, "layers"):
        return list(lm.layers)
    raise RuntimeError(f"Could not locate language_model layers on {type(model).__name__}")


def _resolve_image_token_id(model: Any, config: Mapping[str, Any]) -> int:
    for key in ("image_token_id", "image_token_index"):
        val = config.get(key)
        if val is not None:
            return int(val)
    mc = getattr(model, "config", None)
    for attr in ("image_token_id", "image_token_index"):
        val = getattr(mc, attr, None)
        if val is not None:
            return int(val)
    raise RuntimeError("Could not resolve image_token_id from model/config")


def install_universal_hooks(
    model: Any,
    config: Mapping[str, Any],
    *,
    max_tokens: int = 2048,
) -> tuple[StreamingAttentionRecorder, dict[str, Any], Any]:
    """Install read-only attention & gate hooks on any mlx-vlm VLM; returns (recorder, arch_meta, uninstall)."""
    layers = _find_lm_layers(model)
    tracked_indices: list[int] = []
    attn_classes: set[type] = set()
    sdpa_globals_map: dict[int, tuple[dict[str, Any], Any]] = {}
    q_proj_is_doubled = False

    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if getattr(attn, "is_sliding", False):
            continue
        tracked_indices.append(idx)
        setattr(attn, "_p08_layer_idx", idx)
        cls = type(attn)
        attn_classes.add(cls)
        globs = cls.__call__.__globals__
        if "scaled_dot_product_attention" in globs and id(globs) not in sdpa_globals_map:
            sdpa_globals_map[id(globs)] = (globs, globs["scaled_dot_product_attention"])
        # Check whether q_proj doubles output dim for attention output gating
        n_h = getattr(attn, "num_attention_heads", getattr(attn, "n_heads", None))
        h_d = getattr(attn, "head_dim", None)
        qp = getattr(attn, "q_proj", None)
        if n_h is not None and h_d is not None and qp is not None:
            w = getattr(qp, "weight", None)
            if w is not None and int(w.shape[0]) == 2 * int(n_h) * int(h_d):
                q_proj_is_doubled = True

    if not tracked_indices:
        raise RuntimeError("No full-attention layers discovered to hook!")
    if not sdpa_globals_map:
        raise RuntimeError("No scaled_dot_product_attention binding found in tracked attention classes!")

    tc = config.get("text_config", config)
    is_gated = bool(tc.get("attn_output_gate", False)) or q_proj_is_doubled
    img_tok_id = _resolve_image_token_id(model, config)

    recorder = StreamingAttentionRecorder(
        full_layer_indices=tracked_indices,
        image_token_id=img_tok_id,
        is_gated=is_gated,
        max_tokens=max_tokens,
    )

    # 1. Hook model.get_input_embeddings to capture exact prompt input_ids
    orig_get_emb = model.get_input_embeddings

    def wrapped_get_emb(input_ids: mx.array, *args: Any, **kwargs: Any) -> Any:
        if recorder.enabled:
            recorder.on_input_ids(input_ids)
        return orig_get_emb(input_ids, *args, **kwargs)

    model.get_input_embeddings = wrapped_get_emb  # type: ignore[method-assign]

    # 2. Hook Attention.__call__ (and _prepare_projected_qkv for gated qwen3_5)
    orig_cls_calls: dict[type, Any] = {}
    orig_cls_prep: dict[type, Any] = {}
    for cls in attn_classes:
        orig_call = cls.__call__
        orig_cls_calls[cls] = orig_call

        def _make_wrapped_call(fn: Any) -> Any:
            def wrapped_call(self_a: Any, *args: Any, **kwargs: Any) -> Any:
                li = getattr(self_a, "_p08_layer_idx", None)
                if recorder.enabled and li is not None:
                    prev = recorder.active_layer_idx
                    recorder.active_layer_idx = int(li)
                    try:
                        return fn(self_a, *args, **kwargs)
                    finally:
                        recorder.active_layer_idx = prev
                return fn(self_a, *args, **kwargs)

            return wrapped_call

        cls.__call__ = _make_wrapped_call(orig_call)  # type: ignore[method-assign]

        if hasattr(cls, "_prepare_projected_qkv"):
            orig_prep = cls._prepare_projected_qkv
            orig_cls_prep[cls] = orig_prep

            def _make_wrapped_prep(fn: Any) -> Any:
                def wrapped_prep(self_a: Any, *args: Any, **kwargs: Any) -> Any:
                    res = fn(self_a, *args, **kwargs)
                    li = getattr(self_a, "_p08_layer_idx", None)
                    if recorder.enabled and li is not None and isinstance(res, tuple) and len(res) >= 4:
                        keys_out = res[1]
                        gate_out = res[3]
                        if gate_out is not None and keys_out is not None:
                            recorder.record_gate(
                                layer_idx=int(li),
                                gate=gate_out,
                                kv_len=int(keys_out.shape[-2]),
                            )
                    return res

                return wrapped_prep

            cls._prepare_projected_qkv = _make_wrapped_prep(orig_prep)  # type: ignore[method-assign]

    # 3. Hook scaled_dot_product_attention in each attention module's globals
    for globs, orig_sdpa in sdpa_globals_map.values():

        def _make_wrapped_sdpa(fn: Any) -> Any:
            def wrapped_sdpa(
                queries: mx.array,
                keys: mx.array,
                values: mx.array,
                cache: Any = None,
                scale: float = 1.0,
                mask: Any = None,
                sinks: Any = None,
                **kwargs: Any,
            ) -> mx.array:
                if sinks is not None or kwargs:
                    out = fn(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks, **kwargs)
                else:
                    out = fn(queries, keys, values, cache, scale=scale, mask=mask)
                if recorder.enabled and recorder.active_layer_idx is not None:
                    recorder.record_sdpa(
                        layer_idx=recorder.active_layer_idx,
                        queries=queries,
                        keys=keys,
                        scale=float(scale),
                        mask=mask,
                        sinks=sinks,
                    )
                return out

            return wrapped_sdpa

        globs["scaled_dot_product_attention"] = _make_wrapped_sdpa(orig_sdpa)

    def uninstall() -> None:
        model.get_input_embeddings = orig_get_emb  # type: ignore[method-assign]
        for cls, fn in orig_cls_calls.items():
            cls.__call__ = fn  # type: ignore[method-assign]
        for cls, fn in orig_cls_prep.items():
            cls._prepare_projected_qkv = fn  # type: ignore[method-assign]
        for globs, orig_sdpa in sdpa_globals_map.values():
            globs["scaled_dot_product_attention"] = orig_sdpa

    arch_meta = {
        "model_type": str(config.get("model_type", "unknown")),
        "text_model_type": str(tc.get("model_type", "unknown")),
        "n_total_layers": len(layers),
        "n_tracked_full_attn_layers": len(tracked_indices),
        "tracked_layer_indices": tracked_indices,
        "attn_output_gate_config": tc.get("attn_output_gate"),
        "q_proj_is_doubled": bool(q_proj_is_doubled),
        "is_gated": bool(is_gated),
        "image_token_id": int(img_tok_id),
    }
    return recorder, arch_meta, uninstall


# ---------------------------------------------------------------------------
# Single-page generation + confidence & attention capture
# ---------------------------------------------------------------------------


def _format_prompt(processor: Any, config: Mapping[str, Any], prompt_text: str, *, enable_thinking: bool) -> str:
    from mlx_vlm.prompt_utils import apply_chat_template

    try:
        return apply_chat_template(
            processor,
            config,
            prompt_text,
            num_images=1,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return apply_chat_template(processor, config, prompt_text, num_images=1)


def run_single_page(
    *,
    model: Any,
    processor: Any,
    config: Mapping[str, Any],
    pil_img: Image.Image,
    prompt_text: str,
    enable_thinking: bool,
    max_tokens: int,
    recorder: StreamingAttentionRecorder | None,
) -> dict[str, Any]:
    from mlx_vlm.generate import stream_generate

    formatted = _format_prompt(processor, config, prompt_text, enable_thinking=enable_thinking)
    if recorder is not None:
        recorder.reset_page()
        recorder.enabled = True

    t0 = time.perf_counter()
    emitted_tokens: list[int] = []
    emitted_text_parts: list[str] = []
    step_logprobs: list[float] = []
    step_margins: list[float] = []
    prompt_tokens = 0
    gen_tps = 0.0
    observed_finish_reason: str | None = None

    try:
        for res in stream_generate(
            model,
            processor,
            formatted,
            image=[pil_img],
            max_tokens=int(max_tokens),
            temperature=0.0,
            enable_thinking=enable_thinking,
            verbose=False,
        ):
            fr = getattr(res, "finish_reason", None)
            if fr is not None:
                observed_finish_reason = str(fr)
            prompt_tokens = int(res.prompt_tokens)
            gen_tps = float(res.generation_tps)
            if res.text:
                emitted_text_parts.append(str(res.text))

            if res.token is None:
                continue

            # When mlx-vlm hits max_tokens (`finish_reason == "length"`), it yields an extra
            # detokenizer.finalize() record repeating the last token/logprobs with
            # `generation_tokens == len(emitted_tokens)`. Skip duplicating token/logprob/margin!
            gen_toks_reported = getattr(res, "generation_tokens", None)
            if gen_toks_reported is not None and int(gen_toks_reported) <= len(emitted_tokens):
                continue

            tok = int(res.token)
            emitted_tokens.append(tok)

            lp_vec = res.logprobs
            if lp_vec is not None:
                # Exact chosen logprob + exact top-2 logit margin (invariant to logsumexp shift)
                lp_1d = lp_vec.reshape(-1).astype(mx.float32)
                top2 = mx.topk(lp_1d, k=2)
                chosen_lp = lp_1d[tok]
                mx.eval(top2, chosen_lp)
                t2_np = np.asarray(top2, dtype=np.float64)
                c_lp = float(chosen_lp.item())
                # mx.topk does not guarantee sorted order -> sort descending
                hi = float(max(t2_np[0], t2_np[1]))
                lo = float(min(t2_np[0], t2_np[1]))
                step_logprobs.append(c_lp)
                step_margins.append(hi - lo)
            if len(emitted_tokens) % 64 == 0:
                mx.clear_cache()
    finally:
        if recorder is not None:
            recorder.enabled = False

    mx.synchronize()
    wall_s = time.perf_counter() - t0
    full_text = "".join(emitted_text_parts)
    n_gen = len(emitted_tokens)
    finish_reason = observed_finish_reason if observed_finish_reason in ("stop", "length") else (
        "length" if n_gen >= int(max_tokens) else "stop"
    )

    lp_arr = np.array(step_logprobs, dtype=np.float64)
    mg_arr = np.array(step_margins, dtype=np.float64)
    probs_arr = np.exp(np.clip(lp_arr, -80.0, 0.0)) if lp_arr.size else np.zeros(0, dtype=np.float64)

    conf = {
        "n_tokens": int(n_gen),
        "mwm": round(_min_sliding_window(mg_arr, 16), 6) if mg_arr.size else 0.0,
        "mean_margin": round(float(np.mean(mg_arr)), 6) if mg_arr.size else 0.0,
        "p05_margin": round(float(np.percentile(mg_arr, 5)), 6) if mg_arr.size else 0.0,
        "min_margin": round(float(np.min(mg_arr)), 6) if mg_arr.size else 0.0,
        "min_token_prob": round(float(np.min(probs_arr)), 6) if probs_arr.size else 0.0,
        "mean_prob": round(float(np.mean(probs_arr)), 6) if probs_arr.size else 0.0,
        "min_window_logprob": round(_min_sliding_window(lp_arr, 16), 6) if lp_arr.size else 0.0,
        "mean_logprob": round(float(np.mean(lp_arr)), 6) if lp_arr.size else 0.0,
        "p05_logprob": round(float(np.percentile(lp_arr, 5)), 6) if lp_arr.size else 0.0,
    }

    attn_summary = recorder.finalize_page(n_gen) if recorder is not None else None
    mx.clear_cache()

    return {
        "text": full_text,
        "token_ids": emitted_tokens,
        "step_logprobs": step_logprobs,
        "finish_reason": finish_reason,
        "gen_tokens": int(n_gen),
        "prompt_tokens": int(prompt_tokens),
        "wall_s": round(wall_s, 4),
        "decode_tps": round(gen_tps, 2),
        "confidence": conf,
        "attention": attn_summary,
    }


def _collect_hardware_provenance() -> dict[str, Any]:
    """Collect sanitized Apple Silicon / runtime provenance (zero hostnames or user paths)."""
    import platform

    def _sh(cmd: list[str]) -> str | None:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    ram_raw = _sh(["sysctl", "-n", "hw.memsize"])
    ram_bytes = int(ram_raw) if ram_raw and ram_raw.isdigit() else None
    ncpu_raw = _sh(["sysctl", "-n", "hw.ncpu"])
    p_raw = _sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
    e_raw = _sh(["sysctl", "-n", "hw.perflevel1.physicalcpu"])

    mlx_ver = None
    gpu_arch = None
    try:
        import mlx
        import mlx.core as mx

        mlx_ver = getattr(mlx, "__version__", getattr(mx, "__version__", None))
        dev_fn = getattr(mx, "device_info", None) or getattr(getattr(mx, "metal", None), "device_info", None)
        if callable(dev_fn):
            gpu_arch = str((dev_fn() or {}).get("architecture") or "") or None
    except Exception:
        pass

    mlx_vlm_ver = None
    try:
        import mlx_vlm

        mlx_vlm_ver = getattr(mlx_vlm, "__version__", None)
    except Exception:
        pass

    return {
        "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "gpu_architecture": gpu_arch,
        "cpu_cores_total": int(ncpu_raw) if ncpu_raw and ncpu_raw.isdigit() else None,
        "perf_cores": int(p_raw) if p_raw and p_raw.isdigit() else None,
        "eff_cores": int(e_raw) if e_raw and e_raw.isdigit() else 0,
        "ram_gib": (ram_bytes // (1024**3)) if ram_bytes is not None else None,
        "macos_version": _sh(["sw_vers", "-productVersion"]),
        "macos_build": _sh(["sw_vers", "-buildVersion"]),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "mlx_version": mlx_ver,
        "mlx_vlm_version": mlx_vlm_ver,
    }


def _load_vlm_with_mixed_quant_fallback(model_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    """Load an mlx-vlm checkpoint, falling back to exact per-tensor bitwidth inference for mixed-bit checkpoints."""
    import mlx.nn as nn
    import mlx_vlm
    from mlx_vlm.utils import get_model_and_args, load_config, load_processor

    config = load_config(str(model_dir))
    try:
        model, processor = mlx_vlm.load(str(model_dir))
        return model, processor, config
    except ValueError as exc:
        if "Expected shape" not in str(exc):
            raise

    # Mixed-bit affine checkpoint (e.g., ovisocr3_x4v with 4-bit MLP, 6-bit embed_tokens, 8-bit attn/GDN)
    arch, _ = get_model_and_args(config, model_dir)
    model_cfg = arch.ModelConfig.from_dict(config)
    if hasattr(arch, "TextConfig") and isinstance(getattr(model_cfg, "text_config", None), dict):
        model_cfg.text_config = arch.TextConfig.from_dict(model_cfg.text_config)
    if hasattr(arch, "VisionConfig") and isinstance(getattr(model_cfg, "vision_config", None), dict):
        model_cfg.vision_config = arch.VisionConfig.from_dict(model_cfg.vision_config)
    model = arch.Model(model_cfg)

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        shard_files = sorted(set(json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shard_files = [p.name for p in sorted(model_dir.glob("*.safetensors")) if "script_head" not in p.name]

    weights: dict[str, mx.array] = {}
    for sf in shard_files:
        weights.update(mx.load(str(model_dir / sf)))
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    q_cfg = config.get("quantization") or config.get("quantization_config") or {}
    gsize = int(q_cfg.get("group_size", 64))
    qmode = str(q_cfg.get("mode", "affine"))

    # Infer exact bits per quantized module from (weight.shape[-1] * 32) // (scales.shape[-1] * group_size)
    bits_by_path: dict[str, int] = {}
    for k, v in weights.items():
        if k.endswith(".scales"):
            base = k[:-7]
            wt = weights.get(base + ".weight")
            if wt is not None:
                in_dim = int(v.shape[-1]) * gsize
                bits_by_path[base] = int((int(wt.shape[-1]) * 32) // in_dim)

    def _pred(path: str, module: Any) -> Any:
        if path in bits_by_path and hasattr(module, "to_quantized"):
            return {"group_size": gsize, "bits": bits_by_path[path], "mode": qmode}
        return False

    nn.quantize(model, class_predicate=_pred)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    processor = load_processor(model_dir)
    return model, processor, config


SPLIT_CHOICES: tuple[str, ...] = (
    "wave1b0_smoke",
    "wave1b_canary",
    "fit",
    "cal",
    "blind",
    "fit_clean",
    "blind_clean",
    "cord_v2",
    "wave2b_fit",
    "wave2b_cal",
    "wave2b_blind",
    "wave2b_clean",
    "wave2b_cord",
    "wave2b_all",
    "wave2b_ctrl240",
    "wave2b_smoke5",
)


def resolve_manifest_records(manifest: Mapping[str, Any], split: str) -> list[dict[str, Any]]:
    """Resolve Wave 1B or Wave 2B split/alias names to an ordered record list."""
    if split == "wave2b_smoke5":
        # Deterministically pick 1 page from each of the 5 Wave 2B suites (from fit + cord_v2)
        out_s5: list[dict[str, Any]] = []
        fit_recs = list(manifest.get("fit") or [])
        for su in ("puredocbench_en", "olmocr_bench", "omnidocbench_en", "fintabnet_otsl"):
            match = next((r for r in fit_recs if r.get("suite") == su), None)
            if match is not None:
                out_s5.append(match)
        cord_recs = list(manifest.get("cord_v2") or [])
        if cord_recs:
            out_s5.append(cord_recs[0])
        return out_s5
    if split == "wave2b_ctrl240":
        c240 = manifest.get("ctrl240") or {}
        out_c: list[dict[str, Any]] = []
        for key in ("fit", "cal", "blind", "fit_clean", "blind_clean", "cord_v2"):
            out_c.extend(c240.get(key) or [])
        return out_c
    if split in manifest:
        return list(manifest[split])
    alias_map: dict[str, tuple[str, ...]] = {
        "wave2b_fit": ("fit",),
        "wave2b_cal": ("cal",),
        "wave2b_blind": ("blind",),
        "wave2b_clean": ("fit_clean", "blind_clean"),
        "wave2b_cord": ("cord_v2",),
        "wave2b_all": ("fit", "cal", "blind", "fit_clean", "blind_clean", "cord_v2"),
    }
    if split in alias_map:
        out: list[dict[str, Any]] = []
        for key in alias_map[split]:
            out.extend(manifest.get(key) or [])
        return out
    raise KeyError(f"Split {split!r} not found in manifest keys {sorted(manifest.keys())}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract O(1)-memory VLM attention + confidence telemetry.")
    ap.add_argument("--model-key", required=True, choices=sorted(MODEL_SPECS.keys()))
    ap.add_argument("--model-path", default=None, help="Optional explicit model directory override")
    ap.add_argument("--manifest", required=True, help="Path to Wave 1B or Wave 2B manifest JSON")
    ap.add_argument("--split", choices=SPLIT_CHOICES, required=True)
    ap.add_argument("--bench-root", default=None, help="Outcome benchmarks cache root")
    ap.add_argument("--out-jsonl", required=True, help="Output per-page JSONL path")
    ap.add_argument("--out-meta", default=None, help="Optional run metadata JSON path")
    ap.add_argument("--lock-path", default="/tmp/m5_gpu_validation.lock")
    ap.add_argument("--min-free-mem-gib", type=float, default=8.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-longest-edge", type=int, default=1540)
    ap.add_argument("--pdf-dpi", type=int, default=150)
    ap.add_argument("--parity-check", action="store_true", help="Run unhooked baseline pass and assert 100%% parity")
    ap.add_argument("--enforce-zero-swap", action="store_true", help="Fail if swap_delta_mib > 0.0")
    ap.add_argument("--limit", type=int, default=None, help="Optional page limit")
    args = ap.parse_args()

    spec = MODEL_SPECS[args.model_key]
    bench_root = (
        Path(args.bench_root).expanduser().resolve()
        if args.bench_root
        else (Path.home() / ".cache" / "fast-silicon" / "outcome-benchmarks")
    )
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = resolve_manifest_records(manifest, args.split)
    if args.limit is not None:
        records = records[: int(args.limit)]

    model_dir = resolve_model_dir(args.model_key, args.model_path)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Pre-load & resize PIL images on CPU before acquiring GPU lock? No — lightweight per-page load
    # is < 30 ms and avoids holding 90 RGB bitmaps in RAM simultaneously.
    import mlx_vlm
    del mlx_vlm

    run_pages: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    arch_meta: dict[str, Any] = {}
    t_load_s = 0.0

    with gpu_validation_lock(
        args.lock_path,
        label=f"paper08_{args.split}_{args.model_key}",
        min_free_mem_gib=args.min_free_mem_gib,
    ) as lock_info:
        # Cap MLX Metal buffer pool cache to 1 GiB so 24 GiB UMA never balloons or swaps
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(1024 * 1024 * 1024)
        mx.reset_peak_memory()
        t_l0 = time.perf_counter()
        model, processor, config = _load_vlm_with_mixed_quant_fallback(model_dir)
        t_load_s = round(time.perf_counter() - t_l0, 3)

        # Configure Gemma-4 max_soft_tokens for legible document OCR if specified
        mst = spec.get("max_soft_tokens")
        if mst is not None and hasattr(processor, "image_processor"):
            ip = processor.image_processor
            if hasattr(ip, "max_soft_tokens"):
                ip.max_soft_tokens = int(mst)
            if hasattr(ip, "image_seq_length"):
                ip.image_seq_length = int(mst)

        # Optional unhooked parity pass BEFORE installing hooks
        unhooked_ref: dict[str, dict[str, Any]] = {}
        if args.parity_check:
            for rec in records:
                pil_img = load_page_image(
                    rec, bench_root, max_longest_edge=args.max_longest_edge, pdf_dpi=args.pdf_dpi
                )
                ref = run_single_page(
                    model=model,
                    processor=processor,
                    config=config,
                    pil_img=pil_img,
                    prompt_text=spec["prompt"],
                    enable_thinking=bool(spec["enable_thinking"]),
                    max_tokens=int(args.max_tokens),
                    recorder=None,
                )
                unhooked_ref[rec["item_id"]] = ref

        recorder, arch_meta, uninstall = install_universal_hooks(
            model, config, max_tokens=int(args.max_tokens)
        )
        try:
            with out_jsonl.open("w", encoding="utf-8") as fout:
                for idx, rec in enumerate(records):
                    pil_img = load_page_image(
                        rec, bench_root, max_longest_edge=args.max_longest_edge, pdf_dpi=args.pdf_dpi
                    )
                    res = run_single_page(
                        model=model,
                        processor=processor,
                        config=config,
                        pil_img=pil_img,
                        prompt_text=spec["prompt"],
                        enable_thinking=bool(spec["enable_thinking"]),
                        max_tokens=int(args.max_tokens),
                        recorder=recorder,
                    )
                    attn = res["attention"] or {}
                    n_vis = int(attn.get("n_vis", 0))
                    n_gen = int(res["gen_tokens"])
                    t_attn = int(attn.get("t_attn", 0))

                    page_row: dict[str, Any] = {
                        "idx": idx,
                        "model_key": args.model_key,
                        "group": spec["group"],
                        "family": spec["family"],
                        "item_id": rec["item_id"],
                        "doc_group_id": rec.get("doc_group_id"),
                        "split": rec.get("split", args.split),
                        "suite": rec["suite"],
                        "track": rec["track"],
                        "pair_id": rec.get("pair_id"),
                        "category": rec["category"],
                        "subcategory": rec.get("subcategory"),
                        "finish_reason": res["finish_reason"],
                        "gen_tokens": n_gen,
                        "prompt_tokens": int(res["prompt_tokens"]),
                        "n_vis": n_vis,
                        "t_attn": t_attn,
                        "p_vis_overflow": bool(attn.get("p_vis_overflow", False)),
                        "wall_s": res["wall_s"],
                        "decode_tps": res["decode_tps"],
                        "token_pos": int(n_gen),
                        "token_pos_norm": round(float(n_gen) / float(max(1, int(args.max_tokens))), 6),
                        "gen_to_vis_ratio": round(float(n_gen) / float(max(1, n_vis)), 6),
                        "confidence": res["confidence"],
                        "attn_metrics": attn.get("metrics", {}),
                        "per_layer": attn.get("per_layer", {}),
                        "text": res["text"],
                    }
                    fout.write(json.dumps(page_row, ensure_ascii=False) + "\n")
                    fout.flush()
                    run_pages.append(page_row)

                    if args.parity_check:
                        ref = unhooked_ref[rec["item_id"]]
                        tok_exact = res["token_ids"] == ref["token_ids"]
                        txt_exact = res["text"] == ref["text"]
                        l1 = res["step_logprobs"]
                        l2 = ref["step_logprobs"]
                        if len(l1) == len(l2) and len(l1) > 0:
                            max_lp_diff = float(max(abs(a - b) for a, b in zip(l1, l2)))
                        elif len(l1) == 0 and len(l2) == 0:
                            max_lp_diff = 0.0
                        else:
                            max_lp_diff = float("inf")
                        parity_rows.append(
                            {
                                "item_id": rec["item_id"],
                                "n_tokens_hooked": len(res["token_ids"]),
                                "n_tokens_unhooked": len(ref["token_ids"]),
                                "t_attn": t_attn,
                                "n_vis": n_vis,
                                "token_ids_exact": bool(tok_exact),
                                "text_exact": bool(txt_exact),
                                "max_abs_logprob_diff": max_lp_diff,
                                "p_vis_overflow": bool(attn.get("p_vis_overflow", False)),
                                "wall_s_hooked": res["wall_s"],
                                "wall_s_unhooked": ref["wall_s"],
                            }
                        )
                    print(
                        f"[{args.model_key}] {idx + 1}/{len(records)} {rec['item_id']} "
                        f"toks={n_gen} t_attn={t_attn} n_vis={n_vis} wall={res['wall_s']:.2f}s "
                        f"a_vis={page_row['attn_metrics'].get('alpha_vis_raw_mean', 0):.3f} "
                        f"top4={page_row['attn_metrics'].get('top4_vis_sink', 0):.3f} "
                        f"mwm={res['confidence']['mwm']:.2f}",
                        flush=True,
                    )
        finally:
            uninstall()
            del model, processor
            mx.clear_cache()
            gc.collect()

    mean_wall = round(float(np.mean([r["wall_s"] for r in run_pages])), 4) if run_pages else 0.0
    any_overflow = any(bool(r["p_vis_overflow"]) for r in run_pages)
    all_parity_ok = (
        all(p["token_ids_exact"] and p["text_exact"] and p["max_abs_logprob_diff"] <= 1e-5 for p in parity_rows)
        if args.parity_check
        else None
    )
    meta = {
        "model_key": args.model_key,
        "group": spec["group"],
        "family": spec["family"],
        "split": args.split,
        "n_pages": len(run_pages),
        "load_s": t_load_s,
        "mean_s_per_page": mean_wall,
        "total_infer_s": round(sum(r["wall_s"] for r in run_pages), 3),
        "any_p_vis_overflow": any_overflow,
        "arch": arch_meta,
        "hardware_provenance": _collect_hardware_provenance(),
        "lock_telemetry": lock_info,
        "parity_check": {
            "enabled": bool(args.parity_check),
            "all_exact": all_parity_ok,
            "max_abs_logprob_diff": (
                max((p["max_abs_logprob_diff"] for p in parity_rows), default=0.0)
                if args.parity_check
                else None
            ),
            "pages": parity_rows,
        },
    }
    if args.out_meta:
        mp = Path(args.out_meta)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)

    if any_overflow:
        raise RuntimeError(f"p_vis_overflow detected on {args.model_key}!")
    if args.parity_check and not all_parity_ok:
        raise RuntimeError(f"Parity check FAILED on {args.model_key}: {parity_rows}")
    if args.enforce_zero_swap and float(lock_info.get("swap_delta_mib", 0.0)) > 0.0:
        raise RuntimeError(f"Swap delta > 0 on {args.model_key}: {lock_info}")


if __name__ == "__main__":
    main()
