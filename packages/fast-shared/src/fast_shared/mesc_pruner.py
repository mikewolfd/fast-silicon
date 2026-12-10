"""Opt-in exact zero-sqrt MESC spherical-cap MaxSim NEON pruner (`fs-hrax`).

Standalone self-contained implementation of the Blind-Referee-accepted MESC
spherical-cap MaxSim pruner (Paper #7, `maxsim_cap_neon_v3.cpp`).

Strict scope guardrails (fail-closed):
  - Opt-in only: building :class:`MescPrunerIndex` explicitly allocates per-doc
    INT8 MESC spherical-cap centroids (+13% to +24% RAM on contextual passages).
  - Auto-gate (:func:`should_enable_mesc_pruner`) opens **only** when ALL hold:
      1. ``num_queries == 1`` (single-query interactive; never batched ``Q > 1``)
      2. ``n_threads == 1`` (single-threaded; never multi-threaded ``T > 1``)
      3. ``q_toks == 1`` (single-vector query; never multi-token ColBERT)
      4. ``mean_subvecs >= 4.0`` (multi-chunk passages)
      5. ``0.0 <= med_alpha_mesc_deg <= 16.0`` (tight contextual cap half-angle)
      6. ``corpus_bytes > l2_cache_bytes`` (exceeds L2 working set)
  - Whenever any condition fails, ``MescPrunerIndex.search(..., enable_pruning="auto")``
    bypasses directly to the matched exact unpruned C++ baseline with 100.00%
    bit-identical top-K results.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
from typing import Literal

import numpy as np

PrecisionMode = Literal["int8", "fp16"]
BuildPrecisionMode = Literal["int8", "fp16", "both"]

# Empirically calibrated L2 working-set threshold matching Paper #7 / fs-2s62
# (8192 x 1024B INT8 = 8 MiB: rejects L2-resident LB1 4.0 MiB, enables LB2_2K 12.2 MiB).
DEFAULT_L2_CACHE_BYTES: int = 8 * 1024 * 1024
DEFAULT_MAX_MED_ALPHA_DEG: float = 16.0
DEFAULT_MIN_MEAN_SUBVECS: float = 4.0

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[tuple[str, bool], ctypes.CDLL | None] = {}


@dataclass(frozen=True)
class MescGateDecision:
    """Explainable decision returned by :func:`evaluate_mesc_gate`."""

    enabled: bool
    reason: str
    num_queries: int
    n_threads: int
    q_toks: int
    mean_subvecs: float
    med_alpha_mesc_deg: float
    corpus_bytes: int
    l2_cache_bytes: int


@dataclass(frozen=True)
class MescSearchResult:
    """Exact top-K MaxSim search result from :class:`MescPrunerIndex`."""

    indices: np.ndarray
    scores: np.ndarray
    used_pruner: bool
    gate_decision: MescGateDecision
    pruned_docs: int
    scored_subvecs: int
    isa: str


def default_mesc_cpp_source() -> Path:
    """Return the path to the bundled standalone C++17 MESC kernel source."""
    return Path(__file__).resolve().parents[2] / "native" / "maxsim_cap_neon.cpp"


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("FAST_SHARED_MESC_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "fast-shared" / "mesc_pruner").resolve()


def _detect_cxx_compiler() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for candidate in ("clang++", "g++", "c++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _bind_mesc_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    p = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    ci64 = ctypes.c_int64

    lib.mesc_kernel_isa.argtypes = []
    lib.mesc_kernel_isa.restype = ctypes.c_char_p

    lib.mesc_should_use_cap_pruning.argtypes = [ci, ci, ci, cf, cf, ci64, ci64]
    lib.mesc_should_use_cap_pruning.restype = ci

    lib.mesc_baseline_int8_doc_topk.argtypes = [
        p, p, p, p, p, ci, ci, ci, ci, ci, p, p,
    ]
    lib.mesc_baseline_int8_doc_topk.restype = None

    lib.mesc_baseline_fp16_doc_topk.argtypes = [
        p, p, p, ci, ci, ci, ci, ci, p, p,
    ]
    lib.mesc_baseline_fp16_doc_topk.restype = None

    lib.mesc_pruned_i8cap_int8_doc_topk.argtypes = [
        p, p, p, p, p, p, p, p, p, p, p, p, cf, ci, ci, ci, ci, ci, ci, p, p, p,
    ]
    lib.mesc_pruned_i8cap_int8_doc_topk.restype = None

    lib.mesc_pruned_i8cap_fp16_doc_topk.argtypes = [
        p, p, p, p, p, p, p, p, p, p, p, p, cf, ci, ci, ci, ci, ci, ci, p, p, p,
    ]
    lib.mesc_pruned_i8cap_fp16_doc_topk.restype = None
    return lib


def get_mesc_pruner_lib(
    *,
    force_portable: bool = False,
    force_rebuild: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[str, ctypes.CDLL | None]:
    """Compile (if needed) and load the standalone MESC pruner shared library.

    Returns ``(isa_name, cdll)`` where ``isa_name`` is ``"neon"``,
    ``"portable_cpp"``, or ``"numpy"`` if no C++17 compiler is available.
    """
    src_path = default_mesc_cpp_source()
    resolved_cache = (
        Path(cache_dir).expanduser().resolve() if cache_dir is not None else _default_cache_dir()
    )
    cache_key = (str(resolved_cache), bool(force_portable))

    with _LIB_LOCK:
        if not force_rebuild and cache_key in _LIB_CACHE:
            cached = _LIB_CACHE[cache_key]
            if cached is None:
                return "numpy", None
            isa = cached.mesc_kernel_isa().decode("ascii")
            return isa, cached

        if not src_path.is_file():
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        cxx = _detect_cxx_compiler()
        if cxx is None:
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        src_bytes = src_path.read_bytes()
        sys_name = platform.system().lower()
        machine = platform.machine().lower()
        mode_tag = "portable" if force_portable else "native"
        digest = hashlib.sha256(
            src_bytes + f"|{cxx}|{sys_name}|{machine}|{mode_tag}".encode("utf-8")
        ).hexdigest()[:16]
        ext = ".dylib" if sys_name == "darwin" else ".so"
        resolved_cache.mkdir(parents=True, exist_ok=True)
        out_lib = resolved_cache / f"libmaxsim_cap_{mode_tag}_{digest}{ext}"

        if force_rebuild or not out_lib.is_file():
            cmd = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC"]
            if force_portable:
                cmd.append("-DMESC_FORCE_PORTABLE=1")
            elif machine in ("arm64", "aarch64"):
                if sys_name == "darwin":
                    cmd.append("-mcpu=native")
                else:
                    cmd.append("-march=armv8.2-a+dotprod+fp16")
            if sys_name != "darwin" or force_portable:
                cmd.append("-pthread")
            tmp_lib = resolved_cache / f".tmp_{os.getpid()}_{threading.get_ident()}_{out_lib.name}"
            cmd.extend([str(src_path), "-o", str(tmp_lib)])
            try:
                subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                os.replace(tmp_lib, out_lib)
            except (subprocess.CalledProcessError, OSError):
                if tmp_lib.exists():
                    try:
                        tmp_lib.unlink()
                    except OSError:
                        pass
                # Retry without arch-specific flags on non-Apple ARM64 toolchains
                if not force_portable and machine in ("arm64", "aarch64") and sys_name != "darwin":
                    fallback_cmd = [
                        cxx, "-O3", "-std=c++17", "-shared", "-fPIC",
                        "-DMESC_FORCE_PORTABLE=1", "-pthread",
                        str(src_path), "-o", str(tmp_lib),
                    ]
                    try:
                        subprocess.run(
                            fallback_cmd,
                            check=True,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                        os.replace(tmp_lib, out_lib)
                    except (subprocess.CalledProcessError, OSError):
                        if tmp_lib.exists():
                            try:
                                tmp_lib.unlink()
                            except OSError:
                                pass
                        _LIB_CACHE[cache_key] = None
                        return "numpy", None
                else:
                    _LIB_CACHE[cache_key] = None
                    return "numpy", None

        try:
            lib = _bind_mesc_lib(ctypes.CDLL(str(out_lib)))
        except OSError:
            _LIB_CACHE[cache_key] = None
            return "numpy", None

        _LIB_CACHE[cache_key] = lib
        isa = lib.mesc_kernel_isa().decode("ascii")
        return isa, lib


def evaluate_mesc_gate(
    *,
    num_queries: int,
    n_threads: int,
    q_toks: int,
    mean_subvecs: float,
    med_alpha_mesc_deg: float,
    corpus_bytes: int,
    l2_cache_bytes: int = DEFAULT_L2_CACHE_BYTES,
    max_med_alpha_deg: float = DEFAULT_MAX_MED_ALPHA_DEG,
    min_mean_subvecs: float = DEFAULT_MIN_MEAN_SUBVECS,
) -> MescGateDecision:
    """Evaluate the fail-closed MESC pruner eligibility gate with an explicit reason."""
    q_i = int(num_queries)
    t_i = int(n_threads)
    qt_i = int(q_toks)
    ms_f = float(mean_subvecs)
    ma_f = float(med_alpha_mesc_deg)
    cb_i = int(corpus_bytes)
    l2_i = int(l2_cache_bytes)

    def _reject(reason: str) -> MescGateDecision:
        return MescGateDecision(
            enabled=False,
            reason=reason,
            num_queries=q_i,
            n_threads=t_i,
            q_toks=qt_i,
            mean_subvecs=ms_f,
            med_alpha_mesc_deg=ma_f,
            corpus_bytes=cb_i,
            l2_cache_bytes=l2_i,
        )

    if q_i != 1:
        return _reject(f"requires Q==1 (got num_queries={q_i})")
    if t_i != 1:
        return _reject(f"requires T==1 (got n_threads={t_i})")
    if qt_i != 1:
        return _reject(f"requires Q_toks==1 (got q_toks={qt_i})")
    if not math.isfinite(ms_f) or ms_f < float(min_mean_subvecs):
        return _reject(
            f"requires mean_subvecs>={min_mean_subvecs:.1f} (got {ms_f:.3f})"
        )
    if not math.isfinite(ma_f) or ma_f < 0.0 or ma_f > float(max_med_alpha_deg):
        return _reject(
            f"requires 0<=median(alpha_mesc)<={max_med_alpha_deg:.1f} deg (got {ma_f:.3f})"
        )
    if l2_i < 0 or cb_i <= l2_i:
        return _reject(
            f"requires corpus_bytes>l2_cache_bytes (got {cb_i} <= {l2_i})"
        )
    return MescGateDecision(
        enabled=True,
        reason="ok",
        num_queries=q_i,
        n_threads=t_i,
        q_toks=qt_i,
        mean_subvecs=ms_f,
        med_alpha_mesc_deg=ma_f,
        corpus_bytes=cb_i,
        l2_cache_bytes=l2_i,
    )


def should_enable_mesc_pruner(
    *,
    num_queries: int,
    n_threads: int,
    q_toks: int,
    mean_subvecs: float,
    med_alpha_mesc_deg: float,
    corpus_bytes: int,
    l2_cache_bytes: int = DEFAULT_L2_CACHE_BYTES,
    max_med_alpha_deg: float = DEFAULT_MAX_MED_ALPHA_DEG,
    min_mean_subvecs: float = DEFAULT_MIN_MEAN_SUBVECS,
) -> bool:
    """Fail-closed gate returning ``True`` iff MESC spherical-cap pruning should run.

    Enforces ``Q == 1``, ``T == 1``, ``Q_toks == 1``, ``mean_subvecs >= 4.0``,
    ``0 <= median(alpha_mesc_deg) <= 16.0``, and ``corpus_bytes > l2_cache_bytes``.
    """
    return evaluate_mesc_gate(
        num_queries=num_queries,
        n_threads=n_threads,
        q_toks=q_toks,
        mean_subvecs=mean_subvecs,
        med_alpha_mesc_deg=med_alpha_mesc_deg,
        corpus_bytes=corpus_bytes,
        l2_cache_bytes=l2_cache_bytes,
        max_med_alpha_deg=max_med_alpha_deg,
        min_mean_subvecs=min_mean_subvecs,
    ).enabled


# ---------------------------------------------------------------------------
# Self-Contained Symmetric INT8 & Spherical-Cap MESC Geometry
# ---------------------------------------------------------------------------


def _l2_normalize_f64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    row_finite = np.all(np.isfinite(arr), axis=-1, keepdims=True)
    safe_arr = np.where(row_finite, arr, 0.0)
    norms = np.linalg.norm(safe_arr, axis=-1, keepdims=True)
    valid = row_finite & np.isfinite(norms) & (norms > 1e-12)
    return np.where(valid, safe_arr / np.where(valid, norms, 1.0), 0.0)


def _quantize_int8_symmetric(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact symmetric INT8 + per-row FP16 scale quantization matching retrieval_index."""
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D embedding array, got shape {arr.shape}")
    if arr.shape[1] <= 0:
        raise ValueError(f"Embedding dim must be > 0, got shape {arr.shape}")
    if arr.dtype == np.int8:
        q = np.ascontiguousarray(arr, dtype=np.int8)
        scales = np.full((q.shape[0],), np.float16(1.0 / 127.0), dtype=np.float16)
        return q, scales
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.shape[0] == 0:
        return np.empty(f32.shape, dtype=np.int8), np.empty((0,), dtype=np.float16)
    row_finite = np.all(np.isfinite(f32), axis=-1, keepdims=True)
    safe_f32 = np.where(row_finite, f32, np.float32(0.0))
    norms = np.linalg.norm(safe_f32, axis=-1, keepdims=True)
    valid = row_finite & np.isfinite(norms) & (norms > np.float32(1e-12))
    normed = np.where(valid, safe_f32 / np.where(valid, norms, np.float32(1.0)), np.float32(0.0))
    absmax = np.max(np.abs(normed), axis=-1)
    raw_scale = np.where(
        np.isfinite(absmax) & (absmax > np.float32(1e-12)),
        absmax / np.float32(127.0),
        np.float32(1.0 / 127.0),
    )
    scales_f16 = np.ascontiguousarray(raw_scale.astype(np.float16), dtype=np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    eff_scale = np.where(
        np.isfinite(scales_f32) & (scales_f32 > np.float32(1e-12)),
        scales_f32,
        np.float32(1.0 / 127.0),
    )
    q_i8 = np.clip(np.rint(normed / eff_scale[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q_i8, dtype=np.int8), scales_f16


def _dequantize_int8_symmetric(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.float32)
    s = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    return c * s


def _fp16_ceil(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    f16 = arr.astype(np.float16)
    need_up = f16.astype(np.float64) < arr
    return np.where(need_up, np.nextafter(f16, np.float16(np.inf)), f16).astype(np.float16)


def compute_mesc_unit_center(
    points: np.ndarray,
    *,
    max_iters: int = 100,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Compute the Minimum Enclosing Spherical Cap (MESC) unit center via Away-Step Frank-Wolfe.

    Solves ``min_{w in Delta_m} ||sum_j w_j x_j||_2`` (Sion's minimax dual of
    ``max_{||c||<=1} min_j <c, x_j>``). Returns ``(unit_center_f64, min_cosine)``.
    """
    X = np.asarray(points, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D point array with dim > 0, got shape {X.shape}")
    m = X.shape[0]
    if m == 1:
        norm0 = float(np.linalg.norm(X[0]))
        c = X[0] / norm0 if norm0 > 1e-15 else np.zeros_like(X[0])
        return c, max(-1.0, min(1.0, float(np.dot(c, X[0]))))

    w = np.full(m, 1.0 / m, dtype=np.float64)
    z = w @ X
    for _ in range(max_iters):
        g = X @ z
        j_fw = int(np.argmin(g))
        d_fw = X[j_fw] - z
        zz = float(np.dot(z, z))
        gap_fw = zz - float(g[j_fw])
        active = w > 1e-15
        if np.any(active):
            g_act = np.where(active, g, -np.inf)
            j_aw = int(np.argmax(g_act))
            d_aw = z - X[j_aw]
            gap_aw = float(g[j_aw]) - zz
        else:
            j_aw, d_aw, gap_aw = -1, np.zeros_like(z), -1.0
        if gap_fw <= tol:
            break
        if gap_fw >= gap_aw or j_aw < 0:
            d, step_max, is_fw = d_fw, 1.0, True
        else:
            d, step_max, is_fw = d_aw, float(w[j_aw] / max(1.0 - w[j_aw], 1e-15)), False
        denom = float(np.dot(d, d))
        if denom <= 1e-24:
            break
        eta = min(step_max, max(0.0, -float(np.dot(z, d)) / denom))
        if eta <= 0.0:
            break
        if is_fw:
            w *= 1.0 - eta
            w[j_fw] += eta
        else:
            w *= 1.0 + eta
            w[j_aw] = max(0.0, w[j_aw] - eta)
            sw = float(w.sum())
            if sw > 0.0:
                w /= sw
        z = w @ X

    zn = float(np.linalg.norm(z))
    if zn <= 1e-12:
        mv = X.mean(axis=0)
        mn = float(np.linalg.norm(mv))
        if mn > 1e-12:
            c = mv / mn
        else:
            row_norms = np.linalg.norm(X, axis=1)
            nz = np.flatnonzero(row_norms > 1e-12)
            c = X[int(nz[0])] if nz.size > 0 else X[0]
    else:
        c = z / zn
    cn = float(np.linalg.norm(c))
    if cn > 1e-15:
        c = c / cn
    return c, max(-1.0, min(1.0, float(np.min(X @ c))))


def _spherical_kmeans_doc(X: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    m = X.shape[0]
    if m <= k:
        return np.arange(m, dtype=np.int32)
    mv = X.mean(axis=0)
    mn = float(np.linalg.norm(mv))
    if mn > 1e-12:
        mu = mv / mn
    else:
        row_norms = np.linalg.norm(X, axis=1)
        nz = np.flatnonzero(row_norms > 1e-12)
        mu = X[int(nz[0])] if nz.size > 0 else X[0]
    chosen = [int(np.argmin(X @ mu))]
    min_sim = X @ X[chosen[0]]
    for _ in range(1, k):
        nxt = int(np.argmin(min_sim))
        chosen.append(nxt)
        min_sim = np.maximum(min_sim, X @ X[nxt])
    C = X[chosen].copy()
    labels = np.zeros(m, dtype=np.int32)
    for _ in range(iters):
        new_labels = np.argmax(X @ C.T, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                v = X[mask].mean(axis=0)
                vn = float(np.linalg.norm(v))
                if vn > 1e-12:
                    C[ci] = v / vn
    return labels


def _chord_radius_to_cos_sin2(r_hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rf = np.asarray(r_hi, dtype=np.float64)
    ca = np.clip(1.0 - 0.5 * rf * rf, -1.0, 1.0).astype(np.float32)
    sa2 = np.maximum(0.0, rf * rf * (1.0 - 0.25 * rf * rf)).astype(np.float32)
    return np.ascontiguousarray(ca), np.ascontiguousarray(sa2)


def _numpy_exact_doc_topk(
    q_mat: np.ndarray,
    d_mat: np.ndarray,
    doc_offsets: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact MaxSim reference fallback (matches C++ tie-breaking)."""
    n_q = int(q_mat.shape[0])
    n_docs = max(0, int(doc_offsets.shape[0]) - 1)
    out_idx = np.full((n_q, top_k), -1, dtype=np.int32)
    out_sc = np.full((n_q, top_k), -1e30, dtype=np.float32)
    if n_q == 0 or top_k <= 0 or n_docs == 0:
        return out_idx, out_sc

    eff_k = min(top_k, n_docs)
    # Score all sub-vectors then max-reduce per document
    sims = q_mat.astype(np.float32) @ d_mat.astype(np.float32).T
    for qi in range(n_q):
        row = sims[qi]
        items: list[tuple[float, int]] = []
        for doc in range(n_docs):
            w0 = int(doc_offsets[doc])
            w1 = int(doc_offsets[doc + 1])
            if w0 >= w1:
                continue
            sub = row[w0:w1]
            fin = sub[np.isfinite(sub)]
            if fin.size == 0:
                continue
            sc = float(np.max(fin))
            items.append((sc, doc))
        items.sort(key=lambda x: (-x[0], x[1]))
        take = min(eff_k, len(items))
        for i in range(take):
            out_sc[qi, i] = np.float32(items[i][0])
            out_idx[qi, i] = np.int32(items[i][1])
    return out_idx, out_sc


def prepare_mesc_queries(queries: np.ndarray) -> dict[str, np.ndarray]:
    """Prepare L2-normalized FP32 + symmetric INT8 query buffers for MESC search."""
    arr = np.asarray(queries, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D query array, got shape {arr.shape}")
    if arr.shape[1] <= 0:
        raise ValueError(f"Query dim must be > 0, got shape {arr.shape}")
    if arr.shape[0] == 0:
        dim = int(arr.shape[1])
        return {
            "q_f32": np.empty((0, dim), dtype=np.float32),
            "q_i8": np.empty((0, dim), dtype=np.int8),
            "q_sc_f16": np.empty((0,), dtype=np.float16),
            "q_sc_f32": np.empty((0,), dtype=np.float32),
            "q_i8_norm": np.empty((0,), dtype=np.float32),
            "q_f32_norm": np.empty((0,), dtype=np.float32),
            "q_sc_unit": np.empty((0,), dtype=np.float32),
            "q_quant_err": np.empty((0,), dtype=np.float32),
        }

    qf = np.ascontiguousarray(_l2_normalize_f64(arr).astype(np.float32))
    q_i8, q_sc_f16 = _quantize_int8_symmetric(qf)
    q_sc_f32 = np.ascontiguousarray(q_sc_f16.astype(np.float32))
    q_deq = _dequantize_int8_symmetric(q_i8, q_sc_f16).astype(np.float64)
    q_i8_norm = np.linalg.norm(q_deq, axis=1)
    q_i8_unit = np.where(
        q_i8_norm[:, None] > 1e-12,
        q_deq / np.maximum(q_i8_norm[:, None], 1e-12),
        0.0,
    )
    q_f32_norm = np.linalg.norm(qf.astype(np.float64), axis=1)
    q_f32_unit = np.where(
        q_f32_norm[:, None] > 1e-12,
        qf.astype(np.float64) / np.maximum(q_f32_norm[:, None], 1e-12),
        0.0,
    )
    return {
        "q_f32": qf,
        "q_i8": np.ascontiguousarray(q_i8, dtype=np.int8),
        "q_sc_f16": np.ascontiguousarray(q_sc_f16, dtype=np.float16),
        "q_sc_f32": q_sc_f32,
        "q_i8_norm": np.ascontiguousarray(q_i8_norm.astype(np.float32)),
        "q_f32_norm": np.ascontiguousarray(q_f32_norm.astype(np.float32)),
        "q_sc_unit": np.ascontiguousarray(
            np.where(
                q_i8_norm > 1e-12,
                q_sc_f16.astype(np.float64) / np.where(q_i8_norm > 1e-12, q_i8_norm, 1.0),
                0.0,
            ).astype(np.float32)
        ),
        "q_quant_err": np.ascontiguousarray(
            np.linalg.norm(q_f32_unit - q_i8_unit, axis=1).astype(np.float32)
        ),
    }


class MescPrunerIndex:
    """Opt-in exact zero-sqrt MESC spherical-cap MaxSim index for multi-vector passages."""

    def __init__(
        self,
        *,
        num_docs: int,
        num_caps: int,
        num_subvecs: int,
        dim: int,
        mean_subvecs: float,
        med_alpha_mesc_deg: float,
        doc_offsets: np.ndarray,
        doc_cap_offsets: np.ndarray,
        cap_sub_offsets: np.ndarray,
        cap_i8: np.ndarray,
        cap_sc_unit: np.ndarray,
        d_i8: np.ndarray | None,
        d_sc_f32: np.ndarray | None,
        ell_max_i8: float,
        cap_cos_i8: np.ndarray | None,
        cap_sin2_i8: np.ndarray | None,
        d_f16: np.ndarray | None,
        ell_max_f16: float,
        cap_cos_f16: np.ndarray | None,
        cap_sin2_f16: np.ndarray | None,
        force_portable: bool = False,
    ) -> None:
        self.num_docs = int(num_docs)
        self.num_caps = int(num_caps)
        self.num_subvecs = int(num_subvecs)
        self.dim = int(dim)
        self.mean_subvecs = float(mean_subvecs)
        self.med_alpha_mesc_deg = float(med_alpha_mesc_deg)
        self.doc_offsets = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        self.doc_cap_offsets = np.ascontiguousarray(doc_cap_offsets, dtype=np.int32)
        self.cap_sub_offsets = np.ascontiguousarray(cap_sub_offsets, dtype=np.int32)
        self.cap_i8 = np.ascontiguousarray(cap_i8, dtype=np.int8)
        self.cap_sc_unit = np.ascontiguousarray(cap_sc_unit, dtype=np.float32)
        self.d_i8 = None if d_i8 is None else np.ascontiguousarray(d_i8, dtype=np.int8)
        self.d_sc_f32 = None if d_sc_f32 is None else np.ascontiguousarray(d_sc_f32, dtype=np.float32)
        self.ell_max_i8 = float(ell_max_i8)
        self.cap_cos_i8 = None if cap_cos_i8 is None else np.ascontiguousarray(cap_cos_i8, dtype=np.float32)
        self.cap_sin2_i8 = None if cap_sin2_i8 is None else np.ascontiguousarray(cap_sin2_i8, dtype=np.float32)
        self.d_f16 = None if d_f16 is None else np.ascontiguousarray(d_f16, dtype=np.float16)
        self.ell_max_f16 = float(ell_max_f16)
        self.cap_cos_f16 = None if cap_cos_f16 is None else np.ascontiguousarray(cap_cos_f16, dtype=np.float32)
        self.cap_sin2_f16 = None if cap_sin2_f16 is None else np.ascontiguousarray(cap_sin2_f16, dtype=np.float32)
        self.force_portable = bool(force_portable)

        # Cache compiled library handle, ISA string, corpus byte sizes, and ctypes pointers
        # once at index construction so Q=1 interactive search avoids per-query lock/filesystem overhead.
        self._isa, self._lib = get_mesc_pruner_lib(force_portable=self.force_portable)
        self._corpus_bytes_i8 = (
            int(self.d_i8.nbytes + self.d_sc_f32.nbytes)
            if (self.d_i8 is not None and self.d_sc_f32 is not None)
            else -1
        )
        self._corpus_bytes_f16 = int(self.d_f16.nbytes) if self.d_f16 is not None else -1
        self._doc_offsets_ptr = self.doc_offsets.ctypes.data
        self._doc_cap_offsets_ptr = self.doc_cap_offsets.ctypes.data
        self._cap_sub_offsets_ptr = self.cap_sub_offsets.ctypes.data
        self._cap_i8_ptr = self.cap_i8.ctypes.data
        self._cap_sc_unit_ptr = self.cap_sc_unit.ctypes.data
        self._d_i8_ptr = 0 if self.d_i8 is None else self.d_i8.ctypes.data
        self._d_sc_f32_ptr = 0 if self.d_sc_f32 is None else self.d_sc_f32.ctypes.data
        self._cap_cos_i8_ptr = 0 if self.cap_cos_i8 is None else self.cap_cos_i8.ctypes.data
        self._cap_sin2_i8_ptr = 0 if self.cap_sin2_i8 is None else self.cap_sin2_i8.ctypes.data
        self._d_f16_ptr = 0 if self.d_f16 is None else self.d_f16.view(np.uint16).ctypes.data
        self._cap_cos_f16_ptr = 0 if self.cap_cos_f16 is None else self.cap_cos_f16.ctypes.data
        self._cap_sin2_f16_ptr = 0 if self.cap_sin2_f16 is None else self.cap_sin2_f16.ctypes.data
        self._ell_max_i8_c = ctypes.c_float(self.ell_max_i8)
        self._ell_max_f16_c = ctypes.c_float(self.ell_max_f16)

    @classmethod
    def build(
        cls,
        sub_vecs: np.ndarray,
        doc_offsets: np.ndarray,
        *,
        precision: BuildPrecisionMode = "both",
        max_caps_per_doc: int = 1,
        alpha_split_deg: float = DEFAULT_MAX_MED_ALPHA_DEG,
        min_sub_for_split: int = 4,
        force_portable: bool = False,
    ) -> MescPrunerIndex:
        """Build an opt-in MESC spherical-cap index from document sub-vectors.

        Parameters
        ----------
        sub_vecs:
            Float embedding matrix ``[num_subvecs, D]`` ordered by document.
        doc_offsets:
            Monotonic int32/int64 CSR offsets ``[num_docs + 1]`` with
            ``doc_offsets[0] == 0`` and ``doc_offsets[-1] == num_subvecs``.
        precision:
            ``"int8"``, ``"fp16"``, or ``"both"`` (default).
        max_caps_per_doc:
            ``1`` (default 1-cap per doc) or ``2`` / ``4`` for adaptive K-cap splitting
            when a document's 1-cap half-angle exceeds ``alpha_split_deg``.
        """
        if precision not in ("int8", "fp16", "both"):
            raise ValueError(f"Unsupported precision={precision!r}; expected 'int8', 'fp16', or 'both'")
        arr = np.asarray(sub_vecs, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D sub_vecs, got shape {arr.shape}")
        if arr.shape[1] <= 0:
            raise ValueError(f"Embedding dim must be > 0, got shape {arr.shape}")
        offs = np.asarray(doc_offsets, dtype=np.int64)
        if offs.ndim != 1 or offs.size < 1:
            raise ValueError("doc_offsets must be a 1D array of length num_docs + 1")
        if int(offs[0]) != 0 or int(offs[-1]) != arr.shape[0] or bool(np.any(np.diff(offs) < 0)):
            raise ValueError("doc_offsets must be monotonic, start at 0, and end at len(sub_vecs)")

        n_docs = int(offs.size) - 1
        n_sub = int(arr.shape[0])
        dim = int(arr.shape[1])
        want_i8 = precision in ("int8", "both")
        want_f16 = precision in ("fp16", "both")

        D_unit = _l2_normalize_f64(arr)
        if want_i8:
            d_i8_raw, d_sc_f16_raw = _quantize_int8_symmetric(D_unit.astype(np.float32))
            d_deq_i8_raw = _dequantize_int8_symmetric(d_i8_raw, d_sc_f16_raw).astype(np.float64)
            d_deq_i8_norms = np.linalg.norm(d_deq_i8_raw, axis=1)
            d_deq_i8_unit = np.where(
                d_deq_i8_norms[:, None] > 1e-12,
                d_deq_i8_raw / np.maximum(d_deq_i8_norms[:, None], 1e-12),
                0.0,
            )
        else:
            d_i8_raw = d_sc_f16_raw = d_deq_i8_norms = d_deq_i8_unit = None

        if want_f16:
            d_f16_raw = np.ascontiguousarray(D_unit.astype(np.float16))
            d_deq_f16_raw = d_f16_raw.astype(np.float64)
            d_deq_f16_norms = np.linalg.norm(d_deq_f16_raw, axis=1)
            d_deq_f16_unit = np.where(
                d_deq_f16_norms[:, None] > 1e-12,
                d_deq_f16_raw / np.maximum(d_deq_f16_norms[:, None], 1e-12),
                0.0,
            )
        else:
            d_f16_raw = d_deq_f16_norms = d_deq_f16_unit = None

        reordered_idx = np.empty(n_sub, dtype=np.int64)
        cap_centers_f64: list[np.ndarray] = []
        doc_cap_offs = [0]
        cap_sub_offs = [0]
        doc_alpha1_deg: list[float] = []
        nonempty_docs = 0
        write_pos = 0

        for di in range(n_docs):
            a, b = int(offs[di]), int(offs[di + 1])
            m = b - a
            if m <= 0:
                doc_cap_offs.append(len(cap_centers_f64))
                continue
            nonempty_docs += 1
            X = D_unit[a:b]
            c1, _ = compute_mesc_unit_center(X)
            r1 = float(np.max(np.linalg.norm(X - c1[None, :], axis=1)))
            a1_deg = math.degrees(2.0 * math.asin(min(1.0, r1 / 2.0)))
            doc_alpha1_deg.append(a1_deg)

            chosen_labels = np.zeros(m, dtype=np.int32)
            chosen_k = 1
            if (
                max_caps_per_doc >= 2
                and a1_deg > float(alpha_split_deg)
                and m >= int(min_sub_for_split)
            ):
                for kc in (2, 4):
                    if kc > max_caps_per_doc or m < kc * 2:
                        break
                    labels = _spherical_kmeans_doc(X, kc)
                    max_a = 0.0
                    for ci in range(kc):
                        sub = X[labels == ci]
                        if sub.shape[0] <= 1:
                            continue
                        c, _ = compute_mesc_unit_center(sub, max_iters=80)
                        r = float(np.max(np.linalg.norm(sub - c[None, :], axis=1)))
                        max_a = max(max_a, math.degrees(2.0 * math.asin(min(1.0, r / 2.0))))
                    chosen_labels, chosen_k = labels, kc
                    if max_a <= float(alpha_split_deg):
                        break

            for ci in range(chosen_k):
                loc_idx = np.where(chosen_labels == ci)[0]
                if loc_idx.size == 0:
                    continue
                sub = X[loc_idx]
                c = sub[0] if sub.shape[0] == 1 else compute_mesc_unit_center(sub)[0]
                cap_centers_f64.append(c)
                for li in loc_idx:
                    reordered_idx[write_pos] = a + int(li)
                    write_pos += 1
                cap_sub_offs.append(write_pos)
            doc_cap_offs.append(len(cap_centers_f64))

        assert write_pos == n_sub

        C_f64 = np.vstack(cap_centers_f64) if cap_centers_f64 else np.zeros((0, dim), dtype=np.float64)
        n_caps = int(C_f64.shape[0])
        if n_caps > 0:
            cap_i8, cap_sc_f16 = _quantize_int8_symmetric(C_f64.astype(np.float32))
            cap_deq = _dequantize_int8_symmetric(cap_i8, cap_sc_f16).astype(np.float64)
            cap_norms = np.linalg.norm(cap_deq, axis=1)
            cap_unit = np.where(
                cap_norms[:, None] > 1e-12,
                cap_deq / np.maximum(cap_norms[:, None], 1e-12),
                0.0,
            )
            cap_sc_unit = np.ascontiguousarray(
                np.where(
                    cap_norms > 1e-12,
                    cap_sc_f16.astype(np.float64) / np.where(cap_norms > 1e-12, cap_norms, 1.0),
                    0.0,
                ).astype(np.float32)
            )
        else:
            cap_i8 = np.zeros((0, dim), dtype=np.int8)
            cap_norms = np.zeros((0,), dtype=np.float64)
            cap_unit = np.zeros((0, dim), dtype=np.float64)
            cap_sc_unit = np.zeros((0,), dtype=np.float32)

        d_i8 = d_sc_f32 = cap_cos_i8 = cap_sin2_i8 = None
        ell_max_i8 = 1.0
        if want_i8:
            assert d_i8_raw is not None and d_sc_f16_raw is not None
            assert d_deq_i8_unit is not None and d_deq_i8_norms is not None
            d_i8 = np.ascontiguousarray(d_i8_raw[reordered_idx], dtype=np.int8)
            d_sc_f32 = np.ascontiguousarray(d_sc_f16_raw[reordered_idx].astype(np.float32))
            d_i8_unit = d_deq_i8_unit[reordered_idx]
            d_i8_norms_reord = d_deq_i8_norms[reordered_idx]
            ell_max_i8 = float(np.max(d_deq_i8_norms)) if d_deq_i8_norms.size else 1.0
            r_i8_exact = np.empty(n_caps, dtype=np.float64)
            for ci in range(n_caps):
                s0, s1 = cap_sub_offs[ci], cap_sub_offs[ci + 1]
                if cap_norms[ci] <= 1e-12 and bool(np.any(d_i8_norms_reord[s0:s1] > 1e-12)):
                    # Defense-in-depth: a degenerate zero cap center containing non-zero sub-vectors
                    # must never form a bogus 60 deg cap -> set r=2.0 (cos=-1.0, pruning disabled).
                    r_i8_exact[ci] = 2.0
                else:
                    r_i8_exact[ci] = float(
                        np.max(np.linalg.norm(d_i8_unit[s0:s1] - cap_unit[ci : ci + 1], axis=1))
                    )
            cap_cos_i8, cap_sin2_i8 = _chord_radius_to_cos_sin2(_fp16_ceil(r_i8_exact + 1e-6))

        d_f16 = cap_cos_f16 = cap_sin2_f16 = None
        ell_max_f16 = 1.0
        if want_f16:
            assert d_f16_raw is not None and d_deq_f16_unit is not None and d_deq_f16_norms is not None
            d_f16 = np.ascontiguousarray(d_f16_raw[reordered_idx], dtype=np.float16)
            d_f16_unit = d_deq_f16_unit[reordered_idx]
            d_f16_norms_reord = d_deq_f16_norms[reordered_idx]
            ell_max_f16 = float(np.max(d_deq_f16_norms)) if d_deq_f16_norms.size else 1.0
            r_f16_exact = np.empty(n_caps, dtype=np.float64)
            for ci in range(n_caps):
                s0, s1 = cap_sub_offs[ci], cap_sub_offs[ci + 1]
                if cap_norms[ci] <= 1e-12 and bool(np.any(d_f16_norms_reord[s0:s1] > 1e-12)):
                    r_f16_exact[ci] = 2.0
                else:
                    r_f16_exact[ci] = float(
                        np.max(np.linalg.norm(d_f16_unit[s0:s1] - cap_unit[ci : ci + 1], axis=1))
                    )
            cap_cos_f16, cap_sin2_f16 = _chord_radius_to_cos_sin2(_fp16_ceil(r_f16_exact + 1e-6))

        mean_subvecs = float(n_sub) / float(nonempty_docs) if nonempty_docs > 0 else 0.0
        med_alpha = float(np.median(doc_alpha1_deg)) if doc_alpha1_deg else 0.0

        return cls(
            num_docs=n_docs,
            num_caps=n_caps,
            num_subvecs=n_sub,
            dim=dim,
            mean_subvecs=mean_subvecs,
            med_alpha_mesc_deg=med_alpha,
            doc_offsets=offs.astype(np.int32),
            doc_cap_offsets=np.asarray(doc_cap_offs, dtype=np.int32),
            cap_sub_offsets=np.asarray(cap_sub_offs, dtype=np.int32),
            cap_i8=cap_i8,
            cap_sc_unit=cap_sc_unit,
            d_i8=d_i8,
            d_sc_f32=d_sc_f32,
            ell_max_i8=ell_max_i8,
            cap_cos_i8=cap_cos_i8,
            cap_sin2_i8=cap_sin2_i8,
            d_f16=d_f16,
            ell_max_f16=ell_max_f16,
            cap_cos_f16=cap_cos_f16,
            cap_sin2_f16=cap_sin2_f16,
            force_portable=force_portable,
        )

    def corpus_bytes(self, precision: PrecisionMode = "int8") -> int:
        """Byte size of the primary sub-vector payload for ``precision``."""
        if precision == "int8":
            if self.d_i8 is None or self.d_sc_f32 is None:
                raise ValueError("Index was not built with precision='int8' or 'both'")
            return int(self.d_i8.nbytes + self.d_sc_f32.nbytes)
        if precision == "fp16":
            if self.d_f16 is None:
                raise ValueError("Index was not built with precision='fp16' or 'both'")
            return int(self.d_f16.nbytes)
        raise ValueError(f"Unsupported precision={precision!r}")

    def cap_overhead_bytes(self, precision: PrecisionMode = "int8") -> int:
        """Additional RAM bytes occupied by opt-in MESC spherical-cap metadata."""
        base = int(self.cap_i8.nbytes + self.cap_sc_unit.nbytes + self.doc_cap_offsets.nbytes + self.cap_sub_offsets.nbytes)
        if precision == "int8":
            if self.cap_cos_i8 is None or self.cap_sin2_i8 is None:
                raise ValueError("Index was not built with precision='int8' or 'both'")
            return base + int(self.cap_cos_i8.nbytes + self.cap_sin2_i8.nbytes)
        if precision == "fp16":
            if self.cap_cos_f16 is None or self.cap_sin2_f16 is None:
                raise ValueError("Index was not built with precision='fp16' or 'both'")
            return base + int(self.cap_cos_f16.nbytes + self.cap_sin2_f16.nbytes)
        raise ValueError(f"Unsupported precision={precision!r}")

    def ram_overhead_fraction(self, precision: PrecisionMode = "int8") -> float:
        payload = self.corpus_bytes(precision)
        return float(self.cap_overhead_bytes(precision)) / float(payload) if payload > 0 else 0.0

    def _validate_precision_ready(self, precision: PrecisionMode) -> None:
        if precision == "int8":
            if self.d_i8 is None or self.d_sc_f32 is None or self.cap_cos_i8 is None or self.cap_sin2_i8 is None:
                raise ValueError("Index was built without INT8 buffers")
        elif precision == "fp16":
            if self.d_f16 is None or self.cap_cos_f16 is None or self.cap_sin2_f16 is None:
                raise ValueError("Index was built without FP16 buffers")
        else:
            raise ValueError(f"Unsupported precision={precision!r}; expected 'int8' or 'fp16'")

    def search_exact_baseline(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        precision: PrecisionMode = "int8",
        n_threads: int = 1,
        prepared_queries: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the matched exact unpruned baseline (guaranteed bit-identical reference)."""
        self._validate_precision_ready(precision)
        q_prep = prepared_queries if prepared_queries is not None else prepare_mesc_queries(queries)
        n_q = int(q_prep["q_f32"].shape[0])
        if q_prep["q_f32"].shape[1] != self.dim:
            raise ValueError(f"Query dim {q_prep['q_f32'].shape[1]} != index dim {self.dim}")
        if top_k <= 0 or n_q == 0:
            return np.empty((n_q, max(0, top_k)), dtype=np.int32), np.empty((n_q, max(0, top_k)), dtype=np.float32)

        lib = self._lib
        if lib is None:
            if precision == "int8":
                assert self.d_i8 is not None and self.d_sc_f32 is not None
                q_deq = q_prep["q_i8"].astype(np.float32) * q_prep["q_sc_f32"][:, None]
                d_deq = self.d_i8.astype(np.float32) * self.d_sc_f32[:, None]
                return _numpy_exact_doc_topk(q_deq, d_deq, self.doc_offsets, top_k)
            assert self.d_f16 is not None
            return _numpy_exact_doc_topk(q_prep["q_f32"], self.d_f16.astype(np.float32), self.doc_offsets, top_k)

        out_idx = np.empty((n_q, top_k), dtype=np.int32)
        out_sc = np.empty((n_q, top_k), dtype=np.float32)
        if precision == "int8":
            lib.mesc_baseline_int8_doc_topk(
                q_prep["q_i8"].ctypes.data,
                q_prep["q_sc_f32"].ctypes.data,
                self._d_i8_ptr,
                self._d_sc_f32_ptr,
                self._doc_offsets_ptr,
                n_q,
                self.num_docs,
                self.dim,
                int(top_k),
                int(n_threads),
                out_idx.ctypes.data,
                out_sc.ctypes.data,
            )
        else:
            lib.mesc_baseline_fp16_doc_topk(
                q_prep["q_f32"].ctypes.data,
                self._d_f16_ptr,
                self._doc_offsets_ptr,
                n_q,
                self.num_docs,
                self.dim,
                int(top_k),
                int(n_threads),
                out_idx.ctypes.data,
                out_sc.ctypes.data,
            )
        return out_idx, out_sc

    def search(
        self,
        queries: np.ndarray,
        *,
        top_k: int = 10,
        precision: PrecisionMode = "int8",
        n_threads: int = 1,
        q_toks: int = 1,
        enable_pruning: Literal["auto"] | bool = "auto",
        l2_cache_bytes: int = DEFAULT_L2_CACHE_BYTES,
        prepared_queries: dict[str, np.ndarray] | None = None,
    ) -> MescSearchResult:
        """Exact MaxSim top-K search with fail-closed MESC spherical-cap pruning.

        When ``enable_pruning="auto"`` (default), pruning activates **only** when
        :func:`should_enable_mesc_pruner` returns ``True``; otherwise execution
        routes cleanly to :meth:`search_exact_baseline`.
        Passing ``enable_pruning=True`` forces the exact pruned kernel directly
        (still 100.00% bit-identical to brute force), while ``enable_pruning=False``
        always executes the unpruned exact baseline.
        """
        self._validate_precision_ready(precision)
        q_prep = prepared_queries if prepared_queries is not None else prepare_mesc_queries(queries)
        n_q = int(q_prep["q_f32"].shape[0])
        if q_prep["q_f32"].shape[1] != self.dim:
            raise ValueError(f"Query dim {q_prep['q_f32'].shape[1]} != index dim {self.dim}")

        c_bytes = self._corpus_bytes_i8 if precision == "int8" else self._corpus_bytes_f16
        decision = evaluate_mesc_gate(
            num_queries=n_q,
            n_threads=int(n_threads),
            q_toks=int(q_toks),
            mean_subvecs=self.mean_subvecs,
            med_alpha_mesc_deg=self.med_alpha_mesc_deg,
            corpus_bytes=c_bytes,
            l2_cache_bytes=int(l2_cache_bytes),
        )
        if enable_pruning == "auto":
            use_pruner = decision.enabled
        elif isinstance(enable_pruning, bool):
            use_pruner = enable_pruning
        else:
            raise ValueError(f"enable_pruning must be 'auto', True, or False; got {enable_pruning!r}")

        isa, lib = self._isa, self._lib
        if top_k <= 0 or n_q == 0:
            return MescSearchResult(
                indices=np.empty((n_q, max(0, top_k)), dtype=np.int32),
                scores=np.empty((n_q, max(0, top_k)), dtype=np.float32),
                used_pruner=False,
                gate_decision=decision,
                pruned_docs=0,
                scored_subvecs=0,
                isa=isa,
            )

        if not use_pruner or lib is None:
            idx, sc = self.search_exact_baseline(
                queries,
                top_k=top_k,
                precision=precision,
                n_threads=n_threads,
                prepared_queries=q_prep,
            )
            return MescSearchResult(
                indices=idx,
                scores=sc,
                used_pruner=False,
                gate_decision=decision,
                pruned_docs=0,
                scored_subvecs=n_q * self.num_subvecs,
                isa=isa,
            )

        out_idx = np.empty((n_q, top_k), dtype=np.int32)
        out_sc = np.empty((n_q, top_k), dtype=np.float32)
        stats = np.zeros(2, dtype=np.int64)
        if precision == "int8":
            lib.mesc_pruned_i8cap_int8_doc_topk(
                q_prep["q_i8"].ctypes.data,
                q_prep["q_sc_f32"].ctypes.data,
                q_prep["q_sc_unit"].ctypes.data,
                q_prep["q_i8_norm"].ctypes.data,
                self._cap_i8_ptr,
                self._cap_sc_unit_ptr,
                self._cap_cos_i8_ptr,
                self._cap_sin2_i8_ptr,
                self._doc_cap_offsets_ptr,
                self._cap_sub_offsets_ptr,
                self._d_i8_ptr,
                self._d_sc_f32_ptr,
                self._ell_max_i8_c,
                n_q,
                self.num_docs,
                self.num_caps,
                self.dim,
                int(top_k),
                int(n_threads),
                out_idx.ctypes.data,
                out_sc.ctypes.data,
                stats.ctypes.data,
            )
        else:
            lib.mesc_pruned_i8cap_fp16_doc_topk(
                q_prep["q_f32"].ctypes.data,
                q_prep["q_i8"].ctypes.data,
                q_prep["q_sc_unit"].ctypes.data,
                q_prep["q_quant_err"].ctypes.data,
                q_prep["q_f32_norm"].ctypes.data,
                self._cap_i8_ptr,
                self._cap_sc_unit_ptr,
                self._cap_cos_f16_ptr,
                self._cap_sin2_f16_ptr,
                self._doc_cap_offsets_ptr,
                self._cap_sub_offsets_ptr,
                self._d_f16_ptr,
                self._ell_max_f16_c,
                n_q,
                self.num_docs,
                self.num_caps,
                self.dim,
                int(top_k),
                int(n_threads),
                out_idx.ctypes.data,
                out_sc.ctypes.data,
                stats.ctypes.data,
            )

        return MescSearchResult(
            indices=out_idx,
            scores=out_sc,
            used_pruner=True,
            gate_decision=decision,
            pruned_docs=int(stats[0]),
            scored_subvecs=int(stats[1]),
            isa=isa,
        )
