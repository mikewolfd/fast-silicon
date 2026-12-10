"""Unified Apple Silicon EmbeddingGemma-2 engine (Metal GPU + 16-core ANE + opt-in CPU SME)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
from typing import Any, Literal, Sequence
import warnings

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - pure-CPU Linux x86_64 environments
    mx = None  # type: ignore[assignment]
import numpy as np
from fast_shared.bench import apply_safe_wired_limit, clear_mlx_arena, restore_wired_limit
from fast_shared.cpu_kernels import CpuBackendMode
from fast_shared.embeddings import resolve_embedding_dim, set_mlx_cache_limit, truncate_and_normalize
from fast_shared.retrieval_index import (
    EMB2_Q512_QR_VECTOR_SPACE,
    CompactRetrievalIndex,
    CompressedCodec,
    IndexMode,
    L5EncoderMode,
    WindowAgg,
    _attach_compressed_metadata,
    _fn_accepts_kwarg,
    _normalize_and_validate_doc_metadata,
    _resolve_compressed_target_dim,
    _unwrap_compressed_index,
    build_compressed_index as _build_compressed_index,
    build_ivf_index as _build_ivf_index,
    search_engine_compressed_vectors,
    validate_vector_space,
    validate_vector_space_match,
)

from ._qr_subspace import (
    EMB2_SUBSPACE_DIM,
    CanonicalQRSubspace,
    compute_canonical_qr_basis,
    load_w_proj_from_npz,
)

if mx is not None:
    from .gpu import (
        ANE_MS_COST,
        EMBED_DIM,
        GPU_B_OPTS,
        HIDDEN_SIZE,
        MAX_SEQ_LEN,
        OVER_B_OPTS,
        FastEmbeddingGemma2GPU,
        build_over_chunks,
        fast_pack_cost_aware,
        make_rope_tables_np,
    )
else:  # pragma: no cover - pure-CPU Linux x86_64 environments without MLX
    EMBED_DIM = 768
    HIDDEN_SIZE = 512
    MAX_SEQ_LEN = 2048
    ANE_MS_COST: dict[int, float] = {}
    GPU_B_OPTS: dict[int, tuple[int, ...]] = {}
    OVER_B_OPTS: dict[int, tuple[int, ...]] = {}
    FastEmbeddingGemma2GPU = Any  # type: ignore[misc,assignment]
    build_over_chunks = None  # type: ignore[assignment]
    fast_pack_cost_aware = None  # type: ignore[assignment]
    make_rope_tables_np = None  # type: ignore[assignment]
from .paths import (
    MmapTokenTable,
    ensure_prebuilt_artifacts,
    load_or_mmap_token_table,
    require_runtime_paths,
    resolve_openinfinity_dir,
    resolve_paths,
)
from .tokenizer import FastEmbeddingGemma2Tokenizer

_MULTIFUNCTION_CANDIDATES: tuple[str, ...] = (
    "emb2_ane_w8.mlmodelc",
    "emb2_ane_multifunction.mlmodelc",
)

_OPENINFINITY_CAPS: tuple[int, ...] = (32, 48, 64, 128, 256, 512)

_ANE_BUNDLES: tuple[tuple[int, str, int], ...] = (
    (32, "emb2_pk_s32_w8.mlmodelc", 1),
    (64, "emb2_pk_s64_w8.mlmodelc", 4),
    (128, "emb2_pk_s128_w8.mlmodelc", 4),
    (192, "emb2_pk_s192_w8.mlmodelc", 4),
    (256, "emb2_pk_s256_w8.mlmodelc", 4),
    (320, "emb2_pk_s320_w8.mlmodelc", 4),
    (384, "emb2_pk_s384_w8.mlmodelc", 4),
    (448, "emb2_pk_s448_w8.mlmodelc", 4),
    (512, "emb2_pk_s512_w8.mlmodelc", 4),
)

# Cap CPU-SME concurrent slots / BLAS workers to <= 2 (2 physical shared SME2 units on M4/M5).
MAX_CPU_SME_THREADS: int = 2

_CPU_BUNDLES: tuple[tuple[int, str, int], ...] = (
    (256, "emb2_cpu_s256_mix_w8.mlmodelc", MAX_CPU_SME_THREADS),
    (384, "emb2_cpu_s384_mix_w8.mlmodelc", MAX_CPU_SME_THREADS),
    (512, "emb2_cpu_s512_mix_w8.mlmodelc", MAX_CPU_SME_THREADS),
)

_QUERY_CAPS: tuple[int, ...] = (32, 64, 128, 192, 256, 320, 384, 448, 512)
DEFAULT_VISION_SOFT_TOKENS: int = 140

HETERO_CPU_MAX_SEC: float = 0.75
HETERO_CPU_MAX_DOCS: int = 192
HETERO_CPU_MAX_TOKS: int = 32768

# Minimum workload size before opt-in 3-way hetero3 fires CPU-SME alongside GPU+ANE.
HETERO3_CPU_MIN_DOCS: int = 256
HETERO3_CPU_MIN_TOKS: int = 65536


def _sysctl_str(key: str) -> str:
    if platform.system() != "Darwin":
        return ""
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
    except Exception:
        return ""


def _sysctl_int(key: str) -> int | None:
    raw = _sysctl_str(key)
    try:
        return int(raw) if raw else None
    except ValueError:
        return None


def probe_cpu_topology() -> dict[str, Any]:
    """Probe perflevel0/perflevel1 names and core counts without assuming E-cores exist.

    Base M5 reports 4 Super + 6 Efficiency, whereas M5 Pro/Max report 6 Super + 12 Performance (zero E-cores).
    """
    p0_name = _sysctl_str("hw.perflevel0.name") or "Performance"
    p0_cnt = _sysctl_int("hw.perflevel0.physicalcpu")
    p1_name = _sysctl_str("hw.perflevel1.name") or ""
    p1_cnt = _sysctl_int("hw.perflevel1.physicalcpu")
    has_eff_cores = bool(p1_cnt and "eff" in p1_name.lower())
    return {
        "brand": _sysctl_str("machdep.cpu.brand_string") or platform.processor() or "unknown",
        "perflevel0_name": p0_name,
        "perflevel0_cores": p0_cnt,
        "perflevel1_name": p1_name or None,
        "perflevel1_cores": p1_cnt,
        "has_efficiency_cores": has_eff_cores,
        "max_cpu_sme_threads": MAX_CPU_SME_THREADS,
    }


def _apply_mlx_wired_limit() -> int | None:
    """Set MLX wired limit via the unified safe cap contract; return prior limit or None."""
    if mx is None:
        return None
    _applied, prev = apply_safe_wired_limit(mx_mod=mx)
    return prev


def _restore_mlx_wired_limit(prev_limit: int | None) -> None:
    if prev_limit is None or mx is None:
        return
    restore_wired_limit(prev_limit, mx_mod=mx)


def _maybe_clear_mlx_arena(threshold_mib: int = 256) -> None:
    get_cache = getattr(mx, "get_cache_memory", None)
    if callable(get_cache):
        try:
            if int(get_cache()) > (threshold_mib << 20):
                clear_mlx_arena(threshold_mib)
        except Exception:
            pass


def _should_stop_hetero_cpu(elapsed_s: float, cpu_docs: int, cpu_toks: int, *, eff_mode: str) -> bool:
    """Keep CPU-SME on short bursts only in hetero/hetero3 mode so sustained runs do not throttle ANE/GPU."""
    if eff_mode not in ("hetero", "hetero3"):
        return False
    return (
        (elapsed_s >= HETERO_CPU_MAX_SEC)
        or (cpu_docs >= HETERO_CPU_MAX_DOCS)
        or (cpu_toks >= HETERO_CPU_MAX_TOKS)
    )


def _allow_hetero3_cpu_worker(
    n_docs: int,
    total_toks: int,
    *,
    cpu_sme_available: bool,
    llm_coexec: bool = False,
) -> bool:
    """Retired: 3-way CPU-SME (`hetero3`) slowed OCR backfill +13.6%; heterogeneous mode routes strictly 2-way GPU+ANE."""
    _ = (n_docs, total_toks, cpu_sme_available, llm_coexec)
    return False


def _load_coreml_lib(dylib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    lib.emb2_pk_load_units.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.emb2_pk_load_units.restype = ctypes.c_void_p
    if hasattr(lib, "emb2_pk_load_units_fn"):
        lib.emb2_pk_load_units_fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.emb2_pk_load_units_fn.restype = ctypes.c_void_p
    if hasattr(lib, "emb2_oi_load_embed"):
        lib.emb2_oi_load_embed.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.emb2_oi_load_embed.restype = ctypes.c_void_p
        lib.emb2_oi_exec_embed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.emb2_oi_exec_embed.restype = ctypes.c_double
        lib.emb2_oi_free.argtypes = [ctypes.c_void_p]
        lib.emb2_oi_free.restype = None
    lib.emb2_pk_submit_queue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.emb2_pk_submit_queue.restype = ctypes.c_void_p
    lib.emb2_pk_wait_queue.argtypes = [ctypes.c_void_p]
    lib.emb2_pk_wait_queue.restype = ctypes.c_double
    lib.emb2_pk_exec_queue.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.emb2_pk_exec_queue.restype = ctypes.c_double
    lib.emb2_pk_free.argtypes = [ctypes.c_void_p]
    lib.emb2_pk_free.restype = None
    if hasattr(lib, "emb2_inspect_plan"):
        lib.emb2_inspect_plan.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.emb2_inspect_plan.restype = None
    if hasattr(lib, "emb2_get_plan_counts"):
        lib.emb2_get_plan_counts.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.emb2_get_plan_counts.restype = ctypes.c_int
    if hasattr(lib, "emb2_get_plan_counts_fn"):
        lib.emb2_get_plan_counts_fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.emb2_get_plan_counts_fn.restype = ctypes.c_int
    if hasattr(lib, "emb2_last_error"):
        lib.emb2_last_error.argtypes = []
        lib.emb2_last_error.restype = ctypes.c_char_p
    return lib


def _coreml_err_detail(lib: ctypes.CDLL | None) -> str:
    if lib is not None and hasattr(lib, "emb2_last_error"):
        raw = lib.emb2_last_error()
        if raw:
            return raw.decode("utf-8", errors="replace")
    return ""


def _load_io_lib(dylib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    lib.emb2_prep_batch.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.emb2_prep_batch.restype = None
    if hasattr(lib, "emb2_prep_batch_i8"):
        lib.emb2_prep_batch_i8.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint16,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.emb2_prep_batch_i8.restype = None
    if hasattr(lib, "emb2_gather_scaled_i8"):
        lib.emb2_gather_scaled_i8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.emb2_gather_scaled_i8.restype = None
    lib.emb2_pool_project_batch.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.emb2_pool_project_batch.restype = None
    lib.emb2_pool_project_batch_dim.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.emb2_pool_project_batch_dim.restype = None
    return lib


class CoreMLScratch:
    """Reusable aligned buffers for C++/NEON prep -> CoreML -> Accelerate projection."""

    def __init__(self, max_N: int, max_S: int) -> None:
        self.h_all = np.empty((max_N, 512, max_S), dtype=np.float16)
        self.b_all = np.empty((max_N, max_S, max_S), dtype=np.float16)
        self.cs_all = np.empty((max_N, max_S, 128), dtype=np.float16)
        self.ss_all = np.empty((max_N, max_S, 128), dtype=np.float16)
        self.cf_all = np.empty((max_N, max_S, 256), dtype=np.float16)
        self.sf_all = np.empty((max_N, max_S, 256), dtype=np.float16)
        self.out_all = np.empty((max_N, max_S, 512), dtype=np.float16)
        self.ids_flat = np.empty(max_N * max_S, dtype=np.int32)
        self.pos_flat = np.empty(max_N * max_S, dtype=np.int32)
        self.arange_s = np.arange(max_S, dtype=np.int32)
        self.span_offsets = np.empty(max_N + 1, dtype=np.int32)
        self.spans_se = np.empty((max_N * 16, 2), dtype=np.int32)
        self.doc_lane_se = np.empty((max_N * 16, 3), dtype=np.int32)
        self.scratch_pooled = np.empty((max_N * 16, 512), dtype=np.float32)
        self.out_embs = np.empty((max_N * 16, EMBED_DIM), dtype=np.float32)

    def ensure_docs(self, tot_docs: int) -> None:
        if tot_docs > len(self.spans_se):
            cap = tot_docs + 64
            self.spans_se = np.empty((cap, 2), dtype=np.int32)
            self.doc_lane_se = np.empty((cap, 3), dtype=np.int32)
            self.scratch_pooled = np.empty((cap, 512), dtype=np.float32)
            self.out_embs = np.empty((cap, EMBED_DIM), dtype=np.float32)


MAX_EMBED_DIM: int = EMBED_DIM
MRL_DIMENSIONS: tuple[int, ...] = (128, 256, 512, 768)
Emb2VectorSpace = Literal["auto", "mrl", "q512_qr", "emb2_q512_qr_v1"]
VALID_EMB2_VECTOR_SPACES: frozenset[str] = frozenset({"auto", "mrl", "q512_qr", EMB2_Q512_QR_VECTOR_SPACE})


def _normalize_emb2_vector_space(vector_space: str | None) -> tuple[str, str | None]:
    """Normalize engine vector-space selector into `(mode, vpack_vector_space_tag)`."""
    if vector_space is None or vector_space == "mrl":
        return "mrl", None
    if isinstance(vector_space, (bool, np.bool_)) or not isinstance(vector_space, str):
        raise ValueError(f"vector_space must be 'auto', 'mrl', or 'q512_qr', got {vector_space!r}")
    if vector_space == "auto":
        return "auto", None
    if vector_space in ("q512_qr", EMB2_Q512_QR_VECTOR_SPACE):
        return "q512_qr", EMB2_Q512_QR_VECTOR_SPACE
    raise ValueError(
        f"Unsupported vector_space {vector_space!r}; expected 'auto', 'mrl', or 'q512_qr' "
        f"(or {EMB2_Q512_QR_VECTOR_SPACE!r})"
    )


def _validate_q512_requested_dim(dim_val: int | None, *, param_name: str) -> None:
    if dim_val is None:
        return
    if (
        isinstance(dim_val, (bool, np.bool_))
        or not isinstance(dim_val, (int, np.integer))
        or int(dim_val) != EMB2_SUBSPACE_DIM
    ):
        raise ValueError(
            f"vector_space='q512_qr' requires {param_name}={EMB2_SUBSPACE_DIM} (or None), "
            f"got {dim_val!r}"
        )


class FastEmbeddingGemma2:
    """Heterogeneous Apple Silicon EmbeddingGemma-2 engine (GPU + ANE W8 + opt-in CPU-SME mix-W8)."""

    dim: int = EMBED_DIM
    max_dim: int = EMBED_DIM
    supports_dimensions: bool = True
    is_mrl_trained: bool = True
    mrl_dimensions: tuple[int, ...] = MRL_DIMENSIONS
    model_name: str = "google/embeddinggemma-2"
    max_seq_len: int = MAX_SEQ_LEN
    ane_query_max_len: int = 512

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        openinfinity_dir: str | Path | None = None,
        default_mode: str = "hetero",
        warmup: bool = True,
        enable_ane: bool | None = None,
        enable_cpu_sme: bool = False,
        dimensions: int | None = None,
        verify_ane_plan: bool = True,
        mlx_cache_limit_mb: int | None = 512,
        set_wired_limit: bool = True,
        llm_coexec: bool = False,
        vision_model_dir: str | Path | None = None,
        auto_prebuilt: bool = True,
        local_files_only: bool = False,
        cpu_query_backend: str = "auto",
        cpu_query_threads: int = 0,
        cpu_query_num_layers: int | None = None,
        cpu_query_encoder: Any | None = None,
    ) -> None:
        self.dim = resolve_embedding_dim(dimensions, max_dim=EMBED_DIM)
        self._local_files_only = bool(local_files_only)
        self._vision_model_dir: Path | None = (
            Path(vision_model_dir).expanduser().resolve() if vision_model_dir else None
        )
        self._vision_model: Any = None
        self._vision_init_lock = threading.Lock()
        self._openinfinity_dir: Path | None = Path(openinfinity_dir).expanduser().resolve() if openinfinity_dir else None
        if self._openinfinity_dir is not None:
            self.paths = resolve_paths(home)
            oi_text_dir = self._openinfinity_dir / "text" if (self._openinfinity_dir / "text").is_dir() else self._openinfinity_dir
            oi_tok = oi_text_dir / "tokenizer.json"
            if not oi_tok.is_file():
                oi_tok = self.paths.tokenizer_json
            self.tokenizer = FastEmbeddingGemma2Tokenizer(oi_tok)
        else:
            if auto_prebuilt and home is None:
                cand = resolve_paths(None)
                want_ane = (enable_ane is not False) and (default_mode != "gpu")
                if not cand.weights_npz.exists() or not cand.tokenizer_json.exists() or (
                    want_ane and not cand.ane_models_dir.exists()
                ):
                    try:
                        ensure_prebuilt_artifacts(
                            None,
                            include_ane=want_ane,
                            local_files_only=local_files_only,
                        )
                    except Exception:
                        pass
            self.paths = require_runtime_paths(home, require_ane=False)
            self.tokenizer = FastEmbeddingGemma2Tokenizer(self.paths.tokenizer_json)

        self._gpu: FastEmbeddingGemma2GPU | None = None
        self._gpu_init_lock = threading.Lock()
        self._cpu_query_encoder: Any | None = cpu_query_encoder
        self._cpu_query_init_lock = threading.Lock()
        self._cpu_query_backend: str = str(cpu_query_backend)
        self._cpu_query_threads: int = int(cpu_query_threads)
        self._cpu_query_num_layers: int | None = cpu_query_num_layers
        self._mlx_cache_limit_mb = mlx_cache_limit_mb
        self._set_wired_limit = set_wired_limit
        self._prev_wired_limit: int | None = None
        self._memory_hygiene_applied = False
        self.llm_coexec = bool(llm_coexec)
        self.cpu_topology = probe_cpu_topology()

        self._coreml: ctypes.CDLL | None = None
        self._io: ctypes.CDLL | None = None
        self.ane_handles: dict[int, int] = {}
        self.cpu_handles: dict[int, int] = {}
        self._oi_handles: dict[int, int] = {}
        self._ane_bundle_paths: dict[int, Path] = {}
        self._ane_bundle_fns: dict[int, str | None] = {}
        self.ane_plan_stats: dict[int, dict[str, int]] = {}
        self._handle_locks: dict[tuple[str, int], threading.Lock] = {}
        self.ane_available = False
        self.cpu_sme_available = False
        self.ane_fallback_reason: str | None = None
        self._ane_fallback_warned = False
        self._requested_default_mode = default_mode
        self._ane_explicitly_disabled = enable_ane is False

        self._token_table: MmapTokenTable | None = None
        self._emb_scaled_np: np.ndarray | None = None
        self._emb_proj_T32_np: np.ndarray | None = None
        self._qr_subspace: CanonicalQRSubspace | None = None
        self._qr_subspace_lock = threading.Lock()
        self._c256_np: np.ndarray | None = None
        self._s256_np: np.ndarray | None = None
        self._c512_np: np.ndarray | None = None
        self._s512_np: np.ndarray | None = None
        self._neg_inf_u16 = int(np.float16(-40000.0).view(np.uint16))

        self._query_scratch: CoreMLScratch | None = None
        self._ane_scratch: CoreMLScratch | None = None
        self._ane_scratch_b: CoreMLScratch | None = None
        self._cpu_scratch: CoreMLScratch | None = None
        self._gpu_lock = threading.Lock()
        self._corpus_lock = threading.Lock()
        self.last_stats: dict[str, int] | None = None

        if default_mode not in ("gpu", "ane", "cpu", "hetero", "hetero2", "hetero3"):
            raise ValueError(f"Unsupported mode: {default_mode!r}")

        # Retire hetero3 CPU-SME 3rd leg; only enable CPU bundles for explicit standalone mode="cpu".
        eff_enable_cpu = bool(enable_cpu_sme) and (default_mode == "cpu")
        eff_enable_ane = (default_mode != "gpu") if enable_ane is None else bool(enable_ane)
        self._ane_enabled = eff_enable_ane
        if eff_enable_cpu:
            cur_blas = os.environ.get("VECLIB_MAXIMUM_THREADS")
            if not cur_blas or (cur_blas.isdigit() and int(cur_blas) > MAX_CPU_SME_THREADS):
                os.environ["VECLIB_MAXIMUM_THREADS"] = str(MAX_CPU_SME_THREADS)

        if self._openinfinity_dir is not None:
            self._init_openinfinity(self._openinfinity_dir, verify_plan=verify_ane_plan)
            if default_mode not in ("ane", "cpu") and self.paths.weights_npz.exists():
                _ = self.gpu
        else:
            # Skip eager Metal GPU weight/kernel initialization when default_mode is pure ANE or pure CPU,
            # or when MLX is unavailable (Linux x86_64 pure-CPU deployment).
            if default_mode not in ("ane", "cpu") and mx is not None:
                _ = self.gpu

            if eff_enable_ane or eff_enable_cpu:
                missing_coreml_parts: list[str] = []
                if not self.paths.coreml_dylib.exists():
                    missing_coreml_parts.append(f"missing {self.paths.coreml_dylib.name}")
                if not self.paths.io_dylib.exists():
                    missing_coreml_parts.append(f"missing {self.paths.io_dylib.name}")
                if not self.paths.ane_models_dir.exists():
                    missing_coreml_parts.append("missing artifacts/ane_models")

                if not missing_coreml_parts:
                    self._init_coreml(
                        enable_ane=eff_enable_ane,
                        enable_cpu_sme=eff_enable_cpu,
                        verify_plan=verify_ane_plan,
                    )
                    if eff_enable_ane and not self.ane_available and not self.ane_fallback_reason:
                        detail = _coreml_err_detail(self._coreml)
                        self.ane_fallback_reason = (
                            f"no loadable Core ML ANE bundles under {self.paths.ane_models_dir}"
                            + (f" ({detail})" if detail else "")
                        )
                elif eff_enable_ane:
                    self.ane_fallback_reason = (
                        f"{', '.join(missing_coreml_parts)} under {self.paths.home}"
                    )

                if (
                    eff_enable_ane
                    and not self.ane_available
                    and default_mode in ("gpu", "cpu")
                    and enable_ane is True
                ):
                    warnings.warn(
                        f"FastEmbeddingGemma2: enable_ane=True requested with default_mode={default_mode!r} "
                        f"but ANE failed to initialize ({self.ane_fallback_reason}); ANE remains unavailable.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            elif self._ane_explicitly_disabled:
                self.ane_fallback_reason = "ANE explicitly disabled (enable_ane=False)"

        self.default_mode = self._resolve_mode(default_mode)
        if self.default_mode not in ("ane", "cpu") and self._gpu is None and mx is not None and self.paths.weights_npz.exists():
            _ = self.gpu

        if warmup:
            self.warmup()

    @classmethod
    def from_openinfinity(
        cls,
        model_dir: str | Path | None = None,
        *,
        local_files_only: bool = True,
        default_mode: str = "ane",
        warmup: bool = False,
        **kwargs: Any,
    ) -> "FastEmbeddingGemma2":
        """Instantiate zero-compile ANE engine from prebuilt `OpenInfinity/embeddinggemma-2-coreml-int8`."""
        oi_dir = resolve_openinfinity_dir(model_dir, local_files_only=local_files_only)
        return cls(openinfinity_dir=oi_dir, default_mode=default_mode, warmup=warmup, **kwargs)

    def _ensure_memory_hygiene(self) -> None:
        if self._memory_hygiene_applied:
            return
        self._memory_hygiene_applied = True
        if self._mlx_cache_limit_mb is not None:
            set_mlx_cache_limit(self._mlx_cache_limit_mb)
        if self._set_wired_limit:
            self._prev_wired_limit = _apply_mlx_wired_limit()

    @property
    def gpu(self) -> FastEmbeddingGemma2GPU:
        if self._gpu is None:
            with self._gpu_init_lock:
                if self._gpu is None:
                    if mx is None:
                        raise RuntimeError(
                            "MLX GPU backend is unavailable on this platform; use mode='cpu' "
                            "(multi-ISA C++17 Q8_0 Eg2CpuQueryEncoder)."
                        )
                    self._ensure_memory_hygiene()
                    if self._token_table is None:
                        self._token_table = load_or_mmap_token_table(self.paths.weights_npz, io_lib=self._io)
                    self._gpu = FastEmbeddingGemma2GPU(
                        self.paths.weights_npz,
                        token_table=self._token_table,
                    )
        return self._gpu

    @gpu.setter
    def gpu(self, value: Any) -> None:
        self._gpu = value

    @property
    def cpu_query_available(self) -> bool:
        """True when the zero-MLX C++17 Q8_0 Eg2CpuQueryEncoder can run on this host."""
        if getattr(self, "_cpu_query_encoder", None) is not None:
            return True
        paths = getattr(self, "paths", None)
        w = getattr(paths, "weights_npz", None) if paths is not None else None
        return bool(w is not None and Path(w).is_file())

    @property
    def cpu_query_encoder(self) -> Any:
        """Lazy zero-MLX multi-ISA C++17 Q8_0 query/text encoder (`fast_shared.eg2_cpu_query`)."""
        enc = getattr(self, "_cpu_query_encoder", None)
        if enc is not None:
            return enc
        lock = getattr(self, "_cpu_query_init_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._cpu_query_init_lock = lock
        with lock:
            enc = getattr(self, "_cpu_query_encoder", None)
            if enc is not None:
                return enc
            from fast_shared.eg2_cpu_query import Eg2CpuQueryEncoder

            paths = getattr(self, "paths", None)
            w_npz = getattr(paths, "weights_npz", None) if paths is not None else None
            if w_npz is None or not Path(w_npz).is_file():
                raise FileNotFoundError(
                    "Eg2CpuQueryEncoder requires exported weights_npz (embeddinggemma_2_f16.npz); "
                    f"not found at {w_npz}"
                )
            enc = Eg2CpuQueryEncoder.from_npz(
                w_npz,
                backend=getattr(self, "_cpu_query_backend", "auto"),
                num_layers=getattr(self, "_cpu_query_num_layers", None),
                n_threads=int(getattr(self, "_cpu_query_threads", 0)),
            )
            self._cpu_query_encoder = enc
            return enc

    @property
    def _has_gpu_weights(self) -> bool:
        return self._gpu is not None or self.paths.weights_npz.is_file()

    def _is_openinfinity_backend(self) -> bool:
        return bool(getattr(self, "_openinfinity_dir", None) is not None or getattr(self, "_oi_handles", None))

    def _can_use_q512_qr(self) -> bool:
        if self._is_openinfinity_backend():
            return False
        if getattr(self, "_qr_subspace", None) is not None:
            return True
        emb_proj_T = getattr(self, "_emb_proj_T32_np", None)
        if isinstance(emb_proj_T, np.ndarray) and emb_proj_T.shape == (HIDDEN_SIZE, EMBED_DIM):
            return True
        gpu = getattr(self, "_gpu", None)
        if gpu is not None and getattr(gpu, "emb_proj_wT32", None) is not None:
            return True
        paths = getattr(self, "paths", None)
        weights_npz = getattr(paths, "weights_npz", None) if paths is not None else None
        return bool(weights_npz is not None and Path(weights_npz).is_file())

    def _resolve_vector_space(
        self,
        vector_space: str | None,
        *,
        target_dim: int | None,
        is_ndarray: bool = False,
        ndarray_dim: int | None = None,
    ) -> tuple[str, str | None]:
        """Resolve `vector_space` (`auto` defaults to lossless `emb2_q512_qr_v1` whenever 512D & `W_proj` available)."""
        vs_mode, abi_vs = _normalize_emb2_vector_space(vector_space)
        if vs_mode != "auto":
            return vs_mode, abi_vs
        if is_ndarray and ndarray_dim is not None and int(ndarray_dim) != EMBED_DIM:
            return "mrl", None
        if target_dim == EMB2_SUBSPACE_DIM and self._can_use_q512_qr():
            return "q512_qr", EMB2_Q512_QR_VECTOR_SPACE
        return "mrl", None

    def _load_w_proj_f32(self) -> np.ndarray:
        emb_proj_T = getattr(self, "_emb_proj_T32_np", None)
        if isinstance(emb_proj_T, np.ndarray) and emb_proj_T.shape == (HIDDEN_SIZE, EMBED_DIM):
            return np.ascontiguousarray(emb_proj_T.T, dtype=np.float32)
        gpu = getattr(self, "_gpu", None)
        if gpu is not None and getattr(gpu, "emb_proj_wT32", None) is not None:
            w_t = np.asarray(gpu.emb_proj_wT32, dtype=np.float32)
            if w_t.shape == (HIDDEN_SIZE, EMBED_DIM):
                return np.ascontiguousarray(w_t.T, dtype=np.float32)
        paths = getattr(self, "paths", None)
        weights_npz = getattr(paths, "weights_npz", None) if paths is not None else None
        if weights_npz is not None and Path(weights_npz).is_file():
            return load_w_proj_from_npz(weights_npz)
        raise ValueError(
            "W_proj is unavailable on this FastEmbeddingGemma2 instance; cannot construct canonical "
            f"{EMB2_Q512_QR_VECTOR_SPACE!r} QR subspace without exported weights_npz or loaded projection weights"
        )

    def get_qr_subspace(self) -> CanonicalQRSubspace:
        """Return cached deterministic thin-QR 512D lossless subspace (`emb2_q512_qr_v1`) from `W_proj`."""
        if self._is_openinfinity_backend():
            raise ValueError(
                "vector_space='q512_qr' is unsupported on OpenInfinity int8 CoreML backends "
                "(subspace residual unverified; use standard MLX GPU or CoreML ANE weights)"
            )
        cached = getattr(self, "_qr_subspace", None)
        if cached is not None:
            return cached
        lock = getattr(self, "_qr_subspace_lock", None)
        if lock is not None:
            with lock:
                cached = getattr(self, "_qr_subspace", None)
                if cached is not None:
                    return cached
                sub = compute_canonical_qr_basis(self._load_w_proj_f32())
                self._qr_subspace = sub
                return sub
        sub = compute_canonical_qr_basis(self._load_w_proj_f32())
        self._qr_subspace = sub
        return sub

    def project_to_q512(self, embeddings_768: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        """Project 768D EmbeddingGemma-2 vectors into canonical 512D `emb2_q512_qr_v1` coordinates."""
        return self.get_qr_subspace().project_768_to_512(embeddings_768, normalize=normalize)

    def project_hidden_to_q512(self, hidden_512: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        """Direct `R_512 @ h` pre-projection from 512D pooled hidden states into `emb2_q512_qr_v1`."""
        return self.get_qr_subspace().project_hidden_to_512(hidden_512, normalize=normalize)

    def reconstruct_from_q512(
        self,
        embeddings_q512: np.ndarray,
        *,
        dimensions: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Reconstruct 768D (or MRL-truncated) embeddings losslessly from canonical `emb2_q512_qr_v1` vectors."""
        return self.get_qr_subspace().reconstruct_512_to_768(
            embeddings_q512,
            truncate_dim=dimensions,
            normalize=normalize,
        )

    def _resolve_dim(self, dimensions: int | None) -> int:
        return resolve_embedding_dim(dimensions, max_dim=EMBED_DIM, default_dim=self.dim)

    @property
    def effective_encode_mode(self) -> str:
        """Truthful encode mode label for telemetry/receipts (flags silent hetero->GPU fallback)."""
        req = getattr(self, "_requested_default_mode", getattr(self, "default_mode", "hetero"))
        cur = str(getattr(self, "default_mode", "gpu"))
        if req in ("hetero", "hetero2", "hetero3") and cur == "gpu" and not getattr(self, "ane_available", False):
            return "gpu_fallback_no_ane"
        return cur

    def _resolve_mode(self, mode: str) -> str:
        # Canonical 2-way heterogeneous execution ("hetero", "hetero2", and retired alias "hetero3" -> 2-way GPU + ANE)
        if mode in ("hetero", "hetero2", "hetero3"):
            if getattr(self, "_oi_handles", None) and not self._has_gpu_weights:
                return "ane"
            if self.ane_available:
                return "hetero" if mx is not None else "ane"
            if mx is None and self.cpu_query_available:
                return "cpu"
            if not getattr(self, "_ane_explicitly_disabled", False) and not getattr(self, "_ane_fallback_warned", False):
                self._ane_fallback_warned = True
                home_hint = getattr(getattr(self, "paths", None), "home", "<unknown>")
                reason = getattr(self, "ane_fallback_reason", None) or (
                    "ANE was not initialized (default_mode='gpu')"
                    if not getattr(self, "_ane_enabled", True)
                    else f"ANE bundles or Core ML runner dylibs unavailable under {home_hint}"
                )
                warnings.warn(
                    f"FastEmbeddingGemma2: mode={mode!r} requested GPU+ANE hetero execution, but ANE is unavailable "
                    f"({reason}); degrading to GPU-only execution (encode_mode='gpu_fallback_no_ane').",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return "gpu"
        if mode == "ane" and not self.ane_available:
            if not getattr(self, "_ane_enabled", True):
                raise RuntimeError(
                    "ANE requested but ANE was not initialized (pass enable_ane=True or use default_mode!='gpu')"
                )
            raise RuntimeError(
                f"ANE requested but CoreML runner dylibs or .mlmodelc bundles are missing under {self.paths.home}"
            )
        if mode == "gpu" and getattr(self, "_oi_handles", None) and not self._has_gpu_weights:
            raise FileNotFoundError(
                f"mode='gpu' requested on OpenInfinity engine without exported GPU weights at {self.paths.weights_npz}"
            )
        if mode == "cpu" and not (self.cpu_sme_available or self.cpu_query_available):
            raise RuntimeError(
                f"CPU mode requested but neither CoreML CPU-SME bundles nor exported weights_npz for "
                f"Eg2CpuQueryEncoder exist under {self.paths.home}"
            )
        if mode not in ("gpu", "ane", "cpu", "hetero", "hetero2", "hetero3"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        return mode

    def _load_coreml_host_tables(self) -> None:
        if self._gpu is not None:
            self._token_table = self._gpu.token_table
            self._token_table.bind_io_lib(self._io)
            self._emb_scaled_np = None
            self._emb_proj_T32_np = np.ascontiguousarray(np.array(self._gpu.emb_proj_wT32))
            self._c256_np = np.ascontiguousarray(np.array(self._gpu.c256))
            self._s256_np = np.ascontiguousarray(np.array(self._gpu.s256))
            self._c512_np = np.ascontiguousarray(np.array(self._gpu.c512))
            self._s512_np = np.ascontiguousarray(np.array(self._gpu.s512))
            return

        # Clean-page mmap token table + pure-NumPy projection/RoPE tables so mode="ane"/"cpu" never touches GPU.
        if self._token_table is None:
            self._token_table = load_or_mmap_token_table(self.paths.weights_npz, io_lib=self._io)
        else:
            self._token_table.bind_io_lib(self._io)
        self._emb_scaled_np = None
        with np.load(self.paths.weights_npz) as raw:
            proj_raw = raw["emb_proj"]
            proj_2d = proj_raw[:, :, 0, 0] if proj_raw.ndim == 4 else proj_raw
            self._emb_proj_T32_np = np.ascontiguousarray(proj_2d.astype(np.float32).T)
        self._c256_np, self._s256_np, self._c512_np, self._s512_np = make_rope_tables_np(MAX_SEQ_LEN)

    def _init_openinfinity(self, oi_root: Path, *, verify_plan: bool = True) -> None:
        if not (self.paths.coreml_dylib.exists() and self.paths.io_dylib.exists()):
            raise FileNotFoundError(
                f"Missing native runner libraries under {self.paths.build_dir}. Run `make native`."
            )
        coreml = _load_coreml_lib(self.paths.coreml_dylib)
        io_lib = _load_io_lib(self.paths.io_dylib)
        text_dir = oi_root / "text" if (oi_root / "text").is_dir() else oi_root
        mlmodelc = text_dir / "EmbeddingGemma2Text.mlmodelc"
        if not mlmodelc.exists():
            raise FileNotFoundError(f"Missing EmbeddingGemma2Text.mlmodelc in {text_dir}")

        self._token_table = load_or_mmap_token_table(oi_root, io_lib=io_lib)
        self._emb_scaled_np = None

        for cap in _OPENINFINITY_CAPS:
            fn_name = f"embed_{cap}"
            pd = 1 if cap == 32 else 4
            h = coreml.emb2_oi_load_embed(
                str(mlmodelc).encode("utf-8"),
                fn_name.encode("utf-8"),
                cap,
                pd,
                0,
            )
            if h:
                self._oi_handles[cap] = h
                self._ane_bundle_paths[cap] = mlmodelc
                self._ane_bundle_fns[cap] = fn_name
                self._handle_locks[("oi", cap)] = threading.Lock()

        if not self._oi_handles:
            raise RuntimeError(f"Failed to load OpenInfinity functions from {mlmodelc}: {_coreml_err_detail(coreml)}")

        self._coreml = coreml
        self._io = io_lib
        self.ane_available = True
        if verify_plan:
            self.inspect_ane_plans(warn_on_cpu_fallback=True)

    def _init_coreml(self, *, enable_ane: bool, enable_cpu_sme: bool, verify_plan: bool = True) -> None:
        coreml = _load_coreml_lib(self.paths.coreml_dylib)
        io_lib = _load_io_lib(self.paths.io_dylib)

        if enable_ane:
            mf_path: Path | None = None
            if hasattr(coreml, "emb2_pk_load_units_fn"):
                for mf_name in _MULTIFUNCTION_CANDIDATES:
                    cand = self.paths.ane_models_dir / mf_name
                    if cand.exists():
                        mf_path = cand
                        break

            for seq_len, fname, pd in _ANE_BUNDLES:
                h = None
                chosen_path: Path | None = None
                chosen_fn: str | None = None
                if mf_path is not None:
                    fn_name = f"emb2_pk_s{seq_len}"
                    h = coreml.emb2_pk_load_units_fn(
                        str(mf_path).encode("utf-8"),
                        fn_name.encode("utf-8"),
                        seq_len,
                        pd,
                        0,
                    )
                    if h:
                        chosen_path = mf_path
                        chosen_fn = fn_name
                if not h:
                    p = self.paths.ane_models_dir / fname
                    if p.exists():
                        h = coreml.emb2_pk_load_units(str(p).encode("utf-8"), seq_len, pd, 0)
                        if h:
                            chosen_path = p
                            chosen_fn = None
                if h and chosen_path is not None:
                    self.ane_handles[seq_len] = h
                    self._ane_bundle_paths[seq_len] = chosen_path
                    self._ane_bundle_fns[seq_len] = chosen_fn
                    self._handle_locks[("ane", seq_len)] = threading.Lock()

        if enable_cpu_sme:
            for seq_len, fname, pd in _CPU_BUNDLES:
                p = self.paths.ane_models_dir / fname
                if not p.exists():
                    continue
                h = coreml.emb2_pk_load_units(str(p).encode("utf-8"), seq_len, min(pd, MAX_CPU_SME_THREADS), 1)
                if h:
                    self.cpu_handles[seq_len] = h
                    self._handle_locks[("cpu", seq_len)] = threading.Lock()

        if self.ane_handles or self.cpu_handles:
            self._coreml = coreml
            self._io = io_lib
            self._load_coreml_host_tables()
            self._query_scratch = CoreMLScratch(1, 512)
            self._ane_scratch = CoreMLScratch(32, 512)
            self._ane_scratch_b = CoreMLScratch(32, 512)
            self._cpu_scratch = CoreMLScratch(24, 512) if self.cpu_handles else None
            self.ane_available = bool(self.ane_handles)
            self.cpu_sme_available = bool(self.cpu_handles)
            if verify_plan and self.ane_available:
                self.inspect_ane_plans(warn_on_cpu_fallback=True)
        elif enable_ane:
            detail = _coreml_err_detail(coreml)
            if detail:
                self.ane_fallback_reason = (
                    f"no loadable Core ML ANE bundles under {self.paths.ane_models_dir} ({detail})"
                )

    def inspect_ane_plans(self, *, warn_on_cpu_fallback: bool = True) -> dict[int, dict[str, int]]:
        """Inspect MLComputePlan placement for loaded ANE bundles; warn if cpu_ops > 0 or ane_ops == 0."""
        plans: dict[int, dict[str, int]] = {}
        if not self.ane_available or self._coreml is None or not hasattr(self._coreml, "emb2_get_plan_counts"):
            return plans
        has_fn = hasattr(self._coreml, "emb2_get_plan_counts_fn")
        for seq_len in sorted(self._ane_bundle_paths):
            model_path = self._ane_bundle_paths[seq_len]
            fn_name = self._ane_bundle_fns.get(seq_len)
            ane_c = ctypes.c_int(0)
            gpu_c = ctypes.c_int(0)
            cpu_c = ctypes.c_int(0)
            if fn_name and has_fn:
                rc = self._coreml.emb2_get_plan_counts_fn(
                    str(model_path).encode("utf-8"),
                    fn_name.encode("utf-8"),
                    0,
                    ctypes.byref(ane_c),
                    ctypes.byref(gpu_c),
                    ctypes.byref(cpu_c),
                )
            else:
                rc = self._coreml.emb2_get_plan_counts(
                    str(model_path).encode("utf-8"),
                    0,
                    ctypes.byref(ane_c),
                    ctypes.byref(gpu_c),
                    ctypes.byref(cpu_c),
                )
            if rc != 0:
                if warn_on_cpu_fallback:
                    warnings.warn(
                        f"MLComputePlan inspection failed for {model_path.name} (rc={rc}: {_coreml_err_detail(self._coreml)})",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                continue
            entry = {"ane_ops": int(ane_c.value), "gpu_ops": int(gpu_c.value), "cpu_ops": int(cpu_c.value)}
            plans[seq_len] = entry
            if warn_on_cpu_fallback and (entry["ane_ops"] == 0 or entry["cpu_ops"] > 0):
                warnings.warn(
                    f"CoreML ANE plan for {model_path.name} has ANE={entry['ane_ops']} GPU={entry['gpu_ops']} "
                    f"CPU={entry['cpu_ops']} (expected ane_ops > 0 and cpu_ops == 0).",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self.ane_plan_stats = plans
        return plans

    def close(self) -> None:
        coreml = getattr(self, "_coreml", None)
        if coreml is not None:
            for h in getattr(self, "ane_handles", {}).values():
                coreml.emb2_pk_free(h)
            for h in getattr(self, "cpu_handles", {}).values():
                coreml.emb2_pk_free(h)
            if hasattr(coreml, "emb2_oi_free"):
                for h in getattr(self, "_oi_handles", {}).values():
                    coreml.emb2_oi_free(h)
            self.ane_handles.clear()
            self.cpu_handles.clear()
            if hasattr(self, "_oi_handles"):
                self._oi_handles.clear()
        tbl = getattr(self, "_token_table", None)
        if tbl is not None:
            tbl.close()
            self._token_table = None
        cpu_enc = getattr(self, "_cpu_query_encoder", None)
        if cpu_enc is not None:
            self._cpu_query_encoder = None
            close_cpu = getattr(cpu_enc, "close", None)
            if callable(close_cpu):
                close_cpu()
        self._vision_model = None
        self.ane_available = False
        self.cpu_sme_available = False
        prev = getattr(self, "_prev_wired_limit", None)
        self._prev_wired_limit = None
        _restore_mlx_wired_limit(prev)
        if getattr(self, "_gpu", None) is not None:
            _maybe_clear_mlx_arena(256)

    def __enter__(self) -> "FastEmbeddingGemma2":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _prep_coreml_lanes(
        self,
        S: int,
        lanes: list,
        scratch: CoreMLScratch,
    ) -> tuple[int, int, int, list[int]]:
        assert self._io is not None
        assert self._c256_np is not None and self._s256_np is not None
        assert self._c512_np is not None and self._s512_np is not None

        N = len(lanes)
        ids = scratch.ids_flat[: N * S].reshape(N, S)
        pos = scratch.pos_flat[: N * S].reshape(N, S)
        ids.fill(-1)
        pos.fill(0)
        span_offsets = scratch.span_offsets
        span_offsets[0] = 0
        sp_i = 0
        doc_idxs: list[int] = []
        tot_docs = sum(len(ln) for ln in lanes)
        scratch.ensure_docs(tot_docs)

        spans_se = scratch.spans_se
        doc_lane_se = scratch.doc_lane_se
        ar = scratch.arange_s
        real_toks = 0
        for n, ln in enumerate(lanes):
            cur = 0
            for idx, tok in ln:
                ll = len(tok)
                real_toks += ll
                ids[n, cur : cur + ll] = tok
                pos[n, cur : cur + ll] = ar[:ll]
                spans_se[sp_i, 0] = cur
                spans_se[sp_i, 1] = cur + ll
                doc_lane_se[sp_i, 0] = n
                doc_lane_se[sp_i, 1] = cur
                doc_lane_se[sp_i, 2] = cur + ll
                doc_idxs.append(idx)
                sp_i += 1
                cur += ll
            span_offsets[n + 1] = sp_i

        max_pos = int(self._c256_np.shape[0])
        if self._token_table is not None:
            vocab_sz = int(self._token_table.vocab_size)
        elif self._emb_scaled_np is not None:
            vocab_sz = int(self._emb_scaled_np.shape[0])
        else:
            vocab_sz = 262144

        if N * S > 0:
            oob_tok = (ids < -1) | (ids >= vocab_sz)
            if np.any(oob_tok):
                ids[oob_tok] = -1
            oob_pos = (pos < 0) | (pos >= max_pos)
            if np.any(oob_pos):
                np.clip(pos, 0, max_pos - 1, out=pos)

        if self._token_table is not None and hasattr(self._io, "emb2_prep_batch_i8"):
            self._io.emb2_prep_batch_i8(
                N,
                S,
                self._token_table.emb_i8.ctypes.data,
                self._token_table.scale_f16.ctypes.data,
                vocab_sz,
                max_pos,
                float(self._token_table.embed_scale),
                self._c256_np.ctypes.data,
                self._s256_np.ctypes.data,
                self._c512_np.ctypes.data,
                self._s512_np.ctypes.data,
                ids.ctypes.data,
                pos.ctypes.data,
                span_offsets.ctypes.data,
                spans_se.ctypes.data,
                self._neg_inf_u16,
                scratch.h_all.ctypes.data,
                scratch.b_all.ctypes.data,
                scratch.cs_all.ctypes.data,
                scratch.ss_all.ctypes.data,
                scratch.cf_all.ctypes.data,
                scratch.sf_all.ctypes.data,
            )
        else:
            assert self._emb_scaled_np is not None
            self._io.emb2_prep_batch(
                N,
                S,
                self._emb_scaled_np.ctypes.data,
                self._c256_np.ctypes.data,
                self._s256_np.ctypes.data,
                self._c512_np.ctypes.data,
                self._s512_np.ctypes.data,
                ids.ctypes.data,
                pos.ctypes.data,
                span_offsets.ctypes.data,
                spans_se.ctypes.data,
                self._neg_inf_u16,
                scratch.h_all.ctypes.data,
                scratch.b_all.ctypes.data,
                scratch.cs_all.ctypes.data,
                scratch.ss_all.ctypes.data,
                scratch.cf_all.ctypes.data,
                scratch.sf_all.ctypes.data,
            )
        return N, tot_docs, real_toks, doc_idxs

    def _finish_coreml_lanes(
        self,
        S: int,
        tot_docs: int,
        scratch: CoreMLScratch,
        out_dest: np.ndarray,
        doc_idxs: list[int],
        eff_dim: int,
    ) -> None:
        assert self._io is not None and self._emb_proj_T32_np is not None
        self._io.emb2_pool_project_batch_dim(
            S,
            scratch.out_all.ctypes.data,
            tot_docs,
            scratch.doc_lane_se.ctypes.data,
            self._emb_proj_T32_np.ctypes.data,
            scratch.scratch_pooled.ctypes.data,
            scratch.out_embs.ctypes.data,
            eff_dim,
        )
        out_dest[doc_idxs] = scratch.out_embs.ravel()[: tot_docs * eff_dim].reshape(tot_docs, eff_dim)

    def _exec_coreml_lanes(
        self,
        kind: str,
        S: int,
        lanes: list,
        scratch: CoreMLScratch,
        out_dest: np.ndarray,
        *,
        eff_dim: int = EMBED_DIM,
    ) -> tuple[int, int]:
        assert self._coreml is not None
        handle = self.ane_handles[S] if kind == "ane" else self.cpu_handles[S]
        lock = self._handle_locks[(kind, S)]
        N, tot_docs, real_toks, doc_idxs = self._prep_coreml_lanes(S, lanes, scratch)
        with lock:
            ms = self._coreml.emb2_pk_exec_queue(
                handle,
                N,
                scratch.h_all.ctypes.data,
                scratch.b_all.ctypes.data,
                scratch.cs_all.ctypes.data,
                scratch.ss_all.ctypes.data,
                scratch.cf_all.ctypes.data,
                scratch.sf_all.ctypes.data,
                scratch.out_all.ctypes.data,
            )
            if ms < 0.0:
                detail = _coreml_err_detail(self._coreml)
                raise RuntimeError(f"emb2_pk_exec_queue(kind={kind}, S={S}) failed: {detail}")
        self._finish_coreml_lanes(S, tot_docs, scratch, out_dest, doc_idxs, eff_dim)
        return real_toks, N * S

    def warmup(
        self,
        *,
        prewarm_gpu_shapes: bool = True,
        prewarm_over_shapes: bool = False,
    ) -> None:
        if self.ane_available:
            self.encode_query([2, 3250, 236787, 7293, 1109, 1816, 236787, 1], prefer_ane=True)
        if self.default_mode == "ane" and self.ane_available:
            return
        if self.default_mode == "cpu":
            if self.cpu_sme_available:
                return
            if self.cpu_query_available:
                self.cpu_query_encoder.encode_token_ids([2, 3250, 236787, 7293, 1109, 1816, 236787, 1], dimensions=self.dim)
                return
        if getattr(self, "_oi_handles", None) and not self._has_gpu_weights:
            return
        with self._gpu_lock:
            self.gpu.encode_single([2, 3250, 236787, 7293, 1109, 1816, 236787, 1])
            if prewarm_gpu_shapes:
                # Serialize shape warmup sequentially per (L_lane, B) with arena hygiene between
                # buckets so 23 packed graphs do not accumulate intermediates in a single spike.
                for L_l, b_tup in GPU_B_OPTS.items():
                    for B in b_tup:
                        _, _, _, o = self.gpu.exec_packed(L_l, [[(0, [2, 1])]] * B)
                        mx.eval(o)
                    _maybe_clear_mlx_arena(256)
                if prewarm_over_shapes:
                    for ml, b_tup in OVER_B_OPTS.items():
                        for B in b_tup:
                            _, _, _, o = self.gpu.exec_over(ml, [(0, [2, 1])] * B)
                            mx.eval(o)
                        _maybe_clear_mlx_arena(256)
                mx.synchronize()

    def _exec_openinfinity_docs(
        self,
        docs: Sequence[tuple[int, Sequence[int]]],
        out_dest: np.ndarray,
        eff_dim: int,
    ) -> int:
        assert self._coreml is not None and self._token_table is not None
        by_cap: dict[int, list[tuple[int, Sequence[int]]]] = {}
        real_toks = 0
        for idx, tok in docs:
            sl = len(tok)
            real_toks += sl
            chosen_cap = 512
            for cap in _OPENINFINITY_CAPS:
                if sl <= cap and cap in self._oi_handles:
                    chosen_cap = cap
                    break
            by_cap.setdefault(chosen_cap, []).append((idx, tok))

        for cap, group in by_cap.items():
            N = len(group)
            ids_np = np.full((N, cap), -1, dtype=np.int32)
            msk_np = np.zeros((N, cap), dtype=np.float16)
            doc_idxs: list[int] = []
            for i, (idx, tok) in enumerate(group):
                ll = min(len(tok), cap)
                ids_np[i, :ll] = tok[:ll]
                msk_np[i, :ll] = 1.0
                doc_idxs.append(idx)
            emb_f16 = self._token_table.gather_scaled_f16(ids_np)
            out_768 = np.empty((N, EMBED_DIM), dtype=np.float32)
            with self._handle_locks[("oi", cap)]:
                ms = self._coreml.emb2_oi_exec_embed(
                    self._oi_handles[cap],
                    N,
                    emb_f16.ctypes.data,
                    msk_np.ctypes.data,
                    out_768.ctypes.data,
                )
                if ms < 0.0:
                    raise RuntimeError(f"emb2_oi_exec_embed(S={cap}) failed: {_coreml_err_detail(self._coreml)}")
            out_dest[doc_idxs] = truncate_and_normalize(out_768, eff_dim) if eff_dim < EMBED_DIM else out_768
        return real_toks

    def encode_query(
        self,
        token_ids: Sequence[int] | np.ndarray,
        prefer_ane: bool = True,
        *,
        dimensions: int | None = None,
        strict_ane: bool = False,
        use_cpu: bool = False,
        vector_space: Emb2VectorSpace = "auto",
    ) -> np.ndarray:
        """Low-latency single-query encoder returning a `(dim,)` L2-normalized float32 vector."""
        eff_dim_pre = self._resolve_dim(dimensions)
        vs_mode, _ = self._resolve_vector_space(vector_space, target_dim=eff_dim_pre)
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(dimensions, param_name="dimensions")
            qr = self.get_qr_subspace()
            vec_768 = self.encode_query(
                token_ids,
                prefer_ane=prefer_ane,
                dimensions=EMBED_DIM,
                strict_ane=strict_ane,
                use_cpu=use_cpu,
                vector_space="mrl",
            )
            return qr.project_768_to_512(vec_768)
        eff_dim = eff_dim_pre
        arr = np.ascontiguousarray(token_ids[:MAX_SEQ_LEN], dtype=np.int32)
        if arr.shape[0] == 0:
            arr = np.array([self.tokenizer.bos_id, self.tokenizer.eos_id], dtype=np.int32)
        sl = int(arr.shape[0])

        want_cpu_query = bool(
            use_cpu
            or (getattr(self, "default_mode", None) == "cpu" and not getattr(self, "cpu_sme_available", False))
            or (mx is None and not getattr(self, "ane_available", False))
        )
        if want_cpu_query and not strict_ane:
            return np.asarray(
                self.cpu_query_encoder.encode_token_ids(arr, dimensions=eff_dim),
                dtype=np.float32,
            )

        if prefer_ane and self.ane_available and sl <= self.ane_query_max_len:
            if getattr(self, "_oi_handles", None):
                out = np.empty((1, eff_dim), dtype=np.float32)
                self._exec_openinfinity_docs([(0, arr)], out, eff_dim)
                return out[0]
            assert self._query_scratch is not None
            for cap in _QUERY_CAPS:
                if sl <= cap and cap in self.ane_handles:
                    out = np.empty((1, eff_dim), dtype=np.float32)
                    self._exec_coreml_lanes("ane", cap, [[(0, arr)]], self._query_scratch, out, eff_dim=eff_dim)
                    return out[0]

        if strict_ane:
            if not self.ane_available:
                if not getattr(self, "_ane_enabled", True):
                    raise RuntimeError(
                        "ANE requested but ANE was not initialized (pass enable_ane=True or use default_mode!='gpu')"
                    )
                raise RuntimeError(
                    f"ANE requested but CoreML runner dylibs or .mlmodelc bundles are missing under {self.paths.home}"
                )
            raise ValueError(
                f"Strict ANE mode cannot encode query of length {sl} (max ANE length is {self.ane_query_max_len}); "
                "use mode='hetero'/'gpu' or truncate to <=512 tokens."
            )
        if getattr(self, "_oi_handles", None) and not self._has_gpu_weights:
            raise ValueError(
                f"OpenInfinity ANE bundles cap at {self.ane_query_max_len} tokens (got {sl}) and GPU weights are not staged at {self.paths.weights_npz}."
            )

        with self._gpu_lock:
            if isinstance(self.gpu, FastEmbeddingGemma2GPU):
                return self.gpu.encode_single(arr, dimensions=eff_dim)
            vec = self.gpu.encode_single(arr)
        return truncate_and_normalize(vec, eff_dim) if vec.shape[0] != eff_dim else vec

    def encode_texts(
        self,
        texts: str | Sequence[str],
        *,
        is_query: bool = False,
        add_query_prefix: bool = False,
        add_document_prefix: bool = False,
        prefix: str | None = None,
        prompt_name: str | None = None,
        mode: str | None = None,
        max_length: int | None = None,
        dimensions: int | None = None,
        vector_space: Emb2VectorSpace = "auto",
    ) -> np.ndarray:
        """Embed a single string `(dim,)` or sequence of strings `[N, dim]` into L2-normalized float32 vectors."""
        eff_dim = self._resolve_dim(dimensions)
        vs_mode, _ = self._resolve_vector_space(vector_space, target_dim=eff_dim)
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(dimensions, param_name="dimensions")
            qr = self.get_qr_subspace()
            if not isinstance(texts, str):
                items = list(texts)
                if not items:
                    return np.empty((0, EMB2_SUBSPACE_DIM), dtype=np.float32)
                raw_768 = self.encode_texts(
                    items,
                    is_query=is_query,
                    add_query_prefix=add_query_prefix,
                    add_document_prefix=add_document_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=mode,
                    max_length=max_length,
                    dimensions=EMBED_DIM,
                    vector_space="mrl",
                )
                return qr.project_768_to_512(raw_768)
            raw_768 = self.encode_texts(
                texts,
                is_query=is_query,
                add_query_prefix=add_query_prefix,
                add_document_prefix=add_document_prefix,
                prefix=prefix,
                prompt_name=prompt_name,
                mode=mode,
                max_length=max_length,
                dimensions=EMBED_DIM,
                vector_space="mrl",
            )
            return qr.project_768_to_512(raw_768)
        eff_mode = self._resolve_mode(mode or self.default_mode)
        prefer_ane = eff_mode not in ("gpu", "cpu")
        strict_ane = eff_mode == "ane"
        use_cpu = eff_mode == "cpu" and not self.cpu_sme_available
        ml = MAX_SEQ_LEN if max_length is None else min(MAX_SEQ_LEN, int(max_length))

        if isinstance(texts, str):
            ids = self.tokenizer.encode(
                texts,
                prefix=prefix,
                prompt_name=prompt_name,
                add_query_prefix=add_query_prefix,
                add_document_prefix=add_document_prefix,
                max_length=ml,
            )
            return self.encode_query(
                ids,
                prefer_ane=prefer_ane,
                dimensions=eff_dim,
                strict_ane=strict_ane,
                use_cpu=use_cpu,
                vector_space="mrl",
            )

        items = list(texts)
        if not items:
            return np.empty((0, eff_dim), dtype=np.float32)

        tok_lists = self.tokenizer.encode_batch(
            items,
            prefix=prefix,
            prompt_name=prompt_name,
            add_query_prefix=add_query_prefix,
            add_document_prefix=add_document_prefix,
            max_length=ml,
        )
        if len(tok_lists) == 1:
            return self.encode_query(
                tok_lists[0],
                prefer_ane=prefer_ane,
                dimensions=eff_dim,
                strict_ane=strict_ane,
                use_cpu=use_cpu,
                vector_space="mrl",
            )[None, :]
        if is_query:
            can_batch = bool(
                self.ane_available
                or (eff_mode == "cpu" and (self.cpu_sme_available or self.cpu_query_available))
                or self._gpu is None
                or hasattr(self._gpu, "exec_packed")
                or callable(self.__dict__.get("encode_corpus"))
            )
            if not can_batch:
                return np.stack(
                    [
                        self.encode_query(
                            ids,
                            prefer_ane=prefer_ane,
                            dimensions=eff_dim,
                            strict_ane=strict_ane,
                            use_cpu=use_cpu,
                            vector_space="mrl",
                        )
                        for ids in tok_lists
                    ],
                    axis=0,
                )

        return self.encode_corpus(tok_lists, mode=eff_mode, dimensions=eff_dim, vector_space="mrl")

    def encode_corpus(
        self,
        token_lists: Sequence[Sequence[int]],
        *,
        mode: str | None = None,
        dimensions: int | None = None,
        allow_gpu_overflow: bool = False,
        vector_space: Emb2VectorSpace = "auto",
    ) -> np.ndarray:
        """Batch-embed pre-tokenized sequences `[N]` into `[N, dim]` float32 L2-normalized vectors.

        When `mode="ane"` or `mode="cpu"` (CoreML SME), sequences exceeding `512` tokens raise `ValueError`
        unless `allow_gpu_overflow=True` is explicitly set (preventing silent GPU execution).
        When `mode="cpu"` runs via `Eg2CpuQueryEncoder`, all lengths up to `MAX_SEQ_LEN` execute natively on CPU.
        """
        eff_dim = self._resolve_dim(dimensions)
        vs_mode, _ = self._resolve_vector_space(vector_space, target_dim=eff_dim)
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(dimensions, param_name="dimensions")
            qr = self.get_qr_subspace()
            if len(token_lists) == 0:
                self.last_stats = {"gpu_toks": 0, "ane_toks": 0, "cpu_toks": 0, "gpu_docs": 0, "ane_docs": 0, "cpu_docs": 0}
                return np.empty((0, EMB2_SUBSPACE_DIM), dtype=np.float32)
            raw_768 = self.encode_corpus(
                token_lists,
                mode=mode,
                dimensions=EMBED_DIM,
                allow_gpu_overflow=allow_gpu_overflow,
                vector_space="mrl",
            )
            return qr.project_768_to_512(raw_768)
        n = len(token_lists)
        if n == 0:
            self.last_stats = {"gpu_toks": 0, "ane_toks": 0, "cpu_toks": 0, "gpu_docs": 0, "ane_docs": 0, "cpu_docs": 0}
            return np.empty((0, eff_dim), dtype=np.float32)

        eff_mode = self._resolve_mode(mode or self.default_mode)
        empty_seq = (self.tokenizer.bos_id, self.tokenizer.eos_id)
        seqs = [
            (i, t[:MAX_SEQ_LEN] if len(t) > 0 else empty_seq)
            for i, t in enumerate(token_lists)
        ]

        if eff_mode == "cpu" and not self.cpu_sme_available:
            enc = self.cpu_query_encoder
            tok_seqs = [t for _, t in seqs]
            outs = np.asarray(enc.encode_token_ids(tok_seqs, dimensions=eff_dim), dtype=np.float32)
            if outs.ndim == 1:
                outs = outs[None, :]
            self.last_stats = {
                "gpu_toks": 0,
                "ane_toks": 0,
                "cpu_toks": sum(len(t) for t in tok_seqs),
                "gpu_docs": 0,
                "ane_docs": 0,
                "cpu_docs": len(tok_seqs),
            }
            return outs

        if len(seqs) == 1 and eff_mode in ("gpu", "hetero", "hetero2", "hetero3"):
            v = self.encode_query(seqs[0][1], prefer_ane=(eff_mode != "gpu"), dimensions=eff_dim)
            on_ane = eff_mode != "gpu" and self.ane_available and len(seqs[0][1]) <= self.ane_query_max_len
            self.last_stats = {
                "gpu_toks": 0 if on_ane else len(seqs[0][1]),
                "ane_toks": len(seqs[0][1]) if on_ane else 0,
                "cpu_toks": 0,
                "gpu_docs": 0 if on_ane else 1,
                "ane_docs": 1 if on_ane else 0,
                "cpu_docs": 0,
            }
            return v[None, :]

        outs = np.empty((n, eff_dim), dtype=np.float32)
        total_toks = sum(len(t) for _, t in seqs)

        with self._corpus_lock:
            if getattr(self, "_oi_handles", None) and eff_mode in ("ane", "hetero", "hetero2", "hetero3"):
                max_oi_cap = max(self._oi_handles)
                over_oi = [s for s in seqs if len(s[1]) > max_oi_cap]
                if over_oi:
                    if eff_mode == "ane" and not allow_gpu_overflow:
                        raise ValueError(
                            f"mode='ane' received {len(over_oi)} sequence(s) longer than {max_oi_cap} tokens; "
                            "OpenInfinity ANE functions cap at 512 tokens."
                        )
                    if not self._has_gpu_weights:
                        raise ValueError(
                            f"OpenInfinity ANE functions cap at {max_oi_cap} tokens (got {len(over_oi)} longer sequence(s)) "
                            f"and GPU weights are not staged at {self.paths.weights_npz}."
                        )
                le_oi = [s for s in seqs if len(s[1]) <= max_oi_cap]
                ane_rt = self._exec_openinfinity_docs(le_oi, outs, eff_dim) if le_oi else 0
                gpu_rt = 0
                if over_oi:
                    with self._gpu_lock:
                        for ml, chk in build_over_chunks(over_oi):
                            rt, _, di, cur_o = self.gpu.exec_over(ml, chk, dimensions=eff_dim)
                            mx.eval(cur_o)
                            outs[di] = np.asarray(cur_o, dtype=np.float32)
                            gpu_rt += rt
                self.last_stats = {
                    "gpu_toks": gpu_rt,
                    "ane_toks": ane_rt,
                    "cpu_toks": 0,
                    "gpu_docs": len(over_oi),
                    "ane_docs": len(le_oi),
                    "cpu_docs": 0,
                }
                return outs

            by_b, over = fast_pack_cost_aware(seqs, ANE_MS_COST)
            over_q = build_over_chunks(over)
            if len(over_q) > 0 and eff_mode in ("ane", "cpu") and not allow_gpu_overflow:
                raise ValueError(
                    f"mode={eff_mode!r} received {len(over)} sequence(s) longer than 512 tokens; "
                    "ANE/CPU CoreML bundles cap at 512 tokens. Use mode='hetero'/'gpu', truncate to <=512, "
                    "or pass allow_gpu_overflow=True to explicitly route >512 overflow onto GPU."
                )

            if (
                eff_mode in ("hetero", "hetero2", "ane")
                and bool(self.ane_handles)
                and not over_q
                and self._ane_scratch is not None
            ):
                non_empty = [(b_s, list(dq)) for b_s, dq in by_b.items() if dq]
                if len(non_empty) == 1:
                    b_s, lanes = non_empty[0]
                    cands = GPU_B_OPTS.get(b_s, (4,))
                    min_gpu_b = min(cands[:-1] if len(cands) > 1 else cands)
                    inline_ok = (len(lanes) <= 4) if eff_mode == "ane" else (len(lanes) < min_gpu_b)
                    if inline_ok:
                        tot_tok_max = max(sum(len(t) for _, t in ln) for ln in lanes)
                        s_exec = b_s
                        if b_s == 128:
                            if 32 in self.ane_handles and len(lanes) == 1 and tot_tok_max <= 32:
                                s_exec = 32
                            elif 64 in self.ane_handles and tot_tok_max <= 64:
                                s_exec = 64
                        if s_exec in self.ane_handles:
                            rt, _ = self._exec_coreml_lanes(
                                "ane", s_exec, lanes, self._ane_scratch, outs, eff_dim=eff_dim
                            )
                            self.last_stats = {
                                "gpu_toks": 0,
                                "ane_toks": rt,
                                "cpu_toks": 0,
                                "gpu_docs": 0,
                                "ane_docs": n,
                                "cpu_docs": 0,
                            }
                            return outs

            qlock = threading.Lock()
            use_ane = eff_mode in ("hetero", "hetero2", "ane") and bool(self.ane_handles)
            use_cpu = (eff_mode == "cpu") and self.cpu_sme_available
            use_gpu = eff_mode in ("hetero", "hetero2", "gpu") or (len(over_q) > 0)

            stats = {"gpu": 0, "ane": 0, "cpu": 0, "gpu_docs": 0, "ane_docs": 0, "cpu_docs": 0}
            errors: list[BaseException] = []

            def pop_lanes(L_l: int, count: int) -> list:
                q = by_b[L_l]
                take = min(count, len(q))
                return [q.popleft() for _ in range(take)]

            def total_shared_rem() -> int:
                return sum(len(q) for q in by_b.values())

            def gpu_worker() -> None:
                try:
                    prev_o: mx.array | None = None
                    prev_idxs: list[int] | None = None
                    gpu_only_mode = (eff_mode == "gpu") or (not use_ane and not use_cpu)
                    gpu_pref = sorted(by_b.keys()) if gpu_only_mode else (448, 320, 192, 512, 384, 256, 128)
                    with self._gpu_lock:
                        while not errors:
                            job = None
                            with qlock:
                                if over_q:
                                    ml, chk = over_q.popleft()
                                    job = ("over", ml, chk)
                                elif eff_mode in ("hetero", "hetero2", "hetero3", "gpu"):
                                    for L_l in gpu_pref:
                                        q_b = by_b.get(L_l)
                                        n_av = len(q_b) if q_b is not None else 0
                                        if n_av == 0:
                                            continue
                                        opts = GPU_B_OPTS[L_l]
                                        cand_opts = opts if (gpu_only_mode or not use_ane) else opts[:-1]
                                        chosen = 0
                                        for opt in cand_opts:
                                            if opt <= n_av:
                                                chosen = opt
                                                break
                                        if chosen > 0:
                                            job = ("packed", L_l, pop_lanes(L_l, chosen))
                                            break
                            if job is None:
                                break
                            kind, param, chk = job
                            if kind == "over":
                                rt, _, di, cur_o = self.gpu.exec_over(param, chk, dimensions=eff_dim)
                            else:
                                rt, _, di, cur_o = self.gpu.exec_packed(param, chk, dimensions=eff_dim)
                            mx.async_eval(cur_o)
                            if prev_o is not None and prev_idxs is not None:
                                outs[prev_idxs] = np.asarray(prev_o, dtype=np.float32)
                            prev_o, prev_idxs = cur_o, di
                            stats["gpu"] += rt
                            stats["gpu_docs"] += len(di)
                        if prev_o is not None and prev_idxs is not None:
                            outs[prev_idxs] = np.asarray(prev_o, dtype=np.float32)
                        mx.synchronize()
                        _maybe_clear_mlx_arena(self._mlx_cache_limit_mb or 512)
                except BaseException as exc:
                    errors.append(exc)

            def ane_worker() -> None:
                assert self._ane_scratch is not None and self._ane_scratch_b is not None
                assert self._coreml is not None
                ane_pref = [(128, 24), (192, 20), (256, 20), (320, 16), (384, 16), (448, 12), (512, 12)]
                fallback = [(192, 256), (320, 384), (448, 512), (128, 128), (256, 256), (384, 384), (512, 512)]
                scratches = (self._ane_scratch, self._ane_scratch_b)
                buf_idx = 0
                inflight = None

                def pop_ane_job():
                    with qlock:
                        rem_sh = total_shared_rem()
                        for S, batch_n in ane_pref:
                            if S not in self.ane_handles:
                                continue
                            n_av = len(by_b.get(S, ()))
                            if n_av > 0:
                                if eff_mode == "ane":
                                    n_take = min(batch_n, n_av)
                                elif rem_sh <= 20:
                                    n_take = max(4, min(batch_n, (n_av + 1) // 2)) if n_av > 4 else n_av
                                elif rem_sh <= 48:
                                    n_take = min(batch_n, max(8, (n_av + 1) // 2))
                                else:
                                    n_take = min(batch_n, n_av)
                                chk = pop_lanes(S, n_take)
                                S_exec = 64 if (S == 128 and 64 in self.ane_handles and all(sum(len(t) for _, t in ln) <= 64 for ln in chk)) else S
                                return (S_exec, chk)
                        for src_b, s_tgt in fallback:
                            if s_tgt not in self.ane_handles:
                                continue
                            n_av = len(by_b.get(src_b, ()))
                            if n_av > 0:
                                n_take = min(8, n_av) if eff_mode == "ane" else min(8, max(1, (n_av + 1) // 2))
                                return (s_tgt, pop_lanes(src_b, n_take))
                    return None

                try:
                    while not errors:
                        job = pop_ane_job()
                        if job is None:
                            break
                        S_exec, chk = job
                        cur_sc = scratches[buf_idx]
                        buf_idx ^= 1
                        N_c, tot_docs_c, real_toks_c, doc_idxs_c = self._prep_coreml_lanes(S_exec, chk, cur_sc)

                        prev = inflight
                        inflight = None
                        if prev is not None:
                            p_lock, p_flight, p_S, p_tot_docs, p_doc_idxs, p_rt, p_sc = prev
                            try:
                                wait_ms = self._coreml.emb2_pk_wait_queue(p_flight)
                            finally:
                                p_lock.release()
                            if wait_ms < 0.0:
                                raise RuntimeError(
                                    f"emb2_pk_wait_queue(ane, S={p_S}) failed: {_coreml_err_detail(self._coreml)}"
                                )

                        c_lock = self._handle_locks[("ane", S_exec)]
                        c_handle = self.ane_handles[S_exec]
                        c_lock.acquire()
                        try:
                            c_flight = self._coreml.emb2_pk_submit_queue(
                                c_handle,
                                N_c,
                                cur_sc.h_all.ctypes.data,
                                cur_sc.b_all.ctypes.data,
                                cur_sc.cs_all.ctypes.data,
                                cur_sc.ss_all.ctypes.data,
                                cur_sc.cf_all.ctypes.data,
                                cur_sc.sf_all.ctypes.data,
                                cur_sc.out_all.ctypes.data,
                            )
                            if not c_flight:
                                raise RuntimeError(
                                    f"emb2_pk_submit_queue(ane, S={S_exec}) returned null: {_coreml_err_detail(self._coreml)}"
                                )
                        except BaseException:
                            c_lock.release()
                            raise
                        inflight = (c_lock, c_flight, S_exec, tot_docs_c, doc_idxs_c, real_toks_c, cur_sc)

                        if prev is not None:
                            self._finish_coreml_lanes(p_S, p_tot_docs, p_sc, outs, p_doc_idxs, eff_dim)
                            stats["ane"] += p_rt
                            stats["ane_docs"] += p_tot_docs

                    if inflight is not None:
                        p_lock, p_flight, p_S, p_tot_docs, p_doc_idxs, p_rt, p_sc = inflight
                        inflight = None
                        try:
                            wait_ms = self._coreml.emb2_pk_wait_queue(p_flight)
                        finally:
                            p_lock.release()
                        if wait_ms < 0.0:
                            raise RuntimeError(
                                f"emb2_pk_wait_queue(ane, S={p_S}) failed: {_coreml_err_detail(self._coreml)}"
                            )
                        self._finish_coreml_lanes(p_S, p_tot_docs, p_sc, outs, p_doc_idxs, eff_dim)
                        stats["ane"] += p_rt
                        stats["ane_docs"] += p_tot_docs
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    if inflight is not None:
                        p_lock, p_flight, *_ = inflight
                        try:
                            self._coreml.emb2_pk_wait_queue(p_flight)
                        finally:
                            p_lock.release()

            def cpu_worker() -> None:
                try:
                    assert self._cpu_scratch is not None
                    cpu_pref_hi = [(256, 16), (384, 12), (512, 8)]
                    cpu_pref_lo = [(256, 8), (384, 6), (512, 4)]
                    cpu_fallback = [(128, 256), (192, 256), (320, 384), (448, 512), (256, 256), (384, 384), (512, 512)]
                    cpu_t0 = time.perf_counter()
                    while not errors:
                        # Bound CPU-SME whenever co-executing with GPU (with or without ANE).
                        if use_gpu and _should_stop_hetero_cpu(
                            time.perf_counter() - cpu_t0, stats["cpu_docs"], stats["cpu"], eff_mode=eff_mode
                        ):
                            break
                        job = None
                        with qlock:
                            rem_sh = total_shared_rem()
                            cpu_pref = cpu_pref_hi if rem_sh > 64 else cpu_pref_lo
                            for S, batch_n in cpu_pref:
                                if S not in self.cpu_handles:
                                    continue
                                n_av = len(by_b.get(S, ()))
                                if n_av > 0:
                                    if eff_mode == "cpu":
                                        n_take = min(batch_n, n_av)
                                    elif rem_sh <= 20:
                                        n_take = max(4, min(batch_n, (n_av + 2) // 3)) if n_av > 4 else n_av
                                    else:
                                        n_take = min(batch_n, n_av)
                                    job = (S, pop_lanes(S, n_take))
                                    break
                            if job is None and (eff_mode == "cpu" or not use_ane):
                                for src_b, s_tgt in cpu_fallback:
                                    if s_tgt not in self.cpu_handles:
                                        continue
                                    n_av = len(by_b.get(src_b, ()))
                                    if n_av > 0:
                                        n_take = min(8, n_av) if eff_mode == "cpu" else min(4, max(1, (n_av + 1) // 2))
                                        job = (s_tgt, pop_lanes(src_b, n_take))
                                        break
                            elif job is None:
                                for src_b, s_tgt in ((192, 256), (320, 384), (448, 512)):
                                    if s_tgt not in self.cpu_handles:
                                        continue
                                    n_av = len(by_b.get(src_b, ()))
                                    if n_av > 0:
                                        n_take = min(4, max(1, (n_av + 1) // 2))
                                        job = (s_tgt, pop_lanes(src_b, n_take))
                                        break
                        if job is None:
                            break
                        S, chk = job
                        rt, _ = self._exec_coreml_lanes("cpu", S, chk, self._cpu_scratch, outs, eff_dim=eff_dim)
                        stats["cpu"] += rt
                        stats["cpu_docs"] += sum(len(ln) for ln in chk)
                except BaseException as exc:
                    errors.append(exc)

            threads: list[threading.Thread] = []
            if use_gpu:
                threads.append(threading.Thread(target=gpu_worker, name="emb2-gpu"))
            if use_ane:
                threads.append(threading.Thread(target=ane_worker, name="emb2-ane"))
            if use_cpu:
                threads.append(threading.Thread(target=cpu_worker, name="emb2-cpu"))
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errors:
                raise errors[0]

            self.last_stats = {
                "gpu_toks": stats["gpu"],
                "ane_toks": stats["ane"],
                "cpu_toks": stats["cpu"],
                "gpu_docs": stats["gpu_docs"],
                "ane_docs": stats["ane_docs"],
                "cpu_docs": stats["cpu_docs"],
            }
        return outs

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Sequence[str | None] | None = None,
        mode: str | None = None,
        dimensions: int | None = None,
        max_length: int | None = None,
        add_document_prefix: bool = False,
        vector_space: Emb2VectorSpace = "auto",
    ) -> np.ndarray:
        """Encode document strings `[N]` into `[N, dim]` L2-normalized float32 embeddings."""
        eff_dim = self._resolve_dim(dimensions)
        vs_mode, _ = self._resolve_vector_space(vector_space, target_dim=eff_dim)
        items = list(texts)
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(dimensions, param_name="dimensions")
            qr = self.get_qr_subspace()
            if not items:
                if titles is not None and len(titles) != 0:
                    raise ValueError(f"titles length ({len(titles)}) must match texts length (0)")
                return np.empty((0, EMB2_SUBSPACE_DIM), dtype=np.float32)
            if titles is not None:
                if len(titles) != len(items):
                    raise ValueError(f"titles length ({len(titles)}) must match texts length ({len(items)})")
                items = [self.tokenizer.format_document_text(t, ttl) for t, ttl in zip(items, titles)]
                add_document_prefix = False
            raw_768 = self.encode_texts(
                items,
                is_query=False,
                add_document_prefix=add_document_prefix,
                max_length=max_length,
                mode=mode,
                dimensions=EMBED_DIM,
            )
            return qr.project_768_to_512(raw_768)
        if not items:
            if titles is not None and len(titles) != 0:
                raise ValueError(f"titles length ({len(titles)}) must match texts length (0)")
            return np.empty((0, eff_dim), dtype=np.float32)
        if titles is not None:
            if len(titles) != len(items):
                raise ValueError(f"titles length ({len(titles)}) must match texts length ({len(items)})")
            items = [self.tokenizer.format_document_text(t, ttl) for t, ttl in zip(items, titles)]
            add_document_prefix = False
        enc_kw: dict[str, Any] = {
            "is_query": False,
            "add_document_prefix": add_document_prefix,
            "max_length": max_length,
            "mode": mode,
            "dimensions": eff_dim,
        }
        if eff_dim == EMB2_SUBSPACE_DIM and _fn_accepts_kwarg(self.encode_texts, "vector_space"):
            enc_kw["vector_space"] = "mrl"
        return self.encode_texts(items, **enc_kw)

    def build_index(
        self,
        corpus: Sequence[str] | Sequence[Sequence[int]] | np.ndarray,
        *,
        titles: Sequence[str | None] | None = None,
        sub_chunk_chars: int | None = None,
        doc_ids: Sequence[str] | None = None,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        mode: IndexMode = "auto",
        mrl_dim: int | None = None,
        binary_bits: int | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        encode_mode: str | None = None,
        add_document_prefix: bool = False,
        vector_space: Emb2VectorSpace = "auto",
    ) -> CompactRetrievalIndex:
        """Build a `CompactRetrievalIndex` (defaults to lossless `emb2_q512_qr_v1` at 512D when `W_proj` is available, or `mrl_int8`)."""
        auto_target_dim = (
            int(mrl_dim)
            if mrl_dim is not None and not isinstance(mrl_dim, (bool, np.bool_))
            else (EMB2_SUBSPACE_DIM if mode in ("auto", "mrl_int8") else EMBED_DIM)
        )
        vs_mode, abi_vs = self._resolve_vector_space(
            vector_space,
            target_dim=auto_target_dim,
            is_ndarray=isinstance(corpus, np.ndarray),
            ndarray_dim=int(corpus.shape[1]) if isinstance(corpus, np.ndarray) and corpus.ndim == 2 else None,
        )
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(mrl_dim, param_name="mrl_dim")
            qr = self.get_qr_subspace()
            if sub_chunk_chars is not None and not isinstance(corpus, np.ndarray) and corpus:
                if not isinstance(corpus[0], str):
                    raise TypeError("sub_chunk_chars requires a sequence of raw document strings")
                from fast_shared.hybrid_retrieval import encode_contextual_subchunks  # noqa: PLC0415

                vecs_768, eff_offsets = encode_contextual_subchunks(
                    self,
                    corpus,  # type: ignore[arg-type]
                    doc_ids=doc_ids,
                    doc_titles=titles,
                    sub_chunk_chars=int(sub_chunk_chars),
                    dimensions=EMBED_DIM,
                    encode_mode=encode_mode,
                )
                vecs = qr.project_768_to_512(vecs_768)
                return CompactRetrievalIndex(
                    vecs,
                    doc_offsets=eff_offsets,
                    mode=mode,
                    is_mrl_trained=self.is_mrl_trained,
                    mrl_dim=EMB2_SUBSPACE_DIM,
                    binary_bits=binary_bits,
                    agg=agg,
                    hybrid_alpha=hybrid_alpha,
                    cpu_backend=cpu_backend,
                    max_threads=max_threads,
                    vector_space=abi_vs,
                )
            if isinstance(corpus, np.ndarray):
                if corpus.ndim != 2 or int(corpus.shape[1]) != EMBED_DIM:
                    raise ValueError(
                        f"build_index(..., vector_space='q512_qr') with ndarray input requires "
                        f"768D EmbeddingGemma-2 vectors, got shape {corpus.shape}"
                    )
                vecs = qr.project_768_to_512(corpus)
            elif not corpus:
                vecs = np.empty((0, EMB2_SUBSPACE_DIM), dtype=np.float32)
            elif isinstance(corpus[0], str):
                vecs_768 = self.encode_documents(
                    corpus,  # type: ignore[arg-type]
                    titles=titles,
                    mode=encode_mode,
                    dimensions=EMBED_DIM,
                    add_document_prefix=add_document_prefix,
                )
                vecs = qr.project_768_to_512(vecs_768)
            else:
                vecs_768 = self.encode_corpus(corpus, mode=encode_mode, dimensions=EMBED_DIM)  # type: ignore[arg-type]
                vecs = qr.project_768_to_512(vecs_768)
            return CompactRetrievalIndex(
                vecs,
                doc_offsets=list(doc_offsets) if doc_offsets is not None and not isinstance(doc_offsets, np.ndarray) else doc_offsets,
                mode=mode,
                is_mrl_trained=self.is_mrl_trained,
                mrl_dim=EMB2_SUBSPACE_DIM,
                binary_bits=binary_bits,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                vector_space=abi_vs,
            )

        if sub_chunk_chars is not None and not isinstance(corpus, np.ndarray) and corpus:
            if not isinstance(corpus[0], str):
                raise TypeError("sub_chunk_chars requires a sequence of raw document strings")
            from fast_shared.hybrid_retrieval import build_contextual_subchunk_index

            return build_contextual_subchunk_index(
                self,
                corpus,  # type: ignore[arg-type]
                doc_ids=doc_ids,
                doc_titles=titles,
                sub_chunk_chars=int(sub_chunk_chars),
                index_mode=mode,
                mrl_dim=mrl_dim,
                binary_bits=binary_bits,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                encode_mode=encode_mode,
            )
        if isinstance(corpus, np.ndarray):
            vecs = corpus
        elif not corpus:
            vecs = np.empty((0, EMBED_DIM), dtype=np.float32)
        elif isinstance(corpus[0], str):
            vecs = self.encode_documents(
                corpus,  # type: ignore[arg-type]
                titles=titles,
                mode=encode_mode,
                dimensions=EMBED_DIM,
                add_document_prefix=add_document_prefix,
            )
        else:
            vecs = self.encode_corpus(corpus, mode=encode_mode, dimensions=EMBED_DIM)  # type: ignore[arg-type]
        return CompactRetrievalIndex(
            vecs,
            doc_offsets=list(doc_offsets) if doc_offsets is not None and not isinstance(doc_offsets, np.ndarray) else doc_offsets,
            mode=mode,
            is_mrl_trained=self.is_mrl_trained,
            mrl_dim=mrl_dim,
            binary_bits=binary_bits,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    def build_compressed_index(
        self,
        corpus: Sequence[str] | Sequence[Sequence[int]] | np.ndarray,
        *,
        codec: CompressedCodec = "l5_r4",
        titles: Sequence[str | None] | None = None,
        doc_titles: Sequence[str | None] | None = None,
        sub_chunk_chars: int | None = None,
        doc_ids: Sequence[str] | None = None,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        mrl_dim: int | None = None,
        fwht_seed: int = 2026,
        include_rerank_fp16: bool = True,
        pq_iters: int = 12,
        l5_encoder: L5EncoderMode = "B2_4x2",
        l5_compand_mode: Literal["none", "dg_55_75", "dg_65_75"] | None = None,
        fallback_to_e8: bool = False,
        use_metal: bool | None = None,
        encode_mode: str | None = None,
        add_document_prefix: bool = False,
        vector_space: Emb2VectorSpace = "auto",
    ) -> Any:
        """Build a `.vpack v3` `CompressedVPackIndex` (defaults to lossless `emb2_q512_qr_v1` at 512d + `l5_r4` `dg_55_75`; `fs-pr2h`, `fs-8sy6`, `fs-rpto`, `fs-mlla`)."""
        from fast_shared.vpack_compressed import (  # noqa: PLC0415
            _resolve_l5_compand_mode_for_codec,
            validate_v3_codec,
        )

        raw_codec = validate_v3_codec(codec)
        eff_l5_cm = _resolve_l5_compand_mode_for_codec(raw_codec, l5_compand_mode)
        if titles is not None and doc_titles is not None:
            raise ValueError("Pass at most one of `titles` or `doc_titles`")
        eff_titles = titles if titles is not None else doc_titles
        max_dim = int(getattr(self, "max_dim", EMBED_DIM))
        inferred_target_dim = (
            int(mrl_dim)
            if mrl_dim is not None and not isinstance(mrl_dim, (bool, np.bool_))
            else _resolve_compressed_target_dim(max_dim, is_mrl_trained=bool(self.is_mrl_trained), mrl_dim=None)
        )
        vs_mode, abi_vs = self._resolve_vector_space(
            vector_space,
            target_dim=inferred_target_dim,
            is_ndarray=isinstance(corpus, np.ndarray),
            ndarray_dim=int(corpus.shape[1]) if isinstance(corpus, np.ndarray) and corpus.ndim == 2 else None,
        )

        qr: CanonicalQRSubspace | None = None
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(mrl_dim, param_name="mrl_dim")
            qr = self.get_qr_subspace()

        if isinstance(corpus, np.ndarray):
            if corpus.ndim != 2:
                raise ValueError(f"corpus ndarray must be 2D [N, D], got shape {corpus.shape}")
            exp_docs = (len(doc_offsets) - 1) if doc_offsets is not None else int(corpus.shape[0])
            _normalize_and_validate_doc_metadata(exp_docs, doc_ids=doc_ids, doc_titles=eff_titles)
            if vs_mode == "q512_qr":
                assert qr is not None
                if int(corpus.shape[1]) != EMBED_DIM:
                    raise ValueError(
                        f"build_compressed_index(..., vector_space='q512_qr') with ndarray input requires "
                        f"768D EmbeddingGemma-2 vectors, got shape {corpus.shape}. Pass raw texts, 768D "
                        f"embeddings, or call fast_shared.retrieval_index.build_compressed_index("
                        f"vecs_512, vector_space={EMB2_Q512_QR_VECTOR_SPACE!r}) for pre-projected Q_512 vectors."
                    )
                vecs = qr.project_768_to_512(corpus)
            else:
                target_dim = _resolve_compressed_target_dim(
                    int(corpus.shape[1]), is_mrl_trained=bool(self.is_mrl_trained), mrl_dim=mrl_dim
                )
                vecs = (
                    truncate_and_normalize(corpus.astype(np.float32, copy=False), target_dim)
                    if target_dim < corpus.shape[1]
                    else np.ascontiguousarray(corpus, dtype=np.float32)
                )
            eff_offsets = doc_offsets
        else:
            exp_docs = (
                len(corpus)
                if sub_chunk_chars is not None
                else ((len(doc_offsets) - 1) if doc_offsets is not None else len(corpus))
            )
            _normalize_and_validate_doc_metadata(exp_docs, doc_ids=doc_ids, doc_titles=eff_titles)
            if vs_mode == "q512_qr":
                assert qr is not None
                encode_dim = EMBED_DIM
                target_dim = EMB2_SUBSPACE_DIM
            else:
                target_dim = _resolve_compressed_target_dim(
                    max_dim, is_mrl_trained=bool(self.is_mrl_trained), mrl_dim=mrl_dim
                )
                encode_dim = target_dim

            if sub_chunk_chars is not None and corpus:
                if not isinstance(corpus[0], str):
                    raise TypeError("sub_chunk_chars requires a sequence of raw document strings")
                from fast_shared.hybrid_retrieval import encode_contextual_subchunks  # noqa: PLC0415

                raw_vecs, eff_offsets = encode_contextual_subchunks(
                    self,
                    corpus,  # type: ignore[arg-type]
                    doc_ids=doc_ids,
                    doc_titles=eff_titles,
                    sub_chunk_chars=int(sub_chunk_chars),
                    dimensions=encode_dim,
                    encode_mode=encode_mode,
                )
                vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs
            elif not corpus:
                vecs = np.empty((0, target_dim), dtype=np.float32)
                eff_offsets = (
                    np.zeros((1,), dtype=np.int32)
                    if (sub_chunk_chars is not None and doc_offsets is None)
                    else doc_offsets
                )
            elif isinstance(corpus[0], str):
                raw_vecs = self.encode_documents(
                    corpus,  # type: ignore[arg-type]
                    titles=eff_titles,
                    mode=encode_mode,
                    dimensions=encode_dim,
                    add_document_prefix=add_document_prefix,
                )
                vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs
                eff_offsets = doc_offsets
            else:
                raw_vecs = self.encode_corpus(corpus, mode=encode_mode, dimensions=encode_dim)  # type: ignore[arg-type]
                vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs
                eff_offsets = doc_offsets

        n_docs = (len(eff_offsets) - 1) if eff_offsets is not None else int(vecs.shape[0])
        _normalize_and_validate_doc_metadata(n_docs, doc_ids=doc_ids, doc_titles=eff_titles)
        build_offsets = (
            list(eff_offsets)
            if eff_offsets is not None and not isinstance(eff_offsets, np.ndarray)
            else eff_offsets
        )
        idx = _build_compressed_index(
            vecs,
            codec=codec,
            doc_offsets=build_offsets,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            pq_iters=pq_iters,
            l5_encoder=l5_encoder,
            l5_compand_mode=eff_l5_cm,
            fallback_to_e8=fallback_to_e8,
            use_metal=use_metal,
            vector_space=abi_vs,
        )
        return _attach_compressed_metadata(idx, doc_ids=doc_ids, doc_titles=eff_titles)

    def search_compressed(
        self,
        index: Any,
        queries: str | Sequence[str] | np.ndarray,
        k: int = 10,
        *,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        rerank_top_r: int | None = None,
        rerank_fp16: np.ndarray | None = None,
        use_metal: bool | None = None,
        query_bits: int | None = None,
        add_query_prefix: bool = True,
        prefix: str | None = None,
        prompt_name: str | None = None,
        max_length: int | None = None,
        encode_mode: str | None = None,
        multivector_query: bool = False,
        return_doc_ids: bool = False,
        small_corpus_bypass: bool = True,
        query_vector_space: str | None = None,
        q_neg: str | Sequence[str] | np.ndarray | None = None,
        neg_weight: float = 1.0,
        neg_agg: str = "sum",
        prune_mode: str = "none",
        siftmax_t_sigma: float | None = None,
    ) -> tuple[Any, np.ndarray]:
        """Search a `.vpack v3` compressed index preserving `QUERY_PREFIX`, `index.dim`, and `vector_space` (`fs-pr2h`, `fs-8sy6`, `fs-4yz3`)."""
        cidx = _unwrap_compressed_index(index)
        idx_vs = validate_vector_space(getattr(cidx, "vector_space", None), dim=cidx.dim)

        enc_vs_kw: dict[str, Any] = (
            {"vector_space": "mrl"}
            if _fn_accepts_kwarg(self.encode_texts, "vector_space")
            else {}
        )

        eff_query_vs: str | None
        if isinstance(queries, np.ndarray):
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE:
                if query_vector_space is None:
                    if queries.ndim in (1, 2, 3) and int(queries.shape[-1]) == EMBED_DIM:
                        qr = self.get_qr_subspace()
                        q_vecs = qr.project_768_to_512(queries)
                        eff_query_vs = EMB2_Q512_QR_VECTOR_SPACE
                    else:
                        # Untagged 512D (e.g., MRL-512D) or wrong dim: fail closed below!
                        q_vecs = queries
                        eff_query_vs = None
                else:
                    q_vecs = queries
                    eff_query_vs = query_vector_space
            else:
                q_vecs = queries
                eff_query_vs = query_vector_space
        else:
            if query_vector_space is not None:
                validate_vector_space_match(
                    idx_vs,
                    query_vector_space,
                    context="FastEmbeddingGemma2.search_compressed",
                )
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE:
                qr = self.get_qr_subspace()
                q_768 = self.encode_texts(
                    queries,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=EMBED_DIM,
                    **enc_vs_kw,
                )
                q_vecs = qr.project_768_to_512(q_768)
                eff_query_vs = EMB2_Q512_QR_VECTOR_SPACE
            else:
                q_vecs = self.encode_texts(
                    queries,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=cidx.dim,
                    **enc_vs_kw,
                )
                eff_query_vs = None

        q_neg_vecs: np.ndarray | None
        if q_neg is None:
            q_neg_vecs = None
        elif isinstance(q_neg, np.ndarray):
            if q_neg.dtype == np.bool_ or not (
                np.issubdtype(q_neg.dtype, np.floating)
                or np.issubdtype(q_neg.dtype, np.integer)
            ):
                raise ValueError(f"q_neg must have numeric dtype, got {q_neg.dtype}")
            q_neg_f32 = np.asarray(q_neg, dtype=np.float32)
            if not bool(np.all(np.isfinite(q_neg_f32))):
                raise ValueError("q_neg contains non-finite values")
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE and query_vector_space is None:
                if q_neg_f32.ndim in (1, 2, 3) and int(q_neg_f32.shape[-1]) == EMBED_DIM:
                    qr = self.get_qr_subspace()
                    q_neg_vecs = qr.project_768_to_512(q_neg_f32)
                else:
                    raise ValueError(
                        f"FastEmbeddingGemma2.search_compressed: untagged q_neg ndarray of shape "
                        f"{q_neg_f32.shape} cannot query tagged vector_space={idx_vs!r}; pass "
                        f"768D base embeddings or explicit query_vector_space={idx_vs!r}"
                    )
            else:
                q_neg_vecs = q_neg_f32
        else:
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE:
                qr = self.get_qr_subspace()
                qn_768 = self.encode_texts(
                    q_neg,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=EMBED_DIM,
                    **enc_vs_kw,
                )
                q_neg_vecs = qr.project_768_to_512(qn_768)
            else:
                q_neg_vecs = self.encode_texts(
                    q_neg,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=cidx.dim,
                    **enc_vs_kw,
                )
        return search_engine_compressed_vectors(
            index,
            q_vecs,
            k=k,
            is_mrl_trained=bool(self.is_mrl_trained),
            doc_offsets=doc_offsets,
            rerank_top_r=rerank_top_r,
            rerank_fp16=rerank_fp16,
            use_metal=use_metal,
            query_bits=query_bits,
            multivector_query=multivector_query,
            return_doc_ids=return_doc_ids,
            small_corpus_bypass=small_corpus_bypass,
            query_vector_space=eff_query_vs,
            q_neg=q_neg_vecs,
            neg_weight=neg_weight,
            neg_agg=neg_agg,
            prune_mode=prune_mode,
            siftmax_t_sigma=siftmax_t_sigma,
        )

    def build_ivf_index(
        self,
        corpus: Sequence[str] | Sequence[Sequence[int]] | np.ndarray,
        *,
        titles: Sequence[str | None] | None = None,
        sub_chunk_chars: int | None = None,
        doc_offsets: np.ndarray | Sequence[int] | None = None,
        nlist: int | None = None,
        mrl_dim: int | None = None,
        fwht_seed: int = 2026,
        include_rerank_fp16: bool = True,
        encode_mode: str | None = None,
        add_document_prefix: bool = False,
        vector_space: Emb2VectorSpace = "auto",
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
    ) -> Any:
        """Build a pure-CPU sublinear `IVFPQ4DIndex` (or `IVFMaxSimIndex`) for Linux x86_64 & Apple Silicon."""
        max_dim = int(getattr(self, "max_dim", EMBED_DIM))
        inferred_target_dim = (
            int(mrl_dim)
            if mrl_dim is not None and not isinstance(mrl_dim, (bool, np.bool_))
            else _resolve_compressed_target_dim(max_dim, is_mrl_trained=bool(self.is_mrl_trained), mrl_dim=None)
        )
        vs_mode, abi_vs = self._resolve_vector_space(
            vector_space,
            target_dim=inferred_target_dim,
            is_ndarray=isinstance(corpus, np.ndarray),
            ndarray_dim=int(corpus.shape[1]) if isinstance(corpus, np.ndarray) and corpus.ndim == 2 else None,
        )
        qr = self.get_qr_subspace() if vs_mode == "q512_qr" else None
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(mrl_dim, param_name="mrl_dim")
        eff_offsets = doc_offsets
        if isinstance(corpus, np.ndarray):
            if qr is not None:
                if int(corpus.shape[1]) != EMBED_DIM:
                    raise ValueError(f"build_ivf_index(..., vector_space='q512_qr') requires 768D input, got {corpus.shape}")
                vecs = qr.project_768_to_512(corpus)
            else:
                tdim = _resolve_compressed_target_dim(int(corpus.shape[1]), is_mrl_trained=bool(self.is_mrl_trained), mrl_dim=mrl_dim)
                vecs = truncate_and_normalize(corpus.astype(np.float32, copy=False), tdim) if tdim < corpus.shape[1] else np.ascontiguousarray(corpus, dtype=np.float32)
        elif sub_chunk_chars is not None and corpus:
            from fast_shared.hybrid_retrieval import encode_contextual_subchunks  # noqa: PLC0415

            enc_dim = EMBED_DIM if qr is not None else inferred_target_dim
            raw_vecs, eff_offsets = encode_contextual_subchunks(
                self,
                corpus,  # type: ignore[arg-type]
                doc_titles=titles,
                sub_chunk_chars=int(sub_chunk_chars),
                dimensions=enc_dim,
                encode_mode=encode_mode,
            )
            vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs
        elif not corpus:
            vecs = np.empty((0, EMB2_SUBSPACE_DIM if qr is not None else inferred_target_dim), dtype=np.float32)
        elif isinstance(corpus[0], str):
            enc_dim = EMBED_DIM if qr is not None else inferred_target_dim
            raw_vecs = self.encode_documents(
                corpus,  # type: ignore[arg-type]
                titles=titles,
                mode=encode_mode,
                dimensions=enc_dim,
                add_document_prefix=add_document_prefix,
                vector_space="mrl",
            )
            vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs
        else:
            enc_dim = EMBED_DIM if qr is not None else inferred_target_dim
            raw_vecs = self.encode_corpus(corpus, mode=encode_mode, dimensions=enc_dim, vector_space="mrl")  # type: ignore[arg-type]
            vecs = qr.project_768_to_512(raw_vecs) if qr is not None else raw_vecs

        return _build_ivf_index(
            vecs,
            doc_offsets=eff_offsets,
            nlist=nlist,
            fwht_seed=fwht_seed,
            include_rerank_fp16=include_rerank_fp16,
            vector_space=abi_vs,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )

    def search_ivf(
        self,
        index: Any,
        queries: str | Sequence[str] | np.ndarray,
        k: int = 10,
        *,
        nprobe: int = 8,
        rerank_k: int | None = None,
        add_query_prefix: bool = True,
        prefix: str | None = None,
        prompt_name: str | None = None,
        max_length: int | None = None,
        encode_mode: str | None = None,
        allow_ids: Any | None = None,
        allow_mask: np.ndarray | None = None,
        query_vector_space: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search a pure-CPU `IVFPQ4DIndex` / `IVFMaxSimIndex` preserving `QUERY_PREFIX` & `vector_space`."""
        idx_vs = validate_vector_space(getattr(index, "vector_space", None), dim=index.dim)
        was_single = isinstance(queries, str)
        eff_q_vs: str | None
        if isinstance(queries, np.ndarray):
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE:
                if query_vector_space is None:
                    if queries.ndim in (1, 2, 3) and int(queries.shape[-1]) == EMBED_DIM:
                        q_vecs = self.get_qr_subspace().project_768_to_512(queries)
                        eff_q_vs = EMB2_Q512_QR_VECTOR_SPACE
                    else:
                        # Untagged 512D (e.g., MRL-512D) or wrong dim: fail closed in index.search!
                        q_vecs = queries
                        eff_q_vs = None
                else:
                    q_vecs = queries
                    eff_q_vs = query_vector_space
            else:
                q_vecs = queries
                eff_q_vs = query_vector_space
        else:
            if query_vector_space is not None:
                validate_vector_space_match(
                    idx_vs,
                    query_vector_space,
                    context="FastEmbeddingGemma2.search_ivf",
                )
            q_list = [queries] if was_single else list(queries)
            if idx_vs == EMB2_Q512_QR_VECTOR_SPACE:
                q_768 = self.encode_texts(
                    q_list,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=EMBED_DIM,
                    vector_space="mrl",
                )
                q_vecs = self.get_qr_subspace().project_768_to_512(q_768)
                eff_q_vs = EMB2_Q512_QR_VECTOR_SPACE
            else:
                q_vecs = self.encode_texts(
                    q_list,
                    is_query=True,
                    add_query_prefix=add_query_prefix,
                    prefix=prefix,
                    prompt_name=prompt_name,
                    mode=encode_mode,
                    max_length=max_length,
                    dimensions=index.dim,
                    vector_space="mrl",
                )
                eff_q_vs = None
        top_s, top_i = index.search(
            q_vecs,
            top_k=k,
            nprobe=nprobe,
            rerank_k=rerank_k,
            allow_ids=allow_ids,
            allow_mask=allow_mask,
            query_vector_space=eff_q_vs,
        )
        if was_single and top_i.ndim == 2:
            return top_i[0], top_s[0]
        return top_i, top_s

    def _resolve_vision_model_dir(self, vision_model_dir: str | Path | None = None) -> Path:
        if vision_model_dir is not None:
            cand = Path(vision_model_dir).expanduser().resolve()
            if not cand.is_dir():
                raise FileNotFoundError(f"Vision model directory does not exist: {cand}")
            return cand
        if self._vision_model_dir is not None:
            if not self._vision_model_dir.is_dir():
                raise FileNotFoundError(f"Vision model directory does not exist: {self._vision_model_dir}")
            return self._vision_model_dir
        env_dir = os.environ.get("FAST_EMBEDDINGGEMMA2_VISION_DIR")
        if env_dir:
            cand = Path(env_dir).expanduser().resolve()
            if cand.is_dir():
                return cand
        from fast_shared.hf import resolve_hf_model_dir

        hub_roots: list[Path] = []
        if os.environ.get("HF_HUB_CACHE"):
            hub_roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser().resolve())
        if os.environ.get("HF_HOME"):
            hub_roots.append(Path(os.environ["HF_HOME"]).expanduser().resolve() / "hub")
        hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

        for repo_id in ("mlx-community/embeddinggemma-2-bf16", "mlx-community/embeddinggemma-2-8bit"):
            repo_root = next((r / f"models--{repo_id.replace('/', '--')}" for r in hub_roots if (r / f"models--{repo_id.replace('/', '--')}").is_dir()), None)
            if repo_root is not None:
                snaps_dir = repo_root / "snapshots"
                ref_main = repo_root / "refs" / "main"
                cands: list[Path] = []
                if ref_main.is_file():
                    rev = ref_main.read_text(encoding="utf-8").strip()
                    if rev:
                        cands.append(snaps_dir / rev)
                if snaps_dir.is_dir():
                    cands.extend(sorted((p for p in snaps_dir.iterdir() if p.is_dir()), reverse=True))
                for snap in cands:
                    if (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
                        return snap.resolve()
            try:
                return resolve_hf_model_dir(None, repo_id, local_files_only=True)
            except Exception:
                continue
        raise FileNotFoundError(
            "Could not locate a local EmbeddingGemma-2 checkpoint containing vision weights "
            "(pass `vision_model_dir=...` or set FAST_EMBEDDINGGEMMA2_VISION_DIR)."
        )

    def _ensure_vision_model(self, vision_model_dir: str | Path | None = None) -> Any:
        if self._vision_model is None or vision_model_dir is not None:
            with self._vision_init_lock:
                if self._vision_model is None or vision_model_dir is not None:
                    from fast_shared.gemma4_vision import FastGemma4VisionModel

                    resolved_dir = self._resolve_vision_model_dir(vision_model_dir)
                    self._vision_model = FastGemma4VisionModel.from_pretrained(resolved_dir, dtype=mx.bfloat16)
        return self._vision_model

    def encode_images(
        self,
        images: Sequence[Any],
        *,
        texts: Sequence[str | None] | None = None,
        max_soft_tokens: int | None = None,
        batch_size: int = 8,
        dimensions: int | None = None,
        vision_model_dir: str | Path | None = None,
    ) -> np.ndarray:
        """Lazily encode images (and optional paired text) into `(N, dim)` L2-normalized embeddings.

        Defaults to `max_soft_tokens=140` (`2.18x` faster visual retrieval at equal `R@1`); pass `70`/`280`/`560`/`1120` to trade off throughput vs spatial detail.
        """
        items = list(images)
        eff_dim = self._resolve_dim(dimensions)
        if texts is not None and len(texts) != len(items):
            raise ValueError(f"texts length ({len(texts)}) must match images length ({len(items)})")
        if not items:
            return np.empty((0, eff_dim), dtype=np.float32)

        from concurrent.futures import ThreadPoolExecutor

        from fast_shared.gemma4_vision import Gemma4ImageInputs, preprocess_gemma4_image

        vis = self._ensure_vision_model(vision_model_dir)
        v_cfg = getattr(vis, "cfg", None)
        patch_sz = int(getattr(v_cfg, "patch_size", 16))
        pool_k = int(getattr(v_cfg, "pooling_kernel_size", 3))
        eff_soft = (
            int(max_soft_tokens)
            if max_soft_tokens is not None
            else min(DEFAULT_VISION_SOFT_TOKENS, int(getattr(v_cfg, "default_output_length", DEFAULT_VISION_SOFT_TOKENS)))
        )
        boi_id = int(getattr(v_cfg, "boi_token_id", 255999))
        eoi_id = int(getattr(v_cfg, "eoi_token_id", 258882))
        bos_id = int(getattr(self.tokenizer, "bos_id", 2))
        eos_id = int(getattr(self.tokenizer, "eos_id", 1))
        pad_id = int(getattr(self.tokenizer, "pad_id", 0))

        bs_cap = max(1, int(batch_size))
        n_items = len(items)
        # Bound decoded wave lookahead (~64 MiB per wave) to keep < +100 MB RSS across large corpora.
        est_bytes_per_item = max(1, eff_soft * (pool_k * pool_k) * (patch_sz * patch_sz) * 3 * 4)
        wave_cap = max(1, min(bs_cap, (64 * 1024 * 1024) // est_bytes_per_item))
        waves = [(w0, min(n_items, w0 + wave_cap)) for w0 in range(0, n_items, wave_cap)]

        def _prep_one(im: Any) -> Gemma4ImageInputs:
            if isinstance(im, Gemma4ImageInputs):
                return im
            return preprocess_gemma4_image(
                im,
                patch_size=patch_sz,
                pooling_kernel_size=pool_k,
                max_soft_tokens=eff_soft,
            )

        raw_texts = [t for t in texts] if texts is not None else []
        encoded_texts: list[list[int] | None] = [None] * n_items
        has_texts = bool(raw_texts and any(t for t in raw_texts))

        def _encode_texts() -> None:
            if not has_texts:
                return
            non_empty_idxs = [idx for idx, t in enumerate(raw_texts) if t]
            enc_batch = self.tokenizer.encode_batch([str(raw_texts[idx]) for idx in non_empty_idxs])
            for idx, tids in zip(non_empty_idxs, enc_batch):
                seq = [int(tok) for tok in tids]
                if seq and seq[0] == bos_id:
                    seq = seq[1:]
                if seq and seq[-1] == eos_id:
                    seq = seq[:-1]
                encoded_texts[idx] = seq

        outs = np.empty((n_items, eff_dim), dtype=np.float32)

        def _run_wave_gpu(gpu: Any, w0: int, w_vinputs: list[Gemma4ImageInputs]) -> None:
            w_n = len(w_vinputs)
            w_tok_lists: list[list[int]] = []
            for i, vi in enumerate(w_vinputs):
                n_vis = int(vi.num_soft_tokens)
                seq = [bos_id, boi_id] + ([pad_id] * n_vis) + [eoi_id]
                txt_toks = encoded_texts[w0 + i]
                if txt_toks:
                    room = max(0, MAX_SEQ_LEN - len(seq) - 1)
                    seq.extend(txt_toks[:room])
                seq.append(eos_id)
                w_tok_lists.append(seq)

            vis_feats = vis.encode_images(w_vinputs, batch_size=bs_cap)
            for c0 in range(0, w_n, bs_cap):
                c1 = min(w_n, c0 + bs_cap)
                b_cur = c1 - c0
                chunk_seqs = w_tok_lists[c0:c1]
                max_sl = max(len(s) for s in chunk_seqs)
                l_pad = max(64, ((max_sl + 63) // 64) * 64)
                ids_np = np.full((b_cur, l_pad), -1, dtype=np.int32)
                msk_np = np.zeros((b_cur, l_pad), dtype=np.bool_)
                for b_idx, seq in enumerate(chunk_seqs):
                    sl = min(len(seq), l_pad)
                    ids_np[b_idx, :sl] = seq[:sl]
                    msk_np[b_idx, :sl] = True
                h_np = gpu.token_table.gather_scaled_f16(ids_np.reshape(b_cur * l_pad)).reshape(
                    b_cur, l_pad, HIDDEN_SIZE
                )
                for b_idx in range(b_cur):
                    n_vis = int(w_vinputs[c0 + b_idx].num_soft_tokens)
                    vf = vis_feats[c0 + b_idx]
                    vf_np = np.asarray(vf.astype(mx.float16) if isinstance(vf, mx.array) else vf, dtype=np.float16)
                    h_np[b_idx, 2 : 2 + n_vis, :] = vf_np[:n_vis]
                outs[w0 + c0 : w0 + c1] = gpu.encode_embedded_batch(
                    mx.array(h_np.reshape(b_cur * l_pad, HIDDEN_SIZE)),
                    mx.array(msk_np),
                    dimensions=eff_dim,
                )

        if n_items == 1:
            _encode_texts()
            w_vinputs = [_prep_one(items[0])]
            with self._gpu_lock:
                _run_wave_gpu(self.gpu, 0, w_vinputs)
            return outs

        max_workers = min(4, n_items)
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="emb2-img-prep") as pool:
            cur_futs = [pool.submit(_prep_one, items[idx]) for idx in range(waves[0][0], waves[0][1])]
            _encode_texts()
            cur_vinputs = [fut.result() for fut in cur_futs]
            with self._gpu_lock:
                gpu = self.gpu
                for w_idx, (w0, _w1) in enumerate(waves):
                    next_futs = (
                        [pool.submit(_prep_one, items[idx]) for idx in range(waves[w_idx + 1][0], waves[w_idx + 1][1])]
                        if (w_idx + 1) < len(waves)
                        else None
                    )
                    _run_wave_gpu(gpu, w0, cur_vinputs)
                    del cur_vinputs
                    if next_futs is not None:
                        cur_vinputs = [fut.result() for fut in next_futs]
        return outs

    def build_image_index(
        self,
        images: Sequence[Any],
        *,
        texts: Sequence[str | None] | None = None,
        max_soft_tokens: int | None = None,
        batch_size: int = 8,
        mode: IndexMode = "auto",
        mrl_dim: int | None = None,
        binary_bits: int | None = None,
        agg: WindowAgg = "maxsim",
        hybrid_alpha: float = 0.7,
        cpu_backend: CpuBackendMode = "auto",
        max_threads: int = 0,
        vision_model_dir: str | Path | None = None,
        vector_space: Emb2VectorSpace = "mrl",
    ) -> CompactRetrievalIndex:
        """Build a `CompactRetrievalIndex` over visual embeddings of images (plus optional captions; defaults to `max_soft_tokens=140`)."""
        vs_mode, abi_vs = _normalize_emb2_vector_space(vector_space)
        qr: CanonicalQRSubspace | None = None
        if vs_mode == "q512_qr":
            _validate_q512_requested_dim(mrl_dim, param_name="mrl_dim")
            qr = self.get_qr_subspace()
        vecs = self.encode_images(
            images,
            texts=texts,
            max_soft_tokens=max_soft_tokens,
            batch_size=batch_size,
            dimensions=EMBED_DIM,
            vision_model_dir=vision_model_dir,
        )
        if qr is not None:
            vecs = qr.project_768_to_512(vecs)
            return CompactRetrievalIndex(
                vecs,
                mode=mode,
                is_mrl_trained=self.is_mrl_trained,
                mrl_dim=EMB2_SUBSPACE_DIM,
                binary_bits=binary_bits,
                agg=agg,
                hybrid_alpha=hybrid_alpha,
                cpu_backend=cpu_backend,
                max_threads=max_threads,
                vector_space=abi_vs,
            )
        return CompactRetrievalIndex(
            vecs,
            mode=mode,
            is_mrl_trained=self.is_mrl_trained,
            mrl_dim=mrl_dim,
            binary_bits=binary_bits,
            agg=agg,
            hybrid_alpha=hybrid_alpha,
            cpu_backend=cpu_backend,
            max_threads=max_threads,
        )
