"""Zero-MLX FP32 Accelerate AMX / portable C++17 batched CPU encoder for BGE-small-en-v1.5.

Ports the ``fs-hfim`` (GCD ``dispatch_apply_f`` batching + per-handle workspace pool with zero
global scratch) and ``fs-rzmv`` (lossless Apple Accelerate AMX blocked ``cblas_sgemm`` SDPA +
strict concurrent/retained workspace cap) architecture to BGE-small-en-v1.5:

- Keeps FP32 Accelerate AMX ``cblas_sgemm`` on macOS Apple Silicon (Dead-End Row 34: never
  hand-roll INT8 NEON matvec over AMX for 384d encoders).
- Zero global mutable scratch buffers; per-handle leased workspaces strictly capped ``<= 128 MiB``.
- Full Linux / non-Apple portability (optional OpenBLAS or multi-threaded C++17 SIMD fallback).
- Zero MLX / Metal / Core ML imports at module import or runtime.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import subprocess
import threading
import uuid
from typing import Any, Mapping, Sequence

import numpy as np

from fast_shared.cpu_kernels import (
    _compiler_fingerprint,
    _default_cache_dir,
    _find_cxx_compiler,
    detect_cpu_isa,
)

BGE_NUM_LAYERS: int = 12
BGE_HIDDEN_SIZE: int = 384
BGE_NUM_HEADS: int = 12
BGE_HEAD_DIM: int = 32
BGE_INTERMEDIATE_SIZE: int = 1536
BGE_MAX_SEQ_LEN: int = 512
BGE_MAX_WORKSPACE_BYTES: int = 128 * 1024 * 1024

_REQUIRED_SYMBOLS: tuple[str, ...] = (
    "bge_cpu_init",
    "bge_cpu_query",
    "bge_cpu_model_create",
    "bge_cpu_model_destroy",
    "bge_cpu_model_forward_single",
    "bge_cpu_model_forward_batch",
    "bge_cpu_model_forward_padded_batch",
    "bge_cpu_default_threads",
    "bge_cpu_amx_compiled",
    "bge_cpu_backend_name",
    "bge_cpu_isa_name",
    "bge_cpu_max_workspace_bytes",
    "bge_cpu_model_workspace_bytes",
    "bge_cpu_model_active_workspace_bytes",
    "bge_cpu_model_peak_workspace_bytes",
    "bge_cpu_model_reset_peak_workspace_bytes",
)

_LIB_CACHE: dict[tuple[str, bool, str], ctypes.CDLL] = {}
_LIB_LOCK = threading.RLock()
_OPENBLAS_PROBE_CACHE: dict[str, bool] = {}


def _native_dir() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "native"


def _bind_bge_cpu_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    init_args = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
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
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.bge_cpu_init.argtypes = init_args
    lib.bge_cpu_init.restype = None

    lib.bge_cpu_query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.bge_cpu_query.restype = ctypes.c_double

    lib.bge_cpu_model_create.argtypes = init_args
    lib.bge_cpu_model_create.restype = ctypes.c_void_p

    lib.bge_cpu_model_destroy.argtypes = [ctypes.c_void_p]
    lib.bge_cpu_model_destroy.restype = None

    lib.bge_cpu_model_forward_single.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.bge_cpu_model_forward_single.restype = ctypes.c_int

    lib.bge_cpu_model_forward_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.bge_cpu_model_forward_batch.restype = ctypes.c_int

    lib.bge_cpu_model_forward_padded_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.bge_cpu_model_forward_padded_batch.restype = ctypes.c_int

    lib.bge_cpu_default_threads.argtypes = []
    lib.bge_cpu_default_threads.restype = ctypes.c_int

    lib.bge_cpu_amx_compiled.argtypes = []
    lib.bge_cpu_amx_compiled.restype = ctypes.c_int

    lib.bge_cpu_backend_name.argtypes = []
    lib.bge_cpu_backend_name.restype = ctypes.c_char_p

    lib.bge_cpu_isa_name.argtypes = []
    lib.bge_cpu_isa_name.restype = ctypes.c_char_p

    lib.bge_cpu_max_workspace_bytes.argtypes = []
    lib.bge_cpu_max_workspace_bytes.restype = ctypes.c_uint64

    lib.bge_cpu_model_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.bge_cpu_model_workspace_bytes.restype = ctypes.c_uint64

    lib.bge_cpu_model_active_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.bge_cpu_model_active_workspace_bytes.restype = ctypes.c_uint64

    lib.bge_cpu_model_peak_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.bge_cpu_model_peak_workspace_bytes.restype = ctypes.c_uint64

    lib.bge_cpu_model_reset_peak_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.bge_cpu_model_reset_peak_workspace_bytes.restype = None

    return lib


def _probe_openblas(cxx: str) -> bool:
    if platform.system() != "Linux":
        return False
    with _LIB_LOCK:
        cached = _OPENBLAS_PROBE_CACHE.get(cxx)
        if cached is not None:
            return cached
        probe_src = (
            "#include <cblas.h>\n"
            "extern \"C\" void openblas_set_num_threads(int);\n"
            "int main(){openblas_set_num_threads(1);float a=1,b=1,c=0;"
            "cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,1,1,1,1.0f,&a,1,&b,1,0.0f,&c,1);return 0;}\n"
        )
        try:
            cache_dir = _default_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            tok = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
            src_p = cache_dir / f".probe_openblas_{tok}.cpp"
            out_p = cache_dir / f".probe_openblas_{tok}.out"
            try:
                src_p.write_text(probe_src, encoding="utf-8")
                proc = subprocess.run(
                    [cxx, "-std=c++17", "-O1", str(src_p), "-lopenblas", "-o", str(out_p)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                ok = proc.returncode == 0
            finally:
                src_p.unlink(missing_ok=True)
                out_p.unlink(missing_ok=True)
        except Exception:
            ok = False
        _OPENBLAS_PROBE_CACHE[cxx] = ok
        return ok


def build_bge_cpu_shared_lib(
    *,
    cache_dir: str | Path | None = None,
    cxx: str | None = None,
    system: str | None = None,
    arch: str | None = None,
    disable_accelerate: bool = False,
    use_openblas: bool | None = None,
    extra_flags: Sequence[str] = (),
    load: bool = True,
) -> tuple[Path, ctypes.CDLL | None]:
    """Compile ``native/bge_cpu_query.mm`` as portable C++17 into a content-hashed shared library."""
    eff_sys = system or platform.system()
    eff_arch = (arch or platform.machine()).lower()
    eff_cxx = cxx or _find_cxx_compiler()
    if not eff_cxx:
        raise RuntimeError("No C++17 compiler (clang++/g++/c++) found to compile bge_cpu_query.mm")

    nat = _native_dir()
    src_mm = nat / "bge_cpu_query.mm"
    hdr_h = nat / "bge_cpu_query.h"
    if not src_mm.is_file() or not hdr_h.is_file():
        raise FileNotFoundError(f"Missing BGE CPU native sources under {nat}")

    eff_disable_acc = bool(disable_accelerate) or (eff_sys != "Darwin")
    if use_openblas is None:
        eff_openblas = (eff_sys == "Linux") and _probe_openblas(eff_cxx)
    else:
        eff_openblas = bool(use_openblas) and eff_disable_acc and (eff_sys != "Darwin")

    flags: list[str] = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", f"-I{nat}"]
    link_flags: list[str] = []

    if eff_sys == "Darwin":
        darwin_arch = (
            "arm64"
            if eff_arch in ("arm64", "aarch64")
            else ("x86_64" if eff_arch in ("x86_64", "amd64") else eff_arch)
        )
        flags.extend(["-dynamiclib", "-arch", darwin_arch, "-mmacosx-version-min=15.0"])
        if eff_disable_acc:
            flags.append("-DBGE_DISABLE_ACCELERATE=1")
        else:
            flags.append("-DACCELERATE_NEW_LAPACK")
            link_flags.extend(["-framework", "Accelerate"])
    else:
        flags.extend(["-shared", "-pthread"])
        if eff_arch in ("x86_64", "amd64"):
            isa = detect_cpu_isa()
            if isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_xcr0_avx"):
                flags.extend(["-mavx2", "-mfma"])
        if eff_openblas:
            flags.append("-DBGE_USE_OPENBLAS=1")
            link_flags.append("-lopenblas")
        else:
            flags.append("-DBGE_DISABLE_ACCELERATE=1")
        link_flags.append("-pthread")

    if extra_flags:
        flags.extend(str(f) for f in extra_flags)

    fp = _compiler_fingerprint(eff_cxx)
    hasher = hashlib.sha256()
    hasher.update(src_mm.read_bytes())
    hasher.update(hdr_h.read_bytes())
    hasher.update(repr((eff_sys, eff_arch, fp, flags, link_flags)).encode("utf-8"))
    digest = hasher.hexdigest()[:16]

    out_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if eff_sys == "Darwin" else ".so"
    mode_tag = "port" if eff_disable_acc else "amx"
    lib_path = out_dir / f"libbge_cpu_query_{mode_tag}_{eff_arch}_{digest}{ext}"

    if not lib_path.is_file():
        tmp_path = out_dir / f".{lib_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        cmd = [eff_cxx, "-x", "c++", *flags, str(src_mm), *link_flags, "-o", str(tmp_path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile {src_mm} (rc={proc.returncode}):\n"
                    f"cmd: {' '.join(cmd)}\n{proc.stderr}"
                )
            os.replace(tmp_path, lib_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    lib = _bind_bge_cpu_lib(ctypes.CDLL(str(lib_path))) if load else None
    return lib_path, lib


def load_bge_cpu_lib(
    dylib_path: str | Path | None = None,
    *,
    disable_accelerate: bool = False,
) -> ctypes.CDLL:
    """Load prebuilt ``libbge_cpu_query`` if up-to-date and ABI-complete, else JIT-build & cache."""
    key = (str(dylib_path) if dylib_path is not None else "", bool(disable_accelerate), platform.machine().lower())
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(key)
        if cached is not None:
            return cached

        if dylib_path is not None and not disable_accelerate:
            cand = Path(dylib_path)
            if cand.is_file():
                nat = _native_dir()
                src_mm = nat / "bge_cpu_query.mm"
                hdr_h = nat / "bge_cpu_query.h"
                src_mtime = max(
                    src_mm.stat().st_mtime_ns if src_mm.is_file() else 0,
                    hdr_h.stat().st_mtime_ns if hdr_h.is_file() else 0,
                )
                if cand.stat().st_mtime_ns >= src_mtime:
                    try:
                        lib = ctypes.CDLL(str(cand))
                        if all(hasattr(lib, sym) for sym in _REQUIRED_SYMBOLS):
                            _bind_bge_cpu_lib(lib)
                            # On Linux x86_64 hosts with AVX2+FMA, do not let a scalar prebuilt .so
                            # shadow the AVX2+FMA (and optional OpenBLAS) JIT build.
                            prebuilt_ok = True
                            if platform.system() != "Darwin" and platform.machine().lower() in ("x86_64", "amd64"):
                                isa = detect_cpu_isa()
                                host_avx2 = bool(
                                    isa.get("x86_avx2") and isa.get("x86_fma") and isa.get("x86_xcr0_avx")
                                )
                                lib_isa = (lib.bge_cpu_isa_name() or b"").decode("utf-8", errors="replace")
                                lib_backend = (lib.bge_cpu_backend_name() or b"").decode("utf-8", errors="replace")
                                if host_avx2 and ("avx2" not in lib_isa) and (lib_backend != "openblas_pool"):
                                    prebuilt_ok = False
                            if prebuilt_ok:
                                _LIB_CACHE[key] = lib
                                return lib
                    except OSError:
                        pass

        _, lib = build_bge_cpu_shared_lib(disable_accelerate=disable_accelerate, load=True)
        assert lib is not None
        _LIB_CACHE[key] = lib
        return lib


def _extract_bge_arrays_f32(state_dict: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalize a BGE-small HuggingFace/npz state dict into contiguous FP32 arrays for C ABI."""
    if "wt0" in state_dict:
        wt0 = np.ascontiguousarray(state_dict["wt0"], dtype=np.float32)
    else:
        word = np.asarray(state_dict["embeddings.word_embeddings.weight"], dtype=np.float32)
        ttype = np.asarray(state_dict["embeddings.token_type_embeddings.weight"], dtype=np.float32)
        wt0 = np.ascontiguousarray(word + ttype[0:1], dtype=np.float32)
    pos = np.ascontiguousarray(state_dict["embeddings.position_embeddings.weight"], dtype=np.float32)
    emb_ln_w = np.ascontiguousarray(state_dict["embeddings.LayerNorm.weight"], dtype=np.float32)
    emb_ln_b = np.ascontiguousarray(state_dict["embeddings.LayerNorm.bias"], dtype=np.float32)

    w_qkv = np.ascontiguousarray(
        np.stack(
            [
                np.concatenate(
                    [
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.query.weight"], dtype=np.float32),
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.key.weight"], dtype=np.float32),
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.value.weight"], dtype=np.float32),
                    ],
                    axis=0,
                )
                for l in range(BGE_NUM_LAYERS)
            ],
            axis=0,
        ),
        dtype=np.float32,
    )
    b_qkv = np.ascontiguousarray(
        np.stack(
            [
                np.concatenate(
                    [
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.query.bias"], dtype=np.float32),
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.key.bias"], dtype=np.float32),
                        np.asarray(state_dict[f"encoder.layer.{l}.attention.self.value.bias"], dtype=np.float32),
                    ],
                    axis=0,
                )
                for l in range(BGE_NUM_LAYERS)
            ],
            axis=0,
        ),
        dtype=np.float32,
    )
    w_o = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.attention.output.dense.weight"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    b_o = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.attention.output.dense.bias"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    ln1_w = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.attention.output.LayerNorm.weight"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    ln1_b = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.attention.output.LayerNorm.bias"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    w_up = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.intermediate.dense.weight"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    b_up = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.intermediate.dense.bias"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    w_dn = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.output.dense.weight"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    b_dn = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.output.dense.bias"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    ln2_w = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.output.LayerNorm.weight"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    ln2_b = np.ascontiguousarray(
        np.stack(
            [np.asarray(state_dict[f"encoder.layer.{l}.output.LayerNorm.bias"], dtype=np.float32) for l in range(BGE_NUM_LAYERS)],
            axis=0,
        ),
        dtype=np.float32,
    )
    return {
        "wt0": wt0,
        "pos": pos,
        "emb_ln_w": emb_ln_w,
        "emb_ln_b": emb_ln_b,
        "w_qkv": w_qkv,
        "b_qkv": b_qkv,
        "w_o": w_o,
        "b_o": b_o,
        "ln1_w": ln1_w,
        "ln1_b": ln1_b,
        "w_up": w_up,
        "b_up": b_up,
        "w_dn": w_dn,
        "b_dn": b_dn,
        "ln2_w": ln2_w,
        "ln2_b": ln2_b,
    }


def make_synthetic_bge_state_dict(
    *,
    vocab_size: int = 512,
    max_pos: int = 512,
    seed: int = 42,
    dtype: Any = np.float32,
) -> dict[str, np.ndarray]:
    """Generate a well-conditioned synthetic 12-layer BGE-small state dict for pure-CPU tests."""
    rng = np.random.default_rng(seed)
    sd: dict[str, np.ndarray] = {}

    def _mat(out_d: int, in_d: int) -> np.ndarray:
        sc = float(1.0 / math.sqrt(in_d))
        return rng.uniform(-sc, sc, size=(out_d, in_d)).astype(dtype)

    def _bias(d: int) -> np.ndarray:
        return rng.uniform(-0.05, 0.05, size=(d,)).astype(dtype)

    sd["embeddings.word_embeddings.weight"] = rng.normal(0.0, 0.25, size=(vocab_size, BGE_HIDDEN_SIZE)).astype(dtype)
    sd["embeddings.token_type_embeddings.weight"] = rng.normal(0.0, 0.05, size=(2, BGE_HIDDEN_SIZE)).astype(dtype)
    sd["embeddings.position_embeddings.weight"] = rng.normal(0.0, 0.15, size=(max_pos, BGE_HIDDEN_SIZE)).astype(dtype)
    sd["embeddings.LayerNorm.weight"] = rng.uniform(0.85, 1.15, size=(BGE_HIDDEN_SIZE,)).astype(dtype)
    sd["embeddings.LayerNorm.bias"] = _bias(BGE_HIDDEN_SIZE)

    for l in range(BGE_NUM_LAYERS):
        p = f"encoder.layer.{l}."
        for sub in ("query", "key", "value"):
            sd[p + f"attention.self.{sub}.weight"] = _mat(BGE_HIDDEN_SIZE, BGE_HIDDEN_SIZE)
            sd[p + f"attention.self.{sub}.bias"] = _bias(BGE_HIDDEN_SIZE)
        sd[p + "attention.output.dense.weight"] = _mat(BGE_HIDDEN_SIZE, BGE_HIDDEN_SIZE)
        sd[p + "attention.output.dense.bias"] = _bias(BGE_HIDDEN_SIZE)
        sd[p + "attention.output.LayerNorm.weight"] = rng.uniform(0.85, 1.15, size=(BGE_HIDDEN_SIZE,)).astype(dtype)
        sd[p + "attention.output.LayerNorm.bias"] = _bias(BGE_HIDDEN_SIZE)
        sd[p + "intermediate.dense.weight"] = _mat(BGE_INTERMEDIATE_SIZE, BGE_HIDDEN_SIZE)
        sd[p + "intermediate.dense.bias"] = _bias(BGE_INTERMEDIATE_SIZE)
        sd[p + "output.dense.weight"] = _mat(BGE_HIDDEN_SIZE, BGE_INTERMEDIATE_SIZE)
        sd[p + "output.dense.bias"] = _bias(BGE_HIDDEN_SIZE)
        sd[p + "output.LayerNorm.weight"] = rng.uniform(0.85, 1.15, size=(BGE_HIDDEN_SIZE,)).astype(dtype)
        sd[p + "output.LayerNorm.bias"] = _bias(BGE_HIDDEN_SIZE)
    return sd


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
    return (diff / np.sqrt(var + np.float32(eps))) * w + b


_ERF_UFUNC = np.frompyfunc(math.erf, 1, 1)


def _np_gelu_exact(x: np.ndarray) -> np.ndarray:
    scaled = (x * np.float32(1.0 / math.sqrt(2.0))).astype(np.float64)
    erf_vals = np.asarray(_ERF_UFUNC(scaled), dtype=np.float32)
    return x * np.float32(0.5) * (np.float32(1.0) + erf_vals)


def reference_forward_bge_fp32(
    state_dict: Mapping[str, np.ndarray],
    token_ids: Sequence[int] | np.ndarray,
    *,
    attention_mask: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Exact pure-NumPy FP32 BERT/BGE-small reference forward pass returning `(384,)` L2-normalized vector."""
    arrs = _extract_bge_arrays_f32(state_dict)
    wt0 = arrs["wt0"]
    pos = arrs["pos"]
    vocab_size = int(wt0.shape[0])
    max_pos = int(pos.shape[0])
    unk_id = 100 if vocab_size > 100 else 0

    ids = np.asarray(token_ids, dtype=np.int32).reshape(-1)[:max_pos]
    if ids.shape[0] == 0:
        ids = np.array([101, 102], dtype=np.int32)
    sl = int(ids.shape[0])
    safe_ids = np.where((ids >= 0) & (ids < vocab_size), ids, unk_id)
    h = _np_layernorm(wt0[safe_ids] + pos[:sl], arrs["emb_ln_w"], arrs["emb_ln_b"])

    mask_1d: np.ndarray | None = None
    if attention_mask is not None:
        m = np.asarray(attention_mask, dtype=np.int32).reshape(-1)[:sl]
        if int(np.sum(m != 0)) > 0:
            mask_1d = (m != 0)

    scale = np.float32(1.0 / math.sqrt(float(BGE_HEAD_DIM)))
    for l in range(BGE_NUM_LAYERS):
        qkv = h @ arrs["w_qkv"][l].T + arrs["b_qkv"][l]
        q = qkv[:, :BGE_HIDDEN_SIZE].reshape(sl, BGE_NUM_HEADS, BGE_HEAD_DIM).transpose(1, 0, 2)
        k = qkv[:, BGE_HIDDEN_SIZE : 2 * BGE_HIDDEN_SIZE].reshape(sl, BGE_NUM_HEADS, BGE_HEAD_DIM).transpose(1, 0, 2)
        v = qkv[:, 2 * BGE_HIDDEN_SIZE :].reshape(sl, BGE_NUM_HEADS, BGE_HEAD_DIM).transpose(1, 0, 2)

        scores = np.matmul(q, k.transpose(0, 2, 1)) * scale
        if mask_1d is not None:
            scores = np.where(mask_1d[None, None, :], scores, np.float32(-1e30))
        scores_max = np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores - scores_max)
        if mask_1d is not None:
            ex = np.where(mask_1d[None, None, :], ex, np.float32(0.0))
        probs = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), np.float32(1e-24))
        ctx = np.matmul(probs, v).transpose(1, 0, 2).reshape(sl, BGE_HIDDEN_SIZE)

        h = _np_layernorm(ctx @ arrs["w_o"][l].T + arrs["b_o"][l] + h, arrs["ln1_w"][l], arrs["ln1_b"][l])
        up = _np_gelu_exact(h @ arrs["w_up"][l].T + arrs["b_up"][l])
        h = _np_layernorm(up @ arrs["w_dn"][l].T + arrs["b_dn"][l] + h, arrs["ln2_w"][l], arrs["ln2_b"][l])

    cls_vec = h[0].astype(np.float64)
    norm = math.sqrt(float(np.dot(cls_vec, cls_vec)) + 1e-24)
    return (cls_vec / norm).astype(np.float32)


class BgeCpuEncoder:
    """Thread-safe FP32 Accelerate AMX / portable C++17 batched BGE-small-en-v1.5 CPU encoder."""

    dim: int = BGE_HIDDEN_SIZE
    max_seq_len: int = BGE_MAX_SEQ_LEN

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        *,
        dylib_path: str | Path | None = None,
        n_threads: int = 0,
        disable_accelerate: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> None:
        self._lib = _bind_bge_cpu_lib(lib) if lib is not None else load_bge_cpu_lib(
            dylib_path, disable_accelerate=disable_accelerate
        )
        self._n_threads = int(n_threads)
        self._close_cond = threading.Condition()
        self._active_calls: int = 0
        self._closed = False
        self._handle: int = 0

        expected_shapes: dict[str, tuple[int, ...]] = {
            "emb_ln_w": (BGE_HIDDEN_SIZE,),
            "emb_ln_b": (BGE_HIDDEN_SIZE,),
            "w_qkv": (BGE_NUM_LAYERS, 3 * BGE_HIDDEN_SIZE, BGE_HIDDEN_SIZE),
            "b_qkv": (BGE_NUM_LAYERS, 3 * BGE_HIDDEN_SIZE),
            "w_o": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE, BGE_HIDDEN_SIZE),
            "b_o": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
            "ln1_w": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
            "ln1_b": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
            "w_up": (BGE_NUM_LAYERS, BGE_INTERMEDIATE_SIZE, BGE_HIDDEN_SIZE),
            "b_up": (BGE_NUM_LAYERS, BGE_INTERMEDIATE_SIZE),
            "w_dn": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE, BGE_INTERMEDIATE_SIZE),
            "b_dn": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
            "ln2_w": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
            "ln2_b": (BGE_NUM_LAYERS, BGE_HIDDEN_SIZE),
        }
        norm: dict[str, np.ndarray] = {}
        for k in ("wt0", "pos", *expected_shapes.keys()):
            if k not in arrays:
                raise KeyError(f"Missing required BGE weight array {k!r}")
            arr = np.ascontiguousarray(arrays[k], dtype=np.float32)
            norm[k] = arr
        if norm["wt0"].ndim != 2 or norm["wt0"].shape[0] < 1 or norm["wt0"].shape[1] != BGE_HIDDEN_SIZE:
            raise ValueError(f"Expected wt0 shape (vocab>=1, {BGE_HIDDEN_SIZE}), got {norm['wt0'].shape}")
        if norm["pos"].ndim != 2 or norm["pos"].shape[0] < 1 or norm["pos"].shape[1] != BGE_HIDDEN_SIZE:
            raise ValueError(f"Expected pos shape (max_pos>=1, {BGE_HIDDEN_SIZE}), got {norm['pos'].shape}")
        for k, exp_shape in expected_shapes.items():
            if norm[k].shape != exp_shape:
                raise ValueError(f"Expected {k} shape {exp_shape}, got {norm[k].shape}")

        self._vocab_size = int(norm["wt0"].shape[0])
        self._max_pos = int(norm["pos"].shape[0])

        handle = self._lib.bge_cpu_model_create(
            norm["wt0"].ctypes.data,
            self._vocab_size,
            norm["pos"].ctypes.data,
            self._max_pos,
            norm["emb_ln_w"].ctypes.data,
            norm["emb_ln_b"].ctypes.data,
            norm["w_qkv"].ctypes.data,
            norm["b_qkv"].ctypes.data,
            norm["w_o"].ctypes.data,
            norm["b_o"].ctypes.data,
            norm["ln1_w"].ctypes.data,
            norm["ln1_b"].ctypes.data,
            norm["w_up"].ctypes.data,
            norm["b_up"].ctypes.data,
            norm["w_dn"].ctypes.data,
            norm["b_dn"].ctypes.data,
            norm["ln2_w"].ctypes.data,
            norm["ln2_b"].ctypes.data,
        )
        if not handle:
            raise RuntimeError("bge_cpu_model_create returned NULL (invalid weight shapes or pointers)")
        self._handle = int(handle)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, np.ndarray],
        *,
        dylib_path: str | Path | None = None,
        n_threads: int = 0,
        disable_accelerate: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> "BgeCpuEncoder":
        arrs = _extract_bge_arrays_f32(state_dict)
        return cls(
            arrs,
            dylib_path=dylib_path,
            n_threads=n_threads,
            disable_accelerate=disable_accelerate,
            lib=lib,
        )

    @classmethod
    def from_npz(
        cls,
        weights_npz: str | Path,
        *,
        dylib_path: str | Path | None = None,
        n_threads: int = 0,
        disable_accelerate: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> "BgeCpuEncoder":
        with np.load(Path(weights_npz)) as raw:
            sd = {k: raw[k] for k in raw.files}
        return cls.from_state_dict(
            sd,
            dylib_path=dylib_path,
            n_threads=n_threads,
            disable_accelerate=disable_accelerate,
            lib=lib,
        )

    @classmethod
    def from_synthetic(
        cls,
        *,
        vocab_size: int = 512,
        max_pos: int = 512,
        seed: int = 42,
        dylib_path: str | Path | None = None,
        n_threads: int = 0,
        disable_accelerate: bool = False,
        lib: ctypes.CDLL | None = None,
    ) -> "BgeCpuEncoder":
        sd = make_synthetic_bge_state_dict(vocab_size=vocab_size, max_pos=max_pos, seed=seed)
        return cls.from_state_dict(
            sd,
            dylib_path=dylib_path,
            n_threads=n_threads,
            disable_accelerate=disable_accelerate,
            lib=lib,
        )

    def _acquire_handle(self, *, required: bool = True) -> int:
        with self._close_cond:
            if self._closed or not self._handle:
                if required:
                    raise RuntimeError("BgeCpuEncoder handle has been closed")
                return 0
            self._active_calls += 1
            return self._handle

    def _release_handle(self) -> None:
        with self._close_cond:
            self._active_calls -= 1
            if self._active_calls == 0:
                self._close_cond.notify_all()

    @property
    def amx_compiled(self) -> bool:
        return bool(self._lib.bge_cpu_amx_compiled())

    @property
    def backend_name(self) -> str:
        raw = self._lib.bge_cpu_backend_name()
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    @property
    def isa_name(self) -> str:
        raw = self._lib.bge_cpu_isa_name()
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    @property
    def default_threads(self) -> int:
        return int(self._lib.bge_cpu_default_threads())

    @property
    def max_workspace_bytes(self) -> int:
        return int(self._lib.bge_cpu_max_workspace_bytes())

    @property
    def workspace_bytes(self) -> int:
        h = self._acquire_handle(required=False)
        if not h:
            return 0
        try:
            return int(self._lib.bge_cpu_model_workspace_bytes(h))
        finally:
            self._release_handle()

    @property
    def active_workspace_bytes(self) -> int:
        h = self._acquire_handle(required=False)
        if not h:
            return 0
        try:
            return int(self._lib.bge_cpu_model_active_workspace_bytes(h))
        finally:
            self._release_handle()

    @property
    def peak_workspace_bytes(self) -> int:
        h = self._acquire_handle(required=False)
        if not h:
            return 0
        try:
            return int(self._lib.bge_cpu_model_peak_workspace_bytes(h))
        finally:
            self._release_handle()

    def reset_peak_workspace_bytes(self) -> None:
        h = self._acquire_handle(required=True)
        try:
            self._lib.bge_cpu_model_reset_peak_workspace_bytes(h)
        finally:
            self._release_handle()

    def encode_single(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Encode one sequence of token IDs into a `(384,)` L2-normalized FP32 vector."""
        h = self._acquire_handle(required=True)
        try:
            arr = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)[: self._max_pos]
            if arr.shape[0] == 0:
                arr = np.array([101, 102], dtype=np.int32)
            out = np.empty((BGE_HIDDEN_SIZE,), dtype=np.float32)
            nt = self._n_threads if n_threads is None else int(n_threads)
            rc = self._lib.bge_cpu_model_forward_single(h, arr.ctypes.data, int(arr.shape[0]), nt, out.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"bge_cpu_model_forward_single failed with code {rc}")
            return out
        finally:
            self._release_handle()

    def encode_batch(
        self,
        token_lists: Sequence[Sequence[int] | np.ndarray],
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Encode variable-length token ID sequences into `[B, 384]` L2-normalized FP32 vectors."""
        n = len(token_lists)
        nt = self._n_threads if n_threads is None else int(n_threads)
        if n == 1:
            return self.encode_single(token_lists[0], n_threads=nt)[None, :]

        h = self._acquire_handle(required=True)
        try:
            if n == 0:
                return np.empty((0, BGE_HIDDEN_SIZE), dtype=np.float32)

            norm_seqs: list[np.ndarray] = []
            lens = np.empty((n,), dtype=np.int32)
            total_toks = 0
            for i, seq in enumerate(token_lists):
                arr = np.asarray(seq, dtype=np.int32).reshape(-1)[: self._max_pos]
                if arr.shape[0] == 0:
                    arr = np.array([101, 102], dtype=np.int32)
                norm_seqs.append(arr)
                sl = int(arr.shape[0])
                lens[i] = sl
                total_toks += sl

            flat = np.empty((total_toks,), dtype=np.int32)
            pos = 0
            for arr in norm_seqs:
                sl = int(arr.shape[0])
                flat[pos : pos + sl] = arr
                pos += sl

            out = np.empty((n, BGE_HIDDEN_SIZE), dtype=np.float32)
            rc = self._lib.bge_cpu_model_forward_batch(
                h, flat.ctypes.data, lens.ctypes.data, n, nt, out.ctypes.data
            )
            if rc != 0:
                raise RuntimeError(f"bge_cpu_model_forward_batch failed with code {rc}")
            return out
        finally:
            self._release_handle()

    def encode_padded_batch(
        self,
        token_ids: np.ndarray,
        attention_mask: np.ndarray | None = None,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Encode rectangular `[B, S]` token IDs with optional `[B, S]` attention mask into `[B, 384]`."""
        h = self._acquire_handle(required=True)
        try:
            ids_2d = np.ascontiguousarray(token_ids, dtype=np.int32)
            if ids_2d.ndim != 2:
                raise ValueError(f"token_ids must be 2D [B, S], got shape {ids_2d.shape}")
            n, stride_s = int(ids_2d.shape[0]), int(ids_2d.shape[1])
            if n == 0:
                return np.empty((0, BGE_HIDDEN_SIZE), dtype=np.float32)
            if stride_s <= 0:
                raise ValueError(f"stride_s must be >= 1 when B > 0, got {stride_s}")

            mask_2d: np.ndarray | None = None
            if attention_mask is not None:
                mask_2d = np.ascontiguousarray(attention_mask, dtype=np.int32)
                if mask_2d.shape != ids_2d.shape:
                    raise ValueError(f"attention_mask shape {mask_2d.shape} != token_ids shape {ids_2d.shape}")

            out = np.empty((n, BGE_HIDDEN_SIZE), dtype=np.float32)
            nt = self._n_threads if n_threads is None else int(n_threads)
            rc = self._lib.bge_cpu_model_forward_padded_batch(
                h,
                ids_2d.ctypes.data,
                mask_2d.ctypes.data if mask_2d is not None else 0,
                n,
                stride_s,
                nt,
                out.ctypes.data,
            )
            if rc != 0:
                raise RuntimeError(f"bge_cpu_model_forward_padded_batch failed with code {rc}")
            return out
        finally:
            self._release_handle()

    def close(self) -> None:
        h = 0
        with self._close_cond:
            self._closed = True
            while self._active_calls > 0:
                self._close_cond.wait()
            h = self._handle
            self._handle = 0
        if h:
            self._lib.bge_cpu_model_destroy(h)

    def __enter__(self) -> "BgeCpuEncoder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "BGE_HEAD_DIM",
    "BGE_HIDDEN_SIZE",
    "BGE_INTERMEDIATE_SIZE",
    "BGE_MAX_SEQ_LEN",
    "BGE_MAX_WORKSPACE_BYTES",
    "BGE_NUM_HEADS",
    "BGE_NUM_LAYERS",
    "BgeCpuEncoder",
    "build_bge_cpu_shared_lib",
    "load_bge_cpu_lib",
    "make_synthetic_bge_state_dict",
    "reference_forward_bge_fp32",
]
